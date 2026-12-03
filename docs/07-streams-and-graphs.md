# 07 — Streams, Events, and Asynchronous Execution

> **Why this matters:** a kernel that runs in 1 ms can still make an
> application take 5 ms if copies and launches serialize. Streams are how you
> keep the GPU fed.

## 7.1 The execution model

A **stream** is an ordered queue of operations (kernels, copies, memsets,
events). Operations in the same stream run in issue order; operations in
different streams *may* run concurrently, limited by hardware.

```cpp
kernelA<<<g, b, 0, s1>>>(...);   // s1: A then B
kernelB<<<g, b, 0, s1>>>(...);
kernelC<<<g, b, 0, s2>>>(...);   // s2: independent of s1
```

Everything you launch goes into *some* stream. If you never mention one, it is
the default stream.

## 7.2 Default stream semantics (a classic trap)

The **legacy default stream** (stream 0, `cudaStreamLegacy`) implicitly
synchronizes with all other (non-non-blocking) streams:

```cpp
kernel<<<...>>>();                 // default stream
cudaMemcpyAsync(..., s1);          // waits for the default-stream kernel
```

This is why "I used streams but got no overlap." Two fixes:

1. Create streams with `cudaStreamNonBlocking`:
   ```cpp
   cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
   ```
2. Compile with per-thread default streams:
   ```sh
   nvcc -default-stream per-thread app.cu
   ```
   Then each host thread has its own implicit stream, and it no longer
   synchronizes with others.

Third-party libraries that use the default stream will still serialize with
your work; pass explicit streams to their APIs where supported.

## 7.3 Events

Events are lightweight markers used for timing and cross-stream ordering:

```cpp
cudaEvent_t start, stop, ev;
cudaEventCreate(&start);
cudaEventCreateWithFlags(&stop, cudaEventDefault);   // cudaEventBlockingSync for low CPU spin
cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);

cudaEventRecord(start, s1);
kernel<<<g, b, 0, s1>>>(...);
cudaEventRecord(stop, s1);

cudaEventSynchronize(stop);
float ms;
cudaEventElapsedTime(&ms, start, stop);
```

Cross-stream dependency without host synchronization:

```cpp
cudaEventRecord(ev, s1);          // after producer in s1
cudaStreamWaitEvent(s2, ev, 0);   // consumer in s2 waits
```

Timing notes:

- `cudaEventElapsedTime` has ~0.5 µs resolution; do not time single tiny
  kernels with it — batch iterations.
- Events add GPU-side overhead; `cudaEventDisableTiming` makes them cheaper
  when used only for ordering.
- `cudaEventQuery` polls without blocking; `cudaEventSynchronize` blocks.

## 7.4 Pinned memory and true asynchrony

`cudaMemcpyAsync` overlaps with compute **only if the host buffer is pinned**:

```cpp
float *h;
cudaMallocHost(&h, bytes);        // page-locked
cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, stream);
...
cudaFreeHost(h);
```

Why: the GPU's DMA engine needs physical addresses that will not be paged out.
For pageable memory, the driver copies into an internal pinned bounce buffer,
which serializes with the copy and burns CPU.

Pinned memory costs:

- It is not swappable, so pinning large amounts hurts the OS.
- Allocation is slow; allocate once, reuse.
- `cudaHostAllocWriteCombined` can speed up H2D writes but makes CPU reads
  very slow — only for write-only staging buffers.

Zero-copy (mapped) memory lets kernels read host RAM directly:

```cpp
cudaHostAlloc(&h, bytes, cudaHostAllocMapped);
void *d;
cudaHostGetDevicePointer(&d, h, 0);
kernel<<<...>>>(d);   // reads over PCIe at ~10–25 GB/s and ~µs latency
```

Good for small, rarely accessed data (config, flags); bad for streaming.

## 7.5 Overlap: the pipeline

Classic chunked pipeline with H2D, compute, D2H on three streams:

```cpp
const int chunks = 8;
size_t chunk_bytes = bytes / chunks;

for (int i = 0; i < chunks; ++i) {
    cudaMemcpyAsync(in_d + i * n / chunks, in_h + i * n / chunks,
                    chunk_bytes, cudaMemcpyHostToDevice, s_h2d);
    kernel<<<grid, block, 0, s_compute>>>(in_d + i * n / chunks,
                                          out_d + i * n / chunks, n / chunks);
    cudaMemcpyAsync(out_h + i * n / chunks, out_d + i * n / chunks,
                    chunk_bytes, cudaMemcpyDeviceToHost, s_d2h);
}
```

What actually overlaps depends on hardware:

- **Compute vs copy**: always possible if the copy engine is separate.
- **H2D vs D2H**: on many consumer GPUs both directions share one copy engine
  (`asyncEngineCount == 1`), so they serialize against each other.
- **Kernel vs kernel**: concurrent if resources allow and streams differ
  (Hyper-Q / hardware queues; `concurrentKernels` in device props).
- Use events to enforce the real dependencies; the loop above relies on stream
  ordering within each stream, which is why each stream's operations stay
  ordered.

Measure with Nsight Systems: you want to see copy and compute bands overlapping
in the timeline, not alternating.

## 7.6 Stream priorities

```cpp
int least, greatest;
cudaDeviceGetStreamPriorityRange(&least, &greatest);  // numerically lower = higher
cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, greatest);
```

Priority affects scheduling when resources contend; it is a hint, not a
guarantee, and preemption granularity is coarse (kernels are not preempted at
arbitrary points on consumer GPUs). Do not build correctness on priorities.

## 7.7 CUDA Graphs

For launch-bound workloads (many small kernels, inference loops, iterative
solvers), per-launch CPU overhead (a few µs each) dominates.

```cpp
cudaGraph_t graph;
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
for (int step = 0; step < steps; ++step)
    tiny_kernel<<<g, b, 0, stream>>>(...);
cudaStreamEndCapture(stream, &graph);

cudaGraphExec_t exec;
cudaGraphInstantiate(&exec, graph, 0);
cudaGraphLaunch(exec, stream);        // one submission replaces `steps` launches
```

Facts and caveats:

- Capture records the *dependency graph*, not the kernels' arguments by value
  — pointers are captured, so update them with `cudaGraphExecKernelNodeSetParams`
  if they change.
- `cudaGraphInstantiateFlagAutoFreeOnLaunch` and
  `cudaGraphInstantiateFlagUseNodePriority` control behavior.
- Conditional nodes (`cudaGraphAddConditionalNode`, 12.3+) allow data-dependent
  loops/if-branches inside a graph.
- **Device graph launch** (12.0+, sm_90+) lets a kernel launch a graph from the
  device, removing host round trips entirely.
- Graphs are not a magic speedup: if the GPU is the bottleneck, they only
  remove CPU gaps. Profile first.

## 7.8 Stream-ordered allocator and memory pools

`cudaMalloc`/`cudaFree` synchronize and are slow. For per-iteration scratch:

```cpp
cudaMemPool_t pool;
cudaDeviceGetDefaultMemPool(&pool, 0);
cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, bytes);

void *p;
cudaMallocAsync(&p, bytes, stream);    // ordered in the stream, cheap
kernel<<<..., stream>>>(p);
cudaFreeAsync(p, stream);              // freed when the stream reaches it
```

Properties:

- Allocations are stream-ordered; no global synchronization.
- Pools retain freed memory for reuse; tune the release threshold so VRAM is
  returned under pressure.
- Ideal for temporaries, graph capture, and libraries. Persistent buffers can
  still use `cudaMalloc`.

## 7.9 Multi-GPU

```cpp
int n;
cudaGetDeviceCount(&n);
for (int d = 0; d < n; ++d) {
    cudaSetDevice(d);
    cudaStreamCreate(&s[d]);
    // allocate per device, launch per device
}
cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, stream);
```

- `cudaSetDevice` switches the current context; all allocations/launches after
  it target that GPU.
- Peer access (`cudaDeviceCanAccessPeer` → `cudaDeviceEnablePeerAccess`) enables
  direct copy, but PCIe peer traffic is much slower than NVLink.
- Multi-GPU *synchronization* is host-side (events) or via NCCL collectives.
- On laptops with Optimus, only the discrete GPU is CUDA-capable; `nvidia-smi`
  shows one device.

For interprocess sharing (separate processes on one or more GPUs):
`cudaIpcGetMemHandle`/`cudaIpcOpenMemHandle` share device buffers; NCCL/RCCL
and MPI handle the communication layers.

## 7.10 Concurrency limits and the context

- All streams belong to the current CUDA context. A context is per device per
  process (primary context by default).
- Concurrent kernels are limited by SM resources; two kernels each wanting
  100% of the SMs will serialize.
- With WDDM, command submission is batched and the GPU is shared with the
  desktop; tiny kernels can have higher effective launch latency than on Linux.
- `cudaStreamSynchronize(s)` waits for one stream; `cudaDeviceSynchronize()`
  waits for everything.

## 7.11 Correctness checklist for async code

1. Every async copy's host buffer outlives the copy (no stack temporaries).
2. Pinned memory for true overlap.
3. Events for cross-stream dependencies; never rely on "it usually finishes
   first."
4. Check errors after synchronization, not just after launches.
5. Do not free/reuse device memory until the stream operations using it have
   completed (or use `cudaFreeAsync` ordering).
6. Default-stream semantics: prefer explicit streams or per-thread default.
7. Graph capture requires no unsupported calls inside (synchronizing APIs,
   legacy default stream, some allocators).

## 7.12 Takeaways

- Streams encode order; concurrency only happens across them.
- Pinned memory is the precondition for overlapping copies.
- One copy engine on consumer GPUs limits H2D/D2H overlap.
- Graphs attack launch overhead; pools attack allocation overhead.
- Measure the timeline with Nsight Systems, not intuition.
