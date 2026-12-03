# 12 — Cheat Sheet, Limits, and Glossary

## 12.1 Kernel launch

```cpp
dim3 block(256);                          // multiple of 32, ≤1024 threads
dim3 grid((n + block.x - 1) / block.x);   // natural grid
kernel<<<grid, block, smem_bytes, stream>>>(args...);

// grid-stride idiom
for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
     i += blockDim.x * gridDim.x)
```

```cpp
cudaGetLastError();          // launch config errors (clears)
cudaPeekAtLastError();       // launch config errors (does not clear)
cudaDeviceSynchronize();     // kernel execution errors
cudaStreamSynchronize(s);
```

## 12.2 Device queries

```cpp
cudaDeviceProp p;
cudaGetDeviceProperties(&p, 0);

p.name; p.major; p.minor;
p.multiProcessorCount;
p.maxThreadsPerBlock;
p.maxThreadsPerMultiProcessor;
p.regsPerMultiprocessor;
p.sharedMemPerMultiprocessor;
p.sharedMemPerBlock; p.sharedMemPerBlockOptin;
p.warpSize;
p.l2CacheSize;
p.memoryBusWidth; p.memoryClockRate;
p.asyncEngineCount;
p.concurrentKernels;
p.unifiedAddressing; p.managedMemory;
```

## 12.3 Occupancy

```cpp
int blocks_per_sm;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, block, smem);
int warps = blocks_per_sm * block / 32;

int min_grid, best_block;
cudaOccupancyMaxPotentialBlockSize(&min_grid, &best_block, kernel, smem, 0);

cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
```

## 12.4 Memory

```cpp
cudaMalloc(&d, bytes);  cudaFree(d);
cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
cudaMemcpyAsync(dst, src, bytes, kind, stream);

cudaMallocHost(&h, bytes);   // pinned
cudaFreeHost(h);
cudaHostAlloc(&h, bytes, cudaHostAllocMapped);
cudaHostGetDevicePointer(&d, h, 0);

cudaMallocManaged(&u, bytes);
cudaMemPrefetchAsync(u, bytes, device, stream);
cudaMemAdvise(u, bytes, cudaMemAdviseSetReadMostly, device);

cudaMallocAsync(&p, bytes, stream);  cudaFreeAsync(p, stream);
cudaMemGetInfo(&free, &total);
```

## 12.5 Streams and events

```cpp
cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
cudaStreamDestroy(s);
cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, greatest_priority);

cudaEventCreate(&e);  cudaEventRecord(e, s);
cudaStreamWaitEvent(s2, e, 0);
cudaEventSynchronize(e);  cudaEventElapsedTime(&ms, e0, e1);
cudaEventDestroy(e);
```

## 12.6 Atomics and warp intrinsics

```cpp
atomicAdd(&x, v); atomicCAS(&x, cmp, val);
atomicExch, atomicMin, atomicMax, atomicAnd, atomicOr, atomicXor;

__shfl_sync(mask, value, src_lane);
__shfl_down_sync(mask, value, delta);
__shfl_up_sync(mask, value, delta);
__ballot_sync(mask, pred);  __any_sync(mask, pred);  __all_sync(mask, pred);
__syncwarp(mask);
```

## 12.7 Synchronization

```cpp
__syncthreads();              // block barrier, uniform
__threadfence_block();
__threadfence();              // device scope
__threadfence_system();       // system scope

cuda::atomic<int, cuda::thread_scope_device> flag{0};
flag.store(1, cuda::memory_order_release);
flag.load(cuda::memory_order_acquire);

cuda::barrier<cuda::thread_scope_block> bar;
```

## 12.8 Math and precision

```cpp
__fmaf_rn(a, b, c);  __fadd_rn(a, b);  __frcp_rn(x);
__expf(x);  __logf(x);  __sinf(x);  __powf(x, y);   // approximate
__double2int_rn(x);  __float2half(x);
```

Compile flags: `--fmad=true|false`, `--prec-div=true|false`,
`--prec-sqrt=true|false`, `-ftz=true|false`, `--use_fast_math`.

## 12.9 Key formulas

```
global thread id   = blockIdx * blockDim + threadIdx   (1D)
wave size          = blocks_per_sm × SMs
occupancy          = resident_warps / (max_threads_per_sm / 32)
register limit     = regs_per_sm / regs_per_thread
smem limit         = smem_per_sm / smem_per_block
Little's law       = bytes_in_flight ≈ bandwidth × latency
arithmetic inten.  = FLOPs / bytes
roofline           = min(peak_flops, AI × peak_bandwidth)
bandwidth (GDDR)   ≈ 2 × clock × bus_bits / 8
sectors per warp   = ceil(unique_32B_sectors_touched)
```

## 12.10 Limits (verify with `cudaDeviceProp`)

| Limit | Typical value |
|---|---|
| Threads per block | 1024 |
| Warp size | 32 |
| Threads per SM | 1536 (Ada/Ampere consumer), 2048 (A100/H100) |
| Registers per SM | 65536 (32-bit) |
| Registers per thread | 255 |
| Shared memory per block | 48 KB default; up to 100–227 KB opt-in |
| Shared memory per SM | 100 KB (Ada), 164 KB (A100), 228 KB (H100) |
| Max blocks per SM | 16–32 |
| Grid dimensions | x ≤ 2³¹−1, y/z ≤ 65535 |
| Constant memory per module | 64 KB |

## 12.11 Performance decision tree

```
Kernel too slow?
├─ Profile: SM% and memory% of peak (Speed of Light)
├─ Memory-bound?
│   ├─ Achieved bandwidth low → check coalescing, sectors/request, alignment
│   ├─ Hit rates low → tiling / L2 reuse / prefetch
│   └─ Bytes moved high → fuse kernels, vectorize, reduce precision
├─ Compute-bound?
│   ├─ Instruction count high → vectorize, FMA, fewer integer ops
│   ├─ Dependency stalls → unroll, ILP, reorder
│   └─ Unit saturation → use tensor cores / faster math path
├─ Neither near peak?
│   ├─ Long scoreboard → more parallelism (occupancy/ILP)
│   ├─ Barrier stalls → fewer syncs, more blocks
│   ├─ Launch-bound → CUDA graphs, fuse kernels
│   └─ Tail effects → better grid sizing
└─ Verify: correctness tests + sanitizer after every change
```

## 12.12 Common compile flags

```sh
-arch=sm_89 | -arch=native
-O3
-lineinfo
-G                       # device debug (slow)
-Xptxas -v               # register/smem/spill report
-maxrregcount=N
--use_fast_math
-rdc=true                # relocatable device code
-default-stream per-thread
-Xcompiler "/W4"         # MSVC warnings
```

## 12.13 Debug and diagnostics

```sh
compute-sanitizer --tool memcheck ./app
compute-sanitizer --tool racecheck ./app
compute-sanitizer --tool initcheck ./app
compute-sanitizer --tool synccheck ./app

ncu --set full ./app
ncu --section SpeedOfLight ./app
nsys profile -o trace ./app

cuobjdump -sass ./app
cuobjdump -res-usage ./app
nvdisasm app.cubin

nvidia-smi -q
nvidia-smi --query-gpu=name,memory.used,utilization.gpu,clocks.sm --format=csv
```

## 12.14 Glossary

| Term | Definition |
|---|---|
| **SM** | Streaming Multiprocessor: the GPU's execution core complex |
| **CTA** | Cooperative Thread Array; CUDA block |
| **Warp** | 32 threads issued together |
| **SIMT** | Single Instruction, Multiple Thread execution model |
| **Occupancy** | Resident warps ÷ max warps per SM |
| **Coalescing** | Mapping warp lanes to contiguous addresses to minimize sectors |
| **Bank conflict** | Two lanes hitting different addresses in the same shared-memory bank |
| **Register spill** | Compiler moving values to local (global) memory |
| **Arithmetic intensity** | FLOPs per byte moved; roofline's x-axis |
| **Latency hiding** | Overlapping stalls with other warps/instructions |
| **WDDM** | Windows Display Driver Model; OS-managed GPU scheduling |
| **TCC** | Tesla Compute Cluster mode; dedicated compute GPU on Windows |
| **TDR** | Windows Timeout Detection and Recovery; resets hung GPUs |
| **Xid** | NVIDIA driver error code reported to the OS log |
| **UVM / HMM** | Unified/heterogeneous memory management; fault-driven migration |
| **BAR / ReBAR** | PCIe aperture into VRAM; resizable variant exposes all VRAM |
| **MIG** | Multi-Instance GPU; hardware partitioning on data-center GPUs |
| **GSP** | GPU System Processor; firmware core on Turing+ |
| **PTX / SASS** | Virtual ISA / real machine ISA of NVIDIA GPUs |
| **Fatbin** | Container of cubins + PTX embedded in the host binary |
| **Pinned memory** | Page-locked host memory usable by DMA |
| **Stream** | Ordered queue of GPU work |
| **CUDA Graph** | Captured DAG of work, replayed with one launch |
| **CUB / CUTLASS / Thrust** | NVIDIA libraries for primitives, GEMM, and parallel algorithms |

## 12.15 Reading list

- *Programming Massively Parallel Processors* — Kirk, Hwu, El Hajj.
- *CUDA C++ Programming Guide* and *Best Practices Guide* (NVIDIA docs).
- *PTX ISA Reference* and *SASS* reverse-engineering notes (e.g., `nvdisasm`).
- CUTLASS documentation (tiling, swizzling, TMA pipelines).
- Nsight Compute / Nsight Systems user guides.
- GPU architecture whitepapers: Ampere, Ada, Hopper, Blackwell.
- *Computer Architecture: A Quantitative Approach* — Hennessy & Patterson
  (memory hierarchy and parallelism foundations).
