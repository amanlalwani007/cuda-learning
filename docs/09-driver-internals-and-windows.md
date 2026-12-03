# 09 — Driver Internals and Windows/WDDM

> **Why this matters:** the difference between a kernel that runs and one that
> "randomly" resets your display, fails with `cudaErrorLaunchTimeout`, or runs
> 20% slower than on Linux is usually in this layer, not in your code.

## 9.1 The software stack

```
┌───────────────────────────────────────────────────────────────┐
│ Application                                                   │
│   CUDA Runtime API  (cudart, cudart64_*.dll)                  │
│     cudaMalloc, cudaMemcpy, <<<>>>, cudaDeviceSynchronize     │
├───────────────────────────────────────────────────────────────┤
│ CUDA Driver API  (nvcuda.dll / libcuda.so)                    │
│   cuInit, cuCtxCreate, cuMemAlloc, cuLaunchKernel             │
├───────────────────────────────────────────────────────────────┤
│ User-mode driver (UMD)  + NVML/NVAPI  (nvidia-smi)            │
│   command buffer construction, context management             │
├───────────────────────────────────────────────────────────────┤
│ Kernel-mode driver (KMD)                                      │
│   Windows: nvlddmkm.sys      Linux: nvidia.ko                 │
│   GPU scheduling, memory management, DMA, interrupts, faults  │
├───────────────────────────────────────────────────────────────┤
│ GPU: GigaThread front end, SMs, copy engines, MMU, display     │
│   + GSP firmware (on Turing+) running on an embedded RISC-V   │
└───────────────────────────────────────────────────────────────┘
```

The runtime API is a convenience layer over the driver API. They share objects:
a `cudaStream_t` is a `CUstream`, a `cudaEvent_t` is a `CUevent`, and a device
pointer is a `CUdeviceptr`. Mixing them is legal and sometimes necessary (e.g.,
VMM APIs have no runtime equivalent).

`nvidia-smi` talks to NVML, which queries the KMD; it does not require a CUDA
context and works even when no application is running.

## 9.2 Contexts

A **CUDA context** is the GPU state for a process:

- the GPU virtual address space,
- loaded modules (cubin/fatbin) and their globals/constants,
- streams, events, and allocations,
- JIT cache mappings, error state.

Facts:

- Each device has one **primary context** per process, created lazily on first
  use (CUDA 12 can defer further with lazy context creation).
- `cudaSetDevice` switches the current context; all subsequent API calls use
  it.
- `cudaDeviceReset` destroys the primary context (and all allocations).
- Context creation costs time and memory; avoid creating/destroying in loops.
- The driver API lets you create multiple contexts (`cuCtxCreate`) for
  isolation, but they cannot share allocations without IPC/VMM tricks, and
  context switching on WDDM is expensive.

**Modules** are loaded from the fatbin. Since CUDA 11.7, kernels may be loaded
lazily on first use (reducing startup time and memory); `cudaFuncGetAttributes`
or a first launch triggers loading.

## 9.3 The launch path, step by step

1. Host calls `kernel<<<grid, block, smem, stream>>>(args)`, which becomes
   `cudaLaunchKernel` (runtime) → `cuLaunchKernel` (driver).
2. The driver validates the grid/block/shared memory and the function handle,
   packs the kernel parameters into a small buffer, and appends a launch
   command to the stream's **pushbuffer** (host-visible, usually pinned).
3. The CPU writes a **doorbell** (a register write through BAR) to tell the GPU
   front end there is new work.
4. The GPU's front end (GigaThread engine) reads the channel's command stream
   (GPFIFO entries reference pushbuffers), decodes the launch, and dispatches
   **CTAs** to SMs that have free warp slots, registers, and shared memory.
5. Each CTA is allocated resources; its warps are assigned to the four SM
   sub-partitions (round-robin by warp ID), and become eligible for issue.
6. Warps execute; when a CTA finishes, its resources are freed and another CTA
   may be dispatched (from the same or another kernel, subject to scheduling).
7. Completion is signalled via interrupts; `cudaStreamSynchronize` waits on the
   stream's completion fence.

Implications:

- Launch latency is a few µs (more on WDDM); throughput of tiny kernels is
  CPU-bound, which is what CUDA Graphs fix.
- CTA dispatch order is undefined; do not encode dependencies in it.
- A kernel's blocks may run on any SM; data locality between blocks is not
  guaranteed.

## 9.4 GPU scheduling and preemption

- Each SM runs multiple CTAs concurrently, subject to resources.
- **Compute preemption** (Pascal+) lets the driver preempt a running kernel at
  instruction boundaries to switch contexts or service the display. It is not
  free, and latency is not bounded in the way an OS thread's is.
- On WDDM, the OS video scheduler owns submission: the KMD submits to the
  Windows GPU scheduler, which arbitrates between processes and the compositor.
  Fairness and latency differ from Linux's direct submission.
- **Hardware-accelerated GPU scheduling (HAGS)** moves some scheduling into
  the GPU; it changes latency characteristics, not correctness.

## 9.5 WDDM, TCC, and the display watchdog

| | WDDM | TCC |
|---|---|---|
| Typical hardware | GeForce, Quadro (default) | Tesla/data-center |
| Display | GPU can drive the desktop | No display output |
| Memory manager | OS (VidMm) owns residency/eviction | Driver owns more directly |
| Watchdog | TDR applies | No display TDR |
| CUDA behavior | shared with desktop, batched submission | dedicated, lower latency |

**TDR (Timeout Detection and Recovery)**: if a GPU command does not complete
within ~2 seconds (default `TdrDelay`), Windows resets the display driver. Your
CUDA context is destroyed and the call returns `cudaErrorLaunchTimeout` (or the
process crashes).

This is why a correct, long-running kernel can "fail" on a laptop:

- a single kernel doing 10 seconds of work will trip TDR,
- a debugger breakpoint inside a kernel can trip TDR,
- a spin-wait deadlock certainly trips it.

Mitigations:

- Split long work into chunks (< ~1 s each) and check progress between launches.
- Use a smaller problem per launch; stream chunks.
- For experiments, `TdrDelay`/`TdrDdiDelay` can be raised in the registry
  (`HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers`), but this weakens
  the OS's recovery and requires a reboot. Never rely on it in shipped code.
- Use TCC on supported data-center GPUs for long kernels.

Note: raising TDR does not make the GPU faster; it only changes when the OS
gives up.

## 9.6 Video memory management on Windows

- The OS (VidMm) manages **residency**: which allocations are in VRAM vs paged
  out to system RAM.
- Under VRAM pressure, allocations are evicted, and the next access faults them
  back — massive latency spikes.
- `cudaMemGetInfo` reports free/total *within the process's budget* (WDDM
  budgets account for other processes and the desktop), so "free" can be lower
  than the physical VRAM.
- WDDM may also limit the maximum allocation size per process.
- Managed memory (`cudaMallocManaged`) uses the same underlying mechanism with
  fault-driven migration; on Windows the concurrency rules are stricter than
  on Linux (avoid simultaneous host/device access).

Symptoms of VRAM pressure: bandwidth collapse, `nvidia-smi` showing near-full
memory, `cudaErrorMemoryAllocation` on allocation, or eviction-related stalls
visible in Nsight Systems.

## 9.7 GSP firmware

Turing and later GPUs run a **GPU System Processor** (embedded RISC-V) with
firmware that handles initialization, scheduling support, and some memory
management. The host driver coordinates with it; this is why driver version
compatibility is not just about the kernel module. `nvidia-smi -q` may report
GSP firmware version. Bugs here manifest as Xid events and driver resets, not
as CUDA API errors.

## 9.8 The error model

| Layer | Failure | Reported as |
|---|---|---|
| Launch validation | bad dims, smem, symbol | `cudaErrorInvalidConfiguration`, `cudaErrorInvalidValue` from `cudaGetLastError` |
| Kernel execution | illegal address, misaligned, trap | sticky error after sync (`cudaErrorIllegalAddress`, `cudaErrorMisalignedAddress`) |
| Async copy | bad pointer/stream | error on the stream's next sync or query |
| Driver/GPU | Xid, reset, ECC | event log (Windows) / dmesg (Linux), `nvidia-smi -q` |
| Watchdog | TDR | `cudaErrorLaunchTimeout`, context lost |

Key properties:

- Errors are **sticky per context**: after an illegal access, every subsequent
  CUDA call in that context fails with the same error until the context is
  destroyed. You cannot "clear" it.
- `cudaGetLastError` is per-host-thread and clears the stored error;
  `cudaPeekAtLastError` does not clear.
- Kernel launch errors are reported asynchronously; only a sync (or a
  dependent API call) reveals execution errors.
- A crashed context means all allocations/streams are invalid; the process
  should exit or recreate the context.

## 9.9 Xid events (what to look for)

Xid codes appear in the Windows System event log (source `nvlddmkm`) or
`dmesg` on Linux:

| Xid | Meaning |
|---|---|
| 13 | graphics engine exception (often a kernel fault) |
| 31 | MMU fault (bad GPU virtual address) |
| 43 | GPU stopped processing (reset) |
| 48 | double-bit ECC error |
| 62 | internal micro-controller halt |
| 79 | GPU has fallen off the bus (hardware/power) |
| 92/94 | power/thermal related |
| 109 | context switch timeout |

An Xid during a long kernel + TDR is the classic "my laptop crashed" story.
Check `nvidia-smi -q` and Event Viewer after any unexplained reset.

## 9.10 WSL2 and containers

**WSL2**:

- CUDA runs inside the Linux distro via a paravirtualized GPU device
  (`/dev/dxg`) provided by the Windows driver; there is no NVIDIA kernel module
  inside WSL.
- Tooling (`nvcc`, `ncu`, `cuda-gdb`) works well; the Windows driver must be
  recent enough.
- Overhead: copies and synchronization can be slower; some profiling features
  and unified-memory behaviors differ.
- `nvidia-smi` works inside WSL and reports the Windows driver version.

**Containers**:

- The NVIDIA Container Toolkit injects `/dev/nvidia*` and driver libraries; the
  image ships the CUDA runtime/toolkit, never the kernel driver.
- `--gpus all` (Docker) or the equivalent runtime flag is required.
- MIG devices can be exposed individually; peer access between containers is
  restricted by the driver.

## 9.11 Security and isolation

- CUDA contexts are not a security boundary on GeForce: two processes sharing
  a GPU share the same hardware, and side channels/time-slicing exist.
- **MPS** (Multi-Process Service, Linux) allows processes to share an SM
  concurrently; it improves utilization but weakens isolation.
- **MIG** provides hardware partitioning (dedicated SMs, memory, L2 slices) and
  is the strong isolation mechanism on supported data-center GPUs.
- Profiling (`ncu`, `nsys`) usually requires elevated privileges; on Windows,
  admin is typically required.
- Do not run untrusted CUDA code on a GPU you depend on; a bad kernel can hang
  the device (TDR) or trigger Xid resets.

## 9.12 Diagnostics toolkit

```sh
nvidia-smi                              # driver, GPU, memory, processes
nvidia-smi -q -d PERFORMANCE,CLOCK      # throttle reasons, clocks
nvidia-smi --query-gpu=... --format=csv
nvidia-smi -q -d ECC                    # ECC status
nvidia-smi topo -m                      # NVLink/PCIe topology
deviceQuery (CUDA samples)              # all device properties
compute-sanitizer ./app                 # memory/race checks
ncu ./app; nsys profile ./app           # performance
```

Windows Event Viewer → Windows Logs → System, filter source `nvlddmkm` for
Xid/driver events. Task Manager → Performance → GPU shows utilization and
shared memory.

## 9.13 Takeaways

1. Runtime → driver → UMD → KMD → GPU; each layer has its own failure modes.
2. Contexts own everything; sticky errors poison them.
3. Launches are asynchronous commands with µs-scale overhead.
4. WDDM means sharing, batching, and TDR — long kernels can be killed.
5. VRAM pressure causes eviction, not just allocation failure.
6. Xid events are the ground truth for hardware/driver problems.
