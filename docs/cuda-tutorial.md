# CUDA & GPU System Internals — A Complete Tutorial

A ground-up tour of how NVIDIA GPUs execute code, how CUDA maps onto that
hardware, and what actually happens between `kernel<<<...>>>()` and the SMs.
Everything here is version-agnostic for modern CUDA (11–13) and focused on
the realities of a Windows/WDDM laptop GPU, while noting where data-center
behavior differs.

**Contents**

1. [The machine underneath](#1-the-machine-underneath)
2. [The CUDA programming model](#2-the-cuda-programming-model)
3. [The memory model](#3-the-memory-model)
4. [Synchronization and communication](#4-synchronization-and-communication)
5. [Core patterns, with full code](#5-core-patterns-with-full-code)
6. [Streams, asynchrony, concurrency](#6-streams-asynchrony-concurrency)
7. [Performance engineering](#7-performance-engineering)
8. [System internals](#8-system-internals)
9. [Debugging and correctness](#9-debugging-and-correctness)
10. [Cheat sheet](#10-cheat-sheet)
11. [Further reading](#11-further-reading)

---

## 1. The machine underneath

### 1.1 CPU vs GPU: latency vs throughput

A CPU is built to make *one* instruction stream finish as fast as possible:
large caches, out-of-order execution, branch prediction, a handful of wide
cores. A GPU is built to make *enormous numbers of simple operations* finish
per second: thousands of narrow threads, small caches, little branch
prediction, and a scheduler whose only job is to keep the execution units fed.

The consequence is the central rule of GPU programming:

> A GPU hides latency with parallelism, not with caches.

If a warp of 32 threads waits ~500 cycles for a global memory load, the SM
does not stall — it switches to another resident warp. You need enough
independent work in flight to cover memory latency. That is what "occupancy"
and "instruction-level parallelism" are really about.

### 1.2 Anatomy of a GPU

Modern NVIDIA GPUs are organized hierarchically:

```
GPU
├── GPC (Graphics Processing Cluster) × N
│   ├── TPC (Texture Processing Cluster)
│   │   └── SM (Streaming Multiprocessor)   ← the unit that runs your threads
│   ├── ...
├── L2 cache (shared by all SMs, tens of MB)
├── Memory controllers → HBM / GDDR
└── Host interface (PCIe / NVLink)
```

An SM is where kernels execute. A representative SM (Ampere/Ada class)
contains:

| Resource | Typical size |
|---|---|
| CUDA cores (FP32 ALUs) | 128 (4 partitions × 32) |
| Warp schedulers | 4 |
| Register file | 65,536 × 32-bit registers |
| Shared memory / L1 | 128–256 KB combined (configurable split) |
| Max resident threads | 1,536 (Ada/Ampere consumer), 2,048 (data-center) |
| Max resident blocks | 16–32 |
| Tensor cores | 4 (one per partition) |

Always query rather than assume:

```cpp
cudaDeviceProp p;
cudaGetDeviceProperties(&p, 0);
printf("%s: sm_%d%d, %d SMs, %d threads/SM, %zu KB smem/SM, %d regs/SM\n",
       p.name, p.major, p.minor, p.multiProcessorCount,
       p.maxThreadsPerMultiProcessor, p.sharedMemPerMultiprocessor / 1024,
       p.regsPerMultiprocessor);
```

On an RTX 4050 Laptop this prints `sm_89` (Ada), 20 SMs, 1,536 threads/SM,
100 KB shared memory/SM, 65,536 registers/SM.

### 1.3 The memory hierarchy at a glance

From fastest/smallest to slowest/largest:

| Level | Scope | Size | Latency (cycles) | Bandwidth |
|---|---|---|---|---|
| Registers | thread | 255 max/thread | ~0 | highest |
| Shared memory | block | up to ~100 KB/SM | ~20–30 | ~19 TB/s aggregate |
| L1 / texture | SM | ~128–256 KB | ~30–40 | high |
| L2 | GPU | 24–96 MB | ~200 | ~several TB/s |
| Global (VRAM) | GPU | GBs | ~400–800 | ~200–1000 GB/s |
| Host RAM over PCIe | system | GBs | ~µs | 8–64 GB/s |

The single most important performance fact: **global memory is ~100× slower
than arithmetic, and PCIe is ~100× slower than VRAM.** Kernels that move data
well are fast; kernels that move data badly are slow no matter how clever the
math is.

### 1.4 From source to SASS

`nvcc` is a driver, not a compiler. A `.cu` file is split:

```
hello.cu
├── host code  ──► host C++ compiler (MSVC / gcc) ──► .obj/.o
└── device code ─► cicc (NVVM, LLVM-based) ──► PTX (virtual ISA)
                                            └─► ptxas ──► SASS (real ISA)
                                                        └─► cubin (ELF)
```

Both halves are embedded into the executable as a **fatbinary**. At runtime
the CUDA driver:

1. Loads the fatbin from the host image.
2. Picks the cubin matching the GPU's compute capability (e.g. `sm_89`).
3. If no cubin matches, JIT-compiles the embedded PTX for the actual GPU.

Useful flags:

```sh
nvcc -arch=sm_89 hello.cu          # target Ada explicitly
nvcc -arch=native hello.cu         # target the local GPU (CUDA ≥ 11.5)
nvcc -gencode arch=compute_89,code=sm_89 \
     -gencode arch=compute_89,code=compute_89  # SASS + PTX fallback
nvcc -lineinfo hello.cu            # profiler/debugger line mapping
nvcc -G -g hello.cu                # full device debug build (slow)
```

Inspect the generated code:

```sh
cuobjdump -sass ./hello            # disassemble SASS
cuobjdump -ptx  ./hello            # embedded PTX
nvdisasm -c ./hello.cubin          # if you extracted the cubin
```

PTX is forward-compatible (JIT-able); SASS is specific to a compute
capability. Shipping PTX costs binary size and first-run JIT time but keeps
old binaries usable on new GPUs.

---

## 2. The CUDA programming model

### 2.1 Host and device

The CPU is the **host**, the GPU is the **device**. They have separate memory
spaces (with caveats in §3.5). A CUDA program is a sequence of host code and
*kernel launches*:

```cpp
// host
float *d; cudaMalloc(&d, n * sizeof(float));
my_kernel<<<grid, block>>>(d, n);   // asynchronous launch
cudaDeviceSynchronize();           // wait for completion
cudaFree(d);
```

The launch is *asynchronous*: the host returns immediately and the work is
queued on a stream. Errors from the kernel body surface later — this is the
number-one source of confusing CUDA bugs (see §2.5).

### 2.2 Grids, blocks, threads, warps

```
Grid
├── Block 0 ── threads 0..255
├── Block 1 ── threads 0..255
└── ...
```

- A **thread** is one logical execution of the kernel.
- A **block** (CTA — cooperative thread array) is a group of threads that are
  guaranteed to be co-resident on one SM and can share memory and barriers.
- A **grid** is all blocks of one launch. Blocks are independent and may run
  in any order, on any SM, concurrently or not at all.
- A **warp** is 32 threads that execute together in lockstep-ish fashion on
  one SM partition. Warp size is 32 on all current NVIDIA GPUs.

Rules and limits:

- `blockDim.x * blockDim.y * blockDim.z ≤ 1024` threads per block.
- Threads in different blocks **cannot** synchronize or share memory.
- Blocks are scheduled in units of warps; a block of 1 thread still consumes
  a warp slot (and limits occupancy!).

The SIMT (single instruction, multiple thread) model means the hardware
executes one instruction for a whole warp; divergent branches cause the warp
to execute both sides serially with masking. Divergence is cheap if rare and
expensive if it is the norm.

### 2.3 Indexing

```cpp
int tid  = blockIdx.x * blockDim.x + threadIdx.x;   // 1D
int tid2 = threadIdx.y * blockDim.x + threadIdx.x;  // within block, 2D
```

For 2D problems, remember CUDA's coordinate order: `x` is the fastest-varying
dimension, and it is also the dimension along which consecutive threads should
touch consecutive memory for coalescing.

**Always use a grid-stride loop** for data-parallel code. It makes the kernel
correct for any launch size and lets you tune the grid independently of `n`:

```cpp
__global__ void scale(float *x, int n, float a) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += blockDim.x * gridDim.x) {
        x[i] *= a;
    }
}
```

### 2.4 First kernel, with proper error handling

```cpp
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err_ = (call);                                         \
        if (err_ != cudaSuccess) {                                         \
            fprintf(stderr, "%s:%d: %s -> %s\n", __FILE__, __LINE__,       \
                    #call, cudaGetErrorString(err_));                      \
            exit(EXIT_FAILURE);                                            \
        }                                                                  \
    } while (0)

__global__ void add(const float *a, const float *b, float *c, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    const int n = 1 << 20;
    const size_t bytes = n * sizeof(float);

    float *h_a = (float *)malloc(bytes);
    float *h_b = (float *)malloc(bytes);
    float *h_c = (float *)malloc(bytes);
    for (int i = 0; i < n; ++i) { h_a[i] = i; h_b[i] = 2 * i; }

    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    int block = 256;
    int grid  = (n + block - 1) / block;
    add<<<grid, block>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());        // launch configuration errors
    CUDA_CHECK(cudaDeviceSynchronize());   // execution errors

    CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
    printf("c[12345] = %f (expected %f)\n", h_c[12345], h_a[12345] + h_b[12345]);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    free(h_a); free(h_b); free(h_c);
}
```

### 2.5 The asynchronous error model

CUDA API calls return `cudaError_t`, but kernel execution is asynchronous:

| Call | Catches |
|---|---|
| `cudaGetLastError()` right after a launch | invalid grid/block dims, too much smem, bad symbol |
| `cudaDeviceSynchronize()` | illegal address, misaligned access, assertion, trap |
| `cudaStreamSynchronize(s)` | same, for one stream |

A failing kernel leaves the *sticky* error latched: every later CUDA call in
that context fails with the same error. You cannot recover by ignoring it. Use
the `CUDA_CHECK` macro everywhere and synchronize at least at coarse
checkpoints in development.

> **Rule of thumb:** if a CUDA program "randomly crashes later," the real bug
> happened in an earlier kernel and was never checked.

---

## 3. The memory model

### 3.1 Global memory and coalescing

Global memory is high-latency, high-bandwidth DRAM. The hardware moves it in
**32-byte sectors**. A warp's load/store is split into transactions based on
which sectors the 32 threads touch:

- 32 consecutive `float`s (128 bytes) → 4 sectors → 1 fully utilized
  transaction per 128 B cache line. **Coalesced.**
- Thread `t` reads `x[t * 32]` (stride 32) → 32 different sectors/cache lines →
  up to 32 transactions. **Uncoalesced**, ~32× more traffic than needed.

Golden rules:

1. Consecutive threads → consecutive addresses.
2. Prefer `x[threadIdx.x]` over `x[threadIdx.x * stride]`.
3. Structure-of-arrays usually beats array-of-structs on the GPU:
   `soa.x[i], soa.y[i]` is coalesced; `aos[i].x, aos[i].y` is not (unless you
   vector-load whole structs).
4. Use vector types (`float2`, `float4`) for 8/16-byte accesses when it
   reduces instruction count:

```cpp
__global__ void add4(const float4 *a, const float4 *b, float4 *c, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 va = a[i], vb = b[i];
        c[i] = make_float4(va.x + vb.x, va.y + vb.y,
                           va.z + vb.z, va.w + vb.w);
    }
}
```

L2 is the last chance saloon: it caches global accesses, so *neighborhood*
reuse (e.g. stencil halos, tiled matrices) is still valuable even when
accesses are not perfectly coalesced. But do not rely on L2 to fix a bad
access pattern.

### 3.2 Shared memory and bank conflicts

Shared memory is a software-managed, per-block scratchpad. It is fast
(~20–30 cycles) and explicitly reused, which is why tiling is the basic GPU
optimization.

It is divided into 32 **banks** of 4 bytes each (configurable on some
architectures to 8-byte mode). Each bank can service one address per cycle.
If two threads in a warp access different addresses in the same bank, the
access **serializes** — a bank conflict.

```cpp
__shared__ float tile[32][32];        // row-major
// Thread t reads tile[t][k]: address = t*32 + k → bank = (t*32 + k) % 32 = k
// All 32 threads hit the same bank k → 32-way conflict.

__shared__ float tile[32][33];        // pad the row
// bank = (t*33 + k) % 32 = (t + k) % 32 → all distinct for fixed k. No conflict.
```

Rules:

- Stride 1 (consecutive threads access consecutive `float`s) → conflict-free.
- Stride 32 (or any multiple of 32) → worst case.
- Accessing the *same* address (broadcast) is free, not a conflict.
- `__shared__` arrays are per-block and uninitialized; initialize before use.

Since CUDA 9 / Volta:

- `__syncthreads()` synchronizes shared memory and global memory visibility
  within a block.
- Shared memory can be declared dynamic: `extern __shared__ float s[];` and
  sized at launch: `kernel<<<g, b, bytes>>>()`, which lets you reuse one SM
  allocation across kernel phases.

### 3.3 Registers and occupancy

Registers are per-thread and the fastest storage. The compiler allocates them;
you influence it with `-maxrregcount=N` or `__launch_bounds__(maxThreads,
minBlocks)`.

More registers per thread → fewer resident threads (lower occupancy). The SM
has 65,536 registers, so with 64 registers/thread you can host at most 1,024
threads (32 warps):

```
max_threads = min(smem_limit, reg_limit, block_limit, 1536 or 2048)
reg_limit   = 65536 / regs_per_thread
```

Local arrays that cannot be indexed at compile time spill to **local memory**,
which actually lives in global memory (L1/L2 cached). A spilled reduction
array can quietly destroy performance; check `ptxas -v` output:

```sh
nvcc -Xptxas -v -arch=sm_89 kernel.cu
# ptxxas info: Used 40 registers, 5120 bytes smem, 0 bytes spill stores
```

### 3.4 Constant, texture, and read-only memory

| Space | Declaration | Behavior |
|---|---|---|
| Constant | `__constant__ float c[...]` | cached in constant cache; **warp-wide broadcast is free**, divergent indices serialize |
| Read-only | `const float * __restrict__` + `__ldg(&p[i])` | goes through the read-only/texture path; useful when data is read-only and aliasing is ruled out |
| Texture | `cudaTextureObject_t` | hardware interpolation, clamping, normalized coords; niche for compute |
| Local | automatic arrays | per-thread, spills to global; avoid in hot loops |

Constant memory is limited to 64 KB total per module and is written from the
host with `cudaMemcpyToSymbol`. It shines for filter weights and coefficients
that every thread reads.

### 3.5 Unified memory and page migration

`cudaMallocManaged` returns a pointer valid on both host and device. The
driver migrates pages on demand between host RAM and VRAM via the GPU's page
fault machinery (HMM / `cudaMemAdvise`):

```cpp
float *u;
cudaMallocManaged(&u, bytes);
init_on_cpu(u, n);
kernel<<<grid, block>>>(u, n);   // faults pages onto the GPU as needed
cudaDeviceSynchronize();
read_on_cpu(u);                  // faults them back
```

Pros: simple code, supports oversubscription (data larger than VRAM).
Cons: page-fault storms and migration are expensive; performance is hard to
predict. Prefetch when you know the access pattern:

```cpp
cudaMemPrefetchAsync(u, bytes, device_id, stream);
cudaMemAdvise(u, bytes, cudaMemAdviseSetReadMostly, device_id);
```

On Windows with WDDM the implementation details differ from Linux (faulting is
coarser, and concurrent access from host and device is restricted), so measure
rather than assume. For maximum performance on a discrete GPU, explicit
`cudaMalloc` + copies remain the gold standard.

---

## 4. Synchronization and communication

### 4.1 Barriers

```cpp
__syncthreads();     // block-wide barrier + memory fence, all threads must reach it
__syncwarp();        // warp-level; needed with independent thread scheduling
```

`__syncthreads()` inside divergent code is undefined unless *all* threads
reach the same barrier. Classic bug:

```cpp
if (threadIdx.x < 16) {
    s[tid] = ...;
    __syncthreads();          // deadlock risk / UB: only half the block arrives
}
```

### 4.2 Atomics

Atomics provide read-modify-write without races. They are implemented in L2:

```cpp
atomicAdd(&counter, 1);                 // int/unsigned/float/double (sm_60+ for double)
atomicAdd(&sum, value);
atomicCAS(&lock, 0, 1);                 // compare-and-swap, used to build mutexes
atomicMax, atomicMin, atomicExch, atomicAnd, atomicOr, atomicXor
```

Performance notes:

- Contended atomics on one address serialize. If every thread increments the
  same counter, throughput collapses.
- Aggregate in shared memory or per-warp first:
  `atomicAdd(&s[threadIdx.x / 32], v)` then reduce 32 values.
- `atomicAdd(float*)` has been native since sm_20; older tricks with CAS are
  obsolete.

### 4.3 Warp shuffle

Warp primitives exchange registers without shared memory:

```cpp
unsigned mask = 0xffffffffu;
float v = __shfl_down_sync(mask, value, offset);   // value from lane+offset
float b = __shfl_sync(mask, value, srcLane);       // value from lane srcLane
int   any = __any_sync(mask, pred);
int   all = __all_sync(mask, pred);
unsigned bal = __ballot_sync(mask, pred);
```

`__shfl_down_sync` is the backbone of the fast reduction in §5.2. Note the
`_sync` suffix and mask: on Volta+ threads may diverge within a warp, and the
mask tells the hardware which lanes participate. Passing the full mask when
some lanes are inactive is a bug.

### 4.4 Cooperative groups

`cooperative_groups` gives typed collectives that scale from warp to grid:

```cpp
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

auto block = cg::this_thread_block();
block.sync();
auto warp = cg::tiled_partition<32>(block);
float v = cg::reduce(warp, value, cg::plus<float>());
```

Grid-wide sync requires a *cooperative launch*:

```cpp
void *args[] = { &d_ptr, &n };
cudaLaunchCooperativeKernel((void *)kernel, grid, block, args, 0, 0);
// kernel calls cg::this_grid().sync()
```

The grid must fit on the device simultaneously; size it from
`cudaOccupancyMaxActiveBlocksPerMultiprocessor`.

---

## 5. Core patterns, with full code

### 5.1 Vector add: memory-bound baseline

Already shown in §2.4. Measure it:

```sh
nvcc -O3 -arch=sm_89 add.cu -o add
ncu --set full ./add            # Linux; on Windows use Nsight Compute GUI or ncu.exe
```

Expected: ~VRAM bandwidth limited. If you see much less than ~70% of peak
DRAM throughput, the access pattern or launch config is wrong.

### 5.2 Reduction: the canonical tree

Summing 2^24 floats. The naive single-thread version is ~1000× slower than
the GPU version.

```cpp
// One block reduces one chunk; grid-stride loop over chunks.
__global__ void reduce(const float *in, float *out, int n) {
    extern __shared__ float s[];                 // blockDim.x floats
    int tid = threadIdx.x;
    int i   = blockIdx.x * blockDim.x * 2 + tid;

    // load two elements per thread (fewer blocks, less launch overhead)
    float v = 0.f;
    if (i < n)         v += in[i];
    if (i + blockDim.x < n) v += in[i + blockDim.x];
    s[tid] = v;
    __syncthreads();

    // tree reduction in shared memory down to one warp
    for (int stride = blockDim.x / 2; stride > 32; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }

    // final warp: shuffle, no shared memory, no bank conflicts
    if (tid < 32) {
        float v2 = (tid < 32 && tid + 32 < blockDim.x) ? s[tid + 32] : 0.f;
        v2 += s[tid];
        for (int offset = 16; offset > 0; offset >>= 1)
            v2 += __shfl_down_sync(0xffffffffu, v2, offset);
        if (tid == 0) atomicAdd(out, v2);
    }
}
```

Why it works:

- Sequential addressing and `stride` halving avoid divergence and bank
  conflicts.
- The last 32 values are reduced with shuffles, eliminating the final
  `__syncthreads()` and shared-memory traffic.
- Each block produces one partial sum, combined with a single atomic.

### 5.3 Matrix multiplication: shared-memory tiling

`C = A × B`, all `N×N` row-major. Naive per-thread dot products re-read `A`
and `B` from global memory `N` times each. Tiling loads a `T×T` block of `A`
and `B` into shared memory once per tile and reuses it `T` times.

```cpp
#define T 32

__global__ void matmul(const float *A, const float *B, float *C, int N) {
    __shared__ float As[T][T];
    __shared__ float Bs[T][T];

    int row = blockIdx.y * T + threadIdx.y;
    int col = blockIdx.x * T + threadIdx.x;
    float acc = 0.f;

    for (int t = 0; t < N / T; ++t) {
        As[threadIdx.y][threadIdx.x] = A[row * N + t * T + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[(t * T + threadIdx.y) * N + col];
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < T; ++k)
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    C[row * N + col] = acc;
}
```

Launch it with `dim3 block(T, T); dim3 grid(N / T, N / T);`. This version is
correct for `N` divisible by `T`; add bounds checks for the general case.

Further steps, in order of payoff:

1. **Register tiling** — each thread computes a 4×4 or 8×8 sub-tile, raising
   arithmetic intensity and amortizing shared-memory loads.
2. **`__ldg` / `const __restrict__`** on inputs.
3. **Double buffering** — prefetch tile `t+1` while computing tile `t`.
4. **Tensor cores** — via `nvcuda::wmma` fragments or CUTLASS. On Ada, FP16
   Tensor Core throughput is orders of magnitude above FP32 CUDA cores.

### 5.4 Stencil: halo exchange

A 1D blur/Laplacian needs neighbors, so each block loads its tile plus a
halo:

```cpp
constexpr int BLOCK = 256;

__global__ void blur1d(const float *in, float *out, int n) {
    __shared__ float s[BLOCK + 2];
    int gid = blockIdx.x * BLOCK + threadIdx.x;
    int lid = threadIdx.x + 1;

    s[lid] = (gid < n) ? in[gid] : 0.f;
    if (threadIdx.x == 0)     s[0]     = (gid > 0)     ? in[gid - 1] : 0.f;
    if (threadIdx.x == BLOCK - 1) s[BLOCK + 1] =
        (gid + 1 < n) ? in[gid + 1] : 0.f;
    __syncthreads();

    if (gid < n) out[gid] = 0.25f * s[lid - 1] + 0.5f * s[lid] + 0.25f * s[lid + 1];
}
```

The 2D/3D version is the same idea: load the interior plus a halo, sync, then
compute from shared memory.

---

## 6. Streams, asynchrony, concurrency

### 6.1 Streams and events

A stream is an ordered queue of work. Different streams may run concurrently:

```cpp
cudaStream_t s1, s2;
cudaStreamCreate(&s1);
cudaStreamCreate(&s2);

kernelA<<<g, b, 0, s1>>>(...);
kernelB<<<g, b, 0, s2>>>(...);

cudaEvent_t ev;
cudaEventCreate(&ev);
cudaEventRecord(ev, s1);
cudaStreamWaitEvent(s2, ev, 0);     // cross-stream dependency without host sync
cudaEventDestroy(ev);
```

The **legacy default stream** (stream 0) synchronizes with all other streams.
Compile with `-default-stream per-thread` or use explicit streams to opt out
of that implicit coupling.

### 6.2 Pinned (page-locked) host memory

`cudaMemcpyAsync` only overlaps with kernels when the host buffer is pinned:

```cpp
float *h;
cudaMallocHost(&h, bytes);          // or cudaHostAlloc(&h, bytes, cudaHostAllocDefault)
cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, stream);
...
cudaFreeHost(h);
```

Pinned memory cannot be swapped by the OS, so do not pin gigabytes. It also
enables `cudaHostAllocMapped` (zero-copy) access from kernels, which is
convenient for small data but pays PCIe latency per access.

### 6.3 Overlapping copy and compute

```cpp
// Split work into k chunks; H2D on stream 0, compute on stream 1, D2H on stream 2
for (int i = 0; i < k; ++i) {
    cudaMemcpyAsync(in_d[i], in_h[i], chunk, cudaMemcpyHostToDevice, s_h2d);
    kernel<<<grid, block, 0, s_compute>>>(in_d[i], out_d[i], chunk);
    cudaMemcpyAsync(out_h[i], out_d[i], chunk, cudaMemcpyDeviceToHost, s_d2h);
}
```

On consumer GPUs there is often a single copy engine shared by both
directions, so H2D and D2H cannot fully overlap with each other — only with
compute. Check `cudaDeviceProp::asyncEngineCount`.

### 6.4 CUDA Graphs

For launch-bound workloads (many tiny kernels), capture the dependency graph
once and replay it with one API call:

```cpp
cudaGraph_t graph;
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
for (int i = 0; i < steps; ++i) tiny_kernel<<<g, b, 0, stream>>>(...);
cudaStreamEndCapture(stream, &graph);

cudaGraphExec_t exec;
cudaGraphInstantiate(&exec, graph, 0);
cudaGraphLaunch(exec, stream);      // ~µs overhead instead of per-launch cost
```

Graphs especially help in inference loops and iterative solvers.

### 6.5 Multi-GPU (brief)

```cpp
int ngpus;
cudaGetDeviceCount(&ngpus);
for (int d = 0; d < ngpus; ++d) {
    cudaSetDevice(d);
    // allocate + launch per device; peer copies with cudaMemcpyPeerAsync
}
```

Peer access (`cudaDeviceCanAccessPeer`, `cudaDeviceEnablePeerAccess`) allows
direct GPU-to-GPU transfers when the topology supports it (NVLink, or PCIe
with ACS disabled). Grid-wide *cross-device* sync is not provided by CUDA;
coordinate with host events or NCCL.

---

## 7. Performance engineering

### 7.1 The performance model

Every kernel is either **memory-bound** or **compute-bound**, and sometimes
**latency-bound** (not enough parallelism).

```
arithmetic intensity (AI) = FLOPs performed / bytes moved
roofline: attainable FLOP/s = min(peak_FLOPs, AI × peak_bandwidth)
```

A vector add moves 12 bytes and does 1 flop per element → AI ≈ 0.08 → firmly
memory-bound. A tiled matmul with register blocking reaches AI in the tens →
compute-bound, where tensor cores matter.

Practical numbers for an RTX 4050 Laptop: ~190–250 GB/s GDDR6, ~10–15 TFLOP/s
FP32 (FMA counted), ~120 TFLOP/s FP16 tensor. Do not memorize these — query
`cudaDeviceProp` and measure.

### 7.2 Occupancy is a tool, not a goal

Use the occupancy API instead of guessing:

```cpp
int minGrid, grid;
cudaOccupancyMaxPotentialBlockSize(&minGrid, &grid, kernel, smem_per_block, 0);
int blocksPerSm;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSm, kernel, grid, smem);
printf("%d blocks/SM, %d threads/block\n", blocksPerSm, grid);
```

High occupancy hides memory latency. Low occupancy can still win if each
thread has high ILP (e.g. register-tiled matmul with 8×8 accumulators). The
metric to watch is **achieved occupancy vs. theoretical**, and whether stalls
are memory or execution dependency.

Limiters to check, in order:

1. Registers per thread (`-maxrregcount`, `__launch_bounds__`).
2. Shared memory per block (static + dynamic, plus alignment/padding).
3. Block size not a multiple of 32 → wasted lanes.
4. Too few blocks in the grid to fill the GPU (e.g. one block per SM).

### 7.3 Profiling

```sh
ncu --set full ./app                       # per-kernel deep dive
ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,\
gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,\
sm__warps_active.avg.pct_of_peak_sustained_active ./app
nsys profile -o trace ./app                # timeline: streams, copies, gaps
```

Key questions:

- DRAM throughput near peak? → memory-bound; improve access patterns, reduce
  bytes moved.
- SM throughput near peak? → compute-bound; reduce instructions, use FMA,
  tensor cores.
- Both low? → latency-bound or synchronization-bound; increase parallelism,
  remove barriers, remove dependencies.
- Long gaps between kernels? → launch overhead or host-side stalls; use
  streams/graphs, pin memory.

On Windows, Nsight Compute requires a supported GPU/driver and often admin
rights; the CLI is `ncu.exe`. Nsight Systems works for timeline analysis.

### 7.4 Common bottlenecks checklist

- Uncoalesced global accesses (stride > 1 across threads).
- Bank conflicts in shared memory (stride multiple of 32 floats).
- Divergent branches in hot loops.
- Thread divergence around `__syncthreads()`.
- Excessive `__syncthreads()` (or barrier in a loop).
- Register spills (`ptxas -v` shows spill stores/loads).
- 64-bit index arithmetic in tight loops (`int` is enough for < 2^31 elements).
- Host<->device copies that could be asynchronous or eliminated.
- Launch overhead dominating tiny kernels (use graphs/fusion).
- Occupancy limited by a too-large block or too much shared memory.

---

## 8. System internals

This section describes what happens below the CUDA API: the software stack,
the launch path, memory management, and Windows-specific mechanics.

### 8.1 The software stack

```
Application
  ├── CUDA Runtime API (cudart)      cudaMalloc, <<<>>>, cudaMemcpy
  │      └── thin wrapper over ↓
  ├── CUDA Driver API (libcuda / nvcuda.dll)  cuInit, cuLaunchKernel, cuMemAlloc
  │      └── ioctl / escape to ↓
  ├── User-mode driver (UMD)         nvcuda.dll + nvapi / nvml
  │      └── builds command buffers, manages contexts
  ├── Kernel-mode driver (KMD)       nvlddmkm.sys (Windows), nvidia.ko (Linux)
  │      └── GPU scheduling, memory management, DMA, interrupts
  └── GPU hardware
         SM arrays, GigaThread engine, copy engines, MMU, display engine
```

The runtime API and driver API are two views of the same device. You can
mix them: a `cudaStream_t` is a `CUstream`, a device pointer is a `CUdeviceptr`.
`cudaGetDevice`/`cuCtxGetCurrent` expose the current context.

On Windows the display driver model is **WDDM**: the OS video memory manager
owns residency and eviction of GPU allocations, the GPU is shared with the
desktop compositor, and command submission is batched. Data-center cards can
run in **TCC** mode (Tesla Compute Cluster), where the GPU is dedicated to
compute and not subject to display timeouts — GeForce cards cannot.

### 8.2 Contexts, modules, and lazy loading

- **CUDA context**: the GPU state (address space, allocations, loaded modules,
  streams). One primary context per device per process, created lazily on
  first CUDA call. `cudaSetDevice` selects it; `cudaDeviceReset` destroys it.
- **Module**: the loaded fatbin/cubin. Kernels are symbols inside a module.
- **Lazy module loading** (CUDA 11.7+, default for some builds): kernel code
  is loaded on first use, reducing startup time and memory.
- **Lazy context creation** (12.0+): the driver API can defer context setup
  until real work is required.

Context switching between processes on a WDDM GPU is expensive; this is why
"microbenchmark in a loop with process restarts" is misleading. On MIG- or
TCC-enabled data-center GPUs, isolation is much stronger.

### 8.3 The launch path, step by step

1. `kernel<<<grid, block, smem, stream>>>(args)` calls
   `cudaLaunchKernel`, which packs the argument buffer and calls the driver.
2. The driver validates dimensions, shared memory, and the function; it
   enqueues a launch command into the stream's **pushbuffer** (host-visible
   memory) and rings the GPU **doorbell**.
3. The GPU's front end (on modern GPUs, the GigaThread engine) reads the
   command stream and dispatches **CTAs** to SMs with free resources.
4. Each SM allocates registers, shared memory, and warp slots for the CTA,
   then schedules its warps on the four warp schedulers.
5. Warp schedulers issue instructions from eligible warps each cycle. Warps
   stall on memory (long scoreboard), execution dependencies, barriers, or
   instruction fetch; the scheduler picks another ready warp.
6. On completion, the CTA retires, resources free up, and the next CTA is
   dispatched. Interrupts signal stream completion to the host.

The scheduler is *not* fair or ordered: block execution order is
nondeterministic, which is why inter-block communication requires atomics,
cooperative launch, or separate kernels.

Modern NVIDIA GPUs run much of the driver logic on the **GSP** (GPU System
Processor), an embedded RISC-V core running firmware that handles
initialization and some scheduling/memory management, reducing the host
driver's role.

### 8.4 Virtual memory, MMU, and PCIe

- Device memory is mapped into a **49-bit virtual address space** (per
  process context). The GPU MMU walks page tables (often resident in system
  memory) and caches translations in TLBs.
- `cudaMalloc` returns a virtual address; physical VRAM pages are backing it.
  The WDDM video memory manager may evict pages to system RAM under pressure —
  expensive, and a source of unexplained slowdowns when VRAM is overcommitted.
- **BAR1** is the PCIe aperture through which the CPU can access VRAM.
  Resizable BAR (ReBAR) enlarges it (up to 256 MB visible windows traditionally;
  ReBAR exposes the whole VRAM), which helps CPU writes to mapped memory and
  some peer-to-peer paths.
- `cudaHostAlloc` pins physical pages so the GPU's DMA engines can access host
  memory without OS paging. Unpinned memory forces the driver to stage through
  an internal pinned bounce buffer, which is why unpinned "async" copies are
  not really async.
- GPU page faults (unified memory, oversubscription) trap to the driver, which
  migrates pages and resumes the warp. The fault path is orders of magnitude
  slower than a hit; this is why managed memory is a convenience, not a
  performance feature, for large working sets.

### 8.5 Unified memory mechanics

`cudaMallocManaged` creates a **managed allocation** that both processors can
address. With HMM (Linux, and a more limited form on Windows):

- Pages start unpopulated or on the CPU.
- On a GPU access to an unmapped page, the GPU MMU raises a fault; the driver
  migrates the page to VRAM, updates page tables, and retries the instruction.
- `cudaMemPrefetchAsync` batches migrations ahead of time.
- `cudaMemAdvise` sets policies: `SetReadMostly` (duplicate read-only pages
  across processors), `SetPreferredLocation`, `SetAccessedBy`.

Eviction under pressure is LRU-ish and not under your control. If bandwidth
or latency matters, prefer explicit copies and double buffering.

### 8.6 Error model and XIDs

| Layer | Failure | What you see |
|---|---|---|
| Launch validation | bad grid/block/smem | `cudaErrorInvalidConfiguration`, `cudaErrorInvalidValue` from `cudaGetLastError` |
| Kernel execution | bad address, misaligned access, trap | sticky `cudaErrorIllegalAddress` etc. after sync |
| Driver/GPU | Xid events (fallen off bus, ECC, preemption timeout) | event log (Windows) / dmesg (Linux), `nvidia-smi -q` |
| Display timeout | WDDM TDR | `cudaErrorLaunchTimeout`, app/driver reset |

A **sticky error** poisons the context: subsequent calls fail until the process
exits or the context is destroyed. In long-running services, isolate risky
work in a separate process/context.

### 8.7 Windows specifics

- **WDDM batching/TDR**: the display driver watchdog resets the GPU if a
  command takes too long (default `TdrDelay` = 2 s). A single long-running
  kernel on a display GPU can trigger a TDR and a driver reset even though the
  kernel is correct. For long kernels, tile the work, reduce per-launch
  duration, or (on supported hardware) use TCC. You can raise `TdrDelay` in the
  registry at your own risk, but it is not a fix for good code.
- **Display GPU contention**: the compositor and other apps share the GPU.
  Timing on a laptop is noisy; benchmark with a stable power profile and
  plugged-in AC.
- **Power/clock throttling**: laptops aggressively downclock. Use
  `nvidia-smi -q -d CLOCK,PERFORMANCE` to see throttle reasons; pin clocks only
  for controlled experiments (`nvidia-smi -lgc`).
- **Driver model details**: WDDM 3.x supports hardware-accelerated GPU
  scheduling; residency and eviction are managed by the OS, so
  `cudaMemGetInfo` can be pessimistic when other processes hold VRAM.
- **WSL2**: CUDA works inside WSL2 via a paravirtualized GPU
  (`/dev/dxg`), with the Windows driver providing the actual device. It is
  excellent for Linux tooling (`ncu`, `cuda-gdb`) but adds overhead and has
  some feature gaps vs. native Linux.

### 8.8 Containers and remote GPUs (brief)

- NVIDIA Container Toolkit exposes GPUs to Docker via `/dev/nvidia*` and
  driver libraries; the container ships only the CUDA runtime/toolkit, not the
  kernel driver.
- MIG (A100/H100+) partitions one GPU into isolated instances with dedicated
  SMs and memory slices; not available on GeForce.
- vGPU and GPU passthrough give VMs direct device access; performance near
  bare metal when configured with the right profile.

---

## 9. Debugging and correctness

### 9.1 Compute Sanitizer

```sh
compute-sanitizer --tool memcheck ./app         # OOB, misaligned, leaks
compute-sanitizer --tool racecheck ./app        # shared-memory races
compute-sanitizer --tool initcheck ./app        # uninitialized reads
compute-sanitizer --tool synccheck ./app        # barrier misuse
```

These tools instrument and replay kernels; expect 10–100× slowdown. Run them
on every new kernel during development — they catch the bugs that "work on my
machine" until they don't.

### 9.2 Device-side assertions and printf

```cpp
#include <assert.h>
__global__ void k(int *p, int n) {
    assert(n > 0);                 // device-side assert (needs -G or NDEBUG off)
    if (threadIdx.x == 0) printf("block %d starting\n", blockIdx.x);
}
```

`printf` from device code is buffered and flushed at synchronization; it
serializes warps and is for debugging only.

### 9.3 cuda-gdb (Linux/WSL2)

```sh
nvcc -g -G -arch=sm_89 app.cu -o app
cuda-gdb ./app
(cuda-gdb) break my_kernel
(cuda-gdb) run
(cuda-gdb) info cuda threads
(cuda-gdb) print x[threadIdx.x]
```

On Windows, use Nsight Visual Studio integration or `cuda-gdb` inside WSL2.

### 9.4 Bug catalog

| Symptom | Likely cause |
|---|---|
| Wrong results only for large `n` | missing bounds check / grid-stride loop |
| Works with one block, fails with many | race between blocks; missing atomics |
| Hangs | divergent `__syncthreads()`, missing barrier, deadlock on flag |
| Random garbage | uninitialized shared/local memory |
| Slightly wrong floats | race in reduction, non-associative summation order |
| `illegal memory access` after a while | earlier kernel wrote past its buffer |
| Performance halves after a change | register spill, bank conflict, or occupancy drop |

---

## 10. Cheat sheet

```cpp
// Launch
kernel<<<grid, block, smem_bytes, stream>>>(args...);
dim3 block(256); dim3 grid((n + 255) / 256);

// Indexing
int i = blockIdx.x * blockDim.x + threadIdx.x;
for (; i < n; i += blockDim.x * gridDim.x) { ... }

// Memory
cudaMalloc(&p, bytes);  cudaFree(p);
cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
cudaMallocHost(&h, bytes);  cudaFreeHost(h);
cudaMallocManaged(&u, bytes);  cudaMemPrefetchAsync(u, bytes, dev, stream);
cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, stream);

// Streams/events
cudaStreamCreate(&s);  cudaStreamDestroy(s);
cudaEventCreate(&e);   cudaEventRecord(e, s);  cudaEventSynchronize(e);

// Sync
__syncthreads();  __syncwarp();
cudaDeviceSynchronize();  cudaStreamSynchronize(s);

// Atomics / warp
atomicAdd(&x, v);  atomicCAS(&x, cmp, val);
__shfl_down_sync(0xffffffffu, v, offset);
__ballot_sync(0xffffffffu, pred);

// Device properties
cudaDeviceProp p;  cudaGetDeviceProperties(&p, 0);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kernel, block, smem);

// Profiling-friendly build
nvcc -O3 -lineinfo -arch=sm_89 app.cu -o app
```

---

## 11. Further reading

- *Programming Massively Parallel Processors* — Kirk & Hwu (the standard text).
- *CUDA C++ Programming Guide* — docs.nvidia.com/cuda/cuda-c-programming-guide.
- *CUDA C++ Best Practices Guide* — the performance checklist, expanded.
- *PTX ISA* and *SASS* references (via `cuobjdump`/`nvdisasm` practice).
- CUTLASS, Thrust, and CUB — production-quality tiling, scans, and reductions.
- Nsight Compute and Nsight Systems documentation.
- NVIDIA GTC talks on GPU architecture (Ampere/Hopper/Blackwell whitepapers).

The fastest way to learn is the loop: write a kernel, check it with Compute
Sanitizer, profile it, find the limiter, change one thing, measure again.
