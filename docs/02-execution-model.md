# 02 — The Execution Model

> **Why this matters:** grids, blocks, and warps are not just syntax. They
> determine whether your code is correct (races, deadlocks) and whether it is
> fast (occupancy, tail effects, divergence).

## 2.1 The three levels

```
Grid (one kernel launch)
├── Block 0 (CTA)   ← co-resident on one SM, can share smem + barriers
│   ├── Warp 0 (threads 0–31)
│   ├── Warp 1 (threads 32–63)
│   └── ...
├── Block 1
└── ...
```

| Level | Guarantees | Does not guarantee |
|---|---|---|
| Thread | own registers, local memory | execution order within a warp |
| Block | co-residency on one SM, `__syncthreads()`, shared memory | which SM, when it runs |
| Grid | all blocks eventually scheduled (if resources allow) | block order, concurrency |

The **no-ordering guarantee between blocks** is the source of most CUDA bugs.
A kernel that writes `out[blockIdx.x]` and reads `out[blockIdx.x - 1]` is
wrong: there is no guarantee the neighbor ran first.

## 2.2 Launch configuration

```cpp
dim3 block(256);                       // ≤1024 threads total
dim3 grid((n + block.x - 1) / block.x); // cover n elements
kernel<<<grid, block, dynamic_smem_bytes, stream>>>(args...);
```

Limits (query, don't assume):

```cpp
p.maxThreadsPerBlock;                  // 1024
p.maxThreadsDim[0..2];                 // 1024, 1024, 64
p.maxGridSize[0..2];                   // 2^31-1, 65535, 65535
p.sharedMemPerBlock;                   // 48–100 KB default, opt-in more
p.sharedMemPerBlockOptin;              // up to 227 KB on H100
```

For >48 KB static shared memory you must request the carveout and opt in:

```cpp
cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
```

Dynamic shared memory is declared `extern __shared__` and passed as the third
launch argument. It is the same allocation as static shared memory; the two
cannot exceed the per-block budget together.

## 2.3 One thread's identity

```cpp
// flatten a 2D block
int tid = threadIdx.y * blockDim.x + threadIdx.x;   // within block
int gid = blockIdx.y * blockDim.x * blockDim.y
        + threadIdx.y * blockDim.x + threadIdx.x;   // within grid
```

CUDA uses **row-major** indexing by convention (`x` fastest). This matters for
coalescing: adjacent `threadIdx.x` must map to adjacent memory for a warp's
loads to be coalesced.

## 2.4 SIMT and divergence

One warp issues one instruction for 32 lanes. If lanes take different branches:

```cpp
if (threadIdx.x < 16) a(); else b();   // warp executes a() masked, then b() masked
```

The cost is the sum of both paths, not the max. Divergence is fine when it is
rare or coarse (whole warps take the same side); it is toxic in inner loops.

Ways to avoid divergence:

- Make uniform decisions from `blockIdx`, not `threadIdx` (whole block shares).
- Replace branches with predication/arithmetic when cheap (`x = cond ? a : b`
  is usually a select, not a branch).
- Sort/partition data so warps are homogeneous (e.g., separate kernels for
  different value classes).
- Use `__ballot_sync`/`__any_sync` to detect and skip work per warp.

Since Volta, lanes can be independently scheduled, but the warp still issues
one instruction per cycle for a subset; heavy per-lane divergence is still
slow, and intrinsics with `_sync` masks are required for correctness.

## 2.5 Warp state machine (what "stall" means)

At each cycle, a scheduler picks one **eligible** warp — one whose next
instruction's operands are ready and whose execution unit is free. Common
stall reasons:

| Stall | Cause |
|---|---|
| long scoreboard | global/local memory load result not back |
| short scoreboard | shared memory or MIO dependency |
| wait | fixed-latency dependency (ALU result) |
| barrier | `__syncthreads()` |
| not selected | another warp was chosen (means you have plenty of warps) |
| dispatch | execution unit busy |
| IMC/MIO throttle | instruction queue or memory pipe saturated |

Profiling counts these in `smsp__warp_issue_stalled_*`. If `not_selected` is
high, you have enough warps; if `long_scoreboard` dominates, you need more
memory parallelism (ILP/occupancy/prefetch).

## 2.6 Occupancy math

Occupancy = resident warps ÷ maximum warps per SM.

Resident threads are limited by:

```
threads  ≤ maxThreadsPerMultiProcessor × SMs            (grid-wide)
threads  ≤ 65536 / regs_per_thread                      (register file)
threads  ≤ smem_per_sm / smem_per_thread_allocated      (shared memory)
blocks   ≤ maxBlocksPerMultiProcessor × SMs
```

Example, Ada (sm_89), block = 256 threads, 40 regs/thread, 0 shared memory:

```
register limit:  65536 / 40 = 1638 → 6 blocks (1536 threads)
thread limit:    1536 / 256  = 6 blocks
=> 6 blocks/SM, 48 warps = 100% occupancy @ 1536 threads/SM
```

With 80 regs/thread: 65536/80 = 819 → 3 blocks (768 threads) = 50% occupancy.
Whether that hurts depends on ILP (see §2.10).

Use the API rather than doing this by hand:

```cpp
int block = 256, blocks_per_sm;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, block, smem);
```

## 2.7 Choosing a block size

Practical defaults:

- Start at 128 or 256. Both are multiples of 32 and give the scheduler room.
- Too small (32/64): few warps per block, more blocks needed, more scheduling
  overhead, and `__syncthreads()` leaves the SM underfilled during a barrier.
- Too large (1024): a single block can monopolize limited resources; register
  and shared-memory limits often reduce occupancy; the last partial block of
  the grid wastes more work.
- Shared-memory tiles usually dictate the block shape (e.g., 32×32 = 1024 for
  a classic matmul tile, or 16×16 = 256).
- For register-heavy kernels, `__launch_bounds__(256, 2)` tells the compiler to
  fit 2 blocks/SM, capping registers accordingly (may introduce spills — check
  `-Xptxas -v`).

## 2.8 Grid-stride loops

```cpp
__global__ void saxpy(float a, const float *x, float *y, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x) {
        y[i] = a * x[i] + y[i];
    }
}
```

Advantages:

- Correct for any `n` and any launch size.
- Lets you size the grid to the GPU (e.g., `blocks = SMs × blocks_per_SM`),
  amortizing launch overhead and avoiding partial waves.
- Allows the same kernel to run on wildly different GPUs.

Disadvantage: one extra add/compare per iteration and index arithmetic (use
`int` if `n < 2^31`; 64-bit indexing costs extra instructions).

## 2.9 Wave quantization and tail effects

The GPU executes blocks in waves. With `B` blocks in the grid and `W` blocks
resident at once:

```
waves = ceil(B / W)
utilization ≈ B / (waves × W)
```

Example: 8 SMs, 6 blocks/SM → W = 48. A grid of 49 blocks runs 2 waves: the
second wave has 1 block, leaving 47/48 of the machine idle. This is why
benchmarks with "round" sizes can be misleading, and why grid-stride loops
sized exactly to `W` (or a multiple) often win.

For memory-bound kernels the tail is partly hidden by DRAM latency, but for
compute-bound kernels it is visible. Prefer many small blocks over few large
ones when the tail matters, and measure across `n` values.

## 2.10 Occupancy is a means, not an end

Two kernels with identical occupancy can differ 10× in speed:

- **High ILP, low occupancy**: 4 warps/SM but each has 8 independent loads and
  8 independent FMAs — enough to saturate DRAM and ALUs.
- **Low ILP, high occupancy**: 48 warps each serially dependent — also fine,
  because the scheduler can switch warps.

The failure mode is low occupancy **and** low ILP: nothing to hide latency with.
Check `sm__warps_active` and the stall breakdown together before chasing
occupancy.

## 2.11 Cooperative groups

```cpp
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

auto block = cg::this_thread_block();
auto warp  = cg::tiled_partition<32>(block);
block.sync();
float sum = cg::reduce(warp, value, cg::plus<float>());
```

Grid-wide sync needs a cooperative launch and a grid that fits concurrently:

```cpp
void *args[] = {&p, &n};
cudaLaunchCooperativeKernel((void*)kernel, grid, block, args, smem, stream);
// inside: cg::this_grid().sync();
```

Size the grid with `cudaOccupancyMaxActiveBlocksPerMultiprocessor` × SMs, or
the launch fails with `cudaErrorCooperativeLaunchTooLarge`.

## 2.12 Clusters (sm_90+)

Hopper introduced **thread block clusters**: a group of CTAs guaranteed to be
co-scheduled on one GPC, with access to each other's shared memory (distributed
shared memory, DSMEM) and cluster-wide barriers.

```cpp
__global__ void __cluster_dims__(2, 1, 1) cluster_kernel(...) {
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();
    float *neighbor_smem = cluster.map_shared_rank(smem, 1);
}
```

This is the hardware basis for Hopper's TMA-based matmul pipelines (producer
warps fill shared memory, consumer warps compute). On Ada/sm_89 clusters do
not exist; the same effect needs two kernels or global-memory staging.

## 2.13 Launch variants and occupancy API

```cpp
kernel<<<grid, block>>>(args);                 // runtime API
cudaLaunchKernel((void*)kernel, grid, block, args, smem, stream);
// templated, type-checked:
cudaLaunchKernelEx(&config, kernel, args...);  // attributes: cluster dims, priority
```

`cudaLaunchKernelEx` (11.8+) is the modern way to attach launch attributes
(cluster dimensions, programmatic dependent launch) without global state.

## 2.14 Correctness rules of thumb

1. Never assume block order — use separate kernels, atomics, or cooperative
   groups for cross-block dependencies.
2. Every `__syncthreads()` must be reached by every thread in the block.
3. Every thread must execute the same number of `__syncthreads()` calls.
4. Shared memory is uninitialized; initialize before reading.
5. Guard all global accesses with `< n` checks (the last block is partial).
6. Use `__syncwarp()` if warp lanes diverge and then share data via shuffles.

## 2.15 Takeaways

- Blocks are independent; warps are the scheduling unit; threads are an
  abstraction.
- Occupancy is a budget calculation over registers, shared memory, and thread
  slots — verify with the API.
- Tail effects and partial warps are real, measurable waste.
- Prefer grid-stride loops and sizes derived from device properties.
