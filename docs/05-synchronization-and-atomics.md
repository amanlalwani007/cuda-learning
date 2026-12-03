# 05 — Synchronization, the Memory Model, and Atomics

> **Why this matters:** GPUs are weakly ordered and massively parallel. "It
> worked when I ran it" is not evidence of correctness. This chapter is the
> contract you must program against to avoid races that appear only under load.

## 5.1 Two different problems

1. **Control synchronization** — wait until other threads reach a point
   (`__syncthreads()`).
2. **Memory ordering** — make writes by one thread visible to reads by another
   (fences, atomics, `__threadfence`).

Most "mysterious" bugs come from assuming the second when only the first was
done, or assuming either across blocks where neither exists.

## 5.2 The CUDA memory model in one page

CUDA (Volta+) defines a **weak memory model** with atomic operations and
scopes:

| Scope | Covers |
|---|---|
| `thread_scope_block` | threads in one block (plus shared memory) |
| `thread_scope_device` | all threads on one GPU |
| `thread_scope_system` | GPU + host + peer GPUs |

Rules:

- Plain loads/stores are **not** synchronized. They may be reordered by the
  compiler or the hardware within the allowed ordering.
- A data race (concurrent conflicting accesses without synchronization) is
  undefined behavior — even if it "seems" to work.
- Atomics provide indivisibility; memory ordering must be requested
  (`memory_order_relaxed` is the default for `atomicAdd`, i.e. no ordering).
- Fences (`__threadfence_block/device/system`, `cuda::atomic_thread_fence`)
  establish ordering but do not themselves synchronize execution.

The practical translation:

```cpp
// Producer (block 0)
data = 42;
__threadfence();           // make 'data' visible before 'flag'
atomicExch(&flag, 1);

// Consumer (block 1)
while (atomicAdd(&flag, 0) == 0) { }   // acquire-ish spin
__threadfence();
use(data);                 // safe after observing flag
```

Without the fences, the consumer can see `flag == 1` before `data == 42`.

## 5.3 `__syncthreads()` semantics

```cpp
__syncthreads();
```

- A block-wide barrier: all threads must arrive.
- Also a memory fence for shared and global memory *within the block* (writes
  before the barrier are visible to reads after it by other threads in the
  block).
- It does **not** order anything across blocks.
- It must be reached by every thread in the block, and the number of barriers
  executed must match across threads. Divergent `__syncthreads()` is
  undefined behavior (often a hang).

Legitimate patterns:

```cpp
if (threadIdx.x < 32) { /* no barrier inside */ }
__syncthreads();          // uniform point

for (int t = 0; t < N; ++t) {
    load(t);
    __syncthreads();      // uniform: every thread reaches it each iteration
    compute(t);
    __syncthreads();
}
```

Illegal:

```cpp
if (threadIdx.x < 16) {
    s[threadIdx.x] = x;
    __syncthreads();      // only half the block arrives → UB/deadlock
}
```

The hardware provides a small set of named barriers per block (16), and
`__syncthreads()` uses barrier 0. Keeping the number of barriers in a loop low
reduces synchronization overhead.

## 5.4 Warp-level synchronization

Since Volta, lanes can diverge and progress independently. If lanes exchange
data through shared memory or shuffles, you need warp sync:

```cpp
__syncwarp(0xffffffffu);                 // full warp
__syncwarp(__activemask());              // only currently active lanes
```

Warp intrinsics with `_sync` also synchronize the participating lanes:

```cpp
float v = __shfl_down_sync(0xffffffffu, value, 8);
float b = __shfl_sync(mask, value, src_lane);
```

Passing a mask that includes inactive lanes is a bug (undefined result). Use
`__activemask()` carefully — it is a snapshot and can change under divergence.

## 5.5 Fences and memory ordering

| Intrinsic | Effect |
|---|---|
| `__threadfence_block()` | order within block |
| `__threadfence()` | order within device (global memory) |
| `__threadfence_system()` | order across GPU + host + peers |
| `cuda::atomic_thread_fence(order, scope)` | C++-style with explicit order/scope |

A fence only constrains *this thread's* accesses relative to others that
observe the synchronization. It is not a global "flush" you can sprinkle
randomly.

## 5.6 Atomics

```cpp
atomicAdd(&x, v);             // int, unsigned, unsigned long long, float, double (sm_60+)
atomicSub, atomicExch, atomicMin, atomicMax, atomicAnd, atomicOr, atomicXor
atomicCAS(&x, compare, val);  // compare-and-swap: the primitive for everything else
```

Properties:

- Indivisible per access; no ordering guarantees beyond the operation itself.
- Implemented in L2; contended atomics on the *same address* serialize.
- Throughput is high when addresses are spread out (per-block/per-warp
  accumulators), low when hammered (`global_counter++` from every thread).
- Return value is the old value; `atomicAdd(&x, v)` returns `old`.

Building blocks with `atomicCAS`:

```cpp
__device__ void lock(int *m) {
    while (atomicCAS(m, 0, 1) != 0) { }      // spin
}
__device__ void unlock(int *m) { atomicExch(m, 0); }
```

Spinning burns issue slots and can starve other warps; a better pattern is to
avoid locks entirely (per-thread/partial results) or use `cuda::atomic` with
proper acquire/release and backoff.

### Warp-aggregated atomics

If every lane adds to the same address, let one lane add the warp sum:

```cpp
float v = ...;
for (int off = 16; off > 0; off >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, off);
if ((threadIdx.x & 31) == 0) atomicAdd(out, v);
```

32 atomics become 1 — a 32× reduction in contention. Similarly, accumulate per
block in shared memory, then one atomic per block.

### Atomics and floating point

`atomicAdd(float)` is native and non-deterministic in summation order. Results
differ run to run; if you need reproducibility, use fixed-order reductions or
Kahan/compensated summation.

## 5.7 The canonical block reduction, annotated

```cpp
__global__ void reduce(const float *in, float *out, int n) {
    extern __shared__ float s[];
    int tid = threadIdx.x;
    int i   = blockIdx.x * blockDim.x * 2 + tid;

    float v = 0.f;
    if (i < n)                  v += in[i];
    if (i + blockDim.x < n)     v += in[i + blockDim.x];
    s[tid] = v;
    __syncthreads();                                    // ① publish partials

    for (int stride = blockDim.x / 2; stride > 32; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];    // ② tree, no divergence
        __syncthreads();                                // ③ uniform barrier
    }

    if (tid < 32) {                                     // ④ last warp
        float v2 = (tid + 32 < blockDim.x) ? s[tid + 32] : 0.f;
        v2 += s[tid];
        for (int off = 16; off > 0; off >>= 1)
            v2 += __shfl_down_sync(0xffffffffu, v2, off);
        if (tid == 0) atomicAdd(out, v2);               // ⑤ one atomic per block
    }
}
```

Why each choice:

- ① is the mandatory publish point.
- ② uses sequential addressing (no bank conflicts) and only the active half
  reads, so no divergence in the load.
- ③ must be executed by all threads, so it is outside the `if`.
- The final warp uses shuffles: no shared-memory traffic, no barrier (the warp
  is implicitly in sync for these intrinsics on modern hardware, given the
  mask).
- ⑤ avoids thousands of atomics; contention is per block, not per thread.

## 5.8 Scans and other collectives

A block-wide prefix sum (Hillis–Steele) is 5 steps for 32 lanes:

```cpp
float v = value;
for (int d = 1; d < 32; d <<= 1) {
    float t = __shfl_up_sync(0xffffffffu, v, d);
    if ((threadIdx.x & 31) >= d) v += t;
}
```

For larger arrays, do a block scan in shared memory, write block totals, scan
those recursively, then add offsets. CUB (`cub::DeviceScan`, `cub::BlockScan`)
implements this at production quality — use it rather than hand-rolling unless
you are learning.

## 5.9 Cooperative groups collectives

```cpp
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

auto block = cg::this_thread_block();
auto warp  = cg::tiled_partition<32>(block);

float s = cg::reduce(warp, value, cg::plus<float>());
float p = cg::inclusive_scan(block, value, cg::plus<float>());
```

Grid-wide collectives require `cudaLaunchCooperativeKernel` and a fully
resident grid; then `cg::this_grid().sync()` and `cg::reduce(grid, ...)`.

## 5.10 `cuda::atomic` and `cuda::barrier`

The libcu++ headers provide typed atomics with C++ memory orders and scopes:

```cpp
#include <cuda/atomic>
cuda::atomic<int, cuda::thread_scope_device> flag{0};

// producer
data = 42;
flag.store(1, cuda::memory_order_release);

// consumer
while (flag.load(cuda::memory_order_acquire) == 0) { }
use(data);
```

`cuda::barrier` is a reusable, arrive-and-wait barrier with participation
tracking; on Hopper it maps to hardware `mbarrier`:

```cpp
#include <cuda/barrier>
using barrier = cuda::barrier<cuda::thread_scope_block>;
__shared__ barrier bar;
if (threadIdx.x == 0) init(&bar, blockDim.x);
__syncthreads();

auto token = bar.arrive();
// ... work ...
bar.wait(std::move(token));
```

This is the synchronization primitive behind TMA pipelines in modern matmul
kernels.

## 5.11 Deadlock patterns to recognize

| Pattern | Why it deadlocks |
|---|---|
| `__syncthreads()` inside divergent `if` | not all threads arrive |
| `__syncthreads()` inside a loop with per-thread trip count | mismatched barrier counts |
| Spin-wait on a flag set by another block, without cooperative launch | other block may not be resident |
| Lock acquired twice by the same thread | no reentrancy |
| Two streams each waiting on the other's event | circular dependency |
| Host waits on `cudaStreamSynchronize` while kernel waits on host write | no progress |

The cross-block spin-wait is especially common in "global barrier" attempts:
unless every block is guaranteed resident, the waiting block may occupy the SM
while the block that would set the flag never runs.

## 5.12 Determinism

Floating-point sums over a parallel reduction are non-deterministic because the
order depends on scheduling and atomic ordering. To get reproducibility:

- Use a fixed reduction order (e.g., deterministic tree with no atomics, one
  output per block, then a deterministic second pass).
- Or sort/hash results if order cannot be fixed.
- Avoid `--use_fast_math` and FMA contraction differences across builds if
  bitwise equality matters.

Determinism is a property you must design in; it is not free.

## 5.13 Takeaways

1. `__syncthreads()` is block-scoped and must be uniform.
2. Cross-block communication needs atomics/fences or cooperative launch.
3. Atomics give indivisibility, not ordering — request ordering explicitly.
4. Warp aggregation and shared-memory privatization are the two big atomic
   optimizations.
5. Weak memory model + data race = undefined behavior; test with racecheck.
