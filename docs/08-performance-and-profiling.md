# 08 — Performance Engineering and Profiling

> **Why this matters:** GPUs are fast enough that intuition is usually wrong
> about where time goes. The discipline is: measure, identify the binding
> resource, change one thing, measure again.

## 8.1 The roofline model

For any kernel:

```
attainable = min( peak_compute, arithmetic_intensity × peak_bandwidth )
```

where `arithmetic_intensity (AI) = FLOPs / bytes moved`.

Examples:

| Kernel | FLOPs/byte | Bound |
|---|---|---|
| vector add | ~0.08 | memory |
| stencil (3×3, fp32) | ~0.5 | memory |
| shared-tiled GEMM | ~10–30 | depends on tile size |
| tensor-core GEMM | 100+ | compute |

Compute peak and bandwidth are device properties. For an RTX 4050 Laptop,
roughly 10–15 TFLOP/s FP32 and ~190 GB/s; FP16 tensor cores are far higher.
Query and measure, don't trust marketing numbers.

The roofline tells you what *cannot* be fixed: if AI is 0.1, no amount of
instruction tuning will beat the bandwidth wall. Move less data instead.

## 8.2 Little's law and latency hiding

```
concurrency_needed = bandwidth × latency
```

At 190 GB/s and ~500 ns DRAM latency, you need ~95 KB in flight to saturate
memory. A warp with one outstanding 16-byte load per lane provides 512 B; an
SM with 48 warps provides ~24 KB. Hence: **ILP per thread matters as much as
occupancy**. Unroll loops so each thread issues several independent loads
before consuming any.

## 8.3 Occupancy without religion

```cpp
int block = 256, blocks_per_sm;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, block, smem);
int active_warps = blocks_per_sm * block / 32;
```

- 100% occupancy is not required; register-tiled GEMM often runs best at
  25–50% because each thread has high ILP.
- The pathology is *low occupancy and low ILP*, where nothing hides latency.
- Limiters, in order of frequency: registers, shared memory, block size,
  `maxBlocksPerMultiProcessor`, then grid size.

Tools:

```cpp
cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                     cudaSharedmemCarveoutMaxL1);
```

The carveout trades L1 capacity for shared memory; if your kernel uses little
shared memory, favor L1.

## 8.4 The stall taxonomy

`ncu` reports why warps could not issue:

| Stall | Meaning | Fix |
|---|---|---|
| long scoreboard | waiting on global/local memory | more ILP, prefetch, better locality |
| short scoreboard | waiting on shared memory / MIO | reduce bank conflicts, fewer smem ops |
| wait | ALU dependency chain | unroll, reorder, increase ILP |
| barrier | `__syncthreads()` | fewer/cheaper barriers, more blocks |
| not selected | another warp issued | fine — means enough warps |
| dispatch | unit busy | reduce instruction count / use wider ops |
| IMC/MIO throttle | issue queue saturated | vectorize, reduce instruction mix |
| no instruction | instruction cache miss | smaller kernels, fewer unrolled paths |

`not selected` high + everything else low = you are issue-limited (good
problem: reduce instructions). `long scoreboard` high = memory-latency-bound.

## 8.5 Nsight Compute workflow

```sh
ncu --set full ./app                        # everything (slow)
ncu --section SpeedOfLight ./app
ncu --section MemoryWorkloadAnalysis ./app
ncu --section SchedulerStats --section WarpStateStats ./app
ncu --metrics gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,\
sm__throughput.avg.pct_of_peak_sustained_elapsed ./app
```

Read in this order:

1. **Speed of Light** — SM % vs memory % of peak. One will be high.
2. If memory is the wall: **Memory Workload Analysis** — DRAM throughput,
   L1/L2 hit rates, sector utilization (bytes per sector), bank conflicts.
3. If compute is the wall: **Scheduler/Warp State** — issue rate, stalls,
   instruction mix (FP32 vs INT vs special function).
4. **Occupancy** — achieved vs theoretical, and the limiter.
5. **Source counters** — map hot lines back to source (`-lineinfo` required).

Metric naming conventions:

```
sm__throughput.avg.pct_of_peak_sustained_elapsed
gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum
l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum
smsp__warps_active.avg.pct_of_peak_sustained_active
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct
```

Values are percentages of peak for the *elapsed* time; anything above ~70% is
usually near the practical limit.

On Windows, `ncu.exe` requires admin rights and a supported GPU/driver; Nsight
Compute's GUI offers the same sections. Profiling replays kernels and can be
10–100× slower.

## 8.6 Nsight Systems workflow

```sh
nsys profile -o trace --trace=cuda,nvtx ./app
nsys stats trace.nsys-rep
```

Look for:

- gaps between kernels (launch overhead, host work),
- copy and compute overlap (are they parallel bands or serial?),
- stream utilization (are you using multiple streams?),
- API calls that synchronize unexpectedly (`cudaDeviceSynchronize`,
  `cudaMemcpy` sync),
- throttling markers if available.

Use NVTX ranges to annotate phases:

```cpp
#include <nvtx3/nvToolsExt.h>
nvtxRangePush("preprocess"); ... nvtxRangePop();
```

## 8.7 Benchmark methodology

Bad benchmarks are the most common source of wrong conclusions.

1. **Warm up** — first launches pay JIT, module load, and cache cold misses.
2. **Time with events**, not wall clock, around a batch of iterations.
3. **Report median and spread**, not best-case.
4. **Fix the GPU state** — plugged in, performance power profile, no other GPU
   apps, stable clocks if possible (`nvidia-smi -lgc`), and note throttling.
5. **Test multiple sizes**, including non-round ones, to expose tails.
6. **Verify correctness** before and after each optimization.
7. **Change one variable at a time**; keep a log of configurations.

```cpp
cudaEvent_t a, b;
cudaEventCreate(&a); cudaEventCreate(&b);
cudaEventRecord(a);
for (int it = 0; it < iters; ++it) kernel<<<g, b>>>(...);
cudaEventRecord(b);
cudaEventSynchronize(b);
float ms; cudaEventElapsedTime(&ms, a, b);
printf("%.3f ms/iter\n", ms / iters);
```

For sub-microsecond kernels, time thousands of iterations; event overhead is
comparable to the kernel itself.

## 8.8 Case study: bandwidth kernel

Symptom: vector add at 55 GB/s vs 190 GB/s peak.

Checks, in order:

1. Grid too small? (e.g., one block per SM with `n` huge) → use
   `SMs × blocks_per_sm × 32` or the natural grid.
2. Scalar loads → vectorize (`float4`) and align.
3. `n` not divisible by 4 → tail handling.
4. Occupancy low from too many registers → check `ptxas -v`.
5. Access is actually strided (e.g., AoS) → restructure.
6. Measured with pageable copies in the loop → move copies out of timing.

Typical result after fixes: 150–180 GB/s on a 4050.

## 8.9 Case study: reduction

Symptom: 20 GB/s.

Causes:

- one atomic per thread → contention. Fix: warp shuffle + one atomic per block.
- strided shared access → bank conflicts. Fix: sequential addressing.
- too few blocks → underfilled. Fix: grid-stride with more blocks.
- barrier in a loop with 256 threads and only 8 active → waste. Fix: reduce to
  a warp before the last barrier.

## 8.10 Case study: GEMM

Symptom: 300 GFLOP/s vs ~5 TFLOP/s practical FP32.

- Naive kernel is memory-bound: fix with tiling.
- Tiled but slow: bank conflicts in `As[ty][k]`/`Bs[k][tx]` reads, low ILP,
  too-small tiles, or occupancy limited by shared memory.
- Register tiling + double buffering + tensor cores for FP16.
- Check achieved occupancy and instruction mix; a GEMM at 25% occupancy with
  high ILP can beat 100% occupancy with spills.

## 8.11 Tuning loop (the only reliable method)

```
1. Establish a correctness test and a reference time.
2. Profile: which resource is at its limit?
3. Form one hypothesis.
4. Change one thing.
5. Re-measure and re-verify.
6. Keep a table of results.
```

Write the table down. Memory of benchmarks is unreliable.

## 8.12 Laptop-specific performance traps

- **Battery vs AC**: Windows reduces GPU clocks on battery; always compare
  like-for-like.
- **Optimus/MUX**: rendering through the iGPU changes which GPU the app uses.
  Force the dGPU for the executable in Windows graphics settings.
- **Thermal throttling**: sustained kernels drop clocks after seconds; a
  10-iteration benchmark may look better than a 1000-iteration one.
- **Shared VRAM**: when VRAM is full, WDDM evicts to system RAM; bandwidth
  collapses. Keep allocations bounded; check `nvidia-smi` memory.
- **WDDM batching and TDR**: very long kernels can be reset by the display
  watchdog (see 09).
- **Background apps**: browsers, video calls, and compositors compete for SMs
  and VRAM. Close them for measurements.

## 8.13 Instruction-level optimizations worth knowing

- Prefer FMA (`a*b+c` naturally contracts) over separate mul/add.
- Use `int` (32-bit) indices when `n < 2^31`; 64-bit arithmetic costs extra
  instructions.
- Hoist invariants out of loops; the compiler does much of this, but aliasing
  (missing `__restrict__`) blocks it.
- Avoid integer division/modulo in inner loops (they are multi-instruction).
- Use `__ldg`/`const __restrict__` to unlock read-only paths.
- `#pragma unroll` small fixed loops; avoid unrolling huge loops (I-cache
  pressure, register pressure).
- Replace `pow(x, 2)` with `x*x`, `expf` with `__expf` only if precision allows.
- Branch on block-uniform values when possible (`blockIdx`-based).

## 8.14 Takeaways

1. Roofline first: is the wall bandwidth or compute?
2. Little's law explains why ILP and occupancy both matter.
3. Stalls tell you exactly what to fix — read them.
4. Benchmark methodology is half the skill.
5. One change at a time, always.
