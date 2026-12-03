# 11 — Debugging, Testing, and Numerical Correctness

> **Why this matters:** GPU bugs are often silent — a race that produces
> slightly wrong floats, an out-of-bounds write into another allocation, a
> reduction that passes 99% of the time. This chapter is how you find them
> before your users do.

## 11.1 The debugging ladder

1. **Compile cleanly** with warnings enabled:
   `nvcc -Xcompiler "/W4"` (MSVC) or `-Xcompiler -Wall -Wextra` (gcc).
2. **Check every API call** (the `CUDA_CHECK` macro from 02).
3. **Run `compute-sanitizer`** on every new kernel (memcheck, then racecheck).
4. **Verify against a CPU reference** on small, awkward sizes (0, 1, 31, 32,
   33, 1023, 1024, non-multiples).
5. **Only then** profile and optimize.

## 11.2 Compute Sanitizer

```sh
compute-sanitizer --tool memcheck      ./app   # OOB, misaligned, invalid free
compute-sanitizer --tool initcheck     ./app   # reads of uninitialized memory
compute-sanitizer --tool racecheck     ./app   # shared-memory races
compute-sanitizer --tool synccheck     ./app   # barrier misuse / divergence
compute-sanitizer --tool memcheck --leak-check full ./app
```

What each catches:

- **memcheck**: accesses outside every allocation, misaligned vector loads,
  double frees, invalid device pointers. It reports the kernel, source line
  (with `-lineinfo -G`), and the offending address.
- **initcheck**: shared/local/global memory read before write.
- **racecheck**: conflicting shared-memory accesses without synchronization.
  It is conservative: reports potential races, not all are bugs (e.g.,
  intentional intra-warp patterns), but investigate each.
- **synccheck**: `__syncthreads()` reached by only part of a block, or barriers
  in divergent code.

Costs: 10–100× slowdown, lots of memory. Use small inputs for the first run,
then a realistic size.

## 11.3 Device asserts, printf, and traps

```cpp
__global__ void k(const float *in, int n) {
    assert(n > 0);                          // device-side assert
    if (threadIdx.x == 0 && blockIdx.x == 0)
        printf("n=%d\n", n);                // buffered, flushed at sync
}
```

- Device `assert` requires a debug build (`-G`, or `NDEBUG` not defined) and
  aborts the kernel with a message; the context becomes unusable.
- `printf` serializes warps and is slow; never leave it in production code.
- `__trap()` stops the kernel immediately; useful as a last-resort check.
- `cuda-gdb` (Linux/WSL2) can break on a kernel, inspect per-thread registers,
  and step lanes:

```sh
nvcc -g -G -arch=sm_89 app.cu -o app
cuda-gdb ./app
(cuda-gdb) break my_kernel
(cuda-gdb) run
(cuda-gdb) info cuda threads
(cuda-gdb) cuda thread 3,4
(cuda-gdb) print in[threadIdx.x]
```

On Windows, use Nsight Visual Studio integration or run `cuda-gdb` inside
WSL2 against the same GPU.

## 11.4 Debugging races systematically

A race is present if two threads access the same memory, at least one writes,
without synchronization, and at least one is not atomic. Procedure:

1. Identify all shared mutable state: `__shared__` arrays, global counters,
   flags, output buffers with overlapping regions.
2. For each, list the readers/writers and the synchronization between them.
3. Ask: are they in the same block? Same warp? Different blocks?
   - Same block: shared memory + `__syncthreads()` is enough.
   - Different blocks: needs atomics or a separate kernel.
4. Run `racecheck`; then run the kernel 100× and compare outputs bitwise.
5. Reproduce under load (more blocks, smaller data → more interleavings).

Common false friends:

- `volatile` does not make a race safe; it only prevents some compiler
  optimizations.
- `__syncthreads()` does not order accesses across blocks.
- Atomics are indivisible but unordered unless you request ordering.
- `printf`/timing can change scheduling and hide the bug ("Heisenbug").

## 11.5 Floating-point on the GPU

CUDA follows IEEE-754 with some device-specific defaults:

| Format | Bits | Notes |
|---|---|---|
| FP64 | 64 | 1/32–1/64 throughput on consumer GPUs |
| FP32 | 32 | 24-bit significand, ~7 decimal digits |
| TF32 | 19 | 10-bit significand, tensor cores only |
| FP16/BF16 | 16 | tensor cores; BF16 has FP32 exponent range |
| FP8/FP4 | 8/4 | newest tensor cores; model-dependent |

Key facts:

- Addition/multiplication are correctly rounded (RN) by default.
- **FMA contraction** changes results: `a*b+c` computed as one fused op has one
  rounding instead of two. It is faster and usually *more* accurate, but it is
  not bitwise identical to separate ops.
- `--use_fast_math` enables approximately-rounded division/sqrt, flushes
  denormals to zero, and disables some IEEE behaviors. Never use it for
  financial or scientific code that depends on exactness.
- Reduction order matters: FP addition is not associative. Different block
  counts produce different last-bit results.
- `atomicAdd(float)` order is nondeterministic.

Precision techniques:

```cpp
// compensated (Kahan) summation
float sum = 0.f, c = 0.f;
for (...) {
    float y = x - c;
    float t = sum + y;
    c = (t - sum) - y;
    sum = t;
}

// double-precision accumulation for float data
double dsum = 0.0;
for (...) dsum += (double)x[i];
```

Use mixed precision deliberately: accumulate in FP32 while multiplying in
FP16/BF16 (tensor cores do this natively) to keep range and reduce error.

## 11.6 Testing strategy

1. **Reference implementation** on the CPU, same algorithm, `double` if
   possible.
2. **Edge cases**: `n = 0, 1, 31, 32, 33, 1024, 1025`, non-multiples of block
   size and of 4/8/16, negative values, NaN/Inf inputs if relevant.
3. **Randomized tests** with a fixed seed; compare within a tolerance that
   reflects the algorithm (e.g., relative 1e-5 for FP32 sums of moderate size).
4. **Determinism test**: run twice, compare bitwise (if determinism is a
   requirement).
5. **Sanitizer run** as part of CI or a `make san` target.
6. **Performance regression test** with a generous threshold, on a fixed
   machine.

```cpp
bool close(float a, float b, float rel = 1e-5f, float abs = 1e-6f) {
    return fabsf(a - b) <= fmaxf(abs, rel * fmaxf(fabsf(a), fabsf(b)));
}
```

## 11.7 Bug catalog

| Symptom | Likely cause | Fix |
|---|---|---|
| Wrong for large `n`, right for small | missing bounds check | guard every access; grid-stride loop |
| Works with 1 block, fails with many | inter-block race | atomics or multi-kernel |
| Hangs | divergent `__syncthreads()`, spin-wait between blocks | make barriers uniform; cooperative launch |
| Garbage values | uninitialized shared/local | initialize; `initcheck` |
| Slight numeric differences | reduction order, FMA, fast math | define tolerance; avoid fast math |
| Random crash later | earlier OOB write | `memcheck`, guard buffers |
| `illegal address` at a plausible index | pointer arithmetic on the wrong type, or freed buffer | check sizes/types; `compute-sanitizer` |
| Performance halves after a change | register spill / bank conflict / occupancy drop | `ptxas -v`, `ncu` |
| Kernel killed after ~2 s | WDDM TDR (see 09) | chunk the work |
| Works on Linux, fails on Windows | default stream semantics, TDR, WDDM memory limits | explicit streams; smaller launches |

## 11.8 Debug build vs release build

| Flag | Effect | Use |
|---|---|---|
| `-G` | device debug, no optimization, extra checks | debugging only (very slow) |
| `-lineinfo` | source mapping for profilers, minimal cost | always in dev/profiling |
| `-g` | host debug info | debugging host code |
| `-O3` | optimized | release/benchmarks |
| `-Xptxas -v` | resource usage report | every build during tuning |
| `--use_fast_math` | fast but non-IEEE | only with numerical sign-off |

A bug that disappears with `-G` or `-O3` is almost always a race or an
out-of-bounds access, not a compiler bug.

## 11.9 Reproducing intermittent failures

- Increase the number of blocks and reduce work per block → more interleavings.
- Run many iterations in one process (context reuse) rather than restarting.
- Add `cudaDeviceSynchronize()` at suspect points to bisect where state
  diverges (then remove).
- Compare intermediate buffers after each phase.
- Use `compute-sanitizer` even if it is slow; it deterministically catches
  many races.
- Keep a failing seed/input in a test.

## 11.10 Takeaways

1. Sanitizers first, profiling second, optimization last.
2. Every access needs a bounds check unless the launch guarantees coverage.
3. Inter-block dependencies are the most common source of wrong results.
4. Floating point is not associative; define tolerances and avoid fast math
   unless you accept the numerical contract.
5. A bug that changes behavior between builds is a memory bug.
