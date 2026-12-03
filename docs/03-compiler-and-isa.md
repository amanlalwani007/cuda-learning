# 03 — Compilation, PTX, and SASS

> **Why this matters:** understanding what `nvcc` actually emits explains JIT
> delays, `sm_XX` mismatches, register spills, and why "the same code" is fast
> on one GPU and slow on another.

## 3.1 The toolchain pipeline

`nvcc` is a driver that orchestrates several tools:

```
hello.cu
│
├─ host preprocessor + host compiler (cl.exe / gcc / clang)
│    └─ host object with stub registrations + embedded fatbin
│
└─ device path
     ├─ cicc  (NVVM IR, LLVM-based)  →  PTX (virtual ISA, text)
     ├─ ptxas                        →  SASS (real ISA, binary/cubin)
     └─ fatbinary                    →  fatbin section in the host binary
```

At runtime the CUDA driver:

1. Finds the fatbin in the host image at load time.
2. Selects the cubin whose `sm_XX` matches the GPU (best match).
3. If no exact cubin exists but PTX is embedded, **JIT-compiles** PTX for the
   running GPU (cached under `%LOCALAPPDATA%\NVIDIA\ComputeCache` on Windows,
   `~/.nv/ComputeCache` on Linux).
4. Uploads the code and relocates constants/globals into the context.

Implications:

- Shipping PTX increases compatibility range but costs first-run JIT time and
  gives the driver less information to optimize with.
- A binary compiled only for `sm_89` will refuse to run on `sm_90` (and vice
  versa). "Forward compatibility" means newer drivers can run older *PTX*, not
  newer SASS on older GPUs.

## 3.2 Architecture flags

```sh
nvcc -arch=sm_89 app.cu            # SASS for Ada
nvcc -arch=native app.cu           # detect local GPU (CUDA ≥ 11.5)
nvcc -arch=sm_90a app.cu           # Hopper "a" variant: arch-specific features
nvcc -gencode arch=compute_89,code=sm_89 \
     -gencode arch=compute_89,code=compute_89 app.cu
```

The `compute_XX` / `sm_XX` distinction:

- `compute_XX` = PTX virtual architecture.
- `sm_XX` = SASS binary architecture.
- `code=compute_XX` embeds PTX for JIT; `code=sm_XX` embeds SASS.
- The `a` suffix (`sm_90a`) allows instructions that are not forward
  compatible (e.g., `wgmma`), so those binaries are tied to that family.

Fatbinaries with many targets get large; production builds usually ship one
SASS target per supported generation plus one PTX fallback.

## 3.3 Reading compiler diagnostics

```sh
nvcc -O3 -Xptxas -v -lineinfo app.cu -o app
```

```
ptxas info : Used 40 registers, 5120 bytes smem, 0 bytes spill stores,
             0 bytes spill loads
ptxas info : Function properties for _Z6reducePKfPfi
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
```

Interpretation:

- **registers/thread** drives occupancy (see 02).
- **spill stores/loads > 0** means local memory traffic in the hot path —
  often a 2–10× slowdown. Causes: too many live values, arrays indexed at
  runtime, large unrolled loops, aggressive `__launch_bounds__`.
- **stack frame > 0** means local arrays/calls; also spills.

Spills are cached in L1/L2, so small spills in a memory-bound kernel may be
invisible; large spills in a compute-bound kernel are fatal.

## 3.4 Generated code: PTX vs SASS

PTX is a typed, virtual ISA with virtual registers:

```ptx
ld.global.nc.f32  %f1, [%rd1];      // non-coherent (read-only) load
mul.f32           %f2, %f1, %f0;
add.f32           %f3, %f2, %f4;
st.global.f32     [%rd2], %f3;
```

SASS is what the SM executes (Volta+ example):

```sass
LDG.E.128 R4, [R2]        ; 128-bit global load
FFMA R6, R4, R7, R8       ; fused multiply-add
STG.E.128 [R10], R6
```

Useful tools:

```sh
cuobjdump -sass app        # disassemble embedded SASS
cuobjdump -ptx app         # embedded PTX
cuobjdump -res-usage app   # registers, smem, stack per kernel
nvdisasm app.cubin         # if you have a cubin
```

Things to look for in SASS:

- `LDG.E.128` (vectorized 16-byte loads) vs many `LDG.E` (scalar).
- `FFMA` (fused) vs separate `FMUL` + `FADD` — ensure FMA contraction is on.
- `LDL/STL` — local memory (spills), a red flag.
- `BAR.SYNC` frequency — too many barriers serialize the block.
- `SHFL` in reductions — the good path.

## 3.5 Separate compilation and device linking

By default `nvcc` compiles each `.cu` in isolation. If device functions are
called across translation units, enable relocatable device code:

```sh
nvcc -rdc=true -dc a.cu
nvcc -rdc=true -dc b.cu
nvcc -rdc=true a.o b.o -o app
```

`-rdc=true` disables some cross-file inlining and can hurt performance; prefer
header-only `__forceinline__` device functions or unity builds for hot code.
`-dlto` (device link-time optimization) recovers some of it on newer toolkits.

## 3.6 Host/device code interleaving rules

- `__global__` functions launch kernels; they cannot be called from device
  code (except dynamic parallelism, rarely worth it).
- `__device__` functions run on the GPU, may be inlined; they cannot access
  host memory except via mapped pointers.
- `__host__ __device__` compiles for both; avoid STL and exceptions inside.
- Lambdas need `--extended-lambda` to be usable in device code.
- Virtual functions, RTTI, and exceptions are not supported on device;
  `std::` containers cannot be used inside kernels (allocate on host, pass
  pointers).

## 3.7 Optimization flags worth knowing

| Flag | Effect |
|---|---|
| `-O3` | host + aggressive device optimization (default for device is `-O3`-ish) |
| `-lineinfo` | line mapping for profilers; tiny/no runtime cost |
| `-G` | device debug build: disables optimizations, adds checks (slow) |
| `-g` | host debug info |
| `--use_fast_math` | implies `--prec-div=false --prec-sqrt=false --ftz=true --fmad=true`; changes numerics |
| `-ftz=true` | flush denormals to zero |
| `--fmad=true` | allow FMA contraction (default) |
| `-Xptxas -O3` | ptxas optimization level |
| `-maxrregcount=N` | cap registers (can cause spills) |
| `-Xcompiler "/O2"` | pass flags to MSVC on Windows |
| `-Xcompiler -fPIC` | position-independent code (Linux shared libs) |

Never enable `--use_fast_math` on code that needs IEEE semantics (denormals,
precise division/sqrt). It is a *numerical* decision, not just a speed knob.

## 3.8 `__launch_bounds__` and register pressure

```cpp
__global__ void __launch_bounds__(256, 4) k(...) { ... }
// 256 threads/block, at least 4 blocks/SM => <= 64 regs/thread
```

The compiler uses this to constrain register allocation. If the code needs
more, it spills. Check `-Xptxas -v` after adding it; sometimes a small spill
buys much better occupancy, sometimes it is a net loss.

## 3.9 Inline PTX

Rare, but occasionally needed for instructions the compiler will not emit:

```cpp
__device__ unsigned smid() {
    unsigned r;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
    return r;
}
```

Inline PTX is not portable across architectures and defeats compiler analysis;
use intrinsics (`__shfl_*`, `__ldg`, `__ballot_sync`) whenever one exists.

## 3.10 CMake integration

```cmake
cmake_minimum_required(VERSION 3.24)
project(cuda_learning LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 89)          # or "native"
add_executable(hello hello.cu)
target_compile_options(hello PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
    --use_fast_math -Xptxas=-v>)
```

`CMAKE_CUDA_ARCHITECTURES` handles the `-gencode` flags. On Windows, CMake
needs the CUDA toolkit and a matching MSVC; verify with
`cmake --version`, `nvcc --version`, and `cl` in the same shell.

## 3.11 Build hygiene for learning projects

- One kernel per file early on; split when compile times hurt.
- Always build with `-lineinfo` for profiling; add `-G` only for debugging.
- Keep a `make san` target that runs `compute-sanitizer ./app`.
- Compile for `native` while learning; pin `sm_XX` for distribution.
- Check `ptxas -v` after every significant kernel change; a sudden register
  jump usually precedes a performance cliff.

## 3.12 Takeaways

- `nvcc` = host compiler + cicc (PTX) + ptxas (SASS) + fatbin.
- PTX is portable and JIT-able; SASS is hardware-specific.
- Register pressure and spills are visible in `ptxas -v` and SASS.
- `-arch`/`-gencode` decisions determine compatibility and JIT behavior.
