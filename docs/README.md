# CUDA & GPU System Internals — Topic-Wise Tutorial

A deep, topic-per-file guide to CUDA programming and the system internals
underneath it. Written for a modern Windows/WDDM laptop GPU (RTX 40-series,
compute capability 8.9) with notes where data-center hardware differs.

## Reading paths

**New to CUDA** (in order):
1. [01 — GPU Hardware Architecture](01-gpu-architecture.md)
2. [02 — The Execution Model](02-execution-model.md)
3. [03 — Compilation, PTX, and SASS](03-compiler-and-isa.md)
4. [04 — The Memory Hierarchy](04-memory-hierarchy.md)
5. [05 — Synchronization, Memory Model, Atomics](05-synchronization-and-atomics.md)
6. [06 — Kernel Patterns](06-kernel-patterns.md)

**Performance-focused**:
- 04, 05, then [08 — Performance Engineering and Profiling](08-performance-and-profiling.md),
  using [06 — Kernel Patterns](06-kernel-patterns.md) as worked examples.

**Systems-focused**:
- [09 — Driver Internals and Windows/WDDM](09-driver-internals-and-windows.md)
- [10 — GPU Virtual Memory and Unified Memory](10-virtual-memory-and-unified-memory.md)
- [03 — Compilation, PTX, and SASS](03-compiler-and-isa.md)

**Practical**:
- [07 — Streams, Events, Asynchronous Execution](07-streams-and-graphs.md)
- [11 — Debugging, Testing, Numerical Correctness](11-debugging-and-numerics.md)
- [12 — Cheat Sheet, Limits, Glossary](12-cheatsheet-and-glossary.md)

## All chapters

| # | Chapter | What you get |
|---|---|---|
| 01 | [GPU Hardware Architecture](01-gpu-architecture.md) | SMs, warps, memory hierarchy, compute capabilities |
| 02 | [The Execution Model](02-execution-model.md) | grids/blocks/warps, occupancy math, divergence, tail effects |
| 03 | [Compilation, PTX, and SASS](03-compiler-and-isa.md) | nvcc pipeline, arch flags, spills, reading SASS |
| 04 | [The Memory Hierarchy](04-memory-hierarchy.md) | coalescing, sectors, bank conflicts, tiling, vector loads |
| 05 | [Synchronization, Memory Model, Atomics](05-synchronization-and-atomics.md) | barriers, fences, races, atomics, cooperative groups |
| 06 | [Kernel Patterns](06-kernel-patterns.md) | reduction, scan, matmul, stencil, histogram, transpose |
| 07 | [Streams, Events, Asynchronous Execution](07-streams-and-graphs.md) | streams, pinned memory, overlap, graphs, pools |
| 08 | [Performance Engineering and Profiling](08-performance-and-profiling.md) | roofline, stalls, ncu/nsys, benchmarking, case studies |
| 09 | [Driver Internals and Windows/WDDM](09-driver-internals-and-windows.md) | stack, launch path, TDR, Xid, VRAM management |
| 10 | [GPU Virtual Memory and Unified Memory](10-virtual-memory-and-unified-memory.md) | MMU, pinning, UVM/HMM, prefetch, VMM |
| 11 | [Debugging, Testing, Numerical Correctness](11-debugging-and-numerics.md) | sanitizers, gdb, races, floating point |
| 12 | [Cheat Sheet, Limits, Glossary](12-cheatsheet-and-glossary.md) | API reference, formulas, decision tree, glossary |

## Conventions

- Code is C++17 with CUDA ≥ 11 unless noted; `sm_89` is used as the example
  target, features are marked with the compute capability that introduced them.
- "Query it" means use `cudaDeviceProp`; hardware numbers vary by SKU.
- Snippets assume the `CUDA_CHECK` macro and a 1D grid-stride layout unless the
  example says otherwise.

## Companion code

- [`../hello.cu`](../hello.cu) — first kernel.
- [`../Makefile`](../Makefile) — build/run convenience.
