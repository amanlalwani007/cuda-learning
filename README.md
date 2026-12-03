# CUDA Learning

Scratchpad for learning CUDA, plus a full tutorial on CUDA and GPU system
internals.

## Contents

- [docs/](docs/README.md) — topic-wise, in-depth tutorial (12 chapters):
  hardware architecture, execution model, compiler/PTX/SASS, memory hierarchy,
  synchronization and atomics, kernel patterns, streams and graphs,
  performance and profiling, driver/WDDM internals, virtual and unified
  memory, debugging and numerics, plus a cheat sheet.

## Build and run

Requires the CUDA Toolkit (`nvcc` on `PATH`).

```sh
make        # builds build/hello
make run    # builds and runs
make clean  # removes build/
```

Or compile directly:

```sh
nvcc -O2 -o build/hello hello.cu
./build/hello
```
