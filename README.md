# CUDA Learning

Scratchpad for learning CUDA, plus a full tutorial on CUDA and GPU system
internals.

## Contents

- [docs/cuda-tutorial.md](docs/cuda-tutorial.md) — complete tutorial: execution
  and memory models, core kernel patterns (reduction, tiled matmul, stencil),
  streams and graphs, profiling, and the driver/launch/memory internals below
  the CUDA API.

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
