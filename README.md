# CUDA Learning

Scratchpad for learning CUDA.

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
