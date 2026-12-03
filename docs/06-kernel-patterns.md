# 06 — Kernel Patterns and Worked Examples

> **Why this matters:** most GPU work is one of a dozen patterns. Knowing the
> canonical shape (and its failure modes) gets you to a good kernel far faster
> than deriving from scratch.

All examples are self-contained kernels; host-side glue follows the
`CUDA_CHECK` macro in 02.

## 6.1 Elementwise (memory-bound baseline)

```cpp
__global__ void axpy(float a, const float *x, float *y, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x) {
        y[i] = a * x[i] + y[i];
    }
}
```

This kernel should hit ~60–90% of DRAM bandwidth. If it does not, the problem
is almost never arithmetic — check access pattern, alignment, occupancy, and
whether the arrays fit in cache.

Deep notes:

- 12 bytes moved per 1 flop → arithmetic intensity ~0.08 → bandwidth-bound.
- Use `float4` and `__ldg`/`__stcs` variants and measure.
- Launch `min(blocks_needed, SMs × 32)` blocks for grid-stride; more blocks
  than that adds scheduling overhead without benefit.

## 6.2 Reduction (three levels)

### Level 1: shared-memory tree (portable, clear)

See 05 §5.7. Complexity `O(n)` work, `O(log n)` depth, one atomic per block.

### Level 2: warp-first with vectorized loads

```cpp
__global__ void reduce_vec4(const float4 *in, float *out, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.f;
    for (; i < n4; i += blockDim.x * gridDim.x) {
        float4 v = in[i];                       // 16-byte load
        sum += v.x + v.y + v.z + v.w;
    }
    // warp reduce
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, off);

    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) warp_sums[wid] = sum;
    __syncthreads();

    if (wid == 0) {
        sum = (lane < blockDim.x / 32) ? warp_sums[lane] : 0.f;
        for (int off = 16; off > 0; off >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) atomicAdd(out, sum);
    }
}
```

Why it is faster: vector loads cut instruction count; warp shuffles replace
shared-memory round trips; one atomic per block.

### Level 3: multi-pass for determinism / huge arrays

For arrays larger than a grid can cover, or when you need deterministic order,
write per-block partials to a scratch buffer and reduce them in a second kernel
(possibly recursively). `cub::DeviceReduce::Sum` does exactly this and is
usually the right answer in production.

> **Measurement:** an optimized reduction of 2^27 floats on an RTX 4050 is
> bandwidth-bound (~170 GB/s). If your version is much slower, profile for
> shared-memory conflicts or too many atomics.

## 6.3 Matrix multiplication (the deep one)

`C = A × B`, `A`,`B`,`C` are `N×N`, row-major.

### 6.3.1 Naive (for reference only)

```cpp
__global__ void matmul_naive(const float *A, const float *B, float *C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float acc = 0.f;
        for (int k = 0; k < N; ++k)
            acc += A[row * N + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
}
```

Each thread reads `2N` floats from global memory; each element is fetched `N`
times. Arithmetic intensity ~2 flops / 8 bytes ≈ 0.25 → hopelessly
memory-bound, ~50–100× off peak.

### 6.3.2 Shared-memory tiling

```cpp
constexpr int T = 32;

__global__ void matmul_tiled(const float *A, const float *B, float *C, int N) {
    __shared__ float As[T][T];
    __shared__ float Bs[T][T];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * T + ty;
    int col = blockIdx.x * T + tx;
    float acc = 0.f;

    for (int t = 0; t < N / T; ++t) {
        As[ty][tx] = A[row * N + t * T + tx];
        Bs[ty][tx] = B[(t * T + ty) * N + col];
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < T; ++k)
            acc += As[ty][k] * Bs[k][tx];

        __syncthreads();
    }
    C[row * N + col] = acc;
}
```

Traffic: each tile is loaded once per block instead of once per thread →
global traffic drops by a factor of `T`. Intensity rises to ~`2T` flops per
byte-level? Precisely: per block, `2·T²` elements loaded and `2·T³` flops
performed (for that block's tile), so intensity scales with `T`.

Limits: `T=32` → `2 × 32 × 32 × 4 B = 8 KB` shared memory per block, 1024
threads; on Ada that is 1 block/SM. `T=16` gives 256 threads and multiple
blocks per SM. Both are reasonable; measure.

### 6.3.3 Register tiling (the real win)

Each thread computes a `TM×TN` sub-tile, so each shared-memory load feeds
multiple FMAs:

```cpp
constexpr int BM = 64, BN = 64, BK = 16, TM = 4, TN = 4;

__global__ void matmul_reg(const float *A, const float *B, float *C, int N) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    int tx = threadIdx.x, ty = threadIdx.y;       // blockDim = (16,16)
    int row0 = blockIdx.y * BM;
    int col0 = blockIdx.x * BN;

    float acc[TM][TN] = {};

    for (int k0 = 0; k0 < N; k0 += BK) {
        // cooperative load with 16x16 threads:
        //   64x16 tile of A: rows ty+i (i = 0,16,32,48), column tx
        //   16x64 tile of B: row ty, columns tx+j (j = 0,16,32,48)
        for (int i = 0; i < BM; i += 16)
            As[ty + i][tx] = A[(row0 + ty + i) * N + k0 + tx];
        for (int j = 0; j < BN; j += 16)
            Bs[ty][tx + j] = B[(k0 + ty) * N + col0 + tx + j];
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[TM], b[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[ty * TM + i][k];
            #pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = Bs[k][tx * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }

    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j)
            C[(row0 + ty * TM + i) * N + col0 + tx * TN + j] = acc[i][j];
}
```

Each `As`/`Bs` element is loaded from shared memory once and used `TM`/`TN`
times; each thread keeps `TM×TN` accumulators in registers. This is the shape
every high-performance GEMM uses (CUTLASS generalizes it). The snippet assumes
`N` is divisible by `BM`/`BN`/`BK`; add bounds checks for the general case.

Tuning parameters to sweep: `BM, BN, BK, TM, TN`, block shape, and whether to
double-buffer the shared tiles (`cp.async`) so the next tile loads while the
current one computes.

### 6.3.4 Tensor cores

For FP16/BF16/FP8 matmul, use `nvcuda::wmma` (sm_70+) or the lower-level
`mma.sync` / `wgmma` (sm_90) instructions:

```cpp
#include <mma.h>
#include <cuda_fp16.h>
using namespace nvcuda;

// Sketch: one warp (32 threads) per 16x16 output tile.
// Launch with blockDim = 32 and grid = (N/16, M/16). Real kernels assign
// multiple warp tiles per block and stage A/B through shared memory.
__global__ void wmma_gemm(const half *A, const half *B, float *C, int M, int N, int K) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.0f);

    int tile_m = blockIdx.y;   // 16-row band of C
    int tile_n = blockIdx.x;   // 16-column band of C

    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a, A + tile_m * 16 * K + k, K);
        wmma::load_matrix_sync(b, B + k * N + tile_n * 16, N);
        wmma::mma_sync(c, a, b, c);
    }
    wmma::store_matrix_sync(C + tile_m * 16 * N + tile_n * 16, c, N,
                            wmma::mem_row_major);
}
```

Tensor cores trade generality for throughput (often 10–100× over FP32 CUDA
cores for suitable shapes). They require aligned, tiled data; CUTLASS wraps
this complexity.

## 6.4 Transpose

Covered in 04 §4.9. The pattern:

- coalesced global read,
- padded shared tile to avoid bank conflicts,
- coalesced global write after transposing in shared memory.

For larger tiles or multiple elements per thread, swizzle the shared layout
instead of padding.

## 6.5 Stencil (halo loading)

```cpp
constexpr int BLOCK = 256;

__global__ void blur1d(const float *in, float *out, int n) {
    __shared__ float s[BLOCK + 2];
    int gid = blockIdx.x * BLOCK + threadIdx.x;
    int lid = threadIdx.x + 1;

    s[lid] = (gid < n) ? in[gid] : 0.f;
    if (threadIdx.x == 0)              s[0]        = (gid > 0) ? in[gid - 1] : 0.f;
    if (threadIdx.x == BLOCK - 1)      s[BLOCK + 1] = (gid + 1 < n) ? in[gid + 1] : 0.f;
    __syncthreads();

    if (gid < n)
        out[gid] = 0.25f * s[lid - 1] + 0.5f * s[lid] + 0.25f * s[lid + 1];
}
```

2D/3D versions load interior + halo (e.g., a `34×34` tile for a `32×32` output
with radius 1) and then compute from shared memory. Halo loading is the
stencil-specific form of tiling; without it, every output re-reads its
neighbors from global memory.

For very large stencils, consider blocking in time (temporal tiling) to keep
multiple time steps in shared memory.

## 6.6 Prefix scan (inclusive)

```cpp
__device__ float block_inclusive_scan(float v, float *s, int tid, int n) {
    s[tid] = v;
    __syncthreads();
    for (int d = 1; d < n; d <<= 1) {
        float t = (tid >= d) ? s[tid - d] : 0.f;
        __syncthreads();
        s[tid] += t;
        __syncthreads();
    }
    return s[tid];
}
```

`O(n log n)` work; Blelloch's up-sweep/down-sweep is `O(n)` work and is what
CUB uses. Multi-block scans require a second pass over block totals.

## 6.7 Histogram

Naive per-bin atomics into global memory serialize badly. Two fixes:

```cpp
// shared-memory privatization
__shared__ int hist[256];
for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
__syncthreads();
for (int i = threadIdx.x; i < n; i += blockDim.x) atomicAdd(&hist[data[i]], 1);
__syncthreads();
for (int i = threadIdx.x; i < 256; i += blockDim.x)
    if (hist[i]) atomicAdd(&out[i], hist[i]);
```

For few bins, keep per-warp or per-thread counts in registers (via shuffles)
and write once. For many bins, replicate the histogram per SM/block and merge
— conflict-free histogramming is a well-studied pattern.

## 6.8 Convolution

Small filters: tile the image into shared memory with a halo, then each thread
computes one output pixel from shared memory.

Large/separable filters: split into two 1D passes (rows then columns) — `O(k)`
instead of `O(k²)` work.

Deep-learning convolutions: implicitly-GEMM (im2col) or direct tensor-core
kernels (cuDNN). The tiling and halo reasoning is the same.

## 6.9 Choosing a pattern

| Problem shape | Pattern | Main concern |
|---|---|---|
| Elementwise | grid-stride, vectorized | bandwidth |
| Sum/min/max/count | tree reduction + warp shuffle | contention, atomics |
| Prefix sums, compaction | scan | barrier count, multi-pass |
| Dense linear algebra | tiled + register blocking (+ tensor cores) | shared memory, ILP, bank conflicts |
| Neighborhood ops | halo tiling | redundant halo traffic |
| Scatter/gather | sorting or bucketing first | uncoalesced access |
| Irregular graphs | CSR + warp-per-edge-list / frontier | load balance, divergence |

## 6.10 Takeaways

1. Elementwise → bandwidth; reductions → shuffles + one atomic per block.
2. GEMM = tiling × register blocking × (optionally) tensor cores.
3. Halo tiling generalizes shared-memory reuse to stencils and convolution.
4. Privatize atomics (per warp/block) before touching global counters.
5. Use CUB/CUTLASS/Thrust for production; hand-roll to learn.
