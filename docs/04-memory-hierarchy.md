# 04 — The Memory Hierarchy

> **Why this matters:** almost every real kernel is limited by memory traffic,
> not arithmetic. The difference between 20% and 90% of peak bandwidth is
> usually one access-pattern change, not more threads.

## 4.1 The spaces and their contracts

| Space | Declared / allocated | Scope | Cached | Writable by |
|---|---|---|---|---|
| Registers | `int x` | thread | — | thread |
| Local | spills, runtime-indexed arrays | thread | L1/L2 | thread |
| Shared | `__shared__`, `extern __shared__` | block | on-chip (SRAM) | block |
| Global | `cudaMalloc`, `__device__` | grid + host | L2 (and L1 since Volta) | all |
| Constant | `__constant__` | grid | constant cache | host |
| Texture | texture objects | grid | texture cache | read-only |
| Host pinned | `cudaMallocHost` | grid (mapped) | none | both |

There is no automatic coherence between host and device caches. You explicitly
copy or map; see 10-virtual-memory.

## 4.2 Global memory transactions

The DRAM/L2 interface moves **32-byte sectors**. A warp memory instruction is
split into requests based on which sectors its 32 lanes touch. Two metrics
matter:

- **sectors per request** (minimum for 32 lanes × 4 B = 128 B is 4 sectors),
- **bytes used per sector** (100% ideal; 1/8 means 8× wasted traffic).

Example, 32 threads each loading one `float`:

| Access pattern (lane index → address) | Sectors touched | Efficiency |
|---|---|---|
| `a[base + lane]` | 4 × 32 B | 100% |
| `a[base + 2*lane]` (8-byte stride) | 8 | 50% |
| `a[base + 32*lane]` (128-byte stride) | 32 | 12.5% |
| `a[base + lane*33]` | ~32 | ~12.5% |
| `a[base]` (broadcast) | 1 | 100% (multicast) |

The hardware may merge requests within a warp and across warps in L2, but you
cannot rely on that for a stride-32 pattern. The fix is always structural:
transpose, tile through shared memory, or change the data layout.

## 4.3 Alignment and vector loads

The compiler can merge adjacent loads into wider ones (`LDG.E.128` for
`float4`) only if the pointer is suitably aligned and the compiler can prove
adjacency.

```cpp
// 16-byte aligned access, one instruction per 4 floats
__global__ void scale4(float4 *p, int n4, float a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 v = p[i];
        v.x *= a; v.y *= a; v.z *= a; v.w *= a;
        p[i] = v;
    }
}
```

Rules:

- `cudaMalloc` returns 256-byte aligned memory; offsets you add must preserve
  the alignment you want (`float4*` requires 16 B).
- `float2`/`float4` reduce instruction count, register pressure may rise.
- Struct-of-arrays beats array-of-structs unless you load whole structs:
  `soa.x[i]` is coalesced; `aos[i].x` is not.
- Use `__restrict__` and `const` to help the compiler vectorize and use
  read-only loads.

## 4.4 Cache behavior and cache operators

Since Volta, global loads are cached in L1 by default (`ld.global.ca`). You can
hint the intended behavior:

| PTX / intrinsic | Meaning |
|---|---|
| `ld.global.ca` | cache at all levels (default) |
| `ld.global.cg` | cache in L2 only (bypass L1) |
| `ld.global.cs` | streaming: evict-first (data used once) |
| `st.global.cs` | streaming store |
| `ld.global.nc` / `__ldg` | non-coherent/read-only path |
| `st.global.wt` | write-through to system memory |

Use cases:

- **Streaming kernels** (copy, elementwise): `.cs` avoids polluting L1/L2 with
  data that will never be reused.
- **Read-only, aliasing-free inputs**: `const __restrict__` lets the compiler
  emit `LDG` through the read-only path, which has a separate cache port and
  can improve throughput.
- **Scratch data written once, read once**: streaming stores can help; measure.

Syntactic sugar:

```cpp
float v = __ldg(&in[i]);                 // read-only cache
__stcs(&out[i], v);                      // streaming store
__ldcg(&in[i]);                          // cache global (L2) only
```

## 4.5 Locality: L1 vs L2 vs DRAM

The cache hierarchy only helps if there is reuse:

- **L1** is per-SM and small. Reuse must be within a block/SM and close in
  time.
- **L2** is shared by all SMs; reuse across blocks helps if the working set
  fits and blocks run roughly together.
- **DRAM** is the fallback; every wasted byte shows up directly in time.

Stencil and matrix kernels exploit **spatial locality**: neighboring outputs
read overlapping inputs. With tiling, the overlap is captured in shared memory
or L1; without it, each input is fetched from DRAM repeatedly.

L2 persistence (CUDA 11+, A100+) lets you pin a region:

```cpp
cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, bytes);
cudaStreamAttrValue attr{};
attr.accessPolicyWindow.base_ptr  = ptr;
attr.accessPolicyWindow.num_bytes = bytes;
attr.accessPolicyWindow.hitRatio  = 1.0f;
attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
```

Only worth it for repeatedly accessed data (weights, lookup tables) that would
otherwise be evicted by streaming traffic.

## 4.6 Shared memory in depth

Shared memory is a per-SM SRAM divided into **32 banks**, each 4 bytes wide
(modern architectures; bank width is fixed at 4 B). A warp's shared access is
conflict-free if all 32 lanes hit distinct banks, or if multiple lanes hit the
**same address** (broadcast).

Address → bank mapping for `float` arrays:

```
bank(address) = (address / 4) % 32 = element_index % 32
```

Row-major `float s[32][32]`:

```
lane t reads s[t][k]  → index = t*32 + k → bank = (t*32 + k) % 32 = k
```

All lanes hit bank `k` → **32-way conflict** → 32 cycles instead of 1.

Padding fixes it:

```
float s[32][33]: bank = (t*33 + k) % 32 = (t + k) % 32 → distinct per lane
```

Other conflict shapes:

| Pattern | Conflict |
|---|---|
| `s[lane]` | none |
| `s[lane*2]` | 2-way (16 banks used twice) |
| `s[lane*32]` | 32-way |
| `s[lane + 1]` | none (shifted) |
| `s[0]` for all lanes | broadcast, free |

Transposes and strided tiles are the usual offenders; adding one column of
padding is the standard fix. For 2D tiles used in both row and column access,
use **swizzled** indexing or XOR-based layouts to avoid conflicts in both
directions (CUTLASS does this systematically).

Shared memory is also the staging ground for **asynchronous copies**
(`cp.async` on sm_80+, TMA on sm_90+), which move global→shared without
occupying registers.

### Dynamic shared memory

```cpp
extern __shared__ float tile[];        // size passed at launch
kernel<<<grid, block, block.x * block.y * sizeof(float)>>>(...);
```

You can overlay different phases on one buffer (`float* a = tile;
int* b = (int*)(tile + n);`) — a common trick to fit larger tiles. Always
respect alignment (16 B for vector types).

## 4.7 Local memory

Local memory is per-thread and physically lives in global memory (cached in
L1/L2). It appears when:

- a per-thread array is indexed with a runtime value,
- the compiler runs out of registers (spills),
- you take the address of a local variable that must live in memory.

Local memory is not slow like DRAM if it hits L1, but spills in hot loops
usually cost 20–50%. Detect with `-Xptxas -v` and inspect SASS for `LDL/STL`.

## 4.8 Constant and texture memory

**Constant memory** (64 KB per module) is optimized for warp-uniform reads:

```cpp
__constant__ float coeff[256];
cudaMemcpyToSymbol(coeff, h_coeff, sizeof(coeff));
```

If all lanes read the same index, it is as fast as a register (broadcast).
Divergent indices serialize through the constant cache — use global memory for
per-thread lookups.

**Texture memory** provides hardware interpolation, normalized coordinates,
border clamping, and a separate cache path. In compute it is mostly obsolete
(`__ldg` covers read-only caching), but it remains useful for image kernels
with bilinear sampling and for some irregular read patterns with strong 2D
locality.

## 4.9 Access-pattern gallery

### Matrix transpose (naive vs tiled)

```cpp
// naive: column reads are uncoalesced (stride N)
out[c * N + r] = in[r * N + c];

// tiled: coalesced reads and writes, shared memory handles the transpose
__global__ void transpose(const float *in, float *out, int N) {
    __shared__ float tile[32][33];            // padding avoids bank conflicts
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    tile[threadIdx.y][threadIdx.x] = in[y * N + x];
    __syncthreads();
    x = blockIdx.y * 32 + threadIdx.x;
    y = blockIdx.x * 32 + threadIdx.y;
    out[y * N + x] = tile[threadIdx.x][threadIdx.y];
}
```

Without padding, the read `tile[threadIdx.x][threadIdx.y]` has a 32-way bank
conflict; with `[32][33]` it is conflict-free.

### SoA vs AoS

```cpp
struct AoS { float x, y, z; };
AoS *a;                       // a[i].x: stride 3 floats → ~33% efficiency
struct SoA { float *x, *y, *z; };
SoA s;                        // s.x[i]: fully coalesced
```

### Vectorized elementwise

```cpp
float4 v = in4[i];
out4[i] = make_float4(f(v.x), f(v.y), f(v.z), f(v.w));
```

Four times fewer memory instructions and index calculations, at the cost of
more registers and a stricter alignment requirement.

## 4.10 Measuring achievable bandwidth

```cpp
__global__ void copy(float4 *dst, const float4 *src, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) dst[i] = src[i];
}
```

Time with events, compute `bytes / seconds`, compare to the theoretical
bandwidth. On an RTX 4050 expect roughly 150–180 GB/s for a well-formed copy
(theoretical ~192 GB/s). If you get 60 GB/s, suspect:

- size too small (launch overhead, cold caches),
- unaligned or scalar accesses,
- not enough blocks/warps (underfilled GPU),
- power/thermal throttling,
- other processes using the GPU.

`ncu --section MemoryWorkloadAnalysis` reports DRAM throughput as a percentage
of peak, plus L1/L2 hit rates and sector efficiency.

## 4.11 Allocation, alignment, and page behavior

- `cudaMalloc` is synchronizing in the legacy sense and can be slow; avoid it
  in hot loops.
- `cudaMallocAsync` (11.2+) uses stream-ordered pools; ideal for per-iteration
  scratch buffers.
- Allocations are 256 B aligned; `cudaMallocManaged` similarly.
- Large allocations may trigger WDDM eviction of other processes' memory.
- VRAM oversubscription (especially with managed memory) causes page migration
  and unpredictable slowdowns.

## 4.12 ECC and its cost

Data-center GPUs with ECC enabled reserve memory and can have slightly lower
effective bandwidth. On GeForce, ECC is generally not user-configurable. Check
`nvidia-smi -q` if numbers seem off from published specs.

## 4.13 Takeaways

1. 32-byte sectors are the unit of waste; design for coalescing.
2. Stride-1-ish access, SoA layout, vector loads, `__restrict__`.
3. Shared memory is fast only if bank-conflict-free; pad or swizzle.
4. Tiling converts DRAM reuse into on-chip reuse — the core GPU optimization.
5. Measure achieved bandwidth against peak before optimizing anything else.
