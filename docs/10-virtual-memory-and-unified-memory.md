# 10 — GPU Virtual Memory and Unified Memory

> **Why this matters:** every pointer you pass to a kernel is a virtual
> address, every "out of memory" is a residency decision, and every unified
> memory page fault is a driver round trip. Understanding the MMU explains
> latency spikes that no kernel tuning will fix.

## 10.1 The GPU address space

- Each CUDA context has its own **GPU virtual address space**.
- Addresses are translated by the **GPU MMU** using page tables (multi-level,
  typically 4 KB / 64 KB / 2 MB pages).
- Page tables can live in system memory and are cached in GPU TLBs.
- A translation miss causes a page-table walk (hundreds of cycles) or, if the
  page is not resident, a **fault** handled by the driver.

```cpp
void *p;
cudaMalloc(&p, bytes);       // returns a GPU virtual address
cudaPointerGetAttributes(&attr, p);
// attr.type == cudaMemoryTypeDevice, attr.device == 0
```

Pointers are context-local. Passing a device pointer to another process
requires IPC handles; passing a host pointer to a kernel requires it to be
pinned/mapped or unified.

## 10.2 Pinning, DMA, and mapped memory

The GPU's copy engines are DMA hardware: they need physical addresses that
cannot be paged out.

| Host allocation | Async copy | Kernel access | Notes |
|---|---|---|---|
| `malloc` (pageable) | not truly async (bounce buffer) | no | default |
| `cudaMallocHost` | yes | via `cudaHostGetDevicePointer` if mapped | page-locked, non-swappable |
| `cudaHostAlloc(..., cudaHostAllocMapped)` | yes | yes (zero-copy) | PCIe latency per access |
| `cudaMallocManaged` | n/a | yes | migrates on demand |

Zero-copy is a real technique for small, read-only data. For streaming data it
is much slower than staging into VRAM, because every access crosses PCIe.

Pinned memory also enables:
- `cudaHostRegister` to pin an existing range (careful: alignment/size rules),
- `cudaMemcpyAsync` overlap with compute,
- mapped access for peer devices and some libraries.

## 10.3 BAR and ReBAR

**BAR1** is the PCIe aperture through which the CPU can access GPU memory.
Traditionally it is a small window (256 MB), so only a fraction of VRAM is
CPU-visible at once.

**Resizable BAR (ReBAR)** lets firmware expose the whole VRAM. Effects:

- Faster CPU writes/reads to mapped VRAM (e.g., small updates, D3D resources).
- Better peer-to-peer and some unified-memory paths.
- No effect on kernel bandwidth (kernels access VRAM directly, not via BAR).

Check with `nvidia-smi -q | findstr "BAR"` or GPU-Z.

## 10.4 Unified memory: the mechanism

`cudaMallocManaged` creates a managed allocation usable by both CPU and GPU:

```cpp
float *u;
cudaMallocManaged(&u, bytes);
cpu_init(u, n);                  // pages may start in system RAM
kernel<<<g, b>>>(u, n);          // faults pages into VRAM as touched
cudaDeviceSynchronize();
cpu_read(u);                     // faults pages back (if migrated)
```

With HMM (Heterogeneous Memory Management) on Linux:

- Managed memory is mapped into the process's CPU page tables.
- GPU page faults are handled by the driver: migrate the page, update GPU page
  tables, retry the faulting instruction.
- CPU access to a page currently in VRAM triggers a migration back (or a
  remote mapping on systems with coherent interconnects).

On Windows/WDDM, unified memory works but with a coarser, more conservative
implementation; concurrent host/device access to the same pages is restricted.

Cost model:

- A fault is ~µs–ms depending on migration size; a page-table walk is ~hundreds
  of cycles.
- Thrashing (alternating CPU/GPU access) destroys performance; each access can
  migrate a page.
- Prefetching converts per-page faults into batched migrations.

## 10.5 Advising and prefetching

```cpp
cudaMemPrefetchAsync(u, bytes, device, stream);       // batch migration
cudaMemPrefetchAsync(u, bytes, cudaCpuDeviceId, stream); // back to CPU

cudaMemAdvise(u, bytes, cudaMemAdviseSetReadMostly, device);
cudaMemAdvise(u, bytes, cudaMemAdviseSetPreferredLocation, device);
cudaMemAdvise(u, bytes, cudaMemAdviseSetAccessedBy, device);
cudaMemAdvise(u, bytes, cudaMemAdviseUnsetReadMostly, device);
```

- `ReadMostly` allows duplication: the GPU keeps a read-only copy while the CPU
  also maps it; writes invalidate copies.
- `PreferredLocation` avoids ping-pong for data that belongs on one processor.
- `AccessedBy` establishes a direct mapping so remote accesses do not fault
  (supported topologies only).

Prefetch is asynchronous on the stream; synchronize before timing.

## 10.6 Oversubscription

Managed memory can exceed VRAM: pages are evicted to system RAM and migrated
back on demand. This lets huge datasets run, but at PCIe speed (8–25 GB/s
effective) instead of VRAM speed, with fault overhead.

Rules:

- If the working set fits in VRAM, prefetch it and keep it there.
- If it does not, process in tiles that fit, with explicit staging.
- Do not benchmark oversubscribed managed memory and conclude "the GPU is
  slow"; you are measuring PCIe.

## 10.7 Multi-GPU and peer access

```cpp
int can;
cudaDeviceCanAccessPeer(&can, 0, 1);
cudaSetDevice(0);
cudaDeviceEnablePeerAccess(1, 0);
cudaMemcpyPeerAsync(dst, 1, src, 0, bytes, stream);
```

- Peer access lets GPU 0 read/write GPU 1's memory directly (P2P over PCIe or
  NVLink).
- On PCIe without ACS support/IOMMU configuration, P2P may be disabled; on
  Windows it is often unavailable for GeForce.
- Even when available, PCIe peer bandwidth is far below local VRAM; NVLink is
  the fast path.
- `cudaMemcpyPeerAsync` with peer access enabled can use copy engines; without
  it, the driver stages through host memory.

## 10.8 Virtual memory management API (VMM)

For advanced allocation control (large pages, aliasing, sharing):

```cpp
CUmemAllocationProp prop = {};
prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
prop.location.id = 0;

size_t granularity;
cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);

CUmemGenericAllocationHandle handle;
cuMemCreate(&handle, bytes, &prop, 0);

CUdeviceptr ptr;
cuMemAddressReserve(&ptr, bytes, 0, 0, 0);
cuMemMap(ptr, bytes, 0, handle, 0);
cuMemSetAccess(ptr, bytes, &accessDesc, 1);
```

Used by libraries and frameworks for:
- sharing memory across contexts/devices,
- sparse/aliased allocations,
- exact control over physical placement and page size (2 MB pages reduce TLB
  pressure),
- IPC without copying.

The runtime API's `cudaMallocAsync`/pools cover most application needs.

## 10.9 TLB behavior and page size

- Larger pages (2 MB) mean fewer TLB entries and fewer walks; VMM lets you get
  them deliberately.
- Random access over a huge region thrashes the TLB; sequential access is
  friendlier.
- Unified memory migrations are page-granular; scattered access patterns
  migrate scattered pages.

## 10.10 Memory allocation best practices

1. Allocate once, reuse buffers; allocation can synchronize.
2. Use pools (`cudaMallocAsync`) for temporaries in loops.
3. Keep the working set inside VRAM; check `cudaMemGetInfo` and
   `nvidia-smi` before blaming the kernel.
4. Prefer explicit `cudaMemcpy` for discrete GPUs; use managed memory for
   convenience/prototyping or when oversubscription is the point.
5. Prefetch managed data before kernels and before CPU access.
6. Free in reverse order at shutdown; a leaked allocation survives until
   context destruction.
7. On Windows, remember WDDM budgets and desktop usage reduce your usable VRAM.

## 10.11 Debugging memory problems

| Symptom | Tool |
|---|---|
| Illegal address, OOB | `compute-sanitizer --tool memcheck` |
| Uninitialized reads | `--tool initcheck` |
| Leaks | `cuda-memcheck --leak-check full` (older) / sanitizer leak check |
| Wrong pointer type (host vs device) | `cudaPointerGetAttributes` |
| Managed page thrash | Nsight Systems (migration/UM events), timing at page boundaries |
| VRAM exhaustion | `nvidia-smi`, `cudaMemGetInfo`, reduce allocations |

`compute-sanitizer` catches the bug at the exact access, with source line when
compiled with `-lineinfo -G`.

## 10.12 Takeaways

1. GPU pointers are virtual; the MMU and TLBs stand between you and DRAM.
2. Pinned memory is required for real async copies and mapped access.
3. Managed memory trades simplicity for page-fault cost; prefetch and advise.
4. Oversubscription runs at PCIe speed, not VRAM speed.
5. VMM gives page-size and placement control when the defaults are not enough.
