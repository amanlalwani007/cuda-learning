# 01 — GPU Hardware Architecture

> **Why this matters:** every CUDA optimization is a statement about this
> hardware. If you know where the data lives, how wide the units are, and what
> the scheduler can hide, most "mysterious" performance behavior becomes
> predictable.

## 1.1 Two different machines

| | CPU | GPU |
|---|---|---|
| Goal | minimize latency of one thread | maximize throughput of many |
| Cores | 4–24 wide, OoO | thousands of narrow, in-order |
| Control | branch prediction, speculation | minimal; divergence costs |
| Caches | large, multi-level, latency-optimized | small, bandwidth-optimized |
| Latency hiding | caches + OoO | massive thread parallelism |
| Programming | MIMD-ish | SIMT |

A CPU core might have a 5-stage-deep out-of-order window of hundreds of
instructions. An SM has no out-of-order window at all: it relies on having
dozens of warps resident so that, when one stalls, another issues.

**Little's law for GPUs.** To sustain bandwidth `BW` at latency `L`, you need
this much data in flight:

```
bytes_in_flight ≈ BW × L
```

For 200 GB/s and 500 ns: 100 KB in flight. With 128-byte cache lines that is
~800 outstanding line requests, spread over all resident warps. This is why
"just launch more threads" often beats clever per-thread code.

## 1.2 Chip hierarchy

```
GPU package
├── GPC 0 ── TPC 0 ── SM 0 ... SM k
│            TPC 1 ── SM ...
├── GPC 1 ...
├── L2 cache slices (address-interleaved) + fabric
├── memory controllers → GDDR6 / HBM
├── copy engines (DMA)
├── display engine(s)
└── host interface: PCIe 4.0/5.0 x16, or NVLink on data-center parts
```

- **SM (Streaming Multiprocessor)** — the unit that executes CTAs. Everything
  you tune is a per-SM resource: registers, shared memory, warp slots.
- **GPC/TPC** — grouping for layout and rasterization; mostly transparent to
  CUDA, but affects L2/partition locality on large chips.
- **L2** — one logically shared cache, physically sliced and address-
  interleaved. On data-center parts it can be partitioned with MIG.
- **Copy engines** — independent DMA hardware for H2D/D2H and peer copies.
  Their existence is why `cudaMemcpyAsync` can overlap with compute.

## 1.3 Inside one SM

Representative Ampere/Ada SM (compute capability 8.x):

```
SM
├── 4 × SM partition (SMSP)
│   ├── warp scheduler (1 instruction/cycle issue)
│   ├── dispatch unit
│   ├── 32 × FP32 lanes (CUDA cores)
│   ├── 16 × FP32/INT32 shared lanes (Ampere) or dedicated INT32 (Ada)
│   ├── 4 × SFU (special function: rsqrt, sin, exp)
│   ├── 1 × tensor core (per partition, 4/SM)
│   └── register file slice (16K × 32-bit per partition)
├── 128 KB combined L1 data cache / shared memory
├── 4 × LD/ST units per partition
└── warp slots: up to 48 warps (1,536 threads) on consumer Ada
```

Key numbers to query rather than memorize:

```cpp
cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
p.multiProcessorCount;             // SMs
p.maxThreadsPerMultiProcessor;     // 1536 (Ada) / 2048 (H100)
p.regsPerMultiprocessor;           // 65536
p.sharedMemPerMultiprocessor;      // bytes
p.warpSize;                        // 32
p.memoryClockRate; p.memoryBusWidth;
p.l2CacheSize; p.persistingL2CacheMaxSize;
p.asyncEngineCount;
p.major * 10 + p.minor;            // compute capability, e.g. 89
```

## 1.4 Warps: the real unit of execution

Threads are a programming abstraction. The hardware issues instructions per
**warp** (32 threads):

- One instruction covers 32 lanes.
- Each lane has its own registers and predicate.
- A warp executes in one SM partition (its scheduler).
- Divergent branches split a warp into active masks; both paths run serially
  unless the compiler/hardware reconverges.

Consequences:

1. Partial warps waste lanes. Always launch block sizes that are multiples of
   32, and make the last block's tail cheap.
2. A block of 1 thread occupies a full warp slot for the whole block's life.
3. Per-thread cost is often really per-warp cost: one `if` per lane is one
   predicated instruction, not 32 branches.

Since Volta, warps have **independent thread scheduling**: lanes can diverge
and even make forward progress independently, which makes `__syncwarp()` and
the `_sync` shuffle intrinsics mandatory for correctness in divergent code.

## 1.5 The memory hierarchy, quantitatively

| Space | Where | Scope | Typical size | Latency | Bandwidth |
|---|---|---|---|---|---|
| Registers | SM | thread | ≤255/thread, 64K/SM | ~0 | ~50 TB/s-class aggregate |
| Shared memory | SM | block | up to 100–228 KB/SM | ~20–30 cycles | ~20 TB/s |
| L1 / texture | SM | SM | 128–256 KB | ~30–40 cycles | high |
| L2 | chip | GPU | 24–96 MB | ~150–250 cycles | several TB/s |
| VRAM | device | GPU | 6–80 GB | ~400–800 cycles | 192 GB/s (4050) … 3.3 TB/s (H100) |
| Host RAM (pinned, DMA) | system | GPU+CPU | GBs | µs | 8–64 GB/s over PCIe |
| Host RAM (pageable) | system | CPU | GBs | µs–ms (bounce buffer) | lower, not async |

Two rules follow:

- **Move less data.** A fused kernel that avoids a round trip through VRAM
  beats a beautifully optimized two-kernel pipeline.
- **Reuse at the right level.** Reuse within a thread → registers; within a
  block → shared memory; across blocks → L2 (if the access pattern is
  neighborhood-based).

DRAM bandwidth math:

```
bandwidth = 2 × memory_clock × bus_width / 8     (DDR)
RTX 4050 Laptop: 2 × 8 Gbps × 96 bit / 8 ≈ 192 GB/s
```

`smi` reports the memory clock in MHz; GDDR6 is quad-pumped relative to the
reported base in some tools, so trust `nvidia-smi -q -d CLOCK` or a bandwidth
microbenchmark over hand math.

## 1.6 Compute capabilities and what they gate

| CC | Example chips | Notable additions |
|---|---|---|
| 7.0 | V100 | independent thread scheduling, tensor cores (Volta) |
| 7.5 | T4/RTX 20 | FP16 tensor cores, Turing |
| 8.0 | A100 | TF32, async copy (`cp.async`), 3rd-gen tensor cores, MIG |
| 8.6 | RTX 30 | Ampere consumer |
| 8.9 | RTX 40 | Ada: FP8 tensor cores, larger L2, 4th-gen |
| 9.0 | H100 | thread block clusters, DSMEM, TMA, `wgmma`, FP8 |
| 10.0 | B200/GB200 | 5th-gen tensor cores, `tcgen05`, FP4 |
| 12.0 | RTX 50 (Blackwell) | consumer Blackwell |

`nvcc -arch=sm_XX` selects the ISA. Features are gated by compile target and
runtime GPU; code compiled for `sm_90` will not run on an `sm_89` GPU (though
PTX can be JIT-compiled *forward*, not backward).

## 1.7 Latency hiding in practice

An SM can host ~48 warps. If each warp has one independent long-latency load
in flight, that is 48 × 32 × 4 B = 6 KB per SM — far below the ~100 KB needed
by Little's law. So high-bandwidth kernels must give each warp **multiple
independent loads** (unrolling, vector loads, ILP), not just many warps:

```cpp
// 4 independent loads per thread before any use
float a0 = in[i], a1 = in[i + n], a2 = in[i + 2*n], a3 = in[i + 3*n];
out[i] = f(a0); out[i + n] = f(a1); ...
```

This is the difference between 40% and 90% of peak bandwidth on many
streaming kernels.

## 1.8 Multi-instance and partitioning

- **MIG** (A100/H100+): splits a GPU into isolated instances with dedicated
  SMs, L2 slices, and memory. Strong isolation, no peer access between
  instances by default.
- **Spatial sharing**: multiple contexts/processes interleave on the same SMs
  via the hardware scheduler (WDDM on Windows). Timing becomes noisy.
- **TCC** (Windows, data-center GPUs): GPU dedicated to compute, no display,
  no WDDM watchdog; GeForce cards cannot enable it.

## 1.9 Thermal, power, and clock reality (laptops)

The same binary runs at very different speeds depending on:

- AC vs battery power (Windows aggressively limits the GPU on battery),
- GPU power limit and thermal throttling,
- whether the display is driven by the iGPU or the dGPU (MUX/Optimus),
- other processes holding VRAM or the GPU.

Check with:

```sh
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE
nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv
```

For stable measurements: plugged in, discrete GPU preferred for the app,
warm up the GPU, run many iterations, and report median (not best) time.

## 1.10 Takeaways

1. The SM is the unit of resource accounting; the warp is the unit of issue.
2. Latency is hidden by resident warps **and** per-thread ILP.
3. Bandwidth, not flops, is the wall for most real kernels.
4. Shared memory and registers are the only really fast storage — design
   around reuse.
5. Always query device properties; never hardcode a laptop's numbers.
