# Chapter 21 — CPU Memory Hierarchy and Cache-Friendly Code

> **Part 3 — Parallel Thinking and Performance on the CPU** · Prerequisites: Chapters 1–20 · Estimated time: 6–7 hours

Welcome to Part 3. The first twenty chapters taught you the language. From here on the question changes from *"is it correct?"* to *"is it fast, and why?"* The single most important answer in GPU programming is the same as on the CPU: **most programs are limited by memory, not arithmetic.** This chapter measures that on your own machine, with your own eyes, before you ever write a kernel. The CUDA ideas of *coalescing*, *shared-memory tiling* and *bank-conflict padding* are the CPU ideas of this chapter, scaled up.

---

## Learning Objectives

After this chapter you can:

- Describe the **memory hierarchy** (registers, L1/L2/L3, RAM) and measure its **latency** and **bandwidth** with a pointer-chasing program.
- Explain **cache lines**, **spatial** and **temporal locality**, and show the cost of a **strided** access pattern.
- Explain why **row order** beats **column order**, and why **SoA** beats **AoS** for single-field work.
- Recognise the **power-of-two stride** trap and fix it with **padding** (the CPU twin of CUDA's `[TILE][TILE+1]`).
- Predict which of the **six loop orders** of a matrix multiply is fast, and explain **blocking (tiling)**.
- Tell **memory-bound** from **compute-bound** code using **arithmetic intensity** (flops per byte).
- Explain what the **hardware prefetcher** does, and when a **software prefetch** helps (and when it does not).
- Benchmark properly: warm-up, best-of-N, a `volatile` sink, and honest reading of noisy numbers.
- Build a **matmul benchmark** (naive vs reordered vs tiled), and **plot** the results.

All programs were compiled with `g++ 13.3` and run on the machine described in 21.2. **The numbers in this chapter come from one particular virtual machine (2 vCPUs, an Intel Xeon at 2.1 GHz). Yours will differ in the absolute values; what should reproduce is the *shape*: the steps, the ratios, the knees.** The two sanitizer-compatible programs are clean under ASan and UBSan.

---

## 21.1 Why memory dominates

A modern core can start several arithmetic operations **per cycle**. A trip to main memory takes **hundreds** of cycles. If a program waits for memory every time it needs a value, the arithmetic units sit idle.

Hardware designers answer with a **hierarchy**: small, fast memories close to the core that hold copies of recently used data (**caches**), so that most accesses never reach main memory. Your job, as a programmer, is to give the caches a pattern they can exploit:

1. **Temporal locality**: *reuse* data soon after you first touch it.
2. **Spatial locality**: use data that is *next to* what you just touched.

On a GPU the same story holds, only harsher: thousands of threads share a memory system whose bandwidth is the scarcest resource. A kernel that wastes memory traffic wastes the GPU.

---

## 21.2 The hierarchy, measured

| Level | Typical size | Typical latency | Who manages it |
|---|---|---|---|
| Registers | a few hundred bytes | 0 to 1 cycle | the compiler |
| L1 data cache | 32 to 64 KiB per core | about 1 to 2 ns | hardware |
| L2 cache | 0.25 to 2 MiB per core | about 3 to 10 ns | hardware |
| L3 cache | many MiB, shared by all cores | about 10 to 50 ns | hardware |
| Main memory (RAM) | many GiB | about 60 to 100 ns (more on a VM, see below) | hardware + OS |

Those are rough textbook ranges. Here is what **this** machine does. `latency.cpp` measures two things as the working set grows:

- **Latency** by *pointer chasing*: it builds a random cycle through an array and follows it. Every load needs the result of the previous one, so nothing can overlap and no prefetcher can guess the address.
- **Sequential read bandwidth** by summing a block of memory many times (2 GiB of reads in total, whatever the size).

```cpp
// latency.cpp — measure memory LATENCY and sequential BANDWIDTH as the working set grows.
// Latency: pointer chasing. Every load depends on the previous one, so nothing can be overlapped or prefetched.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <unistd.h>
#include <vector>

using Clock = std::chrono::steady_clock;
static double seconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

// Build one random cycle through all slots, so each element holds the index of the next one to visit.
static std::vector<std::uint32_t> make_cycle(std::size_t n, std::uint64_t seed) {
    std::vector<std::uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::mt19937_64 rng(seed);
    std::shuffle(order.begin() + 1, order.end(), rng);                  // keep 0 first: a cycle 0 -> order[1] -> ... -> 0
    std::vector<std::uint32_t> next(n);
    for (std::size_t i = 0; i < n; ++i) next[order[i]] = order[(i + 1) % n];
    return next;
}

static double chase_ns(std::size_t bytes) {
    const std::size_t n = bytes / sizeof(std::uint32_t);
    auto next = make_cycle(n, 12345);
    const std::size_t steps = 20'000'000;
    std::uint32_t p = 0;
    for (std::size_t i = 0; i < 1'000'000; ++i) p = next[p];            // warm up: pull the data into the caches
    auto t0 = Clock::now();
    for (std::size_t i = 0; i < steps; ++i) p = next[p];                // a chain of dependent loads
    auto t1 = Clock::now();
    volatile std::uint32_t sink = p; (void)sink;
    return seconds(t0, t1) / double(steps) * 1e9;
}

static double stream_gbs(std::size_t bytes) {                            // sequential read bandwidth
    const std::size_t n = bytes / sizeof(float);
    std::vector<float> a(n, 1.0f);
    const std::size_t total = std::size_t(2) << 30;                      // read 2 GiB in total, however big the array is
    const std::size_t reps = std::max<std::size_t>(1, total / bytes);
    float acc[8] = {};                                                   // several accumulators so adds do not form one long chain
    auto t0 = Clock::now();
    for (std::size_t r = 0; r < reps; ++r)
        for (std::size_t i = 0; i + 8 <= n; i += 8)
            for (int k = 0; k < 8; ++k) acc[k] += a[i + k];
    auto t1 = Clock::now();
    volatile float sink = acc[0] + acc[1] + acc[2] + acc[3] + acc[4] + acc[5] + acc[6] + acc[7]; (void)sink;
    return double(reps) * double(bytes) / seconds(t0, t1) / 1e9;
}

int main() {
    std::printf("cache line size reported by the OS : %ld bytes\n", sysconf(_SC_LEVEL1_DCACHE_LINESIZE));
    std::printf("L1d / L2 / L3 reported by the OS   : %ld KiB / %ld KiB / %ld KiB\n\n",
                sysconf(_SC_LEVEL1_DCACHE_SIZE) / 1024, sysconf(_SC_LEVEL2_CACHE_SIZE) / 1024, sysconf(_SC_LEVEL3_CACHE_SIZE) / 1024);
    std::printf("%12s  %14s  %16s\n", "working set", "latency (ns)", "read BW (GB/s)");
    const std::size_t sizes[] = {4u << 10, 16u << 10, 32u << 10, 64u << 10, 256u << 10, 1u << 20, 2u << 20, 4u << 20, 16u << 20,
                                 64u << 20, 256u << 20, 512u << 20};
    for (std::size_t s : sizes) {
        double lat = chase_ns(s);
        double bw = stream_gbs(s);
        if (s >= (1u << 20)) std::printf("%9zu MiB  %14.2f  %16.1f\n", s >> 20, lat, bw);
        else                 std::printf("%9zu KiB  %14.2f  %16.1f\n", s >> 10, lat, bw);
    }
}
```

Output:

```
cache line size reported by the OS : 64 bytes
L1d / L2 / L3 reported by the OS   : 48 KiB / 2048 KiB / 266240 KiB

 working set    latency (ns)    read BW (GB/s)
        4 KiB            1.57              44.0
       16 KiB            1.61              46.3
       32 KiB            1.71              46.3
       64 KiB            2.77              50.1
      256 KiB            4.51              50.2
        1 MiB            7.20              49.2
        2 MiB           21.56              44.6
        4 MiB           42.58              19.7
       16 MiB          136.22              24.2
       64 MiB          181.25              11.7
      256 MiB          194.47              11.0
      512 MiB          250.86               9.0
```

### Reading the table

The latency column is a **staircase**:

| Working set | Latency | Where the data lives |
|---|---|---|
| 4 to 32 KiB | ≈ 1.6 ns | **L1** (48 KiB) |
| 64 KiB to 1 MiB | 2.8 to 7 ns | **L2** (2 MiB) |
| 2 to 16 MiB | 22 to 136 ns | L3 (the OS reports 260 MiB, see the note) |
| 64 to 512 MiB | 180 to 250 ns | main memory |

From L1 to RAM the latency grew by **more than 100 times**. The bandwidth column falls too: about 45 to 50 GB/s from L1/L2, about 10 GB/s from RAM for one thread.

### Honest notes about these numbers

- **The L3 figure is misleading.** The OS reports 266 240 KiB (260 MiB) because this is a virtual machine on a big server CPU; that cache is shared with every other tenant on the physical chip. The latency here jumps already at 4 to 16 MiB, so the *usable* share for this VM is much smaller than 260 MiB.
- **Large random pointer chasing also pays for the TLB** (the cache of virtual-to-physical page translations): with 4 KiB pages, a random walk over hundreds of MiB misses the TLB almost every step, adding to the 180 to 250 ns. That is a real cost of random access, not just of DRAM.
- **The bandwidth shown is for one thread** on one core, doing plain loads with `-O2`. A whole chip can deliver several times more.
- **Run it twice.** My two runs agreed within about 10% at small sizes and differed more at 1 to 4 MiB (a VM neighbour can evict your cache lines). I quote the second run.

### Latency vs bandwidth

These are different quantities, and both matter:

- **Latency** is the time until *one* requested value arrives. It rules when each step depends on the previous one (linked lists, trees, pointer chasing).
- **Bandwidth** is how many bytes per second *flow* when requests are independent and plentiful. It rules streaming loops such as `y[i] = a*x[i] + y[i]`.

GPUs are built around this distinction: they accept enormous latency and compensate with enormous bandwidth and thousands of independent requests in flight (Section 21.8).

---

## 21.3 Cache lines and spatial locality

Memory does not move one byte at a time. The cache loads a whole **cache line** (64 bytes here: the program printed it) in one go. Touching one `float` brings in 16 floats. If you use all 16 you paid once for 16 values; if you use 1, you paid for 16 and threw 15 away.

`stride.cpp` isolates the effect in two experiments on a 1 GiB array of 32-bit integers.

```cpp
// stride.cpp — the cost of touching memory with a stride: the cache-line effect.
// Experiment A: always the SAME NUMBER of loads; only the distance between them changes.
// Experiment B: always the SAME TOTAL WORK (read every element once); only the ORDER changes (stride s: 0, s, 2s, ... then 1, 1+s, ...).
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

using Clock = std::chrono::steady_clock;

int main() {
    std::printf("=== Experiment A: same number of loads, growing distance between them ===\n");
    const std::size_t N = std::size_t(1) << 22;                          // 4M loads per pass
    const int max_stride = 64;                                           // in floats: up to 256 bytes between loads
    std::vector<std::uint32_t> a(N * max_stride, 1u);          // 32-bit integers: an integer add has 1-cycle latency, so the adds never hide the memory cost                          // 4M * 64 * 4 bytes = 1 GiB
    std::printf("loads per pass: %zu (always the same); array: %.0f MiB\n\n", N, a.size() * sizeof(std::uint32_t) / 1048576.0);
    std::printf("%8s %12s %14s %18s\n", "stride", "bytes apart", "ns per load", "bytes of line used");
    for (int stride = 1; stride <= max_stride; stride *= 2) {
        double best = 1e9;
        std::uint32_t sum = 0;
        for (int trial = 0; trial < 5; ++trial) {
            std::uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            auto t0 = Clock::now();
            for (std::size_t i = 0; i < N; i += 4) {                     // 4 independent accumulators: loads can overlap
                s0 += a[(i + 0) * stride];
                s1 += a[(i + 1) * stride];
                s2 += a[(i + 2) * stride];
                s3 += a[(i + 3) * stride];
            }
            auto t1 = Clock::now();
            sum += s0 + s1 + s2 + s3;
            best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / double(N));
        }
        volatile std::uint32_t sink = sum; (void)sink;
        const int bytes_apart = stride * 4;
        const int loads_per_line = stride >= 16 ? 1 : 16 / stride;       // how many of our loads land in the same 64-byte line
        std::printf("%8d %12d %14.3f %14d of 64\n", stride, bytes_apart, best, loads_per_line * 4);
    }

    // ── Experiment B: read EVERY element of the array exactly once, in strided order ──
    std::printf("\n=== Experiment B: read every one of %zu 32-bit elements once (%.0f MiB), in stride order ===\n", a.size(), a.size() * sizeof(std::uint32_t) / 1048576.0);
    std::printf("%8s %14s %14s\n", "stride", "total time (s)", "ns per element");
    const std::size_t total = a.size();
    for (int stride = 1; stride <= 64; stride *= 4) {
        double best = 1e9;
        std::uint32_t sum = 0;
        for (int trial = 0; trial < 2; ++trial) {
            std::uint32_t s0 = 0;
            auto t0 = Clock::now();
            for (int off = 0; off < stride; ++off)                       // stride passes over the array...
                for (std::size_t i = off; i < total; i += stride)        // ...each pass touches every stride-th float
                    s0 += a[i];
            auto t1 = Clock::now();
            sum += s0;
            best = std::min(best, std::chrono::duration<double>(t1 - t0).count());
        }
        volatile std::uint32_t sink = sum; (void)sink;
        std::printf("%8d %14.3f %14.3f\n", stride, best, best * 1e9 / double(total));
    }
}
```

Output:

```
=== Experiment A: same number of loads, growing distance between them ===
loads per pass: 4194304 (always the same); array: 1024 MiB

  stride  bytes apart    ns per load bytes of line used
       1            4          0.245             64 of 64
       2            8          0.430             32 of 64
       4           16          0.988             16 of 64
       8           32          1.990              8 of 64
      16           64          4.353              4 of 64
      32          128          8.681              4 of 64
      64          256         15.503              4 of 64

=== Experiment B: read every one of 268435456 32-bit elements once (1024 MiB), in stride order ===
  stride total time (s) ns per element
       1          0.315          1.173
       4          0.366          1.364
      16          1.232          4.591
      64          4.487         16.715
```

### Experiment A: same number of loads

Every row performs exactly 4 194 304 loads. Only the **distance** between loads changes:

- From stride 1 to stride 16 (64 bytes apart) the cost per load grows about **18 times** (0.245 to 4.353 ns). At stride 16 every load lands in a *different* line, so every load needs its own line from memory.
- Beyond stride 16 the line count per load cannot grow further, but the cost **keeps rising** (8.7, then 15.5 ns). That is the **footprint** growing: more distinct pages (TLB misses) and a hardware prefetcher that finds nothing to detect. Do not read the whole curve as "cache lines"; read the knee at stride 16.

### Experiment B: same total work

Every row reads *every* element of the array exactly once. Only the **order** changes: stride `s` means "do `s` passes; pass `p` reads elements `p, p+s, p+2s, ...`".

- Strides 1 and 4 cost the same (0.32 and 0.37 s): with stride 4, each pass skips elements, but a line is touched again by the next pass... except it is long gone from the cache by then. The two are still close, because this loop is limited by the 1 GiB stream through memory, and at stride 4 the hardware prefetcher still sees a regular pattern.
- At stride 16 the time is **3.9 times** higher and at stride 64 about **14 times** higher than stride 1, for exactly the same amount of arithmetic.

Honest caveat: a perfectly line-limited model would predict about **16 times** at stride 16. The stride-1 loop here is not purely bandwidth-bound (it runs at only ≈ 3.4 GB/s in this VM), which narrows the gap. The direction and the size of the effect are what to take away: **walking through memory in the wrong order made the same work an order of magnitude slower.**

### The two kinds of locality

| Locality | Meaning | Example |
|---|---|---|
| **Spatial** | after touching address `x`, you touch `x+4`, `x+8`... | summing an array in order; one line serves 16 loads |
| **Temporal** | you touch `x` again soon | a block reused many times (tiling, Section 21.7) |

---

## 21.4 Loop order and data layout

```cpp
// loop_order.cpp — the same arithmetic in a different ORDER: row-major vs column-major, AoS vs SoA, and power-of-two strides
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

using Clock = std::chrono::steady_clock;
template <typename F>
static double best_ms(F&& f, int trials = 5) {
    double best = 1e30;
    for (int t = 0; t < trials; ++t) {
        auto t0 = Clock::now();
        f();
        auto t1 = Clock::now();
        best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return best;
}

// ── 1. 2D sum: row by row (contiguous) vs column by column (strided) ──
static float sum_rows(const std::vector<float>& m, int rows, int cols) {            // inner loop walks along a row
    float s = 0;
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j) s += m[std::size_t(i) * cols + j];
    return s;
}
static float sum_cols(const std::vector<float>& m, int rows, int cols) {            // inner loop jumps by `cols` floats
    float s = 0;
    for (int j = 0; j < cols; ++j) for (int i = 0; i < rows; ++i) s += m[std::size_t(i) * cols + j];
    return s;
}

// ── 2. Array of Structures vs Structure of Arrays: sum ONE field ──
struct ParticleAoS { float x, y, z, w; float vx, vy, vz, vw; };                      // 32 bytes
struct ParticlesSoA { std::vector<float> x, y, z, w, vx, vy, vz, vw; };

int main() {
    std::printf("=== 1. summing a matrix: row order vs column order ===\n");
    std::printf("%10s %10s %12s %12s %8s\n", "matrix", "size", "rows (ms)", "cols (ms)", "ratio");
    for (int n : {256, 1000, 1024, 4000, 4096}) {
        std::vector<float> m(std::size_t(n) * n, 1.0f);
        volatile float sink;
        double tr = best_ms([&] { sink = sum_rows(m, n, n); });
        double tc = best_ms([&] { sink = sum_cols(m, n, n); });
        std::printf("%5dx%-5d %7.1f MiB %12.2f %12.2f %7.1fx\n", n, n, double(n) * n * 4 / 1048576, tr, tc, tc / tr);
    }

    std::printf("\n=== 2. AoS vs SoA: sum the x field of 4M particles (each has 8 floats) ===\n");
    const std::size_t N = 4u << 20;
    std::vector<ParticleAoS> aos(N);
    ParticlesSoA soa;
    soa.x.assign(N, 0.0f); soa.y.assign(N, 0.0f); soa.z.assign(N, 0.0f); soa.w.assign(N, 0.0f);
    soa.vx.assign(N, 0.0f); soa.vy.assign(N, 0.0f); soa.vz.assign(N, 0.0f); soa.vw.assign(N, 0.0f);
    for (std::size_t i = 0; i < N; ++i) aos[i].x = soa.x[i] = 1.0f;
    {
        volatile float sink;
        double ta = best_ms([&] { float s0 = 0, s1 = 0, s2 = 0, s3 = 0; for (std::size_t i = 0; i + 4 <= N; i += 4) { s0 += aos[i].x; s1 += aos[i + 1].x; s2 += aos[i + 2].x; s3 += aos[i + 3].x; } sink = s0 + s1 + s2 + s3; });
        double ts = best_ms([&] { float s0 = 0, s1 = 0, s2 = 0, s3 = 0; for (std::size_t i = 0; i + 4 <= N; i += 4) { s0 += soa.x[i]; s1 += soa.x[i + 1]; s2 += soa.x[i + 2]; s3 += soa.x[i + 3]; } sink = s0 + s1 + s2 + s3; });
        std::printf("AoS: %.2f ms  (reads %.0f MiB of cache lines to use %.0f MiB of data)\n", ta, N * sizeof(ParticleAoS) / 1048576.0, N * 4 / 1048576.0);
        std::printf("SoA: %.2f ms  (reads %.0f MiB, all of it useful)  -> SoA is %.1fx faster for this access\n", ts, N * 4 / 1048576.0, ta / ts);
    }

    std::printf("\n=== 3. walking down a column of a matrix whose row length is a power of two ===\n");
    std::printf("(each step moves by one row; 2048 floats = 8192 bytes: many rows map to the SAME cache sets)\n");
    std::printf("%12s %14s %12s\n", "row length", "stride (bytes)", "time (ms)");
    for (int row_len : {2048, 2049, 1024, 1025}) {
        const int rows = 2048, cols = 2048;
        std::vector<float> m(std::size_t(rows) * row_len, 1.0f);
        volatile float sink;
        double t = best_ms([&] {
            float s = 0;
            for (int rep = 0; rep < 8; ++rep)                                           // 8 passes over the same 64 columns: revisits data
                for (int j = 0; j < 64; ++j)
                    for (int i = 0; i < rows; ++i) s += m[std::size_t(i) * row_len + j];
            sink = s;
            (void)cols;
        });
        std::printf("%12d %14d %12.2f\n", row_len, row_len * 4, t);
    }
}
```

Output:

```
=== 1. summing a matrix: row order vs column order ===
    matrix       size    rows (ms)    cols (ms)    ratio
  256x256       0.2 MiB         0.04         0.07     1.6x
 1000x1000      3.8 MiB         0.67         0.85     1.3x
 1024x1024      4.0 MiB         0.73         9.92    13.5x
 4000x4000     61.0 MiB        19.06       114.05     6.0x
 4096x4096     64.0 MiB        20.36       140.24     6.9x

=== 2. AoS vs SoA: sum the x field of 4M particles (each has 8 floats) ===
AoS: 9.99 ms  (reads 128 MiB of cache lines to use 16 MiB of data)
SoA: 0.82 ms  (reads 16 MiB, all of it useful)  -> SoA is 12.2x faster for this access

=== 3. walking down a column of a matrix whose row length is a power of two ===
(each step moves by one row; 2048 floats = 8192 bytes: many rows map to the SAME cache sets)
  row length stride (bytes)    time (ms)
        2048           8192         9.13
        2049           8196         1.86
        1024           4096         9.45
        1025           4100         1.16
```

### 1. Row order vs column order

A C++ matrix is stored **row-major**: `m[i*cols + j]`, so neighbours in `j` are neighbours in memory. The two functions do the same additions; only the loop nest differs.

| Matrix | Fits in | Column order / row order | Why |
|---|---|---|---|
| 256×256 (0.2 MiB) | L2 | 1.6× | everything is cached either way |
| **1000×1000 (3.8 MiB)** | L3-ish | **1.3×** | the matrix stays in the outer cache, so column order is nearly free |
| **1024×1024 (4.0 MiB)** | L3-ish | **13.5×** | same size, but a row is exactly 4096 bytes: see "power-of-two strides" below |
| 4000×4000 (61 MiB) | RAM / L3 | 6.0× | every column step touches a new line, and each line is evicted before the next column reuses it |
| 4096×4096 (64 MiB) | RAM / L3 | 6.9× | same, plus the power-of-two effect |

The 1000×1000 and 1024×1024 rows are the most instructive: **a 2.4% change in size made column order ten times worse.**

### 2. AoS vs SoA

An **Array of Structures** stores each particle's 8 floats together; summing only the `x` field must still pull in all 32 bytes of every particle (128 MiB of cache lines to use 16 MiB of data). A **Structure of Arrays** keeps all `x` values together, so every byte fetched is used: **12.2× faster**. This is the layout rule of GPU programming: threads in a warp read the same *field* of *consecutive* elements, so SoA gives coalesced access (Chapter 8 introduced the layouts; now you have measured them).

### 3. Power-of-two strides and padding

A cache is split into **sets**; an address picks its set from some of its middle bits, and each set holds only a few lines (**ways**; 12 for this L1). Addresses that are a large power of two apart land in the **same set** and fight for its few ways, even if the cache as a whole is nearly empty. These are **conflict misses**.

Walking down a column means stepping by the row length. With a row length of 2048 or 1024 floats the step is 8192 or 4096 bytes (a power of two), and the same 64 columns of 2048 rows took **9.1 to 9.5 ms**. Adding **one** float of padding per row (2049 or 1025) broke the alignment, and the time dropped to **1.9 and 1.2 ms**: **5 to 8 times faster**, with 0.05% more memory.

Honest note: the padded timings moved between runs (0.85 and 1.86 ms for 2049 in two runs); the ratio is always large but not constant.

> 🎯 **CUDA alert.** This is *exactly* the **shared-memory bank conflict**. Shared memory has 32 banks; a column walk through `__shared__ float tile[32][32]` makes all 32 threads of a warp hit the same bank. The fix is the same one-element padding: `__shared__ float tile[32][33];`. The mechanism differs (banks, not cache sets) but the cure and the trigger (a power-of-two stride) are identical.

---

## 21.5 Memory-bound vs compute-bound

How do you know whether your code is waiting for memory or for arithmetic? Compute its **arithmetic intensity**:

```
arithmetic intensity  =  floating-point operations  /  bytes moved to and from memory
```

Low intensity means memory-bound; high means compute-bound. `bound.cpp` keeps the memory traffic fixed (read 4 bytes and write 4 bytes per element, a 512 MiB array so nothing is cached) and **adds arithmetic per element**: `K` dependent multiply-add steps.

```cpp
// bound.cpp — memory-bound vs compute-bound: keep the data traffic fixed and add arithmetic per element.
// y[i] = polynomial of degree k in x[i], by Horner's rule: k fused multiply-adds per element, 8 bytes of memory traffic per element.
#include <chrono>
#include <cstdio>
#include <vector>

using Clock = std::chrono::steady_clock;

template <int K>
static double run(const float* __restrict x, float* __restrict y, std::size_t n) {
    auto t0 = Clock::now();
    for (std::size_t i = 0; i < n; ++i) {
        float acc = x[i];
        for (int j = 0; j < K; ++j) acc = acc * 0.999f + 0.001f;       // one multiply + one add per step (compilers may fuse them)
        y[i] = acc;
    }
    auto t1 = Clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

template <int K>
static void row(const std::vector<float>& x, std::vector<float>& y) {
    const std::size_t n = x.size();
    double best = 1e30;
    for (int t = 0; t < 3; ++t) best = std::min(best, run<K>(x.data(), y.data(), n));
    const double bytes = 8.0 * double(n);                                // read 4 + write 4 bytes per element
    const double flops = 2.0 * K * double(n);                            // multiply + add per step
    std::printf("%6d %14.1f %12.2f %12.2f %12.2f\n", K, flops / bytes, best * 1e9 / double(n), bytes / best / 1e9, flops / best / 1e9);
}

int main() {
    const std::size_t n = std::size_t(1) << 27;                          // 128M floats = 512 MiB per array (bigger than the L3)
    std::vector<float> x(n, 0.5f), y(n, 0.0f);
    std::printf("arrays: 2 x %zu MiB; one thread\n", n * 4 >> 20);
    std::printf("%6s %14s %12s %12s %12s\n", "steps", "flops per byte", "ns/element", "GB/s", "GFLOP/s");
    row<1>(x, y);  row<2>(x, y);  row<4>(x, y);  row<8>(x, y);  row<16>(x, y);  row<32>(x, y);  row<64>(x, y);  row<128>(x, y);
    volatile float sink = y[12345]; (void)sink;
}
```

Compiled with `g++ -O3`. Output:

```
arrays: 2 x 512 MiB; one thread
 steps flops per byte   ns/element         GB/s      GFLOP/s
     1            0.2         0.76        10.51         2.63
     2            0.5         0.76        10.47         5.24
     4            1.0         0.81         9.86         9.86
     8            2.0         0.92         8.72        17.43
    16            4.0         1.69         4.74        18.97
    32            8.0         4.01         1.99        15.94
    64           16.0        13.15         0.61         9.73
   128           32.0        38.65         0.21         6.62
```

### What it shows

- **From 1 to 4 steps the time per element is flat (0.76 to 0.81 ns)** while the arithmetic quadruples. The loop is waiting for memory (about 10 GB/s, the same figure latency.cpp measured for RAM). The extra multiplies are **free**: they hide in the time the core would be idle anyway. Memory-bound.
- **Around 8 to 16 steps the knee appears**: time starts to rise. The core is now busy computing as much as it is waiting.
- **From 32 steps on, time grows with the arithmetic**: each doubling of steps costs far more time. Compute-bound. (The time grows faster than linearly here, and GFLOP/s *falls* instead of plateauing, because each element's steps form one long dependent chain, so speed is set by arithmetic *latency*, and the compiler's unrolling changes between sizes. I did not dig further; the knee, not the tail, is the lesson.)
- **The knee depends on the machine.** Compiling the same file with `-O3 -march=native` (wider vector instructions on this CPU) kept the time flat up to **16 steps** (0.64 to 0.77 ns) and moved the knee to 32 steps. A faster core can do more free arithmetic per byte before it becomes compute-bound.

### The roofline idea in one paragraph

Plot speed (GFLOP/s) against arithmetic intensity (flops per byte). For low intensity the speed is **intensity × bandwidth** (a rising line: memory-bound). Past the knee it is capped by the peak arithmetic rate (a flat roof: compute-bound). Every kernel sits somewhere on that picture. **Most CUDA kernels you will write are memory-bound** (copy, `saxpy`, reductions, scans, elementwise maps), so the techniques in this chapter, not clever arithmetic, decide their speed.

| Operation | Flops | Bytes | Intensity | Bound by |
|---|---|---|---|---|
| `y[i] = a*x[i] + y[i]` (float) | 2 | 12 | 0.17 | memory |
| dot product (float) | 2 | 8 | 0.25 | memory |
| N×N matmul, ideal reuse | 2N³ | 12N² | N/6 | compute (for large N) |

The matmul row is the whole point of tiling: with **reuse**, the same bytes serve many flops.

---

## 21.6 Prefetching

A **prefetch** starts loading a cache line *before* the program asks for it, so the data is already there when needed.

- **Hardware prefetching** is automatic. The CPU watches your access pattern and, if it looks sequential or has a constant stride, fetches ahead. That is why sequential access is so fast and why regular patterns beat random ones.
- **Software prefetching** is an instruction you insert (`__builtin_prefetch(address)`) for an address you can predict but the hardware cannot.

```cpp
// prefetch.cpp — hardware prefetching (free, for sequential access) vs software prefetching (for access you can predict but the hardware cannot)
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

// Sum f(a[idx[i]]). `Work` = how much arithmetic is done per element; `Dist` = how many iterations ahead to prefetch (0 = none).
template <int Work, int Dist>
static std::uint64_t gather_sum(const std::uint32_t* a, const std::uint32_t* idx, std::size_t n) {
    std::uint64_t s = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (Dist > 0 && i + Dist < n) __builtin_prefetch(&a[idx[i + Dist]], /*rw=*/0, /*locality=*/0);   // "I will need this soon"
        std::uint32_t v = a[idx[i]];
        for (int w = 0; w < Work; ++w) v = v * 2654435761u + 12345u;       // a dependent chain of integer work on the loaded value
        s += v;
    }
    return s;
}

template <int Work, int Dist>
static void row(const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& idx, const char* label) {
    double best = 1e30;
    std::uint64_t r = 0;
    for (int t = 0; t < 3; ++t) {
        auto t0 = Clock::now();
        r = gather_sum<Work, Dist>(a.data(), idx.data(), idx.size());
        auto t1 = Clock::now();
        best = std::min(best, secs(t0, t1));
    }
    volatile std::uint64_t sink = r; (void)sink;
    std::printf("%-34s %8.1f ms %9.2f ns/element\n", label, best * 1e3, best * 1e9 / double(idx.size()));
}

int main() {
    const std::size_t n_data = std::size_t(1) << 26;                      // 64M x 4 bytes = 256 MiB table
    const std::size_t n_idx  = std::size_t(1) << 23;                      // 8M lookups
    std::vector<std::uint32_t> a(n_data);
    std::iota(a.begin(), a.end(), 0u);
    std::vector<std::uint32_t> random_idx(n_idx), seq_idx(n_idx);
    std::mt19937 rng(1);
    for (auto& v : random_idx) v = std::uint32_t(rng() % n_data);          // unpredictable addresses
    for (std::size_t i = 0; i < n_idx; ++i) seq_idx[i] = std::uint32_t(i); // perfectly sequential addresses

    std::printf("table: %zu MiB, %zu lookups\n\n", n_data * 4 >> 20, n_idx);
    std::printf("--- sequential indices (light work): the HARDWARE prefetcher already handles it ---\n");
    row<0, 0>(a, seq_idx, "sequential, no software prefetch");
    row<0, 16>(a, seq_idx, "sequential, prefetch 16 ahead");
    std::printf("\n--- random indices, light work: out-of-order execution already overlaps the independent misses ---\n");
    row<0, 0>(a, random_idx, "random, no prefetch");
    row<0, 16>(a, random_idx, "random, prefetch 16 ahead");
    std::printf("\n--- random indices, heavy work per element (32 dependent multiplies) ---\n");
    row<32, 0>(a, random_idx, "random, no prefetch");
    row<32, 4>(a, random_idx, "random, prefetch 4 ahead");
    row<32, 16>(a, random_idx, "random, prefetch 16 ahead");
    row<32, 64>(a, random_idx, "random, prefetch 64 ahead");
}
```

Output:

```
table: 256 MiB, 8388608 lookups

--- sequential indices (light work): the HARDWARE prefetcher already handles it ---
sequential, no software prefetch        6.8 ms      0.81 ns/element
sequential, prefetch 16 ahead          19.2 ms      2.29 ns/element

--- random indices, light work: out-of-order execution already overlaps the independent misses ---
random, no prefetch                   122.1 ms     14.56 ns/element
random, prefetch 16 ahead             130.8 ms     15.59 ns/element

--- random indices, heavy work per element (32 dependent multiplies) ---
random, no prefetch                   948.3 ms    113.05 ns/element
random, prefetch 4 ahead              404.1 ms     48.17 ns/element
random, prefetch 16 ahead             170.0 ms     20.26 ns/element
random, prefetch 64 ahead             158.9 ms     18.94 ns/element
```

### Three results, three lessons

1. **Sequential: software prefetch made it 3× slower** (0.81 to 2.29 ns). The hardware already prefetches perfectly; the extra instructions only cost time. *Do not add prefetches to sequential loops.*
2. **Random with light work: no gain** (14.6 vs 15.6 ns). The loads are independent, so the out-of-order engine already keeps many misses in flight (a miss is ≈ 190 ns and each element takes 14.6 ns, so about 13 misses overlap). The CPU is doing the prefetching by itself.
3. **Random with heavy work: a 5.6× speedup** (113 to 20 ns with a distance of 16). When each element carries a long chain of arithmetic, the out-of-order window fills up before it can *reach* the next load, so the misses cannot overlap. The software prefetch issues the load 16 iterations early, and the latency disappears behind the arithmetic. At a distance of 4 the gain is only 2.3×: the prefetch must be issued **far enough ahead** that the data arrives by the time it is used, and **not so far** that it is evicted first.

**Rule of thumb:** measure first. Software prefetch helps only when (a) the access is irregular enough that the hardware cannot predict it, **and** (b) the work between misses is too long for out-of-order execution to hide them.

> 🎯 **CUDA alert.** GPUs mostly do not rely on prefetching or out-of-order execution. They hide latency by **switching to another warp** while one waits (Section 21.8), so what matters is having *enough independent work in flight* (occupancy). `cp.async` / `memcpy_async` (Ampere and later) is the GPU's explicit "prefetch into shared memory".

---

## 21.7 Lab ⭐ — matrix multiply: naive vs reordered vs tiled

`C = A × B` for `N×N` float matrices does `2N³` floating-point operations. We will do the same arithmetic four ways and measure **GFLOP/s** (billions of flops per second).

```cpp
// lab/matmul.cpp — usage: ./matmul [results.csv|-] [--quick]
// C = A * B for square N x N float matrices, four ways. Same arithmetic (2*N^3 flops), different ORDER.
//   1. ijk   : the textbook triple loop (inner loop walks DOWN a column of B)
//   2. ikj   : swap two loops so the inner loop walks ALONG rows of B and C
//   3. tiled : ikj, but on small blocks that fit in cache and are reused
//   4. all six loop orders (for N = 512) to see which orders are fast
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Clock = std::chrono::steady_clock;
using Mat = std::vector<float>;

// ── 1. ijk: for each output element, a dot product of a row of A with a COLUMN of B ──
static void mm_ijk(const float* A, const float* B, float* C, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < n; ++k) sum += A[i * n + k] * B[k * n + j];      // B[k*n + j]: stride n floats between iterations
            C[i * n + j] = sum;
        }
}

// ── 2. ikj: C[i][:] += A[i][k] * B[k][:]. Inner loop is contiguous in B and C, and A[i][k] is a constant ──
static void mm_ikj(const float* A, const float* B, float* C, int n) {
    std::memset(C, 0, sizeof(float) * n * n);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            const float a = A[i * n + k];
            for (int j = 0; j < n; ++j) C[i * n + j] += a * B[k * n + j];
        }
}

// ── 3. tiled: process BxB blocks so the three blocks involved stay in cache while they are reused ──
template <int BS>
static void mm_tiled(const float* A, const float* B, float* C, int n) {
    std::memset(C, 0, sizeof(float) * n * n);
    for (int ii = 0; ii < n; ii += BS)
        for (int kk = 0; kk < n; kk += BS)
            for (int jj = 0; jj < n; jj += BS) {
                const int imax = std::min(ii + BS, n), kmax = std::min(kk + BS, n), jmax = std::min(jj + BS, n);
                for (int i = ii; i < imax; ++i)
                    for (int k = kk; k < kmax; ++k) {
                        const float a = A[i * n + k];
                        for (int j = jj; j < jmax; ++j) C[i * n + j] += a * B[k * n + j];
                    }
            }
}

// ── 4. every loop order, written once with a template over the order ──
enum Order { IJK, IKJ, JIK, JKI, KIJ, KJI };
template <Order O>
static void mm_order(const float* A, const float* B, float* C, int n) {
    std::memset(C, 0, sizeof(float) * n * n);
    auto body = [&](int i, int j, int k) { C[i * n + j] += A[i * n + k] * B[k * n + j]; };
    for (int x = 0; x < n; ++x) for (int y = 0; y < n; ++y) for (int z = 0; z < n; ++z) {
        switch (O) {
            case IJK: body(x, y, z); break;  case IKJ: body(x, z, y); break;
            case JIK: body(y, x, z); break;  case JKI: body(z, x, y); break;
            case KIJ: body(y, z, x); break;  case KJI: body(z, y, x); break;
        }
    }
}

template <typename F>
static double best_seconds(F&& f, int trials) {
    double best = 1e30;
    for (int t = 0; t < trials; ++t) {
        auto t0 = Clock::now();
        f();
        auto t1 = Clock::now();
        best = std::min(best, std::chrono::duration<double>(t1 - t0).count());
    }
    return best;
}

static double max_rel_diff(const Mat& x, const Mat& ref) {
    double m = 0;
    for (std::size_t i = 0; i < x.size(); ++i) m = std::max(m, std::fabs(double(x[i]) - ref[i]) / (std::fabs(double(ref[i])) + 1e-6));
    return m;
}

int main(int argc, char** argv) {
    const char* csv_path = (argc > 1 && std::strcmp(argv[1], "-") != 0) ? argv[1] : nullptr;     // argv[1]: CSV file ("-" = none)
    const bool quick = argc > 2 && std::strcmp(argv[2], "--quick") == 0;                          // --quick: small sizes only (for sanitizer runs)
    std::FILE* csv = csv_path ? std::fopen(csv_path, "w") : nullptr;
    if (csv) std::fprintf(csv, "n,ijk,ikj,tiled32,tiled64\n");

    std::printf("=== matrix multiply, GFLOP/s (higher is better); best of several runs ===\n");
    std::printf("%6s %10s %10s %10s %10s %12s\n", "N", "ijk", "ikj", "tiled32", "tiled64", "max rel diff");
    const std::vector<int> sizes = quick ? std::vector<int>{64, 128, 256} : std::vector<int>{64, 128, 256, 512, 1024};
    for (int n : sizes) {
        Mat A(n * n), B(n * n), C(n * n), R(n * n);
        for (int i = 0; i < n * n; ++i) { A[i] = float((i * 7) % 13) * 0.25f - 1.5f; B[i] = float((i * 5) % 11) * 0.5f - 2.0f; }
        const double flops = 2.0 * n * n * n;
        const int trials = n <= 256 ? 5 : (n == 512 ? 3 : 1);
        double t_ijk = best_seconds([&] { mm_ijk(A.data(), B.data(), R.data(), n); }, n >= 1024 ? 1 : trials);
        double t_ikj = best_seconds([&] { mm_ikj(A.data(), B.data(), C.data(), n); }, trials);
        double diff = max_rel_diff(C, R);                                              // ikj vs ijk: same math, different summation order
        double t_t32 = best_seconds([&] { mm_tiled<32>(A.data(), B.data(), C.data(), n); }, trials);
        double diff32 = max_rel_diff(C, R);
        double t_t64 = best_seconds([&] { mm_tiled<64>(A.data(), B.data(), C.data(), n); }, trials);
        double diff64 = max_rel_diff(C, R);
        std::printf("%6d %10.2f %10.2f %10.2f %10.2f %12.1e\n", n, flops / t_ijk / 1e9, flops / t_ikj / 1e9, flops / t_t32 / 1e9, flops / t_t64 / 1e9,
                    std::max(diff, std::max(diff32, diff64)));
        if (csv) std::fprintf(csv, "%d,%.3f,%.3f,%.3f,%.3f\n", n, flops / t_ijk / 1e9, flops / t_ikj / 1e9, flops / t_t32 / 1e9, flops / t_t64 / 1e9);
    }
    if (csv) std::fclose(csv);

    std::printf("\n=== all six loop orders, N = %d (GFLOP/s) ===\n", quick ? 128 : 512);
    {
        const int n = quick ? 128 : 512;
        Mat A(n * n, 1.0f), B(n * n, 2.0f), C(n * n);
        const double flops = 2.0 * n * n * n;
        auto run = [&](const char* name, auto fn, const char* inner) {
            double t = best_seconds([&] { fn(A.data(), B.data(), C.data(), n); }, 2);
            std::printf("  %-4s inner loop over %-3s : %7.2f GFLOP/s\n", name, inner, flops / t / 1e9);
        };
        run("ijk", mm_order<IJK>, "k");  run("jik", mm_order<JIK>, "k");
        run("ikj", mm_order<IKJ>, "j");  run("kij", mm_order<KIJ>, "j");
        run("jki", mm_order<JKI>, "i");  run("kji", mm_order<KJI>, "i");
    }
}
```

Build and run (writes a CSV for the plot):

```bash
g++ -std=c++17 -O3 -Wall -Wextra matmul.cpp -o matmul && ./matmul results.csv
```

Output (`-O3`):

```
=== matrix multiply, GFLOP/s (higher is better); best of several runs ===
     N        ijk        ikj    tiled32    tiled64 max rel diff
    64       4.19      20.08      18.62      19.92      0.0e+00
   128       2.12      14.89      13.02      15.35      0.0e+00
   256       2.00      15.97      13.93      13.68      0.0e+00
   512       2.02      17.56      14.29      16.57      0.0e+00
  1024       0.23      10.57      12.20      16.45      0.0e+00

=== all six loop orders, N = 512 (GFLOP/s) ===
  ijk  inner loop over k   :    2.49 GFLOP/s
  jik  inner loop over k   :    2.27 GFLOP/s
  ikj  inner loop over j   :   14.99 GFLOP/s
  kij  inner loop over j   :   14.16 GFLOP/s
  jki  inner loop over i   :    0.62 GFLOP/s
  kji  inner loop over i   :    0.60 GFLOP/s
```

The `max rel diff` column is `0` because the test values are small multiples of 0.25 and 0.5: every product and partial sum is **exactly representable**, so *any* summation order gives bit-identical results. With arbitrary floats the versions would differ in the last digits (Chapter 24), and you would compare with a tolerance (Chapter 19's `compare`).

### The four algorithms

**ijk (naive).** For each output element, the dot product of a row of `A` with a **column** of `B`. The inner loop reads `B[k*n + j]`: it jumps `n` floats each iteration. Poor spatial locality, and the dependent `sum +=` chain prevents vectorizing.

**ikj (reordered).** `C[i][:] += A[i][k] * B[k][:]`. The inner loop runs along `j`, so `B` and `C` are read and written **contiguously**, and `A[i][k]` is a constant for the whole inner loop. Same flops, no strided access. The compiler can also vectorize the inner loop (every iteration is independent).

**Tiled (blocked).** Split the loops into `BS×BS` blocks. For one block triple, the three tiles (here 32×32 or 64×64 floats, 4 to 16 KiB each) are small enough to stay in cache while the block is used `BS` times over: **temporal locality**.

**All six orders.** Only the **innermost** loop variable matters:

| Inner loop over | Orders | Pattern in `B[k][j]`, `C[i][j]`, `A[i][k]` | Result |
|---|---|---|---|
| `k` | ijk, jik | `B` walks a column (strided), `A` along a row | slow (≈ 2.3 to 2.5 GFLOP/s) |
| **`j`** | **ikj, kij** | `B`, `C` along rows (contiguous), `A[i][k]` constant | **fast (≈ 14 to 15 GFLOP/s)** |
| `i` | jki, kji | `B` constant, **both `C` and `A` walk columns** | slowest (≈ 0.6 GFLOP/s) |

The three families differ by **25×** (0.6 to 15 GFLOP/s) with identical arithmetic.

### Reading the results

1. **ikj beats ijk by 8.8× at N = 512** (17.6 vs 2.0). Part of that is vectorization (the contiguous inner loop can use SIMD; the ijk reduction cannot). To isolate the *memory-order* effect, build with `-O2` (no auto-vectorization on this GCC): ijk 2.09 and ikj **4.67** GFLOP/s, a **2.2× gain from memory order alone**, and the remaining ≈ 4× is SIMD that the contiguous layout makes possible. Cache-friendly code is also *vectorizable* code: the two effects compound.
2. **ijk collapses at N = 1024: 0.23 GFLOP/s**, ten times lower than at N = 512. A row of `B` is exactly 4096 bytes there, so walking a column of `B` is the **power-of-two stride** of Section 21.4 (conflict misses). Compare: ikj lost only 40% (17.6 to 10.6).
3. **Tiling does not always win.** For N up to 512 the plain ikj is as good as or better than tiled (a 512×512 float matrix is 1 MiB, which fits the 2 MiB L2, so there is nothing to gain and tiling adds loop overhead). **At N = 1024, where `B` is 4 MiB and no longer fits L2, tiled64 reaches 16.5 GFLOP/s against ikj's 10.6: 1.55× faster.** With `-O3 -march=native` the same pattern is stronger: ikj 12.1 and tiled64 **21.7** GFLOP/s at N = 1024 (1.8×); at N ≤ 512 ikj reached 26 to 28 and tiled64 20 to 27.
4. **tiled32 is slower than tiled64** everywhere here: smaller tiles mean shorter inner loops (more overhead, fewer vector operations per loop) and less reuse per loaded tile. Tile size is a tuning parameter; Exercise 6 asks you to sweep it.

> The lesson is not "always tile". It is: **know the size of your working set against the size of your caches, and measure.** The CUDA version of tiling is mandatory for large matmuls because the "cache" (shared memory) is explicit and the penalty for missing it is large.

### Plot the results

```python
#!/usr/bin/env python3
"""plot.py — plot matmul.cpp's CSV: an ASCII bar chart (always) and a PNG (if matplotlib is installed).
usage: python3 plot.py results.csv [out.png]"""
import csv
import sys

def main():
    path = sys.argv[1]
    png = sys.argv[2] if len(sys.argv) > 2 else None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    names = [c for c in rows[0].keys() if c != "n"]
    peak = max(float(r[c]) for r in rows for c in names)
    width = 48                                                     # characters for the longest bar
    print(f"GFLOP/s (longest bar = {peak:.1f})")
    for r in rows:
        print(f"\nN = {r['n']}")
        for c in names:
            v = float(r[c])
            bar = "#" * max(1, round(v / peak * width))
            print(f"  {c:8s} {bar} {v:.1f}")
    if png:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("\n(matplotlib not installed: skipped the PNG)")
            return
        ns = [int(r["n"]) for r in rows]
        fig, ax = plt.subplots(figsize=(7, 4))
        for c in names:
            ax.plot(ns, [float(r[c]) for r in rows], marker="o", label=c)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("matrix size N (N x N floats)")
        ax.set_ylabel("GFLOP/s")
        ax.set_title("Matrix multiply: loop order and tiling")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(png, dpi=130)
        print(f"\nwrote {png}")

if __name__ == "__main__":
    main()
```

```bash
python3 plot.py results.csv matmul_gflops.png
```

An ASCII bar chart is printed whether or not matplotlib is installed (with matplotlib you also get the PNG, a line chart of GFLOP/s against N). The output for this run:

```
GFLOP/s (longest bar = 20.1)

N = 64
  ijk      ########## 4.2
  ikj      ################################################ 20.1
  tiled32  ############################################# 18.6
  tiled64  ################################################ 19.9

N = 128
  ijk      ##### 2.1
  ikj      #################################### 14.9
  tiled32  ############################### 13.0
  tiled64  ##################################### 15.3

N = 256
  ijk      ##### 2.0
  ikj      ###################################### 16.0
  tiled32  ################################# 13.9
  tiled64  ################################# 13.7

N = 512
  ijk      ##### 2.0
  ikj      ########################################## 17.6
  tiled32  ################################## 14.3
  tiled64  ######################################## 16.6

N = 1024
  ijk      # 0.2
  ikj      ######################### 10.6
  tiled32  ############################# 12.2
  tiled64  ####################################### 16.4
```

### Benchmarking rules this lab follows

- **Best of several runs.** The minimum is the run least disturbed by other processes (this is a shared VM). For the large sizes, I could afford only 1 to 3 repetitions: those numbers are noisier.
- **Warm-up.** The first run pays page faults and cold caches; use it or discard it deliberately.
- **A `volatile` sink or a returned value**, so the compiler cannot delete the work.
- **Verify the result** before trusting a speed (the `max rel diff` column).
- **Same arithmetic.** Report GFLOP/s (or GB/s), not just seconds, so different sizes and algorithms compare.
- **Know your flags.** `-O2` vs `-O3` vs `-O3 -march=native` changed the ikj result between 4.7, 17.6 and 27 GFLOP/s.

---

## 21.8 The CUDA connection

Every idea in this chapter has a GPU twin. All code below is **untested reference** (no `nvcc` here).

| CPU idea (this chapter) | GPU counterpart |
|---|---|
| Cache line (64 B), spatial locality, stride-1 access | **Coalescing**: the 32 threads of a warp should read 32 consecutive 4-byte words, so one warp load is served by a few 32-byte sectors instead of 32 separate ones |
| Strided access wastes the rest of the line (Section 21.3) | A **strided kernel** (`a[i * stride]`) wastes most of every transaction; bandwidth drops by roughly the stride factor |
| AoS vs SoA (12× here) | AoS makes a warp's loads strided and uncoalesced; **SoA** (or `float4` loads) is the standard layout |
| Power-of-two stride conflicts, padding by one | **Shared-memory bank conflicts**: pad `tile[32][33]` |
| Tiling for cache reuse (Section 21.7) | **Shared-memory tiling**: load a tile into `__shared__`, `__syncthreads()`, reuse it; the textbook tiled matmul |
| Registers and loop-invariant `A[i][k]` | register reuse; each thread accumulates a value or a small block in registers |
| Memory-bound vs compute-bound, arithmetic intensity | the same roofline analysis; most kernels are memory-bound, so you optimize memory access first |
| Latency hidden by out-of-order and prefetch | latency hidden by **many resident warps** (occupancy) and `cp.async` |
| Fast: contiguous, vectorizable inner loop | contiguous per-warp access, vectorized `float4` loads |

### Coalesced vs strided (the 15 seconds that explain GPU memory)

```cpp
// untested reference
__global__ void copy_coalesced(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;      // thread t reads element t: a warp reads 32 consecutive floats
    if (i < n) out[i] = in[i];
}
__global__ void copy_strided(const float* in, float* out, int n, int stride) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * stride;   // thread t reads element t*stride: each lane hits a different line
    if (i < n) out[i] = in[i];
}
```

Time both and compute effective bandwidth (bytes read + written, divided by time). The strided version's useful bandwidth falls roughly as `1/stride` until each lane has its own sector: it is the stride experiment of Section 21.3 run on a GPU.

### Tiled matrix multiply: the CPU blocking idea in `__shared__`

```cpp
// untested reference
template <int TILE>
__global__ void matmul_tiled(const float* A, const float* B, float* C, int n) {
    __shared__ float As[TILE][TILE + 1];                 // +1: pad to avoid bank conflicts (Section 21.4)
    __shared__ float Bs[TILE][TILE + 1];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;                                    // lives in a register
    for (int t = 0; t < n; t += TILE) {                  // march across the K dimension one tile at a time
        As[threadIdx.y][threadIdx.x] = (row < n && t + threadIdx.x < n) ? A[row * n + t + threadIdx.x] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (t + threadIdx.y < n && col < n) ? B[(t + threadIdx.y) * n + col] : 0.0f;
        __syncthreads();                                 // the tile is loaded: now everyone can reuse it
        #pragma unroll
        for (int k = 0; k < TILE; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();                                 // everyone is done with the tile before it is overwritten
    }
    if (row < n && col < n) C[row * n + col] = acc;
}
```

Line by line this is the CPU `mm_tiled`: the `for (t ...)` loop is the `kk` loop; the tile of `A` and `B` is loaded once and used `TILE` times; the accumulator stays in a register. What is new is only `__shared__`, `__syncthreads()` and the fact that **each thread computes one element**.

---

## 21.9 Hands-On Labs

Set up once:

```bash
mkdir -p ~/cpp-for-cuda/ch21/lab && cd ~/cpp-for-cuda/ch21
lscpu | grep -E "Model name|L1d|L2|L3"       # know your machine first
```

### Lab 1 — Measure your hierarchy (30 min)

Type in `latency.cpp`, build with `g++ -std=c++17 -O2` and run it (about half a minute). Mark where your latency jumps. Compare with `lscpu`. Run it twice and note the difference.

### Lab 2 — Strides (20 min)

Type in `stride.cpp`. Find the stride at which the cost per load stops doubling in Experiment A. Is it at 64 bytes on your machine? Change the element type to `std::uint64_t` and repeat: where is the knee now, in elements and in bytes?

### Lab 3 — Layout (20 min)

Type in `loop_order.cpp`. Add `n = 2000` and `n = 2048` to the first test. Find your machine's equivalent of the 1000 vs 1024 gap. Then change the padded row length in test 3 to 2048 + 16 and 2048 + 1, and compare.

### Lab 4 — Memory- or compute-bound? (20 min)

Type in `bound.cpp`. Run with `-O3` and with `-O3 -march=native`. Mark the knee on each. Where does your machine's knee sit?

### Lab 5 — Prefetch (20 min)

Type in `prefetch.cpp`. Reproduce the three lessons. Then sweep the distance for the heavy-work case (2, 4, 8, 16, 32, 64, 128, 256, 512) and plot time against distance. Where is the best distance? Where does it start to get worse?

### Lab 6 ⭐ — Matmul benchmark and plot (60 min)

Type in `lab/matmul.cpp` and `lab/plot.py`:

```bash
cd ~/cpp-for-cuda/ch21/lab
g++ -std=c++17 -O3 -Wall -Wextra matmul.cpp -o matmul && ./matmul results.csv
python3 plot.py results.csv matmul_gflops.png
# also try:   -O2    and    -O3 -march=native
```

Then do Exercises 5, 6 and 9.

### Lab 7 — Sanitizers (10 min)

The big benchmarks need gigabytes, so run the sanitizers on the two that scale down:

```bash
g++ -std=c++17 -g -O1 -fsanitize=address,undefined loop_order.cpp -o san1 && ./san1 > /dev/null && echo "loop_order clean"
g++ -std=c++17 -g -O1 -fsanitize=address,undefined lab/matmul.cpp -o san2 && ./san2 - --quick > /dev/null && echo "matmul clean"
```

(`--quick` limits matmul to N ≤ 256.) Both ran clean when this chapter was written. The matmul also compiles and runs with `clang++`.

---

## 21.10 Common Pitfalls

| # | Pitfall | Fix |
|---|---|---|
| 1 | Benchmarking a Debug (`-O0`) build | `-O2` or `-O3`; know your flags |
| 2 | One run, one number | best of N; run twice; distrust differences under about 10% |
| 3 | The compiler deleted the work | consume the result (`volatile` sink, return value) |
| 4 | Timing the first run (cold caches, page faults) | warm up |
| 5 | Comparing different data sizes by seconds | normalize: GFLOP/s, GB/s, ns per element |
| 6 | Column-order loops over row-major data | make the **inner** loop the contiguous index |
| 7 | AoS when only one field is used | SoA, or split hot and cold fields |
| 8 | Power-of-two row lengths in column walks | pad the row (1 to 16 elements); same fix as CUDA's `[32][33]` |
| 9 | `vector<vector<float>>` as a matrix | one flat buffer (Chapter 19) |
| 10 | Adding software prefetches to sequential loops | the hardware already does it; you only add overhead |
| 11 | Tiling a problem that already fits in cache | measure; compare working set and cache size |
| 12 | Believing the "L3 size" on a virtual machine | measure the latency steps yourself |
| 13 | Concluding from a microbenchmark that fits in L1 | use a working set larger than the cache you care about |
| 14 | Optimizing arithmetic in a memory-bound loop | compute arithmetic intensity first |
| 15 | Trusting a speedup without checking the result | verify against a reference (Chapter 19) |

---

## 21.11 Exercises

### Easy

1. How many 64-byte cache lines does an array of 1000 `float`s occupy (assume it starts at a line boundary)? And 1000 `double`s?
2. A loop reads every 8th `float` of a large array. What fraction of each fetched line is used? What about every 16th?
3. Predict, then test with `loop_order.cpp`: is `sum_cols` on a `double` matrix of the same *byte* size slower, faster or the same compared with `float`?
4. In the six-order table, why is the order with `i` innermost the slowest? Name the two arrays that are walked by column.

### Medium

5. Add a fifth variant to `matmul.cpp`: **ijk with `B` transposed first** (copy `B` into `Bt`, then the inner product reads `Bt[j*n + k]`, which is contiguous). Count the transpose in the time. How close does it come to ikj?
6. Sweep the tile size `BS` in {8, 16, 32, 48, 64, 96, 128} at N = 1024 and plot GFLOP/s against `BS`. Explain the best value in terms of your L1 and L2 sizes (three tiles of `BS×BS` floats).
7. Extend `latency.cpp` to measure the TLB effect: repeat the 64 MiB test with a **sequential** chain (`next[i] = i + 1`) instead of a random one. How much of the 180 ns is the random pattern?
8. Convert the AoS particles of `loop_order.cpp` to an *array of structures of arrays* (blocks of 8 particles, `float x[8]`). Is it as fast as SoA for the `x` sum? Is it better when you need `x`, `y`, `z` together?

### Challenging

9. Write a **blocked transpose** `transpose_tiled(const float*, float*, int n)` (read tiles row-wise, write them column-wise inside the tile) and compare it with the naive transpose for N = 2048 and N = 2049. This is the CPU version of the classic CUDA "coalesced transpose through shared memory" example.
10. Implement a **register-blocked micro-kernel**: compute a 4×4 block of `C` in 16 local variables inside the `k` loop, and call it from the tiled loops. Report GFLOP/s at N = 1024. (This is how BLAS libraries reach close to peak, and how CUDA kernels use registers.)
11. Write a **roofline** program: measure peak GB/s (large `saxpy`) and peak GFLOP/s (a compute loop with many independent chains and no memory traffic), then place `saxpy`, `dot`, and your tiled matmul on the roofline plot.

---

## 21.12 Quiz

1. Why is a cache organized in lines of 64 bytes and not single bytes?
2. Define temporal and spatial locality, with one example each.
3. In the latency table, what does the first big jump (from 1.6 ns to 2.8 ns at 64 KiB) tell you?
4. Why does pointer chasing measure latency while a summation loop measures bandwidth?
5. Why is column-order traversal of a row-major matrix slow?
6. Why can a 1024×1024 column walk be 10× slower than a 1000×1000 one?
7. What is the fix for a power-of-two stride conflict, and what is its CUDA equivalent?
8. When is SoA better than AoS? When is AoS fine?
9. What is arithmetic intensity, and what does a low value mean?
10. In `bound.cpp`, why did the time stay flat while the number of arithmetic steps grew from 1 to 4?
11. When does a software prefetch help, and when does it hurt?
12. Which loop order of matmul has `i` innermost, and why is it the slowest?
13. Why did tiling not help at N = 256 but help at N = 1024?
14. How does a GPU hide memory latency, compared with a CPU?

<details><summary><b>Answers</b></summary>

1. Hardware fetches memory in larger blocks because neighbouring data is very likely to be used next (spatial locality), and tracking tags for single bytes would cost far too much. Whole-line transfers are much more efficient.
2. **Temporal**: reusing the same data soon (a tile used many times in tiled matmul). **Spatial**: using data adjacent to what you just used (summing an array in order).
3. The data no longer fits in L1 (48 KiB here): accesses now come from L2, which is slower.
4. In pointer chasing every load depends on the previous result, so nothing overlaps: time per step is the latency. In a summation the loads are independent, so many are in flight at once and the speed is set by how many bytes per second can flow: bandwidth.
5. Each step moves a whole row (`cols * 4` bytes), so each access lands in a different cache line and uses one value from it; by the time the next column needs the rest of that line it has often been evicted.
6. A row of 1024 floats is exactly 4096 bytes, a power of two, so successive rows map to the same few cache sets and evict each other (conflict misses), even though the matrix would fit. 1000 floats is not a power of two, so the rows spread over all sets.
7. Pad each row by a few elements so the stride is not a power of two (2049 instead of 2048). In CUDA shared memory: `tile[32][33]` to avoid bank conflicts.
8. SoA when you process one or a few fields of many elements (and for coalesced GPU access). AoS is fine when you always use all fields of one element together, or for small data.
9. Floating-point operations per byte moved to and from memory. A low value means the loop is memory-bound: its speed is set by bandwidth, and extra arithmetic is nearly free.
10. The loop was waiting for memory (about 10 GB/s). The extra multiply-adds executed in time the core would have spent idle, so they cost nothing visible.
11. It helps when the access pattern is irregular (hardware cannot predict) and there is enough work per element that out-of-order execution cannot overlap the misses by itself (113 to 20 ns in the lab). It hurts or does nothing for sequential patterns and for light loops (0.81 to 2.29 ns).
12. `jki` and `kji`. With `i` innermost, both `C[i][j]` and `A[i][k]` are walked down a column (stride `n`), and only `B[k][j]` is constant.
13. At N = 256 each matrix (256 KiB) fits comfortably in L2, so plain ikj already has good reuse and tiling only adds loop overhead. At N = 1024 `B` (4 MiB) exceeds L2 and every pass over `B` goes to the L3/RAM; tiling keeps blocks in cache so they are reused.
14. A CPU uses out-of-order execution, large caches and prefetchers to avoid stalling. A GPU keeps many warps resident and **switches to another warp** whenever one waits for memory, so total throughput stays high; it needs lots of independent work in flight.

</details>

---

## 21.13 Cheat Sheet

```
Latency (approx., this VM):  L1 1.6 ns | L2 3-7 ns | L3 20-135 ns | RAM 180-250 ns       (yours will differ: measure)
Cache line: 64 bytes = 16 floats.   Touch one float, fetch 16.

Access patterns, best to worst:
  1. sequential (stride 1)                       -> hardware prefetch, full lines used
  2. small constant stride                       -> partly wasted lines
  3. stride >= 64 bytes                          -> one line per load
  4. random                                      -> latency-bound, TLB misses
  5. power-of-two strides                        -> conflict misses (pad by 1 element)

Rules
  * make the INNERMOST loop walk the contiguous index        (matmul: ikj, not ijk)
  * SoA beats AoS when you touch one field of many elements
  * one flat buffer beats vector<vector<T>>
  * tile (block) loops when the working set exceeds a cache level:  3 * BS*BS*sizeof(T) <= cache
  * arithmetic intensity = flops / bytes: low => memory-bound => extra math is free
  * software prefetch only for unpredictable addresses AND long work per element; measure it

Benchmarking
  warm up | best of N | consume the result | verify correctness | report GFLOP/s or GB/s | -O2/-O3, know -march
```

### Host → CUDA mapping

| CPU (this chapter) | CUDA |
|---|---|
| stride-1 access, full cache lines | **coalesced** global memory access |
| strided access / AoS | uncoalesced access; use **SoA** or `float4` |
| power-of-two stride + pad by 1 | **bank conflicts**: `tile[32][33]` |
| cache blocking (tiling) | `__shared__` tiles + `__syncthreads()` |
| loop-invariant value in a register | register accumulators; register blocking |
| memory-bound vs compute-bound | the same roofline; most kernels are memory-bound |
| out-of-order + prefetch hide latency | many resident warps (occupancy) and `cp.async` |
| GFLOP/s and GB/s | the metrics every CUDA profiler reports |

**Next:** Chapter 22 — Concurrency Fundamentals
