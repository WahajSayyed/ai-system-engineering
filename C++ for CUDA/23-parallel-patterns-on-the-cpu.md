# Chapter 23 — Parallel Patterns on the CPU ⭐

> **Part 3 — Parallel Thinking and Performance on the CPU** · Prerequisites: Chapters 1–22 · Estimated time: 8–9 hours

This is the chapter the whole course has been building toward. Chapters 21 and 22 gave you the two ingredients: **memory behaves in cache lines**, and **threads must not share what they write**. Now we assemble them into the vocabulary that every CUDA programmer thinks in: **map, reduce, scan, histogram, stencil, gather/scatter, compaction**, each written so that *one thread, identified by an index, computes one piece*. At the end you build a small "CUDA on the CPU" simulator and run kernels written in CUDA style on it. Once that clicks, writing real kernels is mostly a change of syntax.

---

## Learning Objectives

After this chapter you can:

- Turn a loop into **"thread ID" form**: decide from an index alone which elements a worker owns (blocked, cyclic, `blockIdx * blockDim + threadIdx`).
- Recognise the **parallel patterns**, say what each one depends on, and write each one with real threads: **map, reduce, scan, histogram, stencil, gather, scatter, stream compaction**.
- Explain why a **tree reduction** takes `log2(n)` steps, and why summing floats in a different order changes the answer.
- Write a **prefix sum (scan)** three ways (Hillis–Steele, Blelloch, blocked), and use it to build **compaction**.
- Write a **grid-stride loop**, and explain why GPUs want *cyclic* assignment while CPUs prefer *blocked*.
- Use the standard algorithms that already *are* these patterns (`transform`, `reduce`, `inclusive_scan`, `copy_if`) and explain what `std::execution::par` needs to be parallel.
- Build and use a **mini CUDA simulator** (`launch(gridDim, blockDim, kernel)`, plus shared memory and `__syncthreads()`), and port its kernels to real CUDA.

All programs were compiled with `g++ 13.3 -pthread` (`-std=c++17`; the simulator needs `-std=c++20`) and run on the 2-vCPU VM of the previous two chapters. Every program was run under **ASan, UBSan and ThreadSanitizer with zero reports**, and the simulator also compiles and runs under `clang++`. **Timings are from a noisy two-core VM; the lessons are in the shapes and the equalities, not the milliseconds.**

---

## 23.1 Thinking in thread IDs

A serial loop says *what to do, in what order*:

```cpp
for (int i = 0; i < n; ++i) out[i] = f(in[i]);
```

A parallel program says *what each worker does*, and the worker finds its job from its **ID**. The question to ask is always: **"given my index, which output(s) am I responsible for, and which inputs do I need?"**

```cpp
// thread_ids.cpp — "thread IDs": decide what each worker does from its index alone.
#include <cstdio>
#include <vector>

int main() {
    const int n = 20;          // elements
    const int T = 4;           // workers ("threads")

    // --- Blocked: thread t owns one contiguous chunk ---
    std::printf("BLOCKED (thread t owns a contiguous chunk)\n");
    for (int t = 0; t < T; ++t) {
        int lo = n * t / T, hi = n * (t + 1) / T;
        std::printf("  thread %d: [%2d, %2d)  ", t, lo, hi);
        for (int i = lo; i < hi; ++i) std::printf("%d ", i);
        std::printf("\n");
    }

    // --- Cyclic ("grid-stride"): thread t owns t, t+T, t+2T, ... ---
    std::printf("\nCYCLIC (thread t owns t, t+T, t+2T, ...)\n");
    for (int t = 0; t < T; ++t) {
        std::printf("  thread %d: ", t);
        for (int i = t; i < n; i += T) std::printf("%d ", i);
        std::printf("\n");
    }

    // --- Check both cover every element exactly once ---
    std::vector<int> hits_blocked(n, 0), hits_cyclic(n, 0);
    for (int t = 0; t < T; ++t) {
        for (int i = n * t / T; i < n * (t + 1) / T; ++i) ++hits_blocked[i];
        for (int i = t; i < n; i += T) ++hits_cyclic[i];
    }
    bool ok = true;
    for (int i = 0; i < n; ++i) ok = ok && hits_blocked[i] == 1 && hits_cyclic[i] == 1;
    std::printf("\neach element covered exactly once by both schemes: %s\n", ok ? "yes" : "NO");

    // --- CUDA-style global index from (block, thread) ---
    const int blockDim = 8, gridDim = 3;                 // 24 logical threads for 20 elements
    std::printf("\nCUDA-style: global = blockIdx * blockDim + threadIdx   (blockDim=%d, gridDim=%d)\n", blockDim, gridDim);
    for (int b = 0; b < gridDim; ++b) {
        std::printf("  block %d: ", b);
        for (int th = 0; th < blockDim; ++th) {
            int g = b * blockDim + th;
            if (g < n) std::printf("%2d ", g); else std::printf(" - ");    // the "if (i < n)" guard
        }
        std::printf("\n");
    }
    int g_needed = (n + blockDim - 1) / blockDim;
    std::printf("blocks needed = ceil(%d / %d) = %d\n", n, blockDim, g_needed);

    // --- 2-D index -> row-major offset ---
    const int rows = 3, cols = 5;
    std::printf("\n2-D: offset = row * cols + col  (rows=%d, cols=%d)\n", rows, cols);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) std::printf("%2d ", r * cols + c);
        std::printf("\n");
    }
    return 0;
}
```

Output:

```
BLOCKED (thread t owns a contiguous chunk)
  thread 0: [ 0,  5)  0 1 2 3 4 
  thread 1: [ 5, 10)  5 6 7 8 9 
  thread 2: [10, 15)  10 11 12 13 14 
  thread 3: [15, 20)  15 16 17 18 19 

CYCLIC (thread t owns t, t+T, t+2T, ...)
  thread 0: 0 4 8 12 16 
  thread 1: 1 5 9 13 17 
  thread 2: 2 6 10 14 18 
  thread 3: 3 7 11 15 19 

each element covered exactly once by both schemes: yes

CUDA-style: global = blockIdx * blockDim + threadIdx   (blockDim=8, gridDim=3)
  block 0:  0  1  2  3  4  5  6  7 
  block 1:  8  9 10 11 12 13 14 15 
  block 2: 16 17 18 19  -  -  -  - 
blocks needed = ceil(20 / 8) = 3

2-D: offset = row * cols + col  (rows=3, cols=5)
 0  1  2  3  4 
 5  6  7  8  9 
10 11 12 13 14
```

Four ideas to own:

1. **Blocked** assignment: thread `t` owns the contiguous range `[n*t/T, n*(t+1)/T)`. Each thread streams through its own memory. This is what Chapter 22's lab used.
2. **Cyclic** assignment: thread `t` owns `t, t+T, t+2T, ...`. Neighbouring threads touch neighbouring elements. (Section 23.8 shows why GPUs want this and CPUs usually do not.)
3. **The CUDA global index**: `i = blockIdx.x * blockDim.x + threadIdx.x`. Threads are grouped into **blocks**; the grid is the set of blocks. The last block is usually only partly needed, so **every kernel starts with a guard** `if (i < n)`.
4. **How many blocks?** `blocks = ceil(n / blockDim) = (n + blockDim - 1) / blockDim`. Here `(20 + 8 - 1) / 8 = 3`. Off by one in this formula is among the most common first-kernel bugs.

For 2-D data, `x` runs along the **columns** (the fastest-varying index) and `y` along the rows: `offset = row * cols + col`. Chapter 21's rule applies directly: consecutive `x` must mean consecutive addresses.

> 🎯 **CUDA alert.** This is the **entire CUDA programming model in one table.** A kernel is "the body of the loop for one index," the launch `<<<blocks, threads>>>` supplies the indices, and you write the guard. The only difference from a CPU parallel loop is scale: there are tens of thousands of such threads.

---

## 23.2 The pattern catalog

Almost every GPU program is a composition of a few shapes. What separates them is **what each output depends on**:

| Pattern | Each output depends on | Parallelism | Typical difficulty |
|---|---|---|---|
| **Map** | its own input element | total (embarrassingly parallel) | none |
| **Reduce** | all inputs (to one value) | tree: `log2(n)` steps | combine order |
| **Scan** (prefix sum) | all *earlier* inputs | needs a clever algorithm | the hard one |
| **Histogram** | many inputs update few bins | needs private bins or atomics | contention |
| **Stencil** | a fixed neighbourhood of inputs | total, but reads overlap | halos, boundaries |
| **Gather** | `in[idx[i]]` (scattered reads) | total | uncoalesced reads |
| **Scatter** | writes to `out[idx[i]]` | only if indices are unique | write conflicts |
| **Compaction** (filter) | its predicate **and** how many earlier elements passed | scan + scatter | the output position |

The rest of the chapter takes them one at a time. Every program was checked against a **serial reference** (or a standard algorithm) on inputs that are not nice multiples of anything.

---

## 23.3 Map

`out[i] = f(in[i])`. No element depends on any other, so **any thread can do any element in any order**. Nothing to synchronize.

```cpp
template <class F>
void map_par(const std::vector<float>& in, std::vector<float>& out, F f, int T) {
    parallel_chunks(T, in.size(), [&](int, std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) out[i] = f(in[i]);
    });
}
```

`parallel_chunks` is the small helper in `par.h` that runs `body(t, lo, hi)` on `T` threads, one contiguous chunk each, and joins them. (It is Chapter 22's `std::thread` plus the blocked split of 23.1.)

```cpp
// par.h — tiny helpers used by the chapter-23 programs (built on std::thread from Chapter 22).
#pragma once
#include <cstddef>
#include <thread>
#include <vector>

inline int default_threads() {
    unsigned h = std::thread::hardware_concurrency();
    return h == 0 ? 2 : static_cast<int>(h);
}

// Run body(t) for t = 0..T-1, one std::thread each, and join them all.
template <class Body>
void parallel_run(int T, Body body) {
    std::vector<std::thread> ts;
    for (int t = 0; t < T; ++t) ts.emplace_back(body, t);
    for (auto& th : ts) th.join();
}

// Split [0, n) into T contiguous chunks and run body(t, lo, hi) for each chunk on its own thread.
template <class Body>
void parallel_chunks(int T, std::size_t n, Body body) {
    parallel_run(T, [&](int t) {
        std::size_t lo = n * static_cast<std::size_t>(t) / static_cast<std::size_t>(T);
        std::size_t hi = n * static_cast<std::size_t>(t + 1) / static_cast<std::size_t>(T);
        body(t, lo, hi);
    });
}
```

Map is also the first stage of nearly everything else: compute flags, compute bins, compute a per-element weight. On a GPU, vector add, `saxpy`, `relu`, `exp`, gamma correction and color conversion are all maps. **They are limited by memory bandwidth, not arithmetic** (Chapter 21): each element is read once and written once.

---

## 23.4 Reduce

Many inputs, one result: sum, max, min, dot product, "any true?". Chapter 22 gave you the first version: **per-thread partial results, then combine**. Here is the second level, the one the *threads of a GPU block* use: the **tree**.

```cpp
// map_reduce.cpp — the two simplest patterns: MAP (one output per input) and REDUCE (many inputs -> one).
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
#include "par.h"

// ---------------- MAP: out[i] = f(in[i]) ----------------
// Every output depends only on its own input -> any thread can do any element, in any order.
template <class F>
void map_par(const std::vector<float>& in, std::vector<float>& out, F f, int T) {
    parallel_chunks(T, in.size(), [&](int, std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) out[i] = f(in[i]);
    });
}

// ---------------- REDUCE, level 1: per-thread partials, then combine (Chapter 22) ----------------
double reduce_par(const std::vector<float>& v, int T) {
    std::vector<double> part(static_cast<std::size_t>(T), 0.0);
    parallel_chunks(T, v.size(), [&](int t, std::size_t lo, std::size_t hi) {
        double local = 0;
        for (std::size_t i = lo; i < hi; ++i) local += v[i];
        part[static_cast<std::size_t>(t)] = local;
    });
    return std::accumulate(part.begin(), part.end(), 0.0);
}

// ---------------- REDUCE, level 2: the TREE (what one GPU block does) ----------------
// n values; at each step the first 'stride' "threads" each add the element 'stride' away.
// log2(n) steps instead of n steps. Works in place on a copy; n must be a power of two here.
float tree_reduce(std::vector<float> v) {
    for (std::size_t stride = v.size() / 2; stride > 0; stride /= 2) {
        for (std::size_t tid = 0; tid < stride; ++tid)        // "all these threads run at the same time"
            v[tid] += v[tid + stride];
        // (on a GPU there is a __syncthreads() here)
    }
    return v[0];
}

int main() {
    const int T = default_threads();

    // --- map ---
    std::vector<float> in(1000), out(1000);
    for (int i = 0; i < 1000; ++i) in[static_cast<std::size_t>(i)] = static_cast<float>(i) * 0.5f;
    map_par(in, out, [](float x) { return x * x + 1.0f; }, T);
    bool ok = true;
    for (std::size_t i = 0; i < in.size(); ++i) ok = ok && out[i] == in[i] * in[i] + 1.0f;
    std::printf("map  (x*x+1, %d threads): %s   out[10]=%.2f out[999]=%.2f\n", T, ok ? "matches serial" : "MISMATCH", out[10], out[999]);

    // --- tree reduce on 8 numbers, step by step ---
    std::vector<float> small = {3, 1, 7, 0, 4, 1, 6, 3};
    std::printf("\ntree reduce of {3,1,7,0,4,1,6,3}:\n");
    {
        std::vector<float> v = small;
        std::printf("  start    : ");
        for (float x : v) std::printf("%4.0f", x);
        std::printf("\n");
        for (std::size_t stride = v.size() / 2; stride > 0; stride /= 2) {
            for (std::size_t tid = 0; tid < stride; ++tid) v[tid] += v[tid + stride];
            std::printf("  stride %zu : ", stride);
            for (std::size_t i = 0; i < v.size(); ++i) {
                if (i < stride) std::printf("%4.0f", v[i]); else std::printf("   .");
            }
            std::printf("\n");
        }
        std::printf("  result = %.0f (serial sum = %.0f)\n", v[0], std::accumulate(small.begin(), small.end(), 0.0f));
    }

    // --- reduce: the three ways agree on integers, but differ on floats ---
    const std::size_t n = 1u << 22;                          // 4 194 304 values, a power of two
    std::vector<float> data(n, 0.1f);                        // exact sum of 0.1f values (as double) is n * 0.100000001490116...
    double exact = 0;
    for (float x : data) exact += x;                         // double accumulator: our reference

    float serial_f = 0;
    for (float x : data) serial_f += x;                      // naive float accumulation
    float tree_f = tree_reduce(data);
    double par_d = reduce_par(data, T);

    std::printf("\nsum of %zu copies of 0.1f\n", n);
    std::printf("  reference (double accumulator) : %.3f\n", exact);
    std::printf("  serial float accumulator       : %.3f   (error %.3f)\n", static_cast<double>(serial_f), static_cast<double>(serial_f) - exact);
    std::printf("  tree reduction in float        : %.3f   (error %.3f)\n", static_cast<double>(tree_f), static_cast<double>(tree_f) - exact);
    std::printf("  per-thread double partials     : %.3f   (error %.3f)\n", par_d, par_d - exact);

    // --- integers: every order gives the same answer ---
    std::mt19937 rng(7);
    std::vector<int> ints(1 << 20);
    for (auto& x : ints) x = static_cast<int>(rng() % 100);
    long long serial_i = std::accumulate(ints.begin(), ints.end(), 0LL);
    std::vector<long long> part(static_cast<std::size_t>(T), 0);
    parallel_chunks(T, ints.size(), [&](int t, std::size_t lo, std::size_t hi) {
        long long s = 0;
        for (std::size_t i = lo; i < hi; ++i) s += ints[i];
        part[static_cast<std::size_t>(t)] = s;
    });
    long long par_i = std::accumulate(part.begin(), part.end(), 0LL);
    std::printf("\nint sum: serial %lld, %d-thread %lld -> %s\n", serial_i, T, par_i, serial_i == par_i ? "identical" : "DIFFERENT");
    return 0;
}
```

Output:

```
map  (x*x+1, 2 threads): matches serial   out[10]=26.00 out[999]=249501.25

tree reduce of {3,1,7,0,4,1,6,3}:
  start    :    3   1   7   0   4   1   6   3
  stride 4 :    7   2  13   3   .   .   .   .
  stride 2 :   20   5   .   .   .   .   .   .
  stride 1 :   25   .   .   .   .   .   .   .
  result = 25 (serial sum = 25)

sum of 4194304 copies of 0.1f
  reference (double accumulator) : 419430.406
  serial float accumulator       : 402740.781   (error -16689.625)
  tree reduction in float        : 419430.406   (error 0.000)
  per-thread double partials     : 419430.406   (error 0.000)

int sum: serial 51879260, 2-thread 51879260 -> identical
```

### How the tree works

```
stride 4:  v[0]+=v[4]  v[1]+=v[5]  v[2]+=v[6]  v[3]+=v[7]        4 additions, all independent
stride 2:  v[0]+=v[2]  v[1]+=v[3]                                  2 additions, all independent
stride 1:  v[0]+=v[1]                                              1 addition
```

Within one step every addition is independent, so a thread can do each of them **at the same moment**; between steps there must be a barrier (on a GPU, `__syncthreads()`). The serial sum needs `n - 1` *dependent* steps; the tree needs `log2(n)` steps of *shrinking* parallel width. For `n = 1024` that is 10 steps instead of 1023. The total number of additions is the same, `n - 1`.

### Reduction and floating-point numbers

The last block of the output is a warning that Chapter 24 will explain in full:

- The **serial float accumulator** ended at 402 740.8 instead of 419 430.4: **4% too small**. Once the running sum is large (the ulp near 400 000 is 1/32), each `+ 0.1f` is rounded to a multiple of 1/32 and the rounding errors are biased in one direction, so a long serial accumulation loses a surprising amount.
- The **tree** and the **per-thread partials in `double`** both landed on the reference value, because they add numbers of similar size to each other. (Honest caveat: with 4 million *equal* values the tree is an unusually friendly case; do not expect exact zero error on arbitrary data.)
- With **integers** every order gives the identical answer; with **floats** a different order gives a *different* answer, and there is no "right" order, only more or less accurate ones. A GPU reduction, a CPU reduction and your serial loop will generally **not agree to the last digit**. Compare with a tolerance (Chapter 19).

> 🎯 **CUDA alert.** In a real kernel each thread first accumulates its own partial result in a register (a grid-stride loop), the block runs this tree in `__shared__` memory with a `__syncthreads()` between steps, and one `atomicAdd` per block combines the block results. You will run exactly that kernel in the simulator in Section 23.10.

---

## 23.5 Scan (prefix sum)

Scan looks inherently serial: `out[i]` needs `out[i-1]`. It is not. Given `{3,1,7,0,4,1,6,3}`:

- **inclusive** scan: `out[i] = in[0] + ... + in[i]` → `3 4 11 11 15 16 22 25`
- **exclusive** scan: `out[i] = in[0] + ... + in[i-1]` → `0 3 4 11 11 15 16 22`

Scan is the workhorse behind compaction, sorting (radix sort), allocation of output positions, and many "where does my output go?" problems. **Four implementations, all checked against `std::inclusive_scan` / `std::exclusive_scan`:**

```cpp
// scan.cpp — SCAN (prefix sum): out[i] = in[0] + ... + in[i]   (inclusive)   or   in[0] + ... + in[i-1]   (exclusive)
// Four implementations, all checked against std::inclusive_scan / std::exclusive_scan.
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
#include "par.h"

using Vec = std::vector<long long>;

void print(const char* label, const Vec& v) {
    std::printf("  %-22s", label);
    for (long long x : v) std::printf("%4lld", x);
    std::printf("\n");
}

// 1. Hillis-Steele: log2(n) steps, every step every element adds the one 'offset' to its left.
//    Simple and fully parallel, but does O(n log n) additions. Needs a second buffer (reads old, writes new).
Vec scan_hillis_steele(Vec a) {                       // inclusive
    Vec b(a.size());
    for (std::size_t offset = 1; offset < a.size(); offset *= 2) {
        for (std::size_t i = 0; i < a.size(); ++i)    // "one thread per element, all at once"
            b[i] = i >= offset ? a[i] + a[i - offset] : a[i];
        a.swap(b);                                    // (a barrier on a GPU)
    }
    return a;
}

// 2. Blelloch: work-efficient (O(n) additions), exclusive, in place. n must be a power of two.
//    Up-sweep builds partial sums in a tree; down-sweep distributes them.
Vec scan_blelloch(Vec a) {                            // exclusive
    const std::size_t n = a.size();
    for (std::size_t d = 1; d < n; d *= 2)                        // up-sweep (reduce)
        for (std::size_t i = 2 * d - 1; i < n; i += 2 * d) a[i] += a[i - d];
    a[n - 1] = 0;                                                 // clear the root
    for (std::size_t d = n / 2; d >= 1; d /= 2) {                 // down-sweep
        for (std::size_t i = 2 * d - 1; i < n; i += 2 * d) {
            long long left = a[i - d];
            a[i - d] = a[i];
            a[i] += left;
        }
        if (d == 1) break;
    }
    return a;
}

// 3. Three-phase blocked scan with real threads (the practical CPU / multi-block GPU recipe):
//    phase 1: each block scans its own chunk and records the chunk total
//    phase 2: scan the (few) chunk totals
//    phase 3: each block adds the total of all earlier chunks to its elements
Vec scan_blocked_parallel(const Vec& in, int T) {      // inclusive
    Vec out(in.size());
    Vec block_total(static_cast<std::size_t>(T), 0);
    parallel_chunks(T, in.size(), [&](int t, std::size_t lo, std::size_t hi) {        // phase 1
        long long run = 0;
        for (std::size_t i = lo; i < hi; ++i) { run += in[i]; out[i] = run; }
        block_total[static_cast<std::size_t>(t)] = run;
    });
    Vec offset(static_cast<std::size_t>(T), 0);                                         // phase 2 (tiny, serial)
    for (int t = 1; t < T; ++t) offset[static_cast<std::size_t>(t)] = offset[static_cast<std::size_t>(t - 1)] + block_total[static_cast<std::size_t>(t - 1)];
    parallel_chunks(T, in.size(), [&](int t, std::size_t lo, std::size_t hi) {        // phase 3
        long long add = offset[static_cast<std::size_t>(t)];
        for (std::size_t i = lo; i < hi; ++i) out[i] += add;
    });
    return out;
}

int main() {
    const int T = default_threads();

    // ---- a small, visible example ----
    Vec in = {3, 1, 7, 0, 4, 1, 6, 3};
    Vec inc(in.size()), exc(in.size());
    std::inclusive_scan(in.begin(), in.end(), inc.begin());
    std::exclusive_scan(in.begin(), in.end(), exc.begin(), 0LL);
    std::printf("scan of a small array:\n");
    print("input", in);
    print("inclusive (std)", inc);
    print("exclusive (std)", exc);
    print("Hillis-Steele (incl.)", scan_hillis_steele(in));
    print("Blelloch (excl.)", scan_blelloch(in));
    print("3-phase, 2 blocks", scan_blocked_parallel(in, 2));

    // ---- Hillis-Steele step by step ----
    std::printf("\nHillis-Steele steps:\n");
    {
        Vec a = in, b(in.size());
        print("start", a);
        for (std::size_t offset = 1; offset < a.size(); offset *= 2) {
            for (std::size_t i = 0; i < a.size(); ++i) b[i] = i >= offset ? a[i] + a[i - offset] : a[i];
            a.swap(b);
            char label[64];
            std::snprintf(label, sizeof label, "after offset %zu", offset);
            print(label, a);
        }
    }

    // ---- large random check (integers: any order is exact) ----
    std::mt19937 rng(42);
    int bad = 0;
    for (std::size_t n : {1u << 4, 1u << 10, 1u << 16, 1u << 20}) {
        Vec a(n);
        for (auto& x : a) x = static_cast<long long>(rng() % 1000);
        Vec ref_inc(n), ref_exc(n);
        std::inclusive_scan(a.begin(), a.end(), ref_inc.begin());
        std::exclusive_scan(a.begin(), a.end(), ref_exc.begin(), 0LL);
        bool a1 = scan_hillis_steele(a) == ref_inc;
        bool a2 = scan_blelloch(a) == ref_exc;
        bool a3 = scan_blocked_parallel(a, T) == ref_inc;
        std::printf("n=%7zu  Hillis-Steele %s  Blelloch %s  3-phase(%d threads) %s\n", n,
                    a1 ? "ok" : "BAD", a2 ? "ok" : "BAD", T, a3 ? "ok" : "BAD");
        bad += !(a1 && a2 && a3);
    }
    // work count: additions performed
    std::size_t n = 1u << 20, lg = 20;
    std::printf("\nadditions for n = 2^20:  serial %zu | Hillis-Steele ~ n*log2(n) = %zu | Blelloch ~ 2n = %zu\n",
                n - 1, n * lg - (n - 1), 2 * (n - 1));
    return bad;
}
```

Output:

```
scan of a small array:
  input                    3   1   7   0   4   1   6   3
  inclusive (std)          3   4  11  11  15  16  22  25
  exclusive (std)          0   3   4  11  11  15  16  22
  Hillis-Steele (incl.)    3   4  11  11  15  16  22  25
  Blelloch (excl.)         0   3   4  11  11  15  16  22
  3-phase, 2 blocks        3   4  11  11  15  16  22  25

Hillis-Steele steps:
  start                    3   1   7   0   4   1   6   3
  after offset 1           3   4   8   7   4   5   7   9
  after offset 2           3   4  11  11  12  12  11  14
  after offset 4           3   4  11  11  15  16  22  25
n=     16  Hillis-Steele ok  Blelloch ok  3-phase(2 threads) ok
n=   1024  Hillis-Steele ok  Blelloch ok  3-phase(2 threads) ok
n=  65536  Hillis-Steele ok  Blelloch ok  3-phase(2 threads) ok
n=1048576  Hillis-Steele ok  Blelloch ok  3-phase(2 threads) ok

additions for n = 2^20:  serial 1048575 | Hillis-Steele ~ n*log2(n) = 19922945 | Blelloch ~ 2n = 2097150
```

### The three parallel algorithms

**Hillis–Steele (step-efficient).** In step `k`, every element adds the element `2^k` to its left (see the trace above: offsets 1, 2, 4). After `log2(n)` steps every element holds its full prefix. Simple and fully parallel, **but it does `n * log2(n)` additions: about 19.9 million for `n = 2^20`, 19 times the serial 1.05 million.** It must read from one array and write to another (the code swaps `a` and `b`); doing it in place would let some elements read values already updated in the same step: a race. It is the algorithm of choice for **small** arrays that fit in one block (for example a warp), where doing extra work costs little and fewer steps matter.

**Blelloch (work-efficient).** An **up-sweep** builds partial sums up a tree (this is exactly the tree reduce of 23.4, remembering the intermediate nodes), then the root is cleared and a **down-sweep** pushes prefix values back down. About `2n` additions in total (2.1 million), **only twice the serial work**, in `2 * log2(n)` steps. Exclusive by construction; this version needs `n` to be a power of two.

**Three-phase blocked scan (what you actually use for big arrays).**

```
phase 1: each block scans its own chunk and records the chunk total
phase 2: scan the (few) chunk totals
phase 3: each block adds the total of all earlier chunks to its elements
```

Phases 1 and 3 are perfectly parallel; phase 2 is tiny. This is how a multi-block GPU scan works too: blocks cannot talk to each other inside a kernel, so the block totals are handled in a second (small) step or a second kernel. Libraries such as Thrust and CUB use a single-pass refinement of the same idea.

### Rules of thumb

| Algorithm | Work | Steps | Use when |
|---|---|---|---|
| serial | `n` | `n` | one thread |
| Hillis–Steele | `n log n` | `log n` | tiny arrays inside a warp or block |
| Blelloch | `2n` | `2 log n` | inside a block, when work matters |
| 3-phase blocked | `~2n` | 3 passes | large arrays, across blocks or threads |

> 🎯 **CUDA alert.** You will almost never write scan yourself: `thrust::inclusive_scan` / `exclusive_scan` or `cub::DeviceScan` do it. But you must know what it is, because **compaction, radix sort, sparse-matrix formats, and "give each thread its output slot" all reduce to it** (Section 23.7).

---

## 23.6 Stencil and histogram

### Stencil

A **stencil** computes each output from a fixed neighbourhood of inputs: blur, edge detection, finite differences, the heat equation, convolution. The simplest is the 3-point average, `out[i] = (in[i-1] + in[i] + in[i+1]) / 3`, with boundaries handled by clamping to the edge.

```cpp
// stencil_hist.cpp — STENCIL (each output reads a neighbourhood) and HISTOGRAM (many inputs -> few bins).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "par.h"

// ---------------- 1-D stencil: out[i] = (in[i-1] + in[i] + in[i+1]) / 3, edges clamp ----------------
inline float at(const std::vector<float>& v, long i) {                 // clamp-to-edge boundary
    long n = static_cast<long>(v.size());
    return v[static_cast<std::size_t>(std::min(std::max(i, 0L), n - 1))];
}
void stencil_serial(const std::vector<float>& in, std::vector<float>& out) {
    for (long i = 0; i < static_cast<long>(in.size()); ++i)
        out[static_cast<std::size_t>(i)] = (at(in, i - 1) + at(in, i) + at(in, i + 1)) / 3.0f;
}
void stencil_par(const std::vector<float>& in, std::vector<float>& out, int T) {
    parallel_chunks(T, in.size(), [&](int, std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i)                          // reads neighbours that belong to OTHER threads:
            out[i] = (at(in, static_cast<long>(i) - 1) + at(in, static_cast<long>(i)) + at(in, static_cast<long>(i) + 1)) / 3.0f;
    });                                                                // safe, because 'in' is read-only and 'out' is separate
}

// The "tiled with halo" version: the CPU twin of a CUDA kernel that loads a tile into __shared__ memory.
// Each "block" copies BS elements plus 1 halo element on each side into a small local array, then computes from it.
constexpr int BS = 64;
void stencil_tiled(const std::vector<float>& in, std::vector<float>& out) {
    const long n = static_cast<long>(in.size());
    for (long base = 0; base < n; base += BS) {                         // one iteration = one "block"
        float tile[BS + 2];                                             // the "shared memory"
        for (int k = 0; k < BS + 2; ++k) tile[k] = at(in, base + k - 1);// k=0 and k=BS+1 are the halo cells
        for (int k = 0; k < BS && base + k < n; ++k)                    // each "thread" k
            out[static_cast<std::size_t>(base + k)] = (tile[k] + tile[k + 1] + tile[k + 2]) / 3.0f;
    }
}

// The classic bug: doing the stencil IN PLACE. Output i must see the OLD values of its neighbours.
void stencil_inplace_wrong(std::vector<float>& v) {
    for (long i = 0; i < static_cast<long>(v.size()); ++i)
        v[static_cast<std::size_t>(i)] = (at(v, i - 1) + at(v, i) + at(v, i + 1)) / 3.0f;   // reads values already overwritten
}

// ---------------- 2-D 5-point stencil (one Jacobi / heat-diffusion step), rows split among threads ----------------
void heat_step(const std::vector<float>& u, std::vector<float>& v, int n, int T) {
    parallel_chunks(T, static_cast<std::size_t>(n), [&](int, std::size_t lo, std::size_t hi) {
        for (std::size_t r = lo; r < hi; ++r)
            for (int c = 0; c < n; ++c) {
                std::size_t i = r * static_cast<std::size_t>(n) + static_cast<std::size_t>(c);
                if (r == 0 || r + 1 == static_cast<std::size_t>(n) || c == 0 || c == n - 1) { v[i] = u[i]; continue; }   // fixed border
                v[i] = 0.25f * (u[i - 1] + u[i + 1] + u[i - static_cast<std::size_t>(n)] + u[i + static_cast<std::size_t>(n)]);
            }
    });
}

// ---------------- histogram: float values in [0,1) -> 10 bins ----------------
// privatized: one local histogram per thread, merged at the end (Chapter 22's winning pattern)
std::vector<long long> histogram_par(const std::vector<float>& v, int bins, int T) {
    std::vector<std::vector<long long>> local(static_cast<std::size_t>(T), std::vector<long long>(static_cast<std::size_t>(bins) + 64, 0));  // +64 slack: keeps neighbours apart
    parallel_chunks(T, v.size(), [&](int t, std::size_t lo, std::size_t hi) {
        long long* h = local[static_cast<std::size_t>(t)].data();
        for (std::size_t i = lo; i < hi; ++i) {
            int b = static_cast<int>(v[i] * static_cast<float>(bins));
            b = std::min(std::max(b, 0), bins - 1);                      // clamp (a value of exactly 1.0 would overflow)
            ++h[b];
        }
    });
    std::vector<long long> out(static_cast<std::size_t>(bins), 0);
    for (const auto& h : local)
        for (int b = 0; b < bins; ++b) out[static_cast<std::size_t>(b)] += h[static_cast<std::size_t>(b)];
    return out;
}

int main() {
    const int T = default_threads();

    // ---- 1-D stencil on a small array, visible ----
    std::vector<float> a = {0, 0, 0, 9, 0, 0, 0, 0};
    std::vector<float> s(a.size()), p(a.size()), t2(a.size());
    stencil_serial(a, s);
    stencil_par(a, p, 2);
    stencil_tiled(a, t2);
    auto show = [](const char* label, const std::vector<float>& v) {
        std::printf("  %-22s", label);
        for (float x : v) std::printf("%6.2f", static_cast<double>(x));
        std::printf("\n");
    };
    std::printf("1-D stencil (3-point average):\n");
    show("input", a);
    show("serial", s);
    show("2 threads", p);
    show("tiled (halo)", t2);
    std::vector<float> w = a;
    stencil_inplace_wrong(w);
    show("IN PLACE (wrong!)", w);

    // ---- big check ----
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    std::vector<float> big(1'000'003);                                   // deliberately not a multiple of anything
    for (auto& x : big) x = U(rng);
    std::vector<float> o1(big.size()), o2(big.size()), o3(big.size());
    stencil_serial(big, o1);
    stencil_par(big, o2, T);
    stencil_tiled(big, o3);
    std::printf("\nn = %zu: parallel equals serial: %s, tiled equals serial: %s\n", big.size(),
                o1 == o2 ? "yes" : "NO", o1 == o3 ? "yes" : "NO");

    // ---- 2-D heat step ----
    const int n = 6;
    std::vector<float> u(static_cast<std::size_t>(n) * n, 0.0f), v(u.size(), 0.0f);
    for (int c = 0; c < n; ++c) u[static_cast<std::size_t>(c)] = 100.0f;      // top edge hot
    std::printf("\n2-D heat diffusion, %dx%d, top edge fixed at 100, 3 steps:\n", n, n);
    for (int step = 0; step < 3; ++step) { heat_step(u, v, n, T); u.swap(v); }
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) std::printf("%7.2f", static_cast<double>(u[static_cast<std::size_t>(r * n + c)]));
        std::printf("\n");
    }

    // ---- histogram ----
    std::vector<float> data(2'000'000);
    for (auto& x : data) x = U(rng);
    data[0] = 1.0f;                                                       // an edge value: must land in the last bin, not past it
    std::vector<long long> h = histogram_par(data, 10, T);
    std::vector<long long> ref(10, 0);
    for (float x : data) { int b = static_cast<int>(x * 10.0f); b = std::min(std::max(b, 0), 9); ++ref[static_cast<std::size_t>(b)]; }
    long long total = 0;
    for (long long c : h) total += c;
    std::printf("\nhistogram of %zu uniform values into 10 bins (expect about 200000 each):\n  ", data.size());
    for (long long c : h) std::printf("%lld ", c);
    std::printf("\n  total = %lld, equals serial: %s\n", total, h == ref ? "yes" : "NO");
    return 0;
}
```

Output:

```
1-D stencil (3-point average):
  input                   0.00  0.00  0.00  9.00  0.00  0.00  0.00  0.00
  serial                  0.00  0.00  3.00  3.00  3.00  0.00  0.00  0.00
  2 threads               0.00  0.00  3.00  3.00  3.00  0.00  0.00  0.00
  tiled (halo)            0.00  0.00  3.00  3.00  3.00  0.00  0.00  0.00
  IN PLACE (wrong!)       0.00  0.00  3.00  4.00  1.33  0.44  0.15  0.05

n = 1000003: parallel equals serial: yes, tiled equals serial: yes

2-D heat diffusion, 6x6, top edge fixed at 100, 3 steps:
 100.00 100.00 100.00 100.00 100.00 100.00
   0.00  35.94  43.75  43.75  35.94   0.00
   0.00   9.38  12.50  12.50   9.38   0.00
   0.00   1.56   1.56   1.56   1.56   0.00
   0.00   0.00   0.00   0.00   0.00   0.00
   0.00   0.00   0.00   0.00   0.00   0.00
```

Three lessons:

1. **Reading a neighbour's input is fine.** Thread 0's last output reads an element that thread 1 "owns", but `in` is read-only and `out` is a *separate* array, so there is no race. **A stencil must write to a different array than it reads (double buffering).**
2. **The in-place version is wrong**, and the last row of the 1-D example shows how: when `out[i]` is computed, `in[i-1]` has *already been overwritten*, so the "average" smears the 9 along the whole array (`3.00 4.00 1.33 0.44 ...`). In parallel it is worse: the result would also depend on thread timing.
3. **The tiled-with-halo version** copies `BS` elements plus one **halo** cell on each side into a small local array `tile[BS + 2]` and computes from that. On the CPU it is just a tidy way to say "reuse neighbours from fast memory" (Chapter 21's blocking). On a GPU the tile lives in **`__shared__` memory**, and the halo cells are loaded by the edge threads; Section 23.10 runs that kernel.

The 2-D version is the **heat equation / Jacobi step**: each cell becomes the average of its four neighbours, and rows are divided among threads. Watch the heat leak down from the hot top edge, symmetric left and right, as it should be.

> **Boundary handling is where stencil bugs live.** Clamp, wrap, zero-pad and mirror all give different answers at the edges; decide which one you mean, and test an array whose size is *not* a multiple of the block size (the check above uses `n = 1 000 003`).

### Histogram

Many inputs, few bins. Chapter 22's lesson applies unchanged: **a histogram with one shared array of bins is a contention disaster (atomic per bin ran ~30× slower than serial); one private histogram per thread, merged at the end, wins.** The version in this file bins floats in `[0, 1)` into 10 bins:

```
histogram of 2000000 uniform values into 10 bins (expect about 200000 each):
  199960 199916 200296 200073 199376 199443 200262 200027 199953 200694 
  total = 2000000, equals serial: yes
```

Two details: the bin index is `int(v * bins)` and **must be clamped**, because the value exactly `1.0` would produce bin 10 and write one past the end (the test deliberately plants a `1.0`); and each private histogram has slack padding so two threads' histograms do not share a cache line (Chapter 22's false-sharing lesson).

---

## 23.7 Gather, scatter and stream compaction

### Gather and scatter

```
gather:   out[i] = in[idx[i]]      reads are scattered, writes are in order
scatter:  out[idx[i]] = in[i]      reads are in order, writes are scattered
```

```cpp
// gather_scatter_compact.cpp — GATHER, SCATTER and STREAM COMPACTION (filter) built from scan.
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
#include "par.h"

// ---------------- gather: out[i] = in[idx[i]]   (reads are scattered, writes are not) ----------------
std::vector<int> gather(const std::vector<int>& in, const std::vector<int>& idx, int T) {
    std::vector<int> out(idx.size());
    parallel_chunks(T, idx.size(), [&](int, std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) out[i] = in[static_cast<std::size_t>(idx[i])];
    });
    return out;
}

// ---------------- scatter: out[idx[i]] = in[i]   (writes are scattered) ----------------
// Safe in parallel ONLY if no two i share the same idx[i] (e.g. idx is a permutation).
std::vector<int> scatter_permutation(const std::vector<int>& in, const std::vector<int>& idx, int T) {
    std::vector<int> out(in.size(), -1);
    parallel_chunks(T, in.size(), [&](int, std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) out[static_cast<std::size_t>(idx[i])] = in[i];
    });
    return out;
}
// If indices can repeat, you need "scatter-add" with an atomic (what CUDA's atomicAdd on a gather-target does).
std::vector<long long> scatter_add(const std::vector<int>& in, const std::vector<int>& idx, std::size_t m, int T) {
    std::vector<std::atomic<long long>> acc(m);
    for (auto& a : acc) a.store(0);
    parallel_chunks(T, in.size(), [&](int, std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) acc[static_cast<std::size_t>(idx[i])].fetch_add(in[i], std::memory_order_relaxed);
    });
    std::vector<long long> out(m);
    for (std::size_t i = 0; i < m; ++i) out[i] = acc[i].load();
    return out;
}

// ---------------- stream compaction: keep the elements that satisfy a predicate, in order ----------------
// Serial idea:  if (pred(x)) out.push_back(x);   <- every iteration depends on the previous one (the write position).
// Parallel idea: 1. flags[i] = pred(in[i])   2. pos = exclusive_scan(flags)   3. if (flags[i]) out[pos[i]] = in[i]
template <class Pred>
std::vector<int> compact_scan(const std::vector<int>& in, Pred pred, int T) {
    std::vector<int> flags(in.size()), pos(in.size());
    parallel_chunks(T, in.size(), [&](int, std::size_t lo, std::size_t hi) {              // step 1: map
        for (std::size_t i = lo; i < hi; ++i) flags[i] = pred(in[i]) ? 1 : 0;
    });
    std::exclusive_scan(flags.begin(), flags.end(), pos.begin(), 0);                      // step 2: scan (serial here; see scan.cpp for parallel)
    int count = in.empty() ? 0 : pos.back() + flags.back();
    std::vector<int> out(static_cast<std::size_t>(count));
    parallel_chunks(T, in.size(), [&](int, std::size_t lo, std::size_t hi) {              // step 3: scatter
        for (std::size_t i = lo; i < hi; ++i)
            if (flags[i]) out[static_cast<std::size_t>(pos[i])] = in[i];
    });
    return out;
}

// Parallel compaction without a global flags array: count per chunk, scan the counts, write at the chunk's offset
template <class Pred>
std::vector<int> compact_chunked(const std::vector<int>& in, Pred pred, int T) {
    std::vector<std::size_t> cnt(static_cast<std::size_t>(T), 0);
    parallel_chunks(T, in.size(), [&](int t, std::size_t lo, std::size_t hi) {
        std::size_t c = 0;
        for (std::size_t i = lo; i < hi; ++i) c += pred(in[i]) ? 1 : 0;
        cnt[static_cast<std::size_t>(t)] = c;
    });
    std::vector<std::size_t> off(static_cast<std::size_t>(T) + 1, 0);
    for (int t = 0; t < T; ++t) off[static_cast<std::size_t>(t) + 1] = off[static_cast<std::size_t>(t)] + cnt[static_cast<std::size_t>(t)];
    std::vector<int> out(off.back());
    parallel_chunks(T, in.size(), [&](int t, std::size_t lo, std::size_t hi) {
        std::size_t w = off[static_cast<std::size_t>(t)];
        for (std::size_t i = lo; i < hi; ++i)
            if (pred(in[i])) out[w++] = in[i];
    });
    return out;
}

// The tempting shortcut: one shared atomic write counter. Correct SET of results, but the ORDER is up to the scheduler.
template <class Pred>
std::vector<int> compact_atomic_counter(const std::vector<int>& in, Pred pred, int T) {
    std::vector<int> out(in.size());
    std::atomic<std::size_t> next{0};
    parallel_chunks(T, in.size(), [&](int, std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i)
            if (pred(in[i])) out[next.fetch_add(1, std::memory_order_relaxed)] = in[i];
    });
    out.resize(next.load());
    return out;
}

void show(const char* label, const std::vector<int>& v, std::size_t maxn = 12) {
    std::printf("  %-26s", label);
    for (std::size_t i = 0; i < v.size() && i < maxn; ++i) std::printf("%4d", v[i]);
    if (v.size() > maxn) std::printf("  ... (%zu items)", v.size());
    std::printf("\n");
}

int main() {
    const int T = default_threads();

    // ---- gather / scatter on a tiny array ----
    std::vector<int> in = {10, 11, 12, 13, 14, 15};
    std::vector<int> perm = {3, 0, 5, 1, 4, 2};                  // a permutation
    std::printf("gather / scatter with idx = {3,0,5,1,4,2}:\n");
    show("in", in);
    show("gather: out[i]=in[idx[i]]", gather(in, perm, T));
    show("scatter: out[idx[i]]=in[i]", scatter_permutation(in, perm, T));

    std::vector<int> repeat_idx = {0, 1, 0, 1, 0, 2};            // repeated targets -> need atomics
    std::vector<long long> sa = scatter_add(in, repeat_idx, 3, T);
    std::printf("  scatter-add with idx = {0,1,0,1,0,2}: bins = %lld %lld %lld   (10+12+14=36, 11+13=24, 15)\n\n", sa[0], sa[1], sa[2]);

    // ---- compaction ----
    std::vector<int> v = {5, 12, 7, 20, 3, 18, 9, 30};
    auto big = [](int x) { return x >= 10; };
    std::printf("compaction: keep values >= 10\n");
    show("input", v);
    std::vector<int> flags(v.size()), pos(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) flags[i] = big(v[i]);
    std::exclusive_scan(flags.begin(), flags.end(), pos.begin(), 0);
    show("flags", flags);
    show("exclusive scan of flags", pos);
    show("compact_scan", compact_scan(v, big, T));

    // ---- large check ----
    std::mt19937 rng(5);
    std::vector<int> data(3'000'001);
    for (auto& x : data) x = static_cast<int>(rng() % 1000);
    auto keep = [](int x) { return x % 7 == 0; };
    std::vector<int> ref;
    std::copy_if(data.begin(), data.end(), std::back_inserter(ref), keep);
    std::vector<int> a = compact_scan(data, keep, T);
    std::vector<int> b = compact_chunked(data, keep, T);
    std::vector<int> c = compact_atomic_counter(data, keep, T);
    std::vector<int> c_sorted = c, ref_sorted = ref;
    std::sort(c_sorted.begin(), c_sorted.end());
    std::sort(ref_sorted.begin(), ref_sorted.end());
    std::printf("\nn = %zu, keep x%%7==0 -> %zu kept (std::copy_if gives %zu)\n", data.size(), a.size(), ref.size());
    std::printf("  compact_scan    identical to std::copy_if (same order): %s\n", a == ref ? "yes" : "NO");
    std::printf("  compact_chunked identical to std::copy_if (same order): %s\n", b == ref ? "yes" : "NO");
    std::printf("  atomic counter: same set of values: %s;  same ORDER as serial: %s\n", c_sorted == ref_sorted ? "yes" : "NO", c == ref ? "yes" : "no");

    // random gather / scatter check
    std::vector<int> idx(data.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::shuffle(idx.begin(), idx.end(), rng);
    std::vector<int> g = gather(data, idx, T);
    std::vector<int> sc = scatter_permutation(g, idx, T);
    std::printf("  scatter(gather(x)) with the same permutation gives x back: %s\n", sc == data ? "yes" : "NO");
    return 0;
}
```

Output:

```
gather / scatter with idx = {3,0,5,1,4,2}:
  in                          10  11  12  13  14  15
  gather: out[i]=in[idx[i]]   13  10  15  11  14  12
  scatter: out[idx[i]]=in[i]  11  13  15  10  14  12
  scatter-add with idx = {0,1,0,1,0,2}: bins = 36 24 15   (10+12+14=36, 11+13=24, 15)

compaction: keep values >= 10
  input                        5  12   7  20   3  18   9  30
  flags                        0   1   0   1   0   1   0   1
  exclusive scan of flags      0   0   1   1   2   2   3   3
  compact_scan                12  20  18  30

n = 3000001, keep x%7==0 -> 429198 kept (std::copy_if gives 429198)
  compact_scan    identical to std::copy_if (same order): yes
  compact_chunked identical to std::copy_if (same order): yes
  atomic counter: same set of values: yes;  same ORDER as serial: no
  scatter(gather(x)) with the same permutation gives x back: yes
```

- **Gather is always safe in parallel** (every thread writes its own `out[i]`), but its reads jump around memory, so it is slow compared with a map (Chapter 21: no spatial locality). On a GPU it is an *uncoalesced* read.
- **Scatter is safe only if no two threads write the same `out` slot** (here `idx` is a permutation). If targets can repeat, two threads race. The fix, when you want to *combine* the colliding values, is **scatter-add with an atomic**, shown in the output: `36 24 15`. (That is the histogram again: the bin is the target.) When you want "one of them wins", the result is nondeterministic; avoid it.

### Stream compaction: the pattern that shows why scan matters

Keep only the elements satisfying a predicate, preserving order. Serially it is trivial:

```cpp
if (pred(x)) out.push_back(x);        // each iteration needs the current output size
```

but that *is* the dependency: where thread `i` writes depends on how many earlier elements passed. **Scan solves it:**

```
input:                  5  12   7  20   3  18   9  30
flags (pred):           0   1   0   1   0   1   0   1
exclusive scan(flags):  0   0   1   1   2   2   3   3     <- the output position for each kept element
out[pos[i]] = in[i]  for every i whose flag is 1:        12  20  18  30
```

Three steps, each parallel: **map** (flags) → **scan** (positions) → **scatter** (write). Both `compact_scan` and the chunked variant reproduce `std::copy_if` **exactly, in the same order**, on 3 million elements. (`compact_chunked` is the CPU-friendly shortcut: count the kept items per chunk, scan the few counts, each chunk writes at its own offset. It is the three-phase scan in disguise.)

### The tempting shortcut and its price

`compact_atomic_counter` has every thread do `out[next.fetch_add(1)] = x`. It is simple and gives the **right set** of elements, but **the order is whatever the scheduler decides** (the check printed `same ORDER as serial: no`, which is the typical outcome with two threads; on a given run it could coincide, but you cannot rely on it). Fine when you only need the set (collecting results); wrong when order matters (sorted data, stable filtering). It also puts every kept element through one contended atomic (Chapter 22). On a GPU the same shortcut is the standard "append to a global list" idiom, and it is a bottleneck for the same reason, which is why `thrust::copy_if` uses scan.

---

## 23.8 Grid-stride loops

What if you have more elements than threads? Or you want a kernel that works for **any** `n` and **any** launch size? Let each thread loop, jumping ahead by the **total number of threads**:

```cpp
for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    ...
}
```

```cpp
// grid_stride.cpp — the GRID-STRIDE LOOP, emulated on the CPU, plus the surprising "CPU and GPU want opposite assignments".
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <set>
#include <vector>
#include "par.h"

// A "kernel launch" with G logical threads, each running  for (i = tid; i < n; i += G)
void show_assignment(int n, int G) {
    std::printf("n = %3d, %d logical threads:\n", n, G);
    int total = 0;
    for (int tid = 0; tid < G; ++tid) {
        std::printf("  thread %d:", tid);
        int cnt = 0;
        for (int i = tid; i < n; i += G) { if (cnt < 8) std::printf(" %d", i); ++cnt; ++total; }
        if (cnt > 8) std::printf(" ... (%d elements)", cnt);
        if (cnt == 0) std::printf(" (idle)");
        std::printf("\n");
    }
    std::printf("  elements processed: %d (n = %d) %s\n\n", total, n, total == n ? "OK" : "MISMATCH");
}

// How many 64-byte cache lines does one "warp" of 32 lanes touch in its FIRST iteration?
int lines_touched(const std::vector<long>& addrs_in_elements) {
    std::set<long> lines;
    for (long e : addrs_in_elements) lines.insert(e * 4 / 64);          // 4-byte floats
    return static_cast<int>(lines.size());
}

double time_ms(void (*f)(std::vector<float>&, const std::vector<float>&, int), std::vector<float>& y, const std::vector<float>& x, int T) {
    double best = 1e300;
    for (int r = 0; r < 5; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        f(y, x, T);
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    return best;
}

// y[i] = 2*x[i] + y[i], work split BLOCKED: thread t owns one contiguous chunk
void saxpy_blocked(std::vector<float>& y, const std::vector<float>& x, int T) {
    parallel_chunks(T, y.size(), [&](int, std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) y[i] = 2.0f * x[i] + y[i];
    });
}
// same work, split CYCLIC (a grid-stride loop with T threads): thread t owns t, t+T, t+2T, ...
void saxpy_cyclic(std::vector<float>& y, const std::vector<float>& x, int T) {
    parallel_run(T, [&](int t) {
        for (std::size_t i = static_cast<std::size_t>(t); i < y.size(); i += static_cast<std::size_t>(T))
            y[i] = 2.0f * x[i] + y[i];
    });
}

int main() {
    // ---- 1. the same loop handles any n and any grid size ----
    show_assignment(20, 8);       // n larger than the grid: each thread loops
    show_assignment(5, 8);        // n smaller than the grid: some threads idle
    show_assignment(100, 8);

    // ---- 2. why GPUs love it: lanes of a warp touch neighbouring addresses ----
    const int n = 1 << 20, warp = 32, G = 1 << 12;      // 4096 logical threads
    std::vector<long> cyclic_first, blocked_first;
    const long chunk = n / G;                           // blocked: thread t owns [t*chunk, (t+1)*chunk)
    for (int lane = 0; lane < warp; ++lane) {
        cyclic_first.push_back(lane);                   // iteration 0 of the grid-stride loop: element = tid
        blocked_first.push_back(static_cast<long>(lane) * chunk);   // iteration 0 of the blocked loop: element = tid * chunk
    }
    std::printf("one warp (32 lanes), first iteration, n = %d, %d logical threads:\n", n, G);
    std::printf("  grid-stride (cyclic): the 32 lanes touch %d cache line(s)\n", lines_touched(cyclic_first));
    std::printf("  blocked chunks      : the 32 lanes touch %d cache lines\n\n", lines_touched(blocked_first));

    // ---- 3. ...but on a CPU, with real threads, it is the OTHER way round ----
    const int T = default_threads();
    std::vector<float> x(20'000'000, 1.0f), y(20'000'000, 0.5f);
    double tb = time_ms(saxpy_blocked, y, x, T);
    double tc = time_ms(saxpy_cyclic, y, x, T);
    bool same = true;
    {   // verify both give the same answer from the same start
        std::vector<float> y1(1000, 0.5f), y2(1000, 0.5f), x1(1000, 1.0f);
        saxpy_blocked(y1, x1, T);
        saxpy_cyclic(y2, x1, T);
        same = y1 == y2;
    }
    std::printf("CPU, %d threads, saxpy on 20M floats (best of 5):\n", T);
    std::printf("  blocked chunks      : %7.1f ms\n", tb);
    std::printf("  cyclic (grid-stride): %7.1f ms   -> %.1fx slower   (results identical: %s)\n", tc, tc / tb, same ? "yes" : "NO");
    return 0;
}
```

Output:

```
n =  20, 8 logical threads:
  thread 0: 0 8 16
  thread 1: 1 9 17
  thread 2: 2 10 18
  thread 3: 3 11 19
  thread 4: 4 12
  thread 5: 5 13
  thread 6: 6 14
  thread 7: 7 15
  elements processed: 20 (n = 20) OK

n =   5, 8 logical threads:
  thread 0: 0
  thread 1: 1
  thread 2: 2
  thread 3: 3
  thread 4: 4
  thread 5: (idle)
  thread 6: (idle)
  thread 7: (idle)
  elements processed: 5 (n = 5) OK

n = 100, 8 logical threads:
  thread 0: 0 8 16 24 32 40 48 56 ... (13 elements)
  ...
  elements processed: 100 (n = 100) OK

one warp (32 lanes), first iteration, n = 1048576, 4096 logical threads:
  grid-stride (cyclic): the 32 lanes touch 2 cache line(s)
  blocked chunks      : the 32 lanes touch 32 cache lines

CPU, 2 threads, saxpy on 20M floats (best of 5):
  blocked chunks      :     8.7 ms
  cyclic (grid-stride):    13.2 ms   -> 1.5x slower   (results identical: yes)
```

(The middle block of the `n = 100` listing is shortened with `...`; the full program prints all eight threads. A second run of the CPU timing gave 9.8 and 13.1 ms, 1.3× slower.)

### Why it is the standard GPU loop

1. **Any `n`, any grid size.** The same kernel is right for `n = 5` (three threads idle) and `n = 10^9`. You can pick the grid size to suit the hardware (a few waves of blocks) instead of to suit `n`.
2. **Coalescing.** In each iteration, consecutive threads of a warp handle consecutive elements: **the 32 lanes of one warp touch 2 cache lines** (32 floats = 128 bytes) instead of **32 lines** if each thread owned a contiguous chunk. Chapter 21's rule: *adjacent threads, adjacent addresses.*
3. **Amortized setup.** A thread can keep a partial result in a register across iterations (the reduction kernel does exactly that).

### ...and why the CPU wants the opposite

The last pair of lines is the surprise. With two real CPU threads, the same `saxpy` was **1.3 to 1.5 times slower** with cyclic assignment than with blocked chunks. On a CPU **each thread is its own stream**: a contiguous chunk gives it clean sequential access (the hardware prefetcher of Chapter 21 loves that) and its own cache lines to write; the cyclic version makes both threads write alternating elements of **the same cache lines**: the false sharing of Chapter 22. (The slowdown is modest because this loop is memory-bound; the effect is larger for compute-bound loops.)

**On a CPU, give each thread a block. On a GPU, give each warp a stride.** The *thread* is the unit of locality on a CPU; the *warp* is the unit on a GPU. Mixing the two mental models is a classic source of both slow CPU code and slow GPU code.

---

## 23.9 The C++ standard parallel algorithms

Most of the patterns above already exist in `<algorithm>` and `<numeric>`:

| Pattern | Standard algorithm |
|---|---|
| map | `std::transform` |
| reduce | `std::reduce` |
| map + reduce | `std::transform_reduce` (dot product, norms) |
| scan | `std::inclusive_scan`, `std::exclusive_scan` |
| compaction | `std::copy_if`, `std::remove_if` |
| sort | `std::sort` |

C++17 added **execution policies**: pass `std::execution::par` (or `par_unseq`) as the first argument and the algorithm may run in parallel.

```cpp
// std_parallel.cpp — the standard algorithms that ARE the patterns, with and without an execution policy.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <execution>
#include <mutex>
#include <numeric>
#include <set>
#include <thread>
#include <vector>

template <class F>
double best_ms(F f) {
    double best = 1e300;
    for (int r = 0; r < 3; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        f();
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    return best;
}

int main() {
    // ---- pattern -> standard algorithm ----
    std::vector<int> v = {3, 1, 7, 0, 4, 1, 6, 3};
    std::vector<int> out(v.size());

    std::transform(v.begin(), v.end(), out.begin(), [](int x) { return x * x; });                    // MAP
    std::printf("transform (map)            :"); for (int x : out) std::printf(" %d", x); std::printf("\n");

    std::printf("reduce                     : %d\n", std::reduce(v.begin(), v.end(), 0));            // REDUCE
    std::printf("transform_reduce (dot v.v) : %d\n", std::transform_reduce(v.begin(), v.end(), v.begin(), 0));   // MAP + REDUCE

    std::inclusive_scan(v.begin(), v.end(), out.begin());                                           // SCAN
    std::printf("inclusive_scan             :"); for (int x : out) std::printf(" %d", x); std::printf("\n");
    std::exclusive_scan(v.begin(), v.end(), out.begin(), 0);
    std::printf("exclusive_scan             :"); for (int x : out) std::printf(" %d", x); std::printf("\n");

    std::vector<int> kept;                                                                          // COMPACTION
    std::copy_if(v.begin(), v.end(), std::back_inserter(kept), [](int x) { return x >= 3; });
    std::printf("copy_if (x >= 3)           :"); for (int x : kept) std::printf(" %d", x); std::printf("\n");

    std::vector<int> s = v;                                                                         // SORT
    std::sort(s.begin(), s.end());
    std::printf("sort                       :"); for (int x : s) std::printf(" %d", x); std::printf("\n");

    // ---- does execution::par actually use more than one thread HERE? ----
    std::vector<int> big(2'000'000, 1);
    std::set<std::thread::id> ids;
    std::mutex m;
    std::for_each(std::execution::par, big.begin(), big.end(), [&](int&) {
        thread_local bool seen = false;
        if (!seen) { seen = true; std::lock_guard<std::mutex> lk(m); ids.insert(std::this_thread::get_id()); }
    });
    std::printf("\nstd::execution::par used %zu thread(s) on this machine\n", ids.size());
#if defined(_PSTL_PAR_BACKEND_TBB)
    std::printf("libstdc++ parallel backend: TBB\n");
#elif defined(_PSTL_PAR_BACKEND_SERIAL)
    std::printf("libstdc++ parallel backend: SERIAL (no TBB found at build time: par == seq)\n");
#endif

    // ---- timing: seq vs par (identical if the backend is serial) ----
    std::vector<float> f(40'000'000, 1.5f);
    double s_seq = 0, s_par = 0;
    double t_seq = best_ms([&] { s_seq = std::reduce(std::execution::seq, f.begin(), f.end(), 0.0); });
    double t_par = best_ms([&] { s_par = std::reduce(std::execution::par, f.begin(), f.end(), 0.0); });
    std::printf("reduce 40M floats: seq %.1f ms, par %.1f ms (sums %.0f and %.0f)\n", t_seq, t_par, s_seq, s_par);
    return 0;
}
```

Output:

```
transform (map)            : 9 1 49 0 16 1 36 9
reduce                     : 25
transform_reduce (dot v.v) : 121
inclusive_scan             : 3 4 11 11 15 16 22 25
exclusive_scan             : 0 3 4 11 11 15 16 22
copy_if (x >= 3)           : 3 7 4 6 3
sort                       : 0 1 1 3 3 4 6 7

std::execution::par used 1 thread(s) on this machine
libstdc++ parallel backend: SERIAL (no TBB found at build time: par == seq)
reduce 40M floats: seq 26.5 ms, par 26.5 ms (sums 60000000 and 60000000)
```

**Read the last three lines carefully: on this machine `std::execution::par` ran on a single thread.** GCC's `libstdc++` implements the parallel algorithms on top of **Intel TBB**; if TBB is not installed when the program is built, the code *still compiles and runs correctly*, but silently falls back to sequential execution. The program above detects that (it counts the distinct thread ids that executed the callback). To get real parallelism, install TBB (`libtbb-dev` on Ubuntu) and link with `-ltbb`. I could not do that here, so **I cannot show you a measured parallel speedup, and I do not want to guess one.** The lesson stands: *never assume a policy made your code parallel; measure.*

Rules for the policies (they apply on all implementations):

- Your callback must be **safe to run concurrently**: no unsynchronized writes to shared data (Chapter 22). With `par_unseq` it must also be safe to interleave on one thread (no locks).
- `std::reduce` and `std::transform_reduce` **may add in any order**, so for floating-point they can give a different result from `std::accumulate` (Section 23.4).
- Exceptions escaping a callback under a parallel policy call `std::terminate`.

> 🎯 **CUDA alert.** **Thrust** is the CUDA twin: `thrust::transform`, `thrust::reduce`, `thrust::inclusive_scan`, `thrust::copy_if`, `thrust::sort`, with the same names and the same shapes, running on the GPU (and a `thrust::device_vector` plays the role of `std::vector`). NVIDIA's `nvc++` can even offload `std::execution::par` to the GPU (`-stdpar`). If a Thrust call does what you need, **use it** rather than writing a kernel: it was written by people who spent years on scan and sort. Chapter 26 reads Thrust-style code.

---

## 23.10 Lab ⭐ — a CPU "CUDA simulator"

Goal: write a `launch(gridDim, blockDim, kernel)` that calls a kernel for every `(blockIdx, threadIdx)`, then write real CUDA-style kernels and run them on your CPU. This is the best way to *own* the CUDA execution model before touching a GPU.

### The simulator

```cpp
// cuda_sim.h — a tiny "CUDA on the CPU" simulator. Requires C++20 (std::barrier, std::atomic_ref).
//
//   launch(grid, block, kernel)               kernel(const Ctx&) runs once per (blockIdx, threadIdx); one host thread
//   launch_par(grid, block, kernel, T)        same, but the BLOCKS are spread over T host threads
//   launch_sync(grid, block, shmem, kernel)   kernel(const Ctx&, Block&) with __shared__ memory and __syncthreads();
//                                             every CUDA thread of a block is a real std::thread (slow, but faithful)
#pragma once
#include <atomic>
#include <barrier>
#include <cstddef>
#include <thread>
#include <vector>

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
    constexpr unsigned count() const { return x * y * z; }
};

struct Ctx {                          // what a kernel sees: the built-in variables
    dim3 gridDim, blockDim, blockIdx, threadIdx;
    constexpr unsigned global_x() const { return blockIdx.x * blockDim.x + threadIdx.x; }
    constexpr unsigned global_y() const { return blockIdx.y * blockDim.y + threadIdx.y; }
    constexpr unsigned grid_size_x() const { return gridDim.x * blockDim.x; }     // total threads along x (for grid-stride loops)
};

// ---------------- launch: all threads in nested loops (no barriers possible) ----------------
template <class Kernel>
void launch(dim3 grid, dim3 block, Kernel kernel) {
    for (unsigned bz = 0; bz < grid.z; ++bz) for (unsigned by = 0; by < grid.y; ++by) for (unsigned bx = 0; bx < grid.x; ++bx)
        for (unsigned tz = 0; tz < block.z; ++tz) for (unsigned ty = 0; ty < block.y; ++ty) for (unsigned tx = 0; tx < block.x; ++tx)
            kernel(Ctx{grid, block, dim3(bx, by, bz), dim3(tx, ty, tz)});
}

// ---------------- launch_par: blocks are independent, so run them on several host threads ----------------
template <class Kernel>
void launch_par(dim3 grid, dim3 block, Kernel kernel, int T) {
    const unsigned nblocks = grid.count();
    std::vector<std::thread> workers;
    for (int w = 0; w < T; ++w)
        workers.emplace_back([=, &kernel] {
            for (unsigned b = static_cast<unsigned>(w); b < nblocks; b += static_cast<unsigned>(T)) {      // block b -> worker (b mod T)
                dim3 bi(b % grid.x, (b / grid.x) % grid.y, b / (grid.x * grid.y));
                for (unsigned tz = 0; tz < block.z; ++tz) for (unsigned ty = 0; ty < block.y; ++ty) for (unsigned tx = 0; tx < block.x; ++tx)
                    kernel(Ctx{grid, block, bi, dim3(tx, ty, tz)});
            }
        });
    for (auto& t : workers) t.join();
}

// ---------------- launch_sync: shared memory + __syncthreads() ----------------
struct Block {
    std::vector<std::max_align_t> storage;            // the block's __shared__ memory (suitably aligned)
    std::barrier<>* bar = nullptr;
    template <class T> T* shared() { return reinterpret_cast<T*>(storage.data()); }
    void sync() { bar->arrive_and_wait(); }           // __syncthreads(): EVERY thread of the block must reach it
};

template <class Kernel>
void launch_sync(dim3 grid, dim3 block, std::size_t shared_bytes, Kernel kernel) {
    const unsigned nthreads = block.count();
    for (unsigned b = 0; b < grid.count(); ++b) {                      // blocks one after another
        dim3 bi(b % grid.x, (b / grid.x) % grid.y, b / (grid.x * grid.y));
        std::barrier<> bar(static_cast<std::ptrdiff_t>(nthreads));
        Block blk;
        blk.storage.assign((shared_bytes + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t), std::max_align_t{});
        blk.bar = &bar;
        std::vector<std::thread> ts;
        for (unsigned t = 0; t < nthreads; ++t)
            ts.emplace_back([&, t] {
                dim3 ti(t % block.x, (t / block.x) % block.y, t / (block.x * block.y));
                kernel(Ctx{grid, block, bi, ti}, blk);
            });
        for (auto& th : ts) th.join();
    }
}

// ---------------- atomics: CUDA's atomicAdd on a plain int/float/long long ----------------
template <class T> T atomicAdd(T* addr, T v) { return std::atomic_ref<T>(*addr).fetch_add(v, std::memory_order_relaxed); }
```

What it gives you:

| CUDA | Simulator |
|---|---|
| `dim3` | `dim3` (same fields `x, y, z`) |
| `blockIdx`, `threadIdx`, `blockDim`, `gridDim` | the fields of the `Ctx` argument: `c.blockIdx.x`, ... |
| `kernel<<<grid, block>>>(args)` | `launch(grid, block, kernel)` where the kernel is a **lambda** capturing the arrays (Chapter 18) |
| blocks run independently, in any order | `launch_par`: the blocks are spread over host threads |
| `__shared__` memory | `blk.shared<T>()` in `launch_sync`: a per-block array |
| `__syncthreads()` | `blk.sync()`: a `std::barrier` shared by all threads of the block |
| `atomicAdd(&x, v)` | `atomicAdd(&x, v)` built on `std::atomic_ref` (C++20) |

Three launch functions, three levels of fidelity:

1. **`launch`**: all `(block, thread)` pairs in nested loops on one host thread. Fine for any kernel that **does not need `__syncthreads()`**, because each thread's work is independent.
2. **`launch_par`**: same, but each *block* goes to a host thread (`block b` to worker `b mod T`). This models "blocks are independent and may run concurrently, in any order": the key CUDA guarantee. A kernel that depends on block order is wrong on a GPU and will fail here.
3. **`launch_sync`**: for kernels with shared memory and barriers it makes **every CUDA thread of a block a real `std::thread`**, joined by a `std::barrier`. It is slow (thread creation per block) but it has the true semantics: a thread that waits at `sync()` really waits for all the others. Blocks run one after another. (As in real CUDA, if some threads of a block skip a `sync()` that others execute, the block **deadlocks**.)

### The kernels

```cpp
// sim_demo.cpp — kernels written CUDA-style, run on the CPU simulator. Build: g++ -std=c++20 -O2 -pthread sim_demo.cpp
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
#include "cuda_sim.h"

static int g_fail = 0;
static void check(const char* name, bool ok) {
    std::printf("  %-52s %s\n", name, ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
}
static unsigned ceil_div(unsigned a, unsigned b) { return (a + b - 1) / b; }

int main() {
    const unsigned T = std::max(1u, std::thread::hardware_concurrency());
    std::mt19937 rng(11);

    // ============ 1. vector add: one thread per element ============
    std::printf("barrier-free kernels\n");
    const unsigned n = 100'003;                                  // not a multiple of the block size
    std::vector<float> A(n), B(n), C(n), want(n);
    for (unsigned i = 0; i < n; ++i) { A[i] = static_cast<float>(i); B[i] = 2.0f * static_cast<float>(i); want[i] = A[i] + B[i]; }
    const unsigned block = 256, grid = ceil_div(n, block);
    auto vadd = [&](const Ctx& c) {                              // <- this body is what __global__ void vadd(...) would contain
        unsigned i = c.blockIdx.x * c.blockDim.x + c.threadIdx.x;
        if (i < n) C[i] = A[i] + B[i];
    };
    launch(grid, block, vadd);
    check("vector add, launch (serial)", C == want);
    std::fill(C.begin(), C.end(), 0.0f);
    launch_par(grid, block, vadd, static_cast<int>(T));
    check("vector add, launch_par (blocks on host threads)", C == want);

    // ============ 2. saxpy with a grid-stride loop and a SMALL grid ============
    std::vector<float> Y(n, 1.0f), Yw(n, 1.0f);
    for (unsigned i = 0; i < n; ++i) Yw[i] = 3.0f * A[i] + Yw[i];
    launch(dim3(4), dim3(32), [&](const Ctx& c) {                // only 128 threads for 100003 elements
        for (unsigned i = c.global_x(); i < n; i += c.grid_size_x()) Y[i] = 3.0f * A[i] + Y[i];
    });
    check("saxpy, grid-stride loop, 4 blocks x 32 threads", Y == Yw);

    // ============ 3. 1-D stencil (reads neighbours, writes only its own element) ============
    std::vector<float> S(n), Sw(n);
    auto clampi = [&](long i) { return static_cast<unsigned>(std::min(std::max(i, 0L), static_cast<long>(n) - 1)); };
    for (unsigned i = 0; i < n; ++i) Sw[i] = (A[clampi(static_cast<long>(i) - 1)] + A[i] + A[clampi(static_cast<long>(i) + 1)]) / 3.0f;   // cast BEFORE the -1: unsigned 0-1 wraps to 4294967295
    launch_par(grid, block, [&](const Ctx& c) {
        unsigned i = c.global_x();
        if (i < n) S[i] = (A[clampi(static_cast<long>(i) - 1)] + A[i] + A[clampi(static_cast<long>(i) + 1)]) / 3.0f;
    }, static_cast<int>(T));
    check("1-D stencil, launch_par", S == Sw);

    // ============ 4. 2-D: transpose with dim3(16,16) blocks ============
    const unsigned rows = 70, cols = 45;                          // awkward sizes on purpose
    std::vector<int> M(rows * cols), Mt(rows * cols, -1), Mw(rows * cols);
    std::iota(M.begin(), M.end(), 0);
    for (unsigned r = 0; r < rows; ++r) for (unsigned cc = 0; cc < cols; ++cc) Mw[cc * rows + r] = M[r * cols + cc];
    launch(dim3(ceil_div(cols, 16), ceil_div(rows, 16)), dim3(16, 16), [&](const Ctx& c) {
        unsigned col = c.blockIdx.x * c.blockDim.x + c.threadIdx.x;      // x runs along the columns (fastest-varying)
        unsigned row = c.blockIdx.y * c.blockDim.y + c.threadIdx.y;
        if (row < rows && col < cols) Mt[col * rows + row] = M[row * cols + col];
    });
    check("2-D transpose, 16x16 blocks, 70x45 matrix", Mt == Mw);

    // ============ 5. block reduction with __shared__ and __syncthreads ============
    std::printf("\nkernels with __shared__ and __syncthreads (every CUDA thread is a real std::thread)\n");
    const unsigned m = 20'000;
    std::vector<int> v(m);
    for (auto& x : v) x = static_cast<int>(rng() % 100);
    long long want_sum = std::accumulate(v.begin(), v.end(), 0LL);
    long long total = 0;
    const unsigned RB = 64;                                       // block size (power of two)
    launch_sync(dim3(ceil_div(m, RB * 4)), dim3(RB), RB * sizeof(long long), [&](const Ctx& c, Block& blk) {
        long long* s = blk.shared<long long>();
        long long local = 0;                                      // register
        for (unsigned i = c.global_x(); i < m; i += c.grid_size_x()) local += v[i];   // grid-stride: private partial
        s[c.threadIdx.x] = local;
        blk.sync();
        for (unsigned stride = c.blockDim.x / 2; stride > 0; stride /= 2) {       // tree reduction in shared memory
            if (c.threadIdx.x < stride) s[c.threadIdx.x] += s[c.threadIdx.x + stride];
            blk.sync();
        }
        if (c.threadIdx.x == 0) atomicAdd(&total, s[0]);          // ONE atomic per block
    });
    check("block reduction + one atomicAdd per block", total == want_sum);

    // ============ 6. histogram with a per-block shared histogram ============
    std::vector<unsigned char> data(50'000);
    for (auto& x : data) x = static_cast<unsigned char>(rng());
    std::vector<unsigned> hist(256, 0), hist_want(256, 0);
    for (unsigned char x : data) ++hist_want[x];
    launch_sync(dim3(8), dim3(64), 256 * sizeof(unsigned), [&](const Ctx& c, Block& blk) {
        unsigned* local = blk.shared<unsigned>();
        for (unsigned b = c.threadIdx.x; b < 256; b += c.blockDim.x) local[b] = 0;
        blk.sync();
        for (unsigned i = c.global_x(); i < data.size(); i += c.grid_size_x()) atomicAdd(&local[data[i]], 1u);
        blk.sync();
        for (unsigned b = c.threadIdx.x; b < 256; b += c.blockDim.x) atomicAdd(&hist[b], local[b]);
    });
    check("histogram, per-block shared bins + global merge", hist == hist_want);

    // ============ 7. tiled stencil with halo in shared memory ============
    const unsigned TB = 32;
    std::vector<float> St(n, 0.0f);
    launch_sync(dim3(ceil_div(n, TB)), dim3(TB), (TB + 2) * sizeof(float), [&](const Ctx& c, Block& blk) {
        float* tile = blk.shared<float>();                        // tile[0] and tile[TB+1] are the halo cells
        long gi = static_cast<long>(c.global_x());
        tile[c.threadIdx.x + 1] = A[clampi(gi)];
        if (c.threadIdx.x == 0)       tile[0]      = A[clampi(gi - 1)];
        if (c.threadIdx.x == TB - 1)  tile[TB + 1] = A[clampi(gi + 1)];
        blk.sync();
        if (c.global_x() < n) St[c.global_x()] = (tile[c.threadIdx.x] + tile[c.threadIdx.x + 1] + tile[c.threadIdx.x + 2]) / 3.0f;
    });
    check("1-D stencil, shared-memory tile with halo", St == Sw);

    // ============ 8. tiled matrix multiply (the Chapter 21 idea in __shared__) ============
    const unsigned N = 64, TILE = 16;
    std::vector<float> MA(N * N), MB(N * N), MC(N * N, 0.0f), MW(N * N, 0.0f);
    for (auto& x : MA) x = static_cast<float>(rng() % 8) * 0.25f;
    for (auto& x : MB) x = static_cast<float>(rng() % 8) * 0.5f;
    for (unsigned i = 0; i < N; ++i) for (unsigned k = 0; k < N; ++k) for (unsigned j = 0; j < N; ++j) MW[i * N + j] += MA[i * N + k] * MB[k * N + j];
    launch_sync(dim3(N / TILE, N / TILE), dim3(TILE, TILE), 2 * TILE * TILE * sizeof(float), [&](const Ctx& c, Block& blk) {
        float* As = blk.shared<float>();
        float* Bs = As + TILE * TILE;
        unsigned row = c.blockIdx.y * TILE + c.threadIdx.y, col = c.blockIdx.x * TILE + c.threadIdx.x;
        float acc = 0.0f;                                         // register
        for (unsigned t = 0; t < N; t += TILE) {
            As[c.threadIdx.y * TILE + c.threadIdx.x] = MA[row * N + t + c.threadIdx.x];
            Bs[c.threadIdx.y * TILE + c.threadIdx.x] = MB[(t + c.threadIdx.y) * N + col];
            blk.sync();
            for (unsigned k = 0; k < TILE; ++k) acc += As[c.threadIdx.y * TILE + k] * Bs[k * TILE + c.threadIdx.x];
            blk.sync();
        }
        MC[row * N + col] = acc;
    });
    check("tiled matmul, 64x64, 16x16 tiles in shared memory", MC == MW);

    // ============ emulation cost ============
    std::printf("\nemulation cost, vector add of 20M floats (best of 3):\n");
    const std::size_t big = 20'000'000;
    std::vector<float> a(big, 1.0f), b(big, 2.0f), cc(big, 0.0f);
    auto best = [](auto&& f) { double m = 1e300; for (int r = 0; r < 3; ++r) { auto t0 = std::chrono::steady_clock::now(); f(); m = std::min(m, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); } return m; };
    double t_loop = best([&] { for (std::size_t i = 0; i < big; ++i) cc[i] = a[i] + b[i]; });
    auto k = [&](const Ctx& c) { std::size_t i = c.global_x(); if (i < big) cc[i] = a[i] + b[i]; };
    unsigned gbig = static_cast<unsigned>((big + 255) / 256);
    double t_launch = best([&] { launch(gbig, 256, k); });
    double t_par = best([&] { launch_par(gbig, 256, k, static_cast<int>(T)); });
    std::printf("  plain for loop        : %6.1f ms\n  launch (serial)       : %6.1f ms\n  launch_par (%u threads): %6.1f ms\n", t_loop, t_launch, T, t_par);

    std::printf("\n%s\n", g_fail == 0 ? "all simulator kernels PASS" : "SOME KERNELS FAILED");
    return g_fail;
}
```

Build and run (note `-std=c++20`):

```bash
g++ -std=c++20 -O2 -Wall -Wextra -pthread sim_demo.cpp -o sim_demo && ./sim_demo
```

Output:

```
barrier-free kernels
  vector add, launch (serial)                          PASS
  vector add, launch_par (blocks on host threads)      PASS
  saxpy, grid-stride loop, 4 blocks x 32 threads       PASS
  1-D stencil, launch_par                              PASS
  2-D transpose, 16x16 blocks, 70x45 matrix            PASS

kernels with __shared__ and __syncthreads (every CUDA thread is a real std::thread)
  block reduction + one atomicAdd per block            PASS
  histogram, per-block shared bins + global merge      PASS
  1-D stencil, shared-memory tile with halo            PASS
  tiled matmul, 64x64, 16x16 tiles in shared memory    PASS

emulation cost, vector add of 20M floats (best of 3):
  plain for loop        :   14.8 ms
  launch (serial)       :   15.3 ms
  launch_par (2 threads):   22.6 ms

all simulator kernels PASS
```

Nine kernels, every one checked against a serial reference on awkward sizes (100 003 elements, a 70×45 matrix). The simulator is a **correctness tool, not a speed tool**: `launch` costs about the same as a plain loop (a lambda that the compiler inlines), but `launch_par` was *slower* here (20M floats of vector add is memory-bound, so two threads do not help, and creating threads costs something), and `launch_sync` is far slower than that. Use it to understand and debug, not to run production work.

### A bug the simulator caught while I wrote it

The first run printed `FAIL` for both stencil kernels. The kernels were right; **my serial reference was wrong**: it computed `clampi(i - 1)` with `i` an `unsigned`, and `0u - 1` wraps around to 4 294 967 295, which then clamped to the *last* element instead of the first. The kernels cast to `long` first (`static_cast<long>(i) - 1`) and were correct. This is the single most common index bug in CUDA code, because `threadIdx` and `blockIdx` are `unsigned int`. **Do index arithmetic that can go negative in a signed type**, and keep the reference implementation as careful as the kernel.

### From simulator kernel to real CUDA

Because the simulator mirrors CUDA, porting is mechanical. Here is the vector add and the grid-stride saxpy (**untested reference**: no `nvcc` here):

```cpp
// simulator
launch(grid, block, [&](const Ctx& c) {
    unsigned i = c.blockIdx.x * c.blockDim.x + c.threadIdx.x;
    if (i < n) C[i] = A[i] + B[i];
});

// real CUDA (untested reference)
__global__ void vadd(const float* A, const float* B, float* C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) C[i] = A[i] + B[i];
}
// host:  vadd<<<(n + 255) / 256, 256>>>(dA, dB, dC, n);   then cudaDeviceSynchronize();
```

```cpp
// simulator: shared-memory block reduction
launch_sync(dim3(blocks), dim3(RB), RB * sizeof(long long), [&](const Ctx& c, Block& blk) {
    long long* s = blk.shared<long long>();
    ... blk.sync(); ... atomicAdd(&total, s[0]);
});

// real CUDA (untested reference)
__global__ void block_sum(const int* v, long long* total, int m) {
    extern __shared__ long long s[];                        // size given as the 3rd launch parameter
    long long local = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m; i += gridDim.x * blockDim.x) local += v[i];
    s[threadIdx.x] = local;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(reinterpret_cast<unsigned long long*>(total), static_cast<unsigned long long>(s[0]));
}
// host: block_sum<<<blocks, RB, RB * sizeof(long long)>>>(dv, dtotal, m);
```

(CUDA's `atomicAdd` has no overload for signed `long long`, so the snippet reinterprets it as `unsigned long long`, which is safe for two's-complement addition.)

The translation table is short:

| Simulator | Real CUDA |
|---|---|
| a lambda `[&](const Ctx& c, ...)` | `__global__ void kernel(params...)` |
| captured arrays | pointer parameters to **device** memory (`cudaMalloc`, Chapter 27) |
| `c.blockIdx.x`, `c.threadIdx.x`, ... | `blockIdx.x`, `threadIdx.x`, ... |
| `blk.shared<T>()` | `__shared__ T s[N]` or `extern __shared__ T s[]` |
| `blk.sync()` | `__syncthreads()` |
| `launch(grid, block, k)` | `k<<<grid, block>>>(args)` plus a synchronize before reading results |
| `atomicAdd` | `atomicAdd` |

> **What the simulator cannot show you.** Real GPUs run threads in **warps of 32 in lockstep** (divergent branches serialize), have **separate device memory** (copies and `cudaMemcpy`), a **much weaker memory model**, and get their speed from tens of thousands of resident threads. The simulator gives you the *programming model*; performance is Chapter 21 plus a profiler.

---

## 23.11 The CUDA connection

| Pattern (this chapter) | How it looks in CUDA |
|---|---|
| thread ID → work | `i = blockIdx.x * blockDim.x + threadIdx.x`, plus `if (i < n)` |
| map | the simplest kernel: one output per thread |
| reduce | grid-stride partial in a register, tree in `__shared__`, `atomicAdd` per block (or a second kernel); or `thrust::reduce`, `cub::DeviceReduce` |
| scan | `thrust::inclusive_scan`, `cub::DeviceScan`; three-phase across blocks |
| histogram | per-block `__shared__` bins + global merge (Chapter 22) |
| stencil | tile + halo in `__shared__`, `__syncthreads()` before computing |
| gather / scatter | uncoalesced reads / writes: avoid, or sort the indices first |
| compaction | `thrust::copy_if` (scan + scatter), or an atomic counter when order does not matter |
| grid-stride loop | the standard way to make a kernel independent of `n` and grid size |
| blocks are independent | no ordering between blocks; communicate between blocks only through global memory and a new kernel launch or atomics |
| double buffering | ping-pong two device arrays between iterations of a stencil or a scan |
| `std::execution::par` | Thrust, or `nvc++ -stdpar` |

The design rule every pattern shares: **make the output index the thread's ID, keep the hot loop on private data, and touch shared data rarely, in bulk, and in a pattern that does not collide.**

---

## 23.12 Hands-On Labs

Set up once:

```bash
mkdir -p ~/cpp-for-cuda/ch23/lab && cd ~/cpp-for-cuda/ch23
```

Type `par.h` first; every program below includes it. Compile with `-pthread`.

### Lab 1 — Thread IDs (15 min)

Type in `thread_ids.cpp`. Change `n` to 23 and the block size to 10. Does the coverage check still pass? Predict `blocks needed` before running.

### Lab 2 — Reduce (30 min)

Type in `map_reduce.cpp`. Change the value from `0.1f` to `1.0f`: what happens to all three float errors, and why? Then fill the array with random floats in `[0, 1)` and compare serial, tree and double-partials against a `double` reference. Which is most accurate on *your* data?

### Lab 3 — Scan (40 min)

Type in `scan.cpp`. Add a **counter for the number of additions** to each algorithm and confirm the table of work (`n - 1`, about `n log n`, about `2n`). Then make `scan_blelloch` work for a size that is **not** a power of two by padding with zeros.

### Lab 4 — Stencil and histogram (30 min)

Type in `stencil_hist.cpp`. Replace the 3-point average with a **5-point** weighted blur (`1 4 6 4 1` / 16). Change the tile size `BS` and the halo width accordingly, and check against the serial version. Then change the boundary rule from clamp to **wrap** (periodic) and observe the change at the ends.

### Lab 5 — Compaction and scatter (30 min)

Type in `gather_scatter_compact.cpp`. Run `compact_atomic_counter` ten times and count how often its order equals the serial order. Then try `compact_scan` with a predicate that keeps **nothing** and one that keeps **everything**: do both work?

### Lab 6 — Blocked vs cyclic (20 min)

Type in `grid_stride.cpp`. Run with 1, 2 and 4 threads. At 1 thread the two should be the same: why? Where does the gap open as you add threads?

### Lab 7 ⭐ — The CUDA simulator (90 min)

```bash
cd ~/cpp-for-cuda/ch23/lab
g++ -std=c++20 -O2 -Wall -Wextra -pthread sim_demo.cpp -o sim_demo && ./sim_demo
```

Type in `cuda_sim.h` and `sim_demo.cpp`. Then:

1. Add a kernel `relu` (map) and a kernel `dot` (reduce) and check them.
2. Remove one `blk.sync()` from the block reduction. Does it still pass? Run it 20 times. What does that teach you about *testing* synchronization bugs?
3. Add a `__syncthreads()` inside `if (c.threadIdx.x < 16)` only, and watch the block **deadlock** (use `timeout 10`). This is what the CUDA documentation means by "undefined behavior".
4. Do Exercises 7 and 9.

### Lab 8 — Sanitize everything (20 min)

```bash
for f in map_reduce scan stencil_hist gather_scatter_compact thread_ids; do
  g++ -std=c++17 -g -O1 -fsanitize=address,undefined -pthread $f.cpp -o san_$f && ./san_$f > /dev/null && echo "$f asan/ubsan clean"
  g++ -std=c++17 -g -O1 -fsanitize=thread -pthread $f.cpp -o tsan_$f && ./tsan_$f > /dev/null && echo "$f tsan clean"
done
cd lab && g++ -std=c++20 -g -O1 -fsanitize=thread -pthread sim_demo.cpp -o sd_t && ./sd_t | tail -1
```

(Run TSan and ASan as separate builds; they cannot be combined.)

---

## 23.13 Common Pitfalls

| # | Pitfall | Fix |
|---|---|---|
| 1 | Missing the `if (i < n)` guard | the last block is partly empty; always guard |
| 2 | `blocks = n / blockDim` | round **up**: `(n + blockDim - 1) / blockDim` |
| 3 | `unsigned` arithmetic that can go below zero (`i - 1` at `i == 0`) | cast to a signed type **before** subtracting (the bug I hit in the lab) |
| 4 | Stencil computed **in place** | read one array, write another (double buffering) |
| 5 | Halo/boundary cells forgotten or off by one | test sizes that are not multiples of the tile; compare with a serial reference |
| 6 | Scatter with repeated indices | make indices unique, or use atomics (scatter-add) |
| 7 | Histogram bin index not clamped (`1.0f * bins`) | clamp to `bins - 1` |
| 8 | Hillis–Steele in place | needs two buffers (reads old, writes new within a step) |
| 9 | Blelloch on a non-power-of-two size | pad to a power of two |
| 10 | Atomic-counter compaction when order matters | use scan + scatter (stable) |
| 11 | Expecting a parallel float sum to match the serial one bit-for-bit | order changes rounding (Chapter 24); compare with a tolerance |
| 12 | Giving a CPU thread a cyclic assignment | on a CPU, use contiguous chunks; cyclic is for GPU warps |
| 13 | `__syncthreads()` (or `blk.sync()`) inside a branch that only some threads take | deadlock or undefined behavior; every thread of the block must reach it |
| 14 | Assuming blocks run in order, or that block 1 can wait for block 0 | blocks are independent; communicate through a new launch or atomics |
| 15 | Assuming `std::execution::par` is parallel | check for TBB; measure; count the threads that ran |
| 16 | Using the simulator for timing | it checks **correctness**, not speed |
| 17 | Testing only sizes like 1024 | test `n = 1`, `n = 0`, primes, and `block ± 1` |

---

## 23.14 Exercises

### Easy

1. With `n = 1000` and `blockDim = 256`, how many blocks do you need, and how many threads are idle in the last block?
2. Write the sequence of indices handled by thread 5 of 8 in a grid-stride loop over `n = 40`.
3. What is the exclusive scan of `{2, 2, 2, 2}`? The inclusive scan?
4. Why can map be parallelized with no synchronization at all, while reduce cannot?

### Medium

5. Write `parallel_max(const std::vector<int>&, int T)` with per-thread partial maxima, then check it against `std::max_element` on 10 million random ints.
6. Implement a **parallel `any_of`** with an early exit using a `std::atomic<bool>` flag that threads check periodically. Why can this be *faster than serial* even though no thread does less work per element?
7. In the simulator, write `launch_sync` kernels for **dot product** (map + block reduce + atomicAdd) and for a **block-level inclusive scan** of 64 elements (Hillis–Steele in shared memory, with a `blk.sync()` between the read and write of each step; you need two `sync()` calls per step; why?).
8. Write the **three-phase blocked scan** for floats instead of integers and compare with `std::inclusive_scan`. How large is the maximum difference on 10 million random floats in `[0, 1)`? (Chapter 24 explains the size.)

### Challenging

9. Add **3-D launch support** to your thinking, then write a simulator kernel for a 2-D **box blur** (3×3 average) with a `16 × 16` block and a shared tile with a 1-cell halo on all four sides. Verify against a serial blur on a 100×77 image.
10. Implement **stable stream compaction** inside the simulator with `launch_sync`: each block compacts its own chunk using a block-level scan (Exercise 7), writes its count, and a second `launch` pass places each block's output at the right offset. Compare with `std::copy_if`.
11. Implement a **radix sort** (one bit per pass) from the patterns: per pass, map to flags (bit = 0), scan to get positions of zeros, compute positions of ones from the total, scatter. Sort 1 million random 16-bit integers and verify against `std::sort`. (This is how GPU sorts work.)

---

## 23.15 Quiz

1. How many blocks of 128 threads are needed for `n = 1000`? Write the formula.
2. Why does every kernel start with `if (i < n)`?
3. Why is the stencil "writes to a different array" rule needed?
4. Why does a tree reduction take `log2(n)` steps, and does it do fewer additions than a serial sum?
5. Why can summing floats in different orders give different answers?
6. Inclusive vs exclusive scan: which is `{3, 4, 11, 11, 15, 16, 22, 25}` for the input `{3, 1, 7, 0, 4, 1, 6, 3}`?
7. Why does Hillis–Steele need two buffers?
8. What is the work (number of additions) of Hillis–Steele vs Blelloch, and when would you still choose Hillis–Steele?
9. How does scan solve stream compaction?
10. Why is scatter dangerous, and how do you make it safe when targets repeat?
11. What is a grid-stride loop, and what does it buy you?
12. Why is cyclic assignment good for a GPU warp but worse for a CPU thread?
13. On this machine, how many threads did `std::execution::par` use, and why?
14. Which launch function in the simulator can express `__syncthreads()`, and why do the others not?

<details><summary><b>Answers</b></summary>

1. `ceil(1000 / 128) = (1000 + 127) / 128 = 8` blocks (1024 threads, 24 idle).
2. The grid is rounded up to whole blocks, so the last block has threads whose index is past the end; they must not read or write out of bounds.
3. A thread computing `out[i]` needs the **old** values of its neighbours. If neighbours were already overwritten (in place), results depend on order; with several threads they also depend on timing, which is a data race.
4. Within each step all additions are independent, and each step halves the number of active values, so `n` values need `log2(n)` steps. The number of additions is still `n - 1`, the same as serially; the gain is in how many can happen at once.
5. Floating-point addition rounds after each operation and is not associative, so `(a + b) + c` may differ from `a + (b + c)`. A different order means different intermediate roundings.
6. The **inclusive** scan (each output includes its own input; the exclusive one starts with 0).
7. In one step every element reads a value another element is updating. With one buffer some elements would read already-updated values. Reading the old buffer and writing the new one makes each step see a consistent snapshot.
8. Hillis–Steele does about `n log n` additions, Blelloch about `2n`. Hillis–Steele still wins when `n` is small (e.g. one warp or block) because it needs fewer steps, extra work is cheap there, and the code is simpler.
9. Map the predicate to 0/1 flags; the **exclusive scan** of the flags gives each kept element its output position; then scatter each kept element to that position. The result keeps the original order.
10. Two threads can write the same output slot, so one result is lost or the outcome is nondeterministic (a data race). Make the indices unique, or combine colliding values with an atomic operation (scatter-add).
11. A loop `for (i = tid; i < n; i += totalThreads)`. It makes the kernel correct for any `n` and any grid size, gives coalesced access (adjacent threads handle adjacent elements in each iteration), and lets a thread keep partial results in registers.
12. In a warp, adjacent lanes touching adjacent addresses means the hardware serves the warp from a couple of cache lines. On a CPU each thread is its own stream: blocked chunks give each thread sequential access and its own cache lines, while cyclic assignment makes threads write alternating elements of the same lines (false sharing).
13. One thread. The libstdc++ parallel algorithms need Intel TBB; without it the program builds and runs but falls back to a serial backend.
14. `launch_sync`, because it makes each CUDA thread of a block a real thread and joins them with a barrier. `launch` and `launch_par` run the threads of a block one after another on a single host thread, so there is nobody to wait for; a barrier there would deadlock.

</details>

---

## 23.16 Cheat Sheet

```
THREAD ID      i = blockIdx.x * blockDim.x + threadIdx.x;   if (i < n) ...        blocks = (n + B - 1) / B
               2-D: col = x (fastest), row = y;   offset = row * cols + col        index maths that may go < 0: use SIGNED
GRID-STRIDE    for (i = gid; i < n; i += gridDim.x * blockDim.x)     any n, any grid, coalesced
               CPU threads: contiguous chunks.   GPU warps: neighbouring lanes, neighbouring addresses.

MAP            out[i] = f(in[i])                       no sync                   std::transform
REDUCE         private partials -> tree (log2 n steps) -> combine                std::reduce      (order changes float results)
SCAN           inclusive/exclusive prefix sum          Hillis-Steele n log n | Blelloch 2n | 3-phase blocked     std::inclusive_scan
HISTOGRAM      private bins per thread/block, merge at the end; clamp the bin index
STENCIL        read array A, write array B (double buffer); tile + halo in shared memory; test the boundaries
GATHER         out[i] = in[idx[i]]                     always safe, uncoalesced reads
SCATTER        out[idx[i]] = in[i]                     safe only if idx unique; else atomic scatter-add
COMPACTION     flags = map(pred); pos = exclusive_scan(flags); if (flag) out[pos[i]] = in[i]      std::copy_if

SIMULATOR      launch(grid, block, k) | launch_par(grid, block, k, T) | launch_sync(grid, block, shmem, k)  (-std=c++20)
               CUDA port:  lambda -> __global__;  blk.shared<T>() -> __shared__;  blk.sync() -> __syncthreads();  k<<<g,b>>>(args)

STD PARALLEL   std::execution::par needs TBB with libstdc++ (here: SERIAL fallback).  Measure; count threads.
```

### Host → CUDA mapping

| CPU (this chapter) | CUDA |
|---|---|
| worker index `t` | `threadIdx`, `blockIdx` |
| `parallel_chunks` | `<<<grid, block>>>` launch |
| per-thread partial, then combine | register partial, `__shared__` tree, one `atomicAdd` per block |
| tree reduction steps | `for (stride...) { ...; __syncthreads(); }` |
| three-phase scan | block scans + scan of block totals + add offsets (Thrust/CUB) |
| tile + halo array | `__shared__` tile + halo, `__syncthreads()` |
| double buffering | ping-pong device arrays |
| scatter-add with atomic | `atomicAdd` on the target |
| compaction by scan | `thrust::copy_if` |
| `std::transform`, `reduce`, `inclusive_scan` | `thrust::transform`, `reduce`, `inclusive_scan` |
| blocked assignment (CPU) vs cyclic (GPU) | grid-stride loop for coalescing |

**Next:** Chapter 24 — Floating-Point Numerics for Parallel Code
