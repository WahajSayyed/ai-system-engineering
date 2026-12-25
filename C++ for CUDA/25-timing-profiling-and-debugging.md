# Chapter 25 — Timing, Profiling and Debugging

> **Part 3 — Parallel Thinking and Performance on the CPU** · Prerequisites: Chapters 1–24 · Estimated time: 7–8 hours

Chapter 21 told you *why* code is fast or slow (caches), Chapters 22–23 showed you *how* to run it in parallel, and Chapter 24 told you how much to trust the numbers it produces. This chapter closes Part 3 with the three habits that make all of that practical: **measure correctly, find out where the time actually goes, and find bugs with tools instead of guesses.** Every CUDA performance or correctness session is built from exactly these three activities, with different tool names.

---

## Learning Objectives

After this chapter you can:

- Choose the right clock (`steady_clock`) and explain why `system_clock` and `high_resolution_clock` are risky for measuring durations.
- Avoid the three classic timing mistakes: **timing a single cold run**, **timing work the compiler deleted**, and **timing an asynchronous launch instead of the work**.
- Build a **reusable benchmark harness** with warm-up, repetitions, **median**, spread, and a noise warning.
- Convert times into **effective bandwidth (GB/s)** and **GFLOP/s**, and say whether a kernel is memory-bound or compute-bound.
- **Profile** a program with a scoped timer, `gprof` and `callgrind`, and explain why instruction counts and wall-clock time can disagree.
- Debug with **`gdb`**: backtrace, threads, frames, printing, conditional breakpoints, **watchpoints**, and a batch script you can rerun.
- Use **ASan, UBSan, TSan and Valgrind** as part of your daily workflow, and know what each one can and cannot catch.
- Write a `CHECK` macro in the style of `CUDA_CHECK`.

All programs were built with `g++ 13.3` (`-std=c++17`) on the same 2-vCPU Intel Xeon VM used in the earlier chapters; `gdb`, `valgrind` (with `callgrind`) and `gprof` are installed there. **`perf` is not installed on this machine, so the `perf` commands in Section 25.6 are untested reference.** The VM is shared and **noisy**: timings change from run to run (by 30% or more for some of the bandwidth numbers below), so read ratios and orders of magnitude, not the third digit. Where I say a result is *probably* explained by something, I could not measure the cause with the tools available, and I say so.

---

## 25.1 Why this matters for CUDA

You will spend a large part of your CUDA life doing four things:

1. **"How long did the kernel take?"** Measured with `cudaEvent`s, and wrong in all the ways Section 25.3 describes if you are careless: the first launch is slow, launches are asynchronous, and the compiler (or driver) may remove work whose result is unused.
2. **"Is this fast?"** Answered by *effective bandwidth* and *GFLOP/s* compared with the hardware limit, not by "it feels fast." Most first kernels are memory-bound.
3. **"Where is the time going?"** Answered by Nsight Systems (the timeline: copies, launches, gaps) and Nsight Compute (inside one kernel) — the GPU relatives of `gprof`/`perf`.
4. **"Why does it crash / give the wrong answer?"** Answered by `cuda-gdb`, `compute-sanitizer`, and a `CUDA_CHECK` macro around every call — the GPU relatives of `gdb`, ASan/TSan and Chapter 20's error handling.

Learn the habits on the CPU, where every tool is installed and the feedback is fast.

---

## 25.2 Measuring time with `std::chrono`

```cpp
// timing_basics.cpp - clocks, resolution, and the first-run / dead-code pitfalls
// Build: g++ -std=c++17 -O2 -Wall -Wextra timing_basics.cpp -o timing_basics
#include <chrono>
#include <cstdio>
#include <numeric>
#include <memory>
#include <vector>
#include <algorithm>

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Tell the compiler "this value is used / memory may have changed" without generating code.
template <class T> inline void do_not_optimize(T const& v) { asm volatile("" : : "r,m"(v) : "memory"); }
inline void clobber_memory() { asm volatile("" : : : "memory"); }

int main() {
    std::puts("clock properties:");
    std::printf("  steady_clock          is_steady=%d  period=%lld ns\n", (int)Clock::is_steady,
                (long long)(1'000'000'000LL * Clock::period::num / Clock::period::den));
    std::printf("  system_clock          is_steady=%d  (can jump when the OS adjusts the time)\n",
                (int)std::chrono::system_clock::is_steady);
    std::printf("  high_resolution_clock is_steady=%d  (usually an alias for one of the above)\n",
                (int)std::chrono::high_resolution_clock::is_steady);

    // Smallest measurable difference: call now() back to back.
    std::vector<long long> d;
    for (int i = 0; i < 1000; ++i) {
        auto a = Clock::now(), b = Clock::now();
        d.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
    }
    std::sort(d.begin(), d.end());
    std::printf("\ncost of one now() call (median of 1000 back-to-back pairs): %lld ns\n", d[d.size() / 2]);

    // ---- Pitfall 1: the first run is slower (page faults, cold caches) ----
    const size_t n = 1u << 24;                       // 16M floats = 64 MiB
    std::vector<float> a(n, 1.0f), b(n, 2.0f);       // initialised: their pages are already mapped
    std::unique_ptr<float[]> cbuf(new float[n]);     // NOT initialised: pages are mapped on first write
    float* c = cbuf.get();
    std::puts("\npitfall 1: one measurement is not a measurement (c[i] = a[i] + b[i], 16M floats)");
    for (int run = 0; run < 6; ++run) {
        auto t0 = Clock::now();
        for (size_t i = 0; i < n; ++i) c[i] = a[i] + b[i];
        double ms = ms_since(t0);
        do_not_optimize(c);
        std::printf("  run %d: %7.2f ms%s\n", run, ms, run == 0 ? "   <- first run" : "");
    }

    // ---- Pitfall 2: the compiler deletes work whose result is unused ----
    std::puts("\npitfall 2: the compiler deletes work you never use");
    {
        auto t0 = Clock::now();
        float s = 0;
        for (size_t i = 0; i < n; ++i) s += a[i] * 2.0f;    // s is never used afterwards
        std::printf("  result unused : %8.3f ms   (the loop was removed)\n", ms_since(t0));
        (void)s;
    }
    {
        auto t0 = Clock::now();
        float s = 0;
        for (size_t i = 0; i < n; ++i) s += a[i] * 2.0f;
        do_not_optimize(s);
        std::printf("  result 'used' : %8.3f ms   (do_not_optimize keeps it alive)\n", ms_since(t0));
    }

    // ---- Pitfall 3: timing the launch, not the work ----
    std::puts("\n(pitfall 3, asynchronous launches, is in async_timing.cpp)");
    return 0;
}
```

Build and run:

```bash
g++ -std=c++17 -O2 -Wall -Wextra timing_basics.cpp -o timing_basics && ./timing_basics
```

```
clock properties:
  steady_clock          is_steady=1  period=1 ns
  system_clock          is_steady=0  (can jump when the OS adjusts the time)
  high_resolution_clock is_steady=0  (usually an alias for one of the above)

cost of one now() call (median of 1000 back-to-back pairs): 22 ns

pitfall 1: one measurement is not a measurement (c[i] = a[i] + b[i], 16M floats)
  run 0:   32.36 ms   <- first run
  run 1:   10.34 ms
  run 2:   10.51 ms
  run 3:   10.19 ms
  run 4:   10.26 ms
  run 5:   10.48 ms

pitfall 2: the compiler deletes work you never use
  result unused :    0.000 ms   (the loop was removed)
  result 'used' :   23.487 ms   (do_not_optimize keeps it alive)

(pitfall 3, asynchronous launches, is in async_timing.cpp)
```

### Which clock

| Clock | Property | Use it for |
|---|---|---|
| `std::chrono::steady_clock` | **monotonic**: never goes backwards, unaffected by the wall clock | **measuring durations. Always.** |
| `std::chrono::system_clock` | the wall clock; can jump when NTP or a user changes the time | timestamps for humans |
| `std::chrono::high_resolution_clock` | whatever the library calls "finest"; here `is_steady = 0`, i.e. **an alias for `system_clock`** in this libstdc++ | avoid; use `steady_clock` |

A duration measured with a clock that can jump can come out **negative**. `steady_clock` has nanosecond *granularity* here, but a single `now()` call costs about **22 ns**, so a measurement of a few hundred nanoseconds is mostly clock overhead. If one call of what you measure takes microseconds, time **many calls in a loop** and divide (the harness below has an `inner` option for that).

The pattern:

```cpp
using Clock = std::chrono::steady_clock;
auto t0 = Clock::now();
work();
double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();   // double ms, no integer truncation
```

`duration_cast<milliseconds>` truncates to an integer; converting to `duration<double, std::milli>` keeps the fraction.

### Pitfall 1 — the first run is not representative

Run 0 took **32 ms**; runs 1–5 took about **10 ms**, a factor of three. The destination array `c` was allocated with `new float[n]` (not initialised), so on the first run every 4 KiB page of it is mapped by the operating system *as it is first written* (**page faults**). Caches, branch predictors and CPU frequency also warm up. The cure is a **warm-up phase** whose time you throw away, followed by several measured repetitions.

> 🎯 **CUDA alert.** The first CUDA call in a process creates the context (often tens to hundreds of milliseconds), the first `cudaMalloc` is slow, and the first launch of a kernel may include module loading or JIT compilation. Timing "one launch" measures *that*, not your kernel. **Always do at least one untimed warm-up launch** before you time anything.

### Pitfall 2 — the compiler deletes work you never use

The first loop computes `s` and never reads it. At `-O2` the compiler is allowed to (and does) remove the entire loop: **0.000 ms**. The second loop's result is passed to `do_not_optimize`, and it takes 23 ms. The helper is two lines of inline assembly that produce **no instructions** but tell the compiler "this value is used, and memory may have changed":

```cpp
template <class T> inline void do_not_optimize(T const& v) { asm volatile("" : : "r,m"(v) : "memory"); }
inline void clobber_memory() { asm volatile("" : : : "memory"); }
```

(GCC/Clang syntax; Google Benchmark's `DoNotOptimize` is the same idea.) A benchmark that reports an absurdly fast time, such as a billion elements in a microsecond, is almost always a loop that was removed. **Sanity-check every number against the hardware limit** (Section 25.5).

> 🎯 **CUDA alert.** The same thing happens on the GPU: if a kernel's output is never read (or is provably unused), `nvcc`'s optimizer can remove the stores and most of the kernel. A "kernel that takes 2 µs" for a million elements is suspicious. Always write the result to global memory that the host copies back (and checks, Chapter 24).

---

## 25.3 Pitfall 3 — asynchronous work: launch time is not work time

On a GPU, `kernel<<<...>>>(...)` returns **immediately**; the host and device run concurrently. We can reproduce this on the CPU with a miniature **stream**: one worker thread that executes queued tasks in order. `launch()` only enqueues; `synchronize()` waits; `record_event()` places a timestamp *into the queue* that the worker takes when it reaches it, exactly like `cudaEventRecord`.

```cpp
// async_timing.cpp - timing asynchronous work: launch time vs completion time
// A miniature "stream": a worker thread executes queued tasks in order, like a CUDA stream.
// Build: g++ -std=c++17 -O2 -Wall -Wextra -pthread async_timing.cpp -o async_timing
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
static double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

class Stream {                                           // in-order task queue + one worker thread
public:
    Stream() : worker_([this] { run(); }) {}
    ~Stream() { { std::lock_guard<std::mutex> g(m_); done_ = true; } cv_.notify_one(); worker_.join(); }
    void launch(std::function<void()> f) {               // returns immediately: asynchronous
        { std::lock_guard<std::mutex> g(m_); q_.push(std::move(f)); }
        cv_.notify_one();
    }
    // "Event": a timestamp taken by the worker when it reaches this point in the queue.
    std::shared_future<Clock::time_point> record_event() {
        auto p = std::make_shared<std::promise<Clock::time_point>>();
        auto fut = p->get_future().share();
        launch([p] { p->set_value(Clock::now()); });
        return fut;
    }
    void synchronize() {                                 // blocks until everything queued so far is done
        std::promise<void> p; auto fut = p.get_future();
        launch([&p] { p.set_value(); });
        fut.wait();
    }
private:
    void run() {
        for (;;) {
            std::function<void()> f;
            {
                std::unique_lock<std::mutex> g(m_);
                cv_.wait(g, [this] { return done_ || !q_.empty(); });
                if (q_.empty()) return;                  // done_ is set and nothing is left to run
                f = std::move(q_.front());
                q_.pop();
            }
            f();
        }
    }
    std::mutex m_; std::condition_variable cv_; std::queue<std::function<void()>> q_; bool done_ = false;
    std::thread worker_;                                 // declared last: starts after the other members exist
};

static void busy_work() {                                // ~50 ms of arithmetic
    volatile double x = 1.0;
    auto end = Clock::now() + std::chrono::milliseconds(50);
    while (Clock::now() < end) x = x * 1.0000001 + 1e-9;
}

int main() {
    Stream s;

    std::puts("WRONG: time around the launch only");
    auto t0 = Clock::now();
    s.launch(busy_work);
    auto t1 = Clock::now();
    std::printf("  launch returned after %8.3f ms   <- measures the enqueue, not the work\n", ms_between(t0, t1));
    s.synchronize();                                     // (let it finish before the next experiment)

    std::puts("\nRIGHT (1): synchronize before reading the clock");
    t0 = Clock::now();
    s.launch(busy_work);
    s.synchronize();
    t1 = Clock::now();
    std::printf("  launch + synchronize  %8.3f ms   <- includes the work (and a little sync overhead)\n", ms_between(t0, t1));

    std::puts("\nRIGHT (2): events recorded inside the stream (like cudaEventRecord)");
    auto t_before = Clock::now();
    auto e0 = s.record_event();
    s.launch(busy_work);
    auto e1 = s.record_event();
    auto host_after_launch = Clock::now();               // the host is free to do other work here
    e1.wait();                                           // like cudaEventSynchronize(stop)
    std::printf("  host was free after   %8.3f ms (it did not wait)\n", ms_between(t_before, host_after_launch));
    std::printf("  event-to-event time   %8.3f ms   <- measured by the worker, excludes host-side launch cost\n",
                ms_between(e0.get(), e1.get()));

    std::puts("\nthree tasks of ~50 ms: time to enqueue all vs time to finish all");
    t0 = Clock::now();
    for (int i = 0; i < 3; ++i) s.launch(busy_work);
    t1 = Clock::now();
    s.synchronize();
    auto t2 = Clock::now();
    std::printf("  enqueue all three     %8.3f ms\n  finish all three      %8.3f ms\n",
                ms_between(t0, t1), ms_between(t0, t2));
    return 0;
}
```

```bash
g++ -std=c++17 -O2 -Wall -Wextra -pthread async_timing.cpp -o async_timing && ./async_timing
```

```
WRONG: time around the launch only
  launch returned after    0.002 ms   <- measures the enqueue, not the work

RIGHT (1): synchronize before reading the clock
  launch + synchronize    50.094 ms   <- includes the work (and a little sync overhead)

RIGHT (2): events recorded inside the stream (like cudaEventRecord)
  host was free after      0.016 ms (it did not wait)
  event-to-event time     50.072 ms   <- measured by the worker, excludes host-side launch cost

three tasks of ~50 ms: time to enqueue all vs time to finish all
  enqueue all three        0.012 ms
  finish all three       150.087 ms
```

The task does about 50 ms of work. Timing around `launch()` reports **0.002 ms**, which is the cost of putting a function on a queue. There are two correct ways:

1. **Synchronize, then read the clock** (`launch` + `synchronize`): simple, but the host blocks and the measurement includes the synchronization overhead.
2. **Timestamp inside the stream** (events): the worker records time when it *reaches* each event, so the difference is the device-side time between two points in the stream, and the host stays free to do other work until it needs the answer (`e1.wait()`).

The last block shows why this matters in real programs: **enqueuing three 50 ms tasks takes 0.012 ms, finishing them takes 150 ms.** (The program was also run under ThreadSanitizer and AddressSanitizer with no reports.)

> 🎯 **CUDA alert.** This is the CUDA event-timing idiom, line for line:
>
> ```cpp
> // untested reference (no nvcc here)
> cudaEvent_t start, stop;
> CUDA_CHECK(cudaEventCreate(&start));  CUDA_CHECK(cudaEventCreate(&stop));
> my_kernel<<<blocks, threads>>>(d_in, d_out, n);            // warm-up, not timed
> CUDA_CHECK(cudaDeviceSynchronize());
>
> CUDA_CHECK(cudaEventRecord(start));                         // timestamp taken by the GPU, in stream order
> my_kernel<<<blocks, threads>>>(d_in, d_out, n);
> CUDA_CHECK(cudaEventRecord(stop));
> CUDA_CHECK(cudaEventSynchronize(stop));                     // wait until `stop` has been reached
> float ms = 0;  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
> ```
>
> Timing with `std::chrono` around the launch gives you the enqueue time (microseconds). Timing with `std::chrono` plus `cudaDeviceSynchronize()` works but includes launch and sync overhead; events measure the device-side interval.

---

## 25.4 Warm-up, repetitions, and which statistic

One measurement is noise. Many measurements are a **distribution** (the shared VM makes that very visible). Rules:

- **Warm up** (a few unmeasured runs).
- **Repeat** until you have *both* a minimum number of repetitions *and* a minimum total time (so fast kernels get many samples, slow ones don't take forever).
- **Report the median**, plus the minimum and the spread. The **median** is robust against the occasional slow outlier (a context switch, another tenant on the VM). The **minimum** is the "best case, least disturbed" time and is what many micro-benchmarks quote. The **mean** is dragged up by outliers; use it only together with the standard deviation.
- Report the **coefficient of variation** (stddev / mean). If it is above a few percent, say so: the number is soft.
- **Change one thing at a time**, and run A and B in the same process, alternating if you can, so both see the same machine state.

---

## 25.5 Throughput: GB/s and GFLOP/s

A time alone says little. **Throughput** compares what you did with what the hardware can do:

```
effective bandwidth (GB/s) =  bytes read + bytes written  /  time          (1 GB = 10^9 bytes)
GFLOP/s                    =  floating-point operations   /  time / 10^9
```

You count bytes and flops **by hand**, from the algorithm:

| Kernel | Bytes per element | FLOPs per element | FLOPs per byte |
|---|---|---|---|
| `c = a + b` | 12 (read a, read b, write c) | 1 | 0.083 |
| `y = alpha*x + y` (saxpy) | 12 (read x, read y, write y) | 2 | 0.17 |
| dot product `Σ a*b` | 8 (read a, read b) | 2 | 0.25 |
| matrix multiply `n×n` | (data fits in cache, reused) | `2n³` in total | high, grows with `n` |

The ratio flops/byte (**arithmetic intensity**) decides the regime: a kernel that does a few flops per byte moved can never run faster than *memory bandwidth × intensity*, no matter how many cores you add. That is **memory-bound**; most element-wise and reduction kernels are. A kernel with a high intensity (matrix multiply with good reuse) is limited by arithmetic: **compute-bound**.

### Lab part 1 ⭐ — a reusable benchmark harness

```cpp
// bench.h - a small reusable benchmark harness (header only, C++17)
//   * warm-up runs that are not measured
//   * repeats until BOTH a minimum number of repetitions and a minimum total time are reached
//   * reports min / median / mean / stddev, flags noisy results
//   * converts the median time to effective bandwidth (GB/s) and GFLOP/s
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace bench {

using Clock = std::chrono::steady_clock;

// Keep a value (or the memory behind a pointer) alive so the compiler cannot delete the work.
template <class T> inline void do_not_optimize(T const& v) { asm volatile("" : : "r,m"(v) : "memory"); }
inline void clobber_memory() { asm volatile("" : : : "memory"); }

struct Options {
    int    warmup       = 3;      // unmeasured runs
    int    min_reps     = 10;     // at least this many measured runs
    int    max_reps     = 1000;   // never more than this
    double min_total_ms = 200.0;  // keep repeating until this much time has been measured
    int    inner        = 1;      // calls of f() per timed sample (use > 1 when one call takes microseconds)
};

struct Result {
    std::string name;
    int    reps = 0;
    double min_ms = 0, median_ms = 0, mean_ms = 0, stddev_ms = 0, max_ms = 0;
    double bytes = 0, flops = 0;                     // per call; 0 = not reported
    double cv() const { return mean_ms > 0 ? stddev_ms / mean_ms : 0; }          // coefficient of variation
    double gbps()   const { return bytes > 0 ? bytes / (median_ms * 1e-3) / 1e9 : 0; }
    double gflops() const { return flops > 0 ? flops / (median_ms * 1e-3) / 1e9 : 0; }
};

// Run f() repeatedly and return statistics. bytes_per_call / flops_per_call are the amount of memory
// traffic and floating-point work ONE call performs (you count them; the harness cannot).
template <class F>
Result run(std::string name, F&& f, double bytes_per_call = 0, double flops_per_call = 0, Options o = {}) {
    for (int i = 0; i < o.warmup; ++i) { f(); clobber_memory(); }
    if (o.inner < 1) o.inner = 1;

    std::vector<double> ms;
    double total = 0;
    while ((int)ms.size() < o.min_reps || (total < o.min_total_ms && (int)ms.size() < o.max_reps)) {
        auto t0 = Clock::now();
        for (int k = 0; k < o.inner; ++k) { f(); clobber_memory(); }
        auto t1 = Clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() / o.inner);   // time per call
        total += ms.back() * o.inner;
    }

    Result r;
    r.name = std::move(name);
    r.reps = (int)ms.size();
    r.bytes = bytes_per_call;
    r.flops = flops_per_call;
    std::sort(ms.begin(), ms.end());
    r.min_ms = ms.front();
    r.max_ms = ms.back();
    r.median_ms = (ms.size() % 2) ? ms[ms.size() / 2] : 0.5 * (ms[ms.size() / 2 - 1] + ms[ms.size() / 2]);
    double sum = 0;
    for (double v : ms) sum += v;
    r.mean_ms = sum / ms.size();
    double var = 0;
    for (double v : ms) var += (v - r.mean_ms) * (v - r.mean_ms);
    r.stddev_ms = ms.size() > 1 ? std::sqrt(var / (ms.size() - 1)) : 0;
    return r;
}

inline void print_header() {
    std::printf("%-30s %5s %10s %10s %10s %8s %9s %9s\n",
                "benchmark", "reps", "min ms", "median ms", "stddev ms", "cv %", "GB/s", "GFLOP/s");
}

inline void print(const Result& r) {
    char gb[32] = "-", gf[32] = "-";
    if (r.bytes > 0) std::snprintf(gb, sizeof gb, "%9.2f", r.gbps());
    if (r.flops > 0) std::snprintf(gf, sizeof gf, "%9.2f", r.gflops());
    std::printf("%-30s %5d %10.4f %10.4f %10.4f %8.2f %9s %9s%s\n", r.name.c_str(), r.reps, r.min_ms, r.median_ms,
                r.stddev_ms, 100.0 * r.cv(), gb, gf, r.cv() > 0.05 ? "  <- noisy (cv > 5%)" : "");
}

}  // namespace bench
```

It implements everything in Section 25.4: warm-up, repeat-until-both-limits, **median / min / mean / stddev**, a noise flag, an `inner` loop count for very fast functions, and GB/s and GFLOP/s from the median. Using it:

```cpp
// bench_demo.cpp - use bench.h on memory-bound and compute-bound kernels
// Build: g++ -std=c++17 -O3 -march=native -Wall -Wextra bench_demo.cpp -o bench_demo
#include "bench.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

static void fill(std::vector<float>& v, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(0.f, 1.f);
    for (auto& x : v) x = d(g);
}

static void vec_add(const float* a, const float* b, float* c, size_t n) {
    for (size_t i = 0; i < n; ++i) c[i] = a[i] + b[i];
}
static void saxpy(float alpha, const float* x, float* y, size_t n) {
    for (size_t i = 0; i < n; ++i) y[i] = alpha * x[i] + y[i];
}
static float dot1(const float* a, const float* b, size_t n) {            // one accumulator: a serial chain of adds
    float s = 0;
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
static float dot8(const float* a, const float* b, size_t n) {            // eight independent accumulators
    float s[8] = {};
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        for (int k = 0; k < 8; ++k) s[k] += a[i + k] * b[i + k];
    float t = 0;
    for (int k = 0; k < 8; ++k) t += s[k];
    for (; i < n; ++i) t += a[i] * b[i];
    return t;
}
static void matmul_naive(const float* A, const float* B, float* C, int n) {   // C = A*B, i-j-k order
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            float s = 0;
            for (int k = 0; k < n; ++k) s += A[i * n + k] * B[k * n + j];
            C[i * n + j] = s;
        }
}
static void matmul_ikj(const float* A, const float* B, float* C, int n) {     // i-k-j order: contiguous inner loop
    std::memset(C, 0, sizeof(float) * n * n);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            float a = A[i * n + k];
            for (int j = 0; j < n; ++j) C[i * n + j] += a * B[k * n + j];
        }
}

int main() {
    const size_t n = 1u << 25;                       // 32M floats = 128 MiB per array (far beyond any cache)
    std::vector<float> a(n), b(n), c(n);
    fill(a, 1); fill(b, 2);

    std::puts("=== memory-bound kernels, n = 32M floats (128 MiB per array) ===");
    bench::print_header();
    // bytes moved per call: count every array read plus every array written (ignores write-allocate traffic)
    bench::print(bench::run("memcpy (reference)", [&] { std::memcpy(c.data(), a.data(), n * 4); bench::do_not_optimize(c.data()); },
                            2.0 * n * 4, 0));
    bench::print(bench::run("vec_add  c=a+b", [&] { vec_add(a.data(), b.data(), c.data(), n); bench::do_not_optimize(c.data()); },
                            3.0 * n * 4, 1.0 * n));
    bench::print(bench::run("saxpy    y=alpha*x+y", [&] { saxpy(1.0001f, a.data(), b.data(), n); bench::do_not_optimize(b.data()); },
                            3.0 * n * 4, 2.0 * n));
    float sink = 0;
    bench::print(bench::run("dot, 1 accumulator", [&] { sink += dot1(a.data(), b.data(), n); bench::do_not_optimize(sink); },
                            2.0 * n * 4, 2.0 * n));
    bench::print(bench::run("dot, 8 accumulators", [&] { sink += dot8(a.data(), b.data(), n); bench::do_not_optimize(sink); },
                            2.0 * n * 4, 2.0 * n));

    std::puts("\n=== effective bandwidth of vec_add vs working-set size (watch it fall as data leaves the caches) ===");
    bench::print_header();
    for (size_t m : {size_t(1) << 12, size_t(1) << 15, size_t(1) << 18, size_t(1) << 21, size_t(1) << 25}) {
        char label[48];
        std::snprintf(label, sizeof label, "vec_add n=2^%d (%zu KiB x3)", (int)std::lround(std::log2((double)m)), m * 4 / 1024);
        bench::Options o; o.min_total_ms = 150;
        o.inner = (int)std::max<size_t>(1, (size_t(1) << 22) / m);   // aim for >= ~4M elements of work per sample
        bench::print(bench::run(label, [&] { vec_add(a.data(), b.data(), c.data(), m); bench::do_not_optimize(c.data()); },
                                3.0 * m * 4, 1.0 * m, o));
    }

    std::puts("\n=== compute-bound: matrix multiply 512 x 512 ===");
    const int N = 512;
    std::vector<float> A((size_t)N * N), B((size_t)N * N), C((size_t)N * N);
    fill(A, 3); fill(B, 4);
    const double flops = 2.0 * N * N * N;
    bench::print_header();
    bench::Options mo; mo.warmup = 1; mo.min_reps = 5; mo.min_total_ms = 300;
    bench::print(bench::run("matmul i-j-k (strided B)", [&] { matmul_naive(A.data(), B.data(), C.data(), N); bench::do_not_optimize(C.data()); }, 0, flops, mo));
    bench::print(bench::run("matmul i-k-j (contiguous)", [&] { matmul_ikj(A.data(), B.data(), C.data(), N); bench::do_not_optimize(C.data()); }, 0, flops, mo));
    return 0;
}
```

```bash
g++ -std=c++17 -O3 -march=native -Wall -Wextra bench_demo.cpp -o bench_demo && ./bench_demo
```

```
=== memory-bound kernels, n = 32M floats (128 MiB per array) ===
benchmark                       reps     min ms  median ms  stddev ms     cv %      GB/s   GFLOP/s
memcpy (reference)                10    20.5531    21.7635     0.5786     2.66     12.33         -
vec_add  c=a+b                    10    29.5180    30.7215     0.7148     2.33     13.11      1.09
saxpy    y=alpha*x+y              11    18.4429    18.9632     0.4477     2.35     21.23      3.54
dot, 1 accumulator                10    35.1594    37.0904     2.2551     5.96      7.24      1.81  <- noisy (cv > 5%)
dot, 8 accumulators               13    14.7685    16.2942     1.0746     6.59     16.47      4.12  <- noisy (cv > 5%)

=== effective bandwidth of vec_add vs working-set size (watch it fall as data leaves the caches) ===
benchmark                       reps     min ms  median ms  stddev ms     cv %      GB/s   GFLOP/s
vec_add n=2^12 (16 KiB x3)       396     0.0003     0.0003     0.0001    30.59    151.95     12.66  <- noisy (cv > 5%)
vec_add n=2^15 (128 KiB x3)      255     0.0041     0.0045     0.0005     9.88     87.67      7.31  <- noisy (cv > 5%)
vec_add n=2^18 (1024 KiB x3)      84     0.1059     0.1119     0.0029     2.56     28.11      2.34
vec_add n=2^21 (8192 KiB x3)      81     0.8814     0.9245     0.0296     3.18     27.22      2.27
vec_add n=2^25 (131072 KiB x3)    10    28.1818    29.7704     0.7726     2.61     13.53      1.13

=== compute-bound: matrix multiply 512 x 512 ===
benchmark                       reps     min ms  median ms  stddev ms     cv %      GB/s   GFLOP/s
matmul i-j-k (strided B)           5   127.5882   143.2883     8.2255     5.81         -      1.87  <- noisy (cv > 5%)
matmul i-k-j (contiguous)         27    10.6334    11.2686     0.7488     6.56         -     23.82  <- noisy (cv > 5%)
```

(Another run of the same binary gave `dot, 8 accumulators` 13.4 GB/s and `saxpy` 19.5 GB/s: **this machine's noise is about ±30%**, so rely on the ratios below, which were stable across runs.)

### What the numbers say

1. **Everything large is bound by memory, at roughly 10–20 GB/s on this VM.** `vec_add` does 1 flop per 12 bytes and reached about 1 GFLOP/s, far below what the cores can do. Adding arithmetic would be nearly free; reducing memory traffic is what helps. *This is the single most important performance fact for early CUDA kernels too.*
2. **"Effective bandwidth" counts only the useful bytes, so it can differ between kernels doing similar work.** `vec_add` (13 GB/s) looks slower than `saxpy` (21 GB/s) even though both move 12 bytes per element. The likely reason: the hardware also has to *read* the destination cache lines of `c` before it can overwrite them (write-allocate), which `vec_add` pays for and `saxpy` (writing to lines it just read) does not. So the real traffic of `vec_add` is closer to 16 bytes per element than 12. (I cannot read the hardware counters here, so this is an explanation, not a measurement.) The lesson: *effective* bandwidth is a lower bound on actual traffic, and it is the number to compare between **your** versions of a kernel.
3. **`memcpy` is a reference, not a ceiling.** Counting 2 arrays of traffic it reached 12 GB/s, which is *less* than saxpy's 21 GB/s (which counts 3). There is no machine-wide "peak" here that I can quote; the useful comparison is "how close is my kernel to the best simple kernel on this machine". On a GPU you compare with the **datasheet memory bandwidth** and with `cudaMemcpy` device-to-device.
4. **A serial dependency chain halves a memory-bound kernel.** `dot, 1 accumulator` reached 7 GB/s and eight accumulators reached 16 GB/s, **2.3 times faster**, for identical memory traffic. With one accumulator every add must wait for the previous one (Chapter 24: the compiler may not reassociate float adds without `-ffast-math`), so the loop is limited by add *latency*, not by memory. The 8-accumulator version is a manual reassociation, which is exactly why its result differs in the last bits (Chapter 24).
5. **Bandwidth depends on the working-set size.** The same `vec_add` runs at about **150 GB/s** when the three arrays total 48 KiB (they fit in the fastest cache, though that row is noisy and each call is only 0.3 µs), about **27 GB/s** at 3 MiB to 24 MiB (outer caches), and **13 GB/s** from main memory. A benchmark with a small array measures the cache; a benchmark with a huge one measures DRAM. **State the size** with every number. (GPUs have the same effect with L2 cache and with shared memory.)
6. **Compute-bound code improves with locality too.** The same matrix multiply, with the loops reordered so the inner loop is contiguous (`i-k-j`), ran at **23.8 GFLOP/s** versus **1.9 GFLOP/s**: **12.7 times faster** for the same `2n³` flops. That is Chapter 21's lesson, measured with a harness instead of asserted.
7. **The `cv` flag is doing its job.** On this shared VM several rows are flagged noisy. When a number is flagged, run longer (`min_total_ms`), run again at a quieter time, or compare the *minimum*. Do not publish a speed-up of 3% from a measurement with a 6% spread.

> 🎯 **CUDA alert.** Effective bandwidth is *the* metric for memory-bound kernels: `(bytes read + bytes written) / seconds`, compared with the GPU's peak. A well-written copy or vector-add kernel gets a large fraction of peak (the exact fraction depends on the GPU); a naive transpose or an uncoalesced access pattern may get a small fraction of it, and that gap is how you know there is something to fix. For matrix multiply you compare **GFLOP/s** with the GPU's peak flops. (I have no GPU here: treat all CUDA performance claims in this chapter as general guidance, not measurements.)

---

## 25.6 Profiling: finding where the time goes

Measuring tells you *how long*. Profiling tells you *where*. Start with the cheapest tool and escalate only when needed.

### Level 0 — a scoped timer

A small RAII object (Chapter 12) that prints the time of a scope. It costs nothing to write and answers the first question: *which stage is slow?*

```cpp
// profile_me.cpp - a small pipeline with one obvious hot spot, for gprof / callgrind
// Build (normal, optimised, with symbols):  g++ -std=c++17 -O2 -g profile_me.cpp -o profile_me
// Build for gprof:                          g++ -std=c++17 -O2 -g -pg profile_me.cpp -o profile_me_pg
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

// RAII section timer: prints how long a scope took (Chapter 12 idea, applied to timing)
struct ScopedTimer {
    const char* name;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    explicit ScopedTimer(const char* n) : name(n) {}
    ~ScopedTimer() {
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  [%-10s] %8.2f ms\n", name, ms);
    }
};

#define NOINLINE __attribute__((noinline))   // keep our four stages visible as separate functions

NOINLINE std::vector<float> generate(size_t n) {
    std::mt19937 g(42);
    std::uniform_real_distribution<float> d(0.f, 1.f);
    std::vector<float> v(n);
    for (auto& x : v) x = d(g);
    return v;
}

// Moving average over a window of 2*R+1 elements, recomputed from scratch for every output (O(n*R)).
NOINLINE std::vector<float> smooth(const std::vector<float>& in, int R) {
    std::vector<float> out(in.size());
    const long n = (long)in.size();
    for (long i = 0; i < n; ++i) {
        float s = 0;
        for (long k = -R; k <= R; ++k) {
            long j = i + k;
            if (j < 0) j = 0;
            if (j >= n) j = n - 1;
            s += in[j];
        }
        out[i] = s / (2 * R + 1);
    }
    return out;
}

NOINLINE float checksum(const std::vector<float>& v) {
    double s = 0;
    for (float x : v) s += std::sqrt((double)x);
    return (float)s;
}

NOINLINE std::vector<float> sorted_copy(std::vector<float> v) {      // by value: sorts a private copy
    std::sort(v.begin(), v.end());
    return v;
}

int main(int argc, char** argv) {
    size_t n = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : (1u << 20);
    std::printf("n = %zu\n", n);
    std::vector<float> data, sm, so;
    { ScopedTimer t("generate"); data = generate(n); }
    { ScopedTimer t("smooth");   sm = smooth(data, 16); }
    { ScopedTimer t("sort");     so = sorted_copy(data); }
    float c;
    { ScopedTimer t("checksum"); c = checksum(sm); }
    std::printf("checksum = %.3f, median = %.4f\n", c, so[n / 2]);
    return 0;
}
```

```bash
g++ -std=c++17 -O2 -g profile_me.cpp -o profile_me && ./profile_me 2000000
```

```
n = 2000000
  [generate  ]     7.23 ms
  [smooth    ]    49.12 ms
  [sort      ]   135.55 ms
  [checksum  ]     4.34 ms
checksum = 1412687.250, median = 0.5003
```

My guess before running was that the hand-written `smooth` loop (a window of 33 elements recomputed for every output) was the hot spot. **The sort takes almost three times as long.** Guessing is unreliable; measure.

### Level 1 — `gprof` (sampling plus call counts)

```bash
g++ -std=c++17 -O2 -g -pg profile_me.cpp -o profile_me_pg     # -pg: add profiling hooks
./profile_me_pg 2000000                                         # writes gmon.out
gprof -b -p ./profile_me_pg gmon.out | head
```

```
Flat profile:

Each sample counts as 0.01 seconds.
  %   cumulative   self              self     total           
 time   seconds   seconds    calls  ms/call  ms/call  name    
 61.11      0.11     0.11        2    55.00    55.00  frame_dummy
 22.22      0.15     0.04        1    40.00    40.00  smooth(std::vector<float> const&, int)
 11.11      0.17     0.02        4     5.00    32.50  sorted_copy(std::vector<float>)
  5.56      0.18     0.01        1    10.00    10.00  checksum(std::vector<float> const&)
```

(Names shortened.) Useful, but notice the problems, which are typical of `gprof`:

- **`frame_dummy` at 61% is not a real function.** It is where samples landed that `gprof` could not attribute: here, the inlined `std::sort` internals. Treat unexplained entries as "the library or inlined template code".
- The sampling interval is **10 ms**, so a run of 0.2 s gives about 18 samples: the percentages are coarse.
- `-pg` slows the program and changes its inlining.

### Level 2 — `callgrind` (exact instruction counts, with line numbers)

`valgrind --tool=callgrind` runs the program on a simulated CPU and counts every instruction, attributing it to a function and a source line. It is slow (here 0.02 s natively versus 0.64 s under callgrind, about 30 times) so use a **small input**.

```bash
valgrind --tool=callgrind --callgrind-out-file=cg.out ./profile_me 200000
callgrind_annotate cg.out | head -40                     # per function
callgrind_annotate --auto=yes cg.out profile_me.cpp      # per source line
```

Per source line of `smooth` (instructions executed; `Ir` = instruction reads):

```
    800,004 ( 0.76%)      for (long i = 0; i < n; ++i) {
    400,000 ( 0.38%)          float s = 0;
 20,400,004 (19.33%)          for (long k = -R; k <= R; ++k) {
         .                       long j = i + k;
 19,800,000 (18.76%)              if (j < 0) j = 0;
 13,200,002 (12.51%)              if (j >= n) j = n - 1;
  6,600,000 ( 6.25%)              s += in[j];
         .                   }
    400,003 ( 0.38%)          out[i] = s / (2 * R + 1);
```

`smooth` accounts for **58% of the 105 million instructions**, and the per-line view shows that **the two clamping `if`s cost more than the useful addition** (about 31% of all instructions against 6%). That points straight at a fix (handle the interior without clamping, or use a running sum).

### Instruction counts are not time

Compare the two profiles: by instruction count `smooth` is the bigger consumer (58%); by wall-clock time (Level 0) the **sort** is. They are both right. The sort executes fewer instructions but they are slow ones: data-dependent branches that the CPU mispredicts, and memory access patterns that miss the cache. `smooth` executes many simple, predictable instructions. **Instruction counts (callgrind) find *redundant work*; time (sampling, `perf`, a scoped timer) finds *slow work*.** Use both, and look at time first.

### Level 3 — `perf` (hardware counters, sampling)

`perf` is the standard Linux profiler. It is **not installed on this machine, so these commands are untested reference**:

```bash
g++ -O2 -g -fno-omit-frame-pointer prog.cpp -o prog     # symbols + frame pointers give clean call stacks
perf stat ./prog                  # cycles, instructions, IPC, cache misses, branch misses for the whole run
perf record -g ./prog             # sample where time is spent, with call stacks
perf report                       # interactive; or: perf report --stdio | head -50
```

`perf stat` is the first thing to run: **instructions per cycle (IPC)** far below 1 on a CPU that can retire 3–4 means the program is waiting (memory misses, mispredicted branches), not computing. (In a virtual machine `perf` may lack access to hardware counters; many cloud VMs block them.)

### Rules for profiling

- **Profile the optimized build (`-O2`/`-O3`) with symbols (`-g`).** A `-O0` profile points at things the optimizer would fix anyway. (I first profiled `profile_me` with `-fno-inline`, to see small functions; the sort then took 440 ms instead of 135 ms, a very different picture. Flags that change inlining change the answer.)
- **Profile realistic input sizes** (the cache regime from Section 25.5 changes the conclusion).
- **Optimize the top entry, then profile again.** Amdahl: if a stage is 10% of the time, making it infinitely fast gives at most a 1.11× speed-up.
- **Keep a before/after table** from the harness, not a feeling.

> 🎯 **CUDA alert.** The GPU hierarchy is the same two levels:
> - **Nsight Systems (`nsys`)**: the *timeline* of the whole application: kernel launches, `cudaMemcpy`s, host gaps, overlap between streams. Start here: often the problem is not the kernel but the 5 ms copy or the idle gaps between launches.
> - **Nsight Compute (`ncu`)**: *inside one kernel*: achieved memory bandwidth versus peak, occupancy, warp stalls, cache hit rates. It is the GPU `perf stat` plus the per-line view of `callgrind`.
> - Compile with `-lineinfo` so the profilers can map back to your source lines.
>
> (Untested here: no GPU.)

---

## 25.7 Debugging with `gdb`

When a program crashes, a debugger shows the state *at the moment of the crash*. Compile with **`-g -O0`** (full symbols, no optimizer reordering; with `-O2` variables get "optimized out"). This program crashes:

```cpp
// crash_mt.cpp - a multithreaded program that crashes. Debug it with gdb (see the chapter).
// Build: g++ -std=c++17 -g -O0 -pthread crash_mt.cpp -o crash_mt
#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

struct Job {
    int id;
    double input;
    double result = 0;
};

// Each worker repeatedly claims the next job index from a shared atomic counter.
static void worker(std::vector<Job*>& jobs, std::atomic<size_t>& next, int worker_id) {
    for (;;) {
        size_t i = next.fetch_add(1);
        if (i >= jobs.size()) return;
        Job* job = jobs[i];
        job->result = job->input * job->input;       // <-- crashes for some jobs
        (void)worker_id;
    }
}

int main() {
    const size_t n = 32;
    std::vector<Job*> jobs(n, nullptr);
    for (size_t i = 0; i < n; ++i) {
        if (i == 13) continue;                       // BUG: "forgot" to create job 13
        jobs[i] = new Job{(int)i, (double)i};
    }

    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < 4; ++t) pool.emplace_back(worker, std::ref(jobs), std::ref(next), t);
    for (auto& th : pool) th.join();

    double sum = 0;
    for (auto* j : jobs) { sum += j->result; delete j; }
    std::printf("sum of squares = %.1f\n", sum);
    return 0;
}
```

```bash
g++ -std=c++17 -g -O0 -pthread crash_mt.cpp -o crash_mt && ./crash_mt
# Segmentation fault      (exit status 139 = 128 + signal 11)
```

Four threads claim jobs from a shared atomic counter. Job 13 was never created (`nullptr`), so whichever thread claims index 13 crashes. Instead of adding `printf`s and hoping, run it under `gdb`. The commands go in a file so the session is **repeatable**:

```
# crash.gdb
set pagination off
set print frame-arguments scalars
run
bt 2
info threads
print i
print job
print jobs[i]
print *jobs[i-1]
print worker_id
print next
thread apply all bt 1
```

```bash
gdb -batch -x crash.gdb ./crash_mt
```

```
Thread 2 "crash_mt" received signal SIGSEGV, Segmentation fault.
[Switching to Thread 0x7ffff77ff6c0 (LWP 386)]
0x000055555555537e in worker (jobs=std::vector of length 32, capacity 32 = {...}, next=std::atomic<unsigned long> = { 14 }, worker_id=0) at crash_mt.cpp:20
20	        job->result = job->input * job->input;       // <-- crashes for some jobs
#0  0x000055555555537e in worker (jobs=std::vector of length 32, capacity 32 = {...}, next=std::atomic<unsigned long> = { 14 }, worker_id=0) at crash_mt.cpp:20
#1  0x0000555555558140 in std::__invoke_impl<void, void (*)(std::vector<Job*, ... (long template name cut) ...
  Id   Target Id                                  Frame 
  1    Thread 0x7ffff7e91740 (LWP 383) "crash_mt" clone3 () at ../sysdeps/unix/sysv/linux/x86_64/clone3.S:62
* 2    Thread 0x7ffff77ff6c0 (LWP 386) "crash_mt" 0x000055555555537e in worker (jobs=std::vector of length 32, capacity 32 = {...}, next=std::atomic<unsigned long> = { 14 }, worker_id=0) at crash_mt.cpp:20
$1 = 13
$2 = (Job *) 0x0
$3 = (Job *) 0x0
$4 = {id = 12, input = 12, result = 144}
$5 = 0
$6 = std::atomic<unsigned long> = { 14 }

Thread 2 (Thread 0x7ffff77ff6c0 (LWP 386) "crash_mt"):
#0  0x000055555555537e in worker (jobs=std::vector of length 32, capacity 32 = {...}, next=std::atomic<unsigned long> = { 14 }, worker_id=0) at crash_mt.cpp:20

Thread 1 (Thread 0x7ffff7e91740 (LWP 383) "crash_mt"): #0  clone3 () ...
```

(The two `[New Thread ...]` lines and some noise are filtered out; the program-counter addresses and thread ids change from run to run.) Reading it:

- **`received signal SIGSEGV` ... `at crash_mt.cpp:20`**: the crash is in thread 2, in `worker`, on line 20.
- **`print i` → 13, `print job` → `0x0`**: the index was 13 and the pointer is null. `print *jobs[i-1]` (job 12) shows a healthy job, so the data structure is fine except for one slot. The bug is not in `worker`: it is in the code that *filled* `jobs`. A debugger gets you to the real cause by showing **which element**, not just where it died.
- **`info threads`** shows the other threads. Which thread crashed (here thread 2) can differ from run to run; `thread N` switches to another one and `thread apply all bt` prints every thread's stack, which is how you find a **deadlock** (all threads blocked in `lock`).
- **`next = 14`** confirms the claimed index was 13.

### The commands you will use daily

| Command | Meaning |
|---|---|
| `run` / `start` | start the program / start and stop at `main` |
| `bt`, `bt N`, `bt full` | backtrace (call stack); N frames; with locals |
| `frame N`, `up`, `down` | select a stack frame, then `print` its variables |
| `print expr`, `print *p`, `print arr[0]@4` | evaluate; `@4` prints 4 elements of an array |
| `break file:line` / `break func` | breakpoint |
| `break f if i == 13` | **conditional** breakpoint: stop only when the condition is true |
| `next`, `step`, `finish`, `continue` | step over / into a call / run until the function returns / resume |
| `watch var`, `watch -l *ptr` | **watchpoint**: stop whenever the value changes |
| `info threads`, `thread N`, `thread apply all bt` | threads |
| `display expr` | print `expr` every time the program stops |
| `set var x = 5` | change a value and continue |

### Watchpoints — "who changed this?"

A watchpoint answers the question breakpoints cannot: you know *which variable* is wrong but not *which line* damaged it.

```cpp
// watch_me.cpp - memory gets corrupted somewhere; a watchpoint finds who writes it.
// Build: g++ -std=c++17 -g -O0 watch_me.cpp -o watch_me
#include <cstdio>

struct Packet {
    int payload[4];
    int checksum;            // sits right after the payload in memory
};

static void fill(Packet& p) {
    for (int i = 0; i <= 4; ++i)       // BUG: <= writes payload[4], which is p.checksum
        p.payload[i] = i * 10;
}

int main() {
    Packet p{};
    p.checksum = 12345;
    fill(p);
    std::printf("checksum = %d (expected 12345)\n", p.checksum);
    return p.checksum == 12345 ? 0 : 1;
}
```

```
# watch.gdb
set pagination off
break watch_me.cpp:18
run
watch p.checksum
continue
bt
print i
print p
continue
```

```
Breakpoint 1, main () at watch_me.cpp:18
18	    fill(p);
Hardware watchpoint 2: p.checksum

Hardware watchpoint 2: p.checksum

Old value = 12345
New value = 40
fill (p=...) at watch_me.cpp:11
11	    for (int i = 0; i <= 4; ++i)       // BUG: <= writes payload[4], which is p.checksum
#0  fill (p=...) at watch_me.cpp:11
#1  0x00005555555551e2 in main () at watch_me.cpp:18
$1 = 4
$2 = (Packet &) @0x7fffffffa0b0: {payload = {0, 10, 20, 30}, checksum = 40}
```

`checksum` changed from 12345 to 40 inside `fill`, with `i = 4`: the loop wrote `payload[4]`, which is the next member. (gdb reports the line *after* the store, here the loop header, because the watchpoint triggers once the writing instruction completes.) A **hardware watchpoint** costs almost nothing at run time. In a large program this finds an overwritten value in seconds.

> 🎯 **CUDA alert.** `cuda-gdb` has the same commands (`break`, `run`, `bt`, `print`, `watch`), plus CUDA-specific ones to list and switch between **kernels, blocks and threads** (`cuda thread`, `cuda block`, `info cuda threads`). Build with `nvcc -g -G` (device debug info; `-G` disables most device optimizations, so the kernel runs much slower) and debug on the *smallest* input that reproduces the problem.

---

## 25.8 Sanitizers in the daily workflow

You met the sanitizers in Chapters 7, 22 and 23. Here is the working habit: **build with a sanitizer by default in development, and run the whole test suite under it before every commit.** One program, six bugs, to see what each tool reports:

```cpp
// bugs.cpp - one tiny bug per command-line argument, to see what each tool reports
// Build:  g++ -std=c++17 -g -O1 -fno-omit-frame-pointer <sanitizer flags> -pthread bugs.cpp -o bugs
//   ASan+UBSan: -fsanitize=address,undefined      TSan: -fsanitize=thread      (they cannot be combined)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

__attribute__((noinline)) static void heap_overflow() {
    std::vector<int> v(8);
    v[8] = 1;                                     // one past the end
    std::printf("wrote v[8]\n");
}
__attribute__((noinline)) static void use_after_free() {
    int* p = new int[4]{1, 2, 3, 4};
    delete[] p;
    int* volatile q = p;                          // volatile: stops the compiler from "knowing" the old value
    std::printf("read freed memory: %d\n", q[2]);
}
__attribute__((noinline)) static void leak() {
    int* p = new int[1000];
    p[0] = 1;
    std::puts("allocated 1000 ints and never freed them");
}
__attribute__((noinline)) static int ub(int x) {
    return x + 1;                                 // signed overflow when x == INT_MAX
}
__attribute__((noinline)) static void race() {
    int counter = 0;
    std::thread a([&] { for (int i = 0; i < 100000; ++i) ++counter; });
    std::thread b([&] { for (int i = 0; i < 100000; ++i) ++counter; });
    a.join(); b.join();
    std::printf("counter = %d (expected 200000)\n", counter);
}
__attribute__((noinline)) static void uninit() {
    int* p = (int*)std::malloc(4 * sizeof(int));  // malloc does NOT initialise
    if (p[2] > 0) std::puts("branch taken");      // decision depends on uninitialised memory
    else          std::puts("branch not taken");
    std::free(p);
}

int main(int argc, char** argv) {
    const char* w = argc > 1 ? argv[1] : "";
    if      (!std::strcmp(w, "overflow")) heap_overflow();
    else if (!std::strcmp(w, "uaf"))      use_after_free();
    else if (!std::strcmp(w, "leak"))     leak();
    else if (!std::strcmp(w, "ub"))       std::printf("%d\n", ub(std::numeric_limits<int>::max()));
    else if (!std::strcmp(w, "race"))     race();
    else if (!std::strcmp(w, "uninit"))   uninit();
    else { std::puts("usage: bugs overflow|uaf|leak|ub|race|uninit"); return 2; }
    return 0;
}
```

```bash
g++ -std=c++17 -g -O1 -fno-omit-frame-pointer -fsanitize=address,undefined -pthread bugs.cpp -o bugs_asan
g++ -std=c++17 -g -O1 -fno-omit-frame-pointer -fsanitize=thread            -pthread bugs.cpp -o bugs_tsan
g++ -std=c++17 -g -O1 -pthread bugs.cpp -o bugs_plain
```

(Output below is trimmed to the first lines of each report; the address numbers change from run to run.)

```
$ ./bugs_asan overflow
==428==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x503000000060 at pc ...
WRITE of size 4 at 0x503000000060 thread T0
    #0 0x562b740a1583 in heap_overflow /home/claude/ch25/bugs.cpp:13
    #1 0x562b740a1fe4 in main /home/claude/ch25/bugs.cpp:45
0x503000000060 is located 0 bytes after 32-byte region [0x503000000040,0x503000000060)
allocated by thread T0 here:
    #0 ... in operator new(unsigned long)

$ ./bugs_asan uaf
==167==ERROR: AddressSanitizer: heap-use-after-free on address 0x502000000018 at pc ...
READ of size 4 at 0x502000000018 thread T0
    #0 ... in use_after_free /home/claude/ch25/bugs.cpp:20
freed by thread T0 here:
    #1 ... in use_after_free /home/claude/ch25/bugs.cpp:18
previously allocated by thread T0 here:
    #1 ... in use_after_free /home/claude/ch25/bugs.cpp:17

$ ./bugs_asan leak
==439==ERROR: LeakSanitizer: detected memory leaks
Direct leak of 4000 byte(s) in 1 object(s) allocated from:
    #1 0x55878c162e18 in leak /home/claude/ch25/bugs.cpp:22
SUMMARY: AddressSanitizer: 4000 byte(s) leaked in 1 allocation(s).

$ ./bugs_asan ub
bugs.cpp:27:16: runtime error: signed integer overflow: 2147483647 + 1 cannot be represented in type 'int'
-2147483648

$ ./bugs_tsan race
WARNING: ThreadSanitizer: data race (pid=176)
  Read of size 4 at 0x7ffc15b780dc by thread T2:
    #0 operator() /home/claude/ch25/bugs.cpp:33
  Previous write of size 4 at 0x7ffc15b780dc by thread T1:
    #0 operator() /home/claude/ch25/bugs.cpp:32

$ for i in 1 2 3; do ./bugs_plain race; done          # without a sanitizer
counter = 106640 (expected 200000)
counter = 106237 (expected 200000)
counter = 105942 (expected 200000)

$ valgrind -q ./bugs_plain uninit
==193== Conditional jump or move depends on uninitialised value(s)
==193==    at 0x109444: uninit() (bugs.cpp:39)
==193==    by 0x109738: main (bugs.cpp:51)
branch not taken
```

| Tool (flag) | Catches | Does not catch | Cost |
|---|---|---|---|
| **ASan** (`-fsanitize=address`) | out-of-bounds on heap/stack/global, use-after-free, double free, (with LSan) leaks | uninitialised reads, races, bugs on paths your input never takes | about 2× slower, more memory |
| **UBSan** (`-fsanitize=undefined`) | signed overflow, bad shifts, null/misaligned access, out-of-range enum/bool... | races, memory errors | small |
| **TSan** (`-fsanitize=thread`) | **data races**, lock-order problems | memory errors; cannot be combined with ASan | 5–15× slower |
| **MSan** (clang `-fsanitize=memory`) | uninitialised reads | — | **not available here** (the runtime library is not installed) |
| **Valgrind memcheck** (no recompile) | uninitialised reads, invalid reads/writes, leaks | races (that is `--tool=helgrind`) | 10–50× slower |

Points worth noticing:

- **The race (counter) is a lost-update bug: the program printed 106 640, 106 237, 105 942 instead of 200 000.** The plain build "works" and gives a plausible but wrong answer, different every time. TSan reports it deterministically on the first run, with both source lines. This is the CPU twin of a CUDA kernel in which many threads do `counter++` on global memory (Chapter 22: it needs `atomicAdd`).
- **A sanitizer only reports bugs on paths that execute.** A clean run proves nothing about inputs you did not try; that is why they belong in the *test suite*, not in a single manual run.
- **ASan and TSan cannot be combined**: do one build with `address,undefined` and one with `thread`.
- The use-after-free case initially printed a correct-looking value with **no error** in my first version of this program, because at `-O1` the compiler "knew" the freed value and never read the memory. I made the pointer `volatile` so the read really happens. A bug the optimizer removed is a bug no tool can see; test at the optimization level you ship *and* at `-O0`/`-O1`.

> 🎯 **CUDA alert.** **`compute-sanitizer`** is the GPU version, with one tool per bug class: `--tool memcheck` (out-of-bounds and misaligned global/shared accesses, leaks: the ASan analogue), `--tool racecheck` (shared-memory data races: the TSan analogue), `--tool initcheck` (uninitialised global memory reads: the MSan/Valgrind analogue) and `--tool synccheck` (invalid use of `__syncthreads()`/warp barriers). Run it on your *small* test inputs. A kernel that "works" without it but corrupts memory is the most common CUDA bug; it often shows up weeks later as a wrong answer in an unrelated kernel.

---

## 25.9 A `CHECK` macro: wrap every call that can fail

Chapter 20 covered error-handling strategies. In CUDA the idiomatic one is a macro that wraps every runtime call, reports the **file, line and expression**, and stops. The same shape works for any C API on the CPU:

```cpp
// check.h - a CHECK macro in the style of CUDA_CHECK: wrap every call that can fail, report where, stop.
#pragma once
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CHECK_CALL(expr, ok_condition)                                                              \
    do {                                                                                            \
        errno = 0;                                                                                  \
        auto check_result_ = (expr);                                                                \
        if (!(ok_condition(check_result_))) {                                                       \
            std::fprintf(stderr, "%s:%d: '%s' failed: %s (errno %d)\n", __FILE__, __LINE__, #expr, \
                         std::strerror(errno), errno);                                              \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

// "ok" predicates: a pointer API returns non-null on success, an int API returns 0 on success.
#define NONNULL_OK(r) ((r) != nullptr)
#define ZERO_OK(r)    ((r) == 0)
```

```cpp
// check_demo.cpp - the CHECK pattern on the CPU (the same shape as CUDA_CHECK(cudaMalloc(...)))
// Build: g++ -std=c++17 -O2 -Wall -Wextra -I lab check_demo.cpp -o check_demo
#include "check.h"

int main() {
    std::puts("opening a file that exists...");
    std::FILE* f = nullptr;
    CHECK_CALL(f = std::fopen("/etc/hostname", "r"), NONNULL_OK);
    CHECK_CALL(std::fclose(f), ZERO_OK);
    std::puts("ok");

    std::puts("opening a file that does not exist...");
    CHECK_CALL(f = std::fopen("/no/such/file.txt", "r"), NONNULL_OK);      // reports file:line and exits
    std::puts("never reached");
    return 0;
}
```

```
opening a file that exists...
ok
opening a file that does not exist...
check_demo.cpp:13: 'f = std::fopen("/no/such/file.txt", "r")' failed: No such file or directory (errno 2)
```

(The error line goes to `stderr`, which is why it can appear before the `stdout` lines when both are shown; the exit status is 1.) The CUDA version, the one you will actually use:

```cpp
// untested reference
#define CUDA_CHECK(call)                                                                      \
    do {                                                                                      \
        cudaError_t err_ = (call);                                                            \
        if (err_ != cudaSuccess) {                                                            \
            std::fprintf(stderr, "%s:%d: '%s' failed: %s\n", __FILE__, __LINE__, #call,       \
                         cudaGetErrorString(err_));                                           \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

my_kernel<<<blocks, threads>>>(d_in, d_out, n);
CUDA_CHECK(cudaGetLastError());          // catches an invalid launch configuration, immediately
CUDA_CHECK(cudaDeviceSynchronize());     // catches errors that happen WHILE the kernel runs (e.g. an invalid address)
```

Two CUDA-specific facts that follow from Section 25.3: a kernel launch returns no error code (use `cudaGetLastError()` right after it), and because launches are asynchronous an error *during* the kernel is reported by a **later** call, possibly one that has nothing to do with it. While debugging, synchronize after every launch so the error is attributed to the right line; remove it in production code. (As with all CUDA code here, untested: no `nvcc`.)

---

## 25.10 The CUDA connection

| This chapter (CPU) | CUDA |
|---|---|
| `steady_clock` + repetitions + median | `cudaEvent` timing with warm-up (Section 25.3) |
| first run is slow (page faults, warm-up) | first launch includes context creation / module load |
| time around an async launch measures nothing | kernel launches are asynchronous: sync or events |
| work the compiler removed | unused kernel output may be optimized away |
| GB/s = (bytes read + written) / time | **effective bandwidth**: the main metric for memory-bound kernels |
| GFLOP/s | compare with the GPU's peak flops for compute-bound kernels |
| scoped timers, `gprof`, `callgrind`, `perf` | **Nsight Systems** (timeline), **Nsight Compute** (one kernel) |
| `gdb` | **`cuda-gdb`** (build with `-g -G`) |
| ASan / TSan / MSan / Valgrind | **`compute-sanitizer`**: `memcheck`, `racecheck`, `initcheck`, `synccheck` |
| `CHECK_CALL(...)` | `CUDA_CHECK(...)` + `cudaGetLastError()` after every launch |

The workflow, in order:

1. **Correct first**: sanitizers clean on a small input; `verify()` (Chapter 24) against the CPU reference.
2. **Then measure**: events, warm-up, repetitions, median.
3. **Then reason**: effective bandwidth or GFLOP/s against the hardware limit; memory-bound or compute-bound?
4. **Then profile**: `nsys` for the whole picture, `ncu` for the kernel.
5. **Change one thing, measure again**, and keep the table.

---

## 25.11 Hands-On Labs

Set up once:

```bash
mkdir -p ~/cpp-for-cuda/ch25/lab && cd ~/cpp-for-cuda/ch25
```

### Lab 1 — Clocks and overhead (20 min)

Type in `timing_basics.cpp`. (a) Print `Clock::period` for the three clocks. (b) Measure the cost of `now()` yourself with 1 000 000 back-to-back pairs and report the median and the minimum. (c) Make the *first-run* effect disappear by initialising `c` with `std::fill` before the loop, and show the 3× gap vanish.

### Lab 2 — Async timing (30 min)

Type in `async_timing.cpp`. Add a task that sleeps 20 ms and one that does 50 ms of work; enqueue both, and report the event-to-event time of each separately. Then deliberately **omit** the synchronize before the final clock read and show the wrong number.

### Lab 3 ⭐ — The benchmark harness (60 min)

Type in `lab/bench.h` and `lab/bench_demo.cpp`. Then:

1. Add a `--filter` argument (a substring) so you can run only some benchmarks.
2. Report the **minimum** GB/s too (best case) and decide which one you would publish.
3. Add a benchmark for `std::accumulate` over a `std::vector<float>` and compare with `dot, 1 accumulator`. Predict first.
4. Print a **table with the ratio to a baseline row** so you can read speed-ups directly.

### Lab 4 — Roofline by hand (30 min)

Using the table in Section 25.5, compute for `vec_add`, `saxpy`, `dot` and the 512×512 matmul: bytes moved, flops, flops per byte. Using the **best bandwidth** you measured for large arrays as the machine's limit, compute the **maximum GFLOP/s each memory-bound kernel could reach**. Compare with what the harness reported.

### Lab 5 — Profile it (45 min)

Type in `profile_me.cpp`. (a) Fix `smooth` (running sum, or clamp only at the edges) and re-run both the scoped timer and `callgrind`: how much did the instruction count drop, and how much did the time drop? (b) Replace `std::sort` by sorting 8 chunks of the data in separate threads and merging with `std::inplace_merge`: measure. (c) If `perf` is available on your machine, run `perf stat` and `perf record` on both versions and read the IPC.

### Lab 6 ⭐ — Debug a crashing multithreaded program with `gdb` (45 min)

1. Build `lab/crash_mt.cpp` with `-g -O0` and confirm the crash.
2. Write your own `crash.gdb` and find the offending index and the null slot **without** reading the source of `main`.
3. Use a **conditional breakpoint** `break crash_mt.cpp:20 if i == 13` to stop *before* the crash and print `jobs[i]`.
4. Fix the bug (decide whether `worker` should skip null jobs or whether `main` must create all jobs, and defend the choice).
5. Run the fixed program under `-fsanitize=address,undefined` and then under `-fsanitize=thread`: both must be clean.

### Lab 7 — Watchpoints (20 min)

Type in `lab/watch_me.cpp` and the watch script. Then (a) find the bug with the watchpoint, (b) fix the loop bound, (c) add `assert(i < 4)` inside the loop and see which tool finds the bug *first* (the assert, ASan or gdb) when `payload` is a `std::array<int,4>` accessed with `.at(i)`.

### Lab 8 — Sanitizer tour (30 min)

Type in `bugs.cpp`. Run each of the six cases under ASan+UBSan, TSan and Valgrind. Fill in a 6×3 table of "reported / not reported". Explain every empty cell.

### Lab 9 — `CHECK` (15 min)

Type in `lab/check.h` and `check_demo.cpp`. Add a `CHECK_CALL` around `std::fwrite` (compare the returned count with the requested count by writing a suitable predicate macro) and around `std::malloc` with a request so large it fails.

---

## 25.12 Common Pitfalls

| # | Pitfall | Fix |
|---|---|---|
| 1 | Timing with `system_clock` / `high_resolution_clock` | `steady_clock` |
| 2 | Timing a single run | warm-up + many repetitions, report the median |
| 3 | Including the first-touch / first-launch cost by accident | untimed warm-up; initialise buffers before timing |
| 4 | The compiler removed the work | `do_not_optimize`, use the result, sanity-check against hardware limits |
| 5 | Timing an asynchronous launch | synchronize first, or use events |
| 6 | Timing something whose duration is comparable to `now()` | time many calls in a loop (`inner`) and divide |
| 7 | Quoting the mean of noisy samples | median (and min and spread) |
| 8 | Reporting a speed-up smaller than the noise | check `cv`; run longer; compare minima |
| 9 | Quoting a number without the problem size | cache regime changes the answer: always state `n` and bytes |
| 10 | Counting bytes wrongly (forgetting the write, or counting a reused array twice) | draw the arrays and count each read and write once |
| 11 | Comparing GB/s of kernels without remembering write-allocate traffic | compare your own versions, against the best simple kernel |
| 12 | Profiling the `-O0` build | profile `-O2` with `-g` |
| 13 | Trusting an unexplained `gprof` entry (`frame_dummy`) | cross-check with `callgrind` or `perf` |
| 14 | Optimizing what you *guessed* was hot | measure first |
| 15 | Confusing instruction counts with time | callgrind finds redundant work; sampling finds slow work |
| 16 | `gdb` on an optimized binary ("optimized out") | `-g -O0` for debugging |
| 17 | Adding `printf`s that change the timing of a race | use a watchpoint, TSan or `thread apply all bt` |
| 18 | Combining ASan and TSan | two separate builds |
| 19 | Assuming a clean sanitizer run means no bugs | it only covers executed paths: run the whole test suite under it |
| 20 | Not checking return values of API calls | a `CHECK` macro around every call that can fail |
| 21 | Forgetting that CUDA launches report errors late | `cudaGetLastError()` after the launch; sync while debugging |

---

## 25.13 Exercises

### Easy

1. A loop runs 1 000 000 element updates in 2.5 ms and moves 12 bytes per element. What is the effective bandwidth in GB/s?
2. A kernel performs 2 flops per element on 1 billion elements in 0.5 s. What is its GFLOP/s?
3. Why does `duration_cast<milliseconds>` give a poor result for a 0.3 ms interval?
4. Name two reasons the first run of a benchmark is slower than the following ones.
5. What does `watch x` do that a breakpoint on the line `x = ...` cannot?

### Medium

6. Extend `bench.h` so that `Result` also stores the **minimum GB/s** and a **95% confidence interval for the median** (hint: sort the samples and take the 2.5th and 97.5th percentile; or use bootstrap resampling of the samples with a fixed seed).
7. Add an `--rows` option to `bench_demo` that sweeps `vec_add` across sizes from 2¹⁰ to 2²⁶ in powers of 4 and writes a CSV (`n, working_set_KiB, GB_per_s`). Find the sizes where the bandwidth drops. Do they correspond to the cache sizes shown by `lscpu`?
8. Write a benchmark that times the **same function at 1, 2, 4 and 8 threads** (Chapter 23) and reports speed-up and efficiency (speed-up / threads). On this 2-vCPU VM, what do you see at 4 and 8 threads, and why?
9. Create a program with a **deadlock** (two threads taking two mutexes in opposite order, Chapter 22). Use `gdb`'s `thread apply all bt` to find the two blocked threads and the two locks. What would TSan report?

### Challenging

10. Implement a **sampling profiler** in-process: a background thread wakes every millisecond and records which of several named "phases" (an `std::atomic<int>` set by the main thread) is active; at the end print the percentage per phase. Compare with the scoped-timer numbers. What are its blind spots?
11. Write a **mini `cudaEvent`** class on top of the `Stream` from `async_timing.cpp` (`record()`, `synchronize()`, `elapsed_ms(start, stop)`), and use it to time three queued kernels without a single `synchronize` until the end.
12. Build a **regression guard**: a program that reads a JSON or CSV file of "benchmark → expected median ms" and fails (exit code 1) if any benchmark in the harness is more than 20% slower *and* the difference is larger than three times the stddev. Discuss how you would make it robust on a noisy CI machine.

---

## 25.14 Quiz

1. Which clock should you use to measure a duration, and why not `system_clock`?
2. Why is a single timing measurement unreliable?
3. What is a warm-up run for, and what happens if you skip it?
4. How can an optimizer make a benchmark report 0 ms, and how do you prevent it?
5. A kernel launch returns in 5 µs but the kernel takes 2 ms. How do you time the kernel correctly?
6. Why prefer the median over the mean for timing samples?
7. How do you compute effective bandwidth for `y[i] = a * x[i] + y[i]` on `n` floats?
8. What does it mean for a kernel to be memory-bound? Give an example from this chapter.
9. Why did the same `vec_add` report about 150 GB/s on 48 KiB of data and 13 GB/s on 384 MiB?
10. In this chapter's measurements, a dot product with one accumulator ran about 2.3× slower than one with eight accumulators although both read the same memory. Why?
11. Why can instruction counts (callgrind) and wall-clock time (scoped timer) rank two functions differently?
12. Why should you profile an optimized build, but debug an unoptimized one?
13. What is a watchpoint, and when is it better than a breakpoint?
14. Which sanitizer detects a data race? Can it be combined with ASan?
15. A sanitizer run is clean. Does that prove the program has no memory bugs? Why or why not?
16. Why does a `CUDA_CHECK` placed after a kernel launch not detect an error that occurs inside the kernel? What do you add?
17. Match each GPU tool to its CPU relative: `compute-sanitizer memcheck`, `compute-sanitizer racecheck`, `cuda-gdb`, Nsight Compute, Nsight Systems.

<details><summary><b>Answers</b></summary>

1. `std::chrono::steady_clock`: it is monotonic. `system_clock` is the wall clock and can jump (NTP, manual change), possibly giving negative or wrong durations.
2. Timings vary because of other processes, frequency changes, caches, page faults and scheduling; one sample can be 3× off (the first run here was 32 ms versus 10 ms).
3. To get past one-time costs (page faults, cache and predictor warm-up, lazy initialization, in CUDA the context and module load). Skipping it makes the first sample unrepresentative, and with few repetitions it pulls the mean up.
4. If the result is never used, the compiler may delete the computation. Use the result, or `do_not_optimize` / `clobber_memory`, and sanity-check against the hardware limits.
5. The 5 µs is only the enqueue. Synchronize before reading the clock (`cudaDeviceSynchronize`), or record `cudaEvent`s before and after the launch and use `cudaEventElapsedTime`, after a warm-up launch.
6. The median is not affected by a few extreme slow samples (context switches, other tenants); the mean is.
7. Bytes = `3 * n * sizeof(float)` (read `x`, read `y`, write `y`); bandwidth = bytes / seconds / 1e9 in GB/s.
8. Its speed is limited by how fast data moves, not by arithmetic. Example: `vec_add` did 1 flop per 12 bytes and reached about 1 GFLOP/s while the cores can do far more.
9. At 48 KiB the data fits in the fastest cache; at 384 MiB it must stream from main memory, which is much slower. Bandwidth depends on the working-set size.
10. With one accumulator each add depends on the previous one, so the loop is limited by floating-point add latency rather than memory. Eight independent accumulators let the CPU overlap the adds (and the compiler cannot do it for you without `-ffast-math`, Chapter 24).
11. Instruction counts measure how much work is executed; time also depends on branch mispredictions and cache misses. Here `smooth` executed more (simple) instructions but the sort took longer.
12. An optimized build is what actually runs, so it is what you must profile; but the optimizer reorders and removes code and variables, which makes a debugger show "optimized out" or jump around, so debug with `-g -O0`.
13. A watchpoint stops the program whenever a given memory location changes. It is better when you know *what* is corrupted but not *where* it is written (an overflow into a neighbouring field, a stale pointer).
14. ThreadSanitizer (`-fsanitize=thread`). It cannot be combined with ASan: use separate builds.
15. No. Sanitizers only observe the executed paths and inputs, and the optimizer can remove a bug before the tool sees it (the use-after-free example). Run the whole test suite under them.
16. A launch is asynchronous and returns no result of the kernel's execution; `cudaGetLastError()` reports only launch-time errors. An error during execution surfaces at a later call, so add `CUDA_CHECK(cudaDeviceSynchronize())` (while debugging) after the launch.
17. `memcheck` ↔ ASan / Valgrind memcheck; `racecheck` ↔ TSan / helgrind; `cuda-gdb` ↔ `gdb`; Nsight Compute ↔ `perf stat` plus callgrind's per-line view (inside one kernel/function); Nsight Systems ↔ the timeline view of the whole run (scoped timers, `perf record` plus a call-graph).

</details>

---

## 25.15 Cheat Sheet

```
CLOCK        std::chrono::steady_clock (monotonic). Never system_clock / high_resolution_clock for durations.
             double ms = duration<double, std::milli>(Clock::now() - t0).count();     now() costs ~20 ns
MEASURE      warm-up (unmeasured) -> repeat until min_reps AND min_total_ms -> report MEDIAN, min, stddev, cv%
PITFALLS     first run cold (page faults)  |  work deleted by the optimizer (do_not_optimize)  |  async launch (sync / events)
THROUGHPUT   GB/s = (bytes read + written) / s / 1e9        GFLOP/s = flops / s / 1e9        state the problem size!
BOUND        low flops/byte -> memory-bound (vec_add, saxpy, dot) | high flops/byte + reuse -> compute-bound (matmul)
PROFILE      scoped timer -> gprof (-pg, coarse) -> callgrind (exact instruction counts, per line) -> perf (counters; untested here)
             profile -O2 -g ; instruction counts find redundant work, time finds slow work
GDB          g++ -g -O0 ;  gdb -batch -x script.gdb ./prog
             run  bt  frame N  print x  print a[0]@4  break f if i==13  watch var  info threads  thread apply all bt
             next step finish continue  display  set var
SANITIZERS   -fsanitize=address,undefined  (memory, UB)   -fsanitize=thread (races)   not combinable
             valgrind (no recompile): uninitialised reads;  only executed paths are checked
CHECK        #define CHECK(call) { auto r=(call); if(!ok(r)) { print file:line, expr, error; exit(1); } }
```

### Host → CUDA mapping

| CPU (this chapter) | CUDA |
|---|---|
| `steady_clock` + warm-up + median | `cudaEventRecord` / `cudaEventElapsedTime` + warm-up launch |
| `launch()` returns immediately | `kernel<<<...>>>` is asynchronous; `cudaDeviceSynchronize` / `cudaEventSynchronize` |
| `bench::run(name, f, bytes, flops)` | your own timing loop; report effective bandwidth and GFLOP/s |
| scoped timer / `gprof` / `callgrind` / `perf` | Nsight Systems (timeline), Nsight Compute (inside one kernel); compile with `-lineinfo` |
| `gdb` (`-g -O0`) | `cuda-gdb` (`nvcc -g -G`) |
| ASan / TSan / Valgrind | `compute-sanitizer --tool memcheck / racecheck / initcheck / synccheck` |
| `CHECK_CALL(expr, ok)` | `CUDA_CHECK(call)` + `CUDA_CHECK(cudaGetLastError())` after each launch |

**Next:** Chapter 26 — Reading CUDA-Flavored C++
