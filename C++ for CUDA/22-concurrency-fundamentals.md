# Chapter 22 — Concurrency Fundamentals

> **Part 3 — Parallel Thinking and Performance on the CPU** · Prerequisites: Chapters 1–21 · Estimated time: 7–8 hours

Chapter 21 taught you to make **one** core fast by feeding it memory well. This chapter puts **several** cores to work at the same time, and meets the new problem that appears the moment two of them touch the same data: **who wins?** Every idea here has a direct twin in CUDA: `atomicAdd`, `atomicCAS`, `__syncthreads()`, memory fences, and the rule that powers every GPU reduction, *"each thread computes a private partial result, then combine."*

---

## Learning Objectives

After this chapter you can:

- Launch, argument-pass and **join** threads with `std::thread`, and explain why a joinable thread must never be destroyed.
- Explain the difference between a **data race** (undefined behavior) and a **race condition** (a logic bug), and catch races with **ThreadSanitizer**.
- Protect shared data with `std::mutex`, `std::lock_guard`, `std::unique_lock` and `std::scoped_lock`, and recognise and avoid a **deadlock**.
- Use a `std::condition_variable` to wait for a condition without spinning.
- Use `std::atomic`: `load`/`store`, `fetch_add`, `exchange`, **compare-and-swap (CAS)**, and build your own atomic max and atomic float add from a **CAS loop**.
- Read `memory_order_relaxed`, `acquire`, `release` and `seq_cst`, and show a reordering that only `seq_cst` forbids.
- Explain and **measure false sharing**, and fix it with `alignas(64)`.
- Use `std::async`, `std::future`, `std::promise` and `thread_local`.
- Build, verify and **benchmark** a parallel sum and histogram four ways (race, mutex, atomic, per-thread partial results) and say *why* the last one wins.

All programs were compiled with `g++ 13.3 -pthread` and run on the same 2-vCPU VM as Chapter 21 (`std::thread::hardware_concurrency()` prints 2). **With only two cores, speedups cap at about 2×, and timings are noisy; what to trust is the *shape* of the results (huge gaps between the strategies), not the exact milliseconds.** Every program that is meant to be correct was also run under **ThreadSanitizer** (`-fsanitize=thread`) with zero warnings; the deliberately broken ones were run under it to show what it reports.

---

## 22.1 Why concurrency, and what changes

A CPU core runs one instruction stream. To use several cores you start several **threads**: independent streams of instructions that run at the same time and share the same memory.

| Idea | Meaning |
|---|---|
| **Concurrency** | several tasks in progress, possibly interleaved on one core |
| **Parallelism** | several tasks executing at the *same instant* on different cores |
| **Thread** | an independent flow of control; all threads of a process share its memory |
| **Shared state** | any memory two threads can both reach; the source of every problem in this chapter |

Sharing memory is what makes threads fast to coordinate and dangerous: the compiler and the CPU both assume that **one** thread is running when they optimize (Chapter 21 showed the CPU reorders and caches aggressively). The rules in this chapter are what restore a predictable meaning when there are several.

> 🎯 **CUDA alert.** A GPU runs *thousands* of threads, not 4 or 8, but the same three questions apply: who writes where, how do threads wait for each other (`__syncthreads()`), and what happens if two threads update one address (`atomicAdd`)? Learning them with 4 threads on a CPU, where you can run a sanitizer, is far easier than learning them first in a kernel.

---

## 22.2 `std::thread`

```cpp
// threads_basic.cpp — std::thread: launch, pass arguments, join, return results.
#include <cstdio>
#include <functional>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

void say(int id, const std::string& msg) {          // copied into the thread
    std::printf("[worker %d] %s\n", id, msg.c_str());
}

void fill_square(std::vector<int>& out, int lo, int hi) {   // writes through a reference
    for (int i = lo; i < hi; ++i) out[static_cast<size_t>(i)] = i * i;
}

int main() {
    std::printf("hardware_concurrency = %u\n", std::thread::hardware_concurrency());

    // 1. launch + join (one at a time, so the output order is deterministic)
    std::thread t1(say, 1, std::string("hello from a thread"));
    t1.join();

    // 2. a lambda with captures
    int base = 100;
    std::thread t2([base] { std::printf("[lambda] base = %d\n", base); });
    t2.join();

    // 3. references need std::ref (arguments are COPIED by default)
    std::vector<int> squares(8, 0);
    std::thread t3(fill_square, std::ref(squares), 0, 4);
    std::thread t4(fill_square, std::ref(squares), 4, 8);   // disjoint ranges: no race
    t3.join();
    t4.join();
    std::printf("squares:");
    for (int v : squares) std::printf(" %d", v);
    std::printf("\n");

    // 4. results back: write to your own slot
    std::vector<long long> partial(4, 0);
    std::vector<std::thread> pool;
    for (int t = 0; t < 4; ++t)
        pool.emplace_back([&partial, t] {
            long long s = 0;
            for (int i = t * 250; i < (t + 1) * 250; ++i) s += i;
            partial[static_cast<size_t>(t)] = s;            // each thread owns one element
        });
    for (auto& th : pool) th.join();
    std::printf("partial sums: %lld %lld %lld %lld  total=%lld (expected %d)\n",
                partial[0], partial[1], partial[2], partial[3],
                std::accumulate(partial.begin(), partial.end(), 0LL), 999 * 1000 / 2);

    // 5. joinable / detach state
    std::thread t5([] {});
    std::printf("joinable before join: %s\n", t5.joinable() ? "yes" : "no");
    t5.join();
    std::printf("joinable after join : %s\n", t5.joinable() ? "yes" : "no");
    return 0;
}
```

Compile and run:

```bash
g++ -std=c++17 -O2 -Wall -Wextra -pthread threads_basic.cpp -o threads_basic && ./threads_basic
```

Output:

```
hardware_concurrency = 2
[worker 1] hello from a thread
[lambda] base = 100
squares: 0 1 4 9 16 25 36 49
partial sums: 31125 93625 156125 218625  total=499500 (expected 499500)
joinable before join: yes
joinable after join : no
```

### The rules this program shows

1. **`std::thread t(f, args...)` starts running `f(args...)` immediately.** The constructor returns while the new thread is already working.
2. **Arguments are *copied* into the thread.** That is why `say(int, const std::string&)` was safe. To pass a reference you must write `std::ref(x)`, as with `fill_square`. Forgetting it means the thread modifies a private copy (or the code fails to compile for a non-const reference).
3. **Every thread must be joined (or detached) before its `std::thread` object dies.** `join()` blocks until the thread finishes. After it, `joinable()` is `false`.
4. **Give each thread its *own* place to write.** Threads 3 and 4 wrote to *disjoint* index ranges; the four-thread sum wrote to `partial[t]`, one slot per thread. Disjoint writes need no protection at all. This is the pattern the rest of the chapter keeps coming back to.
5. **Chunk by index.** `[t*250, (t+1)*250)` is how work is split by thread number. Chapter 23 turns this into the "thread ID" way of thinking that CUDA uses.

### Forgetting to join

```cpp
// thread_pitfalls.cpp — destroying a joinable thread terminates; std::jthread fixes it (C++20).
#include <cstdio>
#include <thread>

#ifdef BAD_FORGOT_JOIN
int main() {
    std::thread t([] { std::puts("working"); });
    // forgot t.join(): the destructor of a joinable std::thread calls std::terminate
    return 0;
}
#else
// A tiny RAII guard (what std::jthread does for you)
class JoinGuard {
    std::thread t_;
public:
    explicit JoinGuard(std::thread t) : t_(std::move(t)) {}
    ~JoinGuard() { if (t_.joinable()) t_.join(); }
    JoinGuard(const JoinGuard&) = delete;
    JoinGuard& operator=(const JoinGuard&) = delete;
};

int main() {
    {
        JoinGuard g(std::thread([] { std::puts("guarded thread ran"); }));
    }                                                     // joined here even on early return / exception
    {
        std::jthread jt([] { std::puts("jthread ran"); });   // C++20: joins in its destructor
    }
    std::puts("done");
    return 0;
}
#endif
```

Built normally (`-std=c++20`) the program prints:

```
guarded thread ran
jthread ran
done
```

Built with `-DBAD_FORGOT_JOIN`, where the thread is never joined:

```
terminate called without an active exception
Aborted        (exit code 134)
```

**Destroying a joinable `std::thread` calls `std::terminate`.** It is a deliberate design choice (silently detaching or joining would hide bugs), but it means an *exception* that unwinds past a live thread kills your program. Two fixes:

- **RAII guard** (`JoinGuard`): joins in its destructor, exactly the idea of Chapters 12 and 20.
- **`std::jthread` (C++20)**: a `std::thread` that joins automatically in its destructor. Prefer it when you can use C++20.

### `detach()`: almost never

`t.detach()` lets the thread run on its own with nobody able to wait for it. If it touches a local variable of the function that started it, that variable can be gone before the thread reads it: a dangling reference. In this course, always `join` (or use `jthread`).

> 🎯 **CUDA alert.** A kernel launch is the mirror image: it is *asynchronous* (`kernel<<<...>>>(...)` returns immediately) and you must synchronize (`cudaDeviceSynchronize()`, or a stream/event) before reading its results on the host. "Launched is not finished" is the same rule as "constructed is not joined."

---

## 22.3 Data races and race conditions

Two words that sound alike and mean different things:

| Term | Definition | Consequence |
|---|---|---|
| **Data race** | two threads access the **same memory location**, at least one **writes**, and there is **no synchronization** between them | **undefined behavior** in C++: anything can happen |
| **Race condition** | the program's correctness depends on the **timing** of events | a logic bug; can occur even with no data race (e.g. "check, then act" done with two separately locked steps) |

`races.cpp` makes the first one visible: four threads each add 1 to a counter one million times. The right answer is 4 000 000.

```cpp
// races.cpp — a data race, made visible. Same loop, four fixes (mutex, atomic, per-thread, join order).
#include <atomic>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

constexpr int kThreads = 4;
constexpr long kPerThread = 1'000'000;

template <class F>
void run(F body) {                       // run body(threadId) on kThreads threads
    std::vector<std::thread> ts;
    for (int t = 0; t < kThreads; ++t) ts.emplace_back(body, t);
    for (auto& th : ts) th.join();
}

int main() {
    const long expected = kThreads * kPerThread;

#ifndef NO_RACE      // compile with -DNO_RACE to run the three FIXED versions under ThreadSanitizer
    // 1. THE RACE: plain int, many threads, read-modify-write
    //    (volatile keeps -O2 from collapsing the loop into one add; it does NOT make it safe)
    volatile long racy = 0;
    run([&](int) { for (long i = 0; i < kPerThread; ++i) racy = racy + 1; });
    std::printf("1. race (plain counter): got %ld, expected %ld, lost %ld\n",
                static_cast<long>(racy), expected, expected - static_cast<long>(racy));
#endif

    // 2. mutex
    long guarded = 0;
    std::mutex m;
    run([&](int) { for (long i = 0; i < kPerThread; ++i) { std::lock_guard<std::mutex> lk(m); ++guarded; } });
    std::printf("2. mutex              : got %ld, expected %ld\n", guarded, expected);

    // 3. atomic
    std::atomic<long> at{0};
    run([&](int) { for (long i = 0; i < kPerThread; ++i) at.fetch_add(1, std::memory_order_relaxed); });
    std::printf("3. atomic fetch_add   : got %ld, expected %ld\n", at.load(), expected);

    // 4. per-thread partial result, combined after join
    std::vector<long> part(kThreads, 0);
    run([&](int t) { long local = 0; for (long i = 0; i < kPerThread; ++i) ++local; part[static_cast<size_t>(t)] = local; });
    long total = 0;
    for (long p : part) total += p;
    std::printf("4. per-thread partial : got %ld, expected %ld\n", total, expected);
    return 0;
}
```

Output of one run:

```
1. race (plain counter): got 3139845, expected 4000000, lost 860155
2. mutex              : got 4000000, expected 4000000
3. atomic fetch_add   : got 4000000, expected 4000000
4. per-thread partial : got 4000000, expected 4000000
```

Three earlier runs of version 1 gave `2432568`, `2610808` and `3091179`: **a different wrong answer every time**, between 20% and 40% of the updates lost.

### Why updates are lost

`racy = racy + 1` is not one step. It is **read, add, write**:

```
thread A: read racy (=5)
thread B: read racy (=5)        <- both saw 5
thread A: write 6
thread B: write 6               <- one increment disappeared
```

Whenever two threads interleave like this, an increment vanishes. Even `++x` or `x += 1` is the same three steps.

> **`volatile` is not a fix.** In `races.cpp` the counter is `volatile` only so that `-O2` cannot collapse the whole loop into one addition and hide the race. `volatile` stops the compiler from caching a value; it does **not** make the read-modify-write atomic and does **not** order memory between threads. It is a tool for memory-mapped hardware, not for threads.

### The scariest part: it can *seem* to work

A data race is undefined behavior, not "sometimes a wrong answer." The compiler may assume it does not exist and transform your code accordingly (for example, keep the variable in a register for the whole loop). A program with a race can pass every test on your machine and fail on a customer's. **Do not rely on testing to find races. Use a tool.**

### ThreadSanitizer (TSan)

```bash
g++ -std=c++17 -g -O1 -fsanitize=thread races.cpp -o races_tsan && ./races_tsan
```

TSan instruments every memory access and reports any pair of unsynchronized accesses from different threads, **even in runs where the wrong answer did not appear**. On this program it printed:

```
WARNING: ThreadSanitizer: data race (pid=281)
  Read of size 8 at 0x7fff55865230 by thread T2:
    #0 operator() races.cpp:25
  Previous write of size 8 at 0x7fff55865230 by thread T1:
    #0 operator() races.cpp:25
...
SUMMARY: ThreadSanitizer: data race races.cpp:25 in operator()
```

(line numbers and the stack frames are shortened; the real report is longer). It points at exactly the line. Compiling with `-DNO_RACE` removes version 1, and **versions 2, 3 and 4 produce no warnings.** The same was true of every correct program in this chapter.

> **Rules:** TSan builds are 5 to 15 times slower and use more memory, and you cannot combine `-fsanitize=thread` with `-fsanitize=address`. Run TSan on a **small** input, in a separate build, as part of your normal testing. (Lab 7 shows how.)

### Four ways out

| # | Technique | Idea |
|---|---|---|
| 1 | **Don't share** | give each thread its own data (version 4) |
| 2 | **Mutual exclusion** | only one thread at a time may touch the data (version 2, Section 22.4) |
| 3 | **Atomic operations** | the hardware performs read-modify-write as one indivisible step (version 3, Section 22.5) |
| 4 | **Immutable data** | many threads *reading* data nobody writes is always safe |

The lab in Section 22.9 benchmarks the first three against each other. Spoiler: "don't share" wins by a factor of hundreds.

---

## 22.4 Mutexes, deadlocks and condition variables

### `std::mutex` and `lock_guard`

A **mutex** (mutual exclusion lock) lets one thread at a time into a **critical section**. `version 2` of `races.cpp`:

```cpp
std::mutex m;
...
{ std::lock_guard<std::mutex> lk(m); ++guarded; }
```

`std::lock_guard` is **RAII** (Chapter 12): it locks in its constructor and unlocks in its destructor, so the lock is released on every path, including exceptions and early `return`. **Never call `m.lock()` and `m.unlock()` by hand.**

| Wrapper | Use |
|---|---|
| `std::lock_guard<M>` | simplest: lock for the scope |
| `std::unique_lock<M>` | can unlock early, relock, defer locking; **required** by `condition_variable::wait` |
| `std::scoped_lock(m1, m2, ...)` (C++17) | locks **several** mutexes at once without deadlock |

**Keep critical sections short** and never hold a lock while doing slow work such as I/O. A mutex protects *data*: write down which mutex guards which variable, and put them in the same class (Chapter 11) so the pairing is obvious.

### Deadlock

If thread 1 holds lock A and waits for B, while thread 2 holds B and waits for A, **neither can ever proceed**: a **deadlock**. `deadlock.cpp` stages it safely (it uses `timed_mutex` and gives up after 500 ms instead of hanging forever, so you can watch it happen):

```cpp
// deadlock.cpp — lock-order inversion, detected safely with timed locks, then fixed with std::scoped_lock.
#include <chrono>
#include <cstdio>
#include <mutex>
#include <thread>

using namespace std::chrono_literals;

std::timed_mutex A, B;          // timed_mutex so the demo can give up instead of hanging forever
std::mutex X, Y;                // plain mutexes for the fixed version

// Thread 1 takes A then B; thread 2 takes B then A. Each holds one and waits for the other.
void take(std::timed_mutex& first, std::timed_mutex& second, const char* name, int& stuck) {
    std::lock_guard<std::timed_mutex> g1(first);
    std::this_thread::sleep_for(100ms);                       // give the other thread time to grab its first lock
    if (second.try_lock_for(500ms)) {
        second.unlock();
    } else {
        std::printf("%s: waited 500 ms for the second lock -> this is a DEADLOCK\n", name);
        stuck = 1;
        std::this_thread::sleep_for(200ms);                   // keep holding our first lock until the other thread has also given up
    }
}

// The fix: lock both at once; std::scoped_lock uses a deadlock-avoidance algorithm
void safe(std::mutex& first, std::mutex& second, const char* name) {
    std::scoped_lock lk(first, second);                       // same call order is NOT required any more
    std::printf("%s: got both locks\n", name);
}

int main() {
    int s1 = 0, s2 = 0;
    std::thread t1(take, std::ref(A), std::ref(B), "thread 1 (A then B)", std::ref(s1));
    std::thread t2(take, std::ref(B), std::ref(A), "thread 2 (B then A)", std::ref(s2));
    t1.join();
    t2.join();
    std::printf("both threads stuck: %s\n\n", (s1 && s2) ? "yes" : "no");

    std::thread t3(safe, std::ref(X), std::ref(Y), "thread 3 (X, Y)");
    std::thread t4(safe, std::ref(Y), std::ref(X), "thread 4 (Y, X)");   // opposite order, still safe
    t3.join();
    t4.join();
    return 0;
}
```

Output:

```
thread 1 (A then B): waited 500 ms for the second lock -> this is a DEADLOCK
thread 2 (B then A): waited 500 ms for the second lock -> this is a DEADLOCK
both threads stuck: yes

thread 3 (X, Y): got both locks
thread 4 (Y, X): got both locks
```

(The two DEADLOCK lines can print in either order.) The second group uses **`std::scoped_lock(first, second)`**, which acquires both with a deadlock-avoidance algorithm: threads 3 and 4 ask in opposite orders and still both succeed.

**Rules of thumb:**

1. Take **one** lock at a time whenever possible.
2. If you need several, take them with `std::scoped_lock` (or always in one global order).
3. Never call unknown code (callbacks, virtual functions) while holding a lock.
4. A thread that locks a non-recursive `std::mutex` it already owns is also deadlocked (undefined behavior, in fact).

### Condition variables: wait without spinning

Sometimes a thread must wait until *something becomes true*, for example "the queue has an item". Spinning (`while (!ready) {}`) burns a core. A **condition variable** puts the thread to sleep until another thread notifies it.

```cpp
// cv_queue.cpp — producer/consumer with std::condition_variable (wait for a condition, not a sleep).
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

class Channel {
    std::queue<int> q_;
    std::mutex m_;
    std::condition_variable cv_;
    bool closed_ = false;
public:
    void push(int v) {
        { std::lock_guard<std::mutex> lk(m_); q_.push(v); }
        cv_.notify_one();                                  // notify AFTER releasing the lock (cheaper)
    }
    void close() {
        { std::lock_guard<std::mutex> lk(m_); closed_ = true; }
        cv_.notify_all();
    }
    // returns false when the channel is closed and drained
    bool pop(int& out) {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return !q_.empty() || closed_; });   // the predicate guards against spurious wakeups
        if (q_.empty()) return false;
        out = q_.front();
        q_.pop();
        return true;
    }
};

int main() {
    Channel ch;
    long long consumed_sum[2] = {0, 0};
    int consumed_cnt[2] = {0, 0};

    std::vector<std::thread> consumers;
    for (int c = 0; c < 2; ++c)
        consumers.emplace_back([&, c] {
            int v;
            while (ch.pop(v)) { consumed_sum[c] += v; ++consumed_cnt[c]; }
        });

    std::thread producer([&] {
        for (int i = 1; i <= 1000; ++i) ch.push(i);
        ch.close();
    });

    producer.join();
    for (auto& t : consumers) t.join();
    std::printf("items consumed: %d + %d = %d (expected 1000)\n", consumed_cnt[0], consumed_cnt[1],
                consumed_cnt[0] + consumed_cnt[1]);
    std::printf("sum of values : %lld (expected %d)\n", consumed_sum[0] + consumed_sum[1], 1000 * 1001 / 2);
    return 0;
}
```

Output:

```
items consumed: 143 + 857 = 1000 (expected 1000)
sum of values : 500500 (expected 500500)
```

The split between the two consumers (here 143 and 857) is different on every run, but the total is always exactly 1000, and TSan is silent.

The pattern, which is almost always written this way:

```cpp
std::unique_lock<std::mutex> lk(m_);
cv_.wait(lk, [&] { return !q_.empty() || closed_; });   // sleeps, releases the lock, re-checks the predicate on wakeup
```

- **Always wait with a predicate.** Threads can wake **spuriously** (without a notify), and a notify can arrive *before* the wait starts; the predicate makes both harmless.
- **Change the condition while holding the mutex**, then notify.
- `notify_one()` wakes one waiter, `notify_all()` wakes them all (used for `close()` so every consumer exits).

> 🎯 **CUDA alert.** The GPU analogue of "wait until everyone has arrived" is **`__syncthreads()`**, a barrier for the threads of one block. There is no condition variable inside a kernel: you never sleep on a condition, you wait at a barrier or you restructure the algorithm. On the host side, **CUDA streams and events** (`cudaStreamSynchronize`, `cudaEventRecord`/`cudaStreamWaitEvent`) are the producer/consumer tools.

---

## 22.5 Atomics

A **`std::atomic<T>`** is a variable on which certain operations are **indivisible**: no other thread can see a half-finished result. On x86 and on GPUs these map to single hardware instructions (`lock xadd`, `atom.add`), so there is no lock and no sleeping.

```cpp
// atomics.cpp — std::atomic operations: fetch_add, exchange, compare_exchange (CAS), CAS loops.
#include <atomic>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <thread>
#include <vector>

// atomic max via a CAS loop (what CUDA's atomicMax does in hardware for ints)
template <class T>
void atomic_max(std::atomic<T>& a, T v) {
    T cur = a.load(std::memory_order_relaxed);
    while (cur < v && !a.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
        // on failure 'cur' was refreshed with the current value; loop re-checks and retries
    }
}

// atomic add for float, built from CAS on the bit pattern (the classic CUDA atomicCAS idiom)
void atomic_add_float(std::atomic<std::uint32_t>& bits, float x) {
    std::uint32_t old_bits = bits.load(std::memory_order_relaxed), new_bits;
    do {
        float old_f; std::memcpy(&old_f, &old_bits, sizeof old_f);
        float new_f = old_f + x;
        std::memcpy(&new_bits, &new_f, sizeof new_bits);
    } while (!bits.compare_exchange_weak(old_bits, new_bits, std::memory_order_relaxed));
}

int main() {
    // lock-free?
    std::atomic<int> ai; std::atomic<long long> al; std::atomic<float> af; std::atomic<double> ad;
    std::printf("is_lock_free: int=%d long long=%d float=%d double=%d\n",
                ai.is_lock_free(), al.is_lock_free(), af.is_lock_free(), ad.is_lock_free());

    // single-thread semantics of the operations
    std::atomic<int> x{10};
    int old = x.fetch_add(5);                         // returns the OLD value
    std::printf("fetch_add(5): returned %d, now %d\n", old, x.load());
    old = x.exchange(99);
    std::printf("exchange(99): returned %d, now %d\n", old, x.load());
    int expected = 99;
    bool ok = x.compare_exchange_strong(expected, 7);     // matches: stores 7
    std::printf("CAS(expect 99 -> 7): %s, now %d\n", ok ? "success" : "fail", x.load());
    expected = 99;
    ok = x.compare_exchange_strong(expected, 8);          // does not match: loads actual into 'expected'
    std::printf("CAS(expect 99 -> 8): %s, expected now holds %d, x still %d\n", ok ? "success" : "fail", expected, x.load());

    // many threads
    const int kThreads = 4, kN = 200000;
    std::atomic<int> maxv{0};
    std::atomic<std::uint32_t> fsum{0};                   // float 0.0f has bit pattern 0
    std::atomic<long long> cnt{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < kThreads; ++t)
        ts.emplace_back([&, t] {
            for (int i = 0; i < kN; ++i) {
                atomic_max(maxv, t * kN + i);
                atomic_add_float(fsum, 0.25f);
                cnt.fetch_add(1, std::memory_order_relaxed);
            }
        });
    for (auto& th : ts) th.join();
    float f; std::uint32_t b = fsum.load(); std::memcpy(&f, &b, sizeof f);
    std::printf("atomic_max      : %d (expected %d)\n", maxv.load(), (kThreads - 1) * kN + kN - 1);
    std::printf("atomic float add: %.2f (expected %.2f)\n", f, 0.25 * kThreads * kN);
    std::printf("counter         : %lld (expected %d)\n", cnt.load(), kThreads * kN);
    return 0;
}
```

Output:

```
is_lock_free: int=1 long long=1 float=1 double=1
fetch_add(5): returned 10, now 15
exchange(99): returned 15, now 99
CAS(expect 99 -> 7): success, now 7
CAS(expect 99 -> 8): fail, expected now holds 7, x still 7
atomic_max      : 799999 (expected 799999)
atomic float add: 200000.00 (expected 200000.00)
counter         : 800000 (expected 800000)
```

### The operations

| Operation | Meaning | CUDA twin |
|---|---|---|
| `load()` / `store(v)` | atomic read / write | a normal aligned read / write, plus ordering rules |
| `fetch_add(v)` | `old = x; x += v; return old` as **one** step | `atomicAdd(&x, v)` (also returns the old value) |
| `exchange(v)` | set to `v`, return the old value | `atomicExch` |
| `compare_exchange_strong(expected, desired)` | **CAS**: if `x == expected` set `x = desired` and return `true`; otherwise copy the actual value into `expected` and return `false` | `atomicCAS(&x, compare, val)` |
| `compare_exchange_weak` | like CAS but may fail spuriously: cheaper inside a loop | (use `atomicCAS` in a loop) |

`fetch_add` returns the **old** value, as the output shows (`returned 10, now 15`). In the failed CAS, `expected` was **updated to the real value (7)**: that is what makes the retry loop below work.

### The CAS loop: building your own atomic operation

When no hardware instruction exists for what you want, you build it from CAS:

```cpp
T cur = a.load();
while (cur < v && !a.compare_exchange_weak(cur, v)) { }   // 'cur' is refreshed on failure; re-check and retry
```

"Read the current value, compute the new one, and swap it in **only if nobody changed it in the meantime**; otherwise retry." That is the lock-free recipe. `atomic_max` above uses it. `atomic_add_float` applies it to the **bit pattern** of a float (via `std::memcpy`, the legal way to reinterpret bits) to build a float add out of an integer CAS:

```cpp
std::uint32_t old_bits = bits.load(), new_bits;
do {
    float old_f; std::memcpy(&old_f, &old_bits, sizeof old_f);
    float new_f = old_f + x;
    std::memcpy(&new_bits, &new_f, sizeof new_bits);
} while (!bits.compare_exchange_weak(old_bits, new_bits));
```

This is **exactly** the idiom CUDA used for years to implement `atomicAdd(double*)` on older GPUs, via `atomicCAS` on `unsigned long long` (the programming guide shows it; modern GPUs have the instruction built in).

### Notes and cautions

- **`is_lock_free()`** tells you whether the hardware does it directly (all four are lock-free here). If it were `false`, `std::atomic` would use a hidden mutex.
- A **`std::atomic<T>` is not copyable.** Pass it by reference.
- **Atomics make a single operation safe, not a sequence.** `if (x.load() > 0) x.fetch_sub(1);` has a gap between the two steps; another thread can slip in (this is a *race condition* without a data race). Use one CAS loop for compound updates.
- **Floating-point atomic adds make the result order-dependent**: floating-point addition is not associative, so `atomicAdd` on floats can give slightly different sums from run to run (Chapter 24). Our example is exact because every addend is `0.25`.
- **Atomics on one hot variable are slow**: all threads must take turns on one cache line (next sections and Section 22.9 measure how slow).

> 🎯 **CUDA alert.** `atomicAdd`, `atomicMax`, `atomicMin`, `atomicExch`, `atomicCAS` are the CUDA versions of the table above. Global-memory atomics on a *single* address by thousands of threads serialize and are the classic reason a naive GPU histogram or reduction is slow. The fix is the same as here (Section 22.9): per-thread or per-block private results, combined at the end.

---

## 22.6 Memory ordering: why one thread's writes may not be seen in order

So far an atomic operation was **indivisible**. A second question remains: **in what order do other threads see *different* variables change?** Compilers reorder instructions, and CPUs buffer stores and run loads early (Chapter 21 mentioned out-of-order execution). Within one thread the result looks sequential; between threads, the order can look different.

Every atomic operation takes an optional **memory order** argument:

| Order | Guarantee | Typical use |
|---|---|---|
| `memory_order_relaxed` | the operation is atomic; **no ordering** relative to other memory operations | counters, statistics, anything only read after `join` |
| `memory_order_release` (stores) | everything this thread wrote **before** the store becomes visible to a thread that **sees** this store with `acquire` | publishing data ("I am done writing") |
| `memory_order_acquire` (loads) | everything the publisher wrote before its `release` is visible **after** this load | consuming published data |
| `memory_order_seq_cst` (**default**) | acquire + release, **plus** all `seq_cst` operations appear in one global order | when in doubt |

**If you pass nothing, you get `seq_cst`: the safest and the default.** Use weaker orders only when you can explain exactly why, and have measured a benefit.

```cpp
// memory_order.cpp — (A) release/acquire message passing, (B) a store-buffer litmus test.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <thread>

// ---------- (A) message passing: "write data, then raise a flag" ----------
int payload = 0;                                   // plain (non-atomic) data
#ifdef BROKEN
std::atomic<bool> ready{false};
constexpr auto kStore = std::memory_order_relaxed; // BUG: nothing orders 'payload' before 'ready'
constexpr auto kLoad  = std::memory_order_relaxed;
#else
std::atomic<bool> ready{false};
constexpr auto kStore = std::memory_order_release; // everything before this store is visible ...
constexpr auto kLoad  = std::memory_order_acquire; // ... to a thread whose load SEES this store
#endif

void message_passing() {
    std::thread producer([] {
        payload = 42;                              // 1. write the data
        ready.store(true, kStore);                 // 2. publish
    });
    std::thread consumer([] {
        while (!ready.load(kLoad)) { }             // wait for the flag
        std::printf("(A) consumer read payload = %d\n", payload);
    });
    producer.join();
    consumer.join();
}

// ---------- (B) store-buffer litmus test ----------
// T1: x=1; r1=y        T2: y=1; r2=x
// Can both r1 and r2 be 0?  Only if a thread's load runs ahead of its own earlier store.
// Each round uses fresh variables (no resetting), and a 2-thread spin barrier lines the threads up.
struct Round {
    alignas(64) std::atomic<int> x{0};
    alignas(64) std::atomic<int> y{0};
    alignas(64) std::atomic<int> arrived{0};
    int r1 = -1, r2 = -1;
};

template <std::memory_order MO>
long litmus(std::vector<Round>& rs) {
    auto worker = [&rs](bool first) {
        for (Round& r : rs) {
            r.arrived.fetch_add(1, std::memory_order_acq_rel);
            while (r.arrived.load(std::memory_order_acquire) < 2) { }   // start together
            if (first) { r.x.store(1, MO); r.r1 = r.y.load(MO); }
            else       { r.y.store(1, MO); r.r2 = r.x.load(MO); }
        }
    };
    std::thread t1(worker, true), t2(worker, false);
    t1.join();
    t2.join();
    long both_zero = 0;
    for (const Round& r : rs) if (r.r1 == 0 && r.r2 == 0) ++both_zero;
    return both_zero;
}

int main(int argc, char** argv) {
    message_passing();
#ifndef BROKEN
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 200000;
    std::vector<Round> a(static_cast<size_t>(rounds)), b(static_cast<size_t>(rounds));
    long relaxed = litmus<std::memory_order_relaxed>(a);
    long seqcst  = litmus<std::memory_order_seq_cst>(b);
    std::printf("(B) %d rounds, outcome r1==0 && r2==0:\n", rounds);
    std::printf("    relaxed : %ld times\n", relaxed);
    std::printf("    seq_cst : %ld times\n", seqcst);
#endif
    return 0;
}
```

### (A) Message passing: release/acquire

The classic pattern: write the data, then raise a flag. The consumer waits for the flag, then reads the data.

```
producer:   payload = 42;                 // 1. write data (plain int)
            ready.store(true, release);   // 2. publish
consumer:   while (!ready.load(acquire)) {}   // wait for the flag
            read payload                  // guaranteed to see 42
```

The `release` store "carries" step 1 with it; the `acquire` load that sees the flag "receives" it. Output of the correct version:

```
(A) consumer read payload = 42
```

And the broken version (`-DBROKEN`: both operations `relaxed`)?

- **Under ThreadSanitizer: `WARNING: ThreadSanitizer: data race ... memory_order.cpp:27`.** The plain read of `payload` is not ordered after the plain write: a data race.
- **Without TSan, three runs on this x86 machine all still printed 42.** x86 is a "strong" architecture that happens to keep stores in order and loads in order, so the bug is *invisible* here. On ARM or POWER, or after a compiler reordering, it can read 0. **A memory-order bug that passes on your laptop is the normal case, not the exception.** Again: use the tool, not the test.

### (B) Even x86 reorders one thing: store, then load

The litmus test:

```
thread 1:  x = 1;  r1 = y;          thread 2:  y = 1;  r2 = x;
```

If operations ran in program order across threads, at least one thread would see the other's `1`, so `r1 == 0 && r2 == 0` would be **impossible**. But each core has a **store buffer**: its own store waits there while its later load runs ahead. Both loads can read the old `0`s.

```
(B) 200000 rounds, outcome r1==0 && r2==0:
    relaxed : 8889 times
    seq_cst : 0 times
```

With `relaxed`, the "impossible" outcome happened **8889 times in 200 000 rounds** (about 4%; other runs gave 6267 and 7326), on ordinary x86 hardware. With `seq_cst` (which inserts the fence that drains the store buffer), **never**. (Acquire/release also permit this outcome by the language rules; I measured only relaxed and `seq_cst`.)

### What to take away

- **For counters read only after `join()`, `relaxed` is correct and fastest.** `join()` itself synchronizes. That is why the benchmark in Section 22.9 can use `std::memory_order_relaxed` for its counter.
- **For "write data, then signal", use release/acquire.**
- **For anything subtle, leave the default (`seq_cst`).** A wrong weaker order is a bug that only shows up on someone else's machine.
- Ordering applies to **atomic** operations. A plain variable shared between threads without any of this is still a data race, however you order the others.

> 🎯 **CUDA alert.** CUDA's memory model is *weaker* than x86's. Writes by one thread are not guaranteed to be visible to threads of other blocks in program order unless you use a **fence**: `__threadfence()` (device-wide), `__threadfence_block()`, `__threadfence_system()`. `__syncthreads()` is a barrier **and** a memory fence for the block's shared and global memory. The "write data; fence; set flag" pattern of (A) is exactly how the single-pass reduction samples (the last block to finish does the final sum) are written. Modern CUDA also offers `cuda::atomic` with the same orders as `std::atomic` (libcu++).

---

## 22.7 False sharing

Chapter 21: the cache moves **64-byte lines**. If two threads write to **different variables that live on the same line**, the line must bounce between the cores' caches on every write, as if they were sharing one variable. It is **false** sharing: the *data* is separate; the *line* is shared.

```cpp
// false_sharing.cpp — two threads, two DIFFERENT counters, one cache line: they still fight.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

constexpr long kIters = 50'000'000;

struct Packed { std::atomic<long> a{0}; std::atomic<long> b{0}; };            // same 64-byte line
struct Padded { alignas(64) std::atomic<long> a{0}; alignas(64) std::atomic<long> b{0}; };  // one line each

template <class S>
double run(S& s) {
    auto t0 = std::chrono::steady_clock::now();
    std::thread t1([&] { for (long i = 0; i < kIters; ++i) s.a.fetch_add(1, std::memory_order_relaxed); });
    std::thread t2([&] { for (long i = 0; i < kIters; ++i) s.b.fetch_add(1, std::memory_order_relaxed); });
    t1.join();
    t2.join();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main() {
    std::printf("sizeof(Packed) = %zu, sizeof(Padded) = %zu\n", sizeof(Packed), sizeof(Padded));
    for (int round = 0; round < 3; ++round) {
        Packed p; Padded q;
        double tp = run(p), tq = run(q);
        std::printf("same line: %7.1f ms   separate lines: %7.1f ms   -> %.1fx\n", tp, tq, tp / tq);
    }
    return 0;
}
```

Output:

```
sizeof(Packed) = 16, sizeof(Padded) = 128
same line:  2452.6 ms   separate lines:   304.9 ms   -> 8.0x
same line:  2331.5 ms   separate lines:   310.0 ms   -> 7.5x
same line:  2305.0 ms   separate lines:   307.3 ms   -> 7.5x
```

Two threads, each incrementing its own counter 50 million times. Same code, same work. **The only difference is where the counters sit**, and it costs 7.5 to 8 times. `alignas(64)` on each member forces each to its own line (`sizeof(Padded)` grew from 16 to 128 to show it).

Honest notes: in an earlier run one of the three rounds printed 1.0× (687 vs 662 ms): the VM had scheduled both threads on the same vCPU, which removes the cache-line fight (and the parallelism). Cloud VMs do this. Always repeat measurements; all six rounds of two later runs gave 5.3× to 8.7×, and the final run above 7.5× to 8.0×.

### Where false sharing hides

- **An array of per-thread counters or partial sums**: `partial[t] += ...` inside the hot loop (`std::vector<long long>` packs 8 values to a line).
- **Adjacent allocations**: per-thread structs allocated one after another.
- **Locks next to the data they protect**, when different threads use different locks.

**Fixes:** accumulate in a **local variable** and write the result *once* (best); or pad per-thread slots to 64 bytes with `alignas(64)`. C++17 offers `std::hardware_destructive_interference_size` (in `<new>`) as a portable "line size", but compilers warn about using it in headers; many projects just hard-code 64.

> 🎯 **CUDA alert.** The GPU twin is **shared-memory bank conflicts** (Chapter 21, `tile[32][33]`) and, in global memory, many threads atomically updating addresses in the same cache line. The lesson is identical: *distribute* concurrent updates across lines and banks.

---

## 22.8 `std::async`, `std::future`, `std::promise`, `thread_local`

Sometimes you do not want a thread, you want **a result later**.

```cpp
// async_future.cpp — std::async / std::future: "run this, give me the result later"; exceptions travel too.
#include <cstdio>
#include <future>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

long long sum_range(const std::vector<int>& v, std::size_t lo, std::size_t hi) {
    return std::accumulate(v.begin() + static_cast<std::ptrdiff_t>(lo), v.begin() + static_cast<std::ptrdiff_t>(hi), 0LL);
}

int risky(int x) {
    if (x < 0) throw std::invalid_argument("negative input");
    return x * 2;
}

thread_local int tls_counter = 0;                      // every thread gets its OWN copy

int main() {
    std::vector<int> v(1000);
    std::iota(v.begin(), v.end(), 1);                  // 1..1000

    // split in 4, launch 4 async tasks, collect the futures
    std::vector<std::future<long long>> fs;
    for (int t = 0; t < 4; ++t)
        fs.push_back(std::async(std::launch::async, sum_range, std::cref(v),
                                static_cast<std::size_t>(t) * 250, static_cast<std::size_t>(t + 1) * 250));
    long long total = 0;
    for (std::size_t t = 0; t < fs.size(); ++t) {
        long long part = fs[t].get();                  // blocks until that task is done
        std::printf("task %zu returned %lld\n", t, part);
        total += part;
    }
    std::printf("total = %lld (expected %d)\n", total, 1000 * 1001 / 2);

    // an exception thrown in the task is re-thrown by get()
    std::future<int> bad = std::async(std::launch::async, risky, -1);
    try {
        bad.get();
    } catch (const std::exception& e) {
        std::printf("caught from the worker: %s\n", e.what());
    }

    // std::promise: the producing side of a future, when you manage the thread yourself
    std::promise<int> p;
    std::future<int> f = p.get_future();
    std::thread worker([&p] { p.set_value(42); });
    std::printf("promise delivered %d\n", f.get());
    worker.join();

    // thread_local
    std::thread a([] { for (int i = 0; i < 1000; ++i) ++tls_counter; std::printf("thread a: tls_counter = %d\n", tls_counter); });
    a.join();
    std::thread b([] { for (int i = 0; i < 5; ++i) ++tls_counter; std::printf("thread b: tls_counter = %d\n", tls_counter); });
    b.join();
    std::printf("main    : tls_counter = %d\n", tls_counter);
    return 0;
}
```

Output:

```
task 0 returned 31375
task 1 returned 93875
task 2 returned 156375
task 3 returned 218875
total = 500500 (expected 500500)
caught from the worker: negative input
promise delivered 42
thread a: tls_counter = 1000
thread b: tls_counter = 5
main    : tls_counter = 0
```

- **`std::async(std::launch::async, f, args...)`** starts `f` on another thread and returns a **`std::future<T>`**. `get()` waits for the result. **Always pass `std::launch::async` explicitly**: the default policy lets the implementation run the task lazily, *on the calling thread, only when you call `get()`*, which is not parallel at all.
- **Exceptions travel.** A throw inside the task is stored and **re-thrown by `get()`** (the "caught from the worker" line). Compare plain `std::thread`, where an uncaught exception terminates the program.
- **`std::promise<T>`** is the writing end of a future: use it when you manage the thread yourself and want to hand a value (or an exception) back.
- **A future's destructor can block**: the future returned by `std::async` waits for its task when destroyed. Ignoring the returned future turns `async` into a serial call.
- **`thread_local`** gives *each thread its own copy* of a variable: thread a counted to 1000, thread b to 5, and `main` still sees 0. Great for per-thread scratch buffers and random-number generators; no sharing, so no race.
- **Parallel algorithms:** since C++17 many STL algorithms accept an execution policy, e.g. `std::reduce(std::execution::par, ...)` and `std::sort(std::execution::par, ...)`. (With GCC they need TBB at link time, so I did not test them here: untested reference.) The CUDA counterpart is **Thrust**, whose `thrust::reduce`/`thrust::sort` have nearly the same shape (Chapter 26).

---

## 22.9 Lab ⭐ — parallel sum and histogram, four ways

Task: sum 20 million bytes and build a 256-bin histogram of them, using 2 threads. Each version below does the **same work**. The data is the output of a small deterministic generator, so every run sees the same bytes.

```cpp
// parallel_lab.cpp — parallel sum and histogram, five ways:
//   serial | race | mutex | atomic | per-thread partial results   (+ a false-sharing variant for the sum)
// Usage: ./parallel_lab [threads] [elements] [--quick] [--no-race]
//   --quick    : tiny input, one repetition (for sanitizers)
//   --no-race  : skip the deliberately racy rows (so ThreadSanitizer can check everything else)
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

constexpr int kBins = 256;

// ---- helpers ----
double time_ms(const std::function<void()>& f, int reps) {          // best of 'reps'
    double best = 1e300;
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        f();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        best = std::min(best, ms);
    }
    return best;
}

template <class Body>                                                // body(threadId, begin, end)
void parallel_for_chunks(int threads, std::size_t n, Body body) {
    std::vector<std::thread> ts;
    for (int t = 0; t < threads; ++t) {
        std::size_t lo = n * static_cast<std::size_t>(t) / static_cast<std::size_t>(threads);
        std::size_t hi = n * static_cast<std::size_t>(t + 1) / static_cast<std::size_t>(threads);
        ts.emplace_back(body, t, lo, hi);
    }
    for (auto& th : ts) th.join();
}

// ================= SUM =================
long long sum_serial(const std::vector<std::uint8_t>& d) {
    long long s = 0;
    for (auto v : d) s += v;
    return s;
}
long long sum_race(const std::vector<std::uint8_t>& d, int threads) {
    volatile long long total = 0;                       // volatile only stops the compiler from hiding the race
    parallel_for_chunks(threads, d.size(), [&](int, std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) total = total + d[i];
    });
    return total;
}
long long sum_mutex(const std::vector<std::uint8_t>& d, int threads) {
    long long total = 0;
    std::mutex m;
    parallel_for_chunks(threads, d.size(), [&](int, std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) { std::lock_guard<std::mutex> lk(m); total += d[i]; }
    });
    return total;
}
long long sum_atomic(const std::vector<std::uint8_t>& d, int threads) {
    std::atomic<long long> total{0};
    parallel_for_chunks(threads, d.size(), [&](int, std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) total.fetch_add(d[i], std::memory_order_relaxed);
    });
    return total.load();
}
long long sum_partial_adjacent(const std::vector<std::uint8_t>& d, int threads) {   // false sharing: slots share a line
    std::vector<std::atomic<long long>> part(static_cast<std::size_t>(threads));
    for (auto& p : part) p.store(0);
    parallel_for_chunks(threads, d.size(), [&](int t, std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) part[static_cast<std::size_t>(t)].fetch_add(d[i], std::memory_order_relaxed);
    });
    long long s = 0;
    for (auto& p : part) s += p.load();
    return s;
}
long long sum_partial(const std::vector<std::uint8_t>& d, int threads) {            // the right way
    std::vector<long long> part(static_cast<std::size_t>(threads), 0);
    parallel_for_chunks(threads, d.size(), [&](int t, std::size_t lo, std::size_t hi) {
        long long local = 0;                                                         // lives in a register
        const std::uint8_t* in = d.data();
        for (std::size_t i = lo; i < hi; ++i) local += in[i];
        part[static_cast<std::size_t>(t)] = local;                                   // ONE write per thread
    });
    long long s = 0;
    for (long long p : part) s += p;
    return s;
}

// ================= HISTOGRAM =================
using Hist = std::vector<long long>;
Hist hist_serial(const std::vector<std::uint8_t>& d) {
    Hist h(kBins, 0);
    for (auto v : d) ++h[v];
    return h;
}
Hist hist_race(const std::vector<std::uint8_t>& d, int threads) {
    Hist h(kBins, 0);
    long long* p = h.data();
    parallel_for_chunks(threads, d.size(), [&](int, std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) { volatile long long* q = &p[d[i]]; *q = *q + 1; }
    });
    return h;
}
Hist hist_mutex(const std::vector<std::uint8_t>& d, int threads) {
    Hist h(kBins, 0);
    std::mutex m;                                                                     // one lock for the whole histogram
    parallel_for_chunks(threads, d.size(), [&](int, std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) { std::lock_guard<std::mutex> lk(m); ++h[d[i]]; }
    });
    return h;
}
Hist hist_atomic(const std::vector<std::uint8_t>& d, int threads) {
    std::vector<std::atomic<long long>> h(kBins);
    for (auto& b : h) b.store(0);
    parallel_for_chunks(threads, d.size(), [&](int, std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) h[d[i]].fetch_add(1, std::memory_order_relaxed);
    });
    Hist out(kBins);
    for (int b = 0; b < kBins; ++b) out[static_cast<std::size_t>(b)] = h[static_cast<std::size_t>(b)].load();
    return out;
}
struct alignas(64) PrivateHist { long long bin[kBins]; };                        // alignas(64): never shares a cache line with a neighbour
Hist hist_partial(const std::vector<std::uint8_t>& d, int threads) {
    std::vector<PrivateHist> local(static_cast<std::size_t>(threads));               // one private histogram per thread
    for (auto& h : local) std::memset(h.bin, 0, sizeof h.bin);
    parallel_for_chunks(threads, d.size(), [&](int t, std::size_t lo, std::size_t hi) {
        long long* h = local[static_cast<std::size_t>(t)].bin;                       // raw pointers stay in registers
        const std::uint8_t* in = d.data();
        for (std::size_t i = lo; i < hi; ++i) ++h[in[i]];
    });
    Hist out(kBins, 0);                                                               // combine after join
    for (const PrivateHist& h : local)
        for (int b = 0; b < kBins; ++b) out[static_cast<std::size_t>(b)] += h.bin[b];
    return out;
}

int main(int argc, char** argv) {
    int threads = static_cast<int>(std::thread::hardware_concurrency());
    std::size_t n = 20'000'000;
    bool quick = false, no_race = false;
    int pos = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
        else if (std::strcmp(argv[i], "--no-race") == 0) no_race = true;
        else if (pos == 0) { threads = std::atoi(argv[i]); ++pos; }
        else if (pos == 1) { n = static_cast<std::size_t>(std::atoll(argv[i])); ++pos; }
    }
    if (quick) n = std::min<std::size_t>(n, 200'000);
    if (threads < 1) threads = 2;
    const int reps = quick ? 1 : 5;

    // deterministic pseudo-random bytes (LCG) so every run sees the same data
    std::vector<std::uint8_t> data(n);
    std::uint32_t x = 12345;
    for (auto& v : data) { x = x * 1664525u + 1013904223u; v = static_cast<std::uint8_t>(x >> 24); }

    std::printf("threads = %d, elements = %zu (%.1f MB), best of %d\n\n", threads, n, static_cast<double>(n) / 1e6, reps);

    // ---- sum ----
    const long long want = sum_serial(data);
    struct Row { const char* name; std::function<long long()> f; };
    std::vector<Row> rows = {
        {"serial",                            [&] { return sum_serial(data); }},
        {"race (no protection)",              [&] { return sum_race(data, threads); }},
        {"mutex (lock per element)",          [&] { return sum_mutex(data, threads); }},
        {"atomic fetch_add (one counter)",    [&] { return sum_atomic(data, threads); }},
        {"atomic partials, adjacent slots",   [&] { return sum_partial_adjacent(data, threads); }},
        {"per-thread local, combine",         [&] { return sum_partial(data, threads); }},
    };
    std::printf("=== SUM (expected %lld) ===\n%-34s %10s %9s  %s\n", want, "version", "time (ms)", "speedup", "result");
    double base = 0;
    for (std::size_t r = 0; r < rows.size(); ++r) {
        if (no_race && std::strncmp(rows[r].name, "race", 4) == 0) continue;
        long long got = 0;
        double ms = time_ms([&] { got = rows[r].f(); }, reps);
        if (r == 0) base = ms;
        std::printf("%-34s %10.1f %8.2fx  %s\n", rows[r].name, ms, base / ms,
                    got == want ? "correct" : ("WRONG (off by " + std::to_string(want - got) + ")").c_str());
    }

    // ---- histogram ----
    const Hist hw = hist_serial(data);
    struct HRow { const char* name; std::function<Hist()> f; };
    std::vector<HRow> hrows = {
        {"serial",                         [&] { return hist_serial(data); }},
        {"race (no protection)",           [&] { return hist_race(data, threads); }},
        {"mutex (one lock, per element)",  [&] { return hist_mutex(data, threads); }},
        {"atomic per bin",                 [&] { return hist_atomic(data, threads); }},
        {"per-thread histogram, merge",    [&] { return hist_partial(data, threads); }},
    };
    std::printf("\n=== HISTOGRAM, %d bins ===\n%-34s %10s %9s  %s\n", kBins, "version", "time (ms)", "speedup", "result");
    for (std::size_t r = 0; r < hrows.size(); ++r) {
        if (no_race && std::strncmp(hrows[r].name, "race", 4) == 0) continue;
        Hist got;
        double ms = time_ms([&] { got = hrows[r].f(); }, reps);
        if (r == 0) base = ms;
        long long total = 0, bad = 0;
        for (int b = 0; b < kBins; ++b) {
            total += got[static_cast<std::size_t>(b)];
            bad += got[static_cast<std::size_t>(b)] != hw[static_cast<std::size_t>(b)];
        }
        std::printf("%-34s %10.1f %8.2fx  %s\n", hrows[r].name, ms, base / ms,
                    bad == 0 ? "correct" : ("WRONG (" + std::to_string(bad) + " bins differ, total " + std::to_string(total) + " of " + std::to_string(n) + ")").c_str());
    }
    return 0;
}
```

Build and run:

```bash
g++ -std=c++17 -O2 -Wall -Wextra -pthread parallel_lab.cpp -o parallel_lab && ./parallel_lab
./parallel_lab 4 50000000        # arguments: threads, elements
```

Output (best of 5):

```
threads = 2, elements = 20000000 (20.0 MB), best of 5

=== SUM (expected 2549751410) ===
version                             time (ms)   speedup  result
serial                                   12.0     1.00x  correct
race (no protection)                      5.9     2.05x  WRONG (off by 1188234127)
mutex (lock per element)               1081.5     0.01x  correct
atomic fetch_add (one counter)          415.7     0.03x  correct
atomic partials, adjacent slots         436.7     0.03x  correct
per-thread local, combine                 6.5     1.86x  correct

=== HISTOGRAM, 256 bins ===
version                             time (ms)   speedup  result
serial                                    9.6     1.00x  correct
race (no protection)                     13.4     0.72x  WRONG (256 bins differ, total 18337315 of 20000000)
mutex (one lock, per element)          1506.5     0.01x  correct
atomic per bin                          269.1     0.04x  correct
per-thread histogram, merge              6.2     1.55x  correct
```

### Reading the results

**1. "Fast" and wrong is worthless.** The racy sum is the quickest of the parallel versions and lost **47%** of the total (off by 1.19 billion out of 2.55 billion). The racy histogram counted 18.3 million of 20 million elements: **1.7 million increments vanished**, and *all* 256 bins are off. Always verify before you time (the `result` column does).

**2. A mutex per element is a disaster: about 90 times slower than serial (1081 vs 12 ms).** Two threads fight over one lock 20 million times; each acquisition may even put a thread to sleep and wake it again. The threads spend nearly all their time waiting for each other, so **parallelism made it slower, not faster**.

**3. Atomics are better than a mutex (about 2.6 times for the sum, 5.6 times for the histogram), but still 35 and 28 times slower than serial.** Each `fetch_add` is a hardware-locked read-modify-write on a cache line that the other core also wants. With a **histogram** there are 256 different bins, so contention is spread out (269 ms, vs 416 ms for the single sum counter), but each atomic operation is still far more expensive than a plain `++`.

**4. "Atomic partials in adjacent slots" did not beat the single counter here.** That is **not** because false sharing is harmless: the dominant cost in that row is the atomic read-modify-write itself, which both rows pay. Section 22.7 isolates the pure false-sharing effect. (In earlier runs of this very row I saw 198 ms vs 339 ms; the VM is noisy. Do not over-interpret differences within 2× on a shared VM.)

**5. Per-thread results win by a huge margin: 6.5 ms vs 1081 ms for the sum, 6.2 vs 1506 ms for the histogram.** Each thread works on private data with ordinary fast instructions, touching shared memory **once** (the combine step). The speedup over serial is **1.86× on 2 cores** for the sum, i.e. close to ideal; for the histogram it was **1.55×** here, and varied from 1.1× to 1.9× in other runs because serial itself varied from 9.5 to 14.6 ms on this noisy VM.

### What the fast versions do right

```cpp
long long local = 0;                                   // a register, private to this thread
const std::uint8_t* in = d.data();
for (std::size_t i = lo; i < hi; ++i) local += in[i];
part[t] = local;                                       // ONE write per thread
```

and for the histogram:

```cpp
struct alignas(64) PrivateHist { long long bin[kBins]; };   // never shares a cache line with a neighbour
```

Two details that cost me real time while writing this lab, and are worth knowing:

- My first version stored the private histograms as `std::vector<std::vector<long long>>`. Two small heap blocks were allocated back to back, so **the end of one thread's histogram shared a cache line with the start of the next thread's.** A tiny amount of false sharing, but it held the histogram speedup down (about 1.1 to 1.3× instead of 1.5 to 1.9×) until I padded with `alignas(64)`.
- Using a raw pointer (`in`, `h`) inside the loop instead of `d[i]` and `h[...]` through `vector` objects let the compiler keep the base addresses in registers. (Writes through a `long long*` or a `uint8_t` can alias vector internals in the compiler's eyes, so it reloads them each iteration.)

### The pattern: partial results, then combine

```
          ┌── thread 0: private partial ──┐
 data ──► ├── thread 1: private partial ──┼──► combine (few values) ──► result
          └── thread 2: private partial ──┘
```

Work on private data in the hot loop; touch shared data rarely and in bulk. **This is the central idea of GPU reductions and histograms.**

### Verified

The lab compiles warning-free with `-Wall -Wextra` under GCC and Clang, passes ASan and UBSan, and with `--no-race` (which skips the deliberately racy rows) passes **ThreadSanitizer with zero warnings**.

---

## 22.10 The CUDA connection

All CUDA code below is **untested reference** (no `nvcc` here).

| CPU concept (this chapter) | CUDA counterpart |
|---|---|
| `std::thread`, `join` | kernel launch `<<<grid, block>>>`, then `cudaDeviceSynchronize()` / stream sync |
| data race on a shared counter | many threads writing one global address without atomics |
| `std::mutex` | essentially never used in kernels (a lock held by one of 10 000 threads is a performance catastrophe); use atomics or restructure |
| `std::atomic::fetch_add` | `atomicAdd` |
| `compare_exchange` | `atomicCAS`; CAS loops build `atomicMax` for floats, `atomicAdd` for doubles on old GPUs |
| `memory_order_*`, fences | `__threadfence()`, `__threadfence_block()`, `cuda::atomic` and `cuda::atomic_ref` with `memory_order` |
| barrier (wait for everyone) | `__syncthreads()` for a block; cooperative groups `grid.sync()` across the grid |
| false sharing | shared-memory bank conflicts; contended atomics on one cache line |
| per-thread partial results, then combine | **every** GPU reduction, scan and histogram |
| `thread_local` | local variables and registers (each CUDA thread has its own) |
| `std::future` | CUDA events and streams |

### The GPU histogram: same lesson, per-block privatization

The naive version hammers one global array with atomics (the CPU "atomic per bin" row). The standard fix gives **each block a private histogram in shared memory**, merges it into the global one once at the end:

```cpp
// untested reference
__global__ void hist_kernel(const unsigned char* in, unsigned int* global_hist, int n) {
    __shared__ unsigned int local[256];                              // private to this block
    for (int b = threadIdx.x; b < 256; b += blockDim.x) local[b] = 0;
    __syncthreads();                                                 // barrier: histogram zeroed

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)   // grid-stride loop
        atomicAdd(&local[in[i]], 1u);                                // fast: shared-memory atomics, contention only within the block
    __syncthreads();                                                 // barrier: block finished counting

    for (int b = threadIdx.x; b < 256; b += blockDim.x)
        atomicAdd(&global_hist[b], local[b]);                        // ONE global atomic per bin per block
}
```

Map it onto the lab: `local[]` is the private histogram of `hist_partial`; the final loop is the "merge" step; the number of global atomics falls from `n` to `256 * numBlocks`.

### The sum: partial results in registers and shared memory

```cpp
// untested reference
__global__ void sum_kernel(const float* in, float* out, int n) {
    __shared__ float s[256];                                          // assumes blockDim.x == 256
    float local = 0.0f;                                               // register: the thread's private partial
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        local += in[i];
    s[threadIdx.x] = local;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {     // tree reduction inside the block
        if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out, s[0]);                       // one atomic per block
}
```

Three levels of "private first, combine later": a register per thread, shared memory per block, one atomic per block into the global result. This is exactly `local` → `part[t]` → `total` of the CPU code, with one more level. Chapter 23 builds this tree reduction on the CPU first.

---

## 22.11 Hands-On Labs

Set up once:

```bash
mkdir -p ~/cpp-for-cuda/ch22/lab && cd ~/cpp-for-cuda/ch22
```

Always compile with `-pthread` (and `-std=c++20` for `std::jthread`).

### Lab 1 — Threads (20 min)

Type in `threads_basic.cpp`. Change `std::ref(squares)` to plain `squares` and read the compile error. Then start 8 threads instead of 4 and check that the sum is still right.

### Lab 2 — See the race (20 min)

Type in `races.cpp`. Run version 1 ten times and note the range of wrong answers. Then change `kThreads` to 1: what happens, and why? Compile with `-O2` after removing `volatile` and see what the compiler does to the loop (hint: the loss may change or even vanish; explain why that is *worse*, not better).

### Lab 3 — ThreadSanitizer (15 min)

```bash
g++ -std=c++17 -g -O1 -fsanitize=thread races.cpp -o races_tsan && ./races_tsan 2>&1 | head -30
g++ -std=c++17 -g -O1 -fsanitize=thread -DNO_RACE races.cpp -o races_tsan2 && ./races_tsan2
```

Read the report: which two lines does it name? Why are there two accesses? Then confirm the `-DNO_RACE` build is silent.

### Lab 4 — Deadlock and condition variables (30 min)

Type in `deadlock.cpp` and `cv_queue.cpp`. In `deadlock.cpp`, replace `scoped_lock(first, second)` with two nested `lock_guard`s and add a 100 ms sleep between them. Does it deadlock now? Then add a third consumer to `cv_queue.cpp` and check the total.

### Lab 5 — Atomics (30 min)

Type in `atomics.cpp`. Add `atomic_min` and use it to compute the minimum of a million numbers across 4 threads. Then add an `atomic_add_double` built on `std::atomic<std::uint64_t>`.

### Lab 6 — Memory order and false sharing (30 min)

Type in `memory_order.cpp` and `false_sharing.cpp`. Run the litmus test with `rounds = 1000000`. Does `relaxed` reorder more or less often? Change `alignas(64)` to `alignas(16)` in `Padded` and describe what happens to the timing, and why.

### Lab 7 ⭐ — Parallel sum and histogram benchmark (60 min)

```bash
cd ~/cpp-for-cuda/ch22/lab
g++ -std=c++17 -O2 -Wall -Wextra -pthread parallel_lab.cpp -o parallel_lab && ./parallel_lab
./parallel_lab 1 && ./parallel_lab 4 && ./parallel_lab 8            # thread-count sweep
```

Record the table for 1, 2 (your core count), 4 and 8 threads. Where does "per-thread partial" stop scaling? What happens to the mutex and atomic versions as threads increase? Then sanitize:

```bash
g++ -std=c++17 -g -O1 -fsanitize=address,undefined -pthread parallel_lab.cpp -o pl_asan && ./pl_asan --quick
g++ -std=c++17 -g -O1 -fsanitize=thread -pthread parallel_lab.cpp -o pl_tsan && ./pl_tsan --quick --no-race
```

(`--quick` uses a tiny input; `--no-race` skips the deliberately broken rows.) Then do Exercises 6, 7 and 9.

---

## 22.12 Common Pitfalls

| # | Pitfall | Fix |
|---|---|---|
| 1 | Destroying a joinable `std::thread` | `join()`, an RAII guard, or `std::jthread` (C++20) |
| 2 | Forgetting `-pthread` | link error or silent misbehavior; always compile with it |
| 3 | Passing a reference to a thread without `std::ref` | arguments are copied; use `std::ref` (and make sure the object outlives the thread) |
| 4 | `detach()` plus a reference to a local | the local can be destroyed first; avoid `detach` |
| 5 | Unsynchronized `x++` from several threads | atomic, mutex, or per-thread partials |
| 6 | Thinking `volatile` makes it thread-safe | it does not; use `std::atomic` |
| 7 | "My test passed, so there is no race" | races are undefined behavior and timing-dependent; **run ThreadSanitizer** |
| 8 | Calling `lock()`/`unlock()` by hand | `lock_guard` / `scoped_lock` (exception-safe) |
| 9 | Two mutexes taken in opposite orders | `std::scoped_lock(m1, m2)` or one global lock order |
| 10 | Waiting on a condition variable without a predicate | always `cv.wait(lock, predicate)`; spurious wakeups and lost notifies |
| 11 | Check-then-act on atomics (`if (x.load()...) x.fetch_sub(1)`) | one CAS loop or hold a mutex across both steps |
| 12 | Using a fine-grained lock or atomic on a hot variable | per-thread partial results, combine at the end |
| 13 | Per-thread counters packed into an array | accumulate locally, write once; or `alignas(64)` padding |
| 14 | Using `relaxed` because "it is faster" | only for counters read after `join`; default to `seq_cst` |
| 15 | `std::async` without `std::launch::async`, or ignoring the returned future | name the policy; keep and `get()` the future |
| 16 | Summing floats in parallel and expecting identical bits | order changes the result (Chapter 24); compare with a tolerance |
| 17 | Trusting a speedup measured on a noisy or oversubscribed machine | best-of-N, check the core count, repeat runs |
| 18 | More busy-waiting threads than cores | spin loops starve the thread you are waiting for (I hit this writing the litmus test: three spinning threads on two cores ran past a two-minute timeout); sleep or yield, or use a condition variable |

---

## 22.13 Exercises

### Easy

1. Why does `std::thread t(f, x);` work for `void f(int)` but silently modify a copy for `void f(int&)` if you forget `std::ref`?
2. How many times is `racy` modified in version 1 of `races.cpp` if all goes well (4 threads × 1 000 000)? Why did the program get a smaller total?
3. What does `x.fetch_add(5)` return when `x` was 10? What does `x.exchange(99)` return?
4. List two differences between `std::lock_guard` and `std::unique_lock`.

### Medium

5. Write a `ThreadPool`-free parallel `max_element` for a `std::vector<int>`: each of `T` threads finds the max of its chunk, then combine. Compare with `std::max_element` on 50 million elements.
6. In `parallel_lab.cpp`, add a seventh sum variant: **mutex per chunk** (each thread sums its chunk locally, then takes the lock **once** to add into the shared total). Where does it land in the table, and why is it almost identical to the per-thread version?
7. Add a variant of the histogram that uses **256 mutexes** (one per bin) instead of one. How much better than the single lock is it? Still far from per-thread partials: why?
8. Implement `atomic_min_float` using a CAS loop on the bit pattern. Test it against a serial min with random floats (careful with negatives: compare the *float values*, not the bits).

### Challenging

9. Add a `--threads` sweep to `parallel_lab` (1, 2, 4, 8) and plot speedup against thread count for the per-thread histogram, using the plotting idea from Chapter 21. Explain the curve above your core count.
10. Implement a **blocking queue with a maximum size** (producers block when full, consumers block when empty) using two condition variables. Test with 3 producers and 3 consumers and verify no item is lost or duplicated.
11. Implement a **two-level reduction** on the CPU that mirrors the CUDA `sum_kernel`: each thread accumulates privately, threads of a "block" (a group of 4) combine through a tiny tree with a barrier (`std::barrier`, C++20), and each block adds its result to the total with a single atomic. Compare it with the flat per-thread version.

---

## 22.14 Quiz

1. What is the difference between a data race and a race condition?
2. Why is a data race undefined behavior and not merely "a wrong answer"?
3. Why is `volatile int counter; counter++;` not thread-safe?
4. What happens if a `std::thread` object is destroyed while still joinable?
5. Why does `std::scoped_lock(a, b)` avoid the deadlock that two nested `lock_guard`s can cause?
6. Why must you wait on a condition variable with a predicate?
7. What does `compare_exchange` do when the comparison fails, and why does that make a CAS loop work?
8. What is the difference between `relaxed` and `release`/`acquire`?
9. Why can a memory-order bug stay hidden on x86?
10. What is false sharing, and what is the usual fix?
11. In the lab, why was "per-thread partial" hundreds of times faster than "mutex per element" even though they do the same arithmetic?
12. Why did the racy histogram report *all 256 bins* as wrong, not just a few?
13. What is the default launch policy problem with `std::async`?
14. Name the CUDA equivalents of `fetch_add`, `compare_exchange`, a barrier, and a memory fence.

<details><summary><b>Answers</b></summary>

1. A **data race** is a specific, formally defined situation: two threads access the same location, at least one writes, with no synchronization (undefined behavior). A **race condition** is any logic bug whose outcome depends on timing, even if every individual access is properly synchronized.
2. The standard says the program has no defined meaning. The compiler may assume races never occur, so it can cache values in registers, reorder, or delete code, and the symptoms can be anything from a slightly wrong sum to a crash, and may change between compilers or machines.
3. `counter++` is read, add, write: three steps. Another thread can interleave between them and one update is lost. `volatile` only forces each access to happen in memory; it makes no operation indivisible and gives no inter-thread ordering.
4. `std::terminate` is called and the program aborts.
5. It locks both mutexes using a deadlock-avoidance algorithm, so the order in which different threads name the mutexes does not matter. Two nested `lock_guard`s take them one at a time in the order written, so opposite orders can deadlock.
6. A thread can wake spuriously, and a notification can be sent before the thread begins waiting. The predicate is re-checked on every wakeup (and before sleeping), so the thread proceeds only when the condition is actually true.
7. On failure it does **not** store anything and it copies the value it actually found into `expected`. The loop then recomputes the new value from that fresh value and tries again, so an update is only applied if nobody changed the variable since it was read.
8. `relaxed` makes the single operation atomic but orders nothing else. A `release` store plus an `acquire` load that sees it additionally guarantees that everything written before the release is visible after the acquire.
9. x86 keeps loads in order with other loads and stores in order with other stores, so many reorderings never happen in hardware (only store-then-load reordering does). Code with too-weak orders therefore appears to work, and breaks on ARM, POWER, GPUs or after compiler reordering.
10. Two threads write different variables that share one cache line, so the line ping-pongs between cores. Fix: accumulate in a local variable and write once, or pad/align per-thread data to the cache line size (`alignas(64)`).
11. In the mutex version the threads spend almost all their time contending for the one lock (and sleeping/waking), so there is no real parallelism. In the per-thread version each thread runs plain fast instructions on its private data and shared memory is touched once.
12. Every bin is updated by both threads, and the lost updates are spread randomly across all bins, so every bin ends up slightly too low.
13. The default policy may defer the task and run it lazily on the calling thread when you call `get()`, which is not concurrent. Pass `std::launch::async` to force a new thread.
14. `atomicAdd`; `atomicCAS`; `__syncthreads()` (per block; `grid.sync()` for the whole grid with cooperative groups); `__threadfence()` (and its block and system variants).

</details>

---

## 22.15 Cheat Sheet

```
THREADS    std::thread t(f, args);  t.join();          // args are copied; std::ref(x) for references
           std::jthread (C++20): joins in its destructor.   Compile: g++ -pthread
RACE       data race = unsynchronized access, >=1 write  ->  UNDEFINED BEHAVIOR.   volatile does NOT fix it.
           find them with:  g++ -fsanitize=thread  (small input, separate build)

FOUR WAYS OUT   1) don't share (per-thread data, combine after join)    <- fastest
                2) mutex  3) atomic  4) immutable shared data

MUTEX      std::lock_guard<std::mutex> lk(m);          // RAII, never lock()/unlock() by hand
           std::scoped_lock lk(m1, m2);                // several locks, no deadlock
           std::unique_lock + cv.wait(lk, predicate);  // always a predicate

ATOMIC     fetch_add (returns OLD)  exchange  compare_exchange_weak/strong (updates 'expected' on failure)
           CAS loop:  T cur = a.load(); while (!a.compare_exchange_weak(cur, f(cur))) {}
           compound check-then-act is NOT atomic.   Float atomic add: order-dependent result.

ORDER      default seq_cst (safe).  relaxed: counters read after join.  release/acquire: "publish data, raise flag".
           x86 hides weak-order bugs; ARM/GPU do not.

FALSE SHARING   per-thread counters in one cache line -> 5-8x slower here.
           fix: accumulate in a local, write once;  or alignas(64).

ASYNC      std::async(std::launch::async, f, args) -> future;  get() re-throws exceptions.
           thread_local = one copy per thread.

PATTERN    private partial result per thread  ->  combine few values at the end   (every GPU reduction)
```

### Host → CUDA mapping

| CPU (this chapter) | CUDA |
|---|---|
| `std::thread` + `join` | kernel launch + `cudaDeviceSynchronize` |
| `fetch_add` | `atomicAdd` |
| `compare_exchange` | `atomicCAS` |
| barrier / waiting for all | `__syncthreads()`, cooperative groups |
| `memory_order_*`, fences | `__threadfence()` family, `cuda::atomic` |
| per-thread partial + combine | registers, then shared memory, then one atomic per block |
| false sharing | bank conflicts, contended atomics on one line |
| `thread_local` | local variables / registers |
| `std::future`, `promise` | streams and events |

**Next:** Chapter 23 — Parallel Patterns on the CPU ⭐
