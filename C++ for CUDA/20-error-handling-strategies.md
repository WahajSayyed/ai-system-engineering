# Chapter 20 — Error Handling Strategies

> **Part 2 — Modern C++ for CUDA Host and Device Code** · Prerequisites: Chapters 1–19 · Estimated time: 5–6 hours

CUDA programs fail in ways ordinary programs don't: an allocation fails because the GPU is full, a kernel launch is rejected for a bad configuration, or a kernel crashes **long after** you launched it, and the error appears on a completely unrelated line. This chapter teaches the C++ tools for handling errors (return codes, exceptions, `optional`, result types, assertions), then builds a small error-handling layer that mimics the CUDA runtime's real behaviour, including its asynchronous errors.

---

## Learning Objectives

After this chapter you can:

- Design an **error enum** and use **return codes** with `[[nodiscard]]` and a checking macro.
- Explain the **trade-offs of return codes vs exceptions**, with measured costs.
- Use `throw`, `try`/`catch`, **stack unwinding**, `noexcept`, and avoid the **slicing trap** (catch by reference).
- Write **exception-safe** code: the three guarantees (basic, strong, no-throw), RAII, copy-and-swap.
- Use **`std::optional`**, a hand-written **`Result<T, E>`** (C++17) and **`std::expected`** (C++23).
- Use **`assert`**, **`static_assert`**, **`NDEBUG`**, and write your own always-on `REQUIRE` and debug-only `DCHECK`.
- Choose **fail-fast vs recover**.
- Build an error layer: an enum, a throwing wrapper, an aborting macro, an RAII buffer, and a **launch checker** that handles **asynchronous, sticky** errors.
- Apply it all to CUDA: `cudaError_t`, `CUDA_CHECK`, `cudaGetLastError`, `cudaDeviceSynchronize`, and device-side `assert`.

All programs were compiled with `g++ 13.3` (`-std=c++17 -O2 -Wall -Wextra`; `expected23.cpp` uses `-std=c++23`) and run, and all are clean under ASan and UBSan. The lab also compiles and runs with `clang++`. Outputs are real. Sections that need `nvcc` are marked **untested reference**; the lab uses a **fake device** that reproduces the CUDA error model so you can practice without a GPU.

---

## 20.1 The problem

Every operation that can fail needs an answer to three questions:

1. **How is the failure reported?** (a return value, an exception, a flag)
2. **Who is responsible for noticing?** (the immediate caller, or something higher up)
3. **What happens to the resources already acquired?** (leak, or cleaned up)

C++ gives you several answers:

| Strategy | Failure travels as | Resources | Typical use |
|---|---|---|---|
| **Return code** (`enum`, `-1`, `nullptr`) | the return value | manual cleanup on each path | C APIs, the CUDA runtime |
| **Exception** | `throw` | automatic (RAII destructors run) | C++ libraries, constructors |
| **`optional<T>`** | "no value" | n/a | "not found" is not really an error |
| **`Result<T, E>` / `expected`** | a value-or-error object | n/a | expected failures that need a reason |
| **Assertion** | abort | n/a | **bugs** (violated assumptions), not run-time conditions |

The key distinction: **an error is something that can legitimately happen** (file missing, GPU out of memory); **a bug is something that must never happen** (index out of range in your own code). Handle errors; assert against bugs.

---

## 20.2 Return codes

```cpp
// return_codes.cpp — error handling with return codes: enum, [[nodiscard]], errno-style, checking macro
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// A C-style API: returns a status code, delivers its result through an OUT parameter (like cudaMalloc)
enum class Status { Ok = 0, InvalidArgument, OutOfMemory, NotFound };

const char* to_string(Status s) {
    switch (s) {
        case Status::Ok:              return "Ok";
        case Status::InvalidArgument: return "InvalidArgument";
        case Status::OutOfMemory:     return "OutOfMemory";
        case Status::NotFound:        return "NotFound";
    }
    return "Unknown";                                      // a value outside the enum
}

// [[nodiscard]]: the compiler warns if a caller ignores the returned status
[[nodiscard]] Status allocate_buffer(float** out, std::size_t n) {
    if (out == nullptr || n == 0) return Status::InvalidArgument;
    if (n > (1u << 20)) return Status::OutOfMemory;        // pretend limit: 1M floats
    *out = static_cast<float*>(std::malloc(n * sizeof(float)));
    return *out ? Status::Ok : Status::OutOfMemory;
}

// Without [[nodiscard]] it is easy to forget the check:
Status forgettable(int x) { return x < 0 ? Status::InvalidArgument : Status::Ok; }

// A checking macro: evaluate once, report where it failed, stop
#define CHECK_STATUS(expr)                                                        \
    do {                                                                          \
        Status s_ = (expr);                                                       \
        if (s_ != Status::Ok) {                                                   \
            std::fflush(stdout);                                                  \
            std::fprintf(stderr, "  [CHECK] %s failed: %s (%s:%d)\n", #expr, to_string(s_), __FILE__, __LINE__); \
            return s_;                                                            \
        }                                                                         \
    } while (0)

Status pipeline(std::size_t n) {
    float* a = nullptr;
    float* b = nullptr;
    CHECK_STATUS(allocate_buffer(&a, n));
    Status s = allocate_buffer(&b, n * 4);                 // may fail: we must free `a` ourselves!
    if (s != Status::Ok) {
        std::printf("  second allocation failed: %s; freeing the first one by hand\n", to_string(s));
        std::free(a);                                      // the cost of return codes: manual cleanup on every path
        return s;
    }
    std::free(b);
    std::free(a);
    return Status::Ok;
}

int main() {
    // ── checked use ──
    float* p = nullptr;
    Status s = allocate_buffer(&p, 1000);
    std::printf("allocate 1000 floats: %s\n", to_string(s));
    std::free(p);
    std::printf("allocate 0 floats   : %s\n", to_string(allocate_buffer(&p, 0)));
    std::printf("allocate 2M floats  : %s\n", to_string(allocate_buffer(&p, 2u << 20)));

    // ── a pipeline that fails in the middle ──
    std::printf("pipeline(1000)   -> %s\n", to_string(pipeline(1000)));
    std::printf("pipeline(300000) -> %s\n", to_string(pipeline(300000)));    // second buffer is 1.2M floats: too big
    std::printf("pipeline(0)      -> %s\n", to_string(pipeline(0)));

    // ── the errno convention of the C library ──
    errno = 0;
    char* end = nullptr;
    long v = std::strtol("12x", &end, 10);                 // parses "12", stops at 'x'
    std::printf("strtol(\"12x\")  -> %ld, unparsed rest = \"%s\"\n", v, end);
    errno = 0;
    std::strtol("99999999999999999999", &end, 10);         // too large for long
    std::printf("strtol(huge)   -> errno == ERANGE: %d (%s)\n", int(errno == ERANGE), std::strerror(errno));
    errno = 0;
    FILE* f = std::fopen("/no/such/file", "r");
    std::printf("fopen(missing) -> %s, errno = %d (%s)\n", f ? "FILE*" : "nullptr", errno, std::strerror(errno));

    // ── ignoring a status ──
    forgettable(-1);                                       // no warning: easy to miss
#ifdef TRY_IGNORE
    allocate_buffer(&p, 10);                               // warning: ignoring return value of 'Status allocate_buffer(...)' [-Wunused-result]
#endif
    std::printf("an unchecked call to forgettable(-1) compiled silently; the [[nodiscard]] one warns\n");
}
```

Output:

```
allocate 1000 floats: Ok
allocate 0 floats   : InvalidArgument
allocate 2M floats  : OutOfMemory
pipeline(1000)   -> Ok
  second allocation failed: OutOfMemory; freeing the first one by hand
pipeline(300000) -> OutOfMemory
  [CHECK] allocate_buffer(&a, n) failed: InvalidArgument (return_codes.cpp:45)
pipeline(0)      -> InvalidArgument
strtol("12x")  -> 12, unparsed rest = "x"
strtol(huge)   -> errno == ERANGE: 1 (Numerical result out of range)
fopen(missing) -> nullptr, errno = 2 (No such file or directory)
an unchecked call to forgettable(-1) compiled silently; the [[nodiscard]] one warns
```

### The pattern

This is exactly the shape of `cudaMalloc`: it **returns a status**, and delivers its real result through an **out-parameter** (`float** out`). An `enum class Status` lists the possibilities, and `to_string` turns the code into text.

### What to notice

- **`[[nodiscard]]`** makes ignoring the return value a warning:

```
-DTRY_IGNORE : warning: ignoring return value of 'Status allocate_buffer(float**, std::size_t)', declared with attribute 'nodiscard' [-Wunused-result]
```

  Without it, `forgettable(-1)` compiled with no warning at all. Put `[[nodiscard]]` on every function that returns a status. (CUDA's `cudaError_t` is a plain `enum`; as far as I know the runtime API is not marked `[[nodiscard]]`, so ignored CUDA calls compile silently. Check your toolkit version. That is why every CUDA project has a check macro.)
- **The checking macro** `CHECK_STATUS(expr)` evaluates `expr` **once**, reports the expression text (`#expr`), file and line, and returns the error. The macro wraps its body in `do { ... } while (0)` so it behaves like a single statement (Chapter 9).
- **The cost of return codes is manual cleanup.** In `pipeline(300000)`, the second allocation failed, and we had to `free(a)` by hand. With five resources and early returns, every path must remember every cleanup. That is the strongest argument for RAII (Chapter 12) and exceptions.
- **`errno` is global state** set by the C library (`ERANGE`, `ENOENT` = 2 here). Always reset it to `0` before the call and read it **immediately** afterwards.
- **A function can return only one thing.** The `float** out` out-parameter is clumsy; Section 20.5 shows result types that return value **or** error together.

---

## 20.3 Exceptions

```cpp
// exceptions.cpp — throw / catch, stack unwinding, catch by reference, noexcept, and the cost of a throw
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>

// A resource that announces its destruction: proof that unwinding runs destructors
struct Guard {
    const char* name;
    explicit Guard(const char* n) : name(n) { std::printf("    acquire %s\n", name); }
    ~Guard() { std::printf("    release %s\n", name); }
};

// Our own exception type: derive from a standard one so `what()` and catch-by-base work
struct DeviceError : std::runtime_error {
    int code;
    DeviceError(const std::string& msg, int c) : std::runtime_error(msg), code(c) {}
};

void level3(int x) {
    Guard g("level3 buffer");
    if (x < 0) throw DeviceError("negative size", 11);
    if (x == 0) throw std::invalid_argument("size is zero");
    std::printf("    level3 ok (x=%d)\n", x);
}
void level2(int x) { Guard g("level2 stream"); level3(x); std::printf("    level2 done\n"); }
void level1(int x) { Guard g("level1 context"); level2(x); std::printf("    level1 done\n"); }

int fast_return_code(int x) { return x < 0 ? -1 : x; }                         // the error path of a return code
int fast_throw(int x) { if (x < 0) throw std::runtime_error("neg"); return x; }  // the error path of an exception

#ifdef TRY_NOEXCEPT_VIOLATION
[[noreturn]] void no_throw_violation() noexcept {          // noexcept + throw = std::terminate
    throw std::runtime_error("this cannot escape a noexcept function");
}
#endif

int main() {
    std::printf("1. success path:\n");
    level1(5);

    std::printf("\n2. exception from the deepest level: destructors run in reverse order while unwinding\n");
    try {
        level1(-1);
        std::printf("    (never printed)\n");
    } catch (const DeviceError& e) {                       // catch by const REFERENCE
        std::printf("  caught DeviceError: \"%s\", code %d\n", e.what(), e.code);
    }

    std::printf("\n3. catch order matters: most specific first, base class last\n");
    try {
        level1(0);
    } catch (const DeviceError& e) {
        std::printf("  DeviceError handler (not used here): %s\n", e.what());
    } catch (const std::logic_error& e) {                  // invalid_argument derives from logic_error
        std::printf("  caught std::logic_error (really invalid_argument): \"%s\"\n", e.what());
    }

    std::printf("\n4. catch(...) and rethrow\n");
    try {
        try {
            level3(-2);
        } catch (...) {
            std::printf("  inner: cleaning up, then rethrowing with `throw;`\n");
            throw;                                         // rethrow the SAME exception object
        }
    } catch (const std::exception& e) {
        std::printf("  outer: %s\n", e.what());
    }

    std::printf("\n5. the slicing trap: catching a derived exception BY VALUE as its base\n");
    try {
        throw DeviceError("device lost", 99);
    } catch (std::runtime_error e) {                       // by value: copies only the base part! (code is lost)
        std::printf("  caught by value: what() = \"%s\" (the DeviceError::code member is sliced off)\n", e.what());
    }

    std::printf("\n6. cost of the success path vs the error path (3 000 000 calls each)\n");
    const int N = 3000000, M = 100000;
    volatile int sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < N; ++i) sink = fast_return_code(i);                    // success path of a return code
    auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < N; ++i) sink = fast_throw(i);                          // success path of a function that CAN throw
    auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < M; ++i) sink = fast_return_code(-1);                   // error path, return code
    auto t3 = std::chrono::steady_clock::now();
    for (int i = 0; i < M; ++i) { try { sink = fast_throw(-1); } catch (const std::exception&) { sink = -1; } }   // error path, exception
    auto t4 = std::chrono::steady_clock::now();
    auto ns = [](auto a, auto b) { return std::chrono::duration<double, std::nano>(b - a).count(); };
    std::printf("  success path, return code : %7.2f ns per call\n", ns(t0, t1) / N);
    std::printf("  success path, can throw   : %7.2f ns per call  (the possibility of throwing is ~free)\n", ns(t1, t2) / N);
    std::printf("  error path, return code   : %7.2f ns per call\n", ns(t2, t3) / M);
    std::printf("  error path, throw + catch : %7.0f ns per call  (about a microsecond)\n", ns(t3, t4) / M);
    (void)sink;

#ifdef TRY_NOEXCEPT_VIOLATION
    std::printf("\n7. throwing out of a noexcept function\n");
    no_throw_violation();
#endif
}
```

Output:

```
1. success path:
    acquire level1 context
    acquire level2 stream
    acquire level3 buffer
    level3 ok (x=5)
    release level3 buffer
    level2 done
    release level2 stream
    level1 done
    release level1 context

2. exception from the deepest level: destructors run in reverse order while unwinding
    acquire level1 context
    acquire level2 stream
    acquire level3 buffer
    release level3 buffer
    release level2 stream
    release level1 context
  caught DeviceError: "negative size", code 11

3. catch order matters: most specific first, base class last
    acquire level1 context
    acquire level2 stream
    acquire level3 buffer
    release level3 buffer
    release level2 stream
    release level1 context
  caught std::logic_error (really invalid_argument): "size is zero"

4. catch(...) and rethrow
    acquire level3 buffer
    release level3 buffer
  inner: cleaning up, then rethrowing with `throw;`
  outer: negative size

5. the slicing trap: catching a derived exception BY VALUE as its base
  caught by value: what() = "device lost" (the DeviceError::code member is sliced off)

6. cost of the success path vs the error path (3 000 000 calls each)
  success path, return code :    0.27 ns per call
  success path, can throw   :    0.26 ns per call  (the possibility of throwing is ~free)
  error path, return code   :    0.26 ns per call
  error path, throw + catch :     935 ns per call  (about a microsecond)
```

### How exceptions work

`throw expr;` creates an exception object and **unwinds the stack**: execution leaves the current function, then its caller, and so on, until a matching `catch` is found. On the way out, **every local object's destructor runs**, in reverse order of construction. Section 2 of the output is the proof: when `level3` threw, the three `Guard` objects released `level3 buffer`, `level2 stream`, `level1 context` with no code in `level2` or `level1` doing anything about the error.

That is the big advantage over return codes: **the intermediate functions did not have to check anything**, and nothing leaked.

### Rules

| Rule | Why |
|---|---|
| **Throw by value, catch by `const&`** | by reference avoids copies and **slicing** |
| Derive your exceptions from `std::exception` (usually `std::runtime_error`) | `what()` works and `catch (const std::exception&)` catches everything standard |
| Order `catch` clauses **from most to least specific** | the first match wins: `invalid_argument` derives from `logic_error`, so a `logic_error` handler caught it |
| `throw;` (no operand) rethrows the **same** object | `throw e;` would copy and slice |
| Use `catch (...)` only to clean up and rethrow, or at the top of `main` | it hides what happened |
| Never let an exception escape a **destructor** or a `noexcept` function | the program calls `std::terminate` |

**The slicing trap (section 5):** `catch (std::runtime_error e)` takes the exception **by value**; only the `runtime_error` part is copied, so `DeviceError::code` is lost. GCC even warns: `catching polymorphic type 'class std::runtime_error' by value [-Wcatch-value=]`. Always catch by `const&`.

### What does an exception cost?

Section 6 measured four cases. Be careful reading them: the cheap functions were inlined, so `0.26 ns` is basically the loop itself. The points that hold:

- **No-throw path: free.** A function that *can* throw ran in the same time as one that cannot. Modern compilers use "zero-cost" tables: no instructions are executed on the success path.
- **Throw path: slow.** A throw + catch took about **935 ns**, roughly a microsecond. That is thousands of times the cost of a branch.

So exceptions are excellent for **rare** failures and a poor control-flow mechanism for **common** ones (like "end of input"). Don't use them in a hot loop, and never in code that will run on the GPU (they are not supported there at all).

### `noexcept`

`noexcept` promises a function never throws. If it does anyway the runtime calls `std::terminate`:

```
-DTRY_NOEXCEPT_VIOLATION :
warning: 'throw' will always call 'terminate' [-Wterminate]
terminate called after throwing an instance of 'std::runtime_error'
  what():  this cannot escape a noexcept function
```

Destructors are `noexcept` by default (since C++11). `noexcept` also affects performance: `std::vector` only **moves** its elements during reallocation if the move constructor is `noexcept` (see Section 20.4).

> 🎯 **CUDA alert.** **Exceptions cannot be thrown or caught in device code.** `nvcc` rejects a `throw` or `try` in a `__global__` or `__device__` function. In host code they work normally: the CUDA runtime itself returns codes and never throws, but **Thrust throws** `thrust::system_error` when a device operation fails.

---

## 20.4 Exception safety

If a function throws, what state is the program left in? There are three standard answers, called **guarantees**:

| Guarantee | Promise | Example |
|---|---|---|
| **No-throw** | never throws | `swap`, destructors, move operations marked `noexcept` |
| **Strong** | if it throws, **nothing changed** (commit-or-rollback) | copy-and-swap assignment, `vector::push_back` |
| **Basic** | if it throws, **no leaks, invariants still hold**, but the state may have changed | most mutating operations |

```cpp
// exception_safety.cpp — what happens to resources when something throws, and the three guarantees
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

// A fake allocator that fails on demand, so we can test the failure path deterministically
static int g_alloc_budget = 1000;                           // how many more allocations succeed
float* checked_alloc(std::size_t n) {
    if (g_alloc_budget-- <= 0) throw std::bad_alloc();
    return new float[n]();
}

// ── 1. A leaky class: two raw pointers acquired in the constructor ──
struct LeakyPair {
    float* a;
    float* b;
    explicit LeakyPair(std::size_t n) {
        a = checked_alloc(n);                               // succeeds
        b = checked_alloc(n);                               // throws → the constructor never finishes, ~LeakyPair never runs, `a` leaks
    }
    ~LeakyPair() { delete[] a; delete[] b; }
};

// ── 2. The RAII fix: members clean up after themselves ──
struct SafePair {
    std::unique_ptr<float[]> a, b;
    explicit SafePair(std::size_t n) : a(checked_alloc(n)), b(checked_alloc(n)) {}   // if `b` throws, `a` is destroyed automatically
};

// ── 3. Assignment: basic vs strong guarantee ──
class Buffer {
    float* data_ = nullptr;
    std::size_t n_ = 0;
public:
    explicit Buffer(std::size_t n, float v) : data_(checked_alloc(n)), n_(n) { for (std::size_t i = 0; i < n; ++i) data_[i] = v; }
    Buffer(const Buffer& o) : data_(checked_alloc(o.n_)), n_(o.n_) { std::memcpy(data_, o.data_, n_ * sizeof(float)); }
    ~Buffer() { delete[] data_; }
    std::size_t size() const { return n_; }
    float first() const { return data_ ? data_[0] : -1.0f; }
    void swap(Buffer& o) noexcept { std::swap(data_, o.data_); std::swap(n_, o.n_); }

    // BAD: releases the old data BEFORE the new allocation can fail → on failure the object is left empty (and n_ lies)
    Buffer& assign_naive(const Buffer& o) {
        delete[] data_; data_ = nullptr; n_ = 0;            // old state destroyed
        data_ = checked_alloc(o.n_);                        // may throw: object stays empty
        n_ = o.n_;
        std::memcpy(data_, o.data_, n_ * sizeof(float));
        return *this;
    }
    // GOOD (strong guarantee): do everything that can fail on a COPY, then commit with a noexcept swap
    Buffer& operator=(const Buffer& o) {
        Buffer tmp(o);                                      // may throw: *this is untouched
        swap(tmp);                                          // cannot throw: commit
        return *this;                                       // tmp's destructor releases the old data
    }
};

// ── 4. vector growth: move if it cannot throw, otherwise COPY (to keep the strong guarantee) ──
struct MoveMayThrow {
    static inline int copies = 0, moves = 0;
    MoveMayThrow() = default;
    MoveMayThrow(const MoveMayThrow&) { ++copies; }
    MoveMayThrow(MoveMayThrow&&) { ++moves; }               // NOT noexcept
};
struct MoveNoexcept {
    static inline int copies = 0, moves = 0;
    MoveNoexcept() = default;
    MoveNoexcept(const MoveNoexcept&) { ++copies; }
    MoveNoexcept(MoveNoexcept&&) noexcept { ++moves; }
};
template <typename T>
void grow(const char* label) {
    T::copies = T::moves = 0;
    std::vector<T> v;
    for (int i = 0; i < 100; ++i) v.emplace_back();
    std::printf("  %-26s: %3d copies, %3d moves during 100 emplace_backs\n", label, T::copies, T::moves);
}

// ── 5. a destructor that throws ──
#ifdef TRY_THROW_IN_DTOR
struct BadDtor { ~BadDtor() { throw std::runtime_error("from destructor"); } };
#endif

int main() {
    std::printf("1. raw pointers: constructor throws halfway\n");
    g_alloc_budget = 1;                                     // first allocation OK, second throws
    try {
#ifdef TRY_LEAK
        LeakyPair p(100);
        (void)p;
#else
        std::printf("   (LeakyPair is only run with -DTRY_LEAK; see the sanitizer output in the text)\n");
        throw std::bad_alloc();
#endif
    } catch (const std::bad_alloc&) { std::printf("   caught bad_alloc\n"); }

    std::printf("\n2. unique_ptr members: same failure, no leak\n");
    g_alloc_budget = 1;
    try { SafePair p(100); (void)p; }
    catch (const std::bad_alloc&) { std::printf("   caught bad_alloc; `a` was released by its unique_ptr\n"); }

    std::printf("\n3. assignment when the allocation fails\n");
    g_alloc_budget = 1000;
    Buffer src(8, 7.0f), dst1(4, 1.0f), dst2(4, 1.0f);
    g_alloc_budget = 0;                                     // every further allocation fails
    try { dst1.assign_naive(src); } catch (const std::bad_alloc&) {}
    std::printf("   naive assign failed  : dst1 now has size %zu, first = %g   (state destroyed; size and data lost)\n", dst1.size(), dst1.first());
    try { dst2 = src; } catch (const std::bad_alloc&) {}
    std::printf("   copy-and-swap failed : dst2 still has size %zu, first = %g   (strong guarantee: as if nothing happened)\n", dst2.size(), dst2.first());
    g_alloc_budget = 1000;

    std::printf("\n4. std::vector reallocation and noexcept moves\n");
    grow<MoveMayThrow>("move may throw");
    grow<MoveNoexcept>("move is noexcept");

#ifdef TRY_THROW_IN_DTOR
    std::printf("\n5. destructor throws\n");
    { BadDtor b; }
#endif
}
```

Output (default build):

```
1. raw pointers: constructor throws halfway
   (LeakyPair is only run with -DTRY_LEAK; see the sanitizer output in the text)
   caught bad_alloc

2. unique_ptr members: same failure, no leak
   caught bad_alloc; `a` was released by its unique_ptr

3. assignment when the allocation fails
   naive assign failed  : dst1 now has size 0, first = -1   (state destroyed; size and data lost)
   copy-and-swap failed : dst2 still has size 4, first = 1   (strong guarantee: as if nothing happened)

4. std::vector reallocation and noexcept moves
  move may throw            : 127 copies,   0 moves during 100 emplace_backs
  move is noexcept          :   0 copies, 127 moves during 100 emplace_backs
```

### 1. The leak (raw pointers)

`LeakyPair`'s constructor allocates `a`, then `b`. If the second allocation throws, the constructor **never completes**, so the destructor never runs, and `a` leaks. With `-fsanitize=address -DTRY_LEAK`:

```
ERROR: LeakSanitizer: detected memory leaks
Direct leak of 400 byte(s) in 1 object(s) allocated from:
    #1 ... in checked_alloc(unsigned long) exception_safety.cpp:13
    #2 ... in LeakyPair::LeakyPair(unsigned long) exception_safety.cpp:21
SUMMARY: AddressSanitizer: 400 byte(s) leaked in 1 allocation(s).
```

### 2. The fix: RAII members

`SafePair` holds `unique_ptr<float[]>` members. When `b`'s initialization throws, `a` is already a fully constructed member, so **its destructor runs** and frees the memory. The rule: **one resource per RAII object; a constructor that acquires several resources should acquire each through a member that cleans up itself.**

### 3. Basic vs strong guarantee

- `assign_naive` deletes the old data **first**, then allocates the new. When the allocation fails, the object is left **empty** (`size 0`, `first = -1`): the old state is gone and the new one never arrived. That violates even the strong guarantee, and with other mistakes could violate the basic one.
- `operator=` uses **copy-and-swap**: (1) make a copy `tmp` (this is the step that can throw, and `*this` is untouched so far), (2) `swap` with it (a `noexcept` commit), (3) let `tmp`'s destructor release the old data. When the allocation failed, `dst2` still had `size 4` and `first = 1`: **as if nothing had happened.**

**The recipe for a strong guarantee:** do all the work that can fail on a temporary, then commit with operations that cannot throw.

### 4. `vector` growth and `noexcept` moves (Chapter 13 revisited)

When a `vector` reallocates, it prefers to **move** elements into the new buffer, but only if the move constructor is `noexcept`. If a move could throw halfway through, the old buffer would be half-emptied and the strong guarantee lost, so the vector **copies** instead. The output shows 100 `emplace_back`s caused **127 copies** and 0 moves for the throwing-move type, and **127 moves** and 0 copies for the `noexcept` type (127 = 1 + 2 + 4 + … + 64). **Mark your move constructors and move assignments `noexcept`.**

### 5. Destructors must not throw

A destructor that throws while the program is already unwinding another exception would leave two active exceptions. So destructors are `noexcept` by default, and throwing from one calls `std::terminate`:

```
-DTRY_THROW_IN_DTOR :
warning: 'throw' will always call 'terminate' [-Wterminate]
terminate called after throwing an instance of 'std::runtime_error'
  what():  from destructor
```

If cleanup can fail (a `cudaFree` can return an error), **log it** and carry on. The lab does exactly that.

### Rules of thumb

1. Use RAII for **every** resource (Chapter 12): memory, files, CUDA allocations, streams, events.
2. Mark `swap`, moves and destructors `noexcept`.
3. Do the risky work first, on temporaries; commit with `noexcept` operations.
4. Never rely on a half-finished state after a failure: either roll back or leave the object valid but unspecified.

---

## 20.5 `optional`, `Result` and `expected`

Sometimes "no value" is **not an error** (a search found nothing), and sometimes an error is **expected and common** (a parse of user input) and you want the *reason* without exceptions.

```cpp
// result_types.cpp — std::optional and a hand-written Result<T, E> for C++17
#include <cstdio>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

enum class Err { None, NotFound, BadFormat, OutOfRange };
const char* to_string(Err e) {
    switch (e) { case Err::None: return "None"; case Err::NotFound: return "NotFound";
                 case Err::BadFormat: return "BadFormat"; case Err::OutOfRange: return "OutOfRange"; }
    return "?";
}

// ── 1. std::optional<T>: "a value, or nothing". No reason WHY there is nothing. ──
std::optional<int> find_index(const std::vector<int>& v, int x) {
    for (std::size_t i = 0; i < v.size(); ++i) if (v[i] == x) return int(i);
    return std::nullopt;
}

// ── 2. A minimal Result<T, E> for C++17: a value OR an error, never both ──
template <typename T, typename E>
class Result {
    std::variant<T, E> v_;
public:
    Result(T value) : v_(std::move(value)) {}                       // implicit: `return 42;`
    Result(E error) : v_(std::move(error)) {}                       // implicit: `return Err::NotFound;`
    bool ok() const { return v_.index() == 0; }
    explicit operator bool() const { return ok(); }
    const T& value() const { return std::get<0>(v_); }              // throws std::bad_variant_access if it holds an error
    const E& error() const { return std::get<1>(v_); }
    T value_or(T fallback) const { return ok() ? value() : fallback; }
};

Result<int, Err> parse_positive(const std::string& s) {
    if (s.empty()) return Err::BadFormat;
    int v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return Err::BadFormat;
        v = v * 10 + (c - '0');
        if (v > 1000000) return Err::OutOfRange;
    }
    return v;
}

// Chain two fallible steps by hand (without exceptions, every step needs its own check)
Result<int, Err> parse_sum(const std::string& a, const std::string& b) {
    auto x = parse_positive(a);
    if (!x) return x.error();                                       // propagate the error
    auto y = parse_positive(b);
    if (!y) return y.error();
    return x.value() + y.value();
}

int main() {
    // optional
    std::vector<int> v{4, 8, 15, 16, 23, 42};
    auto hit = find_index(v, 15), miss = find_index(v, 99);
    std::printf("find_index(15): %s", hit ? "found" : "nothing");
    if (hit) std::printf(" at %d", *hit);
    std::printf("\nfind_index(99): %s, value_or(-1) = %d\n", miss ? "found" : "nothing", miss.value_or(-1));
#ifdef TRY_BAD_OPTIONAL
    std::printf("%d\n", miss.value());                             // throws std::bad_optional_access
#endif

    // Result
    for (const char* s : {"123", "", "12a", "99999999"}) {
        auto r = parse_positive(s);
        if (r) std::printf("parse_positive(\"%s\") -> %d\n", s, r.value());
        else   std::printf("parse_positive(\"%s\") -> error %s\n", s, to_string(r.error()));
    }
    auto ok = parse_sum("40", "2"), bad = parse_sum("40", "x");
    std::printf("parse_sum(40, 2) -> %d;  parse_sum(40, x) -> %s\n", ok.value(), to_string(bad.error()));
    std::printf("a Result<int, Err> is %zu bytes (a variant: the value and the error SHARE storage)\n", sizeof(Result<int, Err>));
}
```

Output:

```
find_index(15): found at 2
find_index(99): nothing, value_or(-1) = -1
parse_positive("123") -> 123
parse_positive("") -> error BadFormat
parse_positive("12a") -> error BadFormat
parse_positive("99999999") -> error OutOfRange
parse_sum(40, 2) -> 42;  parse_sum(40, x) -> BadFormat
a Result<int, Err> is 8 bytes (a variant: the value and the error SHARE storage)
```

### `std::optional<T>`: a value or nothing

`find_index` returns `optional<int>`: `std::nullopt` means "not found". Use `if (hit)` to test, `*hit` to read, `value_or(fallback)` for a default. It tells you **nothing about why** there is no value. Calling `.value()` on an empty optional throws:

```
-DTRY_BAD_OPTIONAL :
terminate called after throwing an instance of 'std::bad_optional_access'
  what():  bad optional access
```

(`*opt` on an empty optional is **undefined behavior**, not an exception. `.value()` checks.)

### `Result<T, E>`: a value *or an error code*

The hand-written `Result` is a thin wrapper around `std::variant<T, E>`. A function that can fail returns it, so there is no out-parameter and **no way to ignore the error without noticing**: you must ask `ok()` before reading `value()`. `sizeof(Result<int, Err>)` is 8 bytes: the value and the error **share** storage. Errors propagate by hand:

```cpp
auto x = parse_positive(a);
if (!x) return x.error();       // propagate
```

This is more explicit than exceptions, with no hidden control flow and no throw cost, which is why large GPU codebases like it.

### `std::expected<T, E>` (C++23)

C++23 standardizes the same idea:

```cpp
// expected23.cpp — std::expected<T, E> (C++23): the standard "value or error". Compile with -std=c++23.
#include <cstdio>
#include <expected>
#include <string>

enum class Err { BadFormat, OutOfRange };
const char* to_string(Err e) { return e == Err::BadFormat ? "BadFormat" : "OutOfRange"; }

std::expected<int, Err> parse_positive(const std::string& s) {
    if (s.empty()) return std::unexpected(Err::BadFormat);          // an error is built with std::unexpected
    int v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return std::unexpected(Err::BadFormat);
        v = v * 10 + (c - '0');
        if (v > 1000000) return std::unexpected(Err::OutOfRange);
    }
    return v;                                                       // a value converts implicitly
}

int main() {
    auto a = parse_positive("123");
    auto b = parse_positive("12a");
    std::printf("parse(\"123\") -> has_value=%d value=%d\n", int(a.has_value()), *a);
    std::printf("parse(\"12a\") -> has_value=%d error=%s, value_or(-1) = %d\n", int(b.has_value()), to_string(b.error()), b.value_or(-1));

    // Monadic chaining (C++23): and_then runs only on success, transform maps the value, or_else handles the error
    auto doubled = parse_positive("21").transform([](int x) { return 2 * x; });
    std::printf("parse(\"21\").transform(x*2) -> %d\n", *doubled);
    auto chained = parse_positive("x").and_then([](int x) { return parse_positive(std::to_string(x + 1)); });
    std::printf("parse(\"x\").and_then(...)   -> error %s (the second step never ran)\n", to_string(chained.error()));
}
```

Compile with `g++ -std=c++23`. Output:

```
parse("123") -> has_value=1 value=123
parse("12a") -> has_value=0 error=BadFormat, value_or(-1) = -1
parse("21").transform(x*2) -> 42
parse("x").and_then(...)   -> error BadFormat (the second step never ran)
```

An error is built with `std::unexpected(Err::BadFormat)`. The **monadic** members chain steps without repeated `if`s: `transform` maps the value on success, `and_then` runs the next fallible step only if the previous succeeded, `or_else` handles the error. (GCC 12+ and recent MSVC/Clang support `<expected>`; older toolchains and `nvcc` host compilers in C++17 mode will need the hand-written version.)

### Which one when?

| Situation | Use |
|---|---|
| "Maybe there is a value" (search, optional config) | `std::optional` |
| An **expected** failure with a reason, in non-exceptional code | `Result` / `std::expected` |
| A **rare, unrecoverable-here** failure; a constructor failing | exception |
| A C API (CUDA runtime) | return code, wrapped as soon as possible (Section 20.8) |
| A **bug** | assertion |

---

## 20.6 Assertions

```cpp
// assertions.cpp — assert, NDEBUG, static_assert, and your own always-on / debug-only checks
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

// ── your own macros ──
// REQUIRE: always on (Debug AND Release). For conditions whose violation means the result is garbage.
#define REQUIRE(cond, msg)                                                                   \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "REQUIRE failed: %s -- %s (%s:%d)\n", #cond, msg, __FILE__, __LINE__); \
            std::abort();                                                                    \
        }                                                                                    \
    } while (0)

// DCHECK: debug-only, disappears with -DNDEBUG (like assert). For internal invariants that are expensive to check.
#ifdef NDEBUG
#define DCHECK(cond) ((void)0)
#else
#define DCHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "DCHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); std::abort(); } } while (0)
#endif

static_assert(sizeof(float) == 4, "this code assumes 32-bit floats");              // checked at COMPILE time, always

float safe_get(const std::vector<float>& v, std::size_t i) {
    assert(i < v.size() && "index out of range");                                  // `&& "text"` puts a message into the failure output
    return v[i];
}

int main() {
#ifdef NDEBUG
    std::printf("build: NDEBUG defined (Release): assert() and DCHECK() compile to nothing\n");
#else
    std::printf("build: NDEBUG not defined (Debug): assert() and DCHECK() are active\n");
#endif

    std::vector<float> v{1, 2, 3};
    std::printf("safe_get(v, 1) = %g\n", safe_get(v, 1));

    // ── the side-effect trap: code inside assert() vanishes in Release ──
    int counter = 0;
    assert(++counter > 0);                                                         // BUG: the increment only happens in Debug builds
    std::printf("after assert(++counter > 0): counter = %d  (%s)\n", counter, counter == 1 ? "Debug: the side effect ran" : "Release: the side effect vanished");

    // ── cost of a check: always-on REQUIRE in a hot loop (it is a single predictable branch) ──
    long long sum = 0;
    for (int i = 0; i < 1000; ++i) { REQUIRE(i >= 0, "negative index"); sum += i; }
    std::printf("1000 REQUIREs passed, sum = %lld\n", sum);

#ifdef TRY_ASSERT
    std::printf("about to index out of range...\n");
    std::printf("%g\n", safe_get(v, 7));
#endif
#ifdef TRY_REQUIRE
    REQUIRE(v.size() == 5, "expected exactly five elements");
#endif
#ifdef TRY_DCHECK
    DCHECK(v.size() == 5);
#endif
#ifdef TRY_STATIC
    static_assert(sizeof(double) == 4, "no way");                                  // compile error
#endif
}
```

Default (Debug) build, `g++ -O0`:

```
build: NDEBUG not defined (Debug): assert() and DCHECK() are active
safe_get(v, 1) = 2
after assert(++counter > 0): counter = 1  (Debug: the side effect ran)
1000 REQUIREs passed, sum = 499500
```

Release build, `g++ -O2 -DNDEBUG`:

```
build: NDEBUG defined (Release): assert() and DCHECK() compile to nothing
safe_get(v, 1) = 2
after assert(++counter > 0): counter = 0  (Release: the side effect vanished)
1000 REQUIREs passed, sum = 499500
```

### The three kinds of check

| Check | When it runs | On failure | Use for |
|---|---|---|---|
| `static_assert(cond, "msg")` | **compile time**, always | compile error | sizes, template arguments, layout assumptions (Chapter 17) |
| `assert(cond)` | run time, **Debug only** (removed by `-DNDEBUG`) | prints expression, file, line; `abort()` | internal invariants, preconditions in your own code |
| your `REQUIRE(cond, msg)` | run time, **always** | prints, `abort()` | conditions whose violation makes the result garbage, even in Release |
| your `DCHECK(cond)` | Debug only | prints, `abort()` | expensive invariant checks |

### What a failing check looks like

```
-DTRY_ASSERT (Debug):
a3: assertions.cpp:27: float safe_get(const std::vector<float>&, std::size_t): Assertion `i < v.size() && "index out of range"' failed.

-DTRY_REQUIRE (even with -O2 -DNDEBUG):
REQUIRE failed: v.size() == 5 -- expected exactly five elements (assertions.cpp:56)

-DTRY_DCHECK (Debug):
DCHECK failed: v.size() == 5 (assertions.cpp:59)

-DTRY_STATIC:
error: static assertion failed: no way
```

`assert(cond && "message")` is the standard trick for putting text into the failure output: a string literal is always true.

### The two traps

1. **Side effects inside `assert`.** `assert(++counter > 0)` increments `counter` in Debug (`counter = 1`) but **not** in Release (`counter = 0`). The code behaves differently in the two builds. Never put anything with a side effect inside an assert.
2. **Release builds silently skip the check.** The same out-of-range read with `-O2 -DNDEBUG` **printed `0`** and carried on (undefined behavior: it read past the vector). Compile with `-D_GLIBCXX_ASSERTIONS` to keep the standard library's bounds checks in Release builds (they are cheap):

```
-O2 -DNDEBUG -D_GLIBCXX_ASSERTIONS -DTRY_ASSERT :
/usr/include/c++/13/bits/stl_vector.h:1147: ... operator[](size_type) const ...: Assertion '__n < this->size()' failed.
```

### Assertion or error handling?

- **Assertion**: "this can only happen if *my code* is wrong". Wrong index passed between two of your own functions; an impossible `switch` case.
- **Error handling**: "this can happen even if my code is right". A file missing; the GPU is full; the user typed `-5`.

If the check guards **external input**, use error handling, because assertions disappear in Release builds.

> 🎯 **CUDA alert.** `assert()` **works inside kernels**. When it fails, the kernel stops and the next synchronizing call reports `cudaErrorAssert` (710). It is removed by `NDEBUG` as usual. Device-side asserts cost registers and divergence, so many projects keep them in Debug builds only; `static_assert` is free and works everywhere.

---

## 20.7 Fail-fast or recover?

| | Fail-fast (abort with a clear message) | Recover (handle and continue) |
|---|---|---|
| Good for | tools, tests, benchmarks, research code, **violated invariants**, **a poisoned CUDA context** | servers, UIs, libraries used by others, batch jobs where one item may fail |
| Cost | the process ends | every layer must restore a valid state (exception safety!) |
| Danger | losing hours of work, a library that kills its host | continuing with corrupt state |

A good default:

1. **Library code** reports errors to its caller (exception or result), never calls `exit` or `abort`.
2. **Applications** and **tests** decide: catch at `main`, print, return non-zero.
3. **Violated internal invariants** abort immediately: continuing past a bug makes things worse.
4. After a **sticky CUDA error** (`cudaErrorIllegalAddress`, `cudaErrorAssert`) the GPU context is corrupted: **no recovery is possible in-process**. Print a clear message and exit (or restart the process).

---

## 20.8 Lab ⭐ — an error-handling layer for a CUDA-style API

Goal: wrap an API with CUDA's error behaviour in a C++ layer made of:

- an **error enum** and name function;
- a **throwing** macro for library code and a **fail-fast** macro for tools;
- a **`DeviceException`** carrying the code and the failing expression and location;
- a **launch checker** that handles synchronous and asynchronous errors;
- an **RAII `DeviceBuffer`** whose constructor throws on failure and whose destructor never throws.

There is no GPU here, so `fake_device.h` reproduces the three behaviours that surprise newcomers to the real runtime:

1. API calls return an error code.
2. **A kernel launch returns nothing**: a bad *configuration* is recorded and read by `get_last_error()` (which **clears** it).
3. **Errors inside a running kernel are asynchronous and sticky**: they surface at a *later* synchronizing call, and then every further call fails.

`lab/fake_device.h`:

```cpp
// fake_device.h — a tiny fake of the CUDA runtime's ERROR MODEL (no GPU involved).
// It reproduces the three behaviours that surprise newcomers:
//   1. API calls return an error code (like cudaError_t).
//   2. A kernel launch returns immediately: bad launch CONFIGURATIONS are reported by get_last_error().
//   3. Errors inside a running kernel are ASYNCHRONOUS: they surface at a LATER call (a synchronising one), and are STICKY.
#pragma once
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <vector>

namespace dev {

enum class Error {                                            // numeric values mirror the CUDA runtime's
    Success = 0,
    InvalidValue = 1,
    MemoryAllocation = 2,
    InvalidConfiguration = 9,
    IllegalAddress = 700,
};

inline const char* name(Error e) {
    switch (e) {
        case Error::Success:              return "Success";
        case Error::InvalidValue:         return "InvalidValue";
        case Error::MemoryAllocation:     return "MemoryAllocation";
        case Error::InvalidConfiguration: return "InvalidConfiguration";
        case Error::IllegalAddress:       return "IllegalAddress";
    }
    return "Unknown";
}

constexpr std::size_t kCapacity = 1 << 20;                    // 1 MiB of fake device memory
constexpr unsigned kMaxThreadsPerBlock = 1024;

struct State {
    std::size_t used = 0;
    Error last = Error::Success;                              // cleared when read: "the last launch/config error"
    Error sticky = Error::Success;                            // an execution error: stays until the "context" is reset
    std::vector<std::function<Error()>> queue;                // kernels launched but not yet "run"
};
inline State& state() { static State s; return s; }
inline void reset() { state() = State{}; }

// Runs every queued kernel. The first failing one poisons the context (sticky).
inline Error drain() {
    State& s = state();
    for (auto& k : s.queue) {
        if (s.sticky != Error::Success) break;
        Error e = k();
        if (e != Error::Success) s.sticky = e;
    }
    s.queue.clear();
    return s.sticky;
}

inline Error malloc(void** out, std::size_t bytes) {
    State& s = state();
    if (s.sticky != Error::Success) return s.sticky;          // a poisoned context fails EVERY later call
    if (out == nullptr || bytes == 0) return Error::InvalidValue;
    if (s.used + bytes > kCapacity) return Error::MemoryAllocation;
    *out = std::malloc(bytes);
    s.used += bytes;
    return *out ? Error::Success : Error::MemoryAllocation;
}
inline Error free(void* p, std::size_t bytes) {
    State& s = state();
    std::free(p);
    s.used -= bytes;
    return s.sticky;                                          // free itself works, but reports a pending sticky error
}
// A synchronising copy: waits for all queued kernels first (like cudaMemcpy), so IT reports their errors.
inline Error memcpy_sync(void* dst, const void* src, std::size_t bytes) {
    Error e = drain();
    if (e != Error::Success) return e;
    std::size_t i = 0;
    auto* d = static_cast<unsigned char*>(dst);
    auto* sp = static_cast<const unsigned char*>(src);
    for (; i < bytes; ++i) d[i] = sp[i];
    return Error::Success;
}
inline Error synchronize() { return drain(); }                // like cudaDeviceSynchronize

// Launch: returns NOTHING (like <<<>>>). A bad configuration is recorded in `last`; a bad kernel only fails when it RUNS.
inline void launch(unsigned grid, unsigned block, std::function<Error()> kernel) {
    State& s = state();
    if (grid == 0 || block == 0 || block > kMaxThreadsPerBlock) { s.last = Error::InvalidConfiguration; return; }
    s.queue.push_back(std::move(kernel));                     // runs later, "asynchronously"
}
inline Error get_last_error() {                               // like cudaGetLastError: returns the recorded launch error and CLEARS it
    State& s = state();
    Error e = s.last != Error::Success ? s.last : Error::Success;
    s.last = Error::Success;
    return e;
}

} // namespace dev
```

`lab/errors.h`:

```cpp
// errors.h — the error-handling layer: one exception type, two macros (abort / throw), an RAII buffer.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include "fake_device.h"

namespace dev {

// An exception that carries WHAT failed and WHERE.
class DeviceException : public std::runtime_error {
public:
    DeviceException(Error code, const char* expr, const char* file, int line)
        : std::runtime_error(make_message(code, expr, file, line)), code_(code) {}
    Error code() const noexcept { return code_; }
private:
    static std::string make_message(Error code, const char* expr, const char* file, int line) {
        return std::string("device error ") + name(code) + " (" + std::to_string(int(code)) + ") from `" + expr + "` at " + file + ":" + std::to_string(line);
    }
    Error code_;
};

[[noreturn]] inline void fail_fast(Error code, const char* expr, const char* file, int line) {
    std::fflush(stdout);
    std::fprintf(stderr, "FATAL: device error %s (%d) from `%s` at %s:%d\n", name(code), int(code), expr, file, line);
    std::abort();
}

} // namespace dev

// Fail-fast: print where, then abort. For tools, benchmarks and tests where continuing is pointless.
#define DEV_CHECK(expr)                                                              \
    do { ::dev::Error e_ = (expr);                                                   \
         if (e_ != ::dev::Error::Success) ::dev::fail_fast(e_, #expr, __FILE__, __LINE__); } while (0)

// Throwing: turn the code into an exception the CALLER can handle. For library code.
#define DEV_THROW(expr)                                                              \
    do { ::dev::Error e_ = (expr);                                                   \
         if (e_ != ::dev::Error::Success) throw ::dev::DeviceException(e_, #expr, __FILE__, __LINE__); } while (0)

// After EVERY kernel launch: catches configuration errors (and, with sync, execution errors too)
#define DEV_CHECK_LAUNCH()        DEV_THROW(::dev::get_last_error())
#define DEV_CHECK_LAUNCH_SYNC()   do { DEV_THROW(::dev::get_last_error()); DEV_THROW(::dev::synchronize()); } while (0)

namespace dev {

// RAII device buffer: allocation errors become exceptions; the destructor never throws.
template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t n) : n_(n) {
        void* p = nullptr;
        DEV_THROW(dev::malloc(&p, n * sizeof(T)));
        ptr_ = static_cast<T*>(p);
    }
    ~DeviceBuffer() noexcept {
        if (!ptr_) return;
        Error e = dev::free(ptr_, n_ * sizeof(T));
        if (e != Error::Success) {                            // a destructor must not throw: log instead
            std::fflush(stdout);
            std::fprintf(stderr, "  [warning] ~DeviceBuffer: free reported %s; not throwing from a destructor\n", name(e));
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr_(std::exchange(o.ptr_, nullptr)), n_(std::exchange(o.n_, 0)) {}
    T* get() const { return ptr_; }
    std::size_t size() const { return n_; }
private:
    T* ptr_ = nullptr;
    std::size_t n_ = 0;
};

} // namespace dev
```

`lab/main.cpp`:

```cpp
// lab/main.cpp — exercising the error layer against the fake device
#include <cstdio>
#include <vector>
#include "errors.h"

using dev::Error;

// A "kernel" that is fine, and one that goes out of bounds (reports IllegalAddress when it runs)
static Error good_kernel() { return Error::Success; }
static Error bad_kernel()  { return Error::IllegalAddress; }

int main() {
    std::printf("1. a bad launch configuration, and nobody looks:\n");
    dev::launch(1, 2048, good_kernel);                         // 2048 threads per block: over the limit
    std::printf("   launch returned (it returns nothing); the program carries on...\n");
    std::printf("   later get_last_error() says: %s\n", dev::name(dev::get_last_error()));
    std::printf("   second get_last_error()    : %s (reading the error cleared it)\n", dev::name(dev::get_last_error()));

    std::printf("\n2. the same mistake with DEV_CHECK_LAUNCH() after the launch:\n");
    try {
        dev::launch(1, 2048, good_kernel);
        DEV_CHECK_LAUNCH();                                    // THIS line is where the error is reported: the right place
    } catch (const dev::DeviceException& e) {
        std::printf("   caught: %s\n", e.what());
    }

    std::printf("\n3. an error INSIDE a kernel is asynchronous: launch + immediate check see nothing\n");
    dev::reset();
    dev::launch(4, 256, bad_kernel);
    std::printf("   after launch, get_last_error() = %s  (the kernel has not even run yet)\n", dev::name(dev::get_last_error()));
    std::vector<float> host(4), fake_device(4);
    Error e = dev::memcpy_sync(host.data(), fake_device.data(), 4 * sizeof(float));   // a LATER, unrelated line
    std::printf("   the next memcpy reports it: %s  <-- the error shows up far from its cause\n", dev::name(e));
    std::printf("   the context is poisoned: every later call fails: malloc -> ");
    void* p = nullptr;
    std::printf("%s\n", dev::name(dev::malloc(&p, 64)));

    std::printf("\n4. with DEV_CHECK_LAUNCH_SYNC() the error is caught at the right line (debug builds)\n");
    dev::reset();
    try {
        dev::launch(4, 256, bad_kernel);
        DEV_CHECK_LAUNCH_SYNC();
    } catch (const dev::DeviceException& e2) {
        std::printf("   caught: %s\n   code() == IllegalAddress: %d\n", e2.what(), int(e2.code() == Error::IllegalAddress));
    }

    std::printf("\n5. RAII buffer: allocation failure becomes an exception, nothing leaks\n");
    dev::reset();
    try {
        dev::DeviceBuffer<float> a(1000);                      // 4000 bytes: fine
        std::printf("   a: %zu floats allocated, device bytes in use = %zu\n", a.size(), dev::state().used);
        dev::DeviceBuffer<float> b(10'000'000);                // 40 MB > 1 MiB capacity
        std::printf("   (not reached)\n");
    } catch (const dev::DeviceException& e3) {
        std::printf("   caught: %s\n", e3.what());
    }
    std::printf("   after unwinding, device bytes in use = %zu (the first buffer was freed by its destructor)\n", dev::state().used);

    std::printf("\n6. a destructor must not throw: free() on a poisoned context is only logged\n");
    dev::reset();
    {
        dev::DeviceBuffer<float> c(100);
        dev::launch(1, 32, bad_kernel);
        (void)dev::synchronize();                              // poisons the context
    }                                                          // ~DeviceBuffer runs here and logs a warning
    std::printf("   scope exited normally\n");

#ifdef TRY_ABORT
    std::printf("\n7. fail-fast:\n");
    dev::reset();
    DEV_CHECK(dev::malloc(&p, 5'000'000));
#endif
}
```

Output:

```
1. a bad launch configuration, and nobody looks:
   launch returned (it returns nothing); the program carries on...
   later get_last_error() says: InvalidConfiguration
   second get_last_error()    : Success (reading the error cleared it)

2. the same mistake with DEV_CHECK_LAUNCH() after the launch:
   caught: device error InvalidConfiguration (9) from `::dev::get_last_error()` at main.cpp:22

3. an error INSIDE a kernel is asynchronous: launch + immediate check see nothing
   after launch, get_last_error() = Success  (the kernel has not even run yet)
   the next memcpy reports it: IllegalAddress  <-- the error shows up far from its cause
   the context is poisoned: every later call fails: malloc -> IllegalAddress

4. with DEV_CHECK_LAUNCH_SYNC() the error is caught at the right line (debug builds)
   caught: device error IllegalAddress (700) from `::dev::synchronize()` at main.cpp:42
   code() == IllegalAddress: 1

5. RAII buffer: allocation failure becomes an exception, nothing leaks
   a: 1000 floats allocated, device bytes in use = 4000
   caught: device error MemoryAllocation (2) from `dev::malloc(&p, n * sizeof(T))` at errors.h:55
   after unwinding, device bytes in use = 0 (the first buffer was freed by its destructor)

6. a destructor must not throw: free() on a poisoned context is only logged
  [warning] ~DeviceBuffer: free reported IllegalAddress; not throwing from a destructor
   scope exited normally
```

Compile with `-DTRY_ABORT` to see the fail-fast macro:

```
FATAL: device error MemoryAllocation (2) from `dev::malloc(&p, 5'000'000)` at main.cpp:71
```

(and the process aborts).

### What each part teaches

| Part | Lesson |
|---|---|
| Step 1 | A launch with a bad configuration **returns normally**. If nobody calls `get_last_error()`, the failure is silent. And reading the error **clears** it (the second read says `Success`), so check **once, immediately after the launch**. |
| Step 2 | `DEV_CHECK_LAUNCH()` right after every launch turns a configuration error into an exception at the right line. |
| Step 3 | An error **inside** the kernel is not visible at launch: the check right after the launch said `Success`, because the kernel had not run. The error appeared at the **next synchronizing call** (`memcpy_sync`), an unrelated line. And it is **sticky**: the next `malloc` failed with the same error. The context is poisoned. |
| Step 4 | `DEV_CHECK_LAUNCH_SYNC()` adds a **synchronize** so the error is attributed to the launch that caused it. Synchronizing serializes the GPU, so use it in **debug builds** (or when hunting a bug), not in a performance-critical release path. |
| Step 5 | The `DeviceBuffer` constructor **throws** if allocation fails, and stack unwinding destroys the earlier buffer `a` (bytes in use back to 0). Also note the reported location, `errors.h:55`: **a check inside a library function reports the library's line, not the caller's.** Real projects add a `std::source_location` parameter (C++20) or catch-and-rethrow with context. |
| Step 6 | A destructor frees memory; if that reports an error, it **logs** and does not throw, because a throwing destructor would call `std::terminate` (Section 20.4). |

### Design choices to discuss

- **Two macros, not one:** `DEV_THROW` for code that others call (the caller decides what to do), `DEV_CHECK` for tools and tests (abort with a message).
- **The macro evaluates its argument once** and stores it in `e_`; writing `if (expr != Success) report(expr)` would call the API twice.
- **Macros are used because of `#expr`, `__FILE__` and `__LINE__`**: a function can't capture the text of the caller's expression or (before C++20) its location.
- **`name(e)`** turns numbers into words. A log saying `700` is useless; one saying `IllegalAddress (700)` is a clue.

---

## 20.9 Error handling in real CUDA code

All code in this section is **untested reference** (no `nvcc` here). The lab above mirrors it.

### `cudaError_t` and the check macro

Every CUDA runtime call returns `cudaError_t`. The standard wrapper:

```cpp
// untested reference
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                            \
    do {                                                                            \
        cudaError_t err_ = (call);                                                  \
        if (err_ != cudaSuccess) {                                                  \
            std::fprintf(stderr, "CUDA error %s (%d): %s\n  at %s:%d  in `%s`\n",   \
                         cudaGetErrorName(err_), int(err_), cudaGetErrorString(err_), \
                         __FILE__, __LINE__, #call);                                \
            std::exit(EXIT_FAILURE);                                                \
        }                                                                           \
    } while (0)

CUDA_CHECK(cudaMalloc(&d_ptr, n * sizeof(float)));
CUDA_CHECK(cudaMemcpy(d_ptr, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
```

`cudaGetErrorName` gives `cudaErrorMemoryAllocation`; `cudaGetErrorString` gives a sentence.

### Kernel launches: check twice

A launch `kernel<<<grid, block>>>(...)` returns **nothing**, so there is no return code to check. Use:

```cpp
// untested reference
kernel<<<grid, block>>>(d_in, d_out, n);
CUDA_CHECK(cudaGetLastError());          // 1. was the LAUNCH valid? (bad grid/block size, too much shared memory, ...)
CUDA_CHECK(cudaDeviceSynchronize());     // 2. did the kernel RUN without error? (illegal address, assert, ...)  — debug builds
```

| Call | Detects | Notes |
|---|---|---|
| `cudaGetLastError()` | launch errors (invalid configuration, missing kernel image, ...) | returns the last error and **resets** it |
| `cudaPeekAtLastError()` | same, but **does not reset** it | |
| `cudaDeviceSynchronize()` | errors raised **while the kernel ran**, returned to this call | blocks the CPU until the GPU is idle; costs performance |
| a later `cudaMemcpy` (device → host) | the same asynchronous errors, reported at the wrong line | the confusing case from lab step 3 |

### Asynchronous and sticky errors

- Errors inside kernels (out-of-bounds access, a device `assert`) are reported **later**, at the next synchronizing call, possibly **far from the launch**. That is why debugging advice starts with: **set the environment variable `CUDA_LAUNCH_BLOCKING=1`** (every launch becomes synchronous, so the error shows at the right line) or add `cudaDeviceSynchronize()` temporarily.
- Errors like `cudaErrorIllegalAddress` (700) and `cudaErrorAssert` (710) are **sticky**: the context is corrupted and every later CUDA call fails. There is no recovery in-process.
- Use **`compute-sanitizer`** (the successor of `cuda-memcheck`) to find the offending access: `compute-sanitizer ./my_program` reports the kernel, thread and line of an invalid access.

### Device-side checks

```cpp
// untested reference
#include <cassert>
__global__ void k(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    assert(i < gridDim.x * blockDim.x);       // works in device code; removed by -DNDEBUG
    if (i < n) out[i] = in[i];                // THE bounds guard: not an assertion, real logic
    // throw std::runtime_error("x");         // error: exceptions are not supported in device code
}
```

A device `assert` failure prints the file, line, expression and thread, aborts the kernel, and surfaces as `cudaErrorAssert` at the next synchronization.

### The C++ layer on top

```cpp
// untested reference: turn the C-style codes into an exception, once, at the boundary
struct CudaException : std::runtime_error {
    cudaError_t code;
    CudaException(cudaError_t c, const char* expr, const char* file, int line)
        : std::runtime_error(std::string(cudaGetErrorName(c)) + " (" + cudaGetErrorString(c) + ") from `" + expr + "` at " + file + ":" + std::to_string(line)),
          code(c) {}
};
#define CUDA_THROW(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) throw CudaException(e_, #call, __FILE__, __LINE__); } while (0)

template <typename T>
class DeviceBuffer {                          // exactly the lab's class, with cudaMalloc / cudaFree
    T* p_ = nullptr;
public:
    explicit DeviceBuffer(std::size_t n) { CUDA_THROW(cudaMalloc(&p_, n * sizeof(T))); }
    ~DeviceBuffer() { if (p_) { cudaError_t e = cudaFree(p_); if (e != cudaSuccess) std::fprintf(stderr, "cudaFree: %s\n", cudaGetErrorString(e)); } }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    // ... move operations, get()
};
```

---

## 20.10 The CUDA connection

| This chapter | In CUDA |
|---|---|
| Return codes, `enum` | `cudaError_t`; every runtime call returns one |
| `[[nodiscard]]` | CUDA calls are (as far as I know) not marked nodiscard: **ignored errors compile silently**; use a check macro |
| Check macro with `#expr`, `__FILE__`, `__LINE__` | `CUDA_CHECK(call)` |
| Out-parameter for a result | `cudaMalloc(&ptr, bytes)` |
| Exceptions in host code, RAII cleanup | wrap `cudaMalloc` / `cudaFree`, streams, events in RAII classes that throw on failure |
| No exceptions on the device | `throw` / `try` is a compile error in `__global__` / `__device__` code |
| Destructors never throw | log `cudaFree` failures, don't throw them |
| Strong guarantee / copy-and-swap | exception-safe device containers |
| `assert` / `NDEBUG` | works in kernels; failure → `cudaErrorAssert` at the next sync |
| Fail-fast | after a sticky error the context is dead: report and exit |
| `get_last_error` vs `synchronize` | `cudaGetLastError` (launch errors) vs `cudaDeviceSynchronize` (execution errors) |
| Asynchronous errors | `CUDA_LAUNCH_BLOCKING=1`, `compute-sanitizer` |

---

## 20.11 Hands-On Labs

Set up once:

```bash
mkdir -p ~/cpp-for-cuda/ch20/lab && cd ~/cpp-for-cuda/ch20
```

### Lab 1 — Return codes (20 min)

Type in `return_codes.cpp`. Build with `-DTRY_IGNORE` and read the warning. Then add a third buffer to `pipeline` and make it free everything on every failure path. Count the lines of cleanup code you needed.

### Lab 2 — Exceptions and unwinding (20 min)

Type in `exceptions.cpp`. Change `catch (const DeviceError& e)` to `catch (DeviceError e)` and build with `-Wall`; read the warning. Then, in section 3, put `catch (const std::exception&)` **before** the `std::logic_error` handler. The compiler warns `exception of type 'std::logic_error' will be caught by earlier handler`: why?

### Lab 3 — Find the leak (20 min)

Type in `exception_safety.cpp`. Compile with `-g -fsanitize=address -DTRY_LEAK` and read the leak report. Then change `LeakyPair` to use `unique_ptr` and confirm the report disappears.

### Lab 4 — Strong guarantee (25 min)

Add a second member `std::string name_` to `Buffer` and make `operator=` copy it as well. Keep the strong guarantee: what do you have to be careful about? (Hint: everything that can throw happens before the swap.)

### Lab 5 — Result types (20 min)

Type in `result_types.cpp`. Add `parse_sum3(a, b, c)` using the hand-written `Result`. Then do the same with `expected23.cpp` using `and_then`. Compare the two.

### Lab 6 — Assertions (20 min)

Type in `assertions.cpp`. Build it four ways: `-O0`, `-O2 -DNDEBUG`, each with and without `-DTRY_ASSERT`. Make a table of what each prints. Then try `-D_GLIBCXX_ASSERTIONS`.

### Lab 7 ⭐ — The error layer (60 min)

Type in the three files of Section 20.8 and build:

```bash
cd ~/cpp-for-cuda/ch20/lab
g++ -std=c++17 -O2 -Wall -Wextra main.cpp -o errlayer && ./errlayer
g++ -std=c++17 -DTRY_ABORT main.cpp -o errlayer_abort && ./errlayer_abort; echo "exit code: $?"
```

Then do Exercises 5, 6 and 9.

### Lab 8 — Sanitizers (10 min)

```bash
for f in return_codes exceptions exception_safety result_types assertions lab/main; do
  g++ -std=c++17 -g -fsanitize=address,undefined -Ilab $f.cpp -o san && ./san > /dev/null && echo "$f clean"
done
g++ -std=c++23 -g -fsanitize=address,undefined expected23.cpp -o san && ./san > /dev/null && echo "expected23 clean"
```

All seven programs ran clean when this chapter was written.

---

## 20.12 Common Pitfalls

| # | Pitfall | Fix |
|---|---|---|
| 1 | Ignoring a CUDA call's return value | wrap **every** call in `CUDA_CHECK` |
| 2 | Checking only the launch (`cudaGetLastError`) and not execution errors | `cudaDeviceSynchronize()` (debug), or `CUDA_LAUNCH_BLOCKING=1` |
| 3 | Reading the error at a later call and blaming that line | the error came from an earlier kernel; synchronize right after launch |
| 4 | Calling `cudaGetLastError()` twice and believing the second `Success` | reading **clears** it |
| 5 | Return codes without `[[nodiscard]]` | add it |
| 6 | A macro that evaluates its argument twice | store it in a local (`Error e_ = (expr);`) |
| 7 | Macro without `do { ... } while (0)` | breaks `if (x) MACRO(); else ...` |
| 8 | Catching exceptions **by value** | `catch (const T& e)` |
| 9 | `throw e;` in a handler | `throw;` |
| 10 | A throwing destructor | log instead; destructors are `noexcept` |
| 11 | Raw `new`/`cudaMalloc` followed by something that can throw | RAII wrapper |
| 12 | Move operations not marked `noexcept` | mark them, or `vector` copies on growth |
| 13 | Side effects inside `assert` | evaluate first, assert on the result |
| 14 | Using `assert` to validate user input | real error handling; `assert` disappears in Release |
| 15 | `throw` or `try` in kernel code | not supported; use return codes / device `assert` |
| 16 | Trying to recover from `cudaErrorIllegalAddress` | the context is dead; report and exit |
| 17 | `.value()` vs `*` on an `optional` | `.value()` checks and throws; `*` is undefined behavior if empty |
| 18 | Using exceptions for common control flow | ≈ 1 µs per throw: use `optional` / `Result` |

---

## 20.13 Exercises

### Easy

1. Add an `enum class Status` value `Timeout` to `return_codes.cpp` and handle it in `to_string`. What warning does the compiler give if you forget the `switch` case? (Hint: compile with `-Wall`.)
2. Write a function `std::optional<float> safe_sqrt(float x)` that returns `nullopt` for negative inputs.
3. Make `Guard` in `exceptions.cpp` print a message from its **copy** constructor too. Does any copy happen while unwinding?
4. Predict, then run: what does `assert(x > 0)` do for `x == 0` in a `-DNDEBUG` build?

### Medium

5. Add a `DEV_CHECK_LAUNCH_SYNC` **debug switch**: make it a no-op unless a macro `DEV_DEBUG_SYNC` is defined, so that Release builds do not synchronize. Show both builds.
6. Add `dev::memset(void*, int, std::size_t)` to the fake device that returns `InvalidValue` on a null pointer. Wrap it in a `DEV_THROW` and test.
7. Extend `DeviceException` with a `std::source_location` default argument (C++20) so errors inside library functions report the **caller's** line. Compile with `-std=c++20`.
8. Write a `Result<T, E>` method `and_then(F f)` for the hand-written class: if `ok()`, call `f(value())`; otherwise propagate the error. Use it to rewrite `parse_sum`.

### Challenging

9. Add a **second kernel failure mode** to the fake device: a kernel that runs forever (a hang) is detected by a watchdog counter and reports `LaunchTimeout`. Show how a `DEV_CHECK_LAUNCH_SYNC` reports it, and that the context is sticky afterwards.
10. Make `DeviceBuffer` **move-assignable** with the strong guarantee, and add `resize(n)` that keeps the old data if the new allocation fails.
11. Write an RAII `StreamGuard` for the fake device (`create_stream` / `destroy_stream`), and an exception-safe `copy_async_then_sync` that destroys the stream on any failure. Use `sanitizers` to prove nothing leaks when each step fails in turn (use an injected failure counter like the chapter's `g_alloc_budget`).

---

## 20.14 Quiz

1. Name three ways a C++ function can report a failure.
2. What does `[[nodiscard]]` do, and why doesn't it help with `cudaError_t`?
3. What happens to local objects when an exception propagates out of a function?
4. Why should you catch exceptions by `const&`?
5. Why does `catch (std::logic_error&)` catch a `std::invalid_argument`?
6. What are the three exception-safety guarantees?
7. Why does `std::vector` copy elements on reallocation if the move constructor is not `noexcept`?
8. Why must a destructor not throw?
9. What does `-DNDEBUG` do to `assert`? Why is `assert(++counter > 0)` a bug?
10. When is a `static_assert` better than an `assert`?
11. After `kernel<<<g, b>>>(...)`, what does `cudaGetLastError()` tell you, and what does it *not* tell you?
12. Why can an error from kernel A appear on a `cudaMemcpy` several lines later?
13. What does it mean that `cudaErrorIllegalAddress` is **sticky**?
14. Can you use `throw` in a `__global__` function?

<details><summary><b>Answers</b></summary>

1. A return code (enum, `-1`, `nullptr`), an exception, an `optional`/`Result`/`expected` return value; also an assertion for bugs, or an out-parameter / `errno`.
2. It makes the compiler warn if the caller ignores the return value. `cudaError_t` is a plain enum and the runtime calls are not (as far as I know) marked `[[nodiscard]]`, so ignoring a CUDA call compiles silently; use a `CUDA_CHECK` macro.
3. Their destructors run (stack unwinding), in reverse order of construction, until a matching `catch` is found.
4. By reference there is no copy and no slicing: `catch (std::runtime_error e)` would cut a derived exception down to its base part. Use `const&`.
5. `invalid_argument` derives from `logic_error`; a handler for a base class matches any derived exception, and the first matching handler wins.
6. No-throw (never fails), strong (if it fails, nothing changed), basic (no leaks, invariants hold, but state may have changed).
7. If a move throws halfway, the old buffer is half-emptied and cannot be restored; copying keeps the strong guarantee. With a `noexcept` move, `vector` moves.
8. A destructor that runs during stack unwinding and throws would create a second exception while one is active; destructors are `noexcept` by default and throwing calls `std::terminate`. Log the error instead.
9. It removes `assert` entirely (it expands to nothing). The increment would run in Debug but not in Release, so the two builds behave differently. Never put side effects in an assert.
10. When the condition is known at compile time (sizes, template parameters): the error appears at build time, costs nothing at run time, and works in every build mode and in device code.
11. It reports whether the **launch** was valid (configuration errors, etc.) and clears the error. It does not report errors that happen **while the kernel runs**: those are asynchronous and show up at a later synchronizing call.
12. Kernel launches are asynchronous. The kernel runs later; the next synchronizing call (the `cudaMemcpy`) waits for it and returns its error.
13. The CUDA context is corrupted: every later call returns the same error and the process cannot continue; you have to report and exit (or restart the process).
14. No. Exceptions are not supported in device code; use return values or device `assert`.

</details>

---

## 20.15 Cheat Sheet

```cpp
// Return codes
enum class Status { Ok = 0, Invalid, OutOfMemory };
[[nodiscard]] Status f(float** out);
#define CHECK(expr) do { auto e_ = (expr); if (e_ != Status::Ok) { report(#expr, __FILE__, __LINE__); abort(); } } while (0)

// Exceptions
struct MyError : std::runtime_error { using std::runtime_error::runtime_error; };
try { risky(); } catch (const MyError& e) { /* e.what() */ } catch (const std::exception& e) { }
throw;                                   // rethrow the same object        void f() noexcept;  // never throws

// Exception safety recipe (strong): do the risky work on a temporary, then commit with a noexcept swap
T& operator=(const T& o) { T tmp(o); swap(tmp); return *this; }
// mark swap, moves, destructors noexcept; one resource per RAII object

// No-failure / failure without exceptions
std::optional<T> maybe();     if (auto v = maybe()) use(*v);     v.value_or(fallback)
std::expected<T, E> g();      return std::unexpected(E{});       g().and_then(f).transform(h)   // C++23

// Assertions
static_assert(cond, "msg");        // compile time, always
assert(cond && "msg");             // Debug only; removed by -DNDEBUG; NO side effects inside!
REQUIRE(cond, "msg");              // your always-on check
// keep std::vector bounds checks in Release: -D_GLIBCXX_ASSERTIONS
```

### Host → CUDA mapping

| Host C++ (this chapter) | CUDA use |
|---|---|
| Error enum + `to_string` | `cudaError_t`, `cudaGetErrorName`, `cudaGetErrorString` |
| Check macro (`#expr`, `__FILE__`, `__LINE__`) | `CUDA_CHECK(call)` after **every** runtime call |
| Check after launch | `cudaGetLastError()` (launch) and `cudaDeviceSynchronize()` (execution) |
| Exception wrapper | `CudaException` thrown at the host boundary |
| RAII buffer with non-throwing destructor | `cudaMalloc` / `cudaFree` wrappers |
| `assert` | device-side `assert` → `cudaErrorAssert` |
| Fail-fast | after a sticky error: print and exit |
| Debug aid | `CUDA_LAUNCH_BLOCKING=1`, `compute-sanitizer` |

**Next:** Chapter 21 — CPU Memory Hierarchy and Cache-Friendly Code
