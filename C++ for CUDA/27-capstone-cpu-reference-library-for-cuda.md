# Chapter 27 — Capstone: CPU Reference Library for CUDA

> **Part 5 — Capstone** · Prerequisites: Chapters 1–26 · Estimated time: 10–12 hours

This is the last chapter, and it is a build. You assemble everything from the first 26 chapters into one small, well-engineered C++ library, **`curef`**, that implements the classic GPU kernels *on the CPU*: vector add and SAXPY, matrix transpose, matrix multiply, reductions, prefix sums, histograms, 2-D convolution and stream compaction. It has a CMake build, RAII buffers, templates, error checking, a tolerance-based verifier, multithreaded versions, a benchmark suite that reports GB/s and GFLOP/s, and a test suite that is clean under ASan, UBSan and TSan.

Why a *CPU* library for a CUDA course? Because every GPU kernel you ever write needs two things before it can be trusted: **a correct answer to compare against** and **a number to beat**. This library is both. When you port `transpose_tiled` to CUDA, the CPU version is the oracle that says whether the GPU result is right, and the benchmark table in this chapter is the baseline that says whether the GPU result is fast. You will see the first port happen at the end of the chapter.

---

## Learning Objectives

After this chapter you can:

- Structure a C++ project with **`include/`, `src/`, `tests/`, `bench/`** and a **CMake** build with warning flags, sanitizer options and CTest.
- Write kernels in a **CUDA-portable shape** (raw pointers plus dimensions, function templates, no hidden state) and say how each one maps to a CUDA kernel.
- Build **multithreaded versions whose results do not depend on the thread count** (fixed blocks, fixed combine order) and explain why that matters (Chapter 24).
- Verify every kernel with **independent slow references**, **awkward sizes** and the right comparison for the data type: exact for integers, tolerance for floats.
- **Test your tests** by injecting known bugs and checking that the suite and the sanitizers catch them.
- Run the whole suite under **ASan + UBSan** and **TSan**.
- Measure with a **benchmark harness**, report **GB/s and GFLOP/s**, and read the numbers critically (bandwidth-bound vs compute-bound, noise, compiler specialization).
- **Port** four kernels to CUDA and verify them against the library.

---

## 27.0 What was tested here, and what was not (read this first)

- **Everything in the `curef` library was compiled and run** with g++ 13.3 (C++17, `-Wall -Wextra -Wpedantic -Wshadow -Wconversion`, and once with `-Werror`). The 9 test groups plus a benchmark smoke test pass in a Release build, an **ASan + UBSan** build and a **TSan** build. Every number in the benchmark section is a real measurement from this session.
- **The machine is a small shared VM:** 2 vCPUs (Intel Xeon @ 2.1 GHz), 4 MiB L2 per core and a reported **260 MiB L3** (the host's, shared). Consequences: timings are **noisy** (many rows are flagged `cv > 5%`), two threads is the most parallelism you can see, and the 64 MiB arrays of the vector benchmarks may be partly served from L3, so **those GB/s figures are not DRAM bandwidth**. Read the *ratios* and the *shapes*, not the absolute values. On your own machine the numbers will differ; the method is what transfers.
- **There is no `nvcc` and no GPU.** The CUDA part of this chapter (Section 27.14) runs through the Chapter 26 rigs: `port_demo.cu` was executed on the CPU through the emulator (`cuda_emu.h`) and compared against the library, and it was type-checked by clang's CUDA front end for host and device. That proves the *logic* and the *language rules*. It does **not** prove that `nvcc` accepts the file, and it says nothing about GPU performance. The `nvcc` command line in this chapter is marked **untested**.
- MSan (MemorySanitizer) is not available on this machine, so it was not run.

---

## 27.1 Design: the library as an oracle

### The rules of the project

| Rule | Why |
|---|---|
| **C++17** | the dialect `nvcc` accepts everywhere (Chapter 26); no concepts or ranges inside kernels |
| Kernels are **function templates on raw pointers and dimensions** | a CUDA kernel receives exactly this: pointers and integers; the same signature ports over |
| **Row-major**, `out[r * cols + c]` | the layout every CUDA example uses |
| **Fixed block sizes** in the multithreaded versions, independent of the thread count | the result must not change when the thread count changes (Chapter 24) |
| **`CUREF_REQUIRE`** for caller mistakes, **`CUREF_ASSERT`** for internal invariants | always-on checks for bad arguments (Chapters 9, 20), debug-only checks for our own logic |
| Verification uses **independent slow references** | a test must not compare a kernel with a copy of its own algorithm |
| Everything compiles with **zero warnings** | warnings are bugs that have not hatched yet |

### The kernels and their CUDA destinations

| # | Kernel (CPU) | Variants | The CUDA version will be |
|---|---|---|---|
| 1 | vector add, SAXPY | seq, mt | one thread per element, guard `if (i < n)` |
| 2 | transpose | naive, tiled, mt | tile staged in `__shared__` memory, padded by one column |
| 3 | matrix multiply | naive (ijk), reordered (ikj), tiled, mt | tiled kernel with `__shared__` tiles of A and B |
| 4 | reductions (sum, max) | sequential, pairwise, mt | block tree reduction in `__shared__` memory, one partial per block |
| 5 | prefix sum | inclusive / exclusive, seq, mt | block scan + scan of block sums + add offsets (three phases) |
| 6 | histogram | seq, mt | per-block `__shared__` histogram with `atomicAdd`, merged globally |
| 7 | 2-D convolution, box blur | direct, separable, mt | halo tile in `__shared__`; filter in `__constant__` memory |
| 8 | stream compaction | seq, mt | flags → exclusive scan → scatter |

### Which chapter supplies which piece

| Requirement | Where it comes from |
|---|---|
| `Buffer<T>`: RAII, move-only, aligned | Chapters 12–13 |
| templates on type and tile size | Chapters 16–17 |
| `CUREF_REQUIRE` / `CUREF_ASSERT` | Chapters 9 and 20 |
| `parallel_for_blocks`, per-worker accumulators | Chapters 22–23 |
| `verify()`: tolerance, NaN rules, ULPs | Chapter 24 |
| benchmark harness: warm-up, median, GB/s, GFLOP/s | Chapter 25 |
| the CUDA mapping and the port | Chapter 26 |
| sanitizers | Chapter 7 |

### The layout

```
curef/
├── CMakeLists.txt
├── include/curef/        check.h  buffer.h  common.h  parallel.h  vector.h  transpose.h  matmul.h
│                         reduce.h  scan.h  histogram.h  conv.h  compact.h  verify.h  bench.h  curef.h
├── src/                  parallel.cpp  instantiate.cpp
├── tests/                test.h  reference.h  test_core.cpp ... test_compact.cpp   (9 groups)
├── bench/                bench_all.cpp
├── tools/                mutants.sh                        ("test your tests")
└── port/                 port_demo.cu  run.sh  rig/        (the CUDA ports; rig/ = the Chapter 26 rig)
```

Almost everything is **header-only templates**, because templates must be visible where they are used. Only the thread-count setting lives in a `.cpp`, plus `instantiate.cpp`, which forces every kernel to compile for `float`, `double` and `int` (a template that is never instantiated is never fully checked).

> **How to use this chapter:** the full source of every file is in it. Create the tree above, paste the files (Sections 27.2–27.11, the port in 27.14 and the Appendix), and run the commands in 27.15. `bench.h` is the Chapter 25 harness with two small changes (listed in the Appendix). `port/rig/` is the Chapter 26 test rig; Section 27.14 says which files to copy.

---

## 27.2 The build: CMake

`CMakeLists.txt` is one interface target that carries the flags, one library, one test executable per group, and the benchmark:

```cmake
cmake_minimum_required(VERSION 3.16)
project(curef VERSION 1.0 LANGUAGES CXX)

# ---- language and build type ------------------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)                 # C++17: the subset nvcc also accepts (Chapter 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---- options ----------------------------------------------------------------------------------------------------
# CUREF_SANITIZE: ""  | "address,undefined" | "thread"   (ASan and TSan cannot be combined)
set(CUREF_SANITIZE "" CACHE STRING "Sanitizers to enable, e.g. address,undefined or thread")
option(CUREF_BUILD_TESTS "Build the test suite" ON)
option(CUREF_BUILD_BENCH "Build the benchmarks" ON)
option(CUREF_WERROR "Treat warnings as errors" OFF)

# ---- one interface target carries all the warning / sanitizer flags --------------------------------------------
add_library(curef_flags INTERFACE)
target_compile_options(curef_flags INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion)
if(CUREF_WERROR)
  target_compile_options(curef_flags INTERFACE -Werror)
endif()
if(CUREF_SANITIZE)
  target_compile_options(curef_flags INTERFACE -fsanitize=${CUREF_SANITIZE} -fno-omit-frame-pointer -fno-sanitize-recover=all -g)
  target_link_options(curef_flags INTERFACE -fsanitize=${CUREF_SANITIZE})
  message(STATUS "curef: sanitizers enabled: ${CUREF_SANITIZE}")
endif()

# ---- the library ------------------------------------------------------------------------------------------------
find_package(Threads REQUIRED)
add_library(curef STATIC src/parallel.cpp src/instantiate.cpp)
add_library(curef::curef ALIAS curef)
target_include_directories(curef PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(curef PUBLIC Threads::Threads PRIVATE curef_flags)

# ---- tests (one executable per group, one CTest entry per group) ------------------------------------------------
if(CUREF_BUILD_TESTS)
  enable_testing()
  foreach(group core vector transpose matmul reduce scan histogram conv compact)
    add_executable(test_${group} tests/test_${group}.cpp)
    target_include_directories(test_${group} PRIVATE tests)
    target_link_libraries(test_${group} PRIVATE curef curef_flags)
    add_test(NAME ${group} COMMAND test_${group})
  endforeach()
endif()

# ---- benchmarks --------------------------------------------------------------------------------------------------
if(CUREF_BUILD_BENCH)
  add_executable(bench_all bench/bench_all.cpp)
  target_link_libraries(bench_all PRIVATE curef curef_flags)
  # a quick smoke run so CI proves the benchmark still works (numbers are not checked)
  if(CUREF_BUILD_TESTS)
    add_test(NAME bench_smoke COMMAND bench_all vector_add)
    set_tests_properties(bench_smoke PROPERTIES ENVIRONMENT "CUREF_BENCH_QUICK=1")
  endif()
endif()
```

Points worth noting:

- **`curef_flags`** is an `INTERFACE` library: warning and sanitizer flags are written once and *linked* into every target that wants them. Change a flag in one place and everything follows.
- **`CUREF_SANITIZE`** is a cache variable: `-DCUREF_SANITIZE=address,undefined` or `=thread`. The sanitizer flag goes to both the compile *and* the link line (the most common mistake is only doing the first).
- **`-fno-sanitize-recover=all`** turns every sanitizer report into a hard failure (non-zero exit), so CTest notices. Without it UBSan only prints and carries on, and the test "passes".
- One CTest entry per test group means `ctest -R scan` runs one group, and a failure names the group.
- `bench_smoke` runs a tiny benchmark in CI so the benchmark code cannot rot unnoticed; it checks *that it runs*, not the numbers.

---

## 27.3 The foundation: errors, buffers, threads

### `check.h` — two kinds of check

```cpp
// check.h - error handling for the library (Chapters 9 and 20)
//   CUREF_REQUIRE(cond, msg)  precondition on the PUBLIC API: always checked, throws curef::Error with file:line
//   CUREF_ASSERT(cond)        internal invariant: checked only in debug builds (NDEBUG removes it), aborts
// The CUDA port will add CUREF_CUDA_CHECK(call) in the same style as Chapter 25's CUDA_CHECK.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>

namespace curef {
class Error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};
}  // namespace curef

#define CUREF_REQUIRE(cond, msg)                                                                   \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::ostringstream curef_os_;                                                          \
            curef_os_ << __FILE__ << ':' << __LINE__ << ": requirement '" #cond "' failed: " << msg; \
            throw ::curef::Error(curef_os_.str());                                                 \
        }                                                                                          \
    } while (0)

#ifndef NDEBUG
#define CUREF_ASSERT(cond)                                                                         \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "%s:%d: internal assertion '%s' failed\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)
#else
#define CUREF_ASSERT(cond) ((void)0)
#endif
```

The split is the design decision of Chapters 9 and 20 in 38 lines. **`CUREF_REQUIRE`** guards the *caller*: bad dimensions, an in-place call that is not allowed, an empty array where a maximum is needed. It is on in every build and throws, so a test can check that it fires (`CHECK_THROWS`). **`CUREF_ASSERT`** guards *us*: an internal invariant that cannot be false unless the library has a bug; it aborts, and vanishes under `NDEBUG`. (It is used where an invariant is easy to state: in `compact_mt`, the write pass must produce exactly as many elements as the count pass counted; in `histogram_mt`, a worker id is always in range. The Debug, ASan and TSan builds run with it on.)

### `buffer.h` — `Buffer<T>`

```cpp
// buffer.h - Buffer<T>: owning, move-only, 64-byte-aligned, zero-initialised array (Chapters 7, 12, 13, 14)
// It plays the role the CUDA port will give to DeviceBuffer<T>: the same interface, host memory today, cudaMalloc tomorrow.
#pragma once
#include <cstddef>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#include "check.h"

namespace curef {

template <class T>
class Buffer {
    static_assert(std::is_trivially_copyable_v<T>, "Buffer<T> holds raw bytes: T must be trivially copyable (as for device memory)");
public:
    static constexpr std::size_t kAlignment = 64;                       // a cache line (Chapter 21); also good for vector loads

    Buffer() = default;
    explicit Buffer(std::size_t n) : n_(n) {
        CUREF_REQUIRE(n <= std::numeric_limits<std::size_t>::max() / sizeof(T), "Buffer size overflows size_t: n = " << n);
        if (n_ != 0) {
            p_ = static_cast<T*>(::operator new(n_ * sizeof(T), std::align_val_t(kAlignment)));   // throws std::bad_alloc on failure
            std::memset(static_cast<void*>(p_), 0, n_ * sizeof(T));                                 // deterministic contents, like cudaMemset(0)
        }
    }
    Buffer(const std::vector<T>& v) : Buffer(v.size()) { if (n_) std::memcpy(static_cast<void*>(p_), v.data(), n_ * sizeof(T)); }

    ~Buffer() { release(); }

    Buffer(const Buffer&) = delete;                                     // two owners would double-free (Chapter 12)
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& o) noexcept : p_(std::exchange(o.p_, nullptr)), n_(std::exchange(o.n_, 0)) {}
    Buffer& operator=(Buffer&& o) noexcept {
        if (this != &o) { release(); p_ = std::exchange(o.p_, nullptr); n_ = std::exchange(o.n_, 0); }
        return *this;
    }

    Buffer clone() const {                                              // an explicit, visible deep copy
        Buffer c(n_);
        if (n_) std::memcpy(static_cast<void*>(c.p_), p_, n_ * sizeof(T));
        return c;
    }

    T* data() noexcept { return p_; }
    const T* data() const noexcept { return p_; }
    std::size_t size() const noexcept { return n_; }
    bool empty() const noexcept { return n_ == 0; }
    T& operator[](std::size_t i) noexcept { return p_[i]; }
    const T& operator[](std::size_t i) const noexcept { return p_[i]; }
    T* begin() noexcept { return p_; }
    T* end() noexcept { return p_ + n_; }
    const T* begin() const noexcept { return p_; }
    const T* end() const noexcept { return p_ + n_; }

    void fill(const T& v) { for (std::size_t i = 0; i < n_; ++i) p_[i] = v; }
    void zero() { if (n_) std::memset(static_cast<void*>(p_), 0, n_ * sizeof(T)); }

private:
    void release() noexcept {
        if (p_) ::operator delete(p_, std::align_val_t(kAlignment));
        p_ = nullptr;
        n_ = 0;
    }
    T* p_ = nullptr;
    std::size_t n_ = 0;
};

}  // namespace curef
```

Everything from Chapters 12–14 is in here: **move-only** (copying is `= delete`, so two owners can never double-free), a `noexcept` move that leaves the source empty, an explicit `clone()` so a deep copy is always visible in the code, a size-overflow check before the multiplication, and **64-byte alignment** (a cache line, and what you will want when GPU memory and SIMD loads care about alignment). It zero-initialises, so a forgotten write gives a reproducible zero, not random garbage. `static_assert(is_trivially_copyable)` states the property that `cudaMemcpy` will need later.

### `common.h`, `parallel.h`, `parallel.cpp` — threads

```cpp
// common.h - small shared definitions
#pragma once
#include <cstddef>

#if defined(__GNUC__) || defined(__clang__)
#define CUREF_RESTRICT __restrict__          // "this pointer does not alias the others" (also valid in CUDA C++)
#else
#define CUREF_RESTRICT
#endif

namespace curef {
// Work per block for the multithreaded kernels. FIXED numbers, never derived from the thread count:
// a kernel's arithmetic then does not depend on how many threads run it (Chapter 24).
inline constexpr std::size_t kBlockElems = 4096;
}  // namespace curef
```

```cpp
// parallel.h - a tiny fork/join helper for the multithreaded kernels (Chapters 22 and 23)
//   parallel_for_blocks(nblocks, f)       calls f(b) for b = 0 .. nblocks-1 on up to num_threads() threads, dynamic scheduling
//   parallel_for_blocks_tid(nblocks, f)   the same, and f also receives the worker index
// Blocks are claimed from a shared atomic counter, so uneven work balances itself. The CALLER fixes what a block is, so the
// result of a kernel never depends on the number of threads (this is the reproducibility recipe from Chapter 24).
#pragma once
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace curef {

unsigned hardware_threads();               // src/parallel.cpp: std::thread::hardware_concurrency(), at least 1
unsigned num_threads();                    // current setting (defaults to hardware_threads())
void set_num_threads(unsigned n);          // 0 restores the default

// Calls f(block, worker) for block = 0..nblocks-1. `worker` is in [0, workers_used) and identifies the thread running the call,
// so a kernel can keep ONE private accumulator per worker (the private histograms of Chapter 23). Returns workers_used.
template <class F>
unsigned parallel_for_blocks_tid(std::size_t nblocks, F&& f, unsigned threads = 0) {
    if (threads == 0) threads = num_threads();
    threads = static_cast<unsigned>(std::min<std::size_t>(threads, nblocks));
    if (threads <= 1) {                                         // no thread creation for tiny jobs or a single thread
        for (std::size_t b = 0; b < nblocks; ++b) f(b, 0u);
        return 1;
    }
    std::atomic<std::size_t> next{0};
    std::exception_ptr first_error;                             // an exception must not escape a std::thread (it would call terminate)
    std::mutex error_mutex;
    auto worker = [&](unsigned tid) {
        try {
            for (;;) {
                std::size_t b = next.fetch_add(1, std::memory_order_relaxed);
                if (b >= nblocks) return;
                f(b, tid);
            }
        } catch (...) {
            std::lock_guard<std::mutex> g(error_mutex);
            if (!first_error) first_error = std::current_exception();
            next.store(nblocks);                                // tell the others to stop
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(threads - 1);
    for (unsigned t = 1; t < threads; ++t) pool.emplace_back(worker, t);
    worker(0);                                                  // the calling thread works too
    for (auto& th : pool) th.join();
    if (first_error) std::rethrow_exception(first_error);
    return threads;
}

// Calls f(block) for block = 0..nblocks-1.
template <class F>
void parallel_for_blocks(std::size_t nblocks, F&& f, unsigned threads = 0) {
    parallel_for_blocks_tid(nblocks, [&](std::size_t b, unsigned) { f(b); }, threads);
}

inline std::size_t ceil_div(std::size_t a, std::size_t b) { return (a + b - 1) / b; }     // the grid-size formula of Chapter 26

}  // namespace curef
```

```cpp
#include "curef/parallel.h"

namespace curef {
namespace {
std::atomic<unsigned> g_threads{0};     // 0 = "use the hardware default"
}

unsigned hardware_threads() {
    unsigned n = std::thread::hardware_concurrency();
    return n ? n : 1;
}

unsigned num_threads() {
    unsigned n = g_threads.load(std::memory_order_relaxed);
    return n ? n : hardware_threads();
}

void set_num_threads(unsigned n) { g_threads.store(n, std::memory_order_relaxed); }

}  // namespace curef
```

`parallel_for_blocks(nblocks, f)` is the CPU's `kernel<<<nblocks, ...>>>`: *a block is the unit of work, and a worker thread grabs the next block from an atomic counter* (dynamic scheduling). Four details matter:

1. **The calling thread works too**, so asking for 1 thread creates no thread at all, and asking for `T` creates `T − 1`.
2. **Exceptions are captured and rethrown** on the calling thread. An exception that escapes a `std::thread` calls `std::terminate` (Chapter 22); here a failing block stops the others and the caller sees one clean exception.
3. **`parallel_for_blocks_tid`** also passes the worker's index, which is how a kernel keeps **one private accumulator per worker** (the histogram below).
4. The thread *count* decides **who** runs a block; it never decides **what** a block computes. That separation is what makes the results reproducible.

---

## 27.4 Kernels 1 and 2: vector add, SAXPY, transpose

```cpp
// vector.h - kernel 1: vector add and SAXPY
// CUDA port: one thread per element  (i = blockIdx.x*blockDim.x + threadIdx.x; if (i < n) ...), or a grid-stride loop.
#pragma once
#include <algorithm>
#include <cstddef>

#include "common.h"
#include "parallel.h"

namespace curef {

template <class T>
void vector_add(const T* CUREF_RESTRICT a, const T* CUREF_RESTRICT b, T* CUREF_RESTRICT c, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) c[i] = a[i] + b[i];
}

template <class T>
void saxpy(T alpha, const T* CUREF_RESTRICT x, T* CUREF_RESTRICT y, std::size_t n) {       // y = alpha * x + y
    for (std::size_t i = 0; i < n; ++i) y[i] = alpha * x[i] + y[i];
}

// ---- multithreaded: the array is cut into fixed 64 Ki-element blocks, handed out dynamically
inline constexpr std::size_t kVectorBlock = std::size_t(1) << 16;

template <class T>
void vector_add_mt(const T* a, const T* b, T* c, std::size_t n) {
    parallel_for_blocks(ceil_div(n, kVectorBlock), [&](std::size_t blk) {
        std::size_t lo = blk * kVectorBlock, hi = std::min(n, lo + kVectorBlock);
        vector_add(a + lo, b + lo, c + lo, hi - lo);
    });
}

template <class T>
void saxpy_mt(T alpha, const T* x, T* y, std::size_t n) {
    parallel_for_blocks(ceil_div(n, kVectorBlock), [&](std::size_t blk) {
        std::size_t lo = blk * kVectorBlock, hi = std::min(n, lo + kVectorBlock);
        saxpy(alpha, x + lo, y + lo, hi - lo);
    });
}

}  // namespace curef
```

Nothing here is clever, which is the point: the CPU loop `for i` becomes, on the GPU, *one thread per `i`*. `CUREF_RESTRICT` (`__restrict__`) promises the compiler that the arrays do not overlap, which is also what `const float* __restrict__` tells `nvcc`. The multithreaded version cuts the array into **fixed 64 Ki-element blocks** and lets workers grab blocks. For an element-wise operation the thread count could not change the answer anyway; the blocks are there to establish the pattern used everywhere else.

```cpp
// transpose.h - kernel 2: matrix transpose, naive and tiled.   out (cols x rows) = in (rows x cols) transposed, row-major.
// CUDA port: the classic shared-memory tile transpose: read a TILE x TILE tile with coalesced loads, __syncthreads(),
//            write it transposed with coalesced stores (pad the tile to TILE x (TILE+1) to avoid bank conflicts).
#pragma once
#include <algorithm>
#include <cstddef>

#include "check.h"
#include "common.h"
#include "parallel.h"

namespace curef {

template <class T>
void transpose_naive(const T* CUREF_RESTRICT in, T* CUREF_RESTRICT out, std::size_t rows, std::size_t cols) {
    CUREF_REQUIRE(in != out || rows * cols == 0, "transpose cannot work in place");
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t c = 0; c < cols; ++c)
            out[c * rows + r] = in[r * cols + c];                 // reads are contiguous, writes jump by `rows` elements
}

// rows [r0, r1) of the input, in TILE x TILE tiles: both the reads and the writes stay inside a small block of memory
template <class T, std::size_t TILE>
void transpose_tiled_rows(const T* CUREF_RESTRICT in, T* CUREF_RESTRICT out, std::size_t rows, std::size_t cols,
                          std::size_t r0, std::size_t r1) {
    for (std::size_t rb = r0; rb < r1; rb += TILE) {
        const std::size_t rmax = std::min(r1, rb + TILE);
        for (std::size_t cb = 0; cb < cols; cb += TILE) {
            const std::size_t cmax = std::min(cols, cb + TILE);
            for (std::size_t r = rb; r < rmax; ++r)
                for (std::size_t c = cb; c < cmax; ++c)
                    out[c * rows + r] = in[r * cols + c];
        }
    }
}

template <class T, std::size_t TILE = 32>
void transpose_tiled(const T* in, T* out, std::size_t rows, std::size_t cols) {
    static_assert(TILE > 0, "TILE must be positive");
    CUREF_REQUIRE(in != out || rows * cols == 0, "transpose cannot work in place");
    transpose_tiled_rows<T, TILE>(in, out, rows, cols, 0, rows);
}

template <class T, std::size_t TILE = 32>
void transpose_mt(const T* in, T* out, std::size_t rows, std::size_t cols) {
    CUREF_REQUIRE(in != out || rows * cols == 0, "transpose cannot work in place");
    parallel_for_blocks(ceil_div(rows, TILE), [&](std::size_t blk) {          // one block = one row of tiles
        transpose_tiled_rows<T, TILE>(in, out, rows, cols, blk * TILE, std::min(rows, (blk + 1) * TILE));
    });
}

}  // namespace curef
```

The naive transpose has a built-in asymmetry: the reads walk along a row (stride 1), the writes jump by `rows` elements (a different cache line each time). The tiled version processes `TILE × TILE` blocks so that both the reads and the writes stay inside a small region that fits in cache. **This is exactly the problem the CUDA tiled transpose solves** (coalesced global reads and writes, with the "transposition" happening in shared memory), so the tile size is a **template parameter** now, as it will be a `template <int TILE>` kernel later.

The `transpose_mt` block is *one row of tiles*: blocks write disjoint output regions, so no synchronization is needed. All variants refuse in-place operation (`in == out`) with `CUREF_REQUIRE`: a transpose in place needs a different algorithm.

---

## 27.5 Kernel 3: matrix multiply

```cpp
// matmul.h - kernel 3: C (m x n) = A (m x k) * B (k x n), all row-major.
//   naive      i-j-k  : the textbook order; the inner loop walks down a column of B (stride n)
//   reordered  i-k-j  : the inner loop walks along rows of B and C (stride 1): same arithmetic, several times faster (2.4x at n = 512 on the chapter's VM)
//   tiled      blocked i-k-j: TILE x TILE blocks so the working set stays in cache
// CUDA port: the shared-memory tiled kernel: each block computes a TILE x TILE tile of C, looping over k-tiles of A and B
//            staged in __shared__ memory.
#pragma once
#include <algorithm>
#include <cstddef>

#include "check.h"
#include "common.h"
#include "parallel.h"

namespace curef {

template <class T>
void matmul_naive(const T* CUREF_RESTRICT A, const T* CUREF_RESTRICT B, T* CUREF_RESTRICT C,
                  std::size_t m, std::size_t n, std::size_t k) {
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            T s = T(0);
            for (std::size_t p = 0; p < k; ++p) s += A[i * k + p] * B[p * n + j];
            C[i * n + j] = s;
        }
}

template <class T>
void matmul_reordered_rows(const T* CUREF_RESTRICT A, const T* CUREF_RESTRICT B, T* CUREF_RESTRICT C,
                           std::size_t i0, std::size_t i1, std::size_t n, std::size_t k) {
    for (std::size_t i = i0; i < i1; ++i) {
        T* crow = C + i * n;
        for (std::size_t j = 0; j < n; ++j) crow[j] = T(0);
        for (std::size_t p = 0; p < k; ++p) {
            const T a = A[i * k + p];
            const T* brow = B + p * n;
            for (std::size_t j = 0; j < n; ++j) crow[j] += a * brow[j];
        }
    }
}

template <class T>
void matmul_reordered(const T* A, const T* B, T* C, std::size_t m, std::size_t n, std::size_t k) {
    matmul_reordered_rows(A, B, C, 0, m, n, k);
}

// rows [i0, i1) of C, computed block by block
template <class T, std::size_t TILE>
void matmul_tiled_rows(const T* CUREF_RESTRICT A, const T* CUREF_RESTRICT B, T* CUREF_RESTRICT C,
                       std::size_t i0, std::size_t i1, std::size_t n, std::size_t k) {
    for (std::size_t i = i0; i < i1; ++i)
        for (std::size_t j = 0; j < n; ++j) C[i * n + j] = T(0);
    for (std::size_t ib = i0; ib < i1; ib += TILE) {
        const std::size_t imax = std::min(i1, ib + TILE);
        for (std::size_t pb = 0; pb < k; pb += TILE) {
            const std::size_t pmax = std::min(k, pb + TILE);
            for (std::size_t jb = 0; jb < n; jb += TILE) {
                const std::size_t jmax = std::min(n, jb + TILE);
                for (std::size_t i = ib; i < imax; ++i)
                    for (std::size_t p = pb; p < pmax; ++p) {
                        const T a = A[i * k + p];
                        for (std::size_t j = jb; j < jmax; ++j) C[i * n + j] += a * B[p * n + j];
                    }
            }
        }
    }
}

template <class T, std::size_t TILE = 64>
void matmul_tiled(const T* A, const T* B, T* C, std::size_t m, std::size_t n, std::size_t k) {
    static_assert(TILE > 0, "TILE must be positive");
    matmul_tiled_rows<T, TILE>(A, B, C, 0, m, n, k);
}

// multithreaded: a block = TILE rows of C (rows are independent: no sharing, no synchronization)
template <class T, std::size_t TILE = 64>
void matmul_mt(const T* A, const T* B, T* C, std::size_t m, std::size_t n, std::size_t k) {
    parallel_for_blocks(ceil_div(m, TILE), [&](std::size_t blk) {
        matmul_tiled_rows<T, TILE>(A, B, C, blk * TILE, std::min(m, (blk + 1) * TILE), n, k);
    });
}

}  // namespace curef
```

Three orderings of the same arithmetic:

- **`matmul_naive` (i-j-k)**: the textbook triple loop. The inner loop reads `B[p*n + j]` with `p` changing: a stride-`n` walk down a column, a cache miss per step for large `n`.
- **`matmul_reordered` (i-k-j)**: swap the two inner loops. The inner loop now walks along rows of `B` and `C` with stride 1, and `A[i*k+p]` is a constant in that loop. Same number of flops, completely different memory behaviour (Chapter 21).
- **`matmul_tiled`**: block that loop nest so a `TILE × TILE` piece of `B` is reused many times while it is still in cache. **The shared-memory CUDA kernel has this structure exactly:** the loop over `pb` (k-tiles) is the loop where each block loads a tile of `A` and a tile of `B` into `__shared__` memory.

The multithreaded version gives each block `TILE` rows of `C`. Rows of `C` are independent, so there is no sharing and no synchronization. **The floating-point results do not depend on the thread count**, because each element of `C` is accumulated in the same order whatever thread computes it (the test checks bit equality across 1 to 8 threads).

Note the precondition-free signature `(A, B, C, m, n, k)`: that is the shape of a cuBLAS-style call and of the CUDA kernel's argument list.

---

## 27.6 Kernel 4: reductions

```cpp
// reduce.h - kernel 4: reductions (sum and max): sequential, pairwise, and a reproducible multithreaded version
// CUDA port: per-block tree reduction in __shared__ memory, one partial per block, then a second pass (or atomics).
//   NaN policy for max: NaN is IGNORED (like std::fmax); if every element is NaN the result is NaN. (Chapter 24)
#pragma once
#include <algorithm>
#include <cstddef>
#include <type_traits>
#include <vector>

#include "check.h"
#include "common.h"
#include "parallel.h"

namespace curef {

template <class T>
inline T max_ignore_nan(T a, T b) {
    if constexpr (std::is_floating_point_v<T>) {
        if (a != a) return b;
        if (b != b) return a;
    }
    return a < b ? b : a;
}

// ---------------------------------------------------------------- sequential
template <class T>
T sum_sequential(const T* x, std::size_t n) {
    T s = T(0);
    for (std::size_t i = 0; i < n; ++i) s += x[i];
    return s;
}

template <class T>
T max_sequential(const T* x, std::size_t n) {
    CUREF_REQUIRE(n > 0, "max of an empty array");
    T m = x[0];
    for (std::size_t i = 1; i < n; ++i) m = max_ignore_nan(m, x[i]);
    return m;
}

// ---------------------------------------------------------------- pairwise (a fixed binary tree: error ~ log2(n), Chapter 24)
template <class T, std::size_t BASE = 128>
T sum_pairwise(const T* x, std::size_t n) {
    if (n <= BASE) return sum_sequential(x, n);
    const std::size_t h = n / 2;
    return sum_pairwise<T, BASE>(x, h) + sum_pairwise<T, BASE>(x + h, n - h);
}

template <class T, std::size_t BASE = 128>
T max_pairwise(const T* x, std::size_t n) {
    CUREF_REQUIRE(n > 0, "max of an empty array");
    if (n <= BASE) return max_sequential(x, n);
    const std::size_t h = n / 2;
    return max_ignore_nan(max_pairwise<T, BASE>(x, h), max_pairwise<T, BASE>(x + h, n - h));
}

// ---------------------------------------------------------------- multithreaded, REPRODUCIBLE
// Fixed blocks of kBlockElems elements (not "n / threads"): each block is summed serially, then the block sums are combined
// with the fixed pairwise tree. The threads decide only WHO computes a block, never WHAT is added to what, so the answer is
// bit-identical for 1, 2, 3, ... threads. (Compare: n/threads chunks give a different answer for every thread count.)
template <class T>
T sum_mt(const T* x, std::size_t n) {
    const std::size_t nb = ceil_div(n, kBlockElems);
    std::vector<T> partial(nb);
    parallel_for_blocks(nb, [&](std::size_t b) {
        const std::size_t lo = b * kBlockElems, hi = std::min(n, lo + kBlockElems);
        partial[b] = sum_sequential(x + lo, hi - lo);
    });
    return sum_pairwise<T, 8>(partial.data(), nb);
}

template <class T>
T max_mt(const T* x, std::size_t n) {
    CUREF_REQUIRE(n > 0, "max of an empty array");
    const std::size_t nb = ceil_div(n, kBlockElems);
    std::vector<T> partial(nb);
    parallel_for_blocks(nb, [&](std::size_t b) {
        const std::size_t lo = b * kBlockElems, hi = std::min(n, lo + kBlockElems);
        partial[b] = max_sequential(x + lo, hi - lo);
    });
    return max_pairwise<T, 8>(partial.data(), nb);
}

}  // namespace curef
```

Three ways to sum, with three behaviours (Chapter 24):

| Version | Order of additions | Error | Reproducible across thread counts |
|---|---|---|---|
| `sum_sequential` | one long chain | grows with `n` | n/a |
| `sum_pairwise` | fixed binary tree (recursive halving; base case 128 elements) | grows with `log n` | n/a |
| `sum_mt` | fixed 4096-element blocks, summed serially, then the block sums combined by the **same pairwise tree** | like pairwise | **bit-identical for every thread count** |

The multithreaded sum is the instructive one. The tempting version divides the array into `n / threads` chunks; its result then changes with the thread count (different association order). Here the **block size is a constant**, so the set of additions is fixed, and the threads only decide who performs a block. The test `sum_mt_is_bit_identical_for_every_thread_count` checks 1, 2, 3, 4, 5, 8 and 16 threads. The CUDA block reduction has the same property for the same reason: its tree shape is fixed by the code, not by the scheduler.

**`max` and NaN.** The library's rule is **NaN is ignored** (like `std::fmax`); the maximum of an all-NaN array is NaN; the maximum of an empty array is an error (`CUREF_REQUIRE`), because there is no sensible answer. A rule written down and tested is worth more than a clever choice: the GPU version must follow the same rule, or the comparison in Section 27.14 will flag it.

How accurate is the difference? The reduce test prints it (this is from the real run):

```
    relative error: sequential 1.53e-01, pairwise 9.69e-07
```

Summing `2^24` copies of `0.1f`, the float running total stalls once it is large enough that adding `0.1` no longer changes it, and the sequential sum ends **15 % low**. The pairwise tree is off by about `10^-6`. The same trap awaits any GPU reduction that accumulates into one float.

---

## 27.7 Kernel 5: prefix sum (scan)

```cpp
// scan.h - kernel 5: prefix sum.   inclusive: out[i] = x[0] + ... + x[i]      exclusive: out[i] = x[0] + ... + x[i-1], out[0] = 0
// All functions may run IN PLACE (in == out). Both sequential functions return the total sum.
// The multithreaded version is "reduce-then-scan": (1) block sums in parallel, (2) a tiny serial exclusive scan of the block
// sums, (3) each block scans itself starting from its offset, in parallel. Two reads and one write per element.
// CUDA port: the same three phases = a block-level scan kernel, a scan of the block sums, and an "add offsets" kernel.
#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

#include "common.h"
#include "parallel.h"

namespace curef {

template <class T>
T inclusive_scan_seq(const T* in, T* out, std::size_t n) {
    T acc = T(0);
    for (std::size_t i = 0; i < n; ++i) { acc += in[i]; out[i] = acc; }
    return acc;
}

template <class T>
T exclusive_scan_seq(const T* in, T* out, std::size_t n) {
    T acc = T(0);
    for (std::size_t i = 0; i < n; ++i) { T v = in[i]; out[i] = acc; acc += v; }          // read first: safe in place
    return acc;
}

namespace detail {
template <bool Inclusive, class T>
T scan_mt_impl(const T* in, T* out, std::size_t n) {
    const std::size_t nb = ceil_div(n, kBlockElems);
    std::vector<T> offset(nb + 1, T(0));
    parallel_for_blocks(nb, [&](std::size_t b) {                                     // phase 1: block totals (read-only)
        const std::size_t lo = b * kBlockElems, hi = std::min(n, lo + kBlockElems);
        T s = T(0);
        for (std::size_t i = lo; i < hi; ++i) s += in[i];
        offset[b + 1] = s;
    });
    for (std::size_t b = 0; b < nb; ++b) offset[b + 1] += offset[b];                // phase 2: offset[b] = sum of blocks before b
    parallel_for_blocks(nb, [&](std::size_t b) {                                     // phase 3: scan each block from its offset
        const std::size_t lo = b * kBlockElems, hi = std::min(n, lo + kBlockElems);
        T acc = offset[b];
        for (std::size_t i = lo; i < hi; ++i) {
            T v = in[i];
            if constexpr (Inclusive) { acc += v; out[i] = acc; }
            else { out[i] = acc; acc += v; }
        }
    });
    return offset[nb];
}
}  // namespace detail

template <class T> T inclusive_scan_mt(const T* in, T* out, std::size_t n) { return detail::scan_mt_impl<true>(in, out, n); }
template <class T> T exclusive_scan_mt(const T* in, T* out, std::size_t n) { return detail::scan_mt_impl<false>(in, out, n); }

}  // namespace curef
```

`inclusive` includes `x[i]` in `out[i]`; `exclusive` shifts that by one (`out[0] = 0`). Both sequential functions return the total, and both work **in place** (note that the exclusive version reads `in[i]` into a local *before* it overwrites `out[i]`).

The parallel version is the **reduce-then-scan** pattern in three phases, which is also the structure of a multi-block GPU scan:

1. **Block sums**, in parallel, read-only.
2. **A serial exclusive scan of the block sums**: `offset[b]` becomes the sum of everything before block `b`. There are only `n / 4096` of them.
3. **Each block scans itself in parallel**, starting its accumulator at its offset.

The join at the end of each `parallel_for_blocks` is the barrier between phases. On the GPU, "join" becomes either separate kernel launches (the launch boundary is a global barrier) or a decoupled look-back scheme (advanced; beyond this course). The integer scan is exact and checked against a 64-bit reference for every size and thread count; the float scan is checked for bit-identity across thread counts and with a tolerance against the sequential one.

---

## 27.8 Kernel 6: histogram

```cpp
// histogram.h - kernel 6: histogram of integer data.   hist[v] += 1 for every element v with 0 <= v < bins.
// Elements outside [0, bins) are ignored and COUNTED in the return value (never silently dropped, never out of bounds).
// The caller passes `hist` with room for `bins` counters; the function zeroes it first.
// Multithreaded version: one PRIVATE histogram per worker, merged at the end (Chapter 23). Integer counts are exact, so the
// result is identical for every thread count. CUDA port: per-block histogram in __shared__ memory with atomicAdd, merged
// into the global histogram with one atomicAdd per bin per block.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "buffer.h"
#include "check.h"
#include "common.h"
#include "parallel.h"

namespace curef {

template <class T>
std::size_t histogram(const T* data, std::size_t n, std::size_t bins, std::uint32_t* hist) {
    static_assert(std::is_integral_v<T>, "histogram() bins integer values; bin floats yourself first");
    CUREF_REQUIRE(bins > 0, "histogram needs at least one bin");
    std::fill(hist, hist + bins, 0u);
    std::size_t ignored = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const T v = data[i];
        if (v >= T(0) && static_cast<std::uintmax_t>(v) < bins) ++hist[static_cast<std::size_t>(v)];   // (v >= 0 is always true for unsigned T)
        else ++ignored;
    }
    return ignored;
}

template <class T>
std::size_t histogram_mt(const T* data, std::size_t n, std::size_t bins, std::uint32_t* hist) {
    static_assert(std::is_integral_v<T>, "histogram() bins integer values; bin floats yourself first");
    CUREF_REQUIRE(bins > 0, "histogram needs at least one bin");
    const unsigned workers = std::max(1u, std::min<unsigned>(num_threads(), static_cast<unsigned>(ceil_div(n, kBlockElems))));
    std::vector<Buffer<std::uint32_t>> priv;                          // one private histogram per worker: no sharing, no atomics
    priv.reserve(workers);
    for (unsigned w = 0; w < workers; ++w) priv.emplace_back(bins);
    std::vector<std::size_t> ignored(workers, 0);                     // (indexed by worker; written by one thread each)
    parallel_for_blocks_tid(ceil_div(n, kBlockElems), [&](std::size_t b, unsigned w) {
        const std::size_t lo = b * kBlockElems, hi = std::min(n, lo + kBlockElems);
        CUREF_ASSERT(w < workers);                                    // internal invariant: a worker id is always in range
        std::uint32_t* h = priv[w].data();
        for (std::size_t i = lo; i < hi; ++i) {
            const T v = data[i];
            if (v >= T(0) && static_cast<std::uintmax_t>(v) < bins) ++h[static_cast<std::size_t>(v)];
            else ++ignored[w];
        }
    }, workers);
    std::fill(hist, hist + bins, 0u);
    std::size_t total_ignored = 0;
    for (unsigned w = 0; w < workers; ++w) {                          // merge in worker order
        for (std::size_t j = 0; j < bins; ++j) hist[j] += priv[w][j];
        total_ignored += ignored[w];
    }
    return total_ignored;
}

}  // namespace curef
```

Two design decisions. First, **values outside `[0, bins)` are counted and returned, never dropped silently and never written out of bounds**; the caller decides whether a non-zero return is an error. Second, the parallel version gives **each worker its own private histogram** and merges them at the end in worker order. There is no sharing, no atomics and no data race; integer counts are exact, so the result is identical for every thread count.

On the GPU the same idea becomes a **per-block histogram in `__shared__` memory** updated with `atomicAdd` (fast, because shared atomics are local to the block) and merged into the global histogram with one `atomicAdd` per bin per block. Section 27.14 contains that kernel.

---

## 27.9 Kernel 7: 2-D convolution and blur

```cpp
// conv.h - kernel 7: 2-D convolution and image blur on a rows x cols row-major image
//   conv2d : out(r,c) = sum over i,j in [0,k) of in(clamp(r+i-R), clamp(c+j-R)) * filter[i*k + j],  R = k/2, k odd
//            (a correlation: the filter is NOT flipped; borders replicate the edge pixel, "clamp to edge")
//   box_blur: the mean over the (2R+1) x (2R+1) window, computed as two separable 1-D passes
// CUDA port: one thread per output pixel; stage a (TILE+2R)^2 input tile with halo in __shared__ memory (Chapter 26's stencil).
#pragma once
#include <algorithm>
#include <cstddef>
#include <type_traits>
#include <vector>

#include "check.h"
#include "common.h"
#include "parallel.h"

namespace curef {

namespace detail {
inline std::size_t clamp_index(long i, std::size_t n) {                 // signed arithmetic on purpose (Chapter 23's unsigned-wrap bug)
    return i < 0 ? 0 : (static_cast<std::size_t>(i) >= n ? n - 1 : static_cast<std::size_t>(i));
}
}  // namespace detail

// The filter size as a COMPILE-TIME constant lets the compiler unroll the two small filter loops completely.
// (Measured in this chapter: the same code with a run-time k was 3-4x slower. In CUDA this is a template parameter
//  or a constexpr, and the filter itself usually lives in __constant__ memory.)
template <class T, int K>
void conv2d_rows_fixed(const T* CUREF_RESTRICT in, T* CUREF_RESTRICT out, std::size_t rows, std::size_t cols,
                       const T* CUREF_RESTRICT filter, std::size_t r0, std::size_t r1) {
    constexpr long R = K / 2;
    for (std::size_t r = r0; r < r1; ++r)
        for (std::size_t c = 0; c < cols; ++c) {
            T s = T(0);
            for (int i = 0; i < K; ++i) {
                const std::size_t rr = detail::clamp_index(static_cast<long>(r) + i - R, rows);
                for (int j = 0; j < K; ++j) {
                    const std::size_t cc = detail::clamp_index(static_cast<long>(c) + j - R, cols);
                    s += in[rr * cols + cc] * filter[i * K + j];
                }
            }
            out[r * cols + c] = s;
        }
}

// rows [r0, r1) with a run-time filter size k (any odd k); common sizes are dispatched to the unrolled versions above
template <class T>
void conv2d_rows(const T* CUREF_RESTRICT in, T* CUREF_RESTRICT out, std::size_t rows, std::size_t cols,
                 const T* CUREF_RESTRICT filter, int k, std::size_t r0, std::size_t r1) {
    switch (k) {
        case 1: conv2d_rows_fixed<T, 1>(in, out, rows, cols, filter, r0, r1); return;
        case 3: conv2d_rows_fixed<T, 3>(in, out, rows, cols, filter, r0, r1); return;
        case 5: conv2d_rows_fixed<T, 5>(in, out, rows, cols, filter, r0, r1); return;
        case 7: conv2d_rows_fixed<T, 7>(in, out, rows, cols, filter, r0, r1); return;
        default: break;
    }
    const long R = k / 2;
    for (std::size_t r = r0; r < r1; ++r)
        for (std::size_t c = 0; c < cols; ++c) {
            T s = T(0);
            for (int i = 0; i < k; ++i) {
                const std::size_t rr = detail::clamp_index(static_cast<long>(r) + i - R, rows);
                for (int j = 0; j < k; ++j) {
                    const std::size_t cc = detail::clamp_index(static_cast<long>(c) + j - R, cols);
                    s += in[rr * cols + cc] * filter[i * k + j];
                }
            }
            out[r * cols + c] = s;
        }
}

template <class T>
void conv2d(const T* in, T* out, std::size_t rows, std::size_t cols, const T* filter, int k) {
    CUREF_REQUIRE(k > 0 && k % 2 == 1, "filter size must be odd and positive, got " << k);
    CUREF_REQUIRE(in != out, "conv2d cannot work in place");
    conv2d_rows(in, out, rows, cols, filter, k, 0, rows);
}

template <class T>
void conv2d_mt(const T* in, T* out, std::size_t rows, std::size_t cols, const T* filter, int k) {
    CUREF_REQUIRE(k > 0 && k % 2 == 1, "filter size must be odd and positive, got " << k);
    CUREF_REQUIRE(in != out, "conv2d cannot work in place");
    constexpr std::size_t kRowsPerBlock = 16;
    parallel_for_blocks(ceil_div(rows, kRowsPerBlock), [&](std::size_t b) {
        conv2d_rows(in, out, rows, cols, filter, k, b * kRowsPerBlock, std::min(rows, (b + 1) * kRowsPerBlock));
    });
}

namespace detail {
// The blur radius is passed either as a plain int (any radius, run-time) or as std::integral_constant<int, N> (compile-time):
// the SAME code is then compiled once per common radius, with the window loops fully unrolled (see the conv2d note above).
template <class F>
void dispatch_radius(int R, F&& f) {
    switch (R) {
        case 0: f(std::integral_constant<int, 0>{}); return;
        case 1: f(std::integral_constant<int, 1>{}); return;
        case 2: f(std::integral_constant<int, 2>{}); return;
        case 3: f(std::integral_constant<int, 3>{}); return;
        default: f(R); return;
    }
}
// horizontal pass for rows [r0, r1): tmp(r,c) = mean of in(r, c-R .. c+R)
template <class T, class Radius>
void blur_h(const T* CUREF_RESTRICT in, T* CUREF_RESTRICT tmp, std::size_t cols, Radius radius, std::size_t r0, std::size_t r1) {
    const int R = radius;
    const T inv = T(1) / T(2 * R + 1);
    for (std::size_t r = r0; r < r1; ++r)
        for (std::size_t c = 0; c < cols; ++c) {
            T s = T(0);
            for (int d = -R; d <= R; ++d) s += in[r * cols + clamp_index(static_cast<long>(c) + d, cols)];
            tmp[r * cols + c] = s * inv;
        }
}
// vertical pass for rows [r0, r1): out(r,c) = mean of tmp(r-R .. r+R, c)
template <class T, class Radius>
void blur_v(const T* CUREF_RESTRICT tmp, T* CUREF_RESTRICT out, std::size_t rows, std::size_t cols, Radius radius, std::size_t r0, std::size_t r1) {
    const int R = radius;
    const T inv = T(1) / T(2 * R + 1);
    for (std::size_t r = r0; r < r1; ++r)
        for (std::size_t c = 0; c < cols; ++c) {
            T s = T(0);
            for (int d = -R; d <= R; ++d) s += tmp[clamp_index(static_cast<long>(r) + d, rows) * cols + c];
            out[r * cols + c] = s * inv;
        }
}
}  // namespace detail

template <class T>
void box_blur(const T* in, T* out, std::size_t rows, std::size_t cols, int radius) {
    CUREF_REQUIRE(radius >= 0, "blur radius must be >= 0, got " << radius);
    CUREF_REQUIRE(in != out, "box_blur cannot work in place");
    std::vector<T> tmp(rows * cols);
    detail::dispatch_radius(radius, [&](auto R) {
        detail::blur_h(in, tmp.data(), cols, R, 0, rows);
        detail::blur_v(tmp.data(), out, rows, cols, R, 0, rows);
    });
}

template <class T>
void box_blur_mt(const T* in, T* out, std::size_t rows, std::size_t cols, int radius) {
    CUREF_REQUIRE(radius >= 0, "blur radius must be >= 0, got " << radius);
    CUREF_REQUIRE(in != out, "box_blur cannot work in place");
    constexpr std::size_t kRowsPerBlock = 16;
    const std::size_t nb = ceil_div(rows, kRowsPerBlock);
    std::vector<T> tmp(rows * cols);
    detail::dispatch_radius(radius, [&](auto R) {
        parallel_for_blocks(nb, [&](std::size_t b) { detail::blur_h(in, tmp.data(), cols, R, b * kRowsPerBlock, std::min(rows, (b + 1) * kRowsPerBlock)); });
        // (the join at the end of parallel_for_blocks is the barrier between the two passes)
        parallel_for_blocks(nb, [&](std::size_t b) { detail::blur_v(tmp.data(), out, rows, cols, R, b * kRowsPerBlock, std::min(rows, (b + 1) * kRowsPerBlock)); });
    });
}

}  // namespace curef
```

- **`conv2d`**: direct convolution (strictly a *correlation*: the filter is not flipped, as in most image and deep-learning code) with a `k × k` filter, `k` odd, **clamp-to-edge borders** (outside pixels repeat the nearest edge pixel). Coordinates use *signed* `long` arithmetic before clamping, the lesson of Chapter 23's unsigned-wrap bug.
- **`box_blur`**: the mean over a `(2R+1) × (2R+1)` window, done as **two 1-D passes** (horizontal, then vertical). Same result as `conv2d` with a uniform filter, mathematically, but a different order of floating-point operations, so the test compares them **with a tolerance** and never with `==`. The separable form does `2(2R+1)` operations per pixel instead of `(2R+1)^2`.
- **The parallel versions** give a block `16` rows. Every output pixel is computed by the same code in the same order, so `conv2d_mt` equals `conv2d` bit for bit (tested).

### A compiler lesson hidden in this file

The filter size `k` (and the radius) can be a **run-time `int`** or a **compile-time constant**. The code above dispatches the common sizes (`k = 1, 3, 5, 7`; `R = 0..3`) to instantiations where the size is a template argument, so the compiler unrolls the filter loops completely. Why? The first version had a plain run-time `k`, and the benchmark showed something puzzling: **the multithreaded convolution was slower than the sequential one** (about 48 ms against 33 ms, with `-O3`), and the one-thread run of the "multithreaded" function was 2.5× slower than the sequential function, though both ran the same code. Investigation:

| Experiment (2048×2048, 5×5 filter, `-O3`) | Median time |
|---|---|
| sequential `conv2d` called with the literal `5` | 33 ms |
| the same row kernel called directly in a loop | 34 ms |
| `conv2d_mt`, 1 thread (same code via the threaded wrapper) | **82 ms** |
| `conv2d_mt`, 1 thread, after adding the compile-time dispatch | 44 ms |
| sequential, after the change | 33 ms |
| `conv2d_mt`, 2 threads, after the change | 25 ms |

When the sequential call was inlined with the literal `5`, the compiler *knew* the filter size and unrolled the loops; inside the threaded wrapper the size was a captured run-time variable, so the compiler produced the generic loop. Then, to prove that this was the cause, I made the size run-time in the *sequential* call too (through a `volatile`) and the sequential version became 3–4× slower as well. The fix is to make the specialization **explicit** instead of dependent on inlining luck. This is exactly what CUDA programmers do: the filter size is a `template <int K>` or a `constexpr`, and the filter lives in `__constant__` memory.

> **The general lesson:** a benchmark can compare *compiler decisions* rather than *algorithms*. When two versions of "the same code" differ in speed by more than you can explain, look at what is a compile-time constant in one and a run-time value in the other. (The remaining one-thread penalty of `conv2d_mt`, 44 ms against 33 ms, is **not explained**; exercise 12 is to chase it.)

---

## 27.10 Kernel 8: stream compaction

```cpp
// compact.h - kernel 8: stream compaction.   copy the elements for which pred(x) is true, in order, to the front of `out`.
// Returns the number of elements kept. STABLE (the original order is preserved). `pred` must be a PURE function
// (the multithreaded version calls it twice per element: once to count, once to write).
// Multithreaded: count per block -> exclusive scan of the counts -> write each block at its offset.
// CUDA port: flags[i] = pred(x[i]); positions = exclusive_scan(flags); if (flags[i]) out[positions[i]] = x[i]
//            (Chapter 23's pattern; the scan is the hard part).
#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

#include "check.h"
#include "common.h"
#include "parallel.h"

namespace curef {

template <class T, class Pred>
std::size_t compact(const T* in, T* out, std::size_t n, Pred pred) {
    std::size_t k = 0;
    for (std::size_t i = 0; i < n; ++i)
        if (pred(in[i])) out[k++] = in[i];
    return k;
}

template <class T, class Pred>
std::size_t compact_mt(const T* in, T* out, std::size_t n, Pred pred) {
    const std::size_t nb = ceil_div(n, kBlockElems);
    std::vector<std::size_t> offset(nb + 1, 0);
    parallel_for_blocks(nb, [&](std::size_t b) {                                     // pass 1: how many survive in each block
        const std::size_t lo = b * kBlockElems, hi = std::min(n, lo + kBlockElems);
        std::size_t c = 0;
        for (std::size_t i = lo; i < hi; ++i) c += pred(in[i]) ? 1 : 0;
        offset[b + 1] = c;
    });
    for (std::size_t b = 0; b < nb; ++b) offset[b + 1] += offset[b];                // exclusive scan of the counts
    parallel_for_blocks(nb, [&](std::size_t b) {                                     // pass 2: write at the block's offset
        const std::size_t lo = b * kBlockElems, hi = std::min(n, lo + kBlockElems);
        std::size_t k = offset[b];
        for (std::size_t i = lo; i < hi; ++i)
            if (pred(in[i])) out[k++] = in[i];
        CUREF_ASSERT(k == offset[b + 1]);                                            // the write pass must agree with the count pass
    });
    return offset[nb];
}

}  // namespace curef
```

Compaction keeps the elements for which a predicate is true, **in their original order** (stable) at the front of the output, and returns how many it kept. The parallel version is the scan pattern again:

1. **count** the survivors in each block,
2. **exclusive scan** of the counts gives each block its output offset,
3. **write** each block's survivors starting at its offset.

The predicate runs **twice** per element (once to count, once to write), so it must be **pure** (the same answer both times and no side effects). The `CUREF_ASSERT(k == offset[b + 1])` is the invariant that catches a predicate that is not.

The GPU version, which you will write in the CUDA course, has the identical logic with a different vocabulary: `flags[i] = pred(x[i])`, `pos = exclusive_scan(flags)`, `if (flags[i]) out[pos[i]] = x[i]`. The parallel "write at offset" structure is why scan is called the building block of parallel algorithms.

---

## 27.11 Verification: how to trust the library

### `verify.h` — comparing arrays

```cpp
// verify.h - compare two result arrays (CPU reference vs "GPU" / parallel / optimized) with a tolerance. (Chapter 24)
//   pass rule per element:   |gpu - cpu| <= atol + rtol * |cpu|        (NumPy's allclose rule, reference = cpu)
//   NaN rules:               NaN vs NaN = match;  NaN vs number = failure
//   Inf rules:               same-sign inf vs inf = match
//   also reports the max absolute error, max relative error and max error in ULPs (units in the last place).
#pragma once
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <type_traits>

namespace curef {

// Map a float's bit pattern to an integer such that neighbouring floats are neighbouring integers (and -0 == +0).
inline std::int64_t ordered_bits(float f) {
    std::int32_t i; std::memcpy(&i, &f, sizeof i);
    return i < 0 ? static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::min()) - i : i;
}
inline std::int64_t ordered_bits(double d) {
    std::int64_t i; std::memcpy(&i, &d, sizeof i);
    return i < 0 ? std::numeric_limits<std::int64_t>::min() - i : i;
}

// distance in ULPs between two finite numbers of the same type
template <class T>
std::int64_t ulp_distance(T a, T b) {
    std::int64_t x = ordered_bits(a), y = ordered_bits(b);
    return x > y ? x - y : y - x;
}

struct VerifyResult {
    std::size_t n = 0, n_fail = 0, n_nonfinite_mismatch = 0;
    double max_abs = 0, max_rel = 0;
    std::int64_t max_ulp = 0;
    std::size_t worst = 0;                    // index of the largest relative error
    double worst_cpu = 0, worst_gpu = 0;
    bool pass = true;
};

template <class T>
VerifyResult verify(const T* cpu, const T* gpu, std::size_t n, double rtol, double atol = 0.0,
                    const char* name = "result", bool verbose = true) {
    static_assert(std::is_floating_point_v<T>, "verify() is for float or double");
    VerifyResult r;
    r.n = n;
    for (std::size_t i = 0; i < n; ++i) {
        const double a = static_cast<double>(cpu[i]), b = static_cast<double>(gpu[i]);
        if (std::isnan(a) || std::isnan(b)) {                        // NaN: both or neither
            if (!(std::isnan(a) && std::isnan(b))) { ++r.n_fail; ++r.n_nonfinite_mismatch; r.pass = false; if (r.n_nonfinite_mismatch == 1) { r.worst = i; r.worst_cpu = a; r.worst_gpu = b; } }
            continue;
        }
        if (std::isinf(a) || std::isinf(b)) {                        // inf: must be the same infinity
            if (a != b) { ++r.n_fail; ++r.n_nonfinite_mismatch; r.pass = false; if (r.n_nonfinite_mismatch == 1) { r.worst = i; r.worst_cpu = a; r.worst_gpu = b; } }
            continue;
        }
        const double abs_err = std::fabs(b - a);
        const double rel_err = a != 0.0 ? abs_err / std::fabs(a) : (abs_err == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
        if (abs_err > r.max_abs) r.max_abs = abs_err;
        if (rel_err > r.max_rel) { r.max_rel = rel_err; if (r.n_nonfinite_mismatch == 0) { r.worst = i; r.worst_cpu = a; r.worst_gpu = b; } }
        const std::int64_t u = ulp_distance(cpu[i], gpu[i]);
        if (u > r.max_ulp) r.max_ulp = u;
        if (!(abs_err <= atol + rtol * std::fabs(a))) { ++r.n_fail; r.pass = false; }
    }
    if (verbose) {
        std::printf("[%-34s] %s  n=%zu  failures=%zu  max abs=%.3e  max rel=%.3e  max ulp=%lld", name, r.pass ? "PASS" : "FAIL", r.n,
                    r.n_fail, r.max_abs, r.max_rel, static_cast<long long>(r.max_ulp));
        if (!r.pass || r.max_rel > 0) std::printf("   worst @%zu: cpu=%.9g gpu=%.9g", r.worst, r.worst_cpu, r.worst_gpu);
        std::printf("\n");
    }
    return r;
}

// Exact comparison for integer results (histograms, scans, compaction): no tolerance, report the first mismatch.
template <class T>
bool verify_exact(const T* expected, const T* actual, std::size_t n, const char* name = "result", bool verbose = true) {
    static_assert(std::is_integral_v<T>, "verify_exact() is for integers; use verify() for floating point");
    for (std::size_t i = 0; i < n; ++i)
        if (expected[i] != actual[i]) {
            if (verbose)
                std::printf("[%-34s] FAIL  first mismatch @%zu: expected=%lld actual=%lld\n", name, i,
                            static_cast<long long>(expected[i]), static_cast<long long>(actual[i]));
            return false;
        }
    if (verbose) std::printf("[%-34s] PASS  n=%zu  (exact)\n", name, n);
    return true;
}

}  // namespace curef
```

`verify()` is Chapter 24's comparison: pass if `|got − want| ≤ atol + rtol · |want|` for every element, NaN matches NaN and nothing else, infinities must match in sign, and it also reports the maximum absolute error, relative error and ULP distance. `verify_exact()` is new: for integer results (histograms, scans, compaction) the rule is simply equality, with the first mismatch reported. **Choose the comparison from the data type:** integers are exact; floats get a tolerance chosen *with a reason* (Chapter 24: a sum of `k` terms of size ~1 is wrong by about `√k · 10^-7`, so the matmul tests use `atol = 10^-6 · k`).

### Independent references

```cpp
// reference.h - SLOW, OBVIOUS, INDEPENDENT reference implementations used only by the tests.
// Rule: a test must not check an optimized kernel against a copy of its own algorithm. These use a different method
// (long double accumulation, direct index formulas, brute force) so one shared mistake cannot hide.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ref {

inline long double sum_ld(const float* x, std::size_t n) { long double s = 0; for (std::size_t i = 0; i < n; ++i) s += x[i]; return s; }

// C = A*B with long double accumulation, plain triple loop
inline std::vector<float> matmul(const std::vector<float>& A, const std::vector<float>& B, std::size_t m, std::size_t n, std::size_t k) {
    std::vector<float> C(m * n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            long double s = 0;
            for (std::size_t p = 0; p < k; ++p) s += static_cast<long double>(A[i * k + p]) * B[p * n + j];
            C[i * n + j] = static_cast<float>(s);
        }
    return C;
}

// out[c * rows + r] = in[r * cols + c], written as "for every output position, fetch its source"
template <class T>
std::vector<T> transpose(const std::vector<T>& in, std::size_t rows, std::size_t cols) {
    std::vector<T> out(rows * cols);
    for (std::size_t o = 0; o < rows * cols; ++o) { std::size_t c = o / rows, r = o % rows; out[o] = in[r * cols + c]; }
    return out;
}

// inclusive scan in 64-bit so it cannot overflow for the test data
inline std::vector<std::int64_t> inclusive_scan(const std::vector<int>& x) {
    std::vector<std::int64_t> o(x.size()); std::int64_t a = 0; for (std::size_t i = 0; i < x.size(); ++i) { a += x[i]; o[i] = a; } return o;
}

// histogram by brute force: for each bin, count the matching elements (O(bins * n))
inline std::vector<std::uint32_t> histogram(const std::vector<int>& x, std::size_t bins, std::size_t& ignored) {
    std::vector<std::uint32_t> h(bins, 0);
    for (std::size_t b = 0; b < bins; ++b) for (int v : x) if (v >= 0 && static_cast<std::size_t>(v) == b) ++h[b];
    std::size_t in_range = 0; for (auto c : h) in_range += c;
    ignored = x.size() - in_range;
    return h;
}

// convolution with explicit bounds logic written differently from the library (pad the image first, then no clamping needed)
inline std::vector<float> conv2d(const std::vector<float>& in, std::size_t rows, std::size_t cols, const std::vector<float>& f, int k) {
    const int R = k / 2;
    const std::size_t pr = rows + 2 * R, pc = cols + 2 * R;
    std::vector<float> pad(pr * pc);
    for (std::size_t r = 0; r < pr; ++r)
        for (std::size_t c = 0; c < pc; ++c) {
            long sr = static_cast<long>(r) - R, sc = static_cast<long>(c) - R;
            sr = std::max(0L, std::min(sr, static_cast<long>(rows) - 1));
            sc = std::max(0L, std::min(sc, static_cast<long>(cols) - 1));
            pad[r * pc + c] = in[sr * cols + sc];
        }
    std::vector<float> out(rows * cols);
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t c = 0; c < cols; ++c) {
            long double s = 0;
            for (int i = 0; i < k; ++i) for (int j = 0; j < k; ++j) s += static_cast<long double>(pad[(r + i) * pc + (c + j)]) * f[i * k + j];
            out[r * cols + c] = static_cast<float>(s);
        }
    return out;
}

}  // namespace ref
```

Each reference uses a **different method** from the library: matmul accumulates in `long double`; transpose is written as "for each output position, compute its source"; the histogram is brute force (`O(bins · n)`, a pass per bin); the convolution *pads the image first* so it needs no clamping inside the loop; the scan is accumulated in 64 bits. If a test compared `matmul_tiled` with a copy of `matmul_tiled`, any mistake in the algorithm would be in both and the test would pass. **Independence is what gives a test its power.**

### The test framework and test data

```cpp
// test.h - a minimal test framework (no dependencies): TEST(name) registers a function, CHECK* macros record failures.
// One executable per group; CTest runs each executable. Exit code = number of failed tests (0 = all passed).
#pragma once
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace t {
struct Case { const char* name; void (*fn)(); };
inline std::vector<Case>& registry() { static std::vector<Case> r; return r; }
inline int& failures_in_test() { static int f = 0; return f; }
struct Registrar { Registrar(const char* n, void (*f)()) { registry().push_back({n, f}); } };

inline int run_all(const char* group) {
    int failed = 0;
    for (const auto& c : registry()) {
        failures_in_test() = 0;
        try { c.fn(); }
        catch (const std::exception& e) { std::printf("    exception: %s\n", e.what()); ++failures_in_test(); }
        std::printf("[%-10s] %-44s %s\n", group, c.name, failures_in_test() ? "FAIL" : "ok");
        if (failures_in_test()) ++failed;
    }
    std::printf("%s: %zu tests, %d failed\n", group, registry().size(), failed);
    return failed;
}
}  // namespace t

#define TEST(name)                                                                       \
    static void test_##name();                                                           \
    static t::Registrar registrar_##name(#name, &test_##name);                           \
    static void test_##name()

#define CHECK(cond)                                                                      \
    do { if (!(cond)) { std::printf("    %s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); ++t::failures_in_test(); } } while (0)
#define CHECK_EQ(a, b)                                                                   \
    do { auto va_ = (a); auto vb_ = (b);                                                 \
         if (!(va_ == vb_)) { std::printf("    %s:%d: CHECK_EQ failed: %s == %s  (%lld vs %lld)\n", __FILE__, __LINE__, #a, #b, (long long)va_, (long long)vb_); ++t::failures_in_test(); } } while (0)
#define CHECK_THROWS(expr)                                                               \
    do { bool threw_ = false; try { expr; } catch (const curef::Error&) { threw_ = true; }  \
         if (!threw_) { std::printf("    %s:%d: expected curef::Error from: %s\n", __FILE__, __LINE__, #expr); ++t::failures_in_test(); } } while (0)

#define TEST_MAIN(group) int main() { return t::run_all(group) == 0 ? 0 : 1; }

// Reproducible test data (a fixed seed: a failing test must fail the same way every run, Chapter 24)
inline std::vector<float> random_floats(std::size_t n, unsigned seed, float lo = -1.f, float hi = 1.f) {
    std::mt19937 g(seed); std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n); for (auto& x : v) x = d(g); return v;
}
inline std::vector<int> random_ints(std::size_t n, unsigned seed, int lo, int hi) {
    std::mt19937 g(seed); std::uniform_int_distribution<int> d(lo, hi);
    std::vector<int> v(n); for (auto& x : v) x = d(g); return v;
}

// Sizes that break careless code: empty, one, below/at/above a tile or block boundary, and primes.
inline const std::vector<std::size_t>& awkward_sizes() {
    static const std::vector<std::size_t> s = {0, 1, 2, 3, 31, 32, 33, 63, 64, 65, 127, 1000, 4095, 4096, 4097, 8193, 100003};
    return s;
}
inline const std::vector<unsigned>& thread_counts() { static const std::vector<unsigned> c = {1, 2, 3, 4, 8}; return c; }
```

A small framework is enough: `TEST(name)` registers a function, `CHECK`/`CHECK_EQ`/`CHECK_THROWS` record failures with file and line, and the exit code is non-zero if anything failed (that is all CTest looks at). Three rules are built into the helpers:

- **Fixed seeds.** A failing test must fail the same way on the next run (Chapter 24).
- **`awkward_sizes()`**: `0, 1, 2, 3, 31, 32, 33, 63, 64, 65, 127, 1000, 4095, 4096, 4097, 8193, 100003`. These straddle every tile edge (32, 64) and every block edge (4096). Almost every real bug in a tiled or blocked kernel appears at one of these sizes and *not* at the friendly `1024`.
- **`thread_counts()`**: `1, 2, 3, 4, 8`: includes a prime (3) and more threads than cores (8), so uneven splits and oversubscription are both exercised.

### An example: the scan tests

```cpp
// prefix sums: exact integer tests against a 64-bit reference, in place, all sizes and thread counts
#include "curef/curef.h"
#include "reference.h"
#include "test.h"
using namespace curef;

TEST(inclusive_scan_all_variants_exact) {
    for (std::size_t n : awkward_sizes()) {
        auto x = random_ints(n, 51, -50, 50);
        auto want64 = ref::inclusive_scan(x);
        std::vector<int> want(want64.begin(), want64.end()), o(n);
        const int total = inclusive_scan_seq(x.data(), o.data(), n);       CHECK(o == want); CHECK_EQ(total, n ? want.back() : 0);
        for (unsigned th : thread_counts()) {
            set_num_threads(th);
            std::fill(o.begin(), o.end(), -999);
            const int tm = inclusive_scan_mt(x.data(), o.data(), n);        CHECK(o == want); CHECK_EQ(tm, total);
        }
    }
    set_num_threads(0);
}
TEST(exclusive_scan_all_variants_exact) {
    for (std::size_t n : awkward_sizes()) {
        auto x = random_ints(n, 52, -50, 50);
        auto inc = ref::inclusive_scan(x);
        std::vector<int> want(n); for (std::size_t i = 0; i < n; ++i) want[i] = i ? static_cast<int>(inc[i - 1]) : 0;
        std::vector<int> o(n);
        const int total = exclusive_scan_seq(x.data(), o.data(), n);      CHECK(o == want); CHECK_EQ(total, n ? static_cast<int>(inc.back()) : 0);
        for (unsigned th : thread_counts()) {
            set_num_threads(th); std::fill(o.begin(), o.end(), -999);
            CHECK_EQ(exclusive_scan_mt(x.data(), o.data(), n), total);    CHECK(o == want);
        }
    }
    set_num_threads(0);
}
TEST(scans_work_in_place) {
    auto x = random_ints(20000, 53, -9, 9);
    std::vector<int> want(x.size()); inclusive_scan_seq(x.data(), want.data(), x.size());
    auto a = x; inclusive_scan_seq(a.data(), a.data(), a.size()); CHECK(a == want);
    auto b = x; inclusive_scan_mt(b.data(), b.data(), b.size());   CHECK(b == want);
    std::vector<int> wex(x.size()); exclusive_scan_seq(x.data(), wex.data(), x.size());
    auto c = x; exclusive_scan_seq(c.data(), c.data(), c.size());  CHECK(c == wex);
    auto d = x; exclusive_scan_mt(d.data(), d.data(), d.size());   CHECK(d == wex);
}
TEST(exclusive_is_shifted_inclusive) {
    std::vector<int> x = {3, 1, 4, 1, 5}, inc(5), ex(5);
    inclusive_scan_seq(x.data(), inc.data(), 5); exclusive_scan_seq(x.data(), ex.data(), 5);
    CHECK((inc == std::vector<int>{3, 4, 8, 9, 14})); CHECK((ex == std::vector<int>{0, 3, 4, 8, 9}));
}
TEST(float_scan_mt_is_reproducible_and_close) {
    auto x = random_floats(300001, 54, 0.f, 1.f);
    std::vector<float> s(x.size()), m1(x.size()), m4(x.size());
    inclusive_scan_seq(x.data(), s.data(), x.size());
    set_num_threads(1); inclusive_scan_mt(x.data(), m1.data(), x.size());
    set_num_threads(4); inclusive_scan_mt(x.data(), m4.data(), x.size());
    set_num_threads(0);
    CHECK(m1 == m4);                                                       // bit-identical across thread counts
    CHECK(verify(s.data(), m1.data(), s.size(), 1e-4, 0, "scan mt vs seq", false).pass);
}
TEST_MAIN("scan")
```

Look at what one file covers: every awkward size × every thread count, exact comparison against a reference computed independently in 64 bits, in-place operation, the total returned by the function, and a float case checking both *reproducibility* (bit-identical across thread counts) and *closeness* (tolerance against the sequential scan). The other eight test files, in the Appendix, follow the same recipe. Running the whole suite in the Release build:

```
$ ctest
...
100% tests passed, 0 tests failed out of 10
Total Test time (real) =  1.33 sec
```

(Nine test groups plus the benchmark smoke test: 10 entries.)

### Test your tests: bug injection

A test suite that has never failed has never been shown to work. `tools/mutants.sh` copies the library, injects one known bug into the copy, builds the relevant test and checks that the test **fails**:

```
#!/bin/bash
# tools/mutants.sh - "test your tests": inject a known bug into a COPY of the library and check that the suite notices.
# usage: tools/mutants.sh            (run from anywhere; nothing in include/ is modified)
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
pass=0; total=0

# mutate <name> <header> <python-replace-old> <python-replace-new> <test> <sanitizer-flags>
mutate() {
  local name=$1 header=$2 old=$3 new=$4 test=$5 san=$6
  rm -rf "$work/inc"; cp -r "$here/include" "$work/inc"
  python3 - "$work/inc/curef/$header" "$old" "$new" <<'PY'
import sys
p, old, new = sys.argv[1:4]
s = open(p).read()
assert old in s, "pattern not found: " + old
open(p, "w").write(s.replace(old, new, 1))
PY
  g++ -std=c++17 -g -O1 $san -fno-omit-frame-pointer -I"$work/inc" -I"$here/tests" "$here/tests/$test.cpp" "$here/src/parallel.cpp" -pthread -o "$work/m" || { echo "COMPILE ERROR in mutant $name"; return; }
  local out; out=$("$work/m" 2>&1); local rc=$?
  total=$((total+1))
  if [ $rc -ne 0 ]; then pass=$((pass+1)); echo "killed   $name   (exit $rc; first line: $(echo "$out" | grep -m1 -E 'FAIL|CHECK|ERROR|WARNING|corrupted' | cut -c1-90))"
  else echo "SURVIVED $name   <- the tests did not notice!"; fi
}

mutate "transpose: tile edge off by one"      transpose.h "std::min(cols, cb + TILE)"  "std::min(cols + 1, cb + TILE)" test_transpose "-fsanitize=address"
mutate "scan: block offsets not accumulated"  scan.h      "offset[b + 1] += offset[b];" "offset[b + 1] += 0;"             test_scan      ""
mutate "histogram: workers share one hist"    histogram.h "priv[w].data()"             "priv[0].data()"                  test_histogram "-fsanitize=thread"
mutate "matmul: k loop runs one short"        matmul.h    "for (std::size_t p = 0; p < k; ++p)" "for (std::size_t p = 0; p + 1 < k; ++p)" test_matmul ""
mutate "reduce: max uses < instead of >"      reduce.h    "return a < b ? b : a;"      "return a < b ? a : b;"           test_reduce    ""
mutate "compact: write pass uses wrong offset" compact.h  "std::size_t k = offset[b];" "std::size_t k = offset[0];"        test_compact   ""
mutate "conv: clamp replaced by wrap-around"  conv.h      "return i < 0 ? 0 :"         "return i < 0 ? n - 1 :"          test_conv      ""
echo "mutants killed: $pass / $total"
```

Real output:

```
killed   transpose: tile edge off by one   (exit 1; first line: ==4255==ERROR: AddressSanitizer: heap-buffer-overflow ...)
killed   scan: block offsets not accumulated   (exit 1; first line:     .../test_scan.cpp:16: CHECK_EQ failed: tm == total  (11 vs -...)
killed   histogram: workers share one hist   (exit 66; first line: WARNING: ThreadSanitizer: data race ...)
killed   matmul: k loop runs one short   (exit 1; first line:     .../test_matmul.cpp:16: CHECK failed: verify(want.data(), C.)
killed   reduce: max uses < instead of >   (exit 1; first line:     .../test_reduce.cpp:49: CHECK failed: max_sequential(x.data()
killed   compact: write pass uses wrong offset   (exit 1; first line:     .../test_compact.cpp:19: CHECK failed: std::equal(want.begin)
killed   conv: clamp replaced by wrap-around   (exit 1; first line:     .../test_conv.cpp:15: CHECK failed: verify(want.data(), o.da)
mutants killed: 7 / 7
```

Two of these deserve a comment. The **transpose** mutant is a heap overflow. *Without* the sanitizer, running the test printed only `malloc(): corrupted top size`, a crash far from the bug (the same lesson as Chapter 26's missing guard); **with ASan** it names the exact line of the bad read. The **histogram** mutant (all workers sharing one histogram with plain `++`) produces *wrong counts* in the plain build, but the interesting part is that TSan reports the race itself, whatever the counts: a data race can pass a test by luck, and TSan does not rely on luck.

This is a "mutation test" in miniature. Seven mutants is a spot check, not a proof; each new kernel should come with at least one.

---

## 27.12 Sanitizers

The requirement is a library that is **clean under ASan and UBSan** (and TSan, because it is multithreaded). With the CMake option this is two commands per build:

```
$ cmake -S . -B build-asan -G Ninja -DCUREF_SANITIZE=address,undefined -DCMAKE_BUILD_TYPE=Debug
$ cmake --build build-asan && (cd build-asan && ctest)
 1/10 Test  #1: core .............................   Passed    0.02 sec
 2/10 Test  #2: vector ...........................   Passed    0.12 sec
 3/10 Test  #3: transpose ........................   Passed    0.03 sec
 4/10 Test  #4: matmul ...........................   Passed    0.09 sec
 5/10 Test  #5: reduce ...........................   Passed    0.44 sec
 6/10 Test  #6: scan .............................   Passed    0.16 sec
 7/10 Test  #7: histogram ........................   Passed    0.68 sec
 8/10 Test  #8: conv .............................   Passed    0.13 sec
 9/10 Test  #9: compact ..........................   Passed    0.27 sec
10/10 Test #10: bench_smoke ......................   Passed   16.50 sec

100% tests passed, 0 tests failed out of 10
```

```
$ cmake -S . -B build-tsan -G Ninja -DCUREF_SANITIZE=thread -DCMAKE_BUILD_TYPE=Debug
$ cmake --build build-tsan && (cd build-tsan && ctest)
100% tests passed, 0 tests failed out of 10
Total Test time (real) =  39.08 sec
```

Notes:

- The `bench_smoke` test takes 16 s under ASan (about 15× slower than the Release run): the whole benchmark machinery, including the 64 MiB arrays, runs under instrumentation. That is the cost of looking at every memory access.
- **ASan and TSan cannot be combined** in one binary; that is why they are two builds.
- The sanitizer builds also run with **`CUREF_ASSERT` enabled** (Debug), so the internal invariants are checked in the same runs.
- A *clean* result is meaningful only because of Section 27.11: the tests reach the awkward sizes where overflows would occur, and the injected bugs were detected.

---

## 27.13 Benchmarks: the CPU baseline

### The harness

```cpp
// bench_all.cpp - benchmark every kernel, sequential vs multithreaded, with GB/s and GFLOP/s.
//   usage: bench_all [filter]     (only run benchmarks whose name contains `filter`)   env: CUREF_BENCH_QUICK=1 for a short run
// The numbers are the CPU BASELINE the GPU versions must beat. Bytes and flops per call are counted by hand (comments).
#include <cstdlib>
#include <cstring>
#include <string>
#include "curef/bench.h"
#include "curef/curef.h"
#include <random>
using namespace curef;

// (the benchmark has no test.h: tiny local data generators, fixed seeds)
static std::vector<float> random_floats_for_bench(std::size_t n, unsigned seed) {
    std::mt19937 g(seed); std::uniform_real_distribution<float> d(-1.f, 1.f); std::vector<float> v(n); for (auto& x : v) x = d(g); return v;
}
static std::vector<int> random_ints_for_bench(std::size_t n, unsigned seed, int lo, int hi) {
    std::mt19937 g(seed); std::uniform_int_distribution<int> d(lo, hi); std::vector<int> v(n); for (auto& x : v) x = d(g); return v;
}

static std::string g_filter;
static bool wanted(const std::string& n) { return g_filter.empty() || n.find(g_filter) != std::string::npos; }
static bench::Options opts() {
    bench::Options o;
    if (std::getenv("CUREF_BENCH_QUICK")) { o.warmup = 1; o.min_reps = 3; o.min_total_ms = 20; }
    return o;
}
template <class F> static void go(const std::string& name, F&& f, double bytes, double flops) {
    if (!wanted(name)) return;
    bench::print(bench::run(name, f, bytes, flops, opts()));
}
static Buffer<float> rnd(std::size_t n, unsigned seed) { auto v = random_floats_for_bench(n, seed); return Buffer<float>(v); }

int main(int argc, char** argv) {
    if (argc > 1) g_filter = argv[1];
    std::printf("curef benchmark  |  hardware threads: %u  |  C++ %ld  |  %s\n", hardware_threads(), __cplusplus,
#ifdef NDEBUG
                "NDEBUG (release)"
#else
                "DEBUG build: numbers are not meaningful!"
#endif
    );
    bench::print_header();
    const std::size_t N = std::size_t(1) << 24;                    // 16M floats = 64 MiB per array

    { // vector add: reads 2 arrays, writes 1 -> 12 bytes/element; 1 flop/element
        Buffer<float> a = rnd(N, 1), b = rnd(N, 2), c(N);
        go("vector_add seq",   [&] { vector_add(a.data(), b.data(), c.data(), N); },    12.0 * N, 1.0 * N);
        go("vector_add mt",    [&] { vector_add_mt(a.data(), b.data(), c.data(), N); }, 12.0 * N, 1.0 * N);
        // saxpy: reads x and y, writes y -> 12 bytes/element; 2 flops/element
        go("saxpy seq",        [&] { saxpy(1.0001f, a.data(), c.data(), N); },          12.0 * N, 2.0 * N);
        go("saxpy mt",         [&] { saxpy_mt(1.0001f, a.data(), c.data(), N); },       12.0 * N, 2.0 * N);
    }
    { // transpose 4096 x 4096: reads 1 array and writes 1 -> 8 bytes/element, no flops
        const std::size_t R = 4096; Buffer<float> in = rnd(R * R, 3), out(R * R);
        go("transpose naive",      [&] { transpose_naive(in.data(), out.data(), R, R); },               8.0 * R * R, 0);
        go("transpose tiled<32>",  [&] { transpose_tiled<float, 32>(in.data(), out.data(), R, R); },    8.0 * R * R, 0);
        go("transpose mt<32>",     [&] { transpose_mt<float, 32>(in.data(), out.data(), R, R); },       8.0 * R * R, 0);
    }
    { // matmul 512^3: 2*m*n*k flops; minimum traffic = read A, B and write C once = 12 bytes per matrix element
        const std::size_t M = 512; Buffer<float> A = rnd(M * M, 4), B = rnd(M * M, 5), C(M * M);
        const double fl = 2.0 * M * M * M, by = 3.0 * 4 * M * M;
        go("matmul naive (ijk)",    [&] { matmul_naive(A.data(), B.data(), C.data(), M, M, M); },             by, fl);
        go("matmul reordered (ikj)",[&] { matmul_reordered(A.data(), B.data(), C.data(), M, M, M); },         by, fl);
        go("matmul tiled<64>",      [&] { matmul_tiled<float, 64>(A.data(), B.data(), C.data(), M, M, M); },  by, fl);
        go("matmul mt<64>",         [&] { matmul_mt<float, 64>(A.data(), B.data(), C.data(), M, M, M); },     by, fl);
    }
    { // reductions: read N floats; N-1 flops
        Buffer<float> x = rnd(N, 6); volatile float sink = 0;
        go("sum sequential", [&] { sink = sum_sequential(x.data(), N); },   4.0 * N, 1.0 * N);
        go("sum pairwise",   [&] { sink = sum_pairwise<float>(x.data(), N); }, 4.0 * N, 1.0 * N);
        go("sum mt",         [&] { sink = sum_mt(x.data(), N); },           4.0 * N, 1.0 * N);
        go("max sequential", [&] { sink = max_sequential(x.data(), N); },   4.0 * N, 1.0 * N);
        go("max mt",         [&] { sink = max_mt(x.data(), N); },           4.0 * N, 1.0 * N);
    }
    { // scan: reads N ints and writes N ints (mt version reads twice)
        auto v = random_ints_for_bench(N, 7, -3, 3); Buffer<int> x(v), o(N);
        go("inclusive scan seq", [&] { inclusive_scan_seq(x.data(), o.data(), N); }, 8.0 * N, 1.0 * N);
        go("inclusive scan mt",  [&] { inclusive_scan_mt(x.data(), o.data(), N); },  8.0 * N, 1.0 * N);
    }
    { // histogram of bytes: reads N bytes (the bin updates are cache-resident)
        const std::size_t NB = std::size_t(1) << 24; Buffer<unsigned char> d(NB);
        unsigned s = 12345; for (std::size_t i = 0; i < NB; ++i) { s = s * 1664525u + 1013904223u; d[i] = static_cast<unsigned char>(s >> 24); }
        std::uint32_t h[256];
        go("histogram seq", [&] { histogram(d.data(), NB, 256, h); },    1.0 * NB, 0);
        go("histogram mt",  [&] { histogram_mt(d.data(), NB, 256, h); }, 1.0 * NB, 0);
    }
    { // conv 2048^2, 5x5 filter: 2*25 flops per pixel; traffic = read + write the image once
        const std::size_t R = 2048; Buffer<float> in = rnd(R * R, 8), out(R * R); std::vector<float> f(25, 0.04f);
        go("conv2d 5x5 seq", [&] { conv2d(in.data(), out.data(), R, R, f.data(), 5); },    8.0 * R * R, 50.0 * R * R);
        go("conv2d 5x5 mt",  [&] { conv2d_mt(in.data(), out.data(), R, R, f.data(), 5); }, 8.0 * R * R, 50.0 * R * R);
        go("box_blur r=2 seq", [&] { box_blur(in.data(), out.data(), R, R, 2); },          8.0 * R * R, 12.0 * R * R);
        go("box_blur r=2 mt",  [&] { box_blur_mt(in.data(), out.data(), R, R, 2); },       8.0 * R * R, 12.0 * R * R);
    }
    { // compaction keeping ~50 %: reads N floats, writes N/2
        Buffer<float> x = rnd(N, 9), o(N);
        auto pred = [](float v) { return v > 0.f; };
        go("compact seq", [&] { compact(x.data(), o.data(), N, pred); },    6.0 * N, 0);
        go("compact mt",  [&] { compact_mt(x.data(), o.data(), N, pred); }, 6.0 * N, 0);
    }
    return 0;
}
```

The harness itself (`bench.h`) is Chapter 25's: unmeasured warm-up, repeat until both a minimum count and a minimum total time are reached, report **min, median, standard deviation and the coefficient of variation**, and flag a result as noisy when `cv > 5%`. The new part is the **work accounting**: for every benchmark the program states, in a comment, how many bytes the kernel *must* move and how many floating-point operations it *must* do:

| Kernel | Bytes per call | Flops per call |
|---|---|---|
| vector add (n floats) | `12 n` (read a, read b, write c) | `n` |
| SAXPY | `12 n` (read x, read y, write y) | `2 n` |
| transpose (R×R) | `8 R²` | 0 |
| matmul (M³) | `12 M²` (each matrix once: the *minimum*) | `2 M³` |
| sum, max | `4 n` | `n` |
| scan | `8 n` | `n` |
| histogram (bytes) | `n` | 0 |
| conv 5×5 | `8 R²` | `50 R²` |
| compact (50 %) | `6 n` (read all, write half) | 0 |

**GB/s = bytes ÷ time** and **GFLOP/s = flops ÷ time**. These are *effective* rates computed from the minimum traffic, so a kernel that moves more than the minimum shows a lower number than the hardware really sustains. Use the GB/s column for **bandwidth-bound** kernels (vector add, transpose, reductions, scan, compaction) and the GFLOP/s column for **compute-bound** ones (matmul, convolution). Quoting GFLOP/s for vector add, or GB/s for matmul, is the classic way to produce a number that looks impressive and means nothing.

### The results

`./bench_all` in the Release build (`-O3 -DNDEBUG`), real output from this session:

```
curef benchmark  |  hardware threads: 2  |  C++ 201703  |  NDEBUG (release)
benchmark                       reps     min ms  median ms  stddev ms     cv %      GB/s   GFLOP/s
vector_add seq                    13    15.1444    15.5720     0.8702     5.48     12.93      1.08  <- noisy (cv > 5%)
vector_add mt                     27     6.6170     7.5252     0.5646     7.60     26.75      2.23  <- noisy (cv > 5%)
saxpy seq                         20     9.6678     9.9623     0.2871     2.86     20.21      3.37
saxpy mt                          58     2.7135     3.1719     0.8726    25.19     63.47     10.58  <- noisy (cv > 5%)
transpose naive                   10   140.0652   143.3298     5.4012     3.74      0.94         -
transpose tiled<32>               10    75.7207    78.5793     2.0899     2.65      1.71         -
transpose mt<32>                  10    38.1330    39.1020     0.9966     2.53      3.43         -
matmul naive (ijk)                10    35.2262    36.5657     1.9163     5.13      0.09      7.34  <- noisy (cv > 5%)
matmul reordered (ikj)            14    14.0706    15.0018     1.3726     8.89      0.21     17.89  <- noisy (cv > 5%)
matmul tiled<64>                  12    14.3956    15.2727     4.4667    25.55      0.21     17.58  <- noisy (cv > 5%)
matmul mt<64>                     18     8.8876    11.2528     1.1003     9.79      0.28     23.86  <- noisy (cv > 5%)
sum sequential                    15    12.9210    13.5283     1.0666     7.68      4.96      1.24  <- noisy (cv > 5%)
sum pairwise                      31     5.7952     6.3727     0.6876    10.50     10.53      2.63  <- noisy (cv > 5%)
sum mt                            29     6.3146     7.0572     0.6089     8.57      9.51      2.38  <- noisy (cv > 5%)
max sequential                    10    21.4776    22.0842     0.3945     1.78      3.04      0.76
max mt                            18    10.9903    11.3731     0.3375     2.95      5.90      1.48
inclusive scan seq                14    14.8150    15.1492     0.2167     1.43      8.86      1.11
inclusive scan mt                 29     5.9224     6.7877     0.7158    10.15     19.77      2.47  <- noisy (cv > 5%)
histogram seq                     31     6.3575     6.6136     0.1454     2.19      2.54         -
histogram mt                      37     5.0577     5.3845     0.2352     4.34      3.12         -
conv2d 5x5 seq                    10    35.6064    36.4005     0.7643     2.09      0.92      5.76
conv2d 5x5 mt                     10    24.1144    25.2144     1.3701     5.37      1.33      8.32  <- noisy (cv > 5%)
box_blur r=2 seq                  15    12.2274    12.8623     2.4829    18.05      2.61      3.91  <- noisy (cv > 5%)
box_blur r=2 mt                   19     9.1017    11.0419     1.5157    13.74      3.04      4.56  <- noisy (cv > 5%)
compact seq                       10    89.9628    92.8163     1.7266     1.86      1.08         -
compact mt                        10    51.4258    57.0761     2.6879     4.83      1.76         -
```

(Sizes: `2^24` floats for the 1-D kernels, 4096×4096 transpose, 512³ matmul, `2^24` bytes for the histogram, 2048² image. A second run gives different digits: this VM is noisy. Treat differences under about 20 % as noise.)

### Reading the table

What the numbers support:

- **Tiling pays for transpose.** Naive → tiled is **1.8×** (0.94 → 1.71 GB/s), and the threaded version doubles that again (3.43). All three are far below the 13–60 GB/s of the streaming kernels, because the transpose's scattered access pattern wastes most of every cache line it loads. This is the number the CUDA tiled transpose must beat.
- **Loop order is the big matmul lever.** `ikj` is **2.4×** faster than `ijk` (7.3 → 17.9 GFLOP/s) with identical arithmetic. The tiled version was **not** faster than `ikj` at 512×512 (17.6 vs 17.9): B is only 1 MiB, which fits in this machine's 4 MiB L2, so there was little cache trouble left to fix. (My explanation; I did not measure cache misses. Exercise 9 repeats it at 2048, where it should matter.) Two threads gave 1.3× on a noisy row.
- **Pairwise summation is faster *and* more accurate than the sequential sum** (6.4 ms against 13.5 ms, and `10^-6` against `15 %` error in Section 27.6). A plausible reason: the sequential loop is one long chain of dependent additions, while the pairwise recursion produces many short independent chains the CPU can overlap. I did not inspect the assembly or count cycles, so treat that as a hypothesis. In the GPU world this is the familiar result that the *tree* reduction is both the fast and the accurate shape.
- **`max` is slower than `sum`** (3.0 against 5.0 GB/s sequentially). The NaN-ignoring rule adds comparisons and branches per element; a rule that costs something should be chosen on purpose.
- **Scan, threaded: 2.2×** on 2 threads despite reading the input twice.
- **The algorithm beat the threads for blur.** `box_blur` (two 1-D passes) takes 12.9 ms *sequentially* against 36.4 ms for the direct 5×5 `conv2d`; going from 1 to 2 threads gave only 1.4× for conv. (The two are not the same filter size: radius 2 is 5×5, so the comparison is fair.)
- **Compaction is the slowest kernel in GB/s** (1.1 GB/s sequentially; about 5.5 ns per element). The loop contains a data-dependent branch on a random 50 % predicate, which the CPU's branch predictor cannot learn; a misprediction costs on the order of ten cycles. (Again my reading, not a measurement.) The GPU formulation, flags → scan → scatter, has no data-dependent branch, which is one reason the scan pattern is worth the trouble.

What the numbers do **not** explain, and I did not run down:

- **SAXPY threaded reached 63 GB/s, more than twice what vector add reached (27 GB/s) with identical traffic, and from 2 threads.** Probably the 260 MiB L3 serving part of the 128 MiB working set, plus the fact that `c` in vector add is written without having been read (so the real memory traffic is higher than the 12 bytes per element I credit it with). This is why Section 27.0 warns that these are not DRAM bandwidths.
- **Histogram threaded only reached 1.2×.** With bytes drawn uniformly from 256 values the updates are cache-resident, so I expected more.
- **Two threads rarely gave 2×.** Plenty of rows show 1.2–1.5×; on a 2-vCPU VM with noisy neighbours I would not read much into it.

> **How to use this table.** It is the baseline for your GPU versions. When your CUDA transpose reports, say, 300 GB/s, the right comparison is against the *effective bandwidth of the same kernel here* (1.7 or 3.4 GB/s) and against the **peak bandwidth of the GPU**, which you can look up for the device. The first tells you what you gained over the CPU; the second tells you how much you left on the table.

---

## 27.14 Porting to CUDA: the oracle at work

The outcome promised at the start of this chapter is a library "ready for the GPU versions". Here is what that means in practice. `port/port_demo.cu` ports **four** kernels and checks each one against the library, using the same inputs and the same rules as the tests:

```cpp
// port_demo.cu - four CUDA kernels ported from the curef CPU library, each verified against its CPU original.
//
//   CPU (curef)                       CUDA kernel below                      what changed
//   saxpy(alpha, x, y, n)             saxpy_kernel                           the i-loop became "one thread per i"
//   transpose_tiled<T,TILE>           transpose_kernel<TILE>                 the tile became __shared__ (+1 padding column)
//   sum_pairwise / sum_mt             block_sum_kernel + host combine        the pairwise tree became a shared-memory tree
//   histogram_mt                      histogram_kernel                       the per-worker histogram became a per-block one
//
// The CPU library is the ORACLE: same inputs, same tolerance rules (Chapters 24 and 27). Runs on the CPU through the
// Chapter 26 emulator (port/run.sh emu) and is type-checked by clang's CUDA front end (port/run.sh check).
#include <cstdio>
#include <vector>
#include "curef/curef.h"
#include "device_buffer.h"

// ------------------------------------------------------------------------------------------------ saxpy
__global__ void saxpy_kernel(std::size_t n, float alpha, const float* x, float* y) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = alpha * x[i] + y[i];                                   // the guard: the grid is rounded UP (ceil_div)
}

// ------------------------------------------------------------------------------------------------ transpose
// Each block handles a TILE x TILE tile: coalesced read, transpose in shared memory, coalesced write.
// The +1 pads each shared row so that column reads hit different banks (Chapter 26's bank-conflict note).
template <int TILE>
__global__ void transpose_kernel(const float* in, float* out, int rows, int cols) {
    __shared__ float tile[TILE][TILE + 1];
    int c = blockIdx.x * TILE + threadIdx.x;                                 // input column
    int r = blockIdx.y * TILE + threadIdx.y;                                 // input row
    if (r < rows && c < cols) tile[threadIdx.y][threadIdx.x] = in[r * cols + c];
    __syncthreads();                                                         // every thread reaches this, even those outside the matrix
    int oc = blockIdx.y * TILE + threadIdx.x;                                // output column = input row
    int orow = blockIdx.x * TILE + threadIdx.y;                              // output row    = input column
    if (orow < cols && oc < rows) out[orow * rows + oc] = tile[threadIdx.x][threadIdx.y];
}

// ------------------------------------------------------------------------------------------------ block sum
// Grid-stride loop: each thread sums several elements, then a shared-memory tree reduces the block. One partial per block.
// The tree is FIXED (stride halves each step), so the result is the same on every run: reproducible, like sum_mt.
constexpr int kBlock = 256;
__global__ void block_sum_kernel(std::size_t n, const float* x, float* partial) {
    __shared__ float s[kBlock];
    float acc = 0.f;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
        acc += x[i];
    s[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();                                                     // OUTSIDE the if: all threads must reach the barrier
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = s[0];
}

// ------------------------------------------------------------------------------------------------ histogram
// Per-block histogram in shared memory (fast atomics), merged into the global one with one atomicAdd per bin per block.
constexpr int kBins = 256;
__global__ void histogram_kernel(std::size_t n, const unsigned char* data, unsigned* hist) {
    __shared__ unsigned local[kBins];
    for (int b = threadIdx.x; b < kBins; b += blockDim.x) local[b] = 0;
    __syncthreads();
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
        atomicAdd(&local[data[i]], 1u);
    __syncthreads();
    for (int b = threadIdx.x; b < kBins; b += blockDim.x) atomicAdd(&hist[b], local[b]);
}

// ------------------------------------------------------------------------------------------------ host: run + verify
static int g_failures = 0;
static void report(bool ok, const char* what) { std::printf("%-44s %s\n", what, ok ? "PASS" : "FAIL"); if (!ok) ++g_failures; }

int main() {
    using namespace curef;

    // --- saxpy: n is NOT a multiple of the block size
    for (std::size_t n : {std::size_t(1), std::size_t(255), std::size_t(256), std::size_t(257), std::size_t(10007)}) {
        std::vector<float> x(n), y0(n);
        for (std::size_t i = 0; i < n; ++i) { x[i] = float(i % 17) * 0.5f; y0[i] = float(i % 5) - 2.f; }
        std::vector<float> cpu = y0;
        saxpy(2.5f, x.data(), cpu.data(), n);                                // the oracle
        DeviceBuffer<float> dx(n), dy(n);
        dx.copy_from_host(x); dy.copy_from_host(y0);
        const unsigned blocks = static_cast<unsigned>(ceil_div(n, 256));
        saxpy_kernel<<<blocks, 256>>>(n, 2.5f, dx.get(), dy.get());
        CUDA_CHECK_KERNEL();
        auto gpu = dy.to_host();
        char name[64]; std::snprintf(name, sizeof name, "saxpy n=%zu", n);
        report(verify(cpu.data(), gpu.data(), n, 1e-6, 1e-7, name, false).pass, name);
    }

    // --- transpose: awkward shape (not a multiple of the tile)
    {
        const int rows = 37, cols = 53; constexpr int TILE = 16;
        std::vector<float> in(rows * cols); for (int i = 0; i < rows * cols; ++i) in[i] = float(i);
        std::vector<float> cpu(in.size());
        transpose_tiled<float, TILE>(in.data(), cpu.data(), rows, cols);
        DeviceBuffer<float> din(in.size()), dout(in.size());
        din.copy_from_host(in); dout.zero();
        dim3 block(TILE, TILE), grid(static_cast<unsigned>(ceil_div(cols, TILE)), static_cast<unsigned>(ceil_div(rows, TILE)));
        transpose_kernel<TILE><<<grid, block>>>(din.get(), dout.get(), rows, cols);
        CUDA_CHECK_KERNEL();
        auto gpu = dout.to_host();
        report(gpu == cpu, "transpose 37x53, tile 16 (exact)");
    }

    // --- block sum: the host combines the per-block partials with the library's own pairwise sum
    {
        const std::size_t n = 100003;
        auto x = std::vector<float>(n); for (std::size_t i = 0; i < n; ++i) x[i] = 0.001f * float(i % 1000);
        const float cpu_seq = sum_sequential(x.data(), n), cpu_mt = sum_mt(x.data(), n);
        const unsigned blocks = 32;
        DeviceBuffer<float> dx(n), dpart(blocks);
        dx.copy_from_host(x);
        block_sum_kernel<<<blocks, kBlock>>>(n, dx.get(), dpart.get());
        CUDA_CHECK_KERNEL();
        auto part = dpart.to_host();
        const float gpu = sum_pairwise<float>(part.data(), part.size());
        // three different summation orders -> compare with a tolerance (never ==): Chapter 24
        const float* c1 = &cpu_seq; const float* c2 = &cpu_mt;
        report(verify(c1, &gpu, 1, 1e-5, 0, "sum", false).pass, "block sum vs sum_sequential (rtol 1e-5)");
        report(verify(c2, &gpu, 1, 1e-5, 0, "sum", false).pass, "block sum vs sum_mt (rtol 1e-5)");
        // reproducibility: run the kernel again, the answer must be bit-identical
        DeviceBuffer<float> dpart2(blocks);
        block_sum_kernel<<<blocks, kBlock>>>(n, dx.get(), dpart2.get());
        CUDA_CHECK_KERNEL();
        auto part2 = dpart2.to_host();
        report(part == part2, "block sum is reproducible run to run");
    }

    // --- histogram: integer counts must match EXACTLY
    {
        const std::size_t n = 50021; std::vector<unsigned char> d(n);
        unsigned s = 7; for (auto& v : d) { s = s * 1664525u + 1013904223u; v = static_cast<unsigned char>(s >> 24); }
        std::vector<std::uint32_t> cpu(kBins); histogram(d.data(), n, kBins, cpu.data());
        DeviceBuffer<unsigned char> dd(n); DeviceBuffer<unsigned> dh(kBins);
        dd.copy_from_host(d); dh.zero();
        histogram_kernel<<<16, kBlock>>>(n, dd.get(), dh.get());
        CUDA_CHECK_KERNEL();
        auto gpu = dh.to_host();
        report(verify_exact(cpu.data(), gpu.data(), kBins, "histogram", false), "histogram 256 bins (exact)");
    }

    std::printf("%s\n", g_failures ? "SOME PORTS DISAGREE WITH THE CPU LIBRARY" : "all ports agree with the CPU library");
    return g_failures ? 1 : 0;
}
```

### The port, kernel by kernel

| CPU (curef) | CUDA kernel | What changed | What the library supplied |
|---|---|---|---|
| `saxpy` | `saxpy_kernel` | the loop became "one thread per `i`", guarded by `if (i < n)` | the expected values; the awkward sizes 1, 255, 256, 257 (a block boundary) |
| `transpose_tiled<T,TILE>` | `transpose_kernel<TILE>` | the tile became `__shared__ float tile[TILE][TILE+1]`; a barrier separates the write and the read; the `+1` pads rows so column accesses fall in different banks | exact answer on a 37×53 matrix (not a multiple of the tile) |
| `sum_pairwise` / `sum_mt` | `block_sum_kernel` + host combine | the tree moved into `__shared__` memory; `__syncthreads()` sits **outside** the `if` so all threads reach it | two CPU sums as references, compared with a tolerance; a run-to-run check |
| `histogram_mt` | `histogram_kernel` | private-per-worker became shared-per-block with `atomicAdd` | an exact answer; the integer result must match bit for bit |

The pattern in `main` is the same four lines every time: **(1)** compute the oracle on the CPU with the library, **(2)** copy inputs to `DeviceBuffer`s (Chapter 26's RAII wrapper), **(3)** launch and call `CUDA_CHECK_KERNEL()` (launch error *and* run-time error), **(4)** copy back and compare, **exactly** for integers and by tolerance for floats.

### Running it

Without a GPU the file runs through the Chapter 26 emulator and is type-checked by clang's CUDA front end:

```
$ port/run.sh emu
saxpy n=1                                    PASS
saxpy n=255                                  PASS
saxpy n=256                                  PASS
saxpy n=257                                  PASS
saxpy n=10007                                PASS
transpose 37x53, tile 16 (exact)             PASS
block sum vs sum_sequential (rtol 1e-5)      PASS
block sum vs sum_mt (rtol 1e-5)              PASS
block sum is reproducible run to run         PASS
histogram 256 bins (exact)                   PASS
all ports agree with the CPU library

$ port/run.sh check          # clang -x cuda, host pass and device pass: no diagnostics, exit status 0
```

The emulated run was also clean under `-fsanitize=address,undefined`.

**The oracle catches a wrong port.** I changed one index in the transpose kernel (read the tile as `tile[threadIdx.y][threadIdx.x]` instead of `tile[threadIdx.x][threadIdx.y]`, which forgets to transpose inside the tile):

```
transpose 37x53, tile 16 (exact)             FAIL
SOME PORTS DISAGREE WITH THE CPU LIBRARY
```

And I deleted the guard from `saxpy_kernel` (`if (i < n)` became `if (true)`). The plain emulated run **did not finish in 5 minutes** (memory was corrupted and the program went somewhere unpleasant), which is the Chapter 26 lesson again; under ASan the same mutant stops immediately:

```
==15002==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x502000000074 ...
READ of size 4 at 0x502000000074 thread T2
    #0 ... in saxpy_kernel(unsigned long, float, float const*, float*) .../prog.cpp:19
```

With a real GPU the equivalent tools are `compute-sanitizer` (memory errors, races, barrier misuse) and `cuda-gdb`; I am quoting the CUDA toolkit documentation for those and have **not** run them.

### What you need on a real machine (untested here)

```
# files to copy for the emulator route: from the Chapter 26 appendix (Section 26.13):
#   port/rig/{cuda_emu.h, cu2cpp.py, run_emu.sh, clang_cuda_stub.h, syntax_check.sh, cuda_check.h, device_buffer.h,
#             emu_include/cuda_runtime.h, stub_include/cuda_runtime.h}

# with a CUDA toolkit (UNTESTED here):
$ nvcc -std=c++17 -O2 -I include port/port_demo.cu src/parallel.cpp -o port_demo && ./port_demo
```

The same `.cu` source is meant to build both ways: `#include <cuda_runtime.h>` finds the real header under `nvcc` and `rig/emu_include/cuda_runtime.h` under the emulator.

### Your porting checklist (use it for every kernel)

1. **Oracle first.** Run the CPU version on the test input; keep its output.
2. **Same signature.** Pointers + dimensions. If the CPU function needs a different signature than the kernel, the CPU version was not written in a portable shape.
3. **Guard** every thread that can fall outside the data (`if (i < n)`, and 2-D: `r < rows && c < cols`).
4. **Barriers** reached by every thread of the block, never inside a branch that some threads skip.
5. **Awkward sizes** from the CPU test list: 1, a block minus one, a block, a block plus one, a prime.
6. **Integers exact, floats by tolerance**, with the tolerance justified (Chapter 24).
7. **Run twice, compare bit for bit** if the kernel claims to be reproducible; if it uses atomics on floats, it is *not*, and the check must be a tolerance.
8. **Only then time it**, with events, a warm-up and a median (Chapter 25), against the baseline table of Section 27.13.

---

## 27.15 Hands-On Labs

**Lab 1 — Build it and run it (45 min).** Create the tree, paste the files, then:

```
cmake -S . -B build -G Ninja               # or omit -G Ninja to use make
cmake --build build
(cd build && ctest --output-on-failure)
./build/bench_all                          # Release by default
./build/bench_all transpose                # only benchmarks whose name contains "transpose"
```

Expected: `100% tests passed, 0 tests failed out of 10`. Check that there are **no warnings**: rebuild with `-DCUREF_WERROR=ON`.

**Lab 2 — The sanitizer builds (45 min).** Make `build-asan` (`address,undefined`) and `build-tsan` (`thread`), both `Debug`, and run `ctest` in each. Then break something on purpose (for example change `std::min(cols, cb + TILE)` to `std::min(cols + 1, cb + TILE)` in `transpose.h`) and read what each tool says *and where*.

**Lab 3 — Run the mutants (30 min).** `tools/mutants.sh`. Then add **three mutants of your own** (a wrong `<=`, a missing guard, a swapped argument) for kernels of your choice. Any that *survive* point to a test that needs strengthening: write that test.

**Lab 4 — Thread-count reproducibility (45 min).** In `reduce.h`, add `sum_mt_naive_chunks`, which splits the array into `num_threads()` equal chunks and sums each. Write a test that checks it against 1, 2, 3, 4 and 8 threads **bit for bit** and watch it fail. Then explain, from Chapter 24, why `sum_mt` does not.

**Lab 5 — Add a kernel (2 hours).** Implement **`dot(x, y, n)`** (dot product): sequential and `_mt`, reproducible. Write the independent reference (long double), the tests (awkward sizes, thread counts, a NaN case), a benchmark row (bytes `8 n`, flops `2 n`), an instantiation line in `instantiate.cpp`, and a **mutant**. Then port it to CUDA following the `block_sum_kernel` pattern.

**Lab 6 — Port one more kernel (2–3 hours).** Port `inclusive_scan_seq` for **one block** (up to 256 elements, in `__shared__` memory, with the Hillis–Steele step `x[i] += x[i - stride]`, doubling `stride`; mind the read/write race: you need two barriers per step or a second buffer). Verify with `verify_exact` against the library for sizes 1, 255, 256.

---

## 27.16 Common Pitfalls

1. **A "reference" that shares code with the kernel.** A bug in both passes the test. Write references differently, and slowly.
2. **Testing only friendly sizes.** `1024` hides every edge bug. Always include `0`, `1`, `tile ± 1` and a prime.
3. **`==` on floating point** (except where the same arithmetic in the same order is *guaranteed*, as for the thread-count checks here). Choose `rtol` and `atol` with a reason.
4. **A thread count that changes the answer.** Dividing work into `n / threads` pieces makes the result depend on the machine. Fix the block size.
5. **Sanitizer flag on the compile line only.** It must be on the link line too (`target_link_options`).
6. **`-fsanitize-recover` left at its default**: UBSan prints and the test "passes". Use `-fno-sanitize-recover=all` in CI builds.
7. **Benchmarking a Debug build.** The program warns you in its first line; believe it.
8. **Comparing speed of code the compiler specialised differently** (Section 27.9). Before concluding "algorithm A is faster", check whether a size or flag is a compile-time constant in one version and not in the other.
9. **Quoting GB/s for a compute-bound kernel** (or GFLOP/s for a bandwidth-bound one).
10. **A noisy benchmark treated as a measurement.** Look at `cv %`, repeat the run, and do not trust differences below the noise.
11. **A predicate with side effects in `compact_mt`**, which runs it twice per element.
12. **Template code that is never instantiated.** It may not compile at all and nobody knows. Keep `instantiate.cpp` current.
13. **Skipping the port check on awkward sizes** because "the grid formula is right". The guard is what makes the last block correct.

---

## 27.17 Exercises

1. **Read the code.** In `parallel_for_blocks_tid`, why does the calling thread also run `worker(0)`? What would change if it only waited?
2. **Predict, then run.** Without running it, predict the relative error of `sum_sequential` for `2^20` copies of `0.1f`, then compute it. At what `n` does the float running sum of `0.1f` stop changing?
3. **Tile sizes.** Benchmark `transpose_tiled<T, TILE>` for `TILE` = 4, 8, 16, 32, 64, 128 on 4096². Plot GB/s against `TILE`. Explain the shape (Chapter 21: cache lines and sizes).
4. **Hit the noise.** Run `bench_all saxpy` five times and compute the spread of the median. How much of a speed-up would you need to see before believing it?
5. **Thread scaling.** Set `set_num_threads` to 1, 2 and 4 in a small program and measure `matmul_mt` at 1024³. Compute the parallel efficiency `T1 / (p · Tp)`. What limits it on your machine?
6. **Integer sum overflow.** `sum_mt<int>` on a large array of large values overflows (undefined behaviour for signed `int`). Make UBSan report it, then change the accumulator type of the kernel (a second template parameter) so the sum is done in `long long`.
7. **A second NaN policy.** Add `max_propagate_nan` (any NaN makes the answer NaN) with tests. Which policy does CUDA's `fmaxf` follow? (Look it up in the documentation and state which source you used.)
8. **Strided histogram.** Extend `histogram` to take a **bin width** for `float` data (`bin = (x - lo) / width`). Which inputs are dangerous (negative, NaN, huge)? Test each.
9. **Does tiling ever win?** Repeat the matmul benchmark at 1024 and 2048. At what size does `matmul_tiled` overtake `matmul_reordered` on your machine, if ever? Does the tile size (32, 64, 128) matter?
10. **Branch-free compaction.** Rewrite `compact` as `out[k] = in[i]; k += pred(in[i]);` (write always, advance conditionally). Benchmark against the branchy one at 50 % selectivity. Is `out` large enough in every case? (Hint: what happens at the last element?)
11. **Separable filters.** Implement `conv2d_separable(in, out, rows, cols, fx, fy, k)` with two 1-D filters, and show that it equals `conv2d` with the outer product `fy ⊗ fx`, with a tolerance.
12. **Chase an unexplained number.** Section 27.9 leaves a one-thread penalty (44 ms for `conv2d_mt` with one thread against 33 ms for `conv2d`). Using `-fopt-info-vec-optimized` and `perf`-style counters (or just experiments: block size, restrict, `-O2` against `-O3`), find the cause and report what you found.
13. **Add `Buffer2D<T>`.** A thin wrapper over `Buffer<T>` with `rows`, `cols`, `operator()(r, c)` and a `pitch`. Port `transpose` to use it. Why do CUDA programmers care about pitch (`cudaMallocPitch`)?
14. **GPU preview.** Write the CUDA kernel for `exclusive_scan` of one block of 256 elements (Blelloch up-sweep/down-sweep), and verify it through the emulator against `exclusive_scan_seq`. What goes wrong if `__syncthreads()` is missing between the two sweeps?
15. **Continuous integration.** Write a script that does the five builds (Release `-Werror`, ASan+UBSan, TSan, `tools/mutants.sh`, `port/run.sh emu`) and exits non-zero if any fails. What is the smallest set you would run on every commit?

---

## 27.18 Quiz

1. Why is the library written with raw-pointer-plus-dimensions signatures rather than `std::vector` or `Buffer<T>` parameters?
2. What is the difference between `CUREF_REQUIRE` and `CUREF_ASSERT`, and when would you use each?
3. Why is `sum_mt` bit-identical for every thread count, while "split into `n / threads` chunks" is not?
4. Why does the test list include sizes like 31, 32, 33, 4095, 4096, 4097?
5. What makes a good test reference? Give two techniques used in `reference.h`.
6. A float result should be compared with a tolerance, an integer result exactly. Why not `==` for floats?
7. What does `-fno-sanitize-recover=all` do, and why does CTest need it?
8. Why can ASan and TSan not be used in the same build?
9. The injected transpose bug printed `malloc(): corrupted top size` without a sanitizer. Why does that message not point at the bug?
10. In `histogram_mt`, why does each worker get a private histogram instead of one shared one with atomics?
11. What is the role of the three phases in `exclusive_scan_mt`, and which of them is serial?
12. Why must the predicate of `compact_mt` be pure?
13. Compare `vector_add` and `matmul` benchmarks: which column (GB/s or GFLOP/s) is the meaningful one for each, and why?
14. In Section 27.9, the "multithreaded" convolution with one thread was 2.5× slower than the sequential function running the same code. What was the cause, and how was it confirmed?
15. Why do the CUDA ports put `__syncthreads()` outside the `if` in the reduction loop?
16. Name two things the emulated port run proves and two it cannot.

<details><summary><b>Answers</b></summary>

1. A CUDA kernel receives raw device pointers and integers, not containers; the same shape on the CPU means the function maps to a kernel without redesign. Containers (`Buffer<T>`, `std::vector`) are used by the *callers* for ownership, not in the kernels.
2. `CUREF_REQUIRE` checks a **caller's** promise (dimensions, in-place misuse, empty input) in every build and throws, so tests can check it. `CUREF_ASSERT` checks an **internal invariant** (which can only fail if the library has a bug), is debug-only and aborts.
3. Its set of additions is fixed by constants (4096-element blocks, then a fixed tree); threads only choose *who* computes a block. Splitting by `n / threads` changes which elements are added together when the thread count changes, and floating-point addition is not associative.
4. They sit on both sides of the tile (32, 64) and block (4096) boundaries, where off-by-one and partial-tile bugs appear; friendly sizes like 1024 hide them.
5. It must be **independent** of the kernel: a different method (long double accumulation, brute force, padding instead of clamping, writing the transpose as "for each output, find its source", 64-bit accumulation) so that a shared mistake cannot pass.
6. Rounding depends on the order of operations, so correct results differ in the last bits; a tolerance (`rtol`, `atol`) accepts that while still catching real errors. Integer arithmetic has no rounding, so equality is the right test.
7. Without it, UBSan prints a report and continues, the program exits with status 0 and CTest records a pass. With it, any sanitizer report terminates the program with a non-zero status.
8. Both instrument memory accesses with their own incompatible shadow-memory schemes and run-time libraries; they must be separate builds.
9. The overflowing write landed in neighbouring heap memory and damaged the allocator's metadata; the allocator only noticed when it next inspected that metadata, long after the bad write. ASan checks every access and reports at the faulty line.
10. Private histograms share nothing, so there are no races and no atomic contention (many threads hitting the same bin would serialize); merging is cheap (bins ≪ n). Integer counts are exact, so the result is identical for any thread count.
11. (1) block sums in parallel; (2) a **serial** exclusive scan of the block totals; (3) per-block scans from their offsets in parallel. Only phase 2 is serial and it is tiny (one entry per block).
12. It is evaluated twice per element: once to count, once to write. If it had side effects or varied between calls, the two passes would disagree and the write pass would overrun or leave gaps (`CUREF_ASSERT` catches this in debug builds).
13. `vector_add` is bandwidth-bound (1 flop per 12 bytes), so GB/s is meaningful; `matmul` does `2n³` flops on `3n²` elements, so it is compute/cache-bound and GFLOP/s is meaningful. The other column is not wrong, just uninformative.
14. When the sequential call was inlined with the literal filter size, the compiler unrolled the filter loops; inside the threaded wrapper the size was a run-time value, so the generic loop was used. Confirmed by making the sequential call's size a run-time value too (it became 3–4× slower), and fixed by dispatching common sizes to templates with a compile-time size.
15. A barrier must be reached by **every** thread of the block. Inside the `if`, threads with a large index would skip it and the others would wait for them (undefined behaviour, often a hang).
16. Proves: the *logic* of the kernels (indexing, guards, tiles, the reduction tree, atomics) and the host-side usage of the API, and that the language rules are respected (clang). Cannot prove: that `nvcc` accepts the file, any GPU performance, real device-memory separation or warp behaviour.

</details>

---

## 27.19 Cheat Sheet

```
PROJECT     include/ (header-only templates)  src/ (parallel.cpp, instantiate.cpp)  tests/  bench/  tools/  port/
BUILD       cmake -S . -B build -G Ninja [-DCUREF_SANITIZE=address,undefined | thread] [-DCMAKE_BUILD_TYPE=Debug] [-DCUREF_WERROR=ON]
            cmake --build build && (cd build && ctest --output-on-failure)        ./build/bench_all [filter]
SANITIZERS  compile AND link flag.  -fno-sanitize-recover=all in CI.  ASan+UBSan together; TSan alone.  (MSan: not available here)

SIGNATURES  kernel(const T* in, T* out, size_t n)   2-D: (in, out, rows, cols)   matmul: (A, B, C, m, n, k)    row-major   out[r*cols + c]
CHECKS      CUREF_REQUIRE(cond, msg)  always on, throws    CUREF_ASSERT(cond)  debug only, aborts
THREADS     parallel_for_blocks(nblocks, f(block))          parallel_for_blocks_tid(nblocks, f(block, worker))
            FIXED block sizes -> the same answer for any thread count.   Private per-worker state, merge in worker order.

KERNEL      CPU pattern                                  CUDA pattern
vector      for i                                        one thread per i; if (i < n)
transpose   TILE x TILE blocks                           __shared__ tile[TILE][TILE+1]; __syncthreads()
matmul      ikj order, tiled                             __shared__ tiles of A and B, loop over k-tiles
reduce      fixed pairwise tree                          __shared__ tree, stride halves, barrier outside the if; one partial per block
scan        block sums -> scan sums -> add offsets       3 kernels (or look-back)
histogram   private per worker, merge                    __shared__ histogram + atomicAdd, merge with atomicAdd
conv        clamp borders, template<int K>               halo tile in __shared__; filter in __constant__
compact     count -> scan -> write at offset             flags -> exclusive scan -> scatter

TESTING     independent reference | awkward sizes (0, 1, tile±1, prime) | threads 1,2,3,4,8 | fixed seeds
            integers: exact (verify_exact)   floats: verify(want, got, n, rtol, atol)   | test your tests: tools/mutants.sh
BENCHMARK   warm-up, median, cv%   GB/s = bytes/time (bandwidth-bound)   GFLOP/s = flops/time (compute-bound)
            Release only.  cv > 5% = noisy.  Beware compile-time constants that differ between the versions you compare.
PORTING     oracle first -> same signature -> guard -> barriers by all threads -> awkward sizes -> exact/tolerance -> then time it
```

---

## 27.20 Appendix — remaining sources

`bench.h` is Chapter 25's harness with three edits: the namespace is `curef::bench`, and two divisions use `static_cast<double>(ms.size())` so that `-Wconversion` is silent. `verify.h` (Section 27.11) is Chapter 24's file inside `namespace curef`, plus `verify_exact`.

**`include/curef/bench.h`**

```cpp
// bench.h - a small reusable benchmark harness (header only, C++17). (Chapter 25)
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

namespace curef::bench {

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
    r.mean_ms = sum / static_cast<double>(ms.size());
    double var = 0;
    for (double v : ms) var += (v - r.mean_ms) * (v - r.mean_ms);
    r.stddev_ms = ms.size() > 1 ? std::sqrt(var / static_cast<double>(ms.size() - 1)) : 0;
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

}  // namespace curef::bench
```

**`include/curef/curef.h`** (umbrella header)

```cpp
// curef.h - umbrella header: the whole CPU reference library
#pragma once
#include "buffer.h"
#include "check.h"
#include "common.h"
#include "compact.h"
#include "conv.h"
#include "histogram.h"
#include "matmul.h"
#include "parallel.h"
#include "reduce.h"
#include "scan.h"
#include "transpose.h"
#include "vector.h"
#include "verify.h"
```

**`src/instantiate.cpp`**

```cpp
// instantiate.cpp - force every kernel to be compiled for the supported element types.
// A template that is never instantiated is never fully checked: this file makes the library build fail if ANY kernel
// stops compiling for float, double or int, even when no test happens to use that combination.
#include "curef/curef.h"

namespace curef {

#define CUREF_INSTANTIATE_ARITH(T)                                                                                    \
    template void vector_add<T>(const T*, const T*, T*, std::size_t);                                                 \
    template void vector_add_mt<T>(const T*, const T*, T*, std::size_t);                                              \
    template void saxpy<T>(T, const T*, T*, std::size_t);                                                             \
    template void saxpy_mt<T>(T, const T*, T*, std::size_t);                                                          \
    template void transpose_naive<T>(const T*, T*, std::size_t, std::size_t);                                         \
    template void transpose_tiled<T, 32>(const T*, T*, std::size_t, std::size_t);                                     \
    template void transpose_mt<T, 32>(const T*, T*, std::size_t, std::size_t);                                        \
    template void matmul_naive<T>(const T*, const T*, T*, std::size_t, std::size_t, std::size_t);                     \
    template void matmul_reordered<T>(const T*, const T*, T*, std::size_t, std::size_t, std::size_t);                 \
    template void matmul_tiled<T, 64>(const T*, const T*, T*, std::size_t, std::size_t, std::size_t);                 \
    template void matmul_mt<T, 64>(const T*, const T*, T*, std::size_t, std::size_t, std::size_t);                    \
    template T sum_sequential<T>(const T*, std::size_t);                                                              \
    template T sum_pairwise<T, 128>(const T*, std::size_t);                                                           \
    template T sum_mt<T>(const T*, std::size_t);                                                                      \
    template T max_sequential<T>(const T*, std::size_t);                                                              \
    template T max_pairwise<T, 128>(const T*, std::size_t);                                                           \
    template T max_mt<T>(const T*, std::size_t);                                                                      \
    template T inclusive_scan_seq<T>(const T*, T*, std::size_t);                                                      \
    template T exclusive_scan_seq<T>(const T*, T*, std::size_t);                                                      \
    template T inclusive_scan_mt<T>(const T*, T*, std::size_t);                                                       \
    template T exclusive_scan_mt<T>(const T*, T*, std::size_t);                                                       \
    template void conv2d<T>(const T*, T*, std::size_t, std::size_t, const T*, int);                                   \
    template void conv2d_mt<T>(const T*, T*, std::size_t, std::size_t, const T*, int);                                \
    template void box_blur<T>(const T*, T*, std::size_t, std::size_t, int);                                           \
    template void box_blur_mt<T>(const T*, T*, std::size_t, std::size_t, int);

CUREF_INSTANTIATE_ARITH(float)
CUREF_INSTANTIATE_ARITH(double)
// (int: box_blur needs a division by an int count, so only the integer-safe kernels are instantiated for it)
template void vector_add<int>(const int*, const int*, int*, std::size_t);
template void saxpy<int>(int, const int*, int*, std::size_t);
template void transpose_tiled<int, 32>(const int*, int*, std::size_t, std::size_t);
template void matmul_tiled<int, 64>(const int*, const int*, int*, std::size_t, std::size_t, std::size_t);
template int sum_mt<int>(const int*, std::size_t);
template int max_mt<int>(const int*, std::size_t);
template int inclusive_scan_mt<int>(const int*, int*, std::size_t);
template int exclusive_scan_mt<int>(const int*, int*, std::size_t);

template std::size_t histogram<int>(const int*, std::size_t, std::size_t, std::uint32_t*);
template std::size_t histogram<unsigned char>(const unsigned char*, std::size_t, std::size_t, std::uint32_t*);
template std::size_t histogram_mt<int>(const int*, std::size_t, std::size_t, std::uint32_t*);
template std::size_t histogram_mt<unsigned char>(const unsigned char*, std::size_t, std::size_t, std::uint32_t*);

}  // namespace curef
```

**`tests/test_core.cpp`**

```cpp
// Buffer, error macros, parallel_for_blocks
#include <atomic>
#include <numeric>
#include <stdexcept>
#include <utility>
#include "curef/curef.h"
#include "test.h"
using namespace curef;

TEST(buffer_is_zeroed_and_aligned) {
    Buffer<float> b(1000);
    CHECK_EQ(b.size(), 1000u);
    bool zero = true; for (float v : b) zero = zero && v == 0.f;
    CHECK(zero);
    CHECK_EQ(reinterpret_cast<std::uintptr_t>(b.data()) % 64, 0u);
}
TEST(buffer_empty) {
    Buffer<int> b;
    CHECK(b.empty()); CHECK(b.data() == nullptr);
    Buffer<int> z(0);
    CHECK(z.empty());
}
TEST(buffer_move_leaves_source_empty) {
    Buffer<int> a(10); a.fill(7);
    Buffer<int> b = std::move(a);
    CHECK(a.empty()); CHECK_EQ(b.size(), 10u); CHECK_EQ(b[9], 7);
    Buffer<int> c; c = std::move(b);
    CHECK(b.empty()); CHECK_EQ(c[0], 7);
}
TEST(buffer_clone_is_a_deep_copy) {
    Buffer<int> a(4); a.fill(1);
    Buffer<int> b = a.clone();
    b[0] = 99;
    CHECK_EQ(a[0], 1); CHECK_EQ(b[0], 99); CHECK(a.data() != b.data());
}
TEST(buffer_not_copyable) {
    static_assert(!std::is_copy_constructible_v<Buffer<int>>, "Buffer must be move-only");
    static_assert(!std::is_copy_assignable_v<Buffer<int>>, "Buffer must be move-only");
    static_assert(std::is_nothrow_move_constructible_v<Buffer<int>>, "move must be noexcept");
    CHECK(true);
}
TEST(buffer_from_vector) {
    std::vector<int> v = {1, 2, 3};
    Buffer<int> b(v);
    CHECK_EQ(b.size(), 3u); CHECK_EQ(b[2], 3);
}
TEST(buffer_overflow_size_throws) {
    CHECK_THROWS(Buffer<double>(~std::size_t(0) / 4));
}
TEST(require_throws_with_location) {
    try { CUREF_REQUIRE(1 == 2, "value was " << 42); CHECK(false); }
    catch (const Error& e) {
        std::string w = e.what();
        CHECK(w.find("test_core.cpp") != std::string::npos);
        CHECK(w.find("value was 42") != std::string::npos);
    }
}
TEST(parallel_every_block_runs_exactly_once) {
    for (unsigned th : thread_counts())
        for (std::size_t nb : {0u, 1u, 2u, 7u, 1000u}) {
            std::vector<std::atomic<int>> hit(nb);
            for (auto& h : hit) h = 0;
            parallel_for_blocks(nb, [&](std::size_t b) { hit[b]++; }, th);
            bool ok = true; for (auto& h : hit) ok = ok && h == 1;
            CHECK(ok);
        }
}
TEST(parallel_exception_is_rethrown) {
    bool caught = false;
    try { parallel_for_blocks(100, [](std::size_t b) { if (b == 37) throw std::runtime_error("boom"); }, 4); }
    catch (const std::runtime_error& e) { caught = std::string(e.what()) == "boom"; }
    CHECK(caught);
}
TEST(parallel_set_num_threads) {
    set_num_threads(3); CHECK_EQ(num_threads(), 3u);
    set_num_threads(0); CHECK_EQ(num_threads(), hardware_threads());
}
TEST(ceil_div_values) { CHECK_EQ(ceil_div(0, 4), 0u); CHECK_EQ(ceil_div(1, 4), 1u); CHECK_EQ(ceil_div(4, 4), 1u); CHECK_EQ(ceil_div(5, 4), 2u); }
TEST_MAIN("core")
```

**`tests/test_vector.cpp`**

```cpp
// vector_add and saxpy: seq vs mt vs reference, exact (elementwise ops have one rounding: bit-identical results expected)
#include "curef/curef.h"
#include "test.h"
using namespace curef;

TEST(vector_add_matches_reference_exactly) {
    for (std::size_t n : awkward_sizes()) {
        auto a = random_floats(n, 1), b = random_floats(n, 2);
        std::vector<float> want(n), s(n), m(n);
        for (std::size_t i = 0; i < n; ++i) want[i] = a[i] + b[i];
        vector_add(a.data(), b.data(), s.data(), n);
        for (unsigned th : thread_counts()) { set_num_threads(th); vector_add_mt(a.data(), b.data(), m.data(), n); CHECK(m == want); }
        CHECK(s == want);
    }
    set_num_threads(0);
}
TEST(saxpy_matches_reference_exactly) {
    for (std::size_t n : awkward_sizes()) {
        auto x = random_floats(n, 3), y0 = random_floats(n, 4);
        std::vector<float> want = y0;
        for (std::size_t i = 0; i < n; ++i) want[i] = 2.5f * x[i] + want[i];
        auto y = y0; saxpy(2.5f, x.data(), y.data(), n);
        // a fused multiply-add may round once instead of twice: allow 1 ulp
        auto r = verify(want.data(), y.data(), n, 1e-6, 1e-7, "saxpy seq", false); CHECK(r.pass);
        for (unsigned th : thread_counts()) { set_num_threads(th); auto z = y0; saxpy_mt(2.5f, x.data(), z.data(), n); CHECK(z == y); }  // mt == seq bit for bit
    }
    set_num_threads(0);
}
TEST(vector_add_int_and_double) {
    std::vector<int> a = {1, 2, 3}, b = {10, 20, 30}, c(3);
    vector_add(a.data(), b.data(), c.data(), 3);
    CHECK_EQ(c[0], 11); CHECK_EQ(c[2], 33);
    std::vector<double> x = {0.5, 1.5}, y = {1.0, 2.0}, z(2);
    vector_add(x.data(), y.data(), z.data(), 2);
    CHECK(z[0] == 1.5 && z[1] == 3.5);
}
TEST(saxpy_special_values) {
    float x[3] = {1.f, INFINITY, NAN}, y[3] = {1.f, 1.f, 1.f};
    saxpy(2.f, x, y, 3);
    CHECK(y[0] == 3.f); CHECK(std::isinf(y[1])); CHECK(std::isnan(y[2]));
}
TEST_MAIN("vector")
```

**`tests/test_transpose.cpp`**

```cpp
// transpose: every variant, awkward shapes, all thread counts. Transpose moves data without arithmetic: results are EXACT.
#include "curef/curef.h"
#include "reference.h"
#include "test.h"
using namespace curef;

TEST(transpose_all_variants_match_reference) {
    const std::vector<std::pair<std::size_t, std::size_t>> shapes = {{0, 5}, {5, 0}, {1, 1}, {1, 37}, {37, 1}, {31, 33}, {32, 32}, {33, 31}, {64, 64}, {100, 257}, {257, 100}};
    for (auto [r, c] : shapes) {
        auto in = random_floats(r * c, 7);
        auto want = ref::transpose(in, r, c);
        std::vector<float> o(r * c);
        transpose_naive(in.data(), o.data(), r, c);               CHECK(o == want);
        std::fill(o.begin(), o.end(), -1.f);
        transpose_tiled<float, 32>(in.data(), o.data(), r, c);    CHECK(o == want);
        std::fill(o.begin(), o.end(), -1.f);
        transpose_tiled<float, 8>(in.data(), o.data(), r, c);     CHECK(o == want);
        for (unsigned th : thread_counts()) {
            set_num_threads(th); std::fill(o.begin(), o.end(), -1.f);
            transpose_mt<float, 32>(in.data(), o.data(), r, c);   CHECK(o == want);
        }
    }
    set_num_threads(0);
}
TEST(transpose_twice_is_identity) {
    auto in = random_floats(50 * 70, 9); std::vector<float> t(in.size()), back(in.size());
    transpose_tiled<float, 32>(in.data(), t.data(), 50, 70);
    transpose_tiled<float, 32>(t.data(), back.data(), 70, 50);
    CHECK(back == in);
}
TEST(transpose_rejects_in_place) {
    std::vector<float> a(16);
    CHECK_THROWS(transpose_naive(a.data(), a.data(), 4, 4));
    CHECK_THROWS((transpose_tiled<float, 32>(a.data(), a.data(), 4, 4)));
}
TEST(transpose_int_and_double) {
    std::vector<int> in = {1, 2, 3, 4, 5, 6}, o(6);               // 2x3 -> 3x2
    transpose_tiled<int, 32>(in.data(), o.data(), 2, 3);
    CHECK((o == std::vector<int>{1, 4, 2, 5, 3, 6}));
}
TEST_MAIN("transpose")
```

**`tests/test_matmul.cpp`**

```cpp
// matmul: every variant vs a long-double reference, tolerance scaled with k (Chapter 24)
#include "curef/curef.h"
#include "reference.h"
#include "test.h"
using namespace curef;

struct Shape { std::size_t m, n, k; };

TEST(matmul_variants_match_reference) {
    const Shape shapes[] = {{1, 1, 1}, {1, 7, 5}, {7, 1, 5}, {5, 7, 1}, {13, 17, 19}, {64, 64, 64}, {65, 63, 67}, {100, 3, 129}, {3, 100, 2}};
    for (auto s : shapes) {
        auto A = random_floats(s.m * s.k, 11), B = random_floats(s.k * s.n, 12);
        auto want = ref::matmul(A, B, s.m, s.n, s.k);
        const double rtol = 1e-5, atol = 1e-6 * static_cast<double>(s.k);          // |values| ~ sqrt(k): absolute floor grows with k
        std::vector<float> C(s.m * s.n);
        matmul_naive(A.data(), B.data(), C.data(), s.m, s.n, s.k);      CHECK(verify(want.data(), C.data(), C.size(), rtol, atol, "naive", false).pass);
        matmul_reordered(A.data(), B.data(), C.data(), s.m, s.n, s.k);  CHECK(verify(want.data(), C.data(), C.size(), rtol, atol, "reordered", false).pass);
        matmul_tiled<float, 16>(A.data(), B.data(), C.data(), s.m, s.n, s.k); CHECK(verify(want.data(), C.data(), C.size(), rtol, atol, "tiled16", false).pass);
        matmul_tiled<float, 64>(A.data(), B.data(), C.data(), s.m, s.n, s.k); CHECK(verify(want.data(), C.data(), C.size(), rtol, atol, "tiled64", false).pass);
        for (unsigned th : thread_counts()) {
            set_num_threads(th);
            matmul_mt<float, 64>(A.data(), B.data(), C.data(), s.m, s.n, s.k);
            CHECK(verify(want.data(), C.data(), C.size(), rtol, atol, "mt", false).pass);
        }
    }
    set_num_threads(0);
}
TEST(matmul_mt_is_bit_identical_across_thread_counts) {
    const std::size_t m = 70, n = 90, k = 130;
    auto A = random_floats(m * k, 21), B = random_floats(k * n, 22);
    std::vector<float> first(m * n), C(m * n);
    set_num_threads(1); matmul_mt<float, 32>(A.data(), B.data(), first.data(), m, n, k);
    for (unsigned th : {2u, 3u, 4u, 8u}) { set_num_threads(th); matmul_mt<float, 32>(A.data(), B.data(), C.data(), m, n, k); CHECK(C == first); }
    set_num_threads(0);
}
TEST(matmul_identity_and_zero) {
    const std::size_t n = 33;
    std::vector<float> I(n * n, 0.f), Z(n * n, 0.f), C(n * n); auto A = random_floats(n * n, 5);
    for (std::size_t i = 0; i < n; ++i) I[i * n + i] = 1.f;
    matmul_tiled<float, 16>(A.data(), I.data(), C.data(), n, n, n); CHECK(C == A);
    matmul_tiled<float, 16>(A.data(), Z.data(), C.data(), n, n, n); CHECK(C == Z);
}
TEST(matmul_int_is_exact) {
    auto Ai = random_ints(37 * 41, 1, -5, 5), Bi = random_ints(41 * 29, 2, -5, 5);
    std::vector<int> want(37 * 29, 0), got(37 * 29);
    for (int i = 0; i < 37; ++i) for (int j = 0; j < 29; ++j) for (int p = 0; p < 41; ++p) want[i * 29 + j] += Ai[i * 41 + p] * Bi[p * 29 + j];
    matmul_tiled<int, 16>(Ai.data(), Bi.data(), got.data(), 37, 29, 41); CHECK(got == want);
    matmul_naive(Ai.data(), Bi.data(), got.data(), 37, 29, 41);           CHECK(got == want);
}
TEST(matmul_empty_dims) {
    std::vector<float> A, B, C;
    matmul_naive(A.data(), B.data(), C.data(), 0, 0, 0);
    std::vector<float> C2(6, 5.f), A2, B2;                           // k == 0: C must become all zeros
    matmul_tiled<float, 16>(A2.data(), B2.data(), C2.data(), 2, 3, 0);
    bool zero = true; for (float v : C2) zero = zero && v == 0.f;
    CHECK(zero);
}
TEST_MAIN("matmul")
```

**`tests/test_reduce.cpp`**

```cpp
// sum / max: sequential, pairwise, multithreaded. Float sums are compared with a tolerance against a long double reference;
// the multithreaded sum must be BIT-IDENTICAL for every thread count (that is the design goal, Chapter 24).
#include <limits>
#include "curef/curef.h"
#include "reference.h"
#include "test.h"
using namespace curef;

TEST(sum_variants_close_to_long_double) {
    for (std::size_t n : awkward_sizes()) {
        auto x = random_floats(n, 31, 0.f, 1.f);                       // all positive: relative error is meaningful
        const float want = static_cast<float>(ref::sum_ld(x.data(), n));
        const double rtol = 1e-4;                                       // sequential error grows ~ n * eps; 1e-4 is generous for n = 1e5
        CHECK(verify(&want, std::vector<float>{sum_sequential(x.data(), n)}.data(), 1, rtol, 0, "seq", false).pass);
        CHECK(verify(&want, std::vector<float>{sum_pairwise<float>(x.data(), n)}.data(), 1, 1e-6, 1e-7, "pairwise", false).pass);
        for (unsigned th : thread_counts()) { set_num_threads(th); CHECK(verify(&want, std::vector<float>{sum_mt(x.data(), n)}.data(), 1, 1e-6, 1e-7, "mt", false).pass); }
    }
    set_num_threads(0);
}
TEST(sum_mt_is_bit_identical_for_every_thread_count) {
    auto x = random_floats(1000003, 33);
    set_num_threads(1); const float first = sum_mt(x.data(), x.size());
    for (unsigned th : {2u, 3u, 4u, 5u, 8u, 16u}) { set_num_threads(th); CHECK(sum_mt(x.data(), x.size()) == first); }
    set_num_threads(0);
}
TEST(sum_pairwise_is_more_accurate_than_sequential) {
    // 2^24 copies of 0.1f: the float running sum stalls once the total is large; the pairwise tree does not.
    std::vector<float> x(1 << 24, 0.1f);
    const double exact = static_cast<double>(0.1f) * static_cast<double>(x.size());
    const double e_seq = std::fabs(sum_sequential(x.data(), x.size()) - exact) / exact;
    const double e_pw = std::fabs(sum_pairwise<float>(x.data(), x.size()) - exact) / exact;
    std::printf("    relative error: sequential %.2e, pairwise %.2e\n", e_seq, e_pw);
    CHECK(e_pw < e_seq / 100);
    CHECK(e_pw < 1e-6);
}
TEST(sum_int_exact) {
    auto x = random_ints(100003, 35, -1000, 1000);
    long long want = 0; for (int v : x) want += v;
    CHECK_EQ(sum_sequential(x.data(), x.size()), static_cast<int>(want));
    CHECK_EQ(sum_mt(x.data(), x.size()), static_cast<int>(want));
    CHECK_EQ(sum_pairwise<int>(x.data(), x.size()), static_cast<int>(want));
}
TEST(sum_empty_is_zero) { CHECK(sum_sequential<float>(nullptr, 0) == 0.f); CHECK(sum_mt<float>(nullptr, 0) == 0.f); CHECK(sum_pairwise<float>(nullptr, 0) == 0.f); }
TEST(max_variants_match_std) {
    for (std::size_t n : awkward_sizes()) {
        if (n == 0) continue;
        auto x = random_floats(n, 41);
        const float want = *std::max_element(x.begin(), x.end());
        CHECK(max_sequential(x.data(), n) == want);
        CHECK(max_pairwise<float>(x.data(), n) == want);
        for (unsigned th : thread_counts()) { set_num_threads(th); CHECK(max_mt(x.data(), n) == want); }
    }
    set_num_threads(0);
}
TEST(max_ignores_nan_and_handles_all_nan) {
    std::vector<float> x(10000, 1.f); x[0] = NAN; x[5000] = 9.f; x[9999] = NAN;
    CHECK(max_sequential(x.data(), x.size()) == 9.f);
    CHECK(max_pairwise<float>(x.data(), x.size()) == 9.f);
    CHECK(max_mt(x.data(), x.size()) == 9.f);
    std::vector<float> allnan(100, NAN);
    CHECK(std::isnan(max_sequential(allnan.data(), 100)));
    CHECK(std::isnan(max_mt(allnan.data(), 100)));
}
TEST(max_handles_negative_and_inf) {
    std::vector<float> x = {-3.f, -2.f, -INFINITY, -7.f};
    CHECK(max_sequential(x.data(), 4) == -2.f);
    x.push_back(INFINITY); CHECK(max_mt(x.data(), x.size()) == INFINITY);
}
TEST(max_empty_throws) {
    CHECK_THROWS(max_sequential<float>(nullptr, 0));
    CHECK_THROWS(max_pairwise<float>(nullptr, 0));
    CHECK_THROWS(max_mt<float>(nullptr, 0));
}
TEST_MAIN("reduce")
```

**`tests/test_histogram.cpp`**

```cpp
// histogram: exact counts vs brute force, out-of-range values counted (never out of bounds), all thread counts
#include "curef/curef.h"
#include "reference.h"
#include "test.h"
using namespace curef;

TEST(histogram_matches_brute_force) {
    for (std::size_t n : awkward_sizes())
        for (std::size_t bins : {1u, 7u, 256u}) {
            auto x = random_ints(n, 61, -5, static_cast<int>(bins) + 5);      // some values fall outside [0, bins)
            std::size_t want_ignored; auto want = ref::histogram(x, bins, want_ignored);
            std::vector<std::uint32_t> h(bins, 12345);                          // garbage first: the function must zero it
            CHECK_EQ(histogram(x.data(), n, bins, h.data()), want_ignored);     CHECK(h == want);
            for (unsigned th : thread_counts()) {
                set_num_threads(th); std::fill(h.begin(), h.end(), 777u);
                CHECK_EQ(histogram_mt(x.data(), n, bins, h.data()), want_ignored); CHECK(h == want);
            }
        }
    set_num_threads(0);
}
TEST(histogram_total_equals_n_minus_ignored) {
    auto x = random_ints(50000, 62, -100, 300);
    std::vector<std::uint32_t> h(256);
    const std::size_t ign = histogram_mt(x.data(), x.size(), 256, h.data());
    std::size_t total = 0; for (auto c : h) total += c;
    CHECK_EQ(total + ign, x.size());
}
TEST(histogram_unsigned_char_all_256_values) {
    std::vector<unsigned char> x(256 * 100); for (std::size_t i = 0; i < x.size(); ++i) x[i] = static_cast<unsigned char>(i);
    std::vector<std::uint32_t> h(256);
    CHECK_EQ(histogram_mt(x.data(), x.size(), 256, h.data()), 0u);
    bool all100 = true; for (auto c : h) all100 = all100 && c == 100; CHECK(all100);
    // fewer bins than values: the rest are "ignored"
    std::vector<std::uint32_t> h16(16);
    CHECK_EQ(histogram(x.data(), x.size(), 16, h16.data()), static_cast<std::size_t>(240 * 100));
}
TEST(histogram_zero_bins_throws) { std::uint32_t h[1]; int v = 0; CHECK_THROWS(histogram(&v, 1, 0, h)); CHECK_THROWS(histogram_mt(&v, 1, 0, h)); }
TEST(histogram_skewed_data_all_in_one_bin) {
    std::vector<int> x(100000, 3); std::vector<std::uint32_t> h(8);
    histogram_mt(x.data(), x.size(), 8, h.data());
    CHECK_EQ(h[3], 100000u); CHECK_EQ(h[0], 0u);
}
TEST_MAIN("histogram")
```

**`tests/test_conv.cpp`**

```cpp
// conv2d and box_blur: vs a padded-image reference, borders, identity filter, separable blur vs 2-D conv with a uniform filter
#include "curef/curef.h"
#include "reference.h"
#include "test.h"
using namespace curef;

TEST(conv2d_matches_padded_reference) {
    const std::pair<std::size_t, std::size_t> shapes[] = {{1, 1}, {1, 9}, {9, 1}, {5, 5}, {17, 33}, {40, 40}, {100, 37}};
    for (auto [r, c] : shapes)
        for (int k : {1, 3, 5, 7, 9}) {
            auto img = random_floats(r * c, 71); auto f = random_floats(static_cast<std::size_t>(k * k), 72);
            auto want = ref::conv2d(img, r, c, f, k);
            std::vector<float> o(r * c);
            conv2d(img.data(), o.data(), r, c, f.data(), k);
            CHECK(verify(want.data(), o.data(), o.size(), 1e-5, 1e-6, "conv2d", false).pass);
            for (unsigned th : thread_counts()) {
                set_num_threads(th); std::vector<float> m(r * c);
                conv2d_mt(img.data(), m.data(), r, c, f.data(), k);
                CHECK(m == o);                                                  // each pixel is computed by the same code: bit-identical
            }
        }
    set_num_threads(0);
}
TEST(conv2d_identity_filter_copies_image) {
    auto img = random_floats(30 * 20, 73); std::vector<float> o(img.size());
    float id[9] = {0, 0, 0, 0, 1, 0, 0, 0, 0};
    conv2d(img.data(), o.data(), 30, 20, id, 3); CHECK(o == img);
}
TEST(conv2d_shift_filter_replicates_edge) {
    // filter with a single 1 at the left neighbour: out(r,c) = in(r, c-1), and column 0 replicates in(r,0)
    std::vector<float> img = {1, 2, 3, 4,  5, 6, 7, 8}, o(8);
    float f[9] = {0, 0, 0, 1, 0, 0, 0, 0, 0};
    conv2d(img.data(), o.data(), 2, 4, f, 3);
    CHECK((o == std::vector<float>{1, 1, 2, 3, 5, 5, 6, 7}));
}
TEST(conv2d_constant_image_with_normalised_filter_stays_constant) {
    std::vector<float> img(25 * 25, 4.f), o(img.size()), f(25, 1.f / 25.f);
    conv2d(img.data(), o.data(), 25, 25, f.data(), 5);
    CHECK(verify(img.data(), o.data(), o.size(), 1e-6, 0, "constant", false).pass);
}
TEST(box_blur_matches_uniform_conv2d) {
    for (int R : {0, 1, 2, 3, 5}) {
        const std::size_t r = 45, c = 61; auto img = random_floats(r * c, 74);
        const int k = 2 * R + 1; std::vector<float> f(static_cast<std::size_t>(k * k), 1.f / static_cast<float>(k * k));
        std::vector<float> a(r * c), b(r * c);
        conv2d(img.data(), a.data(), r, c, f.data(), k);
        box_blur(img.data(), b.data(), r, c, R);                               // different arithmetic order: tolerance, not equality
        CHECK(verify(a.data(), b.data(), a.size(), 1e-4, 1e-6, "blur vs conv", false).pass);
        for (unsigned th : thread_counts()) { set_num_threads(th); std::vector<float> m(r * c); box_blur_mt(img.data(), m.data(), r, c, R); CHECK(m == b); }
    }
    set_num_threads(0);
}
TEST(conv2d_bad_arguments_throw) {
    std::vector<float> a(16), b(16), f(4);
    CHECK_THROWS(conv2d(a.data(), b.data(), 4, 4, f.data(), 2));            // even filter
    CHECK_THROWS(conv2d(a.data(), b.data(), 4, 4, f.data(), 0));
    CHECK_THROWS(conv2d(a.data(), a.data(), 4, 4, f.data(), 1));            // in place
    CHECK_THROWS(box_blur(a.data(), b.data(), 4, 4, -1));
}
TEST(conv2d_empty_image) { std::vector<float> f(9, 1.f); conv2d<float>(nullptr, reinterpret_cast<float*>(1), 0, 0, f.data(), 3); CHECK(true); }
TEST_MAIN("conv")
```

**`tests/test_compact.cpp`**

```cpp
// stream compaction: stable, exact, vs std::copy_if; all selectivities (none, few, half, all) and thread counts
#include <algorithm>
#include "curef/curef.h"
#include "test.h"
using namespace curef;

TEST(compact_matches_copy_if) {
    for (std::size_t n : awkward_sizes())
        for (int threshold : {-1000, -90, 0, 90, 1000}) {                       // keep x > threshold: all / most / half / few / none
            auto x = random_ints(n, 81, -100, 100);
            auto pred = [threshold](int v) { return v > threshold; };
            std::vector<int> want; std::copy_if(x.begin(), x.end(), std::back_inserter(want), pred);
            std::vector<int> o(n, -12345);
            const std::size_t k = compact(x.data(), o.data(), n, pred);
            CHECK_EQ(k, want.size()); CHECK(std::equal(want.begin(), want.end(), o.begin()));
            for (unsigned th : thread_counts()) {
                set_num_threads(th); std::fill(o.begin(), o.end(), -12345);
                const std::size_t km = compact_mt(x.data(), o.data(), n, pred);
                CHECK_EQ(km, want.size()); CHECK(std::equal(want.begin(), want.end(), o.begin()));
                bool tail_untouched = true; for (std::size_t i = km; i < n; ++i) tail_untouched = tail_untouched && o[i] == -12345;
                CHECK(tail_untouched);                                              // nothing written past the survivors
            }
        }
    set_num_threads(0);
}
TEST(compact_is_stable) {
    // keep even numbers of a strictly increasing sequence: the output must still be increasing
    std::vector<int> x(30000); for (std::size_t i = 0; i < x.size(); ++i) x[i] = static_cast<int>(i);
    std::vector<int> o(x.size());
    set_num_threads(4);
    const std::size_t k = compact_mt(x.data(), o.data(), x.size(), [](int v) { return v % 2 == 0; });
    set_num_threads(0);
    CHECK_EQ(k, 15000u); CHECK(std::is_sorted(o.begin(), o.begin() + static_cast<long>(k)));
}
TEST(compact_floats_non_nan) {
    auto x = random_floats(20000, 82); for (std::size_t i = 0; i < x.size(); i += 7) x[i] = NAN;
    std::vector<float> o(x.size()); const std::size_t k = compact_mt(x.data(), o.data(), x.size(), [](float v) { return v == v; });
    bool ok = true; for (std::size_t i = 0; i < k; ++i) ok = ok && !std::isnan(o[i]);
    CHECK(ok); CHECK_EQ(k, x.size() - (x.size() + 6) / 7);
}
TEST_MAIN("compact")
```

**`port/run.sh`**

```
#!/bin/sh
# port/run.sh emu    - run port_demo.cu on the CPU through the Chapter 26 emulator, verified against the curef library
# port/run.sh check  - let clang's CUDA front end type-check port_demo.cu (host side and device side)
# (with a real CUDA toolkit:  nvcc -std=c++17 -O2 -I../include port_demo.cu ../src/parallel.cpp -o port_demo  -- NOT tested here)
here=$(cd "$(dirname "$0")" && pwd)
case "$1" in
  emu)   exec "$here/rig/run_emu.sh" "$here/port_demo.cu" -I "$here/../include" "$here/../src/parallel.cpp" ;;
  check) exec "$here/rig/syntax_check.sh" "$here/port_demo.cu" -I "$here/../include" ;;
  *) echo "usage: $0 emu|check"; exit 2 ;;
esac
```

---

## The course is complete

You started with `int main()` and you finish with a tested, sanitized, benchmarked library whose every function has a GPU version waiting to be written. A last look at the road:

| Part | Chapters | What it gave the CUDA programmer in you |
|---|---|---|
| 1 — Foundations | 1–10 | the C-style core kernels are written in: types, operators and bit tricks, pointers, arrays and indexing, dynamic memory and sanitizers, structs and alignment, the preprocessor (`CUREF_REQUIRE`), multi-file builds |
| 2 — Modern C++ | 11–20 | classes, RAII and move semantics (every `Buffer` and `DeviceBuffer`), smart pointers, templates (every kernel template), lambdas and functors, the STL, error handling |
| 3 — Parallel thinking and performance | 21–25 | the memory hierarchy, concurrency, parallel patterns, floating-point behaviour, timing, profiling and debugging |
| 4 — The bridge | 26 | reading CUDA C++: qualifiers, the launch syntax, memory spaces, what device code may use |
| 5 — The capstone | 27 | one library that uses all of it, and the baseline and oracle for GPU work |

What to do next, in order: (1) finish **Exercise 14 and Lab 6** to get comfortable with scans in `__shared__` memory; (2) install a CUDA toolkit or get a GPU instance and run `port_demo.cu` with `nvcc` for the first time, checking for the failures this chapter could not test (the `nvcc` flags, the real device-memory separation); (3) port the remaining kernels in this order: transpose (done), reduction (done), histogram (done), matmul, scan, convolution, compaction, comparing each against `curef` and against the baseline table; (4) use **`compute-sanitizer`** and a profiler (Nsight) on every port. The oracle, the awkward sizes and the habit of testing your tests carry over unchanged.
