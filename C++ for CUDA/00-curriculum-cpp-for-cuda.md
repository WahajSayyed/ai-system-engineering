# C++ for CUDA Programming — Prerequisite Curriculum

> **Goal:** Learn exactly the C++ you need to read, write, debug and optimize CUDA code, with hands-on practice in every chapter.
> **Format:** 27 chapters in 5 parts. Each chapter is its own Markdown file.
> **Baseline standard:** C++17. C++20 features are noted where they help. Recent `nvcc` versions accept both for host and device code, with some limits on device code.

---

## How to Use This Curriculum

- **No GPU needed for Parts 1–4.** Everything runs on a normal CPU with `g++` or `clang++`. Part 5 adds `nvcc`, but only to compile and read CUDA-style code.
- **Work in order.** Later chapters depend on earlier ones (see the dependency map below).
- **Type the code yourself.** Each chapter has labs. Don't copy-paste them.
- **Each chapter ends with a "CUDA Connection" section** showing where the concept shows up in real CUDA code.
- **The capstone (Chapter 27)** is a CPU reference library: vector add, matmul, reduction, scan, histogram, convolution and transpose. You'll port it to CUDA later, so it becomes your correctness baseline.

### Toolchain Required

| Tool | Purpose | Needed from |
|---|---|---|
| `g++` ≥ 11 or `clang++` ≥ 14 | Compile C++17/20 | Ch 1 |
| `make` and `cmake` ≥ 3.20 | Build multi-file projects | Ch 10 |
| `gdb` or `lldb` | Debugging | Ch 1, Ch 25 |
| AddressSanitizer / UBSan (`-fsanitize=address,undefined`) | Catch memory bugs and undefined behavior | Ch 7 |
| `valgrind` (optional) | Leak checking | Ch 7 |
| `perf` (Linux, optional) | CPU profiling | Ch 25 |
| CUDA Toolkit (`nvcc`) | Compile CUDA syntax | Ch 26 (optional before) |

---

## What Each Chapter Contains

Every chapter follows the same structure:

1. **Learning Objectives**: what you'll be able to do by the end
2. **Concepts**: the theory, with diagrams where they help
3. **Code Walkthroughs**: small, complete programs you can compile and run
4. **Hands-On Labs**: guided exercises with expected output
5. **Common Pitfalls**: bugs that come up most often, especially ones that get worse on a GPU
6. **CUDA Connection**: where this shows up in CUDA kernels or host code
7. **Exercises**: practice problems, from easy to challenging
8. **Quiz**: quick self-check questions, with answers at the end
9. **Cheat Sheet**: one-screen summary

---

## Curriculum Overview

| Part | Theme | Chapters |
|---|---|---|
| **1** | Foundations: the C-style core that CUDA kernels are written in | 1–10 |
| **2** | Modern C++ for CUDA host and device code | 11–20 |
| **3** | Parallel thinking and performance on the CPU | 21–25 |
| **4** | Bridge to CUDA | 26 |
| **5** | Capstone | 27 |

---

## Part 1 — Foundations

### Chapter 1: Toolchain and the C++ Compilation Model
- What happens when you compile: preprocessing → compilation → assembly → linking
- Translation units, object files and executables
- Essential compiler flags: `-std=c++17`, `-O0/-O2/-O3`, `-g`, `-Wall -Wextra`, `-march=native`
- Reading compiler errors and warnings
- Debug vs release builds
- **Lab:** Compile a program step by step (`-E`, `-S`, `-c`, link) and look at each intermediate file.
- **CUDA Connection:** `nvcc` is a compiler *driver*. It splits a `.cu` file into host code (sent to `g++`) and device code (compiled to PTX/SASS), then links them together.

### Chapter 2: Types and Data Representation
- Integer types: `int`, `unsigned`, `long long`, `size_t`, `ptrdiff_t`, fixed-width `int32_t`/`uint64_t`
- Signed vs unsigned behavior, overflow and wraparound
- IEEE 754 floating point: `float` vs `double`, precision, NaN, Inf, denormals
- Implicit conversions, `static_cast`, and narrowing
- `sizeof` and type sizes
- **Lab:** Write a program that prints the bit patterns of ints and floats, and shows overflow and precision loss.
- **CUDA Connection:** GPUs are much faster at `float` than `double` on most consumer cards. Using `int` vs `size_t` for indices matters for large arrays. Half precision (`__half`) is introduced later.

### Chapter 3: Operators, Control Flow and Bit Manipulation
- Arithmetic and integer division/modulo (and their traps with negatives)
- The ceiling-division idiom: `(n + b - 1) / b`
- Bitwise operators: `& | ^ ~ << >>`, masks, testing and setting bits
- Power-of-two tricks: `x & (x - 1)`, `x >> 1` for halving
- Loops, `break`/`continue`, ternary operator, `switch`
- Branch-free code patterns
- **Lab:** Implement bit utilities: popcount, next power of two, isolate lowest set bit. Compute grid sizes with ceiling division.
- **CUDA Connection:** `(N + blockSize - 1) / blockSize` sizes every grid. Warp masks (`0xffffffff`), `__ballot_sync` and `__popc` are bit manipulation. Branches cause warp divergence.

### Chapter 4: Functions
- Declaration vs definition, parameters and return values
- Pass by value, by reference, by pointer: when to use each
- `const` parameters and `const&`
- Function overloading and default arguments
- `inline` functions, `static` functions
- Recursion and the call stack (and its limits)
- **Lab:** Write the same "scale an array" function three ways (value, reference, pointer) and compare behavior.
- **CUDA Connection:** Kernels take arguments **by value** (copied to the GPU). You can't pass host references into a kernel. `__device__` helper functions are usually inlined. Deep recursion is risky on the GPU.

### Chapter 5: Pointers — Deep Dive ⭐
- Addresses, `&` and `*`, pointer declaration syntax
- Pointer arithmetic and how it scales with type size
- `nullptr`, `void*`, and casting between pointer types
- Pointer to pointer (`T**`) and why you need it to modify a caller's pointer
- `const T*` vs `T* const` vs `const T* const`
- Aliasing and the `__restrict__` hint
- **Lab:** Write `my_alloc(void** p, size_t bytes)` that fills in a caller's pointer, which mirrors `cudaMalloc`. Explore pointer arithmetic across `char*`, `int*`, `double*`.
- **CUDA Connection:** `cudaMalloc(&d_ptr, bytes)` takes a `void**`. A device pointer is just an address that is only valid on the GPU. `const float* __restrict__` lets the compiler use the read-only cache.

### Chapter 6: Arrays, Memory Layout and Multidimensional Indexing ⭐
- C arrays, array decay to pointers, passing arrays to functions
- Row-major vs column-major order
- Flattening 2D and 3D arrays into 1D: `idx = row * width + col`
- Strides and pitch (padded rows)
- Indexing patterns: tiles, sub-blocks, transposes
- **Lab:** Implement matrix transpose, matrix–vector multiply and a 3D grid walker using only flat 1D arrays.
- **CUDA Connection:** All device memory is a flat 1D array. Global thread index `blockIdx.x * blockDim.x + threadIdx.x` is exactly this math. `cudaMallocPitch` gives padded 2D rows. cuBLAS uses column-major order.

### Chapter 7: Dynamic Memory and Memory Safety ⭐
- Stack vs heap: lifetime, size limits, speed
- `new`/`delete`, `new[]`/`delete[]`, `malloc`/`free`
- `memcpy`, `memset`, `memmove`
- Memory bugs: leaks, double free, dangling pointers, out-of-bounds, use-after-free
- Undefined behavior: what it is and why "it worked" means nothing
- Using AddressSanitizer, UBSan and Valgrind
- **Lab:** Write deliberately buggy programs and catch each bug with sanitizers. Then write the host-side "allocate → copy → compute → copy back → free" flow using only `malloc`/`memcpy`.
- **CUDA Connection:** `cudaMalloc` / `cudaMemcpy` / `cudaMemset` / `cudaFree` mirror these exactly. Out-of-bounds writes on the GPU can fail silently, and `compute-sanitizer` is the GPU's ASan.

### Chapter 8: Structs, Alignment and Data Layout
- `struct` basics, aggregate initialization
- Padding, `sizeof` vs sum of fields, `alignof`, `alignas`
- Array of Structures (AoS) vs Structure of Arrays (SoA)
- `union` and type punning (and the safe alternative: `memcpy` / `std::bit_cast`)
- Packing data for efficient memory access
- **Lab:** Measure struct sizes with different field orders. Convert a particle simulation from AoS to SoA and benchmark both.
- **CUDA Connection:** SoA gives coalesced memory access. `float4` and `int2` are aligned vector types for 128-bit and 64-bit loads. Misaligned structs waste memory bandwidth.

### Chapter 9: The Preprocessor and Macros
- `#include`, `#define`, include guards and `#pragma once`
- Conditional compilation: `#if`, `#ifdef`, `#elif`
- Function-like macros and their dangers (parentheses, double evaluation)
- The `do { ... } while (0)` idiom
- Predefined macros: `__FILE__`, `__LINE__`, `__func__`
- Stringification `#` and token pasting `##`
- **Lab:** Build a `CHECK(call)` error macro that prints the file, line and failing expression.
- **CUDA Connection:** Every CUDA codebase has a `CUDA_CHECK(cudaMalloc(...))` macro. `#ifdef __CUDA_ARCH__` separates device-only from host-only code paths. `#pragma unroll` controls loop unrolling.

### Chapter 10: Multi-File Programs, Linkage and Build Systems
- Header (`.h`/`.hpp`) vs source (`.cpp`) files
- Declarations, definitions and the One Definition Rule (ODR)
- `extern`, `static`, internal vs external linkage
- Static and shared libraries
- Makefiles from scratch
- CMake basics: targets, `add_executable`, `target_include_directories`, build types
- **Lab:** Split a matrix library into headers and sources. Build it with both a Makefile and CMake.
- **CUDA Connection:** Mixing `.cu` and `.cpp` files, `extern "C"` wrappers, separate compilation (`-rdc=true`) for device functions across files, and CMake's native `CUDA` language support.

---

## Part 2 — Modern C++ for CUDA Host and Device Code

### Chapter 11: Classes and Objects
- `class` vs `struct`, access specifiers
- Constructors (default, parameterized, initializer lists), destructors
- Member functions, `this`, `const` member functions
- Static members
- Composition vs inheritance (and why GPU code favors composition)
- **Lab:** Build a `Matrix` class with dimensions, element access `operator()(r, c)` and a `print()` method.
- **CUDA Connection:** Classes can have `__host__ __device__` member functions so the same type works on CPU and GPU. Virtual functions are possible on the GPU but are restricted and slow, so they're usually avoided.

### Chapter 12: RAII and Resource Management ⭐
- Resource Acquisition Is Initialization: tie resources to object lifetime
- Rule of Zero, Rule of Three, Rule of Five
- Deep vs shallow copy, and why copying a raw-pointer owner is dangerous
- Deleting copy operations (`= delete`)
- Exception safety basics
- **Lab:** Write a `HostBuffer<T>` class that owns a heap array, frees it automatically and can't be copied by accident.
- **CUDA Connection:** The same pattern becomes a `DeviceBuffer<T>` that calls `cudaMalloc` in its constructor and `cudaFree` in its destructor, so you can't leak GPU memory. It also works for CUDA streams and events.

### Chapter 13: Move Semantics and Value Categories
- lvalues, rvalues and rvalue references (`T&&`)
- Move constructors and move assignment
- `std::move` and what it really does (it only casts)
- Return value optimization (RVO)
- `noexcept` and why it matters for moves
- **Lab:** Add move operations to `HostBuffer<T>`. Store several of them in a `std::vector` and count how many allocations happen.
- **CUDA Connection:** GPU buffers should be movable but not copyable. Moving transfers ownership of the device pointer without a `cudaMemcpy`.

### Chapter 14: Smart Pointers and Custom Deleters
- `std::unique_ptr`: exclusive ownership
- `std::shared_ptr` and `std::weak_ptr`: shared ownership, reference counting
- `std::make_unique`, `std::make_shared`
- Custom deleters (function, lambda, functor)
- When raw pointers are still correct (non-owning views)
- **Lab:** Create `unique_ptr<float[], Deleter>` that calls a custom "free" function. Simulate a device allocator with logging.
- **CUDA Connection:** `std::unique_ptr<float, decltype(&cudaFree)>` is a common one-line RAII wrapper for device memory. Kernels themselves only receive raw pointers.

### Chapter 15: Operator Overloading and Small Math Types
- Overloading arithmetic, comparison, indexing and stream operators
- Member vs free-function operators
- Building `Vec2`, `Vec3`, `Complex` types
- Keeping types trivial and trivially copyable
- **Lab:** Implement a `Vec3` with `+ - * /`, dot, cross and length. Use it in a small N-body step.
- **CUDA Connection:** CUDA's `float2`/`float3`/`float4` have no built-in operators. You write `__host__ __device__` overloads yourself (or use the samples' `helper_math.h`). Kernel arguments must be trivially copyable.

### Chapter 16: Templates I — Function and Class Templates ⭐
- Function templates and type deduction
- Class templates
- Non-type template parameters: `template<int N>`
- Template instantiation: implicit vs explicit
- Why templates usually live in headers
- **Lab:** Write `template<typename T> void saxpy(...)` and `template<int TILE> void tiled_matmul(...)`. Explicitly instantiate them for `float` and `double`.
- **CUDA Connection:** Kernels are often templated, like `template<typename T, int BLOCK_SIZE> __global__ void reduce(...)`. Compile-time block sizes let the compiler unroll loops and size shared memory. Libraries like CUB and Thrust are fully templated.

### Chapter 17: Templates II — Compile-Time Programming
- Template specialization (full and partial)
- `constexpr` variables and functions, `if constexpr`
- `static_assert`
- Type traits: `std::is_same`, `std::is_floating_point`, `std::is_trivially_copyable`
- `auto`, `decltype`
- Variadic templates and parameter packs
- C++20 concepts: a gentle introduction
- **Lab:** Write a `launch(kernelFn, args...)`-style variadic wrapper on the CPU. Add `static_assert`s that reject non-trivially-copyable arguments.
- **CUDA Connection:** `constexpr` values become compile-time constants for shared memory sizes. `if constexpr` picks code paths per data type (e.g. `__half` vs `float`). Variadic templates power kernel launch helpers.

### Chapter 18: Lambdas, Functors and Function Objects
- Lambda syntax, capture by value vs by reference, `mutable`
- Generic lambdas (`auto` parameters)
- Functors (classes with `operator()`)
- Function pointers and `std::function` (and their costs)
- Passing operations into generic algorithms
- **Lab:** Write a generic `transform(in, out, n, op)` and call it with a lambda, a functor and a function pointer. Compare generated code and speed.
- **CUDA Connection:** Thrust and CUB accept functors and lambdas. `__device__` lambdas need `nvcc --extended-lambda`. Capture-by-reference of host variables breaks on the GPU, and `std::function` isn't usable in device code.

### Chapter 19: STL Essentials for CUDA Work
- `std::vector` (and `.data()`), `std::array`, `std::span` (C++20)
- Iterators and ranges
- `<algorithm>`: `sort`, `transform`, `fill`, `copy`, `min_element`
- `<numeric>`: `accumulate`, `reduce`, `inclusive_scan`, `iota`
- `<random>`: generating reproducible test data
- **Lab:** Write CPU reference versions of map, reduce, scan and sort using the STL, plus a reusable random-data generator.
- **CUDA Connection:** `std::vector<float> h(n); cudaMemcpy(d, h.data(), ...)` is the standard host-side pattern. Thrust's `device_vector`, `transform` and `reduce` mirror the STL almost one to one. `libcu++` brings parts of the standard library to the device.

### Chapter 20: Error Handling Strategies
- Return codes vs exceptions: trade-offs
- Writing exception-safe host code
- Error enums, `std::optional`, and result types
- Assertions: `assert`, `static_assert`, `NDEBUG`
- Fail-fast vs recover
- **Lab:** Build a small error-handling layer: an enum-based error type, a checking macro and an exception-throwing wrapper for host code.
- **CUDA Connection:** The CUDA runtime returns `cudaError_t` codes. Kernel launches report errors *asynchronously*, so you need `cudaGetLastError()` and `cudaDeviceSynchronize()`. Exceptions can't be thrown in device code, but `assert()` works in kernels.

---

## Part 3 — Parallel Thinking and Performance on the CPU

### Chapter 21: CPU Memory Hierarchy and Cache-Friendly Code
- Registers, L1/L2/L3 caches, RAM: latency and bandwidth numbers
- Cache lines, spatial and temporal locality
- Loop ordering and its effect on speed (`ijk` vs `ikj`)
- Blocking/tiling for cache reuse
- Prefetching and memory-bound vs compute-bound code
- **Lab:** Benchmark naive vs loop-reordered vs tiled matrix multiplication. Plot the results.
- **CUDA Connection:** The same ideas, scaled up: coalesced global memory access, shared memory tiling, register reuse. CPU tiling is the mental model for the classic CUDA tiled matmul.

### Chapter 22: Concurrency Fundamentals
- Threads with `std::thread`, `join`, passing arguments
- Data races and race conditions
- `std::mutex`, `std::lock_guard`, deadlocks
- `std::atomic` and atomic operations (`fetch_add`, compare-and-swap)
- Memory ordering basics (relaxed, acquire/release)
- False sharing
- **Lab:** Write a parallel sum and histogram with threads, first with a race, then fixed with a mutex, then with atomics, then with per-thread partial results. Benchmark all four.
- **CUDA Connection:** `atomicAdd`, `atomicCAS`, `__syncthreads()` and memory fences directly match these concepts. "Per-thread partial results, then combine" is the core idea of every GPU reduction.

### Chapter 23: Parallel Patterns on the CPU ⭐
- Thinking in "thread IDs": splitting work by index
- Map, reduce, scan (prefix sum), histogram, stencil, gather/scatter, compaction
- Grid-stride loops emulated on the CPU
- Simulating blocks and threads with nested loops
- C++17 parallel algorithms: `std::execution::par`
- **Lab:** Write a mini "CPU CUDA simulator": a `launch(gridDim, blockDim, kernel)` function that calls a kernel lambda for every `(blockIdx, threadIdx)`. Implement vector add and a stencil with it.
- **CUDA Connection:** This is how CUDA thinks. Once you write code where each "thread" computes one output from its index, writing real kernels is mostly a syntax change.

### Chapter 24: Floating-Point Numerics for Parallel Code
- Floating-point addition is not associative
- Why parallel reductions give slightly different answers
- Catastrophic cancellation, accumulated error
- Kahan and pairwise summation
- Comparing results with tolerances: absolute vs relative error, ULPs
- Fused multiply-add (FMA) and `-ffast-math`
- **Lab:** Sum 10 million floats in sequential, reversed, pairwise and Kahan order. Build a `verify(cpu, gpu, n, tol)` helper.
- **CUDA Connection:** GPU results almost never match CPU results bit for bit. FMA is on by default in `nvcc`, and `--use_fast_math` trades accuracy for speed. Tolerance-based checking is how you validate every kernel.

### Chapter 25: Timing, Profiling and Debugging
- Measuring time correctly with `std::chrono` (warm-up, repetitions, median)
- Computing throughput: GB/s and GFLOP/s
- Profiling with `perf` / `gprof`
- Debugging with `gdb`: breakpoints, watchpoints, backtraces
- Sanitizers in daily workflow
- **Lab:** Build a reusable benchmark harness that reports median time, bandwidth and FLOPs. Debug a crashing multithreaded program with `gdb`.
- **CUDA Connection:** These map to `cudaEvent` timing, Nsight Systems, Nsight Compute, `cuda-gdb` and `compute-sanitizer`. Effective bandwidth (GB/s) is the main metric for memory-bound kernels.

---

## Part 4 — Bridge to CUDA

### Chapter 26: Reading CUDA-Flavored C++
- Function qualifiers: `__global__`, `__device__`, `__host__`, `__host__ __device__`
- Variable qualifiers: `__shared__`, `__constant__`, `__managed__`
- Launch syntax `kernel<<<grid, block, sharedBytes, stream>>>(args)` as C++
- Built-in variables (`threadIdx`, `blockIdx`, `blockDim`, `gridDim`) and `dim3` as a struct
- What C++ is and isn't allowed in device code: no exceptions, no RTTI, limited standard library, restricted recursion and virtuals, `libcu++` as the replacement
- Host/device code sharing patterns
- **Lab:** Take Chapter 23's CPU simulator code and translate vector add and the stencil into real `.cu` files. Compile with `nvcc` (run them if you have a GPU).
- **CUDA Connection:** This chapter *is* the connection: every earlier concept, now in CUDA syntax.

---

## Part 5 — Capstone

### Chapter 27: Capstone — CPU Reference Library for CUDA
Build a small, well-structured C++ library that you'll later port to CUDA kernel by kernel.

**Kernels to implement (CPU):**
1. Vector add and SAXPY
2. Matrix transpose (naive and tiled)
3. Matrix multiply (naive, reordered, tiled)
4. Reduction (sum, max) — sequential and pairwise
5. Prefix sum (inclusive/exclusive scan)
6. Histogram
7. 2D convolution / image blur
8. Stream compaction

**Engineering requirements:**
- CMake project with `include/`, `src/`, `tests/`, `bench/`
- RAII `Buffer<T>` with move-only semantics (Ch 12–13)
- Templated on data type and tile size (Ch 16–17)
- Error-checking macros (Ch 9, 20)
- Tolerance-based verification (Ch 24)
- Benchmark harness reporting GB/s and GFLOP/s (Ch 25)
- Multithreaded versions of at least 3 kernels (Ch 22–23)
- Clean under ASan and UBSan (Ch 7)

**Outcome:** A tested CPU baseline and benchmark suite, ready for the GPU versions.

---

## Dependency Map

```
Ch1 ─► Ch2 ─► Ch3 ─► Ch4 ─► Ch5 ─► Ch6 ─► Ch7 ─► Ch8
                                    │             │
                                    ▼             ▼
                                   Ch9 ─► Ch10   Ch11 ─► Ch12 ─► Ch13 ─► Ch14
                                                  │
                                                  ▼
                                                 Ch15 ─► Ch16 ─► Ch17 ─► Ch18 ─► Ch19 ─► Ch20
                                                                                          │
           Ch6 + Ch19 ─► Ch21 ─► Ch22 ─► Ch23 ─► Ch24 ─► Ch25 ◄──────────────────────────┘
                                                            │
                                                            ▼
                                                          Ch26 ─► Ch27
```

⭐ = chapters CUDA depends on most heavily. Spend extra time on these.

---

## What You Can Safely Skip (for now)

These are useful C++ topics, but CUDA work rarely needs them early:

- Deep inheritance hierarchies, multiple/virtual inheritance
- Heavy `iostream` formatting and locales
- Coroutines and modules (C++20)
- Advanced template metaprogramming (CRTP is the exception: you'll meet it in CUB)
- GUI and networking libraries

---

## Suggested Pacing

| Pace | Hours/week | Duration |
|---|---|---|
| Intensive | 15–20 | ~6 weeks |
| Steady | 8–10 | ~10–12 weeks |
| Part-time | 4–5 | ~5 months |

---

## Progress Tracker

**Part 1 — Foundations**
- [ ] Ch 1: Toolchain and the C++ Compilation Model
- [ ] Ch 2: Types and Data Representation
- [ ] Ch 3: Operators, Control Flow and Bit Manipulation
- [ ] Ch 4: Functions
- [ ] Ch 5: Pointers — Deep Dive ⭐
- [ ] Ch 6: Arrays, Memory Layout and Multidimensional Indexing ⭐
- [ ] Ch 7: Dynamic Memory and Memory Safety ⭐
- [ ] Ch 8: Structs, Alignment and Data Layout
- [ ] Ch 9: The Preprocessor and Macros
- [ ] Ch 10: Multi-File Programs, Linkage and Build Systems

**Part 2 — Modern C++**
- [ ] Ch 11: Classes and Objects
- [ ] Ch 12: RAII and Resource Management ⭐
- [ ] Ch 13: Move Semantics and Value Categories
- [ ] Ch 14: Smart Pointers and Custom Deleters
- [ ] Ch 15: Operator Overloading and Small Math Types
- [ ] Ch 16: Templates I — Function and Class Templates ⭐
- [ ] Ch 17: Templates II — Compile-Time Programming
- [ ] Ch 18: Lambdas, Functors and Function Objects
- [ ] Ch 19: STL Essentials for CUDA Work
- [ ] Ch 20: Error Handling Strategies

**Part 3 — Parallel Thinking and Performance**
- [ ] Ch 21: CPU Memory Hierarchy and Cache-Friendly Code
- [ ] Ch 22: Concurrency Fundamentals
- [ ] Ch 23: Parallel Patterns on the CPU ⭐
- [ ] Ch 24: Floating-Point Numerics for Parallel Code
- [ ] Ch 25: Timing, Profiling and Debugging

**Part 4 — Bridge**
- [ ] Ch 26: Reading CUDA-Flavored C++

**Part 5 — Capstone**
- [ ] Ch 27: Capstone — CPU Reference Library for CUDA

---

*Next step: ask for **Chapter 1** to begin.*
