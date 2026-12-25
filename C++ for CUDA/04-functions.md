# Chapter 4: Functions

> **Part 1 — Foundations** · Prerequisites: Chapters 1–3 · Estimated time: 4–6 hours

---

## Learning Objectives

By the end of this chapter you will be able to:

1. Declare, define and call functions, and explain the difference between a declaration and a definition
2. Choose correctly between **pass by value**, **by reference**, **by `const` reference** and **by pointer**
3. Measure the cost of copying large arguments and avoid it
4. Return multiple values with structs, `std::pair` and structured bindings
5. Use **overloading** and **default arguments**, and understand ambiguity errors
6. Use `inline`, `static` functions and `static` local variables correctly
7. Explain the **call stack**, why deep recursion crashes, and how to convert recursion to iteration
8. Pass functions to other functions with **function pointers**
9. Read command-line arguments with `argc` / `argv` to make configurable benchmarks
10. Explain how CUDA kernels and device functions differ from ordinary C++ functions

---

## 4.1 Anatomy of a Function

```cpp
//  return type   name     parameters (inputs)
//      │          │      ┌─────────────┴──────────────┐
    float       average(const float* data, int n) {      // ← definition (has a body)
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) sum += data[i];
        return sum / n;                                  // ← return value
    }
```

| Term | Meaning |
|---|---|
| **Declaration** (prototype) | `float average(const float* data, int n);` gives the name and types, with **no body**. Tells the compiler the function exists. |
| **Definition** | The declaration **plus the body**. Exactly one per program (Chapter 1's "multiple definition" error). |
| **Parameter** | The variable in the function's signature (`data`, `n`) |
| **Argument** | The value passed at the call site (`average(v, 5)`) |
| **Signature** | Name + parameter types. Used for overloading and name mangling (Chapter 1). |
| `void` | No return value: `void fill(float* p, int n, float v);` |

A function must be **declared before it is called**. That's why headers hold declarations (Chapter 1, section 1.6).

### `[[nodiscard]]`: don't ignore my result

Functions that return error codes are easy to misuse. You call them and forget to check. Mark them `[[nodiscard]]`:

```cpp
// nodiscard.cpp
[[nodiscard]] int allocate_buffer(int bytes) { return bytes > 0 ? 0 : -1; }   // 0 = success

int main() {
    allocate_buffer(1024);          // result ignored: the error code is lost
    return 0;
}
```
```
warning: ignoring return value of 'int allocate_buffer(int)', declared with attribute 'nodiscard'
```

> 🎯 Every CUDA runtime function returns a `cudaError_t` that people routinely ignore. That's why every CUDA codebase wraps calls in a `CUDA_CHECK(...)` macro (Chapter 9).

---

## 4.2 Passing Arguments ⭐

There are three ways to hand data to a function:

```cpp
// pass_modes.cpp
#include <cstdio>

void by_value(int x)      { x = 100; }        // changes a local copy
void by_reference(int& x) { x = 100; }        // changes the caller's variable
void by_pointer(int* x)   { *x = 100; }       // changes what the pointer points to

int main() {
    int a = 1, b = 1, c = 1;
    by_value(a);
    by_reference(b);
    by_pointer(&c);
    std::printf("after by_value: a = %d\n", a);
    std::printf("after by_reference: b = %d\n", b);
    std::printf("after by_pointer: c = %d\n", c);
    return 0;
}
```

```
after by_value: a = 1
after by_reference: b = 100
after by_pointer: c = 100
```

(`-Wextra` even warns that `by_value` sets `x` but never uses it, because the assignment has no effect outside the function.)

```
by_value(a)            by_reference(b)          by_pointer(&c)
┌──────────┐           ┌──────────┐             ┌──────────┐
│ main: a=1│           │ main: b ◄┼──┐          │ main: c ◄┼──┐
└──────────┘           └──────────┘  │          └──────────┘  │
┌──────────┐           ┌──────────┐  │          ┌──────────┐  │
│ x = copy │           │ x is an  ├──┘          │ x holds  ├──┘
│ of a     │           │ alias of b│             │ &c       │
└──────────┘           └──────────┘             └──────────┘
```

| Mode | Syntax | Can modify caller? | Copies data? | Can be "null"? |
|---|---|---|---|---|
| By value | `f(T x)` | No | Yes, the whole object | — |
| By reference | `f(T& x)` | Yes | No | No (must refer to something) |
| By `const` reference | `f(const T& x)` | No | No | No |
| By pointer | `f(T* x)` | Yes (via `*x`) | Copies only the address | Yes (`nullptr`) |
| By pointer to `const` | `f(const T* x)` | No | Copies only the address | Yes |

A **reference** is an alias, another name for an existing variable. It must be initialized and can't be reseated. A **pointer** is a variable holding an address. Chapter 5 is a deep dive on pointers.

### The cost of copying

Passing by value copies the **entire object**. For an `int` that's nothing. For a `std::vector` with 10 million elements, it's 40 MB of copying on every call:

```cpp
// copy_cost.cpp
#include <chrono>
#include <cstdio>
#include <vector>

float sum_by_value(std::vector<float> v) {           // copies the whole vector
    float s = 0.0f;
    for (float x : v) s += x;
    return s;
}

float sum_by_const_ref(const std::vector<float>& v) { // no copy, read-only
    float s = 0.0f;
    for (float x : v) s += x;
    return s;
}

template <typename F>
double time_ms(F f, const std::vector<float>& v) {
    volatile float sink = 0.0f;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 50; ++r) sink = sink + f(v);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / 50;
}

int main() {
    std::vector<float> data(10'000'000, 1.0f);       // 40 MB
    std::printf("by value:     %.2f ms per call\n", time_ms(sum_by_value, data));
    std::printf("by const ref: %.2f ms per call\n", time_ms(sum_by_const_ref, data));
    return 0;
}
```

```
by value:     10.23 ms per call
by const ref: 5.48 ms per call
```

The copy (allocate 40 MB, copy it, free it) **almost doubled** the cost of the function.

### Decision guide

```
Does the function need to modify the caller's object?
├── Yes → T&   (or T* if "no object" must be allowed, or for C-style/CUDA APIs)
└── No  → Is the type small and cheap to copy? (int, float, double, pointers, small structs ≤ ~16 bytes)
          ├── Yes → T            (pass by value)
          └── No  → const T&     (strings, vectors, big structs)
```

> 💡 In CUDA-style code you'll mostly see **raw pointers** for arrays: `void scale(const float* in, float* out, int n)`. The array lives somewhere else (often on the GPU). The function just receives its address and size. That's the main reason pointers get a whole chapter next.

### `const` in parameters: let the compiler protect you

```cpp
// const_param.cpp
void scale(const float* in, float* out, int n, float s) {
    for (int i = 0; i < n; ++i) {
        out[i] = in[i] * s;
        in[i] = 0.0f;          // mistake: tries to modify read-only input
    }
}
```
```
error: assignment of read-only location '*(in + ...)'
```

`const` documents intent ("this function only reads `in`") **and** turns mistakes into compile errors. Mark every read-only pointer and reference parameter `const`.

> 🎯 In CUDA, `const float* __restrict__ in` also lets the compiler route reads through the faster read-only cache (Chapter 5).

---

## 4.3 Returning Values

### Return by value is cheap

```cpp
std::vector<float> make_data(int n) {
    std::vector<float> v(n, 1.0f);
    return v;                 // no copy: Return Value Optimization (RVO)
}
```

You might expect returning a big object to copy it. It doesn't. The compiler builds `v` directly in the caller's memory (**RVO**, guaranteed in many cases since C++17), or moves it (Chapter 13). **Return results by value. Don't use output parameters just to "avoid a copy".**

### Returning multiple values

```cpp
// returns.cpp
#include <cstdio>
#include <utility>

struct Stats {                     // a struct groups related results
    float min, max, mean;
};

Stats compute_stats(const float* data, int n) {
    Stats s{data[0], data[0], 0.0f};
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (data[i] < s.min) s.min = data[i];
        if (data[i] > s.max) s.max = data[i];
        sum += data[i];
    }
    s.mean = sum / n;
    return s;                      // returned by value: no copy thanks to RVO
}

std::pair<int, int> grid_and_block(int n) {
    int block = 256;
    return {(n + block - 1) / block, block};
}

// Old C style: output parameters through pointers
void min_max(const float* data, int n, float* out_min, float* out_max) {
    *out_min = *out_max = data[0];
    for (int i = 1; i < n; ++i) {
        if (data[i] < *out_min) *out_min = data[i];
        if (data[i] > *out_max) *out_max = data[i];
    }
}

int main() {
    float v[] = {3.0f, -1.0f, 4.0f, 1.5f, 9.0f};
    Stats s = compute_stats(v, 5);
    std::printf("min=%.1f max=%.1f mean=%.2f\n", s.min, s.max, s.mean);

    auto [grid, block] = grid_and_block(1000);          // structured bindings (C++17)
    std::printf("grid=%d block=%d\n", grid, block);

    float lo, hi;
    min_max(v, 5, &lo, &hi);
    std::printf("lo=%.1f hi=%.1f\n", lo, hi);
    return 0;
}
```

```
min=-1.0 max=9.0 mean=3.30
grid=4 block=256
lo=-1.0 hi=9.0
```

| Technique | When to use |
|---|---|
| Return a **struct** | Best default. Fields have names, so it reads clearly. |
| `std::pair` / `std::tuple` + structured bindings | Quick two- or three-value returns |
| **Output pointer parameters** | C APIs and **CUDA APIs**: `cudaMalloc(&ptr, bytes)` returns an error code *and* outputs a pointer |

### Never return a reference or pointer to a local

```cpp
// dangling.cpp
#include <cstdio>

int& make_value() {
    int local = 42;
    return local;              // returns a reference to a variable that is about to die
}

int main() {
    int& r = make_value();
    std::printf("%d\n", r);
    return 0;
}
```
```
warning: reference to local variable 'local' returned [-Wreturn-local-addr]
Segmentation fault
```

`local` lives in the function's **stack frame** (section 4.6), which is destroyed when the function returns. The reference now points at garbage. This is a **dangling reference**.

---

## 4.4 Overloading and Default Arguments

### Overloading: same name, different parameter types

```cpp
// overload.cpp
#include <cstdio>

float  square(float x)  { std::printf("  square(float)  "); return x * x; }
double square(double x) { std::printf("  square(double) "); return x * x; }
int    square(int x)    { std::printf("  square(int)    "); return x * x; }

void launch(int n, int block_size = 256, bool verbose = false) {
    std::printf("launch n=%d block=%d verbose=%d\n", n, block_size, verbose);
}

int main() {
    std::printf("%g\n", static_cast<double>(square(3.0f)));
    std::printf("%g\n", square(3.0));
    std::printf("%d\n", square(3));
    launch(1000);
    launch(1000, 128);
    launch(1000, 128, true);
    return 0;
}
```

```
  square(float)  9
  square(double) 9
  square(int)    9
launch n=1000 block=256 verbose=0
launch n=1000 block=128 verbose=0
launch n=1000 block=128 verbose=1
```

The compiler picks the overload whose parameter types match the arguments best. This is **overload resolution**. Note that `square(3.0f)` and `square(3.0)` call **different functions**. That's how `std::sqrt(float)` stays in single precision while `std::sqrt(double)` uses double (relevant to Chapter 2's accidental-double problem).

Overloads can't differ **only** by return type. The compiler picks the overload from the arguments, not from how you use the result.

### Ambiguity errors

```cpp
// ambiguous.cpp
float  square(float x)  { return x * x; }
double square(double x) { return x * x; }

int main() {
    long n = 3;
    return static_cast<int>(square(n));    // long -> float or long -> double? Both are equally good.
}
```
```
error: call of overloaded 'square(long int&)' is ambiguous
note: candidate: 'float square(float)'
note: candidate: 'double square(double)'
```

Fix: cast at the call site (`square(static_cast<float>(n))`) or add an overload for the type.

### Default arguments

`launch(int n, int block_size = 256, bool verbose = false)`:
- Defaults must come **last** (rightmost parameters).
- You can't skip a middle argument: `launch(1000, , true)` is invalid.
- Put defaults in the **declaration** (the header), not repeated in the definition.

---

## 4.5 `inline`, `static` and `static` Locals

These keywords mean different things in different places, which confuses everyone at first.

### `inline` functions

Originally, `inline` was a hint to "paste the body at the call site" instead of making a call. Today:

1. **Optimization:** the compiler inlines small functions **on its own** at `-O2`, whether or not you write `inline`.
2. **Linkage (the meaning that matters now):** `inline` allows the **same function definition to appear in multiple translation units**. This is how you put a function body in a header without "multiple definition" errors (Chapter 1, Lab 3c).

See the compiler decide for itself:

```cpp
// inline_demo.cpp
static inline float lerp(float a, float b, float t) { return a + t * (b - a); }

void blend(const float* a, const float* b, float* out, int n, float t) {
    for (int i = 0; i < n; ++i) out[i] = lerp(a[i], b[i], t);
}
```

```bash
g++ -O0 -S inline_demo.cpp -o - | grep -c call    # → 1   (a real call to lerp)
g++ -O2 -S inline_demo.cpp -o - | grep -c call    # → 0   (lerp pasted into the loop)
```

Inlining matters for performance because a call has overhead, and more importantly, inlining lets the optimizer see through the function and **vectorize the loop**.

### `static` functions (file-local)

A `static` function at file scope has **internal linkage**: it's invisible outside its `.cpp` file. Use it for helpers that are private to one file. (An anonymous `namespace { ... }` does the same in modern C++. Chapter 10 covers linkage fully.)

### `static` local variables

Inside a function, `static` means **"initialize once, keep the value between calls"**:

```cpp
// static_local.cpp
#include <cstdio>

int next_id() {
    static int counter = 0;      // initialized once, lives for the whole program
    return ++counter;
}

int bad_next_id() {
    int counter = 0;             // a fresh variable on every call
    return ++counter;
}

int main() {
    for (int i = 0; i < 3; ++i) std::printf("next_id() = %d   bad_next_id() = %d\n", next_id(), bad_next_id());
    return 0;
}
```

```
next_id() = 1   bad_next_id() = 1
next_id() = 2   bad_next_id() = 1
next_id() = 3   bad_next_id() = 1
```

Useful for one-time setup (e.g., caching a device property query). But a `static` local is **shared state**: dangerous with multiple threads (Chapter 22), and not usable the same way in GPU device code.

| Where | `static` means | `inline` means |
|---|---|---|
| Function at file scope | Private to this `.cpp` (internal linkage) | Definition may appear in many `.cpp` files (put it in a header) |
| Local variable | One instance kept for the whole program | — |
| Class member | Shared by all objects (Chapter 11) | — |

---

## 4.6 The Call Stack and Recursion

Every function call pushes a **stack frame** onto the **call stack**. The frame holds the parameters, local variables and the return address. Returning pops it.

```
main() calls compute(), which calls helper():

   high addresses
  ┌───────────────────┐
  │ main's frame      │  locals of main
  ├───────────────────┤
  │ compute's frame   │  parameters, locals, return address → main
  ├───────────────────┤
  │ helper's frame    │  parameters, locals, return address → compute
  ├───────────────────┤ ← stack pointer (grows downward)
  │   (free stack)    │
  │        ...        │
  └───────────────────┘   limit: typically 8 MB on Linux (ulimit -s), 1 MB on Windows
```

This explains three things:
1. **Local variables are fast** to create and destroy (just move the stack pointer).
2. **Returning a pointer or reference to a local is a bug** (section 4.3). The frame is gone.
3. **The stack is small.** Deep recursion or a huge local array overflows it.

### Recursion

A function that calls itself needs a **base case** that stops the recursion:

```cpp
// recursion.cpp
#include <cstdio>
#include <cstdlib>

long long sum_recursive(int n) {
    if (n == 0) return 0;               // base case
    return n + sum_recursive(n - 1);    // recursive case
}

long long sum_iterative(int n) {
    long long s = 0;
    for (int i = 1; i <= n; ++i) s += i;
    return s;
}

int main(int argc, char** argv) {
    int n = (argc > 1) ? std::atoi(argv[1]) : 1000;
    std::printf("iterative: %lld\n", sum_iterative(n));
    std::printf("recursive: %lld\n", sum_recursive(n));
    return 0;
}
```

```bash
g++ -std=c++17 -O0 -g recursion.cpp -o recursion
./recursion 100000
./recursion 10000000
```
```
iterative: 5000050000
recursive: 5000050000
iterative: 50000005000000
Segmentation fault
```

10 million nested calls × ~48 bytes per frame ≈ 480 MB, far more than the 8 MB stack. This is a **stack overflow**. (Check your limit with `ulimit -s`. Ours is 8192 KB.) With `-O2` the compiler may turn this recursion into a loop, but you can't rely on that.

Large local arrays overflow the stack too:

```cpp
void bad() {
    float big[10'000'000];      // 40 MB on the stack → crash
}
```

Use the heap instead (`std::vector`, Chapter 7).

> 💡 **Rule:** Prefer loops for linear work. Use recursion only when the depth is small and bounded (tree traversal, divide-and-conquer with log₂(n) depth).

---

## 4.7 Function Pointers

Functions have addresses too. A **function pointer** lets you pass "which operation to do" as an argument:

```cpp
// func_ptr.cpp
#include <cstdio>

float add(float a, float b) { return a + b; }
float mul(float a, float b) { return a * b; }
float max_op(float a, float b) { return a > b ? a : b; }

// 'op' is a pointer to any function taking (float, float) and returning float
float reduce(const float* data, int n, float init, float (*op)(float, float)) {
    float acc = init;
    for (int i = 0; i < n; ++i) acc = op(acc, data[i]);
    return acc;
}

int main() {
    float v[] = {2.0f, 5.0f, 1.0f, 4.0f};
    std::printf("sum = %g\n", static_cast<double>(reduce(v, 4, 0.0f, add)));
    std::printf("product = %g\n", static_cast<double>(reduce(v, 4, 1.0f, mul)));
    std::printf("max = %g\n", static_cast<double>(reduce(v, 4, -1e30f, max_op)));

    using BinaryOp = float (*)(float, float);       // a readable alias for the type
    BinaryOp ops[] = {add, mul, max_op};
    const char* names[] = {"add", "mul", "max"};
    for (int i = 0; i < 3; ++i) std::printf("%s(3, 4) = %g\n", names[i], static_cast<double>(ops[i](3.0f, 4.0f)));
    return 0;
}
```

```
sum = 12
product = 40
max = 5
add(3, 4) = 7
mul(3, 4) = 12
max(3, 4) = 4
```

Reading the syntax `float (*op)(float, float)`: "`op` is a pointer (`*op`) to a function taking `(float, float)` and returning `float`." The parentheses around `*op` matter. Without them it declares a function returning `float*`. A `using` alias makes it readable.

> One `reduce` handles sum, product and max. This "pass the operation in" idea is the basis of generic parallel libraries. Thrust's `thrust::reduce(begin, end, init, op)` works the same way. In practice, **templates + functors/lambdas** (Chapters 16 and 18) replace function pointers because they can be inlined, while a call through a pointer usually can't.

---

## 4.8 `main`, `argc` and `argv`

`main` can receive command-line arguments, which is essential for benchmarks where you vary the problem size:

```cpp
// args.cpp
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    std::printf("argc = %d\n", argc);
    for (int i = 0; i < argc; ++i) std::printf("argv[%d] = \"%s\"\n", i, argv[i]);

    // Typical benchmark setup: problem size and block size with defaults
    long n     = (argc > 1) ? std::strtol(argv[1], nullptr, 10) : 1'000'000;
    int  block = (argc > 2) ? std::atoi(argv[2]) : 256;
    std::printf("n = %ld, block = %d, blocks = %ld\n", n, block, (n + block - 1) / block);
    return 0;
}
```

```bash
./args 5000000 128
```
```
argc = 3
argv[0] = "./args"
argv[1] = "5000000"
argv[2] = "128"
n = 5000000, block = 128, blocks = 39063
```

- `argc` = number of arguments, **including the program name**
- `argv` = array of C strings (`char*`). `argv[0]` is the program name.
- Convert with `std::atoi` (simple, no error reporting) or `std::strtol` / `std::stoi` (detect errors)
- `main`'s return value is the **exit code**: `0` = success, anything else = failure. Shell scripts and CI check it (`echo $?`).

---

## 4.9 CUDA Connection

CUDA adds **function qualifiers** that say where a function runs and who can call it:

| Qualifier | Runs on | Called from | Notes |
|---|---|---|---|
| (none) / `__host__` | CPU | CPU | Ordinary C++ |
| `__global__` | GPU | CPU (or GPU, with dynamic parallelism) | A **kernel**. Must return `void`. Launched with `<<<grid, block>>>`. |
| `__device__` | GPU | GPU | Helper function for kernels |
| `__host__ __device__` | Both | Both | Compiled twice. Great for small math helpers. |

How Chapter 4's ideas apply:

| Chapter 4 concept | In CUDA |
|---|---|
| Pass by value | **All kernel arguments are passed by value.** They're copied into a special constant parameter memory at launch. The parameter limit is 4 KB traditionally, raised to ~32 KB on recent toolkits and GPUs. |
| Pass by reference | Don't pass host references or host pointers to kernels. The GPU can't access host memory that way. Pass **device pointers**. |
| Small struct by value | Common and efficient: `kernel<<<g, b>>>(params, d_out)` with a `Params` struct (see below) |
| `const T*` | Read-only inputs: `const float* __restrict__ in` |
| Return values | Kernels return `void`. Results are written through **output pointers** into device memory. |
| Output parameters | The CUDA API style: `cudaMalloc(&d_ptr, bytes)` returns `cudaError_t` and outputs the pointer |
| `[[nodiscard]]` mindset | Always check `cudaError_t`. Kernel launches report errors via `cudaGetLastError()`. |
| Overloading | Works for `__device__` functions. `sqrtf` vs `sqrt` overloads matter for precision and speed. |
| Default arguments | Work for `__device__` and host functions |
| Inlining | `__device__` functions are inlined aggressively by default. `__forceinline__` and `__noinline__` give control. |
| Call stack and recursion | Device recursion is supported, but the per-thread stack is small (about 1 KB by default, adjustable with `cudaDeviceSetLimit(cudaLimitStackSize, ...)`). Avoid deep recursion in kernels. |
| Big local arrays | Spill out of registers into slow "local memory". Keep per-thread arrays small. |
| Function pointers | Possible in device code but restricted and slow. Use templates/functors instead (Chapter 18). |
| `static` locals | Not used the same way in kernels. Use `__shared__` or global memory for shared state. |
| `argc`/`argv` | Your host `main` reads problem sizes, as in section 4.8 |
| Asynchronous calls | A kernel launch **returns immediately**, before the GPU finishes. Unlike a normal call, you must synchronize before using results. |

A kernel that uses this chapter's ideas:

```cpp
struct Params { int width, height; float scale, offset; };    // small struct, by value

__host__ __device__ inline float transform(float x, float s, float o) {   // runs on CPU and GPU
    return x * s + o;
}

__global__ void process(Params p, const float* __restrict__ in, float* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.width * p.height) out[i] = transform(in[i], p.scale, p.offset);
}   // returns void: results go through 'out'
```

On the CPU first:

```cpp
// struct_arg.cpp
#include <cstdio>

struct Params {            // kernels often take a struct of parameters by value
    int width, height;
    float scale, offset;
};

void process(Params p, float* out) {      // p is copied: 16 bytes
    for (int i = 0; i < p.width * p.height; ++i) out[i] = i * p.scale + p.offset;
}

int main() {
    float out[6];
    Params p{3, 2, 0.5f, 1.0f};
    process(p, out);
    std::printf("sizeof(Params) = %zu, out[5] = %g\n", sizeof(Params), static_cast<double>(out[5]));
    return 0;
}
```
```
sizeof(Params) = 16, out[5] = 3.5
```

---

## Hands-On Labs

```bash
mkdir -p ~/cpp-for-cuda/ch04 && cd ~/cpp-for-cuda/ch04
```

### Lab 1 — Three Ways to Pass

1. Run `pass_modes.cpp`. Predict each output before running.
2. Write `swap` three ways: `swap_value(int, int)` (show that it fails), `swap_ref(int&, int&)` and `swap_ptr(int*, int*)`. Test each one.
3. Call `swap_ptr(nullptr, &x)`. What happens? Add a guard. Can `swap_ref` ever receive a "null"?

### Lab 2 — Measure the Copy

1. Run `copy_cost.cpp` with `-O2`.
2. Add a third version that takes `std::vector<float>&` (non-const). Is it as fast as `const&`? What's the practical difference?
3. Add a version taking `const float* data, size_t n` and call it with `data.data(), data.size()`. Compare the speed. This pointer-plus-size form is how you'll pass arrays to CUDA kernels.
4. Change the vector size to 100 elements. Is the by-value penalty still visible? What does that tell you about when copying matters?

### Lab 3 — Stats Library

Write `stats.h` / `stats.cpp` / `main.cpp` (multi-file, as in Chapter 1):

```cpp
// stats.h
#pragma once
#include <cstddef>

struct Stats { float min, max, mean, stddev; };

[[nodiscard]] Stats compute_stats(const float* data, std::size_t n);
void normalize(float* data, std::size_t n, const Stats& s);   // (x - mean) / stddev, in place
```

- `compute_stats` takes a read-only pointer and returns a struct.
- `normalize` modifies the array in place and takes `Stats` by `const&`. Could it take `Stats` by value instead? Which would you choose for a 16-byte struct?
- In `main`, fill a `std::vector<float>` with random numbers, compute the stats, normalize, and recompute the stats. You should get mean ≈ 0 and stddev ≈ 1.
- Use structured bindings: `auto [mn, mx, mean, sd] = compute_stats(...);`
- Remove the use of the return value somewhere and confirm the `[[nodiscard]]` warning.

### Lab 4 — Overloads and Defaults

1. Run `overload.cpp`. Then add `square(long)` and confirm `ambiguous.cpp` now compiles.
2. Write overloaded `print_array` functions for `const int*`, `const float*` and `const double*` (each with an `int n` parameter and a default `int max_items = 10`). Print `"..."` if `n > max_items`.
3. Try to overload `float f(int)` and `double f(int)`. Read the compiler error.

### Lab 5 — The Stack

1. Run `recursion.cpp` with 1,000, 100,000 and 10,000,000. Find the approximate depth where it crashes on your machine (try a binary search).
2. Run the crashing case under `gdb` and type `bt -3` to see the last frames. How deep was the stack?
3. Rebuild with `-O2`. Does it still crash? Look at the assembly for a `call` inside `sum_recursive`.
4. Write a function with a 20 MB local array (`char big[20'000'000]; big[0] = 1;`) and observe the crash. Fix it with `std::vector<char>`.
5. Run `ulimit -s` and then `ulimit -s unlimited` (in that shell only) and retry. Then reset it. Why isn't raising the limit a real fix?

### Lab 6 — A Generic `transform` with Function Pointers

1. Run `func_ptr.cpp`.
2. Write `void transform(const float* in, float* out, int n, float (*f)(float))` and functions `square_f`, `negate_f`, `relu_f` (`max(0, x)`) and `sigmoid_f` (`1 / (1 + exp(-x))`). Apply each to an array.
3. Benchmark `transform` with `relu_f` vs a hand-written ReLU loop on 50M elements at `-O2`. The function-pointer version is usually slower. Why? (Hint: can the compiler inline through a pointer it only knows at runtime?) Keep this result, because you'll fix it with templates in Chapter 18.

### Lab 7 — A Configurable Benchmark

Combine everything: write `bench_saxpy.cpp` that:
- reads `n` (default 10M) and `reps` (default 20) from `argv`, and validates them (print usage and `return 1` if invalid)
- has `void saxpy(float a, const float* x, float* y, std::size_t n)` (`y = a*x + y`)
- times it with `std::chrono` and prints ms per call and GB/s (bytes moved = 3 × n × 4)
- returns exit code 0 on success. Check it with `echo $?`.

Run it for n = 10³, 10⁵, 10⁷, 10⁸ and record the GB/s. You'll reuse this harness for the rest of the course.

---

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| Passing big objects by value | Slow calls, hidden allocations | `const T&` |
| Expecting by-value changes to stick | "My function didn't change anything" | Pass `T&` or `T*` |
| Missing `const` on read-only params | Accidental writes compile silently | `const T*`, `const T&` |
| Returning a reference or pointer to a local | Garbage values, crashes | Return by value |
| Ambiguous overloads | Compile error | Cast at the call site, or add the exact overload |
| Default arguments in both declaration and definition | Compile error | Defaults only in the declaration |
| Deep recursion or big local arrays | Stack overflow (segfault) | Loops, heap allocation (`std::vector`) |
| Ignoring error-code return values | Silent failures | `[[nodiscard]]`, check every result |
| Function pointer in a hot loop | No inlining, slow | Templates + lambdas (Chapter 18) |
| `static` local in multi-threaded code | Data races | Avoid, or synchronize (Chapter 22) |

---

## Exercises

**Easy**
1. Write `float clamp(float x, float lo = 0.0f, float hi = 1.0f)` and test it with one, two and three arguments.
2. Write `void fill(float* data, int n, float value)` and `void iota(int* data, int n, int start = 0)`.
3. Explain the output of calling `void inc(int x) { ++x; }` and `void inc(int& x) { ++x; }` on the same variable. What happens if both overloads exist with the same name and you call `inc(a)` on an `int a`? Try it, and read the error.

**Medium**
4. Write `int find_first(const float* data, int n, float target)` that returns the index or `-1`. Then write `bool find_first(const float* data, int n, float target, int* out_index)`. Which API do you prefer, and why?
5. Write a recursive `int binary_search(const int* sorted, int lo, int hi, int target)` and an iterative version. What's the maximum recursion depth for 1 billion elements?
6. Write a `Timer` helper as a function `double time_ms(void (*fn)(), int reps)` and use it to time three different functions.

**Challenging**
7. Implement recursive **merge sort** on `std::vector<int>` (pass by reference, use a temporary buffer). Then implement **bottom-up iterative** merge sort using widths 1, 2, 4, 8… (look back at the halving and doubling loops from Chapter 3). Compare the speed on 10M elements. The iterative structure is the one GPUs use.
8. Build a mini command dispatcher: map strings like `"add"`, `"mul"`, `"max"` (from `argv[1]`) to function pointers in an array of `struct { const char* name; float (*fn)(float, float); }`, then apply the chosen function to all remaining command-line numbers as a reduction.

---

## Quiz

1. What's the difference between a function declaration and a definition?
2. Which three ways can you pass an argument? Which can modify the caller's variable?
3. When should you pass by `const T&` instead of by value?
4. Why is returning a large `std::vector` by value usually cheap?
5. What's wrong with `int& f() { int x = 5; return x; }`?
6. Why is `square(n)` ambiguous when `n` is a `long` and only `float` and `double` overloads exist?
7. What does `inline` mainly mean in modern C++?
8. What does `static` mean on a local variable? On a function at file scope?
9. What causes a stack overflow? Name two ways to trigger one.
10. Write the type of a pointer to a function taking two `int`s and returning `bool`.
11. What is `argv[0]`? What does `main`'s return value mean?
12. What must a `__global__` function return, and how are its arguments passed?
13. Why can't you pass a `std::vector<float>&` to a CUDA kernel?

<details>
<summary><b>Answers</b></summary>

1. A declaration gives the name, return type and parameter types (no body). A definition also provides the body. You can have many declarations but only one definition.
2. By value, by reference, by pointer. Reference and pointer can modify the caller's variable (unless they're `const`).
3. When the type is expensive to copy (strings, vectors, large structs) and the function only reads it.
4. Return value optimization (RVO) builds the object directly in the caller's storage, or the vector is moved. Either way, no element-by-element copy.
5. It returns a reference to a local variable that's destroyed when the function returns. That's a dangling reference and undefined behavior.
6. Converting `long` to `float` and `long` to `double` are both standard conversions of equal rank. Neither is better, so the call is ambiguous.
7. That the definition may appear in multiple translation units (e.g., in a header) without violating the One Definition Rule. Inlining itself is decided by the optimizer.
8. Local: one instance, initialized once, kept between calls. File-scope function: internal linkage, visible only in that `.cpp` file.
9. Using more stack than the limit (about 8 MB on Linux). Deep or infinite recursion, or very large local arrays.
10. `bool (*)(int, int)`, e.g. `bool (*cmp)(int, int);` or `using Cmp = bool (*)(int, int);`.
11. The program name (as typed). The exit code: 0 = success, non-zero = failure.
12. `void`. By value: copied into kernel parameter memory at launch.
13. The vector and its data live in host memory, which the GPU can't access through a reference. Kernels need device pointers, i.e. memory allocated with `cudaMalloc`, passed as `float*` plus a size.

</details>

---

## Cheat Sheet

```cpp
// ── Passing ──────────────────────────────────────────────────
void f(int x);                 // by value: copy, small types
void f(int& x);                // by reference: modify caller
void f(const BigType& x);      // read-only, no copy
void f(float* p, size_t n);    // pointer + size: arrays (CUDA style)
void f(const float* p, size_t n);   // read-only array

// ── Returning ───────────────────────────────────────────────
Stats compute();                        // struct by value (RVO, cheap)
std::pair<int,int> g();  auto [a, b] = g();   // structured bindings
[[nodiscard]] int try_alloc();          // warn if the result is ignored
// ❌ never return T& or T* to a local

// ── Overloading & defaults ──────────────────────────────────
float  sq(float);  double sq(double);   // chosen by argument types
void launch(int n, int block = 256);    // defaults: rightmost, declaration only

// ── Keywords ────────────────────────────────────────────────
inline  int h() {...}         // OK to define in a header
static  int helper() {...}    // private to this .cpp
int id() { static int c = 0; return ++c; }   // persists between calls

// ── Function pointers ───────────────────────────────────────
using BinOp = float (*)(float, float);
float reduce(const float*, int, float init, BinOp op);

// ── main ────────────────────────────────────────────────────
int main(int argc, char** argv) {
    long n = argc > 1 ? std::strtol(argv[1], nullptr, 10) : 1'000'000;
    return 0;                   // exit code
}
```

| CUDA | Meaning |
|---|---|
| `__global__ void k(...)` | Kernel: GPU, launched from host, returns `void`, args by value |
| `__device__ T f(...)` | GPU helper, inlined by default |
| `__host__ __device__ T f(...)` | Compiled for both CPU and GPU |
| `__forceinline__` / `__noinline__` | Inlining control |
| `cudaMalloc(&ptr, bytes)` | Output pointer parameter + error-code return |
| `cudaDeviceSetLimit(cudaLimitStackSize, n)` | Per-thread GPU stack size |

---

**Next:** Chapter 5 — Pointers — Deep Dive ⭐
