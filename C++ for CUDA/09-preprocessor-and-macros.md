# Chapter 9: The Preprocessor and Macros

> **Part 1 — Foundations** · Prerequisites: Chapters 1–8 · Estimated time: 4–6 hours
> Open any real CUDA project and within the first few lines you'll see `#include` guards, a `CUDA_CHECK(...)` macro, `#ifdef __CUDA_ARCH__` and `#pragma unroll`. This chapter explains the text-substitution engine that runs before the compiler, how to use it well, and when not to use it at all.

---

## Learning Objectives

By the end of this chapter you will be able to:

1. Explain what the preprocessor does, and inspect its output with `g++ -E`
2. Use `#include` correctly, and protect headers with include guards or `#pragma once`
3. Define object-like macros, pass them with `-D`, and know when `constexpr` is better
4. Build several configurations from one source with `#if`, `#ifdef`, `#elif`, `#error` and `NDEBUG`
5. Spot and fix the classic macro bugs: missing parentheses, double evaluation, the dangling `else`
6. Write multi-statement macros with the `do { ... } while (0)` idiom
7. Use `__FILE__`, `__LINE__`, `__func__` and `std::source_location` for diagnostics
8. Use stringification (`#`), token pasting (`##`), variadic macros and X-macros
9. Control the compiler with `#pragma` and `_Pragma`, including loop unrolling
10. Build a production-quality `CUDA_CHECK` macro and test it without a GPU
11. Write headers that compile with both `g++` and `nvcc`, using `__CUDACC__` and `__CUDA_ARCH__`

Build everything with `-std=c++20` (for `__VA_OPT__` and `std::source_location`).

---

## 9.1 What the Preprocessor Does

Recall from Chapter 1 that compilation starts with **preprocessing**. The preprocessor is a **text processor**. It knows nothing about types, scopes or functions. It handles lines starting with `#`, substitutes macros, and removes comments, then hands the result (a *translation unit*) to the compiler proper.

```cpp
// macro_demo.cpp — see what the preprocessor produces: g++ -E -P macro_demo.cpp
#define N 256
#define BLOCK_BYTES (N * sizeof(float))
#define SQUARE(x) ((x) * (x))

int main() {
    float buffer[N];               // comments disappear too
    unsigned long bytes = BLOCK_BYTES;
    int s = SQUARE(N + 1);
#ifdef USE_DOUBLE
    double scale = 2.0;
#else
    float scale = 2.0f;
#endif
    return (int)(buffer[0] * scale + bytes + s);
}
```

See exactly what the compiler receives with `-E` (stop after preprocessing). `-P` drops the line markers:

```bash
g++ -E -P macro_demo.cpp
```

```cpp
int main() {
    float buffer[256];
    unsigned long bytes = (256 * sizeof(float));
    int s = ((256 + 1) * (256 + 1));
    float scale = 2.0f;
    return (int)(buffer[0] * scale + bytes + s);
}
```

Every macro has been pasted in as text, the comment is gone, and the `#ifdef` picked one branch. Define the macro on the command line and the other branch is chosen:

```bash
g++ -E -P -DUSE_DOUBLE macro_demo.cpp | grep scale
```
```
    double scale = 2.0;
    return (int)(buffer[0] * scale + bytes + s);
```

`#include` is also just text pasting. A one-line file containing `#include <cstdio>` becomes over a thousand lines:

```bash
echo '#include <cstdio>' > inc.cpp
g++ -E inc.cpp | wc -l          # 1049
g++ -H -fsyntax-only inc.cpp    # print the tree of included headers
```
```
. /usr/include/c++/13/cstdio
.. /usr/include/x86_64-linux-gnu/c++/13/bits/c++config.h
... /usr/include/x86_64-linux-gnu/c++/13/bits/os_defines.h
.... /usr/include/features.h
..... /usr/include/features-time64.h
...... /usr/include/x86_64-linux-gnu/bits/wordsize.h
...
```

(The dots show the nesting depth.) This is why headers affect compile times, and why `-E` is the first tool to reach for when a macro does something you don't understand.

> 🎯 **CUDA alert:** `nvcc` runs the preprocessor **several times** on a `.cu` file: once for the host pass and once for each GPU architecture you compile for. Each pass defines different macros (section 9.12). `nvcc -E` works too, and `nvcc --keep` leaves every intermediate file, including the preprocessed ones (`*.ii`, `*.cpp1.ii`, ...), in the build directory.

---

## 9.2 `#include` and Include Guards

Two forms:

| Form | Searches | Use for |
|---|---|---|
| `#include "file.h"` | The directory of the current file first, then the `-I` directories, then the system directories | Your project's headers |
| `#include <file>` | The `-I` directories, then the system directories | Standard library, system and third-party headers |

Add search directories with `-I path` (e.g. `-I include/`, or `-I /usr/local/cuda/include`).

Because `#include` pastes text, a header included twice gets compiled twice. That is easy to do by accident. Here `main.cpp` includes `vec.h` directly, and again through `physics.h`:

```cpp
// physics.h — also needs Vec2
#include "vec.h"
inline Vec2 gravity() { return {0.0f, -9.81f}; }
```

```cpp
// main.cpp — includes vec.h twice: directly and through physics.h
#include "vec.h"
#include "physics.h"
#include <cstdio>
int main() {
    Vec2 g = gravity();
    std::printf("g = (%.2f, %.2f)\n", g.x, g.y);
}
```

If `vec.h` is just `struct Vec2 { float x, y; };`, compilation fails:

```
vec.h:2:8: error: redefinition of 'struct Vec2'
vec.h:2:8: note: previous definition of 'struct Vec2'
```

The fix is an **include guard**:

```cpp
// vec.h
#ifndef VEC_H            // first time: VEC_H is not defined, so keep going
#define VEC_H            // define it, so a second include skips everything

struct Vec2 { float x, y; };

#endif // VEC_H
```

Or the shorter, non-standard but universally supported `#pragma once`:

```cpp
// vec_once.h
#pragma once             // non-standard but supported by GCC, Clang, MSVC, NVCC

struct Vec2 { float x, y; };
```

Both versions compile and run (`g = (0.00, -9.81)`), and `g++ -E -P main.cpp | grep -c "struct Vec2"` confirms that the struct now appears only **once** in the translation unit.

| | Include guard | `#pragma once` |
|---|---|---|
| Standard C++ | ✅ | ❌ (but supported by GCC, Clang, MSVC, NVCC) |
| Risk | Two headers accidentally using the same macro name | Rare edge cases with symlinks or copies of the same file |
| Typing | Three lines, unique name needed | One line |

**Every header you write gets one or the other.** Many projects use `#pragma once`. Use project-specific guard names (`MYLIB_VEC_H`), never names starting with an underscore and a capital letter, which are reserved for the implementation.

> 🎯 **CUDA alert:** CUDA's own headers (`cuda_runtime.h`, `cuda_fp16.h`) use include guards, and you include them like any other system header: `#include <cuda_runtime.h>`. `nvcc` adds the CUDA include directory automatically. With `g++`, you add `-I/usr/local/cuda/include` yourself when compiling `.cpp` files that call the CUDA runtime API.

---

## 9.3 Object-Like Macros and `-D`

`#define NAME replacement` makes the preprocessor replace every later occurrence of the token `NAME`:

```cpp
#define BLOCK_SIZE 256
#define PI 3.14159265f
#define VERSION_STRING "1.4.2"
#undef BLOCK_SIZE              // forget it from here on
```

You can also define macros from the command line, which is how build systems configure code:

```bash
g++ -DBLOCK_SIZE=512 -DUSE_DOUBLE -DNDEBUG app.cpp     # -DNAME alone defines it as 1
g++ -UNDEBUG app.cpp                                   # -U undefines
```

For plain constants in modern C++, prefer `constexpr`:

| `#define BLOCK_SIZE 256` | `constexpr int BLOCK_SIZE = 256;` |
|---|---|
| No type: just the text `256` | Has a type (`int`) |
| Ignores scopes and namespaces, so it can clash with any identifier anywhere | Obeys scope and namespaces |
| Invisible to the debugger | Visible in `gdb` |
| Can be set with `-D` and tested with `#if` | Can't be tested by `#if` |

So: use `constexpr` for values the **code** uses, and macros only for things the **preprocessor** must see, such as build configuration, conditional compilation and the diagnostic tricks later in this chapter.

> 🎯 **CUDA alert:** CUDA code uses both. `constexpr int TILE = 32;` works on the device and can size `__shared__ float tile[TILE][TILE];`. Build-time switches like `-DUSE_FP16` or `-DBLOCK_SIZE=128` let you compile and benchmark several kernel variants from one source file. In older codebases you'll also see macros used where a template parameter would be the modern choice.

---

## 9.4 Conditional Compilation

The preprocessor can include or drop blocks of code based on conditions it evaluates **before compiling**:

| Directive | Meaning |
|---|---|
| `#if expr` | Integer expression on macros. Undefined names count as 0 |
| `#ifdef NAME` / `#ifndef NAME` | Is `NAME` defined (or not)? |
| `#if defined(A) && !defined(B)` | Combined tests |
| `#elif expr` / `#else` / `#endif` | Branches |
| `#error "msg"` | Stop the build with a message |
| `#warning "msg"` | Print a warning (standard since C++23, long supported by GCC/Clang) |

```cpp
// conditional.cpp — one source file, several builds
#include <cassert>
#include <cstdio>

// Configuration with defaults that -D can override
#ifndef TILE
#define TILE 16
#endif

// Validate the configuration at preprocessing time
#if (TILE & (TILE - 1)) != 0
#error "TILE must be a power of two"
#endif
#if TILE > 32
#warning "TILE > 32: a 2D block of TILE*TILE threads would exceed 1024 threads"
#endif

// Choose a precision for the whole build
#if defined(USE_DOUBLE)
using real = double;
#define REAL_NAME "double"
#elif defined(USE_HALF)
#error "half precision needs a GPU type; not available on the host"
#else
using real = float;
#define REAL_NAME "float"
#endif

// Debug-only code
#ifdef DEBUG
#define DBG(...) std::printf("debug: " __VA_ARGS__)
#else
#define DBG(...) ((void)0)        // expands to nothing useful, still needs the ';'
#endif

// Feature-test macros: ask whether the library has a feature
#include <version>
#if defined(__cpp_lib_bit_cast)
#define HAS_BIT_CAST 1
#else
#define HAS_BIT_CAST 0
#endif

real average(const real* v, int n) {
    assert(v != nullptr && n > 0 && "average() needs a non-empty array");
    real s = 0;
    for (int i = 0; i < n; ++i) s += v[i];
    DBG("sum = %f over %d values\n", (double)s, n);
    return s / n;
}

int main() {
    std::printf("TILE = %d, real = %s (%zu bytes), bit_cast available: %d\n",
                TILE, REAL_NAME, sizeof(real), HAS_BIT_CAST);
    static_assert(TILE * TILE <= 1024, "a TILE x TILE block must fit in 1024 threads");

    real data[4] = {1, 2, 3, 4};
    std::printf("average = %f\n", (double)average(data, 4));

#if 0
    this code is never compiled, so it does not have to be valid C++ (handy for disabling blocks)
#endif

    std::printf("calling average(nullptr, 0)...\n");
    average(nullptr, 0);                       // assert fires unless NDEBUG is defined
    std::printf("still running: NDEBUG removed the assert\n");
}
```

The default build: `float`, asserts enabled. The `assert` catches the bad call:

```bash
g++ -std=c++20 -Wall -Wextra conditional.cpp -o conditional && ./conditional
```
```
TILE = 16, real = float (4 bytes), bit_cast available: 1
average = 2.500000
calling average(nullptr, 0)...
conditional: conditional.cpp:45: real average(const real*, int): Assertion `v != nullptr && n > 0 && "average() needs a non-empty array"' failed.
Aborted
```

A debug, double-precision release build:

```bash
g++ -std=c++20 -DDEBUG -DUSE_DOUBLE -DNDEBUG conditional.cpp -o conditional && ./conditional
```
```
TILE = 16, real = double (8 bytes), bit_cast available: 1
debug: sum = 10.000000 over 4 values
average = 2.500000
calling average(nullptr, 0)...
debug: sum = 0.000000 over 0 values
still running: NDEBUG removed the assert
```

Invalid configurations are rejected at build time:

```bash
g++ -std=c++20 -DTILE=24 conditional.cpp      # not a power of two
```
```
conditional.cpp:12:2: error: #error "TILE must be a power of two"
```
```bash
g++ -std=c++20 -DTILE=64 conditional.cpp      # warning from the preprocessor, error from the compiler
```
```
conditional.cpp:15:2: warning: #warning "TILE > 32: a 2D block of TILE*TILE threads would exceed 1024 threads" [-Wcpp]
conditional.cpp:55:31: error: static assertion failed: a TILE x TILE block must fit in 1024 threads
```

Lessons from this program:

- **`assert(cond)`** (from `<cassert>`) aborts with the file, line, function and the failing expression. The `&& "message"` trick adds a readable message: a string literal is always true, so it doesn't change the result, but it appears in the output. Defining **`NDEBUG`** turns every `assert` into nothing. Release builds usually define it (CMake's Release configuration does), so **never put code with side effects inside `assert`**.
- **`#error` vs `static_assert`:** `#error` runs in the preprocessor and can only see macros. `static_assert` runs in the compiler and can check types and `constexpr` values (`sizeof(T) == 16`). Use `static_assert` whenever it can express the check.
- **`#if 0 ... #endif`** disables a block. The block isn't compiled, but it still has to consist of valid *preprocessing tokens*. An unmatched quote, or a stray character like `—` (an em dash), still gives an error. This file first had an em dash on that line, and it failed to compile.
- **`DBG(...)` expands to `((void)0)`** when debugging is off, not to nothing. That keeps `DBG("x");` a valid statement everywhere, even as the body of an `if`.
- **Feature-test macros** like `__cpp_lib_bit_cast` (from `<version>`) let code adapt to what the compiler and library support.

See every macro the compiler predefines (463 of them for g++ 13 on x86-64, more with `-march=native`):

```bash
g++ -dM -E -x c++ /dev/null | sort | less
g++ -dM -E -x c++ /dev/null | grep -E "__x86_64__ |__SIZEOF_POINTER__|__BYTE_ORDER__ "
```
```
#define __BYTE_ORDER__ __ORDER_LITTLE_ENDIAN__
#define __SIZEOF_POINTER__ 8
#define __x86_64__ 1
```

> 🎯 **CUDA alert:** `assert` works inside CUDA kernels too. A failing device assert prints the block and thread index and stops the kernel, and the next CUDA API call returns `cudaErrorAssert`. It is compiled out with `-DNDEBUG` exactly as on the host. Conditional compilation is also how libraries ship one source for many GPUs: `#if __CUDA_ARCH__ >= 800` selects Ampere-only instructions (section 9.12).

---

## 9.5 Function-Like Macros and Their Dangers

A macro can take parameters: `#define SQUARE(x) ((x) * (x))`. But it is still **text substitution**: the argument text is pasted in, unevaluated, wherever the parameter appears. That causes three classic bugs.

```cpp
// dangers.cpp — why function-like macros bite
#include <cstdio>

#define SQUARE_BAD(x)  x * x                 // no parentheses at all
#define SQUARE_HALF(x) (x * x)               // outer parentheses only
#define SQUARE(x)      ((x) * (x))           // fully parenthesized
#define DOUBLE_BAD(x)  (x) + (x)             // missing the outer pair
#define MAX(a, b)      ((a) > (b) ? (a) : (b))

constexpr int square(int x) { return x * x; }                 // the better tool
template <class T> constexpr T max_of(T a, T b) { return a > b ? a : b; }

int calls = 0;
int expensive() { ++calls; return 7; }

int main() {
    std::printf("SQUARE_BAD(1 + 2)  = %d   (expands to 1 + 2 * 1 + 2)\n", SQUARE_BAD(1 + 2));
    std::printf("SQUARE_HALF(1 + 2) = %d   (expands to (1 + 2 * 1 + 2))\n", SQUARE_HALF(1 + 2));
    std::printf("SQUARE(1 + 2)      = %d\n", SQUARE(1 + 2));
    std::printf("10 / SQUARE_BAD(5) = %d   (expands to 10 / 5 * 5)\n", 10 / SQUARE_BAD(5));
    std::printf("DOUBLE_BAD(3) * 10 = %d  (expands to (3) + (3) * 10)\n", DOUBLE_BAD(3) * 10);

    // Double evaluation: the argument is pasted in twice, so it RUNS twice
    int i = 5;
    int s = SQUARE(i++);          // ((i++) * (i++)): UB in C++ (unsequenced modifications)
    (void)s;
    std::printf("after SQUARE(i++): i = %d (incremented twice)\n", i);

    int m = MAX(expensive(), 3);
    std::printf("MAX(expensive(), 3) = %d, expensive() called %d times\n", m, calls);

    calls = 0;
    int f = max_of(expensive(), 3);
    std::printf("max_of(expensive(), 3) = %d, expensive() called %d time\n", f, calls);

    std::printf("square(1 + 2) = %d (functions evaluate the argument first)\n", square(1 + 2));
}
```

```bash
g++ -std=c++20 -Wall -Wextra -O0 dangers.cpp -o dangers && ./dangers
```

```
dangers.cpp:25:21: warning: operation on 'i' may be undefined [-Wsequence-point]
SQUARE_BAD(1 + 2)  = 5   (expands to 1 + 2 * 1 + 2)
SQUARE_HALF(1 + 2) = 5   (expands to (1 + 2 * 1 + 2))
SQUARE(1 + 2)      = 9
10 / SQUARE_BAD(5) = 10   (expands to 10 / 5 * 5)
DOUBLE_BAD(3) * 10 = 33  (expands to (3) + (3) * 10)
after SQUARE(i++): i = 7 (incremented twice)
MAX(expensive(), 3) = 7, expensive() called 2 times
max_of(expensive(), 3) = 7, expensive() called 1 time
square(1 + 2) = 9 (functions evaluate the argument first)
```

| Bug | Cause | Fix |
|---|---|---|
| Precedence inside: `SQUARE_BAD(1 + 2)` = 5 | Argument not parenthesized | Wrap **every parameter use** in parentheses: `(x)` |
| Precedence outside: `10 / SQUARE_BAD(5)` = 10, `DOUBLE_BAD(3) * 10` = 33 | Whole expansion not parenthesized | Wrap the **whole body** in parentheses |
| Double evaluation: `SQUARE(i++)`, `MAX(expensive(), 3)` | The argument text appears twice, so it runs twice | No macro fix exists. Don't pass side effects, or use a function |

Other problems that parentheses can't fix:

- **No type checking.** `SQUARE("hi")` produces a confusing error deep inside the expansion.
- **No scope.** A macro named `min` or `max` breaks every later use of `std::min`. Windows' `<windows.h>` famously did exactly that, which is why you see `#define NOMINMAX`.
- **Debuggers and error messages** show the expanded text, not your macro.

**Use `constexpr` functions or templates instead** (`square`, `max_of` above). They evaluate each argument once, are type-checked, respect scope, and inline just as well. Use function-like macros only when you need something a function can't do: capturing `__FILE__`/`__LINE__` at the call site, stringifying an expression (`#`), generating names (`##`), or conditionally removing code.

> 🎯 **CUDA alert:** Old CUDA samples are full of `#define MIN(a,b)` and `#define IMUL(a,b) __mul24(a,b)`. In modern CUDA, `__host__ __device__ constexpr` functions or the built-in `min()`/`max()` device functions do the same job safely. When you meet `MAX(atomicAdd(...), x)` in someone's code, remember double evaluation: the atomic would run twice.

---

## 9.6 Multi-Statement Macros: `do { ... } while (0)`

A macro that expands to several statements must behave like **one** statement, wherever it is used:

```cpp
// dowhile.cpp — multi-statement macros and the do { } while (0) idiom
#include <cstdio>

// Version 1: bare statements
#define SWAP_BARE(a, b) int t = a; a = b; b = t;

// Version 2: braces
#define SWAP_BRACES(a, b) { int t = (a); (a) = (b); (b) = t; }

// Version 3: do { } while (0) — behaves like ONE statement and needs a semicolon
#define SWAP(a, b) do { int t_ = (a); (a) = (b); (b) = t_; } while (0)

int main() {
    int x = 1, y = 2;

    // SWAP_BARE in an unbraced if: only the first statement is controlled by the if
    //   if (x > y) SWAP_BARE(x, y)  →  if (x > y) int t = x;  x = y;  y = t;
    // The if controls only `int t = x;`, so t is out of scope two statements later:
    //   error: 't' was not declared in this scope

    // SWAP_BRACES followed by ';' before an else:
    //   if (x < y) SWAP_BRACES(x, y); else ...
    //   → if (x < y) { ... } ; else ...    → error: 'else' without a previous 'if'

    if (x < y) SWAP(x, y);
    else       std::printf("never printed\n");
    std::printf("x=%d y=%d\n", x, y);

    for (int k = 0; k < 3; ++k) SWAP(x, y);      // works as a loop body too
    std::printf("x=%d y=%d after 3 more swaps\n", x, y);
}
```

```bash
g++ -std=c++20 -Wall -Wextra dowhile.cpp -o dowhile && ./dowhile
```
```
x=2 y=1
x=1 y=2 after 3 more swaps
```

Here's what goes wrong with the two simpler versions, compiled on their own:

```cpp
if (x < y) SWAP_BRACES(x, y);       // expands to: if (...) { ... } ; else ...
else x = 0;
```
```
error: 'else' without a previous 'if'
```
```cpp
if (x > y) SWAP_BARE(x, y)          // the if controls only `int t = x;`
return x;
```
```
error: 't' was not declared in this scope
```

`do { ... } while (0)`:

- Groups the statements into **one** statement, so an `if` without braces controls all of them.
- **Requires** the trailing semicolon, just like a function call, so `if (c) SWAP(a, b); else ...` parses correctly.
- Runs exactly once, and the compiler removes the loop entirely.
- Gives the macro's local variables their own scope. Name them with a suffix (`t_`, `err_`) so they can't collide with the caller's variables. `SWAP(t, x)` with an inner variable also named `t` would silently break.

**Every multi-statement macro you write should use this idiom.** `CUDA_CHECK` in 9.11 does.

---

## 9.7 Predefined Macros: Where Am I?

The compiler defines macros that describe the current position in the source and the build environment:

```cpp
// predefined.cpp — macros the compiler defines for you
#include <cstdio>
#include <source_location>   // C++20

template <class T>
void show_type(T) {
    std::printf("  __func__            = %s\n", __func__);
    std::printf("  __PRETTY_FUNCTION__ = %s\n", __PRETTY_FUNCTION__);   // GCC/Clang
}

void log_here(const char* msg,
              std::source_location loc = std::source_location::current()) {
    std::printf("[%s:%u %s] %s\n", loc.file_name(), loc.line(), loc.function_name(), msg);
}

int main() {
    std::printf("__FILE__     = %s\n", __FILE__);
    std::printf("__LINE__     = %d\n", __LINE__);
    std::printf("__func__     = %s\n", __func__);       // not a macro: a hidden local variable
    std::printf("__DATE__     = %s\n", __DATE__);
    std::printf("__TIME__     = %s\n", __TIME__);
    std::printf("__cplusplus  = %ldL\n", __cplusplus);
#if defined(__clang__)
    std::printf("compiler     = Clang %d.%d\n", __clang_major__, __clang_minor__);
#elif defined(__GNUC__)
    std::printf("compiler     = GCC %d.%d\n", __GNUC__, __GNUC_MINOR__);
#endif
#ifdef __OPTIMIZE__
    std::printf("optimized    = yes\n");
#else
    std::printf("optimized    = no\n");
#endif
    std::printf("__COUNTER__  = %d %d %d\n", __COUNTER__, __COUNTER__, __COUNTER__);

    std::printf("Inside a template:\n");
    show_type(3.14f);

    log_here("source_location: no macro needed");
}
```

```bash
g++ -std=c++20 -Wall -Wextra -O2 predefined.cpp -o predefined && ./predefined
```
```
__FILE__     = predefined.cpp
__LINE__     = 18
__func__     = main
__DATE__     = Dec  1 2026
__TIME__     = 07:14:12
__cplusplus  = 202002L
compiler     = GCC 13.3
optimized    = yes
__COUNTER__  = 0 1 2
Inside a template:
  __func__            = show_type
  __PRETTY_FUNCTION__ = void show_type(T) [with T = float]
[predefined.cpp:38 int main()] source_location: no macro needed
```

| Name | Value | Notes |
|---|---|---|
| `__FILE__` | Current file name, as passed to the compiler | Standard |
| `__LINE__` | Current line number | Standard. The heart of every error macro |
| `__func__` | Current function's name | Standard, but **not a macro**: an implicit `static const char[]` variable. `#ifdef __func__` is false |
| `__PRETTY_FUNCTION__` | Full signature including template arguments | GCC/Clang. MSVC: `__FUNCSIG__` |
| `__DATE__`, `__TIME__` | Build date and time | Make builds non-reproducible, so use sparingly |
| `__cplusplus` | `201703L` for C++17, `202002L` for C++20 | MSVC needs `/Zc:__cplusplus` to report it truthfully |
| `__GNUC__`, `__clang__`, `_MSC_VER` | Compiler identification | Clang also defines `__GNUC__`, so test `__clang__` first (as above) |
| `__OPTIMIZE__` | Defined when optimizing (`-O1` and up) | GCC/Clang |
| `__COUNTER__` | 0, 1, 2, ... on each use | Non-standard but widespread. Useful for unique names |

**`std::source_location` (C++20)** gives the same information *without* a macro. Used as a default argument, it captures the **caller's** location. That makes `log_here("...")` report the line where it was called. It's the modern alternative for logging functions, but you still need a macro when you also want the *text* of an expression (`#expr`, next section).

> 🎯 **CUDA alert:** `__FILE__`, `__LINE__` and `__func__` all work in device code, so a kernel can report its own location with `printf`. `__PRETTY_FUNCTION__` is especially handy in templated kernels, to print which instantiation (`[with T = float, int BLOCK = 256]`) is running.

---

## 9.8 Stringification `#`, Token Pasting `##` and X-Macros

Two operators only work inside macro definitions:

- **`#param`** turns the argument's *text* into a string literal.
- **`a ## b`** glues two tokens into one new token.

```cpp
// stringify.cpp — the # and ## operators, and X-macros
#include <cstdio>

// ── # turns a macro argument into a string literal ──────────────────
#define SHOW(expr) std::printf("%-22s = %d\n", #expr, (expr))

// ── Two levels are needed to stringify the VALUE of a macro ─────────
#define BLOCK_SIZE 256
#define STR(x)  #x            // stringifies the argument as written
#define XSTR(x) STR(x)        // expands the argument first, then stringifies

// ── ## pastes two tokens into one ───────────────────────────────────
#define DEFINE_ADD(T) T add_##T(T a, T b) { return a + b; }
DEFINE_ADD(int)               // → int add_int(int a, int b) { ... }
DEFINE_ADD(float)             // → float add_float(float a, float b) { ... }
DEFINE_ADD(double)

#define VAR(name, n) name##n
#define CONCAT(a, b)  a##b

// ── X-macros: write a list ONCE, expand it several different ways ───
#define ERROR_LIST(X)            \
    X(Success,          0)       \
    X(InvalidValue,     1)       \
    X(OutOfMemory,      2)       \
    X(LaunchFailure,    719)

enum Error {
#define AS_ENUM(name, code) name = code,
    ERROR_LIST(AS_ENUM)
#undef AS_ENUM
};

const char* error_name(Error e) {
    switch (e) {
#define AS_CASE(name, code) case name: return #name;
        ERROR_LIST(AS_CASE)
#undef AS_CASE
    }
    return "Unknown";
}

int main() {
    int threads = 128, blocks = 40;
    SHOW(threads * blocks);
    SHOW(BLOCK_SIZE / 32);

    std::printf("STR(BLOCK_SIZE)  = \"%s\"\n", STR(BLOCK_SIZE));
    std::printf("XSTR(BLOCK_SIZE) = \"%s\"\n", XSTR(BLOCK_SIZE));

    std::printf("add_int(2, 3) = %d, add_float = %.1f, add_double = %.2f\n",
                add_int(2, 3), add_float(1.5f, 2.0f), add_double(0.25, 0.5));

    int VAR(tile, 0) = 10, VAR(tile, 1) = 20;      // declares tile0 and tile1
    std::printf("tile0 + tile1 = %d\n", tile0 + tile1);
    std::printf("CONCAT(0x, ff) = %d\n", CONCAT(0x, ff));

    Error all[] = {Success, InvalidValue, OutOfMemory, LaunchFailure};
    for (Error e : all) std::printf("error %3d → %s\n", static_cast<int>(e), error_name(e));
}
```

```bash
g++ -std=c++20 -Wall -Wextra -O2 stringify.cpp -o stringify && ./stringify
```
```
threads * blocks       = 5120
BLOCK_SIZE / 32        = 8
STR(BLOCK_SIZE)  = "BLOCK_SIZE"
XSTR(BLOCK_SIZE) = "256"
add_int(2, 3) = 5, add_float = 3.5, add_double = 0.75
tile0 + tile1 = 30
CONCAT(0x, ff) = 255
error   0 → Success
error   1 → InvalidValue
error   2 → OutOfMemory
error 719 → LaunchFailure
```

Key points:

- **`SHOW(expr)`** prints both the expression's source text and its value. No function can do this, which is why the error macros in 9.11 are macros.
- **The two-level `XSTR` trick:** arguments of `#` and `##` are *not* macro-expanded first. `STR(BLOCK_SIZE)` gives `"BLOCK_SIZE"`. Passing through one extra macro forces expansion: `XSTR(BLOCK_SIZE)` → `STR(256)` → `"256"`. The same applies to `##`, which is why you'll see two-level `CONCAT` helpers in real code.
- **`##` generates names.** `DEFINE_ADD(int)` creates a function called `add_int`. Templates usually do this job better, but `##` is still used to generate C-compatible names and families of kernels.
- **X-macros** keep a list in exactly one place. `ERROR_LIST(X)` is expanded once to declare the `enum` and once to build the `switch` that converts codes to names. Adding an error means editing **one** line, and the enum and its names can never drift out of sync.

> 🎯 **CUDA alert:** CUDA's own `cudaGetErrorName` returns exactly what the X-macro generates here: the enum name as a string (`"cudaErrorMemoryAllocation"`). Kernel libraries often use `##` and X-macros to **instantiate a family of kernels**: one line per combination of data type and tile size, expanded into explicit template instantiations or a dispatch table that picks a kernel at runtime.

---

## 9.9 Variadic Macros

A macro can accept a variable number of arguments with `...`, available in the body as `__VA_ARGS__`:

```cpp
// variadic.cpp — macros with a variable number of arguments
#include <cstdio>

#ifndef LOG_LEVEL
#define LOG_LEVEL 2          // 0 = off, 1 = errors, 2 = info, 3 = debug
#endif

// __VA_ARGS__ is everything that matches the "..."
// __VA_OPT__(,) emits a comma only when there ARE extra arguments (C++20)
#define LOG_AT(level, tag, fmt, ...)                                              \
    do {                                                                          \
        if ((level) <= LOG_LEVEL)                                                 \
            std::fprintf(stderr, "[%s] %s:%d: " fmt "\n", tag, __FILE__, __LINE__ \
                         __VA_OPT__(,) __VA_ARGS__);                              \
    } while (0)

#define LOG_ERROR(fmt, ...) LOG_AT(1, "ERROR", fmt __VA_OPT__(,) __VA_ARGS__)
#define LOG_INFO(fmt, ...)  LOG_AT(2, "INFO ", fmt __VA_OPT__(,) __VA_ARGS__)
#define LOG_DEBUG(fmt, ...) LOG_AT(3, "DEBUG", fmt __VA_OPT__(,) __VA_ARGS__)

int main() {
    int n = 1 << 20, threads = 256;
    LOG_INFO("starting");                                    // no extra arguments
    LOG_INFO("n = %d, threads = %d, blocks = %d", n, threads, (n + threads - 1) / threads);
    LOG_DEBUG("only shown when LOG_LEVEL >= 3");
    LOG_ERROR("allocation of %zu bytes failed", size_t(n) * sizeof(float));
}
```

```bash
g++ -std=c++20 -Wall -Wextra -O2 variadic.cpp -o variadic && ./variadic
```
```
[INFO ] variadic.cpp:23: starting
[INFO ] variadic.cpp:24: n = 1048576, threads = 256, blocks = 4096
[ERROR] variadic.cpp:26: allocation of 4194304 bytes failed
```
```bash
g++ -std=c++20 -O2 -DLOG_LEVEL=3 variadic.cpp -o variadic && ./variadic
```
```
[INFO ] variadic.cpp:23: starting
[INFO ] variadic.cpp:24: n = 1048576, threads = 256, blocks = 4096
[DEBUG] variadic.cpp:25: only shown when LOG_LEVEL >= 3
[ERROR] variadic.cpp:26: allocation of 4194304 bytes failed
```

With `-DLOG_LEVEL=0` nothing is printed. Because `LOG_LEVEL` is a compile-time constant, the optimizer removes the disabled calls completely.

- **`__VA_OPT__(,)`** (C++20) emits its contents only if `__VA_ARGS__` is non-empty. Without it, `LOG_INFO("starting")` would expand to `fprintf(stderr, "...", tag, __FILE__, __LINE__, )`, which has a trailing comma and doesn't compile. Before C++20, GCC and Clang offered the extension `, ##__VA_ARGS__`, which deletes the comma. You'll see it in older code.
- **`"[%s] %s:%d: " fmt "\n"`**: adjacent string literals are concatenated by the compiler, so the user's format string is spliced into the macro's own. This only works if `fmt` is a string *literal*, which also lets `-Wformat` check the arguments.

> 🎯 **CUDA alert:** Device-side `printf` is available in kernels, and the same logging macros work there, with care. Output from thousands of threads is interleaved and buffered until the kernel finishes or the device synchronizes. Typical CUDA debug macros print only from one thread: `if (threadIdx.x == 0 && blockIdx.x == 0) printf(...)`.

---

## 9.10 Pragmas: Talking to the Compiler

`#pragma` passes implementation-specific instructions to the compiler. Unknown pragmas are ignored (with a warning under `-Wall`). We have already met `#pragma once` and `#pragma pack`. The most performance-relevant one controls **loop unrolling**:

```cpp
// unroll.cpp — loop-unrolling pragmas, and _Pragma inside a macro
// Inspect: g++ -std=c++20 -O2 -fno-tree-vectorize -S -masm=intel unroll.cpp -o unroll.s
#define STR_(x) #x
#define UNROLL(n) _Pragma(STR_(GCC unroll n))     // #pragma can't appear in a macro; _Pragma can

float dot_unroll4(const float* a, const float* b, int n) {
    float s = 0;
#pragma GCC unroll 4              // CUDA spelling: #pragma unroll 4   (Clang: #pragma unroll 4)
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

float dot_rolled(const float* a, const float* b, int n) {
    float s = 0;
#pragma GCC unroll 1              // 1 = do NOT unroll (CUDA: #pragma unroll 1)
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

float dot_macro(const float* a, const float* b, int n) {
    float s = 0;
    UNROLL(2)
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

#pragma message("compiling unroll.cpp: pragma messages appear in the build log")
```

```bash
g++ -std=c++20 -O2 -fno-tree-vectorize -S -masm=intel unroll.cpp -o unroll.s
```
```
unroll.cpp:27:80: note: '#pragma message: compiling unroll.cpp: pragma messages appear in the build log'
```

(`-fno-tree-vectorize` keeps the vectorizer out of the way, so we can see the unrolling alone.) Counting the multiply instructions in each function:

| Function | `mulss` count | What the compiler did |
|---|---|---|
| `dot_unroll4` | 7 | A main loop with **4** multiplies per iteration, plus 3 more to handle the leftover `n % 4` iterations before the loop |
| `dot_rolled` | 1 | A plain loop, one element per iteration |
| `dot_macro` (`UNROLL(2)`) | 3 | 2 in the main loop, 1 for the leftover |

The heart of the unroll-by-4 loop:

```asm
.L3:
    movss   xmm0, DWORD PTR [rcx+rax]       ; a[i]
    mulss   xmm0, DWORD PTR [rsi+rax]       ; * b[i]
    addss   xmm1, xmm0
    movss   xmm0, DWORD PTR 4[rcx+rax]      ; a[i+1]
    mulss   xmm0, DWORD PTR 4[rsi+rax]
    addss   xmm1, xmm0
    movss   xmm0, DWORD PTR 8[rcx+rax]      ; a[i+2]
    mulss   xmm0, DWORD PTR 8[rsi+rax]
    addss   xmm1, xmm0
    movss   xmm0, DWORD PTR 12[rcx+rax]     ; a[i+3]
    mulss   xmm0, DWORD PTR 12[rsi+rax]
    add     rax, 16                         ; i += 4: one counter update for 4 elements
    addss   xmm1, xmm0
    cmp     rdx, rax
    jne     .L3                             ; one branch for 4 elements
```

Unrolling trades code size for fewer loop-control instructions and more independent work the hardware can overlap.

**`_Pragma("...")`** is the operator form of `#pragma`. A `#pragma` line can't be produced by a macro, because `#` inside a macro body means stringification. `_Pragma` can, which is how `UNROLL(n)` works. The `STR_` helper builds the string `"GCC unroll 2"`.

Other pragmas you'll meet:

| Pragma | Purpose |
|---|---|
| `#pragma once` | Include guard |
| `#pragma pack(push, 1)` / `(pop)` | Struct packing (Chapter 8) |
| `#pragma GCC diagnostic push` / `ignored "-Wxyz"` / `pop` | Silence one warning in one region (e.g. third-party headers) |
| `#pragma message("...")` | Print a note during compilation |
| `#pragma omp parallel for` | OpenMP CPU parallelism (Chapter 23) |

> 🎯 **CUDA alert:** `#pragma unroll` is used heavily in CUDA kernels. `#pragma unroll` alone fully unrolls a loop whose trip count is a compile-time constant (common for loops over a tile, `for (int k = 0; k < TILE; ++k)`). `#pragma unroll 4` unrolls by 4, and `#pragma unroll 1` prevents unrolling. Full unrolling also lets the compiler keep small arrays in **registers** instead of slow local memory, because every index becomes a constant. That is one of the most important reasons to use it. In macros, write `_Pragma("unroll")`.

---

## 9.11 Building `CUDA_CHECK` ⭐

Nearly every CUDA runtime function returns a `cudaError_t`. Ignoring it is the most common source of "my kernel produced zeros and I don't know why". Every serious CUDA codebase wraps each call in a checking macro. We'll build one and test it against a tiny fake CUDA runtime, so it runs on any machine.

First, the fake runtime. It mimics the real API: real error names and numeric codes, a `cudaGetErrorString`, a pretend 512 MB device, and the "last error" mechanism used by kernel launches. Notice it uses an X-macro to define the enum, names and messages from one list:

```cpp
// fake_cuda.h — a tiny host-only imitation of the CUDA runtime's error API
// so we can build and test CUDA_CHECK without a GPU.
#pragma once
#include <cstdlib>
#include <cstring>
#include <cstddef>

#define FAKE_CUDA_ERRORS(X)                                              \
    X(cudaSuccess,                 0,   "no error")                      \
    X(cudaErrorInvalidValue,       1,   "invalid argument")              \
    X(cudaErrorMemoryAllocation,   2,   "out of memory")                 \
    X(cudaErrorInvalidConfiguration, 9, "invalid configuration argument") \
    X(cudaErrorLaunchFailure,      719, "unspecified launch failure")

enum cudaError_t {
#define X_ENUM(name, code, msg) name = code,
    FAKE_CUDA_ERRORS(X_ENUM)
#undef X_ENUM
};

inline const char* cudaGetErrorName(cudaError_t e) {
    switch (e) {
#define X_NAME(name, code, msg) case name: return #name;
        FAKE_CUDA_ERRORS(X_NAME)
#undef X_NAME
    }
    return "cudaErrorUnknown";
}

inline const char* cudaGetErrorString(cudaError_t e) {
    switch (e) {
#define X_STR(name, code, msg) case name: return msg;
        FAKE_CUDA_ERRORS(X_STR)
#undef X_STR
    }
    return "unknown error";
}

enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };

inline std::size_t g_device_capacity = std::size_t(512) << 20;   // pretend: 512 MB GPU
inline cudaError_t g_last_error = cudaSuccess;                   // set by "kernel launches"

inline cudaError_t cudaMalloc(void** p, std::size_t bytes) {
    if (p == nullptr) return cudaErrorInvalidValue;
    if (bytes > g_device_capacity) return cudaErrorMemoryAllocation;
    *p = std::malloc(bytes);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind) {
    if (!dst || !src) return cudaErrorInvalidValue;
    std::memcpy(dst, src, bytes);
    return cudaSuccess;
}

// A "kernel launch" returns nothing — errors are recorded and fetched later
inline void fake_launch(int blocks, int threads) {
    if (threads > 1024 || threads <= 0 || blocks <= 0) g_last_error = cudaErrorInvalidConfiguration;
}
inline cudaError_t cudaGetLastError() {          // returns AND clears the last error
    cudaError_t e = g_last_error;
    g_last_error = cudaSuccess;
    return e;
}
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
```

Now the checking macros:

```cpp
// check.cpp — the CUDA_CHECK macro, built and tested on the CPU
// Usage: ./check [ok | oom | badptr | launch | throw | file]
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include "fake_cuda.h"

// ── 1) The classic: print where and what, then exit ─────────────────
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                /* evaluate exactly once */ \
        if (err_ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s (%d): %s\n  at %s:%d\n  in %s\n", \
                         cudaGetErrorName(err_), static_cast<int>(err_),      \
                         cudaGetErrorString(err_), __FILE__, __LINE__, #call); \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

// ── 2) Kernel launches return nothing: check the sticky error afterwards
#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())

// ── 3) A throwing version, for code that can recover ────────────────
#define CUDA_TRY(call)                                                        \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess)                                              \
            throw std::runtime_error(std::string(cudaGetErrorName(err_)) +    \
                                     " at " __FILE__ ":" + std::to_string(__LINE__) + \
                                     " in " #call);                           \
    } while (0)

// ── 4) A general CHECK for any condition, e.g. C library calls ──────
#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "CHECK failed: %s\n  %s\n  at %s:%d\n",       \
                         #cond, msg, __FILE__, __LINE__);                     \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "ok";
    if (std::strcmp(mode, "file") == 0) {
        std::FILE* f = std::fopen("/no/such/file.txt", "r");
        CHECK(f != nullptr, std::strerror(errno));
    }

    std::size_t n = 1 << 20;
    if (std::strcmp(mode, "oom") == 0) n = std::size_t(1) << 30;   // 4 GB of floats
    std::size_t bytes = n * sizeof(float);

    float* h = static_cast<float*>(std::malloc(1 << 22));
    float* d = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d), bytes));

    float* src = std::strcmp(mode, "badptr") == 0 ? nullptr : h;
    CUDA_CHECK(cudaMemcpy(d, src, 1 << 22, cudaMemcpyHostToDevice));

    int threads = std::strcmp(mode, "launch") == 0 ? 2048 : 256;
    fake_launch((int)((n + threads - 1) / threads), threads);   // kernel<<<blocks, threads>>>
    CUDA_CHECK_LAST();                       // catches launch-configuration errors
    CUDA_CHECK(cudaDeviceSynchronize());     // catches errors while the kernel ran

    if (std::strcmp(mode, "throw") == 0) {
        try {
            CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&d), std::size_t(8) << 30));
        } catch (const std::exception& e) {
            std::printf("caught: %s\n  → falling back to a smaller batch\n", e.what());
        }
    }

    CUDA_CHECK(cudaFree(d));
    std::free(h);
    std::printf("all CUDA calls succeeded (mode=%s)\n", mode);
}
```

```bash
g++ -std=c++20 -Wall -Wextra -O2 check.cpp -o check
for m in ok oom badptr launch throw file; do echo "== $m"; ./check $m; done
```

```
== ok
all CUDA calls succeeded (mode=ok)
== oom
CUDA error cudaErrorMemoryAllocation (2): out of memory
  at check.cpp:59
  in cudaMalloc(reinterpret_cast<void**>(&d), bytes)
== badptr
CUDA error cudaErrorInvalidValue (1): invalid argument
  at check.cpp:62
  in cudaMemcpy(d, src, 1 << 22, cudaMemcpyHostToDevice)
== launch
CUDA error cudaErrorInvalidConfiguration (9): invalid configuration argument
  at check.cpp:66
  in cudaGetLastError()
== throw
caught: cudaErrorMemoryAllocation at check.cpp:71 in cudaMalloc(reinterpret_cast<void**>(&d), std::size_t(8) << 30)
  → falling back to a smaller batch
all CUDA calls succeeded (mode=throw)
== file
CHECK failed: f != nullptr
  No such file or directory
  at check.cpp:50
```

Every failure tells you **what** failed (error name, code and message), **where** (file and line), and **which call** (the stringified expression). Compare that with a silent wrong answer.

Here is how every chapter-9 technique shows up in `CUDA_CHECK`:

| Technique | In `CUDA_CHECK` |
|---|---|
| `do { } while (0)` (9.6) | Behaves as one statement and needs its `;` |
| Evaluate the argument once (9.5) | `cudaError_t err_ = (call);`. Using `(call)` twice would perform the allocation twice |
| Unlikely local name (9.6) | `err_` can't collide with a caller's `err` |
| `#call` (9.8) | Prints the failing expression's source text |
| `__FILE__`, `__LINE__` (9.7) | The location **of the call site**, because the macro expands there. A helper function would report its own line |
| String-literal concatenation (9.9) | `" at " __FILE__ ":"` in `CUDA_TRY` is joined into one literal at compile time |

**Why kernel launches need `CUDA_CHECK_LAST()`.** A launch, `kernel<<<blocks, threads>>>(...)`, is not a function call that returns an error code. The runtime records any launch error (a bad configuration like 2048 threads per block, too much shared memory requested) as the "last error". `cudaGetLastError()` returns it **and resets it**. (`cudaPeekAtLastError()` returns it without resetting.) Errors that happen **while the kernel runs**, such as an out-of-bounds access, are reported **asynchronously** by a later call, such as `cudaDeviceSynchronize()` or the next `cudaMemcpy`. So the standard pattern after a launch is:

```cpp
kernel<<<grid, block>>>(args);
CUDA_CHECK(cudaGetLastError());          // launch/configuration errors
CUDA_CHECK(cudaDeviceSynchronize());     // execution errors (debug builds; it costs a sync)
```

**Exit or throw?** `exit` suits tools and examples: fail loudly at the first error. A library or long-running service should throw, or return the error to the caller, so the program can recover, as the `throw` mode shows. Some projects also compile the checks out of release builds with an `#ifdef`. Keep at least the `cudaGetLastError` checks: they're cheap.

> 🎯 **CUDA alert:** This is the real thing. Rename `fake_cuda.h` to `<cuda_runtime.h>`, launch a real kernel instead of `fake_launch`, and `check.cpp` becomes a working CUDA program with the same macros. CUDA libraries have their own status types and need their own macros: `CUBLAS_CHECK` (`cublasStatus_t`, compare with `CUBLAS_STATUS_SUCCESS`), `CUFFT_CHECK`, `CUDNN_CHECK`, `NCCL_CHECK`. Lab 5 asks you to write a generic version.

---

## 9.12 One Header for `g++` and `nvcc`: `__CUDACC__` and `__CUDA_ARCH__`

`nvcc` splits a `.cu` file into host code (compiled by your host C++ compiler) and device code (compiled once per target GPU architecture). Two macros tell your code which pass it is in:

| Macro | Defined when | Typical use |
|---|---|---|
| `__CUDACC__` | `nvcc` is compiling the file (all passes) | Hide CUDA keywords (`__host__`, `__device__`, `<<<>>>`) from plain C++ compilers |
| `__CUDA_ARCH__` | Only during a **device** pass, with the architecture as its value: `750` for Turing, `800` for Ampere A100, `860` for RTX 30 series, `900` for Hopper | Choose device-only code, intrinsics or architecture-specific instructions |
| `__NVCC__` | Compiling with `nvcc` | Similar to `__CUDACC__` |

A header that works everywhere:

```cpp
// portable.h — one header that compiles with g++ AND nvcc
#pragma once

// nvcc defines __CUDACC__ while compiling a .cu file (both passes).
// A plain C++ compiler has never heard of __host__ / __device__, so define them away.
#if defined(__CUDACC__)
#define HD __host__ __device__
#define FORCE_INLINE __forceinline__
#else
#define HD
#define FORCE_INLINE inline __attribute__((always_inline))
#endif

// nvcc compiles a .cu file several times: once for the host and once per GPU
// architecture. __CUDA_ARCH__ is defined ONLY in the device passes,
// with a value like 800 for compute capability 8.0.
#if defined(__CUDA_ARCH__)
#define ON_DEVICE 1
#define ARCH __CUDA_ARCH__
#else
#define ON_DEVICE 0
#define ARCH 0
#endif

HD FORCE_INLINE float saxpy_op(float a, float x, float y) {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(a, x, y);       // device intrinsic: fused multiply-add
#else
    return a * x + y;                // host fallback
#endif
}

HD inline const char* where() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return "device, Ampere or newer";
#elif defined(__CUDA_ARCH__)
    return "device, older than Ampere";
#else
    return "host";
#endif
}
```

```cpp
// portable_test.cpp — compile the "CUDA" header with plain g++
#include <cstdio>
#include "portable.h"

int main() {
    float y = saxpy_op(2.0f, 3.0f, 1.0f);
    std::printf("saxpy_op(2, 3, 1) = %.1f, running on: %s (ON_DEVICE=%d, ARCH=%d)\n",
                y, where(), ON_DEVICE, ARCH);
}
```

Compiled with plain `g++`, the CUDA parts vanish:

```bash
g++ -std=c++20 -Wall -Wextra portable_test.cpp -o portable_test && ./portable_test
```
```
saxpy_op(2, 3, 1) = 7.0, running on: host (ON_DEVICE=0, ARCH=0)
```

We can **simulate** `nvcc`'s device pass by defining its macros by hand and looking at the preprocessor output (we can't compile it without `nvcc`, but `-E` shows what the device compiler would see):

```bash
g++ -std=c++20 -E -P -D__CUDACC__ -D__CUDA_ARCH__=800 portable.h
```
```cpp
__host__ __device__ __forceinline__ float saxpy_op(float a, float x, float y) {
    return __fmaf_rn(a, x, y);
}
__host__ __device__ inline const char* where() {
    return "device, Ampere or newer";
}
```
```bash
g++ -std=c++20 -E -P -D__CUDACC__ -D__CUDA_ARCH__=750 portable.h | grep -A2 "where()"
```
```cpp
__host__ __device__ inline const char* where() {
    return "device, older than Ampere";
}
```

(`g++` also warns `#pragma once in main file` because we preprocessed a header directly. That's harmless.)

**One important rule.** `__CUDA_ARCH__` may change what happens **inside** a function body. It must never change **declarations** that the host and device passes have to agree on: a struct's members, a kernel's signature, or which template instantiations exist. The host pass and device pass compile the same source separately. If they see different struct layouts, kernel arguments are passed in the wrong place, which causes bizarre, silent bugs. NVIDIA's documentation explicitly forbids it.

> 🎯 **CUDA alert:** Libraries like Eigen, Thrust, CUTLASS and PyTorch use exactly this pattern. Eigen's `EIGEN_DEVICE_FUNC`, CUTLASS's `CUTLASS_HOST_DEVICE` and PyTorch's `C10_HOST_DEVICE` are all `#define`d to `__host__ __device__` under `nvcc` and to nothing otherwise. That lets the same math headers be used from ordinary `.cpp` files and from kernels. Chapter 26 reads real code like this.

---

## 9.13 Macros: When to Use Them, and What to Use Instead

| You want… | Prefer | Macro only if… |
|---|---|---|
| A named constant | `constexpr` | It must be set with `-D` or tested by `#if` |
| A small inline computation | `constexpr` / `inline` function, template | — |
| Generic code over types | Templates (Chapter 16) | Generating C-compatible names with `##` |
| An error check that reports the call site and expression text | **A macro** (`__FILE__`, `__LINE__`, `#expr`) | — (`std::source_location` covers location but not expression text) |
| Several builds from one source | **`#if` / `#ifdef`** | — |
| Per-platform or per-architecture code | **`#if`** (`__CUDA_ARCH__`, `_WIN32`) or `if constexpr` (Chapter 17) | — |
| One list expanded several ways | **X-macros** | — |
| A compile-time check | `static_assert` | It depends only on macros (`#error`) |

Rules for the macros you do write:

1. `ALL_CAPS` names, with a project prefix in libraries (`MYLIB_CHECK`)
2. Parenthesize every parameter use and the whole body
3. `do { } while (0)` for statements
4. Evaluate each argument exactly once
5. Locals named with a suffix (`err_`)
6. `#undef` helper macros when you're done with them (as the X-macro helpers do)

---

## 9.14 CUDA Connection

| Chapter 9 concept | CUDA |
|---|---|
| `g++ -E` | `nvcc -E`, `nvcc --keep` to see each pass's preprocessed source |
| Include guards | Every header used from `.cu` and `.cpp` files. `#include <cuda_runtime.h>` |
| `-D` configuration | `nvcc -DBLOCK_SIZE=128 -DUSE_FP16` to build kernel variants |
| `#if` / `#error` | Reject unsupported configurations: `#if __CUDA_ARCH__ < 700` → `#error` |
| `assert` / `NDEBUG` | Device-side `assert` stops the kernel. Next API call returns `cudaErrorAssert` |
| Macro pitfalls | `MIN`/`MAX` macros in old samples. Double evaluation of `atomicAdd` |
| `do { } while (0)` | Every `CUDA_CHECK` implementation |
| `__FILE__`, `__LINE__` | Error-check macros. Device `printf` diagnostics |
| `#` stringification | Printing the failing CUDA call |
| X-macros | Error-code tables, dispatch tables for kernel variants |
| Variadic macros | Logging macros, launch wrappers |
| `#pragma GCC unroll` | `#pragma unroll`, `#pragma unroll N`, `#pragma unroll 1`. Keeps arrays in registers |
| `_Pragma` | `_Pragma("unroll")` inside macros |
| `CUDA_CHECK` | `CUDA_CHECK(cudaMalloc(...))`, plus `cudaGetLastError()` after launches and `cudaDeviceSynchronize()` for execution errors |
| `__CUDACC__` | Hide `__host__ __device__` from g++ (`CUTLASS_HOST_DEVICE`, `C10_HOST_DEVICE`) |
| `__CUDA_ARCH__` | Device-pass-only code, architecture-specific paths. Never change declarations with it |

---

## Hands-On Labs

```bash
mkdir -p ~/cpp-for-cuda/ch09 && cd ~/cpp-for-cuda/ch09
```

Unless noted, build with `g++ -std=c++20 -Wall -Wextra`.

### Lab 1 — Look Behind the Curtain

1. Run `g++ -E -P` on `macro_demo.cpp`, with and without `-DUSE_DOUBLE`.
2. Run `g++ -E` **without** `-P` and find the `# 1 "macro_demo.cpp"` line markers. What do the numbers mean? (They are how compiler errors report correct line numbers after preprocessing.)
3. Count the lines `g++ -E` produces for `<cstdio>`, `<vector>`, `<iostream>` and `<algorithm>`. Which is heaviest?
4. Use `g++ -dM -E -x c++ /dev/null` to answer: what are `__SIZEOF_LONG__`, `__FLT_EPSILON__` and `__CHAR_BIT__` on your machine? Compare `g++ -dM -E -x c++ /dev/null | wc -l` with and without `-march=native`.

### Lab 2 — Header Hygiene

1. Recreate the `guards/` example. Reproduce the redefinition error with the unguarded `vec.h`.
2. Fix it once with an include guard and once with `#pragma once`.
3. Create a second header that (wrongly) uses the same guard name `VEC_H`. Include both. What error do you get, and why is it confusing?
4. Run `g++ -H -fsyntax-only main.cpp` and draw the include tree.

### Lab 3 — Macro Bug Hunt

Predict each value, then check by printing and by running `g++ -E -P`:

```cpp
#define CUBE(x) x * x * x
#define HALF(x) x / 2
#define ABS(x)  ((x) < 0 ? -(x) : (x))
#define INC(x)  x + 1

int a = CUBE(1 + 1);          // ?
int b = 100 / HALF(10);       // ?
int i = -3;  int c = ABS(i++);  // c = ?, i = ?
int d = INC(5) * 2;           // ?
```

Then fix each macro, and rewrite each one as a `constexpr` function or template. Confirm with `-Wall` that the `i++` case triggers `-Wsequence-point`.

### Lab 4 — Multi-Build Program

1. Run `conditional.cpp` in the four configurations shown in 9.4.
2. Add a `-DPRECISION=1/2/3` option (half/float/double) that uses `#if PRECISION == ...` and fails with `#error` for any other value. "Half" may be `float` on the host, but print a warning.
3. Add a `TIMING` option: when defined, the program measures and prints how long `average` takes. When not defined, the timing code must not exist in the binary. Verify with `nm -C ./conditional | grep chrono`.
4. Show that `assert(x++ > 0)` behaves differently with and without `-DNDEBUG`.

### Lab 5 — The CHECK Macro Family ⭐

1. Build `check.cpp` and run all six modes.
2. Add a fake cuBLAS: `enum cublasStatus_t { CUBLAS_STATUS_SUCCESS = 0, CUBLAS_STATUS_NOT_INITIALIZED = 1, CUBLAS_STATUS_ALLOC_FAILED = 3, CUBLAS_STATUS_INVALID_VALUE = 7 };`, built with an X-macro so it has a name function. Write `CUBLAS_CHECK(call)`.
3. Refactor so both macros use **one** helper: `#define CHECK_STATUS(call, success, name_fn)`. Make sure each argument is evaluated once.
4. Add a `CUDA_CHECK_KERNEL()` macro that does both `cudaGetLastError()` and, only when `DEBUG_SYNC` is defined, `cudaDeviceSynchronize()`.
5. Write a version that calls a function `[[noreturn]] void cuda_fail(cudaError_t, const char* expr, const char* file, int line)` instead of putting the printing code in the macro. Why is this better for code size when there are hundreds of checks?
6. Try replacing the macro with a function that uses `std::source_location`. What information do you lose?

### Lab 6 — X-Macro Particle Fields

Use one X-macro list to define the particle fields from Chapter 8:

```cpp
#define PARTICLE_FIELDS(X) X(float, x) X(float, y) X(float, z) X(float, vx) X(float, vy) X(float, vz) X(float, mass)
```

Expand it to generate: (a) an AoS `struct Particle`; (b) an SoA `struct Particles` with one `std::vector` per field; (c) `aos_to_soa` and `soa_to_aos` conversion functions; (d) a `print_layout()` function that prints each field's name and `offsetof` in the AoS struct. Add a field to the list and confirm that everything updates.

### Lab 7 — Portable Host/Device Header

1. Run `portable_test.cpp`, and inspect the simulated device passes with `-E -P -D__CUDACC__ -D__CUDA_ARCH__=...`.
2. Add `HD` functions `clampf(x, lo, hi)` and `lerp(a, b, t)` to `portable.h`, and a `struct HD_Vec3` with `HD` member functions (`dot`, `length`).
3. Add an `#if __CUDA_ARCH__ >= 800` path in `where()` for Hopper (`>= 900`). Check the ordering of your `#if` branches with the simulated passes.
4. Write a deliberately *wrong* struct whose members differ under `#ifdef __CUDA_ARCH__`. Print `sizeof` in the simulated host and device passes (e.g. with a `static_assert` that fails in one of them). Explain why this would corrupt kernel arguments.

---

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| Header without a guard | `redefinition of 'struct ...'` | Include guard or `#pragma once` in every header |
| Same guard name in two headers | One header's contents silently vanish | Project-specific guard names, or `#pragma once` |
| Unparenthesized macro parameters or body | Wrong results from precedence | `((x) * (x))` |
| Side effects in macro arguments | Double increment, double call | Use functions. Never pass `i++` or calls to macros |
| Multi-statement macro without `do/while(0)` | `else` without `if`, or only the first statement is conditional | `do { ... } while (0)` |
| Side effects inside `assert` | Behavior changes in release builds | Keep `assert` expressions pure |
| `#define min(a,b)` / `max` | Breaks `std::min` / `std::max` | Don't define them. `NOMINMAX` on Windows |
| Stringifying a macro's value with one level | `"BLOCK_SIZE"` instead of `"256"` | Two-level `XSTR` |
| Missing `__VA_OPT__` | Trailing-comma compile error with zero extra arguments | `__VA_OPT__(,)` or `, ##__VA_ARGS__` |
| Ignoring CUDA return codes | Silent zeros, mysterious later failures | `CUDA_CHECK` every call. `cudaGetLastError` after launches |
| `__CUDA_ARCH__` changing declarations | Corrupted kernel arguments | Use it only inside function bodies |
| Testing `__GNUC__` before `__clang__` | Clang detected as GCC | Test `__clang__` first |

---

## Exercises

**Easy**
1. What does `#define AREA(w, h) w * h` give for `AREA(2 + 1, 4)`? Fix it.
2. Write a macro `ARRAY_SIZE(a)` that returns the number of elements of a C array. Why doesn't it work on a pointer, and what C++17 function replaces it? (`std::size`.)
3. Write a header `config.h` that defines `BLOCK_SIZE` as 256 unless it's already defined, and stops the build with `#error` if it isn't a multiple of 32.
4. Print `__cplusplus` when compiling with `-std=c++17` and with `-std=c++20`.

**Medium**
5. Write `TIME_IT(stmt)` that runs a statement, then prints its source text and how long it took in milliseconds, e.g. `TIME_IT(std::sort(v.begin(), v.end()));`.
6. Write `REQUIRE(cond, fmt, ...)` that, on failure, prints the condition text, the location and a formatted message, then exits. It must work with zero or more format arguments.
7. Use an X-macro to define an `enum class Op { Add, Sub, Mul, Div }` together with a `to_string(Op)` function and an `apply(Op, float, float)` function, all from one list.
8. Write `UNROLL_FOR(i, N)` using `_Pragma("GCC unroll N")` that unrolls a `for` loop. Verify in the assembly that `UNROLL_FOR(i, 4)` really unrolls by 4.

**Challenging**
9. Write a `DEFER(stmt)` macro that runs `stmt` when the current scope exits (use a lambda stored in a small RAII object, and `__COUNTER__` to make a unique variable name). Use it to rewrite Chapter 7's `pipeline.cpp` cleanup without `goto`. This is a preview of RAII in Chapter 12.
10. Build a small "kernel registry": an X-macro list of `(name, element type, block size)` entries that expands into (a) one function per entry (generated with `##`), (b) a table of `{name, function pointer}`, and (c) a `run_by_name(const char*)` dispatcher. This is how many GPU libraries instantiate and select kernels.

---

## Quiz

1. What does the preprocessor do, and how do you see its output?
2. What is the difference between `#include "x.h"` and `#include <x.h>`?
3. How does an include guard work? What does `#pragma once` do differently?
4. Give two reasons to prefer `constexpr` over `#define` for constants, and one thing only a macro can do.
5. What does `SQUARE_BAD(1 + 2)` evaluate to with `#define SQUARE_BAD(x) x * x`, and why?
6. Why can no amount of parentheses make `SQUARE(i++)` correct?
7. What problem does `do { ... } while (0)` solve? Why not just braces?
8. Why is `CUDA_CHECK` a macro rather than a function?
9. How do you stringify the *value* of a macro like `BLOCK_SIZE`?
10. What is an X-macro, and what problem does it solve?
11. Why do kernel launches need a separate `cudaGetLastError()` check, and what does `cudaDeviceSynchronize()` add?
12. What is the difference between `__CUDACC__` and `__CUDA_ARCH__`?
13. What does `#pragma unroll` do in a CUDA kernel, and why can it reduce local-memory use?

<details>
<summary><b>Answers</b></summary>

1. It's a text processor that runs before compilation: it handles `#` directives (includes, macros, conditionals), substitutes macros, and strips comments. `g++ -E` (add `-P` to hide line markers) shows its output.
2. `"x.h"` searches the current file's directory first, then the `-I` and system directories. `<x.h>` searches only the `-I` and system directories. Use quotes for your own headers and angle brackets for system and library headers.
3. `#ifndef NAME / #define NAME ... #endif`: the first inclusion defines `NAME`, so later inclusions skip the contents. `#pragma once` asks the compiler to include the file only once based on the file's identity, with no macro name needed. It's non-standard but universally supported.
4. `constexpr` has a type, obeys scopes and namespaces, and is visible in the debugger. Only macros can be set with `-D` and tested with `#if` (or capture `__FILE__`/`__LINE__` and stringify expressions).
5. It evaluates to 5: it expands to `1 + 2 * 1 + 2`, and multiplication binds tighter than addition.
6. The macro pastes the argument text twice, so `i++` executes twice (and unsequenced modifications are undefined behavior). Only a function, which evaluates its argument once, fixes that.
7. It makes a multi-statement macro behave like a single statement that requires a trailing semicolon. With bare braces, `if (c) M(x); else ...` expands to `{ ... } ; else`, and the `;` ends the `if`, giving "else without a previous if".
8. It needs the call site's `__FILE__` and `__LINE__` and the source text of the failing call (`#call`). A function would report its own location and couldn't see the expression text.
9. Use two levels: `#define STR(x) #x` and `#define XSTR(x) STR(x)`. `XSTR(BLOCK_SIZE)` expands the argument before stringifying it, giving `"256"`.
10. A list macro taking another macro as a parameter, `#define LIST(X) X(a) X(b) ...`, expanded several times with different definitions of `X` (to make an enum, a name table, a switch...). The list is maintained in one place, so the generated pieces can't get out of sync.
11. A launch doesn't return an error code. Configuration errors are recorded as the "last error", which `cudaGetLastError()` returns and clears. Errors during kernel execution are reported asynchronously, and `cudaDeviceSynchronize()` waits for the kernel and returns them.
12. `__CUDACC__` is defined whenever `nvcc` compiles the file (host and device passes), so it's used to hide CUDA keywords from other compilers. `__CUDA_ARCH__` is defined only in device passes, with the target architecture as its value (e.g. 800), and selects device-only or architecture-specific code.
13. It unrolls the loop: completely when the trip count is a compile-time constant (`#pragma unroll`), by a factor (`#pragma unroll N`), or not at all (`#pragma unroll 1`). After full unrolling, array indices become constants, so small arrays can live in registers instead of local memory.

</details>

---

## Cheat Sheet

```cpp
// ── Inspect ─────────────────────────────────────────────────────
// g++ -E -P file.cpp          preprocessed output
// g++ -dM -E -x c++ /dev/null predefined macros
// g++ -H -fsyntax-only f.cpp  include tree
// g++ -DNAME=val -UNAME       define / undefine from the command line

// ── Headers ─────────────────────────────────────────────────────
#pragma once                       // or: #ifndef PROJ_X_H / #define PROJ_X_H / ... / #endif

// ── Conditional compilation ─────────────────────────────────────
#ifndef TILE
#define TILE 16
#endif
#if defined(DEBUG) && TILE > 32
#error "message"
#elif defined(__clang__)           // test __clang__ before __GNUC__
#endif
assert(cond && "msg");             // removed by -DNDEBUG; no side effects inside!
static_assert(sizeof(T) == 16, "msg");

// ── Safe function-like macros ───────────────────────────────────
#define SQUARE(x) ((x) * (x))      // parenthesize params and body; beware double evaluation
#define STMT(a) do { /* ... */ } while (0)

// ── Operators ───────────────────────────────────────────────────
#define STR(x)  #x                 // "x" as written
#define XSTR(x) STR(x)             // value of a macro, as a string
#define CAT(a, b) a##b             // paste tokens
#define LOG(fmt, ...) printf(fmt "\n" __VA_OPT__(,) __VA_ARGS__)
#define LIST(X) X(A, 1) X(B, 2)    // X-macro: expand LIST with different X's
#define UNROLL(n) _Pragma(STR(GCC unroll n))

// ── The error-check macro ───────────────────────────────────────
#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err_ = (call);                                         \
        if (err_ != cudaSuccess) {                                         \
            fprintf(stderr, "%s at %s:%d: %s\n", cudaGetErrorString(err_), \
                    __FILE__, __LINE__, #call);                            \
            exit(EXIT_FAILURE);                                            \
        }                                                                  \
    } while (0)
kernel<<<g, b>>>(args);
CUDA_CHECK(cudaGetLastError());        // launch errors
CUDA_CHECK(cudaDeviceSynchronize());   // execution errors

// ── Host/device portability ─────────────────────────────────────
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
#ifdef __CUDA_ARCH__               // device pass only; value e.g. 800
#endif
```

| Host (this chapter) | CUDA |
|---|---|
| `g++ -E` | `nvcc -E`, `nvcc --keep` |
| `assert` / `NDEBUG` | Device `assert`, `cudaErrorAssert` |
| `#pragma GCC unroll N` | `#pragma unroll N` |
| `CHECK(cond, msg)` | `CUDA_CHECK`, `CUBLAS_CHECK`, `CUDNN_CHECK` |
| Error-name X-macro | `cudaGetErrorName`, `cudaGetErrorString` |
| `HD` macro | `CUTLASS_HOST_DEVICE`, `C10_HOST_DEVICE`, `EIGEN_DEVICE_FUNC` |
| `-D__CUDA_ARCH__=800` (simulated) | Real device pass: `nvcc -arch=sm_80` |

---

**Next:** Chapter 10 — Multi-File Programs, Linkage and Build Systems
