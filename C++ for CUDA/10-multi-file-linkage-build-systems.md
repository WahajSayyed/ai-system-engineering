# Chapter 10: Multi-File Programs, Linkage and Build Systems

> **Part 1 — Foundations** · Prerequisites: Chapters 1–9 · Estimated time: 5–7 hours
> Every CUDA project is a multi-file project: `.cu` files compiled by `nvcc`, `.cpp` files compiled by the host compiler, headers shared between them, libraries like cuBLAS linked in at the end. This chapter turns the compilation model from Chapter 1 into everyday practice: how to split code across files, what the linker really does with your symbols, how to build libraries, and how to automate it all with Make and CMake.

---

## Learning Objectives

By the end of this chapter you will be able to:

1. Organize a project into headers, sources, an application and tests
2. Explain the difference between a declaration and a definition, and decide what belongs in a header
3. State the One Definition Rule, fix its linker errors, and recognize the violations that *don't* produce errors
4. Control linkage with `extern`, `static`, anonymous namespaces and `inline`, and read the result with `nm`
5. Explain name mangling, and use `extern "C"` to call C code and to export a C API (callable from Python)
6. Build and use static (`.a`) and shared (`.so`) libraries, and fix "undefined reference" and "cannot open shared object file" errors
7. Write a real Makefile with pattern rules, automatic header dependencies and debug/release builds
8. Write a target-based `CMakeLists.txt` with `PUBLIC`/`PRIVATE` usage requirements and tests
9. Structure a project that mixes `.cu` and `.cpp` files, and explain `-rdc=true` and CMake's CUDA support

This chapter builds directly on Chapter 1 (sections 1.5–1.6 and Lab 7). Reread them if "translation unit" or "undefined reference" feel unfamiliar.

---

## 10.1 Why Split a Program?

A single `main.cpp` works for a lab exercise. Real projects split code across many files because:

- **Build speed:** each `.cpp` is compiled separately (a *translation unit*). Change one file and only that file is recompiled, then everything is relinked. In a large CUDA project, where `nvcc` can spend minutes on one heavily templated `.cu` file, this is essential.
- **Clear interfaces:** a header says *what* a module offers. The source file hides *how*.
- **Reuse:** a module compiled into a library can be linked into many programs: the app, the tests, the benchmarks, a Python extension.
- **Different compilers:** `.cu` files must go through `nvcc`, while the rest of the program may be ordinary C++. They meet at the linker.

Throughout this chapter we use one project: a small matrix library, `matlib`, laid out the conventional way:

```
matlib/
├── include/mat/matrix.h      public header: what users may call
├── src/
│   ├── matrix.cpp            create / destroy / fill
│   ├── ops.cpp               multiply / add / compare
│   └── io.cpp                print
├── app/main.cpp              a program that uses the library
├── tests/test_matrix.cpp     a test program
├── Makefile                  build with make          (10.8)
└── CMakeLists.txt            build with CMake         (10.9)
```

Putting the public header under `include/mat/` (not just `include/`) means users write `#include "mat/matrix.h"`. The `mat/` prefix prevents clashes with any other library's `matrix.h`.

---

## 10.2 Headers and Sources: Declarations vs Definitions

A **declaration** tells the compiler a name exists and what its type is. A **definition** creates the thing: it provides the function body or allocates the variable's storage.

| | Declaration | Definition |
|---|---|---|
| Function | `Matrix create(int rows, int cols);` | `Matrix create(int rows, int cols) { ... }` |
| Variable | `extern long g_multiply_calls;` | `long g_multiply_calls = 0;` |
| Type | `struct Matrix;` (forward declaration) | `struct Matrix { int rows, cols; float* data; };` |

You can declare something as many times as you like. As section 10.3 explains, most things may be **defined only once** in the whole program. That gives the basic split: **declarations go in headers, definitions go in source files.**

Here is the library's public header:

```cpp
// include/mat/matrix.h — the public interface of the matrix library
#pragma once
#include <cstddef>

namespace mat {

// A row-major matrix that owns its buffer (Chapter 6 layout, Chapter 7 ownership)
struct Matrix {
    int    rows = 0;
    int    cols = 0;
    float* data = nullptr;
};

// ── Declarations: defined in src/*.cpp ──────────────────────────────
Matrix create(int rows, int cols);                 // zero-filled; caller must destroy()
void   destroy(Matrix& m);
void   fill_sequence(Matrix& m, float start, float step);
void   fill_identity(Matrix& m);

bool   multiply(const Matrix& a, const Matrix& b, Matrix& c);   // c = a * b
bool   add(const Matrix& a, const Matrix& b, Matrix& c);        // c = a + b
float  max_abs_diff(const Matrix& a, const Matrix& b);

void   print(const Matrix& m, const char* name);

// A counter shared by all files: how many multiply() calls so far.
// "extern" makes this a DECLARATION; the one definition is in src/ops.cpp.
extern long g_multiply_calls;

// ── Definitions allowed in a header: inline functions ──────────────
inline float& at(Matrix& m, int r, int c)             { return m.data[r * m.cols + c]; }
inline float  at(const Matrix& m, int r, int c)       { return m.data[r * m.cols + c]; }
inline std::size_t bytes(const Matrix& m)             { return std::size_t(m.rows) * m.cols * sizeof(float); }

// constexpr variables have internal linkage: each file gets its own copy, no conflict
constexpr int kVersionMajor = 1;
constexpr int kVersionMinor = 2;

}  // namespace mat
```

The three source files each include the header and define their part. Note the two ways of hiding a helper from other files, which section 10.4 explains:

```cpp
// src/matrix.cpp — creation and initialization
#include "mat/matrix.h"
#include <cstdlib>

namespace mat {

Matrix create(int rows, int cols) {
    Matrix m;
    m.rows = rows;
    m.cols = cols;
    m.data = static_cast<float*>(std::calloc(std::size_t(rows) * cols, sizeof(float)));
    return m;
}

void destroy(Matrix& m) {
    std::free(m.data);
    m = Matrix{};             // rows = cols = 0, data = nullptr
}

void fill_sequence(Matrix& m, float start, float step) {
    for (int i = 0; i < m.rows * m.cols; ++i) m.data[i] = start + step * i;
}

void fill_identity(Matrix& m) {
    for (int r = 0; r < m.rows; ++r)
        for (int c = 0; c < m.cols; ++c) at(m, r, c) = (r == c) ? 1.0f : 0.0f;
}

}  // namespace mat
```

```cpp
// src/ops.cpp — arithmetic
#include "mat/matrix.h"
#include <cmath>

namespace mat {

long g_multiply_calls = 0;          // THE definition of the extern variable

namespace {                          // anonymous namespace: internal linkage
bool same_shape(const Matrix& a, const Matrix& b) {
    return a.rows == b.rows && a.cols == b.cols;
}
}  // namespace

bool multiply(const Matrix& a, const Matrix& b, Matrix& c) {
    if (a.cols != b.rows || c.rows != a.rows || c.cols != b.cols) return false;
    ++g_multiply_calls;
    for (int i = 0; i < a.rows; ++i)
        for (int j = 0; j < b.cols; ++j) {
            float s = 0;
            for (int k = 0; k < a.cols; ++k) s += at(a, i, k) * at(b, k, j);
            at(c, i, j) = s;
        }
    return true;
}

bool add(const Matrix& a, const Matrix& b, Matrix& c) {
    if (!same_shape(a, b) || !same_shape(a, c)) return false;
    for (int i = 0; i < a.rows * a.cols; ++i) c.data[i] = a.data[i] + b.data[i];
    return true;
}

float max_abs_diff(const Matrix& a, const Matrix& b) {
    if (!same_shape(a, b)) return INFINITY;
    float d = 0;
    for (int i = 0; i < a.rows * a.cols; ++i) d = std::fmax(d, std::fabs(a.data[i] - b.data[i]));
    return d;
}

}  // namespace mat
```

```cpp
// src/io.cpp — printing
#include "mat/matrix.h"
#include <cstdio>

namespace mat {

static int max_print = 6;            // "static" at file scope: internal linkage (C style)

void print(const Matrix& m, const char* name) {
    std::printf("%s (%dx%d):\n", name, m.rows, m.cols);
    for (int r = 0; r < m.rows && r < max_print; ++r) {
        std::printf("  ");
        for (int c = 0; c < m.cols && c < max_print; ++c) std::printf("%7.1f", at(m, r, c));
        std::printf(m.cols > max_print ? "  ...\n" : "\n");
    }
}

}  // namespace mat
```

And the application, which sees only the header:

```cpp
// app/main.cpp — uses the library through its header only
#include <cstdio>
#include "mat/matrix.h"

int main() {
    std::printf("matlib %d.%d\n", mat::kVersionMajor, mat::kVersionMinor);

    mat::Matrix a = mat::create(3, 4);
    mat::Matrix b = mat::create(4, 2);
    mat::Matrix c = mat::create(3, 2);
    mat::fill_sequence(a, 1, 1);
    mat::fill_sequence(b, 0.5f, 0.5f);

    if (!mat::multiply(a, b, c)) { std::printf("shape mismatch\n"); return 1; }
    mat::print(a, "A");
    mat::print(b, "B");
    mat::print(c, "C = A * B");

    mat::Matrix i4 = mat::create(4, 4), check = mat::create(3, 4);
    mat::fill_identity(i4);
    mat::multiply(a, i4, check);
    std::printf("max |A*I - A| = %g, multiply() called %ld times, C uses %zu bytes\n",
                mat::max_abs_diff(check, a), mat::g_multiply_calls, mat::bytes(c));

    mat::destroy(a); mat::destroy(b); mat::destroy(c);
    mat::destroy(i4); mat::destroy(check);
}
```

Compile each translation unit separately, then link them:

```bash
mkdir -p build
g++ -std=c++17 -Wall -Wextra -O0 -Iinclude -c src/matrix.cpp -o build/matrix.o
g++ -std=c++17 -Wall -Wextra -O0 -Iinclude -c src/ops.cpp    -o build/ops.o
g++ -std=c++17 -Wall -Wextra -O0 -Iinclude -c src/io.cpp     -o build/io.o
g++ -std=c++17 -Wall -Wextra -O0 -Iinclude -c app/main.cpp   -o build/main.o
g++ build/*.o -o build/app && ./build/app
```

```
matlib 1.2
A (3x4):
      1.0    2.0    3.0    4.0
      5.0    6.0    7.0    8.0
      9.0   10.0   11.0   12.0
B (4x2):
      0.5    1.0
      1.5    2.0
      2.5    3.0
      3.5    4.0
C = A * B (3x2):
     25.0   30.0
     57.0   70.0
     89.0  110.0
max |A*I - A| = 0, multiply() called 2 times, C uses 24 bytes
```

### What the linker sees: `nm`

Each object file carries a **symbol table**: the names it defines and the names it needs. `nm -C` (demangled) shows it. Here is `ops.o` (with standard library entries removed):

```bash
nm -C build/ops.o
```
```
0000000000000000 t mat::(anonymous namespace)::same_shape(mat::Matrix const&, mat::Matrix const&)
0000000000000251 T mat::max_abs_diff(mat::Matrix const&, mat::Matrix const&)
0000000000000000 B mat::g_multiply_calls
0000000000000000 W mat::at(mat::Matrix const&, int, int)
0000000000000000 W mat::at(mat::Matrix&, int, int)
0000000000000176 T mat::add(mat::Matrix const&, mat::Matrix const&, mat::Matrix&)
0000000000000040 T mat::multiply(mat::Matrix const&, mat::Matrix const&, mat::Matrix&)
0000000000000000 r mat::kVersionMajor
0000000000000004 r mat::kVersionMinor
                 U fmaxf
```

And `main.o`, which mostly *needs* things:

```bash
nm -C build/main.o | grep mat::
```
```
                 U mat::max_abs_diff(mat::Matrix const&, mat::Matrix const&)
                 U mat::fill_identity(mat::Matrix&)
                 U mat::fill_sequence(mat::Matrix&, float, float)
                 U mat::g_multiply_calls
0000000000000000 W mat::bytes(mat::Matrix const&)
                 U mat::print(mat::Matrix const&, char const*)
                 U mat::create(int, int)
                 U mat::destroy(mat::Matrix&)
                 U mat::multiply(mat::Matrix const&, mat::Matrix const&, mat::Matrix&)
0000000000000000 r mat::kVersionMajor
0000000000000004 r mat::kVersionMinor
```

| Letter | Meaning |
|---|---|
| `T` / `t` | Function defined here (**T** = external linkage, visible to other files; **t** = internal, this file only) |
| `D` / `d` | Initialized variable defined here (`d`: `static int max_print = 6` in `io.o`) |
| `B` / `b` | Zero-initialized variable (`g_multiply_calls`) |
| `R` / `r` | Read-only data (`constexpr` constants) |
| `W` | **Weak**: an `inline` function. Many files may contain it, and the linker keeps one copy |
| `U` | **Undefined**: used here, must be defined in some other object file or library |

Linking is matching: every `U` in one file must meet exactly one `T`/`D`/`B` somewhere else. If none is found, you get **undefined reference**. If two are found, you get **multiple definition**. (`W` symbols are allowed to repeat.)

(These listings come from an `-O0` build. With `-O2`, small inline functions like `at` are inlined and vanish from the symbol table, and so does `max_print`, which is never modified.)

> 🎯 **CUDA alert:** `nvcc` produces ordinary host object files, and `nm` works on them. A `.cu` file's object contains the host-side **launch stub** for each kernel, plus an embedded **fat binary** holding the GPU code. `cuobjdump -symbols kernels.o` lists the device-side symbols, the GPU's equivalent of `nm`.

---

## 10.3 The One Definition Rule (ODR)

The ODR has three parts that matter in practice:

1. **Within one translation unit**, everything may be defined at most once. (Include guards enforce this for headers, Chapter 9.)
2. **Across the whole program**, a non-inline function or variable with external linkage must be defined **exactly once**.
3. Things that *may* appear in several translation units (types, `inline` functions, `inline` variables, templates, `constexpr` functions) must have **identical definitions** everywhere.

### Breaking rule 2: a function body in a header

Suppose `util.h` contains a full function definition:

```cpp
// util.h (first version) — a function DEFINED (not just declared) in a header
#pragma once
int clamp_index(int i, int n) { return i < 0 ? 0 : (i >= n ? n - 1 : i); }
```

and two source files include it:

```cpp
// a.cpp
#include "util.h"
int use_a(int i) { return clamp_index(i, 10); }
```

```cpp
// b.cpp
#include "util.h"
#include <cstdio>
int use_a(int i);
int main() { std::printf("%d %d\n", use_a(42), clamp_index(-5, 10)); }
```

Each file compiles fine on its own, but each object file now contains its own `T clamp_index`. The linker refuses:

```bash
g++ -std=c++17 -c a.cpp && g++ -std=c++17 -c b.cpp && g++ a.o b.o -o t
```
```
b.cpp:(.text+0x0): multiple definition of `clamp_index(int, int)'; a.o:a.cpp:(.text+0x0): first defined here
collect2: error: ld returned 1 exit status
```

`#pragma once` doesn't help. It prevents double inclusion *within one* translation unit, and here each translation unit includes the header once.

The fix is to mark it `inline`:

```cpp
// util.h (fixed) — the same function marked inline: one definition allowed per file
#pragma once
inline int clamp_index(int i, int n) { return i < 0 ? 0 : (i >= n ? n - 1 : i); }
```

```
9 0
```

`inline` doesn't mainly mean "inline this call" any more (the optimizer decides that). It means **"this definition may appear in several translation units; they're all the same; keep one"**. The symbol becomes weak (`W`). Your other options are to move the body into a `.cpp` and leave only the declaration in the header, or to make it `static`/anonymous-namespace so each file gets a private copy.

**What may go in a header:**

| ✅ Safe in headers | ❌ Not in headers (define in a `.cpp`) |
|---|---|
| Declarations, `extern` variable declarations | Non-inline function bodies |
| Type definitions (`struct`, `class`, `enum`) | Non-inline, non-const global variables (`int g = 0;`) |
| `inline` functions and `inline` variables (C++17) | `using namespace std;` (a style problem: it leaks into every includer) |
| `constexpr` functions and variables | |
| Templates (Chapter 16), with their bodies | |

### Breaking rule 3: the silent violations

The linker can only catch *duplicate* definitions. If two files contain *different* definitions of the same inline function or type, the rule is broken, the program is **undefined behavior**, and usually **nothing warns you**.

Two files with an inline function of the same name and different bodies:

```cpp
// first.cpp — thinks the tile size is 16
#include <cstdio>
inline int tile_size() { return 16; }
void report_first() { std::printf("first.cpp  sees tile_size() = %d\n", tile_size()); }
```

```cpp
// second.cpp — a different inline function with the SAME name: an ODR violation
#include <cstdio>
inline int tile_size() { return 32; }
void report_second() { std::printf("second.cpp sees tile_size() = %d\n", tile_size()); }
```

```cpp
// odr_main.cpp
void report_first();
void report_second();
int main() { report_first(); report_second(); }
```

```bash
g++ -std=c++17 -O0 first.cpp second.cpp odr_main.cpp -o odr && ./odr
```
```
first.cpp  sees tile_size() = 16
second.cpp sees tile_size() = 16
```
```bash
g++ -std=c++17 -O0 second.cpp first.cpp odr_main.cpp -o odr && ./odr     # swapped order
```
```
first.cpp  sees tile_size() = 32
second.cpp sees tile_size() = 32
```
```bash
g++ -std=c++17 -O2 first.cpp second.cpp odr_main.cpp -o odr && ./odr
```
```
first.cpp  sees tile_size() = 16
second.cpp sees tile_size() = 32
```

No errors and no warnings, and three different behaviors depending on the **link order** and the **optimization level**. At `-O0` the linker keeps whichever weak copy it sees first. At `-O2` each file inlined its own version before the linker ever got involved.

The struct version is worse, because it corrupts data:

```cpp
// s1.cpp — the library's idea of Params
struct Params { int n; float scale; };
float total(const Params& p) { return p.n * p.scale; }
```

```cpp
// s2.cpp — someone reordered the fields in their copy of the struct
#include <cstdio>
struct Params { float scale; int n; };
float total(const Params& p);
int main() {
    Params p{2.0f, 3};                           // scale = 2, n = 3: expect 6
    std::printf("total = %g (expected 6)\n", total(p));
}
```

```bash
g++ -std=c++17 -O2 s1.cpp s2.cpp -o s && ./s
```
```
total = 4.5139e-36 (expected 6)
```

`main` stored `2.0f` in the first 4 bytes and `3` in the next 4. `total()` read the first 4 bytes as an `int` and the next 4 as a `float`, and multiplied garbage. **Link-time optimization** (`-flto`) sees all translation units at once and can catch type mismatches like this one:

```bash
g++ -std=c++17 -O2 -flto s1.cpp s2.cpp -o s
```
```
s1.cpp:2:8: warning: type 'struct Params' violates the C++ One Definition Rule [-Wodr]
s1.cpp:2:21: note: the first difference of corresponding definitions is field 'n'
```

(It didn't flag the `tile_size` case. LTO's ODR check is about types.)

**How to stay safe:** define every shared type and inline function in **one header**, and include that header everywhere instead of copying definitions. Put file-private helpers in an anonymous namespace (10.4), so they can never collide with another file's helper.

> 🎯 **CUDA alert:** These silent ODR bugs are a classic in mixed CUDA projects. A struct defined twice, once in a `.cu` file and once in a `.cpp` file, or one header compiled with different `-D` flags by `nvcc` and `g++`, or (as Chapter 9 warned) a struct whose members change under `#ifdef __CUDA_ARCH__`. All produce exactly the "garbage numbers, no error" behavior shown above, but in kernel arguments. One header, shared by both compilers, with the same flags, is the rule.

---

## 10.4 Linkage: Who Can See a Name?

**Linkage** decides whether a name in one translation unit refers to the same entity as the same name in another.

| Linkage | Visible from | How you get it |
|---|---|---|
| **External** | All translation units | Functions and non-const globals by default; `extern` |
| **Internal** | This translation unit only | `static` at namespace scope; anonymous `namespace { }`; namespace-scope `const`/`constexpr` variables (by default) |
| **None** | This scope only | Local variables |

```cpp
// counter.cpp
int g_launches = 0;                        // external linkage: visible to other files
static int s_secret = 42;                  // internal linkage: this file only
const int kMaxThreads = 1024;              // namespace-scope const: internal by default
namespace { int helper() { return 7; } }   // anonymous namespace: internal linkage
static int scale(int x) { return x * 2; }  // internal: another file may reuse the name

void record_launch() { ++g_launches; }
int  secret_value()  { return scale(s_secret) + helper(); }   // external: uses the internals
```

```cpp
// main.cpp
#include <cstdio>
extern int g_launches;              // declaration only: "defined somewhere else"
void record_launch();               // functions are extern by default
int  secret_value();
const int kMaxThreads = 512;        // fine: a different, internal variable
static int scale(int x) { return x * 10; }  // fine: a different internal function

#ifdef TRY_SECRET
extern int s_secret;                // tries to reach counter.cpp's static
#endif

int main() {
    record_launch(); record_launch(); record_launch();
    std::printf("g_launches = %d, kMaxThreads here = %d, scale(3) here = %d, secret_value() = %d\n",
                g_launches, kMaxThreads, scale(3), secret_value());
#ifdef TRY_SECRET
    std::printf("%d\n", s_secret);
#endif
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O0 counter.cpp main.cpp -o app && ./app
```
```
g_launches = 3, kMaxThreads here = 512, scale(3) here = 30, secret_value() = 91
```

- `g_launches` is **one** variable shared by both files. `counter.cpp` defines it. `main.cpp` declares it with `extern` and uses the same storage.
- `kMaxThreads` and `scale` exist **twice**, as unrelated internal entities with the same names, and that's fine.
- `secret_value()` is external, so other files can call it, but it uses internal helpers that other files can't touch.

Trying to reach the `static` variable from outside fails at link time, because it isn't exported:

```bash
g++ -std=c++17 -DTRY_SECRET counter.cpp main.cpp -o app2
```
```
main.cpp:(.text+0x70): undefined reference to `s_secret'
collect2: error: ld returned 1 exit status
```

`nm` shows the difference as upper- versus lower-case letters:

```bash
g++ -std=c++17 -O0 -c counter.cpp && nm -C counter.o
```
```
000000000000003b T secret_value()
0000000000000021 T record_launch()
0000000000000000 r kMaxThreads
000000000000000f t scale(int)
0000000000000000 d s_secret
0000000000000000 t (anonymous namespace)::helper()
0000000000000000 B g_launches
```

Guidelines:

1. **Make everything internal that doesn't need to be external.** Prefer the anonymous namespace in C++, since it also works for types. Internal symbols can't collide with other files, and the optimizer can inline or delete them freely.
2. **Avoid mutable globals.** When you truly need one, *define* it in exactly one `.cpp` and *declare* it `extern` in a header (`g_multiply_calls` in `matlib`).
3. **Header-only global (C++17):** `inline int g_counter = 0;` in a header gives one shared variable without needing a `.cpp`.
4. **`static` means different things in different places.** At namespace scope it means internal linkage. Inside a function it means "lives for the whole program" (Chapter 4). Inside a class it means "shared by all objects" (Chapter 11).

> 🎯 **CUDA alert:** The same rules apply to device code. A `__device__` global (`__device__ int d_counter;`) or a `__device__` function defined in one `.cu` file and used from another `.cu` file needs **external linkage across device code**, and that requires **separate compilation** (`-rdc=true`, section 10.10). By default each `.cu` file's device code is self-contained, so cross-file device references fail with an "undefined reference" from `nvlink` or `ptxas`. `static __device__` functions and anonymous namespaces work as you'd expect.

---

## 10.5 Name Mangling and `extern "C"`

C++ allows overloading (Chapter 4) and namespaces, so the plain name `scale` isn't enough to identify a function. The compiler **mangles** each name, encoding the namespace and parameter types into the symbol:

```cpp
// mangling.cpp — C++ encodes parameter types into symbol names
void scale(float* data, int n, float s) {}
void scale(double* data, int n, double s) {}       // overload: needs a different symbol
namespace mat { void scale(float* data, int n, float s) {} }
extern "C" void scale_c(float* data, int n, float s) {}   // C linkage: plain name, no overloads
```

```bash
g++ -c mangling.cpp && nm mangling.o && nm -C mangling.o
```
```
0000000000000017 T _Z5scalePdid
0000000000000000 T _Z5scalePfif
000000000000002e T _ZN3mat5scaleEPfif
0000000000000045 T scale_c
```
```
0000000000000017 T scale(double*, int, double)
0000000000000000 T scale(float*, int, float)
000000000000002e T mat::scale(float*, int, float)
0000000000000045 T scale_c
```

Read `_Z5scalePfif` as: `_Z` (mangled), `5scale` (a 5-character name), `Pf` (pointer to float), `i` (int), `f` (float). `c++filt` decodes any mangled name:

```bash
echo _ZN3mat5scaleEPfif | c++filt
```
```
mat::scale(float*, int, float)
```

`extern "C"` turns mangling off: the symbol is plain `scale_c`, exactly as a C compiler would name it. The price is that `extern "C"` functions can't be overloaded.

### Calling C from C++

C compilers never mangle names. A C++ file that calls a C function must therefore be told to look for the plain name. The standard pattern is a header that works for both languages:

```cpp
/* vecmath.h — a C library header that is safe to include from C and C++ */
#ifndef VECMATH_H
#define VECMATH_H

#ifdef __cplusplus          /* defined only by C++ compilers */
extern "C" {
#endif

float dot(const float* a, const float* b, int n);
void  axpy(float a, const float* x, float* y, int n);

#ifdef __cplusplus
}
#endif

#endif /* VECMATH_H */
```

```c
/* vecmath.c — plain C, compiled with gcc */
#include "vecmath.h"

float dot(const float* a, const float* b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

void axpy(float a, const float* x, float* y, int n) {
    for (int i = 0; i < n; ++i) y[i] = a * x[i] + y[i];
}
```

```cpp
// use_c.cpp — C++ calling the C library
#include <cstdio>
#include "vecmath.h"

int main() {
    float x[4] = {1, 2, 3, 4}, y[4] = {10, 20, 30, 40};
    axpy(2.0f, x, y, 4);
    std::printf("y = %g %g %g %g, dot(x, y) = %g\n", y[0], y[1], y[2], y[3], dot(x, y, 4));
}
```

```bash
gcc -std=c11 -Wall -c vecmath.c -o vecmath.o      # C compiler
g++ -std=c++17 -Wall -c use_c.cpp -o use_c.o      # C++ compiler
g++ use_c.o vecmath.o -o use_c && ./use_c
```
```
y = 12 24 36 48, dot(x, y) = 360
```

Delete the `#ifdef __cplusplus` / `extern "C"` lines from the header and the link fails, even though the functions are right there:

```
use_c_bad.cpp:(.text+0xa1): undefined reference to `axpy(float, float const*, float*, int)'
/usr/bin/ld: use_c_bad.cpp:(.text+0xb9): undefined reference to `dot(float const*, float const*, int)'
```

`nm` explains why. The C object defines plain names, but the C++ object asks for mangled ones:

```
vecmath.o:      T axpy                    T dot
use_c_bad.o:    U _Z4axpyfPKfPfi          U _Z3dotPKfS0_i
```

### Exporting a C API, and calling it from Python

The reverse direction is just as important. Implement in C++ (templates, the STL, anything), but **export** a small `extern "C"` interface. That interface is stable and can be called from C, from other compilers, and from languages like Python:

```cpp
// gpulib.cpp — a C++ implementation behind a C interface (the shape of a CUDA library)
#include <vector>
#include <numeric>

namespace {                                   // C++ internals: templates, std::vector, ...
template <class T>
void saxpy_impl(T a, const T* x, T* y, int n) {
    for (int i = 0; i < n; ++i) y[i] = a * x[i] + y[i];
}
}  // namespace

extern "C" {                                  // the exported, unmangled API

int gpulib_version() { return 10201; }

// Returns 0 on success, a non-zero error code otherwise (C APIs can't throw)
int gpulib_saxpy(float a, const float* x, float* y, int n) {
    if (!x || !y || n < 0) return 1;
    saxpy_impl(a, x, y, n);
    return 0;
}

double gpulib_sum(const double* v, int n) {
    std::vector<double> copy(v, v + n);
    return std::accumulate(copy.begin(), copy.end(), 0.0);
}

}  // extern "C"
```

```python
# call_from_python.py — load the shared library with ctypes, as Python bindings do
import ctypes

lib = ctypes.CDLL("./libgpulib.so")
lib.gpulib_saxpy.argtypes = [ctypes.c_float, ctypes.POINTER(ctypes.c_float),
                             ctypes.POINTER(ctypes.c_float), ctypes.c_int]
lib.gpulib_saxpy.restype = ctypes.c_int
lib.gpulib_sum.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int]
lib.gpulib_sum.restype = ctypes.c_double

print("version", lib.gpulib_version())
n = 5
x = (ctypes.c_float * n)(*range(n))           # [0, 1, 2, 3, 4]
y = (ctypes.c_float * n)(*([1.0] * n))
err = lib.gpulib_saxpy(3.0, x, y, n)
print("saxpy error code", err, "-> y =", list(y))
print("null pointer error code", lib.gpulib_saxpy(3.0, None, y, n))
v = (ctypes.c_double * 4)(0.5, 1.5, 2.5, 3.5)
print("sum", lib.gpulib_sum(v, 4))
```

```bash
g++ -std=c++17 -O2 -Wall -fPIC -shared gpulib.cpp -o libgpulib.so
nm -D --defined-only libgpulib.so | grep gpulib     # the exported, unmangled names
python3 call_from_python.py
```
```
0000000000001190 T gpulib_saxpy
00000000000011f0 T gpulib_sum
0000000000001180 T gpulib_version
version 10201
saxpy error code 0 -> y = [1.0, 4.0, 7.0, 10.0, 13.0]
null pointer error code 1
sum 8.0
```

Rules for a C API: plain types only (pointers, integers, floats, C structs), **no exceptions crossing the boundary** (return error codes), and a prefix on every name (`gpulib_`), since C has no namespaces.

> 🎯 **CUDA alert:** This is exactly how the CUDA ecosystem is built. The CUDA runtime, cuBLAS, cuDNN and NCCL all expose C APIs (`cudaMalloc`, `cublasSgemm`, `ncclAllReduce`) with prefixed names and error-code returns, implemented in C++ and CUDA behind the interface. Python GPU libraries load such shared libraries, either through `ctypes` as above or through binding generators like pybind11 (used by PyTorch C++/CUDA extensions). You also need `extern "C"` on a **kernel** when you look it up by name at runtime: `extern "C" __global__ void saxpy(...)` keeps the name `saxpy` for `cuModuleGetFunction` (driver API) or NVRTC runtime compilation, instead of `_Z5saxpyfPKfPfi`.

---

## 10.6 Static Libraries

A **static library** (`libNAME.a` on Linux, `NAME.lib` on Windows) is an archive of object files. At link time, the linker copies the members it needs into the executable.

```bash
g++ -std=c++17 -Wall -Wextra -O2 -Iinclude -c src/matrix.cpp -o build/obj/matrix.o   # ...and ops, io
ar rcs build/lib/libmat.a build/obj/matrix.o build/obj/ops.o build/obj/io.o
ar t build/lib/libmat.a                     # list the members
```
```
matrix.o
ops.o
io.o
```

(`ar` options: `r` insert or replace members, `c` create the archive, `s` write a symbol index.)

Link against it with `-L` (where to look) and `-l` (which library: `-lmat` means `libmat.a` or `libmat.so`):

```bash
g++ -std=c++17 -O2 -Iinclude app/main.cpp -Lbuild/lib -lmat -o build/app_static
./build/app_static | tail -1
```
```
max |A*I - A| = 0, multiply() called 2 times, C uses 24 bytes
```

**Order matters.** The GNU linker processes its inputs left to right. When it reaches a library, it pulls in only the members that resolve symbols that are *already* undefined. Put the library first and nothing is undefined yet, so nothing gets pulled in:

```bash
g++ -Lbuild/lib -lmat app/main.cpp -Iinclude -o build/bad      # library BEFORE the user
```
```
main.cpp:(.text+0x47): undefined reference to `mat::create(int, int)'
/usr/bin/ld: main.cpp:(.text+0x5e): undefined reference to `mat::create(int, int)'
...
```

**Rule: objects first, then libraries, with each library before the libraries it depends on** (e.g. `main.o -lmat -lblas -lm`).

> 🎯 **CUDA alert:** By default `nvcc` links the CUDA runtime **statically** (`--cudart static`, giving `libcudart_static.a`), which is why simple CUDA programs run without `libcudart.so` installed. When you link a CUDA program with `g++` yourself, the order rule applies: `g++ main.o kernels.o -L/usr/local/cuda/lib64 -lcublas -lcudart -o app`.

---

## 10.7 Shared Libraries

A **shared library** (`libNAME.so` on Linux, `.dll` on Windows, `.dylib` on macOS) is linked **at load time**. The executable records that it needs the library, and the dynamic loader (`ld.so`) finds and maps it into memory when the program starts.

```bash
# Code in a shared library must be position-independent: -fPIC
g++ -std=c++17 -O2 -Iinclude -fPIC -c src/matrix.cpp -o build/obj/matrix.pic.o    # ...and ops, io
g++ -shared build/obj/*.pic.o -o build/lib/libmat.so
g++ -std=c++17 -O2 -Iinclude app/main.cpp -Lbuild/lib -lmat -o build/app_shared
./build/app_shared
```
```
./build/app_shared: error while loading shared libraries: libmat.so: cannot open shared object file: No such file or directory
```

The link succeeded, because `-L` told the **linker** where the library was. But the **loader**, at runtime, doesn't know about `-L`. It searches the system directories (`/usr/lib`, ...), `LD_LIBRARY_PATH`, and any **rpath** embedded in the executable:

```bash
LD_LIBRARY_PATH=build/lib ./build/app_shared | tail -1                 # option 1: environment
g++ -std=c++17 -O2 -Iinclude app/main.cpp -Lbuild/lib -lmat \
    -Wl,-rpath,'$ORIGIN/lib' -o build/app_rpath                           # option 2: rpath
./build/app_rpath | tail -1
ldd build/app_rpath                                                       # which .so files, from where?
```
```
max |A*I - A| = 0, multiply() called 2 times, C uses 24 bytes
max |A*I - A| = 0, multiply() called 2 times, C uses 24 bytes
	libmat.so => /home/claude/ch10/matlib/build/lib/libmat.so (0x00007f0c8c89a000)
	libc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f0c8c600000)
```

`$ORIGIN` means "the directory containing the executable", so the program finds `lib/libmat.so` next to itself wherever the whole folder is moved. `-Wl,` passes the option through to the linker.

| | Static (`.a`) | Shared (`.so`) |
|---|---|---|
| Linked | At build time, copied into the executable | At load time, by the dynamic loader |
| Executable size | Larger | Smaller |
| Deployment | One self-contained file | The `.so` must be found at runtime |
| Updating the library | Relink every program | Replace the `.so` (if the interface is unchanged) |
| Memory | Each process has its own copy | One copy shared by all processes |
| Needs `-fPIC` | No | Yes |
| Typical use | Your own project's internal libraries | System libraries, plugins, Python extensions, vendor SDKs |

> 🎯 **CUDA alert:** The most common CUDA runtime error on a fresh machine is exactly this loader error: `libcublas.so.12: cannot open shared object file`. The usual fixes: install the toolkit libraries, add `/usr/local/cuda/lib64` to `LD_LIBRARY_PATH` or `/etc/ld.so.conf.d/`, or use pip-installed CUDA wheels that set rpaths for you. `ldd ./app | grep -i cu` immediately shows which CUDA libraries a program needs and where they're being found. The GPU **driver** library `libcuda.so` comes with the driver, not the toolkit, and is always loaded dynamically.

---

## 10.8 Make: Building Only What Changed

Typing compile commands doesn't scale. **Make** reads a `Makefile` of rules:

```make
target: prerequisites
	recipe            # must start with a TAB character, not spaces
```

Make rebuilds a target when it doesn't exist or when any prerequisite is **newer** (by file timestamp). It works backwards from the target you ask for, so only out-of-date files are rebuilt. Chapter 1's Lab 7 wrote a minimal Makefile. Here is a production-shaped one for `matlib`:

```make
# Makefile — builds libmat.a, the demo app and the tests
#   make              release build (default)
#   make BUILD=debug  debug build with sanitizers, in its own directory
#   make test         build and run the tests
#   make clean

# ── Configuration ──────────────────────────────────────────────────
CXX      ?= g++
BUILD    ?= release
CXXFLAGS := -std=c++17 -Wall -Wextra -Iinclude
# -MMD -MP: write a .d file listing each object's header dependencies
DEPFLAGS := -MMD -MP

ifeq ($(BUILD),debug)
  CXXFLAGS += -O0 -g -fsanitize=address,undefined
  LDFLAGS  += -fsanitize=address,undefined
else
  CXXFLAGS += -O2 -DNDEBUG
endif

OUT     := build/$(BUILD)
# src/io.cpp src/matrix.cpp src/ops.cpp  →  build/release/obj/io.o ...
LIB_SRC := $(wildcard src/*.cpp)
LIB_OBJ := $(LIB_SRC:src/%.cpp=$(OUT)/obj/%.o)
LIB     := $(OUT)/libmat.a
APP     := $(OUT)/app
TEST    := $(OUT)/test_matrix

# ── Targets ────────────────────────────────────────────────────────
.PHONY: all test clean
all: $(APP) $(TEST)

$(LIB): $(LIB_OBJ)
	ar rcs $@ $^

$(APP): $(OUT)/obj/main.o $(LIB)
	$(CXX) $(LDFLAGS) $< -L$(OUT) -lmat -o $@

$(TEST): $(OUT)/obj/test_matrix.o $(LIB)
	$(CXX) $(LDFLAGS) $< -L$(OUT) -lmat -o $@

test: $(TEST)
	./$(TEST)

clean:
	rm -rf build

# ── Pattern rules: how to turn any .cpp into a .o ──────────────────
$(OUT)/obj/%.o: src/%.cpp | $(OUT)/obj
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@

$(OUT)/obj/%.o: app/%.cpp | $(OUT)/obj
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@

$(OUT)/obj/%.o: tests/%.cpp | $(OUT)/obj
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@

# Listed after a | above: an order-only prerequisite (must exist, timestamp ignored)
$(OUT)/obj:
	mkdir -p $@

# Pull in the generated header dependencies (silently ignore missing ones on the first build)
-include $(LIB_OBJ:.o=.d) $(OUT)/obj/main.d $(OUT)/obj/test_matrix.d
```

Key pieces:

| Piece | Meaning |
|---|---|
| `CXX ?= g++` | Set only if not already set: `make CXX=clang++` overrides it |
| `:=` vs `=` | `:=` evaluates once, immediately. `=` re-evaluates on every use. Prefer `:=` |
| `$(wildcard src/*.cpp)` | Every source file in `src/` |
| `$(LIB_SRC:src/%.cpp=$(OUT)/obj/%.o)` | Substitution: turn each source path into its object path |
| `$@`, `$<`, `$^` | **Automatic variables**: the target, the first prerequisite, all prerequisites |
| `%.o: %.cpp` | **Pattern rule**: how to build *any* `.o` from the matching `.cpp` |
| `\| $(OUT)/obj` | **Order-only** prerequisite: the directory must exist, but its timestamp doesn't trigger rebuilds |
| `.PHONY: all test clean` | These targets aren't files, so always run them |
| `-MMD -MP` + `-include *.d` | Automatic header dependencies (explained below) |

Full build, in parallel with `-j2`:

```bash
make -j2
```
```
mkdir -p build/release/obj
g++ -std=c++17 -Wall -Wextra -Iinclude -O2 -DNDEBUG -MMD -MP -c app/main.cpp -o build/release/obj/main.o
g++ -std=c++17 -Wall -Wextra -Iinclude -O2 -DNDEBUG -MMD -MP -c src/io.cpp -o build/release/obj/io.o
g++ -std=c++17 -Wall -Wextra -Iinclude -O2 -DNDEBUG -MMD -MP -c src/matrix.cpp -o build/release/obj/matrix.o
g++ -std=c++17 -Wall -Wextra -Iinclude -O2 -DNDEBUG -MMD -MP -c src/ops.cpp -o build/release/obj/ops.o
g++ -std=c++17 -Wall -Wextra -Iinclude -O2 -DNDEBUG -MMD -MP -c tests/test_matrix.cpp -o build/release/obj/test_matrix.o
ar rcs build/release/libmat.a build/release/obj/io.o build/release/obj/matrix.o build/release/obj/ops.o
g++  build/release/obj/main.o -Lbuild/release -lmat -o build/release/app
g++  build/release/obj/test_matrix.o -Lbuild/release -lmat -o build/release/test_matrix
```

Nothing changed, so nothing is rebuilt:

```bash
make
```
```
make: Nothing to be done for 'all'.
```

Change one source file. Only that file is recompiled, then the library is re-archived and the programs relinked:

```bash
touch src/io.cpp && make
```
```
g++ -std=c++17 -Wall -Wextra -Iinclude -O2 -DNDEBUG -MMD -MP -c src/io.cpp -o build/release/obj/io.o
ar rcs build/release/libmat.a build/release/obj/io.o build/release/obj/matrix.o build/release/obj/ops.o
g++  build/release/obj/main.o -Lbuild/release -lmat -o build/release/app
g++  build/release/obj/test_matrix.o -Lbuild/release -lmat -o build/release/test_matrix
```

Change the **header**, and everything that includes it is recompiled:

```bash
touch include/mat/matrix.h && make
```
```
g++ ... -c app/main.cpp -o build/release/obj/main.o
g++ ... -c src/io.cpp -o build/release/obj/io.o
g++ ... -c src/matrix.cpp -o build/release/obj/matrix.o
g++ ... -c src/ops.cpp -o build/release/obj/ops.o
ar rcs build/release/libmat.a ...
g++  build/release/obj/main.o -Lbuild/release -lmat -o build/release/app
g++ ... -c tests/test_matrix.cpp -o build/release/obj/test_matrix.o
g++  build/release/obj/test_matrix.o -Lbuild/release -lmat -o build/release/test_matrix
```

How does Make know that `ops.o` depends on `matrix.h`? The Makefile never says so. **`-MMD` makes the compiler write it down** while compiling, in a `.d` file:

```bash
cat build/release/obj/ops.d
```
```
build/release/obj/ops.o: src/ops.cpp include/mat/matrix.h
include/mat/matrix.h:
```

`-include` reads these files into the Makefile. `-MP` adds the empty `include/mat/matrix.h:` rule, so that deleting a header doesn't break the build. **Without automatic dependencies, changing a header silently leaves stale objects**: a classic source of baffling bugs, including the ODR mismatches from 10.3.

Debug and release builds live side by side:

```bash
make test                  # release
make BUILD=debug test      # -O0 -g with sanitizers, in build/debug/
```
```
./build/release/test_matrix
all tests passed (0 failures)
...
./build/debug/test_matrix
all tests passed (0 failures)
```

The test program used here is a minimal self-checking executable (a real project would use a framework such as GoogleTest or Catch2):

```cpp
// tests/test_matrix.cpp — a tiny self-checking test program
#include <cstdio>
#include "mat/matrix.h"

static int failures = 0;
#define EXPECT(cond)                                                              \
    do {                                                                          \
        if (!(cond)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } \
    } while (0)

int main() {
    mat::Matrix a = mat::create(2, 3), b = mat::create(3, 2), c = mat::create(2, 2);
    mat::fill_sequence(a, 1, 1);          // 1 2 3 / 4 5 6
    mat::fill_sequence(b, 1, 1);          // 1 2 / 3 4 / 5 6
    EXPECT(mat::multiply(a, b, c));
    EXPECT(mat::at(c, 0, 0) == 22 && mat::at(c, 0, 1) == 28);
    EXPECT(mat::at(c, 1, 0) == 49 && mat::at(c, 1, 1) == 64);
    EXPECT(!mat::multiply(a, a, c));      // 2x3 * 2x3: shape mismatch must be rejected
    EXPECT(mat::bytes(a) == 6 * sizeof(float));

    mat::Matrix s = mat::create(2, 3);
    EXPECT(mat::add(a, a, s) && mat::at(s, 1, 2) == 12);

    mat::destroy(a); mat::destroy(b); mat::destroy(c); mat::destroy(s);
    EXPECT(a.data == nullptr && a.rows == 0);

    std::printf("%s (%d failure%s)\n", failures ? "TESTS FAILED" : "all tests passed",
                failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
```

---

## 10.9 CMake: Describing the Project Instead of the Commands

A Makefile spells out commands for one compiler on one platform. **CMake** is a *build-system generator*: you describe **targets** (libraries and executables) and their requirements, and CMake generates Makefiles, Ninja files or Visual Studio projects. It's the de facto standard for C++ and CUDA projects. CMake has native CUDA support, PyTorch, CUTLASS and most NVIDIA samples use it, and IDEs understand it.

```cmake
# CMakeLists.txt — the same project, described once, built anywhere
cmake_minimum_required(VERSION 3.18)
project(matlib VERSION 1.2 LANGUAGES CXX)

# Default to a Release build when the user didn't pick one
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ── The library ────────────────────────────────────────────────────
add_library(mat STATIC
  src/matrix.cpp
  src/ops.cpp
  src/io.cpp
)
target_include_directories(mat PUBLIC include)        # users of mat get -Iinclude too
target_compile_features(mat PUBLIC cxx_std_17)        # and at least C++17
target_compile_options(mat PRIVATE -Wall -Wextra)     # warnings only for our own sources

# ── The demo application ───────────────────────────────────────────
add_executable(app app/main.cpp)
target_link_libraries(app PRIVATE mat)                # include path and C++17 come along

# ── Tests: ctest runs them ─────────────────────────────────────────
enable_testing()
add_executable(test_matrix tests/test_matrix.cpp)
target_link_libraries(test_matrix PRIVATE mat)
add_test(NAME matrix_tests COMMAND test_matrix)
```

### The central idea: targets and usage requirements

`target_include_directories(mat PUBLIC include)` doesn't just add `-Iinclude` when compiling `mat`. Because it's **PUBLIC**, every target that links to `mat` gets it too. `target_link_libraries(app PRIVATE mat)` therefore gives `app` the include path and the C++17 requirement automatically.

| Keyword | Applies to the target itself | Propagates to targets that link to it |
|---|---|---|
| `PRIVATE` | ✅ | ❌ (e.g. warning flags for our own sources) |
| `PUBLIC` | ✅ | ✅ (e.g. headers that appear in our public header) |
| `INTERFACE` | ❌ | ✅ (e.g. header-only libraries) |

You can see the propagation in the compile commands CMake generated (`-DCMAKE_EXPORT_COMPILE_COMMANDS=ON` writes them to `compile_commands.json`):

```
/usr/bin/c++  -I/home/claude/ch10/matlib/include -O3 -DNDEBUG -Wall -Wextra -o CMakeFiles/mat.dir/src/ops.cpp.o -c .../src/ops.cpp
/usr/bin/c++  -I/home/claude/ch10/matlib/include -O3 -DNDEBUG -o CMakeFiles/app.dir/app/main.cpp.o -c .../app/main.cpp
```

`app` received the PUBLIC include directory but not the PRIVATE warning flags. There is no `-std=` flag because GCC 13 already defaults to C++17 (GNU dialect), which satisfies `cxx_std_17`. With an older compiler, CMake would add one. `compile_commands.json` is also what editors and clangd read to understand your project.

### Configure, build, test

CMake builds **out of source**: everything generated goes in a build directory, never next to your sources.

```bash
cmake -S . -B build              # configure: -S source dir, -B build dir
cmake --build build -j 2         # build (calls make or ninja for you)
./build/app | tail -1
cd build && ctest                # run the tests registered with add_test
```
```
-- The CXX compiler identification is GNU 13.3.0
-- Detecting CXX compiler ABI info
-- Detecting CXX compiler ABI info - done
-- Check for working CXX compiler: /usr/bin/c++ - skipped
-- Detecting CXX compile features
-- Detecting CXX compile features - done
-- Configuring done (0.3s)
-- Generating done (0.0s)
-- Build files have been written to: /home/claude/ch10/matlib/build
[ 12%] Building CXX object CMakeFiles/mat.dir/src/ops.cpp.o
[ 25%] Building CXX object CMakeFiles/mat.dir/src/matrix.cpp.o
[ 37%] Building CXX object CMakeFiles/mat.dir/src/io.cpp.o
[ 50%] Linking CXX static library libmat.a
[ 50%] Built target mat
[ 62%] Building CXX object CMakeFiles/test_matrix.dir/tests/test_matrix.cpp.o
[ 75%] Building CXX object CMakeFiles/app.dir/app/main.cpp.o
[ 87%] Linking CXX executable test_matrix
[100%] Linking CXX executable app
[100%] Built target test_matrix
[100%] Built target app
max |A*I - A| = 0, multiply() called 2 times, C uses 24 bytes
Test project /home/claude/ch10/matlib/build
    Start 1: matrix_tests
1/1 Test #1: matrix_tests .....................   Passed    0.00 sec

100% tests passed, 0 tests failed out of 1
```

Header dependencies and incremental builds come for free. After `touch src/io.cpp`:

```
[ 12%] Building CXX object CMakeFiles/mat.dir/src/io.cpp.o
[ 25%] Linking CXX static library libmat.a
[ 50%] Built target mat
[ 62%] Linking CXX executable app
[ 75%] Built target app
[ 87%] Linking CXX executable test_matrix
[100%] Built target test_matrix
```

### Build types and generators

```bash
cmake -S . -B build-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug   # Ninja: a faster alternative to make
cmake --build build-debug
cmake --build build --verbose                                 # show the full compiler commands
```

| `CMAKE_BUILD_TYPE` | GCC/Clang flags added |
|---|---|
| `Debug` | `-g` |
| `Release` | `-O3 -DNDEBUG` |
| `RelWithDebInfo` | `-O2 -g -DNDEBUG` (good for profiling) |
| `MinSizeRel` | `-Os -DNDEBUG` |

One configured build directory per configuration (`build/`, `build-debug/`) lets you switch without rebuilding everything.

| Make | CMake |
|---|---|
| You write the commands | You describe targets, CMake writes the commands |
| One platform and compiler at a time | Linux, Windows, macOS; make, Ninja, Visual Studio |
| Header dependencies: `-MMD` by hand | Automatic |
| Great for small projects and for learning what really happens | Standard for real C++/CUDA projects; IDE integration |

> 🎯 **CUDA alert:** CMake treats CUDA as a first-class language: `project(app LANGUAGES CXX CUDA)`, and `.cu` files in `add_library`/`add_executable` are compiled with `nvcc` automatically. Section 10.10 shows the complete pattern.

---

## 10.10 Mixing CUDA and C++ ⭐

A typical CUDA project keeps the CUDA-specific code small and isolated:

```
saxpy.h        plain C++ declarations: no CUDA types, no __global__
saxpy.cu       kernels + host "launcher" functions; compiled by nvcc
saxpy_cpu.cpp  the same interface on the CPU: reference and fallback
main.cpp       ordinary C++; calls the launchers; compiled by g++
```

The header is the contract. It contains nothing that a plain C++ compiler can't parse:

```cpp
// saxpy.h — plain C++: no CUDA types, so any .cpp file can include it
#pragma once

// y = a * x + y on n elements. x and y are DEVICE pointers in the CUDA build,
// host pointers in the CPU build. Returns 0 on success.
int launch_saxpy(float a, const float* x, float* y, int n);
const char* backend_name();
```

The CUDA implementation. The kernel and the `<<< >>>` launch syntax exist only here:

```cpp
// saxpy.cu — compiled by nvcc (requires a CUDA toolkit)
#include "saxpy.h"
#include <cuda_runtime.h>

__global__ void saxpy_kernel(float a, const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

int launch_saxpy(float a, const float* x, float* y, int n) {
    int threads = 256, blocks = (n + threads - 1) / threads;
    saxpy_kernel<<<blocks, threads>>>(a, x, y, n);   // <<< >>> only compiles under nvcc
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

const char* backend_name() { return "CUDA"; }
```

A CPU implementation of the same interface:

```cpp
// saxpy_cpu.cpp — the same interface implemented on the CPU (fallback and reference)
#include "saxpy.h"

int launch_saxpy(float a, const float* x, float* y, int n) {
    for (int i = 0; i < n; ++i) y[i] = a * x[i] + y[i];   // what each GPU thread does
    return 0;
}

const char* backend_name() { return "CPU"; }
```

```cpp
// main.cpp — compiled by the ordinary C++ compiler; knows nothing about CUDA
#include <cstdio>
#include <vector>
#include "saxpy.h"

int main() {
    const int n = 1 << 20;
    std::vector<float> x(n, 1.0f), y(n, 2.0f);
    // (The CUDA build would cudaMalloc/cudaMemcpy here; Chapter 26 shows the full program.)
    if (launch_saxpy(3.0f, x.data(), y.data(), n) != 0) return 1;
    std::printf("backend=%s y[0]=%.1f y[n-1]=%.1f\n", backend_name(), y[0], y[n - 1]);
}
```

And a `CMakeLists.txt` that builds either backend:

```cmake
# CMakeLists.txt — one project, CUDA or CPU backend
cmake_minimum_required(VERSION 3.18)
project(saxpy LANGUAGES CXX)

option(USE_CUDA "Build the CUDA backend" OFF)

if(USE_CUDA)
  enable_language(CUDA)                          # finds nvcc
  set(CMAKE_CUDA_ARCHITECTURES 80 86)            # sm_80 (A100), sm_86 (RTX 30xx)
  add_library(backend STATIC saxpy.cu)
else()
  add_library(backend STATIC saxpy_cpu.cpp)
endif()
target_include_directories(backend PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(saxpy main.cpp)
target_link_libraries(saxpy PRIVATE backend)     # CMake adds the CUDA runtime when needed
target_compile_features(saxpy PRIVATE cxx_std_17)
```

The CPU backend builds and runs anywhere:

```bash
cmake -S . -B build && cmake --build build && ./build/saxpy
```
```
[ 25%] Building CXX object CMakeFiles/backend.dir/saxpy_cpu.cpp.o
[ 50%] Linking CXX static library libbackend.a
[ 75%] Building CXX object CMakeFiles/saxpy.dir/main.cpp.o
[100%] Linking CXX executable saxpy
backend=CPU y[0]=5.0 y[n-1]=5.0
```

With `-DUSE_CUDA=ON` on a machine with the CUDA toolkit, the same project compiles `saxpy.cu` with `nvcc` and links the CUDA runtime, with no change to `main.cpp`. On a machine without the toolkit (like the one used to test this chapter), configuration stops with a clear error: `Compiler requires the CUDA toolkit`.

### What `nvcc` does with a `.cu` file

`nvcc` compiles the **device code** itself, and hands the **host code** (including the kernel launch stubs) to your host compiler, `g++` on Linux. Because the host side of `saxpy.cu` and all of `main.cpp` are compiled by the same C++ compiler, their mangled names match. **No `extern "C"` is needed between `.cu` and `.cpp` files.** You need `extern "C"` only when the caller is C, another language (Python's `ctypes`), or a different compiler, or when looking up kernels by name (10.5).

The equivalent commands, without CMake:

```bash
# Requires the CUDA toolkit — shown for reference, not run in this chapter
nvcc -O2 -arch=sm_80 -c saxpy.cu -o saxpy.o           # device + host code
g++  -O2 -std=c++17   -c main.cpp -o main.o            # plain C++
g++  main.o saxpy.o -L/usr/local/cuda/lib64 -lcudart -o saxpy
# or let nvcc drive the final link (it adds the CUDA runtime for you):
nvcc main.o saxpy.o -o saxpy
```

And as Makefile rules:

```make
NVCC      ?= nvcc
NVCCFLAGS := -O2 -arch=sm_80 -std=c++17

$(OUT)/obj/%.o: src/%.cu | $(OUT)/obj
	$(NVCC) $(NVCCFLAGS) -MMD -MP -c $< -o $@        # nvcc supports -MMD too

$(APP): $(OBJS)
	$(CXX) $^ -L$(CUDA_HOME)/lib64 -lcudart -o $@
```

### Separate compilation: `-rdc=true`

By default, each `.cu` file's **device** code is compiled and linked **on its own** (*whole-program* mode). That's fine as long as a kernel only calls `__device__` functions from its own file (or from headers, as `inline`/template functions). But if `kernels.cu` calls a `__device__` function **defined** in `math.cu`, you need **relocatable device code**, plus a **device link** step that resolves device symbols across files, just as the host linker does for host symbols:

```bash
# Requires the CUDA toolkit — shown for reference
nvcc -arch=sm_80 -rdc=true -c math.cu    -o math.o       # -dc is shorthand for -rdc=true -c
nvcc -arch=sm_80 -rdc=true -c kernels.cu -o kernels.o
nvcc -arch=sm_80 -dlink math.o kernels.o -o device_link.o   # device link step
g++ main.o math.o kernels.o device_link.o -L/usr/local/cuda/lib64 -lcudart -o app
# (nvcc main.o math.o kernels.o -o app performs the device link automatically)
```

In CMake, one property does all of this:

```cmake
set_target_properties(backend PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
```

Separate compilation costs some performance, because the compiler can't inline across `.cu` files. Link-time optimization (`-dlto`) wins much of that back. Many projects avoid it entirely by putting shared `__device__` helpers in headers as `inline` functions (the 10.3 rule again).

### CUDA libraries in CMake

```cmake
find_package(CUDAToolkit REQUIRED)                         # CMake 3.17+
target_link_libraries(app PRIVATE CUDA::cudart CUDA::cublas)   # imported targets
```

`CUDA::cublas` carries its own include directories and link flags, exactly like our `mat` target's PUBLIC requirements.

---

## 10.11 CUDA Connection

| Chapter 10 concept | CUDA |
|---|---|
| Header / source split | `.h` (plain C++ interface) + `.cu` (kernels, launchers) + `.cpp` (everything else) |
| Translation units | Each `.cu` file is compiled by `nvcc`: device code by NVIDIA's compiler, host code by `g++`/MSVC |
| `nm` | `cuobjdump -symbols`, `nvdisasm` for device code |
| ODR | Shared structs in ONE header used by both `nvcc` and `g++`, with the same `-D` flags. Never vary declarations under `__CUDA_ARCH__` |
| External linkage across files | Cross-file `__device__` functions and variables need `-rdc=true` and a device link (`-dlink`) |
| Name mangling | `.cu` ↔ `.cpp` mangling matches (same host compiler). `extern "C" __global__` for runtime lookup by name |
| `extern "C"` C API | CUDA runtime, cuBLAS, cuDNN, NCCL are C APIs; Python bindings load them |
| Static libraries | `libcudart_static.a` is the default runtime. Link order: `-lcublas -lcudart` |
| Shared libraries | `libcublas.so.12: cannot open shared object file` → `LD_LIBRARY_PATH` / rpath; `ldd` to diagnose |
| Make pattern rules | `%.o: %.cu` with `$(NVCC)`; `nvcc -MMD` for dependencies |
| CMake | `project(... LANGUAGES CXX CUDA)`, `CMAKE_CUDA_ARCHITECTURES`, `CUDA_SEPARABLE_COMPILATION`, `find_package(CUDAToolkit)`, `CUDA::cudart` |
| CPU backend behind the same header | Reference implementation for testing kernels; fallback on machines without GPUs |

---

## Hands-On Labs

```bash
mkdir -p ~/cpp-for-cuda/ch10 && cd ~/cpp-for-cuda/ch10
```

### Lab 1 — Build `matlib` by Hand

1. Create the `matlib` directory tree and files from 10.2.
2. Compile each file with `-c`, link, and run.
3. Run `nm -C` on every object file. For each `U` symbol in `main.o`, find the object that defines it.
4. Rebuild with `-O2` and run `nm -C` again. Which symbols disappeared, and why?
5. Remove `src/io.cpp` from the link command and read the error. Then delete the line `long g_multiply_calls = 0;` from `ops.cpp` (the header's `extern` declaration stays) and read that error.

### Lab 2 — ODR Detective

1. Reproduce the `multiple definition` error with `util.h`, and fix it three ways: `inline`, moving the body to a `.cpp`, and an anonymous namespace. Use `nm` to see how the symbol letter changes each time (`T`, `W`, `t`).
2. Run the `tile_size` experiment with all three link orders and optimization levels. Explain each result.
3. Run the `Params` experiment with and without `-flto`.
4. Fix the `tile_size` program properly: one header, one definition. Then write a version where each file genuinely needs its own private `tile_size()`. What's the correct tool?

### Lab 3 — Linkage

1. Run the `counter.cpp`/`main.cpp` example.
2. Move `kMaxThreads` into a header included by both files. Is there a linker error? Why not? (Namespace-scope `const` has internal linkage.)
3. Now put `int g_errors = 0;` in that header. What happens? Fix it twice: with `extern` plus a definition in one `.cpp`, and with C++17 `inline int g_errors = 0;`.
4. Add a function-local `static int calls` to `record_launch()` and print it. Which kind of `static` is this?

### Lab 4 — C Interop and Python

1. Build `vecmath.c` with `gcc` and call it from C++. Remove the `extern "C"` block and read the `nm` output of both objects to explain the error.
2. Write `c_main.c`, a C program that calls a C++ function `extern "C" int cpp_count_primes(int n)` implemented with `std::vector<bool>` in `primes.cpp`. Link with `g++`. (Why `g++` and not `gcc`?)
3. Build `libgpulib.so` and call it from Python. Add `gpulib_dot(const float*, const float*, int)` and call it from Python with arrays of 1 million elements created with `array.array('f', ...)` or NumPy (`arr.ctypes.data_as(...)`) if you have it.
4. What happens if a C++ exception escapes an `extern "C"` function called from Python? Make `gpulib_sum` throw on `n < 0` and find out. Then fix it with `try`/`catch` and an error code.

### Lab 5 — Libraries

1. Build `libmat.a`, link the app, and check the link-order error.
2. Write `app/tiny.cpp` that only calls `mat::create` and `mat::destroy`. Link it statically and run `nm -C` on the executable. Is `mat::print` in it? (Static linking only pulls in the archive members that are needed, and `io.o` isn't.)
3. Build `libmat.so`. Reproduce the "cannot open shared object file" error, then fix it with `LD_LIBRARY_PATH` and then with `-Wl,-rpath,'$ORIGIN/lib'`. Move the whole build folder elsewhere and check that the rpath version still runs.
4. Compare executable sizes and `ldd` output for the static and shared builds.

### Lab 6 — Make ⭐

1. Copy the `Makefile`. Run `make -j2`, `make`, `touch src/io.cpp && make`, `touch include/mat/matrix.h && make`, and explain each output.
2. Delete `-MMD -MP` and the `-include` line, rebuild from clean, then change a field in `struct Matrix` (e.g. add `int stride;` *before* `data`) and run `make`. Which files were rebuilt? Run the app. What went wrong, and why?
3. Restore the dependency flags. Add a `bench` target that builds `bench/bench_multiply.cpp` (time a 512×512 multiply).
4. Add `make run` (builds and runs the app) and `make help` (prints the available targets).
5. Run `make -n` (dry run) and `make -j2 --trace` and read what they print.

### Lab 7 — CMake ⭐

1. Copy `CMakeLists.txt`. Configure and build Release and Debug in separate build directories, once with the default generator and once with `-G Ninja`.
2. Export `compile_commands.json` and confirm the PUBLIC/PRIVATE behavior. Then change `target_include_directories` to `PRIVATE`. Which target fails to build, and why?
3. Add a `BUILD_SHARED_LIBS` option: `cmake -DBUILD_SHARED_LIBS=ON` should build `libmat.so` (hint: remove the explicit `STATIC` in `add_library`). Check with `ldd` that `app` uses it.
4. Add a second test executable and register it with `add_test`. Make one test fail on purpose and read `ctest --output-on-failure`.
5. Build the `mixed/` project with the CPU backend. If you have a CUDA machine, build it with `-DUSE_CUDA=ON`, and extend `main.cpp` with the `cudaMalloc`/`cudaMemcpy` steps (Chapter 7's pipeline) so the CUDA backend receives device pointers.

---

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| Non-inline function body in a header | `multiple definition of ...` | `inline`, or move the body to a `.cpp` |
| Global variable defined in a header | `multiple definition of ...` | `extern` in the header + one definition in a `.cpp`, or `inline` variable (C++17) |
| Declared but never defined (or the `.cpp` not linked) | `undefined reference to ...` | Add the definition or the missing object or library |
| Same type or inline function defined differently in two files | Silent garbage, results depend on link order and optimization level | One header for every shared definition. `-flto` catches type mismatches |
| Calling C code without `extern "C"` | `undefined reference to 'dot(float const*, ...)'` | `extern "C"` block guarded by `#ifdef __cplusplus` |
| Exceptions crossing a C API | Crash or `std::terminate` in the caller | Catch inside, return error codes |
| Library listed before the objects that use it | `undefined reference` despite `-lmat` | Objects first, then libraries in dependency order |
| `.so` not found at runtime | `cannot open shared object file` | rpath (`$ORIGIN`), `LD_LIBRARY_PATH`, or install to a system path |
| Missing `-fPIC` for a shared library | `relocation ... can not be used when making a shared object; recompile with -fPIC` | Compile its objects with `-fPIC` |
| Spaces instead of a TAB in a Makefile recipe | `*** missing separator.  Stop.` | Use a TAB |
| No header dependencies in a Makefile | Stale objects after header changes | `-MMD -MP` + `-include` |
| In-source CMake builds | Generated files mixed with sources | Always `cmake -S . -B build` |
| `include_directories()` / global flags in CMake | Flags leak everywhere, hard to maintain | `target_*` commands with `PRIVATE`/`PUBLIC` |
| Cross-file `__device__` calls without `-rdc=true` | `nvlink error: Undefined reference` / `ptxas` errors | `-rdc=true` (`CUDA_SEPARABLE_COMPILATION ON`), or move helpers into headers |

---

## Exercises

**Easy**
1. Which of these may go in a header included by many files: `int f();`, `int f() { return 1; }`, `inline int f() { return 1; }`, `int x;`, `extern int x;`, `constexpr int N = 8;`, `struct P { int a; };`, `static int helper() { return 2; }`? What happens with the last one?
2. Decode `_ZN3mat8multiplyERKNS_6MatrixES2_RS0_` by hand, then check with `c++filt`.
3. What do `$@`, `$<` and `$^` stand for in a Makefile rule?
4. What is the difference between `-L` and `-l`? Between `-L` and rpath?

**Medium**
5. Write a C header and implementation for a "ring buffer of floats" (create, push, pop, destroy), and use it from C++ through an `extern "C"` header. Then wrap it in a small C++ struct with member functions in a separate header.
6. Write a Makefile that builds **both** `libmat.a` and `libmat.so` from the same sources (with separate `-fPIC` objects), and two versions of the app linked against each.
7. In CMake, split `matlib` into two libraries: `mat_core` (matrix.cpp, ops.cpp) and `mat_io` (io.cpp), where `mat_io` depends on `mat_core`. Use the right keyword in `target_link_libraries(mat_io ... mat_core)` so that `app`, which links only `mat_io`, still gets `mat_core`'s include directory.
8. Add a CMake option `MATLIB_SANITIZE` that adds `-fsanitize=address,undefined` to compile **and** link options of all targets when ON. (Hint: `target_compile_options` and `target_link_options`, or a small INTERFACE library that carries the flags.)

**Challenging**
9. Build a **plugin system**: `app` loads `libplugin_a.so` or `libplugin_b.so` at runtime with `dlopen`/`dlsym` based on a command-line argument. Each plugin exports `extern "C" const char* plugin_name()` and `extern "C" void plugin_run(float* data, int n)`. Why must the exported functions be `extern "C"`? (This is how some CUDA applications choose between CPU and GPU backends without requiring the CUDA libraries to be installed.)
10. Measure incremental build times. Generate a project with 50 source files (a script can write them), each including a "heavy" header (`<vector>`, `<algorithm>`, `<iostream>`, `<map>`). Time a full build with `make -j1` and `make -j$(nproc)`, then time the rebuild after touching one `.cpp` and after touching the shared header. Then try precompiled headers (`target_precompile_headers` in CMake) and `ccache` if available, and report what they save.

---

## Quiz

1. What's the difference between a declaration and a definition? Give one example of each for a function and for a variable.
2. State the parts of the One Definition Rule that matter in practice.
3. Why doesn't `#pragma once` prevent "multiple definition" linker errors?
4. What does `inline` mean for a function defined in a header?
5. Two `.cpp` files define `inline int tile_size()` with different bodies. What happens?
6. Name three ways to give a name internal linkage.
7. In `nm` output, what do `T`, `t`, `U` and `W` mean?
8. What is name mangling, and why does C++ need it?
9. Why does a C++ program calling a C function need `extern "C"`, and how do you write a header usable from both languages?
10. Why does `g++ -lmat main.cpp` fail while `g++ main.cpp -lmat` works?
11. A program links fine but fails at startup with "cannot open shared object file". Why, and what are two fixes?
12. How does a Makefile with `-MMD -MP` know which objects to rebuild when a header changes?
13. Explain `PRIVATE`, `PUBLIC` and `INTERFACE` in `target_include_directories`.
14. Do `.cu` and `.cpp` files need `extern "C"` to call each other's functions? When is `extern "C"` needed in CUDA code?
15. When do you need `-rdc=true`, and what extra step does it add?

<details>
<summary><b>Answers</b></summary>

1. A declaration introduces a name and its type. A definition creates the entity (the body or the storage). Function: `int f(int);` vs `int f(int x) { return x; }`. Variable: `extern int n;` vs `int n = 0;`.
2. At most one definition per translation unit. Exactly one definition in the whole program for non-inline functions and variables with external linkage. Identical definitions in every translation unit for things allowed to repeat (types, inline functions and variables, templates).
3. It prevents including a header twice *within one translation unit*. Each `.cpp` is compiled separately and includes the header once, so each object file still contains its own copy of a non-inline definition, and the linker sees duplicates.
4. That the definition may appear in multiple translation units, all identical. The linker keeps one copy (a weak symbol). It no longer primarily means "inline the call".
5. Undefined behavior with no diagnostic. Depending on link order and optimization level, both files may see one version, or each may see its own (as the experiment showed).
6. Any three of: `static` at namespace scope; an anonymous namespace; a namespace-scope `const` or `constexpr` variable (not declared `extern` or `inline`).
7. `T`: function defined here, external linkage. `t`: function defined here, internal linkage. `U`: referenced here but defined elsewhere. `W`: weak symbol (typically an inline function), and duplicates are allowed.
8. Encoding namespaces, classes and parameter types into the linker symbol (e.g. `_Z5scalePfif`). C++ needs it because overloads and namespaces allow several functions with the same plain name, and the linker only matches strings.
9. The C compiler emits unmangled names, while the C++ compiler would look for mangled ones. Wrap the declarations in `#ifdef __cplusplus extern "C" { #endif ... #ifdef __cplusplus } #endif`.
10. The linker scans left to right and pulls archive members only for symbols that are already undefined. With the library first, nothing is undefined yet, so nothing is pulled in, and `main.o`'s references remain unresolved.
11. `-L` told the linker where the `.so` was, but the runtime loader searches only system paths, `LD_LIBRARY_PATH` and the executable's rpath. Fixes: set `LD_LIBRARY_PATH`, link with `-Wl,-rpath,'$ORIGIN/...'`, or install the library to a system path and run `ldconfig`.
12. `-MMD` makes the compiler write a `.d` file listing every header each object included. `-include` loads those rules into the Makefile, so objects depend on their headers. `-MP` adds dummy rules so deleted headers don't break the build.
13. `PRIVATE`: used when compiling this target only. `PUBLIC`: used by this target and by every target that links to it. `INTERFACE`: used only by targets that link to it (e.g. header-only libraries).
14. No. The host side of a `.cu` file is compiled by the same host compiler as the `.cpp` files, so mangled names match. `extern "C"` is needed when calling from C or other languages (`ctypes`), across different compilers, or for kernels looked up by name at runtime (`cuModuleGetFunction`, NVRTC).
15. When device code in one `.cu` file calls a `__device__` function or uses a `__device__` variable *defined* in another `.cu` file. It adds a device link step (`nvcc -dlink`, or automatic when `nvcc` performs the final link; `CUDA_SEPARABLE_COMPILATION ON` in CMake).

</details>

---

## Cheat Sheet

```bash
# ── Separate compilation ──────────────────────────────────────────
g++ -std=c++17 -Iinclude -c src/a.cpp -o build/a.o      # compile one translation unit
g++ build/*.o -o app                                    # link

# ── Inspect ──────────────────────────────────────────────────────
nm -C file.o            # T/t defined function, D/d B/b data, U undefined, W weak (inline)
nm -D --defined-only libx.so    # exported dynamic symbols
c++filt _Z5scalePfif    # demangle
ldd ./app               # shared libraries and where they're found

# ── Static library ───────────────────────────────────────────────
ar rcs libmat.a a.o b.o
g++ main.o -Lpath -lmat -o app        # objects FIRST, then libraries

# ── Shared library ───────────────────────────────────────────────
g++ -fPIC -c a.cpp && g++ -shared a.o -o libmat.so
g++ main.o -Lpath -lmat -Wl,-rpath,'$ORIGIN/lib' -o app
LD_LIBRARY_PATH=path ./app

# ── CMake ────────────────────────────────────────────────────────
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release [-G Ninja] [-DCMAKE_EXPORT_COMPILE_COMMANDS=ON]
cmake --build build -j [--verbose]
ctest --test-dir build --output-on-failure
```

```cpp
// ── Header rules ─────────────────────────────────────────────────
#pragma once
int  f(int);                       // declaration: OK in a header
inline int g(int x) { return x; }  // inline definition: OK in a header
extern long g_count;               // declaration; define in ONE .cpp: long g_count = 0;
inline int g_shared = 0;           // C++17 header-only global
constexpr int N = 256;             // internal linkage: OK in a header

// ── Internal linkage in a .cpp ───────────────────────────────────
namespace { int helper() { return 1; } }   // preferred
static int helper2() { return 2; }          // C style

// ── C interop ────────────────────────────────────────────────────
#ifdef __cplusplus
extern "C" {
#endif
int lib_do_thing(const float* x, int n);   // plain types, error codes, prefixed names
#ifdef __cplusplus
}
#endif
```

```make
# ── Make essentials ──────────────────────────────────────────────
$(OUT)/obj/%.o: src/%.cpp | $(OUT)/obj
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@       # $@ target, $< first prereq, $^ all
-include $(OBJS:.o=.d)
.PHONY: all clean test
```

```cmake
# ── CMake essentials ─────────────────────────────────────────────
add_library(mat STATIC src/a.cpp src/b.cpp)
target_include_directories(mat PUBLIC include)
target_compile_features(mat PUBLIC cxx_std_17)
target_compile_options(mat PRIVATE -Wall -Wextra)
add_executable(app app/main.cpp)
target_link_libraries(app PRIVATE mat)
enable_testing()
add_test(NAME t COMMAND test_exe)
```

| Host (this chapter) | CUDA |
|---|---|
| `g++ -c a.cpp` | `nvcc -arch=sm_80 -c k.cu` |
| `nm` | `cuobjdump -symbols` |
| Cross-file external linkage | `-rdc=true` + `nvcc -dlink` (CMake: `CUDA_SEPARABLE_COMPILATION ON`) |
| `extern "C"` C API | CUDA runtime, cuBLAS, cuDNN, NCCL. `extern "C" __global__` for lookup by name |
| `-lmat` | `-lcudart -lcublas` (`CUDA::cudart`, `CUDA::cublas` in CMake) |
| `cannot open shared object file` | `libcublas.so.12` not found → `LD_LIBRARY_PATH`, rpath |
| `%.o: %.cpp` | `%.o: %.cu` with `$(NVCC)` |
| `project(x LANGUAGES CXX)` | `project(x LANGUAGES CXX CUDA)` + `CMAKE_CUDA_ARCHITECTURES` |
| CPU backend behind a header | Reference implementation for validating kernels |

---

**Next:** Chapter 11 — Classes and Objects
