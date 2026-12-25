# Chapter 1: Toolchain and the C++ Compilation Model

> **Part 1 — Foundations** · Prerequisites: none · Estimated time: 4–6 hours

---

## Learning Objectives

By the end of this chapter you will be able to:

1. Explain the four stages that turn a `.cpp` file into an executable: **preprocess → compile → assemble → link**
2. Run each stage by hand and inspect what it produces
3. Understand **translation units**, **object files** and **symbols**
4. Tell a **compiler error** from a **linker error** from a **runtime error**, and fix each one
5. Use the essential compiler flags: `-std`, `-O`, `-g`, `-Wall -Wextra`, `-march=native`, `-D`
6. Build **debug** and **release** versions of the same program
7. Run a crashing program under `gdb` and find the faulty line
8. Explain how `nvcc` builds on this same model to compile CUDA code

---

## 1.1 The Big Picture

When you type `g++ main.cpp -o app`, `g++` is not one program. It's a **driver** that runs four tools one after another:

```
 hello.cpp          hello.ii            hello.s             hello.o            hello
┌─────────┐       ┌──────────┐       ┌──────────┐       ┌──────────┐       ┌──────────┐
│ source  │──1──► │ expanded │──2──► │ assembly │──3──► │  object  │──4──► │executable│
│  code   │  cpp  │  source  │  cc1  │   text   │  as   │  file    │  ld   │          │
└─────────┘       └──────────┘  plus └──────────┘       └──────────┘       └──────────┘
             Preprocess       Compile           Assemble     ▲      Link
             (#include,       (C++ → CPU        (text →      │      (combine .o files
              #define)         assembly)         machine     │       + libraries,
                                                 code)  other .o     resolve names)
                                                      files & libs
```

| Stage | Tool | Input → Output | Flag to stop here |
|---|---|---|---|
| 1. Preprocess | `cpp` | `.cpp` → `.ii` | `-E` |
| 2. Compile | `cc1plus` | `.ii` → `.s` (assembly) | `-S` |
| 3. Assemble | `as` | `.s` → `.o` (machine code) | `-c` |
| 4. Link | `ld` | `.o` files + libraries → executable | (default) |

Why should a CUDA programmer care? Because `nvcc` runs **the same pipeline twice**, once for the CPU and once for the GPU, and then glues the results together (section 1.10). When something goes wrong in a CUDA build, knowing which stage failed tells you exactly where to look.

---

## 1.2 Stage 1 — Preprocessing

The preprocessor is a **text substitution engine**. It doesn't understand C++. It only handles lines starting with `#`:

- `#include <file>`: paste the entire file here
- `#define NAME value`: replace every `NAME` with `value`
- `#if`, `#ifdef`, `#endif`: keep or delete blocks of text

Our sample program:

```cpp
// hello.cpp
#include <iostream>

#define SCALE 2.5f

int main() {
    float x = 4.0f;
    float y = x * SCALE;
    std::cout << "y = " << y << "\n";
    return 0;
}
```

Stop after preprocessing:

```bash
g++ -std=c++17 -E hello.cpp -o hello.ii
wc -l hello.cpp hello.ii
```

```
    10 hello.cpp
 36524 hello.ii
```

Your 10 lines became **over 36,000 lines**. `#include <iostream>` pasted in the whole I/O library, plus everything *it* includes. Look at the end of `hello.ii`:

```cpp
# 5 "hello.cpp"
int main() {
    float x = 4.0f;
    float y = x * 2.5f;        // ← SCALE was replaced by 2.5f
    std::cout << "y = " << y << "\n";
    return 0;
}
```

Notice:
- `SCALE` is gone and the text `2.5f` was substituted in.
- The `# 5 "hello.cpp"` line is a **line marker**. It lets the compiler report errors using your original line numbers.

> 💡 **Key insight:** The output of the preprocessor is one big file called a **translation unit**. The compiler only ever sees one translation unit at a time. It knows nothing about your other `.cpp` files.

---

## 1.3 Stage 2 — Compilation

The compiler proper (`cc1plus` inside `g++`) does the real work:

1. **Parsing**: checks syntax and builds a tree of your program
2. **Semantic analysis**: checks types, finds overloads, instantiates templates
3. **Optimization**: removes dead code, inlines functions, vectorizes loops
4. **Code generation**: emits **assembly language** for the target CPU

```bash
g++ -std=c++17 -S hello.cpp -o hello.s
```

`hello.s` is human-readable assembly (~88 lines here). You don't need to *write* assembly, but being able to glance at it is a superpower for performance work. We'll do that in Lab 4.

Almost all **compiler errors** happen at this stage: syntax mistakes, type mismatches, undeclared names.

---

## 1.4 Stage 3 — Assembling and Object Files

The assembler turns assembly text into **machine code** inside an **object file** (`.o`).

```bash
g++ -std=c++17 -c hello.cpp -o hello.o
file hello.o
```

```
hello.o: ELF 64-bit LSB relocatable, x86-64, version 1 (SYSV), not stripped
```

"Relocatable" means it's **not finished**. Addresses of functions defined elsewhere are still blank. An object file contains:

- Machine code for functions **defined** in this translation unit
- A **symbol table**: names it *provides* and names it *needs*

Inspect the symbol table with `nm` (`-C` makes C++ names readable):

```bash
nm -C hello.o
```

```
                 U std::ostream::operator<<(float)
                 U std::cout
0000000000000000 T main
...
```

| Letter | Meaning |
|---|---|
| `T` | **Defined** here, in the code ("text") section. This file *provides* it. |
| `U` | **Undefined**. This file *needs* it from somewhere else. |
| `D` / `B` | Defined global data (initialized / zero-initialized) |
| `r` | Read-only data |

`hello.o` provides `main` and needs `std::cout`, which lives in the C++ standard library. Connecting the `U`s to the `T`s is the linker's job.

---

## 1.5 Stage 4 — Linking

The linker (`ld`):

1. Takes all your `.o` files plus libraries
2. Matches every `U` (needed symbol) with exactly one `T` (provided symbol)
3. Fills in the real addresses
4. Writes the final executable

```bash
g++ hello.o -o hello
./hello
```

```
y = 10
```

`g++` links the C++ standard library (`libstdc++`) automatically. Other libraries need `-l`: for example `-lm` for math or `-lpthread` for threads. In CUDA you'll see `-lcudart` and `-lcublas`.

### Two classic linker errors

**1. Undefined reference: a `U` with no matching `T`**

```
/usr/bin/ld: main.o: in function `main':
main.cpp:(.text+0x14b): undefined reference to `vec_add(float const*, float const*, float*, unsigned long)'
collect2: error: ld returned 1 exit status
```

Cause: you declared and called a function but never compiled or linked the file that defines it. Or the declaration and definition don't match exactly.

**2. Multiple definition: two `T`s for the same name**

```
b.cpp:(.text+0x0): multiple definition of `square(int)'; a.cpp:(.text+0x0): first defined here
```

Cause: usually a function **body** placed in a header that's included by two `.cpp` files. (The fix, `inline`, and the One Definition Rule are covered in Chapter 10.)

> 💡 **How to tell them apart:** Linker errors mention `ld`, `collect2` or `undefined reference`, and they point at **object files**, not source lines. If you see these, your code *compiled* fine. The problem is how files fit together.

---

## 1.6 Translation Units and Separate Compilation

Real projects have many `.cpp` files. Each one is compiled **independently** into its own `.o`, and the linker combines them.

```
 vec_add.h  (declaration)
     │  #include          #include
     ├──────────────┐        │
     ▼              ▼        │
 vec_add.cpp     main.cpp ◄──┘
     │              │
   g++ -c         g++ -c          ← each is its own translation unit
     ▼              ▼
 vec_add.o       main.o
  T vec_add       U vec_add
     └──────┬───────┘
            ▼
          ld  →  app
```

**Why bother?**
- **Faster rebuilds:** change one file, recompile only that file, re-link.
- **Organization:** each file has one job.
- **It's how CUDA projects work:** `.cu` files (GPU code) and `.cpp` files (CPU code) are compiled separately, often by different compilers, then linked together.

### The key rule

> A **declaration** says "this exists, here's its type." A **definition** provides the actual body.
> Headers contain **declarations**. `.cpp` files contain **definitions**.
> Every translation unit that *uses* a function needs its declaration. Exactly one must provide the definition.

---

## 1.7 Three Kinds of Errors

| Kind | When | Example message | Typical cause |
|---|---|---|---|
| **Compiler error** | Stage 2 | `error: 'x' was not declared in this scope` | Typo, wrong type, missing `#include` |
| **Linker error** | Stage 4 | `undefined reference to ...` | Missing `.o`/library, signature mismatch, duplicate definition |
| **Runtime error** | Running | `Segmentation fault`, `Aborted`, wrong output | Bad pointer, out-of-bounds, logic bug |

A fourth category is the most dangerous: **silent bugs**. The program "works" but contains **undefined behavior** that may break later, on another compiler or on another machine. Compiler warnings (section 1.8) and sanitizers (Chapter 7) are your defense.

> ⚠️ In CUDA, runtime errors are even sneakier. Kernels run **asynchronously**, so an error may not be reported until a later, unrelated API call. Building a habit of reading errors carefully starts here.

---

## 1.8 Essential Compiler Flags

| Flag | What it does | Use it… |
|---|---|---|
| `-std=c++17` | Choose the language standard | Always (be explicit) |
| `-Wall -Wextra` | Enable most useful warnings | **Always** |
| `-Werror` | Treat warnings as errors | CI builds, strict projects |
| `-O0` | No optimization (default) | Debugging |
| `-O2` | Strong, safe optimizations | Typical release |
| `-O3` | Aggressive optimizations (more inlining, vectorization) | Performance-critical code |
| `-march=native` | Use every instruction your CPU supports (AVX2, AVX-512…) | Benchmarks on your own machine |
| `-g` | Include debug info (variable names, line numbers) | Debugging, profiling |
| `-DNAME` / `-DNAME=val` | Define a macro from the command line | Configuration, `-DNDEBUG` |
| `-I path` | Add a header search directory | Multi-folder projects |
| `-L path` / `-l name` | Library search path / link library | External libraries |
| `-o file` | Name the output | Always |

### Warnings catch real bugs

```cpp
// warn.cpp
#include <cstdio>
#include <vector>

int main() {
    std::vector<float> data(10, 1.0f);
    float sum;                                  // bug 1: never initialized
    for (int i = 0; i < data.size(); ++i) {     // bug 2: signed/unsigned compare
        sum += data[i];
    }
    int unused = 42;                            // bug 3: unused variable
    std::printf("sum = %d\n", sum);             // bug 4: wrong format specifier
    return 0;
}
```

Without flags, `g++ warn.cpp` reports only **one** of the four bugs. With `-Wall -Wextra -O2`:

```
warn.cpp:7:23: warning: comparison of integer expressions of different signedness: 'int' and 'std::vector<float>::size_type' {aka 'long unsigned int'} [-Wsign-compare]
warn.cpp:11:25: warning: format '%d' expects argument of type 'int', but argument 2 has type 'double' [-Wformat=]
warn.cpp:10:9: warning: unused variable 'unused' [-Wunused-variable]
warn.cpp:6:11: warning: 'sum' may be used uninitialized [-Wmaybe-uninitialized]
```

All four are caught. (The uninitialized-variable warning needs optimization turned on because GCC's data-flow analysis runs during optimization.)

> 💡 **Rule:** Never compile without `-Wall -Wextra`. Treat every warning as a bug until proven otherwise.

---

## 1.9 Debug vs Release Builds

The same source is usually built two ways:

| | Debug | Release |
|---|---|---|
| Flags | `-g -O0` | `-O2` or `-O3`, `-DNDEBUG` |
| Speed | Slow | Fast |
| Debugger | Every variable visible, steps line by line | Variables "optimized out", lines jump around |
| `assert()` | **Active** | **Removed** (by `NDEBUG`) |
| Purpose | Find bugs | Ship and benchmark |

### `assert` and `NDEBUG`

`assert(condition)` aborts the program with a clear message if the condition is false. Defining `NDEBUG` turns every assert into nothing.

```cpp
// crash.cpp
#include <cassert>
#include <cstdio>

float average(const float* data, int n) {
    assert(data != nullptr && "data must not be null");
    assert(n > 0 && "n must be positive");
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += data[i];
    }
    return sum / n;
}

int main() {
    float values[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    std::printf("avg = %.2f\n", average(values, 4));

    float* missing = nullptr;
    std::printf("avg = %.2f\n", average(missing, 4));   // bug
    return 0;
}
```

**Debug build:** the assert catches the bug and tells you exactly what and where:

```bash
g++ -std=c++17 -g -O0 crash.cpp -o crash_dbg && ./crash_dbg
```
```
avg = 2.50
crash_dbg: crash.cpp:5: float average(const float*, int): Assertion `data != nullptr && "data must not be null"' failed.
Aborted
```

**Release build:** the assert is gone, and you get a bare crash with no explanation:

```bash
g++ -std=c++17 -O2 -DNDEBUG crash.cpp -o crash_rel && ./crash_rel
```
```
avg = 2.50
Segmentation fault
```

> The `"message"` trick: `assert(cond && "text")` works because a string literal is a non-null pointer, so it's always "true". It doesn't change the result but appears in the error output.

---

## 1.10 CUDA Connection: How `nvcc` Uses This Model

`nvcc` is also a **compiler driver**. It doesn't compile host C++ itself. It splits each `.cu` file and sends the pieces to different tools:

```
                          app.cu
                            │
                     ┌──────┴───────┐  nvcc splits host and device code
                     ▼              ▼
            ┌────────────────┐ ┌─────────────────────────────┐
            │  HOST path     │ │  DEVICE path (per GPU arch) │
            │                │ │                             │
            │ preprocess     │ │ preprocess (__CUDA_ARCH__)  │
            │ cudafe++:      │ │ cicc (NVVM)  → .ptx         │
            │  replace       │ │    virtual GPU assembly     │
            │  kernel<<<>>>  │ │ ptxas        → .cubin       │
            │  with runtime  │ │    real machine code (SASS) │
            │  calls         │ │ fatbinary    → .fatbin      │
            │      │         │ │    bundles PTX + SASS       │
            │      ▼         │ └──────────────┬──────────────┘
            │ g++ / clang /  │                │
            │ MSVC compiles  │◄─── fatbin embedded in host .o
            │ host code      │
            └──────┬─────────┘
                   ▼
              app.o ──► host linker (+ libcudart) ──► app
```

Everything in this chapter maps directly:

| Chapter 1 concept | CUDA equivalent |
|---|---|
| Preprocessing | Runs separately for host and device. `__CUDA_ARCH__` is defined only on the device pass (Chapter 9). |
| Compile to assembly | Device code → **PTX** (portable virtual assembly) → **SASS** (real GPU machine code) |
| Object file | Host `.o` with the GPU binary (**fatbinary**) embedded inside it |
| Linking | The host linker plus `libcudart`. Device code split across multiple `.cu` files needs **`-rdc=true`** and a device link step with `nvlink` (Chapter 10). |
| Undefined reference | Same errors, e.g. forgetting `-lcublas` |
| `-g` | `-g` for host debug info, **`-G`** for device debug info (slow kernels), **`-lineinfo`** for profiling without slowdown |
| `-march=native` | **`-arch=sm_86`** (or your GPU's compute capability) picks the GPU instruction set |
| `-Wall` | Passed to the host compiler via **`-Xcompiler -Wall`** |
| `-E`, `-S`, `-c` | `nvcc -E`, `nvcc -ptx` (stop at PTX), `nvcc -cubin`, `nvcc -c` |

Useful `nvcc` flags for exploring this pipeline (when you have the CUDA Toolkit):

```bash
nvcc --dryrun app.cu          # print every sub-command nvcc WOULD run
nvcc -keep app.cu -o app      # keep all intermediate files (.ii, .ptx, .cubin, .fatbin …)
nvcc -ptx app.cu              # stop after generating PTX
cuobjdump -sass app           # disassemble the GPU machine code in the executable
```

> 💡 A typical CUDA compile command uses everything from this chapter:
> ```bash
> nvcc -std=c++17 -O3 -arch=sm_86 -lineinfo -Xcompiler -Wall,-Wextra main.cu kernels.cu -o app
> ```

---

## Hands-On Labs

Create a working folder:

```bash
mkdir -p ~/cpp-for-cuda/ch01 && cd ~/cpp-for-cuda/ch01
```

### Lab 1 — Walk Through the Four Stages

1. Create `hello.cpp` from section 1.2.
2. Run each stage by hand:
   ```bash
   g++ -std=c++17 -E hello.cpp -o hello.ii    # 1. preprocess
   g++ -std=c++17 -S hello.cpp -o hello.s     # 2. compile
   g++ -std=c++17 -c hello.cpp -o hello.o     # 3. assemble
   g++ hello.o -o hello                       # 4. link
   ./hello
   ```
3. Answer:
   - How many lines is `hello.ii`? Find your `main` at the end. What happened to `SCALE`?
   - Open `hello.s` and find the label `main:`.
   - Run `file hello.o` and `file hello`. What's the difference?
   - Run `nm -C hello.o`. Which symbols are `T`, and which are `U`?

**Expected:** `hello.ii` has tens of thousands of lines. `SCALE` became `2.5f`. `main` is `T` and `std::cout` is `U`.

### Lab 2 — A Multi-File Program

Create three files:

```cpp
// vec_add.h
#pragma once
#include <cstddef>

// Declaration: "this function exists somewhere"
void vec_add(const float* a, const float* b, float* c, std::size_t n);
```

```cpp
// vec_add.cpp
#include "vec_add.h"

// Definition: the actual body
void vec_add(const float* a, const float* b, float* c, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        c[i] = a[i] + b[i];
    }
}
```

```cpp
// main.cpp
#include <chrono>
#include <cstdio>
#include <vector>
#include "vec_add.h"

int main() {
    const std::size_t n = 50'000'000;
    std::vector<float> a(n, 1.0f), b(n, 2.0f), c(n, 0.0f);

    auto start = std::chrono::steady_clock::now();
    for (int rep = 0; rep < 10; ++rep) {
        vec_add(a.data(), b.data(), c.data(), n);
    }
    auto stop = std::chrono::steady_clock::now();

    double ms = std::chrono::duration<double, std::milli>(stop - start).count() / 10.0;
    std::printf("c[0] = %.1f, c[n-1] = %.1f\n", c[0], c[n - 1]);
    std::printf("Average time per vec_add: %.2f ms\n", ms);
    return 0;
}
```

Compile separately, inspect, then link:

```bash
g++ -std=c++17 -c vec_add.cpp -o vec_add.o
g++ -std=c++17 -c main.cpp    -o main.o
nm -C vec_add.o                  # look for vec_add
nm -C main.o | grep vec_add      # look for vec_add
g++ main.o vec_add.o -o app
./app
```

**Expected:**
```
0000000000000000 T vec_add(float const*, float const*, float*, unsigned long)
                 U vec_add(float const*, float const*, float*, unsigned long)
c[0] = 3.0, c[n-1] = 3.0
Average time per vec_add: 88.02 ms        ← your time will differ
```

`vec_add.o` **provides** `vec_add` (`T`). `main.o` **needs** it (`U`). The linker connects them.

Now run `nm vec_add.o` **without** `-C`:

```
0000000000000000 T _Z7vec_addPKfS0_Pfm
```

This is **name mangling**. C++ encodes the parameter types into the symbol name so that overloaded functions get unique names. `PKf` = pointer to const float, `Pf` = pointer to float, `m` = unsigned long. You'll meet this again with `extern "C"` in Chapter 10.

> This vector add is the exact program you'll later write as your first CUDA kernel. Keep it.

### Lab 3 — Break It on Purpose (Linker Errors)

**3a. Undefined reference:** link without `vec_add.o`:
```bash
g++ main.o -o broken
```
Read the error. Which stage failed? Which file needs the missing symbol?

**3b. Signature mismatch:** in `vec_add.cpp` only, change `std::size_t n` to `int n`. Rebuild both and link. Why does it fail even though a function called `vec_add` exists? (Hint: `nm` without `-C`.)

**3c. Multiple definition:** create these files:
```cpp
// helper.h
#pragma once
int square(int x) { return x * x; }   // BUG: definition in a header
```
```cpp
// a.cpp
#include "helper.h"
int f() { return square(3); }
```
```cpp
// b.cpp
#include "helper.h"
int f();
int main() { return square(2) + f(); }
```
```bash
g++ a.cpp b.cpp -o multi
```
Why doesn't `#pragma once` prevent this? (Hint: it works *per translation unit*.) Try adding `inline` before `int square` and rebuild.

**Expected:** 3a and 3b give `undefined reference`. 3c gives `multiple definition`. `inline` fixes 3c.

### Lab 4 — The Power of Optimization

Build the Lab 2 program at different optimization levels:

```bash
g++ -std=c++17 -O0               main.cpp vec_add.cpp -o app_O0
g++ -std=c++17 -O2               main.cpp vec_add.cpp -o app_O2
g++ -std=c++17 -O3 -march=native main.cpp vec_add.cpp -o app_O3
./app_O0; ./app_O2; ./app_O3
```

Sample results (your numbers will differ):

| Build | Time per call |
|---|---|
| `-O0` | ~88 ms |
| `-O3 -march=native` | ~39 ms |

Now see **why**. Ask the compiler what it vectorized:

```bash
g++ -std=c++17 -O3 -fopt-info-vec-optimized -c vec_add.cpp -o /dev/null
```
```
vec_add.cpp:5:31: optimized: loop vectorized using 16 byte vectors
vec_add.cpp:5:31: optimized:  loop versioned for vectorization because of possible aliasing
```

And look at the assembly:

```bash
g++ -std=c++17 -O3 -march=native -S vec_add.cpp -o - | grep vaddps
```
```
	vaddps	(%rsi,%rax), %ymm1, %ymm0
```

`vaddps` with `ymm` registers adds **8 floats in one instruction** (256-bit AVX). This is **SIMD**: one instruction, multiple data. It's a small preview of what a GPU does at a much larger scale.

**Bonus questions:**
1. Calculate the **memory bandwidth**: each call reads `a` and `b` and writes `c`, which is 3 × 50M × 4 bytes = 600 MB. At 40 ms, that's about 15 GB/s. Why didn't `-O3` make it 8× faster? (Hint: the loop is limited by memory speed, not math. Chapter 21 explains this.)
2. What does "versioned because of possible aliasing" mean? The compiler can't be sure `c` doesn't overlap `a` or `b`, so it generates two versions and checks at runtime. You'll fix this with `__restrict__` in Chapter 5, and the same keyword matters for CUDA kernels.

### Lab 5 — Warnings Are Free Bug Reports

1. Create `warn.cpp` from section 1.8.
2. Compile with `g++ warn.cpp -o warn`. How many warnings?
3. Compile with `g++ -Wall -Wextra -O2 warn.cpp -o warn`. How many now?
4. Fix all four bugs until it compiles with **zero warnings** using `-Wall -Wextra -Werror`.

### Lab 6 — Debug vs Release, and Your First `gdb` Session

1. Create `crash.cpp` from section 1.9.
2. Build and run both versions:
   ```bash
   g++ -std=c++17 -g -O0       crash.cpp -o crash_dbg && ./crash_dbg
   g++ -std=c++17 -O2 -DNDEBUG crash.cpp -o crash_rel && ./crash_rel
   ```
   Compare the messages.
3. Now find the crash with `gdb`. Build with debug info but without asserts:
   ```bash
   g++ -std=c++17 -g -O0 -DNDEBUG crash.cpp -o crash_gdb
   gdb ./crash_gdb
   ```
   Inside gdb:
   ```
   (gdb) run
   Program received signal SIGSEGV, Segmentation fault.
   0x000055555555519e in average (data=0x0, n=4) at crash.cpp:9
   9	        sum += data[i];
   (gdb) bt
   #0  average (data=0x0, n=4) at crash.cpp:9
   #1  main () at crash.cpp:19
   (gdb) print data
   $1 = (const float *) 0x0
   (gdb) print i
   $2 = 0
   (gdb) quit
   ```

   In four commands you know the **function** (`average`), the **line** (9), the **caller** (`main`, line 19) and the **cause** (`data` is null).

| gdb command | Short | Purpose |
|---|---|---|
| `run` | `r` | Start the program |
| `bt` (backtrace) | | Show the call stack |
| `break file:line` | `b` | Pause at a line |
| `next` | `n` | Run the next line (step over calls) |
| `step` | `s` | Step into a function call |
| `print expr` | `p` | Show a value |
| `continue` | `c` | Resume until the next breakpoint |
| `frame N` | `f` | Switch to stack frame N |
| `quit` | `q` | Exit |

4. Try it with a breakpoint: `break average`, `run`, then `next` several times while running `print sum`.

> `cuda-gdb` uses the same commands, plus extras for switching between GPU threads and blocks.

### Lab 7 — A Minimal Makefile

Typing long commands gets old. Create `Makefile` (indent recipe lines with a **tab**, not spaces):

```makefile
CXX      := g++
CXXFLAGS := -std=c++17 -Wall -Wextra

debug:   CXXFLAGS += -g -O0
debug:   vec_add_app

release: CXXFLAGS += -O3 -march=native -DNDEBUG
release: vec_add_app

vec_add_app: main.o vec_add.o
	$(CXX) $(CXXFLAGS) $^ -o $@

%.o: %.cpp vec_add.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f *.o vec_add_app
```

```bash
make release && ./vec_add_app
touch vec_add.cpp      # pretend you edited it
make release           # watch: only vec_add.o is rebuilt, then re-linked
```

**Expected (second `make`):**
```
g++ -std=c++17 -Wall -Wextra -O3 -march=native -DNDEBUG -c vec_add.cpp -o vec_add.o
g++ -std=c++17 -Wall -Wextra -O3 -march=native -DNDEBUG main.o vec_add.o -o vec_add_app
```

`main.cpp` wasn't recompiled. That's separate compilation paying off. (Run `make clean` before switching between `debug` and `release`. Chapter 10 covers Makefiles and CMake properly.)

---

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| Forgetting to link a `.o` or library | `undefined reference` | Add the file or the `-l` flag |
| Function body in a header | `multiple definition` | Move it to a `.cpp`, or mark it `inline` |
| Declaration doesn't match definition | `undefined reference` even though the function "exists" | Make parameter types identical (check with `nm`) |
| Compiling without warnings | Silent bugs | Always use `-Wall -Wextra` |
| Benchmarking a `-O0` build | Misleading, slow numbers | Benchmark with `-O2`/`-O3` |
| Debugging a `-O3` build | "value optimized out", jumpy stepping | Debug with `-g -O0` |
| Relying on `assert` for real input checking | Checks vanish in release | Use `assert` for programmer errors, real `if` checks for user input |
| Mixing `-O0` and `-O3` object files from old builds | Confusing behavior | `make clean` when changing flags |

---

## Exercises

**Easy**
1. Write a program with `#define N 1000` and a loop that sums `1..N`. Use `-E` to confirm `N` was replaced. Then pass `-DN=5000` on the command line, guarded with `#ifndef N`, so you can change N without editing the file.
2. Compile any program with `-O0` and `-O2` and use `wc -l` on the two `.s` files. Which is shorter? Why might optimized code be *shorter*?
3. Use `nm -C` on the Lab 2 `app` executable. Can you still find `vec_add` and `main`? What happened to the `U` for `vec_add`?

**Medium**
4. Add a second function `vec_scale(float* x, float s, size_t n)` in a new pair `vec_scale.h` / `vec_scale.cpp`. Call it from `main`. Update the Makefile so editing `vec_scale.cpp` rebuilds only that file.
5. Write `dot.cpp` with a dot-product loop. Use `-fopt-info-vec-optimized` with `-O3`. Is it vectorized? Try adding `-ffast-math` and compare. (Chapter 24 explains why floating-point reductions need this.)
6. Create a deliberate signature mismatch (Lab 3b) and explain it using the mangled names from `nm` (without `-C`).

**Challenging**
7. Measure the time of `vec_add` for sizes 1K, 10K, 100K, 1M, 10M, 100M floats (use more reps for small sizes). Compute GB/s for each. Where does performance drop and why? (Preview of caches, Chapter 21.)
8. Use `g++ -v hello.cpp` (verbose) to see the actual sub-programs `g++` runs. Identify the preprocessor/compiler (`cc1plus`), the assembler (`as`) and the linker (`collect2`/`ld`). Compare this to the `nvcc` pipeline diagram in section 1.10.

---

## Quiz

1. What are the four stages of building a C++ program, in order?
2. Which flag stops `g++` after preprocessing? After compilation to assembly? After creating an object file?
3. What is a translation unit?
4. In `nm` output, what do `T` and `U` mean?
5. `undefined reference to 'foo()'`: compiler error or linker error? Name two possible causes.
6. Why does `#pragma once` *not* prevent "multiple definition" errors between two `.cpp` files?
7. What does `-DNDEBUG` do to `assert()`?
8. Why should you benchmark with `-O2`/`-O3` but debug with `-O0`?
9. What does `vaddps` with `ymm` registers tell you about the compiled loop?
10. In CUDA, what are PTX and SASS?
11. What `nvcc` flag adds device debug info, and why shouldn't you profile with it?
12. How do you pass `-Wall` to the host compiler through `nvcc`?

<details>
<summary><b>Answers</b></summary>

1. Preprocess → compile → assemble → link.
2. `-E`, `-S`, `-c`.
3. One `.cpp` file after preprocessing: the source plus everything it `#include`d. The compiler processes one translation unit at a time.
4. `T` = defined (provided) in this object's code section. `U` = undefined (needed from elsewhere).
5. Linker error. Causes: the defining `.o` or library wasn't linked; the declaration and definition signatures don't match; the function was declared but never defined.
6. `#pragma once` stops a header being included twice *within one translation unit*. Each `.cpp` is a separate translation unit, so each gets its own copy of the definition, and the linker sees two.
7. It removes every `assert()`, so it generates no code.
8. Optimized code is what you'll actually run, so it's the only meaningful thing to time. At `-O0` the debugger can map every line and variable; optimization reorders and removes code, which confuses debugging.
9. The loop was vectorized with 256-bit AVX instructions, processing 8 floats per instruction (SIMD).
10. PTX = a portable, virtual GPU assembly language. SASS = the real machine code for a specific GPU architecture. `ptxas` turns PTX into SASS.
11. `-G`. It disables most device optimizations, so kernels run much slower and profiles are meaningless. Use `-lineinfo` for profiling.
12. `-Xcompiler -Wall` (comma-separate multiple flags: `-Xcompiler -Wall,-Wextra`).

</details>

---

## Cheat Sheet

```bash
# ── The four stages ─────────────────────────────────────────
g++ -E file.cpp -o file.ii     # preprocess only
g++ -S file.cpp -o file.s      # → assembly
g++ -c file.cpp -o file.o      # → object file
g++ a.o b.o -o app             # link

# ── Everyday builds ─────────────────────────────────────────
g++ -std=c++17 -Wall -Wextra -g -O0 *.cpp -o app                    # debug
g++ -std=c++17 -Wall -Wextra -O3 -march=native -DNDEBUG *.cpp -o app  # release

# ── Inspecting ──────────────────────────────────────────────
nm -C file.o                   # symbols: T = provided, U = needed
file app                       # what kind of binary
g++ -v file.cpp                # show every sub-command
g++ -O3 -fopt-info-vec-optimized -c f.cpp   # what got vectorized

# ── Debugging ───────────────────────────────────────────────
gdb ./app   →  run | bt | break f.cpp:10 | next | step | print x | continue | quit

# ── CUDA equivalents ────────────────────────────────────────
nvcc -std=c++17 -O3 -arch=sm_86 -lineinfo -Xcompiler -Wall app.cu -o app
nvcc --dryrun app.cu           # show the pipeline
nvcc -keep app.cu              # keep .ptx, .cubin, etc.
nvcc -ptx app.cu               # stop at PTX
cuobjdump -sass app            # view GPU machine code
nvcc -G ...                    # device debug (slow!)
```

| Error says… | Stage | Look at… |
|---|---|---|
| `error: ... at file.cpp:LINE` | Compiler | Your source code at that line |
| `undefined reference` / `multiple definition` / `ld returned 1` | Linker | Which files and libraries you're linking; headers |
| `Segmentation fault` / `Aborted` | Runtime | `gdb` → `bt` |

---

**Next:** Chapter 2 — Types and Data Representation
