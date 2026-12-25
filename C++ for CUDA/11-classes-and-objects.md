# Chapter 11: Classes and Objects

> **Part 2 — Modern C++ for CUDA Host and Device Code** · Prerequisites: Chapters 1–10 · Estimated time: 5–7 hours
> Part 2 begins here. So far our data and the functions that work on it have lived apart: a `struct Matrix` and a set of `mat::` functions. Classes join them, and let a type protect its own rules. This chapter covers what CUDA code needs from classes: encapsulation, constructors and destructors, `const` correctness, static members, and why GPU code prefers composition to inheritance. The lab builds the pattern you'll meet in every serious CUDA codebase: an **owning class** on the host and a **lightweight view** passed to kernels.

---

## Learning Objectives

By the end of this chapter you will be able to:

1. Explain what a class adds over a plain struct, and the one real difference between `class` and `struct`
2. Use `public` and `private` to protect a type's **invariants**
3. Write member functions, define them inside or outside the class, and explain the hidden `this` pointer
4. Write `const` member functions, overload on `const`, and use `mutable` correctly
5. Write default, parameterized, delegating and `explicit` constructors with member initializer lists, and predict initialization order
6. Predict exactly when constructors and destructors run, for locals, statics, globals, heap objects, arrays and returned objects
7. Use static data members and static member functions
8. Use inheritance and virtual functions, and measure what they cost
9. Explain why GPU code favors composition, tagged data and templates over virtual functions
10. Build a `Matrix` class with `operator()(r, c)`, plus a trivially copyable `MatrixView` for kernels
11. Mark member functions `__host__ __device__` so one type works on both the CPU and the GPU

---

## 11.1 From Struct to Class

Chapter 8's structs were bags of public data. That works until the members have to agree with each other. Here a struct stores a launch configuration, where `blocks` must always equal `ceil(n / threads)`:

```cpp
// launch_config.cpp — a class protects an invariant that a struct can't
#include <cstdio>
#include <cstdlib>

// ── The struct version: anyone can put it in a nonsense state ───────
struct LaunchConfigStruct {
    int n;          // number of elements
    int threads;    // threads per block: must be 1..1024 and a multiple of 32
    int blocks;     // must equal ceil(n / threads)
};

// ── The class version: the constructor establishes the rules, and
//    private data means nobody can break them afterwards ───────────
class LaunchConfig {
public:                                   // the interface: anyone may call these
    LaunchConfig(int n, int threads) {
        if (n < 0 || threads < 32 || threads > 1024 || threads % 32 != 0) {
            std::fprintf(stderr, "invalid config: n=%d threads=%d\n", n, threads);
            std::exit(EXIT_FAILURE);      // Chapter 20 replaces this with exceptions
        }
        n_ = n;
        threads_ = threads;
        blocks_ = (n + threads - 1) / threads;   // derived, so it can never be stale
    }

    int n() const       { return n_; }    // read-only access ("getters")
    int threads() const { return threads_; }
    int blocks() const  { return blocks_; }
    int total_threads() const { return blocks_ * threads_; }
    int idle_threads() const  { return total_threads() - n_; }

    void resize(int n) {                  // changes go through a function that keeps
        n_ = n;                           // blocks_ consistent with n_
        blocks_ = (n + threads_ - 1) / threads_;
    }

private:                                  // the implementation: only member functions see these
    int n_ = 0;
    int threads_ = 0;
    int blocks_ = 0;
};

int main() {
    LaunchConfigStruct s{1000, 256, 4};
    s.n = 5000;                           // compiles... and blocks is now wrong (should be 20)
    std::printf("struct: n=%d threads=%d blocks=%d  ← stale\n", s.n, s.threads, s.blocks);

    LaunchConfig cfg(1000, 256);
    std::printf("class:  n=%d threads=%d blocks=%d idle=%d\n",
                cfg.n(), cfg.threads(), cfg.blocks(), cfg.idle_threads());
    cfg.resize(5000);
    std::printf("class:  n=%d threads=%d blocks=%d idle=%d\n",
                cfg.n(), cfg.threads(), cfg.blocks(), cfg.idle_threads());

#ifdef TRY_PRIVATE
    cfg.blocks_ = 3;                      // error: 'int LaunchConfig::blocks_' is private
#endif
#ifdef TRY_BAD
    LaunchConfig bad(1000, 100);          // rejected at run time by the constructor
#endif
    std::printf("sizeof(LaunchConfigStruct)=%zu sizeof(LaunchConfig)=%zu\n",
                sizeof(LaunchConfigStruct), sizeof(LaunchConfig));
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 launch_config.cpp -o launch_config && ./launch_config
```
```
struct: n=5000 threads=256 blocks=4  ← stale
class:  n=1000 threads=256 blocks=4 idle=24
class:  n=5000 threads=256 blocks=20 idle=120
sizeof(LaunchConfigStruct)=12 sizeof(LaunchConfig)=12
```

With the struct, one assignment left `blocks` stale. A kernel launched with it would process only the first 1024 of 5000 elements, silently. The class prevents that:

- An **invariant** is a rule that must always hold for a valid object: "threads is a multiple of 32 between 32 and 1024, and blocks = ceil(n / threads)".
- The **constructor** establishes the invariant when the object is created. An invalid request (`LaunchConfig bad(1000, 100)`) is rejected immediately:
  ```
  invalid config: n=1000 threads=100
  ```
- **Private** data means the only way to change the object is through member functions such as `resize()`, which keep the invariant.
- **The class costs nothing at runtime**: both are 12 bytes, and the getters compile to plain loads.

### `class` vs `struct`

In C++, `class` and `struct` are the same thing with **one** difference: default access.

| | `struct` | `class` |
|---|---|---|
| Default member access | `public` | `private` |
| Default inheritance | `public` | `private` |
| Everything else (constructors, member functions, templates, ...) | Identical | Identical |

The common convention, used throughout this course and by most CUDA codebases: use **`struct`** for passive data with no invariants (`float4`, `MatrixView`, kernel parameter packs), and **`class`** for types that protect invariants or own resources (`Matrix`, `DeviceBuffer`).

---

## 11.2 Access Specifiers and Encapsulation

| Specifier | Accessible from |
|---|---|
| `public:` | Anywhere |
| `private:` | Member functions (and friends) of this class only |
| `protected:` | This class and classes derived from it (section 11.8) |

A specifier applies to every member after it, until the next one. Trying to touch private data is a **compile-time** error. It costs nothing at runtime:

```bash
g++ -std=c++17 -DTRY_PRIVATE launch_config.cpp
```
```
launch_config.cpp:56:9: error: 'int LaunchConfig::blocks_' is private within this context
launch_config.cpp:40:9: note: declared private here
launch_config.cpp:56:9: note: field 'int LaunchConfig::blocks_' can be accessed via 'int LaunchConfig::blocks() const'
```

GCC even points you to the public getter.

Conventions worth adopting:

- Put the `public` interface first. Readers care about what they can call, not how it works.
- Mark private data members with a trailing underscore (`n_`, `blocks_`) so members and locals can't be confused. Other projects use `m_n` or `mN`. Pick one style.
- Make data private as soon as members depend on each other. Plain independent data can stay public in a `struct`.

> 🎯 **CUDA alert:** Access control is purely a compile-time check, so it works identically in device code and adds no cost on the GPU. The class's memory layout doesn't depend on `public`/`private` either (as long as all data members have the same access), so the Chapter 8 layout rules still apply.

---

## 11.3 Member Functions and `this`

A member function is declared inside the class. It can be **defined inside** the class (implicitly `inline`, good for short functions) or **outside**, using the `ClassName::` prefix:

```cpp
// this_demo.cpp — a member function is a function with a hidden pointer parameter
#include <cstdio>

struct Vec3 {
    float x, y, z;

    float dot(const Vec3& o) const;       // declared here, defined below the class
    void scale(float s) {
        this->x *= s;                     // explicit this-> is allowed, rarely needed
        y *= s;
        z *= s;
    }
    const Vec3* address() const { return this; }
};

// Out-of-class definition: ClassName::member
float Vec3::dot(const Vec3& o) const {
    return x * o.x + y * o.y + z * o.z;   // x means this->x
}

// What the compiler effectively turns dot() into:
float dot_free(const Vec3* self, const Vec3& o) {
    return self->x * o.x + self->y * o.y + self->z * o.z;
}

int main() {
    Vec3 a{1, 2, 3}, b{4, 5, 6};
    std::printf("a.dot(b) = %.1f, dot_free(&a, b) = %.1f\n", a.dot(b), dot_free(&a, b));
    std::printf("&a = %p, a.address() = %p, &b = %p, b.address() = %p\n",
                (void*)&a, (void*)a.address(), (void*)&b, (void*)b.address());
    a.scale(2);
    std::printf("after a.scale(2): (%.1f, %.1f, %.1f)\n", a.x, a.y, a.z);
    std::printf("sizeof(Vec3) = %zu: member functions take no space in the object\n", sizeof(Vec3));
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 this_demo.cpp -o this_demo && ./this_demo
```
```
a.dot(b) = 32.0, dot_free(&a, b) = 32.0
&a = 0x7ffebc81d598, a.address() = 0x7ffebc81d598, &b = 0x7ffebc81d5a8, b.address() = 0x7ffebc81d5a8
after a.scale(2): (2.0, 4.0, 6.0)
sizeof(Vec3) = 12: member functions take no space in the object
```

Every non-static member function receives a hidden parameter, **`this`**: a pointer to the object it was called on. Inside `a.dot(b)`, `this == &a`, and a bare `x` means `this->x`. The compiler generates **identical machine code** for the member function and for a free function taking an explicit pointer:

```bash
g++ -std=c++17 -O2 -S -masm=intel this_demo.cpp -o this_demo.s
```
```asm
_ZNK4Vec33dotERKS_:                    ; Vec3::dot(const Vec3&) const
    movss   xmm0, DWORD PTR [rdi]      ; rdi = this     → this->x
    movss   xmm1, DWORD PTR 4[rdi]     ;                → this->y
    mulss   xmm0, DWORD PTR [rsi]      ; rsi = &o       → * o.x
    mulss   xmm1, DWORD PTR 4[rsi]
    addss   xmm0, xmm1
    movss   xmm1, DWORD PTR 8[rdi]
    mulss   xmm1, DWORD PTR 8[rsi]
    addss   xmm0, xmm1
    ret
_Z8dot_freePK4Vec3RS0_:                ; dot_free(const Vec3*, const Vec3&): the same instructions
    ...
```

`this` arrives in register `rdi`, exactly where the first argument of a free function goes. The `K` in the mangled name `_ZNK4Vec3...` records that the function is `const` (next section).

Two takeaways: **member functions are free** (no per-object storage, no call overhead beyond a normal function), and **objects contain only their data members**.

> 🎯 **CUDA alert:** Member functions work in device code exactly the same way. `this` is just a pointer into whichever memory space the object lives in: registers or local memory for a kernel's local objects, global memory for objects in a `cudaMalloc`'d array, shared memory for `__shared__` objects. A member function needs `__host__ __device__` (or `__device__`) to be callable from a kernel (section 11.11).

---

## 11.4 `const` Member Functions

A `const` after the parameter list promises the function won't modify the object. Inside it, `this` is a pointer to `const`:

```cpp
// const_members.cpp — const member functions and const objects
#include <cstdio>
#include <vector>

class Signal {
public:
    explicit Signal(int n) : samples_(n, 0.0f) {}

    int size() const { return static_cast<int>(samples_.size()); }   // promises not to modify

    // Two overloads, chosen by the constness of the object:
    float& at(int i)       { ++writes_; return samples_[i]; }   // non-const object: writable
    float  at(int i) const { return samples_[i]; }              // const object: read-only copy

    float sum() const {
        float s = 0;
        for (float v : samples_) s += v;
        ++sum_calls_;                       // allowed: sum_calls_ is mutable
        return s;
    }

    void clear() { for (float& v : samples_) v = 0; }   // NOT const: modifies the object

    int writes() const { return writes_; }
    int sum_calls() const { return sum_calls_; }

private:
    std::vector<float> samples_;
    int writes_ = 0;
    mutable int sum_calls_ = 0;             // bookkeeping that doesn't change the "value"
};

// Functions that only read take a const reference (Chapter 4)...
float average(const Signal& s) {
    return s.sum() / s.size();              // ...so they may only call const members
#ifdef TRY_NONCONST
    s.clear();   // error: passing 'const Signal' as 'this' argument discards qualifiers
#endif
}

int main() {
    Signal s(4);
    for (int i = 0; i < s.size(); ++i) s.at(i) = 1.5f * i;   // non-const at(): returns float&
    const Signal& view = s;
    std::printf("view.at(3) = %.1f (const at() returns a copy)\n", view.at(3));
#ifdef TRY_WRITE_CONST
    view.at(0) = 9;   // error: lvalue required as left operand of assignment
#endif
    float avg = average(s);     // call first: argument evaluation order is unspecified
    std::printf("average = %.2f, writes = %d, sum() called %d time(s)\n",
                avg, s.writes(), s.sum_calls());
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 const_members.cpp -o const_members && ./const_members
```
```
view.at(3) = 4.5 (const at() returns a copy)
average = 2.25, writes = 4, sum() called 1 time(s)
```

The two `#ifdef` blocks show what `const` prevents:

```
const_members.cpp:37:12: error: passing 'const Signal' as 'this' argument discards qualifiers [-fpermissive]
const_members.cpp:47:12: error: lvalue required as left operand of assignment
```

Rules:

1. **Mark every member function that doesn't modify the object `const`.** Otherwise it can't be called on const objects or through `const&` parameters, which is how well-written code passes objects (Chapter 4).
2. **Overload on `const`** when access should depend on the object's constness. `at()` returns a writable `float&` for non-const objects and a read-only value (or `const float&`) for const ones. The compiler picks the overload from the object's type.
3. **`mutable`** lets a `const` function modify a member that isn't part of the object's logical value: caches, counters, statistics. Use it rarely.

(The order-of-evaluation comment in `main` is a real trap. In `printf("%f %d", average(s), s.sum_calls())`, the arguments may be evaluated in any order. GCC evaluated `sum_calls()` first and printed 0. Call side-effecting functions before the `printf`.)

> 🎯 **CUDA alert:** `const` matters even more for kernels. Inputs declared `const float* __restrict__` tell the compiler the data is read-only and unaliased, which lets it use the read-only data cache (Chapter 5). A view class whose accessor is `const` lets you pass inputs as `const` views, and the compiler stops you from accidentally writing to an input matrix inside a kernel.

---

## 11.5 Constructors

A constructor has the class's name and no return type. It runs whenever an object is created:

```cpp
// constructors.cpp — every way an object gets its initial value
#include <cstdio>

class Image {
public:
    // 1) Default constructor: no arguments
    Image() : Image(0, 0, 1) {}                 // delegating: reuse the main constructor

    // 2) Parameterized constructor with a MEMBER INITIALIZER LIST
    Image(int width, int height, int channels)
        : width_(width),                        // members are initialized here, before the body
          height_(height),
          channels_(channels),
          pitch_(width * channels) {            // may use members declared EARLIER
        std::printf("  Image(%d, %d, %d)\n", width, height, channels);
    }

    // 3) A single-argument constructor marked explicit: no silent conversions
    explicit Image(int square_size) : Image(square_size, square_size, 1) {}

    int pixels() const { return width_ * height_; }
    void describe(const char* name) const {
        std::printf("  %-6s %dx%dx%d pitch=%d tag=%d\n", name, width_, height_, channels_, pitch_, tag_);
    }

private:
    int width_;
    int height_;
    int channels_;
    int pitch_;          // bytes per row: depends on width_ and channels_
    int tag_ = 7;        // default member initializer, used when a constructor doesn't set it
};

class Wrong {
public:
    Wrong(int w) : width_(w), pitch_(width_ * 4) {}   // looks fine, but see the declarations
    int pitch() const { return pitch_; }
private:
    int pitch_;          // declared FIRST → initialized FIRST, reading width_ before it's set
    int width_;
};

class Ordered {
public:
    Ordered(int w) : width_(w), pitch_(width_ * 4) {}   // declaration order: width_, then pitch_
    int pitch() const { return pitch_; }
private:
    int width_;
    int pitch_;
};

int total_pixels(const Image& img) { return img.pixels(); }

int main() {
    std::printf("constructing:\n");
    Image a;                      // default
    Image b(640, 480, 3);         // parameterized
    Image c{128, 128, 4};         // brace (uniform) initialization, same constructor
    Image d(32);                  // explicit single-argument constructor
    a.describe("a"); b.describe("b"); c.describe("c"); d.describe("d");

    // total_pixels(64);          // error with explicit: no implicit int → Image conversion
    std::printf("total_pixels(Image(64)) = %d\n", total_pixels(Image(64)));

    std::printf("Ordered(100).pitch() = %d, Wrong(100).pitch() = %d\n",
                Ordered(100).pitch(), Wrong(100).pitch());
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O0 constructors.cpp -o constructors && ./constructors
```
```
constructors.cpp:40:9: warning: 'Wrong::width_' will be initialized after [-Wreorder]
constructors.cpp:39:9: warning:   'int Wrong::pitch_' [-Wreorder]
constructors.cpp:36:5: warning:   when initialized here [-Wreorder]
constructors.cpp:36:38: warning: member 'Wrong::width_' is used uninitialized [-Wuninitialized]
constructing:
  Image(0, 0, 1)
  Image(640, 480, 3)
  Image(128, 128, 4)
  Image(32, 32, 1)
  a      0x0x1 pitch=0 tag=7
  b      640x480x3 pitch=1920 tag=7
  c      128x128x4 pitch=512 tag=7
  d      32x32x1 pitch=32 tag=7
  Image(64, 64, 1)
total_pixels(Image(64)) = 4096
Ordered(100).pitch() = 400, Wrong(100).pitch() = 256
```

At `-O2` the same program prints `Wrong(100).pitch() = 0`. The value is garbage, and it changes with the optimization level.

### The kinds of constructors

| Kind | Example | Notes |
|---|---|---|
| Default | `Image()` | Called by `Image a;` and `Image a{};`. Needed for arrays and containers of objects |
| Parameterized | `Image(int w, int h, int c)` | Called by `Image b(640, 480, 3)` or `Image c{128, 128, 4}` |
| Delegating | `Image() : Image(0, 0, 1) {}` | Reuses another constructor instead of duplicating its code |
| `explicit` single-argument | `explicit Image(int size)` | Prevents implicit conversion from `int` |
| `= default` | `Matrix() = default;` | "Generate the usual one": members use their default initializers |
| Copy / move | `Image(const Image&)`, `Image(Image&&)` | Generated automatically. The subject of Chapters 12–13 |

### Member initializer lists

`: width_(width), height_(height), ...` initializes members **before** the constructor body runs. Always prefer it to assigning in the body:

- `const` members, reference members, and members without a default constructor **can only** be initialized there.
- Assigning in the body first default-constructs the member and then assigns it: two steps instead of one, which is wasteful for non-trivial members like `std::vector`.

**Members are initialized in their declaration order, not the order you list them.** `Wrong` lists `width_` first, but `pitch_` is declared first, so `pitch_(width_ * 4)` reads an uninitialized `width_`. GCC warns twice (`-Wreorder`, `-Wuninitialized`), which is one more reason to compile with `-Wall -Wextra`. The fix (`Ordered`) is to declare members in dependency order and list them in the same order.

**Default member initializers** (`int tag_ = 7;`) give a member a value whenever a constructor doesn't mention it. Combined with `= default` constructors, they remove most constructor boilerplate.

### `explicit`

Without `explicit`, a single-argument constructor doubles as an **implicit conversion**, so `total_pixels(64)` would quietly build a 64×64 image from the integer. With `explicit`, that line is an error:

```
error: invalid initialization of reference of type 'const Image&' from expression of type 'int'
```

You have to write `Image(64)`. **Mark single-argument constructors `explicit`** unless the conversion is genuinely natural, such as a string from a `const char*`.

One more consequence: once you declare **any** constructor, the type is no longer an aggregate, so `Image{1, 2, 3}` calls your constructor instead of initializing members directly (Chapter 8), and the compiler no longer generates a default constructor unless you ask for one (`= default`).

> 🎯 **CUDA alert:** Constructors run on the side where the object is created. A local object in a kernel runs a `__device__` constructor on each thread. But `__shared__` variables **can't have non-empty constructors** (they're not constructed per launch), and `__device__` global variables can't use dynamic initialization. Types meant for those places should rely on trivial default construction plus explicit initialization code. Kernel arguments are copied **bytewise** to the GPU, so constructors and copy constructors don't run there. Keep kernel argument types trivially copyable (Chapter 8).

---

## 11.6 Destructors and Object Lifetime

A **destructor**, `~ClassName()`, runs automatically when an object's lifetime ends. It takes no arguments and returns nothing. The rules about *when* that happens are precise, and they are the foundation of RAII in Chapter 12:

```cpp
// lifetime.cpp — when constructors and destructors run
#include <cstdio>

class Tracer {
public:
    explicit Tracer(const char* name) : name_(name) {
        ++alive_;
        std::printf("+ %s (alive: %d)\n", name_, alive_);
    }
    ~Tracer() {                                   // destructor: no arguments, no return type
        --alive_;
        std::printf("- %s (alive: %d)\n", name_, alive_);
    }

private:
    const char* name_;
    static inline int alive_ = 0;                 // shared by all Tracers (section 11.7)
};

Tracer global("global");                          // constructed before main, destroyed after

Tracer make(const char* name) { return Tracer(name); }   // returned without a copy (Ch 4: RVO)

void work() {
    Tracer t("work-local");
    static Tracer once("static-local");           // constructed on first call, destroyed at exit
}

int main() {
    std::printf("main starts\n");
    Tracer a("a");
    {
        Tracer b("b");
        Tracer c("c");
        std::printf("  leaving inner scope\n");
    }                                             // c then b: REVERSE order of construction
    work();
    work();                                       // static-local is NOT constructed again
    Tracer* h = new Tracer("heap");               // lives until delete, regardless of scope
    Tracer arr[2] = {Tracer("arr0"), Tracer("arr1")};
    Tracer r = make("returned");
    delete h;
    std::printf("main ends\n");
}                                                 // r, arr[1], arr[0], a; then static-local, global
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 lifetime.cpp -o lifetime && ./lifetime
```
```
+ global (alive: 1)
main starts
+ a (alive: 2)
+ b (alive: 3)
+ c (alive: 4)
  leaving inner scope
- c (alive: 3)
- b (alive: 2)
+ work-local (alive: 3)
+ static-local (alive: 4)
- work-local (alive: 3)
+ work-local (alive: 4)
- work-local (alive: 3)
+ heap (alive: 4)
+ arr0 (alive: 5)
+ arr1 (alive: 6)
+ returned (alive: 7)
- heap (alive: 6)
main ends
- returned (alive: 5)
- arr1 (alive: 4)
- arr0 (alive: 3)
- a (alive: 2)
- static-local (alive: 1)
- global (alive: 0)
```

| Object | Constructed | Destroyed |
|---|---|---|
| Local (`a`, `b`, `c`) | When execution reaches its definition | At the end of its scope (`}`), in **reverse** order of construction |
| Function `static` local | The first time execution reaches it, only once | At program exit |
| Global | Before `main` starts | After `main` returns |
| Heap (`new`) | At `new` | At `delete`, and **never** if you forget |
| Array elements | In index order | In reverse index order |
| Returned object (`make`) | Inside the function, directly in the caller's variable (copy elision, Chapter 4) | When the caller's variable goes out of scope |

Reverse order matters: an object constructed later may depend on one constructed earlier, so it must be destroyed first. `c` may use `b`, never the other way round.

Notice that **`heap` was destroyed only because we wrote `delete h`**. Every other object cleaned up after itself automatically. Chapter 12 builds on exactly that observation: put the resource (heap memory, a file, a GPU buffer) inside an object whose destructor releases it, and leaks become impossible. That's **RAII**.

> 🎯 **CUDA alert:** This is why destructors matter so much for CUDA. A class whose destructor calls `cudaFree` releases device memory at the right moment, even on early returns and errors (Chapter 12's `DeviceBuffer`). One trap to remember: objects with **static or global** lifetime are destroyed after `main` returns, and by then the CUDA runtime may already have shut down. A global object whose destructor calls `cudaFree` can fail or crash at exit. Keep CUDA-owning objects local to `main` or to functions.

---

## 11.7 Static Members

A **static** member belongs to the class itself, not to any one object:

```cpp
// statics.cpp — members that belong to the class, not to an object
#include <cstdio>

class DeviceInfo {
public:
    // static constexpr: a compile-time constant shared by all objects
    static constexpr int kWarpSize = 32;
    static constexpr int kMaxThreadsPerBlock = 1024;

    explicit DeviceInfo(int sm_count) : sm_count_(sm_count) { ++instances_; }
    ~DeviceInfo() { --instances_; }

    int max_resident_warps() const { return sm_count_ * 64; }   // uses object data

    // static member function: no object, no `this`; can only touch static members
    static int instances() { return instances_; }
    static bool valid_block(int threads) {
        return threads > 0 && threads <= kMaxThreadsPerBlock && threads % kWarpSize == 0;
    }

private:
    int sm_count_;                       // one per object
    static inline int instances_ = 0;    // ONE for the whole program (C++17 inline: defined here)
};

int main() {
    std::printf("instances at start: %d\n", DeviceInfo::instances());   // no object needed
    std::printf("valid_block(256)=%d valid_block(100)=%d warp=%d\n",
                DeviceInfo::valid_block(256), DeviceInfo::valid_block(100), DeviceInfo::kWarpSize);
    DeviceInfo a(108), b(132);
    {
        DeviceInfo tmp(46);
        std::printf("instances inside scope: %d\n", DeviceInfo::instances());
    }
    std::printf("instances after scope: %d, a.max_resident_warps()=%d\n",
                DeviceInfo::instances(), a.max_resident_warps());
    std::printf("sizeof(DeviceInfo) = %zu (static members are not stored in objects)\n",
                sizeof(DeviceInfo));
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 statics.cpp -o statics && ./statics
```
```
instances at start: 0
valid_block(256)=1 valid_block(100)=0 warp=32
instances inside scope: 3
instances after scope: 2, a.max_resident_warps()=6912
sizeof(DeviceInfo) = 4 (static members are not stored in objects)
```

| Kind | Declaration | Use |
|---|---|---|
| Static constant | `static constexpr int kWarpSize = 32;` | Class-scoped constants: `DeviceInfo::kWarpSize` |
| Static data member | `static inline int instances_ = 0;` | One variable shared by all objects. Before C++17 (without `inline`) it had to be defined separately in exactly one `.cpp` file (Chapter 10's ODR) |
| Static member function | `static int instances();` | Called without an object: `DeviceInfo::instances()`. No `this`, so it can only use static members |

A static data member is really a global variable with a scoped name and access control, so the cautions about globals (Chapter 10) apply. Static constants and static functions are the most useful kinds. "Named constructors" like `Matrix::identity(n)` in the lab are static member functions.

> 🎯 **CUDA alert:** `static constexpr` members are fine in device code. They're compile-time constants, and you'll see them everywhere in CUTLASS-style code (`static constexpr int kTileM = 128;`). A non-constexpr **static data member**, however, lives in **host** memory. Device code can't use it (unless it's declared `__device__` or `__constant__`, which has restrictions). Kernels can't touch a host-side object counter, for example.

---

## 11.8 Inheritance and Virtual Functions

**Inheritance** creates a new class from an existing one: `struct Circle : Shape` means a `Circle` *is a* `Shape`, with everything `Shape` has plus its own members. With **virtual functions**, a call through a base pointer or reference runs the derived class's version, chosen at runtime: **dynamic dispatch**.

```cpp
// virtual_cost.cpp — what inheritance and virtual functions cost
#include <chrono>
#include <cstdio>
#include <memory>
#include <type_traits>
#include <vector>

// ── Inheritance with virtual functions ──────────────────────────────
struct Shape {
    virtual ~Shape() = default;                 // virtual destructor: required for polymorphic bases
    virtual float area() const = 0;             // pure virtual: Shape is abstract
};
struct Circle : Shape {
    float r;
    explicit Circle(float r_) : r(r_) {}
    float area() const override { return 3.14159265f * r * r; }
};
struct Square : Shape {
    float side;
    explicit Square(float s) : side(s) {}
    float area() const override { return side * side; }
};

// ── The same data without virtual functions ─────────────────────────
struct PlainCircle { float r; float area() const { return 3.14159265f * r * r; } };

// ── GPU-friendly alternative: a tag + switch, stored contiguously by value
struct TaggedShape {
    enum Kind : int { kCircle, kSquare } kind;
    float size;
    float area() const {
        switch (kind) {
            case kCircle: return 3.14159265f * size * size;
            case kSquare: return size * size;
        }
        return 0;
    }
};

template <class F>
double best_ms(F f, int reps = 5) {
    double best = 1e30;
    for (int i = 0; i < reps; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        f();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (ms < best) best = ms;
    }
    return best;
}

int main() {
    std::printf("sizeof(PlainCircle)=%zu  sizeof(Circle)=%zu  (hidden vtable pointer: +8, plus padding)\n",
                sizeof(PlainCircle), sizeof(Circle));
    std::printf("trivially copyable: PlainCircle=%d Circle=%d\n",
                std::is_trivially_copyable_v<PlainCircle>, std::is_trivially_copyable_v<Circle>);

    const int n = 10'000'000;
    std::vector<PlainCircle> plain(n);
    std::vector<TaggedShape> tagged(n);
    std::vector<std::unique_ptr<Shape>> shapes;        // polymorphism needs pointers
    shapes.reserve(n);
    for (int i = 0; i < n; ++i) {
        float r = 0.5f + (i % 100) * 0.01f;
        plain[i].r = r;
        tagged[i] = {i % 2 ? TaggedShape::kCircle : TaggedShape::kSquare, r};
        if (i % 2) shapes.push_back(std::make_unique<Circle>(r));
        else       shapes.push_back(std::make_unique<Square>(r));
    }

    volatile float sink;
    double t_plain = best_ms([&] { float s = 0; for (auto& c : plain) s += c.area(); sink = s; });
    double t_tag   = best_ms([&] { float s = 0; for (auto& t : tagged) s += t.area(); sink = s; });
    double t_virt  = best_ms([&] { float s = 0; for (auto& p : shapes) s += p->area(); sink = s; });
    (void)sink;
    std::printf("sum of areas over %d objects:\n", n);
    std::printf("  plain struct, one type   %7.2f ms\n", t_plain);
    std::printf("  tag + switch, by value   %7.2f ms (%.1fx)\n", t_tag, t_tag / t_plain);
    std::printf("  virtual, via pointers    %7.2f ms (%.1fx)\n", t_virt, t_virt / t_plain);

    // ── Object slicing: copying a Derived into a Base keeps only the Base part
    Circle c(2.0f);
    const Shape& ref = c;                       // reference: still a Circle
    std::printf("through a reference: area = %.2f\n", ref.area());
    // Shape copy = c;   // error: Shape is abstract. With a concrete base this would SLICE.
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 virtual_cost.cpp -o virtual_cost && ./virtual_cost
```
```
sizeof(PlainCircle)=4  sizeof(Circle)=16  (hidden vtable pointer: +8, plus padding)
trivially copyable: PlainCircle=1 Circle=0
sum of areas over 10000000 objects:
  plain struct, one type      9.63 ms
  tag + switch, by value     21.00 ms (2.2x)
  virtual, via pointers      54.69 ms (5.7x)
through a reference: area = 12.57
```

The vocabulary:

| Term | Meaning |
|---|---|
| `virtual` | This function may be overridden. Calls through a base pointer or reference are dispatched at runtime |
| `= 0` | **Pure virtual**: no implementation in the base. The class is **abstract** and can't be instantiated |
| `override` | "I intend to override a base virtual." The compiler errors if no matching virtual exists, which catches typos and signature mismatches. Always write it |
| `final` | No further overriding, or no further derivation |
| `virtual ~Base()` | Needed whenever objects are deleted through a base pointer (see below) |

**How it works:** every object of a class with virtual functions carries a hidden **vtable pointer** (8 bytes), pointing to a per-class table of function addresses. A virtual call loads the vtable pointer, loads the function address from the table, and makes an indirect call. That explains every number above:

- **Size:** `Circle` is 16 bytes for 4 bytes of data. That's 4× more memory traffic for the same information.
- **Not trivially copyable:** the vtable pointer is an address in *this process's* memory, so byte-copying the object to another address space (a GPU) produces a garbage pointer.
- **Speed:** the virtual loop is 5.7× slower. Part of that is the indirect call, which can't be inlined or vectorized. The rest is the **pointer chasing**: polymorphic objects must be held by pointer, so each object is a separate heap allocation scattered through memory instead of a contiguous array (Chapter 8's lesson again).
- **Tag + switch** keeps objects contiguous and by value. Its cost is a branch per element, about 2× here.

### Two classic inheritance bugs

**Slicing:** copying a derived object into a base *object* (not a pointer or reference) copies only the base part, and the derived data and behavior are lost. Our `Shape` is abstract, so the copy is a compile error, which is one good reason to make polymorphic bases abstract. Use references or pointers to work with polymorphic objects.

**Missing virtual destructor:**

```cpp
// nonvirtual_dtor.cpp — deleting a derived object through a base pointer
#include <cstdio>

struct Base {
    ~Base() { std::printf("~Base\n"); }        // NOT virtual
    int id = 0;
};

struct Buffered : Base {
    float* data;
    Buffered() : data(new float[1024]) {}
    ~Buffered() { delete[] data; std::printf("~Buffered (frees 4 KB)\n"); }
};

int main() {
    Base* p = new Buffered;
    delete p;                                  // UB: only ~Base runs, data leaks
}
```

```bash
g++ -std=c++17 -g -O0 nonvirtual_dtor.cpp -o nonvirtual_dtor && valgrind --leak-check=full ./nonvirtual_dtor
```
```
==310== Mismatched new/delete size value: 4
~Base
==310== 4,096 bytes in 1 blocks are definitely lost in loss record 1 of 1
```

Only `~Base` ran. `~Buffered` never ran, so its 4 KB leaked. AddressSanitizer reports it as `new-delete-type-mismatch`. **If a class has any virtual function, give it a virtual destructor**, or make the destructor `protected` so deleting through a base pointer isn't possible.

---

## 11.9 Composition vs Inheritance, and What GPUs Prefer

**Composition** means building a class *from* other objects: a `Matrix` **has a** `std::vector<float>`, a `GemmProblem` **has** three matrices and a `LaunchConfig`. **Inheritance** means a class **is a** kind of its base. The long-standing advice, "prefer composition over inheritance", applies doubly to GPU code:

| | Composition | Inheritance with virtual functions |
|---|---|---|
| Relationship | "has a" | "is a" |
| Object layout | Members stored inline, contiguous, by value | Hidden vtable pointer; usually heap-allocated and held via pointers |
| Trivially copyable (kernel arguments, `cudaMemcpy`) | Yes, if the members are | No |
| Calls | Direct, inlinable | Indirect, rarely inlinable |
| Works in SoA layouts | Yes | No (each object is separate) |
| Coupling | Low: depends on members' public interfaces | High: derived classes depend on base internals |

**Why GPU code avoids virtual functions:**

1. **Objects with virtual functions can't cross the host/device boundary.** The vtable pointer created on the host points to host code. CUDA forbids passing objects of classes with virtual functions to a `__global__` function. Such objects can only be used if they're **constructed in device code**.
2. **Indirect calls block inlining**, and inlining is how the GPU compiler keeps values in registers and removes function-call overhead. An un-inlined call in a kernel also forces registers to be saved to slow local memory.
3. **Divergence:** if threads in one warp call different overrides, the warp executes each target one after another (Chapter 3's branch divergence, but worse).
4. **Pointer chasing** destroys coalescing (Chapter 8).

**What CUDA code uses instead:**

- **Tag + switch** over data stored by value (the `TaggedShape` above): simple, contiguous, GPU-friendly. Sorting elements by tag even removes the divergence.
- **Separate arrays per type** (SoA by type): one kernel launch per shape type, so there's no branching at all.
- **Templates** (Chapters 16–17): choose the behavior at compile time, `template <class Op> __global__ void apply(Op op, ...)`. This is *static polymorphism*, and it's how Thrust, CUB and CUTLASS are built.
- **`std::variant` / `cuda::std::variant`**: a type-safe tagged union.

Inheritance *without* virtual functions is fine on the GPU (e.g. a base struct sharing common fields, or CRTP in Chapter 17). Virtual functions remain useful in **host** code for plugin-style designs, for example choosing between a CPU and a GPU backend at startup.

---

## 11.10 Lab Centerpiece: The `Matrix` Class and `MatrixView` ⭐

The curriculum lab asks for a `Matrix` class with dimensions, `operator()(r, c)` and `print()`. We'll build that, then add the piece that makes it CUDA-ready: a **view**.

- **`Matrix` owns** its storage, enforces its invariants (data size == rows × cols) and has a rich host-side interface. It holds a `std::vector<float>`, so copying and destruction are handled automatically. (Chapter 12 explains why that's the best kind of owner. It needs no destructor of its own.)
- **`MatrixView` doesn't own anything.** It's a pointer plus a shape, 16 bytes, trivially copyable, with `__host__ __device__` accessors. That's what you pass **by value** to kernels.

```cpp
// matrix_class.cpp — the Chapter 11 lab: an owning Matrix class plus a
// lightweight MatrixView that a (simulated) GPU kernel receives by value.
#include <cassert>
#include <cmath>
#include <cstdio>
#include <type_traits>
#include <vector>

// From Chapter 9: __host__ __device__ under nvcc, nothing under g++
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

// ── A non-owning view: pointer + shape. Cheap to copy, trivially copyable ──
struct MatrixView {
    float* data;
    int rows, cols;

    HD float& operator()(int r, int c) const { return data[r * cols + c]; }
    HD bool   contains(int r, int c) const { return r >= 0 && r < rows && c >= 0 && c < cols; }
};
static_assert(std::is_trivially_copyable_v<MatrixView>, "views must be kernel-argument safe");

// ── The owning class: manages storage, enforces its invariants ─────────────
class Matrix {
public:
    Matrix() = default;                                  // empty 0x0 matrix
    Matrix(int rows, int cols, float init = 0.0f)
        : rows_(rows), cols_(cols), data_(static_cast<std::size_t>(rows) * cols, init) {
        assert(rows >= 0 && cols >= 0);
    }

    static Matrix identity(int n) {                      // "named constructor"
        Matrix m(n, n);
        for (int i = 0; i < n; ++i) m(i, i) = 1.0f;
        return m;
    }

    int rows() const { return rows_; }
    int cols() const { return cols_; }
    int size() const { return rows_ * cols_; }

    // Element access: unchecked and fast (like operator[] on std::vector)
    float& operator()(int r, int c)       { return data_[index(r, c)]; }
    float  operator()(int r, int c) const { return data_[index(r, c)]; }

    // Checked access: asserts in debug builds
    float& at(int r, int c) {
        assert(r >= 0 && r < rows_ && c >= 0 && c < cols_ && "Matrix::at out of range");
        return (*this)(r, c);
    }

    float*       data()       { return data_.data(); }
    const float* data() const { return data_.data(); }

    MatrixView view() { return MatrixView{data_.data(), rows_, cols_}; }

    void fill_sequence(float start, float step) {
        for (int i = 0; i < size(); ++i) data_[i] = start + step * i;
    }

    void print(const char* name, int max = 6) const {
        std::printf("%s (%dx%d):\n", name, rows_, cols_);
        for (int r = 0; r < rows_ && r < max; ++r) {
            std::printf("  ");
            for (int c = 0; c < cols_ && c < max; ++c) std::printf("%8.1f", (*this)(r, c));
            std::printf(cols_ > max ? "  ...\n" : "\n");
        }
        if (rows_ > max) std::printf("  ...\n");
    }

    Matrix multiply(const Matrix& b) const {             // CPU reference implementation
        assert(cols_ == b.rows_);
        Matrix c(rows_, b.cols_);
        for (int i = 0; i < rows_; ++i)
            for (int k = 0; k < cols_; ++k) {            // i-k-j order: row-wise access (Ch 6)
                float a_ik = (*this)(i, k);
                for (int j = 0; j < b.cols_; ++j) c(i, j) += a_ik * b(k, j);
            }
        return c;
    }

private:
    int index(int r, int c) const { return r * cols_ + c; }   // private helper

    int rows_ = 0;
    int cols_ = 0;
    std::vector<float> data_;     // composition: a Matrix HAS a vector; the vector frees itself
};

// ── A simulated CUDA kernel: one "thread" per output element (Chapter 6 style) ──
struct Dim2 { int x, y; };

HD void matmul_thread(MatrixView a, MatrixView b, MatrixView c,
                      Dim2 block_idx, Dim2 block_dim, Dim2 thread_idx) {
    int col = block_idx.x * block_dim.x + thread_idx.x;
    int row = block_idx.y * block_dim.y + thread_idx.y;
    if (!c.contains(row, col)) return;                   // guard for partial blocks
    float sum = 0;
    for (int k = 0; k < a.cols; ++k) sum += a(row, k) * b(k, col);
    c(row, col) = sum;
}

void launch_matmul(MatrixView a, MatrixView b, MatrixView c) {   // views passed BY VALUE
    Dim2 block{16, 16};
    Dim2 grid{(c.cols + block.x - 1) / block.x, (c.rows + block.y - 1) / block.y};
    for (int by = 0; by < grid.y; ++by)
        for (int bx = 0; bx < grid.x; ++bx)
            for (int ty = 0; ty < block.y; ++ty)
                for (int tx = 0; tx < block.x; ++tx)
                    matmul_thread(a, b, c, {bx, by}, block, {tx, ty});
}

int main() {
    Matrix a(3, 4), b(4, 2);
    a.fill_sequence(1, 1);
    b.fill_sequence(0.5f, 0.5f);
    a.print("A");
    b.print("B");
    a.multiply(b).print("A * B (CPU reference)");

    Matrix i4 = Matrix::identity(4);
    Matrix ai = a.multiply(i4);
    std::printf("A * I == A ? %s\n", ai(2, 3) == a(2, 3) && ai(0, 0) == a(0, 0) ? "yes" : "no");

    // Larger problem through the simulated kernel, checked against the reference
    Matrix x(100, 70), y(70, 50), z(100, 50);
    x.fill_sequence(-1.0f, 0.001f);
    y.fill_sequence(0.5f, -0.0007f);
    launch_matmul(x.view(), y.view(), z.view());
    Matrix ref = x.multiply(y);
    float max_err = 0;
    for (int r = 0; r < z.rows(); ++r)
        for (int c = 0; c < z.cols(); ++c) max_err = std::fmax(max_err, std::fabs(z(r, c) - ref(r, c)));
    std::printf("simulated kernel 100x70 * 70x50: max |kernel - reference| = %g\n", max_err);

    std::printf("sizeof(Matrix)=%zu sizeof(MatrixView)=%zu, trivially copyable: Matrix=%d MatrixView=%d\n",
                sizeof(Matrix), sizeof(MatrixView),
                std::is_trivially_copyable_v<Matrix>, std::is_trivially_copyable_v<MatrixView>);

#ifdef TRY_OOB
    a.at(3, 0) = 1;     // rows are 0..2: assert fires in debug builds
#endif
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 matrix_class.cpp -o matrix_class && ./matrix_class
```
```
A (3x4):
       1.0     2.0     3.0     4.0
       5.0     6.0     7.0     8.0
       9.0    10.0    11.0    12.0
B (4x2):
       0.5     1.0
       1.5     2.0
       2.5     3.0
       3.5     4.0
A * B (CPU reference) (3x2):
      25.0    30.0
      57.0    70.0
      89.0   110.0
A * I == A ? yes
simulated kernel 100x70 * 70x50: max |kernel - reference| = 0
sizeof(Matrix)=32 sizeof(MatrixView)=16, trivially copyable: Matrix=0 MatrixView=1
```

Checked access catches mistakes in debug builds (`-DTRY_OOB`):

```
matrix_class: matrix_class.cpp:51: float& Matrix::at(int, int): Assertion `r >= 0 && r < rows_ && c >= 0 && c < cols_ && "Matrix::at out of range"' failed.
```

And the simulated `nvcc` pass from Chapter 9 shows the accessors becoming device-callable:

```bash
g++ -std=c++17 -E -P -D__CUDACC__ matrix_class.cpp | grep -A1 "float& operator()(int r, int c) const"
```
```cpp
    __host__ __device__ float& operator()(int r, int c) const { return data[r * cols + c]; }
    __host__ __device__ bool contains(int r, int c) const { return r >= 0 && r < rows && c >= 0 && c < cols; }
```

Design decisions worth studying:

| Decision | Why |
|---|---|
| `operator()(r, c)` instead of `operator[]` | Before C++23, `operator[]` takes exactly one argument. `m(r, c)` reads like math. (Operator overloading in general is Chapter 15) |
| Two `operator()` overloads (const and non-const) | Writable element for mutable matrices, read-only for const ones (11.4) |
| `operator()` unchecked, `at()` checked | Same convention as `std::vector`: the fast path stays fast, and the safe path is available |
| `index()` private | One place defines the layout. Switching to column-major or padded rows changes one line |
| `static Matrix identity(int)` | A named constructor: clearer than a constructor flag |
| `multiply` in i-k-j order | Row-wise inner loop: Chapter 6's cache lesson |
| `MatrixView` is a `struct` with public members | Passive data, no invariants to protect, must be trivially copyable |
| `static_assert(is_trivially_copyable_v<MatrixView>)` | Locks in the kernel-argument requirement at compile time |
| `contains()` guard in the kernel | Grids are rounded up, so threads past the edge must do nothing (Chapter 6) |

**The owning/view split is the single most important class design pattern in CUDA.** Real code looks like this:

```cpp
// Host side: owners manage memory (Chapter 12 builds DeviceMatrix)
DeviceMatrix A(M, K), B(K, N), C(M, N);
A.upload(host_a);  B.upload(host_b);
// Kernel side: views are copied into the kernel's parameters
matmul_kernel<<<grid, block>>>(A.view(), B.view(), C.view());
```

You'll recognize the pattern in libraries: Thrust's `device_vector` (owner) with raw pointers passed to kernels, PyTorch's `Tensor` (owner) with `PackedTensorAccessor` (view), CUTLASS's `HostTensor` with `TensorRef`/`TensorView`, and C++23's `std::mdspan` (a standard view type, also available as `cuda::std::mdspan`).

---

## 11.11 Classes on the GPU: `__host__ __device__` Members

Everything in this chapter carries over to CUDA, with these annotations and limits:

```cpp
struct Vec3 {
    float x, y, z;
    __host__ __device__ float dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    __host__ __device__ Vec3 scaled(float s) const { return {x * s, y * s, z * s}; }
};

__global__ void normalize(Vec3* v, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] = v[i].scaled(rsqrtf(v[i].dot(v[i])));   // member calls inline on the GPU
}
```

| Feature | On the GPU |
|---|---|
| Member functions | Need `__device__` or `__host__ __device__`. Without them, calling from a kernel is a compile error |
| Constructors / destructors | Allowed as `__device__`/`__host__ __device__`, and run per thread for local objects. Not for `__shared__` variables (no non-empty constructors) or dynamic initialization of `__device__` globals |
| `const` members, access control | Identical to the host |
| `static constexpr` members | Usable |
| Static data members | Host memory. Not usable from device code |
| Kernel arguments | Copied bytewise. Use trivially copyable types (views, parameter structs). Objects with virtual functions are not allowed |
| Virtual functions | Supported, but only for objects constructed in device code. Slow (indirect calls, no inlining, divergence). Usually avoided |
| `new`/`delete` in kernels | Possible, from a small device heap (Chapter 7). Slow; avoid |

One more practical rule: the `__host__ __device__` annotation must be on the **definition** that the device code sees, so member functions used in kernels are usually defined **inside the class in a header** (implicitly inline), not out-of-line in a `.cpp` file. With `-rdc=true` (Chapter 10), out-of-line `__device__` definitions in other `.cu` files also work.

---

## 11.12 CUDA Connection

| Chapter 11 concept | CUDA |
|---|---|
| Class invariants, private data | `LaunchConfig`-style helpers that compute `grid` from `n` and `block` correctly |
| `struct` vs `class` convention | `struct` for kernel parameter packs and views; `class` for owners (`DeviceBuffer`, `Stream`) |
| `this` pointer | Points into registers/local, global or shared memory, depending on where the object lives |
| `const` member functions | Read-only views. Combine with `const __restrict__` pointers for the read-only cache |
| Constructors | Run per thread for device locals. Not allowed (non-empty) for `__shared__` variables |
| Destructors / lifetime | The basis of `cudaFree`-in-destructor RAII (Chapter 12). Avoid global CUDA-owning objects |
| Static members | `static constexpr` tile sizes are common. Non-constexpr static data is host-only |
| Virtual functions | Possible on device, but objects can't be passed to kernels; slow and divergent. Prefer tags, SoA by type, templates |
| Composition | Kernel parameter structs composed of views and scalars |
| Owning class + view | `device_vector`/raw pointer, `Tensor`/`PackedTensorAccessor`, `HostTensor`/`TensorRef`, `mdspan` |
| `__host__ __device__` members | One type usable in CPU reference code and in kernels |

---

## Hands-On Labs

```bash
mkdir -p ~/cpp-for-cuda/ch11 && cd ~/cpp-for-cuda/ch11
```

Build with `g++ -std=c++17 -Wall -Wextra` unless noted.

### Lab 1 — Struct to Class

1. Run `launch_config.cpp`, including the `-DTRY_PRIVATE` and `-DTRY_BAD` builds.
2. Add `set_threads(int)`, which must re-validate and recompute `blocks_`. Make the validation a private helper used by both the constructor and `set_threads`.
3. Add a `const` member function `bool covers(int i) const` that returns whether global index `i` is handled by some thread (`i < total_threads()`), and `int global_index(int block, int thread) const`.
4. Convert Chapter 7's `FloatBuffer` (the growable buffer) into a class with private data and public `push_back`, `size`, `capacity` and `operator()`-style access. Keep a destructor that frees the memory. **Don't copy it yet**: Chapter 12 explains why copying it is a bug.

### Lab 2 — `this` and `const`

1. Run `this_demo.cpp`. Generate the assembly and confirm that `Vec3::dot` and `dot_free` are identical.
2. Add a member function that returns `*this` by reference (`Vec3& normalize()`), so calls can chain: `v.normalize().scale(2)`.
3. Remove `const` from `Vec3::dot` and try calling it through a `const Vec3&`. Read the error.
4. In `const_members.cpp`, add a `const` member function `float max() const` that caches its result in a `mutable` member. Invalidate the cache in every non-const function. Is it correct for `at()` (the non-const overload)?

### Lab 3 — Constructors

1. Run `constructors.cpp` at `-O0` and `-O2` and compare `Wrong(100).pitch()`.
2. Remove `explicit` and make `total_pixels(64)` compile. What does it do? Why is that surprising?
3. Add a `const int id_` member to `Image`. Which constructors must change? Why can't you assign it in the constructor body?
4. Give `Image` a constructor taking `std::initializer_list<int>` and see which constructor `Image c{128, 128, 4}` now calls. (Brace initialization prefers `initializer_list` constructors, a well-known surprise.)

### Lab 4 — Lifetime Tracing

1. Run `lifetime.cpp` and match every line of output to the table in 11.6.
2. Add a `std::vector<Tracer>` with `reserve(3)` and three `emplace_back` calls. Then remove the `reserve`. Why do extra constructor and destructor calls appear without it? (Hint: the vector grows and moves its elements, and you'll need a copy constructor that prints. Chapter 13 explains moves.)
3. Throw an exception out of an inner scope (`throw 1;` caught in `main`) and observe that destructors still run during stack unwinding. This is the guarantee RAII depends on.

### Lab 5 — Static Members

1. Run `statics.cpp`.
2. Add a static member function `DeviceInfo::from_name(const char* name)` that returns a `DeviceInfo` for "A100" (108 SMs), "H100" (132 SMs) or "RTX4090" (128 SMs).
3. Remove `inline` from `static inline int instances_` and split the class into `device_info.h` and `device_info.cpp` (Chapter 10). Where must the definition of `instances_` go now?

### Lab 6 — Virtual Functions vs Alternatives

1. Run `virtual_cost.cpp` a few times and record the three timings.
2. Add a fourth version: **SoA by type**, meaning one `std::vector<float>` of circle radii and one of square sides, with two simple loops. How does it compare with the others?
3. Shuffle the order of circles and squares in the tagged array randomly (instead of alternating). Does the tag + switch version get slower? Why? (Branch prediction, Chapter 3.) Then sort the array by kind and measure again.
4. Run `nonvirtual_dtor.cpp` under valgrind and ASan. Fix it by making `~Base` virtual and confirm both tools report nothing.

### Lab 7 — The Matrix Class ⭐

1. Build and run `matrix_class.cpp`, including the `-DTRY_OOB` build and an ASan build.
2. Add `Matrix transpose() const` and `Matrix add(const Matrix& b) const`, plus a `bool approx_equal(const Matrix& b, float tol) const`. Use them to verify (AB)ᵀ = BᵀAᵀ on random 50×40 and 40×30 matrices.
3. Add a `ConstMatrixView` (with a `const float*` and a `const` accessor) and a `Matrix::view() const` overload returning it. Change `matmul_thread` to take `ConstMatrixView a, ConstMatrixView b, MatrixView c`, and confirm that writing to `a` inside the kernel is now a compile error.
4. Add a `ld` (leading dimension, or row pitch) member to `MatrixView`, so a view can describe a **sub-matrix** of a larger matrix: `MatrixView block(int r0, int c0, int rows, int cols)`. Use it to compute one 16×16 tile of the product. This is the stepping stone to tiled kernels and to cuBLAS's `lda` parameters.
5. Time `Matrix::multiply` for 512×512 matrices against the simulated kernel. Which is faster on the CPU, and why? (Compare the access pattern of the kernel's inner `k` loop with the i-k-j reference.)

---

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| Public data in a type with invariants | Inconsistent objects, stale derived values | Private data, validating constructor, member functions that maintain the invariant |
| Missing `const` on non-modifying members | "discards qualifiers" errors when using `const&` | Mark every non-modifying member function `const` |
| Initializer list order ≠ declaration order | Members read before initialization; garbage that changes with `-O` | Declare in dependency order; heed `-Wreorder` |
| Assigning members in the constructor body | Can't initialize `const`/reference members; double work | Member initializer list |
| Non-`explicit` single-argument constructors | Surprising implicit conversions | `explicit` |
| Forgetting `delete` for `new`ed objects | Leaks; destructor never runs | Don't use raw `new`; use owners and RAII (Chapters 12, 14) |
| Global objects that call CUDA in their destructors | Errors or crashes at program exit | Keep CUDA-owning objects inside `main` or functions |
| Base class without a virtual destructor | Derived destructor skipped, leaks (`new-delete-type-mismatch`) | `virtual ~Base() = default;` |
| Missing `override` | A typo silently creates a new function instead of overriding | Always write `override` |
| Slicing | Derived data and behavior lost when copying into a base object | Pass polymorphic objects by reference or pointer; make bases abstract |
| Passing objects with virtual functions or STL members to kernels | Compile error, or garbage pointers on the device | Pass trivially copyable views and parameter structs |
| Class methods used in kernels without `__host__ __device__` | "calling a `__host__` function from a `__global__` function is not allowed" | Annotate (via an `HD` macro) and define in the header |

---

## Exercises

**Easy**
1. What is the only difference between `class` and `struct`?
2. Write a class `Timer` with `start()`, `stop()` and `double elapsed_ms() const`, using `std::chrono` internally. Which members should be `const`?
3. Why does `struct Vec3 { float x, y, z; float dot(const Vec3&) const; };` have `sizeof` 12, regardless of how many member functions you add?
4. In what order are the members of `class P { int a; int b; public: P() : b(1), a(b) {} };` initialized, and what is `a`?

**Medium**
5. Write a class `Histogram` with `explicit Histogram(int bins, float lo, float hi)`, `void add(float v)`, `int count(int bin) const`, `int total() const` and `void print() const`. Values outside `[lo, hi)` go into "underflow" and "overflow" counters. State its invariants.
6. Write a `StopWatchRegistry` with a static member function `report()` that prints the name and total time of every `ScopedTimer` object ever created. Each `ScopedTimer` measures from construction to destruction. (This is a preview of RAII-based profiling, Chapter 25.)
7. Rewrite `virtual_cost.cpp`'s shapes using `std::variant<Circle2, Square2>` (with non-virtual `Circle2`/`Square2` structs) and `std::visit`. Benchmark it against the other three versions.
8. Implement `class Image` that owns pixels in a `std::vector<uint8_t>` and provides `ImageView view()`, where `ImageView` is a trivially copyable struct with `__host__ __device__` `operator()(x, y, channel)` and a `pitch`. Write a simulated "kernel" that converts RGB to grayscale through the views.

**Challenging**
9. Design a `GemmProblem` class by **composition**: it holds three `Matrix` objects, a `LaunchConfig` (generalized to 2D), and a `verify()` member that compares the simulated kernel's result with `Matrix::multiply`. Then design the same thing with inheritance (`class GemmProblem : public Matrix`?) and write a paragraph on why it's worse.
10. Implement a small `StridedView` that supports row-major, column-major and transposed views of the same buffer through strides (`data[r * row_stride + c * col_stride]`). Show that `transpose()` can return a *view* in O(1) without copying, and measure what that does to the speed of `multiply` when one operand is a transposed view (Chapter 6's access patterns).

---

## Quiz

1. What does a class add over a struct of public data? Use the word "invariant".
2. What is the default access level in a `class`, and in a `struct`?
3. What is `this`, what is its type inside a `const` member function, and how is it passed at the machine level?
4. Why should every non-modifying member function be `const`?
5. Why prefer the member initializer list to assignment in the constructor body? Give two cases where the list is *required*.
6. In what order are members initialized, and what does `-Wreorder` warn about?
7. What does `explicit` prevent?
8. In what order are local objects destroyed? When are function-`static` locals constructed and destroyed?
9. What is a static data member, and how is a static member function different from a normal one?
10. What hidden member does a class with virtual functions get, and what are three consequences?
11. Why must a polymorphic base class have a virtual destructor?
12. Give three reasons GPU code avoids virtual functions, and three alternatives.
13. Explain the owning-class + view pattern and why the view is what you pass to a kernel.
14. What must you add to a member function so that a kernel can call it, and where should it be defined?

<details>
<summary><b>Answers</b></summary>

1. A class bundles data with the functions that operate on it, and can make the data private, so its invariants (rules that must always hold, like "blocks == ceil(n / threads)") are established by constructors and maintained by member functions. Outside code can't break them.
2. `class`: private. `struct`: public. That's the only difference.
3. A pointer to the object a member function was called on. In a `const` member function of `T`, it's `const T*`. At the machine level it's passed like a hidden first argument (in `rdi` on x86-64 Linux).
4. Only `const` member functions can be called on const objects and through `const&` parameters, the normal way to pass objects for reading. `const` also documents and enforces that the call doesn't modify the object.
5. The list initializes members directly instead of default-constructing and then assigning. It's required for `const` members, reference members, members without a default constructor (and base classes).
6. In declaration order in the class, regardless of the order in the initializer list. `-Wreorder` warns when the list's order differs, because a member initialized from another member may read it before it's initialized.
7. Implicit conversions through a single-argument constructor (e.g. an `int` silently becoming an `Image`).
8. In reverse order of construction, at the end of their scope. Function-`static` locals are constructed the first time execution reaches them and destroyed at program exit.
9. A variable shared by all objects of the class (one copy, not stored in objects). A static member function has no `this`. It's called without an object (`Class::f()`) and can access only static members.
10. A vtable pointer (8 bytes). Consequences: larger objects; not trivially copyable, so they can't be byte-copied to a GPU or passed to kernels; virtual calls are indirect and usually can't be inlined; objects are typically heap-allocated and accessed through pointers (poor locality).
11. Deleting a derived object through a base pointer calls only the base destructor if it isn't virtual. That's undefined behavior: the derived part isn't destroyed and its resources leak.
12. Reasons: objects with virtual functions can't be passed from host to kernels (the vtable pointer is a host address); indirect calls block inlining and cost registers; different overrides within a warp cause divergence; pointer-based storage breaks coalescing. Alternatives: tag + switch over by-value data, separate arrays (SoA) per type, templates (static polymorphism), `variant`.
13. The owning class (e.g. `Matrix`, later `DeviceMatrix`) manages memory and invariants on the host. Its destructor or members free resources, and it isn't trivially copyable. The view is a small trivially copyable struct (pointer + shape) with `__host__ __device__` accessors. Kernel arguments are copied bytewise, so only the view can be passed safely and cheaply. The owner stays on the host and keeps the memory alive.
14. `__host__ __device__` (or `__device__`), usually through an `HD` macro. Define it inside the class in a header (or another file only with `-rdc=true`), so the device compiler can see and inline the definition.

</details>

---

## Cheat Sheet

```cpp
class LaunchConfig {
public:                                         // interface first
    LaunchConfig(int n, int threads)            // constructor establishes the invariant
        : n_(n), threads_(threads),             // initializer list, in DECLARATION order
          blocks_((n + threads - 1) / threads) {}
    explicit LaunchConfig(int n) : LaunchConfig(n, 256) {}   // delegating + explicit
    LaunchConfig() = default;

    int blocks() const { return blocks_; }      // const: doesn't modify the object
    void resize(int n);                         // defined out of class: void LaunchConfig::resize(int n) { ... }

    static constexpr int kWarp = 32;            // class constant
    static int created() { return created_; }   // static member function: no `this`
    ~LaunchConfig() = default;                  // destructor: runs at end of lifetime

private:                                        // implementation
    int n_ = 0, threads_ = 256, blocks_ = 0;    // default member initializers
    static inline int created_ = 0;             // one per program (C++17)
    mutable int cache_hits_ = 0;                // modifiable in const functions
};

// Overload on const
float& operator()(int r, int c);
float  operator()(int r, int c) const;

// Polymorphism (host code)
struct Base { virtual ~Base() = default; virtual float f() const = 0; };
struct Derived final : Base { float f() const override { return 1; } };

// GPU-friendly: owning class + trivially copyable view
struct View { float* data; int rows, cols;
              HD float& operator()(int r, int c) const { return data[r * cols + c]; } };
static_assert(std::is_trivially_copyable_v<View>);
```

| Host (this chapter) | CUDA |
|---|---|
| Member functions | `__host__ __device__` members, defined in headers |
| `const` accessors | Read-only views + `const __restrict__` pointers |
| Constructors / destructors | Per-thread for device locals; none for `__shared__`. Destructors → RAII `cudaFree` (Ch 12) |
| `static constexpr` | Tile sizes and other compile-time parameters in kernels |
| Virtual functions | Device-constructed objects only; avoided. Use tags, SoA by type, templates |
| Composition | Kernel parameter structs built from views |
| `Matrix` + `MatrixView` | `DeviceMatrix` + view; `device_vector` + pointer; `Tensor` + accessor; `mdspan` |

---

**Next:** Chapter 12 — RAII and Resource Management ⭐
