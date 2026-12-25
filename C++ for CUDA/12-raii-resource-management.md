# Chapter 12: RAII and Resource Management ⭐

> **Part 2 — Modern C++ for CUDA Host and Device Code** · Prerequisites: Chapters 1–11 · Estimated time: 6–8 hours
> GPU programs juggle resources: device memory, pinned host memory, streams, events, library handles. Each one must be released exactly once, on every path, including errors. Chapter 7 did it by hand with `goto cleanup`. This chapter replaces all of that with one idea, **RAII**: put each resource inside an object whose destructor releases it. By the end you'll have a `HostBuffer<T>` and a `DeviceBuffer<T>` that make leaks and double frees structurally impossible, and you'll prove it with a leak-tracking fake GPU.

---

## Learning Objectives

By the end of this chapter you will be able to:

1. Explain why manual cleanup fails on early returns and exceptions, and measure the leaks
2. State the RAII principle and write RAII wrappers for C-style resources
3. Explain why the compiler-generated copy of a raw-pointer owner is a double free waiting to happen
4. Implement the **Rule of Three** (destructor, copy constructor, copy assignment) with deep copies and copy-and-swap
5. Forbid copying with `= delete`, and know how C++17 guaranteed copy elision still lets you return such objects
6. Apply the **Rule of Zero**, and know which special member functions the compiler generates and when
7. Describe the basic, strong and no-throw exception-safety guarantees, and why constructors and destructors need special care
8. Build `HostBuffer<T>`: an aligned, zeroed, non-copyable heap array with a deliberate `clone()`
9. Build `DeviceBuffer<T>`, `Stream` and `Event` wrappers around the CUDA API, and show they never leak, even when allocations fail or exceptions fly

We'll use `template <class T>` in a simple way so the buffers work for any element type. Chapter 16 explains templates properly. Here, read `HostBuffer<float>` as "a HostBuffer of floats".

---

## 12.1 The Problem: Manual Cleanup Doesn't Scale

Here is a function with one happy path and two other ways out:

```cpp
// leaky.cpp — manual cleanup breaks on every path you didn't think about
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

bool validate(const float* data, int n) {         // may throw, like real library code
    if (n > 1000) throw std::runtime_error("batch too large");
    return data[0] >= 0;
}

float process(int n, float first) {
    float* input  = new float[n];
    float* output = new float[n];
    input[0] = first;

    if (!validate(input, n)) {                    // path 2: early return
        std::printf("  invalid input, returning early\n");
        return -1.0f;                             //   ...forgot to delete[] both buffers
    }
    for (int i = 0; i < n; ++i) output[i] = input[0] * 2;
    float result = output[0];

    delete[] output;                              // path 1: the happy path cleans up
    delete[] input;
    return result;
}

int main() {
    std::printf("happy path: %.1f\n", process(100, 1.5f));
    std::printf("early return: %.1f\n", process(100, -1.0f));
    try {
        process(5000, 1.0f);                      // path 3: exception, cleanup skipped
    } catch (const std::exception& e) {
        std::printf("  caught: %s\n", e.what());
    }
}
```

```bash
g++ -std=c++17 -Wall -Wextra -g -O0 leaky.cpp -o leaky && ./leaky
valgrind --leak-check=full ./leaky
```
```
happy path: 3.0
  invalid input, returning early
early return: -1.0
  caught: batch too large
==152==     in use at exit: 40,800 bytes in 4 blocks
==152==   total heap usage: 10 allocs, 6 frees, 119,608 bytes allocated
==152==    definitely lost: 40,800 bytes in 4 blocks
```

Ten allocations, six frees. Only the happy path cleaned up:

- The **early return** skipped both `delete[]` calls (2 × 400 bytes).
- The **exception** thrown by `validate()` jumped straight out of `process()` (2 × 20,000 bytes). Nothing in `process()` even mentions exceptions, yet one passed through it.

Chapter 7's `goto cleanup` pattern fixes early returns but **not exceptions**, and every new resource or exit path is another chance to forget. In a CUDA program the leaked resource is GPU memory. A long-running training job or inference server that leaks a few megabytes per request eventually fails with `cudaErrorMemoryAllocation`.

---

## 12.2 RAII: Resource Acquisition Is Initialization

Chapter 11 showed that a local object's destructor runs **whenever** its scope ends, whether by falling off the end, `return`, `break`, or an exception unwinding the stack. RAII uses that guarantee:

> **Acquire a resource in a constructor. Release it in the destructor. Then the resource's lifetime equals the object's lifetime, and the compiler writes the cleanup on every path.**

An RAII wrapper for a C `FILE*`:

```cpp
// raii_basics.cpp — tie a resource to an object's lifetime
#include <cstdio>
#include <stdexcept>
#include <string>

// An RAII wrapper for a C FILE*: open in the constructor, close in the destructor
class File {
public:
    File(const char* path, const char* mode) : f_(std::fopen(path, mode)), path_(path) {
        if (!f_) throw std::runtime_error(std::string("cannot open ") + path);
        std::printf("  [open  %s]\n", path_);
    }
    ~File() {
        std::fclose(f_);                          // runs on EVERY exit path
        std::printf("  [close %s]\n", path_);
    }
    std::FILE* get() const { return f_; }

    File(const File&) = delete;                   // one FILE*, one owner (section 12.5)
    File& operator=(const File&) = delete;

private:
    std::FILE* f_;
    const char* path_;
};

int write_report(const char* path, int n) {
    File out(path, "w");                          // acquisition IS initialization
    std::fprintf(out.get(), "report with %d rows\n", n);
    if (n == 0) {
        std::printf("  nothing to write, returning early\n");
        return 0;                                 // file still closed
    }
    if (n < 0) throw std::invalid_argument("negative row count");   // file still closed
    for (int i = 0; i < n; ++i) std::fprintf(out.get(), "row %d\n", i);
    return n;
}                                                 // normal exit: file closed

int main() {
    std::printf("normal:\n");      write_report("/tmp/r1.txt", 3);
    std::printf("early return:\n"); write_report("/tmp/r2.txt", 0);
    std::printf("exception:\n");
    try { write_report("/tmp/r3.txt", -1); }
    catch (const std::exception& e) { std::printf("  caught: %s\n", e.what()); }
    std::printf("open failure:\n");
    try { write_report("/no/such/dir/r4.txt", 1); }
    catch (const std::exception& e) { std::printf("  caught: %s\n", e.what()); }
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 raii_basics.cpp -o raii_basics && ./raii_basics
```
```
normal:
  [open  /tmp/r1.txt]
  [close /tmp/r1.txt]
early return:
  [open  /tmp/r2.txt]
  nothing to write, returning early
  [close /tmp/r2.txt]
exception:
  [open  /tmp/r3.txt]
  [close /tmp/r3.txt]
  caught: negative row count
open failure:
  caught: cannot open /no/such/dir/r4.txt
```

Every successful open is matched by exactly one close, and `write_report` contains no cleanup code at all.

Look closely at the **open failure** case: no `[close]`. **If a constructor throws, the object never existed, so its destructor never runs.** That's correct here, since there is nothing to close. But it means a constructor must never leave a resource half-acquired when it throws. Section 12.7 returns to this.

The resources you'll wrap in GPU programming:

| Resource | Acquire | Release |
|---|---|---|
| Heap memory | `new[]`, `malloc` | `delete[]`, `free` |
| Device memory | `cudaMalloc` | `cudaFree` |
| Pinned host memory | `cudaMallocHost` | `cudaFreeHost` |
| Streams / events | `cudaStreamCreate` / `cudaEventCreate` | `cudaStreamDestroy` / `cudaEventDestroy` |
| Library handles | `cublasCreate`, `cudnnCreate` | `cublasDestroy`, `cudnnDestroy` |
| Files | `fopen` | `fclose` |
| Locks | `mutex.lock()` | `mutex.unlock()` (`std::lock_guard`, Chapter 22) |

---

## 12.3 The Trap: Copying a Raw-Pointer Owner

An RAII class that holds a raw pointer has a hidden problem. If you don't write a copy constructor, **the compiler generates one** that copies each member, including the pointer:

```cpp
// shallow.cpp — the compiler-generated copy of a raw-pointer owner
#include <cstdio>

class NaiveBuffer {
public:
    explicit NaiveBuffer(int n) : n_(n), data_(new float[n]()) {
        std::printf("  allocate %p\n", static_cast<void*>(data_));
    }
    ~NaiveBuffer() {
        std::printf("  free     %p\n", static_cast<void*>(data_));
        delete[] data_;
    }
    float& operator[](int i) { return data_[i]; }
    // No copy constructor or copy assignment written, so the compiler generates
    // them: they copy n_ and data_ member by member — the POINTER, not the floats.
private:
    int n_;
    float* data_;
};

void inspect(NaiveBuffer b) {         // pass BY VALUE: makes a copy
    std::printf("  inspect sees b[0] = %.1f\n", b[0]);
}                                     // the copy's destructor frees the shared array

int main() {
    NaiveBuffer a(4);
    a[0] = 1.5f;
    {
        NaiveBuffer b = a;            // copy constructor: b.data_ == a.data_
        b[0] = 99.0f;                 // writes through the SAME array
        std::printf("  after b[0] = 99: a[0] = %.1f\n", a[0]);
    }                                 // b destroyed: frees the array a still uses
    std::printf("  a[0] is now read from freed memory...\n");
    inspect(a);
}                                     // a destroyed: frees the same array again
```

```bash
g++ -std=c++17 -g -O0 shallow.cpp -o shallow && ./shallow
```
```
  allocate 0x563c58ff12b0
  after b[0] = 99: a[0] = 99.0
  free     0x563c58ff12b0
  a[0] is now read from freed memory...
  inspect sees b[0] = 7288761307875185262592.0
  free     0x563c58ff12b0
free(): double free detected in tcache 2
Aborted (core dumped)
```

```
 a ──┐                       b = a copies the POINTER:
     ├──► [ 1.5 | 0 | 0 | 0 ]       both objects own one array
 b ──┘
 b's destructor frees it → a dangles → the next owner to die frees it AGAIN
```

Three bugs from one missing function:

1. **Aliasing:** writing `b[0]` changed `a[0]`.
2. **Use-after-free:** after `b` died, `a` pointed at freed memory. `inspect` printed garbage.
3. **Double free:** the copy made for `inspect`'s by-value parameter freed the same block again, and glibc aborted. (Built with `-fsanitize=address`, ASan stops even earlier, at the first bad read: `heap-use-after-free ... in inspect(NaiveBuffer) shallow.cpp:22`.)

Every class that owns a resource through a raw handle has to decide what copying means. There are only three sensible answers:

| Answer | Implementation | Example |
|---|---|---|
| **Deep copy**: the copy gets its own resource | Rule of Three (12.4) | `std::vector`, `std::string` |
| **No copying**: exactly one owner | `= delete` (12.5) | `std::unique_ptr`, `DeviceBuffer`, `File` |
| **Shared ownership**: last owner releases | Reference counting | `std::shared_ptr` (Chapter 14) |

> 🎯 **CUDA alert:** A device pointer is just a number, so copying a struct that holds one copies the number. Chapter 8 showed this when sending structs to the GPU. On the host it's the same bug as above: two objects calling `cudaFree` on one pointer. The second call returns `cudaErrorInvalidValue` at best, and in a long program a double free can release memory that has since been handed to someone else.

---

## 12.4 The Rule of Three: Deep Copies

> **Rule of Three:** if a class needs a user-written **destructor**, **copy constructor** or **copy assignment operator**, it almost certainly needs all three.

The reasoning: a destructor that releases something means the class owns something, and then the generated member-by-member copies are wrong.

```cpp
// rule_of_three.cpp — a raw-pointer owner done right: deep copies
#include <algorithm>   // std::copy
#include <cstdio>
#include <utility>     // std::swap

class DeepBuffer {
public:
    explicit DeepBuffer(int n) : n_(n), data_(new float[n]()) { ++allocations; }

    // 1) Destructor: release the resource
    ~DeepBuffer() { delete[] data_; }

    // 2) Copy constructor: allocate a NEW array and copy the elements
    DeepBuffer(const DeepBuffer& other) : n_(other.n_), data_(new float[other.n_]) {
        std::copy(other.data_, other.data_ + n_, data_);
        ++allocations;
    }

    // 3) Copy assignment: copy-and-swap. `other` arrives BY VALUE (a deep copy made
    //    by the copy constructor); swap our guts with it; its destructor frees our old array.
    DeepBuffer& operator=(DeepBuffer other) {
        std::swap(n_, other.n_);
        std::swap(data_, other.data_);
        return *this;
    }

    float& operator[](int i)       { return data_[i]; }
    float  operator[](int i) const { return data_[i]; }
    int size() const { return n_; }

    static inline int allocations = 0;

private:
    int n_;
    float* data_;
};

float first(DeepBuffer b) { return b[0]; }     // by value: costs a full copy

int main() {
    DeepBuffer a(1000);
    a[0] = 1.5f;

    DeepBuffer b = a;                // copy constructor
    b[0] = 99.0f;
    std::printf("a[0] = %.1f, b[0] = %.1f  (independent)\n", a[0], b[0]);

    DeepBuffer c(10);
    c = a;                           // copy assignment: c's old 10-float array is freed
    std::printf("c.size() = %d, c[0] = %.1f\n", c.size(), c[0]);

    c = c;                           // self-assignment is safe with copy-and-swap
    std::printf("after c = c: c[0] = %.1f\n", c[0]);

    std::printf("first(a) = %.1f\n", first(a));
    std::printf("allocations: %d (a, b, c, the copy in c = a, the copy in c = c, the copy for first)\n",
                DeepBuffer::allocations);
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 rule_of_three.cpp -o rule_of_three && ./rule_of_three
```
```
a[0] = 1.5, b[0] = 99.0  (independent)
c.size() = 1000, c[0] = 1.5
after c = c: c[0] = 1.5
first(a) = 1.5
allocations: 6 (a, b, c, the copy in c = a, the copy in c = c, the copy for first)
```

`valgrind --leak-check=full` reports no errors and no leaks.

**The copy constructor** builds a brand-new object, so it simply allocates and copies.

**Copy assignment** is harder, because the target already owns a resource. The naive version (`delete[] data_; data_ = new float[...]; copy`) has two bugs: `c = c` deletes the source before copying from it, and if `new` throws after the `delete[]`, the object is left holding a dangling pointer. **Copy-and-swap** solves both:

1. The parameter is taken **by value**, so the copy constructor makes a complete deep copy *before* we touch `*this`. If that throws, `*this` is unchanged.
2. **Swap** our members with the copy's. That can't fail.
3. When the function returns, the parameter's destructor frees **our old** data.

Self-assignment works automatically (it costs a wasted copy, which is acceptable).

Notice the cost in the last line: **six allocations**, three of them copies you might not have noticed: `c = a`, `c = c`, and passing `a` by value to `first()`. With a 4 GB buffer, each of those would be a 4 GB allocation and copy. Deep copies are correct, but expensive and easy to trigger by accident. That's why GPU buffer classes usually take the next approach.

---

## 12.5 Forbidding Copies with `= delete`

For many resources, copying makes no sense: a file handle, a CUDA stream, a 2 GB device buffer you never want duplicated silently. Delete the copy operations:

```cpp
// no_copy.cpp — make accidental copies impossible
#include <cstdio>

class UniqueBuffer {
public:
    explicit UniqueBuffer(int n) : n_(n), data_(new float[n]()) {}
    ~UniqueBuffer() { delete[] data_; }

    UniqueBuffer(const UniqueBuffer&) = delete;              // no copy construction
    UniqueBuffer& operator=(const UniqueBuffer&) = delete;   // no copy assignment

    float& operator[](int i) { return data_[i]; }
    int size() const { return n_; }

private:
    int n_;
    float* data_;
};

void fill(UniqueBuffer& b, float v) { for (int i = 0; i < b.size(); ++i) b[i] = v; }  // by reference: fine

UniqueBuffer make_ones(int n) {
    return UniqueBuffer(n);          // OK in C++17: guaranteed copy elision, no copy needed
}

int main() {
    UniqueBuffer a = make_ones(8);   // constructed directly in `a`
    fill(a, 2.5f);
    std::printf("a[7] = %.1f\n", a[7]);
#ifdef TRY_COPY
    UniqueBuffer b = a;              // error: use of deleted function
#endif
#ifdef TRY_BY_VALUE
    auto show = [](UniqueBuffer b) { return b[0]; };
    show(a);                         // error: copying into the parameter
#endif
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 no_copy.cpp -o no_copy && ./no_copy
```
```
a[7] = 2.5
```

Every accidental copy is now a **compile-time** error:

```
no_copy.cpp:31:22: error: use of deleted function 'UniqueBuffer::UniqueBuffer(const UniqueBuffer&)'
no_copy.cpp:35:9: error: use of deleted function 'UniqueBuffer::UniqueBuffer(const UniqueBuffer&)'
```

Non-copyable objects are passed **by reference** (`fill(UniqueBuffer& b, ...)`). To read without modifying, use `const UniqueBuffer&`.

**Returning a non-copyable object** works when you return a **prvalue**, an expression that creates a temporary right in the `return` statement, like `return UniqueBuffer(n);`. Since C++17 this is **guaranteed copy elision**: the object is constructed directly in the caller's variable, so no copy constructor is needed or called. Returning a **named local** is different:

```cpp
UniqueBuffer make(int n) {
    UniqueBuffer b(n);
    b[0] = 1;
    return b;          // error: use of deleted function 'UniqueBuffer(const UniqueBuffer&)'
}
```

Named return value optimization (NRVO) is allowed but not guaranteed, so the language still requires a copy (or move) constructor to exist. We'll hit exactly this in the lab (12.8). Chapter 13's **move constructor** removes the restriction: a non-copyable but *movable* type can be returned, stored in `std::vector` and passed around freely. That's the final form of a GPU buffer.

`= delete` works on any function, not just copies. For example, `void upload(const double*) = delete;` blocks calls with the wrong element type.

---

## 12.6 The Rule of Zero, and a Glimpse of the Rule of Five

The best way to write the three special functions is not to write them:

> **Rule of Zero:** classes that aren't specifically resource managers should hold their resources through members that manage themselves (`std::vector`, `std::string`, `std::unique_ptr`, your own `HostBuffer`) and declare **none** of the special member functions.

```cpp
// rule_of_zero.cpp — let members manage themselves; write no special functions
#include <cstdio>
#include <string>
#include <utility>   // std::move (Chapter 13 explains it)
#include <vector>

class Dataset {                        // no destructor, no copy constructor, no operator=
public:
    Dataset(std::string name, int n) : name_(std::move(name)), values_(n, 0.0f) {}
    void set(int i, float v) { values_[i] = v; }
    float get(int i) const { return values_[i]; }
    const std::string& name() const { return name_; }
    void rename(const std::string& n) { name_ = n; }
private:
    std::string name_;                 // manages its own characters
    std::vector<float> values_;        // manages its own array
};

int main() {
    Dataset a("train", 1'000'000);
    a.set(0, 3.5f);

    Dataset b = a;                     // generated copy: copies each member properly (deep)
    b.set(0, -1.0f);
    b.rename("train-copy");

    Dataset c("tmp", 10);
    c = a;                             // generated copy assignment: frees c's old data correctly

    std::printf("%s[0]=%.1f  %s[0]=%.1f  %s[0]=%.1f\n",
                a.name().c_str(), a.get(0), b.name().c_str(), b.get(0), c.name().c_str(), c.get(0));
}
```

```
train[0]=3.5  train-copy[0]=-1.0  train[0]=3.5
```

`Dataset` has no destructor, copy constructor or assignment operator. The generated versions call each member's own versions, and `std::vector` and `std::string` copy and free themselves correctly. Valgrind reports nothing. Chapter 11's `Matrix` (holding a `std::vector<float>`) followed the Rule of Zero too.

The resulting design principle: **write a small number of single-resource RAII classes (each owning exactly one thing) and compose everything else from them.** `DeviceBuffer` owns one allocation. `Stream` owns one stream. A `GemmWorkspace` holding three `DeviceBuffer`s and a `Stream` needs no special members at all.

### Which special members does the compiler generate?

| You declare… | Default ctor | Destructor | Copy ctor / assign | Move ctor / assign (Ch 13) |
|---|---|---|---|---|
| Nothing | generated | generated | generated | generated |
| Any constructor | **not generated** | generated | generated | generated |
| Destructor | generated | yours | generated (deprecated: dangerous for owners!) | **not generated** |
| Copy ctor or copy assign | generated* | generated | yours / generated (deprecated) | **not generated** |
| Copy ops `= delete` | generated* | generated | deleted | **not generated** |

\* only if you declared no other constructor.

The danger in the third row is exactly the `NaiveBuffer` bug: you wrote a destructor, and the compiler still generated memberwise copies. (`-Wextra` includes `-Wdeprecated-copy`, which flags some of these cases.)

**Rule of Five:** with C++11 move semantics, a resource-owning class that writes the destructor and copy operations should also consider the **move constructor** and **move assignment**. That's five special functions. Chapter 13 adds them to `HostBuffer`.

---

## 12.7 Exception Safety Basics

**Exception safety** asks: if an exception is thrown in the middle of an operation, what state are objects left in? There are three standard guarantees:

| Guarantee | Promise | Example |
|---|---|---|
| **No-throw** | The operation never throws | Destructors, `swap`, freeing memory |
| **Strong** | If it throws, nothing changed ("commit or roll back") | Copy-and-swap assignment (12.4), `std::vector::push_back` in most cases |
| **Basic** | If it throws, no leaks, and objects are valid (but possibly changed) | The minimum every function should provide |

RAII gives you the basic guarantee almost for free. Two places need extra care.

### Destructors must not throw

Destructors run during stack unwinding, while an exception is already in flight. If a destructor throws then, the program calls `std::terminate`. Destructors are therefore **implicitly `noexcept`**. A cleanup function that can fail (`cudaFree` returning an error, `fclose` failing to flush) must report the failure some other way, such as logging it. That's why `DeviceBuffer` (12.9) uses a non-throwing `CUDA_WARN_IF` in its destructor.

### Constructors that fail halfway

If a constructor throws, the destructor doesn't run (12.2). But **members that were already fully constructed are destroyed**. The consequence:

```cpp
// ctor_throw.cpp — a constructor that fails halfway
#include <cstdio>
#include <new>
#include <stdexcept>

static long g_live_bytes = 0;          // our own leak counter

// An allocator that fails for large requests (like running out of GPU memory)
float* allocate(int n) {
    if (n > 1'000'000) throw std::bad_alloc();
    g_live_bytes += n * long(sizeof(float));
    return new float[n];
}
void release(float* p, int n) {
    if (p) { g_live_bytes -= n * long(sizeof(float)); delete[] p; }
}

// ── Version 1: two raw resources in one class ──────────────────────
class RawPair {
public:
    RawPair(int n_in, int n_out)
        : n_in_(n_in), n_out_(n_out),
          in_(allocate(n_in)),         // succeeds
          out_(allocate(n_out)) {}     // throws → the object never existed → ~RawPair NEVER runs
    ~RawPair() { release(in_, n_in_); release(out_, n_out_); }
    RawPair(const RawPair&) = delete;
    RawPair& operator=(const RawPair&) = delete;
private:
    int n_in_, n_out_;
    float* in_;
    float* out_;
};

// ── Version 2: each resource has its own RAII owner ────────────────
class Owned {                          // owns exactly ONE allocation
public:
    explicit Owned(int n) : n_(n), p_(allocate(n)) {}
    ~Owned() { release(p_, n_); }
    Owned(const Owned&) = delete;
    Owned& operator=(const Owned&) = delete;
private:
    int n_;
    float* p_;
};

class SafePair {                       // composes two owners; needs no destructor at all
public:
    SafePair(int n_in, int n_out) : in_(n_in), out_(n_out) {}
private:
    Owned in_;                         // fully constructed members ARE destroyed
    Owned out_;                        // if a later member's constructor throws
};

template <class T>
void attempt(const char* label) {
    try {
        T pair(500'000, 2'000'000);    // the second allocation fails
    } catch (const std::bad_alloc&) {
        std::printf("%-8s caught bad_alloc, bytes still allocated: %ld\n", label, g_live_bytes);
    }
    g_live_bytes = 0;                  // reset the counter for the next experiment
}

int main() {
    attempt<RawPair>("RawPair");
    attempt<SafePair>("SafePair");
}
```

```bash
g++ -std=c++17 -Wall -Wextra -g -O0 ctor_throw.cpp -o ctor_throw && ./ctor_throw
```
```
RawPair  caught bad_alloc, bytes still allocated: 2000000
SafePair caught bad_alloc, bytes still allocated: 0
```

Valgrind agrees: `definitely lost: 2,000,000 bytes in 1 blocks`, all from `RawPair`.

- **`RawPair`** acquires two raw resources. The second allocation throws, so the object never existed, `~RawPair` never runs, and the first buffer leaks. Fixing it by hand needs `try`/`catch` inside the constructor, which gets ugly fast with three or four resources.
- **`SafePair`** holds two `Owned` members. When `out_` fails to construct, `in_` is already a complete object, so the language destroys it. `SafePair` needs no destructor and no `try`/`catch`.

**One resource per RAII object** is not just tidiness. It's what makes constructors exception-safe.

> 🎯 **CUDA alert:** This is the exact situation in a GPU program that allocates several device buffers: if the third `cudaMalloc` fails (out of memory), the first two must be freed. With a `DeviceBuffer` per allocation, a throwing constructor gives that for free. Section 12.9 demonstrates it.

---

## 12.8 Lab Centerpiece: `HostBuffer<T>` ⭐

The curriculum lab: *a `HostBuffer<T>` class that owns a heap array, frees it automatically and can't be copied by accident.* We'll also make it CUDA-ready: 256-byte aligned like `cudaMalloc` (Chapter 8), zero-initialized, restricted to trivially copyable types, with a live-buffer counter so tests can check for leaks.

```cpp
// host_buffer.h — the Chapter 12 lab: an owning, non-copyable heap array
#pragma once
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <new>
#include <type_traits>

// `template <class T>` makes HostBuffer work for any element type:
// HostBuffer<float>, HostBuffer<int>, ... (Chapter 16 covers templates properly)
template <class T>
class HostBuffer {
    static_assert(std::is_trivially_copyable_v<T>,
                  "HostBuffer holds plain data that can be memcpy'd (and later sent to a GPU)");
public:
    static constexpr std::size_t kAlignment = 256;      // match cudaMalloc's alignment

    HostBuffer() = default;                             // empty buffer: no allocation

    explicit HostBuffer(std::size_t count) : count_(count) {
        if (count == 0) return;
        std::size_t bytes = round_up(count * sizeof(T), kAlignment);   // aligned_alloc rule
        data_ = static_cast<T*>(std::aligned_alloc(kAlignment, bytes));
        if (!data_) throw std::bad_alloc();             // never leave a half-built object
        std::memset(data_, 0, bytes);                   // zero-initialized, like calloc
        ++live_;
    }

    ~HostBuffer() {
        if (data_) { std::free(data_); --live_; }
    }

    // Copying would make two owners of one array → double free. Forbid it.
    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;

    // A deliberate, visible deep copy for when you really want one.
    // It returns a prvalue (a temporary built in the return statement), so C++17's
    // guaranteed copy elision constructs it directly in the caller: no copy constructor needed.
    HostBuffer clone() const { return HostBuffer(CloneTag{}, *this); }

    T&       operator[](std::size_t i)       { assert(i < count_); return data_[i]; }
    const T& operator[](std::size_t i) const { assert(i < count_); return data_[i]; }

    T*          data()        { return data_; }         // for C APIs and cudaMemcpy
    const T*    data()  const { return data_; }
    std::size_t size()  const { return count_; }
    std::size_t bytes() const { return count_ * sizeof(T); }
    bool        empty() const { return count_ == 0; }

    T*       begin()       { return data_; }            // lets range-for loops work
    T*       end()         { return data_ + count_; }
    const T* begin() const { return data_; }
    const T* end()   const { return data_ + count_; }

    static int live() { return live_; }                 // buffers currently allocated

private:
    struct CloneTag {};                                 // selects the private copying constructor
    HostBuffer(CloneTag, const HostBuffer& src) : HostBuffer(src.count_) {
        if (count_) std::memcpy(data_, src.data_, bytes());
    }

    static std::size_t round_up(std::size_t x, std::size_t a) { return (x + a - 1) / a * a; }

    std::size_t count_ = 0;
    T* data_ = nullptr;
    static inline int live_ = 0;
};
```

### The `clone()` story

The first version of `clone()` was the obvious one:

```cpp
HostBuffer clone() const {
    HostBuffer copy(count_);
    std::memcpy(copy.data_, data_, bytes());
    return copy;                       // returns a NAMED local
}
```

It didn't compile:

```
host_buffer.h:42:16: error: use of deleted function 'HostBuffer<T>::HostBuffer(const HostBuffer<T>&) [with T = float]'
   42 |         return copy;
```

This is exactly the 12.5 rule: returning a named local requires a copy or move constructor, and we deleted the copy one. The fix is to return a **prvalue** built by a private constructor that does the deep copy. The `CloneTag` parameter just picks that constructor, so it can't be called by accident. In Chapter 13, adding a move constructor will make the obvious version work.

### Testing it

```cpp
// lab_host_buffer.cpp — exercising HostBuffer<T>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include "host_buffer.h"

float checksum(const HostBuffer<float>& b) {          // pass by const reference
    float s = 0;
    for (float v : b) s += v;                          // range-for via begin()/end()
    return s;
}

void risky(int n) {
    HostBuffer<float> scratch(n);                      // freed even if we throw
    if (n > 1000) throw std::runtime_error("too big");
}

int main() {
    std::printf("live buffers at start: %d\n", HostBuffer<float>::live());
    {
        HostBuffer<float> a(1 << 20);                  // 4 MB, zeroed, 256-byte aligned
        HostBuffer<int> idx(10);
        for (std::size_t i = 0; i < a.size(); ++i) a[i] = 0.5f;
        std::printf("a: %zu floats, %zu bytes, aligned to 256? %s, checksum = %.0f\n",
                    a.size(), a.bytes(),
                    reinterpret_cast<std::uintptr_t>(a.data()) % 256 == 0 ? "yes" : "no", checksum(a));

        HostBuffer<float> b = a.clone();               // deliberate deep copy
        b[0] = 100.0f;
        std::printf("a[0] = %.1f, b[0] = %.1f, live float buffers: %d, int buffers: %d\n",
                    a[0], b[0], HostBuffer<float>::live(), HostBuffer<int>::live());
    }                                                  // a, b, idx freed here, in reverse order
    std::printf("live buffers after scope: %d\n", HostBuffer<float>::live());

    try { risky(5000); } catch (const std::exception& e) {
        std::printf("risky threw '%s', live buffers: %d\n", e.what(), HostBuffer<float>::live());
    }

    HostBuffer<float> empty;
    std::printf("empty buffer: size %zu, data %p\n", empty.size(), static_cast<void*>(empty.data()));
#ifdef TRY_COPY
    HostBuffer<float> c = empty;                       // compile error: copy is deleted
#endif
#ifdef TRY_BAD_TYPE
    HostBuffer<std::string> s(3);                      // compile error: static_assert
#endif
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 lab_host_buffer.cpp -o lab_host_buffer && ./lab_host_buffer
```
```
live buffers at start: 0
a: 1048576 floats, 4194304 bytes, aligned to 256? yes, checksum = 524288
a[0] = 0.5, b[0] = 100.0, live float buffers: 2, int buffers: 1
live buffers after scope: 0
risky threw 'too big', live buffers: 0
empty buffer: size 0, data (nil)
```

Both valgrind and ASan + UBSan report a clean run. The compile-time guards work too:

```
lab_host_buffer.cpp:43:27: error: use of deleted function 'HostBuffer<T>::HostBuffer(const HostBuffer<T>&) [with T = float]'
host_buffer.h:14:24: error: static assertion failed: HostBuffer holds plain data that can be memcpy'd (and later sent to a GPU)
```

Design points:

| Feature | Why |
|---|---|
| `explicit HostBuffer(size_t)` | `HostBuffer<float> b = 1000;` would be a confusing implicit conversion (Chapter 11) |
| Throws `bad_alloc` on failure | A constructor either produces a valid object or no object. No "check `ok()` afterwards" |
| `HostBuffer() = default` + `nullptr` handling in the destructor | Empty buffers are cheap and valid; `free(nullptr)` is never even called |
| Copy deleted, `clone()` explicit | Copies of big buffers happen only when you ask for one |
| `static_assert(is_trivially_copyable_v<T>)` | We use `memset`/`memcpy` and plan to send the data to a GPU. `std::string` elements would break both |
| `data()`, `bytes()` | Exactly what `cudaMemcpy` and C APIs need |
| `begin()`/`end()` | Range-`for` works. So do STL algorithms like `std::fill(b.begin(), b.end(), 1.0f)` |
| `assert` in `operator[]` | Bounds checks in debug builds, zero cost with `-DNDEBUG` |
| `live()` counter | Leak checks in tests, the same idea as the fake GPU's report |

> 🎯 **CUDA alert:** For real CUDA work you'd add a sibling, `PinnedBuffer<T>`, whose constructor calls `cudaMallocHost` and whose destructor calls `cudaFreeHost`. **Pinned** (page-locked) host memory makes `cudaMemcpy` faster and is required for truly asynchronous `cudaMemcpyAsync`. It's the same class shape with different acquire and release calls.

---

## 12.9 `DeviceBuffer<T>`, `Stream` and `Event`

Now the CUDA connection from the curriculum: *the same pattern becomes a `DeviceBuffer<T>` that calls `cudaMalloc` in its constructor and `cudaFree` in its destructor, so you can't leak GPU memory. It also works for CUDA streams and events.*

To prove the "can't leak" claim without a GPU, we extend Chapter 9's fake runtime so it **tracks** every device allocation, stream and event, and can be told to make a chosen `cudaMalloc` fail:

```cpp
// fake_cuda.h — a host-only imitation of the CUDA runtime API that TRACKS every
// device allocation, stream and event, so we can prove our RAII wrappers never leak.
#pragma once
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

enum cudaError_t {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInvalidResourceHandle = 400,
};
inline const char* cudaGetErrorString(cudaError_t e) {
    switch (e) {
        case cudaSuccess:                    return "no error";
        case cudaErrorInvalidValue:          return "invalid argument";
        case cudaErrorMemoryAllocation:      return "out of memory";
        case cudaErrorInvalidResourceHandle: return "invalid resource handle";
    }
    return "unknown error";
}
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };

struct FakeStream { int id; };
struct FakeEvent  { std::chrono::steady_clock::time_point t; };
using cudaStream_t = FakeStream*;
using cudaEvent_t  = FakeEvent*;

namespace fake {
inline std::size_t capacity = std::size_t(1) << 30;     // pretend: a 1 GB GPU
inline std::map<void*, std::size_t> allocations;        // live device allocations
inline std::size_t live_bytes = 0, peak_bytes = 0;
inline int mallocs = 0, frees = 0, live_streams = 0, live_events = 0;
inline int fail_after = -1;     // test hook: make the Nth cudaMalloc from now fail (-1 = never)

inline void report(const char* when) {
    std::printf("[fake GPU %s] live: %zu allocations (%zu bytes), %d streams, %d events | "
                "mallocs=%d frees=%d peak=%zu bytes\n",
                when, allocations.size(), live_bytes, live_streams, live_events,
                mallocs, frees, peak_bytes);
}
inline void reset() { allocations.clear(); live_bytes = peak_bytes = 0;
                      mallocs = frees = live_streams = live_events = 0; fail_after = -1; }
}  // namespace fake

inline cudaError_t cudaMalloc(void** p, std::size_t bytes) {
    if (!p) return cudaErrorInvalidValue;
    if (fake::fail_after == 0 || fake::live_bytes + bytes > fake::capacity) {
        fake::fail_after = -1;
        *p = nullptr;
        return cudaErrorMemoryAllocation;
    }
    if (fake::fail_after > 0) --fake::fail_after;
    *p = std::aligned_alloc(256, (bytes + 255) / 256 * 256);
    fake::allocations[*p] = bytes;
    fake::live_bytes += bytes;
    if (fake::live_bytes > fake::peak_bytes) fake::peak_bytes = fake::live_bytes;
    ++fake::mallocs;
    return cudaSuccess;
}
inline cudaError_t cudaFree(void* p) {
    if (!p) return cudaSuccess;                          // like the real API: free(nullptr) is OK
    auto it = fake::allocations.find(p);
    if (it == fake::allocations.end()) return cudaErrorInvalidValue;   // double free / bad ptr
    fake::live_bytes -= it->second;
    fake::allocations.erase(it);
    std::free(p);
    ++fake::frees;
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind) {
    if (!dst || !src) return cudaErrorInvalidValue;
    std::memcpy(dst, src, bytes);
    return cudaSuccess;
}
inline cudaError_t cudaStreamCreate(cudaStream_t* s) {
    static int next_id = 1;
    *s = new FakeStream{next_id++};
    ++fake::live_streams;
    return cudaSuccess;
}
inline cudaError_t cudaStreamDestroy(cudaStream_t s) {
    if (!s) return cudaErrorInvalidResourceHandle;
    delete s; --fake::live_streams; return cudaSuccess;
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = new FakeEvent{}; ++fake::live_events; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) {
    if (!e) return cudaErrorInvalidResourceHandle;
    delete e; --fake::live_events; return cudaSuccess;
}
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t = nullptr) {
    e->t = std::chrono::steady_clock::now(); return cudaSuccess;
}
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
    *ms = std::chrono::duration<float, std::milli>(b->t - a->t).count(); return cudaSuccess;
}
```

The RAII wrappers. Note the two checking macros: constructors and normal functions **throw**, destructors only **warn**:

```cpp
// device_buffer.h — RAII owners for GPU resources: memory, streams, events.
// Works unchanged with the real runtime: replace "fake_cuda.h" with <cuda_runtime.h>.
#pragma once
#include <cstdio>
#include <stdexcept>
#include <string>
#include <type_traits>
#include "fake_cuda.h"

// Throwing check for constructors and normal code (Chapter 9's CUDA_TRY)
#define CUDA_THROW_IF(call)                                                        \
    do {                                                                           \
        cudaError_t err_ = (call);                                                 \
        if (err_ != cudaSuccess)                                                   \
            throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(err_)); \
    } while (0)

// Non-throwing check for destructors: destructors must never throw
#define CUDA_WARN_IF(call)                                                         \
    do {                                                                           \
        cudaError_t err_ = (call);                                                 \
        if (err_ != cudaSuccess)                                                   \
            std::fprintf(stderr, "warning: %s failed: %s\n", #call, cudaGetErrorString(err_)); \
    } while (0)

// A non-owning, trivially copyable view: what kernels receive (Chapter 11)
template <class T>
struct DeviceSpan {
    T* data;
    std::size_t size;
};

template <class T>
class DeviceBuffer {
    static_assert(std::is_trivially_copyable_v<T>, "device buffers hold plain data");
public:
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        CUDA_THROW_IF(cudaMalloc(reinterpret_cast<void**>(&ptr_), count * sizeof(T)));
    }
    ~DeviceBuffer() { CUDA_WARN_IF(cudaFree(ptr_)); }

    DeviceBuffer(const DeviceBuffer&) = delete;             // one device pointer, one owner
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void upload(const T* host, std::size_t count) {
        if (count > count_) throw std::length_error("upload larger than buffer");
        CUDA_THROW_IF(cudaMemcpy(ptr_, host, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    void download(T* host, std::size_t count) const {
        if (count > count_) throw std::length_error("download larger than buffer");
        CUDA_THROW_IF(cudaMemcpy(host, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    T*            get() const   { return ptr_; }            // raw device pointer: NOT owning
    std::size_t   size() const  { return count_; }
    std::size_t   bytes() const { return count_ * sizeof(T); }
    DeviceSpan<T> span() const  { return {ptr_, count_}; }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

class Stream {                                               // RAII for cudaStream_t
public:
    Stream()  { CUDA_THROW_IF(cudaStreamCreate(&s_)); }
    ~Stream() { CUDA_WARN_IF(cudaStreamDestroy(s_)); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    cudaStream_t get() const { return s_; }
    void sync() const { CUDA_THROW_IF(cudaStreamSynchronize(s_)); }
private:
    cudaStream_t s_ = nullptr;
};

class Event {                                                // RAII for cudaEvent_t
public:
    Event()  { CUDA_THROW_IF(cudaEventCreate(&e_)); }
    ~Event() { CUDA_WARN_IF(cudaEventDestroy(e_)); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    void record(const Stream& s) { CUDA_THROW_IF(cudaEventRecord(e_, s.get())); }
    float ms_since(const Event& start) const {
        float ms = 0;
        CUDA_THROW_IF(cudaEventElapsedTime(&ms, start.e_, e_));
        return ms;
    }
private:
    cudaEvent_t e_ = nullptr;
};
```

Now Chapter 7's pipeline (allocate, upload, compute, download, free), written two ways and run in three scenarios: success, the third `cudaMalloc` failing, and an exception after the computation:

```cpp
// pipeline_raii.cpp — Chapter 7's GPU pipeline, manual cleanup vs RAII
#include <cstdio>
#include <stdexcept>
#include <vector>
#include "device_buffer.h"
#include "host_buffer.h"

// Simulated kernel: z = a * x + y, one "thread" per element. Receives views BY VALUE.
void saxpy_kernel(float a, DeviceSpan<const float> x, DeviceSpan<const float> y, DeviceSpan<float> z) {
    for (std::size_t i = 0; i < z.size; ++i) z.data[i] = a * x.data[i] + y.data[i];
}

// ── Version 1: raw handles, manual cleanup, early returns ──────────────
int pipeline_raw(std::size_t n, bool validate_fails) {
    std::vector<float> hx(n, 1.0f), hy(n, 2.0f), hz(n);
    float *dx = nullptr, *dy = nullptr, *dz = nullptr;
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    if (cudaMalloc((void**)&dx, n * sizeof(float)) != cudaSuccess) return 1;   // leaks stream
    if (cudaMalloc((void**)&dy, n * sizeof(float)) != cudaSuccess) return 1;   // leaks stream, dx
    if (cudaMalloc((void**)&dz, n * sizeof(float)) != cudaSuccess) return 1;   // leaks stream, dx, dy
    cudaMemcpy(dx, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dy, hy.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    saxpy_kernel(3.0f, {dx, n}, {dy, n}, {dz, n});
    cudaMemcpy(hz.data(), dz, n * sizeof(float), cudaMemcpyDeviceToHost);
    if (validate_fails) throw std::runtime_error("result validation failed");  // leaks everything

    cudaFree(dz); cudaFree(dy); cudaFree(dx);
    cudaStreamDestroy(stream);
    return hz[0] == 5.0f ? 0 : 1;
}

// ── Version 2: RAII. No cleanup code at all ────────────────────────────
int pipeline_raii(std::size_t n, bool validate_fails) {
    HostBuffer<float> hx(n), hy(n), hz(n);
    for (std::size_t i = 0; i < n; ++i) { hx[i] = 1.0f; hy[i] = 2.0f; }
    Stream stream;
    Event start, stop;

    DeviceBuffer<float> dx(n), dy(n), dz(n);         // any of these may throw: earlier ones are freed
    start.record(stream);
    dx.upload(hx.data(), n);
    dy.upload(hy.data(), n);
    saxpy_kernel(3.0f, {dx.get(), n}, {dy.get(), n}, dz.span());
    dz.download(hz.data(), n);
    stop.record(stream);
    stream.sync();
    if (validate_fails) throw std::runtime_error("result validation failed");
    std::printf("  z[0] = %.1f, z[n-1] = %.1f, pipeline took %.3f ms\n", hz[0], hz[n - 1], stop.ms_since(start));
    return hz[0] == 5.0f ? 0 : 1;
}

template <class F>
void scenario(const char* name, F pipeline, int fail_malloc_after, bool validate_fails) {
    fake::reset();
    fake::fail_after = fail_malloc_after;
    try {
        int rc = pipeline(1 << 20, validate_fails);
        std::printf("  returned %d\n", rc);
    } catch (const std::exception& e) {
        std::printf("  exception: %s\n", e.what());
    }
    fake::report(name);
}

int main() {
    std::printf("=== manual cleanup ===\n");
    scenario("success          ", pipeline_raw, -1, false);
    scenario("3rd malloc fails ", pipeline_raw, 2, false);
    scenario("validation throws", pipeline_raw, -1, true);
    std::printf("=== RAII ===\n");
    scenario("success          ", pipeline_raii, -1, false);
    scenario("3rd malloc fails ", pipeline_raii, 2, false);
    scenario("validation throws", pipeline_raii, -1, true);
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 pipeline_raii.cpp -o pipeline_raii && ./pipeline_raii
```
```
=== manual cleanup ===
  returned 0
[fake GPU success          ] live: 0 allocations (0 bytes), 0 streams, 0 events | mallocs=3 frees=3 peak=12582912 bytes
  returned 1
[fake GPU 3rd malloc fails ] live: 2 allocations (8388608 bytes), 1 streams, 0 events | mallocs=2 frees=0 peak=8388608 bytes
  exception: result validation failed
[fake GPU validation throws] live: 3 allocations (12582912 bytes), 1 streams, 0 events | mallocs=3 frees=0 peak=12582912 bytes
=== RAII ===
  z[0] = 5.0, z[n-1] = 5.0, pipeline took 8.955 ms
  returned 0
[fake GPU success          ] live: 0 allocations (0 bytes), 0 streams, 0 events | mallocs=3 frees=3 peak=12582912 bytes
  exception: cudaMalloc(reinterpret_cast<void**>(&ptr_), count * sizeof(T)): out of memory
[fake GPU 3rd malloc fails ] live: 0 allocations (0 bytes), 0 streams, 0 events | mallocs=2 frees=2 peak=8388608 bytes
  exception: result validation failed
[fake GPU validation throws] live: 0 allocations (0 bytes), 0 streams, 0 events | mallocs=3 frees=3 peak=12582912 bytes
```

The manual version is correct only on the happy path. It leaked 8 MB and a stream when an allocation failed, and 12 MB and a stream when an exception was thrown. The RAII version is clean in every scenario, and the function contains **no cleanup code at all**. In the out-of-memory case, `dx` and `dy` were destroyed automatically when `dz`'s constructor threw (12.7), and the error message even names the failing call.

Points worth noticing:

- **`DeviceBuffer::get()` returns a raw, non-owning pointer**, and `span()` returns a non-owning view. Ownership stays with the buffer. Kernels and C APIs receive the non-owning forms (Chapter 11's owner/view pattern).
- **Declaration order is destruction order** (reversed). `dz`, `dy`, `dx`, then the events and stream are released in reverse order of creation. Here that doesn't matter, but if you declare a `Stream` *after* buffers that kernels in it use, the stream is destroyed first. That's usually fine, because `cudaStreamDestroy` lets queued work finish, but be deliberate about it.
- **`stream.sync()` before reading results.** RAII manages lifetimes, not synchronization. Chapter 22 and your CUDA course cover streams in depth.

> 🎯 **CUDA alert:** Real-world details for when you move this to a GPU:
> - **`cudaFree` synchronizes the device** (Chapter 7). A `DeviceBuffer` created and destroyed inside a hot loop serializes your program. Create buffers once and reuse them, or use stream-ordered allocation (`cudaMallocAsync` / `cudaFreeAsync`), where the destructor calls `cudaFreeAsync(ptr, stream)`.
> - **Sticky errors:** after a kernel fault (e.g. an illegal address), the context is broken and every later call fails, including the `cudaFree` in destructors. That's another reason destructors warn instead of throwing.
> - **Global or static `DeviceBuffer`s** are destroyed after `main` returns, possibly after the CUDA runtime has shut down (Chapter 11). Keep them local.
> - **Multiple GPUs:** a buffer must be freed on the device it was allocated on. Store the device ID in the buffer and call `cudaSetDevice` in the destructor (Lab 6).
> - **You've just reinvented standard tools.** `thrust::device_vector<T>` is an RAII device buffer (deep-copying, like `std::vector`), and `std::unique_ptr` with a custom deleter (Chapter 14) can wrap `cudaFree` in one line.

---

## 12.10 CUDA Connection

| Chapter 12 concept | CUDA |
|---|---|
| RAII | `DeviceBuffer` (`cudaMalloc`/`cudaFree`), `PinnedBuffer` (`cudaMallocHost`/`cudaFreeHost`), `Stream`, `Event`, `CublasHandle` (`cublasCreate`/`cublasDestroy`) |
| Manual cleanup leaks on error paths | Out-of-memory and validation failures leak device memory in long-running jobs |
| Shallow copy of an owner | Two objects calling `cudaFree` on one pointer |
| Rule of Three (deep copy) | `thrust::device_vector` copies device data on copy (`cudaMemcpy` device-to-device) |
| `= delete` copies | GPU buffers, streams, events, handles: one owner each |
| Rule of Zero | Workspace / model classes composed of `DeviceBuffer`s need no special members |
| Exception safety in constructors | Third `cudaMalloc` fails → the first two buffers are freed automatically |
| No-throw destructors | `cudaFree` errors (sticky errors after kernel faults) are logged, not thrown |
| Non-owning `get()` / views | Raw device pointers and spans passed to kernels |
| Leak-tracking fake runtime | `compute-sanitizer --leak-check full` on a real GPU |

---

## Hands-On Labs

```bash
mkdir -p ~/cpp-for-cuda/ch12 && cd ~/cpp-for-cuda/ch12
```

Build with `g++ -std=c++17 -Wall -Wextra`. Run leak checks with `valgrind --leak-check=full` or `-fsanitize=address`.

### Lab 1 — Count the Leaks

1. Run `leaky.cpp` under valgrind and ASan, and match each leaked block to its exit path.
2. Fix it with Chapter 7's `goto cleanup` pattern. Which leak remains?
3. Fix it properly with `std::vector<float>` (Rule of Zero) and confirm both tools are clean.

### Lab 2 — RAII Wrappers for C APIs

1. Run `raii_basics.cpp`. Add a `write_line(const char*)` member and use it instead of `fprintf(out.get(), ...)`.
2. Write an RAII class `MallocBuffer` for `malloc`/`free` and one for a C library "handle" type. Use Chapter 10's `vecmath` or invent `handle_t* lib_open(); void lib_close(handle_t*);`.
3. Write a tiny **scope guard**: `class ScopeExit` that stores a function pointer plus a `void*` argument and calls it in its destructor. Use it to close a `FILE*` without writing a dedicated class. (Chapter 18 makes this neater with lambdas.)

### Lab 3 — Break It, Then Fix It

1. Run `shallow.cpp` normally, under ASan, and under valgrind. Compare the three reports.
2. Fix `NaiveBuffer` three ways: (a) Rule of Three with copy-and-swap, (b) `= delete`, (c) replace the raw pointer with `std::vector<float>` and delete the destructor (Rule of Zero). Which fix lets `inspect(a)` still compile? Which is cheapest?
3. Write the *naive* copy assignment (`delete[] data_; data_ = new float[n]; copy...`) and demonstrate the self-assignment bug with `c = c` under ASan.

### Lab 4 — Exception Safety

1. Run `ctor_throw.cpp` under valgrind.
2. Fix `RawPair` *without* changing its members, using `try`/`catch` in the constructor. Then imagine five resources. Which version would you rather maintain?
3. Make `Owned`'s destructor throw (`noexcept(false)`) and throw from it during the unwinding caused by another exception. Observe `std::terminate`.

### Lab 5 — `HostBuffer<T>` ⭐

1. Type in `host_buffer.h` and `lab_host_buffer.cpp`. Run them under valgrind and ASan + UBSan.
2. Reproduce the `clone()` compile error with the "obvious" version, then restore the `CloneTag` version.
3. Add `fill(const T& value)`, `copy_from(const HostBuffer& other)` (same size required, else throw) and `void resize_discard(size_t n)` (reallocate without keeping contents, giving the strong guarantee: allocate the new block *before* freeing the old one).
4. Add a `HostBuffer<double>` and a `HostBuffer<uint8_t>` and confirm that `live()` counts each element type separately. (Each `HostBuffer<T>` is a different class with its own static member, a preview of Chapter 16.)
5. Use `HostBuffer` in Chapter 11's `Matrix` instead of `std::vector<float>`. What breaks? (Hint: `Matrix` copies and `Matrix::multiply` returns a named local.) Keep the failing version for Chapter 13.

### Lab 6 — Device Resources ⭐

1. Type in `fake_cuda.h`, `device_buffer.h` and `pipeline_raii.cpp`. Run all six scenarios.
2. Add a fourth scenario where the **first** `cudaMalloc` fails (`fail_after = 0`). Predict both versions' reports before running.
3. Write `PinnedBuffer<T>` using fake `cudaMallocHost`/`cudaFreeHost` functions that you add to `fake_cuda.h` (with tracking).
4. Write a `CublasHandle`-style wrapper for a fake `fakeblasCreate(fakeblasHandle_t*)` / `fakeblasDestroy(...)` pair, and use it with a `DeviceBuffer` in a `GemmWorkspace` class that follows the Rule of Zero.
5. Multi-GPU preparation: add an `int device_` member to `DeviceBuffer` and fake `cudaGetDevice`/`cudaSetDevice` functions. The constructor records the current device, and the destructor switches to it before `cudaFree`, then switches back. Test it by "switching devices" between allocations.
6. On a machine with a real GPU, replace `#include "fake_cuda.h"` with `#include <cuda_runtime.h>`, replace `saxpy_kernel` with a real `__global__` kernel launched on `dz.get()`, and run the RAII pipeline under `compute-sanitizer --leak-check full`.

---

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| Manual `delete`/`free`/`cudaFree` | Leaks on early returns and exceptions | RAII owners; no naked release calls in normal code |
| Destructor written, copy operations not | Double free, use-after-free when the object is copied | Rule of Three, `= delete`, or Rule of Zero |
| Passing an owner by value by accident | Silent deep copies (slow), or double frees | Pass by `const&`/`&`. Deleting the copy constructor turns mistakes into compile errors |
| Naive copy assignment | Self-assignment destroys data; not exception-safe | Copy-and-swap |
| Several raw resources in one constructor | Leak when a later acquisition throws | One resource per RAII member |
| Throwing from a destructor | `std::terminate` during unwinding | Destructors are `noexcept`: log errors instead |
| Returning a named non-copyable local | "use of deleted function" | Return a prvalue, or add a move constructor (Ch 13) |
| Holding a raw pointer from `get()` after the owner dies | Dangling pointer | Owners outlive their views; never `free`/`cudaFree` a `get()` pointer |
| Global/static GPU-owning objects | Errors or crashes at exit (runtime already gone) | Keep owners local to `main` or functions |
| Creating and destroying `DeviceBuffer`s in a hot loop | Slow: `cudaMalloc`/`cudaFree` are expensive and `cudaFree` synchronizes | Allocate once and reuse, or use `cudaMallocAsync` pools |

---

## Exercises

**Easy**
1. What does RAII stand for, and what does it guarantee?
2. Which three special member functions does the Rule of Three refer to? Why do they go together?
3. Why is the compiler-generated copy constructor wrong for a class holding `float* data_` that it `delete[]`s?
4. What happens to a partially constructed object's already-constructed members when its constructor throws? What about its destructor?

**Medium**
5. Write `class Timer` whose constructor records a start time and whose destructor prints the elapsed time with a label: `{ Timer t("upload"); ... }`. This "scoped timer" is RAII applied to measurement.
6. Write `class CudaEventTimer` using the `Event` and `Stream` wrappers, with `start()`, `stop()` and `float ms() const`.
7. Implement `DeepBuffer`'s copy assignment the naive way and the copy-and-swap way. Inject a failure into the allocation (throw on the 3rd allocation) and show which version gives the strong guarantee.
8. Design a `DeviceMatrix` class following the Rule of Zero: a `DeviceBuffer<float>` member plus `rows_`, `cols_`, with `upload(const Matrix&)`, `download(Matrix&)` and `MatrixView view()` (Chapter 11). What special members does it get, and is it copyable?

**Challenging**
9. Implement a reference-counted `SharedDeviceBuffer` by hand: a control block holding the device pointer and a count. The copy constructor increments the count, and the destructor decrements it and calls `cudaFree` at zero. Verify with the fake GPU tracker that one allocation is freed exactly once, however many copies exist. Then compare with `std::shared_ptr` plus a custom deleter (Chapter 14).
10. Build a simple **device memory pool**: `DevicePool` allocates one large block at construction, and `PoolBuffer<T>` objects carve pieces out of it (a bump allocator) and return them on destruction (only if freed in reverse order, or with a free list). Measure with the fake tracker how many real `cudaMalloc` calls a loop of 1000 temporary buffers makes, with and without the pool. This is the idea behind `cudaMallocAsync` pools and PyTorch's caching allocator.

---

## Quiz

1. State the RAII principle in one sentence.
2. Name three ways out of a function that manual cleanup must handle. Which one did `goto cleanup` not handle?
3. If a constructor throws, does the destructor run? What does that imply for constructor design?
4. What goes wrong when you copy an object holding a raw owning pointer, if you didn't write a copy constructor?
5. What are the three sensible meanings of "copy" for a resource-owning class?
6. State the Rule of Three.
7. Explain how copy-and-swap works and what two problems it solves.
8. How do you make a class non-copyable, and what happens when code tries to copy it?
9. Why can `return UniqueBuffer(n);` compile when copying is deleted, while `return b;` for a named local can't?
10. State the Rule of Zero. Why is "one resource per class" important?
11. Name the three exception-safety guarantees.
12. Why are destructors `noexcept`, and how should `DeviceBuffer`'s destructor handle a failing `cudaFree`?
13. In the RAII pipeline, the third `cudaMalloc` fails. Explain exactly why the first two device allocations are freed.
14. Why does `DeviceBuffer` expose a raw pointer through `get()`, and what rule must code using it follow?

<details>
<summary><b>Answers</b></summary>

1. Acquire each resource in an object's constructor and release it in that object's destructor, so the resource's lifetime is tied to the object's and cleanup happens automatically on every exit path.
2. Normal completion, early `return` (or `break`/`continue`/`goto` out of a scope), and exceptions. `goto cleanup` doesn't handle exceptions.
3. No. The object never finished existing. A constructor must therefore not leave resources half-acquired: hold each one in its own RAII member, or clean up before rethrowing.
4. The generated copy constructor copies the pointer, so both objects own the same memory. Writes alias, and when one is destroyed the other dangles (use-after-free). When the second is destroyed, the memory is freed twice.
5. Deep copy (the copy gets its own resource), no copying (deleted copy operations, single owner), or shared ownership (reference counting).
6. If a class needs a user-defined destructor, copy constructor or copy assignment operator, it almost certainly needs all three.
7. Copy assignment takes its argument by value (a complete deep copy is made by the copy constructor), swaps `*this`'s members with the copy's, and lets the copy's destructor free the old resource. That makes self-assignment safe, and gives the strong guarantee: if the copy throws, `*this` is untouched.
8. Declare `T(const T&) = delete;` and `T& operator=(const T&) = delete;`. Any attempted copy is a compile-time error ("use of deleted function").
9. Since C++17, returning a prvalue is guaranteed copy elision: the object is constructed directly in the caller, so no copy or move constructor is used or required. Returning a named local relies on NRVO, which isn't guaranteed, so a copy or move constructor must be accessible.
10. Classes that aren't dedicated resource managers should hold resources through self-managing members and declare no special member functions. With one resource per RAII class, constructors are exception-safe (already-constructed members are destroyed on failure), and the generated special members of composing classes are automatically correct.
11. No-throw, strong (commit or roll back), basic (no leaks, valid state).
12. They run during stack unwinding, and a second exception thrown then calls `std::terminate`. `DeviceBuffer` should log the error (`CUDA_WARN_IF`) and carry on, never throw.
13. `dx` and `dy` are fully constructed local objects. When `dz`'s constructor throws, the exception unwinds `pipeline_raii`'s scope, which destroys every fully constructed local in reverse order. Their destructors call `cudaFree`. `dz` itself owns nothing, since its `cudaMalloc` failed.
14. Kernels and C APIs need plain pointers (or views). Ownership stays with the buffer: the raw pointer is non-owning. Code must never free it and must not use it after the buffer is destroyed.

</details>

---

## Cheat Sheet

```cpp
// ── RAII skeleton for any C-style resource ───────────────────────
class Handle {
public:
    explicit Handle(Args...) { if (acquire(&h_) != OK) throw std::runtime_error("..."); }
    ~Handle() { release(h_); }                     // implicitly noexcept: log, never throw
    Handle(const Handle&) = delete;                // one owner
    Handle& operator=(const Handle&) = delete;
    raw_t get() const { return h_; }               // non-owning access
private:
    raw_t h_{};
};

// ── Rule of Three (deep copy) ────────────────────────────────────
~Buf() { delete[] p_; }
Buf(const Buf& o) : n_(o.n_), p_(new float[o.n_]) { std::copy(o.p_, o.p_ + n_, p_); }
Buf& operator=(Buf o) { std::swap(n_, o.n_); std::swap(p_, o.p_); return *this; }  // copy-and-swap

// ── Rule of Zero ─────────────────────────────────────────────────
class Workspace { DeviceBuffer<float> a_, b_; Stream s_; };   // no special members needed

// ── Returning non-copyable objects (before moves, Ch 13) ─────────
Buf make(int n) { return Buf(n); }                 // prvalue: guaranteed elision ✓
// Buf b(n); return b;                             // named: needs copy/move ctor ✗

// ── Device RAII (fake or real runtime) ───────────────────────────
DeviceBuffer<float> d(n);                          // cudaMalloc; throws on failure
d.upload(h.data(), n);                             // cudaMemcpy H2D
kernel<<<grid, block, 0, stream.get()>>>(d.get(), n);
d.download(h.data(), n);                           // cudaMemcpy D2H
                                                   // } → cudaFree, cudaStreamDestroy, automatically
```

| Host (this chapter) | CUDA |
|---|---|
| `HostBuffer<T>` (`aligned_alloc`/`free`) | `DeviceBuffer<T>` (`cudaMalloc`/`cudaFree`), `PinnedBuffer<T>` (`cudaMallocHost`/`cudaFreeHost`) |
| `File` (`fopen`/`fclose`) | `Stream`, `Event`, `CublasHandle` |
| Throwing check in constructors | `CUDA_THROW_IF(cudaMalloc(...))` |
| Non-throwing check in destructors | `CUDA_WARN_IF(cudaFree(...))` |
| `live()` counter / fake tracker | `compute-sanitizer --leak-check full` |
| Rule of Zero composition | Workspaces, models, solvers built from device buffers |
| Deep copy (`DeepBuffer`) | `thrust::device_vector` |
| Non-copyable owner | `std::unique_ptr` with `cudaFree` deleter (Ch 14) |

---

**Next:** Chapter 13 — Move Semantics and Value Categories
