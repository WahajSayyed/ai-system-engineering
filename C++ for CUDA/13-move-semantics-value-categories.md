# Chapter 13: Move Semantics and Value Categories ⭐

> **Part 2 — Modern C++ for CUDA Host and Device Code** · Prerequisites: Chapters 1–12 · Estimated time: 6–8 hours

Chapter 12 left us with two kinds of resource owner. Neither was satisfying:

- **Deep-copying** owners (`DeepBuffer`) work everywhere, but silently copy megabytes every time they change hands.
- **Non-copyable** owners (`HostBuffer`, `DeviceBuffer`) never copy by accident, but you can't return a named one from a function or store one in a `std::vector`. `clone()` needed a `CloneTag` trick just to compile.

**Move semantics** gives us the third option, the one every serious GPU codebase uses: owners that are **movable but not copyable**. Handing a buffer over transfers the pointer, which costs a few machine instructions, not a `memcpy` or a `cudaMemcpy`.

---

## Learning Objectives

By the end of this chapter you will be able to:

1. Classify any expression as an **lvalue**, **prvalue** or **xvalue**, and predict which overload it selects
2. Explain what an rvalue reference `T&&` binds to, and why a named `T&&` is itself an lvalue
3. Write a correct **move constructor** and **move assignment operator**, including the moved-from state and self-move
4. Explain what `std::move` really does (a cast, nothing more) and when it silently copies instead
5. Predict when a returned object is elided (RVO/NRVO), implicitly moved or copied, and avoid `return std::move(local)`
6. Explain why `noexcept` on move operations decides whether `std::vector` moves or copies
7. Apply the **Rule of Five** and know when the compiler generates, suppresses or deletes moves
8. Choose the right parameter style for functions that keep their argument ("sink" parameters)
9. Make `HostBuffer<T>`, `DeviceBuffer<T>` and `Stream` movable, and **measure** the allocations and copies saved

---

## 13.1 The Problem: Copies Everywhere

Here is Chapter 12's copy-only `DeepBuffer` with counters added, in three everyday situations:

```cpp
// copy_cost.cpp — the problem: a copy-only buffer (Chapter 12's DeepBuffer) gets
// deep-copied every time it changes hands
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

struct Stats { int allocs = 0; int copies = 0; long long bytes_copied = 0; };
Stats stats;

class DeepBuffer {
public:
    explicit DeepBuffer(std::size_t n) : n_(n), data_(new float[n]()) { ++stats.allocs; }
    ~DeepBuffer() { delete[] data_; }
    DeepBuffer(const DeepBuffer& o) : n_(o.n_), data_(new float[o.n_]) {
        std::memcpy(data_, o.data_, n_ * sizeof(float));
        ++stats.allocs; ++stats.copies; stats.bytes_copied += n_ * sizeof(float);
    }
    DeepBuffer& operator=(DeepBuffer o) {            // copy-and-swap (Chapter 12)
        std::swap(n_, o.n_); std::swap(data_, o.data_); return *this;
    }
    float& operator[](std::size_t i) { return data_[i]; }
    std::size_t size() const { return n_; }
private:
    std::size_t n_;
    float* data_;
};

DeepBuffer load(std::size_t n, bool normalize) {
    DeepBuffer raw(n), scaled(n);
    raw[0] = 1.0f; scaled[0] = 0.5f;
    if (normalize) return scaled;      // two different named locals: NRVO impossible
    return raw;
}

void report(const char* what) {
    std::printf("%-34s allocs=%-3d copies=%-3d MiB copied=%.0f\n",
                what, stats.allocs, stats.copies, stats.bytes_copied / double(1 << 20));
    stats = Stats{};
}

int main() {
    const std::size_t n = 4 << 20;                   // 4M floats = 16 MB per buffer

    { DeepBuffer b = load(n, true); }
    report("return one of two locals");

    { std::vector<DeepBuffer> layers;
      for (int i = 0; i < 4; ++i) layers.push_back(DeepBuffer(n)); }
    report("push_back 4 temporaries");

    { DeepBuffer a(n), b(n);
      DeepBuffer tmp = a; a = b; b = tmp; }          // the classic three-copy swap
    report("swap two buffers by hand");
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 copy_cost.cpp -o copy_cost && ./copy_cost
```
```
return one of two locals           allocs=3   copies=1   MiB copied=16
push_back 4 temporaries            allocs=11  copies=7   MiB copied=112
swap two buffers by hand           allocs=5   copies=3   MiB copied=48
```

None of these copies were *wanted*:

- **Returning** `scaled`: the local is about to be destroyed anyway, yet we allocate 16 MiB and copy it.
- **`push_back(DeepBuffer(n))`**: the temporary dies at the end of the statement, so copying it is pure waste. Then the vector grows (capacity 1→2→4) and copies every existing element into the new storage: 4 + 3 = **7 copies, 112 MiB**, for 4 buffers we built once.
- **Swapping** two buffers should exchange two pointers. Instead it made three full copies.

In each case the source is **about to die or no longer needed**. If the receiving object could just *take* the source's pointer, nothing would need copying. To do that, C++ needs a way to tell "an object I must not disturb" apart from "an object you may take from". That's what value categories are.

---

## 13.2 Value Categories: lvalues, prvalues, xvalues

Every expression in C++ has a **type** and a **value category**. A simplified working definition:

| Category | Meaning | Examples | Can you take its address? |
|---|---|---|---|
| **lvalue** | Names an object that persists beyond the expression | `x`, `arr[i]`, `*p`, `++x`, a function returning `T&` | yes |
| **prvalue** ("pure rvalue") | A temporary value, not yet an object with an identity | `42`, `x + 1`, `x++`, `make_int()`, `std::string("hi")` | no |
| **xvalue** ("eXpiring value") | An object whose resources may be taken | `std::move(x)`, a function returning `T&&` | no |

**rvalue** = prvalue or xvalue. **glvalue** = lvalue or xvalue.

```
            expression
           /          \
      glvalue        rvalue
      /     \       /     \
  lvalue    xvalue      prvalue
 (has identity,  (identity,   (no identity,
  don't touch)  may steal)   a temporary)
```

The rule that matters in practice: **rvalues are objects nobody else can observe afterwards, so stealing from them is safe.** C++11 added a reference type that binds *only* to rvalues: the **rvalue reference** `T&&`.

```cpp
// value_categories.cpp — lvalues, rvalues, and which overload each one picks
#include <cstdio>
#include <string>
#include <utility>

// Three overloads: the compiler picks one based on the argument's VALUE CATEGORY
void take(int&)        { std::printf("  int&        (modifiable lvalue)\n"); }
void take(const int&)  { std::printf("  const int&  (const lvalue)\n"); }
void take(int&&)       { std::printf("  int&&       (rvalue)\n"); }

int  make_int()        { return 42; }     // returns a prvalue (a temporary)
int& global_ref()      { static int g = 7; return g; }   // returns an lvalue

// decltype((expr)) reveals the category: T& for lvalues, T&& for xvalues, T for prvalues
template <class T> constexpr const char* category = "prvalue";
template <class T> constexpr const char* category<T&> = "lvalue";
template <class T> constexpr const char* category<T&&> = "xvalue";
#define SHOW(expr) std::printf("  %-22s -> %s\n", #expr, category<decltype((expr))>)

int main() {
    int x = 1;
    const int cx = 2;
    [[maybe_unused]] int arr[3] = {};   // only used inside decltype below
    int* p = &x;
    arr[0] = x;

    std::printf("which overload?\n");
    take(x);                 // named variable: lvalue
    take(cx);                // named const variable: const lvalue
    take(5);                 // literal: rvalue
    take(x + 1);             // result of arithmetic: rvalue
    take(make_int());        // function returning by value: rvalue
    take(global_ref());      // function returning a reference: lvalue
    take(std::move(x));      // std::move turns an lvalue into an rvalue (xvalue)

    std::printf("\nvalue categories:\n");
    SHOW(x);
    SHOW(cx);
    SHOW(42);
    SHOW(x + 1);
    SHOW(arr[1]);
    SHOW(*p);
    SHOW(p);
    SHOW(make_int());
    SHOW(global_ref());
    SHOW(std::move(x));
    SHOW(std::string("hi"));
    SHOW(++x);
    SHOW(x++);

    int&& r = make_int();    // an rvalue reference binds to a temporary and extends its life
    r += 1;                  // ...and r itself has a name, so r is an LVALUE
    std::printf("\nr = %d\n", r);
    take(r);                 // picks int&, not int&&
    SHOW(r);
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 value_categories.cpp -o value_categories && ./value_categories
```
```
which overload?
  int&        (modifiable lvalue)
  const int&  (const lvalue)
  int&&       (rvalue)
  int&&       (rvalue)
  int&&       (rvalue)
  int&        (modifiable lvalue)
  int&&       (rvalue)

value categories:
  x                      -> lvalue
  cx                     -> lvalue
  42                     -> prvalue
  x + 1                  -> prvalue
  arr[1]                 -> lvalue
  *p                     -> lvalue
  p                      -> lvalue
  make_int()             -> prvalue
  global_ref()           -> lvalue
  std::move(x)           -> xvalue
  std::string("hi")      -> prvalue
  ++x                    -> lvalue
  x++                    -> prvalue

r = 43
  int&        (modifiable lvalue)
  r                      -> lvalue
```

(The `category` trick uses a template specialization, covered in Chapter 17. You only need to read its output here.)

The reference binding rules:

| Parameter type | Binds to lvalues? | Binds to rvalues? |
|---|---|---|
| `T&` | ✓ | ✗ |
| `const T&` | ✓ | ✓ (that's why `const T&` was the universal "read-only" parameter before C++11) |
| `T&&` | ✗ | ✓ |

When several overloads match, an rvalue prefers `T&&` over `const T&`. **That preference is the whole mechanism of move semantics**: give a class two constructors, `T(const T&)` for lvalues (copy) and `T(T&&)` for rvalues (move), and the compiler picks the right one for every argument.

> ⚠️ **The most important rule in this chapter:** *a named rvalue reference is an lvalue.* In the last lines, `int&& r` binds to a temporary, but `r` itself has a name, so `take(r)` picks `int&`. Anything with a name can be used again later, so the compiler won't let it be stolen from implicitly. You'll see this rule cause bugs in 13.8.

Binding a temporary to `int&& r` (or `const int&`) also **extends the temporary's lifetime** to that of the reference, which is why `r += 1` is legal.

---

## 13.3 Move Constructor and Move Assignment

A move operation does three things:

1. **Take** the source's resource (copy the pointer, not the data).
2. **Leave the source empty**, in a state its destructor can handle (usually `nullptr`).
3. **Not throw**, so mark it `noexcept` (13.6 explains why it matters so much).

```cpp
// move_basics.cpp — a buffer with the full Rule of Five, every special member traced
#include <cstdio>
#include <cstring>
#include <utility>

class Buffer {
public:
    explicit Buffer(std::size_t n) : n_(n), data_(new float[n]()) {
        std::printf("    ctor        %p (%zu floats)\n", (void*)data_, n_);
    }
    ~Buffer() {
        std::printf("    dtor        %p%s\n", (void*)data_, data_ ? "" : " (empty, nothing to free)");
        delete[] data_;
    }
    // copy: allocate + copy every element
    Buffer(const Buffer& o) : n_(o.n_), data_(new float[o.n_]) {
        std::memcpy(data_, o.data_, n_ * sizeof(float));
        std::printf("    COPY ctor   %p <- %p  (%zu bytes copied)\n", (void*)data_, (void*)o.data_, n_ * sizeof(float));
    }
    Buffer& operator=(const Buffer& o) {
        std::printf("    COPY assign\n");
        Buffer tmp(o);                       // copy first (may throw), then swap in
        swap(tmp);
        return *this;
    }
    // move: steal the pointer, leave the source empty. No allocation, no copying.
    Buffer(Buffer&& o) noexcept : n_(o.n_), data_(o.data_) {
        o.n_ = 0;
        o.data_ = nullptr;                   // the source must no longer own it
        std::printf("    MOVE ctor   %p stolen\n", (void*)data_);
    }
    Buffer& operator=(Buffer&& o) noexcept {
        std::printf("    MOVE assign %p stolen, old %p freed\n", (void*)o.data_, (void*)data_);
        if (this != &o) {
            delete[] data_;                  // release what we owned
            n_ = o.n_;   data_ = o.data_;    // take theirs
            o.n_ = 0;    o.data_ = nullptr;  // leave them empty
        }
        return *this;
    }
    void swap(Buffer& o) noexcept { std::swap(n_, o.n_); std::swap(data_, o.data_); }

    float& operator[](std::size_t i) { return data_[i]; }
    std::size_t size() const { return n_; }
    bool empty() const { return data_ == nullptr; }
private:
    std::size_t n_;
    float* data_;
};

Buffer make(std::size_t n) { Buffer b(n); b[0] = 3.0f; return b; }

int main() {
    std::printf("1. Buffer a(1000):\n");
    Buffer a(1000);
    a[0] = 1.5f;

    std::printf("2. Buffer b = a;  (lvalue source -> copy)\n");
    Buffer b = a;

    std::printf("3. Buffer c = std::move(a);  (rvalue source -> move)\n");
    Buffer c = std::move(a);
    std::printf("   a.size() = %zu, a.empty() = %d, c[0] = %.1f\n", a.size(), a.empty(), c[0]);

    std::printf("4. b = c;  (copy assignment)\n");
    b = c;

    std::printf("5. b = make(500);  (temporary source -> move assignment)\n");
    b = make(500);
    std::printf("   b.size() = %zu, b[0] = %.1f\n", b.size(), b[0]);

    std::printf("6. a = std::move(c);  (reuse the moved-from a)\n");
    a = std::move(c);
    std::printf("   a[0] = %.1f\n", a[0]);

    std::printf("7. end of main:\n");
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 move_basics.cpp -o move_basics && ./move_basics
```
```
1. Buffer a(1000):
    ctor        0x55b27750b2c0 (1000 floats)
2. Buffer b = a;  (lvalue source -> copy)
    COPY ctor   0x55b27750c270 <- 0x55b27750b2c0  (4000 bytes copied)
3. Buffer c = std::move(a);  (rvalue source -> move)
    MOVE ctor   0x55b27750b2c0 stolen
   a.size() = 0, a.empty() = 1, c[0] = 1.5
4. b = c;  (copy assignment)
    COPY assign
    COPY ctor   0x55b27750d220 <- 0x55b27750b2c0  (4000 bytes copied)
    dtor        0x55b27750c270
5. b = make(500);  (temporary source -> move assignment)
    ctor        0x55b27750c270 (500 floats)
    MOVE assign 0x55b27750c270 stolen, old 0x55b27750d220 freed
    dtor        (nil) (empty, nothing to free)
   b.size() = 500, b[0] = 3.0
6. a = std::move(c);  (reuse the moved-from a)
    MOVE assign 0x55b27750b2c0 stolen, old (nil) freed
   a[0] = 1.5
7. end of main:
    dtor        (nil) (empty, nothing to free)
    dtor        0x55b27750c270
    dtor        0x55b27750b2c0
```

Follow the addresses. Block `…b2c0`, created in step 1, moves from `a` to `c` in step 3 and back to `a` in step 6. Its 4000 bytes are never copied, and it's freed exactly once at the end. Every moved-from object still has its destructor run (the `(nil)` lines), which is why the source *must* be left as `nullptr`.

```
 before:  a ──► [1.5 | 0 | …]        c = (nothing)
 c = std::move(a):
          a ──► nullptr               c ──► [1.5 | 0 | …]     (2 pointer writes, 0 bytes copied)
```

### The moved-from state

The standard library's rule for its own types: a moved-from object is in a **valid but unspecified state**. You may destroy it or assign it a new value. You may call functions that have no preconditions (`size()`, `empty()`, `clear()`). Don't *read* its value and expect anything in particular.

For your own types, **document** the moved-from state. For resource owners, "empty, like a default-constructed object" is the natural choice, and it's what `HostBuffer` and `DeviceBuffer` guarantee.

### Self-move assignment

`a = std::move(a)` is rare, but it does happen (for example `v[i] = std::move(v[j])` with `i == j`). A move assignment that frees `data_` and then reads `o.data_` would destroy the object's own data. The `if (this != &o)` check prevents it. GCC 13 even warns about the obvious case (`-Wself-move`, shown in the lab).

---

## 13.4 `std::move` Doesn't Move

`std::move` is badly named. It doesn't move anything. It's a **cast to an rvalue reference**, which makes overload resolution pick the move constructor or move assignment. The receiving function does the moving.

```cpp
// tracer.h — a tiny type that prints which special member function runs
#pragma once
#include <cstdio>
#include <string>
#include <utility>

struct Tracer {
    std::string name;
    explicit Tracer(std::string n) : name(std::move(n)) {}
    Tracer(const Tracer& o) : name(o.name) { std::printf("    copy ctor   (%s)\n", name.c_str()); }
    Tracer(Tracer&& o) noexcept : name(std::move(o.name)) { std::printf("    move ctor   (%s)\n", name.c_str()); }
    Tracer& operator=(const Tracer& o) { name = o.name; std::printf("    copy assign (%s)\n", name.c_str()); return *this; }
    Tracer& operator=(Tracer&& o) noexcept { name = std::move(o.name); std::printf("    move assign (%s)\n", name.c_str()); return *this; }
    ~Tracer() = default;
};
```

```cpp
// std_move.cpp — std::move doesn't move anything. It's a cast to an rvalue reference.
#include <cstdio>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "tracer.h"

// This is essentially the standard library's definition:
template <class T>
constexpr std::remove_reference_t<T>&& my_move(T&& x) noexcept {
    return static_cast<std::remove_reference_t<T>&&>(x);
}

int main() {
    std::printf("1. std::move alone does nothing:\n");
    Tracer a("a");
    std::move(a);                          // a cast whose result is thrown away
    std::printf("    a.name is still \"%s\"\n", a.name.c_str());

    std::printf("2. the MOVE happens in the constructor that receives the rvalue:\n");
    Tracer b = std::move(a);
    std::printf("    a.name is now \"%s\" (moved-from: valid but unspecified)\n", a.name.c_str());

    std::printf("3. my_move works the same way:\n");
    Tracer c = my_move(b);

    std::printf("4. moving from a const object silently COPIES:\n");
    const Tracer k("k");
    Tracer d = std::move(k);               // const Tracer&& can't bind to Tracer&&,
                                           // so overload resolution picks the copy ctor

    std::printf("5. std::move on an int is just a copy (nothing to steal):\n");
    int n = 5;
    int m = std::move(n);
    std::printf("    n = %d, m = %d\n", n, m);

    std::printf("6. moved-from standard types are valid and reusable:\n");
    std::vector<float> v(1000000, 1.0f);
    const float* before = v.data();
    std::vector<float> w = std::move(v);
    std::printf("    w.data() == old v.data()? %s  (the heap block changed owner)\n",
                w.data() == before ? "yes" : "no");
    std::printf("    v.size() = %zu after the move\n", v.size());
    v.assign(3, 2.0f);                     // assigning a new value is always fine
    std::printf("    after v.assign(3, 2.0f): v.size() = %zu\n", v.size());

    std::printf("7. the type of std::move(x) is T&&:\n");
    std::printf("    is_same<decltype(std::move(n)), int&&>: %d\n",
                std::is_same_v<decltype(std::move(n)), int&&>);
    std::printf("end of main:\n");
    (void)c; (void)d;
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 std_move.cpp -o std_move && ./std_move
```
```
std_move.cpp:18:14: warning: ignoring return value of 'constexpr ... std::move(_Tp&&) ...',
declared with attribute 'nodiscard' [-Wunused-result]
1. std::move alone does nothing:
    a.name is still "a"
2. the MOVE happens in the constructor that receives the rvalue:
    move ctor   (a)
    a.name is now "" (moved-from: valid but unspecified)
3. my_move works the same way:
    move ctor   (a)
4. moving from a const object silently COPIES:
    copy ctor   (k)
5. std::move on an int is just a copy (nothing to steal):
    n = 5, m = 5
6. moved-from standard types are valid and reusable:
    w.data() == old v.data()? yes  (the heap block changed owner)
    v.size() = 0 after the move
    after v.assign(3, 2.0f): v.size() = 3
7. the type of std::move(x) is T&&:
    is_same<decltype(std::move(n)), int&&>: 1
end of main:
```

Lessons:

1. **`std::move(a);` on its own line does nothing.** libstdc++ marks `std::move` `[[nodiscard]]`, so GCC warns about it.
2. The move happens only when something **receives** the rvalue: a move constructor, move assignment or a `T&&` parameter.
3. `my_move` shows the whole implementation: `static_cast<std::remove_reference_t<T>&&>(x)`. It generates **zero machine instructions**. (`T&&` with a deduced template parameter `T` is a *forwarding reference*, which binds to lvalues too. Chapter 17's variadic launch wrapper uses it.)
4. **`std::move` on a `const` object copies.** The result type is `const Tracer&&`, which can't bind to `Tracer&&` (the move constructor would have to modify the source), so `const Tracer&`, the copy constructor, wins. There's no error and no warning, just a silent copy. **Don't declare objects `const` if you plan to move from them.**
5. Moving a fundamental type (`int`, `float`, a raw pointer) is a copy. There is nothing to steal.
6. Moving a `std::vector` transfers the heap block: same `data()` pointer, new owner.

> **Read `std::move(x)` as "I'm done with `x`; you may take its contents."** It's a promise you make to the compiler. After it, treat `x` as empty until you assign it something new.

---

## 13.5 Return Value Optimization and Implicit Moves

Returning by value is the most common place objects change hands. Here's what actually happens in each case:

```cpp
// rvo.cpp — what happens when you return an object by value
#include <cstdio>
#include <utility>
#include "tracer.h"

Tracer prvalue()              { return Tracer("prvalue"); }   // guaranteed elision (C++17)
Tracer nrvo()                 { Tracer t("nrvo"); t.name += "!"; return t; }   // NRVO: usually elided
Tracer two_locals(bool f) {                                   // NRVO impossible:
    Tracer a("a"), b("b");                                    // which one to build in place?
    if (f) return a;                                          // -> implicit MOVE, not a copy
    return b;
}
Tracer from_param(Tracer t)   { return t; }                   // parameters: implicit move
Tracer pessimized()           { Tracer t("pess"); return std::move(t); }   // blocks NRVO!
Tracer from_member_of_local() {
    std::pair<Tracer, int> p{Tracer("member"), 1};
    return p.first;                                            // a member is NOT auto-moved: copy
}
Tracer from_member_moved() {
    std::pair<Tracer, int> p{Tracer("member2"), 1};
    return std::move(p.first);                                 // here std::move is right
}

int main() {
    std::printf("prvalue():\n");             { Tracer x = prvalue(); }
    std::printf("nrvo():\n");                { Tracer x = nrvo(); }
    std::printf("two_locals(true):\n");      { Tracer x = two_locals(true); }
    std::printf("from_param(Tracer(\"p\")):\n"); { Tracer x = from_param(Tracer("p")); }
    std::printf("pessimized():\n");          { Tracer x = pessimized(); }
    std::printf("from_member_of_local():\n");{ Tracer x = from_member_of_local(); }
    std::printf("from_member_moved():\n");   { Tracer x = from_member_moved(); }
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 rvo.cpp -o rvo && ./rvo
```
```
rvo.cpp:14:67: warning: moving a local object in a return statement prevents copy elision [-Wpessimizing-move]
   14 | Tracer pessimized()           { Tracer t("pess"); return std::move(t); }   // blocks NRVO!
      |                                                          ~~~~~~~~~^~~
rvo.cpp:14:67: note: remove 'std::move' call
prvalue():
nrvo():
two_locals(true):
    move ctor   (a)
from_param(Tracer("p")):
    move ctor   (p)
pessimized():
    move ctor   (pess)
from_member_of_local():
    move ctor   (member)
    copy ctor   (member)
from_member_moved():
    move ctor   (member2)
    move ctor   (member2)
```

(In the last two functions, the first `move ctor` line is the `Tracer` temporary being moved into the `pair`. The second line is the return.)

| Return statement | What happens | Cost |
|---|---|---|
| `return T(...);` (prvalue) | **RVO, guaranteed** since C++17: built directly in the caller | free |
| `return local;` (one named local) | **NRVO**: allowed, and GCC/Clang do it whenever they can | free |
| `return a;` or `return b;` (several locals) | NRVO impossible → **implicit move** (a returned local is treated as an rvalue) | one move |
| `return param;` (by-value parameter) | Never elided → **implicit move** | one move |
| `return std::move(local);` | **Blocks** NRVO → forced move. `-Wpessimizing-move` warns | one move instead of free |
| `return obj.member;` / `return p.first;` | Members aren't implicitly moved → **copy** | full copy |
| `return std::move(obj.member);` | Correct use of `std::move` in a return | one move |

With `-fno-elide-constructors` (which turns off optional elision), `nrvo()` shows a `move ctor` while `prvalue()` still shows nothing: only RVO for prvalues is *guaranteed*.

Rules of thumb:

- **Return locals by name.** Never write `return std::move(local);`.
- Use `std::move` in a `return` only for things that aren't plain local names: members, elements of local containers, or a `?:` expression (see `pick()` in the lab).
- This is why, with a move constructor, Chapter 12's "obvious" `clone()` (`return copy;`) finally compiles: the compiler requires a copy *or move* constructor to exist, even when it then elides it.

---

## 13.6 `noexcept`: Why `std::vector` Might Copy Anyway

When a `std::vector` grows, it allocates a larger block and transfers every element over. `push_back` promises the **strong exception guarantee** (Chapter 12): if anything throws, the vector is unchanged. Moving elements is fine for that promise only if a move can't throw halfway, because by then the old elements would already be gutted. So the vector checks `std::is_nothrow_move_constructible_v<T>`:

- **`true`** → move each element (cheap)
- **`false`** and the type is copyable → **copy** each element (the old ones stay intact if a copy throws)

```cpp
// noexcept_vector.cpp — std::vector only MOVES elements during reallocation
// if the move constructor is noexcept. Otherwise it copies (to keep the strong guarantee).
#include <chrono>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>

int copies = 0, moves = 0;

// IsNoexcept chooses whether the move constructor promises not to throw
template <bool IsNoexcept>
class Payload {
public:
    explicit Payload(std::size_t n) : n_(n), p_(new float[n]()) {}
    ~Payload() { delete[] p_; }
    Payload(const Payload& o) : n_(o.n_), p_(new float[o.n_]) {
        std::memcpy(p_, o.p_, n_ * sizeof(float)); ++copies;
    }
    Payload(Payload&& o) noexcept(IsNoexcept) : n_(o.n_), p_(o.p_) {
        o.n_ = 0; o.p_ = nullptr; ++moves;
    }
    Payload& operator=(const Payload&) = delete;     // not needed for this demo
    Payload& operator=(Payload&&) = delete;
private:
    std::size_t n_;
    float* p_;
};

template <class T>
void grow(const char* label) {
    copies = moves = 0;
    auto t0 = std::chrono::steady_clock::now();
    std::vector<T> v;                                // no reserve: let it reallocate
    for (int i = 0; i < 1000; ++i) v.emplace_back(16384);   // 64 KB each
    auto t1 = std::chrono::steady_clock::now();
    std::printf("%-26s nothrow-movable=%d  copies=%-5d moves=%-5d %7.2f ms\n", label,
                std::is_nothrow_move_constructible_v<T>, copies, moves,
                std::chrono::duration<double, std::milli>(t1 - t0).count());
}

int main() {
    grow<Payload<true>>("(warm-up run)");           // first run pays page-fault costs
    grow<Payload<true>>("move ctor noexcept");
    grow<Payload<false>>("move ctor may throw");

    // the same rule in one function: std::move_if_noexcept
    Payload<false> a(4);
    copies = moves = 0;
    Payload<false> b = std::move_if_noexcept(a);
    std::printf("move_if_noexcept on a throwing-move type: copies=%d moves=%d\n", copies, moves);
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 noexcept_vector.cpp -o noexcept_vector && ./noexcept_vector
```
```
(warm-up run)              nothrow-movable=1  copies=0     moves=1023    39.84 ms
move ctor noexcept         nothrow-movable=1  copies=0     moves=1023     8.04 ms
move ctor may throw        nothrow-movable=0  copies=1023  moves=0       18.74 ms
move_if_noexcept on a throwing-move type: copies=1 moves=0
```

The **only** difference between the two types is the word `noexcept` (here `noexcept(IsNoexcept)`; `noexcept(expr)` makes it conditional). Without it, the vector ignored the perfectly good move constructor and deep-copied 1023 elements of 64 KB each, more than doubling the run time. The times include allocating the 1000 buffers themselves; the gap is all reallocation copying. (The first run pays one-time page-fault costs, so it's discarded.)

`std::move_if_noexcept(x)` packages the same decision for your own code.

Rules:

- **Mark move constructors, move assignments and `swap` `noexcept`.** For resource owners they only shuffle pointers, so it's true.
- Destructors are already implicitly `noexcept` (Chapter 12).
- `= default` move operations are `noexcept` automatically when all members' moves are.
- Check with `static_assert(std::is_nothrow_move_constructible_v<MyType>);`. This is a cheap, permanent regression test.

---

## 13.7 The Rule of Five, and When Moves Are Generated

> **Rule of Five:** a class that manages a resource directly should declare all five special members: destructor, copy constructor, copy assignment, **move constructor**, **move assignment**. Define them, `= default` them or `= delete` them, but decide each one deliberately.

For GPU owners the decision is always the same: **copies deleted, moves implemented and `noexcept`.**

The generation rules from Chapter 12's table have a trap: **declaring a destructor or any copy operation suppresses the implicit move operations**, and then `std::move` silently falls back to copying.

```cpp
// special_members.cpp — when does the compiler generate move operations?
#include <cstdio>
#include <type_traits>
#include <utility>
#include "tracer.h"

struct Zero {                         // Rule of Zero: declares nothing
    Tracer t{"zero"};
};
struct WithDtor {                     // a user-declared destructor (even an empty one!)
    Tracer t{"dtor"};                 // suppresses the implicit move operations
    ~WithDtor() {}
};
struct WithDtorFixed {                // ...unless you ask for them back with = default
    Tracer t{"fixed"};
    ~WithDtorFixed() {}
    WithDtorFixed() = default;
    WithDtorFixed(const WithDtorFixed&) = default;
    WithDtorFixed& operator=(const WithDtorFixed&) = default;
    WithDtorFixed(WithDtorFixed&&) noexcept = default;
    WithDtorFixed& operator=(WithDtorFixed&&) noexcept = default;
};
struct CopyDeleted {                  // Chapter 12 style: copies deleted, no moves declared
    Tracer t{"nocopy"};
    CopyDeleted() = default;
    CopyDeleted(const CopyDeleted&) = delete;
    CopyDeleted& operator=(const CopyDeleted&) = delete;
};
struct MoveOnly {                     // the GPU-buffer shape: move yes, copy no
    Tracer t{"moveonly"};
    MoveOnly() = default;
    MoveOnly(MoveOnly&&) noexcept = default;
    MoveOnly& operator=(MoveOnly&&) noexcept = default;
    // declaring the moves deletes the implicit copies automatically
};

template <class T>
void row(const char* name) {
    std::printf("%-14s copy-constructible=%d  move-constructible=%d  nothrow-move=%d\n", name,
                std::is_copy_constructible_v<T>, std::is_move_constructible_v<T>,
                std::is_nothrow_move_constructible_v<T>);
}

int main() {
    row<Zero>("Zero");
    row<WithDtor>("WithDtor");
    row<WithDtorFixed>("WithDtorFixed");
    row<CopyDeleted>("CopyDeleted");
    row<MoveOnly>("MoveOnly");

    std::printf("\nstd::move on each:\n");
    { Zero a;          std::printf("  Zero:\n");          Zero b = std::move(a); }
    { WithDtor a;      std::printf("  WithDtor:\n");      WithDtor b = std::move(a); }
    { WithDtorFixed a; std::printf("  WithDtorFixed:\n"); WithDtorFixed b = std::move(a); }
    { MoveOnly a;      std::printf("  MoveOnly:\n");      MoveOnly b = std::move(a); }
#ifdef TRY_COPY_MOVEONLY
    { MoveOnly a; MoveOnly b = a; }
#endif
#ifdef TRY_MOVE_COPYDELETED
    { CopyDeleted a; CopyDeleted b = std::move(a); }
#endif
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 special_members.cpp -o special_members && ./special_members
```
```
Zero           copy-constructible=1  move-constructible=1  nothrow-move=1
WithDtor       copy-constructible=1  move-constructible=1  nothrow-move=0
WithDtorFixed  copy-constructible=1  move-constructible=1  nothrow-move=1
CopyDeleted    copy-constructible=0  move-constructible=0  nothrow-move=0
MoveOnly       copy-constructible=0  move-constructible=1  nothrow-move=1

std::move on each:
  Zero:
    move ctor   (zero)
  WithDtor:
    copy ctor   (dtor)
  WithDtorFixed:
    move ctor   (fixed)
  MoveOnly:
    move ctor   (moveonly)
```
```
-DTRY_COPY_MOVEONLY:    special_members.cpp:57:32: error: use of deleted function 'MoveOnly::MoveOnly(const MoveOnly&)'
-DTRY_MOVE_COPYDELETED: special_members.cpp:60:49: error: use of deleted function 'CopyDeleted::CopyDeleted(const CopyDeleted&)'
```

Read the `WithDtor` row carefully. It reports `move-constructible=1`, yet moving it **copies**. "Move-constructible" only means "constructible from an rvalue", and `const T&` accepts rvalues. An empty `~WithDtor() {}`, perhaps added for a debug print, quietly turned every move of this class into a deep copy. It also made the class *not* nothrow-movable, so a `std::vector` of it copies on growth too.

`CopyDeleted` (Chapter 12's `UniqueBuffer` shape) is neither copyable nor movable. That's why you couldn't return a named one.

The complete table:

| You declare… | Copy ctor / assign | Move ctor / assign |
|---|---|---|
| Nothing (Rule of Zero) | generated | generated |
| Destructor | generated (deprecated) | **not declared** → rvalues copy |
| Copy ctor or copy assign | yours / generated (deprecated) | **not declared** → rvalues copy |
| Copies `= delete` | deleted | **not declared** → rvalues don't compile |
| Move ctor or move assign | **deleted** | yours / the other one **not declared** |

The last row is how `MoveOnly` gets its copies deleted for free. It's still clearer to write `= delete` explicitly, as our buffers do.

**Prefer the Rule of Zero.** A class whose members are movable owners (`std::vector`, `std::string`, `HostBuffer`, `DeviceBuffer`, `Stream`) gets correct, `noexcept` moves without writing anything. A `Layer` holding `DeviceBuffer<float> weights_, bias_;` is automatically move-only. Write the five only in the small classes that hold a raw handle.

---

## 13.8 Passing Objects Into Functions: Sink Parameters

A **sink** function keeps its argument: a constructor storing a name, a `set_weights()`, `vector::push_back`. What parameter type should it take?

```cpp
// sink.cpp — passing objects INTO functions that keep them ("sink" parameters)
#include <cstdio>
#include <utility>
#include "tracer.h"

class Model {
public:
    // A) const&: always copies into the member, even when the caller passes a temporary
    void set_a(const Tracer& w) { weights_ = w; }

    // B) && but forgot std::move: inside the function, w has a NAME, so it's an lvalue
    void set_b(Tracer&& w) { weights_ = w; }

    // C) && with std::move: moves. But now lvalue arguments don't compile
    void set_c(Tracer&& w) { weights_ = std::move(w); }

    // D) by value + std::move: one function, works for both, at most one copy
    void set_d(Tracer w) { weights_ = std::move(w); }

private:
    Tracer weights_{"empty"};
};

int main() {
    Model m;
    Tracer w("w");

    std::printf("A const&,  lvalue:\n");          m.set_a(w);
    std::printf("A const&,  temporary:\n");       m.set_a(Tracer("tmpA"));
    std::printf("B && no move, temporary:\n");    m.set_b(Tracer("tmpB"));
    std::printf("C && + move, temporary:\n");     m.set_c(Tracer("tmpC"));
    std::printf("D by value, lvalue:\n");         m.set_d(w);
    std::printf("D by value, temporary:\n");      m.set_d(Tracer("tmpD"));
    std::printf("D by value, std::move(w):\n");   m.set_d(std::move(w));
#ifdef TRY_LVALUE_TO_RREF
    m.set_c(w);
#endif
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 sink.cpp -o sink && ./sink
```
```
A const&,  lvalue:
    copy assign (w)
A const&,  temporary:
    copy assign (tmpA)
B && no move, temporary:
    copy assign (tmpB)
C && + move, temporary:
    move assign (tmpC)
D by value, lvalue:
    copy ctor   (w)
    move assign (w)
D by value, temporary:
    move assign (tmpD)
D by value, std::move(w):
    move ctor   (w)
    move assign (w)
```
```
-DTRY_LVALUE_TO_RREF: sink.cpp:36:13: error: cannot bind rvalue reference of type 'Tracer&&' to lvalue of type 'Tracer'
```

| Style | lvalue argument | rvalue argument | Verdict |
|---|---|---|---|
| A `const T&` | 1 copy | 1 copy (wasted) | Fine for read-only parameters, wrong for sinks |
| B `T&&`, no `std::move` | won't compile | **1 copy**: `w` has a name, so it's an lvalue (13.2!) | Bug |
| C `T&&` + `std::move` | won't compile | 1 move | Optimal, but rvalues only. Pair it with a `const T&` overload |
| D by value + `std::move` | 1 copy + 1 move | 1 move (+ elided temp) | **Simple and nearly optimal: the usual choice** |

Guidelines:

- **Read-only parameter:** `const T&` (Chapter 4). Most functions.
- **Sink parameter for a copyable type:** take **by value** and `std::move` it into place.
- **Move-only types** (`HostBuffer`, `DeviceBuffer`): by value works too. The caller *must* write `std::move(buf)` or pass a temporary, which makes the ownership transfer visible at the call site: `model.set_weights(std::move(w));`.
- Inside any function, every `T&&` parameter is an lvalue: **`std::move` it at its last use.**

---

## 13.9 Two Bugs in Hand-Written Moves

Using Chapter 12's tracking fake runtime, here are the two mistakes everyone makes once:

```cpp
// move_bugs.cpp — two classic mistakes in hand-written move operations
#include <cstdio>
#include <utility>
#include "fake_cuda.h"

// Bug 1: the move constructor copies the pointer but forgets to clear the source
class LeakyMoveBuffer {
public:
    explicit LeakyMoveBuffer(std::size_t n) { cudaMalloc(reinterpret_cast<void**>(&p_), n * 4); }
    LeakyMoveBuffer(LeakyMoveBuffer&& o) noexcept : p_(o.p_) {}      // o.p_ still set!
    ~LeakyMoveBuffer() {
        if (cudaError_t e = cudaFree(p_); e != cudaSuccess)
            std::printf("  ~LeakyMoveBuffer: cudaFree(%p) -> %s  <-- double free\n",
                        (void*)p_, cudaGetErrorString(e));
    }
private:
    float* p_ = nullptr;
};

// Bug 2: the destructor doesn't expect the moved-from (null) state
class UncheckedStream {
public:
    UncheckedStream() { cudaStreamCreate(&s_); }
    UncheckedStream(UncheckedStream&& o) noexcept : s_(std::exchange(o.s_, nullptr)) {}
    ~UncheckedStream() {
        if (cudaError_t e = cudaStreamDestroy(s_); e != cudaSuccess)    // s_ may be nullptr
            std::printf("  ~UncheckedStream: cudaStreamDestroy(%p) -> %s\n",
                        (void*)s_, cudaGetErrorString(e));
    }
private:
    cudaStream_t s_ = nullptr;
};

int main() {
    std::printf("bug 1: source not cleared\n");
    {
        LeakyMoveBuffer a(1024);
        LeakyMoveBuffer b = std::move(a);
    }
    fake::report("bug 1");
    fake::reset();

    std::printf("bug 2: moved-from state not handled\n");
    {
        UncheckedStream s;
        UncheckedStream t = std::move(s);
    }
    fake::report("bug 2");
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 move_bugs.cpp -o move_bugs && ./move_bugs
```
```
bug 1: source not cleared
  ~LeakyMoveBuffer: cudaFree(0x561db1b77300) -> invalid argument  <-- double free
[fake GPU bug 1] live: 0 allocs, 0 streams | mallocs=1 frees=1 memcpys=0 (0 MiB)
bug 2: moved-from state not handled
  ~UncheckedStream: cudaStreamDestroy((nil)) -> invalid resource handle
[fake GPU bug 2] live: 0 allocs, 0 streams | mallocs=0 frees=0 memcpys=0 (0 MiB)
```

1. **Forgetting to clear the source** turns a move into a shallow copy, which is Chapter 12's double free again. With the real runtime the second `cudaFree` on the same pointer returns an error at best. At worst the pointer has already been re-issued by a later `cudaMalloc`, and you free someone else's buffer.
2. **Destructors must handle the moved-from state.** `cudaFree(nullptr)` and `free(nullptr)` are defined no-ops, but `cudaStreamDestroy(nullptr)`, `cudaEventDestroy(nullptr)` and most library `destroy` functions are **not**. Guard them: `if (s_) cudaStreamDestroy(s_);`.

`std::exchange(member, nullptr)` writes the new value and returns the old one in one expression, so "take and clear" can't be half-done. That's why the lab code uses it.

---

## 13.10 Lab Centerpiece: Movable `HostBuffer<T>` ⭐

The curriculum lab: *add move operations to `HostBuffer<T>`, store several of them in a `std::vector`, and count how many allocations happen.*

The changes from Chapter 12 are inside the `NEW in Chapter 13` block: the move constructor, the move assignment, `swap`, `reset()`, and `clone()` simplified to the obvious version. Instrumentation counters were added for the lab.

```cpp
// host_buffer.h — Chapter 13 version: Chapter 12's HostBuffer<T> plus move operations.
// Movable, not copyable: exactly one owner at a time, and ownership can be handed over for free.
#pragma once
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <new>
#include <type_traits>
#include <utility>

template <class T>
class HostBuffer {
    static_assert(std::is_trivially_copyable_v<T>,
                  "HostBuffer holds plain data that can be memcpy'd (and later sent to a GPU)");
public:
    static constexpr std::size_t kAlignment = 256;

    HostBuffer() = default;

    explicit HostBuffer(std::size_t count) : count_(count) {
        if (count == 0) return;
        std::size_t bytes = round_up(count * sizeof(T), kAlignment);
        data_ = static_cast<T*>(std::aligned_alloc(kAlignment, bytes));
        if (!data_) throw std::bad_alloc();
        std::memset(data_, 0, bytes);
        ++live_; ++allocations_;
    }

    ~HostBuffer() { reset(); }

    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;

    // ── NEW in Chapter 13 ─────────────────────────────────────────────
    // Move constructor: take the source's pointer, leave the source empty.
    // No allocation, no memcpy, can't fail -> noexcept.
    HostBuffer(HostBuffer&& other) noexcept
        : count_(std::exchange(other.count_, 0)),
          data_(std::exchange(other.data_, nullptr)) {
        ++moves_;
    }

    // Move assignment: free what we own, then take the source's pointer.
    HostBuffer& operator=(HostBuffer&& other) noexcept {
        if (this != &other) {                       // self-move must not free our own data
            reset();
            count_ = std::exchange(other.count_, 0);
            data_  = std::exchange(other.data_, nullptr);
            ++moves_;
        }
        return *this;
    }

    void swap(HostBuffer& other) noexcept {
        std::swap(count_, other.count_);
        std::swap(data_, other.data_);
    }
    friend void swap(HostBuffer& a, HostBuffer& b) noexcept { a.swap(b); }

    void reset() noexcept {                         // release now; become empty
        if (data_) { std::free(data_); --live_; }
        data_ = nullptr;
        count_ = 0;
    }

    // With a move constructor, the "obvious" clone from Chapter 12 now compiles:
    // returning a named local uses NRVO, or at worst a cheap move.
    HostBuffer clone() const {
        HostBuffer copy(count_);
        if (count_) std::memcpy(copy.data_, data_, bytes());
        bytes_copied_ += bytes();
        return copy;
    }
    // ──────────────────────────────────────────────────────────────────

    T&       operator[](std::size_t i)       { assert(i < count_); return data_[i]; }
    const T& operator[](std::size_t i) const { assert(i < count_); return data_[i]; }

    T*          data()        { return data_; }
    const T*    data()  const { return data_; }
    std::size_t size()  const { return count_; }
    std::size_t bytes() const { return count_ * sizeof(T); }
    bool        empty() const { return count_ == 0; }

    T*       begin()       { return data_; }
    T*       end()         { return data_ + count_; }
    const T* begin() const { return data_; }
    const T* end()   const { return data_ + count_; }

    // instrumentation for the lab
    static int live()               { return live_; }
    static int allocations()        { return allocations_; }
    static int moves()              { return moves_; }
    static std::size_t bytes_copied() { return bytes_copied_; }
    static void reset_counters()    { allocations_ = moves_ = 0; bytes_copied_ = 0; }

private:
    static std::size_t round_up(std::size_t x, std::size_t a) { return (x + a - 1) / a * a; }

    std::size_t count_ = 0;
    T* data_ = nullptr;
    static inline int live_ = 0, allocations_ = 0, moves_ = 0;
    static inline std::size_t bytes_copied_ = 0;
};
```

```cpp
// lab_host_buffer.cpp — Chapter 13 lab: moves in action, allocations counted
#include <algorithm>
#include <cstdio>
#include <vector>
#include "host_buffer.h"

using Buf = HostBuffer<float>;

void counters(const char* label) {
    std::printf("  %-44s allocations=%-3d moves=%-3d MiB copied=%zu  live=%d\n", label,
                Buf::allocations(), Buf::moves(), Buf::bytes_copied() >> 20, Buf::live());
    Buf::reset_counters();
}

Buf make_filled(std::size_t n, float v) {           // returns a NAMED local
    Buf b(n);
    std::fill(b.begin(), b.end(), v);
    return b;
}

Buf pick(bool first, std::size_t n) {               // two named locals: implicit move
    Buf a(n), b(n);
    a[0] = 1; b[0] = 2;
    return first ? std::move(a) : std::move(b);     // ?: isn't a plain name: std::move needed
}

int main() {
    const std::size_t n = 4 << 20;                  // 4M floats = 16 MiB per buffer

    std::printf("1. moving ownership\n");
    {
        Buf a = make_filled(n, 1.0f);
        counters("make_filled (NRVO)");
        float* p = a.data();
        Buf b = std::move(a);
        std::printf("  b owns a's old block? %s   a.empty()=%d a.data()=%p\n",
                    b.data() == p ? "yes" : "no", a.empty(), (void*)a.data());
        counters("Buf b = std::move(a)");
        a = make_filled(8, 3.0f);                   // a moved-from object can be reused
        std::printf("  reused a: size=%zu a[0]=%.1f\n", a.size(), a[0]);
        counters("a = make_filled(8, 3.0f)");
        Buf c = pick(false, n);
        std::printf("  pick(false): c[0]=%.1f\n", c[0]);
        counters("pick (implicit move)");
        b = std::move(b);                           // self-move: must not destroy the data
        std::printf("  after b = std::move(b): b.size()=%zu b[5]=%.1f\n", b.size(), b[5]);
    }
    counters("end of scope");

    std::printf("2. eight 16 MiB buffers in a std::vector\n");
    {
        std::vector<Buf> v;
        for (int i = 0; i < 8; ++i) v.push_back(Buf(n));
        counters("push_back x8 (no reserve)");
    }
    {
        std::vector<Buf> v;
        v.reserve(8);
        for (int i = 0; i < 8; ++i) v.emplace_back(n);
        counters("reserve(8) + emplace_back x8");
    }

    std::printf("3. swapping and sorting buffers\n");
    {
        Buf ping(n), pong(n);
        ping[0] = 1; pong[0] = 2;
        for (int step = 0; step < 100; ++step) std::swap(ping, pong);   // ping-pong
        std::printf("  after 100 swaps: ping[0]=%.0f pong[0]=%.0f\n", ping[0], pong[0]);
        counters("100 x std::swap");
        for (int step = 0; step < 100; ++step) {
            using std::swap;                        // the "std::swap two-step":
            swap(ping, pong);                       // finds our friend swap if there is one
        }
        counters("100 x swap (two-step, member swap)");

        std::vector<Buf> v;
        for (int i = 0; i < 1000; ++i) { v.emplace_back(16); v.back()[0] = float((i * 7919) % 1000); }
        Buf::reset_counters();
        std::sort(v.begin(), v.end(), [](const Buf& a, const Buf& b) { return a[0] < b[0]; });
        std::printf("  sorted? %s\n", std::is_sorted(v.begin(), v.end(),
                    [](const Buf& a, const Buf& b) { return a[0] < b[0]; }) ? "yes" : "no");
        counters("std::sort 1000 buffers");
    }

    std::printf("4. a deliberate deep copy\n");
    {
        Buf a = make_filled(n, 2.0f);
        Buf::reset_counters();
        Buf b = a.clone();
        b[0] = 9;
        std::printf("  a[0]=%.0f b[0]=%.0f\n", a[0], b[0]);
        counters("a.clone()");
    }
    std::printf("live buffers at exit: %d\n", Buf::live());
#ifdef TRY_COPY
    Buf x(4); Buf y = x;
#endif
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 lab_host_buffer.cpp -o lab_host_buffer && ./lab_host_buffer
```
```
lab_host_buffer.cpp:45:11: warning: moving 'b' of type 'Buf' {aka 'HostBuffer<float>'} to itself [-Wself-move]
1. moving ownership
  make_filled (NRVO)                           allocations=1   moves=0   MiB copied=0  live=1
  b owns a's old block? yes   a.empty()=1 a.data()=(nil)
  Buf b = std::move(a)                         allocations=0   moves=1   MiB copied=0  live=1
  reused a: size=8 a[0]=3.0
  a = make_filled(8, 3.0f)                     allocations=1   moves=1   MiB copied=0  live=2
  pick(false): c[0]=2.0
  pick (implicit move)                         allocations=2   moves=1   MiB copied=0  live=3
  after b = std::move(b): b.size()=4194304 b[5]=1.0
  end of scope                                 allocations=0   moves=0   MiB copied=0  live=0
2. eight 16 MiB buffers in a std::vector
  push_back x8 (no reserve)                    allocations=8   moves=15  MiB copied=0  live=8
  reserve(8) + emplace_back x8                 allocations=8   moves=0   MiB copied=0  live=8
3. swapping and sorting buffers
  after 100 swaps: ping[0]=1 pong[0]=2
  100 x std::swap                              allocations=2   moves=300 MiB copied=0  live=2
  100 x swap (two-step, member swap)           allocations=0   moves=0   MiB copied=0  live=2
  sorted? yes
  std::sort 1000 buffers                       allocations=0   moves=4720 MiB copied=0  live=1002
4. a deliberate deep copy
  a[0]=2 b[0]=9
  a.clone()                                    allocations=1   moves=0   MiB copied=16  live=2
live buffers at exit: 0
```

Valgrind (`All heap blocks were freed`) and ASan + UBSan report a clean run. Copying is still a compile error:

```
lab_host_buffer.cpp:96:23: error: use of deleted function 'HostBuffer<T>::HostBuffer(const HostBuffer<T>&) [with T = float]'
```

### Reading the counters

| Scenario | Copy-only `DeepBuffer` (13.1) | Movable `HostBuffer` |
|---|---|---|
| Return one of two locals | 3 allocations, 16 MiB copied | 2 allocations, 1 move, 0 copied |
| 8 buffers via `push_back`, no `reserve` | 8 + 7 extra copies (~112 MiB for 4 buffers; worse for 8) | **8 allocations, 15 moves, 0 bytes copied** |
| Same with `reserve(8)` + `emplace_back` | — | 8 allocations, 0 moves |
| Swap | 3 allocations + 3 full copies | `std::swap`: 3 moves. Member `swap`: 0 |
| Sort 1000 buffers | a deep copy (allocation + memcpy) for every element shuffle | 4720 moves, 0 allocations |

Notes:

- **15 moves** = 8 temporaries moved into the vector + 7 relocations during growth (1 + 2 + 4). Each move is two pointer-sized writes. `reserve` plus `emplace_back` (which constructs the element in place from the constructor arguments) removes even those.
- **`std::swap` vs the two-step.** Generic `std::swap(a, b)` is three moves through a temporary. Writing `using std::swap; swap(a, b);` lets argument-dependent lookup find our `friend swap`, which swaps the two members directly. The two-step is the idiom to use in generic code.
- **`pick()`** returns `first ? std::move(a) : std::move(b)`. A `?:` expression isn't a plain local name, so the implicit move of 13.5 doesn't apply, and `std::move` is correct here.
- **The moved-from `a` was reused**: assigning a new buffer to it is always legal.
- **Deep copies still exist**, but only when you write `clone()`, and the counter shows exactly 16 MiB.

> 🎯 **CUDA alert:** `std::vector<HostBuffer<float>>` is now a practical way to hold per-batch or per-stream staging buffers. Combine it with Chapter 12's `PinnedBuffer` idea for a pool of page-locked buffers, one per CUDA stream, which is a standard pattern for overlapping transfers with compute.

---

## 13.11 Movable `DeviceBuffer<T>` and `Stream`

The curriculum's CUDA connection: *GPU buffers should be movable but not copyable. Moving transfers ownership of the device pointer without a `cudaMemcpy`.*

The fake runtime now also counts `cudaMemcpy` calls and bytes:

```cpp
// fake_cuda.h — Chapter 12's tracking fake CUDA runtime, now also counting cudaMemcpy
// calls and bytes, so we can see that moving a buffer copies nothing.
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
inline int memcpy_calls = 0;
inline std::size_t memcpy_bytes = 0;
inline int fail_after = -1;     // test hook: make the Nth cudaMalloc from now fail (-1 = never)

inline void report(const char* when) {
    std::printf("[fake GPU %s] live: %zu allocs, %d streams | mallocs=%d frees=%d "
                "memcpys=%d (%zu MiB)\n",
                when, allocations.size(), live_streams, mallocs, frees,
                memcpy_calls, memcpy_bytes >> 20);
}
inline void reset() { allocations.clear(); live_bytes = peak_bytes = 0;
                      mallocs = frees = live_streams = live_events = 0;
                      memcpy_calls = 0; memcpy_bytes = 0; fail_after = -1; }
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
    ++fake::memcpy_calls;
    fake::memcpy_bytes += bytes;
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

```cpp
// device_buffer.h — Chapter 13 version: GPU owners that are MOVABLE but not copyable.
// Moving hands over the device pointer / stream handle: no cudaMalloc, no cudaMemcpy.
#pragma once
#include <cstdio>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include "fake_cuda.h"          // real GPU: #include <cuda_runtime.h>

#define CUDA_THROW_IF(call)                                                        \
    do {                                                                           \
        cudaError_t err_ = (call);                                                 \
        if (err_ != cudaSuccess)                                                   \
            throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(err_)); \
    } while (0)

#define CUDA_WARN_IF(call)                                                         \
    do {                                                                           \
        cudaError_t err_ = (call);                                                 \
        if (err_ != cudaSuccess)                                                   \
            std::fprintf(stderr, "warning: %s failed: %s\n", #call, cudaGetErrorString(err_)); \
    } while (0)

template <class T>
struct DeviceSpan { T* data; std::size_t size; };

template <class T>
class DeviceBuffer {
    static_assert(std::is_trivially_copyable_v<T>, "device buffers hold plain data");
public:
    DeviceBuffer() = default;                                   // empty: owns nothing
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        CUDA_THROW_IF(cudaMalloc(reinterpret_cast<void**>(&ptr_), count * sizeof(T)));
    }
    ~DeviceBuffer() { CUDA_WARN_IF(cudaFree(ptr_)); }           // cudaFree(nullptr) is a no-op

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& o) noexcept
        : ptr_(std::exchange(o.ptr_, nullptr)), count_(std::exchange(o.count_, 0)) {}
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) {
            CUDA_WARN_IF(cudaFree(ptr_));                       // release ours first
            ptr_   = std::exchange(o.ptr_, nullptr);
            count_ = std::exchange(o.count_, 0);
        }
        return *this;
    }
    friend void swap(DeviceBuffer& a, DeviceBuffer& b) noexcept {
        std::swap(a.ptr_, b.ptr_);
        std::swap(a.count_, b.count_);
    }

    void upload(const T* host, std::size_t count) {
        if (count > count_) throw std::length_error("upload larger than buffer");
        CUDA_THROW_IF(cudaMemcpy(ptr_, host, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    void download(T* host, std::size_t count) const {
        if (count > count_) throw std::length_error("download larger than buffer");
        CUDA_THROW_IF(cudaMemcpy(host, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    T*            get() const   { return ptr_; }
    std::size_t   size() const  { return count_; }
    std::size_t   bytes() const { return count_ * sizeof(T); }
    bool          empty() const { return ptr_ == nullptr; }
    DeviceSpan<T> span() const  { return {ptr_, count_}; }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

class Stream {
public:
    Stream() { CUDA_THROW_IF(cudaStreamCreate(&s_)); }
    ~Stream() { if (s_) CUDA_WARN_IF(cudaStreamDestroy(s_)); }  // a moved-from Stream holds nullptr:
                                                                // destroying nullptr is an ERROR
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    Stream(Stream&& o) noexcept : s_(std::exchange(o.s_, nullptr)) {}
    Stream& operator=(Stream&& o) noexcept {
        if (this != &o) {
            if (s_) CUDA_WARN_IF(cudaStreamDestroy(s_));
            s_ = std::exchange(o.s_, nullptr);
        }
        return *this;
    }
    cudaStream_t get() const { return s_; }
    void sync() const { CUDA_THROW_IF(cudaStreamSynchronize(s_)); }
private:
    cudaStream_t s_ = nullptr;
};
```

The demo compares the move-only `DeviceBuffer` with a copyable "device vector" that has no move constructor (like an old-style or naively written `thrust::device_vector`). It also builds weights with a factory, ping-pongs activations through 10 layers, and keeps a pool of streams:

```cpp
// device_moves.cpp — move-only GPU buffers vs a deep-copying "device vector"
#include <cstdio>
#include <vector>
#include "device_buffer.h"

// A copyable device array, like thrust::device_vector: copying = cudaMalloc + cudaMemcpy D2D.
// It has NO move constructor, so every hand-over is a full device copy.
class CopyingDeviceArray {
public:
    explicit CopyingDeviceArray(std::size_t n) : n_(n) {
        CUDA_THROW_IF(cudaMalloc(reinterpret_cast<void**>(&p_), n * sizeof(float)));
    }
    CopyingDeviceArray(const CopyingDeviceArray& o) : CopyingDeviceArray(o.n_) {
        CUDA_THROW_IF(cudaMemcpy(p_, o.p_, n_ * sizeof(float), cudaMemcpyDeviceToDevice));
    }
    CopyingDeviceArray& operator=(const CopyingDeviceArray&) = delete;   // not needed here
    ~CopyingDeviceArray() { CUDA_WARN_IF(cudaFree(p_)); }
private:
    float* p_ = nullptr;
    std::size_t n_;
};

// A factory returning a named local: legal now that DeviceBuffer is movable
DeviceBuffer<float> upload_layer(std::size_t n, float value) {
    std::vector<float> host(n, value);
    DeviceBuffer<float> d(n);
    d.upload(host.data(), n);
    return d;                                          // NRVO or move: never a cudaMemcpy
}

// "kernel": out = in * 2 (simulated on the host, through the raw pointers)
void scale_kernel(DeviceSpan<const float> in, DeviceSpan<float> out) {
    for (std::size_t i = 0; i < out.size; ++i) out.data[i] = in.data[i] * 2.0f;
}

int main() {
    const std::size_t n = 1 << 20;                     // 1M floats = 4 MiB per layer

    std::printf("1. 8 layers stored in std::vector (no reserve)\n");
    {
        std::vector<CopyingDeviceArray> layers;
        for (int i = 0; i < 8; ++i) layers.push_back(CopyingDeviceArray(n));
        fake::report("copying array ");
    }
    fake::reset();
    {
        std::vector<DeviceBuffer<float>> layers;
        for (int i = 0; i < 8; ++i) layers.push_back(DeviceBuffer<float>(n));
        fake::report("move-only buf ");
    }
    fake::reset();

    std::printf("2. weights built by a factory and moved into a model\n");
    {
        std::vector<DeviceBuffer<float>> weights;
        weights.reserve(4);
        for (int i = 0; i < 4; ++i) weights.push_back(upload_layer(n, float(i)));
        fake::report("4 uploads     ");                // exactly 4 H2D copies, nothing else
    }
    fake::reset();

    std::printf("3. ping-pong activations through 10 layers\n");
    {
        std::vector<float> host(n, 1.0f);
        DeviceBuffer<float> in(n), out(n);
        in.upload(host.data(), n);
        for (int layer = 0; layer < 10; ++layer) {
            scale_kernel({in.get(), in.size()}, out.span());
            swap(in, out);                             // output becomes next input: no copy
        }
        in.download(host.data(), n);
        std::printf("  result[0] = %.0f (expected 2^10 = 1024)\n", host[0]);
        fake::report("ping-pong     ");                // 1 upload + 1 download only
    }
    fake::reset();

    std::printf("4. a pool of streams, and moved-from objects\n");
    {
        std::vector<Stream> streams;
        for (int i = 0; i < 4; ++i) streams.emplace_back();
        Stream s = std::move(streams.back());          // take one out
        streams.pop_back();                            // destroys the moved-from Stream: no-op
        DeviceBuffer<float> a(n);
        DeviceBuffer<float> b = std::move(a);          // a now empty; its destructor frees nothing
        std::printf("  a.empty()=%d b.empty()=%d, streams left in pool: %zu\n",
                    a.empty(), b.empty(), streams.size());
    }
    fake::report("after scope   ");
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 device_moves.cpp -o device_moves && ./device_moves
```
```
1. 8 layers stored in std::vector (no reserve)
[fake GPU copying array ] live: 8 allocs, 0 streams | mallocs=23 frees=15 memcpys=15 (60 MiB)
[fake GPU move-only buf ] live: 8 allocs, 0 streams | mallocs=8 frees=0 memcpys=0 (0 MiB)
2. weights built by a factory and moved into a model
[fake GPU 4 uploads     ] live: 4 allocs, 0 streams | mallocs=4 frees=0 memcpys=4 (16 MiB)
3. ping-pong activations through 10 layers
  result[0] = 1024 (expected 2^10 = 1024)
[fake GPU ping-pong     ] live: 2 allocs, 0 streams | mallocs=2 frees=0 memcpys=2 (8 MiB)
4. a pool of streams, and moved-from objects
  a.empty()=1 b.empty()=0, streams left in pool: 3
[fake GPU after scope   ] live: 0 allocs, 0 streams | mallocs=1 frees=1 memcpys=0 (0 MiB)
```

(Each report is printed while the scope's objects are still alive, so `live` shows what's currently allocated. Valgrind reports a clean run.)

What the counters prove:

1. **Copyable vs move-only.** Storing 8 layers made the copying array call `cudaMalloc` 23 times and copy **60 MiB device-to-device**. On a real GPU, each of those `cudaMalloc`/`cudaFree` pairs is expensive and `cudaFree` synchronizes the device (Chapter 12). The move-only buffer made exactly 8 allocations and **0 copies**.
2. **Factory functions are free.** `upload_layer` returns a named `DeviceBuffer`, which needed a move constructor to compile. The only `cudaMemcpy` calls are the 4 uploads you asked for.
3. **Ping-pong buffers.** `swap(in, out)` exchanges two device pointers. Ten "layers" ran with one upload and one download, which is exactly the pattern for iterative stencils, solvers and layer-by-layer inference.
4. **Moved-from objects are safe.** The moved-from `Stream` popped from the vector and the moved-from `a` were destroyed without errors, because `cudaFree(nullptr)` is a no-op and `~Stream` checks for `nullptr` (13.9).

> 🎯 **CUDA alert:** Things to remember when using movable GPU owners on real hardware:
> - **Moving never touches the GPU.** It's host-side pointer bookkeeping, so it's safe even while kernels using that memory are still running. *Destroying* or *move-assigning over* a buffer calls `cudaFree`, so make sure queued work that uses the old memory is finished or stream-ordered (`cudaFreeAsync`).
> - **Kernels receive raw pointers or spans, never owners.** `DeviceBuffer` isn't trivially copyable and has a destructor that calls a host API. Passing it by value to a `__global__` function is wrong, and passing a raw pointer from `get()` is right (Chapter 11's owner/view split).
> - **Moving across devices.** A moved `DeviceBuffer` still refers to memory on the GPU it was allocated on. If you store a device ID (Chapter 12, Lab 6), move it along with the pointer.
> - **The libraries agree:** `thrust::device_vector`, `rmm::device_buffer` (RAPIDS) and PyTorch's storage all have cheap move constructors.

---

## 13.12 CUDA Connection

| Chapter 13 concept | CUDA |
|---|---|
| rvalue / `T&&` | Temporaries returned by factories (`make_device_buffer(n)`) bind to move constructors |
| Move constructor | Transfers a device pointer / stream / event handle: no `cudaMalloc`, no `cudaMemcpy` |
| Movable, non-copyable owners | `DeviceBuffer`, `Stream`, `Event`, `CublasHandle`; `rmm::device_buffer` |
| Moved-from state | `nullptr` handle; destructor must skip `cudaStreamDestroy(nullptr)` |
| `std::move` is a cast | `model.set_weights(std::move(buf))` makes the ownership transfer visible |
| RVO / NRVO | Factory functions returning device buffers cost nothing |
| `noexcept` moves | `std::vector<DeviceBuffer<T>>` relocates without device copies |
| Rule of Zero with movable members | `Layer`, `Model`, `Workspace` classes are automatically move-only |
| `swap` | Ping-pong buffers in iterative kernels (stencils, Jacobi, layer-by-layer inference) |
| Deep copy only on request | `clone()` → `cudaMemcpy(..., cudaMemcpyDeviceToDevice)` when you really need one |

---

## Hands-On Labs

```bash
mkdir -p ~/cpp-for-cuda/ch13 && cd ~/cpp-for-cuda/ch13
```

Build with `g++ -std=c++17 -Wall -Wextra -O2`. Check memory errors with `-fsanitize=address,undefined` or `valgrind --leak-check=full`.

### Lab 1 — Value Category Detective

1. Run `value_categories.cpp`. Before running, predict the category of each expression; afterwards, count how many you got right.
2. Add these to the `SHOW` list and predict first: `"literal"`, `x = 3`, `x ? x : cx`, `static_cast<int&&>(x)`, `arr`, `&x`, `std::string("a") + "b"`.
3. Add `void take(const int&&)` and find an argument that selects it.

### Lab 2 — Trace Every Special Member

1. Run `move_basics.cpp` and draw the ownership of each heap block over time (which object owns `…b2c0` after each step?).
2. Remove `noexcept` from the move constructor. Does anything in the output change? (It shouldn't. `noexcept` matters to *callers* like `std::vector`. Lab 4 shows the effect.)
3. Remove the `if (this != &o)` check from move assignment, add `a = std::move(a);` and run under ASan. What error do you get?
4. Rewrite move assignment as **move-and-swap**: `Buffer tmp(std::move(o)); swap(tmp); return *this;`. Is the self-check still needed?

### Lab 3 — `std::move` and Returns

1. Run `std_move.cpp` and `rvo.cpp`. Rebuild `rvo.cpp` with `-fno-elide-constructors` and compare the output line by line.
2. Write `Tracer choose(bool f)` that returns `f ? Tracer("x") : Tracer("y")`. How many constructors run? Now try `Tracer a("a"), b("b"); return f ? a : b;`. Why is that a copy, and how do you fix it?
3. Find every `std::move` in your Chapter 11 and 12 code. Classify each as necessary, harmless or pessimizing.

### Lab 4 — `noexcept` and Containers

1. Run `noexcept_vector.cpp`. Add `v.reserve(1000)` inside `grow` and explain why the copies disappear even for the throwing type.
2. Repeat with `std::deque`, which never relocates existing elements. Count copies and moves.
3. Add `static_assert(std::is_nothrow_move_constructible_v<HostBuffer<float>>);` and `static_assert(!std::is_copy_constructible_v<HostBuffer<float>>);` to `host_buffer.h`. Remove `noexcept` from its move constructor and watch the assertion fire.

### Lab 5 — Movable `HostBuffer<T>` ⭐

1. Type in `host_buffer.h` and `lab_host_buffer.cpp`. Run them under valgrind and ASan + UBSan.
2. Store 8 buffers using `push_back(Buf(n))`, `push_back(std::move(local))`, `emplace_back(n)` and `emplace_back(n)` after `reserve(8)`. Make a table of allocations and moves for each.
3. Add `HostBuffer resized(std::size_t n) &&`. The `&&` after the parameter list means it may only be called on rvalues. It returns a buffer of size `n` that reuses the storage if `n <= size()`, otherwise allocates and copies. Call it as `std::move(buf).resized(n)`.
4. Revisit Chapter 12, Lab 5.5: use `HostBuffer` inside `Matrix`. With moves, `Matrix::multiply` returning a named local compiles. Which `Matrix` operations still fail, and should they? (Copying a matrix: add an explicit `clone()`.)
5. Reimplement `DeepBuffer` from 13.1 with a `noexcept` move constructor *and* its copy constructor. Rerun `copy_cost.cpp` and compare its three lines with the copy-only version.

### Lab 6 — GPU Owners ⭐

1. Type in `fake_cuda.h`, `device_buffer.h` and `device_moves.cpp`, and run them.
2. Add move operations to Chapter 12's `Event` class, guarding the destructor against the moved-from state. Store 4 events in a `std::vector` and time 4 segments of work.
3. Give `CopyingDeviceArray` a `noexcept` move constructor (keep the copy constructor). Rerun scenario 1: how many `cudaMemcpy` calls remain? This is how `thrust::device_vector` behaves.
4. Write a Rule-of-Zero `class Layer { DeviceBuffer<float> w_, b_; std::string name_; }` and a `Model` holding `std::vector<Layer>`. Verify with `static_assert` that `Layer` is nothrow-movable and not copyable, and with the fake report that building a 6-layer model makes no device copies.
5. Run `move_bugs.cpp`, then fix both classes using `std::exchange` and a `nullptr` guard.
6. *(Real GPU)* Replace the fake header with `<cuda_runtime.h>`, make `scale_kernel` a `__global__` kernel launched with `in.get()` / `out.get()`, and check the ping-pong pipeline with `compute-sanitizer --leak-check full`.

---

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| Move constructor doesn't clear the source | Double free / double `cudaFree` | `std::exchange(o.ptr_, nullptr)` |
| Destructor assumes a valid handle | Errors destroying moved-from streams/events | `if (h_) destroy(h_);` |
| Missing `noexcept` on moves | `std::vector` copies instead of moving on growth | Mark moves and `swap` `noexcept`; `static_assert` it |
| A user-declared destructor (even empty) | Moves silently become copies | Rule of Zero, or `= default` all five |
| `std::move` on a `const` object | Silent copy | Don't make objects `const` if you'll move from them |
| `return std::move(local);` | Blocks NRVO (`-Wpessimizing-move`) | `return local;` |
| `T&&` parameter used without `std::move` | Copy instead of move | `std::move(param)` at its last use |
| Using an object after moving from it | Empty or unspecified data | Treat it as empty; reassign before use |
| Self-move assignment frees own data | Use-after-free | `if (this != &o)` or move-and-swap |
| `std::move(x);` as a statement | Does nothing | `std::move` only casts; something must receive the result |
| Passing an owner to a kernel | Compile error or host destructor on device | Pass `get()` / `span()` |

---

## Exercises

**Easy**
1. Classify as lvalue, prvalue or xvalue: `v[0]`, `v.size()`, `std::move(v)`, `"text"`, `a * b`, `*it`, `f()` where `f` returns `int&&`.
2. Why must a move constructor leave its source in a destructible state? What state do our buffers use?
3. What does `std::move` compile to? Why does `std::move(const_obj)` copy?
4. Which special members does the compiler generate for `struct P { std::vector<float> v; std::string s; };`? Are its moves `noexcept`?

**Medium**
5. Write `class PinnedBuffer<T>` (Chapter 12 lab idea) with full move support, using fake `cudaMallocHost`/`cudaFreeHost` functions that you add to `fake_cuda.h` with tracking. Store 4 in a vector and verify the counters.
6. Implement `HostBuffer::operator=(HostBuffer&&)` using move-and-swap and argue whether it's still `noexcept` and self-move safe.
7. Measure the noexcept effect for different element sizes (1 KB, 64 KB, 1 MB) with 1000 `emplace_back` calls without `reserve`. Plot the time ratio.
8. Write a function `std::vector<DeviceBuffer<float>> allocate_all(const std::vector<std::size_t>& sizes)` and show with the fake tracker that returning the vector costs no device copies and no extra allocations.

**Challenging**
9. Write a `DeviceBufferPool` that hands out `DeviceBuffer<float>` objects with `acquire(n)` and takes them back with `release(DeviceBuffer<float>&& b)`, reusing freed buffers of sufficient size. Show that a loop of 1000 acquire/release pairs makes only a handful of `cudaMalloc` calls. (Hint: the pool stores buffers in a `std::vector` and moves them in and out.)
10. Implement a minimal `UniqueHandle<Handle, Deleter>` class template for any C-style handle (pointer-like value + a destroy function), with full move support and a `nullptr` guard. Instantiate it for `FILE*`/`fclose`, `cudaStream_t`/`cudaStreamDestroy` and `cudaEvent_t`/`cudaEventDestroy`. Compare it with `std::unique_ptr` and a custom deleter (Chapter 14).

---

## Quiz

1. What are the three value categories, and which two make up "rvalue"?
2. Which overload does `take(x + 1)` choose among `take(int&)`, `take(const int&)` and `take(int&&)`? And `take(x)`?
3. Inside `void f(Buffer&& b)`, what is the value category of `b`? What follows from that?
4. List the steps a move constructor must perform.
5. What does `std::move` actually do?
6. Why does `Tracer d = std::move(k);` copy when `k` is `const`?
7. When is copy elision guaranteed, and when is it only allowed?
8. Why is `return std::move(local);` usually wrong? When is `std::move` in a `return` correct?
9. Why does `std::vector` copy elements during reallocation when the move constructor isn't `noexcept`?
10. You add an empty destructor `~Layer() {}` to a class that previously followed the Rule of Zero. What happens to `std::move(layer)`?
11. What's the recommended parameter style for a sink parameter of a copyable type? For a move-only type?
12. In `push_back x8 (no reserve)`, why were there 15 moves?
13. Why is moving a `DeviceBuffer` safe even while a kernel using its memory is running, while destroying it may not be?
14. Why does `~Stream()` check for `nullptr` while `~DeviceBuffer()` doesn't need to?

<details>
<summary><b>Answers</b></summary>

1. lvalue, prvalue and xvalue. rvalue = prvalue + xvalue.
2. `take(x + 1)` → `take(int&&)` (rvalues prefer `T&&` over `const T&`). `take(x)` → `take(int&)`.
3. It's an lvalue, because it has a name. Using `b` to initialize or assign something copies unless you write `std::move(b)`.
4. Take the source's resource (copy the handle or pointer, not the data), copy any other members, leave the source in a valid empty state (e.g. `nullptr`, size 0), and don't throw (mark it `noexcept`).
5. It's an unconditional cast to an rvalue reference (`static_cast<T&&>`). It makes overload resolution pick move operations. It generates no code and moves nothing by itself.
6. `std::move(k)` has type `const Tracer&&`. The move constructor takes `Tracer&&` (non-const, since it modifies the source), which can't bind to it. `const Tracer&` can, so the copy constructor is chosen.
7. Guaranteed (C++17) when initializing from a prvalue, e.g. `return T(...);` or `T x = make();`. Only allowed (NRVO) when returning a named local object.
8. It turns a named local into an xvalue, which disables NRVO, so you pay for a move instead of nothing, and a plain `return local;` would have been moved implicitly anyway. It's correct for things that aren't plain local names: members (`return std::move(obj.member);`), container elements, or a conditional expression.
9. To keep the strong exception guarantee: if a move threw halfway through relocation, some elements would already be gutted and the original vector couldn't be restored. Copies leave the originals intact, so the vector copies unless moves are `noexcept`.
10. The user-declared destructor suppresses the implicit move operations. `std::move(layer)` now calls the copy constructor (a deep copy of every member), and the type is no longer nothrow-movable, so vectors of it copy on growth too. Fix: remove the destructor or `= default` all five.
11. Take it by value and `std::move` it into place. For move-only types, by value works too (or `T&&`), and the caller must pass a temporary or `std::move(x)`, which makes the transfer explicit.
12. 8 moves of the temporaries into the vector + 7 relocation moves as capacity grew 1 → 2 → 4 → 8 (1 + 2 + 4).
13. Moving only changes which host object holds the pointer. The device memory is untouched. Destroying calls `cudaFree`, which releases the memory a running or queued kernel may still use (unless stream-ordered or synchronized).
14. `cudaFree(nullptr)` is defined as a no-op, but `cudaStreamDestroy(nullptr)` is an error (invalid resource handle). A moved-from `Stream` holds `nullptr`, so its destructor must skip the call.

</details>

---

## Cheat Sheet

```cpp
// ── Value categories ──────────────────────────────────────────────
x, arr[i], *p, ++x, f_returning_ref()      // lvalue
42, x + 1, x++, f_returning_value(), T{}   // prvalue
std::move(x), f_returning_rref()           // xvalue
// rvalues bind to T&& and const T&; a NAMED T&& is an lvalue

// ── Rule of Five for a movable, non-copyable owner ────────────────
class Owner {
public:
    explicit Owner(std::size_t n);                       // acquire
    ~Owner() { if (h_) release(h_); }                    // handles moved-from state
    Owner(const Owner&) = delete;
    Owner& operator=(const Owner&) = delete;
    Owner(Owner&& o) noexcept : h_(std::exchange(o.h_, nullptr)) {}
    Owner& operator=(Owner&& o) noexcept {
        if (this != &o) { if (h_) release(h_); h_ = std::exchange(o.h_, nullptr); }
        return *this;
    }
    friend void swap(Owner& a, Owner& b) noexcept { std::swap(a.h_, b.h_); }
private:
    handle_t h_ = nullptr;
};
static_assert(std::is_nothrow_move_constructible_v<Owner>);

// ── Returning ─────────────────────────────────────────────────────
return T(args);            // guaranteed elision
return local;              // NRVO, else implicit move — never std::move here
return std::move(obj.m);   // members / elements / ?: need std::move

// ── Passing ───────────────────────────────────────────────────────
void read(const T& x);                 // read-only
void keep(T x) { m_ = std::move(x); }  // sink
keep(std::move(buf));                  // explicit ownership transfer
using std::swap; swap(a, b);           // the swap two-step

// ── Containers ────────────────────────────────────────────────────
v.reserve(n); v.emplace_back(args...); // construct in place, no moves
```

| Host (this chapter) | CUDA |
|---|---|
| `HostBuffer(HostBuffer&&) noexcept` | `DeviceBuffer(DeviceBuffer&&) noexcept`: device pointer handed over, no `cudaMemcpy` |
| Moved-from = empty, `free(nullptr)` OK | `cudaFree(nullptr)` OK; guard `cudaStreamDestroy` / `cudaEventDestroy` |
| `std::vector<HostBuffer<T>>` | `std::vector<DeviceBuffer<T>>`, `std::vector<Stream>` pools |
| `swap(ping, pong)` | Ping-pong activations / stencil buffers |
| `clone()` with `memcpy` | `clone()` with `cudaMemcpyDeviceToDevice` |
| Factory returning a named local | `make_device_buffer(n)`, `upload_layer(...)` |
| Rule of Zero composition | Move-only `Layer` / `Model` / `Workspace` |
| `std::unique_ptr` (next chapter) | `std::unique_ptr<float, CudaDeleter>` |

---

**Next:** Chapter 14 — Smart Pointers and Custom Deleters
