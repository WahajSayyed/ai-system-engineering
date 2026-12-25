# Chapter 18 — Lambdas, Functors and Function Objects

> **Part 2 — Modern C++ for CUDA Host and Device Code** · Prerequisites: Chapters 1–17 · Estimated time: 5–6 hours

Chapters 16 and 17 let you write code that works for any *type*. This chapter lets you write code that works for any *operation*. Instead of writing one loop for "square every element" and another for "add 10 to every element", you write the loop once and pass in the operation. That is how `thrust::transform`, `thrust::reduce`, `cub::DeviceReduce` and `std::sort` all work, and it is how you will hand custom code to the GPU libraries.

---

## Learning Objectives

After this chapter you can:

- Explain what a **callable** is and write all three kinds: function, **functor**, **lambda**.
- Read and write the **lambda syntax**, including every kind of **capture**: by value, by reference, init-capture, `this`.
- Explain that a lambda **is** a compiler-generated functor, and prove it with `sizeof`.
- Use **`mutable`**, **generic lambdas**, **`constexpr` lambdas** and **immediately-invoked lambdas**.
- Recognise and prevent **dangling captures** (and catch them with AddressSanitizer).
- Measure the cost of a **function pointer**, **functor**, **lambda** and **`std::function`**, and read the assembly that explains it.
- Use the standard function objects (`std::plus`, `std::greater`), `std::invoke`, `std::bind`.
- Choose between a **template parameter**, a **function pointer** and **`std::function`** for taking a callable.
- Build a Thrust-style **`transform` / `reduce` / `count_if`** library that rejects callables a GPU could not receive.
- Know the rules for functors and lambdas in **CUDA** (`__host__ __device__`, `--extended-lambda`, by-value captures).

All programs were compiled with `g++ 13.3` (`-std=c++17 -O2 -Wall -Wextra`) and run; outputs below are real. The lab also compiles cleanly with `clang++`. Sections that need `nvcc` are marked **untested reference**.

---

## 18.1 Why "pass an operation" matters

Look at these two loops:

```cpp
for (int i = 0; i < n; ++i) out[i] = in[i] * in[i];        // square
for (int i = 0; i < n; ++i) out[i] = in[i] + 10.0f;        // shift
```

Everything is identical except one expression. A **callable** captures that expression as a value you can pass around:

```cpp
template <typename Op>
void transform(const float* in, float* out, int n, Op op) {
    for (int i = 0; i < n; ++i) out[i] = op(in[i]);
}
```

In CUDA you do this constantly:

| You want | The library asks for |
|---|---|
| Apply a formula to every element | a callable in `thrust::transform` |
| Reduce with a custom operator (max, min, sum of squares) | a callable in `thrust::reduce` / `cub::DeviceReduce::Reduce` |
| Sort by a custom key | a comparator callable in `thrust::sort` |
| Write your own generic kernel | a callable as a template argument of a `__global__` function |

---

## 18.2 Three kinds of callable

```cpp
// functors.cpp — three ways to say "a thing you can call": function pointer, functor, lambda
#include <cstdio>
#include <functional>
#include <type_traits>
#include <vector>

// 1. A plain function
float times_two(float x) { return 2.0f * x; }

// 2. A functor: a struct with operator(). It can carry STATE.
struct Scale {
    float factor;                                          // the state
    float operator()(float x) const { return factor * x; }  // const: calling it does not change it
};

// 3. A stateful functor that DOES change: a counter
struct CountCalls {
    int calls = 0;
    float operator()(float x) { ++calls; return x; }
};

// A generic "apply op to every element": the op is a template parameter, so any callable works
template <typename Op>
void apply_each(std::vector<float>& v, Op op) {
    for (float& x : v) x = op(x);
}

int main() {
    std::vector<float> v{1, 2, 3, 4};

    apply_each(v, times_two);                                   // function: decays to a pointer
    std::printf("after times_two      : %g %g %g %g\n", v[0], v[1], v[2], v[3]);

    apply_each(v, Scale{0.5f});                                 // functor with state 0.5
    std::printf("after Scale{0.5}     : %g %g %g %g\n", v[0], v[1], v[2], v[3]);

    apply_each(v, [](float x) { return x + 1.0f; });            // lambda
    std::printf("after lambda x+1     : %g %g %g %g\n", v[0], v[1], v[2], v[3]);

    // Pass-by-value copies the functor: the caller's counter does NOT change...
    CountCalls c;
    apply_each(v, c);
    std::printf("CountCalls copy      : caller's c.calls = %d (the copy counted, not c)\n", c.calls);
    // ...unless you pass a reference wrapper, or take Op by reference
    apply_each(v, std::ref(c));
    std::printf("CountCalls via ref   : c.calls = %d\n", c.calls);

    // What is a lambda? A compiler-generated functor. These two are the same thing:
    float k = 3.0f;
    auto lam = [k](float x) { return k * x; };             // captures k by value
    struct Hand { float k; float operator()(float x) const { return k * x; } } hand{k};
    std::printf("lambda vs hand-written: %g == %g\n", lam(2.0f), hand(2.0f));
    std::printf("sizeof(lambda capturing one float) = %zu, sizeof(Hand) = %zu\n", sizeof(lam), sizeof(hand));
    auto empty = [](float x) { return x; };
    std::printf("sizeof(captureless lambda)         = %zu, is_empty = %d\n", sizeof(empty), int(std::is_empty_v<decltype(empty)>));

    // Every lambda has its OWN unique type, even if the text is identical
    auto a = [](int x) { return x; };
    auto b = [](int x) { return x; };
    std::printf("two identical-looking lambdas have the same type: %d\n", int(std::is_same_v<decltype(a), decltype(b)>));

    // The function pointer type is one type for all functions with that signature
    float (*fp)(float) = times_two;
    float (*fp2)(float) = [](float x) { return -x; };      // a captureless lambda converts to a function pointer
    std::printf("fp(4) = %g, fp2(4) = %g (captureless lambda → function pointer)\n", fp(4.0f), fp2(4.0f));
#ifdef TRY_CAPTURE_TO_FP
    float (*fp3)(float) = [k](float x) { return k * x; };  // error: a capturing lambda has state; a pointer has nowhere to put it
    (void)fp3;
#endif
}
```

Output:

```
after times_two      : 2 4 6 8
after Scale{0.5}     : 1 2 3 4
after lambda x+1     : 2 3 4 5
CountCalls copy      : caller's c.calls = 0 (the copy counted, not c)
CountCalls via ref   : c.calls = 4
lambda vs hand-written: 6 == 6
sizeof(lambda capturing one float) = 4, sizeof(Hand) = 4
sizeof(captureless lambda)         = 1, is_empty = 1
two identical-looking lambdas have the same type: 0
fp(4) = 8, fp2(4) = -4 (captureless lambda → function pointer)
```

### The three, side by side

| Kind | Looks like | Carries state? | Has its own type? |
|---|---|---|---|
| **Function** | `float times_two(float x)` | No (only globals) | No: all functions with the signature share one *pointer* type `float(*)(float)` |
| **Functor** | `struct Scale { float factor; float operator()(float) const; };` | Yes: its data members | Yes: the struct |
| **Lambda** | `[factor](float x) { return factor * x; }` | Yes: its captures | Yes: a unique, unnamed type |

A **functor** (a *function object*) is a class with `operator()`. You construct it like any object (`Scale{0.5f}`), keep state in its members, and call it like a function (`s(2.0f)`).

### Facts worth knowing from the output

1. **Passing by value copies the functor.** `apply_each(v, c)` took `Op` by value, so the loop incremented the *copy's* counter; the caller's `c.calls` stayed `0`. `std::ref(c)` wraps a reference so the callee updates the original (`c.calls = 4`). This matters in parallel code: each GPU thread gets its **own copy** of the functor.
2. **`operator()` is usually `const`.** A `const` call operator promises not to change the functor, so the same functor object can be shared and called from many threads. A functor that changes its own state on every call (like `CountCalls`) cannot be shared safely between GPU threads.
3. **A lambda is a functor.** The hand-written `Hand` struct and the `[k]` lambda behave identically and have the **same size** (4 bytes: one float). The compiler writes the struct for you.
4. **A captureless lambda is an empty class**: `sizeof` is `1` and `std::is_empty_v` is true. It costs nothing to pass around, and the compiler knows the exact function to call.
5. **Every lambda has its own type**, even two with identical text (`is_same` is `0`). That is why you need templates (or `auto`) to accept one: you cannot write its type.
6. **Only a captureless lambda converts to a function pointer.** A lambda with captures has state, and a bare pointer has nowhere to keep it:

```
-DTRY_CAPTURE_TO_FP : error: cannot convert 'main()::<lambda(float)>' to 'float (*)(float)' in initialization
```

---

## 18.3 Lambda syntax

```
[ captures ] ( parameters ) mutable noexcept -> return_type { body }
  │            │               │                  │
  │            │               │                  └─ optional; usually deduced
  │            │               └─ optional keywords
  │            └─ like any function
  └─ what the lambda takes from the surrounding scope
```

The smallest lambda is `[]{}`. Most are `[captures](params) { body }`. The return type is deduced from the `return` statements; write `-> T` only when the body has several returns of different types or you want a conversion.

The compiler turns

```cpp
float k = 3.0f;
auto lam = [k](float x) { return k * x; };
```

into roughly

```cpp
struct __Lambda_1 {
    float k;                                              // each by-value capture becomes a data member
    float operator()(float x) const { return k * x; }     // the body becomes a const call operator
};
auto lam = __Lambda_1{k};
```

Everything else in this chapter follows from that picture.

---

## 18.4 Captures

```cpp
// captures.cpp — the capture list, mutable, init-capture, generic and constexpr lambdas
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

struct Counter {
    int n = 10;
    auto make_adder() { return [this](int x) { return x + n; }; }     // captures `this` (a pointer to the object)
    auto make_copy_adder() { return [n = this->n](int x) { return x + n; }; }  // captures a COPY of n
};

int main() {
    int a = 1, b = 10;

    // ── Capture modes ─────────────────────────────────────────────
    auto by_value = [a]() { return a; };                   // copy of a, taken NOW
    auto by_ref   = [&a]() { return a; };                  // alias to a, read LATER
    a = 99;
    std::printf("by_value sees %d, by_ref sees %d (a is now %d)\n", by_value(), by_ref(), a);

    auto all_val = [=]() { return a + b; };                // every used variable by value
    auto all_ref = [&]() { a += 1; b += 1; };              // every used variable by reference
    all_ref();
    std::printf("[=] sum = %d (copies from creation), after [&] bump a=%d b=%d\n", all_val(), a, b);

    // ── By-value captures are const unless the lambda is `mutable` ──
    int hits = 0;
    auto counter = [hits]() mutable { return ++hits; };    // changes its OWN copy, kept between calls
    int c1 = counter();
    int c2 = counter();
    int c3 = counter();
    std::printf("mutable lambda: calls return %d %d %d, original hits = %d\n", c1, c2, c3, hits);
#ifdef TRY_NO_MUTABLE
    auto bad = [hits]() { return ++hits; };                // error: increment of read-only variable 'hits'
    (void)bad;
#endif

    // ── Init-capture (C++14): create a new member, including by MOVE ──
    auto p = std::make_unique<int>(42);
    auto owner = [q = std::move(p)]() { return *q; };      // the lambda now owns the int
    std::printf("init-capture by move: *owner = %d, p is %s\n", owner(), p ? "non-null" : "null (moved)");
    auto scaled = [factor = 2.5f * 2](float x) { return factor * x; };
    std::printf("init-capture computed: factor = 5 → scaled(3) = %g\n", scaled(3.0f));
    std::printf("a lambda holding a unique_ptr is move-only: copyable = %d\n", int(std::is_copy_constructible_v<decltype(owner)>));

    // ── Capturing `this` ───────────────────────────────────────────
    Counter obj;
    auto via_this = obj.make_adder();
    auto via_copy = obj.make_copy_adder();
    obj.n = 100;
    std::printf("capture this → %d (sees n=100), capture n by copy → %d (kept n=10)\n", via_this(1), via_copy(1));

    // ── Generic lambdas (C++14): auto parameters = a templated operator() ──
    auto add = [](auto x, auto y) { return x + y; };
    std::printf("generic add: int %d, double %g, string %s\n", add(1, 2), add(1.5, 2.25), add(std::string("ab"), std::string("cd")).c_str());

    // ── constexpr lambdas (C++17): usable in constant expressions ───
    constexpr auto square = [](int x) { return x * x; };
    static_assert(square(12) == 144, "evaluated by the compiler");
    int table[square(4)];                                  // array size from a lambda call: 16 elements
    std::printf("constexpr lambda: square(12) = %d at compile time, table has %zu elements\n", square(12), sizeof(table) / sizeof(table[0]));

    // ── Immediately-invoked lambda: initialize a const with logic ───
    const int mode = 3;
    const std::string label = [&] {
        if (mode == 1) return std::string("one");
        if (mode == 3) return std::string("three");
        return std::string("other");
    }();                                                   // note the final ()
    std::printf("IIFE initialised a const: label = %s\n", label.c_str());

    // ── Recursion: a lambda cannot name itself; pass itself in (generic lambda) ──
    auto fact = [](auto self, int n) -> long long { return n <= 1 ? 1 : n * self(self, n - 1); };
    std::printf("recursive lambda via self parameter: 10! = %lld\n", fact(fact, 10));
}
```

Output:

```
by_value sees 1, by_ref sees 99 (a is now 99)
[=] sum = 109 (copies from creation), after [&] bump a=100 b=11
mutable lambda: calls return 1 2 3, original hits = 0
init-capture by move: *owner = 42, p is null (moved)
init-capture computed: factor = 5 → scaled(3) = 15
a lambda holding a unique_ptr is move-only: copyable = 0
capture this → 101 (sees n=100), capture n by copy → 11 (kept n=10)
generic add: int 3, double 3.75, string abcd
constexpr lambda: square(12) = 144 at compile time, table has 16 elements
IIFE initialised a const: label = three
recursive lambda via self parameter: 10! = 3628800
```

### The capture list

| Capture | Meaning | Lambda member is |
|---|---|---|
| `[]` | nothing | (none) |
| `[a]` | copy of `a`, made **when the lambda is created** | a copy |
| `[&a]` | reference to `a`, **read when the lambda is called** | a reference |
| `[=]` | copy every variable the body uses | copies |
| `[&]` | reference every variable the body uses | references |
| `[a, &b]` | mix | |
| `[x = expr]` | **init-capture** (C++14): create a new member from any expression | the new value |
| `[x = std::move(p)]` | init-capture by **move**: the only way to capture a move-only type | moved value |
| `[this]` | the *pointer* `this` | a pointer |
| `[*this]` | a **copy of the whole object** (C++17) | a copy of the object |

### What the output proves

- **By value is a snapshot; by reference is a live view.** After `a = 99`, `by_value()` still returns `1`, while `by_ref()` returns `99`. `[=]` took its copies when the lambda was made (sum `109`), not when it was called.
- **By-value captures are `const` inside the lambda unless it is `mutable`.** The `mutable` lambda increments *its own copy* (it returns `1 2 3` across calls) and the original `hits` stays `0`. Without `mutable`:

```
-DTRY_NO_MUTABLE : error: increment of read-only variable 'hits'
```

  (This matches the picture in 18.3: `operator()` is `const`, so it cannot modify copies stored in members. `mutable` removes the `const`.)
- **Init-capture moves things in.** After `[q = std::move(p)]`, `p` is null and the lambda owns the integer. A lambda that owns a `unique_ptr` is itself **move-only** (`copyable = 0`), just as a struct with a `unique_ptr` member would be.
- **`[this]` captures a pointer, not the data.** `via_this(1)` returned `101` because it reads `obj.n` at call time (`n` was changed to 100); the `[n = this->n]` version kept the copy (`11`). **Inside a member function, `[=]` silently captures `this`**, a pointer, not a copy of the members. C++20 deprecates that. Say what you mean: `[this]`, `[*this]` or an init-capture.
- **Generic lambdas (C++14).** A parameter declared `auto` makes `operator()` a template: `add` works for `int`, `double` and `std::string`. Each use instantiates a separate call operator, exactly as in Chapter 16.
- **`constexpr` lambdas (C++17).** A lambda whose body is valid in a constant expression is implicitly `constexpr`: `square(12)` was evaluated by the compiler and `square(4)` sized an array.
- **Immediately-invoked lambda expression (IIFE).** Put `()` after the lambda to run it on the spot. It lets you initialize a `const` with multi-statement logic (`label` above).
- **Recursion.** A lambda cannot refer to its own name inside its body, so pass the lambda to itself (`self`), or use a named function.

### Capture rules of thumb

| Situation | Capture |
|---|---|
| Lambda used right now inside the function (an algorithm call) | `[&]` is fine |
| Lambda **stored**, **returned**, or sent to **another thread / the GPU** | **by value** (`[=]` or an explicit list) |
| Capturing a big object you only read | `[&big]` locally; init-capture a `const&`-free copy if it escapes |
| Capturing a `unique_ptr` | `[p = std::move(p)]` |
| Inside a member function | name what you want: `[this]`, `[*this]` or `[n = n]` |

---

## 18.5 Dangling captures: the #1 lambda bug

A **by-reference** capture does not extend the life of what it refers to. If the lambda outlives the variable, it holds a dangling reference.

```cpp
// dangling.cpp — the #1 lambda bug: a reference capture that outlives what it refers to.
// Default build runs the SAFE versions. Compile with -fsanitize=address and -DTRY_DANGLE to see the bug caught.
#include <cstdio>
#include <functional>
#include <memory>
#include <vector>

// Returns a lambda that captures a local BY REFERENCE: the local dies when this function returns.
std::function<int()> make_bad() {
    int local = 7;
    return [&local]() { return local; };                   // BUG: `local` is gone by the time this is called
}

// Safe version: capture by value
std::function<int()> make_good() {
    int local = 7;
    return [local]() { return local; };
}

// Same bug with the heap: capture a reference to an object that is deleted
std::function<int()> make_bad_heap(std::unique_ptr<int>& owner) {
    return [&owner]() { return *owner; };                  // fine only while `owner` and its pointee live
}

int main() {
    auto good = make_good();
    std::printf("capture by value : %d (always safe)\n", good());

    std::unique_ptr<int> owner = std::make_unique<int>(5);
    auto f = make_bad_heap(owner);
    std::printf("reference to live owner : %d\n", f());
#ifdef TRY_DANGLE
    owner.reset();                                         // the int is freed; f still refers to `owner`, now empty
    std::printf("after reset : %d  <-- dereferences a null unique_ptr\n", f());
#endif
#ifdef TRY_DANGLE_STACK
    auto bad = make_bad();
    std::printf("dangling local : %d  <-- reads a dead stack slot\n", bad());
#endif

    // A subtler version: a lambda stored while the container reallocates
    std::vector<int> v{1, 2, 3};
    int* first = &v[0];
    auto peek = [first]() { return *first; };              // captures a POINTER by value: still dangles if v reallocates
    std::printf("peek before growth : %d\n", peek());
#ifdef TRY_DANGLE_VECTOR
    for (int i = 0; i < 100; ++i) v.push_back(i);          // reallocation frees the old buffer
    std::printf("peek after growth  : %d  <-- use after free\n", peek());
#endif
}
```

The default build runs only the safe code:

```
capture by value : 7 (always safe)
reference to live owner : 5
peek before growth : 1
```

Now enable each bug, with AddressSanitizer (`-fsanitize=address,undefined`):

**1. Returning a lambda that captures a local by reference** (`-DTRY_DANGLE_STACK`):

```
ERROR: AddressSanitizer: stack-use-after-return on address 0x7f8367200030 at pc ...
READ of size 4 at 0x7f8367200030 thread T0
    #0 ... in operator() dangling.cpp:11
    ...
    #5 ... in main dangling.cpp:38
```

Even without the sanitizer, GCC with `-O2 -Wall` sees it: `warning: 'local' is used uninitialized [-Wuninitialized]` at `dangling.cpp:11`.

**2. A reference capture sees later changes** (`-DTRY_DANGLE`). The lambda captured `owner` (the `unique_ptr`) by reference; after `owner.reset()` the lambda dereferences a null pointer:

```
runtime error: reference binding to null pointer of type 'int'
runtime error: load of null pointer of type 'int'
ERROR: AddressSanitizer: SEGV on unknown address 0x000000000000 (pc ...) 
    #0 ... in operator() dangling.cpp:22
```

**3. A by-value capture of a *pointer* is still a pointer** (`-DTRY_DANGLE_VECTOR`). `[first]` copies the pointer, not the element. When `v` reallocates, the old buffer is freed:

```
ERROR: AddressSanitizer: heap-use-after-free on address 0x502000000030 ...
READ of size 4 at 0x502000000030 thread T0
    #0 ... in operator() dangling.cpp:44
0x502000000030 is located 0 bytes inside of 12-byte region [0x502000000030,0x50200000003c)
freed by thread T0 here:
    #0 ... in operator delete(void*, unsigned long)
```

> 🎯 **CUDA alert.** This is the CUDA bug in miniature. A kernel (or a lambda sent to Thrust) that captures a **host pointer** or a **host reference** compiles, runs, and reads garbage or crashes with an illegal memory access. By-value capture of a *scalar* is safe; by-value capture of a **host pointer** is not (the pointer is copied; the memory is still on the host). Capture **device pointers** and scalars only.

---

## 18.6 What does a callable cost?

The claim "lambdas are free" needs a test. `callable_cost.cpp` runs the *same* generic loop with four kinds of callable (131 million calls each) and counts heap allocations:

```cpp
// callable_cost.cpp — what does each kind of callable cost per call?
//   function pointer / functor / lambda / std::function, all invoked through the SAME generic loop.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <new>
#include <vector>

// ── count heap allocations so we can see std::function allocate ──
static int g_allocs = 0;
void* operator new(std::size_t n) { ++g_allocs; if (void* p = std::malloc(n)) return p; throw std::bad_alloc(); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

// The generic loop: Op is a template parameter, so the compiler sees the exact callable type
template <typename Op>
__attribute__((noinline)) float run(const std::vector<float>& v, Op op, int reps) {
    float acc = 0.0f;
    for (int r = 0; r < reps; ++r)
        for (float x : v) acc += op(x);
    return acc;
}

float plain(float x) { return x * 1.0001f + 0.5f; }
struct Functor { float operator()(float x) const { return x * 1.0001f + 0.5f; } };

template <typename F>
double time_ms(F&& f, float* sink) {
    auto t0 = std::chrono::steady_clock::now();
    *sink += f();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int main() {
    std::vector<float> v(1 << 16);
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = float(i % 100) * 0.01f;
    const int reps = 2000;                                  // 65536 * 2000 = 131M calls
    float sink = 0.0f;

    auto lambda = [](float x) { return x * 1.0001f + 0.5f; };
    float (*fp)(float) = plain;                             // a pointer: the compiler may not know what it points to
    std::function<float(float)> fn = plain;                 // type-erased wrapper

    run(v, lambda, 10); run(v, fp, 10); run(v, fn, 10);     // warm-up

    double best_fp = 1e9, best_fo = 1e9, best_la = 1e9, best_fn = 1e9;
    for (int trial = 0; trial < 3; ++trial) {               // keep the best of 3 to reduce noise
        best_fp = std::min(best_fp, time_ms([&] { return run(v, fp, reps); }, &sink));
        best_fo = std::min(best_fo, time_ms([&] { return run(v, Functor{}, reps); }, &sink));
        best_la = std::min(best_la, time_ms([&] { return run(v, lambda, reps); }, &sink));
        best_fn = std::min(best_fn, time_ms([&] { return run(v, fn, reps); }, &sink));
    }
    std::printf("131M calls through the same generic loop (best of 3):\n");
    std::printf("  function pointer : %7.1f ms\n", best_fp);
    std::printf("  functor          : %7.1f ms\n", best_fo);
    std::printf("  lambda           : %7.1f ms\n", best_la);
    std::printf("  std::function    : %7.1f ms\n", best_fn);

    // ── sizes and heap use of std::function ──
    std::printf("\nsizeof(std::function<float(float)>) = %zu bytes\n", sizeof(fn));
    int before = g_allocs;
    std::function<float(float)> small = [k = 2.0f](float x) { return k * x; };        // 4-byte capture
    int small_allocs = g_allocs - before;
    before = g_allocs;
    double big_capture[16] = {1};                                                     // 128 bytes
    std::function<float(float)> big = [big_capture](float x) { return float(big_capture[0]) * x; };
    int big_allocs = g_allocs - before;
    std::printf("std::function holding a 4-byte capture  : %d heap allocation(s)\n", small_allocs);
    std::printf("std::function holding a 128-byte capture: %d heap allocation(s)\n", big_allocs);
    before = g_allocs;
    auto direct = [big_capture](float x) { return float(big_capture[0]) * x; };
    std::printf("the same lambda used directly           : %d heap allocation(s), sizeof = %zu\n", g_allocs - before, sizeof(direct));

    std::printf("(sink = %g)\n", sink);                     // keep the results alive
    return 0;
}
```

Output (best of 3; your numbers will differ, but the ordering will not):

```
131M calls through the same generic loop (best of 3):
  function pointer :   290.7 ms
  functor          :    70.6 ms
  lambda           :    68.7 ms
  std::function    :   277.4 ms

sizeof(std::function<float(float)>) = 32 bytes
std::function holding a 4-byte capture  : 0 heap allocation(s)
std::function holding a 128-byte capture: 1 heap allocation(s)
the same lambda used directly           : 0 heap allocation(s), sizeof = 128
```

A second run gave `279.2 / 71.6 / 71.2 / 281.8 ms`: the same shape.

### Why: look at the assembly

Compiling with `-O2 -S` and counting instructions inside each instantiation of `run`:

| Instantiation of `run<Op>` | Instructions | `call` instructions |
|---|---|---|
| `run<lambda>` | 21 | **0** |
| `run<Functor>` | 27 | **0** |
| `run<float(*)(float)>` | 41 | **1** |
| `run<std::function<float(float)>>` | 59 | **3** |

The lambda's inner loop is just `movss`, `mulss`, `addss`, `addss`: the body of the lambda has been **inlined** into the loop. For the function pointer, the type `float(*)(float)` says nothing about *which* function, so the compiler must emit an indirect `call` per element. `std::function` adds a layer: a call through its stored function pointer, which then calls the target.

| Callable | Compiler knows the target? | Inlined? | Per-call overhead |
|---|---|---|---|
| Lambda / functor passed as a template parameter | **Yes**: the type *is* the function | **Yes** | none |
| Function pointer | No (a runtime value) | Usually no | indirect call (here ≈ 4× slower) |
| `std::function` | No (type-erased) | No | indirect call + maybe heap |

### Honest caveats

- The gap here (≈ 4×) is large because the loop body is tiny. With a heavyweight body (a `sin`, a memory access) the call overhead is a smaller fraction.
- `run` is marked `noinline` and takes the pointer as a runtime value. If the compiler can see a pointer to a known function at the call site and inline `run` as well, it can sometimes remove the indirection. Don't rely on it.
- The `std::function` size is 32 bytes on this library (libstdc++). A small, trivially-copyable capture is stored **inside** it (0 allocations). A **128-byte capture** doesn't fit, so it allocates on the heap (1 allocation). The same lambda used directly has `sizeof` 128 and never allocates.

> 🎯 **CUDA alert.** On the GPU there is no real choice: `std::function` is **not usable in device code** (it allocates and uses virtual-style dispatch). Function pointers to `__device__` functions exist but cost an indirect call and block optimization. Functors and lambdas passed as **template arguments** are the zero-overhead path, which is exactly how Thrust and CUB take them.

---

## 18.7 The standard function objects

`<functional>` ships ready-made functors so you rarely write `[](int a, int b){ return a + b; }`.

```cpp
// std_functors.cpp — the standard library's function objects, std::invoke, std::bind, std::function
#include <algorithm>
#include <cstdio>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

struct Particle {
    float mass;
    float speed() const { return mass * 2.0f; }            // a member function
};

float axpy(float a, float x, float y) { return a * x + y; }

int main() {
    // ── <functional> operators: functors for + - * / < > == ... ──
    std::plus<int> plus;                                   // a tiny functor: operator()(a, b) { return a + b; }
    std::printf("std::plus<int>()(3,4) = %d, std::multiplies<>()(3,4) = %d, std::greater<>()(3,4) = %d\n",
                plus(3, 4), std::multiplies<>()(3, 4), int(std::greater<>()(3, 4)));

    std::vector<int> v{5, 2, 9, 1, 7};
    std::sort(v.begin(), v.end(), std::greater<>());       // sort descending: pass the functor as the comparator
    std::printf("sort with std::greater<>      : %d %d %d %d %d\n", v[0], v[1], v[2], v[3], v[4]);
    int product = std::accumulate(v.begin(), v.end(), 1, std::multiplies<>());
    std::printf("accumulate with multiplies   : product = %d\n", product);

    // A lambda comparator can look INSIDE the elements
    std::vector<Particle> ps{{3.0f}, {1.0f}, {2.0f}};
    std::sort(ps.begin(), ps.end(), [](const Particle& a, const Particle& b) { return a.mass < b.mass; });
    std::printf("sort particles by mass       : %g %g %g\n", ps[0].mass, ps[1].mass, ps[2].mass);

    // ── std::invoke: one syntax for ANY callable, including member pointers ──
    Particle p{4.0f};
    std::printf("std::invoke(function)        : %g\n", std::invoke(axpy, 2.0f, 3.0f, 1.0f));
    std::printf("std::invoke(&Particle::speed): %g   std::invoke(&Particle::mass): %g\n",
                std::invoke(&Particle::speed, p), std::invoke(&Particle::mass, p));
    std::printf("std::invoke(lambda)          : %g\n", std::invoke([](float x) { return x + 0.5f; }, 1.0f));

    // ── std::bind vs lambda: fix some arguments ──
    using namespace std::placeholders;
    auto bound  = std::bind(axpy, 2.0f, _1, _2);           // a = 2 fixed; x, y supplied later
    auto lambda = [](float x, float y) { return axpy(2.0f, x, y); };
    std::printf("std::bind  axpy(2, 3, 1)     : %g\n", bound(3.0f, 1.0f));
    std::printf("lambda     axpy(2, 3, 1)     : %g   (same result; the lambda is easier to read)\n", lambda(3.0f, 1.0f));

    // ── std::function: ONE type that holds any callable with this signature ──
    std::vector<std::pair<std::string, std::function<float(float)>>> table;
    table.push_back({"negate", [](float x) { return -x; }});
    table.push_back({"double", [](float x) { return 2.0f * x; }});
    table.push_back({"square", [](float x) { return x * x; }});
    for (auto& [name, f] : table) std::printf("  table[%s](3) = %g\n", name.c_str(), f(3.0f));

    std::function<float(float)> empty;
    std::printf("an empty std::function converts to false: %d\n", int(bool(empty)));
#ifdef TRY_CALL_EMPTY
    empty(1.0f);                                           // throws std::bad_function_call
#endif
}
```

Output:

```
std::plus<int>()(3,4) = 7, std::multiplies<>()(3,4) = 12, std::greater<>()(3,4) = 0
sort with std::greater<>      : 9 7 5 2 1
accumulate with multiplies   : product = 630
sort particles by mass       : 1 2 3
std::invoke(function)        : 7
std::invoke(&Particle::speed): 8   std::invoke(&Particle::mass): 4
std::invoke(lambda)          : 1.5
std::bind  axpy(2, 3, 1)     : 7
lambda     axpy(2, 3, 1)     : 7   (same result; the lambda is easier to read)
  table[negate](3) = -3
  table[double](3) = 6
  table[square](3) = 9
an empty std::function converts to false: 0
```

### What to use when

| Tool | What it is | Notes |
|---|---|---|
| `std::plus<>`, `std::minus<>`, `std::multiplies<>`, `std::divides<>`, `std::negate<>` | arithmetic functors | `<>` (transparent) deduces the type |
| `std::less<>`, `std::greater<>`, `std::equal_to<>`, ... | comparison functors | pass to `sort`, `priority_queue`, `map` |
| `std::logical_and<>`, `std::bit_and<>`, ... | logical / bit functors | |
| `std::invoke(f, args...)` | call **anything** callable, including **member pointers** | what generic library code uses internally |
| `std::ref(x)` / `std::cref(x)` | a copyable wrapper holding a reference | lets a by-value callable update the original |
| `std::bind(f, 2.0f, _1, _2)` | fix some arguments of `f` | **Prefer a lambda**; it is easier to read and the compiler optimizes it better |
| `std::function<R(Args...)>` | holds *any* callable with that signature | type-erased; heap allocation possible; 32 bytes here |
| `std::mem_fn(&T::member)` | member pointer as a callable | `std::invoke` covers most uses |

An **empty** `std::function` is false, and calling it throws:

```
-DTRY_CALL_EMPTY :
terminate called after throwing an instance of 'std::bad_function_call'
  what():  bad_function_call
```

---

## 18.8 How should a function *accept* a callable?

You now have four options for a parameter that is "an operation":

```cpp
template <typename Op> void run(Op op);               // 1. template parameter, by value
template <typename Op> void run(Op&& op);             // 2. forwarding reference
void run(float (*op)(float));                         // 3. function pointer
void run(std::function<float(float)> op);             // 4. std::function
```

| | 1. `Op` by value | 2. `Op&&` | 3. function pointer | 4. `std::function` |
|---|---|---|---|---|
| Accepts lambdas with captures | Yes | Yes | **No** | Yes |
| Inlined | **Yes** | **Yes** | Rarely | No |
| Can be **chosen at run time** (stored in a table or a member) | No (the type is fixed at compile time) | No | **Yes** | **Yes** |
| Callable is copied | Yes | No (binds, no copy) | n/a | Yes (maybe heap) |
| Works on the GPU | **Yes** | **Yes** | device functions only | **No** |

**Default: option 1.** It is what the standard algorithms, Thrust and CUB use. Use option 4 only for *runtime* polymorphism: a table of callbacks, a plugin list, an event handler stored in a member. Use option 3 only to talk to a C API.

**For anything that will be copied to a GPU, take the callable by value.** The kernel parameter is a copy anyway; by-value on the host mirrors that and makes the lab's `static_assert` meaningful.

---

## 18.9 Lab ⭐ — a Thrust-style algorithm library on the CPU

Goal: write `transform`, `reduce`, `transform_reduce` and `count_if` that accept **any** callable, run with the same **grid-stride loop** shape a CUDA kernel uses, and **reject** callables that could not be sent to a GPU.

The header:

```cpp
// mini_thrust.h — a CPU emulation of Thrust-style algorithms that take a callable.
// The point: every algorithm accepts ANY callable (function, functor, lambda) and rejects the ones a GPU could not receive.
#pragma once
#include <cstddef>
#include <functional>
#include <type_traits>

namespace mt {

// A callable can be shipped to a GPU only if it can be memcpy'd: trivially copyable.
// (This cannot detect a captured host POINTER or REFERENCE: those copy fine and are still wrong on a device.)
template <typename F>
inline constexpr bool device_copyable_v = std::is_trivially_copyable_v<F>;

constexpr std::size_t kVirtualThreads = 256;               // pretend grid: 256 threads in total

// ── transform: out[i] = op(in[i]) ─────────────────────────────
template <typename In, typename Out, typename Op>
void transform(const In* in, Out* out, std::size_t n, Op op) {
    static_assert(device_copyable_v<Op>, "mt::transform: the callable must be trivially copyable (it is copied to the device)");
    static_assert(std::is_invocable_r_v<Out, Op&, const In&>, "mt::transform: op must be callable as Out op(const In&)");
    for (std::size_t tid = 0; tid < kVirtualThreads; ++tid)            // each "thread" runs a grid-stride loop
        for (std::size_t i = tid; i < n; i += kVirtualThreads)
            out[i] = op(in[i]);
}

// ── binary transform: out[i] = op(a[i], b[i]) ──────────────────
template <typename A, typename B, typename Out, typename Op>
void transform(const A* a, const B* b, Out* out, std::size_t n, Op op) {
    static_assert(device_copyable_v<Op>, "mt::transform: the callable must be trivially copyable (it is copied to the device)");
    static_assert(std::is_invocable_r_v<Out, Op&, const A&, const B&>, "mt::transform: op must be callable as Out op(const A&, const B&)");
    for (std::size_t tid = 0; tid < kVirtualThreads; ++tid)
        for (std::size_t i = tid; i < n; i += kVirtualThreads)
            out[i] = op(a[i], b[i]);
}

// ── transform_reduce: reduce(map(in[i])) ───────────────────────
// Each virtual thread makes a private partial result; the partials are then combined (needs an associative `red`).
template <typename In, typename T, typename Map, typename Red>
T transform_reduce(const In* in, std::size_t n, T init, Map map, Red red) {
    static_assert(device_copyable_v<Map> && device_copyable_v<Red>, "mt::transform_reduce: callables must be trivially copyable");
    static_assert(std::is_invocable_r_v<T, Map&, const In&>, "mt::transform_reduce: map must be callable as T map(const In&)");
    static_assert(std::is_invocable_r_v<T, Red&, T, T>, "mt::transform_reduce: red must be callable as T red(T, T)");
    T partial[kVirtualThreads];
    for (std::size_t tid = 0; tid < kVirtualThreads; ++tid) {
        T acc = init;                                                  // init must be the identity of `red` (0 for +, 1 for *)
        for (std::size_t i = tid; i < n; i += kVirtualThreads) acc = red(acc, map(in[i]));
        partial[tid] = acc;
    }
    T total = init;
    for (std::size_t tid = 0; tid < kVirtualThreads; ++tid) total = red(total, partial[tid]);
    return total;
}

template <typename T, typename Red>
T reduce(const T* in, std::size_t n, T init, Red red) {
    return transform_reduce(in, n, init, [](const T& x) { return x; }, red);
}

template <typename In, typename Pred>
std::size_t count_if(const In* in, std::size_t n, Pred pred) {
    static_assert(std::is_invocable_r_v<bool, Pred&, const In&>, "mt::count_if: pred must be callable as bool pred(const In&)");
    return transform_reduce(in, n, std::size_t{0}, [pred](const In& x) { return pred(x) ? std::size_t{1} : std::size_t{0}; },
                            [](std::size_t a, std::size_t b) { return a + b; });
}

} // namespace mt
```

The test program (a plain function, a functor with state, lambdas, standard functors):

```cpp
// lab/main.cpp — using mini_thrust with a function, functors and lambdas, then testing the guards
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>
#include "mini_thrust.h"

// 1. a plain function
float cube(const float& x) { return x * x * x; }

// 2. a functor with state, usable on a device (trivially copyable, __host__ __device__ in real CUDA)
struct Saxpy {
    float a;
    float operator()(const float& x, const float& y) const { return a * x + y; }
};

struct Square { float operator()(const float& x) const { return x * x; } };

int main() {
    const std::size_t n = 1 << 16;
    std::vector<float> x(n), y(n), out(n);
    for (std::size_t i = 0; i < n; ++i) { x[i] = float(i % 7); y[i] = float(i % 5); }

    // ── transform with each kind of callable ──
    mt::transform(x.data(), out.data(), n, cube);                              // function → pointer
    std::printf("transform(cube function)     : out[6] = %g (6^3 = 216)\n", out[6]);
    mt::transform(x.data(), out.data(), n, Square{});                          // functor
    std::printf("transform(Square functor)    : out[6] = %g (36)\n", out[6]);
    const float shift = 10.0f;
    mt::transform(x.data(), out.data(), n, [shift](const float& v) { return v + shift; });   // lambda capturing by value
    std::printf("transform(lambda [shift])    : out[6] = %g (16)\n", out[6]);

    // ── binary transform = SAXPY ──
    std::vector<float> z(n);
    mt::transform(x.data(), y.data(), z.data(), n, Saxpy{2.0f});
    const float a = 2.0f;
    std::vector<float> z2(n);
    mt::transform(x.data(), y.data(), z2.data(), n, [a](const float& xv, const float& yv) { return a * xv + yv; });
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < n; ++i) if (z[i] != 2.0f * x[i] + y[i] || z2[i] != z[i]) ++mismatches;
    std::printf("saxpy: functor and lambda agree with the reference at all %zu elements: mismatches = %zu\n", n, mismatches);

    // ── reductions ──
    float s = mt::reduce(x.data(), n, 0.0f, std::plus<float>());              // a standard functor works too
    float ref = 0; for (float v : x) ref += v;
    float mx = mt::reduce(x.data(), n, -1.0f, [](float p, float q) { return p > q ? p : q; });
    std::printf("reduce(plus)  = %g (reference %g)    reduce(max) = %g\n", s, ref, mx);

    float dot = mt::transform_reduce(x.data(), n, 0.0f, Square{}, std::plus<float>());      // sum of squares
    float dot_ref = 0; for (float v : x) dot_ref += v * v;
    std::printf("sum of squares = %g (reference %g)\n", dot, dot_ref);

    const float threshold = 4.0f;
    std::size_t big = mt::count_if(x.data(), n, [threshold](const float& v) { return v > threshold; });
    std::size_t big_ref = 0; for (float v : x) if (v > threshold) ++big_ref;
    std::printf("count_if(x > 4) = %zu (reference %zu)\n", big, big_ref);

    // ── What does the guard accept? ──
    auto cap_float = [shift](float v) { return v + shift; };
    std::vector<int> big_vec(100);
    auto cap_vector = [big_vec](float v) { return v + float(big_vec.size()); };
    auto cap_ref = [&shift](float v) { return v + shift; };
    std::function<float(float)> fn = cap_float;
    std::printf("\ndevice_copyable_v:\n");
    std::printf("  lambda capturing a float by value : %d  (sizeof %zu)\n", int(mt::device_copyable_v<decltype(cap_float)>), sizeof(cap_float));
    std::printf("  lambda capturing a vector by value: %d  (sizeof %zu)\n", int(mt::device_copyable_v<decltype(cap_vector)>), sizeof(cap_vector));
    std::printf("  lambda capturing a float by ref   : %d  (accepted, but a device could not follow that reference)\n", int(mt::device_copyable_v<decltype(cap_ref)>));
    std::printf("  std::function<float(float)>       : %d\n", int(mt::device_copyable_v<decltype(fn)>));

#ifdef TRY_CAPTURE_VECTOR
    mt::transform(x.data(), out.data(), n, cap_vector);
#endif
#ifdef TRY_STD_FUNCTION
    mt::transform(x.data(), out.data(), n, fn);
#endif
#ifdef TRY_WRONG_SIGNATURE
    mt::transform(x.data(), out.data(), n, [](const std::string&) { return 0.0f; });
#endif
}
```

Output:

```
transform(cube function)     : out[6] = 216 (6^3 = 216)
transform(Square functor)    : out[6] = 36 (36)
transform(lambda [shift])    : out[6] = 16 (16)
saxpy: functor and lambda agree with the reference at all 65536 elements: mismatches = 0
reduce(plus)  = 196603 (reference 196603)    reduce(max) = 6
sum of squares = 851943 (reference 851943)
count_if(x > 4) = 18724 (reference 18724)

device_copyable_v:
  lambda capturing a float by value : 1  (sizeof 4)
  lambda capturing a vector by value: 0  (sizeof 24)
  lambda capturing a float by ref   : 1  (accepted, but a device could not follow that reference)
  std::function<float(float)>       : 0
```

The test data are small integers stored in `float`, so the sums are exact and the comparison with the reference is exact. With arbitrary floats, reduction order changes the rounding, and you would compare with a tolerance (Chapter 24).

### The guards in action

```
-DTRY_CAPTURE_VECTOR / -DTRY_STD_FUNCTION  (7 lines of error each):
  mini_thrust.h:20:19: error: static assertion failed: mt::transform: the callable must be trivially copyable (it is copied to the device)

-DTRY_WRONG_SIGNATURE  (callable takes std::string):
  mini_thrust.h:21:24: error: static assertion failed: mt::transform: op must be callable as Out op(const In&)
  mini_thrust.h:21:24: note: 'std::is_invocable_r_v<float, main()::<lambda(const std::string&)>&, const float&>' evaluates to false
  (followed by a second error: no match for call to the lambda; 16 lines in total)
```

### What to notice

| Piece | Idea |
|---|---|
| `template <typename Op> ... Op op` | the callable is a **template parameter**, passed **by value**: zero overhead, inlined |
| `device_copyable_v<F>` | `std::is_trivially_copyable_v` from Chapter 17: a lambda with a `float` capture is trivially copyable; with a `vector` it is not |
| `std::is_invocable_r_v<Out, Op&, const In&>` | check the signature before the body is compiled |
| the grid-stride loop `for (i = tid; i < n; i += kVirtualThreads)` | the exact loop shape of a real kernel; 256 virtual threads handle `65536` elements |
| `transform_reduce`'s per-thread `partial[]` | each thread reduces its own slice, then the partials are combined: the structure of every GPU reduction |
| `init` must be the identity of `red` | `0` for `+`, `1` for `*`, `-1` (below any value) for `max` here: each virtual thread starts from `init`, and `init` is also folded in once more at the end |

### Honest limits of the guard

- A lambda capturing a **reference** (`[&shift]`) or a **host pointer** is trivially copyable, so it **passes** the check (the table above shows `1`). `is_trivially_copyable` cannot see that the reference points at host memory. The check catches `std::string`, `std::vector`, `std::function` and anything with a non-trivial copy; it does **not** catch bad *addresses*. You still have to capture by value and capture only device pointers.
- Passing the plain function `cube` works here because it decays to a *host* function pointer. On a real GPU a host function pointer is invalid; you would use a functor or a lambda.

### Compare the code and speed (as the curriculum asks)

Run Section 18.6's `callable_cost.cpp` and compare the `run<Op>` instantiations (`g++ -std=c++17 -O2 -S callable_cost.cpp`, then count `call` instructions). The lab's `transform` behaves like `run<lambda>`/`run<Functor>`: the callable is a template parameter, so its body is inlined into the grid-stride loop. That is the property that makes Thrust-style APIs as fast as a hand-written loop.

---

## 18.10 Functors and lambdas in CUDA

Everything above is standard C++ and runs on the host. Here is how the same ideas look with `nvcc`. All code in this section is **untested reference** (no `nvcc` in this environment); check the release notes of your toolkit.

### 1. A functor usable on both sides

```cpp
// untested reference (needs nvcc)
struct Saxpy {
    float a;
    __host__ __device__ float operator()(float x, float y) const { return a * x + y; }
};
```

`__host__ __device__` makes `operator()` compile for both the CPU and the GPU. The struct is plain data (a `float`), so it is trivially copyable and can be passed to a kernel by value.

### 2. Handing it to Thrust

```cpp
// untested reference
#include <thrust/device_vector.h>
#include <thrust/transform.h>

thrust::device_vector<float> x(n), y(n), z(n);
thrust::transform(x.begin(), x.end(), y.begin(), z.begin(), Saxpy{2.0f});
```

Thrust copies the `Saxpy` object into the kernel it generates.

### 3. Your own generic kernel

```cpp
// untested reference
template <typename Op>
__global__ void transform_kernel(const float* in, float* out, int n, Op op) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)   // grid-stride loop
        out[i] = op(in[i]);
}
// launch: transform_kernel<<<blocks, 256>>>(d_in, d_out, n, Scale{3.0f});
```

This is the lab's `transform`, with the virtual threads replaced by real ones. `Op` is a by-value kernel argument: it must be trivially copyable.

### 4. Lambdas on the device: `--extended-lambda`

```cpp
// untested reference — compile with: nvcc -std=c++17 --extended-lambda file.cu
float a = 2.0f;                                                     // a scalar: copied into the lambda
thrust::transform(x.begin(), x.end(), y.begin(), z.begin(),
                  [=] __host__ __device__ (float xv, float yv) { return a * xv + yv; });
```

| Rule | Why |
|---|---|
| Add `--extended-lambda` | without it, a lambda in host code cannot carry a `__device__`/`__host__ __device__` annotation |
| Annotate the lambda: `[=] __device__ (...)` or `__host__ __device__` | tells `nvcc` to compile the body for the GPU |
| Capture **by value** | by-reference captures refer to host memory, invalid on the device |
| Capture only **scalars and device pointers** | a captured host pointer or `std::vector` is garbage on the device |
| Inside a class, copy members to locals first (`float a = this->a;`) | `[=]` in a member function captures `this`, a **host** pointer |
| The enclosing function has restrictions (for example, it cannot be a `private` or `protected` member function) | known `nvcc` limitation of extended lambdas; see the toolkit documentation |
| `std::function` cannot be used in device code | it needs heap allocation and type erasure |

### 5. Thrust placeholders for trivial expressions

```cpp
// untested reference
using namespace thrust::placeholders;
thrust::transform(x.begin(), x.end(), y.begin(), z.begin(), 2.0f * _1 + _2);   // no lambda or functor needed
```

---

## 18.11 The CUDA connection

| This chapter | In CUDA |
|---|---|
| Functor (`operator()`) with data members | the standard way to pass an operation + parameters to Thrust, CUB and your own kernels |
| `__host__ __device__` on `operator()` | callable from both CPU and GPU code |
| Lambda = compiler-generated functor | what `[=] __device__` lambdas are; `--extended-lambda` lets `nvcc` compile them |
| Capture by value | the **only** safe way for a callable that is sent to the GPU |
| Capturing a host pointer / reference | compiles, then crashes or reads garbage on the device |
| Callable as a template parameter, by value | zero-overhead and inlined: Thrust, CUB, your generic kernels |
| `std::function` | **not usable on the device**; fine for host-side callback tables |
| `is_trivially_copyable` on the callable | can it be memcpy'd into the kernel's parameter buffer? |
| Grid-stride loop inside `transform` | the canonical loop for a kernel that handles any `n` with any grid size |
| Associative `red` and its identity `init` | requirements for any parallel reduction |

---

## 18.12 Hands-On Labs

Set up once:

```bash
mkdir -p ~/cpp-for-cuda/ch18/lab && cd ~/cpp-for-cuda/ch18
```

### Lab 1 — Three callables (20 min)

Type in `functors.cpp`. Change `apply_each` to take `const Op& op`, and make `Scale::operator()` **non-const**. Read the error (a `const` object cannot call a non-`const` member). Then restore it. Why does the original `apply_each(std::vector<float>&, Op op)` not complain? (Side note: this chapter's helper is called `apply_each`, not `apply`. With a `std::vector` argument, an unqualified call to `apply(...)` can find `std::apply` through argument-dependent lookup and produce baffling `tuple_size` errors.)

### Lab 2 — Lambda = functor (15 min)

Using `functors.cpp`, write a hand-made struct equivalent to a lambda with **two** captures (`[a, &b]`). Print `sizeof` of both. Explain the size of the reference member.

### Lab 3 — Captures (25 min)

Type in `captures.cpp`. Predict each printed number before running. Then compile with `-DTRY_NO_MUTABLE` and read the error.

### Lab 4 — Catch a dangling capture (20 min)

Type in `dangling.cpp` and compile with `g++ -std=c++17 -g -fsanitize=address,undefined`. Enable `TRY_DANGLE_STACK`, then `TRY_DANGLE_VECTOR`, one at a time. For each, find in the sanitizer report the line of the lambda and the line where memory was freed or went out of scope.

### Lab 5 — Measure the cost (30 min)

Type in `callable_cost.cpp`. Run it three times. Then generate assembly (`g++ -std=c++17 -O2 -S callable_cost.cpp -o cc.s`) and find the four instantiations of `run`. Count `call` instructions in each. Then remove `__attribute__((noinline))` from `run` and re-measure and re-count: does the function-pointer version change? Report what you see; the result depends on the compiler.

### Lab 6 — Standard function objects (20 min)

Type in `std_functors.cpp`. Replace each `std::bind` with a lambda. Write `std::function<float(float)>` table entries that capture a `float` by value; check that none of them need heap allocation by counting `operator new` calls as in `callable_cost.cpp`.

### Lab 7 ⭐ — mini_thrust (60 min)

Build the lab from Section 18.9:

```bash
cd ~/cpp-for-cuda/ch18/lab
g++ -std=c++17 -O2 -Wall -Wextra main.cpp -o mini_thrust && ./mini_thrust
for d in TRY_CAPTURE_VECTOR TRY_STD_FUNCTION TRY_WRONG_SIGNATURE; do
  echo "== $d"; g++ -std=c++17 -D$d main.cpp -o /dev/null 2>&1 | grep error | head -3
done
```

Then do Exercises 5 and 8.

### Lab 8 — Sanitizers (10 min)

```bash
for f in functors captures std_functors callable_cost lab/main; do
  g++ -std=c++17 -g -fsanitize=address,undefined -Ilab $f.cpp -o san && ./san > /dev/null && echo "$f clean"
done
```

All five programs, plus the safe build of `dangling.cpp`, ran clean under ASan and UBSan when this chapter was written.

---

## 18.13 Common Pitfalls

| # | Pitfall | Fix |
|---|---|---|
| 1 | Capturing by reference in a lambda that is **returned or stored** | Capture by value |
| 2 | `[=]` in a member function: it captures `this`, not the members | `[this]`, `[*this]`, or `[n = n]` |
| 3 | Expecting a by-value capture to change: *"read-only variable"* error | add `mutable`, and remember it changes only the lambda's copy |
| 4 | Passing a stateful functor by value and expecting the original to change | `std::ref(f)` or take `Op&` |
| 5 | Capturing a `unique_ptr`: error "use of deleted copy constructor" | init-capture with `std::move` |
| 6 | Assigning a capturing lambda to a function pointer | use `std::function` (host) or a template parameter |
| 7 | Using `std::function` in a hot loop | template parameter; it was ≈ 4× slower here |
| 8 | Using `std::bind` | a lambda is clearer and faster |
| 9 | Passing a lambda to a kernel that captures a **host pointer** or **host reference** | capture scalars and device pointers by value only |
| 10 | Mutable state in a functor shared between GPU threads | make `operator()` `const`; per-thread state lives in local variables |
| 11 | Forgetting `__host__ __device__` on a functor's `operator()` | annotate it; otherwise it is host-only |
| 12 | Using `--extended-lambda` lambdas in `private` member functions | move the lambda to a public function or a named functor |
| 13 | `init` of a reduction that is not the identity of the operator | `0` for sum, `1` for product, lowest value for max |
| 14 | Recursion in a lambda by naming it | pass `self`, or write a named function |
| 15 | Relying on `is_trivially_copyable` to prove a lambda is GPU-safe | it does not see bad addresses; review the captures |

---

## 18.14 Exercises

### Easy

1. Write a functor `AddN` with a data member `n` and `operator()(int x) const` returning `x + n`. Call it from `std::transform`.
2. Rewrite the same operation as a lambda. Print `sizeof` of both.
3. Write a lambda `[](auto a, auto b) { return a > b ? a : b; }` and call it with `int`, `double`, and `std::string`.
4. Predict the output: `int x = 1; auto f = [x]() mutable { return ++x; }; f(); f(); std::printf("%d %d", f(), x);`

### Medium

5. Add `mt::transform_if(in, out, n, pred, op)` to `mini_thrust.h` that writes `out[i] = op(in[i])` only where `pred(in[i])` is true. Test with a lambda. (Which elements of `out` are unchanged otherwise?)
6. Write `make_counter()` that returns a lambda with its own private count (init-capture + `mutable`). Call it twice and show the two counters are independent.
7. Rewrite `std::bind(axpy, 2.0f, _1, _2)` as a lambda and confirm both give the same results for 100 random inputs.
8. Add `mt::transform_stateless`, which accepts only **captureless** callables (`std::is_empty_v<Op>`). Show that `[](float x){...}` and `Square{}` pass, while `[shift](float x){...}` and `Saxpy{2.0f}` are rejected. Then explain why this is a stricter (but safer) rule than `is_trivially_copyable`, and what it cannot express.

### Challenging

9. Write `compose(f, g)` returning a lambda that computes `g(f(x))`. Make it variadic: `compose(f, g, h, ...)`. (Combine Chapter 17's variadic templates with this chapter.)
10. Write `mt::scan_inclusive(in, out, n, op)` for an associative `op` using a two-phase algorithm: per-virtual-thread partial sums, a sequential scan of the partials, then a fix-up pass. Check it against `std::partial_sum`.
11. Implement a tiny `Function<R(Args...)>` (type-erased callable) with a virtual base class and a templated derived class. Count heap allocations. Compare its speed with `std::function` and a template parameter.

---

## 18.15 Quiz

1. What is a functor?
2. What does the compiler generate for `[k](float x) { return k * x; }`?
3. Why is `operator()` of a lambda `const` by default? How do you change it?
4. What is the difference between `[a]` and `[&a]` when `a` changes after the lambda is created?
5. Why can't a capturing lambda convert to a function pointer?
6. What does `[p = std::move(q)]` do, and why is it needed for a `unique_ptr`?
7. In a member function, what does `[=]` capture?
8. What is the problem with `return [&local]() { return local; };`?
9. Rank by speed in a hot loop: function pointer, template-parameter lambda, `std::function`. Why?
10. When does a `std::function` allocate on the heap?
11. Why do Thrust and CUB take callables as **template parameters by value**?
12. Why is capturing a host pointer in a lambda for a GPU a bug even though the pointer is captured **by value**?
13. Does `std::is_trivially_copyable_v` prove a lambda is safe to send to a GPU? What does it miss?
14. Which flag do you need to put `__device__` on a lambda in host code?

<details><summary><b>Answers</b></summary>

1. A class (or struct) with `operator()`, so objects of it can be called like functions; it may carry state in its data members.
2. An unnamed struct with a member `float k` and a `const` `operator()(float x)` whose body is the lambda body; the lambda expression creates an object of it, initialized from `k`.
3. The generated call operator is `const`, so by-value captures are read-only inside. Add the `mutable` keyword after the parameter list to allow changing the lambda's own copies (the original variable is unaffected).
4. `[a]` is a snapshot taken at creation; later changes to `a` are not seen. `[&a]` is a reference: the lambda sees the current value when it is called.
5. A capturing lambda has state (members). A function pointer holds only an address and has nowhere to store that state. Only captureless lambdas convert.
6. It creates a member of the lambda by **moving** `q` into it. `unique_ptr` cannot be copied, so a normal by-value capture (`[q]`) is ill-formed; the lambda then becomes move-only.
7. It captures **`this`**, a pointer to the object, and the members you use are read through it at call time. It does not copy the members (C++20 deprecates the implicit capture).
8. `local` is destroyed when the function returns; the returned lambda holds a dangling reference. Capture by value instead.
9. Template-parameter lambda (inlined, no call) **fastest**; function pointer (indirect call) and `std::function` (indirect call through its wrapper) slower. Here ≈ 70 ms vs ≈ 290 ms vs ≈ 280 ms.
10. When the stored callable does not fit in the small buffer inside the `std::function` object (it is only a couple of pointers in size). Here a 4-byte capture needed 0 allocations; a 128-byte capture needed 1.
11. The compiler then knows the exact type, so it can **inline** the body (zero overhead), and the object is a plain value that can be copied into the kernel's parameter buffer.
12. Copying the pointer copies the *address*, not the data; that address is meaningful only on the host. The device dereferences it and faults or reads garbage.
13. No. It proves the object has no non-trivial copy (so no `std::string`/`std::vector`/`std::function` members), but it cannot see that a captured pointer or reference points to host memory.
14. `--extended-lambda` (with `nvcc`).

</details>

---

## 18.16 Cheat Sheet

```cpp
// Functor
struct Scale { float k; float operator()(float x) const { return k * x; } };

// Lambda: [captures](params) mutable -> ret { body }
[]            // nothing                [a]        // copy a (at creation)
[&a]          // reference a            [=] [&]    // all by copy / by reference
[x = expr]    // init-capture           [p = std::move(p)]   // move-only types
[this] [*this]// pointer / copy of the object
[](auto a, auto b) { return a + b; }   // generic lambda
[a]() mutable { return ++a; }          // may change its OWN copy
constexpr auto sq = [](int x) { return x * x; };   // usable at compile time
const auto v = [&] { /* logic */ return 3; }();    // immediately invoked

// Taking a callable
template <typename Op> void run(Op op);            // default: inlined, GPU-friendly
void run(std::function<float(float)> op);          // runtime polymorphism, host only

// <functional>
std::plus<>{}  std::multiplies<>{}  std::less<>{}  std::greater<>{}
std::invoke(f, args...)   std::ref(x)   std::cref(x)

// Check a callable before shipping it
static_assert(std::is_trivially_copyable_v<Op>);
static_assert(std::is_invocable_r_v<Out, Op&, const In&>);
```

### Host → CUDA mapping

| Host C++ (this chapter) | CUDA use |
|---|---|
| Functor with `operator() const` | `struct Op { __host__ __device__ float operator()(float) const; };` passed to Thrust, CUB or a kernel |
| Lambda `[=]` | `[=] __host__ __device__ (...)`, compiled with `--extended-lambda` |
| Capture by value | required for anything sent to the device |
| `template <typename Op> ... Op op` | `template <typename Op> __global__ void k(..., Op op)` |
| Grid-stride loop | `for (i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x)` |
| `std::function` | host-side callbacks only |
| `thrust::placeholders` (`_1`, `_2`) | tiny expressions without writing a functor |

**Next:** Chapter 19 — STL Essentials for CUDA Work
