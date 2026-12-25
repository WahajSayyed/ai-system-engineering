# Chapter 16: Templates I — Function and Class Templates ⭐

> **Part 2 — Modern C++ for CUDA Host and Device Code** · Prerequisites: Chapters 1–15 · Estimated time: 7–9 hours

Open almost any real CUDA code base and the first thing you find is a template:

```cpp
template <typename T, int BLOCK_SIZE>
__global__ void reduce(const T* in, T* out, int n);
```

One source file, many kernels: `float`, `double`, `int`, with a block size the compiler knows. CUB, Thrust, cuBLAS wrappers, PyTorch's CUDA operators and CUTLASS are all built this way. You've already *used* templates (`std::vector<float>`, `HostBuffer<T>`, `DeviceBuffer<T>`, `std::unique_ptr<T, D>`), but treated them as black boxes. This chapter opens the box: how the compiler turns a template into real functions, what it deduces from your arguments, how to control it, and what it costs.

Chapter 17 builds on this with specialization, `constexpr`, type traits, variadic templates and concepts.

---

## Learning Objectives

By the end of this chapter you will be able to:

1. Write function templates and predict what type the compiler deduces for `T`
2. Explain the difference between a template and an **instantiation**, and see instantiations in the object file
3. Write class templates with type and non-type parameters, member templates, alias templates and variable templates
4. Use `typename`, `template` and `this->` where dependent names require them
5. Use class template argument deduction (CTAD)
6. Use **non-type template parameters** (`template <int N>`) to give the compiler compile-time constants, and measure the effect
7. Explain why template definitions usually live in headers, and use **explicit instantiation** and `extern template` to control where code is generated
8. Read a template error message and know what it costs in compile time and code size
9. Write a templated `reduce<T, BLOCK_SIZE>` and `tiled_matmul<TILE, T>` in the shape of a CUDA kernel

---

## 16.1 The Problem: One Algorithm, Many Types

Chapter 4 gave you overloading: one name, several functions. Suppose you need `saxpy` for `float` and `double`:

```cpp
void saxpy(int n, float  a, const float*  x, float*  y) { for (int i = 0; i < n; ++i) y[i] = a * x[i] + y[i]; }
void saxpy(int n, double a, const double* x, double* y) { for (int i = 0; i < n; ++i) y[i] = a * x[i] + y[i]; }
```

The two bodies are identical. Add `int`, `__half`, complex numbers, and you maintain six copies of the same loop, and a bug fix must be made six times. A **template** states the algorithm once and lets the compiler write the copies:

```cpp
template <typename T>
void saxpy(int n, T a, const T* x, T* y) { for (int i = 0; i < n; ++i) y[i] = a * x[i] + y[i]; }
```

This isn't a macro (Chapter 9): it's type-checked, scoped, and understood by the compiler. It's also not a function. It's a **recipe**. Nothing exists until you use it.

---

## 16.2 Function Templates and Type Deduction

```cpp
// function_templates.cpp — templates, type deduction, and what the compiler really generates
#include <cstdio>
#include <string>
#include <typeinfo>
#include <cxxabi.h>
#include <cstdlib>
#include <memory>
#include <type_traits>
#include <utility>

// A function template: a RECIPE. Nothing is generated until it's used with concrete types.
template <typename T>
T maximum(T a, T b) { return a < b ? b : a; }

template <typename T>
void swap_values(T& a, T& b) { T tmp = std::move(a); a = std::move(b); b = std::move(tmp); }

// Two template parameters, and an explicit return type that cannot be deduced
template <typename R, typename A, typename B>
R add_as(A a, B b) { return static_cast<R>(a) + static_cast<R>(b); }

// Readable type names (GCC/Clang): demangle typeid(T).name()
template <typename T>
std::string name_of() {
    int status;
    std::unique_ptr<char, void (*)(void*)> s(abi::__cxa_demangle(typeid(T).name(), nullptr, nullptr, &status), std::free);
    std::string n = status == 0 ? s.get() : typeid(T).name();
    if (std::is_const_v<std::remove_reference_t<T>>)    n += " const";
    if (std::is_lvalue_reference_v<T>)  n += "&";
    if (std::is_rvalue_reference_v<T>)  n += "&&";
    return n;
}

// What does the compiler deduce for T in each parameter style?
template <typename T> void by_value(T)            { std::printf("    by value   T = %s\n", name_of<T>().c_str()); }
template <typename T> void by_cref(const T&)      { std::printf("    const T&   T = %s\n", name_of<T>().c_str()); }
template <typename T> void by_ref(T&)             { std::printf("    T&         T = %s\n", name_of<T>().c_str()); }
template <typename T> void by_fwd(T&&)            { std::printf("    T&&        T = %s\n", name_of<T>().c_str()); }

int main() {
    std::printf("deduction from arguments:\n");
    std::printf("  maximum(3, 7)         = %d\n", maximum(3, 7));              // T = int
    std::printf("  maximum(2.5, -1.0)    = %.1f\n", maximum(2.5, -1.0));       // T = double
    std::printf("  maximum<float>(1, 2.5)= %.1f  (explicit T makes 1 -> 1.0f, 2.5 -> 2.5f)\n", maximum<float>(1, 2.5));
    std::printf("  maximum(string)       = %s\n", maximum(std::string("apple"), std::string("pear")).c_str());
#ifdef TRY_MIXED
    maximum(1, 2.5);                       // error: T deduced as int from one argument and double from the other
#endif

    int x = 1, y = 2;
    swap_values(x, y);
    std::printf("  swap_values: x=%d y=%d\n", x, y);
    std::printf("  add_as<double>(1, 2.5f) = %.1f   (R can't be deduced: written explicitly; A and B are deduced)\n",
                add_as<double>(1, 2.5f));

    std::printf("how each parameter style deduces T:\n");
    int i = 42; const int ci = 7; int& ri = i;
    std::printf("  argument: int lvalue\n");        by_value(i); by_cref(i); by_ref(i); by_fwd(i);
    std::printf("  argument: const int lvalue\n");  by_value(ci); by_cref(ci); by_ref(ci); by_fwd(ci);
    std::printf("  argument: int& (a reference)\n");by_value(ri);
    std::printf("  argument: int rvalue (42)\n");   by_value(42); by_cref(42); by_fwd(42);
    std::printf("  argument: array int[3]\n");      int arr[3] = {1,2,3}; by_value(arr); by_ref(arr);
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 function_templates.cpp -o function_templates && ./function_templates
```
```
deduction from arguments:
  maximum(3, 7)         = 7
  maximum(2.5, -1.0)    = 2.5
  maximum<float>(1, 2.5)= 2.5  (explicit T makes 1 -> 1.0f, 2.5 -> 2.5f)
  maximum(string)       = pear
  swap_values: x=2 y=1
  add_as<double>(1, 2.5f) = 3.5   (R can't be deduced: written explicitly; A and B are deduced)
how each parameter style deduces T:
  argument: int lvalue
    by value   T = int
    const T&   T = int
    T&         T = int
    T&&        T = int&
  argument: const int lvalue
    by value   T = int
    const T&   T = int
    T&         T = int const
    T&&        T = int const&
  argument: int& (a reference)
    by value   T = int
  argument: int rvalue (42)
    by value   T = int
    const T&   T = int
    T&&        T = int
  argument: array int[3]
    by value   T = int*
    T&         T = int [3]
```

How it works:

- **`template <typename T>`** introduces a **template parameter**. `class` and `typename` mean the same thing here. The call `maximum(3, 7)` makes the compiler **deduce** `T = int` from the arguments, **generate** a real function `maximum<int>`, and call it. `maximum(2.5, -1.0)` generates a *second*, unrelated function, `maximum<double>`.
- **The same `T` must come out of every argument.** `maximum(1, 2.5)` is an error (T would be both `int` and `double`):
  ```
  function_templates.cpp:44:12: error: no matching function for call to 'maximum(int, double)'
  function_templates.cpp:10:3: note: candidate: 'template<class T> T maximum(T, T)'
  function_templates.cpp:10:3: note:   template argument deduction/substitution failed:
  ```
  Fix it by naming `T` yourself, `maximum<double>(1, 2.5)`, or by giving the function two parameters.
- **Parameters that can't be deduced** (here the return type `R`) must be written explicitly, and must come *first* in the parameter list so the rest can still be deduced: `add_as<double>(1, 2.5f)`.
- **Templates only need what they use.** `maximum` requires `operator<` on `T` and a copy constructor, and nothing else. Chapter 15's `Vec3` has no `<`, so `maximum(v1, v2)` fails to compile. That's a feature: "duck typing" checked at compile time.

### The deduction rules

The second half of the output is the part to remember:

| Parameter declared as | Argument | Deduced `T` | Notes |
|---|---|---|---|
| `T` (by value) | `int`, `const int`, `int&` | `int` | **Drops** top-level `const` and references: you get a copy |
| `T` (by value) | `int[3]` | `int*` | Arrays **decay** to pointers |
| `const T&` | anything of type `X` or `const X` | `X` | The `const` is in the parameter, not in `T` |
| `T&` | `const int` | `const int` | `const` is kept: you can't bind a non-const reference to it |
| `T&` | `int[3]` | `int[3]` | An array *reference* keeps its size (useful: `template <typename T, int N> void f(T (&a)[N])`) |
| `T&&` | lvalue `int` | `int&` | A **forwarding reference**: `T` becomes a reference, and the parameter collapses to `int&` |
| `T&&` | rvalue `42` | `int` | The parameter is a real `int&&` |

`T&&` with a *deduced* `T` is not an rvalue reference. It's a **forwarding reference** that accepts anything and remembers whether it was an lvalue or rvalue. It's how `std::make_unique`, `emplace_back` and Chapter 17's `launch(kernel, args...)` pass arguments through unchanged.

### Template or non-template? The non-template wins ties

```cpp
// dependent_names.cpp — the three small keywords templates force on you, plus overload preference
#include <cstdio>
#include <vector>

template <typename T> struct Base { T value = T(7); void hello() const { std::printf("    Base<T>::hello\n"); } };

// 1. Inside a class template, members of a DEPENDENT base class are invisible unless you say `this->`
template <typename T>
struct Derived : Base<T> {
    T get() const {
#ifdef TRY_NO_THIS
        return value;                    // error: 'value' was not declared in this scope
#else
        return this->value;              // OK (or: Base<T>::value, or `using Base<T>::value;`)
#endif
    }
};

// 2. `typename`: a nested NAME that depends on T is assumed to be a value unless you say it's a type
template <typename C>
void print_first(const C& c) {
    typename C::const_iterator it = c.begin();           // without `typename`: error
    std::printf("    first element: %g\n", double(*it));
}

// 3. `template`: calling a member template through a dependent object
struct Converter {
    template <typename U> U as() const { return U(3.9); }
};
template <typename X>
int truncated(const X& x) { return x.template as<int>(); }     // without `template`, `<` is parsed as less-than

// 4. A non-template function beats a template when both match equally well
template <typename T> void describe(T)  { std::printf("    template version\n"); }
void describe(int)                      { std::printf("    non-template version (preferred for int)\n"); }

int main() {
    std::printf("1. this->\n");
    Derived<int> d;  std::printf("    get() = %d\n", d.get());
    d.hello();
    std::printf("2. typename\n");
    print_first(std::vector<float>{2.5f, 1.0f});
    std::printf("3. template\n");
    std::printf("    truncated(Converter) = %d\n", truncated(Converter{}));
    std::printf("4. overload preference\n");
    describe(5);          // exact match for both → the non-template wins
    describe(5.0);        // only the template fits without conversion
    describe<int>(5);     // forcing the template version
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 dependent_names.cpp -o dependent_names && ./dependent_names
```
```
1. this->
    get() = 7
    Base<T>::hello
2. typename
    first element: 2.5
3. template
    truncated(Converter) = 3
4. overload preference
    non-template version (preferred for int)
    template version
    template version
```

Part 4: when a plain function and a template match equally well, the plain function wins. Calling `describe(5.0)` has no exact non-template match, so the template is used. `describe<int>(5)` forces the template.

Parts 1–3 are the three small keywords templates make you write. They all come from the same cause: inside a template, the compiler **can't look inside a type that depends on `T`** until `T` is known, so it needs hints.

| Situation | Hint | Without it |
|---|---|---|
| Using a member of a **dependent base class** (`Derived<T> : Base<T>`) | `this->value` (or `Base<T>::value`, or `using Base<T>::value;`) | `error: 'value' was not declared in this scope` |
| Naming a **nested type** of a dependent type (`C::const_iterator`) | `typename C::const_iterator` | The compiler assumes it's a *value* |
| Calling a **member template** on a dependent object (`x.as<int>()`) | `x.template as<int>()` | `<` is parsed as "less than" |

---

## 16.3 Class Templates

A class template is the same idea for types. `std::vector<T>`, `std::unique_ptr<T, D>`, your `HostBuffer<T>`: all class templates.

```cpp
// class_templates.cpp — class templates: type parameters, non-type parameters, members, CTAD
#include <cstddef>
#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

// ── A fixed-size array whose SIZE is part of the type (like std::array / a __shared__ array) ──
template <typename T, std::size_t N>
class StaticArray {
public:
    using value_type = T;                               // nested types: how generic code asks "what do you hold?"
    static constexpr std::size_t size() { return N; }

    T&       operator[](std::size_t i)       { return data_[i]; }
    const T& operator[](std::size_t i) const { return data_[i]; }
    T*       begin()       { return data_; }
    T*       end()         { return data_ + N; }
    const T* begin() const { return data_; }
    const T* end()   const { return data_ + N; }

    // A MEMBER template: converts to an array of another element type
    template <typename U>
    StaticArray<U, N> as() const {
        StaticArray<U, N> out;
        for (std::size_t i = 0; i < N; ++i) out[i] = static_cast<U>(data_[i]);
        return out;
    }

    static inline int instances_created = 0;            // a static member: ONE PER INSTANTIATION
    StaticArray() : data_{} { ++instances_created; }
private:
    T data_[N];
};

// ── An alias template and a variable template ──────────────────────────────
template <std::size_t N> using FloatArray = StaticArray<float, N>;
template <typename T> constexpr T kPi = T(3.14159265358979323846L);

// ── A class template over a type: a simple stack backed by std::vector ──────────
template <typename T>
class Stack {
public:
    void push(T v)        { items_.push_back(std::move(v)); }
    T    pop()            { T v = std::move(items_.back()); items_.pop_back(); return v; }
    bool empty() const    { return items_.empty(); }
    std::size_t size() const { return items_.size(); }
private:
    std::vector<T> items_;
    // `typename` is needed when naming a nested type of a dependent type:
    //   typename std::vector<T>::iterator it;
};

// ── A pair, to show class template argument deduction (CTAD, C++17) ─────────────
template <typename A, typename B>
struct Pair {
    A first; B second;
    Pair(A a, B b) : first(std::move(a)), second(std::move(b)) {}
};
// (An explicit deduction guide would go here if the constructor didn't spell the types out.)

// ── A function template that works on ANY container with begin()/end() and value_type ─
template <typename Container>
typename Container::value_type sum_all(const Container& c) {      // `typename`: value_type depends on Container
    typename Container::value_type total{};
    for (const auto& x : c) total += x;
    return total;
}

int main() {
    StaticArray<float, 4> a;
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = 0.5f * float(i + 1);
    std::printf("StaticArray<float,4>: sizeof = %zu, size() = %zu, sum = %.1f\n", sizeof(a), a.size(), sum_all(a));

    auto b = a.as<int>();                                // member template with U = int
    std::printf("as<int>: ");
    for (int v : b) std::printf("%d ", v);
    std::printf("(type is StaticArray<int,4>, sizeof = %zu)\n", sizeof(b));

    // Different arguments → different, unrelated types, each with its OWN static member
    StaticArray<float, 8> c1, c2;
    StaticArray<double, 4> d1;
    std::printf("instances: <float,4>=%d  <float,8>=%d  <double,4>=%d  <int,4>=%d\n",
                StaticArray<float, 4>::instances_created, StaticArray<float, 8>::instances_created,
                StaticArray<double, 4>::instances_created, StaticArray<int, 4>::instances_created);
    static_assert(!std::is_same_v<StaticArray<float, 4>, StaticArray<float, 8>>, "N is part of the type");
    static_assert(std::is_same_v<FloatArray<4>, StaticArray<float, 4>>, "alias template");
    (void)c1; (void)c2; (void)d1;

    std::printf("variable template: kPi<float> = %.7f, kPi<double> = %.15f\n", kPi<float>, kPi<double>);

    Stack<std::string> s;
    s.push("kernel"); s.push("launch");
    std::string top = s.pop();                           // pop in separate statements: argument evaluation order is unspecified
    std::string next = s.pop();
    std::printf("Stack<string>: popped '%s', then '%s', empty=%d\n", top.c_str(), next.c_str(), s.empty());

    Pair p(42, 2.5f);                                    // CTAD: Pair<int, float>, no <> needed
    Pair q(std::string("n"), 7);
    std::printf("CTAD: Pair<int,float> {%d, %.1f}, Pair<string,int> {%s, %d}\n", p.first, p.second, q.first.c_str(), q.second);
    std::vector v{1.5, 2.5, 3.5};                        // CTAD from std: vector<double>
    std::printf("std::vector v{1.5, 2.5, 3.5}: sum = %.1f\n", sum_all(v));
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 class_templates.cpp -o class_templates && ./class_templates
```
```
StaticArray<float,4>: sizeof = 16, size() = 4, sum = 5.0
as<int>: 0 1 1 2 (type is StaticArray<int,4>, sizeof = 16)
instances: <float,4>=1  <float,8>=2  <double,4>=1  <int,4>=1
variable template: kPi<float> = 3.1415927, kPi<double> = 3.141592653589793
Stack<string>: popped 'launch', then 'kernel', empty=1
CTAD: Pair<int,float> {42, 2.5}, Pair<string,int> {n, 7}
std::vector v{1.5, 2.5, 3.5}: sum = 7.5
```

What this file teaches:

- **Each distinct argument list is a different, unrelated type.** `StaticArray<float, 4>` and `StaticArray<float, 8>` can't be assigned to each other (`static_assert` proves it). Each has its **own static member**: `instances` shows `<float,4>=1`, `<float,8>=2` (two objects were created), and `<int,4>=1` (created inside `as<int>()`).
- **Nested types** (`using value_type = T;`) are how generic code asks a type "what do you hold?". `sum_all` works for `StaticArray`, `std::vector` and anything else with `value_type`, `begin()` and `end()`.
- **Member templates** (`as<U>()`) are templates inside a class: the class is fixed, and the member has its own parameter. This is how `std::vector` can be constructed from any iterator pair and how `unique_ptr<Derived>` converts to `unique_ptr<Base>` (Chapter 14).
- **Alias templates** (`template <std::size_t N> using FloatArray = StaticArray<float, N>;`) are a template of type *names*, easier to read than the full type.
- **Variable templates** (`kPi<float>`, since C++14) give you a constant per type, which is exactly what you want for `epsilon<T>`, `max_value<T>`, `block_size<T>`.
- **Class template argument deduction (CTAD, C++17).** `Pair p(42, 2.5f)` deduces `Pair<int, float>` from the constructor arguments, and `std::vector v{1.5, 2.5, 3.5}` deduces `vector<double>`. For simple templates the compiler derives the guide from the constructors. For harder cases, you add a **deduction guide** (`Pair(A, B) -> Pair<A, B>;`).
- **Member functions are instantiated lazily**: only the ones you actually call generate code. A class template can have members that wouldn't compile for some `T`, as long as nobody calls them with that `T`.
- **Evaluation order bug caught in the source:** the two `pop()` calls are in separate statements. In one `printf`, the order they run in is unspecified (GCC evaluates right-to-left; Chapter 11 met this).

> 🎯 **CUDA alert:** `StaticArray<T, N>` is the shape of a per-thread register array or a `__shared__` tile, with the size in the type, so it needs no heap. CUDA's own `float2`/`float3`/`float4` are the non-template ancestors of this design. Your `DeviceBuffer<T>` from Chapter 12 is a class template whose `static_assert(is_trivially_copyable_v<T>)` rejects element types that can't be `memcpy`'d.

---

## 16.4 Non-Type Template Parameters: Constants the Compiler Can Use

A template parameter doesn't have to be a type. `template <int N>` takes an integer **known at compile time**. The compiler then treats `N` as a literal in the generated code.

```cpp
// nontype.cpp — non-type template parameters: compile-time constants the compiler can exploit
#include <chrono>
#include <cstdio>
#include <vector>

// Same dot product, N known at run time vs at compile time
[[gnu::noinline]] float dot_runtime(const float* x, const float* y, int n) {
    float s = 0;
    for (int i = 0; i < n; ++i) s += x[i] * y[i];
    return s;
}
template <int N>
[[gnu::noinline]] float dot_fixed(const float* x, const float* y) {
    float s = 0;
    for (int i = 0; i < N; ++i) s += x[i] * y[i];           // N is a constant: -O2 fully unrolls small N
    return s;
}

// Compile-time arithmetic with no loop at all: recursion on the template parameter
template <int N> struct Factorial { static constexpr long long value = N * Factorial<N - 1>::value; };
template <>      struct Factorial<0> { static constexpr long long value = 1; };   // full specialization ends it

// Compile-time sized buffer: size is part of the TYPE, so no heap and no size field
template <typename T, int N>
struct SmallBuffer {
    T data[N];
    static constexpr int size = N;
};

int main() {
    float x[4] = {1, 2, 3, 4}, y[4] = {5, 6, 7, 8};
    std::printf("dot_runtime(n=4) = %.0f, dot_fixed<4> = %.0f\n", dot_runtime(x, y, 4), dot_fixed<4>(x, y));

    std::printf("Factorial<10>::value = %lld (computed by the compiler)\n", Factorial<10>::value);
    static_assert(Factorial<5>::value == 120, "checked at compile time");

    SmallBuffer<float, 32> sb;
    std::printf("SmallBuffer<float,32>: sizeof = %zu, size = %d (a 'shared memory tile' in miniature)\n", sizeof(sb), sb.size);

    // Does a compile-time N help in a hot loop? Time many tiny dot products (like per-thread work in a kernel)
    const int reps = 20'000'000;
    std::vector<float> v(8, 1.0f);
    volatile float sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) sink = sink + dot_runtime(v.data(), v.data(), 8);
    double t_run = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) sink = sink + dot_fixed<8>(v.data(), v.data());
    double t_fix = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%d dot products of length 8: runtime n = %.1f ms, template N = %.1f ms\n", reps, t_run, t_fix);
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 nontype.cpp -o nontype && ./nontype
```
```
dot_runtime(n=4) = 70, dot_fixed<4> = 70
Factorial<10>::value = 3628800 (computed by the compiler)
SmallBuffer<float,32>: sizeof = 128, size = 32 (a 'shared memory tile' in miniature)
20000000 dot products of length 8: runtime n = 117.4 ms, template N = 57.0 ms
```

(A second run gave 112.5 ms and 63.6 ms.) The same loop is about **2× faster** when the trip count is a template parameter. Look at the generated code for the two versions (`g++ -O2 -S`):

| | `dot_runtime(x, y, n)` | `dot_fixed<8>(x, y)` |
|---|---|---|
| Instructions | 18 | 29 |
| **Conditional jumps** | **2** (the loop's branches) | **0** |

With `N = 8` known, `-O2` **fully unrolls** the loop: eight multiply-adds in straight-line code, no counter, no branch, and the compiler is free to reorder them and use vector instructions. The function is longer but executes fewer instructions.

Allowed non-type parameters: integers, `bool`, `enum`, pointers and references to objects with linkage, `std::nullptr_t` and (C++20) floating-point values and literal class types. The argument must be a **constant expression**: `dot_fixed<n>` with a runtime `int n` doesn't compile.

`Factorial<N>` is the old-school compile-time program: recursion through template instantiation, ended by a **full specialization** (`Factorial<0>`). Modern code does this with `constexpr` functions instead (Chapter 17). It's shown because you'll meet it in older libraries.

### A `reduce<T, BLOCK_SIZE>` in the shape of a CUDA kernel

```cpp
// reduce_block.cpp — template<typename T, int BLOCK_SIZE> reduce: a CPU emulation of one CUDA thread block
#include <cstdio>
#include <numeric>
#include <vector>

// On the GPU:  template <typename T, int BLOCK_SIZE> __global__ void reduce(const T* in, T* block_sums, int n)
// Here each "thread" is a loop iteration; __syncthreads() is the boundary between loops.
template <typename T, int BLOCK_SIZE>
void reduce(const T* in, T* block_sums, int n) {
    static_assert((BLOCK_SIZE & (BLOCK_SIZE - 1)) == 0 && BLOCK_SIZE >= 2, "BLOCK_SIZE must be a power of two");
    const int num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    for (int block = 0; block < num_blocks; ++block) {            // blockIdx.x
        T smem[BLOCK_SIZE];                                       // __shared__ T smem[BLOCK_SIZE];  (size = a compile-time constant)
        for (int tid = 0; tid < BLOCK_SIZE; ++tid) {              // each thread loads one element
            int i = block * BLOCK_SIZE + tid;
            smem[tid] = i < n ? in[i] : T(0);
        }                                                         // __syncthreads();
        for (int stride = BLOCK_SIZE / 2; stride > 0; stride /= 2) {      // the tree reduction: log2(BLOCK_SIZE) rounds
            for (int tid = 0; tid < stride; ++tid) smem[tid] += smem[tid + stride];
        }                                                         // (a __syncthreads() after every round)
        block_sums[block] = smem[0];                              // thread 0 writes the block's sum
    }
}

template <typename T, int BLOCK_SIZE>
T total(const std::vector<T>& v) {
    int blocks = (int(v.size()) + BLOCK_SIZE - 1) / BLOCK_SIZE;
    std::vector<T> partial(blocks);
    reduce<T, BLOCK_SIZE>(v.data(), partial.data(), int(v.size()));
    return std::accumulate(partial.begin(), partial.end(), T(0));  // second pass on the host (or a second kernel)
}

int main() {
    const int n = 1000;
    std::vector<float>  vf(n, 0.5f);
    std::vector<double> vd(n, 0.25);
    std::vector<int>    vi(n, 3);
    std::printf("one source, three element types, three block sizes (expected 500, 250, 3000):\n");
    std::printf("  reduce<float, 128>:  %g\n", total<float, 128>(vf));
    std::printf("  reduce<double, 256>: %g\n", total<double, 256>(vd));
    std::printf("  reduce<int, 64>:     %d\n", total<int, 64>(vi));
    std::printf("  reduce<float, 32> == reduce<float, 512> ? %s\n", total<float, 32>(vf) == total<float, 512>(vf) ? "yes" : "no");
    std::printf("  tail handling: n=1000 with BLOCK_SIZE=256 uses %d blocks; the last is padded with zeros\n", (n + 255) / 256);
#ifdef TRY_BAD_BLOCK
    total<float, 100>(vf);          // static_assert: BLOCK_SIZE must be a power of two
#endif
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 reduce_block.cpp -o reduce_block && ./reduce_block
```
```
one source, three element types, three block sizes (expected 500, 250, 3000):
  reduce<float, 128>:  500
  reduce<double, 256>: 250
  reduce<int, 64>:     3000
  reduce<float, 32> == reduce<float, 512> ? yes
  tail handling: n=1000 with BLOCK_SIZE=256 uses 4 blocks; the last is padded with zeros
```

Compile-time `BLOCK_SIZE` gives you three things at once:

1. **The shared array has a size**: `T smem[BLOCK_SIZE]` becomes `__shared__ T smem[BLOCK_SIZE]`. Shared memory must be sized at compile time (or via the dynamic-shared-memory launch parameter).
2. **The tree-reduction loop `stride = BLOCK_SIZE/2; stride > 0; stride /= 2` has a known trip count**, so it unrolls into exactly `log2(BLOCK_SIZE)` steps with no loop overhead.
3. **`static_assert` can reject bad configurations** at compile time. With `-DTRY_BAD_BLOCK` (`BLOCK_SIZE = 100`):
   ```
   reduce_block.cpp:10:51: error: static assertion failed: BLOCK_SIZE must be a power of two
   ```
   The tree reduction only works for powers of two, and a launch with block size 100 never compiles, so it can't silently produce wrong sums.

---

## 16.5 Instantiation: Implicit, Explicit, and Why Templates Live in Headers

When you write `scale<float>(...)`, the compiler **instantiates** the template: it substitutes `float` for `T` and compiles the result into real machine code. This happens **per translation unit** (Chapter 10), and the compiler needs to see the template's **full definition** to do it.

That creates a problem for the "declaration in `.h`, definition in `.cpp`" habit from Chapter 10:

```cpp
// scale.h — declaration only; the definition lives in scale.cpp
#pragma once
template <typename T>
void scale(T* data, int n, T factor);
```

```cpp
// scale.cpp — the template DEFINITION, in a .cpp file
#include "scale.h"
template <typename T>
void scale(T* data, int n, T factor) {
    for (int i = 0; i < n; ++i) data[i] *= factor;
}
#ifdef EXPLICIT_INSTANTIATION
// Explicit instantiation definitions: "generate these versions HERE, in this object file"
template void scale<float>(float*, int, float);
template void scale<double>(double*, int, double);
#endif
```

```cpp
// main.cpp — uses scale<float> and scale<double> but only sees the declaration
#include <cstdio>
#include "scale.h"
int main() {
    float f[3] = {1, 2, 3};
    double d[3] = {1, 2, 3};
    scale(f, 3, 2.0f);
    scale(d, 3, 0.5);
    std::printf("f[2]=%.1f d[2]=%.1f\n", f[2], d[2]);
}
```

```bash
# Build 1: definition in scale.cpp, but nothing there USES scale<float> — so nothing is generated
g++ -std=c++17 -c main.cpp -o main.o && g++ -std=c++17 -c scale.cpp -o scale.o && g++ main.o scale.o -o app
```
```
main.cpp:(.text+0x80): undefined reference to `void scale<float>(float*, int, float)'
/usr/bin/ld: main.cpp:(.text+0x9d): undefined reference to `void scale<double>(double*, int, double)'
--- symbols in scale.o:
(none: nothing was generated)
```

`main.cpp` only saw the declaration, so it can't instantiate anything and emits a call to `scale<float>`. `scale.cpp` saw the definition but never used it with a concrete type, so it generated nothing. The linker finds no definition.

There are two fixes.

**Fix 1: put the full definition in the header.** Every translation unit that uses `scale<float>` sees the definition and instantiates its own copy. The linker merges the duplicates (they're marked "weak" `W`, a special case of the one-definition rule from Chapter 10). This is what the standard library, Thrust and CUB do, and it's why you'll see "header-only library" so often.

**Fix 2: explicit instantiation.** Tell the compiler to generate specific versions in a specific file:

```bash
g++ -std=c++17 -DEXPLICIT_INSTANTIATION -c scale.cpp -o scale.o && g++ main.o scale.o -o app && ./app
```
```
f[2]=6.0 d[2]=1.5
--- symbols in scale.o:
0000000000000000 W void scale<double>(double*, int, double)
0000000000000000 W void scale<float>(float*, int, float)
```

The two `template void scale<float>(...)` lines in `scale.cpp` are **explicit instantiation definitions**. Now the object file contains exactly those two versions. The price: **only those types work**. Asking for `scale<int>` from another file gives:

```
main2.cpp:(.text+0x94): undefined reference to `void scale<int>(int*, int, int)'
```

| | Definition in header (implicit instantiation) | Explicit instantiation in one `.cpp` |
|---|---|---|
| Works for any `T` | ✓ | ✗ only the listed types |
| Compile time | Each TU instantiates its own copy | Compiled once |
| Header exposes implementation | yes | no (good for closed-source libs, or heavy `.cu` code you want out of headers) |
| Typical use | Generic libraries | A fixed menu of types (`float`, `double`, `__half`) |

### `extern template`: instantiate once, tell everyone else not to

The best of both worlds: keep the definition in the header, but promise the compiler that specific instantiations exist elsewhere, so it needn't generate its own in every file. That's what the lab does.

---

## 16.6 What Templates Cost

**Compile-time errors are long.** Template errors are reported at the point of *use*, with the instantiation chain:

```cpp
// template_errors.cpp — what a template error looks like (compile with -DTRY_SMALL or -DTRY_SORT)
#include <algorithm>
#include <vector>

template <typename T>
T maximum(T a, T b) { return a < b ? b : a; }          // requires operator< on T

struct Particle { float mass; };                       // no operator<

int main() {
#ifdef TRY_SMALL
    Particle a{1}, b{2};
    maximum(a, b);
#endif
#ifdef TRY_SORT
    std::vector<Particle> v(10);
    std::sort(v.begin(), v.end());                     // std::sort needs operator< too
#endif
}
```

```bash
g++ -std=c++17 -DTRY_SMALL -c template_errors.cpp
```
```
template_errors.cpp: In instantiation of 'T maximum(T, T) [with T = Particle]':
template_errors.cpp:13:12:   required from here
template_errors.cpp:6:32: error: no match for 'operator<' (operand types are 'Particle' and 'Particle')
    6 |                 T maximum(T a, T b) { return a < b ? b : a; }          // requires operator< on T
      |                              ~~^~~
```

That's 5 lines, and the message is clear. With a standard-library algorithm in the middle (`-DTRY_SORT`, `std::sort` on the same struct), the **same mistake produces 78 lines**, and the useful line (`no match for 'operator<' ...`) is line 10, inside a standard-library header. How to read them:

1. Look for the first line containing `error:`.
2. Find the `required from here` line that points into **your** code. That's where the mistake is.
3. Ignore the middle of the chain. Chapter 17's concepts turn these into short messages.

**Code size and compile time grow with the number of instantiations.** `bloat_gen.py` generates a template function instantiated for N different template arguments and measures:

```python
# bloat_gen.py — how much do N template instantiations cost in compile time and code size?
import subprocess, time, tempfile, os

TEMPLATE = '''template <int K>
__attribute__((noinline)) void work(float* p, int n) {
    for (int i = 0; i < n; ++i) {
        float v = p[i];
        for (int r = 0; r < 4; ++r) v = v * (K + 0.5f) + float(r) * (K % 7);
        p[i] = v;
    }
}
float data[1024];
int main() {
'''

def generate(k):
    calls = '\n'.join(f'    work<{i}>(data, 1024);' for i in range(k))
    return TEMPLATE + calls + '\n    return int(data[0]);\n}\n'

with tempfile.TemporaryDirectory() as d:
    print(f"{'instantiations':>15} {'compile time':>13} {'.text bytes':>12}")
    for k in (1, 10, 100, 400):
        src, exe = os.path.join(d, 'b.cpp'), os.path.join(d, 'b')
        open(src, 'w').write(generate(k))
        t = time.time()
        subprocess.run(['g++', '-std=c++17', '-O2', src, '-o', exe], check=True)
        dt = time.time() - t
        text = subprocess.run(['size', exe], capture_output=True, text=True).stdout.split('\n')[1].split()[0]
        print(f"{k:>15} {dt:>11.2f} s {text:>12}")
```

```bash
python3 bloat_gen.py
```
```
 instantiations  compile time  .text bytes
              1        0.05 s         1375
             10        0.09 s         2827
            100        0.47 s        16747
            400        1.81 s        63155
```

About **155 bytes of code and 4.5 ms of compile time per instantiation** of a tiny function. Real kernels are far bigger: for CUDA, each `<T, BLOCK_SIZE>` combination is a separate kernel to compile, and nvcc is slower than g++. A template with 4 element types × 5 block sizes × 3 tile sizes is **60 kernels**. That's why large GPU libraries use explicit instantiation in separate `.cu` files, so changes to one file don't recompile everything.

---

## 16.7 Lab Centerpiece: `saxpy<T>` and `tiled_matmul<TILE, T>` ⭐

The curriculum lab: *write `template<typename T> void saxpy(...)` and `template<int TILE> void tiled_matmul(...)`, and explicitly instantiate them for `float` and `double`.*

The design: definitions in a header (templates need them there), `extern template` declarations telling every includer "don't instantiate these yourself", and one `.cpp` file containing the **explicit instantiation definitions**.

```cpp
// kernels.h — Chapter 16 lab: templated CPU "kernels" (definitions in the header, as templates require)
#pragma once
#include <cstddef>

// y[i] = a * x[i] + y[i], for any floating (or integer) type
template <typename T>
void saxpy(std::size_t n, T a, const T* x, T* y) {
    for (std::size_t i = 0; i < n; ++i) y[i] = a * x[i] + y[i];
}

// C = A * B for n x n row-major matrices, blocked in TILE x TILE tiles.
// TILE is a compile-time constant, so the tile buffers live on the stack and the inner loops
// have a known trip count (a GPU kernel would put the tiles in __shared__ memory).
template <int TILE, typename T>
void tiled_matmul(int n, const T* A, const T* B, T* C) {
    for (int i = 0; i < n * n; ++i) C[i] = T(0);
    T a_tile[TILE][TILE];
    T b_tile[TILE][TILE];
    for (int bi = 0; bi < n; bi += TILE)
        for (int bj = 0; bj < n; bj += TILE)
            for (int bk = 0; bk < n; bk += TILE) {
                for (int i = 0; i < TILE; ++i)                          // load one tile of A and of B
                    for (int j = 0; j < TILE; ++j) {
                        a_tile[i][j] = A[(bi + i) * n + (bk + j)];
                        b_tile[i][j] = B[(bk + i) * n + (bj + j)];
                    }
                for (int i = 0; i < TILE; ++i)
                    for (int k = 0; k < TILE; ++k) {
                        T a = a_tile[i][k];
                        for (int j = 0; j < TILE; ++j)
                            C[(bi + i) * n + (bj + j)] += a * b_tile[k][j];
                    }
            }
}

// Tell every includer: "these specializations are instantiated ONCE, in kernels_inst.cpp. Don't generate your own."
extern template void saxpy<float>(std::size_t, float, const float*, float*);
extern template void saxpy<double>(std::size_t, double, const double*, double*);
extern template void tiled_matmul<16, float>(int, const float*, const float*, float*);
extern template void tiled_matmul<32, float>(int, const float*, const float*, float*);
extern template void tiled_matmul<16, double>(int, const double*, const double*, double*);
```

```cpp
// kernels_inst.cpp — the ONE place the kernels are generated (explicit instantiation definitions)
#include "kernels.h"
template void saxpy<float>(std::size_t, float, const float*, float*);
template void saxpy<double>(std::size_t, double, const double*, double*);
template void tiled_matmul<16, float>(int, const float*, const float*, float*);
template void tiled_matmul<32, float>(int, const float*, const float*, float*);
template void tiled_matmul<16, double>(int, const double*, const double*, double*);
```

```cpp
// main.cpp — tests both kernels for float and double against simple reference implementations
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
#include "kernels.h"

template <typename T>
double max_abs_diff(const std::vector<T>& a, const std::vector<T>& b) {
    double m = 0;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::fmax(m, std::fabs(double(a[i]) - double(b[i])));
    return m;
}

template <typename T>
void test_saxpy(const char* name) {
    const std::size_t n = 1000;
    std::vector<T> x(n), y(n), ref(n);
    for (std::size_t i = 0; i < n; ++i) { x[i] = T(i) * T(0.5); y[i] = T(1); ref[i] = T(2.5) * x[i] + y[i]; }
    saxpy<T>(n, T(2.5), x.data(), y.data());
    std::printf("  saxpy<%s>: max |error| vs reference = %g\n", name, max_abs_diff(y, ref));
}

template <int TILE, typename T>
void test_matmul(const char* name, int n) {
    std::vector<T> A(n * n), B(n * n), C(n * n), ref(n * n, T(0));
    for (int i = 0; i < n * n; ++i) { A[i] = T((i * 7) % 13) - T(6); B[i] = T((i * 5) % 11) - T(5); }
    for (int i = 0; i < n; ++i)                                         // naive triple loop as the reference
        for (int k = 0; k < n; ++k)
            for (int j = 0; j < n; ++j) ref[i * n + j] += A[i * n + k] * B[k * n + j];
    auto t0 = std::chrono::steady_clock::now();
    tiled_matmul<TILE, T>(n, A.data(), B.data(), C.data());
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  tiled_matmul<%d, %s> n=%d: max |error| = %g  (%.1f ms)\n", TILE, name, n, max_abs_diff(C, ref), ms);
}

int main() {
    std::printf("explicitly instantiated kernels:\n");
    test_saxpy<float>("float");
    test_saxpy<double>("double");
    test_matmul<16, float>("float", 256);
    test_matmul<32, float>("float", 256);
    test_matmul<16, double>("double", 256);
}
```

```bash
cd lab
g++ -std=c++17 -Wall -Wextra -O2 -c kernels_inst.cpp -o kernels_inst.o
g++ -std=c++17 -Wall -Wextra -O2 -c main.cpp -o main.o
g++ main.o kernels_inst.o -o lab && ./lab
```
```
explicitly instantiated kernels:
  saxpy<float>: max |error| vs reference = 0
  saxpy<double>: max |error| vs reference = 0
  tiled_matmul<16, float> n=256: max |error| = 0  (3.4 ms)
  tiled_matmul<32, float> n=256: max |error| = 0  (3.8 ms)
  tiled_matmul<16, double> n=256: max |error| = 0  (7.6 ms)
```

(The test data are small integers, so every product and sum is exact in `float` and the error is exactly 0. ASan + UBSan report a clean run.)

Who generated what? `nm -C` shows it:

```
--- symbols DEFINED in kernels_inst.o (T/W):
W void tiled_matmul<16, double>(int, double const*, double const*, double*)
W void tiled_matmul<16, float>(int, float const*, float const*, float*)
W void tiled_matmul<32, float>(int, float const*, float const*, float*)
W void saxpy<double>(unsigned long, double, double const*, double*)
W void saxpy<float>(unsigned long, float, float const*, float*)
--- kernel symbols in main.o (U = undefined, resolved from kernels_inst.o):
W void test_saxpy<double>(char const*)
W void test_saxpy<float>(char const*)
U void tiled_matmul<16, double>(int, double const*, double const*, double*)
U void tiled_matmul<16, float>(int, float const*, float const*, float*)
U void tiled_matmul<32, float>(int, float const*, float const*, float*)
U void saxpy<double>(unsigned long, double, double const*, double*)
U void saxpy<float>(unsigned long, float, float const*, float*)
```

`kernels_inst.o` **defines** the five kernels (`W`). `main.o` merely **refers** to them (`U` = undefined here, defined elsewhere), thanks to `extern template`. Removing the `extern template` lines and recompiling `main.cpp` makes `main.o` contain its own copies of `tiled_matmul<16, double>`, `<16, float>` and `<32, float>` as well (`W` instead of `U`). The tiny `saxpy` calls get **inlined** and vanish as symbols, which is also fine. Without `extern template`, each of 50 test files would recompile every kernel.

Points about the code:

- **`TILE` is a compile-time constant**, so `T a_tile[TILE][TILE]` is a stack array (a GPU kernel would declare it `__shared__`), and the three inner `for (... < TILE ...)` loops have known trip counts the compiler can unroll and vectorize.
- **Two template parameters, one deduced:** callers write `tiled_matmul<16, float>(...)` or `tiled_matmul<16>(n, A, B, C)` and `T` is deduced from the pointers. Put the parameters you *must* spell out (`TILE`) **before** the ones that can be deduced (`T`).
- **Each (TILE, T) pair is a separate function.** `<16, float>` and `<32, float>` take 3.4 and 3.8 ms here on a 256×256 matrix: with only 256 rows the tiles are small enough that the tile size barely matters on a CPU. On a GPU the tile size controls shared memory use, occupancy and reuse, which is why it's a template parameter you tune.
- **Validate against a reference.** The naive triple loop is slow but obviously correct. This is the same testing pattern as Chapter 15's physics invariants.

---

## 16.8 Templates in CUDA Code

How the pieces fit together in real GPU code (untested here, since there's no `nvcc`; these are the patterns the lab prepares you for):

```cpp
// A templated kernel: T and BLOCK_SIZE are fixed at compile time
template <typename T, int BLOCK_SIZE>
__global__ void reduce(const T* in, T* block_sums, int n) {
    __shared__ T smem[BLOCK_SIZE];                       // size must be a constant → template parameter
    int tid = threadIdx.x;
    int i   = blockIdx.x * BLOCK_SIZE + tid;
    smem[tid] = i < n ? in[i] : T(0);
    __syncthreads();
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {       // trip count known → fully unrolled
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    if (tid == 0) block_sums[blockIdx.x] = smem[0];
}

// Launching: template arguments go BEFORE the <<<...>>> configuration
template <typename T>
void run_reduce(const T* d_in, T* d_out, int n) {
    constexpr int kBlock = 256;
    int blocks = (n + kBlock - 1) / kBlock;
    reduce<T, kBlock><<<blocks, kBlock>>>(d_in, d_out, n);
}

// Explicit instantiation of the kernel (in a .cu file) for the supported types
template void run_reduce<float>(const float*, float*, int);
template void run_reduce<double>(const double*, double*, int);
```

- **Kernel templates are instantiated by `nvcc`**, so the template definition must be visible in the `.cu` file that launches the kernel. For kernels in a library, expose a plain host function (`run_reduce<float>`) from an explicit instantiation in the `.cu` file, so callers compile with an ordinary C++ compiler.
- **`__shared__ T smem[...]` works with a fixed size.** A *dynamic* shared array in a template (`extern __shared__ T smem[];`) is a known trap: two instantiations with different `T` declare the same `smem` with different types, and `nvcc` reports a conflicting declaration. The usual fix is `extern __shared__ unsigned char raw[]; T* smem = reinterpret_cast<T*>(raw);`.
- **Libraries are templates all the way down.** `thrust::device_vector<T>`, `thrust::transform(first, last, out, op)`, `cub::BlockReduce<T, BLOCK_THREADS>` (note the non-type parameter, just like ours) and CUTLASS's GEMM classes are all templates. Chapter 17 and 18 give you the remaining tools to read them (traits, lambdas and functors).

---

## 16.9 CUDA Connection

| Chapter 16 concept | CUDA |
|---|---|
| Function template, deduced `T` | `template <typename T> __global__ void saxpy(int n, T a, const T* x, T* y)` |
| Instantiation per type | One compiled kernel per `T` you launch: float, double, `__half`, complex |
| Non-type parameter `template <int BLOCK_SIZE>` | Compile-time block size → sized `__shared__` arrays and unrolled reductions |
| `template <int TILE>` | Tile size of a tiled GEMM/transpose, tuned per GPU architecture |
| `static_assert` on parameters | Reject block sizes that aren't a power of two, tiles too large for shared memory |
| Templates in headers | Header-only device libraries: Thrust, CUB, CUTLASS |
| Explicit instantiation | A `.cu` file that instantiates `run_reduce<float>`, `<double>` so host code needn't use `nvcc` |
| `extern template` | Avoid recompiling the same heavy kernels in every translation unit |
| Class templates | `DeviceBuffer<T>`, `thrust::device_vector<T>`, `cub::BlockReduce<T, N>` |
| Variable / alias templates | `constexpr int warp_size`, `template <typename T> using DevicePtr = ...` |
| `typename`, `this->`, `template` | Needed to write generic device wrappers and CUB-style classes |
| Code bloat per instantiation | N types × M block sizes × K tiles = many kernels → long nvcc build times |
| Template error messages | Much longer under nvcc, because instantiation chains cross host and device code |

---

## Hands-On Labs

```bash
mkdir -p ~/cpp-for-cuda/ch16 && cd ~/cpp-for-cuda/ch16
```

Build with `g++ -std=c++17 -Wall -Wextra -O2`.

### Lab 1 — Deduction Detective

1. Run `function_templates.cpp`. Before running, predict `T` for each line of the deduction table.
2. Add `template <typename T, int N> int length(T (&)[N]) { return N; }` and call it on an `int[5]` and a `double[12]`. Why does it fail for a `std::vector`, and for an array passed *by value*?
3. Make `maximum(1, 2.5)` compile in three ways: an explicit `<double>`, a two-parameter version returning `std::common_type_t<A, B>`, and `auto maximum(A a, B b)`.
4. Add a non-template `const char* maximum(const char*, const char*)` and test with string literals. Which version is chosen, and what would the template do with two `const char*` (compare addresses)?

### Lab 2 — Class Templates

1. Type in `class_templates.cpp`. Add `StaticArray::fill(const T&)`, `operator==` and `operator<<`, all as templates, and test with `StaticArray<float, 4>` and `<int, 3>`.
2. Add a member template `template <typename U, std::size_t M> bool equal_prefix(const StaticArray<U, M>& other) const`. How do two different instantiations access each other's data?
3. Write a deduction guide so `Pair p("a", 1);` deduces `Pair<std::string, int>` instead of `Pair<const char*, int>`.
4. Write a variable template `constexpr T epsilon<T>` and use it in an `approx_equal<T>(a, b)` (Chapter 15).

### Lab 3 — Dependent Names

1. Run `dependent_names.cpp` with and without `-DTRY_NO_THIS`. Fix it three ways: `this->`, `Base<T>::value`, `using Base<T>::value;`.
2. Remove `typename` from `print_first` and read the error. Remove `template` from `truncated` and read that error.
3. Make `Derived` a non-template class deriving from `Base<int>`. Does it need `this->` now? Why not?

### Lab 4 — Instantiation and Linking ⭐

1. Reproduce the three builds in 16.5. Use `nm -C` after each and explain every `U`, `W` and `T`.
2. Move the definition of `scale` into `scale.h` and rebuild: does `scale.o` still define anything? Then compile two `.cpp` files that both use `scale<float>` and inspect the symbols. Why does the link succeed even though two object files define it?
3. Add `extern template void scale<float>(float*, int, float);` to `scale.h` while keeping the definition in the header. Which object file now contains the code?
4. Write a *function template with an explicit instantiation for `int`*, call it with `long`, and observe: is `long` converted to `int`, or does the call fail to link? Why?

### Lab 5 — Non-Type Parameters

1. Run `nontype.cpp` several times and compute the speedup. Now try `dot_fixed<64>` and `dot_fixed<1024>`. When does the compiler stop unrolling? (Look at the assembly line count.)
2. Write `template <int N> constexpr int fib() { ... }` using recursion with a specialization for 0 and 1. Compare with a `constexpr` function (Chapter 17).
3. Write `template <int Rows, int Cols> struct Matrix` with `operator*` that only compiles when the inner dimensions match. Show the error for a bad multiplication.
4. Use `template <typename T, int N> void f(T (&)[N])` to write a function `sum` that needs no length argument.

### Lab 6 — `reduce<T, BLOCK_SIZE>` ⭐

1. Type in `reduce_block.cpp`. Try block sizes 2, 32, 1024 and the failing 100.
2. Make the second pass also a templated block reduction, so `total` reduces 1M elements with two passes. Check against `std::accumulate` using `double`.
3. Add a third template parameter `typename Op` (a functor type) so the same code computes sum, max and min. (Chapter 18 expands this.)
4. Compare the number of instantiations: with 3 types × 4 block sizes, how many functions does `nm -C` show?
5. *(Real GPU)* Compile 16.8's kernel with `nvcc -std=c++17`, launch it with several block sizes, and compare the results with the CPU. Try `cuobjdump -res-usage` to see register use per instantiation.

### Lab 7 — The Template Lab ⭐

1. Type in `kernels.h`, `kernels_inst.cpp` and `main.cpp`. Build with separate compilation and run.
2. Add `saxpy<int>` to the `extern template` and instantiation lists, and `test_saxpy<int>`. What happens if you forget the instantiation (not the `extern`)?
3. Add `tiled_matmul<8, float>` and benchmark tile sizes 8, 16, 32, 64 on a 1024×1024 matrix. Which is fastest on your CPU, and why might that differ from the best GPU tile size?
4. Add `static_assert(TILE > 0 && (TILE & (TILE - 1)) == 0)` to `tiled_matmul`. Then try to also assert that `n % TILE == 0` with a `static_assert`. Why can't that one be a `static_assert`? Replace it with a runtime check that throws.
5. Run `bloat_gen.py`, then change the template body to something 10× larger and compare the per-instantiation cost.

---

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| Template definition only in a `.cpp` | `undefined reference to void f<float>(...)` at link time | Define it in the header, or explicitly instantiate the needed types in that `.cpp` |
| Mixed argument types with one `T` | `no matching function ... deduction failed` | Explicit `<double>`, two type parameters, or `common_type_t` |
| Non-deducible parameter after a deducible one | Must write all explicit arguments | Put non-deducible parameters (return type, `TILE`) first |
| Missing `typename` / `template` / `this->` | `'value' was not declared`, or `<` parsed as less-than | Add the keyword (16.2 table) |
| Non-type argument that isn't a compile-time constant | `is not a constant expression` | `constexpr` value, or make it a function parameter |
| Template requires an operation `T` lacks | Long error inside the template | Read the `required from here` line; add the operator, or use concepts (Ch 17) |
| Instantiation explosion | Slow builds, huge binaries | Explicit instantiation of a fixed menu; avoid unneeded parameter combinations |
| Forgetting a template is a recipe, not code | Mistakes found only when instantiated | Instantiate every supported type in a test |
| Putting non-template-dependent code in a template | Code duplicated per instantiation | Move type-independent code into a plain function |
| `extern __shared__ T smem[]` in a templated kernel | nvcc: conflicting declaration | Declare as `unsigned char` and `reinterpret_cast` |
| ODR violation from two different definitions of one template | Silent wrong behavior | One definition in one header; same flags everywhere |
| Function-template specialization instead of overloading | Surprising overload selection | Prefer overloads for functions; specialize classes (Ch 17) |

---

## Exercises

**Easy**
1. What is the difference between a template and an instantiation?
2. What does the compiler deduce for `T` in `template <typename T> void f(T x)` when called with `const int&`? With `T&` instead of `T`?
3. Why do template definitions usually go in headers?
4. What is the difference between `template <int N>` and a function parameter `int n`? When would you pick each?

**Medium**
5. Write `template <typename T> T clamp(T v, T lo, T hi)` and `template <typename T, int N> T dot(const T (&a)[N], const T (&b)[N])`. Test with `int`, `float`, `double`.
6. Write a `Matrix<T, Rows, Cols>` class template with `operator()(row, col)`, `transpose()` returning `Matrix<T, Cols, Rows>`, and a templated `operator*` that only compiles for matching dimensions.
7. Write `template <typename T> class RingBuffer` (fixed capacity as a template parameter `int N`) with `push`, `pop`, `full`, `empty`. Count the heap allocations (should be zero).
8. Take Chapter 12's `HostBuffer<T>` and add a `template <typename U> HostBuffer<U> convert() const` member that makes a new buffer of another element type. What `static_assert`s does it need?

**Challenging**
9. Implement `template <typename T, int BLOCK_SIZE> void exclusive_scan(const T* in, T* out, int n)` as a block-wise CPU emulation (like `reduce`), with a second pass that adds block offsets. Verify against `std::exclusive_scan`.
10. Build a tiny **kernel registry**: a function template `register_kernel<T, BLOCK>()` that stores a function pointer to `reduce<T, BLOCK>` in a `std::map<std::string, ...>` keyed by `"reduce_float_256"`. Instantiate 3 types × 3 block sizes through a loop of explicit calls, then dispatch by name at run time. Count instantiations with `nm`. (This is how runtime-selected kernel variants work.)

---

## Quiz

1. What does the compiler do when it sees `maximum(3, 7)` and `maximum(2.5, 1.0)`?
2. Why does `maximum(1, 2.5)` fail, and give three ways to fix it?
3. What are the deduced `T` and parameter types for `template <typename T> void f(T&&)` called with an lvalue `int` and with the literal `42`?
4. When do you need `typename`, `template` and `this->` inside a template?
5. What is a non-type template parameter? Give two things it enables that a runtime parameter doesn't.
6. Why did `dot_fixed<8>` run about twice as fast as `dot_runtime(n=8)`? What did the assembly show?
7. Why can a template declared in a header and defined in a `.cpp` file fail at link time?
8. Describe two ways to fix that link error and one trade-off of each.
9. What does `extern template` do, and what does it save?
10. What does `Pair p(42, 2.5f);` deduce, and what is this feature called?
11. Why is each `StaticArray<float, 4>` and `StaticArray<float, 8>` a different type, and what does that mean for static members?
12. How can a template's code size and compile time grow with the number of instantiations? Give the order of magnitude measured in this chapter.
13. Why does the `reduce` template reject `BLOCK_SIZE = 100`, and why is it good that the error appears at compile time?
14. In a CUDA kernel template, why should `TILE` or `BLOCK_SIZE` be a non-type parameter rather than a runtime argument?

<details>
<summary><b>Answers</b></summary>

1. It deduces `T = int` and `T = double` respectively, generates two separate real functions (`maximum<int>` and `maximum<double>`) and calls each. The template itself generates no code.
2. `T` would be deduced as `int` from the first argument and `double` from the second, and the two must agree. Fixes: call `maximum<double>(1, 2.5)`; use two type parameters (and a return type like `std::common_type_t<A, B>`); or convert an argument yourself (`maximum(1.0, 2.5)`).
3. A forwarding reference: with an lvalue `int`, `T = int&` and the parameter is `int&`; with `42`, `T = int` and the parameter is `int&&`.
4. `typename` before a nested type of a dependent type (`typename C::iterator`); `template` before a member template call on a dependent object (`x.template as<int>()`); `this->` (or a qualified name or `using`) to use members of a dependent base class.
5. A template parameter that is a compile-time constant value (e.g. `int N`). It lets the value size arrays (`__shared__ T smem[BLOCK_SIZE]`), unroll loops with a known trip count, be checked with `static_assert`, and become part of the type.
6. With `N = 8` known at compile time, `-O2` fully unrolls the loop: the assembly had 0 conditional jumps (versus 2 for the runtime version) and straight-line multiply-adds, which also lets the compiler schedule and vectorize them.
7. A user of the template sees only the declaration, so can't instantiate it. The `.cpp` has the definition but never instantiates it with the types the user needs, so no code for `scale<float>` exists anywhere, and the linker reports an undefined reference.
8. (a) Put the definition in the header: works for any type, but each translation unit recompiles it and the implementation is exposed. (b) Explicit instantiation in the `.cpp`: compiled once and the implementation stays hidden, but only the listed types work.
9. It declares that a specific instantiation is defined in another translation unit, so the compiler won't generate its own copy. It saves compile time and object-file size when many files use the same instantiations.
10. `Pair<int, float>`. It's class template argument deduction (CTAD, C++17).
11. Each distinct argument list produces a distinct, unrelated class, so they can't be assigned to each other. Each has its own copy of every static member (the lab showed separate `instances_created` counts).
12. Each instantiation is compiled separately, so both grow roughly linearly. In `bloat_gen.py`: about 155 bytes of code and 4.5 ms of compile time per instantiation of a tiny function; real kernels are much larger.
13. The tree reduction halves the stride each step and only covers all elements correctly for powers of two. A `static_assert` turns a wrong launch configuration (which would silently give wrong sums) into a compile-time error.
14. A compile-time constant lets the compiler size `__shared__` arrays, fully unroll loops, and check the configuration with `static_assert`. A runtime argument can't size static shared memory and leaves loops as real loops.

</details>

---

## Cheat Sheet

```cpp
// ── Function template ────────────────────────────────────────────
template <typename T>
T maximum(T a, T b) { return a < b ? b : a; }
maximum(3, 7);            // T = int (deduced)       maximum<double>(1, 2.5);   // T explicit

// Deduction:  f(T)  drops const/&, decays arrays   f(const T&) T = plain type
//             f(T&) keeps const                    f(T&&) forwarding reference
template <typename R, typename A, typename B> R add_as(A a, B b);   // R first (not deducible): add_as<double>(1, 2.5f)

// ── Class template ───────────────────────────────────────────────
template <typename T, int N>
class StaticArray { using value_type = T; static constexpr int size() { return N; } T data_[N]; };
template <int N> using FloatArray = StaticArray<float, N>;     // alias template
template <typename T> constexpr T kPi = T(3.14159265358979L);  // variable template
Pair p(42, 2.5f);                                              // CTAD → Pair<int, float>

// ── Inside templates ─────────────────────────────────────────────
typename C::value_type v;        x.template as<int>();        return this->member_of_base;

// ── Non-type parameters (compile-time constants) ─────────────────
template <typename T, int BLOCK_SIZE> void reduce(...) {
    static_assert((BLOCK_SIZE & (BLOCK_SIZE - 1)) == 0, "power of two");
    T smem[BLOCK_SIZE];                                        // __shared__ T smem[BLOCK_SIZE]; on a GPU
}

// ── Instantiation control ────────────────────────────────────────
template void saxpy<float>(std::size_t, float, const float*, float*);          // explicit instantiation DEFINITION (one .cpp)
extern template void saxpy<float>(std::size_t, float, const float*, float*);    // explicit instantiation DECLARATION (header)
// Link error "undefined reference to f<float>"  →  definition not visible, or not instantiated.
```

| Host (this chapter) | CUDA |
|---|---|
| `template <typename T>` function | `template <typename T> __global__ void saxpy(...)` |
| `template <int BLOCK_SIZE>` | `__shared__ T smem[BLOCK_SIZE];`, unrolled loops |
| `T smem[BLOCK_SIZE]` on the stack | `__shared__` array in a block |
| Explicit instantiation in `kernels_inst.cpp` | `template void run_reduce<float>(...)` in a `.cu` file |
| `extern template` | Don't recompile heavy kernels in every file |
| `nm -C` to inspect instantiations | `cuobjdump -res-usage`, `cuobjdump -sass` |
| `StaticArray<T, N>` | Per-thread register arrays, tiles |
| `HostBuffer<T>`, `DeviceBuffer<T>` | `thrust::host_vector<T>`, `thrust::device_vector<T>` |
| `static_assert` in templates | Validate block/tile sizes at compile time |

---

**Next:** Chapter 17 — Templates II: Compile-Time Programming
