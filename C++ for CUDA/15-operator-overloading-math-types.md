# Chapter 15: Operator Overloading and Small Math Types

> **Part 2 — Modern C++ for CUDA Host and Device Code** · Prerequisites: Chapters 1–14 · Estimated time: 5–7 hours

CUDA gives you `float2`, `float3` and `float4`, but nothing to *do* with them: `a + b` on two `float3`s doesn't compile. Every serious CUDA codebase therefore contains a small header of vector types and operators, so physics, graphics and linear-algebra kernels can be written the way the math is written:

```cpp
a += d * (G * m_j * inv_r * inv_r * inv_r);      // instead of nine lines of .x, .y, .z
```

This chapter teaches the C++ mechanism behind that (**operator overloading**) and, just as important, the discipline that keeps these types *fast and GPU-safe*: small, trivial, copyable with `memcpy`, and free of hidden costs. We build `Vec2`, `Vec3` and `Complex`, test them, prove the operators cost nothing, use `Vec3` in an N-body simulation, and write `helper_math.h`-style operators for CUDA's own `float3`/`float4`.

---

## Learning Objectives

By the end of this chapter you will be able to:

1. Overload arithmetic, compound-assignment, unary, indexing, comparison and stream operators
2. Choose between member and free-function operators, and explain why binary operators are usually free
3. Build binary operators from compound ones (`+` from `+=`) to avoid duplicated logic
4. Keep a type **trivial, standard-layout and trivially copyable**, and know which "innocent" additions break that
5. Write `__host__ __device__` operators so one type works in host code and kernels
6. Avoid the classic operator pitfalls: aliasing in `*=`, surprising semantics, overloaded `&&`, float `==`
7. Verify that operator-based code compiles to the same machine operations as hand-written scalar code
8. Use `Vec3` in a real numerical simulation and validate it with physical invariants
9. Add operators to CUDA's built-in vector types without causing redefinition conflicts

---

## 15.1 What Operator Overloading Is

An operator is just a function with a special name. `a + b` calls `operator+(a, b)` (or `a.operator+(b)`) when `a` or `b` has a class type. You can't invent new operators and can't change the built-in ones for `int` or `float`, but for your own types almost every operator can be redefined.

```cpp
Vec2 operator+(Vec2 a, const Vec2& b);     // free function: a + b
Vec2& Vec2::operator+=(const Vec2& o);     // member:        a += b
```

Two guiding principles from the C++ Core Guidelines:

> **Overload operators only when the meaning is obvious and conventional.** `+` on vectors adds them. `+` on a `Wallet` that adds a transaction and prints a receipt is a bug waiting to happen.
> **Make the operator behave like the same operator on `int`**: `a + b` doesn't change `a`; `a == b` is symmetric; `a += b` returns a reference to `a`.

---

## 15.2 Your First Type: `Vec2`

```cpp
// vec2_basic.cpp — the first operators: member vs free functions, compound assignment, comparison
#include <cmath>
#include <cstdio>
#include <iostream>

struct Vec2 {
    float x = 0, y = 0;

    Vec2() = default;
    Vec2(float x_, float y_) : x(x_), y(y_) {}

    // Compound assignment modifies *this → MEMBER, returns a reference to *this
    Vec2& operator+=(const Vec2& o) { x += o.x; y += o.y; return *this; }
    Vec2& operator-=(const Vec2& o) { x -= o.x; y -= o.y; return *this; }
    Vec2& operator*=(float s)       { x *= s;   y *= s;   return *this; }
    Vec2& operator/=(float s)       { x /= s;   y /= s;   return *this; }

    // Unary minus: member, const
    Vec2 operator-() const { return {-x, -y}; }

    // Indexing: two overloads (const and non-const), like Chapter 11's Matrix
    float&       operator[](int i)       { return i == 0 ? x : y; }
    const float& operator[](int i) const { return i == 0 ? x : y; }
};

// Binary operators: FREE functions, built from the compound forms
inline Vec2 operator+(Vec2 a, const Vec2& b) { return a += b; }   // a is a copy: modify and return
inline Vec2 operator-(Vec2 a, const Vec2& b) { return a -= b; }
inline Vec2 operator*(Vec2 a, float s)       { return a *= s; }
inline Vec2 operator*(float s, Vec2 a)       { return a *= s; }   // scalar on the LEFT needs its own overload
inline Vec2 operator/(Vec2 a, float s)       { return a /= s; }

// Comparison: exact float equality is rarely what you want, but the operator must still be consistent
inline bool operator==(const Vec2& a, const Vec2& b) { return a.x == b.x && a.y == b.y; }
inline bool operator!=(const Vec2& a, const Vec2& b) { return !(a == b); }

// Stream output: MUST be free (the left operand is std::ostream, not ours)
inline std::ostream& operator<<(std::ostream& os, const Vec2& v) { return os << '(' << v.x << ", " << v.y << ')'; }

inline float dot(const Vec2& a, const Vec2& b) { return a.x * b.x + a.y * b.y; }
inline float length(const Vec2& v)             { return std::sqrt(dot(v, v)); }

int main() {
    Vec2 a(3, 4), b(1, 2);
    std::cout << "a = " << a << ", b = " << b << '\n';
    std::cout << "a + b = " << a + b << '\n';
    std::cout << "a - b = " << a - b << '\n';
    std::cout << "a * 2 = " << a * 2 << ",  2 * a = " << 2 * a << '\n';
    std::cout << "a / 2 = " << a / 2 << ",  -a = " << -a << '\n';
    std::cout << "length(a) = " << length(a) << ",  dot(a, b) = " << dot(a, b) << '\n';

    Vec2 c = a;
    c += b; c *= 2;                          // compound assignments chain with the others
    std::cout << "c = (a + b) * 2 via += and *= : " << c << '\n';
    std::cout << "c == (a + b) * 2 ? " << (c == (a + b) * 2 ? "yes" : "no") << '\n';

    c[1] = 100;                              // non-const operator[]
    const Vec2 k(7, 8);
    std::cout << "c = " << c << ", k[0] = " << k[0] << " (const operator[])\n";

    // Chained expression: how many temporaries? (see 15.6)
    Vec2 r = a + b * 2 - Vec2(1, 1);
    std::cout << "a + b*2 - (1,1) = " << r << '\n';
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 vec2_basic.cpp -o vec2_basic && ./vec2_basic
```
```
a = (3, 4), b = (1, 2)
a + b = (4, 6)
a - b = (2, 2)
a * 2 = (6, 8),  2 * a = (6, 8)
a / 2 = (1.5, 2),  -a = (-3, -4)
length(a) = 5,  dot(a, b) = 11
c = (a + b) * 2 via += and *= : (8, 12)
c == (a + b) * 2 ? yes
c = (8, 100), k[0] = 7 (const operator[])
a + b*2 - (1,1) = (4, 7)
```

The patterns to learn from this file:

| Operator kind | Form | Signature pattern |
|---|---|---|
| Compound assignment `+=`, `-=`, `*=`, `/=` | **member** | `T& operator+=(const T& o)`: modifies `*this`, **returns `*this` by reference** |
| Binary `+`, `-`, `*`, `/` | **free** | `T operator+(T a, const T& b) { return a += b; }`: takes the left operand **by value** (a copy we may modify), returns by value |
| Unary `-` | member, `const` | `T operator-() const` |
| Indexing `[]` | member, two overloads | `T& operator[](int)` and `const T& operator[](int) const` (Chapter 11) |
| Comparison `==`, `!=` | free (or friend) | `bool operator==(const T&, const T&)`; define `!=` as `!(a == b)` |
| Stream output `<<` | **must be free** | `std::ostream& operator<<(std::ostream&, const T&)`: the left operand is `std::ostream`, not your type |

The "binary from compound" trick is the most useful habit here. `operator+` takes `a` **by value**, so the compiler has already copied it. We modify that private copy with `+=` and return it. The arithmetic is written once, in `+=`, and `+` can't disagree with it.

A scalar on the **left** (`2 * a`) is a different function from a scalar on the right (`a * 2`), so you need both overloads. Multiplication of vector types is commutative, but the compiler doesn't know that.

---

## 15.3 Member or Free Function?

The rule of thumb:

| Operator | Where | Why |
|---|---|---|
| `=`, `[]`, `()`, `->` | **Must** be members | The language requires it |
| `+=`, `-=`, `++`, `--`, unary `-` | Member | They change or inspect `*this` |
| `+`, `-`, `*`, `/`, `==`, `<`, … | **Free** | Symmetric: both operands are ordinary arguments |
| `<<`, `>>` for streams | **Free** | The left operand is a stream, not your type |

The deciding difference is implicit conversion. A member's left operand is always `*this`, and it never gets converted. A free function's operands both get converted:

```cpp
// member_vs_free.cpp — why binary operators are usually FREE functions
#include <cstdio>

struct Meters {
    double v;
    Meters(double d) : v(d) {}                       // implicit conversion from double (non-explicit on purpose)
    // MEMBER version: the left operand is always *this, so it never gets a conversion
    Meters operator+(const Meters& o) const { return Meters(v + o.v); }
};

struct Feet {
    double v;
    Feet(double d) : v(d) {}
};
// FREE version: BOTH operands are ordinary arguments, so both can be converted
Feet operator+(const Feet& a, const Feet& b) { return Feet(a.v + b.v); }

int main() {
    Meters m(1.0);
    Feet   f(1.0);

    std::printf("member:  m + 2.0 = %.1f\n", (m + 2.0).v);     // right operand converts: OK
    std::printf("free:    f + 2.0 = %.1f\n", (f + 2.0).v);     // OK
    std::printf("free:    2.0 + f = %.1f\n", (2.0 + f).v);     // left operand converts: OK
#ifdef TRY_MEMBER_LEFT
    std::printf("member:  2.0 + m = %.1f\n", (2.0 + m).v);     // ERROR: 2.0 can't be *this
#endif
}
```

```bash
g++ -std=c++17 -Wall -Wextra member_vs_free.cpp -o member_vs_free && ./member_vs_free
```
```
member:  m + 2.0 = 3.0
free:    f + 2.0 = 3.0
free:    2.0 + f = 3.0
```

Building with `-DTRY_MEMBER_LEFT` (`2.0 + m` with the member version):

```
member_vs_free.cpp:26:51: error: no match for 'operator+' (operand types are 'double' and 'Meters')
```

A type that converts implicitly from `double` works as the right operand of the member version, but never as the left. Free functions treat both sides alike.

> **`friend` shortcut.** If a free operator needs private members, declare it `friend` inside the class (you can even define it there). For `Vec3`, with public members, it isn't needed.

---

## 15.4 Small Math Types for the GPU: `Vec3`

Now the type you'll actually reuse. Five design rules, all visible in the code:

1. **A plain struct of floats**: no constructors, no default member initializers, no virtual functions, no non-trivial members. Brace initialization `Vec3{1, 2, 3}` still works because it's an *aggregate*.
2. **Every function is `__host__ __device__`** (and inline). The same source compiles for the CPU and, under `nvcc`, for the GPU.
3. **Binary operators by value + compound assignment**, as in 15.2.
4. **Operators and free functions only**: `dot`, `cross`, `length`, `normalize`. No heap, no exceptions, no `std::` types that aren't device-safe.
5. **`static_assert`s that lock in the layout.**

```cpp
// fake_cuda_types.h — host-only stand-ins for CUDA's vector types and function qualifiers.
// On a real GPU: delete this file and #include <cuda_runtime.h> (float2/float3/float4 come with it).
#pragma once
#ifndef __CUDACC__
#define __host__
#define __device__
#define __forceinline__ inline
struct alignas(8)  float2 { float x, y; };
struct float3 { float x, y, z; };
struct alignas(16) float4 { float x, y, z, w; };      // real CUDA: float4 is 16-byte aligned
inline float2 make_float2(float x, float y)                   { return {x, y}; }
inline float3 make_float3(float x, float y, float z)          { return {x, y, z}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
#endif
```

The qualifiers `__host__`, `__device__` and `__forceinline__`, and the types `float2/3/4`, are CUDA keywords and built-ins. This header defines harmless stand-ins so everything compiles with `g++`. Under `nvcc`, `__CUDACC__` is defined and the header does nothing.

```cpp
// vec3.h — a small, trivial, GPU-ready 3D vector.
// Every function is __host__ __device__: it compiles for the CPU and (under nvcc) for the GPU.
#pragma once
#include <cmath>
#include <type_traits>
#include "fake_cuda_types.h"      // real GPU: remove; nvcc defines __host__/__device__

#define HD __host__ __device__ __forceinline__

struct Vec3 {
    float x, y, z;                // NO constructors, NO default member initializers →
                                  // the type stays trivial and an aggregate: Vec3{1,2,3}
    HD Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    HD Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    HD Vec3& operator*=(float s)       { x *= s;   y *= s;   z *= s;   return *this; }
    HD Vec3& operator/=(float s)       { float inv = 1.0f / s; x *= inv; y *= inv; z *= inv; return *this; }
    HD Vec3  operator-() const         { return {-x, -y, -z}; }
    HD float& operator[](int i)             { return i == 0 ? x : (i == 1 ? y : z); }
    HD const float& operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};

HD Vec3 operator+(Vec3 a, const Vec3& b) { return a += b; }
HD Vec3 operator-(Vec3 a, const Vec3& b) { return a -= b; }
HD Vec3 operator*(Vec3 a, float s)       { return a *= s; }
HD Vec3 operator*(float s, Vec3 a)       { return a *= s; }
HD Vec3 operator/(Vec3 a, float s)       { return a /= s; }

HD float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
HD Vec3  cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}
HD float length_sq(const Vec3& v) { return dot(v, v); }
HD float length(const Vec3& v)    { return std::sqrt(dot(v, v)); }   // sqrtf on the device
HD Vec3  normalize(const Vec3& v) { return v * (1.0f / length(v)); }  // undefined for the zero vector!

// Conversions to/from CUDA's built-in float3 (no operators of its own, but same layout)
HD Vec3   from_float3(float3 f) { return {f.x, f.y, f.z}; }
HD float3 to_float3(const Vec3& v) { return make_float3(v.x, v.y, v.z); }

// The properties the GPU cares about, checked at compile time
static_assert(std::is_trivially_copyable_v<Vec3>,   "kernel arguments must be trivially copyable");
static_assert(std::is_standard_layout_v<Vec3>,      "layout must match what the GPU expects");
static_assert(std::is_trivially_default_constructible_v<Vec3>, "arrays of Vec3 need no construction");
static_assert(std::is_aggregate_v<Vec3>,            "brace initialization: Vec3{1, 2, 3}");
static_assert(sizeof(Vec3) == sizeof(float3),       "same size as CUDA's float3");
static_assert(sizeof(Vec3) == 12,                   "3 floats, no padding");
```

Two details worth noticing:

- **`operator/=` multiplies by the reciprocal** (`1.0f / s` once, then three multiplications). Division is much slower than multiplication on a GPU (and `normalize` does the same). This is a deliberate micro-choice, and one you can only make once the arithmetic lives in one place.
- **`normalize` of the zero vector gives NaN.** Operators and helpers like this are *unchecked* on purpose: a kernel can't throw, and a branch per call costs time. Document the precondition; check at the boundary.

### Testing it

Don't trust a math type until it passes its algebra. The test below checks identities that must hold exactly (to float rounding) and that catch real bugs: a wrong sign in `cross` fails the anti-commutativity check, and a wrong component fails the perpendicularity checks.

```cpp
// vec3_test.cpp — checks algebraic identities, layout and trivial-copyability of Vec3
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>
#include "vec3.h"

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("  FAIL: %s (line %d)\n", #cond, __LINE__); ++failures; } } while (0)
static bool near(float a, float b, float eps = 1e-5f) { return std::fabs(a - b) <= eps * (1 + std::fabs(a) + std::fabs(b)); }
static bool near(Vec3 a, Vec3 b) { return near(a.x, b.x) && near(a.y, b.y) && near(a.z, b.z); }

int main() {
    Vec3 a{1, 2, 3}, b{4, -5, 6}, c{-7, 8, 9};

    std::printf("algebra:\n");
    CHECK(near(a + b, b + a));                                  // commutative
    CHECK(near((a + b) + c, a + (b + c)));                      // associative
    CHECK(near(2.0f * (a + b), 2.0f * a + 2.0f * b));           // distributive
    CHECK(near(a - a, Vec3{0, 0, 0}));
    CHECK(near(-(-a), a));
    CHECK(near(dot(a, b), dot(b, a)));
    CHECK(near(cross(a, b), -cross(b, a)));                     // anti-commutative
    CHECK(near(dot(cross(a, b), a), 0.0f));                     // cross ⟂ both inputs
    CHECK(near(dot(cross(a, b), b), 0.0f));
    CHECK(near(length(Vec3{3, 4, 0}), 5.0f));
    CHECK(near(length(normalize(c)), 1.0f));
    CHECK(near(cross(Vec3{1, 0, 0}, Vec3{0, 1, 0}), Vec3{0, 0, 1}));   // x × y = z  (right-handed)
    CHECK(near(length_sq(cross(a, b)), length_sq(a) * length_sq(b) - dot(a, b) * dot(a, b)));  // Lagrange
    std::printf("  %s\n", failures ? "some checks failed" : "all identities hold");

    std::printf("layout and copying:\n");
    std::printf("  sizeof(Vec3) = %zu, alignof = %zu, sizeof(float3) = %zu\n",
                sizeof(Vec3), alignof(Vec3), sizeof(float3));
    std::printf("  trivially copyable: %d, standard layout: %d, trivially default constructible: %d\n",
                std::is_trivially_copyable_v<Vec3>, std::is_standard_layout_v<Vec3>,
                std::is_trivially_default_constructible_v<Vec3>);

    // The consequence: raw memcpy, the same operation cudaMemcpy performs, is legal
    std::vector<Vec3> host(1000);
    for (int i = 0; i < 1000; ++i) host[i] = {float(i), float(2 * i), float(3 * i)};
    std::vector<Vec3> device_copy(1000);                         // stands in for device memory
    std::memcpy(device_copy.data(), host.data(), host.size() * sizeof(Vec3));   // like cudaMemcpy
    CHECK(device_copy[999].z == 2997.0f);
    std::printf("  memcpy of 1000 Vec3 (%zu bytes): device_copy[999] = (%.0f, %.0f, %.0f)\n",
                host.size() * sizeof(Vec3), device_copy[999].x, device_copy[999].y, device_copy[999].z);

    // float3 interop: same bytes
    float3 f = to_float3(a);
    CHECK(near(from_float3(f), a));
    CHECK(std::memcmp(&f, &a, sizeof(Vec3)) == 0);
    std::printf("  float3 round trip and byte comparison: ok\n");
    std::printf("%s\n", failures ? "FAILED" : "ALL TESTS PASSED");
    return failures != 0;
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 vec3_test.cpp -o vec3_test && ./vec3_test
```
```
algebra:
  all identities hold
layout and copying:
  sizeof(Vec3) = 12, alignof = 4, sizeof(float3) = 12
  trivially copyable: 1, standard layout: 1, trivially default constructible: 1
  memcpy of 1000 Vec3 (12000 bytes): device_copy[999] = (999, 1998, 2997)
  float3 round trip and byte comparison: ok
ALL TESTS PASSED
```

The `memcpy` of 12,000 bytes is exactly what `cudaMemcpy` does. It's only *legal* because `Vec3` is trivially copyable, which is the subject of the next section.

---

## 15.5 Keeping Types Trivial

A kernel argument is copied **byte for byte** to the device. A `cudaMemcpy` of an array of structs is a `memcpy`. Both require that copying the bytes produces a valid object, which is the definition of **trivially copyable**. Chapter 17 covers the type traits in depth. Here is what you need now.

| Property | Means | Why the GPU cares |
|---|---|---|
| **Trivially copyable** | Copy = `memcpy`; no user-provided copy/move/destructor | Kernel arguments, `cudaMemcpy` of arrays |
| **Standard-layout** | Predictable member order, no mixed access levels, no virtual | Host and device agree on offsets |
| **Trivially default constructible** | `Vec3 v[1000];` runs no code | `cudaMalloc` memory can't run constructors |
| **Aggregate** | Brace init with no constructors | Convenient `Vec3{1, 2, 3}` |

Which "harmless" changes break them?

```cpp
// trivial_traits.cpp — which "innocent" additions break trivial copyability?
#include <cstdio>
#include <string>
#include <type_traits>

struct A_plain      { float x, y, z; };                                   // the goal
struct B_init       { float x = 0, y = 0, z = 0; };                       // default member initializers
struct C_ctor       { float x, y, z; C_ctor() : x(0), y(0), z(0) {}
                      C_ctor(float a, float b, float c) : x(a), y(b), z(c) {} };   // constructors
struct D_copyctor   { float x, y, z; D_copyctor() = default;
                      D_copyctor(const D_copyctor& o) : x(o.x), y(o.y), z(o.z) {} };  // user copy ctor
struct E_dtor       { float x, y, z; ~E_dtor() {} };                       // user destructor (even empty)
struct F_virtual    { float x, y, z; virtual float len() const { return x; } };       // virtual function
struct G_string     { float x, y, z; std::string name; };                  // non-trivial member
struct H_defaulted  { float x, y, z; H_defaulted() = default;
                      H_defaulted(const H_defaulted&) = default; ~H_defaulted() = default; };  // = default is fine
struct I_private    { float x; private: float y; public: float z; };      // mixed access: not standard-layout

template <class T>
void row(const char* name) {
    std::printf("%-12s sizeof=%-3zu trivially-copyable=%d  standard-layout=%d  trivial-default-ctor=%d  aggregate=%d\n",
                name, sizeof(T), std::is_trivially_copyable_v<T>, std::is_standard_layout_v<T>,
                std::is_trivially_default_constructible_v<T>, std::is_aggregate_v<T>);
}

int main() {
    row<A_plain>("A_plain");
    row<B_init>("B_init");
    row<C_ctor>("C_ctor");
    row<D_copyctor>("D_copyctor");
    row<E_dtor>("E_dtor");
    row<F_virtual>("F_virtual");
    row<G_string>("G_string");
    row<H_defaulted>("H_defaulted");
    row<I_private>("I_private");
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 trivial_traits.cpp -o trivial_traits && ./trivial_traits
```
```
A_plain      sizeof=12  trivially-copyable=1  standard-layout=1  trivial-default-ctor=1  aggregate=1
B_init       sizeof=12  trivially-copyable=1  standard-layout=1  trivial-default-ctor=0  aggregate=1
C_ctor       sizeof=12  trivially-copyable=1  standard-layout=1  trivial-default-ctor=0  aggregate=0
D_copyctor   sizeof=12  trivially-copyable=0  standard-layout=1  trivial-default-ctor=1  aggregate=0
E_dtor       sizeof=12  trivially-copyable=0  standard-layout=1  trivial-default-ctor=0  aggregate=1
F_virtual    sizeof=24  trivially-copyable=0  standard-layout=0  trivial-default-ctor=0  aggregate=0
G_string     sizeof=48  trivially-copyable=0  standard-layout=1  trivial-default-ctor=0  aggregate=1
H_defaulted  sizeof=12  trivially-copyable=1  standard-layout=1  trivial-default-ctor=1  aggregate=1
I_private    sizeof=12  trivially-copyable=1  standard-layout=0  trivial-default-ctor=1  aggregate=0
```

Reading the table:

- **B (`float x = 0, ...`)**: default member initializers make the default constructor non-trivial. `Vec3 v[n]` now runs a loop writing zeros, but the type is still memcpy-able. Convenient on the host, but CUDA doesn't allow dynamic initialization of `__shared__` variables, so `__shared__ Vec3 s[256];` would be rejected by `nvcc` (not testable here).
- **C (constructors)**: still trivially copyable, but no longer an aggregate and no longer trivially default constructible. This is the common compromise: `Vec3(float, float, float)` is fine, as long as a **default constructor that does nothing** is also available (`Vec3() = default;`).
- **D (user-written copy constructor)**: **not trivially copyable**, even though it copies every member. The compiler can't prove a hand-written copy equals a `memcpy`. *Delete your own copy constructor and let the compiler generate it*, or write `= default`.
- **E (empty destructor)**: the same trap as Chapter 13's `WithDtor`.
- **F (virtual)**: adds a hidden vtable pointer (24 bytes, not 12). The host's vtable pointer is meaningless on the device, so virtual types **cannot be sent to kernels**.
- **G (`std::string`)**: owns heap memory; copying bytes copies a pointer.
- **H (`= default`)**: `= default` keeps everything trivial. Use it freely.
- **I (mixed `private`/`public`)**: still trivially copyable but not standard-layout. Avoid it for types shared with the device.

The practical recipe: **start with a plain struct. Add operators and helpers as free functions. If you add a constructor, also keep `T() = default;`. Add `static_assert(std::is_trivially_copyable_v<T>)` to the header so a future change can't silently break it.**

Chapter 12's `HostBuffer<T>` already enforces this with its own `static_assert`. It accepts `Vec3` and rejects types like `Vec3Bad` (a `Vec3` with a hand-written copy constructor):

```cpp
// buffer_of_vec3.cpp — Chapter 12/13's HostBuffer accepts Vec3 only because Vec3 is trivially copyable
#include <cstdio>
#include "host_buffer.h"
#include "vec3.h"

struct Vec3Bad {                                    // looks harmless, but has a user-provided copy constructor
    float x, y, z;
    Vec3Bad(float a, float b, float c) : x(a), y(b), z(c) {}
    Vec3Bad(const Vec3Bad& o) : x(o.x), y(o.y), z(o.z) {}
};

int main() {
    HostBuffer<Vec3> pos(1000);                     // zero-initialized, 256-byte aligned
    for (std::size_t i = 0; i < pos.size(); ++i) pos[i] = Vec3{float(i), 0, 0} * 0.5f;
    Vec3 sum{0, 0, 0};
    for (const Vec3& p : pos) sum += p;             // range-for from Chapter 12's begin()/end()
    std::printf("HostBuffer<Vec3>: %zu elements, %zu bytes, sum.x = %.1f\n", pos.size(), pos.bytes(), sum.x);
    HostBuffer<Vec3> copy = pos.clone();            // explicit deep copy = memcpy
    std::printf("clone()[999].x = %.1f\n", copy[999].x);
#ifdef TRY_BAD
    HostBuffer<Vec3Bad> bad(10);
#endif
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 buffer_of_vec3.cpp -o buffer_of_vec3 && ./buffer_of_vec3
```
```
HostBuffer<Vec3>: 1000 elements, 12000 bytes, sum.x = 249750.0
clone()[999].x = 499.5
```
```
host_buffer.h:14:24: error: static assertion failed: HostBuffer holds plain data that can be memcpy'd (and later sent to a GPU)
```

(The error is from compiling with `-DTRY_BAD`.)

---

## 15.6 A Second Type: `Complex`

Complex numbers show the one operator that isn't a component-wise copy, multiplication, and its main trap.

```cpp
// complex.h — a small complex-number type, with the operators a kernel would use
#pragma once
#include <cmath>
#include <ostream>
#include <type_traits>
#include "fake_cuda_types.h"
#define HD __host__ __device__ __forceinline__

struct Complex {
    float re, im;

    HD Complex& operator+=(const Complex& o) { re += o.re; im += o.im; return *this; }
    HD Complex& operator-=(const Complex& o) { re -= o.re; im -= o.im; return *this; }
    HD Complex& operator*=(const Complex& o) {                    // (a+bi)(c+di) = (ac-bd) + (ad+bc)i
        float r = re * o.re - im * o.im;                          // compute BOTH before assigning:
        float i = re * o.im + im * o.re;                          // *this is also the left operand
        re = r; im = i; return *this;
    }
    HD Complex& operator*=(float s) { re *= s; im *= s; return *this; }
    HD Complex  operator-() const   { return {-re, -im}; }
};
HD Complex operator+(Complex a, const Complex& b) { return a += b; }
HD Complex operator-(Complex a, const Complex& b) { return a -= b; }
HD Complex operator*(Complex a, const Complex& b) { return a *= b; }
HD Complex operator*(Complex a, float s)          { return a *= s; }
HD Complex operator*(float s, Complex a)          { return a *= s; }
HD bool operator==(const Complex& a, const Complex& b) { return a.re == b.re && a.im == b.im; }
HD bool operator!=(const Complex& a, const Complex& b) { return !(a == b); }

HD Complex conj(const Complex& z)      { return {z.re, -z.im}; }
HD float   norm_sq(const Complex& z)   { return z.re * z.re + z.im * z.im; }
HD float   abs(const Complex& z)       { return std::sqrt(norm_sq(z)); }

inline std::ostream& operator<<(std::ostream& os, const Complex& z) {
    return os << z.re << (z.im < 0 ? " - " : " + ") << std::fabs(z.im) << "i";
}
static_assert(std::is_trivially_copyable_v<Complex> && sizeof(Complex) == 8, "8 bytes, memcpy-able (like float2)");
```

```cpp
// complex_demo.cpp — Complex arithmetic and a Mandelbrot row (the classic GPU example, on the CPU)
#include <cstdio>
#include <iostream>
#include "complex.h"

// Number of iterations before |z| > 2 (or max_iter): z <- z*z + c
int mandel(Complex c, int max_iter) {
    Complex z{0, 0};
    for (int i = 0; i < max_iter; ++i) {
        if (norm_sq(z) > 4.0f) return i;
        z = z * z + c;                                  // operators make the math read like the math
    }
    return max_iter;
}

int main() {
    Complex a{1, 2}, b{3, -1};
    std::cout << "a = " << a << ", b = " << b << '\n';
    std::cout << "a + b = " << a + b << '\n';
    std::cout << "a * b = " << a * b << "   (expected 5 + 5i)\n";
    std::cout << "conj(a) = " << conj(a) << ", |a|^2 = " << norm_sq(a) << ", |3+4i| = " << abs(Complex{3, 4}) << '\n';
    Complex i{0, 1};
    std::cout << "i * i = " << i * i << "   (expected -1 + 0i)\n";
    Complex w = a; w *= w;                              // aliasing: *this is also the argument
    std::cout << "a *= a gives " << w << "   (expected -3 + 4i)\n\n";

    std::printf("Mandelbrot, 60 columns x 15 rows:\n");
    const char* shades = " .:-=+*#%@";
    for (int row = 0; row < 15; ++row) {
        for (int col = 0; col < 60; ++col) {
            Complex c{-2.2f + col * (3.2f / 60), -1.2f + row * (2.4f / 15)};
            int it = mandel(c, 50);
            std::putchar(it == 50 ? '@' : shades[it * 9 / 50]);
        }
        std::putchar('\n');
    }
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 complex_demo.cpp -o complex_demo && ./complex_demo
```
```
a = 1 + 2i, b = 3 - 1i
a + b = 4 + 1i
a * b = 5 + 5i   (expected 5 + 5i)
conj(a) = 1 - 2i, |a|^2 = 5, |3+4i| = 5
i * i = -1 + 0i   (expected -1 + 0i)
a *= a gives -3 + 4i   (expected -3 + 4i)

Mandelbrot, 60 columns x 15 rows:
                                                            
                                     .:...                  
                                   ...:@-..                 
                              .......@@@@@......            
                           ....@@@@@@@@@@@@@@@@@-.          
                 ............-@@@@@@@@@@@@@@@@@@:..         
                ...=@@@@@#::@@@@@@@@@@@@@@@@@@@@@:.         
         .......-=@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@:.          
         .......-=@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@:.          
                ...=@@@@@#::@@@@@@@@@@@@@@@@@@@@@:.         
                 ............-@@@@@@@@@@@@@@@@@@:..         
                           ....@@@@@@@@@@@@@@@@@-.          
                              .......@@@@@......            
                                   ...:@-..                 
                                     .:...                  
```

The `mandel` function is the classic first GPU program, and the loop body `z = z * z + c;` reads exactly like the math. Only the outer two loops would become `blockIdx`/`threadIdx` arithmetic.

Look at `operator*=` in `complex.h`: it computes the real and imaginary parts into **two locals first**, then assigns. That's deliberate, and the next section shows what happens without it.

---

## 15.7 Pitfalls You Will Meet

```cpp
// pitfalls.cpp — four operator-overloading mistakes, each demonstrated
#include <cstdio>

struct C { float re, im; };

// 1. Compound assignment that updates members one at a time while reading the argument
//    (breaks when the argument IS *this, as in  z *= z)
C& bad_mul_assign(C& a, const C& o) {
    a.re = a.re * o.re - a.im * o.im;      // a.re changes here...
    a.im = a.re * o.im + a.im * o.re;      // ...and this line reads the NEW a.re (and o.re/o.im if o aliases a)
    return a;
}
C& good_mul_assign(C& a, const C& o) {
    float r = a.re * o.re - a.im * o.im;
    float i = a.re * o.im + a.im * o.re;
    a.re = r; a.im = i;
    return a;
}

// 2. Pre- and post-increment
struct Counter {
    int n = 0;
    Counter& operator++()    { ++n; return *this; }                  // prefix: increment, return the new value (by reference)
    Counter  operator++(int) { Counter old = *this; ++n; return old; }   // postfix: dummy int; returns a COPY of the old value
};

// 3. Overloaded && and || lose short-circuiting
struct Flag {
    bool v;
    explicit Flag(bool b) : v(b) {}
};
bool operator&&(const Flag& a, const Flag& b) { return a.v && b.v; }     // legal, but BOTH operands are evaluated first
bool noisy(const char* tag, bool r) { std::printf("    evaluated %s\n", tag); return r; }

// 4. Binary operator that mutates its left operand (surprising)
struct Money { int cents; };
Money& operator+(Money& a, const Money& b) { a.cents += b.cents; return a; }   // BAD: "a + b" changes a

int main() {
    std::printf("1. z *= z with a careless compound assignment (expected -3 + 4i):\n");
    C z1{1, 2}, z2{1, 2};
    bad_mul_assign(z1, z1);
    good_mul_assign(z2, z2);
    std::printf("    careless: %.0f + %.0fi    careful: %.0f + %.0fi\n", z1.re, z1.im, z2.re, z2.im);

    std::printf("2. prefix vs postfix:\n");
    Counter c;
    Counter before = c++;                       // postfix: old value, then increment
    Counter after  = ++c;                       // prefix: increment, then new value
    std::printf("    before.n=%d after.n=%d c.n=%d\n", before.n, after.n, c.n);

    std::printf("3. overloaded && evaluates both sides (built-in && would skip the second):\n");
    std::printf("  built-in: false && f():\n");
    bool r1 = noisy("left", false) && noisy("right", true);
    std::printf("  overloaded: Flag(false) && Flag(f()):\n");
    bool r2 = Flag(noisy("left", false)) && Flag(noisy("right", true));   // both operands are function arguments
    std::printf("    results: %d %d\n", r1, r2);

    std::printf("4. a + b that changes a:\n");
    Money wallet{100}, tip{20};
    Money& sum = wallet + tip;
    std::printf("    wallet is now %d cents (we only asked for a sum), sum is %d\n", wallet.cents, sum.cents);
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 pitfalls.cpp -o pitfalls && ./pitfalls
```
```
1. z *= z with a careless compound assignment (expected -3 + 4i):
    careless: -3 + -12i    careful: -3 + 4i
2. prefix vs postfix:
    before.n=0 after.n=2 c.n=2
3. overloaded && evaluates both sides (built-in && would skip the second):
  built-in: false && f():
    evaluated left
  overloaded: Flag(false) && Flag(f()):
    evaluated left
    evaluated right
    results: 0 0
4. a + b that changes a:
    wallet is now 120 cents (we only asked for a sum), sum is 120
```

1. **Updating members one at a time while still needing the old values.** The careless version overwrites `re` and then reads the *new* `re` to compute `im`, so it's wrong for any argument. When the argument *is* `*this` (`z *= z`), the argument's own fields change under it as well, giving `-3 + -12i` instead of `-3 + 4i`. **Compute all results into locals first, then assign.** `x *= x` and `a[i] *= a[i]` happen in real code.
2. **Prefix vs postfix `++`.** `++x` returns `*this` by reference. `x++` takes a dummy `int` parameter and returns a **copy of the old value**, so it's more expensive. In loops over iterators (Chapter 19), always write `++it`.
3. **Overloading `&&`, `||` or `,`** is legal but destroys short-circuit evaluation: both operands become function arguments and are evaluated first. Never overload them.
4. **A `+` that mutates** (`Money& operator+(Money&, ...)`) is legal and horrible. Binary arithmetic must leave its operands alone.

More rules of thumb:

- **Never return a reference to a local** from a binary operator. Return by value (`-Wreturn-local-addr` catches the obvious case, but not all).
- **Don't overload `operator&`** (address-of) or `operator*` unary to mean something unrelated. Code that takes addresses (including `cudaMemcpy` helpers) assumes `&x` is an address.
- **Don't make `operator=` do more than assign.** Copy/move assignment follows the Rule of Five (Chapter 12–13); for a trivial type, let the compiler generate it.
- **Keep implicit conversions explicit.** A one-argument constructor like `Vec3(float s)` makes `Vec3 v = 5.0f;` compile. Mark single-argument constructors `explicit` (Chapter 11) unless the conversion really is natural.

### Comparison operators

```cpp
// comparison.cpp — comparison operators: exact vs approximate, ordering for sort/map, C++20 defaults
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <vector>

struct P {
    float x, y;
#if __cplusplus >= 202002L
    friend auto operator<=>(const P&, const P&) = default;   // C++20: generates ==, !=, <, <=, >, >=
    friend bool operator==(const P&, const P&) = default;
#endif
};
#if __cplusplus < 202002L
inline bool operator==(const P& a, const P& b) { return a.x == b.x && a.y == b.y; }
inline bool operator!=(const P& a, const P& b) { return !(a == b); }
// Lexicographic ordering: a STRICT WEAK ORDER, which is what std::sort and std::map require
inline bool operator<(const P& a, const P& b)  { return a.x != b.x ? a.x < b.x : a.y < b.y; }
#endif

// Tolerance-based comparison: a NAMED function, not operator== (it isn't transitive)
inline bool approx_equal(const P& a, const P& b, float eps = 1e-5f) {
    return std::fabs(a.x - b.x) <= eps && std::fabs(a.y - b.y) <= eps;
}

int main() {
    std::printf("language standard: C++%ld\n", __cplusplus / 100 % 100);

    float sum = 0;
    for (int i = 0; i < 10; ++i) sum += 0.1f;                // ten tenths...
    P a{sum, 1}, b{1.0f, 1};
    std::printf("sum of ten 0.1f = %.9f\n", sum);
    std::printf("== 1.0f ?  operator== says %s, approx_equal says %s\n",
                a == b ? "equal" : "different", approx_equal(a, b) ? "equal" : "different");

    std::vector<P> pts = {{3, 1}, {1, 2}, {3, 0}, {1, 1}};
    std::sort(pts.begin(), pts.end());                       // uses operator<
    std::printf("sorted: ");
    for (auto& p : pts) std::printf("(%g,%g) ", p.x, p.y);
    std::printf("\n");

    std::map<P, const char*> names{{{0, 0}, "origin"}, {{1, 0}, "east"}};   // std::map needs operator<
    std::printf("map lookup (1,0): %s\n", names[P{1, 0}]);
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 comparison.cpp -o comparison && ./comparison
```
```
language standard: C++17
sum of ten 0.1f = 1.000000119
== 1.0f ?  operator== says different, approx_equal says equal
sorted: (1,1) (1,2) (3,0) (3,1) 
map lookup (1,0): east
```

Compiled with `-std=c++20`, the same program generates every comparison from `friend auto operator<=>(const P&, const P&) = default;` and prints the same results.

- **`operator==` on floating-point members is exact.** Ten additions of `0.1f` give `1.000000119`, not `1`. Keep `==` exact, because it must stay consistent with copying, and give the tolerance check a **name** (`approx_equal`). An `operator==` with a tolerance isn't transitive (`a≈b` and `b≈c` don't imply `a≈c`), which breaks containers and algorithms that rely on it.
- **`operator<` must be a strict weak ordering** (consistent, irreflexive, transitive) for `std::sort` and `std::map`. The lexicographic pattern `a.x != b.x ? a.x < b.x : a.y < b.y` is the standard way. Does a vector have a natural order? Not really, so for math types you'll often define no `<` at all, and pass a comparator lambda to the algorithm (Chapter 18).
- **C++20** lets you write `= default` for `<=>` and `==` and get all six comparisons. CUDA's host compiler flags decide whether you can use it, so check your `nvcc` version's `-std` support.

---

## 15.8 Do Operators Cost Anything?

Operators on small structs are function calls on small objects, passed by value. A reasonable worry. Let's measure the same 3D `y = a·x + y` over 4M vectors (48 MB per array) written with operators and with raw scalar code:

```cpp
// zero_cost.cpp — operators on Vec3 vs hand-written scalar code: same speed?
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#include "vec3.h"

// y[i] = a * x[i] + y[i]  (3D axpy), written two ways
[[gnu::noinline]] void axpy_ops(float a, const Vec3* x, Vec3* y, int n) {
    for (int i = 0; i < n; ++i) y[i] = a * x[i] + y[i];           // operator* then operator+
}
[[gnu::noinline]] void axpy_raw(float a, const Vec3* x, Vec3* y, int n) {
    for (int i = 0; i < n; ++i) {
        y[i].x = a * x[i].x + y[i].x;
        y[i].y = a * x[i].y + y[i].y;
        y[i].z = a * x[i].z + y[i].z;
    }
}

template <class F>
double best_ms(F f, int reps = 15) {
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        f();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (ms < best) best = ms;
    }
    return best;
}

int main() {
    const int n = 1 << 22;                                          // 4M Vec3 = 48 MB per array
    std::vector<Vec3> x(n, Vec3{1, 2, 3}), y1(n, Vec3{0, 0, 0}), y2(n, Vec3{0, 0, 0});
    // run each version twice, alternating, so neither benefits from running first
    double t_ops = 1e30, t_raw = 1e30;
    for (int round = 0; round < 2; ++round) {
        t_raw = std::min(t_raw, best_ms([&] { axpy_raw(0.5f, x.data(), y2.data(), n); }));
        t_ops = std::min(t_ops, best_ms([&] { axpy_ops(0.5f, x.data(), y1.data(), n); }));
    }
    bool same = true;
    for (int i = 0; i < n; ++i) if (y1[i].x != y2[i].x || y1[i].y != y2[i].y || y1[i].z != y2[i].z) same = false;
    std::printf("n = %d Vec3 (%zu MB per array)\n", n, n * sizeof(Vec3) >> 20);
    std::printf("  with operators : %6.2f ms\n", t_ops);
    std::printf("  hand-written   : %6.2f ms\n", t_raw);
    std::printf("  identical results: %s\n", same ? "yes" : "NO");
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 zero_cost.cpp -o zero_cost && ./zero_cost
```
```
n = 4194304 Vec3 (48 MB per array)
  with operators :  10.24 ms
  hand-written   :  10.35 ms
  identical results: yes
```

(Timings on this noisy 2-vCPU machine varied between runs, from 4.7 ms to 11 ms for *both* versions. The two always stayed within about 10% of each other, with neither consistently faster.) The assembly shows why. Both functions compile to **22 instructions** built from the same operations: one packed `mulps`/`addps` for the `x`,`y` pair and a scalar `mulss`/`addss` for `z`, differing only in instruction order and register choice. The loop is **memory-bound**, so the arithmetic isn't what limits it anyway.

Why it works: `-O2` inlines every small operator (and on the GPU, `__forceinline__` asks `nvcc` to do the same), so the temporaries of `a * x[i] + y[i]` live in registers and never touch memory.

What *can* cost something:

- **Passing big objects by value**, not an issue for 12-byte vectors. For larger types (a 4×4 matrix) pass `const T&` and return by value.
- **Long chains with big temporaries** (matrices): each `+` builds a full temporary. Libraries like Eigen avoid this with *expression templates*, a Chapter 17 topic.
- **Non-inlined calls** across translation units. Define small operators in the header, marked `inline`.
- **Debug builds** (`-O0`): operators are real calls. Numerical code in a debug build can be many times slower. That's normal and not a sign of a problem.

---

## 15.9 Lab Centerpiece: `Vec3` in an N-Body Step ⭐

The curriculum lab: *implement a `Vec3` with `+ - * /`, dot, cross and length, and use it in a small N-body step.* We use the `Vec3` from 15.4 to simulate gravitating bodies with **all-pairs forces** and a **leapfrog (velocity-Verlet) integrator**, then validate it with physics instead of eyeballing the output.

The structure is deliberately kernel-shaped: `compute_acc` takes raw pointers and a count, and its outer loop over `i` is exactly what `blockIdx.x * blockDim.x + threadIdx.x` replaces on a GPU. One thread per body, each reading all the others.

```cpp
// nbody.cpp — Chapter 15 lab: Vec3 in a small N-body simulation (all-pairs gravity, leapfrog)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "vec3.h"

struct Body { Vec3 pos, vel; float mass; };          // trivially copyable: 7 floats = 28 bytes, no padding
static_assert(std::is_trivially_copyable_v<Body>, "Body must be memcpy-able");

constexpr float G   = 1.0f;                          // units where G = 1
constexpr float EPS = 1e-3f;                         // softening: avoids 1/0 when two bodies get close

// The "kernel": one thread per body i would compute acc[i]. Raw pointers + count, no std::vector.
void compute_acc(const Body* bodies, Vec3* acc, int n) {
    for (int i = 0; i < n; ++i) {                    // ← on a GPU: int i = blockIdx.x * blockDim.x + threadIdx.x;
        Vec3 a{0, 0, 0};
        for (int j = 0; j < n; ++j) {
            Vec3  d  = bodies[j].pos - bodies[i].pos;         // operator-
            float r2 = length_sq(d) + EPS * EPS;
            float inv_r = 1.0f / std::sqrt(r2);
            a += d * (G * bodies[j].mass * inv_r * inv_r * inv_r);   // operator*, operator+=
        }
        acc[i] = a;
    }
}

// Velocity-Verlet ("kick-drift-kick" leapfrog): symplectic, so energy stays bounded
void step(Body* b, Vec3* acc, int n, float dt) {
    compute_acc(b, acc, n);
    for (int i = 0; i < n; ++i) b[i].vel += acc[i] * (0.5f * dt);     // half kick
    for (int i = 0; i < n; ++i) b[i].pos += b[i].vel * dt;            // drift
    compute_acc(b, acc, n);
    for (int i = 0; i < n; ++i) b[i].vel += acc[i] * (0.5f * dt);     // half kick
}

double total_energy(const Body* b, int n) {
    double e = 0;
    for (int i = 0; i < n; ++i) {
        e += 0.5 * b[i].mass * length_sq(b[i].vel);
        for (int j = i + 1; j < n; ++j) {
            float r = std::sqrt(length_sq(b[j].pos - b[i].pos) + EPS * EPS);
            e -= double(G) * b[i].mass * b[j].mass / r;
        }
    }
    return e;
}

Vec3 total_momentum(const Body* b, int n) {
    Vec3 p{0, 0, 0};
    for (int i = 0; i < n; ++i) p += b[i].vel * b[i].mass;
    return p;
}

int main() {
    // ── Test 1: two equal masses on a circular orbit ───────────────────
    {
        // masses 1 and 1, separation d = 1: each moves on a circle of radius r = 0.5.
        // Centripetal: v²/r = G*m/d² = 1  →  v = sqrt(0.5) ≈ 0.7071
        std::vector<Body> b = {{{-0.5f, 0, 0}, {0, -0.70710678f, 0}, 1.0f},
                               {{ 0.5f, 0, 0}, {0,  0.70710678f, 0}, 1.0f}};
        std::vector<Vec3> acc(2);
        const float period = 2.0f * 3.14159265f * 0.5f / 0.70710678f;   // 2*pi*r/v ≈ 4.443
        const int steps = 2000;
        const float dt = period / steps;
        double e0 = total_energy(b.data(), 2);
        for (int s = 0; s < steps; ++s) step(b.data(), acc.data(), 2, dt);
        float sep = length(b[1].pos - b[0].pos);
        std::printf("two-body circular orbit, one period (%d steps of dt=%.4f):\n", steps, dt);
        std::printf("  body 0 after one period: (%.4f, %.4f, %.4f)   started at (-0.5, 0, 0)\n",
                    b[0].pos.x, b[0].pos.y, b[0].pos.z);
        std::printf("  separation: %.5f (started at 1)   relative energy drift: %.2e\n",
                    sep, std::fabs((total_energy(b.data(), 2) - e0) / e0));
    }

    // ── Test 2: 1000 random bodies: conserved quantities and timing ────
    {
        const int n = 1000, steps = 20;
        const float dt = 1e-3f;
        std::srand(42);
        auto rnd = [] { return float(std::rand()) / RAND_MAX * 2.0f - 1.0f; };   // [-1, 1]
        std::vector<Body> b(n);
        for (auto& x : b) x = {{rnd(), rnd(), rnd()}, {0.1f * rnd(), 0.1f * rnd(), 0.1f * rnd()}, 1.0f / n};
        // remove net momentum so the cluster doesn't drift
        Vec3 p = total_momentum(b.data(), n);
        for (auto& x : b) x.vel -= p / (n * (1.0f / n));
        std::vector<Vec3> acc(n);

        double e0 = total_energy(b.data(), n);
        Vec3 p0 = total_momentum(b.data(), n);
        auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < steps; ++s) step(b.data(), acc.data(), n, dt);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double e1 = total_energy(b.data(), n);
        Vec3 p1 = total_momentum(b.data(), n);
        double interactions = double(n) * n * 2 * steps;               // 2 force evaluations per step
        std::printf("\n%d bodies, %d steps (dt=%g):\n", n, steps, dt);
        std::printf("  energy: %.6f -> %.6f   relative drift %.2e\n", e0, e1, std::fabs((e1 - e0) / e0));
        std::printf("  |momentum| before %.2e, after %.2e\n", length(p0), length(p1));
        std::printf("  %.1f ms total, %.2f ms/step, %.2f G interactions/s (one CPU core)\n",
                    ms, ms / steps, interactions / (ms * 1e6));
    }
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 nbody.cpp -o nbody && ./nbody
```
```
two-body circular orbit, one period (2000 steps of dt=0.0022):
  body 0 after one period: (-0.5000, 0.0000, 0.0000)   started at (-0.5, 0, 0)
  separation: 0.99999 (started at 1)   relative energy drift: 3.99e-06

1000 bodies, 20 steps (dt=0.001):
  energy: -0.460207 -> -0.460207   relative drift 1.54e-08
  |momentum| before 1.51e-09, after 1.69e-09
  114.9 ms total, 5.74 ms/step, 0.35 G interactions/s (one CPU core)
```

(The last line's timings vary by machine and run: 115–116 ms in our runs.) ASan + UBSan report a clean run.

### Validation by physics

| Check | Why it's a strong test |
|---|---|
| **One period of a circular orbit returns to the start** | Two equal masses at separation 1 each move at `v = √0.5` on a circle of radius 0.5, so the period is `2πr/v ≈ 4.443`. Body 0 ends at `(-0.5000, 0.0000, 0)` and the separation is `0.99999`. A wrong sign in `cross`/`dot`/`length` would break this immediately |
| **Energy is conserved** (4e-6 and 1.5e-8 relative drift) | The leapfrog integrator is *symplectic*: energy error stays bounded instead of growing. A bug in the force computation shows up as energy drift |
| **Momentum is conserved** (1.5e-9 → 1.7e-9) | Newton's third law holds in the all-pairs sum. An asymmetric force would make the cluster drift |

These are the tests to carry into your GPU version: run the same checks on the device results, and any divergence means the port (not the physics) is wrong.

### Reading the code

- **`Body` is trivially copyable** (7 floats, 28 bytes): a vector of them can be sent to the GPU with one `cudaMemcpy`, and a `static_assert` guards it.
- **Softening `EPS`** keeps the force finite when two bodies nearly touch (`1/r³` explodes as `r → 0`).
- **The inner loop** `a += d * (G * m * inv_r³)` is five operator calls that all vanish into a handful of multiplies and adds (15.8).
- **All-pairs is O(n²)**: 1000 bodies × 1000 × 2 force evaluations per step × 20 steps = 40 million interactions in 115 ms on one CPU core (0.35 G interactions/s). Every one of those 1000 outer iterations is independent: perfect for 1000 GPU threads, and the next place to look when you learn shared-memory tiling.
- **Array of structs.** `Body` stores position, velocity and mass together. For this kernel (reads `pos` and `mass` of every body) Chapter 8's SoA analysis applies: a GPU version would likely keep positions-plus-mass in one `float4` per body (`x, y, z, mass`) so each thread's load of body `j` is a single aligned 128-bit transaction.

---

## 15.10 CUDA's Built-In Vector Types

CUDA's `float2`, `float3` and `float4` are plain structs with members `x, y, z, w` and **no operators**: `a + b` on two `float3`s won't compile. The CUDA samples ship `helper_math.h`, which defines them, and most projects write their own small version. Here's the same idea on the (stand-in) built-in types:

```cpp
// helper_math_mini.h — operators for CUDA's built-in vector types, in the style of the
// CUDA samples' helper_math.h. float3/float4 have constructors-by-function (make_float3) but NO operators.
#pragma once
#include <cmath>
#include "fake_cuda_types.h"      // real GPU: #include <cuda_runtime.h> instead

#define HD __host__ __device__ __forceinline__

// ── float3 ───────────────────────────────────────────────────────────
HD float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
HD float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
HD float3 operator*(float3 a, float s)  { return make_float3(a.x * s, a.y * s, a.z * s); }
HD float3 operator*(float s, float3 a)  { return a * s; }
HD float3 operator-(float3 a)           { return make_float3(-a.x, -a.y, -a.z); }
HD void   operator+=(float3& a, float3 b) { a.x += b.x; a.y += b.y; a.z += b.z; }
HD void   operator*=(float3& a, float s)  { a.x *= s; a.y *= s; a.z *= s; }
HD float  dot(float3 a, float3 b)       { return a.x * b.x + a.y * b.y + a.z * b.z; }
HD float3 cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
HD float  length(float3 v)              { return std::sqrt(dot(v, v)); }

// ── float4 (note: 16-byte aligned → one 128-bit load/store) ──────────
HD float4 operator+(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
HD float4 operator*(float4 a, float s)  { return make_float4(a.x * s, a.y * s, a.z * s, a.w * s); }
HD float4 operator*(float s, float4 a)  { return a * s; }
HD float  dot(float4 a, float4 b)       { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
```

```cpp
// cuda_types_demo.cpp — using CUDA's own float3/float4 with hand-written operators
#include <cstdio>
#include <vector>
#include "helper_math_mini.h"

// A "kernel": one thread per element, float4 loads (a single 128-bit transaction each)
void saxpy4_kernel(int n4, float a, const float4* x, float4* y) {
    for (int i = 0; i < n4; ++i)                       // ← i = blockIdx.x * blockDim.x + threadIdx.x on a GPU
        y[i] = a * x[i] + y[i];
}

int main() {
    std::printf("sizeof/alignof: float2 %zu/%zu, float3 %zu/%zu, float4 %zu/%zu\n",
                sizeof(float2), alignof(float2), sizeof(float3), alignof(float3), sizeof(float4), alignof(float4));

    float3 a = make_float3(1, 2, 3), b = {4, -5, 6};   // aggregates: brace-init works too
    float3 c = a + b * 2.0f - a;
    std::printf("a + b*2 - a = (%g, %g, %g)\n", c.x, c.y, c.z);
    std::printf("dot(a,b) = %g, |cross(a,b)| = %.4f, cross(x,y) = (%g, %g, %g)\n", dot(a, b), length(cross(a, b)),
                cross(make_float3(1, 0, 0), make_float3(0, 1, 0)).x,
                cross(make_float3(1, 0, 0), make_float3(0, 1, 0)).y,
                cross(make_float3(1, 0, 0), make_float3(0, 1, 0)).z);
    a += b;  a *= 0.5f;
    std::printf("after a += b; a *= 0.5: (%g, %g, %g)\n", a.x, a.y, a.z);

    const int n4 = 1000;
    std::vector<float4> x(n4, make_float4(1, 2, 3, 4)), y(n4, make_float4(10, 10, 10, 10));
    saxpy4_kernel(n4, 2.0f, x.data(), y.data());
    std::printf("float4 saxpy: y[999] = (%g, %g, %g, %g), address %% 16 = %zu\n",
                y[999].x, y[999].y, y[999].z, y[999].w, reinterpret_cast<size_t>(&y[999]) % 16);
    std::printf("array stride: float3 = %zu bytes, float4 = %zu bytes\n", sizeof(float3), sizeof(float4));
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 cuda_types_demo.cpp -o cuda_types_demo && ./cuda_types_demo
```
```
sizeof/alignof: float2 8/8, float3 12/4, float4 16/16
a + b*2 - a = (8, -10, 12)
dot(a,b) = 12, |cross(a,b)| = 30.5614, cross(x,y) = (0, 0, 1)
after a += b; a *= 0.5: (2.5, -1.5, 4.5)
float4 saxpy: y[999] = (12, 14, 16, 18), address % 16 = 0
array stride: float3 = 12 bytes, float4 = 16 bytes
```

### `float3` vs `float4`

| | `float3` | `float4` |
|---|---|---|
| Size / alignment | 12 / 4 | 16 / **16** |
| Load from global memory | Several smaller loads (e.g. 64-bit + 32-bit), never one instruction | **One 128-bit load/store**: the widest, most efficient |
| Array stride | 12 B: elements straddle 128-byte cache-line boundaries | 16 B: never straddle |
| When to use | Compact storage, when memory capacity matters | Hot, bandwidth-bound arrays (**pad with a useful 4th value**: mass, radius, a flag) |

This is Chapter 8's alignment story again: `float4` is *over-aligned* on purpose so the hardware can use its widest memory instruction. (The `alignas(16)` in `fake_cuda_types.h` imitates that. Real CUDA headers use `__align__(16)`.)

### Free functions vs member operators for types you don't own

You can't add members to `float3`, so the operators are **free functions in the global namespace**. That works but has a catch:

```cpp
// conflict.cpp — two headers that both define operator+ for the SAME CUDA type
#include "helper_math_mini.h"                       // defines operator+(float3, float3)

// ...a second library/your own header does the same thing:
inline float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }

int main() { float3 a = make_float3(1, 2, 3); float3 c = a + a; return int(c.x); }
```

```bash
g++ -std=c++17 -c conflict.cpp -o /dev/null
```
```
conflict.cpp:5:15: error: redefinition of 'float3 operator+(float3, float3)'
helper_math_mini.h:10:11: note: 'float3 operator+(float3, float3)' previously defined here
```

If your code, your library and `helper_math.h` all define `operator+(float3, float3)`, you get redefinition errors (inside a single translation unit) or silent ODR violations (Chapter 10) when definitions differ across files. Choices:

1. **Use one shared header** for the whole project and forbid others.
2. **Wrap your own type** instead of extending CUDA's: your `Vec3` in your namespace, with explicit `from_float3`/`to_float3` (as in 15.4). Operators for a type in namespace `ns` live in `ns` and are found automatically by **argument-dependent lookup (ADL)**:

```cpp
// operator_scope.cpp — the safe pattern: your own type in your own namespace (ADL finds the operators)
#include <cstdio>
namespace gpumath {
struct Vec2 { float x, y; };
inline Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
inline Vec2 operator*(Vec2 a, float s) { return {a.x * s, a.y * s}; }
}
namespace otherlib {
struct Vec2 { float x, y; };                         // a DIFFERENT type with the same name
inline Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }   // no clash: different type & namespace
}
int main() {
    gpumath::Vec2 a{1, 2}, b{3, 4};
    otherlib::Vec2 c{5, 6};
    auto s = a + b * 2.0f;                           // found by argument-dependent lookup: no `using` needed
    auto t = c + c;
    std::printf("gpumath: (%g, %g)   otherlib: (%g, %g)\n", s.x, s.y, t.x, t.y);
}
```

```bash
g++ -std=c++17 -Wall -Wextra operator_scope.cpp -o operator_scope && ./operator_scope
```
```
gpumath: (7, 10)   otherlib: (10, 12)
```

Two different `Vec2` types with the same name and the same `operator+` coexist because each lives in its own namespace and the compiler finds the right one from the argument types. No `using` declaration is needed. That's why **operators for your own types belong in the same namespace as the type**.

> 🎯 **CUDA alert:** Real-world details when this moves to `nvcc`:
> - **`__host__ __device__` on every operator.** Without it the operator is host-only, and a kernel using it fails to compile: *"calling a `__host__` function from a `__global__` function is not allowed"*. A macro like our `HD` keeps it short.
> - **`std::sqrt` becomes `sqrtf` on the device.** Standard math functions are available in device code through CUDA's math library. Use `sqrtf`/`rsqrtf` explicitly for floats if you want the fast single-precision versions (`rsqrtf` is the usual choice for `1/sqrt(x)` in N-body kernels).
> - **No exceptions, no `<iostream>` on the device.** Keep `operator<<` host-only (`inline std::ostream& operator<<` without `__device__`, as in `complex.h`).
> - **`constexpr` operators** can be called from device code when you compile with `--expt-relaxed-constexpr`. Chapter 17 covers `constexpr`.
> - **Check register use.** A `Vec3` holds 3 registers, and a chain of temporaries can raise register pressure. `nvcc -Xptxas -v` reports it.
> - **Fused multiply-add:** `nvcc` fuses `a * b + c` into one `fma` instruction by default (`-fmad=true`), which can differ in the last bit from the CPU's separate multiply and add. Compare CPU and GPU results with a tolerance (15.7), never `==`.
> - **Don't pass a `std::vector<Vec3>` to a kernel.** Pass `v.data()` copied to device memory (or the `HostBuffer`/`DeviceBuffer` pointers from Chapters 12–13).

---

## 15.11 CUDA Connection

| Chapter 15 concept | CUDA |
|---|---|
| Operator overloading on small structs | `helper_math.h`: operators for `float2/3/4`, `int2/3/4` |
| Binary from compound (`+` via `+=`) | One body of arithmetic per operation, no inconsistencies between host and device |
| `__host__ __device__` operators | Same math header compiled for the CPU reference and the kernel |
| Trivially copyable | **Required** for kernel arguments and `cudaMemcpy` of struct arrays |
| No virtual / no `std::string` / no user copy constructor | Types sent to the device can't carry host-only machinery |
| `static_assert(is_trivially_copyable_v<T>)` | Compile-time guard in the shared header, same as `HostBuffer<T>`/`DeviceBuffer<T>` |
| Standard layout / `sizeof` equal to `float3` | `Vec3` and `float3` can be exchanged byte-for-byte |
| Free operators + ADL | Own-namespace math types avoid clashes with other libraries' `float3` operators |
| `float4` over-alignment | One 128-bit load per element in bandwidth-bound kernels |
| Operators vs hand-written scalar code | Same machine operations. The math is readable, and the performance is not lost |
| Physics invariants as tests | Validate GPU output against the CPU `nbody` (energy, momentum, orbits) |
| Float `==` is exact | Compare GPU and CPU results with `approx_equal` (FMA changes the last bit) |

---

## Hands-On Labs

```bash
mkdir -p ~/cpp-for-cuda/ch15 && cd ~/cpp-for-cuda/ch15
```

Build with `g++ -std=c++17 -Wall -Wextra -O2`. Use `-fsanitize=address,undefined` to check for memory and arithmetic errors.

### Lab 1 — `Vec2` Warm-Up

1. Type in `vec2_basic.cpp`. Add `operator==` tests and a `normalize()` that returns the zero vector for zero input rather than NaN.
2. Add `Vec2 perp() const` (rotate 90°) and `float cross(Vec2, Vec2)` (the 2D scalar cross product). Verify `cross(a, perp(a)) == length_sq(a)`.
3. Remove the `operator*(float, Vec2)` overload and read the compile error for `2 * a`.
4. Write `operator<<` and print a `std::vector<Vec2>` with a loop.

### Lab 2 — Member vs Free

1. Run `member_vs_free.cpp` with and without `-DTRY_MEMBER_LEFT`, and read both error messages.
2. Move `Vec2`'s `operator+` into the class as a member. Which of `a + b`, `a + {1, 2}`, `{1, 2} + a` still compile? Try each.
3. Make the single-argument constructor `explicit` in `Meters` and see which expressions stop compiling.

### Lab 3 — `Vec3` and Its Tests ⭐

1. Type in `fake_cuda_types.h`, `vec3.h` and `vec3_test.cpp`. All checks should pass.
2. **Break it on purpose:** flip one sign inside `cross`, rebuild, and see exactly which `CHECK` lines fail. Do the same for `operator-=` and for `length`.
3. Add `reflect(v, n)`, `lerp(a, b, t)`, `min`/`max`/`clamp` per component and `Vec3 abs(Vec3)`, each with at least two tests.
4. Add `static_assert(std::is_trivially_copyable_v<Vec3>)` to a kernel-style function that takes `Vec3` by value. Then add a user-written copy constructor and watch the assertion fail.

### Lab 4 — Triviality Detective

1. Run `trivial_traits.cpp`. Predict each row before looking at the output.
2. Add a `J_constexpr` type with a `constexpr` constructor. Which columns change?
3. Add `K_base : A_plain {...}` and `L_two_bases`. Which are standard-layout? (Rule: only one class in the hierarchy may have non-static data members.)
4. Make `HostBuffer<T>` print a clear message *which property* failed by replacing its single `static_assert` with one per property.

### Lab 5 — `Complex` and Mandelbrot

1. Run `complex_demo.cpp`. Change the viewport to zoom into the "seahorse valley" near `-0.75 + 0.1i`.
2. Add `Complex operator/(Complex, Complex)` and `Complex exp(Complex)` (Euler: `e^(a+bi) = e^a (cos b + i sin b)`). Verify `exp(iπ) ≈ -1`.
3. In `pitfalls.cpp`, test the careless `operator*=` with `z *= w` (where `w` is a different variable) as well as `z *= z`. Is it right in either case? Which part of the bug depends on aliasing and which doesn't?
4. Write a Julia-set renderer for `c = -0.8 + 0.156i`. How many lines changed from the Mandelbrot version?

### Lab 6 — The N-Body Lab ⭐

1. Type in `nbody.cpp` and run it under ASan + UBSan. Reproduce the three physics checks.
2. Change `dt` to 10× larger and watch the two-body energy drift. Then replace the leapfrog with **explicit Euler** (`vel += acc*dt; pos += vel*dt`). What happens to the energy over one period, and why does the symplectic integrator win?
3. Remove the softening term `EPS` and place two bodies 1e-4 apart. What breaks?
4. **Optimize the CPU version:** use Newton's third law to compute each pair once (`acc[j] -= ...`). How much faster? What does that do to the "one thread per body" mapping on a GPU? (Hint: write conflicts.)
5. Switch `Body` to SoA (`std::vector<float> px, py, pz, ...`) and benchmark against the AoS version at 1000, 5000 and 20000 bodies. Relate the result to Chapter 8.
6. Change the layout to `std::vector<float4>` for position+mass and keep `std::vector<Vec3>` for velocities. Write the force loop with the helper operators from 15.10.
7. *(Real GPU)* Turn `compute_acc` into a `__global__` kernel with one thread per body, launched with 256 threads per block. Compare the energy and momentum with the CPU version using `approx_equal`.

### Lab 7 — CUDA Vector Types

1. Type in `helper_math_mini.h` and `cuda_types_demo.cpp`.
2. Add `normalize`, `length_sq`, `operator-=`, `operator/` (scalar) and `make_float3(float s)` (broadcast) to the header.
3. Add `int2`/`int3` stand-ins and operators for index arithmetic (`int3 idx = block * dim + thread;`).
4. Reproduce the redefinition error with `conflict.cpp`. Fix it two ways: with an `#ifndef` include guard shared by both definitions, and by moving the second into its own namespace.
5. *(Real GPU)* Replace the stand-in header with `<cuda_runtime.h>`. Compile with `nvcc -std=c++17` and run a `float4` saxpy kernel. Confirm in the PTX/SASS (`cuobjdump -sass`) that loads of `float4` compile to `LDG.E.128`.

---

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| Compound assignment reads the argument after modifying `*this` | `x *= x` gives wrong results | Compute into locals, then assign |
| Binary operator as a member | `2.0 * v` or `1.5 + c` doesn't compile | Make it a free function (or friend) |
| Missing `operator*(float, T)` | `2 * v` fails while `v * 2` works | Add both orders |
| Operator not marked `__host__ __device__` | Kernel compile error "calling a `__host__` function" | `HD` macro on every operator |
| Hand-written copy constructor or destructor | Type no longer trivially copyable; `cudaMemcpy`/kernel-arg misuse | `= default`, or none at all, plus `static_assert` |
| Virtual function in a math type | 8 extra bytes; host vtable pointer meaningless on the device | No virtuals in types sent to the GPU |
| Default member initializers on a type used in `__shared__` | "dynamic initialization is not supported" | Plain members; initialize explicitly |
| Overloading `&&`, `||` or `,` | Lost short-circuiting, surprising evaluation order | Don't |
| `operator+` that modifies its operand | Callers' data changes silently | Take the left operand by value |
| Returning a reference to a local | Dangling reference | Return by value |
| Float `operator==` used with a tolerance | Non-transitive equality, broken containers | Keep `==` exact; name the tolerant one `approx_equal` |
| `operator<` that isn't a strict weak ordering | `std::sort` crashes or loops | Lexicographic comparison |
| Postfix `x++` in hot loops | Needless copies | `++x` |
| Two headers defining `operator+(float3, float3)` | Redefinition errors, or silent ODR violations | One shared header, or wrap in your own namespace type |
| Comparing CPU and GPU floats with `==` | Spurious mismatches (FMA, reordering) | Tolerance-based comparison |
| `normalize` of the zero vector | NaN spreads through the simulation | Document the precondition, or return zero |
| Using `float3` arrays for bandwidth-critical data | Un-coalesced 12-byte-stride loads | Pad to `float4` |

---

## Exercises

**Easy**
1. Which operators *must* be members? Which should usually be free? Why?
2. Why does `operator+(Vec2 a, const Vec2& b)` take `a` by value?
3. What does `operator+=` return, and why by reference?
4. Which of these breaks "trivially copyable": a user-written destructor, a user-written copy constructor, a default member initializer, a `virtual` function, a `= default` copy constructor?

**Medium**
5. Write `Vec3 operator*(const Vec3&, const Vec3&)` for component-wise (Hadamard) multiplication. Is overloading `*` this way a good idea when `*` with a scalar already exists? What name would you give it instead, and why?
6. Write a `Mat3` (three `Vec3` rows) with `Mat3 * Vec3`, `Mat3 * Mat3`, `transpose` and `determinant`. Keep it trivially copyable. Test with `R * transpose(R) == I` for a rotation matrix.
7. Write `Quaternion` with `operator*` (Hamilton product), `conj`, `normalize` and `rotate(Vec3)`. Verify that rotating `(1,0,0)` by 90° about z gives `(0,1,0)`. Is multiplication commutative? Show a counter-example with a test.
8. Implement `operator<<` for `Vec3` that prints with a configurable precision using a stream manipulator or a helper `fmt(v, digits)`.

**Challenging**
9. Port `nbody.cpp` to use `HostBuffer<Body>` and `HostBuffer<Vec3>` (Chapters 12–13). Then make `compute_acc` take `DeviceSpan<const Body>`/`DeviceSpan<Vec3>` from the fake GPU runtime (Chapter 12) and run the whole step through `DeviceBuffer`s and fake `cudaMemcpy`, verifying results against the CPU version.
10. Implement a tiny **expression-template** `Vec3` addition: `a + b + c` returns a lightweight `AddExpr` object that evaluates only when assigned to a `Vec3`, so the three-term sum is one loop with no temporaries. Show with a counter on copy constructions that the naive version makes more temporaries. (This previews Chapter 17.)

---

## Quiz

1. What does `a + b` call when `a` and `b` are class types?
2. Why are compound-assignment operators usually members and binary operators usually free functions?
3. Show how `operator+` is built from `operator+=`. What's the benefit?
4. Why must `operator<<` for streams be a free function?
5. Why does a hand-written copy constructor stop a type from being trivially copyable even if it copies every member?
6. Why can't a type with a virtual function be a kernel argument?
7. What goes wrong in `Complex::operator*=` if you assign `re` before computing `im`?
8. Why must a binary `operator-` take its left operand by value (or copy it) and not modify it?
9. Why shouldn't you overload `&&` or `||`?
10. Why is a tolerance-based `operator==` a bad idea? What should you write instead?
11. What is argument-dependent lookup, and why does it let two libraries define `operator+` for different `Vec2` types without conflict?
12. Why might `float4` be faster to load than `float3` for large arrays?
13. What does `__host__ __device__` on an operator do, and what error do you get without it?
14. In the N-body lab, name three physical checks that would catch a wrong sign in `cross`/`dot`/`length`.

<details>
<summary><b>Answers</b></summary>

1. `operator+(a, b)` (a free function), or `a.operator+(b)` (a member of `a`'s class). Overload resolution picks whichever matches.
2. Compound assignment modifies its left operand, so it belongs to the object (`*this`). A binary operator is symmetric: both operands should be ordinary arguments so both can undergo implicit conversions (`2.0 + v`), and a member's left operand never converts.
3. `T operator+(T a, const T& b) { return a += b; }`. The arithmetic is written once (in `+=`), so `+` and `+=` can't disagree. `a` is a by-value copy, which is modified and returned.
4. Its left operand is a `std::ostream`, so the function can't be a member of your class, and you can't add members to `std::ostream`.
5. The compiler can't prove that a user-written copy equals a plain `memcpy`, so the type isn't "trivial". The fix is to remove it or write `= default`.
6. Virtual functions add a hidden vtable pointer to the object. Copying the bytes to the device copies a host pointer that's meaningless there, so virtual calls on the device would crash.
7. `im` would be computed from the already-modified `re`, giving wrong results. It shows up especially when `*this` is also the argument (`z *= z`). Compute both into locals first, then assign.
8. Binary arithmetic must not change its operands (`a + b` leaves `a` alone, as for `int`). Taking `a` by value gives the operator a private copy to modify.
9. The overloaded versions are ordinary functions, so both operands are evaluated before the call. The built-in short-circuit behavior (don't evaluate the right side if the left decides the result) is lost.
10. A tolerance makes `==` non-transitive (`a≈b`, `b≈c`, but `a≉c`), which breaks containers, `std::find` and algorithms that assume an equivalence relation. Keep `==` exact and write a named function such as `approx_equal(a, b, eps)`.
11. ADL looks for an operator not just in the current scope but in the namespaces of the argument types. Each `Vec2`'s operators live in its own namespace and are found from the arguments, so same-named functions for different types never collide, and no `using` is needed.
12. `float4` is 16-byte aligned, so one thread's load is a single 128-bit memory instruction and never straddles a cache line. `float3` takes three 32-bit loads at a 12-byte stride.
13. It compiles the function for both the CPU and the GPU. Without it, the operator is host-only, and calling it from a kernel gives a compile error that a `__host__` function can't be called from a `__global__` function.
14. Any three of: a circular orbit doesn't return to its starting point; the separation changes; energy isn't conserved; momentum isn't conserved; the `cross(x, y) = z` and perpendicularity identities in `vec3_test` fail.

</details>

---

## Cheat Sheet

```cpp
// ── A GPU-ready math type ─────────────────────────────────────────
#define HD __host__ __device__ __forceinline__
struct Vec3 {
    float x, y, z;                                       // plain members: trivial + aggregate
    HD Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    HD Vec3  operator-() const         { return {-x, -y, -z}; }
    HD float& operator[](int i)             { return i == 0 ? x : (i == 1 ? y : z); }
    HD const float& operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};
HD Vec3 operator+(Vec3 a, const Vec3& b) { return a += b; }    // free, left operand by value
HD Vec3 operator*(Vec3 a, float s)       { return a *= s; }
HD Vec3 operator*(float s, Vec3 a)       { return a *= s; }    // scalar on the left needs its own overload
HD float dot(const Vec3& a, const Vec3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline std::ostream& operator<<(std::ostream& os, const Vec3& v);   // host only, free
static_assert(std::is_trivially_copyable_v<Vec3> && sizeof(Vec3) == 12);

// ── Rules ─────────────────────────────────────────────────────────
// members: = [] () ->  +=  -=  ++  --  unary -        free: + - * /  == !=  <  <<  >>
// compound ops: compute into locals, THEN assign (aliasing: z *= z)
// == exact; tolerance goes in a named function approx_equal(a, b, eps)
// never overload  &&  ||  ,  &(unary)
// postfix ++ takes a dummy int and returns a copy: prefer ++x

// ── Keep it trivially copyable ───────────────────────────────────
// OK:   = default members, free functions, plain float/int members, constructors (+ T() = default)
// NOT:  user copy ctor/assign/dtor, virtual, std::string/vector members
```

| Host (this chapter) | CUDA |
|---|---|
| `Vec3` operators | `helper_math.h` operators on `float3`/`float4` |
| `HD` macro | `__host__ __device__ __forceinline__` |
| `static_assert(is_trivially_copyable)` | Required for kernel arguments and `cudaMemcpy` |
| `Body` array in `std::vector` | `cudaMemcpy` of `sizeof(Body) * n` bytes |
| `compute_acc` outer loop over `i` | `i = blockIdx.x * blockDim.x + threadIdx.x` |
| `approx_equal` | Compare CPU vs GPU results (FMA, reordering) |
| `float4` for position + mass | One 128-bit load per body |
| Operators in the type's namespace (ADL) | Avoid `float3` operator clashes between libraries |
| `std::sqrt` | `sqrtf` / `rsqrtf` in device code |
| Energy and momentum checks | Validate GPU kernels against the CPU reference |

---

**Next:** Chapter 16 — Templates I: Function and Class Templates
