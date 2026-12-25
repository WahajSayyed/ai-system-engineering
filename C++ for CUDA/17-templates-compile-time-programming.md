# Chapter 17 — Templates II: Compile-Time Programming

> **Part 2 — Modern C++ for CUDA Host and Device Code** · Prerequisites: Chapters 1–16 · Estimated time: 5–6 hours

Chapter 16 used templates to write code once for many types. This chapter uses them to make **decisions at compile time**: which code path to take, which constants to bake in, which arguments to reject. This is the machinery behind `thrust`, `CUB`, `cuBLAS`-style wrappers, CUTLASS, and every serious kernel-launch helper. By the end you will write a variadic `launch()` that refuses to compile if you pass a `std::string` to a kernel.

---

## Learning Objectives

After this chapter you can:

- Write **full and partial specializations** of class templates, and know why function templates should be overloaded instead of specialized.
- Use **`constexpr`** variables and functions to compute grid sizes, tile sizes and lookup tables at compile time.
- Use **`static_assert`** to turn mistakes into compile errors with your own message.
- Use **`if constexpr`** to select code per type without writing code that cannot compile.
- Query and transform types with **`<type_traits>`**, and write your own trait with the **detection idiom**.
- Know exactly what **`auto`** and **`decltype`** deduce, including the `decltype((x))` trap.
- Write **variadic templates**: parameter packs, fold expressions, perfect forwarding, `std::apply`.
- Constrain templates with **C++20 concepts** and compare the error messages with `enable_if`.
- Build a **`launch(grid, block, kernel, args...)`** wrapper with compile-time argument checks.

All programs were compiled with `g++ 13.3` (`-std=c++17 -O2 -Wall -Wextra`, except Section 17.8 which uses `-std=c++20`) and run; outputs below are real. Sections that need `nvcc` are marked **untested reference**.

---

## 17.1 Why compile-time programming matters for CUDA

Everything that is known at compile time is free at run time. In a GPU kernel, "free" is worth a lot:

| Compile-time knowledge | What the compiler can do with it |
|---|---|
| Block size is a constant | Allocate `__shared__` arrays of that size; fully unroll the reduction loop |
| Tile size is a constant | Keep tile loops in registers; no loop counter |
| The element type is known | Pick `float` math, `__half` math, or integer math |
| Argument types are known | Reject an argument that cannot be copied to the device |

Three questions this chapter answers:

1. **Which code do I run for this type?** → specialization, `if constexpr`, overloads, concepts.
2. **Which numbers can I compute before the program starts?** → `constexpr`.
3. **Which mistakes can I catch before the program runs?** → `static_assert`, type traits, concepts.

---

## 17.2 Template specialization

A **primary template** is the general version. A **specialization** is a different implementation for particular arguments. The compiler picks the most specialized version that matches.

### Full and partial specialization

```cpp
// specialization.cpp — full and partial specialization: "same name, different implementation for some types"
#include <cstdio>
#include <cstdint>
#include <string>
#include <type_traits>

// ── Primary template ───────────────────────────────────────────────
template <typename T>
struct TypeInfo {
    static const char* name() { return "unknown"; }
    static constexpr int  bytes = sizeof(T);
    static constexpr bool is_float = false;
};

// ── FULL specializations: one exact type ────────────────────────────
template <> struct TypeInfo<float>  { static const char* name() { return "float";  } static constexpr int bytes = 4; static constexpr bool is_float = true; };
template <> struct TypeInfo<double> { static const char* name() { return "double"; } static constexpr int bytes = 8; static constexpr bool is_float = true; };
template <> struct TypeInfo<int>    { static const char* name() { return "int";    } static constexpr int bytes = 4; static constexpr bool is_float = false; };

// ── PARTIAL specialization: a whole family of types (any pointer) ───
template <typename T>
struct TypeInfo<T*> {
    static const char* name() { return "pointer"; }
    static constexpr int  bytes = sizeof(T*);
    static constexpr bool is_float = false;
    using pointee = T;                                    // partial specializations can add their own members
};

// ── Partial specialization on a non-type parameter: Vec<T, N> with N == 3 gets x/y/z names ──
template <typename T, int N>
struct Vec { T data[N]; static constexpr int dims = N; const char* kind() const { return "generic"; } };
template <typename T>
struct Vec<T, 3> { T x, y, z; static constexpr int dims = 3; const char* kind() const { return "3D (x, y, z)"; } };
template <typename T>
struct Vec<T, 0> { static constexpr int dims = 0; const char* kind() const { return "empty"; } };

// ── The most useful partial specialization: your own type trait ─────
template <typename T> struct is_const_ref            : std::false_type {};
template <typename T> struct is_const_ref<const T&>  : std::true_type {};

// ── Function templates: overload instead of specializing ───────────
template <typename T> const char* kind_of(T)       { return "generic"; }     // primary
template <typename T> const char* kind_of(T*)      { return "pointer"; }     // a separate OVERLOAD, not a specialization
template <>           const char* kind_of<int>(int) { return "int (specialized)"; }   // full specialization of the primary

int main() {
    std::printf("TypeInfo<float>:   %s, %d bytes, is_float=%d\n", TypeInfo<float>::name(),  TypeInfo<float>::bytes,  TypeInfo<float>::is_float);
    std::printf("TypeInfo<double>:  %s, %d bytes, is_float=%d\n", TypeInfo<double>::name(), TypeInfo<double>::bytes, TypeInfo<double>::is_float);
    std::printf("TypeInfo<char>:    %s, %d bytes (primary template)\n", TypeInfo<char>::name(), TypeInfo<char>::bytes);
    std::printf("TypeInfo<float*>:  %s, %d bytes (partial specialization), pointee is float: %d\n",
                TypeInfo<float*>::name(), TypeInfo<float*>::bytes, std::is_same_v<TypeInfo<float*>::pointee, float>);
    std::printf("TypeInfo<char**>:  %s (any pointer, any depth)\n", TypeInfo<char**>::name());

    Vec<float, 4> v4; Vec<float, 3> v3{1, 2, 3}; Vec<float, 0> v0;
    std::printf("Vec<float,4>: %s, sizeof %zu | Vec<float,3>: %s, y=%g, sizeof %zu | Vec<float,0>: %s\n",
                v4.kind(), sizeof(v4), v3.kind(), v3.y, sizeof(v3), v0.kind());

    std::printf("is_const_ref<const int&> = %d, <int&> = %d, <int> = %d\n",
                is_const_ref<const int&>::value, is_const_ref<int&>::value, is_const_ref<int>::value);

    int i = 0; float f = 0; int* p = &i;
    std::printf("kind_of(int) = %s, kind_of(float) = %s, kind_of(int*) = %s\n", kind_of(i), kind_of(f), kind_of(p));
}
```

Output:

```
TypeInfo<float>:   float, 4 bytes, is_float=1
TypeInfo<double>:  double, 8 bytes, is_float=1
TypeInfo<char>:    unknown, 1 bytes (primary template)
TypeInfo<float*>:  pointer, 8 bytes (partial specialization), pointee is float: 1
TypeInfo<char**>:  pointer (any pointer, any depth)
Vec<float,4>: generic, sizeof 16 | Vec<float,3>: 3D (x, y, z), y=2, sizeof 12 | Vec<float,0>: empty
is_const_ref<const int&> = 1, <int&> = 0, <int> = 0
kind_of(int) = int (specialized), kind_of(float) = generic, kind_of(int*) = pointer
```

What to take from it:

| Form | Syntax | Meaning |
|---|---|---|
| Primary | `template<typename T> struct TypeInfo` | The fallback for everything |
| **Full** specialization | `template<> struct TypeInfo<float>` | Exactly one type (or one value set) |
| **Partial** specialization | `template<typename T> struct TypeInfo<T*>` | A *pattern*: any pointer, any `Vec<T,3>` |

Notes:

- `Vec<float,3>` is 12 bytes: the specialization has its own members, its own `sizeof`. A specialization is a completely separate class; it shares *nothing* with the primary except the name.
- Partial specialization exists **only for class (and variable) templates**. Function templates cannot be partially specialized.
- **For functions, overload instead of specialize.** `kind_of(int)` in the output shows a full function specialization working, but specializations do not take part in overload resolution; only the primary templates and ordinary overloads do. A plain overload `kind_of(int*)` or a constrained template is simpler and behaves the way people expect.
- A specialization must be declared **before** the first use that would instantiate the primary. Otherwise: "specialization after instantiation" error.

### A classic use: `is_const_ref`

The `is_const_ref<T>` trait in the program is the standard recipe for a **type trait**: a primary template that yields `false`, and a partial specialization for the matching shape that yields `true`. All of `<type_traits>` is built this way (Section 17.5).

> 🎯 **CUDA alert.** CUB and Thrust choose algorithms by specializing on type properties and tile sizes. CUTLASS specializes its `GEMM` classes on data type, tensor-core shape and architecture. When you read those headers, "partial specialization on a pattern" is the move you are looking at.

---

## 17.3 `constexpr`: computing at compile time

`constexpr` means "may be evaluated at compile time". A `constexpr` **variable** *must* be; a `constexpr` **function** *can* be, if all its inputs are constants.

```cpp
// constexpr_demo.cpp — values and functions the compiler evaluates at compile time
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

// ── constexpr FUNCTIONS: usable at compile time AND at run time ───────
constexpr int ceil_div(int n, int d)   { return (n + d - 1) / d; }                  // grid size = ceil_div(n, block)
constexpr bool is_pow2(unsigned x)     { return x != 0 && (x & (x - 1)) == 0; }
constexpr unsigned log2_floor(unsigned x) { unsigned r = 0; while (x >>= 1) ++r; return r; }   // loops are allowed (C++14)
constexpr unsigned next_pow2(unsigned x)  { unsigned p = 1; while (p < x) p <<= 1; return p; }
constexpr long long factorial(int n)   { return n <= 1 ? 1 : n * factorial(n - 1); }
constexpr int factorial_int(int n)     { return n <= 1 ? 1 : n * factorial_int(n - 1); }   // 32-bit: overflows at n = 13

// ── constexpr DATA: a lookup table built by the compiler ──────────────
constexpr std::array<std::uint32_t, 256> make_crc_table() {
    std::array<std::uint32_t, 256> t{};
    for (std::uint32_t i = 0; i < 256; ++i) {
        std::uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        t[i] = c;
    }
    return t;
}
constexpr auto kCrcTable = make_crc_table();                  // computed during compilation
constexpr std::uint32_t crc32(const char* s) {
    std::uint32_t c = 0xFFFFFFFFu;
    for (; *s; ++s) c = kCrcTable[(c ^ std::uint8_t(*s)) & 0xFF] ^ (c >> 8);
    return ~c;
}

// ── Compile-time configuration: these are the numbers that size shared memory ─
constexpr int kBlockSize = 256;
constexpr int kTile      = 16;
constexpr int kSmemBytes = kTile * kTile * int(sizeof(float)) * 2;     // two tiles of floats

// Checks that run while compiling: a bad configuration is a COMPILE error
static_assert(is_pow2(kBlockSize), "block size must be a power of two");
static_assert(kSmemBytes <= 48 * 1024, "shared memory budget (48 KB) exceeded");
static_assert(ceil_div(1000, 256) == 4 && ceil_div(1024, 256) == 4 && ceil_div(1025, 256) == 5, "grid size math");
static_assert(factorial(10) == 3628800, "evaluated by the compiler");
static_assert(crc32("123456789") == 0xCBF43926u, "the standard CRC-32 check value, computed at compile time");

int main(int argc, char**) {
    // Same functions at run time, on values the compiler cannot know (argc is 1 here)
    int n = 1000 + argc;                                       // not a constant expression
    std::printf("run time:   ceil_div(%d, 256) = %d blocks, next_pow2(%d) = %u, log2_floor(%d) = %u\n",
                n, ceil_div(n, 256), n, next_pow2(n), n, log2_floor(n));

    constexpr int blocks = ceil_div(1000000, kBlockSize);      // a compile-time constant
    float tile[kTile * kTile];                                 // array size must be a constant expression
    std::array<float, kBlockSize> smem{};                      // so must std::array's
    std::printf("compile time: blocks for 1M elements = %d, tile has %zu floats, smem array has %zu, smem budget %d bytes\n",
                blocks, sizeof(tile) / sizeof(float), smem.size(), kSmemBytes);
    std::printf("crc32(\"123456789\") = 0x%08X (table of %zu entries built at compile time)\n", crc32("123456789"), kCrcTable.size());
    std::printf("the same table entry at run time: kCrcTable[1] = 0x%08X\n", kCrcTable[1]);

    // const vs constexpr
    const int a = n;                                           // const: just "can't change", value known only at run time
    constexpr int b = 64;                                      // constexpr: value known at compile time
    std::printf("const int a = %d (runtime value), constexpr int b = %d\n", a, b);
#ifdef TRY_BAD_CONSTEXPR
    constexpr int c = a;                                       // error: 'a' is not a constant expression
#endif
#ifdef TRY_OVERFLOW
    constexpr int big = factorial_int(13);                     // error: overflow in constant expression (undefined behavior is not allowed)
#endif
}
```

Output:

```
run time:   ceil_div(1001, 256) = 4 blocks, next_pow2(1001) = 1024, log2_floor(1001) = 9
compile time: blocks for 1M elements = 3907, tile has 256 floats, smem array has 256, smem budget 2048 bytes
crc32("123456789") = 0xCBF43926 (table of 256 entries built at compile time)
the same table entry at run time: kCrcTable[1] = 0x77073096
const int a = 1001 (runtime value), constexpr int b = 64
```

### What the demo shows

1. **One function, two worlds.** `ceil_div` is called with run-time values (`1001`, `256` → 4) *and* in a `constexpr` context (`blocks for 1M elements = 3907`). You write it once.
2. **Array sizes from `constexpr`.** `kTile * kTile` sizes an array, exactly like `__shared__ float tile[TILE][TILE]` needs a compile-time size.
3. **A lookup table built before `main` starts.** `kCrcTable` is a 256-entry `constexpr` array, filled by a loop that runs in the compiler. The `static_assert(crc32("123456789") == 0xCBF43926)` is a real test that runs at compile time; if the CRC were wrong, the program would not compile.
4. **`const` is not `constexpr`.** `const int a = 1001` here is initialized from a run-time value, so it cannot be used as an array size. `constexpr int b = 64` can.

### The rules of a `constexpr` function (C++17)

Allowed: local variables, loops, `if`, `switch`, calling other `constexpr` functions, `static_assert` inside. Not allowed in a constant-evaluated call: `new`, `throw` actually executing, `goto`, reading non-`constexpr` globals, undefined behavior.

Undefined behavior is a compile error in a constant expression, which makes `constexpr` a free bug detector:

```
-DTRY_BAD_CONSTEXPR : error: the value of 'a' is not usable in a constant expression
-DTRY_OVERFLOW      : error: overflow in constant expression [-fpermissive]     (factorial_int(13) overflows int)
```

### `constexpr` vs `const` vs `consteval` vs `constinit`

| Keyword | Meaning | Standard |
|---|---|---|
| `const` | Cannot be modified after initialization (value may be run-time) | C++98 |
| `constexpr` | Compile-time value (variable) or *can* be compile-time (function) | C++11/14/17 |
| `consteval` | Function that *must* be evaluated at compile time | C++20 |
| `constinit` | Initialized at compile time but still mutable | C++20 |

### Why this is so useful in CUDA

```cpp
// untested reference (needs nvcc)
constexpr int kBlock = 256;
constexpr int kItemsPerThread = 4;
constexpr int kTileElems = kBlock * kItemsPerThread;       // 1024, a compile-time constant

__global__ void k(const float* in, float* out, int n) {
    __shared__ float tile[kTileElems];                      // shared array size: must be a constant
    ...
}
int blocks = (n + kTileElems - 1) / kTileElems;             // same math on the host
```

The **same `constexpr` constant** sizes the shared array on the device and computes the grid on the host, so they can never disagree. A `constexpr` function (like `ceil_div`) can also be marked `__host__ __device__` and used in both worlds.

> 🎯 **CUDA alert.** `nvcc` allows `constexpr` host variables to be read in device code. There are restrictions on *taking the address* of one on the device (odr-use). If you hit a confusing error, make it a template argument or a `static constexpr` member instead. `--expt-relaxed-constexpr` lets device code call host `constexpr` functions without annotations.

---

## 17.4 `static_assert` and `if constexpr`

### `static_assert`: compile-time checks with your own message

```cpp
static_assert(sizeof(Vec3) == 12, "Vec3 must be tightly packed for coalesced loads");
static_assert((BLOCK & (BLOCK - 1)) == 0, "BLOCK must be a power of two");
```

If the condition is false, compilation stops and prints the message. You saw this in Chapter 16 (`reduce<T, BLOCK_SIZE>`). Rule of thumb: **every template parameter that has a restriction deserves a `static_assert`.**

### `if constexpr`: branches that are discarded at compile time

A plain `if` compiles **both** branches. With a template, that means both branches must be valid for every `T`. `if constexpr` removes the false branch **before** it is compiled (inside a template, for the instantiated type).

```cpp
// if_constexpr.cpp — pick a code path per TYPE at compile time (like __half vs float in CUDA code)
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

// A stand-in for CUDA's __half: 16-bit storage, NO arithmetic operators (like __half on the host)
struct half {
    std::uint16_t bits;
};
inline half  float_to_half(float f) { std::uint32_t u; std::memcpy(&u, &f, 4); return half{std::uint16_t(u >> 16)}; }   // bfloat16-style truncation
inline float half_to_float(half h)  { std::uint32_t u = std::uint32_t(h.bits) << 16; float f; std::memcpy(&f, &u, 4); return f; }
static_assert(sizeof(half) == 2 && std::is_trivially_copyable_v<half>, "2 bytes, memcpy-able");

// The accumulator type: sums of 16-bit values must be accumulated in a wider type
template <typename T> struct AccType                    { using type = T; };
template <>           struct AccType<half>              { using type = float; };
template <>           struct AccType<std::int8_t>       { using type = std::int32_t; };
template <typename T> using Acc = typename AccType<T>::type;

// ONE generic function, three different code paths chosen at compile time
template <typename T>
Acc<T> sum(const T* x, int n, const char** path) {
    static_assert(std::is_same_v<T, half> || std::is_arithmetic_v<T>, "sum<T>: T must be half or an arithmetic type");
    Acc<T> total = 0;
    if constexpr (std::is_same_v<T, half>) {
        *path = "half: convert each element to float, add in float";
        for (int i = 0; i < n; ++i) total += half_to_float(x[i]);          // would NOT compile for float/int: no half_to_float(float)
    } else if constexpr (std::is_integral_v<T>) {
        *path = "integer: widen to int32, exact integer adds";
        for (int i = 0; i < n; ++i) total += static_cast<Acc<T>>(x[i]);
    } else {
        *path = "float/double: plain adds";
        for (int i = 0; i < n; ++i) total += x[i];
    }
    return total;
}

// The same idea for conversions: half has no implicit conversion from float
template <typename To, typename From>
To convert(From v) {
    if constexpr (std::is_same_v<To, From>)               return v;
    else if constexpr (std::is_same_v<To, half>)          return float_to_half(static_cast<float>(v));
    else if constexpr (std::is_same_v<From, half>)        return static_cast<To>(half_to_float(v));
    else                                                  return static_cast<To>(v);
}

// Why `if constexpr` and not a plain `if`?
template <typename T>
T first_or_zero_plain_if(const T* x) {
#ifdef TRY_PLAIN_IF
    if (std::is_same_v<T, half>) return convert<T>(0.0f);   // BOTH branches are compiled for every T...
    else                         return x[0] + T(0);        // ...and `half + int` doesn't exist
#else
    if constexpr (std::is_same_v<T, half>) return convert<T>(0.0f);   // the discarded branch is never instantiated
    else                                   return x[0] + T(0);
#endif
}

int main() {
    const char* path = "";
    float  f[4] = {0.5f, 1.5f, 2.5f, 3.5f};
    double d[4] = {0.5, 1.5, 2.5, 3.5};
    std::int8_t i8[4] = {100, 100, 100, 100};               // sums to 400: overflows int8, fine in int32
    half   h[4] = {float_to_half(0.5f), float_to_half(1.5f), float_to_half(2.5f), float_to_half(3.5f)};

    // Call first, print second: the order in which printf's arguments are evaluated is unspecified
    auto sf = sum(f, 4, &path);   std::printf("sum<float>  = %g   [%s]\n", sf, path);
    auto sd = sum(d, 4, &path);   std::printf("sum<double> = %g   [%s]\n", sd, path);
    auto si = sum(i8, 4, &path);  std::printf("sum<int8_t> = %d   [%s]\n", si, path);
    auto sh = sum(h, 4, &path);   std::printf("sum<half>   = %g   [%s]\n", sh, path);
    std::printf("convert<half>(3.14159f) -> back to float: %g (precision lost in 16 bits)\n", convert<float>(convert<half>(3.14159f)));
    std::printf("convert<int>(2.9f) = %d,  convert<double>(half) = %g\n", convert<int>(2.9f), convert<double>(h[1]));
    std::printf("first_or_zero(float) = %g, first_or_zero(half) bits = %u\n", first_or_zero_plain_if(f), first_or_zero_plain_if(h).bits);
#ifdef TRY_BAD_TYPE
    const char* p; struct S { int v; } arr[1] = {}; sum(arr, 1, &p);   // static_assert fires: S is not arithmetic
#endif
}
```

Output:

```
sum<float>  = 8   [float/double: plain adds]
sum<double> = 8   [float/double: plain adds]
sum<int8_t> = 400   [integer: widen to int32, exact integer adds]
sum<half>   = 8   [half: convert each element to float, add in float]
convert<half>(3.14159f) -> back to float: 3.14062 (precision lost in 16 bits)
convert<int>(2.9f) = 2,  convert<double>(half) = 1.5
first_or_zero(float) = 0.5, first_or_zero(half) bits = 0
```

`half` here is a small fake 16-bit type (bfloat16-style truncation; it has **no arithmetic operators**, exactly like `__half` on devices before intrinsics are used). The generic `sum<T>` handles four cases in one function:

| `T` | Path | Why |
|---|---|---|
| `float`, `double` | plain adds | Hardware does it |
| `int8_t` | widen to `int`, add in integers | Avoids overflow, exact |
| `half` | convert each element to `float`, add in `float` | `half` has no `+` |
| anything else | `static_assert` fails | Clear message |

### Why a plain `if` does not work

```
-DTRY_PLAIN_IF : error: no matching function for call to 'half::half(int)'
```

With a plain `if (std::is_same_v<T, half>) return convert<T>(0.0f); else return x[0] + T(0);`, the compiler must compile **both** branches for every `T`. For `T = half` the `else` branch contains `x[0] + T(0)`, and `half` has no constructor from `int` (and no `+`). The branch is never *executed* for `half`, but it must still *compile*. `if constexpr` fixes that by not instantiating it.

```
-DTRY_BAD_TYPE : error: static assertion failed: sum<T>: T must be half or an arithmetic type
```

A `static_assert` at the top of the function gives a readable message when someone passes an unsupported type. (Gotcha: `static_assert(false, ...)` inside a discarded `else` is ill-formed before C++23 because the condition does not depend on `T`; write `static_assert(always_false_v<T>, "...")` or, as `sum` does, put a condition that mentions `T` at the top.)

### Rules of `if constexpr`

- The condition must be a **constant expression**.
- The discarded branch is only *not instantiated* when the condition **depends on a template parameter**. Outside a template it still gets checked.
- Return types may differ per branch (use `auto`); each instantiation sees only one.

> 🎯 **CUDA alert.** This is how generic kernels handle `float`, `double`, `__half`, `__nv_bfloat16` and `int8_t` in one template. `__half` arithmetic uses `__hadd`/`__hmul` intrinsics or conversions to `float`; the `if constexpr` branch picks which one, and the other branch never has to compile. `if constexpr` is supported in device code with `nvcc -std=c++17`.

---

## 17.5 Type traits

`<type_traits>` is a library of compile-time questions and transformations about types. Everything is evaluated by the compiler and costs nothing at run time.

```cpp
// type_traits.cpp — <type_traits>: questions and transformations on types, answered at compile time
#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

struct Plain   { float x, y; };
struct HasStr  { float x; std::string name; };
struct Virt    { virtual ~Virt() = default; float x; };
enum class Color { Red, Green };

// A tiny helper to print a trait as a table row
#define ROW(T) std::printf("  %-14s arith=%d float=%d integral=%d pointer=%d trivially_copyable=%d  standard_layout=%d  size=%zu\n", \
        #T, std::is_arithmetic_v<T>, std::is_floating_point_v<T>, std::is_integral_v<T>, std::is_pointer_v<T>, \
        std::is_trivially_copyable_v<T>, std::is_standard_layout_v<T>, sizeof(T))

// ── Your own trait: "does T have a member function size()?" (detection idiom, C++17) ──
template <typename T, typename = void>
struct has_size : std::false_type {};
template <typename T>
struct has_size<T, std::void_t<decltype(std::declval<const T&>().size())>> : std::true_type {};

// ── enable_if: remove a function from consideration unless a condition holds (SFINAE) ──
template <typename T, typename = std::enable_if_t<std::is_floating_point_v<T>>>
T half_of(T v) { return v / 2; }
template <typename T, typename = void, typename = std::enable_if_t<std::is_integral_v<T>>>
T half_of(T v) { return v >> 1; }                         // integers: shift instead of divide

// ── conditional_t: choose a TYPE at compile time ─────────────────────
template <typename T>
using WideAcc = std::conditional_t<std::is_integral_v<T>, long long, double>;

int main() {
    std::printf("classifying types:\n");
    ROW(int); ROW(float); ROW(double); ROW(float*); ROW(Color); ROW(Plain); ROW(HasStr); ROW(Virt);

    std::printf("comparing types:\n");
    std::printf("  is_same<int, long> = %d,  is_same<int, signed int> = %d\n",
                std::is_same_v<int, long>, std::is_same_v<int, signed int>);
    std::printf("  is_same<float*, const float*> = %d,  is_convertible<float*, const float*> = %d\n",
                std::is_same_v<float*, const float*>, std::is_convertible_v<float*, const float*>);
    std::printf("  is_base_of<Virt, Virt> = %d, is_constructible<Plain, float, float> = %d (C++17: aggregates have no such constructor), is_default_constructible<Plain> = %d\n",
                std::is_base_of_v<Virt, Virt>, std::is_constructible_v<Plain, float, float>, std::is_default_constructible_v<Plain>);

    std::printf("transforming types (all compile-time; shown with is_same):\n");
    std::printf("  remove_reference_t<int&> is int: %d     remove_const_t<const int> is int: %d\n",
                std::is_same_v<std::remove_reference_t<int&>, int>, std::is_same_v<std::remove_const_t<const int>, int>);
    std::printf("  add_pointer_t<float> is float*: %d      decay_t<const int&> is int: %d     decay_t<int[4]> is int*: %d\n",
                std::is_same_v<std::add_pointer_t<float>, float*>, std::is_same_v<std::decay_t<const int&>, int>,
                std::is_same_v<std::decay_t<int[4]>, int*>);
    std::printf("  common_type_t<int, double> is double: %d    common_type_t<float, double> is double: %d\n",
                std::is_same_v<std::common_type_t<int, double>, double>, std::is_same_v<std::common_type_t<float, double>, double>);
    std::printf("  WideAcc<int> is long long: %d, WideAcc<float> is double: %d\n",
                std::is_same_v<WideAcc<int>, long long>, std::is_same_v<WideAcc<float>, double>);

    std::printf("custom trait has_size<T>: vector=%d string=%d int=%d Plain=%d\n",
                has_size<std::vector<int>>::value, has_size<std::string>::value, has_size<int>::value, has_size<Plain>::value);

    std::printf("enable_if overloads: half_of(7.0) = %g, half_of(7) = %d\n", half_of(7.0), half_of(7));
#ifdef TRY_BAD_HALF
    half_of(Plain{1, 2});                                 // no overload accepts a struct
#endif
}
```

Output:

```
classifying types:
  int            arith=1 float=0 integral=1 pointer=0 trivially_copyable=1  standard_layout=1  size=4
  float          arith=1 float=1 integral=0 pointer=0 trivially_copyable=1  standard_layout=1  size=4
  double         arith=1 float=1 integral=0 pointer=0 trivially_copyable=1  standard_layout=1  size=8
  float*         arith=0 float=0 integral=0 pointer=1 trivially_copyable=1  standard_layout=1  size=8
  Color          arith=0 float=0 integral=0 pointer=0 trivially_copyable=1  standard_layout=1  size=4
  Plain          arith=0 float=0 integral=0 pointer=0 trivially_copyable=1  standard_layout=1  size=8
  HasStr         arith=0 float=0 integral=0 pointer=0 trivially_copyable=0  standard_layout=1  size=40
  Virt           arith=0 float=0 integral=0 pointer=0 trivially_copyable=0  standard_layout=0  size=16
comparing types:
  is_same<int, long> = 0,  is_same<int, signed int> = 1
  is_same<float*, const float*> = 0,  is_convertible<float*, const float*> = 1
  is_base_of<Virt, Virt> = 1, is_constructible<Plain, float, float> = 0 (C++17: aggregates have no such constructor), is_default_constructible<Plain> = 1
transforming types (all compile-time; shown with is_same):
  remove_reference_t<int&> is int: 1     remove_const_t<const int> is int: 1
  add_pointer_t<float> is float*: 1      decay_t<const int&> is int: 1     decay_t<int[4]> is int*: 1
  common_type_t<int, double> is double: 1    common_type_t<float, double> is double: 1
  WideAcc<int> is long long: 1, WideAcc<float> is double: 1
custom trait has_size<T>: vector=1 string=1 int=0 Plain=0
enable_if overloads: half_of(7.0) = 3.5, half_of(7) = 3
```

### The three families

| Family | Examples | Returns |
|---|---|---|
| **Classification / property** | `is_floating_point`, `is_integral`, `is_pointer`, `is_trivially_copyable`, `is_standard_layout` | a `bool` constant (`::value`, or `_v`) |
| **Relationships** | `is_same`, `is_convertible`, `is_base_of`, `is_constructible`, `is_invocable` | a `bool` constant |
| **Transformations** | `remove_reference_t`, `remove_const_t`, `add_pointer_t`, `decay_t`, `common_type_t`, `conditional_t` | a **type** (`::type`, or `_t`) |

C++17 gives every trait a variable-template shorthand (`is_same_v<A,B>` = `is_same<A,B>::value`) and alias shorthand (`remove_const_t<T>` = `typename remove_const<T>::type`). Use the short forms.

### Reading the table

- **`trivially_copyable`** is the property that matters for CUDA. `HasStr` (contains a `std::string`) is **not**, and neither is `Virt` (it has a vtable). Only trivially copyable types can be safely `memcpy`'d to the GPU, which is exactly what `cudaMemcpy` and kernel arguments do.
- **`standard_layout`** says members are laid out in the C-compatible way. The `Virt` class fails it too.
- `is_same<int, signed int>` is `1`, since they are the same type; `int` and `long` are **different** types even when both are 8 bytes somewhere.
- `is_constructible<Plain, float, float>` is `0` in C++17: an aggregate has no constructor taking two floats (brace initialization `Plain{1,2}` works, but that is aggregate initialization, not a constructor). In C++20, parenthesized aggregate initialization makes this `1`.
- `decay_t<T>` applies what happens when you pass by value: drop reference, drop top-level `const`, array → pointer. That is why `decay_t<int[4]>` is `int*`.

### `conditional_t`: choose a type

```cpp
template <typename T>
using WideAcc = std::conditional_t<std::is_integral_v<T>, long long, double>;
```

`WideAcc<int>` is `long long` and `WideAcc<float>` is `double` (see the output). This is the **accumulator type** trick: sum `float` data in `double`, `int` data in `long long`, then convert back.

### `enable_if`: remove a function from consideration

```cpp
template <typename T, typename = std::enable_if_t<std::is_floating_point_v<T>>>
T half_of(T x) { return x / 2; }              // only for floating-point types

template <typename T, typename = std::enable_if_t<std::is_integral_v<T>>>
T half_of(T x) { return x >> 1; }
```

When a candidate's substitution fails, that candidate is silently dropped: **SFINAE** (*substitution failure is not an error*). `half_of(7.0)` picks the first, `half_of(7)` picks the second. It works, but the failure mode is ugly:

```
-DTRY_BAD_HALF : error: no matching function for call to 'half_of(Plain)'
                 ... error: no type named 'type' in 'struct std::enable_if<false, void>'      (20 lines in total)
```

C++20 concepts (Section 17.8) give the same behavior with much better errors.

### The detection idiom: write your own trait

How do you ask "does `T` have a `.size()`?" Use SFINAE with `void_t`:

```cpp
template <typename, typename = void>
struct has_size : std::false_type {};

template <typename T>
struct has_size<T, std::void_t<decltype(std::declval<T>().size())>> : std::true_type {};
```

If `std::declval<T>().size()` is a valid expression, the partial specialization matches (it is more specialized) and the trait is `true`; if not, substitution fails and the primary template (`false`) is used. Output: `vector=1 string=1 int=0 Plain=0`. This pattern is a partial specialization (17.2) plus SFINAE; in C++20 you write a `requires` expression instead.

> 🎯 **CUDA alert.** Use `std::is_trivially_copyable_v` before sending any user type through `cudaMemcpy` or as a kernel argument. Note that `nvcc`'s device code may not support all of `<type_traits>` in `__device__` functions; but traits are *compile-time only*, so they are usable in `static_assert` and `if constexpr` conditions in device code, because no run-time code from the library is needed. libcu++ (`cuda::std::`) provides a device-safe version of the library.

---

## 17.6 `auto` and `decltype`

### `auto`: deduces like a template

`auto x = expr;` follows the **same rules as function template argument deduction by value** (Chapter 16): top-level `const` and references are dropped.

```cpp
// auto_decltype.cpp — auto and decltype: let the compiler name the type (and learn what it drops)
#include <cstdio>
#include <initializer_list>
#include <map>
#include <string>
#include <typeinfo>
#include <type_traits>
#include <utility>
#include <vector>

// Print the exact type of an expression, including const and references
template <typename T> const char* show() {
    static std::string s;
    s = std::is_const_v<std::remove_reference_t<T>> ? "const " : "";
    s += std::is_same_v<std::remove_cv_t<std::remove_reference_t<T>>, int> ? "int" :
         std::is_same_v<std::remove_cv_t<std::remove_reference_t<T>>, float> ? "float" :
         std::is_same_v<std::remove_cv_t<std::remove_reference_t<T>>, double> ? "double" :
         std::is_same_v<std::remove_cv_t<std::remove_reference_t<T>>, std::string> ? "string" : "other";
    if (std::is_lvalue_reference_v<T>) s += "&";
    if (std::is_rvalue_reference_v<T>) s += "&&";
    return s.c_str();
}
#define SHOWT(label, ...) std::printf("  %-28s -> %s\n", label, show<__VA_ARGS__>())

int global = 10;
int&  get_ref()   { return global; }
int   get_value() { return global; }

// Trailing return type: the return type depends on the parameters
template <typename A, typename B>
auto add(A a, B b) -> decltype(a + b) { return a + b; }
// C++14: plain auto return type deduction; decltype(auto) keeps references
template <typename C> decltype(auto) first_elem(C& c) { return c[0]; }     // returns int& for vector<int>
template <typename C> auto           first_copy(C& c) { return c[0]; }     // returns int (a copy)

int main() {
    std::printf("auto drops top-level const and references:\n");
    int x = 1; const int cx = 2; int& rx = x; const int& crx = cx;
    auto a1 = x;      SHOWT("auto a1 = x", decltype(a1));
    auto a2 = cx;     SHOWT("auto a2 = cx  (const dropped)", decltype(a2));
    auto a3 = rx;     SHOWT("auto a3 = rx  (ref dropped)", decltype(a3));
    auto a4 = crx;    SHOWT("auto a4 = crx", decltype(a4));
    auto& a5 = x;     SHOWT("auto& a5 = x", decltype(a5));
    auto& a6 = cx;    SHOWT("auto& a6 = cx (const kept)", decltype(a6));
    const auto& a7 = get_value(); SHOWT("const auto& a7 = get_value()", decltype(a7));
    auto&& a8 = x;    SHOWT("auto&& a8 = x   (lvalue)", decltype(a8));
    auto&& a9 = get_value(); SHOWT("auto&& a9 = rvalue", decltype(a9));
    (void)a1; (void)a2; (void)a3; (void)a4; (void)a5; (void)a6; (void)a7; (void)a8; (void)a9;

    std::printf("decltype reports the declared type exactly:\n");
    SHOWT("decltype(x)", decltype(x));
    SHOWT("decltype(cx)", decltype(cx));
    SHOWT("decltype(rx)", decltype(rx));
    SHOWT("decltype((x))  extra parens", decltype((x)));
    SHOWT("decltype(get_ref())", decltype(get_ref()));
    SHOWT("decltype(get_value())", decltype(get_value()));
    SHOWT("decltype(x + 1.5f)", decltype(x + 1.5f));

    std::printf("auto in the places it shines:\n");
    std::map<std::string, std::vector<float>> m{{"a", {1, 2}}, {"b", {3}}};
    for (const auto& [key, vals] : m)                    // structured bindings (C++17)
        std::printf("  %s has %zu values\n", key.c_str(), vals.size());
    auto it = m.find("b");                                // instead of std::map<std::string, std::vector<float>>::iterator
    std::printf("  find(\"b\")->second[0] = %g\n", it->second[0]);

    std::printf("a classic trap: auto copies, auto& refers\n");
    std::vector<std::string> words{"alpha", "beta"};
    for (auto w : words) w += "!";                        // modifies a COPY
    std::printf("  after `for (auto w : words) w += \"!\"`:  %s %s\n", words[0].c_str(), words[1].c_str());
    for (auto& w : words) w += "!";                       // modifies the elements
    std::printf("  after `for (auto& w : words) w += \"!\"`: %s %s\n", words[0].c_str(), words[1].c_str());
    auto init_list = {1, 2, 3};                           // braces with auto: std::initializer_list<int>, NOT a vector
    std::printf("  auto v = {1,2,3} is initializer_list<int>: %d\n", std::is_same_v<decltype(init_list), std::initializer_list<int>>);

    std::printf("trailing and deduced return types:\n");
    std::printf("  add(1, 2.5f) = %g  (type %s)\n", add(1, 2.5f), show<decltype(add(1, 2.5f))>());
    std::vector<int> v{10, 20};
    first_elem(v) = 99;                                   // decltype(auto) returned int&: we can assign through it
#ifdef TRY_ASSIGN_COPY
    first_copy(v) = 5;                                    // error: auto returned a copy (an rvalue): nothing to assign to
#endif
    std::printf("  after first_elem(v) = 99: v[0] = %d\n", v[0]);
    SHOWT("decltype(first_elem(v))", decltype(first_elem(v)));
    SHOWT("decltype(first_copy(v))", decltype(first_copy(v)));
}
```

Output:

```
auto drops top-level const and references:
  auto a1 = x                  -> int
  auto a2 = cx  (const dropped) -> int
  auto a3 = rx  (ref dropped)  -> int
  auto a4 = crx                -> int
  auto& a5 = x                 -> int&
  auto& a6 = cx (const kept)   -> const int&
  const auto& a7 = get_value() -> const int&
  auto&& a8 = x   (lvalue)     -> int&
  auto&& a9 = rvalue           -> int&&
decltype reports the declared type exactly:
  decltype(x)                  -> int
  decltype(cx)                 -> const int
  decltype(rx)                 -> int&
  decltype((x))  extra parens  -> int&
  decltype(get_ref())          -> int&
  decltype(get_value())        -> int
  decltype(x + 1.5f)           -> float
auto in the places it shines:
  a has 2 values
  b has 1 values
  find("b")->second[0] = 3
a classic trap: auto copies, auto& refers
  after `for (auto w : words) w += "!"`:  alpha beta
  after `for (auto& w : words) w += "!"`: alpha! beta!
  auto v = {1,2,3} is initializer_list<int>: 1
trailing and deduced return types:
  add(1, 2.5f) = 3.5  (type float)
  after first_elem(v) = 99: v[0] = 99
  decltype(first_elem(v))      -> int&
  decltype(first_copy(v))      -> int
```

### The rules

| Declaration | Deduces | Use when |
|---|---|---|
| `auto x = e;` | a **copy**; const/ref dropped | You want a value |
| `auto& x = e;` | reference; **const preserved** if `e` is const | You want to alias or modify in place |
| `const auto& x = e;` | const reference (can bind to temporaries) | Read-only, no copy |
| `auto&& x = e;` | **forwarding reference**: `int&` for lvalues, `int&&` for rvalues | Generic code; range-for over unknown containers |
| `decltype(auto) x = e;` | exactly `decltype(e)` | Perfectly preserve the type, including references |

### `decltype`: the declared type, exactly

- `decltype(name)` (an unparenthesized identifier) gives the **declared** type: `const int`, `int&`.
- `decltype(expression)` gives the type of the expression, **with a reference if it is an lvalue**: `decltype((x))` is `int&`; `decltype(x + 1.5f)` is `float`.
- That extra pair of parentheses is a famous trap: `decltype(x)` is `int`, `decltype((x))` is `int&`.

### Return types

```cpp
template <typename A, typename B>
auto add(A a, B b) -> decltype(a + b) { return a + b; }       // trailing return type (C++11)

auto first_copy(std::vector<int>& v)      { return v[0]; }     // C++14: auto → int (a copy!)
decltype(auto) first_elem(std::vector<int>& v) { return v[0]; }// decltype(auto) → int& (the element)
```

`first_elem(v) = 99` modifies the vector; assigning to `first_copy(v)` is a compile error:

```
-DTRY_ASSIGN_COPY : error: lvalue required as left operand of assignment
```

### Two traps

1. **`for (auto w : words)` copies each element.** The output shows `words` unchanged after `w += "!"`; `auto&` modifies the originals. For large elements always use `const auto&` (read) or `auto&` (write).
2. **`auto v = {1, 2, 3}`** is a `std::initializer_list<int>`, not a vector.

> 🎯 **CUDA alert.** `auto` is fine for iterators, lambdas and long template types, but be explicit about **pointers and sizes in kernel code** (`const float* __restrict__`, `size_t`). `auto i = blockIdx.x * blockDim.x + threadIdx.x;` is `unsigned int`; mixing it with `int n` triggers sign-compare warnings and, worse, 32-bit overflow for big arrays. Spell the type you mean.

---

## 17.7 Variadic templates

A **parameter pack** is a template parameter that stands for zero or more arguments: `typename... Args`. A **function parameter pack** is `Args... args`. Pack **expansion** (`args...`) repeats the pattern to its left once per element.

```cpp
// variadic.cpp — parameter packs, fold expressions, and perfect forwarding
#include <cstdio>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

// ── 1. Recursion over a pack (the original technique) ──────────────
void print_all() { std::printf("\n"); }                                   // base case
template <typename First, typename... Rest>
void print_all(const First& first, const Rest&... rest) {
    if constexpr (std::is_floating_point_v<First>)     std::printf("%g ", double(first));
    else if constexpr (std::is_integral_v<First>)      std::printf("%lld ", (long long)first);
    else                                               std::printf("%s ", first);
    print_all(rest...);                                                   // expand the REST of the pack
}

// ── 2. Fold expressions (C++17): reduce a pack with an operator, no recursion ──
template <typename... Ts> auto sum_all(Ts... xs)       { return (xs + ...); }            // unary right fold: x1 + (x2 + (x3 ...))
template <typename... Ts> bool all_positive(Ts... xs)  { return ((xs > 0) && ...); }
template <typename... Ts> void print_each(Ts... xs)    { ((std::printf("[%g]", double(xs))), ...); std::printf("\n"); }   // comma fold
template <typename... Ts> constexpr std::size_t count_args(Ts...) { return sizeof...(Ts); }   // sizeof... = number of elements

// ── 3. Counting types and checking properties of a whole pack ──────
template <typename... Ts> constexpr bool all_arithmetic_v = (std::is_arithmetic_v<Ts> && ...);

// ── 4. Perfect forwarding: pass arguments through preserving lvalue/rvalue-ness ─
struct Noisy {
    std::string tag;
    Noisy(const std::string& t) : tag(t) { std::printf("    Noisy(const string&)  copy of '%s'\n", t.c_str()); }
    Noisy(std::string&& t)      : tag(std::move(t)) { std::printf("    Noisy(string&&)       moved '%s'\n", tag.c_str()); }
};
// make<T>(args...) builds a T from any arguments: the same idea as std::make_unique / vector::emplace_back
template <typename T, typename... Args>
T make(Args&&... args) { return T(std::forward<Args>(args)...); }        // Args&& is a FORWARDING reference

// ── 5. A pack stored in a tuple and expanded back out ──────────────
template <typename... Ts>
void print_tuple(const std::tuple<Ts...>& t) {
    std::apply([](const auto&... xs) { ((std::printf("<%g>", double(xs))), ...); std::printf("\n"); }, t);
}

int main() {
    std::printf("1. recursion:        "); print_all("n =", 5, "x =", 2.5, "ok");
    std::printf("2. folds:            sum_all(1, 2, 3, 4) = %d, sum_all(0.5, 1.5f) = %g, all_positive(1, 2, -3) = %d\n",
                sum_all(1, 2, 3, 4), sum_all(0.5, 1.5f), all_positive(1, 2, -3));
    std::printf("   print_each:       "); print_each(1, 2.5, 3.0f);
    std::printf("   count_args:       %zu, %zu, %zu\n", count_args(), count_args(1), count_args(1, 'a', 2.0));
    static_assert(count_args(1, 2, 3) == 3 && all_arithmetic_v<int, float, double> && !all_arithmetic_v<int, std::string>);
    std::printf("3. static checks over a pack passed at compile time\n");

    std::printf("4. forwarding:\n");
    std::string name = "lvalue";
    std::printf("   make<Noisy>(name):\n");                  Noisy a = make<Noisy>(name);                     // lvalue → copy
    std::printf("   make<Noisy>(std::string(\"temp\")):\n");  Noisy b = make<Noisy>(std::string("temp"));      // rvalue → move
    std::printf("   make<Noisy>(\"literal\"):\n");            Noisy c = make<Noisy>("literal");                // converts, builds a temp string → move
    (void)a; (void)b; (void)c;

    std::printf("5. tuple + apply:    "); print_tuple(std::make_tuple(1, 2.5, 'A'));
}
```

Output:

```
1. recursion:        n = 5 x = 2.5 ok 
2. folds:            sum_all(1, 2, 3, 4) = 10, sum_all(0.5, 1.5f) = 2, all_positive(1, 2, -3) = 0
   print_each:       [1][2.5][3]
   count_args:       0, 1, 3
3. static checks over a pack passed at compile time
4. forwarding:
   make<Noisy>(name):
    Noisy(const string&)  copy of 'lvalue'
   make<Noisy>(std::string("temp")):
    Noisy(string&&)       moved 'temp'
   make<Noisy>("literal"):
    Noisy(string&&)       moved 'literal'
5. tuple + apply:    <1><2.5><65>
```

### Five things to know

**1. Recursion (the pre-C++17 way).** Peel off the first argument, recurse on the rest, and provide a base case. It works, but each level is a separate function instantiation.

**2. Fold expressions (C++17), the better way.** A fold applies an operator across the whole pack:

| Fold | Expands to |
|---|---|
| `(args + ...)` | `a1 + (a2 + (a3 ...))` (unary right fold) |
| `(... + args)` | `((a1 + a2) + a3) ...` (unary left fold) |
| `(0 + ... + args)` | binary left fold with an initial value; safe for empty packs |
| `(... && args)` | logical AND of all of them |
| `((std::cout << args), ...)` | comma fold: do something for each element |

`sum_all(1, 2, 3, 4)` is `10`; `all_positive(1, 2, -3)` is `0`. For an **empty pack**, only `&&`, `||` and `,` have a default (`true`, `false`, `void()`); every other operator needs the binary form with an initial value.

**3. `sizeof...(args)`** counts the pack: `count_args()` is `0`, `count_args(a, b, c)` is `3`. It is a compile-time constant, so it works in `static_assert`.

**4. Perfect forwarding.** The classic factory:

```cpp
template <typename T, typename... Args>
T make(Args&&... args) { return T(std::forward<Args>(args)...); }
```

`Args&&` is a forwarding reference (Chapter 13); `std::forward<Args>(args)...` expands to "forward each argument with its original value category". The output proves it: an **lvalue** string reaches `Noisy` as `const string&` (copy), while a temporary (`std::string("temp")`) arrives as `string&&` (move). The literal `"literal"` creates a temporary `std::string`, so it also moves. This is how `std::make_unique`, `std::vector::emplace_back` and `std::thread` pass your arguments on without extra copies.

**5. `std::tuple` and `std::apply`.** A tuple stores a pack as a value; `std::apply(f, tuple)` calls `f` with the elements expanded. The output `<1><2.5><65>` prints three elements of different types. You will use exactly this in the lab: pack the kernel arguments, then expand them into the call.

> 🎯 **CUDA alert.** `cudaLaunchKernel`'s real signature takes an array of `void*` pointers to the arguments. A variadic template wrapper can collect any number of typed arguments, check them, build that `void*[]`, and call the launch. Chapter 17's lab (Section 17.9) does this on the CPU. `cudaLaunchKernelEx`, `thrust::make_tuple` and CUTLASS all lean on packs.

---

## 17.8 C++20 concepts

**Concepts** name a requirement on template arguments. They replace `enable_if` and SFINAE for most uses and, more importantly, produce readable errors. Compile with `-std=c++20` (and `nvcc -std=c++20` on CUDA 12+).

```cpp
// concepts.cpp — C++20 concepts: name a requirement, get readable errors  (compile with -std=c++20)
#include <concepts>
#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

// ── A concept is a named, compile-time yes/no question about a type ──
template <typename T>
concept KernelArg = std::is_trivially_copyable_v<T>;                  // what a kernel parameter must satisfy

template <typename T>
concept Number = std::integral<T> || std::floating_point<T>;          // std::integral / floating_point come with <concepts>

// A concept can require OPERATIONS and member names, not just traits
template <typename V>
concept Vec3Like = requires(V v) {
    { v.x } -> std::convertible_to<float>;
    { v.y } -> std::convertible_to<float>;
    { v.z } -> std::convertible_to<float>;
};

template <typename C>
concept Container = requires(const C& c) {
    typename C::value_type;                                           // must have a nested type...
    { c.begin() } ;                                                   // ...begin()/end()...
    { c.end() };
    { c.size() } -> std::convertible_to<std::size_t>;                 // ...and a size() convertible to size_t
};

// Three equivalent ways to apply a concept
template <Number T>                    T twice(T v)         { return v + v; }     // 1. in the template parameter list
template <typename T> requires Number<T> T thrice(T v)      { return v + v + v; } // 2. requires clause
auto quadruple(Number auto v)                               { return v * 4; }     // 3. abbreviated: `auto` with a constraint

template <Vec3Like V>
float length_squared(const V& v) { return v.x * v.x + v.y * v.y + v.z * v.z; }

template <Container C>
auto total(const C& c) { typename C::value_type t{}; for (const auto& x : c) t += x; return t; }

// Overloading on concepts: the more constrained version wins
template <typename T>        const char* describe(T)  { return "any type"; }
template <std::integral T>   const char* describe(T)  { return "integer"; }
template <std::floating_point T> const char* describe(T) { return "floating point"; }

// A launch-style function that refuses bad arguments with a clear message
template <KernelArg... Args>
void launch_checked(Args...) { std::printf("  launched with %zu kernel arguments\n", sizeof...(Args)); }

struct P3 { float x, y, z; };
struct NotVec { float a; };

int main() {
    std::printf("constrained functions: twice(21) = %d, thrice(1.5) = %g, quadruple(2.5f) = %g\n", twice(21), thrice(1.5), quadruple(2.5f));
    std::printf("Vec3Like: length_squared(P3{1,2,2}) = %g\n", length_squared(P3{1, 2, 2}));
    std::printf("Container: total(vector<int>{1,2,3}) = %d\n", total(std::vector<int>{1, 2, 3}));
    std::printf("overloading: describe(1) = %s, describe(1.5) = %s, describe(P3{}) = %s\n", describe(1), describe(1.5), describe(P3{}));
    static_assert(Vec3Like<P3> && !Vec3Like<NotVec> && Container<std::vector<int>> && !Container<int>);
    static_assert(KernelArg<float> && KernelArg<P3> && !KernelArg<std::string>);
    launch_checked(1, 2.5f, P3{});
#ifdef TRY_BAD_NUMBER
    twice(std::string("no"));
#endif
#ifdef TRY_BAD_LAUNCH
    launch_checked(1, std::string("name"));
#endif
}
```

Output:

```
constrained functions: twice(21) = 42, thrice(1.5) = 4.5, quadruple(2.5f) = 10
Vec3Like: length_squared(P3{1,2,2}) = 9
Container: total(vector<int>{1,2,3}) = 6
overloading: describe(1) = integer, describe(1.5) = floating point, describe(P3{}) = any type
  launched with 3 kernel arguments
```

### Defining a concept

```cpp
template <typename T>
concept Number = std::is_integral_v<T> || std::is_floating_point_v<T>;

template <typename T>
concept Vec3Like = requires(T v) {          // a requires-expression: does this code compile?
    { v.x } -> std::convertible_to<float>;
    { v.y } -> std::convertible_to<float>;
    { v.z } -> std::convertible_to<float>;
};
```

A concept is a **named compile-time boolean**. A `requires`-expression asks "would this code be valid for `T`?", which is the detection idiom of Section 17.5, in one readable block.

### Three equivalent ways to apply one

```cpp
template <Number T>               T twice(T x)    { return x * 2; }   // 1. constrained parameter
template <typename T> requires Number<T>
                                  T thrice(T x)   { return x * 3; }   // 2. requires clause
auto quadruple(Number auto x)                     { return x * 4; }   // 3. abbreviated (auto)
```

### Overloading on concepts

`describe(int)` → "integer", `describe(double)` → "floating point", `describe(P3)` → "any type". When several constraints match, the **more constrained** overload wins. With `enable_if` you had to make the conditions mutually exclusive by hand.

### Error messages: the big win

Passing a `std::string` to `twice`:

```
-DTRY_BAD_NUMBER:
error: no matching function for call to 'twice(std::string)'
note: candidate: 'template<class T>  requires  Number<T> T twice(T)'
note: constraints not satisfied
note: required for the satisfaction of 'Number<T>' [with T = std::__cxx11::basic_string<char, ...>]
note: no operand of the disjunction is satisfied
                                                        (16 lines in total)
```

The compiler says *which* requirement (`Number<T>`) failed for *which* type. Compare with `enable_if`: `no type named 'type' in 'struct std::enable_if<false, void>'` (20 lines, no mention of what you violated).

A variadic constraint on a launch helper (`-DTRY_BAD_LAUNCH`, 15 lines) points straight at the culprit:

```
error: no matching function for call to 'launch_checked(int, std::string)'
note: the expression '(... && KernelArg<Args>) [with Args = {int, std::string}]' evaluated to 'false'
```

### Concepts vs `static_assert` inside the function

| | `requires` / concepts | `static_assert` in the body |
|---|---|---|
| Failure appears | at the **call site**, as "no matching function" | inside the function body |
| Overload resolution | candidate is removed; other overloads can match | the function was already chosen; hard error |
| Good for | API boundaries, overload sets | extra sanity checks, custom messages |

Use both: concepts for the interface, `static_assert` for messages like "BLOCK must be a power of two".

> 🎯 **CUDA alert.** CUDA 12 supports C++20 in `nvcc` with a modern host compiler (GCC 10+, Clang 10+), but support for concepts in **device** code depends on the toolkit version. Check the release notes. If you target older toolkits, fall back to `static_assert` + `<type_traits>`, which works everywhere.

---

## 17.9 Lab ⭐ — a type-safe `launch()` on the CPU

Goal: write the C++ half of a kernel launch. The syntax `launch(grid, block, kernel, args...)` mirrors `kernel<<<grid, block>>>(args...)`. We emulate it on the CPU so every idea from this chapter can be tested without a GPU.

Requirements:

1. Any number of kernel arguments (variadic template).
2. Each argument must be **trivially copyable** (it will be `memcpy`'d to the device).
3. The kernel must actually be **callable** with `(ThreadCtx, args...)`.
4. Total argument size ≤ **4096 bytes** (the classic kernel parameter limit; newer toolkits and GPUs raise it to 32 KB, so check your CUDA version).
5. Works for plain functions, function templates, functors and lambdas.

```cpp
// lab_launch.cpp — Chapter 17 lab: launch(grid, block, kernel, args...) on the CPU
//   * variadic templates carry any number of arguments
//   * static_assert rejects arguments that could never be sent to a GPU
//   * the same call syntax works for function pointers, template functions, lambdas and functors
#include <cmath>
#include <cstdio>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

// ── Stand-ins for CUDA's dim3 and built-in variables (a real kernel reads blockIdx etc. directly) ──
struct dim3 {
    unsigned x = 1, y = 1, z = 1;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct ThreadCtx { dim3 blockIdx, threadIdx, blockDim, gridDim; };

constexpr unsigned ceil_div(unsigned n, unsigned d) { return (n + d - 1) / d; }
constexpr std::size_t kMaxKernelArgBytes = 4096;                       // the classic CUDA limit on kernel parameter size

// ── The wrapper ──────────────────────────────────────────────────
template <typename Kernel, typename... Args>
long long launch(dim3 grid, dim3 block, Kernel kernel, Args... args) {   // by-value: arguments are COPIED, as in a real launch
    // 1. Every argument must survive a memcpy to the device
    static_assert((std::is_trivially_copyable_v<Args> && ...),
                  "launch: every kernel argument must be trivially copyable (no std::string, std::vector, virtual classes...)");
    // 2. The kernel must actually be callable with (ThreadCtx, args...)
    static_assert(std::is_invocable_v<Kernel&, ThreadCtx, Args...>,
                  "launch: kernel signature does not match the arguments (expected kernel(ThreadCtx, args...))");
    // 3. Total parameter size must fit the (classic) 4 KB limit
    static_assert((sizeof(Args) + ... + std::size_t{0}) <= kMaxKernelArgBytes, "launch: kernel arguments exceed 4096 bytes");

    const std::tuple<Args...> packed(args...);                          // the "parameter buffer" sent to the device
    long long threads_run = 0;
    for (unsigned bz = 0; bz < grid.z; ++bz) for (unsigned by = 0; by < grid.y; ++by) for (unsigned bx = 0; bx < grid.x; ++bx)
    for (unsigned tz = 0; tz < block.z; ++tz) for (unsigned ty = 0; ty < block.y; ++ty) for (unsigned tx = 0; tx < block.x; ++tx) {
        ThreadCtx ctx{{bx, by, bz}, {tx, ty, tz}, block, grid};
        std::apply([&](const Args&... a) { kernel(ctx, a...); }, packed);   // expand the stored pack into the call
        ++threads_run;
    }
    return threads_run;
}

// ── Kernels: a plain function, a function TEMPLATE, a lambda, a functor ─────
struct SaxpyParams { float a; int n; };                                  // a struct argument: trivially copyable

void saxpy_kernel(ThreadCtx t, SaxpyParams p, const float* x, float* y) {
    unsigned i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x;            // the canonical global index
    if (i < unsigned(p.n)) y[i] = p.a * x[i] + y[i];                     // the bounds guard: the grid is rounded UP
}

template <typename T>
void scale_kernel(ThreadCtx t, int n, T factor, T* data) {
    unsigned i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x;
    if (i < unsigned(n)) data[i] *= factor;
}

struct FillFunctor {                                                     // functor with a data member (copied like an argument)
    float value;
    void operator()(ThreadCtx t, int n, float* out) const {
        unsigned i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x;
        if (i < unsigned(n)) out[i] = value;
    }
};

int main() {
    const int n = 1000;
    const unsigned block = 256, grid = ceil_div(n, block);
    std::vector<float> x(n), y(n, 1.0f);
    for (int i = 0; i < n; ++i) x[i] = float(i);

    long long ran = launch(grid, block, saxpy_kernel, SaxpyParams{2.0f, n}, x.data(), y.data());
    std::printf("saxpy_kernel   : grid=%u block=%u -> %lld threads ran for %d elements; y[999] = %g (expected 1999)\n", grid, block, ran, n, y[999]);

    std::vector<double> d(n, 3.0);
    launch(grid, block, scale_kernel<double>, n, 0.5, d.data());           // a template kernel: name the instantiation
    std::printf("scale_kernel<T>: d[0] = %g (expected 1.5)\n", d[0]);

    std::vector<float> f(n, 0.0f);
    launch(grid, block, FillFunctor{7.5f}, n, f.data());                   // a functor as the "kernel"
    std::printf("FillFunctor    : f[n-1] = %g (expected 7.5)\n", f[n - 1]);

    int counter_per_block = 0;
    auto lambda_kernel = [&](ThreadCtx t, int per_block) { if (t.threadIdx.x == 0) counter_per_block += per_block; };
    // A capturing lambda is not itself trivially copyable-safe for a GPU, but launch only requires the ARGUMENTS to be:
    launch(dim3(4), dim3(32), lambda_kernel, 1);
    std::printf("lambda kernel  : counted %d blocks (expected 4)\n", counter_per_block);

    dim3 g2(2, 3), b2(4, 2);                                               // 2D launch: 2x3 blocks of 4x2 threads
    std::printf("2D launch      : %lld threads (2*3 blocks x 4*2 threads = 48)\n", launch(g2, b2, [](ThreadCtx) {}));

    // Compile-time guards. Each of these fails to compile with a clear message:
#ifdef TRY_STRING_ARG
    launch(1, 1, [](ThreadCtx, std::string) {}, std::string("not allowed"));
#endif
#ifdef TRY_VECTOR_ARG
    launch(1, 1, [](ThreadCtx, std::vector<float>) {}, std::vector<float>(10));
#endif
#ifdef TRY_WRONG_ARITY
    launch(grid, block, saxpy_kernel, SaxpyParams{1, n}, x.data());       // forgot the y pointer
#endif
#ifdef TRY_BIG_ARG
    struct Big { float v[2000]; };
    launch(1, 1, [](ThreadCtx, Big) {}, Big{});
#endif
}
```

Output:

```
saxpy_kernel   : grid=4 block=256 -> 1024 threads ran for 1000 elements; y[999] = 1999 (expected 1999)
scale_kernel<T>: d[0] = 1.5 (expected 1.5)
FillFunctor    : f[n-1] = 7.5 (expected 7.5)
lambda kernel  : counted 4 blocks (expected 4)
2D launch      : 48 threads (2*3 blocks x 4*2 threads = 48)
```

### What each piece does

| Line | Technique | Section |
|---|---|---|
| `ceil_div` as `constexpr` | `constexpr` function used at run time here | 17.3 |
| `template <typename Kernel, typename... Args>` | variadic template | 17.7 |
| `(std::is_trivially_copyable_v<Args> && ...)` | fold expression over a type trait | 17.5, 17.7 |
| `std::is_invocable_v<Kernel&, ThreadCtx, Args...>` | detection trait on a callable | 17.5 |
| `(sizeof(Args) + ... + std::size_t{0})` | binary fold with an initial value | 17.7 |
| `std::tuple<Args...> packed` + `std::apply` | store a pack, expand it into a call | 17.7 |
| `1000` elements → `1024` threads | the grid is rounded **up**, so the kernel needs `if (i < n)` | CUDA |

Note `saxpy_kernel`'s guard: 1024 threads run for 1000 elements, and the guard keeps the extra 24 from writing out of bounds. That is the same bug-prevention you apply in every real kernel.

### The compile-time guards in action

Each of these is rejected by the compiler, with a message you wrote:

```
-DTRY_STRING_ARG / -DTRY_VECTOR_ARG:
  error: static assertion failed: launch: every kernel argument must be trivially copyable (no std::string, std::vector, virtual classes...)
-DTRY_WRONG_ARITY  (forgot the y pointer):
  error: static assertion failed: launch: kernel signature does not match the arguments (expected kernel(ThreadCtx, args...))
  (followed by a second, less helpful error: too few arguments to function)
-DTRY_BIG_ARG      (a 8000-byte struct):
  error: static assertion failed: launch: kernel arguments exceed 4096 bytes
```

A note on honesty: the lambda case captures `counter_per_block` **by reference**. On the CPU that works. On a GPU a lambda that captures host memory by reference is a bug (the device would dereference a host address). The guard checks the *arguments*, not the kernel's captures; extending `launch` to check the kernel object itself (e.g. `static_assert(std::is_trivially_copyable_v<Kernel>)`) is Exercise 4.

---

## 17.10 The CUDA connection

| This chapter | In CUDA |
|---|---|
| `constexpr` constants | Shared-memory sizes, tile sizes, `__launch_bounds__` arguments, grid math shared by host and device |
| `if constexpr` | One kernel template for `float`, `double`, `__half`, `__nv_bfloat16`, `int8_t`; per-architecture code paths |
| Specialization | CUB/Thrust/CUTLASS choose algorithms per type, tile shape and architecture |
| `static_assert` | Reject illegal block sizes, non-power-of-two reductions, unsupported types |
| `is_trivially_copyable`, `is_standard_layout` | Is this type safe to `cudaMemcpy` / pass to a kernel? |
| Variadic templates, `std::forward` | Launch helpers, `std::thread`-style wrappers, `cudaLaunchKernelEx`, stream callbacks |
| Concepts | Constrained generic kernels and host APIs (C++20 toolchains) |
| `auto` / `decltype(auto)` | Lambdas passed to Thrust; iterator types in Thrust algorithms |

### A templated kernel using these ideas (untested reference — needs `nvcc`)

```cpp
// untested reference (needs nvcc -std=c++17)
#include <cuda_fp16.h>
#include <type_traits>

template <int BLOCK, typename T>
__global__ void block_sum(const T* in, float* out, int n) {
    static_assert((BLOCK & (BLOCK - 1)) == 0, "BLOCK must be a power of two");
    __shared__ float smem[BLOCK];                       // constexpr-sized shared array

    int i = blockIdx.x * BLOCK + threadIdx.x;
    float v = 0.0f;
    if (i < n) {
        if constexpr (std::is_same_v<T, __half>) v = __half2float(in[i]);   // half → float path
        else                                      v = static_cast<float>(in[i]);
    }
    smem[threadIdx.x] = v;
    __syncthreads();

    #pragma unroll
    for (int s = BLOCK / 2; s > 0; s >>= 1) {           // loop count known at compile time
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = smem[0];
}
// host: block_sum<256, float><<<ceil_div(n, 256), 256>>>(d_in, d_out, n);
```

Everything in this kernel is a technique you have now run on the CPU: `static_assert` on a template parameter, a `constexpr`-sized array, `if constexpr` on the element type, and a loop with compile-time bounds. The only new things are `__global__`, `__shared__` and `__syncthreads()`.

---

## 17.11 Hands-On Labs

Set up once:

```bash
mkdir -p ~/cpp-for-cuda/ch17 && cd ~/cpp-for-cuda/ch17
```

### Lab 1 — Specializations (15 min)

Type in `specialization.cpp`. Add a full specialization `TypeInfo<double>` and a partial specialization for `const T`. Print `TypeInfo<const float>`. Which version is chosen for `const float*`: the `T*` one or the `const T` one? Work it out first, then check.

### Lab 2 — `constexpr` tables (20 min)

Type in `constexpr_demo.cpp`. Add a `constexpr` function that returns a `std::array<int, 16>` of the first 16 squares, and `static_assert` that element 5 is 25. Then remove `constexpr` from the function but keep the `static_assert`; read the error.

### Lab 3 — `if constexpr` vs `if` (20 min)

Type in `if_constexpr.cpp`. Compile with `-DTRY_PLAIN_IF`, then `-DTRY_BAD_TYPE`. For each error, say in one sentence why the compiler complains.

### Lab 4 — Type traits table (20 min)

Add your own struct with a `std::vector<int>` member, one with a `float x, y, z` only, and one with a virtual destructor to `type_traits.cpp`. Predict each row of the table before running.

### Lab 5 — `auto` traps (15 min)

Type in `auto_decltype.cpp`. Without running it, predict the printed type of each line. Then check.

### Lab 6 — Variadic (30 min)

Type in `variadic.cpp`. Write `print_all` three ways: recursion, comma fold, `std::apply` on a tuple. Add `max_of(args...)` using a fold with a lambda or a helper function.

### Lab 7 — Concepts (20 min)

Compile `concepts.cpp` with `g++ -std=c++20`. Break each constraint on purpose and count the lines of error output. Then write the `enable_if` version of `twice` and compare the messages.

### Lab 8 ⭐ — `launch()` (45 min)

Type in `lab_launch.cpp` and run all four error cases. Then do Exercises 4 and 6.

### Lab 9 — Sanitizers (10 min)

```bash
for f in specialization constexpr_demo if_constexpr type_traits auto_decltype variadic lab_launch; do
  g++ -std=c++17 -g -fsanitize=address,undefined $f.cpp -o $f && ./$f > /dev/null && echo "$f OK"
done
g++ -std=c++20 -g -fsanitize=address,undefined concepts.cpp -o concepts && ./concepts > /dev/null && echo "concepts OK"
```

All eight programs ran clean under ASan and UBSan when this chapter was written.

---

## 17.12 Common Pitfalls

| # | Pitfall | Fix |
|---|---|---|
| 1 | Trying to **partially specialize a function** template (error) | Overload, or use a class template with a static member function, or `if constexpr` |
| 2 | Specializing a function template and expecting it to take part in overload resolution | It does not; prefer overloads |
| 3 | Specialization declared **after** the primary was already instantiated | Declare specializations before first use |
| 4 | Using `const` where `constexpr` is needed (array size, template argument) | The initializer must be a constant expression; use `constexpr` |
| 5 | Using a plain `if` where branches don't compile for every `T` | `if constexpr` (condition must depend on `T`) |
| 6 | `static_assert(false, ...)` in a discarded branch (before C++23) | Use a dependent condition: `static_assert(always_false_v<T>, "...")` |
| 7 | `decltype(x)` vs `decltype((x))` | Extra parentheses add a reference |
| 8 | `for (auto x : big_vector)` copies every element | `const auto&` or `auto&` |
| 9 | `auto` returning a copy when you wanted a reference | `decltype(auto)` or `auto&` |
| 10 | Empty parameter pack with a fold over `+` | Use `(0 + ... + args)` |
| 11 | `std::forward` forgetting in a forwarding wrapper | Always `std::forward<Args>(args)...` |
| 12 | Evaluation order of function arguments in `printf` with side effects | Compute in separate statements (unspecified order) |
| 13 | Assuming `is_trivially_copyable` means "contains no pointers" | A trivially copyable struct can hold a host pointer that is garbage on the device |
| 14 | `if constexpr` outside a template (both branches still checked) | It only discards unselected branches inside templates |
| 15 | Concepts in device code on old toolkits | Check the release notes; fall back to `static_assert` |

---

## 17.13 Exercises

### Easy

1. Write `constexpr unsigned round_up(unsigned n, unsigned m)` and `static_assert(round_up(1001, 256) == 1024)`.
2. Write a trait `is_pointer_to_const<T>` with a primary template and one partial specialization. Test it on `const int*`, `int*` and `int`.
3. Write `template <typename T> constexpr bool is_gpu_scalar_v` that is `true` for `float`, `double`, `int`, `unsigned`, `char`. (Hint: fold over `std::is_same_v` with `||`.)
4. Predict: `auto x = 5; const auto& y = x; auto z = y;` What are the types of `y` and `z`? What changes if `x` is `const`?

### Medium

5. Write `template <typename T> auto safe_div(T a, T b)`: integral `T` → return `std::optional`-like pair `(ok, value)` and check `b == 0`; floating `T` → plain division. Use `if constexpr`.
6. Extend `launch` so that `Kernel` must also be trivially copyable, and show that a lambda capturing a `std::string` by value is rejected.
7. Write `max_of(args...)` with a variadic template and a fold with `std::max` helper. Make it work for mixed `int`/`double` through `std::common_type_t`.
8. Write a `has_member_x<T>` trait with the detection idiom, then the same as a C++20 concept. Compare the code and the error messages.

### Challenging

9. Write `template <typename... Ts> struct TypeList` plus `size`, `contains<T>`, and `front` using partial specialization and `sizeof...`. Use it to `static_assert` that a kernel's argument types are all in an allow-list.
10. Write `launch_bounds_check<BLOCK, MIN_BLOCKS>()` that `static_assert`s: BLOCK is a power of two, 32 ≤ BLOCK ≤ 1024, and `BLOCK * MIN_BLOCKS` fits a configurable per-SM thread limit constant.
11. Make `launch` **deduce the grid size** from `n` and the block: `launch_1d(n, block, kernel, args...)` computes `ceil_div(n, block)`. Add a `static_assert` that `block` is a multiple of 32 when `block` is a `constexpr` template parameter.

---

## 17.14 Quiz

1. What is the difference between a full and a partial specialization?
2. Why can't you partially specialize a function template, and what do you do instead?
3. Can a `const int` be used as an array bound? Always?
4. What does `if constexpr` do that a plain `if` doesn't?
5. What is `decltype((x))` for `int x`?
6. What is the type of `auto&& a = 42;`? And of `int i; auto&& b = i;`?
7. What does `(args + ...)` do when the pack is empty?
8. What does `std::forward<Args>(args)...` preserve?
9. Which trait tells you a type is safe to `memcpy` to the GPU?
10. What is SFINAE, in one sentence?
11. What advantage do concepts have over `enable_if`?
12. Why does `is_constructible<Plain, float, float>` print `0` in C++17 for an aggregate?
13. In the lab, why do 1024 threads run for 1000 elements, and what protects the extra 24?
14. What does `launch` not check about a lambda kernel?

<details><summary><b>Answers</b></summary>

1. A **full** specialization fixes all template arguments (`TypeInfo<float>`); a **partial** one matches a *pattern* and keeps some parameters (`TypeInfo<T*>`).
2. The language does not allow it (only class and variable templates). Use **overloading**, a class template with a static function, or `if constexpr`.
3. Only if it is initialized with a constant expression. `const int n = 5;` works; `const int a = runtime_value;` does not. Use `constexpr` to be sure.
4. It discards the false branch **at compile time**, so that branch need not compile for the instantiated type (the condition must depend on a template parameter).
5. `int&`: extra parentheses make an lvalue expression.
6. `int&&` (an rvalue reference bound to the temporary); `int&` (an lvalue reference to `i`).
7. For `+` it is an **error** (no default). `&&` gives `true`, `||` gives `false`, `,` gives `void()`. Use `(0 + ... + args)` for a safe version.
8. The **value category** (lvalue stays lvalue, rvalue stays rvalue), so copies and moves happen exactly as if the caller had called directly.
9. `std::is_trivially_copyable_v<T>`.
10. If substituting template arguments into a function template's signature fails, that candidate is silently removed from overload resolution instead of causing an error.
11. They state the requirement by name, work well in overloading (the more constrained wins), and produce much shorter errors that say which requirement failed.
12. In C++17 an aggregate has no constructor taking two floats; brace-init is aggregate initialization, not construction. C++20 added parenthesized aggregate initialization.
13. The grid is rounded **up** (`ceil_div(1000, 256) = 4` blocks → 1024 threads); the `if (i < n)` guard.
14. What the lambda **captures**. A by-reference capture of host memory would be invalid on a GPU. `launch` only inspects the arguments.

</details>

---

## 17.15 Cheat Sheet

```cpp
// Specialization
template <typename T> struct X { };                 // primary
template <> struct X<float> { };                    // full
template <typename T> struct X<T*> { };             // partial (classes/variables only)

// constexpr
constexpr unsigned ceil_div(unsigned n, unsigned d) { return (n + d - 1) / d; }
constexpr int kTile = 16;   float smem[kTile * kTile];

// static_assert / if constexpr
static_assert((B & (B - 1)) == 0, "B must be a power of two");
if constexpr (std::is_same_v<T, half>) { ... } else { ... }

// type traits (C++17 short forms)
std::is_floating_point_v<T>   std::is_trivially_copyable_v<T>   std::is_same_v<A, B>
std::remove_reference_t<T>    std::decay_t<T>                   std::conditional_t<C, A, B>
std::enable_if_t<C>           std::is_invocable_v<F, Args...>   std::common_type_t<A, B>

// auto / decltype
auto x = e;            // copy, const/ref dropped      auto& x = e;      // reference
auto&& x = e;          // forwarding reference         decltype(auto) f() // exact type
decltype(x) / decltype((x))  // declared type / lvalue-expression type (adds &)

// variadic
template <typename... Args> void f(Args&&... args) {
    g(std::forward<Args>(args)...);                 // forward every argument
    (use(args), ...);                               // comma fold
    constexpr auto n = sizeof...(Args);             // count
}
(args + ...)   (... + args)   (0 + ... + args)      // folds

// C++20
template <typename T> concept Number = std::is_arithmetic_v<T>;
template <Number T> T twice(T x);    auto f(Number auto x);    requires Number<T>
```

### Host → CUDA mapping

| Host C++ (this chapter) | CUDA use |
|---|---|
| `constexpr int kBlock` | `__shared__ float s[kBlock]`, `__launch_bounds__(kBlock)` |
| `static_assert` on template args | Validate block/tile sizes at compile time |
| `if constexpr (is_same_v<T, __half>)` | Per-type kernel paths |
| `is_trivially_copyable_v` | Safe for `cudaMemcpy` and kernel arguments |
| `Args&&...` + `std::forward` | Launch and stream-callback wrappers |
| `std::apply` on a tuple | Expand stored kernel arguments into a call |
| Concepts | Constrained generic kernels (C++20 toolchains) |

**Next:** Chapter 18 — Lambdas, Functors and Function Objects
