# Chapter 2: Types and Data Representation

> **Part 1 — Foundations** · Prerequisites: Chapter 1 · Estimated time: 5–7 hours

---

## Learning Objectives

By the end of this chapter you will be able to:

1. Explain how integers and floating-point numbers are stored as bits
2. Choose the right integer type: `int`, `unsigned`, `size_t`, `int64_t` and others
3. Predict what happens on **overflow**, and explain why signed overflow is **undefined behavior**
4. Avoid the classic **signed/unsigned** traps
5. Read the IEEE 754 layout of a `float` and explain precision, epsilon, `inf`, `NaN` and denormals
6. Explain why `float` math gives "wrong" answers, and when that matters
7. Convert between types safely with `static_cast` and brace initialization, and read raw bits with `memcpy` / `std::bit_cast`
8. Spot **accidental double precision** and **index overflow**, two of the most common performance and correctness bugs in CUDA code

---

## 2.1 Memory Is Just Bytes

Memory is a long array of **bytes**. Each byte has 8 **bits** and an **address**. A type tells the compiler two things:

1. **How many bytes** a value occupies (`sizeof`)
2. **How to interpret** those bits (as an integer? a float? signed or unsigned?)

```
Address:   0x1000   0x1001   0x1002   0x1003
          ┌────────┬────────┬────────┬────────┐
          │01000100│00110011│00100010│00010001│   ← the same 4 bytes can be read as
          └────────┴────────┴────────┴────────┘     an int, a float, 4 chars…
```

The **same bits mean different things** depending on the type. That idea comes up throughout this chapter.

### Number bases you'll use

| Base | Prefix | Example | Use |
|---|---|---|---|
| Decimal | none | `255` | Everyday numbers |
| Hexadecimal | `0x` | `0xFF` | Bit patterns, addresses, masks (1 hex digit = 4 bits) |
| Binary | `0b` | `0b11111111` | Individual bits (C++14+) |
| Digit separator | `'` | `1'000'000` | Readability (C++14+) |

---

## 2.2 Integer Types

Run this on your machine:

```cpp
// sizes.cpp
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>

#define SHOW(T) std::printf("%-14s %2zu bytes   min = %-22lld max = %llu\n", #T, sizeof(T), \
    (long long)std::numeric_limits<T>::min(), (unsigned long long)std::numeric_limits<T>::max())

int main() {
    SHOW(char);
    SHOW(short);
    SHOW(int);
    SHOW(unsigned int);
    SHOW(long);
    SHOW(long long);
    SHOW(std::int32_t);
    SHOW(std::uint32_t);
    SHOW(std::int64_t);
    SHOW(std::size_t);
    SHOW(std::ptrdiff_t);
    std::printf("%-14s %2zu bytes\n", "float", sizeof(float));
    std::printf("%-14s %2zu bytes\n", "double", sizeof(double));
    std::printf("%-14s %2zu bytes\n", "void*", sizeof(void*));
    return 0;
}
```

Output on 64-bit Linux:

```
char            1 bytes   min = -128                   max = 127
short           2 bytes   min = -32768                 max = 32767
int             4 bytes   min = -2147483648            max = 2147483647
unsigned int    4 bytes   min = 0                      max = 4294967295
long            8 bytes   min = -9223372036854775808   max = 9223372036854775807
long long       8 bytes   min = -9223372036854775808   max = 9223372036854775807
std::int32_t    4 bytes   min = -2147483648            max = 2147483647
std::uint32_t   4 bytes   min = 0                      max = 4294967295
std::int64_t    8 bytes   min = -9223372036854775808   max = 9223372036854775807
std::size_t     8 bytes   min = 0                      max = 18446744073709551615
std::ptrdiff_t  8 bytes   min = -9223372036854775808   max = 9223372036854775807
float           4 bytes
double          8 bytes
void*           8 bytes
```

> ⚠️ **`long` is not portable.** It's 8 bytes on Linux/macOS but **4 bytes on Windows**. When the size matters, use the fixed-width types from `<cstdint>`.

### Which integer type should I use?

| Type | Size | Use for |
|---|---|---|
| `int` | 4 bytes (in practice) | General counters, small loop indices, **GPU thread indices** |
| `unsigned int` | 4 bytes | Bit manipulation, masks, hardware values |
| `std::int32_t` / `std::uint32_t` | exactly 4 bytes | When the exact width matters (file formats, GPU data) |
| `std::int64_t` / `std::uint64_t` | exactly 8 bytes | Large counts, large offsets |
| `std::size_t` | pointer-sized, unsigned | Sizes in bytes, element counts, `sizeof`, `std::vector::size()` |
| `std::ptrdiff_t` | pointer-sized, signed | The difference between two pointers |
| `char` / `std::uint8_t` | 1 byte | Raw bytes, image pixels |

Useful constants live in `<climits>` (`INT_MAX`, `UINT_MAX`) and `<limits>` (`std::numeric_limits<T>::max()`).

---

## 2.3 How Signed Integers Are Stored: Two's Complement

Unsigned integers are plain binary. Signed integers use **two's complement**: the top bit has a **negative** weight.

For an 8-bit integer:

```
bit:      7     6    5    4    3    2    1    0
weight: -128   64   32   16    8    4    2    1

 5   = 0000 0101 =                    4 + 1
-5   = 1111 1011 = -128 + 64+32+16+8 +    2+1  = -5
-1   = 1111 1111 = -128 + 127                  = -1
-128 = 1000 0000 = -128
```

**Rule:** to negate, flip all bits and add 1. (`5` = `00000101` → flip → `11111010` → +1 → `11111011` = `-5`.)

```cpp
// bits.cpp
#include <bitset>
#include <cstdint>
#include <cstdio>
#include <iostream>

int main() {
    std::int8_t values[] = {0, 1, 5, 127, -1, -5, -128};
    for (std::int8_t v : values) {
        std::uint8_t raw = static_cast<std::uint8_t>(v);   // same bits, read as unsigned
        std::cout << "int8 " << static_cast<int>(v) << "\t= "
                  << std::bitset<8>(raw) << "  (as uint8: " << static_cast<int>(raw) << ")\n";
    }
    return 0;
}
```

```
int8 0	= 00000000  (as uint8: 0)
int8 1	= 00000001  (as uint8: 1)
int8 5	= 00000101  (as uint8: 5)
int8 127	= 01111111  (as uint8: 127)
int8 -1	= 11111111  (as uint8: 255)
int8 -5	= 11111011  (as uint8: 251)
int8 -128	= 10000000  (as uint8: 128)
```

Notice: `-1` and `255` have **identical bits**. Only the type decides which one you get. This is why mixing signed and unsigned is dangerous (section 2.5).

> **Why two's complement?** The hardware uses the same adder circuit for signed and unsigned numbers. Since C++20, two's complement is guaranteed by the standard.

---

## 2.4 Overflow: Wraparound vs Undefined Behavior

What happens when a result doesn't fit?

| Type | On overflow | Status |
|---|---|---|
| **Unsigned** | Wraps around modulo 2ⁿ | ✅ Well-defined |
| **Signed** | Anything | ❌ **Undefined behavior (UB)** |

```cpp
// overflow.cpp
#include <climits>
#include <cstdio>

int main() {
    unsigned int u = 0;
    u = u - 1;                               // well-defined: wraps around
    std::printf("0u - 1      = %u\n", u);

    unsigned int big = 4'000'000'000u;
    std::printf("4e9u + 1e9u = %u\n", big + 1'000'000'000u);

    int s = INT_MAX;
    volatile int one = 1;                    // volatile stops compile-time folding
    int t = s + one;                         // UNDEFINED BEHAVIOR
    std::printf("INT_MAX + 1 = %d\n", t);
    return 0;
}
```

```
0u - 1      = 4294967295
4e9u + 1e9u = 705032704
INT_MAX + 1 = -2147483648
```

The signed result *looks* like it wrapped, but **that's luck, not a guarantee**. UBSan (the undefined behavior sanitizer) catches it:

```bash
g++ -std=c++17 -g -fsanitize=undefined overflow.cpp -o overflow_ub && ./overflow_ub
```
```
overflow.cpp:14:17: runtime error: signed integer overflow: 2147483647 + 1 cannot be represented in type 'int'
```

### Why UB matters: the optimizer trusts you

Because signed overflow "can't happen", the compiler is allowed to assume it never does:

```cpp
bool will_not_overflow(int x) {
    return x + 1 > x;        // "obviously" false when x == INT_MAX ... right?
}
```

Compile with `-O2 -S` and look at the assembly:

```asm
_Z17will_not_overflowi:
	movl	$1, %eax        ; return true
	ret
```

The compiler reduced the whole function to `return true`. It reasoned: "`x + 1` can't overflow, so `x + 1 > x` is always true." Even if you call it with `INT_MAX`, you get `true`. Your overflow check was **deleted**.

> 💡 **Lessons:**
> 1. Never rely on signed overflow. Check *before* the operation (`if (x < INT_MAX) ...`) or use a wider type.
> 2. Build tests with `-fsanitize=undefined`. You'll use it every chapter from now on.
> 3. The same optimizer reasoning happens in `nvcc`. Signed loop counters let it optimize *more* aggressively (it knows they don't wrap), which is one reason GPU code often prefers `int` over `unsigned` for loop indices.

---

## 2.5 Signed/Unsigned Traps

When you mix `int` and `unsigned int` in an expression, the **`int` is converted to unsigned**. Combined with wraparound, this causes three classic bugs:

```cpp
// signs.cpp
#include <cstdio>
#include <vector>

int main() {
    // Trap 1: comparing signed with unsigned
    int a = -1;
    unsigned int b = 1;
    std::printf("-1 < 1u ?  %s\n", (a < b) ? "true" : "false");

    // Trap 2: size() - 1 on an empty vector
    std::vector<float> empty;
    std::printf("empty.size() - 1 = %zu\n", empty.size() - 1);

    // Trap 3: counting down with an unsigned counter
    int iterations = 0;
    for (unsigned int i = 3; i >= 0; --i) {   // i >= 0 is ALWAYS true
        if (++iterations > 6) break;          // safety stop for the demo
        std::printf("i = %u\n", i);
    }
    return 0;
}
```

```
-1 < 1u ?  false
empty.size() - 1 = 18446744073709551615
i = 3
i = 2
i = 1
i = 0
i = 4294967295
i = 4294967294
```

| Trap | Why | Fix |
|---|---|---|
| `-1 < 1u` is false | `-1` becomes `4294967295u` | Don't mix. Cast explicitly. |
| `size() - 1` is huge when empty | `0 - 1` wraps | Check `!v.empty()` first, or write `i + 1 < v.size()` |
| Unsigned countdown never ends | Unsigned is always `>= 0` | Use a signed index, or `for (unsigned i = n; i-- > 0; )` |

With `-Wall -Wextra`, the compiler warns about traps 1 and 3:

```
signs.cpp:8:39: warning: comparison of integer expressions of different signedness: 'int' and 'unsigned int'
signs.cpp:16:32: warning: comparison of unsigned expression in '>= 0' is always true [-Wtype-limits]
```

> 🎯 **CUDA alert:** `threadIdx.x`, `blockIdx.x` and `blockDim.x` are all **`unsigned int`**. So `threadIdx.x - 1` for thread 0 is `4294967295`, not `-1`. A stencil kernel that does `if (threadIdx.x - 1 >= 0)` has this exact bug. Convert to `int` first: `int tid = threadIdx.x;`.

---

## 2.6 Index Overflow: The Silent Large-Array Bug

You'll compute 2D indices like `row * cols + col` constantly (Chapter 6). With big matrices, `int` isn't big enough:

```cpp
// index_overflow.cpp
#include <cstddef>
#include <cstdio>

int main() {
    int rows = 50'000, cols = 50'000;           // a 50k x 50k matrix = 2.5 billion elements
    int row = 49'999, col = 49'999;             // the last element

    int         idx_bad  = row * cols + col;                                   // int * int overflows
    std::size_t idx_bad2 = row * cols + col;                                   // still overflows: math is done in int first
    std::size_t idx_good = static_cast<std::size_t>(row) * cols + col;         // promote BEFORE multiplying

    std::printf("total elements = %zu\n", static_cast<std::size_t>(rows) * cols);
    std::printf("idx_bad  (int)            = %d\n", idx_bad);
    std::printf("idx_bad2 (size_t, too late) = %zu\n", idx_bad2);
    std::printf("idx_good (size_t)         = %zu\n", idx_good);
    return 0;
}
```

```
total elements = 2500000000
idx_bad  (int)            = -1794967297
idx_bad2 (size_t, too late) = 18446744071914584319
idx_good (size_t)         = 2499999999
```

The trap in `idx_bad2`: **the type of the variable on the left doesn't matter**. `row * cols` is `int * int`, so it's computed in `int` and overflows *before* being stored in the `size_t`. You must make one operand wide **before** the multiplication.

> 🎯 **CUDA alert:** The textbook index `int i = blockIdx.x * blockDim.x + threadIdx.x;` is fine up to ~2.1 billion elements. GPUs now have 80+ GB of memory, so arrays that big are real. For huge arrays, write:
> ```cpp
> size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
> ```
> The catch: 32-bit integer math is **faster** on GPUs than 64-bit (64-bit multiply takes several instructions), so use 64-bit only where you need it.

---

## 2.7 Floating Point: IEEE 754

A `float` stores numbers in **scientific notation in base 2**:

```
value = (−1)^sign × 1.mantissa × 2^(exponent − 127)

float (32 bits):
┌─┬────────┬───────────────────────┐
│S│exponent│       mantissa        │
│1│ 8 bits │       23 bits         │
└─┴────────┴───────────────────────┘
 31 30   23 22                    0
```

- **Sign** (1 bit): 0 = positive, 1 = negative
- **Exponent** (8 bits): stored with a **bias** of 127. Stored 127 means 2⁰, 128 means 2¹, 126 means 2⁻¹.
- **Mantissa** (23 bits): the fraction after an *implicit leading 1*, which gives 24 bits of precision

Let's look at real bit patterns:

```cpp
// float_bits.cpp
#include <bitset>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>

void show(float f) {
    std::uint32_t bits;
    std::memcpy(&bits, &f, sizeof f);          // safe way to read the raw bits
    std::uint32_t sign     = bits >> 31;
    std::uint32_t exponent = (bits >> 23) & 0xFF;
    std::uint32_t mantissa = bits & 0x7FFFFF;
    std::bitset<32> b(bits);
    std::string s = b.to_string();
    std::printf("%-14g %s %s %s   sign=%u exp=%3u (2^%4d) mant=0x%06X\n",
                f, s.substr(0, 1).c_str(), s.substr(1, 8).c_str(), s.substr(9).c_str(),
                sign, exponent, static_cast<int>(exponent) - 127, mantissa);
}

int main() {
    show(1.0f);
    show(2.0f);
    show(-2.0f);
    show(0.5f);
    show(0.1f);
    show(3.14159f);
    show(16777216.0f);
    show(1.0f / 0.0f);   // inf
    show(0.0f / 0.0f);   // nan
    show(1e-40f);        // denormal
    return 0;
}
```

```
1              0 01111111 00000000000000000000000   sign=0 exp=127 (2^   0) mant=0x000000
2              0 10000000 00000000000000000000000   sign=0 exp=128 (2^   1) mant=0x000000
-2             1 10000000 00000000000000000000000   sign=1 exp=128 (2^   1) mant=0x000000
0.5            0 01111110 00000000000000000000000   sign=0 exp=126 (2^  -1) mant=0x000000
0.1            0 01111011 10011001100110011001101   sign=0 exp=123 (2^  -4) mant=0x4CCCCD
3.14159        0 10000000 10010010000111111010000   sign=0 exp=128 (2^   1) mant=0x490FD0
1.67772e+07    0 10010111 00000000000000000000000   sign=0 exp=151 (2^  24) mant=0x000000
inf            0 11111111 00000000000000000000000   sign=0 exp=255 (2^ 128) mant=0x000000
-nan           1 11111111 10000000000000000000000   sign=1 exp=255 (2^ 128) mant=0x400000
9.99995e-41    0 00000000 00000010001011011000010   sign=0 exp=  0 (2^-127) mant=0x0116C2
```

What to notice:
- `2.0` and `-2.0` differ **only in the sign bit**.
- `1.0`, `2.0` and `0.5` have an all-zero mantissa. Powers of two are exact.
- `0.1` has a **repeating pattern** (`1001 1001 1001…`). Like 1/3 in decimal, 0.1 can't be written exactly in binary, so it's rounded.
- **Exponent all 1s** is special: mantissa 0 → `±inf`, otherwise → `NaN`. (x86 produces a "default NaN" with the sign bit set, so it prints as `-nan`.)
- **Exponent all 0s** means **denormal** (subnormal): tiny numbers near zero with reduced precision. They can be very slow on some hardware.

### The special values

| Value | How you get it | Behavior |
|---|---|---|
| `+inf` / `-inf` | `1.0f/0.0f`, overflow (`1e38f * 10`) | Larger than any number |
| `NaN` | `0.0f/0.0f`, `sqrt(-1)`, `inf - inf` | **Not equal to anything, including itself.** Spreads through every calculation. |
| `-0.0` | `-1.0f * 0.0f` | Equals `+0.0` but has a different sign bit |
| Denormal | Numbers smaller than ~1.18e-38 | Gradual underflow, may be slow |

Check for NaN with `std::isnan(x)`, never with `x == NAN`.

---

## 2.8 Floating-Point Precision in Practice

```cpp
// precision.cpp
#include <cfloat>
#include <cmath>
#include <cstdio>

int main() {
    // 1. Most decimals are not exact in binary
    std::printf("0.1f stored as      %.20f\n", 0.1f);
    std::printf("0.1  stored as      %.20f\n", 0.1);
    std::printf("0.1 + 0.2 == 0.3 ?  %s\n", (0.1 + 0.2 == 0.3) ? "true" : "false");

    // 2. Machine epsilon: gap between 1.0 and the next representable number
    std::printf("FLT_EPSILON = %g   (~%d decimal digits)\n", FLT_EPSILON, FLT_DIG);
    std::printf("DBL_EPSILON = %g   (~%d decimal digits)\n", DBL_EPSILON, DBL_DIG);

    // 3. Above 2^24, float can't represent every integer
    float f = 16777216.0f;              // 2^24
    std::printf("16777216f + 1 =     %.1f\n", f + 1.0f);

    // 4. Adding a small number to a big one: absorption
    float big = 1.0e8f;
    std::printf("1e8f + 1 - 1e8f =   %.1f\n", (big + 1.0f) - big);

    // 5. Summing 0.1 ten million times
    float  sum_f = 0.0f;
    double sum_d = 0.0;
    for (int i = 0; i < 10'000'000; ++i) { sum_f += 0.1f; sum_d += 0.1; }
    std::printf("sum of 1e7 x 0.1:   float = %.1f   double = %.6f   (exact 1000000)\n", sum_f, sum_d);

    // 6. Special values
    float inf = INFINITY, nan = NAN;
    std::printf("inf - inf = %f, nan == nan ? %s, isnan(nan) = %d\n",
                inf - inf, (nan == nan) ? "true" : "false", std::isnan(nan));
    std::printf("1.0f / 0.0f = %f,  -1.0f / 0.0f = %f\n", 1.0f / 0.0f, -1.0f / 0.0f);
    return 0;
}
```

```
0.1f stored as      0.10000000149011611938
0.1  stored as      0.10000000000000000555
0.1 + 0.2 == 0.3 ?  false
FLT_EPSILON = 1.19209e-07   (~6 decimal digits)
DBL_EPSILON = 2.22045e-16   (~15 decimal digits)
16777216f + 1 =     16777216.0
1e8f + 1 - 1e8f =   0.0
sum of 1e7 x 0.1:   float = 1087937.0   double = 999999.999839   (exact 1000000)
inf - inf = -nan, nan == nan ? false, isnan(nan) = 1
1.0f / 0.0f = inf,  -1.0f / 0.0f = -inf
```

Look at result 5. **Summing 10 million floats one after another gave 1,087,937 instead of 1,000,000, almost 9% wrong.** As the sum grows, each tiny `0.1` gets rounded more heavily when added. This is exactly why:
- A GPU reduction (which adds in a tree pattern) gives a **different and usually more accurate** answer than a sequential CPU loop
- You must **compare floats with a tolerance**, never with `==`

Chapter 24 covers this in depth (Kahan summation, pairwise sums, ULPs). For now, remember:

> 💡 **Rules of thumb**
> - `float` ≈ **7 significant digits**. `double` ≈ **15–16**.
> - Never compare floats with `==`. Use `std::fabs(a - b) <= tol * std::fabs(b)`.
> - Adding numbers of very different sizes loses the small one.
> - `float` represents integers exactly only up to 2²⁴ = 16,777,216.

### Floating-point formats you'll meet in CUDA

| Format | Bits | Sign·Exp·Mantissa | ~Decimal digits | Max value | Where it's used |
|---|---|---|---|---|---|
| `double` (FP64) | 64 | 1·11·52 | 15–16 | ~1.8e308 | Scientific computing |
| `float` (FP32) | 32 | 1·8·23 | 7 | ~3.4e38 | Default GPU math |
| TF32 | 19 (stored in 32) | 1·8·10 | 3 | ~3.4e38 | Tensor Core matmul |
| `__half` (FP16) | 16 | 1·5·10 | 3 | **65,504** | Deep learning, graphics |
| `__nv_bfloat16` (BF16) | 16 | 1·8·7 | 2–3 | ~3.4e38 | Deep learning training |
| FP8 (E4M3 / E5M2) | 8 | 1·4·3 / 1·5·2 | 1–2 | 448 / 57,344 | LLM inference and training |

Notice **BF16 has the same exponent as FP32**. It's just a float with the bottom 16 mantissa bits cut off, so it has the same range but less precision. Lab 5 builds a converter using exactly that fact.

---

## 2.9 Type Conversions

### Literal types: the suffix matters

| Literal | Type |
|---|---|
| `1` | `int` |
| `1u` | `unsigned int` |
| `1L` / `1LL` | `long` / `long long` |
| `1UL` / `1ULL` | `unsigned long` / `unsigned long long` |
| `1.0` | **`double`** |
| `1.0f` | `float` |
| `'a'` | `char` |

### Implicit conversions and their surprises

```cpp
// conversions.cpp
#include <cmath>
#include <cstdio>
#include <type_traits>

int main() {
    // float -> int truncates toward zero
    std::printf("(int)2.9f = %d, (int)-2.9f = %d, lround(2.5f) = %ld\n",
                static_cast<int>(2.9f), static_cast<int>(-2.9f), std::lround(2.5f));

    // int -> float loses precision above 2^24
    int big = 123'456'789;
    float fb = static_cast<float>(big);
    std::printf("int %d -> float %.1f\n", big, fb);

    // integer division happens BEFORE conversion
    int hits = 7, total = 2;
    double wrong = hits / total;                              // int / int = 3
    double right = static_cast<double>(hits) / total;
    std::printf("7/2 -> wrong = %.2f, right = %.2f\n", wrong, right);

    // Literal types
    auto a = 1;     auto b = 1u;    auto c = 1L;   auto d = 1.0;   auto e = 1.0f;
    static_assert(std::is_same_v<decltype(a), int>);
    static_assert(std::is_same_v<decltype(b), unsigned int>);
    static_assert(std::is_same_v<decltype(c), long>);
    static_assert(std::is_same_v<decltype(d), double>);
    static_assert(std::is_same_v<decltype(e), float>);

    // float * double literal -> double arithmetic
    float x = 3.0f;
    auto y = x * 2.5;                                         // 2.5 is double!
    static_assert(std::is_same_v<decltype(y), double>);
    std::printf("sizeof(x * 2.5) = %zu, sizeof(x * 2.5f) = %zu\n", sizeof(x * 2.5), sizeof(x * 2.5f));
    return 0;
}
```

```
(int)2.9f = 2, (int)-2.9f = -2, lround(2.5f) = 3
int 123456789 -> float 123456792.0
7/2 -> wrong = 3.00, right = 3.50
sizeof(x * 2.5) = 8, sizeof(x * 2.5f) = 4
```

(`static_assert` checks a condition at compile time. If it's false, compilation fails. Chapter 17 covers it fully.)

**The usual arithmetic conversions** (simplified): in `a op b`, the "smaller" operand is converted to the "bigger" type:

```
char, short → int → unsigned → long → unsigned long → … → float → double
```

So `float * double` → `double`, and `int * unsigned` → `unsigned`.

### Accidental double precision ⭐

This matters a lot for GPU performance:

```cpp
// promote.cpp
float scale_slow(float x) { return x * 0.1; }    // 0.1 is a double literal
float scale_fast(float x) { return x * 0.1f; }   // 0.1f is a float literal
```

Assembly at `-O2`:

```asm
_Z10scale_slowf:
	cvtss2sd	%xmm0, %xmm0      ; convert float → double
	mulsd	.LC0(%rip), %xmm0     ; double multiply
	cvtsd2ss	%xmm0, %xmm0      ; convert double → float
_Z10scale_fastf:
	mulss	.LC1(%rip), %xmm0     ; one float multiply
```

One missing `f` turned **1 instruction into 3**, including a slower double multiply. GCC can catch this:

```bash
g++ -Wdouble-promotion -c promote.cpp
```
```
warning: implicit conversion from 'float' to 'double' to match other operand of binary expression [-Wdouble-promotion]
```

> 🎯 **CUDA alert:** On GeForce (consumer) GPUs, double-precision throughput can be as low as **1/64** of single precision. (Data-center GPUs like A100/H100 run doubles at 1/2 speed.) A kernel written with `x * 0.5` instead of `x * 0.5f` can run several times slower. **Always use the `f` suffix in GPU code.** `ptxas` can warn you with `nvcc -Xptxas --warn-on-double-precision-use`.

### Explicit conversions: use `static_cast`

```cpp
float f = 3.7f;
int a = (int)f;                  // C-style cast: works, but hard to search for and too powerful
int b = static_cast<int>(f);     // C++ cast: explicit, searchable, checked by the compiler
```

| Cast | Purpose |
|---|---|
| `static_cast<T>(x)` | Normal conversions (numbers, `void*` → `T*`). **Use this one 95% of the time.** |
| `reinterpret_cast<T>(x)` | Reinterpret pointer bits (e.g. `float*` → `char*`). Low-level and dangerous. |
| `const_cast<T>(x)` | Add or remove `const`. Rarely needed. |
| `(T)x` | C-style: tries all of the above. Avoid in new code. |

### Brace initialization prevents narrowing

```cpp
double d = 3.7;
int a = d;          // compiles silently (with no warning flags): a = 3
int b{d};           // brace initialization: narrowing is not allowed
```

Clang treats this as an error. GCC gives a warning, or an error with `-pedantic-errors`:

```
narrowing.cpp:4:11: error: type 'double' cannot be narrowed to 'int' in initializer list [-Wc++11-narrowing]
```

Prefer `{}` initialization when you want the compiler to protect you.

### Reading the raw bits: `memcpy` and `std::bit_cast`

Sometimes you need the **bits** of a float as an integer (Lab 5, hashing, fast tricks). Never do this:

```cpp
float f = 1.0f;
uint32_t bits = *(uint32_t*)&f;        // ❌ undefined behavior (strict aliasing violation)
```

Do this instead:

```cpp
uint32_t bits;
std::memcpy(&bits, &f, sizeof f);      // ✅ C++11+: well-defined, optimizes to one instruction
uint32_t bits2 = std::bit_cast<uint32_t>(f);   // ✅ C++20: cleanest
```

> 🎯 **CUDA connection:** CUDA has intrinsics for this: `__float_as_int(x)`, `__int_as_float(i)`, `__float_as_uint(x)`. They compile to zero instructions because the bits just stay in the same register.

---

## 2.10 Byte Order (Endianness)

How are the 4 bytes of an `int` arranged in memory?

```cpp
// endian.cpp
#include <cstdint>
#include <cstdio>
#include <cstring>

int main() {
    std::uint32_t value = 0x11223344;
    unsigned char bytes[4];
    std::memcpy(bytes, &value, 4);
    std::printf("0x%08X in memory: %02X %02X %02X %02X\n", value, bytes[0], bytes[1], bytes[2], bytes[3]);
    return 0;
}
```

```
0x11223344 in memory: 44 33 22 11
```

x86 and ARM are **little-endian**: the least significant byte comes first. NVIDIA GPUs are also little-endian, so data copied with `cudaMemcpy` keeps the same layout. You only need to think about endianness for file formats and network protocols.

---

## 2.11 CUDA Connection

| Chapter 2 concept | Where it shows up in CUDA |
|---|---|
| `unsigned int` | `threadIdx`, `blockIdx`, `blockDim`, `gridDim` are all unsigned. Beware `threadIdx.x - 1`. |
| `int` vs `size_t` indices | 32-bit `int` math is fast on GPUs. Use `size_t` when arrays can exceed 2³¹ elements. Kernel size arguments are usually `int` or `size_t`. |
| Grid limits | `gridDim.x` can be up to 2³¹−1 blocks, but `gridDim.y`/`.z` only up to 65,535. |
| Signed overflow UB | Same optimizer rules in `nvcc`. Signed loop counters often generate better code. |
| `float` vs `double` | FP32 is the default. FP64 is up to 64× slower on consumer GPUs. Always write `1.0f`, not `1.0`. |
| Half precision | `__half` (`<cuda_fp16.h>`), `__nv_bfloat16` (`<cuda_bf16.h>`), FP8 types (`<cuda_fp8.h>`) feed Tensor Cores |
| Conversions | Intrinsics like `__float2int_rn` (round-to-nearest), `__float2half`, `__float2bfloat16`, `__half2float` |
| Bit reinterpretation | `__float_as_int`, `__int_as_float`, `__float_as_uint` |
| Precision and order | Parallel sums add in a different order than the CPU, so results differ slightly. Verify with tolerances. |
| Denormals | `nvcc --use_fast_math` includes `--ftz=true` (flush denormals to zero) for speed |
| `sizeof` | Kernel arguments are copied byte for byte. `sizeof` tells you how much parameter space you use. |

A taste of what's ahead, with this chapter's bugs fixed:

```cpp
__global__ void scale(float* data, float factor, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;  // no index overflow
    if (i < n) {                                                              // size_t vs size_t: no sign trap
        data[i] = data[i] * factor + 0.5f;                                    // 0.5f: stays in FP32
    }
}
```

---

## Hands-On Labs

```bash
mkdir -p ~/cpp-for-cuda/ch02 && cd ~/cpp-for-cuda/ch02
```

Compile every lab with `-std=c++17 -Wall -Wextra` (Lab 5 needs `-std=c++20`).

### Lab 1 — Know Your Machine

1. Type in `sizes.cpp` (section 2.2), compile and run it.
2. Add rows for `unsigned char`, `unsigned long long`, `long double`, `bool` and `wchar_t`.
3. Add a row that prints `std::numeric_limits<float>::max()`, `min()` (smallest normal) and `lowest()`. Why are `min()` and `lowest()` different for floats?

**Expected:** `min()` is the smallest *positive normal* float (~1.18e-38). `lowest()` is the most negative (~-3.4e38).

### Lab 2 — Two's Complement by Hand

1. Run `bits.cpp` (section 2.3).
2. **On paper**, write the 8-bit two's complement for `-3`, `-64`, `100` and `-100`. Then add them to the program and check your answers.
3. Extend the program to print 16-bit patterns (`std::int16_t`, `std::bitset<16>`) for `-1`, `-32768` and `1000`.
4. What happens if you `static_cast<std::int8_t>(200)`? Predict, then run it.

### Lab 3 — Overflow Hunting

1. Run `overflow.cpp` normally, then with `-fsanitize=undefined`.
2. Run the `will_not_overflow` example. Compile it with `-O2 -S` and find the `movl $1, %eax` in the assembly.
3. Write a function `bool safe_add(int a, int b, int* result)` that returns `false` instead of overflowing. Check the condition **before** adding (hint: `if (b > 0 && a > INT_MAX - b)`). Test it with `INT_MAX`, `INT_MIN`, `-1` and `1`. Verify it's UBSan-clean.
4. Run `index_overflow.cpp` with and without UBSan.
5. Write a function `size_t index2d(int row, int col, int cols)` that is correct for a 100,000 × 100,000 matrix.

### Lab 4 — Floating-Point Explorer

1. Run `float_bits.cpp` (section 2.7).
2. **On paper**, decode `0 10000001 01000000000000000000000`. (Answer: exponent 129 → 2², mantissa 1.01₂ = 1.25, so 1.25 × 4 = **5.0**.) Add `show(5.0f)` to check.
3. Add `show()` calls for `-0.0f`, `FLT_MAX`, `FLT_MIN` and `FLT_TRUE_MIN` (smallest denormal). Explain each bit pattern.
4. Run `precision.cpp` (section 2.8). Then change the summation loop to add `0.1f` in **two halves**: sum 5M into `s1`, 5M into `s2`, then `s1 + s2`. Is it more accurate? Why? (You just discovered the idea behind parallel reduction.)
5. Find the smallest positive integer `n` such that `static_cast<float>(n) + 1.0f == static_cast<float>(n)`. Predict first.

### Lab 5 — Build a BFloat16 Converter

BF16 is the top 16 bits of a float. Implement it with `std::bit_cast`:

```cpp
// bf16.cpp   — compile with -std=c++20
#include <bit>
#include <cstdint>
#include <cstdio>

// bfloat16 = the top 16 bits of a float (1 sign, 8 exponent, 7 mantissa)
std::uint16_t float_to_bf16(float f) {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(f);
    return static_cast<std::uint16_t>(bits >> 16);          // simple truncation (no rounding)
}

float bf16_to_float(std::uint16_t h) {
    std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
    return std::bit_cast<float>(bits);
}

int main() {
    float tests[] = {1.0f, 3.14159265f, 0.1f, 1000.5f, 123456.789f, 1e38f};
    for (float f : tests) {
        float back = bf16_to_float(float_to_bf16(f));
        std::printf("%12g -> bf16 0x%04X -> %-12g   (rel. error %.2e)\n",
                    f, float_to_bf16(f), back, (f - back) / f);
    }
    return 0;
}
```

```
           1 -> bf16 0x3F80 -> 1              (rel. error 0.00e+00)
     3.14159 -> bf16 0x4049 -> 3.14062        (rel. error 3.08e-04)
         0.1 -> bf16 0x3DCC -> 0.0996094      (rel. error 3.91e-03)
      1000.5 -> bf16 0x447A -> 1000           (rel. error 5.00e-04)
      123457 -> bf16 0x47F1 -> 123392         (rel. error 5.25e-04)
       1e+38 -> bf16 0x7E96 -> 9.96921e+37    (rel. error 3.08e-03)
```

Notice that BF16 handles `1e38` (FP16 would overflow to `inf` above 65,504), but `1000.5` becomes `1000`.

**Your tasks:**
1. Truncation always rounds toward zero. Implement **round-to-nearest-even**: add `0x7FFF + ((bits >> 16) & 1)` to `bits` before shifting. Compare the errors.
2. Check what your converter does with `inf` and `NaN`. Does rounding ever turn a NaN into `inf`? (Real implementations special-case NaN.)
3. Convert an array of 1M random floats in `[0, 1)` to BF16 and back. Report the maximum relative error. Is it close to 2⁻⁸ ≈ 0.0039?

### Lab 6 — Catch Accidental Doubles

1. Compile `promote.cpp` with `-O2 -S` and find `cvtss2sd` / `cvtsd2ss` in `scale_slow`.
2. Write this function and fix **every** accidental double so it compiles with **zero** warnings under `-Wall -Wextra -Wdouble-promotion -Werror`:
   ```cpp
   #include <cmath>
   float physics_step(float x, float v, float dt) {
       float g = 9.81;
       float a = -g + 0.5 * v * v / 100.0;
       float energy = 0.5 * v * v + g * x;
       return x + v * dt + 0.5 * a * dt * dt + 1e-6 * energy + sqrt(fabs(x)) * 0.01;
   }
   ```
   Hints: `f` suffixes, `std::sqrt` / `std::fabs` (the `float` overloads), or `sqrtf` / `fabsf`.
   Note: if you test it with `printf("%f", physics_step(...))`, `-Wdouble-promotion` also flags that line, because variadic functions like `printf` always promote `float` to `double`. Cast explicitly with `static_cast<double>(...)` to keep the build warning-free.
3. Benchmark: call a version with doubles vs floats 100M times in a loop (use `-O2`). Is there a difference on the CPU? (There may be little difference on a CPU. On a GeForce GPU, there would be a big one.)

### Lab 7 — The Signed/Unsigned Minefield

Each snippet has a bug. Predict the output, run it, then fix it:

```cpp
// a) reverse print
std::vector<int> v = {1, 2, 3};
for (size_t i = v.size() - 1; i >= 0; --i) std::printf("%d ", v[i]);

// b) "last element" helper
int last_or_zero(const std::vector<int>& v) {
    if (v.size() - 1 >= 0) return v[v.size() - 1];
    return 0;
}

// c) neighbor check (mimics a CUDA stencil)
unsigned int tid = 0;
if (tid - 1 >= 0) std::printf("has left neighbor\n");

// d) average
std::vector<int> scores = {90, 85, 78};
double avg = std::accumulate(scores.begin(), scores.end(), 0) / scores.size();
```

---

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| Signed overflow | Random results, deleted checks at `-O2` | Check before the operation, use a wider type, test with UBSan |
| Mixing signed and unsigned | `-1 > 1u`, huge sizes, infinite loops | Don't mix. `-Wall -Wextra` warns. Cast explicitly. |
| `int` index for big arrays | Negative or huge index, crash | Promote **before** multiplying: `(size_t)row * cols` |
| `float == float` | Comparisons randomly fail | Compare with a tolerance |
| Missing `f` suffix | Slow double math (very slow on GPUs) | `0.5f`, `-Wdouble-promotion` |
| Integer division | `7 / 2 == 3` | Cast one operand to floating point first |
| `x == NAN` | Always false | `std::isnan(x)` |
| Type punning with pointer casts | UB, wrong results at `-O2` | `memcpy` or `std::bit_cast` |
| Assuming `long` is 8 bytes | Breaks on Windows | `int64_t` |
| Summing many floats sequentially | Large accumulated error | Pairwise or blocked sums, or a `double` accumulator (Chapter 24) |

---

## Exercises

**Easy**
1. Print `sizeof` for `bool`, `char16_t`, `char32_t` and `std::max_align_t`.
2. What does `static_cast<unsigned char>(-1)` give? `static_cast<int>(3.99f)`? `static_cast<int>(-3.99f)`? Predict, then verify.
3. Write `bool approx_equal(float a, float b, float rel_tol)` using a relative tolerance. Test it with `0.1f + 0.2f` vs `0.3f`.

**Medium**
4. Write `print_float_parts(float)` that prints the value as `(-1)^s × 1.m × 2^e` with the actual numbers, e.g. `5.0 = (+1) × 1.25 × 2^2`. Handle denormals, `inf` and `NaN` separately.
5. Find the largest `n` such that `n * n` doesn't overflow an `int`. Find the largest `n` such that `n * n` fits in `int64_t`. Calculate first, then confirm.
6. Implement `float next_float(float x)` using `std::bit_cast` (add 1 to the bits for positive `x`). Compare with `std::nextafter(x, INFINITY)`. Use it to print the gap between consecutive floats at 1.0, 1000.0, 1e6 and 1e7.

**Challenging**
7. Implement FP32 → FP16 conversion by hand (1·5·10 format): re-bias the exponent from 127 to 15, shift the mantissa, and handle overflow (→ `inf`), underflow (→ 0) and NaN. Compare with GCC's `_Float16` type: `static_cast<_Float16>(f)`.
8. Sum the series 1/1² + 1/2² + … + 1/N² for N = 10⁷ in `float` both forward (1 → N) and backward (N → 1). Compare both with π²/6. Which order is more accurate and why?

---

## Quiz

1. What is the bit pattern of `-1` as an 8-bit two's complement integer?
2. Is `unsigned` overflow defined? Is `signed` overflow defined?
3. Why might `return x + 1 > x;` compile to `return true;`?
4. What does `-1 < 1u` evaluate to, and why?
5. Why is `size_t idx = row * cols + col;` (with `int` operands) still buggy?
6. What do the three fields of an IEEE 754 float represent? How many bits does each have?
7. About how many significant decimal digits do `float` and `double` give?
8. What is the largest integer `N` such that every integer from 0 to `N` is exactly representable as a `float`?
9. How do you check if `x` is NaN?
10. What is the type of `2.0`? Of `2.0f`? What is the type of `float_var * 2.0`?
11. Why is the missing `f` suffix especially costly on GeForce GPUs?
12. What is the type of `threadIdx.x`, and what is the danger of `threadIdx.x - 1`?
13. What's the safe way to read a float's bits as a `uint32_t`?
14. How does BF16 differ from FP16?

<details>
<summary><b>Answers</b></summary>

1. `11111111`.
2. Unsigned: yes, it wraps modulo 2ⁿ. Signed: no, it's undefined behavior.
3. Signed overflow is UB, so the compiler may assume `x + 1` never overflows, which makes `x + 1 > x` always true.
4. `false`. `-1` is converted to `unsigned` and becomes 4294967295, which is greater than 1.
5. `row * cols + col` is evaluated in `int` first and overflows before being converted to `size_t`. Cast one operand first: `(size_t)row * cols + col`.
6. Sign (1 bit), exponent with bias 127 (8 bits), mantissa/fraction with an implicit leading 1 (23 bits).
7. `float` ≈ 7, `double` ≈ 15–16.
8. 2²⁴ = 16,777,216.
9. `std::isnan(x)`. Note `x != x` is also true for NaN, but it's unclear and breaks under `-ffast-math`.
10. `double`, `float`, `double`.
11. Consumer GPUs have very few FP64 units. Double throughput can be 1/64 of single, so the promoted math runs far slower.
12. `unsigned int`. For thread 0, `threadIdx.x - 1` wraps to 4294967295 instead of −1, so checks like `>= 0` are always true.
13. `std::memcpy(&u, &f, 4)` or `std::bit_cast<uint32_t>(f)` (C++20). In CUDA: `__float_as_uint(f)`.
14. BF16 is 1·8·7: same exponent range as FP32, but less precision. FP16 is 1·5·10: more precision, but a small range (max 65,504).

</details>

---

## Cheat Sheet

```cpp
// ── Integer types ───────────────────────────────────────────
#include <cstdint>       // int8_t … int64_t, uint8_t … uint64_t
#include <cstddef>       // size_t, ptrdiff_t
#include <climits>       // INT_MAX, UINT_MAX
#include <limits>        // std::numeric_limits<T>::max(), min(), lowest(), epsilon()

// ── Overflow ────────────────────────────────────────────────
unsigned u = 0u - 1;               // wraps: defined
int s = INT_MAX + 1;               // UB! Never do this
size_t idx = (size_t)row * cols + col;   // promote BEFORE multiplying

// ── Floats ──────────────────────────────────────────────────
// float: 1 sign | 8 exp (bias 127) | 23 mantissa  ≈ 7 digits, exact ints to 2^24
// double: 1 | 11 | 52  ≈ 15-16 digits
#include <cfloat>        // FLT_EPSILON, FLT_MAX, FLT_MIN
#include <cmath>         // std::isnan, std::isinf, std::fabs, INFINITY, NAN
bool close = std::fabs(a - b) <= 1e-5f * std::fabs(b);   // never a == b

// ── Literals ────────────────────────────────────────────────
1  1u  1L  1LL  1ULL  1.0 (double)  1.0f (float)  0xFF  0b1010  1'000'000

// ── Conversions ─────────────────────────────────────────────
int i = static_cast<int>(f);       // truncates toward zero
long r = std::lround(f);           // rounds to nearest
int b{d};                          // brace init: narrowing is rejected
uint32_t bits = std::bit_cast<uint32_t>(f);    // C++20
std::memcpy(&bits, &f, sizeof f);              // C++11+

// ── Useful flags ────────────────────────────────────────────
// -Wall -Wextra -Wdouble-promotion -Wconversion -fsanitize=undefined
```

| CUDA equivalent | Purpose |
|---|---|
| `threadIdx.x` etc. | `unsigned int`: convert to `int` before subtracting |
| `1.0f`, `sqrtf`, `expf` | Stay in FP32 |
| `__half`, `__nv_bfloat16` | 16-bit floats (`cuda_fp16.h`, `cuda_bf16.h`) |
| `__float2int_rn`, `__float2half` | Conversion intrinsics |
| `__float_as_int`, `__int_as_float` | Free bit reinterpretation |
| `-Xptxas --warn-on-double-precision-use` | Flag accidental doubles in kernels |

---

**Next:** Chapter 3 — Operators, Control Flow and Bit Manipulation
