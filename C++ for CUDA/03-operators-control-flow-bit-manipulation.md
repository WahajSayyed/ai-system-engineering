# Chapter 3: Operators, Control Flow and Bit Manipulation

> **Part 1 — Foundations** · Prerequisites: Chapters 1–2 · Estimated time: 5–7 hours

---

## Learning Objectives

By the end of this chapter you will be able to:

1. Predict integer division and modulo results, including with negative numbers
2. Use the **ceiling-division** idiom to size work, the formula behind every CUDA grid
3. Avoid operator **precedence** traps, especially with `&`, `|` and `<<`
4. Use bitwise operators to set, clear, toggle, test and extract bits
5. Apply power-of-two tricks: `x & (x - 1)`, `x & (n - 1)`, shifts for multiply/divide
6. Write loops with stride, early exit and tree-shaped access patterns
7. Explain **branch misprediction** and write **branch-free** code
8. Connect all of this to warps, lanes, masks, reductions and warp divergence in CUDA

---

## 3.1 Arithmetic Operators and Integer Division

| Operator | Meaning | Note |
|---|---|---|
| `+ - *` | Add, subtract, multiply | Watch for overflow (Chapter 2) |
| `/` | Divide | **Integer division truncates toward zero** |
| `%` | Remainder (modulo) | Integers only. The result has the **sign of the left operand**. |
| `++ --` | Increment/decrement | Prefer prefix `++i` in loops |
| `+= -= *= /= %=` | Compound assignment | `x += 5` means `x = x + 5` |

### Division and modulo with negative numbers

```cpp
// divmod.cpp
#include <cstdio>

// Always returns a result in [0, n), even for negative a
int wrap(int a, int n) {
    int r = a % n;
    return (r < 0) ? r + n : r;
}

int main() {
    std::printf(" 7 / 2 = %d,   7 %% 2 = %d\n",  7 / 2,  7 % 2);
    std::printf("-7 / 2 = %d,  -7 %% 2 = %d\n", -7 / 2, -7 % 2);
    std::printf(" 7 / -2 = %d,  7 %% -2 = %d\n", 7 / -2, 7 % -2);

    // Periodic boundary: neighbors of cell 0 and cell 9 in a ring of 10
    int n = 10;
    std::printf("left of 0:  (0 - 1) %% 10 = %d,  wrap(-1, 10) = %d\n", (0 - 1) % n, wrap(-1, n));
    std::printf("right of 9: (9 + 1) %% 10 = %d,  wrap(10, 10) = %d\n", (9 + 1) % n, wrap(10, n));
    return 0;
}
```

```
 7 / 2 = 3,   7 % 2 = 1
-7 / 2 = -3,  -7 % 2 = -1
 7 / -2 = -3,  7 % -2 = 1
left of 0:  (0 - 1) % 10 = -1,  wrap(-1, 10) = 9
right of 9: (9 + 1) % 10 = 0,  wrap(10, 10) = 0
```

Key facts:
- `-7 / 2` is `-3` (truncated toward zero), **not** `-4`.
- `-7 % 2` is `-1`, not `1`. The identity `(a / b) * b + a % b == a` always holds.
- So `(i - 1) % n` gives **−1** for `i = 0`. That's a classic bug in simulations with **periodic (wrap-around) boundaries**. Use a `wrap()` helper.

> 💡 Division and modulo are **slow**: tens of cycles on a CPU, and even more expensive on a GPU. When the divisor is a power of two, shifts and masks (section 3.5) do the same job in one cycle.

---

## 3.2 Ceiling Division: Sizing Parallel Work ⭐

You have `n` items and process them in groups of `b`. How many groups?

- `n / b` rounds **down**, so leftovers are dropped
- You need to round **up**: **`(n + b - 1) / b`**

Why it works: adding `b - 1` pushes any non-zero remainder over the next multiple of `b`, but a multiple of `b` stays put.

```cpp
// ceil_div.cpp
#include <cstdio>

int ceil_div(int n, int b) { return (n + b - 1) / b; }

int main() {
    const int block = 256;
    int sizes[] = {1, 255, 256, 257, 1000, 1'000'000};
    for (int n : sizes) {
        int blocks_floor = n / block;
        int blocks_ceil  = ceil_div(n, block);
        std::printf("n = %7d: n/256 = %4d (covers %7d)   ceil_div = %4d (covers %7d, %3d idle)\n",
                    n, blocks_floor, blocks_floor * block, blocks_ceil, blocks_ceil * block,
                    blocks_ceil * block - n);
    }
    return 0;
}
```

```
n =       1: n/256 =    0 (covers       0)   ceil_div =    1 (covers     256, 255 idle)
n =     255: n/256 =    0 (covers       0)   ceil_div =    1 (covers     256,   1 idle)
n =     256: n/256 =    1 (covers     256)   ceil_div =    1 (covers     256,   0 idle)
n =     257: n/256 =    1 (covers     256)   ceil_div =    2 (covers     512, 255 idle)
n =    1000: n/256 =    3 (covers     768)   ceil_div =    4 (covers    1024,  24 idle)
n = 1000000: n/256 = 3906 (covers  999936)   ceil_div = 3907 (covers 1000192, 192 idle)
```

Two lessons:
1. `n / 256` would **skip elements**. For `n = 255` it launches **zero** groups.
2. `ceil_div` creates a few **extra** workers. They must be told to do nothing, so you need a **bounds check**.

> 🎯 **This is the most common line in CUDA:**
> ```cpp
> int blocks = (n + threadsPerBlock - 1) / threadsPerBlock;
> kernel<<<blocks, threadsPerBlock>>>(d_data, n);
> // ... and inside the kernel:
> int i = blockIdx.x * blockDim.x + threadIdx.x;
> if (i < n) { /* work */ }      // idle threads skip the work
> ```

> ⚠️ `n + b - 1` can itself overflow when `n` is near `INT_MAX`. For `n > 0`, `1 + (n - 1) / b` gives the same answer without overflow.

---

## 3.3 Comparison, Logical Operators and Short-Circuiting

| Operator | Meaning |
|---|---|
| `== != < > <= >=` | Comparisons, which return `bool` |
| `&&` | Logical AND, **short-circuit**: if the left side is false, the right side is never evaluated |
| `\|\|` | Logical OR, **short-circuit**: if the left side is true, the right side is never evaluated |
| `!` | Logical NOT |

Short-circuiting is how you write **safe bounds checks**:

```cpp
if (i < n && data[i] > 0) { ... }   // ✅ data[i] is only read when i < n
if (data[i] > 0 && i < n) { ... }   // ❌ reads data[i] BEFORE checking: out-of-bounds
```

> Don't confuse `&&` (logical) with `&` (bitwise). `a & b` evaluates **both** sides and operates on bits.

---

## 3.4 Operator Precedence Traps

C++ has 17 precedence levels. You don't need to memorize them, just the dangerous ones:

```cpp
// precedence.cpp
#include <cstdio>

int main() {
    int x = 4;
    if (x & 1 == 0) std::printf("A: x is even\n");          // BUG: parsed as x & (1 == 0)
    else            std::printf("A: x is odd?!\n");
    if ((x & 1) == 0) std::printf("B: x is even\n");        // correct

    int a = 1 << 2 + 1;                                     // + binds tighter than <<
    std::printf("1 << 2 + 1 = %d   (1 << 3)\n", a);

    unsigned flags = 0b0100;
    unsigned mask  = 0b0100;
    bool set = flags & mask != 0;                            // BUG: flags & (mask != 0)
    std::printf("flags & mask != 0  -> %d   (flags & mask) != 0 -> %d\n", set, (flags & mask) != 0);
    return 0;
}
```

```
A: x is odd?!
B: x is even
1 << 2 + 1 = 8   (1 << 3)
flags & mask != 0  -> 0   (flags & mask) != 0 -> 1
```

`-Wall` warns about all three:
```
warning: suggest parentheses around comparison in operand of '&' [-Wparentheses]
warning: suggest parentheses around '+' inside '<<' [-Wparentheses]
```

**Simplified precedence (high → low):**

```
()  []  ->  .           postfix, call, index
++ -- ! ~ (unary -)     unary
* / %                   multiplicative
+ -                     additive
<< >>                   shift          ← lower than + and -
< <= > >=               relational
== !=                   equality
&                       bitwise AND    ← lower than ==  (the big trap)
^                       bitwise XOR
|                       bitwise OR
&&                      logical AND
||                      logical OR
?:  =  +=  ...          ternary, assignment
```

> 💡 **Rule:** Always parenthesize expressions that mix bitwise operators with anything else. Parentheses cost nothing.

---

## 3.5 Bitwise Operators ⭐

Bitwise operators work on each bit independently:

| Op | Name | Rule (per bit) |
|---|---|---|
| `a & b` | AND | 1 if **both** are 1 |
| `a \| b` | OR | 1 if **either** is 1 |
| `a ^ b` | XOR | 1 if they **differ** |
| `~a` | NOT | Flip every bit |
| `a << k` | Left shift | Move bits left by `k`, fill with 0. Same as × 2ᵏ. |
| `a >> k` | Right shift | Move bits right by `k`. Same as ÷ 2ᵏ (rounding down). |

```cpp
// bitops.cpp
#include <bitset>
#include <cstdint>
#include <cstdio>
#include <iostream>

using u8 = std::uint8_t;

void show(const char* label, unsigned v) {
    std::cout << label << std::bitset<8>(v) << "  (" << v << ")\n";
}

int main() {
    u8 a = 0b1100'1010, b = 0b1010'0110;
    show("a        = ", a);
    show("b        = ", b);
    show("a & b    = ", a & b);
    show("a | b    = ", a | b);
    show("a ^ b    = ", a ^ b);
    show("~a       = ", static_cast<u8>(~a));
    show("a << 2   = ", static_cast<u8>(a << 2));
    show("a >> 2   = ", a >> 2);

    std::cout << "\n-- single-bit operations on x --\n";
    u8 x = 0b0000'0000;
    x |=  (1u << 3);                show("set bit 3     ", x);
    x |=  (1u << 6);                show("set bit 6     ", x);
    x &= ~(1u << 3);                show("clear bit 3   ", x);
    x ^=  (1u << 0);                show("toggle bit 0  ", x);
    std::printf("test bit 6:   %d\n", (x >> 6) & 1u);
    std::printf("test bit 5:   %d\n", (x >> 5) & 1u);
    return 0;
}
```

```
a        = 11001010  (202)
b        = 10100110  (166)
a & b    = 10000010  (130)
a | b    = 11101110  (238)
a ^ b    = 01101100  (108)
~a       = 00110101  (53)
a << 2   = 00101000  (40)
a >> 2   = 00110010  (50)

-- single-bit operations on x --
set bit 3     00001000  (8)
set bit 6     01001000  (72)
clear bit 3   01000000  (64)
toggle bit 0  01000001  (65)
test bit 6:   1
test bit 5:   0
```

### The four single-bit operations

| Goal | Code | How it works |
|---|---|---|
| **Set** bit k | `x \|= (1u << k)` | OR with 1 forces it on |
| **Clear** bit k | `x &= ~(1u << k)` | AND with 0 forces it off |
| **Toggle** bit k | `x ^= (1u << k)` | XOR with 1 flips it |
| **Test** bit k | `(x >> k) & 1u` | Move it to position 0 and isolate it |

### Extracting and inserting bit fields

To read `width` bits starting at bit `pos`:

```cpp
unsigned field = (x >> pos) & ((1u << width) - 1);   // (1u << width) - 1 = 'width' ones
```

Example: packing a pixel's four 8-bit channels into one 32-bit integer.

```cpp
// rgba.cpp
#include <cstdint>
#include <cstdio>

using u8 = std::uint8_t;
using u32 = std::uint32_t;

u32 pack_rgba(u8 r, u8 g, u8 b, u8 a) {
    return (u32(r) << 24) | (u32(g) << 16) | (u32(b) << 8) | u32(a);
}

u8 get_r(u32 p) { return (p >> 24) & 0xFF; }
u8 get_g(u32 p) { return (p >> 16) & 0xFF; }
u8 get_b(u32 p) { return (p >>  8) & 0xFF; }
u8 get_a(u32 p) { return  p        & 0xFF; }

int main() {
    u32 px = pack_rgba(255, 128, 0, 200);          // orange, mostly opaque
    std::printf("packed = 0x%08X\n", px);
    std::printf("r=%u g=%u b=%u a=%u\n", get_r(px), get_g(px), get_b(px), get_a(px));

    // Convert to grayscale: gray = (77 r + 150 g + 29 b) >> 8   (weights sum to 256)
    u32 gray = (77u * get_r(px) + 150u * get_g(px) + 29u * get_b(px)) >> 8;
    std::printf("gray = %u\n", gray);
    return 0;
}
```

```
packed = 0xFF8000C8
r=255 g=128 b=0 a=200
gray = 151
```

Notice the grayscale trick: instead of `0.30*r + 0.59*g + 0.11*b` (floating point), use integer weights that add up to 256 and divide by 256 with `>> 8`. This "fixed-point" style is common in image kernels.

### Shift rules and traps

```cpp
// shifts.cpp
#include <cstdio>

int main() {
    int neg = -16;
    std::printf("-16 >> 2 = %d   (arithmetic shift keeps the sign)\n", neg >> 2);
    std::printf("-17 / 4  = %d,  -17 >> 2 = %d   (shift rounds down, division toward zero)\n", -17 / 4, -17 >> 2);
    unsigned u = 0x80000000u;
    std::printf("0x80000000u >> 4 = 0x%08X   (logical shift fills with 0)\n", u >> 4);
    std::printf("1u << 31 = %u\n", 1u << 31);
    volatile int s = 32;
    std::printf("1 << 32  = %d   (UB! shift >= width)\n", 1 << s);
    return 0;
}
```

With `-fsanitize=undefined`:
```
shifts.cpp:11:61: runtime error: shift exponent 32 is too large for 32-bit type 'int'
-16 >> 2 = -4   (arithmetic shift keeps the sign)
-17 / 4  = -4,  -17 >> 2 = -5   (shift rounds down, division toward zero)
0x80000000u >> 4 = 0x08000000   (logical shift fills with 0)
1u << 31 = 2147483648
1 << 32  = 1   (UB! shift >= width)
```

| Rule | Detail |
|---|---|
| Shifting by ≥ the type's width | **Undefined behavior**. On x86 the hardware uses only the low 5 bits, so `1 << 32` gives `1`. |
| Right-shifting a negative number | Arithmetic shift (sign bit copied). Guaranteed since C++20. |
| `x >> k` vs `x / 2ᵏ` | **Different for negative `x`**: shift rounds down, division rounds toward zero |
| Masks and flags | **Use unsigned types** (`1u << k`, `uint32_t`). This avoids sign surprises. |

---

## 3.6 Power-of-Two Tricks ⭐

Powers of two have exactly **one** bit set: `1, 2, 4, 8 … = 0001, 0010, 0100, 1000 …`. That enables fast tricks:

| Trick | Code | Example (x = 12 = `1100`) |
|---|---|---|
| Multiply by 2ᵏ | `x << k` | `12 << 1 = 24` |
| Divide by 2ᵏ (unsigned) | `x >> k` | `12 >> 2 = 3` |
| `x % n` when n = 2ᵏ | `x & (n - 1)` | `12 & 7 = 4` |
| Is x a power of 2? | `x && !(x & (x - 1))` | `1100 & 1011 = 1000` → no |
| Clear the lowest set bit | `x & (x - 1)` | `1100` → `1000` |
| Isolate the lowest set bit | `x & -x` | `1100` → `0100` |
| Round up to a multiple of n = 2ᵏ | `(x + n - 1) & ~(n - 1)` | n=8: `12` → `16` |

Why does `x & (x - 1)` clear the lowest set bit? Subtracting 1 flips the lowest set bit to 0 and all bits below it to 1:

```
x       = 1100
x - 1   = 1011
x & x-1 = 1000   ← lowest 1 is gone
```

Let's build and verify a small library:

```cpp
// bit_tricks.cpp   — compile with -std=c++20
#include <bit>
#include <cstdint>
#include <cstdio>

using u32 = std::uint32_t;

bool is_pow2(u32 x)        { return x != 0 && (x & (x - 1)) == 0; }
u32  clear_lowest(u32 x)   { return x & (x - 1); }
u32  lowest_bit(u32 x)     { return x & (~x + 1); }        // same as x & -x
u32  mod_pow2(u32 x, u32 n){ return x & (n - 1); }          // x % n when n is a power of 2

int popcount(u32 x) {                                      // count set bits
    int count = 0;
    while (x) { x = clear_lowest(x); ++count; }             // one iteration per set bit
    return count;
}

u32 next_pow2(u32 x) {                                     // smallest power of 2 >= x (x >= 1)
    x--;
    x |= x >> 1;  x |= x >> 2;  x |= x >> 4;  x |= x >> 8;  x |= x >> 16;
    return x + 1;
}

int main() {
    u32 tests[] = {1, 6, 12, 64, 100, 255, 1000};
    std::printf("%6s %7s %13s %11s %9s %10s %12s\n",
                "x", "pow2?", "clear_lowest", "lowest_bit", "popcount", "next_pow2", "x % 16");
    for (u32 x : tests) {
        std::printf("%6u %7s %13u %11u %9d %10u %12u\n",
                    x, is_pow2(x) ? "yes" : "no", clear_lowest(x), lowest_bit(x),
                    popcount(x), next_pow2(x), mod_pow2(x, 16));
    }

    // Verify against C++20 <bit> for every value up to 2^20
    for (u32 x = 1; x <= (1u << 20); ++x) {
        if (popcount(x) != std::popcount(x) || next_pow2(x) != std::bit_ceil(x) ||
            is_pow2(x) != std::has_single_bit(x)) {
            std::printf("MISMATCH at %u\n", x);
            return 1;
        }
    }
    std::printf("All checks passed against <bit>.\n");
    std::printf("countl_zero(1000) = %d, countr_zero(1000) = %d, bit_width(1000) = %d\n",
                std::countl_zero(1000u), std::countr_zero(1000u), std::bit_width(1000u));
    return 0;
}
```

```
     x   pow2?  clear_lowest  lowest_bit  popcount  next_pow2       x % 16
     1     yes             0           1         1          1            1
     6      no             4           2         2          8            6
    12      no             8           4         2         16           12
    64     yes             0          64         1         64            0
   100      no            96           4         3        128            4
   255      no           254           1         8        256           15
  1000      no           992           8         6       1024            8
All checks passed against <bit>.
countl_zero(1000) = 22, countr_zero(1000) = 3, bit_width(1000) = 10
```

**`next_pow2` explained:** the `x |= x >> k` steps copy the highest set bit into every lower position (`0100 0000` → `0111 1111`). Adding 1 then carries into the next power of two. The initial `x--` makes exact powers of two map to themselves.

### Standard library and compiler built-ins

| C++20 `<bit>` | GCC/Clang built-in | CUDA device intrinsic | Meaning |
|---|---|---|---|
| `std::popcount(x)` | `__builtin_popcount(x)` | `__popc(x)` | Number of 1 bits |
| `std::countl_zero(x)` | `__builtin_clz(x)` | `__clz(x)` | Leading zeros |
| `std::countr_zero(x)` | `__builtin_ctz(x)` | `__ffs(x) - 1` | Trailing zeros (`__ffs` = 1-based position of lowest set bit) |
| `std::bit_ceil(x)` | — | — | Next power of 2 |
| `std::has_single_bit(x)` | — | — | Is power of 2 |
| — | — | `__brev(x)` | Reverse bit order |

Each of these compiles to **a single instruction** on modern hardware. Prefer them over hand-written loops in real code. Writing them yourself once, as above, is how you understand them.

---

## 3.7 Control Flow

### Selection

```cpp
if (x > 0) { ... } else if (x < 0) { ... } else { ... }

int sign = (x > 0) ? 1 : (x < 0) ? -1 : 0;   // ternary: an expression, not a statement

switch (dtype) {                // works on integers and enums
    case 0:  bytes = 4; break;
    case 1:  bytes = 8; break;
    case 2:                     // fallthrough: case 2 and 3 share code
    case 3:  bytes = 2; break;
    default: bytes = 0; break;
}
```

> ⚠️ Forgetting `break` in a `switch` falls through to the next case. `-Wextra` (`-Wimplicit-fallthrough`) warns. Mark intentional fallthrough with `[[fallthrough]];`.

### Loops

```cpp
for (int i = 0; i < n; ++i) { ... }           // counted loop: the workhorse
for (float x : vec) { ... }                   // range-based for (C++11)
for (float& x : vec) { x *= 2.0f; }           // by reference to modify elements
while (cond) { ... }                          // test first
do { ... } while (cond);                      // body runs at least once
```

| Keyword | Effect |
|---|---|
| `break` | Exit the innermost loop (or `switch`) |
| `continue` | Skip to the next iteration |
| `return` | Exit the function |

### Loop patterns that recur in GPU programming

**1. Strided loop / grid-stride loop**: a fixed number of workers covers any amount of data.

```cpp
// grid_stride.cpp
#include <cstdio>

int main() {
    const int n = 20;               // elements to process
    const int total_threads = 8;    // pretend we launched only 8 threads
    int owner[n];

    for (int tid = 0; tid < total_threads; ++tid) {            // each "thread"...
        for (int i = tid; i < n; i += total_threads) {          // ...strides over the array
            owner[i] = tid;
        }
    }
    std::printf("element: ");
    for (int i = 0; i < n; ++i) std::printf("%3d", i);
    std::printf("\nthread:  ");
    for (int i = 0; i < n; ++i) std::printf("%3d", owner[i]);
    std::printf("\n");
    return 0;
}
```

```
element:   0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19
thread:    0  1  2  3  4  5  6  7  0  1  2  3  4  5  6  7  0  1  2  3
```

Neighboring threads touch **neighboring elements** in each round. On a GPU this gives **coalesced** memory access, which is why the grid-stride loop is the standard CUDA idiom.

**2. Halving loop / tree reduction**: shifts drive the pattern.

```cpp
// tree_reduce.cpp
#include <cstdio>

int main() {
    const int n = 16;                       // must be a power of 2
    int data[n];
    for (int i = 0; i < n; ++i) data[i] = i + 1;          // 1..16, sum = 136

    // Each pass: "thread" t adds element t + stride into element t
    for (int stride = n >> 1; stride > 0; stride >>= 1) {
        for (int t = 0; t < stride; ++t) {                  // on a GPU these run in parallel
            data[t] += data[t + stride];
        }
        std::printf("stride %2d: ", stride);
        for (int i = 0; i < stride; ++i) std::printf("%4d", data[i]);
        std::printf("\n");
    }
    std::printf("sum = %d\n", data[0]);
    return 0;
}
```

```
stride  8:   10  12  14  16  18  20  22  24
stride  4:   28  32  36  40
stride  2:   64  72
stride  1:  136
sum = 136
```

16 elements summed in **log₂(16) = 4 steps** instead of 15. Each step's inner loop is fully parallel. This is the exact structure of a CUDA shared-memory reduction.

---

## 3.8 Branches and Branch-Free Code

Modern CPUs **guess** which way a branch will go and start executing ahead. A wrong guess (**misprediction**) throws away ~15–20 cycles of work. Random data makes branches unpredictable.

```cpp
// branch.cpp
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

long long sum_branchy(const std::vector<int>& v) {
    long long sum = 0;
    for (int x : v) {
        if (x >= 128) sum += x;            // a real branch
    }
    return sum;
}

long long sum_branchless(const std::vector<int>& v) {
    long long sum = 0;
    for (int x : v) {
        int keep = -(x >= 128);            // all 1s (-1) if true, 0 if false
        sum += x & keep;                   // no branch: just arithmetic
    }
    return sum;
}

template <typename F>
double time_ms(F f, const std::vector<int>& v, long long& out) {
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 20; ++r) out = f(v);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / 20;
}

int main() {
    std::vector<int> data(10'000'000);
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, 255);
    for (int& x : data) x = dist(rng);

    long long r;
    std::printf("random data:  branchy %6.2f ms   branchless %6.2f ms\n",
                time_ms(sum_branchy, data, r), time_ms(sum_branchless, data, r));
    std::sort(data.begin(), data.end());
    std::printf("sorted data:  branchy %6.2f ms   branchless %6.2f ms\n",
                time_ms(sum_branchy, data, r), time_ms(sum_branchless, data, r));
    std::printf("(sum = %lld)\n", r);
    return 0;
}
```

(The `template` and the lambda-like function passing are covered in Chapters 16 and 18. For now, `time_ms` just times whichever function you give it.)

First, compile so the compiler keeps the branch as a real branch:

```bash
g++ -std=c++17 -O2 -fno-if-conversion -fno-if-conversion2 -fno-tree-vectorize branch.cpp -o branch && ./branch
```
```
random data:  branchy  40.75 ms   branchless   3.38 ms
sorted data:  branchy   3.66 ms   branchless   4.95 ms
```

**The same loop on the same numbers is 11× slower on random data**, purely because of mispredictions. After sorting, the branch becomes predictable (all "no", then all "yes") and the cost disappears.

Now compile normally with `-O3`:

```
random data:  branchy   2.87 ms   branchless   1.98 ms
sorted data:  branchy   2.76 ms   branchless   2.06 ms
```

The penalty vanished. The optimizer **removed the branch on its own** (using conditional-move and SIMD instructions). Takeaways:
- Unpredictable branches in hot loops are expensive.
- Compilers often remove simple branches for you. Check the assembly (or measure) before hand-optimizing.
- The branch-free trick `x & -(cond)` turns a condition into a mask: all 1s or all 0s.

### Common branch-free idioms

```cpp
int m   = (a < b) ? a : b;            // compilers turn simple ternaries into a select instruction
int abs_x = (x ^ (x >> 31)) - (x >> 31);   // branch-free abs for 32-bit int (x >> 31 is 0 or -1)
float r = cond * a + (1 - cond) * b;  // arithmetic select (cond is 0 or 1)
```

> 🎯 **GPU branches are a different problem.** A GPU runs threads in groups of 32 (a **warp**) that share one instruction stream. If threads in a warp take different branches (**warp divergence**), the warp runs **both** paths one after another, with some threads switched off each time. You'll learn to arrange data and conditions so all 32 threads in a warp go the same way. Branch-free thinking from this section carries over directly.

---

## 3.9 CUDA Connection

| Chapter 3 concept | CUDA usage |
|---|---|
| Ceiling division | `blocks = (n + threads - 1) / threads` for every kernel launch |
| Bounds check with `&&` | `if (i < n && ...)` guards the extra threads |
| `>> 5` and `& 31` | `warpId = threadIdx.x >> 5; lane = threadIdx.x & 31;` (warp size is 32) |
| Bit masks | Warp functions take a 32-bit mask of participating lanes: `__shfl_sync(0xffffffff, v, src)` |
| `popcount` / `clz` / `ffs` | `__popc`, `__clz`, `__ffs`, `__brev` device intrinsics |
| Vote functions | `__ballot_sync(mask, pred)` returns a 32-bit integer with one bit per lane |
| Halving loops | `for (int s = blockDim.x / 2; s > 0; s >>= 1)` in reductions |
| Power-of-two sizes | Block sizes like 128, 256, 512 make `%` and `/` into `&` and `>>` |
| Grid-stride loop | `for (int i = idx; i < n; i += blockDim.x * gridDim.x)` |
| Packed bit fields | Packed pixels, bitsets, flags in compact GPU data structures |
| Branches | Warp divergence. The compiler uses **predication** (an instruction runs but its result is discarded for some lanes), which is the GPU version of branch-free code. |
| `#pragma unroll` | Unrolls loops with known trip counts (Chapter 9) |

Here's warp/lane math on the CPU:

```cpp
// warp_lane.cpp
#include <cstdio>

int main() {
    const int block_dim = 128;
    const int warp_size = 32;
    int sample_tids[] = {0, 1, 31, 32, 33, 63, 64, 100, 127};
    std::printf("%5s %10s %10s %10s %10s\n", "tid", "tid/32", "tid>>5", "tid%32", "tid&31");
    for (int tid : sample_tids) {
        std::printf("%5d %10d %10d %10d %10d\n",
                    tid, tid / warp_size, tid >> 5, tid % warp_size, tid & (warp_size - 1));
    }
    std::printf("warps per block = %d\n", block_dim / warp_size);
    return 0;
}
```

```
  tid     tid/32     tid>>5     tid%32     tid&31
    0          0          0          0          0
    1          0          0          1          1
   31          0          0         31         31
   32          1          1          0          0
   33          1          1          1          1
   63          1          1         31         31
   64          2          2          0          0
  100          3          3          4          4
  127          3          3         31         31
warps per block = 4
```

And a sneak peek at the real thing, combining ceiling division, the bounds check, the grid-stride loop, the halving loop and warp masks:

```cpp
__global__ void sum_kernel(const float* in, float* out, int n) {
    float local = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        local += in[i];                                         // grid-stride loop

    for (int offset = 16; offset > 0; offset >>= 1)             // halving loop
        local += __shfl_down_sync(0xffffffff, local, offset);   // full-warp mask

    if ((threadIdx.x & 31) == 0) atomicAdd(out, local);         // lane 0 of each warp
}
```

---

## Hands-On Labs

```bash
mkdir -p ~/cpp-for-cuda/ch03 && cd ~/cpp-for-cuda/ch03
```

### Lab 1 — Division, Modulo and Wrap-Around

1. Run `divmod.cpp`. Before running, predict `-7 / 2`, `-7 % 2` and `7 % -2`.
2. Write a 1D periodic stencil: for an array of 10 values, compute `out[i] = in[left] + in[i] + in[right]`, where `left` and `right` wrap around. Use your `wrap()` function. Verify that `out[0]` uses `in[9]`.
3. Optimize `wrap()` for when `n` is a power of 2 using `&`. Does `(-1) & (16 - 1)` give 15? Why does this work for negative numbers in two's complement?

### Lab 2 — A Grid Size Calculator

Write `grid_calc.cpp` that reads `n` and `block_size` from the command line (`argv`, see Chapter 4) and prints:
- the number of blocks, using ceiling division
- total threads launched
- idle threads, and the % of wasted threads
- warps per block, and total warps

Test it with `n = 1, 1000, 1'000'000, 2'147'483'647` and block sizes 128, 256, 1024. Then use the overflow-safe form `1 + (n - 1) / b` and compare at `n = 2'147'483'647`.

### Lab 3 — Your Bit Utilities Library

1. Type in `bit_tricks.cpp` and run it with `-std=c++20`.
2. Add and test (against `<bit>` or a slow loop):
   - `int count_trailing_zeros(u32 x)`
   - `int log2_floor(u32 x)` (position of the highest set bit)
   - `u32 round_up(u32 x, u32 n)` for power-of-2 `n`
   - `u32 reverse_bits(u32 x)` (compare with a loop that builds the result bit by bit)
3. Benchmark your loop-based `popcount` against `std::popcount` over 100M values. Look at the assembly for `std::popcount` with `-O2 -march=native` and find the `popcnt` instruction.

### Lab 4 — Bit Flags

Build a tiny "kernel options" system with flags:

```cpp
enum : unsigned {
    OPT_FAST_MATH   = 1u << 0,
    OPT_DEBUG       = 1u << 1,
    OPT_USE_SHARED  = 1u << 2,
    OPT_DOUBLE      = 1u << 3,
};
```

Write `void print_options(unsigned opts)` that prints the name of every enabled flag. Then enable fast math and shared memory with `|`, disable shared memory with `& ~`, toggle debug with `^`, and print after each step.

### Lab 5 — Pixel Packing

1. Run `rgba.cpp`.
2. Write `u32 invert(u32 px)` that inverts R, G and B (`255 - c`) but keeps alpha. Bonus: do it with a single XOR.
3. Fill an array of 1M packed pixels with random colors, convert all to grayscale using the fixed-point formula, and also with `float` weights `0.299, 0.587, 0.114`. What's the largest difference between the two methods?

### Lab 6 — Tree Reduction and Grid-Stride by Hand

1. Run `tree_reduce.cpp` and `grid_stride.cpp`.
2. Change the tree reduction to work for **any** `n`, not just powers of 2. Hint: start with `stride = std::bit_ceil(n) / 2` and only add when `t + stride < n`.
3. Change it to compute the **maximum** instead of the sum.
4. Combine both: 8 "threads" each sum a slice of a 1,000-element array with a grid-stride loop into `partial[8]`, then tree-reduce `partial`. Check the result against a simple loop.

### Lab 7 — Branch Misprediction

1. Run `branch.cpp` with the `-fno-if-conversion` flags, then with plain `-O3`. Record the four numbers each time.
2. Look at the `-O3` assembly of `sum_branchy` (`-S`). Can you find a `cmov` or vector instruction instead of a jump?
3. Change the condition to `x % 7 == 0`. Does the compiler still remove the branch?

---

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| `(i - 1) % n` with `i = 0` | Negative index | Use a `wrap()` helper |
| `n / b` for group count | Dropped elements, zero blocks for small `n` | `(n + b - 1) / b` |
| No bounds check after ceil-div | Out-of-bounds writes | `if (i < n)` |
| `x & 1 == 0` | Always false | `(x & 1) == 0`. Use `-Wall`. |
| `1 << 31` on `int`, shifts ≥ 32 | UB, wrong masks | `1u << k`, keep `k < 32` |
| `x >> 1` as "divide by 2" for negatives | Rounds the wrong way | Use `/` for signed values, or be deliberate |
| Signed types for bit masks | Sign extension surprises | `unsigned` / `uint32_t` |
| Missing `break` in `switch` | Wrong case runs | `-Wextra`, `[[fallthrough]]` |
| Hand-optimizing branches without measuring | Wasted effort | Check the assembly and benchmark |

---

## Exercises

**Easy**
1. Using only bitwise operators, write `bool is_odd(int x)` and `int times_8(int x)`.
2. Write `bool same_sign(int a, int b)` using XOR, without comparisons (hint: look at the sign bit of `a ^ b`).
3. Print the binary representation of an `unsigned` without `std::bitset`, using a loop with `>>` and `& 1`.

**Medium**
4. Swap two integers using XOR only (`a ^= b; b ^= a; a ^= b;`). Explain why it works. Why does it fail if `a` and `b` are the **same variable** (e.g., `swap(&x, &x)`)?
5. Write `int ceil_log2(u32 x)`: the number of halving steps a tree reduction of `x` elements needs.
6. Given a 32-bit "warp ballot" mask, write functions: how many lanes are active, the index of the first active lane, and whether lane `k` is active. Test with `0x0000F0F0`.

**Challenging**
7. Implement `popcount` without a loop using the "SWAR" method (add bits in pairs, then nibbles, then bytes: `x - ((x >> 1) & 0x55555555)` …). Verify against `std::popcount` for all values up to 2²⁴.
8. Implement **Morton (Z-order) encoding**: interleave the bits of a 16-bit `x` and a 16-bit `y` into one 32-bit code. Print the order in which a 4×4 grid is visited. (GPUs use Z-order layouts for textures to improve cache locality.)

---

## Quiz

1. What is `-9 / 4` in C++? What is `-9 % 4`?
2. How many blocks of 256 threads cover `n = 1000` elements? Write the formula.
3. Why does every CUDA kernel need `if (i < n)` after a ceil-div launch?
4. What does `x & 1 == 0` actually compute?
5. Write expressions to set, clear, toggle and test bit `k` of `x`.
6. What does `x & (x - 1)` do? How do you use it to test for a power of two?
7. How do you compute `x % 64` with a bitwise operation, for unsigned `x`?
8. For `tid = 100`, what are the warp ID and lane ID (warp size 32)? Write both using shifts and masks.
9. What is undefined about `1 << 32` for a 32-bit `int`?
10. Why was the branchy sum 11× slower on random data than on sorted data?
11. What is warp divergence?
12. How many steps does a tree reduction of 1,024 elements take?

<details>
<summary><b>Answers</b></summary>

1. `-2` (truncates toward zero). `-1`.
2. 4. `(n + b - 1) / b = (1000 + 255) / 256 = 4`.
3. Ceil-div launches more threads than elements (here, 1024 for 1000). The extra threads must skip the work, or they write out of bounds.
4. `x & (1 == 0)`, which is `x & 0`, which is always `0`, because `==` binds tighter than `&`.
5. Set: `x |= 1u << k`. Clear: `x &= ~(1u << k)`. Toggle: `x ^= 1u << k`. Test: `(x >> k) & 1u`.
6. It clears the lowest set bit. `x` is a power of two if `x != 0 && (x & (x - 1)) == 0`.
7. `x & 63`.
8. Warp `100 >> 5 = 3`, lane `100 & 31 = 4`.
9. Shifting by an amount ≥ the bit width of the (promoted) left operand is undefined behavior.
10. On random data the CPU's branch predictor guesses wrong about half the time, and each miss costs ~15–20 cycles. On sorted data the branch is almost perfectly predictable.
11. When threads in the same 32-thread warp take different paths at a branch, the warp must execute each path in turn with the non-participating threads masked off. This wastes throughput.
12. log₂(1024) = 10.

</details>

---

## Cheat Sheet

```cpp
// ── Integer division ─────────────────────────────────────────
-7 / 2 == -3;  -7 % 2 == -1;            // truncation toward zero
int wrap(int a, int n) { int r = a % n; return r < 0 ? r + n : r; }
int blocks = (n + b - 1) / b;           // ceiling division
int blocks = 1 + (n - 1) / b;           // overflow-safe (n > 0)

// ── Single bits (use unsigned) ──────────────────────────────
x |=  (1u << k);      // set
x &= ~(1u << k);      // clear
x ^=  (1u << k);      // toggle
(x >> k) & 1u;        // test
(x >> pos) & ((1u << width) - 1);   // extract a field

// ── Powers of two ───────────────────────────────────────────
x << k  == x * 2^k        x >> k == x / 2^k  (unsigned)
x & (n - 1) == x % n      (n = 2^k)
x && !(x & (x - 1))       // is power of 2
x & (x - 1)               // clear lowest set bit
x & -x                    // isolate lowest set bit
(x + n - 1) & ~(n - 1)    // round up to a multiple of n

// ── C++20 <bit> ─────────────────────────────────────────────
std::popcount  std::countl_zero  std::countr_zero  std::bit_ceil  std::has_single_bit  std::bit_width

// ── Loop patterns ───────────────────────────────────────────
for (int i = tid; i < n; i += nthreads)      // grid-stride
for (int s = n / 2; s > 0; s >>= 1)          // tree reduction
if (i < n && a[i] > 0)                       // short-circuit bounds check

// ── Precedence: parenthesize! ───────────────────────────────
(x & mask) == 0        (1u << (k + 1))
```

| CUDA | Meaning |
|---|---|
| `threadIdx.x >> 5`, `threadIdx.x & 31` | Warp ID, lane ID |
| `0xffffffff` | Full-warp mask |
| `__popc`, `__clz`, `__ffs`, `__brev` | Bit intrinsics |
| `__ballot_sync(mask, pred)` | One bit per lane |
| Warp divergence | Threads in a warp taking different branches |

---

**Next:** Chapter 4 — Functions
