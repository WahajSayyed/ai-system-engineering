# Chapter 24 — Floating-Point Numerics for Parallel Code

> **Part 3 — Parallel Thinking and Performance on the CPU** · Prerequisites: Chapters 1–23 · Estimated time: 7–8 hours

Chapter 23 ended with a warning: the same sum, added in a different order, gave a different answer. This chapter explains *why*, measures *how much*, and teaches the tools every CUDA programmer needs to answer the question "is my kernel correct?" when the honest answer is **"it is not bit-for-bit equal to the CPU, and that is expected."** The skill you take away is not avoiding floating-point error (you cannot) but **measuring it, bounding it, reproducing it, and judging it with the right tolerance.**

---

## Learning Objectives

After this chapter you can:

- Read a `float` as **sign, exponent and mantissa** bits, and explain **epsilon**, the **ULP** (unit in the last place), and why `0.1f` is not `0.1`.
- Show that floating-point addition is **not associative**, and explain **absorption** and **catastrophic cancellation** with working examples.
- **Sum 10 million floats** in sequential, reversed, sorted, shuffled, pairwise, Kahan and "N-thread" order, and read the error and cost of each.
- Explain why a **parallel reduction** changes with the thread count and with scheduling, and design a **bit-reproducible** one.
- Explain **fused multiply-add (FMA)** and what `-ffp-contract` and **`-ffast-math`** really change, and why `--use_fast_math` in `nvcc` deserves caution.
- Handle **NaN, infinity, −0 and denormals**, including their cost.
- Explain **fp16 / bfloat16** limits and the rule **"accumulate in float."**
- Compare results with **absolute, relative and ULP error**, choose a tolerance, and write a **`verify(cpu, gpu, n, tol)`** helper.

All programs were compiled with `g++ 13.3` (`-std=c++17`; `fp_basics.cpp` and the half-precision demo use `-std=c++20`/the `_Float16` extension) and run on the same 2-vCPU Intel Xeon VM as before. **Floating-point results are deterministic for a given compiler, flags and CPU, so the numeric outputs below (errors, sums) are what you should see if you use the same flags; yours may differ in the last digits on other compilers or CPUs. Timings are noisy; only large ratios mean anything.** Every program was also run under ASan and UBSan (and the threaded one under ThreadSanitizer) with no reports.

---

## 24.1 Why this matters for CUDA

When you validate a kernel you will compare its output against a CPU reference and see something like `max error = 3.1e-5`. Is that a bug or not? Without this chapter you cannot tell. Three facts frame everything:

1. **A GPU does not add numbers in the same order as your CPU loop** (Chapter 23: tree reductions, per-block partials, atomics). Different order means different rounding.
2. **`nvcc` fuses multiply-adds by default**, so even a plain `a*b + c` is computed with one rounding on the GPU and (depending on flags) two on the CPU.
3. **Fast math flags and intrinsics** (`--use_fast_math`, `__expf`, `__fdividef`) trade accuracy for speed on purpose.

So *"GPU result equals CPU result exactly"* is the wrong test almost every time. The right test is **"within a tolerance that I can justify."** By the end you can justify one.

---

## 24.2 What a float is

```cpp
// fp_basics.cpp — what a float IS: sign / exponent / mantissa bits, spacing (ulp), and why 0.1 is not 0.1.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>

void show_bits(float f) {
    std::uint32_t b = std::bit_cast<std::uint32_t>(f);         // C++20: read the bits without undefined behavior
    std::printf("%14.9g  sign=%u exponent=%3u (unbiased %4d) mantissa=0x%06X   bits=", static_cast<double>(f),
                b >> 31, (b >> 23) & 0xFF, static_cast<int>((b >> 23) & 0xFF) - 127, b & 0x7FFFFF);
    for (int i = 31; i >= 0; --i) { std::printf("%u", (b >> i) & 1u); if (i == 31 || i == 23) std::printf(" "); }
    std::printf("\n");
}

int main() {
    std::printf("float layout: 1 sign bit | 8 exponent bits | 23 mantissa bits\n\n");
    for (float f : {1.0f, 2.0f, 0.5f, -1.0f, 0.1f, 3.0f, 16777216.0f, 0.0f})
        show_bits(f);

    std::printf("\nfloat   : epsilon = %g, max = %g, min normal = %g, min denormal = %g, digits = %d\n",
                static_cast<double>(std::numeric_limits<float>::epsilon()), static_cast<double>(std::numeric_limits<float>::max()),
                static_cast<double>(std::numeric_limits<float>::min()), static_cast<double>(std::numeric_limits<float>::denorm_min()),
                std::numeric_limits<float>::digits);
    std::printf("double  : epsilon = %g, max = %g, min normal = %g, digits = %d\n",
                std::numeric_limits<double>::epsilon(), std::numeric_limits<double>::max(),
                std::numeric_limits<double>::min(), std::numeric_limits<double>::digits);

    // 0.1 is stored as the nearest representable value, which is not 0.1
    std::printf("\n0.1f printed with 20 digits : %.20f\n", static_cast<double>(0.1f));
    std::printf("0.1  printed with 20 digits : %.20f\n", 0.1);
    std::printf("0.1f + 0.2f == 0.3f ?  %s     (0.1f+0.2f = %.10f, 0.3f = %.10f)\n",
                (0.1f + 0.2f == 0.3f) ? "yes" : "no", static_cast<double>(0.1f + 0.2f), static_cast<double>(0.3f));
    std::printf("0.1  + 0.2  == 0.3  ?  %s     (0.1+0.2   = %.17f, 0.3  = %.17f)\n",
                (0.1 + 0.2 == 0.3) ? "yes" : "no", 0.1 + 0.2, 0.3);

    // spacing between neighbouring floats (the ulp) grows with the magnitude
    std::printf("\nspacing to the next float (1 ulp):\n");
    for (float x : {1.0f, 1024.0f, 1.0e6f, 16777216.0f, 1.0e9f}) {
        float next = std::nextafterf(x, std::numeric_limits<float>::infinity());
        std::printf("  at %-12g  next float is %-14.9g  ulp = %g\n", static_cast<double>(x), static_cast<double>(next), static_cast<double>(next - x));
    }

    // above 2^24 a float cannot count by ones
    float big = 16777216.0f;                                   // 2^24
    std::printf("\n16777216.0f + 1.0f = %.1f   (the +1 vanished: ulp at 2^24 is 2)\n", static_cast<double>(big + 1.0f));
    std::printf("16777216.0f + 2.0f = %.1f\n", static_cast<double>(big + 2.0f));
    float counter = 0.0f;
    long steps = 0;
    while (counter + 1.0f != counter) { counter += 1.0f; ++steps; }
    std::printf("counting up by 1.0f from 0 gets stuck at %.0f after %ld steps\n", static_cast<double>(counter), steps);
    return 0;
}
```

Compile with `g++ -std=c++20` (it uses `std::bit_cast`). Output:

```
float layout: 1 sign bit | 8 exponent bits | 23 mantissa bits

             1  sign=0 exponent=127 (unbiased    0) mantissa=0x000000   bits=0 01111111 00000000000000000000000
             2  sign=0 exponent=128 (unbiased    1) mantissa=0x000000   bits=0 10000000 00000000000000000000000
           0.5  sign=0 exponent=126 (unbiased   -1) mantissa=0x000000   bits=0 01111110 00000000000000000000000
            -1  sign=1 exponent=127 (unbiased    0) mantissa=0x000000   bits=1 01111111 00000000000000000000000
   0.100000001  sign=0 exponent=123 (unbiased   -4) mantissa=0x4CCCCD   bits=0 01111011 10011001100110011001101
             3  sign=0 exponent=128 (unbiased    1) mantissa=0x400000   bits=0 10000000 10000000000000000000000
      16777216  sign=0 exponent=151 (unbiased   24) mantissa=0x000000   bits=0 10010111 00000000000000000000000
             0  sign=0 exponent=  0 (unbiased -127) mantissa=0x000000   bits=0 00000000 00000000000000000000000

float   : epsilon = 1.19209e-07, max = 3.40282e+38, min normal = 1.17549e-38, min denormal = 1.4013e-45, digits = 24
double  : epsilon = 2.22045e-16, max = 1.79769e+308, min normal = 2.22507e-308, digits = 53

0.1f printed with 20 digits : 0.10000000149011611938
0.1  printed with 20 digits : 0.10000000000000000555
0.1f + 0.2f == 0.3f ?  yes     (0.1f+0.2f = 0.3000000119, 0.3f = 0.3000000119)
0.1  + 0.2  == 0.3  ?  no     (0.1+0.2   = 0.30000000000000004, 0.3  = 0.29999999999999999)

spacing to the next float (1 ulp):
  at 1             next float is 1.00000012      ulp = 1.19209e-07
  at 1024          next float is 1024.00012      ulp = 0.00012207
  at 1e+06         next float is 1000000.06      ulp = 0.0625
  at 1.67772e+07   next float is 16777218        ulp = 2
  at 1e+09         next float is 1.00000006e+09  ulp = 64

16777216.0f + 1.0f = 16777216.0   (the +1 vanished: ulp at 2^24 is 2)
16777216.0f + 2.0f = 16777218.0
counting up by 1.0f from 0 gets stuck at 16777216 after 16777216 steps
```

### The format

A normal `float` is `(-1)^sign × 1.mantissa × 2^(exponent − 127)`: **1 sign bit, 8 exponent bits, 23 mantissa bits**, with an implicit leading 1, so **24 significant bits** (about 7 decimal digits). A `double` has 11 exponent bits and 52 mantissa bits: 53 significant bits, about 16 digits.

Look at the table: `2.0` differs from `1.0` only in the exponent field; `3.0 = 1.1₂ × 2¹` has the top mantissa bit set; `0` is all zero bits.

### Three consequences you must internalize

1. **Most decimal fractions are not representable.** `0.1f` is stored as `0.100000001490116…` and `0.1` as `0.1000000000000000055…`. Nothing is wrong: `0.1` simply has no finite binary expansion, like 1/3 in decimal.
2. **A surprise in the other direction:** in `float`, `0.1f + 0.2f == 0.3f` is **true** (the rounding errors happen to cancel), while in `double`, `0.1 + 0.2 == 0.3` is **false**. Equality of floating-point results is *not* a property you can reason about by "it should be exactly 0.3." **Never compare computed floats with `==`** (Section 24.9).
3. **The spacing between neighbouring floats grows with the magnitude.** The gap (the **ULP**) is `1.19e-7` near 1, `0.0625` near a million, **2** near 16.7 million, and **64** near a billion. Machine **epsilon** (`1.19e-7` for float, `2.22e-16` for double) is the ULP at 1.0: the **relative** precision is roughly constant (about 6 × 10⁻⁸ per rounding in float), but the **absolute** precision gets worse as numbers grow.

The last two lines of the output make this concrete: **a `float` cannot count past 16 777 216.** At that size `x + 1.0f` rounds back to `x`. A loop that counts events in a `float` freezes silently after 16.7 million events. (Use an integer for counts.)

### Rounding

Every `+ - * /` and `sqrt` is **correctly rounded**: the result is the representable number nearest to the exact result (ties go to the even mantissa). So each operation has a **relative error of at most `u = 2^-24 ≈ 6 × 10⁻⁸`** in float. Individual operations are very accurate; the trouble is how those tiny errors *accumulate* and *interact*.

> 🎯 **CUDA alert.** CUDA's `float` and `double` are the same IEEE-754 formats, with the same epsilon and ULPs. The standard `+ - * /` and `sqrtf` on a GPU are also correctly rounded by default (`-prec-div=true -prec-sqrt=true`); what differs is the **order** and **fusing** of operations, below.

---

## 24.3 Non-associativity, absorption and cancellation

```cpp
// non_assoc.cpp — floating-point addition is NOT associative; plus absorption and catastrophic cancellation.
#include <cmath>
#include <cstdio>
#include <initializer_list>

int main() {
    // ---- 1. (a + b) + c  versus  a + (b + c) ----
    float a = 1.0e8f, b = -1.0e8f, c = 1.0f;
    float left  = (a + b) + c;          // (1e8 - 1e8) + 1  = 1
    float right = a + (b + c);          // b + c rounds back to -1e8, so 1e8 - 1e8 = 0
    std::printf("a = 1e8, b = -1e8, c = 1\n");
    std::printf("  (a + b) + c = %g\n  a + (b + c) = %g     <- different answers from the same three numbers\n\n",
                static_cast<double>(left), static_cast<double>(right));

    // ---- 2. same four numbers, different grouping ----
    float x[4] = {1.0f, 3.0e-8f, 3.0e-8f, 3.0e-8f};              // half an ulp of 1.0f is about 5.96e-8
    float seq   = ((x[0] + x[1]) + x[2]) + x[3];                   // each 3e-8 is smaller than half an ulp: absorbed
    float pair  = (x[0] + x[1]) + (x[2] + x[3]);                   // 3e-8 + 3e-8 = 6e-8 survives
    float rev   = ((x[3] + x[2]) + x[1]) + x[0];                   // small ones first: 9e-8 survives
    std::printf("1.0f + 3e-8f + 3e-8f + 3e-8f   (true sum 1.00000009)\n  sequential ((a+b)+c)+d : %.9g\n  pairwise (a+b)+(c+d)   : %.9g\n  small-to-large (reversed): %.9g\n\n",
                static_cast<double>(seq), static_cast<double>(pair), static_cast<double>(rev));

    // ---- 3. absorption: a small number added to a huge one disappears ----
    float big = 1.0e8f;
    std::printf("absorption: 1e8f + 1.0f == 1e8f ?  %s\n", (big + 1.0f == big) ? "yes (the 1.0 was lost)" : "no");
    float s = big;
    for (int i = 0; i < 100; ++i) s += 1.0f;                       // add 1.0 one hundred times, one at a time
    float t = 0.0f;
    for (int i = 0; i < 100; ++i) t += 1.0f;                       // add the 100 ones together first...
    t += big;                                                      // ...then add the total
    std::printf("  1e8f then +1.0f x100 one at a time : %.1f\n  100 ones summed first, then + 1e8f : %.1f   (true answer 100000100; floats near 1e8 are 8 apart)\n\n",
                static_cast<double>(s), static_cast<double>(t));

    // ---- 4. catastrophic cancellation ----
    // f(x) = (1 - cos(x)) / x^2   -> 0.5 as x -> 0
    std::printf("catastrophic cancellation: f(x) = (1 - cos x) / x^2, true limit 0.5\n");
    std::printf("  %-8s %-18s %-18s %s\n", "x", "float naive", "double naive", "float, stable form 2*sin^2(x/2)/x^2");
    for (float xv : {1.0f, 0.1f, 0.01f, 0.001f, 0.0001f}) {
        float fn = (1.0f - std::cos(xv)) / (xv * xv);
        double xd = static_cast<double>(xv);
        double dn = (1.0 - std::cos(xd)) / (xd * xd);
        float sh = std::sin(xv / 2.0f);
        float fs = 2.0f * sh * sh / (xv * xv);
        std::printf("  %-8g %-18.9g %-18.12g %.9g\n", static_cast<double>(xv), static_cast<double>(fn), dn, static_cast<double>(fs));
    }

    // ---- 5. the quadratic formula: subtracting nearly equal numbers ----
    // x^2 - 1e4 x + 1 = 0   small root is about 1.0000000100000002e-4
    float B = 1.0e4f;
    float disc = std::sqrt(B * B - 4.0f);
    float naive_small  = (B - disc) / 2.0f;                        // B and disc are nearly equal: cancellation
    float stable_small = 2.0f / (B + disc);                       // algebraically identical, no subtraction
    double Bd = 1.0e4, discd = std::sqrt(Bd * Bd - 4.0);
    double truth = 2.0 / (Bd + discd);
    std::printf("\nsmall root of x^2 - 10000x + 1:\n  float naive (B - sqrt(D))/2 : %.9g\n  float stable 2/(B + sqrt(D)) : %.9g\n  double reference              : %.9g\n",
                static_cast<double>(naive_small), static_cast<double>(stable_small), truth);
    return 0;
}
```

Output:

```
a = 1e8, b = -1e8, c = 1
  (a + b) + c = 1
  a + (b + c) = 0     <- different answers from the same three numbers

1.0f + 3e-8f + 3e-8f + 3e-8f   (true sum 1.00000009)
  sequential ((a+b)+c)+d : 1
  pairwise (a+b)+(c+d)   : 1.00000012
  small-to-large (reversed): 1.00000012

absorption: 1e8f + 1.0f == 1e8f ?  yes (the 1.0 was lost)
  1e8f then +1.0f x100 one at a time : 100000000.0
  100 ones summed first, then + 1e8f : 100000096.0   (true answer 100000100; floats near 1e8 are 8 apart)

catastrophic cancellation: f(x) = (1 - cos x) / x^2, true limit 0.5
  x        float naive        double naive       float, stable form 2*sin^2(x/2)/x^2
  1        0.459697723        0.459697694132     0.459697723
  0.1      0.499582261        0.499583472185     0.499583423
  0.01     0.50008297         0.499995833348     0.499995828
  0.001    0.476837099        0.499999958346     0.5
  0.0001   0                  0.500000000019     0.5

small root of x^2 - 10000x + 1:
  float naive (B - sqrt(D))/2 : 0
  float stable 2/(B + sqrt(D)) : 9.99999975e-05
  double reference              : 0.000100000001
```

### Addition is not associative

`(a + b) + c` and `a + (b + c)` are **different computations** with different intermediate roundings. With `a = 1e8`, `b = −1e8`, `c = 1`:

- `(a + b) + c`: `1e8 − 1e8 = 0` exactly, then `+ 1` gives `1`.
- `a + (b + c)`: `b + c = −99999999` is not representable (floats near 1e8 are 8 apart), so it rounds to `−1e8`; then `1e8 − 1e8 = 0`. **The `1` is gone.**

The second block adds `1.0f` and three copies of `3e-8f` (half an ulp of 1.0f is about `5.96e-8`, so a lone `3e-8` is too small to survive): added **one at a time** onto the 1.0 each is absorbed and the answer stays `1`; added **small ones first** the three `3e-8`s combine to `9e-8`, which survives and gives `1.00000012`. **Same numbers, different order, different answer.** This is the single fact behind every "my GPU sum disagrees with my CPU sum."

### Absorption

Adding a small number to a large one can do *nothing*: `1e8f + 1.0f == 1e8f`. Adding 100 ones one by one onto `1e8f` leaves `1e8f` untouched (`100000000.0`), whereas summing the ones first and then adding gives `100000096` (the nearest floats to the true `100000100` are 8 apart: 100000096 and 100000104). **Add numbers of similar size together; add small ones to each other first.** That one sentence is the entire idea behind pairwise summation.

### Catastrophic cancellation

Subtracting two nearly equal numbers cancels the leading digits that were *correct* and leaves the digits that were *rounding noise*, which then dominate.

- `(1 − cos x) / x²` approaches `0.5`. At `x = 0.0001` the float result is **0**, and even at `0.001` it is `0.4768` (wrong in the second digit), because `cos x` is within one ulp of 1 and the subtraction wipes it out. Even `double` loses digits at small `x` (the `x = 0.01` row is already off in the sixth digit). The algebraically identical `2·sin²(x/2) / x²` has no subtraction and is correct to full precision at every `x`.
- The small root of `x² − 10000x + 1` computed the textbook way `(B − √D)/2` is `0` in float (true value `1.0000000e-4`): total loss. The rearranged `2 / (B + √D)` gives `9.99999975e-05` (correct to float precision).

**Rule: before a subtraction of similar values, ask whether you can rewrite the formula to avoid it.**

> 🎯 **CUDA alert.** Cancellation is why variance should not be computed as `E[x²] − E[x]²` in float on a GPU (a classic bug in hand-written normalization kernels). Use a two-pass formula or Welford's algorithm, and accumulate in `float` or `double`, never in half precision.

---

## 24.4 Lab part 1 — summing 10 million floats in many orders

The lab from the curriculum: sum the same 10 million `float`s in **sequential, reversed, sorted, shuffled, pairwise, Kahan** and **"N-thread chunk"** order, and compare each to a high-precision reference.

```cpp
// summation.cpp — summing 10 million floats in many orders: how big is the error, and does the order matter?
//   Build WITHOUT -ffast-math (it would "optimize away" Kahan's compensation).  g++ -std=c++17 -O2 -pthread
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

// ---------- summation algorithms ----------
float sum_sequential(const float* v, std::size_t n) { float s = 0; for (std::size_t i = 0; i < n; ++i) s += v[i]; return s; }
float sum_reversed(const float* v, std::size_t n)   { float s = 0; for (std::size_t i = n; i-- > 0;) s += v[i]; return s; }

// pairwise: split in halves, sum each, add; small pieces done with a plain loop
float sum_pairwise(const float* v, std::size_t n) {
    if (n <= 128) { float s = 0; for (std::size_t i = 0; i < n; ++i) s += v[i]; return s; }
    std::size_t h = n / 2;
    return sum_pairwise(v, h) + sum_pairwise(v + h, n - h);
}

// Kahan (compensated) summation: carry the rounding error of each addition into the next
float sum_kahan(const float* v, std::size_t n) {
    float s = 0, c = 0;                                   // c = running compensation (the lost low bits)
    for (std::size_t i = 0; i < n; ++i) {
        float y = v[i] - c;
        float t = s + y;
        c = (t - s) - y;                                  // algebraically 0; numerically the part of y that was lost
        s = t;
    }
    return s;
}

// "what a parallel reduction does": T threads each sum a contiguous chunk in float, then combine the T partials in float
float sum_parallel_chunks(const float* v, std::size_t n, int T) {
    std::vector<float> part(static_cast<std::size_t>(T), 0.0f);
    std::vector<std::thread> ts;
    for (int t = 0; t < T; ++t)
        ts.emplace_back([&, t] {
            std::size_t lo = n * static_cast<std::size_t>(t) / static_cast<std::size_t>(T);
            std::size_t hi = n * static_cast<std::size_t>(t + 1) / static_cast<std::size_t>(T);
            float s = 0;
            for (std::size_t i = lo; i < hi; ++i) s += v[i];
            part[static_cast<std::size_t>(t)] = s;
        });
    for (auto& th : ts) th.join();
    float total = 0;
    for (float p : part) total += p;
    return total;
}

double sum_double(const float* v, std::size_t n) { double s = 0; for (std::size_t i = 0; i < n; ++i) s += static_cast<double>(v[i]); return s; }
long double sum_reference(const float* v, std::size_t n) {          // 64-bit mantissa accumulator: our "truth"
    long double s = 0; for (std::size_t i = 0; i < n; ++i) s += static_cast<long double>(v[i]); return s;
}

double best_ms(const std::function<void()>& f) {
    double best = 1e300;
    for (int r = 0; r < 3; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        f();
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    return best;
}

void report(const char* title, std::vector<float> data) {
    const std::size_t n = data.size();
    const long double ref = sum_reference(data.data(), n);
    double abs_sum = 0;                                                    // sum of |x|: how big the numbers being added are
    for (float x : data) abs_sum += std::fabs(static_cast<double>(x));

    std::printf("=== %s ===\n", title);
    std::printf("n = %zu, reference sum (long double) = %.6Lf, sum of absolute values = %.1f\n", n, ref, abs_sum);
    const double u = std::ldexp(1.0, -24);                                  // unit roundoff of float (round to nearest)
    std::printf("worst-case error bounds (first order): sequential (n-1)*u*sum|x| = %.1f,  pairwise ceil(log2 n)*u*sum|x| = %.2f\n\n",
                static_cast<double>(n - 1) * u * abs_sum, std::ceil(std::log2(static_cast<double>(n))) * u * abs_sum);
    std::printf("%-34s %16s %14s %12s %9s\n", "method", "result", "abs error", "rel error", "time(ms)");

    auto row = [&](const std::string& name, double result, double ms) {
        double err = result - static_cast<double>(ref);
        double rel = ref != 0 ? std::fabs(err / static_cast<double>(ref)) : 0;
        if (ms >= 0) std::printf("%-34s %16.4f %14.4f %12.2e %9.1f\n", name.c_str(), result, err, rel, ms);
        else         std::printf("%-34s %16.4f %14.4f %12.2e %9s\n", name.c_str(), result, err, rel, "-");
    };

    float r;
    double ms;
    ms = best_ms([&] { r = sum_sequential(data.data(), n); });                       row("float sequential", static_cast<double>(r), ms);
    ms = best_ms([&] { r = sum_reversed(data.data(), n); });                         row("float reversed", static_cast<double>(r), ms);
    std::vector<float> asc = data, desc;
    std::sort(asc.begin(), asc.end());
    desc.assign(asc.rbegin(), asc.rend());
    r = sum_sequential(asc.data(), n);                                               row("float, sorted ascending", static_cast<double>(r), -1);
    r = sum_sequential(desc.data(), n);                                              row("float, sorted descending", static_cast<double>(r), -1);
    std::vector<float> sh = data;
    std::mt19937 rng(99);
    std::shuffle(sh.begin(), sh.end(), rng);
    r = sum_sequential(sh.data(), n);                                                row("float, shuffled", static_cast<double>(r), -1);
    ms = best_ms([&] { r = sum_pairwise(data.data(), n); });                         row("float pairwise (base 128)", static_cast<double>(r), ms);
    ms = best_ms([&] { r = sum_kahan(data.data(), n); });                            row("float Kahan", static_cast<double>(r), ms);
    for (int T : {1, 2, 3, 4, 8}) {
        char name[48];
        std::snprintf(name, sizeof name, "float, %d thread chunks", T);
        r = sum_parallel_chunks(data.data(), n, T);                                  row(name, static_cast<double>(r), -1);
    }
    double d;
    ms = best_ms([&] { d = sum_double(data.data(), n); });                           row("double accumulator", d, ms);
    std::printf("\n");
}

int main() {
    const std::size_t n = 10'000'000;
    std::mt19937 rng(2024);

    std::vector<float> uni(n);                                   // A: uniform in [0, 1): all positive
    { std::uniform_real_distribution<float> U(0.0f, 1.0f); for (auto& x : uni) x = U(rng); }
    report("A: 10M uniform floats in [0,1)", uni);

    std::vector<float> mixed(n);                                 // B: mixed signs, wide range: the sum is tiny compared with the terms
    { std::normal_distribution<float> N(0.0f, 1.0f); std::uniform_real_distribution<float> E(-3.0f, 3.0f);
      for (auto& x : mixed) x = N(rng) * std::pow(10.0f, E(rng)); }
    report("B: 10M mixed-sign floats, magnitudes 1e-3 .. 1e3 (cancellation)", mixed);

    std::vector<float> same(n, 0.1f);                            // C: the same value repeated
    report("C: 10M copies of 0.1f", same);
    return 0;
}
```

Build **without** `-ffast-math` (it would remove Kahan's compensation, Section 24.6):

```bash
g++ -std=c++17 -O2 -Wall -Wextra -pthread summation.cpp -o summation && ./summation
```

The reference is a `long double` accumulator (64-bit mantissa); `n·2⁻⁶⁴` is far below anything we measure. Three datasets: **A** 10M uniform floats in `[0,1)`; **B** 10M mixed-sign values with magnitudes from `1e-3` to `1e3`, so the true sum is tiny compared to the terms (a *cancellation-heavy* sum); **C** 10M copies of `0.1f`.

```
=== A: 10M uniform floats in [0,1) ===
n = 10000000, reference sum (long double) = 4997583.178533, sum of absolute values = 4997583.2
worst-case error bounds (first order): sequential (n-1)*u*sum|x| = 2978791.4,  pairwise ceil(log2 n)*u*sum|x| = 7.15

method                                       result      abs error    rel error  time(ms)
float sequential                       4997694.0000       110.8215     2.22e-05      12.0
float reversed                         4997275.5000      -307.6785     6.16e-05       5.8
float, sorted ascending                5055393.5000     57810.3215     1.16e-02         -
float, sorted descending               4997425.0000      -158.1785     3.17e-05         -
float, shuffled                        4997113.0000      -470.1785     9.41e-05         -
float pairwise (base 128)              4997583.0000        -0.1785     3.57e-08       5.0
float Kahan                            4997583.0000        -0.1785     3.57e-08      24.0
float, 1 thread chunks                 4997694.0000       110.8215     2.22e-05         -
float, 2 thread chunks                 4997778.0000       194.8215     3.90e-05         -
float, 3 thread chunks                 4997569.0000       -14.1785     2.84e-06         -
float, 4 thread chunks                 4997634.5000        51.3215     1.03e-05         -
float, 8 thread chunks                 4997567.5000       -15.6785     3.14e-06         -
double accumulator                     4997583.1785         0.0000     8.39e-15      13.1

=== B: 10M mixed-sign floats, magnitudes 1e-3 .. 1e3 (cancellation) ===
n = 10000000, reference sum (long double) = -341979.802749, sum of absolute values = 576913206.0
worst-case error bounds (first order): sequential (n-1)*u*sum|x| = 343867032.7,  pairwise ceil(log2 n)*u*sum|x| = 825.28

method                                       result      abs error    rel error  time(ms)
float sequential                       -341970.5312         9.2715     2.71e-05      11.5
float reversed                         -341967.0312        12.7715     3.73e-05       5.9
float, sorted ascending                -347724.3750     -5744.5723     1.68e-02         -
float, sorted descending               -345017.7812     -3037.9785     8.88e-03         -
float, shuffled                        -341990.0625       -10.2598     3.00e-05         -
float pairwise (base 128)              -341979.8125        -0.0098     2.85e-08       5.0
float Kahan                            -341979.8125        -0.0098     2.85e-08      23.1
float, 1 thread chunks                 -341970.5312         9.2715     2.71e-05         -
float, 2 thread chunks                 -341983.1875        -3.3848     9.90e-06         -
float, 3 thread chunks                 -342001.2812       -21.4785     6.28e-05         -
float, 4 thread chunks                 -341979.0000         0.8027     2.35e-06         -
float, 8 thread chunks                 -341983.3750        -3.5723     1.04e-05         -
double accumulator                     -341979.8027        -0.0000     2.38e-15      10.0

=== C: 10M copies of 0.1f ===
n = 10000000, reference sum (long double) = 1000000.014901, sum of absolute values = 1000000.0
worst-case error bounds (first order): sequential (n-1)*u*sum|x| = 596046.4,  pairwise ceil(log2 n)*u*sum|x| = 1.43

method                                       result      abs error    rel error  time(ms)
float sequential                       1087937.0000     87936.9851     8.79e-02       8.5
float reversed                         1087937.0000     87936.9851     8.79e-02       5.6
float, sorted ascending                1087937.0000     87936.9851     8.79e-02         -
float, sorted descending               1087937.0000     87936.9851     8.79e-02         -
float, shuffled                        1087937.0000     87936.9851     8.79e-02         -
float pairwise (base 128)               999999.3750        -0.6399     6.40e-07       5.6
float Kahan                            1000000.0000        -0.0149     1.49e-08      24.3
float, 1 thread chunks                 1087937.0000     87936.9851     8.79e-02         -
float, 2 thread chunks                  956549.5625    -43450.4524     4.35e-02         -
float, 3 thread chunks                  966074.3750    -33925.6399     3.39e-02         -
float, 4 thread chunks                  975599.1250    -24400.8899     2.44e-02         -
float, 8 thread chunks                 1010791.8750     10791.8601     1.08e-02         -
double accumulator                     1000000.0149         0.0000     0.00e+00      10.1
```

### What the numbers say

**1. The naive loop is not "slightly off", it can be badly off.** On dataset A the sequential sum is wrong by 111 (relative `2.2e-5`, so about 4 or 5 correct digits of the 7 a float has); on dataset C it is off by **8.8%** (1 087 937 instead of 1 000 000). In C the cause is a *bias*: each addition rounds the `0.1` to the nearest multiple of the **current ulp** of the running sum, and it rounds the *same way* every time, so the errors add up instead of cancelling. The direction and size of the bias depend on how large the running sum gets relative to the addend: here it ends up 8.8% **high**.

**2. Order changes the answer, in both directions.** On A: forward `+111`, reversed `−308`, shuffled `−470`. None is "right".

**3. The textbook advice "sort ascending" backfired here.** Sorted ascending was by far the *worst* order on A (`+57 810`, 1.2% off) and on B. Adding small numbers first is the right idea only when the later large numbers are few. With uniform data the end of an ascending sort is millions of values near 1.0 being added to a running sum near 5 million (ulp 0.5): every one of those additions rounds in the same direction, a systematic bias. **"Rules of thumb" about summation order are data dependent. Measure.** What *is* robust is the next point.

**4. Pairwise and Kahan are accurate, and equal here.** Both land on `4997583.0`, **which is the correctly rounded float value of the true sum** (the true sum is `…583.1785`, and the floats near it are 0.5 apart, so an error of `0.18` is the best a `float` result can do). On B, where the terms are 576 million in total but the answer is −342 thousand, pairwise is off by `0.0098` while sequential is off by `9.3`: **1000 times better**. On C, Kahan is correct to the last representable digit and pairwise is `6.4e-7` relative.

**5. Pairwise is free; Kahan is not.** Pairwise does *exactly the same number of additions* as the naive loop, just in a tree order, and measured about the same time as the plain loop (5 ms vs 6 to 12 ms; the plain loop's timing varies from run to run, so do not read anything into differences of a few milliseconds). Kahan does about 4 floating-point operations per element instead of 1 and was **2 to 4 times slower** (23 to 24 ms), still only 4 or 5 ns per element on this machine.

**6. Worst-case bounds are very pessimistic, but not always.** The standard first-order bounds are `(n−1)·u·Σ|x|` for sequential summation and about `⌈log₂ n⌉·u·Σ|x|` for pairwise (`u = 2⁻²⁴`). On A the sequential bound is 2.98 million and the observed error 111: the rounding errors mostly cancel (typical growth is closer to `√n` than `n`). On C, whose errors are biased, the observed error (87 937) is **15%** of the worst-case bound (596 046), so do not count on cancellation. The pairwise bound grows with `log₂ n`: 7.15 for A (observed 0.18), 1.43 for C (observed 0.64). **That is why a tree reduction, which is what a GPU does, is much more accurate than a serial loop, even though nobody designed it for accuracy.**

**7. The "N-thread chunks" rows are what a parallel CPU reduction does**: each of `N` threads sums a contiguous chunk, then the `N` partial sums are added. **The result depends on `N`** (A: `+195`, `−14`, `+51`, `−16` for 2, 3, 4 and 8 threads; C: `−4.3%` for 2 threads, `+1.1%` for 8), and 1 thread equals the sequential result exactly. More chunks means smaller running sums means less rounding bias, which is why the 8-thread row on C is much better than the 2-thread row.

**8. A `double` accumulator is the cheapest accuracy upgrade.** It costs 8 to 13 ms here (comparable to the float loop, since the loop is memory- and latency-bound), and the result is correct to about 15 digits on all three datasets. **Accumulate in a wider type than the data** is the simplest rule in numerical code. (On a GPU `double` arithmetic is much slower than `float` on most consumer cards, so check before you rely on it, and prefer pairwise/tree structure plus per-thread float accumulators.)

### Kahan summation in four lines

```cpp
float s = 0, c = 0;                          // c holds the low-order bits lost so far
for (size_t i = 0; i < n; ++i) {
    float y = v[i] - c;                      // correct the next term by the previous error
    float t = s + y;                         // the big addition; low bits of y are lost here
    c = (t - s) - y;                         // (t - s) is what was really added; subtracting y leaves the lost part
    s = t;
}
```

In exact arithmetic `c` is always zero; in floating point it is exactly the rounding error of the previous step, and feeding it back keeps the error bounded **independent of `n`**. The method **only works if the compiler does not simplify `(t - s) - y` to 0**, which is exactly what `-ffast-math` allows (Section 24.6).

---

## 24.5 Parallel reductions: nondeterminism and reproducibility

Chapter 22 used `atomicAdd`-style accumulation; Chapter 23 used per-thread partials. They differ in more than speed:

```cpp
// parallel_order.cpp — when does a parallel float sum change from run to run, and how do you make it reproducible?
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <thread>
#include <vector>

// (1) a shared accumulator updated through a CAS loop (what atomicAdd on a float does): ORDER = whoever wins each race
void atomic_add_float(std::atomic<std::uint32_t>& bits, float x) {
    std::uint32_t old_bits = bits.load(std::memory_order_relaxed), new_bits;
    do {
        float f; std::memcpy(&f, &old_bits, sizeof f);
        f += x;
        std::memcpy(&new_bits, &f, sizeof new_bits);
    } while (!bits.compare_exchange_weak(old_bits, new_bits, std::memory_order_relaxed));
}
float sum_atomic(const std::vector<float>& v, int T) {
    std::atomic<std::uint32_t> acc{0};                       // bit pattern of 0.0f
    std::vector<std::thread> ts;
    for (int t = 0; t < T; ++t)
        ts.emplace_back([&, t] {
            for (std::size_t i = static_cast<std::size_t>(t); i < v.size(); i += static_cast<std::size_t>(T))   // cyclic split
                atomic_add_float(acc, v[i]);
        });
    for (auto& th : ts) th.join();
    std::uint32_t b = acc.load();
    float r; std::memcpy(&r, &b, sizeof r);
    return r;
}

// (2) per-thread chunks, combined in thread order: deterministic for a FIXED thread count, but depends on T
float sum_chunks(const std::vector<float>& v, int T) {
    std::vector<float> part(static_cast<std::size_t>(T), 0.0f);
    std::vector<std::thread> ts;
    for (int t = 0; t < T; ++t)
        ts.emplace_back([&, t] {
            std::size_t lo = v.size() * static_cast<std::size_t>(t) / static_cast<std::size_t>(T);
            std::size_t hi = v.size() * static_cast<std::size_t>(t + 1) / static_cast<std::size_t>(T);
            float s = 0; for (std::size_t i = lo; i < hi; ++i) s += v[i];
            part[static_cast<std::size_t>(t)] = s;
        });
    for (auto& th : ts) th.join();
    float total = 0; for (float p : part) total += p;
    return total;
}

// (3) REPRODUCIBLE: split into a FIXED number of small blocks (independent of T), sum each block serially,
//     then combine the block sums with a FIXED pairwise tree. Threads only decide who computes which block.
constexpr std::size_t kBlock = 4096;
float sum_reproducible(const std::vector<float>& v, int T) {
    const std::size_t nb = (v.size() + kBlock - 1) / kBlock;
    std::vector<float> bsum(nb, 0.0f);
    std::vector<std::thread> ts;
    for (int t = 0; t < T; ++t)
        ts.emplace_back([&, t] {
            for (std::size_t b = static_cast<std::size_t>(t); b < nb; b += static_cast<std::size_t>(T)) {
                std::size_t lo = b * kBlock, hi = std::min(v.size(), lo + kBlock);
                float s = 0; for (std::size_t i = lo; i < hi; ++i) s += v[i];
                bsum[b] = s;
            }
        });
    for (auto& th : ts) th.join();
    for (std::size_t stride = 1; stride < nb; stride *= 2)                // fixed tree over the block sums
        for (std::size_t i = 0; i + stride < nb; i += 2 * stride) bsum[i] += bsum[i + stride];
    return bsum[0];
}

int main() {
    std::mt19937 rng(8);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    std::vector<float> v(1'000'000);
    for (auto& x : v) x = U(rng);

    std::printf("sum of 1,000,000 floats in [0,1)\n\n");

    // atomics: repeat 15 times
    std::set<float> distinct;
    std::printf("(1) shared atomic float accumulator, 2 threads, 15 runs:\n    ");
    for (int run = 0; run < 15; ++run) {
        float r = sum_atomic(v, 2);
        distinct.insert(r);
        if (run < 6) std::printf("%.2f  ", static_cast<double>(r));
    }
    std::printf("...\n    distinct results in 15 runs: %zu\n\n", distinct.size());

    // chunks: repeat, and vary T
    std::set<float> d2;
    for (int run = 0; run < 15; ++run) d2.insert(sum_chunks(v, 4));
    std::printf("(2) per-thread chunks combined in thread order:\n    4 threads, 15 runs: %zu distinct result(s) -> repeatable for a fixed thread count\n", d2.size());
    std::printf("    but it depends on the number of threads:\n");
    for (int T : {1, 2, 3, 4, 8}) std::printf("      T = %d : %.3f\n", T, static_cast<double>(sum_chunks(v, T)));

    // reproducible
    std::printf("\n(3) fixed 4096-element blocks + fixed combine tree, any thread count:\n");
    float first = sum_reproducible(v, 1);
    bool same = true;
    for (int T : {1, 2, 3, 4, 8, 16}) {
        float r = sum_reproducible(v, T);
        std::printf("      T = %2d : %.3f\n", T, static_cast<double>(r));
        same = same && std::memcmp(&r, &first, sizeof r) == 0;
    }
    std::printf("    bit-identical for every thread count: %s\n", same ? "yes" : "NO");
    return 0;
}
```

Output:

```
sum of 1,000,000 floats in [0,1)

(1) shared atomic float accumulator, 2 threads, 15 runs:
    499439.66  499438.91  499440.09  499438.53  499438.97  499437.66  ...
    distinct results in 15 runs: 15

(2) per-thread chunks combined in thread order:
    4 threads, 15 runs: 1 distinct result(s) -> repeatable for a fixed thread count
    but it depends on the number of threads:
      T = 1 : 499440.562
      T = 2 : 499452.188
      T = 3 : 499448.750
      T = 4 : 499451.656
      T = 8 : 499453.156

(3) fixed 4096-element blocks + fixed combine tree, any thread count:
      T =  1 : 499452.125
      T =  2 : 499452.125
      T =  3 : 499452.125
      T =  4 : 499452.125
      T =  8 : 499452.125
      T = 16 : 499452.125
    bit-identical for every thread count: yes
```

Three levels of determinism:

1. **A shared atomic accumulator is nondeterministic.** Which thread wins each compare-and-swap race is up to the scheduler, so the *order of additions changes from run to run*: **15 runs, 15 different answers** (they differ by a few units in the last printed digits, around 1 part in 10⁶). This is exactly what `atomicAdd(float*)` on a GPU does: **a kernel that sums with float atomics will give a slightly different answer on every run**, even on the same GPU. (Integer atomics are exact and deterministic: any order gives the same integer.)
2. **Per-thread chunks combined in thread order are repeatable** for a *fixed* number of threads (1 distinct result in 15 runs), but the answer **changes with the thread count** (`499440.56` with 1 thread up to `499453.16` with 8). Move the program to a machine with a different core count and the output changes.
3. **A reproducible reduction fixes the *shape* of the computation, independent of the machine.** Split the data into **fixed-size blocks** (here 4096 elements, regardless of the thread count), sum each block serially, then combine the block sums in a **fixed tree**. The threads only decide *who computes which block*, never *what is added to what*. The result is **bit-identical for 1, 2, 3, 4, 8 and 16 threads**: `499452.125`.

> Reproducibility costs a little (a fixed block size and a second pass), and it is **not** the same as accuracy: the reproducible answer is no better than the others, just always the same. Choose it when you need to compare runs bit for bit (regression tests, debugging, distributed training that must agree across machines).

> 🎯 **CUDA alert.** A deterministic GPU sum writes **one partial per block into an array** (no atomics) and then reduces that array in a **fixed order** (a second kernel or the host). That is design (3). Libraries document their determinism guarantees (some routines are deterministic only for a given GPU architecture and launch configuration, others offer a "deterministic" mode): *read the guarantee of the routine you use before you assume it.*

---

## 24.6 Fused multiply-add and fast math

### FMA

A **fused multiply-add** computes `a*b + c` with **one rounding** instead of two (the product is kept exact inside the instruction). It is faster (one instruction instead of two, and twice the peak flops) and usually *slightly* more accurate, but it **changes the bits**. Same source, different flags:

```cpp
// fma_demo.cpp — fused multiply-add: one rounding instead of two. Same source, different flags, different bits.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

__attribute__((noinline)) float mul_add(float a, float b, float c) { return a * b + c; }   // may be contracted into one FMA

__attribute__((noinline)) float dot_plain(const float* x, const float* y, int n) {
    float s = 0;
    for (int i = 0; i < n; ++i) s += x[i] * y[i];              // the compiler MAY turn each step into fma(x[i], y[i], s)
    return s;
}
__attribute__((noinline)) float dot_fma(const float* x, const float* y, int n) {
    float s = 0;
    for (int i = 0; i < n; ++i) s = std::fmaf(x[i], y[i], s);  // explicitly fused, always
    return s;
}

int main() {
#ifdef __FMA__
    std::printf("this build targets a CPU with FMA instructions (__FMA__ defined)\n");
#else
    std::printf("this build does NOT use FMA instructions (no -mfma / -march=native)\n");
#endif
#if defined(__FP_FAST_FMAF)
    std::printf("fmaf is a single hardware instruction\n");
#endif

    // a*b exactly = 1 + 2^-11 + 2^-24 (needs 25 bits); the float product rounds the 2^-24 away
    float a = 1.0f + std::ldexp(1.0f, -12), b = a, c = -(1.0f + std::ldexp(1.0f, -11));
    float two_roundings = mul_add(a, b, c);                    // depends on how the compiler compiled this
    float one_rounding  = std::fmaf(a, b, c);                  // always the correctly rounded a*b+c
    volatile float p = a * b;                                  // volatile forces the product to be rounded to float first
    float forced_two    = p + c;
    std::printf("\na = b = 1 + 2^-12, c = -(1 + 2^-11)      exact a*b + c = 2^-24 = %.9g\n", std::ldexp(1.0, -24));
    std::printf("  a*b + c  compiled from source    : %.9g\n", static_cast<double>(two_roundings));
    std::printf("  std::fmaf(a, b, c)  (one rounding): %.9g\n", static_cast<double>(one_rounding));
    std::printf("  round(a*b) then + c (forced)     : %.9g\n", static_cast<double>(forced_two));

    // error-free transformation: the product of two floats = p + e EXACTLY, where e comes from one fma
    float prod = a * b;
    float err  = std::fmaf(a, b, -prod);
    std::printf("\nerror-free product: a*b = %.9g + %.9g exactly  (e = fmaf(a, b, -p) recovers the rounded-off part)\n",
                static_cast<double>(prod), static_cast<double>(err));

    // dot product accuracy
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    const int n = 1'000'000;
    std::vector<float> x(n), y(n);
    for (auto& v : x) v = U(rng);
    for (auto& v : y) v = U(rng);
    double ref = 0;
    for (int i = 0; i < n; ++i) ref += static_cast<double>(x[i]) * static_cast<double>(y[i]);
    float dp = dot_plain(x.data(), y.data(), n), df = dot_fma(x.data(), y.data(), n);
    std::printf("\ndot product of 1M random floats in [-1,1] (double reference %.6f)\n", ref);
    std::printf("  s += x*y (as compiled) : %.6f   error %+.2e\n", static_cast<double>(dp), static_cast<double>(dp) - ref);
    std::printf("  explicit fmaf          : %.6f   error %+.2e\n", static_cast<double>(df), static_cast<double>(df) - ref);
    std::printf("  identical bits: %s\n", dp == df ? "yes" : "NO");
    return 0;
}
```

Three builds of the same file:

```bash
g++ -std=c++17 -O2 fma_demo.cpp -o fma_plain                                  # baseline x86-64: no FMA instruction
g++ -std=c++17 -O2 -march=native fma_demo.cpp -o fma_native                   # CPU has FMA; GCC fuses by default
g++ -std=c++17 -O2 -march=native -ffp-contract=off fma_demo.cpp -o fma_off    # CPU has FMA; fusing forbidden
```

```
=== -O2 (baseline x86-64, no FMA instructions) ===
this build does NOT use FMA instructions (no -mfma / -march=native)

a = b = 1 + 2^-12, c = -(1 + 2^-11)      exact a*b + c = 2^-24 = 5.96046448e-08
  a*b + c  compiled from source    : 0
  std::fmaf(a, b, c)  (one rounding): 5.96046448e-08
  round(a*b) then + c (forced)     : 0

error-free product: a*b = 1.00048828 + 5.96046448e-08 exactly  (e = fmaf(a, b, -p) recovers the rounded-off part)

dot product of 1M random floats in [-1,1] (double reference 341.378494)
  s += x*y (as compiled) : 341.371979   error -6.51e-03
  explicit fmaf          : 341.371826   error -6.67e-03
  identical bits: NO

=== -O2 -march=native (FMA available, default -ffp-contract=fast) ===
this build targets a CPU with FMA instructions (__FMA__ defined)
fmaf is a single hardware instruction

a = b = 1 + 2^-12, c = -(1 + 2^-11)      exact a*b + c = 2^-24 = 5.96046448e-08
  a*b + c  compiled from source    : 5.96046448e-08
  std::fmaf(a, b, c)  (one rounding): 5.96046448e-08
  round(a*b) then + c (forced)     : 0

error-free product: a*b = 1.00048828 + 5.96046448e-08 exactly  (e = fmaf(a, b, -p) recovers the rounded-off part)

dot product of 1M random floats in [-1,1] (double reference 341.378494)
  s += x*y (as compiled) : 341.371826   error -6.67e-03
  explicit fmaf          : 341.371826   error -6.67e-03
  identical bits: yes

=== -O2 -march=native -ffp-contract=off ===
this build targets a CPU with FMA instructions (__FMA__ defined)
fmaf is a single hardware instruction

a = b = 1 + 2^-12, c = -(1 + 2^-11)      exact a*b + c = 2^-24 = 5.96046448e-08
  a*b + c  compiled from source    : 0
  std::fmaf(a, b, c)  (one rounding): 5.96046448e-08
  round(a*b) then + c (forced)     : 0

error-free product: a*b = 1.00048828 + 5.96046448e-08 exactly  (e = fmaf(a, b, -p) recovers the rounded-off part)

dot product of 1M random floats in [-1,1] (double reference 341.378494)
  s += x*y (as compiled) : 341.371979   error -6.51e-03
  explicit fmaf          : 341.371826   error -6.67e-03
  identical bits: NO
```

Read it carefully:

- With `a = b = 1 + 2⁻¹²`, the exact product is `1 + 2⁻¹¹ + 2⁻²⁴`, which needs 25 bits, so a `float` product rounds away the `2⁻²⁴`. Then `+ c` cancels the rest and gives **`0`**. With FMA the product is never rounded and the answer is the true **`5.96e-8`**. **The same expression `a*b + c` printed `0` in two builds and `5.96e-8` in the third, with no change to the source.** The deciding factor was `-march=native` (it enabled FMA instructions) together with GCC's default `-ffp-contract=fast`, which lets the compiler fuse a multiply and add *across* source-level operations.
- **FMA is not "always more accurate".** In the dot product the FMA result was *not* closer to the truth (error `−6.67e-3` vs `−6.51e-3`): fewer roundings per step, but the accumulated error is dominated by the rounding of the running sum, which both versions share. FMA is *different*, not reliably better. Its real value is speed and the **error-free transformation** shown in the middle: `e = fmaf(a, b, -p)` recovers *exactly* the part of the product that `p = a*b` lost, a building block of compensated algorithms.
- To get bit-for-bit agreement with a build that does not fuse, forbid it: `-ffp-contract=off` on the host (the third build agrees with the first).

### `-ffast-math`

`-ffast-math` bundles several permissions: assume no NaN/inf (`-ffinite-math-only`), allow **reassociation** of float operations (`-fassociative-math`), reciprocal division, and flush denormals to zero (it also links a startup routine that sets the FTZ/DAZ CPU flags). The compiler may then transform the program in ways that are *only valid for real numbers*. The same source, two builds:

```cpp
// fast_math.cpp — the same source built with and without -ffast-math. Compare the outputs.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

__attribute__((noinline)) float kahan(const float* v, std::size_t n) {
    float s = 0, c = 0;
    for (std::size_t i = 0; i < n; ++i) { float y = v[i] - c; float t = s + y; c = (t - s) - y; s = t; }
    return s;
}
__attribute__((noinline)) float plain_sum(const float* v, std::size_t n) { float s = 0; for (std::size_t i = 0; i < n; ++i) s += v[i]; return s; }
__attribute__((noinline)) float small_part(float a, float b) { return (a + b) - a; }          // mathematically just b
__attribute__((noinline)) bool check_nan(float x) { return std::isnan(x); }
__attribute__((noinline)) float iterate(float y, float a, float b, long n) { for (long i = 0; i < n; ++i) y = y * a + b; return y; }

double best_ms(float (*f)(const float*, std::size_t), const float* v, std::size_t n, float* out) {
    double best = 1e300;
    for (int r = 0; r < 5; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        *out = f(v, n);
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    return best;
}

int main() {
#ifdef __FAST_MATH__
    std::printf("built WITH -ffast-math\n\n");
#else
    std::printf("built WITHOUT -ffast-math\n\n");
#endif
    const std::size_t n = 10'000'000;
    std::vector<float> v(n, 0.1f);
    float r;
    double t = best_ms(plain_sum, v.data(), n, &r);
    std::printf("plain float sum of 10M x 0.1f       : %12.1f   (%.1f ms)\n", static_cast<double>(r), t);
    t = best_ms(kahan, v.data(), n, &r);
    std::printf("Kahan sum of 10M x 0.1f             : %12.1f   (%.1f ms)   <- 1000000.0 is right\n", static_cast<double>(r), t);

    volatile float a = 1.0e8f, b = 1.0f;
    std::printf("(a + b) - a with a = 1e8, b = 1     : %g\n", static_cast<double>(small_part(a, b)));

    volatile float zero = 0.0f;
    float nan = zero / zero;
    std::printf("isnan(0.0f/0.0f)                    : %s\n", check_nan(nan) ? "true" : "FALSE  <- the NaN check was optimized away");

    auto t0 = std::chrono::steady_clock::now();
    float d = iterate(1.0e-39f, 0.999f, 1.0e-42f, 100'000'000);
    double td = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("denormal loop (100M iterations)     : result %g, %.0f ms\n", static_cast<double>(d), td);
    return 0;
}
```

```
built WITHOUT -ffast-math

plain float sum of 10M x 0.1f       :    1087937.0   (7.3 ms)
Kahan sum of 10M x 0.1f             :    1000000.0   (22.2 ms)   <- 1000000.0 is right
(a + b) - a with a = 1e8, b = 1     : 0
isnan(0.0f/0.0f)                    : true
denormal loop (100M iterations)     : result 1e-39, 3410 ms

built WITH -ffast-math

plain float sum of 10M x 0.1f       :    1087937.0   (5.7 ms)
Kahan sum of 10M x 0.1f             :    1087937.0   (5.5 ms)   <- 1000000.0 is right
(a + b) - a with a = 1e8, b = 1     : 1
isnan(0.0f/0.0f)                    : FALSE  <- the NaN check was optimized away
denormal loop (100M iterations)     : result 0, 157 ms
```

| Line | Strict result | `-ffast-math` result | What happened |
|---|---|---|---|
| Kahan sum | `1000000.0` (correct) | `1087937.0` (the naive error) | the compiler **simplified `(t - s) - y` to 0**: Kahan's compensation was deleted, and it also became 4 times faster, because without the dependency it is just a sum |
| `(a + b) - a` | `0` | `1` | reassociated to `b`: *more* mathematically "correct" here, but not what IEEE says the code computes |
| `isnan(NaN)` | `true` | **`false`** | with `-ffinite-math-only` the compiler assumes NaN never occurs, so your NaN check disappears |
| denormal loop | `3410 ms` | `157 ms` (result `0`) | denormals flushed to zero: fast, but the value is now 0 instead of `1e-39` |

**`-ffast-math` is a bargain with consequences, not a free speed-up.** It can silently disable your error handling (`isnan`), your compensated algorithms (Kahan), and change results. Use it only for code you have *validated* with it on, and prefer enabling a single flag (`-fno-math-errno`, `-fno-signed-zeros`) over the whole bundle.

> 🎯 **CUDA alert.** `nvcc` has the same trade-offs with different defaults:
> - **FMA contraction is ON by default** (`--fmad=true`). To compare bit-for-bit against a non-fused CPU build, compile the GPU code with `--fmad=false` (or the CPU with `-ffp-contract=fast` and FMA enabled); otherwise expect last-bit differences.
> - **`--use_fast_math`** turns on, among other things, flush-denormals-to-zero (`-ftz=true`), approximate division and square root (`-prec-div=false -prec-sqrt=false`) and replaces `expf`, `sinf`, `powf`... with faster, less accurate intrinsics (`__expf`, `__sinf`, ...).
> - You can call the fast versions *selectively*: `__expf(x)`, `__fdividef(a, b)`, `__fmaf_rn(a, b, c)` (the `_rn` suffix means "round to nearest"). That is usually better than a global flag.
>
> (These are the flags as I know them from the CUDA documentation; I could not test them without `nvcc`, so check the manual for your toolkit version.)

---

## 24.7 Special values and denormals

```cpp
// special_values.cpp — inf, NaN, -0, denormals; NaN in a parallel max; the cost of denormals.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <vector>

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// y = y*a + b, repeated: stays in the normal range, or sinks into the denormal range
__attribute__((noinline)) float iterate(float y, float a, float b, long n) {
    for (long i = 0; i < n; ++i) y = y * a + b;
    return y;
}

int main() {
    volatile float zero = 0.0f, one = 1.0f, big = std::numeric_limits<float>::max();   // volatile: stop constant folding
    float inf  = one / zero;
    float ninf = -one / zero;
    float nan  = zero / zero;
    float over = big * 2.0f;
    std::printf("1/0 = %g    -1/0 = %g    0/0 = %g    max*2 = %g\n", static_cast<double>(inf), static_cast<double>(ninf), static_cast<double>(nan), static_cast<double>(over));
    std::printf("inf - inf = %g    inf * 0 = %g    sqrt(-1) = %g\n",
                static_cast<double>(inf - inf), static_cast<double>(inf * zero), static_cast<double>(std::sqrt(-one)));
    std::printf("nan == nan ? %s     nan != nan ? %s     nan < 1 ? %s     nan > 1 ? %s\n",
                nan == nan ? "true" : "false", nan != nan ? "true" : "false", nan < 1 ? "true" : "false", nan > 1 ? "true" : "false");
    std::printf("std::isnan(nan) = %d    std::isinf(inf) = %d    std::isfinite(1.0f) = %d\n",
                std::isnan(nan), std::isinf(inf), std::isfinite(1.0f));

    float pz = 0.0f, nz = -0.0f;
    std::printf("\n+0 == -0 ? %s     1/(+0) = %g     1/(-0) = %g     signbit(-0) = %d\n",
                pz == nz ? "true" : "false", static_cast<double>(one / pz), static_cast<double>(one / nz), std::signbit(nz) ? 1 : 0);

    // ---- denormals ----
    float tiny = std::numeric_limits<float>::min();            // smallest NORMAL float, 1.17549e-38
    float half = tiny / 2.0f, dmin = std::numeric_limits<float>::denorm_min();
    std::printf("\nsmallest normal float  = %g\ntiny/2 (a denormal)    = %g\nsmallest denormal      = %g\ndenormal / 2           = %g   (underflows to zero)\n",
                static_cast<double>(tiny), static_cast<double>(half), static_cast<double>(dmin), static_cast<double>(dmin / 2.0f));

    // ---- NaN poisons a reduction, but WHICH answer you get depends on the order ----
    std::vector<float> v = {nan, 3.0f, 7.0f, 5.0f, 1.0f};
    auto my_max = [](float a, float b) { return a < b ? b : a; };         // what std::max(a, b) does: returns a unless a < b
    float fwd = v[0], rev = v[4];
    for (std::size_t i = 1; i < v.size(); ++i) fwd = my_max(fwd, v[i]);
    for (std::size_t i = v.size() - 1; i-- > 0;) rev = my_max(rev, v[i]);
    float tree = my_max(my_max(v[0], v[1]), my_max(my_max(v[2], v[3]), v[4]));      // ((NaN,3), ((7,5),1))
    std::printf("\nmax of {NaN, 3, 7, 5, 1}\n  left to right : %g\n  right to left : %g\n  as a tree     : %g     <- a NaN in the data gives order-dependent answers\n",
                static_cast<double>(fwd), static_cast<double>(rev), static_cast<double>(tree));
    std::printf("  with std::fmax (ignores NaN) : %g\n", static_cast<double>(std::fmax(std::fmax(std::fmax(v[0], v[1]), std::fmax(v[2], v[3])), v[4])));

    // ---- the cost of denormals ----
    const long N = 100'000'000;
    auto t0 = std::chrono::steady_clock::now();
    float r1 = iterate(1.0f, 0.999f, 0.001f, N);               // converges to 1.0, always in the normal range
    double t_normal = ms_since(t0);
    t0 = std::chrono::steady_clock::now();
    float r2 = iterate(1.0e-39f, 0.999f, 1.0e-42f, N);         // fixed point b/(1-a) = 1e-39: denormal inputs and results every iteration
    double t_denorm = ms_since(t0);
    std::printf("\n100M iterations of y = y*a + b\n  normal range    : %7.1f ms (result %g)\n  denormal range  : %7.1f ms (result %g)   -> %.1fx slower\n",
                t_normal, static_cast<double>(r1), t_denorm, static_cast<double>(r2), t_denorm / t_normal);
    return 0;
}
```

Output:

```
1/0 = inf    -1/0 = -inf    0/0 = -nan    max*2 = inf
inf - inf = -nan    inf * 0 = -nan    sqrt(-1) = -nan
nan == nan ? false     nan != nan ? true     nan < 1 ? false     nan > 1 ? false
std::isnan(nan) = 1    std::isinf(inf) = 1    std::isfinite(1.0f) = 1

+0 == -0 ? true     1/(+0) = inf     1/(-0) = -inf     signbit(-0) = 1

smallest normal float  = 1.17549e-38
tiny/2 (a denormal)    = 5.87747e-39
smallest denormal      = 1.4013e-45
denormal / 2           = 0   (underflows to zero)

max of {NaN, 3, 7, 5, 1}
  left to right : -nan
  right to left : 7
  as a tree     : -nan     <- a NaN in the data gives order-dependent answers
  with std::fmax (ignores NaN) : 7

100M iterations of y = y*a + b
  normal range    :   161.0 ms (result 1)
  denormal range  :  3635.3 ms (result 1e-39)   -> 22.6x slower
```

(The sign printed for a NaN, `-nan` here, is just a bit that x86 sets for the "default NaN"; it carries no meaning and differs between platforms.)

| Value | How it arises | Behaviour |
|---|---|---|
| `±inf` | overflow, `x/0` | `inf - inf`, `inf * 0` give NaN |
| **NaN** | `0/0`, `sqrt(-1)`, `inf - inf` | **not equal to anything, including itself**; every comparison is false; **propagates** through arithmetic |
| `-0` | `-0.0f`, underflow of a negative | equals `+0` but `1/-0 = -inf`; `signbit` tells them apart |
| **denormal** | results smaller than the smallest normal (`1.18e-38` in float) | gradual underflow: fewer bits of precision; **very slow on most CPUs** |

### NaN in a parallel reduction

`std::max(a, b)` is written `(a < b) ? b : a`. Every comparison with a NaN is false, so the result depends on **which argument the NaN is** and therefore on the **order of the reduction**. With the data `{NaN, 3, 7, 5, 1}`: left to right gives **NaN**, right to left gives **7**, and a tree gives **NaN**. A parallel max over data that contains a NaN returns *different answers depending on the schedule*, and a serial loop and a GPU reduction can disagree. Decide the policy explicitly: `std::fmax` ignores NaNs (returned 7 here), or check `isnan` first and report an error. **A NaN in one element of a large array is a single bad input that can poison an entire reduction**; checking for NaN/inf at the end of a kernel (Chapter 25's debugging tools) is cheap insurance.

### Denormals are slow

Numbers below `1.18e-38` are stored with reduced precision instead of flushing to zero. This "gradual underflow" is mathematically nice, but the CPU handles it with a **microcode assist**: here the loop that stayed in the denormal range ran **22.6 times slower** (3635 vs 161 ms; other runs gave 21× and, with `-march=native`, 31×). Real programs hit this in decaying signals, filters, and iterative solvers that approach zero. Fixes: add a tiny constant offset, clamp values below a threshold to 0, or enable flush-to-zero (`-ffast-math`, or the FTZ/DAZ flags; the fast-math build above ran the loop in 157 ms, but with the answer `0`).

> 🎯 **CUDA alert.** `nvcc` has `-ftz=true/false` for single-precision denormals (on by default only with `--use_fast_math`); on modern GPUs denormal arithmetic is generally not the cliff it is on CPUs, but you can still get *different results* with FTZ on, so keep the setting the same on both sides of a comparison.

---

## 24.8 Reduced precision: fp16, bfloat16, TF32

GPUs are optimized for **small formats**, because they move half the bytes and tensor cores multiply them at high rates:

```cpp
// half_precision.cpp — fp16 (_Float16) and bf16 (emulated): precision, range, and "accumulate in float".
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// bfloat16 = the top 16 bits of a float; convert with round-to-nearest-even
std::uint16_t float_to_bf16(float f) {
    std::uint32_t b; std::memcpy(&b, &f, sizeof b);
    std::uint32_t rounding = 0x7FFF + ((b >> 16) & 1);          // ties to even
    return static_cast<std::uint16_t>((b + rounding) >> 16);
}
float bf16_to_float(std::uint16_t h) {
    std::uint32_t b = static_cast<std::uint32_t>(h) << 16;
    float f; std::memcpy(&f, &b, sizeof f);
    return f;
}

int main() {
    std::printf("format     mantissa bits  exponent bits  epsilon      largest finite\n");
    std::printf("float32          23             8        1.19e-07     3.40e+38\n");
    std::printf("fp16             10             5        9.77e-04     65504\n");
    std::printf("bfloat16          7             8        7.81e-03     3.39e+38\n\n");

    // representing values
    float vals[] = {0.1f, 1.0f / 3.0f, 3.14159265f, 2049.0f, 70000.0f, 1.0e-6f};
    std::printf("%-12s %-14s %-14s %-14s\n", "value", "float32", "fp16", "bfloat16");
    for (float x : vals) {
        _Float16 h = static_cast<_Float16>(x);
        float hb = static_cast<float>(h);
        float bb = bf16_to_float(float_to_bf16(x));
        std::printf("%-12.9g %-14.9g %-14.9g %-14.9g\n", static_cast<double>(x), static_cast<double>(x), static_cast<double>(hb), static_cast<double>(bb));
    }

    // fp16 cannot count: above 2048 spacing is 2, above 4096 it is 4 ...
    _Float16 acc16 = 0;
    int steps = 0;
    for (;;) {
        _Float16 next = acc16 + static_cast<_Float16>(1);      // storing into a _Float16 variable rounds to fp16
        if (next == acc16 || steps > 100000) break;            // (the cap is only a safety net)
        acc16 = next;
        ++steps;
    }
    std::printf("\ncounting by 1 in fp16 gets stuck at %g after %d steps\n", static_cast<double>(static_cast<float>(acc16)), steps);

    // accumulate 10,000 terms of 0.1: in fp16, in bf16, and in float with fp16 inputs
    const int n = 10000;
    _Float16 term = static_cast<_Float16>(0.1f);                // the stored fp16 input value is 0.0999755859375
    _Float16 s16 = 0;
    float s_f = 0, s_bf = 0;
    for (int i = 0; i < n; ++i) {
        s16 = s16 + term;                                       // fp16 accumulator
        s_f += static_cast<float>(term);                        // fp16 input, float accumulator
        s_bf = bf16_to_float(float_to_bf16(s_bf + bf16_to_float(float_to_bf16(0.1f))));   // bf16 accumulator
    }
    std::printf("\nsum of 10,000 copies of 0.1 (stored as fp16: %.10f)\n", static_cast<double>(static_cast<float>(term)));
    std::printf("  exact (of the fp16 value)        : %.4f\n", static_cast<double>(n) * static_cast<double>(static_cast<float>(term)));
    std::printf("  fp16 accumulator                 : %.4f\n", static_cast<double>(static_cast<float>(s16)));
    std::printf("  bfloat16 accumulator             : %.4f\n", static_cast<double>(s_bf));
    std::printf("  fp16 inputs, float accumulator   : %.4f\n", static_cast<double>(s_f));

    // overflow
    float big = 70000.0f;
    std::printf("\n(fp16)70000 = %g   (fp16 overflows above 65504)   bfloat16(70000) = %g\n",
                static_cast<double>(static_cast<float>(static_cast<_Float16>(big))), static_cast<double>(bf16_to_float(float_to_bf16(big))));
    return 0;
}
```

Output:

```
format     mantissa bits  exponent bits  epsilon      largest finite
float32          23             8        1.19e-07     3.40e+38
fp16             10             5        9.77e-04     65504
bfloat16          7             8        7.81e-03     3.39e+38

value        float32        fp16           bfloat16      
0.100000001  0.100000001    0.0999755859   0.100097656   
0.333333343  0.333333343    0.333251953    0.333984375   
3.14159274   3.14159274     3.140625       3.140625      
2049         2049           2048           2048          
70000        70000          inf            70144         
9.99999997e-07 9.99999997e-07 1.01327896e-06 9.983778e-07  

counting by 1 in fp16 gets stuck at 2048 after 2048 steps

sum of 10,000 copies of 0.1 (stored as fp16: 0.0999755859)
  exact (of the fp16 value)        : 999.7559
  fp16 accumulator                 : 256.0000
  bfloat16 accumulator             : 32.0000
  fp16 inputs, float accumulator   : 999.7559

(fp16)70000 = inf   (fp16 overflows above 65504)   bfloat16(70000) = 70144
```

| Format | Bits | Strength | Weakness |
|---|---|---|---|
| `float` (fp32) | 1 + 8 + 23 | the default | |
| **fp16** | 1 + 5 + 10 | 3 decimal digits, high speed | tiny range: **overflows above 65 504** (`70000` became `inf`) |
| **bfloat16** | 1 + 8 + 7 | the **same range as float**, so no overflow | only 2 to 3 decimal digits (`3.14159` and `3.140625` coincide) |
| **TF32** (tensor cores) | 1 + 8 + 10 | float range, fp16 precision, stored in 32 bits | for matrix math only |

The last block shows the rule that matters most in mixed-precision code: **store in the small format, accumulate in `float`.** With **fp16 inputs and a float accumulator the sum is exact (999.7559). An fp16 accumulator stopped at 256** (adding `0.1` to 256 is below half an ulp, so the sum stops growing) and **a bfloat16 accumulator stopped at 32**. That is absorption (Section 24.3) at a tiny scale. Tensor-core matrix multiplies follow exactly this rule: fp16 or bf16 inputs, fp32 accumulation.

Two practical notes from writing this program: `bfloat16` here is emulated (the top 16 bits of a float, rounded to nearest even), and the C++ `_Float16` type, available in GCC 12 and later on x86, may be evaluated in `float` precision inside an expression and only rounded when stored into a `_Float16` variable. My first version of the "count until stuck" loop compared `(float)(x + 1)` with `x` and **never terminated** for this reason: the sum was held in float precision and always differed. Round explicitly (assign to a variable of the target type) before comparing, and cap the loop while testing.

> 🎯 **CUDA alert.** In CUDA: `__half` and `__nv_bfloat16` (headers `cuda_fp16.h`, `cuda_bf16.h`), `half2` for two values at a time, and the tensor-core API (WMMA). Verify low-precision kernels against a **float** (or double) reference with a **loose, justified tolerance** (for fp16 about `1e-3` relative at best, per Section 24.9), and watch for overflow: a value legitimate in float can become `inf` in fp16.

---

## 24.9 Comparing results: absolute, relative and ULP error

You have a reference result `a` (CPU) and a result `b` (GPU, parallel, optimized). Three ways to measure how far apart they are:

| Measure | Formula | Good for | Fails when |
|---|---|---|---|
| **Absolute error** | `abs(b - a)` | values with a known scale; values near zero | values span many magnitudes |
| **Relative error** | `abs(b - a) / abs(a)` | comparing across magnitudes | `a` is zero or tiny |
| **ULP error** | number of floats between `a` and `b` | judging *accurate* functions (`sqrt`, `+ - * /`) | approximations, sums (huge ULP counts for tiny relative errors) |

(In the table, `abs(...)` is the absolute value.) The usual combined test, the one used by NumPy's `allclose`, is:

```
pass  if   abs(b - a)  <=  atol + rtol * abs(a)
```

`rtol` handles large values (relative), `atol` handles values near zero (where a relative test would reject `1e-9` versus `0`).

### Counting ULPs

The ULP distance is easy to compute exactly: **map each float's bit pattern to an integer so that neighbouring floats are neighbouring integers**, then subtract:

```cpp
inline std::int64_t ordered_bits(float f) {
    std::int32_t i; std::memcpy(&i, &f, sizeof i);
    return i < 0 ? static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::min()) - i : i;   // negatives mirror positives; -0 maps to 0
}
```

### Lab part 2 ⭐ — the `verify(cpu, gpu, n, tol)` helper

```cpp
// verify.h — compare two result arrays (CPU reference vs "GPU" / parallel / optimized) with a tolerance.
//   pass rule per element:   |gpu - cpu| <= atol + rtol * |cpu|        (NumPy's allclose rule, reference = cpu)
//   NaN rules:               NaN vs NaN = match;  NaN vs number = failure
//   Inf rules:               same-sign inf vs inf = match
//   also reports the max absolute error, max relative error and max error in ULPs (units in the last place).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <type_traits>

// Map a float's bit pattern to an integer such that neighbouring floats are neighbouring integers (and -0 == +0).
inline std::int64_t ordered_bits(float f) {
    std::int32_t i; std::memcpy(&i, &f, sizeof i);
    return i < 0 ? static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::min()) - i : i;
}
inline std::int64_t ordered_bits(double d) {
    std::int64_t i; std::memcpy(&i, &d, sizeof i);
    return i < 0 ? std::numeric_limits<std::int64_t>::min() - i : i;
}

// distance in ULPs between two finite numbers of the same type
template <class T>
std::int64_t ulp_distance(T a, T b) {
    std::int64_t x = ordered_bits(a), y = ordered_bits(b);
    return x > y ? x - y : y - x;
}

struct VerifyResult {
    std::size_t n = 0, n_fail = 0, n_nonfinite_mismatch = 0;
    double max_abs = 0, max_rel = 0;
    std::int64_t max_ulp = 0;
    std::size_t worst = 0;                    // index of the largest relative error
    double worst_cpu = 0, worst_gpu = 0;
    bool pass = true;
};

template <class T>
VerifyResult verify(const T* cpu, const T* gpu, std::size_t n, double rtol, double atol = 0.0,
                    const char* name = "result", bool verbose = true) {
    static_assert(std::is_floating_point_v<T>, "verify() is for float or double");
    VerifyResult r;
    r.n = n;
    for (std::size_t i = 0; i < n; ++i) {
        const double a = static_cast<double>(cpu[i]), b = static_cast<double>(gpu[i]);
        if (std::isnan(a) || std::isnan(b)) {                        // NaN: both or neither
            if (!(std::isnan(a) && std::isnan(b))) { ++r.n_fail; ++r.n_nonfinite_mismatch; r.pass = false; if (r.n_nonfinite_mismatch == 1) { r.worst = i; r.worst_cpu = a; r.worst_gpu = b; } }
            continue;
        }
        if (std::isinf(a) || std::isinf(b)) {                        // inf: must be the same infinity
            if (a != b) { ++r.n_fail; ++r.n_nonfinite_mismatch; r.pass = false; if (r.n_nonfinite_mismatch == 1) { r.worst = i; r.worst_cpu = a; r.worst_gpu = b; } }
            continue;
        }
        const double abs_err = std::fabs(b - a);
        const double rel_err = a != 0.0 ? abs_err / std::fabs(a) : (abs_err == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
        if (abs_err > r.max_abs) r.max_abs = abs_err;
        if (rel_err > r.max_rel) { r.max_rel = rel_err; if (r.n_nonfinite_mismatch == 0) { r.worst = i; r.worst_cpu = a; r.worst_gpu = b; } }
        const std::int64_t u = ulp_distance(cpu[i], gpu[i]);
        if (u > r.max_ulp) r.max_ulp = u;
        if (!(abs_err <= atol + rtol * std::fabs(a))) { ++r.n_fail; r.pass = false; }
    }
    if (verbose) {
        std::printf("[%-34s] %s  n=%zu  failures=%zu  max abs=%.3e  max rel=%.3e  max ulp=%lld", name, r.pass ? "PASS" : "FAIL", r.n,
                    r.n_fail, r.max_abs, r.max_rel, static_cast<long long>(r.max_ulp));
        if (!r.pass || r.max_rel > 0) std::printf("   worst @%zu: cpu=%.9g gpu=%.9g", r.worst, r.worst_cpu, r.worst_gpu);
        std::printf("\n");
    }
    return r;
}
```

The function returns a `VerifyResult` (pass flag, number of failures, max absolute, relative and ULP error, the index of the worst element) and prints one line. Rules built in: **NaN matches only NaN, an infinity matches only the same infinity, and a `0` reference needs `atol`.** (The curriculum's signature `verify(cpu, gpu, n, tol)` is the first four parameters; `atol`, a name and a verbosity flag are optional extras.)

```cpp
// verify_demo.cpp — using verify(): the same two result arrays judged by exact ==, by ULPs, and by tolerances.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "verify.h"

// plain sequential float sum (the "CPU reference") and a pairwise float sum (stand-in for a parallel / GPU reduction)
float sum_seq(const float* v, std::size_t n) { float s = 0; for (std::size_t i = 0; i < n; ++i) s += v[i]; return s; }
float sum_pair(const float* v, std::size_t n) {
    if (n <= 64) return sum_seq(v, n);
    std::size_t h = n / 2;
    return sum_pair(v, h) + sum_pair(v + h, n - h);
}

// a fast approximation of exp (range reduction + degree-4 polynomial for 2^f); think "__expf" under --use_fast_math
float fast_exp(float x) {
    float t = x * 1.44269504f;
    float n = std::floor(t);
    float f = t - n;
    float p = 1.0f + f * (0.693147181f + f * (0.240226507f + f * (0.0555041087f + f * 0.00961812911f)));
    return std::ldexp(p, static_cast<int>(n));
}

int main() {
    std::mt19937 rng(17);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);

    // ---- ULP distance sanity checks ----
    float one = 1.0f, next = std::nextafter(one, 2.0f);
    std::printf("ULP distance: 1.0f vs next float = %lld;   +0 vs -0 = %lld;   -denorm_min vs +denorm_min = %lld;   1.0f vs 1.0f = %lld\n\n",
                static_cast<long long>(ulp_distance(one, next)), static_cast<long long>(ulp_distance(0.0f, -0.0f)),
                static_cast<long long>(ulp_distance(-std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::denorm_min())),
                static_cast<long long>(ulp_distance(one, one)));

    // ---- 1. 2000 row sums of 10000 floats: sequential vs pairwise order ----
    const std::size_t rows = 2000, cols = 10000;
    std::vector<float> data(rows * cols);
    for (auto& x : data) x = U(rng);
    std::vector<float> cpu(rows), gpu(rows);
    for (std::size_t r = 0; r < rows; ++r) {
        cpu[r] = sum_seq(&data[r * cols], cols);
        gpu[r] = sum_pair(&data[r * cols], cols);
    }
    std::size_t exact_equal = 0;
    for (std::size_t r = 0; r < rows; ++r) exact_equal += cpu[r] == gpu[r];
    std::printf("1. row sums, sequential (cpu) vs pairwise (gpu); %zu of %zu rows are bit-identical\n", exact_equal, rows);
    verify(cpu.data(), gpu.data(), rows, 0.0, 0.0, "exact (rtol = 0)");
    verify(cpu.data(), gpu.data(), rows, 1e-7, 0.0, "rtol = 1e-7");
    verify(cpu.data(), gpu.data(), rows, 1e-6, 0.0, "rtol = 1e-6");
    verify(cpu.data(), gpu.data(), rows, 1e-5, 0.0, "rtol = 1e-5");

    // ---- 2. a real bug: row 777 forgets its last element ----
    std::vector<float> buggy = gpu;
    buggy[777] -= data[777 * cols + cols - 1];
    std::printf("\n2. the same, but row 777 forgot its last element (an off-by-one bug)\n");
    verify(cpu.data(), buggy.data(), rows, 1e-5, 0.0, "rtol = 1e-5 (tight)");
    verify(cpu.data(), buggy.data(), rows, 1e-3, 0.0, "rtol = 1e-3 (too loose?)");

    // ---- 3. an approximate function: ULPs are the wrong yardstick, relative error is the right one ----
    const std::size_t m = 100000;
    std::vector<float> xs(m), e_cpu(m), e_gpu(m);
    for (auto& x : xs) x = -10.0f + 20.0f * U(rng);
    for (std::size_t i = 0; i < m; ++i) { e_cpu[i] = std::exp(xs[i]); e_gpu[i] = fast_exp(xs[i]); }
    std::printf("\n3. exp(x) on 100000 values in [-10, 10]: std::exp (cpu) vs a fast polynomial approximation (gpu)\n");
    verify(e_cpu.data(), e_gpu.data(), m, 1e-6, 0.0, "rtol = 1e-6");
    verify(e_cpu.data(), e_gpu.data(), m, 1e-3, 0.0, "rtol = 1e-3");

    // ---- 4. NaN and inf handling ----
    std::vector<float> a = {1.0f, std::nanf(""), 3.0f, INFINITY, 5.0f};
    std::vector<float> b = {1.0f, std::nanf(""), 3.0f, INFINITY, 5.0f};
    std::printf("\n4. NaN / inf handling\n");
    verify(a.data(), b.data(), a.size(), 1e-6, 0.0, "NaN vs NaN, inf vs inf");
    b[1] = 2.0f;
    verify(a.data(), b.data(), a.size(), 1e-6, 0.0, "cpu NaN, gpu a number");
    b[1] = std::nanf(""); b[3] = -INFINITY;
    verify(a.data(), b.data(), a.size(), 1e-6, 0.0, "+inf vs -inf");

    // ---- 5. atol matters near zero ----
    std::vector<float> c = {0.0f, 1e-9f, 1.0f}, d = {1e-9f, 0.0f, 1.0f};
    std::printf("\n5. values near zero: relative error alone is useless there\n");
    verify(c.data(), d.data(), c.size(), 1e-6, 0.0, "rtol only");
    verify(c.data(), d.data(), c.size(), 1e-6, 1e-6, "rtol = 1e-6 + atol = 1e-6");
    return 0;
}
```

```bash
g++ -std=c++17 -O2 -Wall -Wextra verify_demo.cpp -o verify_demo && ./verify_demo
```

Output:

```
ULP distance: 1.0f vs next float = 1;   +0 vs -0 = 0;   -denorm_min vs +denorm_min = 2;   1.0f vs 1.0f = 0

1. row sums, sequential (cpu) vs pairwise (gpu); 46 of 2000 rows are bit-identical
[exact (rtol = 0)                  ] FAIL  n=2000  failures=1954  max abs=3.174e-02  max rel=6.368e-06  max ulp=65   worst @838: cpu=4983.76025 gpu=4983.72852
[rtol = 1e-7                       ] FAIL  n=2000  failures=1853  max abs=3.174e-02  max rel=6.368e-06  max ulp=65   worst @838: cpu=4983.76025 gpu=4983.72852
[rtol = 1e-6                       ] FAIL  n=2000  failures=1006  max abs=3.174e-02  max rel=6.368e-06  max ulp=65   worst @838: cpu=4983.76025 gpu=4983.72852
[rtol = 1e-5                       ] PASS  n=2000  failures=0  max abs=3.174e-02  max rel=6.368e-06  max ulp=65   worst @838: cpu=4983.76025 gpu=4983.72852

2. the same, but row 777 forgot its last element (an off-by-one bug)
[rtol = 1e-5 (tight)               ] FAIL  n=2000  failures=1  max abs=4.468e-01  max rel=8.963e-05  max ulp=915   worst @777: cpu=4984.78711 gpu=4984.34033
[rtol = 1e-3 (too loose?)          ] PASS  n=2000  failures=0  max abs=4.468e-01  max rel=8.963e-05  max ulp=915   worst @777: cpu=4984.78711 gpu=4984.34033

3. exp(x) on 100000 values in [-10, 10]: std::exp (cpu) vs a fast polynomial approximation (gpu)
[rtol = 1e-6                       ] FAIL  n=100000  failures=75772  max abs=1.231e+01  max rel=7.522e-04  max ulp=12620   worst @91142: cpu=0.00390619412 gpu=0.0039032558
[rtol = 1e-3                       ] PASS  n=100000  failures=0  max abs=1.231e+01  max rel=7.522e-04  max ulp=12620   worst @91142: cpu=0.00390619412 gpu=0.0039032558

4. NaN / inf handling
[NaN vs NaN, inf vs inf            ] PASS  n=5  failures=0  max abs=0.000e+00  max rel=0.000e+00  max ulp=0
[cpu NaN, gpu a number             ] FAIL  n=5  failures=1  max abs=0.000e+00  max rel=0.000e+00  max ulp=0   worst @1: cpu=nan gpu=2
[+inf vs -inf                      ] FAIL  n=5  failures=1  max abs=0.000e+00  max rel=0.000e+00  max ulp=0   worst @3: cpu=inf gpu=-inf

5. values near zero: relative error alone is useless there
[rtol only                         ] FAIL  n=3  failures=2  max abs=1.000e-09  max rel=inf  max ulp=814313567   worst @0: cpu=0 gpu=9.99999972e-10
[rtol = 1e-6 + atol = 1e-6         ] PASS  n=3  failures=0  max abs=1.000e-09  max rel=inf  max ulp=814313567   worst @0: cpu=0 gpu=9.99999972e-10
```

### What each test teaches

1. **Exact equality is the wrong test**: only 46 of 2000 row sums were bit-identical between sequential and pairwise order, and 1954 "failed" at `rtol = 0`. They are all *correct*. The observed maximum relative difference, `6.4e-6`, is **the size of the tolerance you must allow**: `rtol = 1e-5` passes. Notice the largest ULP difference, 65: for summations an ULP count is a poor yardstick, because the error depends on the *whole sum*, not on the final rounding.
2. **A tolerance that is too loose hides real bugs.** Row 777 dropped its last element (a genuine off-by-one). With `rtol = 1e-5` the bug is **caught** (1 failure, at exactly row 777). With `rtol = 1e-3` **it passes**: the bug's relative error (`9e-5`) is *below* the tolerance. **Choose the tolerance from the error you expect (here `6.4e-6`, justified by the order change), not from "something big enough that the test is green".** A good rule is the observed or predicted legitimate error plus a small safety factor (2 to 10), and then *also* test with an injected bug to confirm the test can fail.
3. **For approximate functions use relative error.** The fast `exp` has a worst relative error of `7.5e-4` (`1e-3` passes, `1e-6` fails), yet it is **12 620 ULPs** away at worst. ULPs are the right yardstick for *accurate* functions (a correctly rounded `sqrt` should be within 0 ULPs; a good `expf` within about 1 to 3), and meaningless for a deliberate approximation.
4. **Decide the NaN policy.** NaN versus NaN counts as a match (both implementations agree that the result is undefined); NaN versus a number is a failure; `+inf` versus `−inf` is a failure.
5. **Use `atol` near zero.** `0` versus `1e-9` has infinite relative error; a small absolute tolerance accepts it.

### Choosing a tolerance: a starting table

| Computation | Typical `rtol` for float | Why |
|---|---|---|
| elementwise `+ - * /`, `sqrt`, no accumulation | `0` to `1e-6` | correctly rounded, at most 1 ulp apart if FMA is the only difference |
| transcendentals (`exp`, `sin`, `log`) | `1e-6` to `1e-5` | library accuracy differs by a few ULPs; intrinsics (`__expf`) are looser |
| a reduction (sum, dot) over `n` elements | about `√n · 6e-8` (typical) up to `n · 6e-8` (worst case), times a condition factor `Σ abs(x) / abs(Σ x)` | error grows with `n` and with cancellation (dataset B) |
| matrix multiply, inner dimension `k` | `√k · 6e-8` to `k · 6e-8` | each output is a length-`k` dot product |
| fp16 / bf16 inputs, fp32 accumulate | `1e-3` to `1e-2` | the *inputs* are already rounded to 3 or 2 digits |

These are starting points, not guarantees: always compute the observed error on a case you trust and keep a margin.

---

## 24.10 The CUDA connection

Everything above maps directly onto kernel development. All CUDA code below is **untested reference** (no `nvcc` here).

| This chapter | In CUDA |
|---|---|
| non-associativity | GPU tree reductions, warp shuffles and per-block partials add in a different order from the CPU loop, so the results differ by about `1e-6` relative (float) |
| pairwise accuracy | the tree structure of a GPU reduction is *more* accurate than a serial CPU loop; if the CPU reference is the naive loop, a "mismatch" may be the CPU's error |
| float atomics | `atomicAdd(float*)` is **nondeterministic in order** (run-to-run differences) |
| FMA | `nvcc` fuses by default: `--fmad=false` to disable |
| fast math | `--use_fast_math`, `__expf`, `__fdividef`, `-ftz`, `-prec-div`, `-prec-sqrt` |
| NaN/inf | `isnan()`/`isinf()` in device code; a NaN in one thread poisons block and grid reductions |
| reduced precision | `__half`, `__nv_bfloat16`, tensor cores: store small, accumulate in fp32 |
| `verify()` | the harness that compares `cudaMemcpy`'d device results with a CPU reference |

### The verification harness (the part you will reuse in every project)

```cpp
// untested reference
std::vector<float> h_ref(n), h_out(n);
cpu_reference(h_in.data(), h_ref.data(), n);                   // the trusted serial version (or double precision)
my_kernel<<<blocks, threads>>>(d_in, d_out, n);
cudaMemcpy(h_out.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost);   // also checks the launch for errors (Chapter 25/27)
VerifyResult r = verify(h_ref.data(), h_out.data(), n, /*rtol=*/1e-5, /*atol=*/1e-8, "my_kernel");
if (!r.pass) { /* print r.worst, r.worst_cpu, r.worst_gpu and stop */ }
```

Make the reference as accurate as you can afford (double precision, or the pairwise sum): you want to measure **the kernel's** error, not the reference's.

### A deterministic block reduction

```cpp
// untested reference: no atomics; one partial per block, reduced in a fixed order
__global__ void block_partials(const float* in, float* partial, int n) {
    extern __shared__ float s[];
    float local = 0.0f;                                                   // register, fixed assignment of elements to threads
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) local += in[i];
    s[threadIdx.x] = local;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {          // fixed tree
        if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = s[0];                     // written to its own slot: no race, no atomic
}
// host (or a second kernel): sum partial[0..blocks) in index order -> same answer on every run
```

Every addition has a fixed partner: the result is **bit-identical run to run on the same GPU and launch configuration**. (It will still differ from the CPU, by the amount you can now estimate.)

---

## 24.11 Hands-On Labs

Set up once:

```bash
mkdir -p ~/cpp-for-cuda/ch24/lab && cd ~/cpp-for-cuda/ch24
```

### Lab 1 — Anatomy of a float (20 min)

Type in `fp_basics.cpp` (`-std=c++20`). Add `show_bits` calls for `0.2f`, `0.3f`, `-0.0f`, infinity and a NaN. Predict the exponent field of `100.0f` before running (hint: `100 = 1.5625 × 2⁶`).

### Lab 2 — Non-associativity (20 min)

Type in `non_assoc.cpp`. Find your own triple `(a, b, c)` with `(a + b) + c != a + (b + c)` by random search with small numbers like `0.1f`...`10.0f`. How often does it happen out of a million random triples?

### Lab 3 ⭐ — The summation lab (60 min)

Type in `summation.cpp` and run it. Then:

1. Add a **blocked pairwise** variant with base block sizes 8, 128 and 4096. How does the error change? Does the time?
2. Add **Neumaier's** variant (like Kahan, but it also handles a new term larger than the running sum). On dataset C, with a `float` compensation, compare it with Kahan and **explain the result** (hint: look at how large the compensation variable `c` grows).
3. Run the program with `-O3 -march=native` and with `-ffast-math` and compare every row with the default build. Which rows change?

### Lab 4 — Parallel order (30 min)

Type in `parallel_order.cpp`. Change the block size to 256 and then 65 536. Does the *bit-identical for every thread count* property still hold? Does the answer change between block sizes? Why?

### Lab 5 — FMA and fast math (30 min)

Type in `fma_demo.cpp` and `fast_math.cpp`. Build each with the flags of Section 24.6. Fill in a table of every output line for every build. Then compile `fast_math.cpp` with only `-fno-math-errno -fno-signed-zeros` (no `-ffast-math`) and see which lines change.

### Lab 6 — Special values and denormals (20 min)

Type in `special_values.cpp`. Change the denormal loop so the constant `b` is `1.0e-30f`: does the slowdown disappear? Then add the line `if (std::fabs(y) < 1.0e-30f) y = 0;` inside the loop. What do you get now, in speed and result?

### Lab 7 — Reduced precision (20 min)

Type in `half_precision.cpp`. Find the smallest `n` for which the fp16 accumulator stops growing when adding `0.1`. Then repeat with the addend `1.0` and compare with the "counting stuck at 2048" result.

### Lab 8 ⭐ — `verify()` (45 min)

Type in `lab/verify.h` and `lab/verify_demo.cpp`. Then:

1. Add a test comparing `float` row sums with a `double` reference, and one comparing `fast_exp` with `std::exp` using `max_ulp` as the criterion. Which tolerance would you pick for each, and why?
2. Add a `verify_report()` overload that prints a **histogram** of relative errors (decades from `1e-9` to `1e0`).
3. Inject a bug of your own (an off-by-one in a loop bound, a wrong index in a stencil) into a copy of the data and find the *loosest* `rtol` that still catches it.

### Lab 9 — Sanitize (10 min)

```bash
g++ -std=c++17 -g -O1 -fsanitize=address,undefined -pthread summation.cpp -o san1 && ./san1 > /dev/null && echo "summation clean"
g++ -std=c++17 -g -O1 -fsanitize=thread -pthread parallel_order.cpp -o san2 && ./san2 > /dev/null && echo "parallel_order clean"
```

---

## 24.12 Common Pitfalls

| # | Pitfall | Fix |
|---|---|---|
| 1 | Comparing floats with `==` | tolerance test: `abs(b - a) <= atol + rtol * abs(a)` |
| 2 | Expecting GPU = CPU bit for bit | compare with a justified tolerance; the *order* and *fusing* differ |
| 3 | Counting in a `float` | integers for counts; floats stop counting at 16 777 216 |
| 4 | Naive `s += x[i]` over millions of values | pairwise/tree, Kahan, or a `double` accumulator |
| 5 | Assuming "sort ascending" always helps | measure; it was the worst order on two datasets here |
| 6 | Tolerance too tight (false alarms) or too loose (hidden bugs) | derive it from the expected error, then test with an injected bug |
| 7 | Using a relative-only test near zero | add an `atol` |
| 8 | Subtracting nearly equal numbers (`1 - cos x`, `b*b - 4ac`) | rewrite the formula; use `expm1`, `log1p`, `hypot`, the stable quadratic |
| 9 | Variance as `E[x²] - E[x]²` | two-pass or Welford |
| 10 | `-ffast-math` everywhere | it can delete Kahan and `isnan`; enable single flags or validate with it |
| 11 | Float `atomicAdd` and expecting identical runs | per-block partials reduced in a fixed order |
| 12 | A reduction that depends on the thread count | fixed block size plus fixed combine tree |
| 13 | Ignoring NaN in a max/min reduction | decide the policy: `fmax`, or check `isnan` |
| 14 | Denormals in iterative or decaying code | clamp, offset, or flush-to-zero (and recheck the answer) |
| 15 | Accumulating in fp16/bf16 | store small, **accumulate in fp32** |
| 16 | Trusting the CPU "reference" blindly | make the reference accurate (`double`, pairwise); the naive float loop has the largest error |
| 17 | Comparing a build with FMA to one without and calling the difference a bug | `-ffp-contract=off` / `--fmad=false` to compare like with like |
| 18 | Comparing `_Float16` expressions without rounding | assign to a `_Float16` variable first (excess-precision evaluation) |
| 19 | Timing differences of a few ms on a noisy machine | repeat; only large ratios mean anything |

---

## 24.13 Exercises

### Easy

1. What is the ULP of a `float` near `1000.0`? Near `1e7`? (Use the table in Section 24.2: the ULP doubles each time the exponent grows by one.)
2. Why does `0.1f + 0.2f == 0.3f` print `yes` while the `double` version prints `no`? What does that tell you about using `==`?
3. A loop `for (float x = 0; x < 20000000; x += 1.0f)` never ends. Why? (Check it with a counter, not by running it forever.)
4. In `verify()`, what is the verdict for `cpu = 0`, `gpu = 1e-12`, `rtol = 1e-5`, `atol = 0`? For `atol = 1e-9`?

### Medium

5. Implement **pairwise summation** with a base case of `B` elements and measure error against a `long double` reference for `B = 1, 8, 64, 1024`. Plot error against `B`.
6. Implement **Neumaier** summation and run it on dataset C with a `float` compensation. In my run the result was off by about 2000 while Kahan was exact. Find out why, and then try a `double` compensation.
7. Make `sum_reproducible` use the fixed tree over *every* 256 elements, then over every 65 536. Confirm bit-identical results across thread counts for both, and compare the accuracy of the two block sizes.
8. Write a function `welford_variance(const float*, n)` and compare it with `E[x²] − E[x]²` on data with a large mean and a small variance (for example `1e4 + 0.01·N(0,1)`, 1M values). Which one yields a negative variance?

### Challenging

9. Write a **compensated dot product** (`Dot2`) using the `fmaf` error-free product `e = fmaf(a, b, -p)` plus a compensated sum, and show it matches a `double` reference to full float precision on random data of length 1M, including data with cancellation.
10. Extend `verify()` to a `verify_ulp()` that fails when the maximum ULP distance exceeds a limit, and use it to compare `std::sqrt(float)` against `static_cast<float>(std::sqrt(double))` over 10 million random values. What is the maximum ULP error you observe? (Correctly rounded `sqrt` should give **0**.)
11. Implement a **cancellation-resistant sum** by sorting by magnitude into buckets by exponent (or using the Shewchuk exact summation / `std::frexp` bucket method), and compare it with Kahan on dataset B.

---

## 24.14 Quiz

1. How many significant bits does a `float` have, and what is its machine epsilon?
2. Why is `0.1f` not exactly `0.1`?
3. Why can a `float` not count past 16 777 216?
4. Give an example showing that floating-point addition is not associative.
5. What is absorption, and what summation order reduces it?
6. What is catastrophic cancellation? Give a formula where it occurs and how to avoid it.
7. Why does pairwise summation have a smaller error bound than sequential summation, with no extra additions?
8. What does Kahan summation do, and what compiler flag breaks it?
9. Why does the result of a parallel reduction depend on the thread count? How do you make it independent of the thread count?
10. Why does a kernel using `atomicAdd(float*)` give slightly different results on different runs?
11. What is FMA, and why can it change a result?
12. Name three things `-ffast-math` allows the compiler to do that can change the behaviour of your program.
13. Why is `isnan(x)` unreliable under `-ffast-math`?
14. Why is `max` over data containing a NaN order-dependent?
15. In mixed precision, why should you accumulate in `float` and not in fp16?
16. When is relative error a bad measure? When are ULPs a bad measure?
17. Why can a tolerance of `1e-3` be dangerous in a test?

<details><summary><b>Answers</b></summary>

1. 24 significant bits (23 stored plus an implicit leading 1). Machine epsilon is `2⁻²³ ≈ 1.19e-7`, the gap between 1.0 and the next float (the rounding error per operation is at most half of that relative to the result, `u = 2⁻²⁴ ≈ 6e-8`).
2. `0.1` has no finite binary expansion (like 1/3 in decimal), so the stored value is the nearest representable float, `0.100000001490116…`.
3. Above `2²⁴ = 16 777 216` the spacing between floats is 2, so `x + 1` rounds back to `x` and the counter stops.
4. With `a = 1e8f`, `b = −1e8f`, `c = 1`: `(a + b) + c = 1` but `a + (b + c) = 0`, because `b + c` rounds to `−1e8f`.
5. Absorption is a small number being lost when added to a large one (`1e8f + 1.0f == 1e8f`). Adding numbers of similar magnitude first (small ones to each other, as pairwise summation does) reduces it. (Sorting ascending is a heuristic, and it was the worst order for some datasets here.)
6. Subtracting two nearly equal numbers cancels the accurate leading digits and leaves rounding noise. Examples: `(1 − cos x)/x²` for small `x`, or `(−b + √(b²−4ac))/2a` when `b²≫4ac`. Rewrite algebraically (`2sin²(x/2)/x²`, or compute the small root as `2c/(−b − √D)`).
7. In pairwise summation each value takes part in only about `log₂ n` additions on its way to the root instead of up to `n` in a serial chain, so the worst-case error bound grows with `log₂ n` instead of `n`. The number of additions is the same, `n − 1`.
8. It carries the rounding error of each addition forward in a compensation variable and adds it back into the next term, which keeps the total error bounded independently of `n`. `-ffast-math` (reassociation) lets the compiler simplify `(t − s) − y` to 0 and removes the compensation.
9. Chunks of different sizes give different partial sums and combination order, hence different rounding. To make it independent of the thread count, split into fixed-size blocks regardless of the thread count, sum each block serially, and combine the block sums in a fixed tree: the threads only decide *who* computes a block, not *what* is added to what.
10. Float addition is not associative, and with atomics the order in which threads' additions are applied is decided by timing, which changes from run to run.
11. Fused multiply-add computes `a*b + c` with a single rounding, keeping the product exact internally. The result can differ in the last bits from a separate multiply and add (two roundings), and in the example it changed `0` to `5.96e-8`.
12. Examples: reassociate floating-point operations (changing summation order), assume no NaN/inf (`-ffinite-math-only`), flush denormals to zero, use reciprocal approximations for division, and ignore the sign of zero.
13. With `-ffinite-math-only` the compiler assumes NaN never occurs, so it can fold `isnan(x)` to `false` and remove the check.
14. Every comparison with NaN is false, so `(a < b) ? b : a` returns different operands depending on where the NaN is in the sequence of comparisons, and different reduction orders (serial, tree) therefore produce NaN or a number.
15. An fp16 accumulator has only 11 significant bits, so once the running sum is large the addends are below half an ulp and are absorbed (the sum stalled at 256 in the example), and fp16 also overflows above 65 504. A float accumulator has 24 bits and a huge range.
16. Relative error is bad when the reference value is zero or tiny (use an absolute tolerance too). ULPs are a bad measure for sums and approximations, where the error depends on the whole computation or on a deliberate accuracy trade-off.
17. It may exceed the size of a real bug's effect: row 777's missing element had a relative error of `9e-5`, so `rtol = 1e-3` passed it. Choose the tolerance from the expected legitimate error and check that the test fails when you inject a bug.

</details>

---

## 24.15 Cheat Sheet

```
FLOAT        1 sign | 8 exponent | 23 mantissa (24 significant bits)     eps = 1.19e-7   u = 6e-8 per rounding
DOUBLE       1 | 11 | 52 (53 bits)                                       eps = 2.2e-16
ULP          gap between neighbouring floats: 1.2e-7 near 1, 0.06 near 1e6, 2 near 1.7e7.   float counts stop at 16,777,216
FP16         10-bit mantissa, max 65504     BF16: 7-bit mantissa, float range      -> store small, ACCUMULATE IN FLOAT

ADDITION IS NOT ASSOCIATIVE:   (a+b)+c != a+(b+c)        -> order matters -> parallel != serial
ABSORPTION     big + small = big          add similar magnitudes together (pairwise / tree)
CANCELLATION   a - b with a ~ b           rewrite the formula (1-cos x -> 2sin^2(x/2); stable quadratic)

SUMMING        naive: error ~ n*u*sum|x| (worst), biased data can approach it
               pairwise / tree: ~ log2(n)*u*sum|x|, free     Kahan: ~ u*sum|x|, 2-4x slower     double accumulator: simplest
REPRODUCIBLE   fixed block size + fixed combine tree (independent of thread count);  float atomicAdd is NOT deterministic

FMA            a*b+c with ONE rounding. Same source, different bits.   host: -ffp-contract=off   nvcc: --fmad=false
-ffast-math    reassociation, no NaN/inf, flush denormals: can DELETE Kahan and isnan.    nvcc: --use_fast_math, __expf, -ftz
SPECIAL        NaN != NaN; NaN poisons reductions (max is order dependent: use fmax or check isnan)
               denormals: ~20-30x slower on this CPU; -0 == +0 but 1/-0 = -inf

COMPARE        pass if  abs(b - a) <= atol + rtol * abs(a)          never ==
               relative error for sums & approximations; ULPs only for accurate functions; atol near zero
               tolerance from the EXPECTED error (+ margin), then inject a bug to prove the test can fail
verify(cpu, gpu, n, rtol, atol, name)   -> pass, failures, max abs / rel / ulp, worst index
```

### Host → CUDA mapping

| CPU (this chapter) | CUDA |
|---|---|
| sequential vs tree summation | CPU loop vs GPU block tree: expect differences of order `1e-6` relative |
| `-ffp-contract=off` | `nvcc --fmad=false` |
| `-ffast-math` | `nvcc --use_fast_math`, `__expf`, `__fdividef`, `-ftz=true` |
| fixed-block reproducible reduction | per-block partials into an array, reduced in a fixed order |
| atomic float accumulator (nondeterministic) | `atomicAdd(float*)` |
| `_Float16`, emulated bf16 | `__half`, `__nv_bfloat16`, tensor cores (fp32 accumulate) |
| `verify(cpu, gpu, n, tol)` | compare `cudaMemcpy`'d output with a CPU reference after every kernel |
| `isnan` / `isinf` checks | the same, in device code or on the host after the copy |

**Next:** Chapter 25 — Timing, Profiling and Debugging
