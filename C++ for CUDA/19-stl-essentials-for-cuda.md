# Chapter 19 — STL Essentials for CUDA Work

> **Part 2 — Modern C++ for CUDA Host and Device Code** · Prerequisites: Chapters 1–18 · Estimated time: 5–6 hours

You have the language tools: classes, RAII, templates, lambdas. This chapter covers the part of the standard library you will use in **every** CUDA program: `std::vector` for host buffers, `std::array` and `std::span` for views, `<algorithm>` and `<numeric>` for the CPU reference versions of your kernels, and `<random>` for test data. Thrust was designed as "the STL for the GPU", so every name you learn here reappears there.

---

## Learning Objectives

After this chapter you can:

- Use **`std::vector`** correctly as a host buffer: `size` vs `capacity`, `reserve` vs `resize`, `.data()`, invalidation, flat 2D layout.
- Avoid the **`vector<bool>`** trap and the **`vector<vector<T>>`** performance trap.
- Use **`std::array`** and **`std::span`** (C++20) to pass "pointer + length" safely.
- Read **iterators** and half-open ranges `[begin, end)`, and know which iterator category each algorithm needs.
- Use `sort`, `transform`, `fill`, `copy`, `iota`, `min_element`, `count_if`, `stable_partition`, `remove_if` + `erase`.
- Use `accumulate`, `reduce`, `transform_reduce`, `inclusive_scan`, `exclusive_scan`, and avoid the **`accumulate` init-type trap**.
- Write **C++20 ranges/views** pipelines.
- Generate **reproducible test data** with `<random>`, and know why `std::*_distribution` is not reproducible across libraries.
- Build a **CPU reference library**: map, reduce, scan, sort and a comparison helper, plus a seeded data generator.
- Map each STL call to its **Thrust** equivalent.

All programs were compiled with `g++ 13.3` (`-std=c++17 -O2 -Wall -Wextra`; `array_span.cpp` and `ranges20.cpp` use `-std=c++20`) and run, and are clean under ASan and UBSan. Outputs are real. Sections that need `nvcc` are marked **untested reference**.

---

## 19.1 Why the STL matters for CUDA

Almost every CUDA program has the same shape:

```
1. allocate host data          →  std::vector<float> h(n);
2. fill it                     →  std::iota, std::transform, <random>
3. copy to device              →  cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice);
4. run the kernel
5. copy back
6. compare with a CPU result   →  std::transform / std::accumulate / std::inclusive_scan / std::sort
```

Steps 1, 2 and 6 are pure STL. Step 6 is the one that matters most: **a GPU result without a trusted CPU reference is a guess.**

| STL (host) | Thrust (device) |
|---|---|
| `std::vector<T>` | `thrust::host_vector<T>`, `thrust::device_vector<T>` |
| `std::transform` | `thrust::transform` |
| `std::reduce`, `std::accumulate` | `thrust::reduce` |
| `std::inclusive_scan`, `std::exclusive_scan` | `thrust::inclusive_scan`, `thrust::exclusive_scan` |
| `std::sort`, `std::stable_sort` | `thrust::sort`, `thrust::stable_sort` |
| `std::iota` | `thrust::sequence` |
| `std::fill`, `std::copy` | `thrust::fill`, `thrust::copy` |
| `std::count_if`, `std::partition` | `thrust::count_if`, `thrust::partition` |

---

## 19.2 `std::vector`

```cpp
// vector_basics.cpp — std::vector as the host-side array: size vs capacity, .data(), invalidation, the bool trap
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    // ── size vs capacity: how a vector grows ──
    std::vector<float> v;
    std::printf("growth by push_back (capacity after each reallocation):\n  ");
    std::size_t last_cap = v.capacity();
    int reallocs = 0;
    for (int i = 0; i < 100; ++i) {
        v.push_back(float(i));
        if (v.capacity() != last_cap) { std::printf("%zu ", v.capacity()); last_cap = v.capacity(); ++reallocs; }
    }
    std::printf("\n  100 push_backs caused %d reallocations\n", reallocs);

    std::vector<float> r;
    r.reserve(100);                                        // allocate ONCE, size stays 0
    const float* before = r.data();
    for (int i = 0; i < 100; ++i) r.push_back(float(i));
    std::printf("with reserve(100): size=%zu capacity=%zu, buffer moved: %s\n", r.size(), r.capacity(), r.data() == before ? "no" : "yes");

    // reserve vs resize
    std::vector<int> a, b;
    a.reserve(10);                                         // capacity 10, size 0: no elements exist
    b.resize(10);                                          // size 10: ten zero-initialised elements
    std::printf("reserve(10): size=%zu cap=%zu | resize(10): size=%zu cap=%zu, b[9]=%d\n", a.size(), a.capacity(), b.size(), b.capacity(), b[9]);
#ifdef TRY_RESERVE_THEN_INDEX
    a[3] = 1;                                              // undefined behavior: element 3 does not exist (size is 0)
#endif

    // ── .data(): the pointer you give to cudaMemcpy / any C API ──
    std::vector<float> host(8);
    for (int i = 0; i < 8; ++i) host[i] = float(i * i);
    float device_pretend[8];                               // stands in for device memory
    std::memcpy(device_pretend, host.data(), host.size() * sizeof(float));      // cudaMemcpy(d, h.data(), n*sizeof(float), ...)
    std::printf("memcpy from .data(): device_pretend[7] = %g; sizeof bytes = %zu\n", device_pretend[7], host.size() * sizeof(float));

    // ── iterator / pointer invalidation ──
    std::vector<int> g{1, 2, 3};
    int* p = &g[0];
    std::printf("pointer before growth: *p = %d\n", *p);
    g.reserve(1000);                                       // reallocation: p now dangles
    std::printf("buffer moved by reserve(1000): %s (p must not be used any more)\n", p == g.data() ? "no" : "yes");
#ifdef TRY_USE_STALE
    std::printf("%d\n", *p);                                // use-after-free: ASan reports heap-use-after-free
#endif

    // ── 2D data: one flat vector, index yourself (this is how you will lay out matrices for the GPU) ──
    const int rows = 3, cols = 4;
    std::vector<float> m(rows * cols);
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j) m[i * cols + j] = float(10 * i + j);
    std::printf("flat 3x4 matrix: m[2][1] = m[2*4+1] = %g; contiguous bytes = %zu\n", m[2 * cols + 1], m.size() * sizeof(float));
    std::vector<std::vector<float>> nested(rows, std::vector<float>(cols));
    const bool contiguous = (nested[1].data() == nested[0].data() + cols);    // would be true for a flat array
    std::printf("vector<vector<float>>: row1 directly follows row0 in memory? %s (each row is its own allocation)\n", contiguous ? "yes" : "no");

    // ── the vector<bool> trap ──
    std::vector<bool> flags(8, true);
    std::printf("sizeof(vector<bool>[0] proxy) = %zu, vector<bool> uses bits, not bytes\n", sizeof(flags[0]));
#ifdef TRY_BOOL_DATA
    bool* raw = flags.data();                              // error: vector<bool> has no data()
    (void)raw;
#endif
    std::vector<unsigned char> good_flags(8, 1);           // use this when you need a real array of flags
    std::printf("vector<unsigned char>::data() works: %d\n", int(good_flags.data()[3]));

    // ── emplace_back vs push_back, and clear() keeps capacity ──
    std::vector<std::pair<int, float>> pairs;
    pairs.emplace_back(1, 2.5f);                           // constructs in place from the arguments
    pairs.push_back({2, 3.5f});
    pairs.clear();
    std::printf("after clear(): size=%zu capacity=%zu (memory is kept)\n", pairs.size(), pairs.capacity());
    pairs.shrink_to_fit();                                 // request: give memory back (non-binding)
    std::printf("after shrink_to_fit(): capacity=%zu\n", pairs.capacity());
}
```

Output:

```
growth by push_back (capacity after each reallocation):
  1 2 4 8 16 32 64 128 
  100 push_backs caused 8 reallocations
with reserve(100): size=100 capacity=100, buffer moved: no
reserve(10): size=0 cap=10 | resize(10): size=10 cap=10, b[9]=0
memcpy from .data(): device_pretend[7] = 49; sizeof bytes = 32
pointer before growth: *p = 1
buffer moved by reserve(1000): yes (p must not be used any more)
flat 3x4 matrix: m[2][1] = m[2*4+1] = 21; contiguous bytes = 48
vector<vector<float>>: row1 directly follows row0 in memory? no (each row is its own allocation)
sizeof(vector<bool>[0] proxy) = 16, vector<bool> uses bits, not bytes
vector<unsigned char>::data() works: 1
after clear(): size=0 capacity=2 (memory is kept)
after shrink_to_fit(): capacity=0
```

### Size vs capacity

A vector owns a heap buffer (**capacity** elements) and uses the first **size** of them.

- `push_back` doubles the capacity when it runs out (libstdc++: `1 2 4 8 ... 128`), copying or moving every element into a new buffer. 100 insertions caused **8 reallocations**.
- `reserve(n)` allocates capacity **once**; the size stays `0`. With `reserve(100)` the buffer never moved.
- `resize(n)` changes the **size**: it creates `n` value-initialised elements (`b[9]` is `0`). **`reserve` does not create elements**: writing `a[3] = 1` after `a.reserve(10)` is undefined behavior (compile with `-D_GLIBCXX_ASSERTIONS` to see a clear assertion: `Assertion '__n < this->size()' failed`).
- `clear()` destroys the elements but **keeps the memory** (`capacity=2` after `clear()`). `shrink_to_fit()` asks to release it (non-binding, but honored here).

**Rule:** if you know the final size, `reserve` before a `push_back` loop, or construct with the size (`std::vector<float> h(n)`) and assign by index.

### `.data()` and `cudaMemcpy`

```cpp
std::vector<float> h(n);
cudaMemcpy(d_ptr, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);   // note: bytes, not elements
```

`h.data()` returns a `float*` to the contiguous buffer (use `&h[0]` only if you know the vector is non-empty; `.data()` is always safe). The size argument is in **bytes**: `h.size() * sizeof(float)`. The output shows `32` for 8 floats. Forgetting `sizeof(float)` is one of the classic first bugs.

### Invalidation

Anything that may reallocate (`push_back`, `insert`, `resize`, `reserve` beyond capacity) **invalidates** every pointer, reference and iterator into the vector. After `reserve(1000)`, the old pointer `p` no longer pointed at the buffer (`buffer moved: yes`). With AddressSanitizer (`-DTRY_USE_STALE`):

```
ERROR: AddressSanitizer: heap-use-after-free on address 0x502000000070 ...
READ of size 4 ...
freed by thread T0 here: ...
```

This is the same bug as the dangling lambda capture of Chapter 18. In CUDA code it appears as "I took `h.data()`, then `push_back`ed, then copied from the stale pointer".

### 2D data: one flat vector

A `rows × cols` matrix on the GPU is **one contiguous buffer** indexed `i * cols + j`. Use one flat `std::vector<float>`:

```cpp
std::vector<float> m(rows * cols);
m[i * cols + j] = ...;
```

`std::vector<std::vector<float>>` is **not contiguous**: every row is its own heap allocation (the output shows row 1 does *not* directly follow row 0). You cannot `cudaMemcpy` it in one call, and it is slower on the CPU too (Chapter 21).

### The `vector<bool>` trap

`std::vector<bool>` is a special, bit-packed container: its elements are **proxy objects** (`sizeof` = 16 here), there is no `.data()` returning `bool*`:

```
-DTRY_BOOL_DATA : error: use of deleted function 'void std::vector<bool, _Alloc>::data()'
```

Use `std::vector<unsigned char>` (or `uint8_t`) for flag arrays you want to copy to the device.

### `emplace_back` vs `push_back`

`emplace_back(args...)` constructs the element **in place** from the arguments (perfect forwarding, Chapter 17); `push_back` takes an already-built object (copy or move). For small types the difference is negligible; for heavy objects `emplace_back` avoids a temporary.

> 🎯 **CUDA alert.** `thrust::host_vector<T>` and `thrust::device_vector<T>` behave like `std::vector<T>`: `size()`, `resize()`, `operator[]`. But `device_vector[i]` on the host does a **tiny device-to-host copy each time**. Loops that read `device_vector` elements one by one are catastrophically slow. Copy to a host vector first.

---

## 19.3 `std::array` and `std::span`

```cpp
// array_span.cpp — std::array (fixed size, on the stack) and std::span (a non-owning view). Compile with -std=c++20.
#include <array>
#include <cstdio>
#include <span>
#include <vector>

// The old way: a raw pointer and a separate length. Nothing connects them.
float sum_ptr(const float* p, std::size_t n) { float s = 0; for (std::size_t i = 0; i < n; ++i) s += p[i]; return s; }

// The span way: pointer and length travel together
float sum_span(std::span<const float> v) { float s = 0; for (float x : v) s += x; return s; }

// A span can also fix the size at compile time
float dot3(std::span<const float, 3> a, std::span<const float, 3> b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

void scale_in_place(std::span<float> v, float k) { for (float& x : v) x *= k; }   // span<float> (not const) allows writing

// A "launch config" known at compile time
constexpr std::array<int, 3> kBlock{16, 16, 1};

int main() {
    // ── std::array ──
    std::array<float, 4> a{1, 2, 3, 4};                    // size is part of the TYPE; no heap allocation
    std::printf("std::array<float,4>: size=%zu sizeof=%zu (== 4 floats, no hidden pointer)\n", a.size(), sizeof(a));
    std::printf("a.data()[2] = %g, a.front() = %g, a.back() = %g\n", a.data()[2], a.front(), a.back());
    static_assert(kBlock[0] * kBlock[1] * kBlock[2] == 256, "constexpr array, checked at compile time");
    std::printf("constexpr kBlock = %d x %d x %d = %d threads\n", kBlock[0], kBlock[1], kBlock[2], kBlock[0] * kBlock[1] * kBlock[2]);
    std::array<float, 4> b = a;                            // copying an array copies the elements (a C array cannot do this)
    b[0] = 100;
    std::printf("copy is independent: a[0]=%g b[0]=%g\n", a[0], b[0]);
    std::printf("a.at(1) = %g\n", a.at(1));
#ifdef TRY_AT_OUT_OF_RANGE
    a.at(9);                                               // throws std::out_of_range
#endif

    // ── std::span: one parameter type for vector, array and C array ──
    std::vector<float> v{10, 20, 30, 40, 50};
    float c_array[3] = {1, 2, 3};
    std::printf("sum_ptr(v.data(), v.size()) = %g\n", sum_ptr(v.data(), v.size()));
    std::printf("sum_span(vector)            = %g\n", sum_span(v));
    std::printf("sum_span(array)             = %g\n", sum_span(a));
    std::printf("sum_span(C array)           = %g\n", sum_span(c_array));

    // ── subspan: windows into the same memory, no copy ──
    std::span<float> all(v);
    auto middle = all.subspan(1, 3);                       // elements 1,2,3
    auto first2 = all.first(2);
    auto last2  = all.last(2);
    scale_in_place(middle, 0.1f);                          // writes through to the vector
    std::printf("after scaling middle by 0.1: v = %g %g %g %g %g\n", v[0], v[1], v[2], v[3], v[4]);
    std::printf("first(2) size %zu, last(2)[1] = %g, middle.size() = %zu, sizeof(span) = %zu (pointer + length)\n",
                first2.size(), last2[1], middle.size(), sizeof(all));

    // ── static extent: wrong sizes fail at COMPILE time ──
    std::array<float, 3> p{1, 2, 3}, q{4, 5, 6};
    std::printf("dot3(array<3>, array<3>) = %g\n", dot3(p, q));
#ifdef TRY_WRONG_EXTENT
    dot3(p, a);                                            // a has 4 elements: no conversion to span<const float, 3>
#endif

    // ── the span trap: it does not own anything ──
    std::span<float> dangling;
    {
        std::vector<float> temp{1, 2, 3};
        dangling = std::span<float>(temp);
    }                                                      // temp is destroyed: `dangling` points at freed memory
    std::printf("dangling.size() still says %zu, but reading it would be use-after-free\n", dangling.size());
}
```

Compile with `g++ -std=c++20 -O2 -Wall -Wextra array_span.cpp`. Output:

```
std::array<float,4>: size=4 sizeof=16 (== 4 floats, no hidden pointer)
a.data()[2] = 3, a.front() = 1, a.back() = 4
constexpr kBlock = 16 x 16 x 1 = 256 threads
copy is independent: a[0]=1 b[0]=100
a.at(1) = 2
sum_ptr(v.data(), v.size()) = 150
sum_span(vector)            = 150
sum_span(array)             = 10
sum_span(C array)           = 6
after scaling middle by 0.1: v = 10 2 3 4 50
first(2) size 2, last(2)[1] = 50, middle.size() = 3, sizeof(span) = 16 (pointer + length)
dot3(array<3>, array<3>) = 32
dangling.size() still says 3, but reading it would be use-after-free
```

### `std::array<T, N>`

A **fixed-size** array whose size is part of its **type**. It lives inline (on the stack or inside its parent object), so `sizeof` is exactly `N * sizeof(T)` and there is no heap allocation. Unlike a C array it can be copied and returned, and it knows its size. `at(i)` is bounds-checked and throws `std::out_of_range`:

```
-DTRY_AT_OUT_OF_RANGE :
terminate called after throwing an instance of 'std::out_of_range'
  what():  array::at: __n (which is 9) >= _Nm (which is 4)
```

It works in `constexpr` code (`kBlock`), which is how you write launch configurations. Use it for **small, fixed-size** data: a 3-vector, a block shape, a table of 8 coefficients. Use `std::vector` when the size is only known at run time.

### `std::span<T>` (C++20): a non-owning view

A `span` is **a pointer plus a length**, `sizeof` = 16. It does not own the data and does no copying. One function parameter type accepts a `vector`, an `array` or a C array (see the three `sum_span` calls) and replaces the error-prone `(const float* p, size_t n)` pair.

| Feature | Example |
|---|---|
| Read-only view | `std::span<const float>` |
| Writable view | `std::span<float>` |
| Sub-views, no copy | `all.subspan(1, 3)`, `all.first(2)`, `all.last(2)` |
| Writing through a view modifies the source | `scale_in_place(middle, 0.1f)` changed `v[1..3]` |
| Fixed size, checked at compile time | `std::span<const float, 3>` |

Passing a 4-element array where `span<const float, 3>` is expected is a **compile error**:

```
-DTRY_WRONG_EXTENT : error: could not convert 'a' from 'std::array<float, 4>' to 'std::span<const float, 3>'
```

### The span trap

A span **does not own** anything. When the vector in the inner block died, `dangling` still reported `size() == 3` and pointed at freed memory. Treat a span like a pointer: its lifetime must be shorter than the data's.

> 🎯 **CUDA alert.** C++20 `std::span` works in host code. In device code use your own tiny `struct View { float* data; int n; }` or `cuda::std::span` (libcu++); a plain `struct` of pointer + length is trivially copyable and can be passed to a kernel by value, as in Chapter 17's lab. For fixed-size data in kernels, prefer `cuda::std::array` (device-ready) or a plain C array inside a `struct`; whether `std::array` members work in device code depends on your toolkit and flags, so check before relying on it.

---

## 19.4 Iterators and algorithms

An **iterator** is a generalised pointer: `*it` reads the element, `++it` moves on. A **range** is `[begin, end)`, a **half-open** interval: `begin` is included, `end` is one past the last element and is never dereferenced. `v.end() - v.begin()` is the size.

```cpp
// algorithms.cpp — <algorithm> and <numeric>: the CPU twins of Thrust
#include <algorithm>
#include <cstdio>
#include <iterator>
#include <list>
#include <numeric>
#include <vector>

template <typename C>
void show(const char* label, const C& c) {
    std::printf("%-30s:", label);
    for (auto x : c) std::printf(" %g", double(x));
    std::printf("\n");
}

int main() {
    // ── Iterators: a generalised pointer. [begin, end) is a HALF-OPEN range ──
    std::vector<int> v(8);
    std::iota(v.begin(), v.end(), 1);                      // fill with 1, 2, 3, ... (like thrust::sequence)
    show("iota(1..)", v);

    std::vector<int> w(8);
    std::transform(v.begin(), v.end(), w.begin(), [](int x) { return x * x; });   // map (thrust::transform)
    show("transform x*x", w);

    std::fill(w.begin(), w.begin() + 3, -1);               // fill a sub-range (thrust::fill)
    show("fill first 3 with -1", w);

    std::vector<int> c(v.size());
    std::copy(v.begin(), v.end(), c.begin());              // copy (thrust::copy)
    std::reverse(c.begin(), c.end());
    show("copy then reverse", c);

    std::sort(c.begin(), c.end());                         // sort (thrust::sort)
    show("sort", c);

    auto mn = std::min_element(w.begin(), w.end());        // returns an ITERATOR, not a value
    auto mx = std::max_element(w.begin(), w.end());
    std::printf("min_element -> value %d at index %td; max_element -> value %d at index %td\n", *mn, mn - w.begin(), *mx, mx - w.begin());

    // find, count_if, any/all, partition
    auto it = std::find(v.begin(), v.end(), 5);
    std::printf("find(5) -> index %td; find(99) == end: %d\n", it - v.begin(), int(std::find(v.begin(), v.end(), 99) == v.end()));
    std::printf("count_if(even) = %td, all_of(>0) = %d, any_of(>7) = %d\n",
                std::count_if(v.begin(), v.end(), [](int x) { return x % 2 == 0; }),
                int(std::all_of(v.begin(), v.end(), [](int x) { return x > 0; })),
                int(std::any_of(v.begin(), v.end(), [](int x) { return x > 7; })));
    std::vector<int> p = v;
    auto split = std::stable_partition(p.begin(), p.end(), [](int x) { return x % 2 == 0; });   // evens first (thrust::partition)
    show("stable_partition evens first", p);
    std::printf("partition point is at index %td\n", split - p.begin());

    // erase-remove idiom: remove_if only MOVES elements; erase shrinks the vector
    std::vector<int> r = v;
    auto new_end = std::remove_if(r.begin(), r.end(), [](int x) { return x % 3 == 0; });
    std::printf("after remove_if (before erase): size %zu; after erase: ", r.size());
    r.erase(new_end, r.end());
    std::printf("size %zu\n", r.size());
    show("remaining", r);

    // ── <numeric> ──
    std::printf("\n<numeric>:\n");
    std::vector<float> f{0.5f, 1.5f, 2.5f, 3.5f};
    float good = std::accumulate(f.begin(), f.end(), 0.0f);   // init is FLOAT: sum stays float
    int   bad  = std::accumulate(f.begin(), f.end(), 0);      // init is INT: every partial sum is truncated to int!
    std::printf("accumulate(…, 0.0f) = %g   accumulate(…, 0) = %d  <-- the init's type is the accumulator's type\n", good, bad);
    std::printf("reduce (unspecified order) = %g,  transform_reduce dot = %g\n",
                std::reduce(f.begin(), f.end(), 0.0f),
                std::transform_reduce(f.begin(), f.end(), f.begin(), 0.0f));          // sum of squares

    std::vector<int> in{3, 1, 4, 1, 5, 9, 2, 6};
    std::vector<int> inc(in.size()), exc(in.size());
    std::inclusive_scan(in.begin(), in.end(), inc.begin());           // out[i] = in[0] + ... + in[i]
    std::exclusive_scan(in.begin(), in.end(), exc.begin(), 0);        // out[i] = in[0] + ... + in[i-1]
    show("input", in);
    show("inclusive_scan", inc);
    show("exclusive_scan (init 0)", exc);
    std::vector<int> diff(in.size());
    std::adjacent_difference(inc.begin(), inc.end(), diff.begin());   // the inverse of an inclusive scan
    show("adjacent_difference(inc)", diff);

    // Iterator categories decide which algorithm you may call
    std::printf("\nrandom access: v.begin()+3 -> %d;  std::distance = %td;  std::next(begin, 2) -> %d\n",
                *(v.begin() + 3), std::distance(v.begin(), v.end()), *std::next(v.begin(), 2));
#ifdef TRY_SORT_LIST
    std::list<int> l{3, 1, 2};
    std::sort(l.begin(), l.end());                         // error: std::sort needs RANDOM-ACCESS iterators; list gives only bidirectional
#endif
}
```

Output:

```
iota(1..)                     : 1 2 3 4 5 6 7 8
transform x*x                 : 1 4 9 16 25 36 49 64
fill first 3 with -1          : -1 -1 -1 16 25 36 49 64
copy then reverse             : 8 7 6 5 4 3 2 1
sort                          : 1 2 3 4 5 6 7 8
min_element -> value -1 at index 0; max_element -> value 64 at index 7
find(5) -> index 4; find(99) == end: 1
count_if(even) = 4, all_of(>0) = 1, any_of(>7) = 1
stable_partition evens first  : 2 4 6 8 1 3 5 7
partition point is at index 4
after remove_if (before erase): size 8; after erase: size 6
remaining                     : 1 2 4 5 7 8

<numeric>:
accumulate(…, 0.0f) = 8   accumulate(…, 0) = 6  <-- the init's type is the accumulator's type
reduce (unspecified order) = 8,  transform_reduce dot = 21
input                         : 3 1 4 1 5 9 2 6
inclusive_scan                : 3 4 8 9 14 23 25 31
exclusive_scan (init 0)       : 0 3 4 8 9 14 23 25
adjacent_difference(inc)      : 3 1 4 1 5 9 2 6

random access: v.begin()+3 -> 4;  std::distance = 8;  std::next(begin, 2) -> 3
```

### `<algorithm>` you will use most

| Algorithm | What it does | Thrust twin |
|---|---|---|
| `std::transform(b, e, out, op)` | `out[i] = op(in[i])` (map) | `thrust::transform` |
| `std::fill(b, e, value)` | set every element | `thrust::fill` |
| `std::copy(b, e, out)` | copy a range | `thrust::copy` |
| `std::sort(b, e)` / `stable_sort` | sort | `thrust::sort` |
| `std::min_element`, `max_element` | **iterator** to the extreme (subtract `begin` for the index) | `thrust::min_element` |
| `std::find`, `count_if`, `all_of`, `any_of` | search and count | `thrust::find`, `count_if` |
| `std::stable_partition` | move elements satisfying a predicate to the front | `thrust::partition` |
| `std::remove_if` + `erase` | the **erase–remove idiom** | `thrust::remove_if` |

### Things the output teaches

- **`min_element` returns an iterator.** `*mn` is the value, `mn - w.begin()` is the index.
- **`remove_if` does not shrink the vector.** It only moves the kept elements to the front and returns the new logical end. The size was still `8` until `erase(new_end, r.end())` made it `6`. This is the **erase–remove idiom**.
- **`stable_partition`** keeps the relative order inside each group (`2 4 6 8 | 1 3 5 7`).
- **Iterator categories decide what compiles.** `std::sort` needs **random-access** iterators (`+`, `-`, `<`). A `std::list` only offers bidirectional ones:

```
-DTRY_SORT_LIST : error: no match for 'operator-' (operand types are 'std::_List_iterator<int>' and 'std::_List_iterator<int>')
                  (24 lines in total)
```

### `<numeric>` and the `accumulate` trap

| Function | Result | Note |
|---|---|---|
| `std::accumulate(b, e, init)` | left-to-right fold | **order is fixed**; deterministic |
| `std::reduce(b, e, init)` | fold in **unspecified order** (C++17) | what a parallel reduce does; may give a different float result |
| `std::transform_reduce(b1, e1, b2, init)` | dot product (or map + reduce) | `thrust::transform_reduce` |
| `std::inclusive_scan` | `out[i] = in[0] + ... + in[i]` | `thrust::inclusive_scan` |
| `std::exclusive_scan(b, e, out, init)` | `out[i] = init + in[0] + ... + in[i-1]` | `thrust::exclusive_scan` |
| `std::adjacent_difference` | `out[i] = in[i] - in[i-1]` | inverse of an inclusive scan |
| `std::iota(b, e, start)` | `start, start+1, ...` | `thrust::sequence` |

**The trap:** the **type of `init` is the type of the accumulator.**

```
accumulate(…, 0.0f) = 8   accumulate(…, 0) = 6
```

For `{0.5, 1.5, 2.5, 3.5}`, `accumulate(f.begin(), f.end(), 0)` has an `int` accumulator, so every partial sum is truncated to `int`: `0, 1, 3, 6`. The answer is **6 instead of 8**, with no warning. Always write `0.0f` for float data and `0.0` for double.

**Exclusive vs inclusive scan.** The inclusive scan `3 4 8 9 14 23 25 31` includes each element; the exclusive scan `0 3 4 8 9 14 23 25` is shifted by one (and starts with the `init`). `exclusive[i] == inclusive[i-1]`. Exclusive scans are what compaction and radix sort use, because the value is directly "how many came *before* me", i.e. the output index.

---

## 19.5 Ranges and views (C++20)

C++20 adds **ranges**: algorithms that take a whole container, and **views**, lazy pipelines that compute nothing until you iterate.

```cpp
// ranges20.cpp — C++20 ranges and views: lazy pipelines. Compile with -std=c++20.
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <ranges>
#include <vector>

namespace rv = std::views;

int main() {
    std::vector<int> v{5, 2, 9, 1, 7, 3, 8, 4, 6};

    // Algorithms that take the whole container, not two iterators
    std::ranges::sort(v);
    std::printf("ranges::sort(v)           : ");
    for (int x : v) std::printf("%d ", x);
    std::printf("\n");

    auto it = std::ranges::find(v, 7);
    std::printf("ranges::find(v, 7)        : index %td\n", it - v.begin());

    // A VIEW is a lazy, non-owning description of a sequence. Nothing is computed until you iterate.
    auto pipeline = v
        | rv::filter([](int x) { return x % 2 == 1; })     // keep the odd values
        | rv::transform([](int x) { return x * x; })       // square them
        | rv::take(3);                                      // first three results
    std::printf("odd squares, first 3     : ");
    for (int x : pipeline) std::printf("%d ", x);
    std::printf("\n");

    // iota: an infinite or bounded generator, no storage
    int total = 0;
    for (int i : rv::iota(1, 11)) total += i;
    std::printf("sum of iota(1,11)         : %d\n", total);

    // Views do not own: modifying the source changes what the view shows
    std::vector<int> data{1, 2, 3, 4};
    auto doubled = data | rv::transform([](int x) { return 2 * x; });
    data[0] = 100;
    std::printf("view reads the source lazily: doubled[0] = %d (source changed to 100 after the view was made)\n", doubled[0]);

    // Materialise a view into a real container (C++20: copy it; C++23 has ranges::to)
    std::vector<int> result;
    for (int x : doubled) result.push_back(x);
    std::printf("materialised vector size  : %zu\n", result.size());

    // zip-like pairing by index with iota
    std::vector<float> xs{1, 2, 3};
    for (int i : rv::iota(0, int(xs.size()))) std::printf("xs[%d]=%g ", i, xs[i]);
    std::printf("\n");

    auto [mn, mx] = std::ranges::minmax(v);
    std::printf("ranges::minmax(v)         : %d %d\n", mn, mx);
}
```

Compile with `g++ -std=c++20`. Output:

```
ranges::sort(v)           : 1 2 3 4 5 6 7 8 9 
ranges::find(v, 7)        : index 6
odd squares, first 3     : 1 9 25 
sum of iota(1,11)         : 55
view reads the source lazily: doubled[0] = 200 (source changed to 100 after the view was made)
materialised vector size  : 4
xs[0]=1 xs[1]=2 xs[2]=3 
ranges::minmax(v)         : 1 9
```

- `std::ranges::sort(v)` replaces `std::sort(v.begin(), v.end())`.
- A **pipeline** `v | filter(odd) | transform(square) | take(3)` allocates nothing and runs lazily as you iterate.
- A view **does not own or copy** the source: `doubled[0]` is `200` because `data[0]` was changed to `100` **after** the view was created. Treat a view like a `span`: the source must outlive it.
- To store a view's elements, copy them into a vector (C++23 adds `ranges::to`).

Ranges make CPU reference code shorter and harder to get wrong (no mismatched `begin`/`end`). They are **host-only**; device code uses plain loops, Thrust or CUB.

---

## 19.6 Parallel algorithms (a short note)

C++17 lets you pass an **execution policy** to many algorithms:

```cpp
#include <execution>
float s = std::reduce(std::execution::par, v.begin(), v.end(), 0.0f);   // may use several CPU threads
```

I compiled and ran this on g++ 13.3, and got the right answer (`1000` for a vector of 1000 ones), **but in this environment it is not actually parallel**: libstdc++ needs Intel TBB (`-ltbb`) for real threading, and TBB is not installed here (linking with `-ltbb` failed: `cannot find -ltbb`). Without TBB the policy overloads quietly fall back to a serial implementation. On your machine, install TBB and link with `-ltbb`, then check CPU usage. Parallel CPU algorithms are a useful second reference and a preview of Chapter 23. The same policy idea exists in Thrust: `thrust::reduce(thrust::device, ...)`.

---

## 19.7 `<random>`: reproducible test data

```cpp
// random_data.cpp — <random>: reproducible test data
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

// A tiny generator we fully control: the same numbers on every compiler, library and OS.
struct SplitMix64 {
    std::uint64_t state;
    explicit SplitMix64(std::uint64_t seed) : state(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform01() { return float(next() >> 40) * (1.0f / 16777216.0f); }   // 24 random bits → [0,1) exactly
};

int main() {
    // ── std::mt19937: same seed → same sequence (this part IS guaranteed by the standard) ──
    std::mt19937 a(42), b(42), c(43);
    auto show3 = [](const char* label, std::mt19937& g, const char* note) {
        unsigned long long v0 = g(), v1 = g(), v2 = g();            // separate statements: argument evaluation order is unspecified
        std::printf("%s %llu %llu %llu%s\n", label, v0, v1, v2, note);
    };
    show3("mt19937(42) first 3  :", a, "");
    show3("mt19937(42) again    :", b, "  (identical)");
    show3("mt19937(43) first 3  :", c, "  (different seed)");
    std::printf("the standard guarantees the 10000th output of a default-constructed mt19937 is 4123659995: ");
    std::mt19937 e;                                        // default seed 5489
    std::uint32_t x = 0;
    for (int i = 0; i < 10000; ++i) x = std::uint32_t(e());
    std::printf("%u  %s\n", x, x == 4123659995u ? "(matches)" : "(MISMATCH)");

    // ── distributions: values come from the standard LIBRARY, not from the standard ──
    std::mt19937 gen(7);
    std::uniform_int_distribution<int> dice(1, 6);
    std::printf("dice (seed 7)        :");
    for (int i = 0; i < 10; ++i) std::printf(" %d", dice(gen));
    std::printf("\n");
    std::uniform_real_distribution<float> unif(0.0f, 1.0f);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    float u0 = unif(gen), u1 = unif(gen), u2 = unif(gen);
    float n0 = normal(gen), n1 = normal(gen), n2 = normal(gen);
    std::printf("uniform floats       : %.4f %.4f %.4f\n", u0, u1, u2);
    std::printf("normal floats        : %.4f %.4f %.4f\n", n0, n1, n2);
    std::printf("(the distribution outputs above can differ between libstdc++, libc++ and MSVC, even with the same seed)\n");

    // ── our own generator: identical everywhere ──
    SplitMix64 g(2024);
    unsigned long long s0 = g.next(), s1 = g.next();
    float f0 = g.uniform01(), f1 = g.uniform01(), f2 = g.uniform01();
    std::printf("SplitMix64(2024)     : %llu %llu\n", s0, s1);
    std::printf("uniform01            : %.6f %.6f %.6f\n", f0, f1, f2);

    // ── sanity: a big sample really is uniform ──
    SplitMix64 h(1);
    const int n = 1000000;
    double sum = 0;
    int bins[10] = {};
    for (int i = 0; i < n; ++i) { float u = h.uniform01(); sum += u; ++bins[int(u * 10)]; }
    std::printf("mean of %d samples   : %.4f (expect 0.5)\n", n, sum / n);
    int lo = bins[0], hi = bins[0];
    for (int k : bins) { if (k < lo) lo = k; if (k > hi) hi = k; }
    std::printf("10-bin histogram     : smallest bin %d, largest bin %d (expect about %d each)\n", lo, hi, n / 10);

    // ── seed from std::random_device only when you WANT a different run each time ──
    std::random_device rd;
    std::printf("random_device seed is non-deterministic: print it so a failing run can be reproduced.\n");
    (void)rd;
}
```

Output:

```
mt19937(42) first 3  : 1608637542 3421126067 4083286876
mt19937(42) again    : 1608637542 3421126067 4083286876  (identical)
mt19937(43) first 3  : 494155588 2134003008 2615920895  (different seed)
the standard guarantees the 10000th output of a default-constructed mt19937 is 4123659995: 4123659995  (matches)
dice (seed 7)        : 1 2 5 2 3 6 5 3 6 2
uniform floats       : 0.5385 0.2639 0.5011
normal floats        : -1.5944 -0.5551 -0.0001
(the distribution outputs above can differ between libstdc++, libc++ and MSVC, even with the same seed)
SplitMix64(2024)     : 11487996472437173461 1793612131670815442
uniform01            : 0.298576 0.116187 0.830578
mean of 1000000 samples   : 0.5006 (expect 0.5)
10-bin histogram     : smallest bin 99513, largest bin 100623 (expect about 100000 each)
random_device seed is non-deterministic: print it so a failing run can be reproduced.
```

### The model: engine + distribution

| Part | Example | Guaranteed identical across compilers? |
|---|---|---|
| **Engine**: produces random bits | `std::mt19937` | **Yes**: the standard fixes the algorithm (see the `4123659995` check) |
| **Distribution**: shapes the bits into numbers | `uniform_int_distribution`, `uniform_real_distribution`, `normal_distribution` | **No**: the standard leaves the algorithm to the library |
| Non-deterministic seed | `std::random_device` | no, by design |

**Same seed, same sequence** holds for the engine (`mt19937(42)` twice gave identical outputs). But the numbers coming out of `dice(gen)` or `normal(gen)` may differ between libstdc++, libc++ and MSVC. (On this machine `clang++` uses libstdc++, so the two compilers printed identical output; that does not prove portability.) If a test's expected values are baked into a file, or you compare data across machines, write your own tiny generator: the lab's `SplitMix64` is 5 lines and gives the same numbers everywhere. The 1M-sample check shows it is sensible: mean `0.5006`, all ten histogram bins within 1% of `100000`.

### Rules for test data

1. **Always seed explicitly** and **print the seed**, so a failing run can be reproduced.
2. Use `std::random_device` only to *choose* a seed, never as the data source in a test.
3. For checking sums, use **small integers stored in `float`**: they are exactly representable, so *any* summation order gives the same result and you can compare with `==`. Use real-valued data when you want to study numerical error (Chapter 24).
4. Test sizes that are **not** multiples of the block size (`100003`, not `100000`): that is where kernel bugs hide.

---

## 19.8 Lab ⭐ — a CPU reference library and data generator

Goal: build the toolkit you will use to check every kernel in this course:

- a **seeded, portable data generator** (`DataGen`);
- reference **map**, **reduce**, **scan** and **sort** using the STL, plus GPU-shaped variants (tree reduction, blocked scan, radix sort) to be checked against them;
- a **comparison helper** that reports maximum absolute and relative error and a mismatch count.

`lab/datagen.h`:

```cpp
// datagen.h — a reproducible random-data generator for test inputs.
// Same seed → same data on every compiler and OS (we do not use std::*_distribution, whose output is library-specific).
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>

namespace ref {

class DataGen {
public:
    explicit DataGen(std::uint64_t seed) : seed_(seed), state_(seed) {}
    std::uint64_t seed() const { return seed_; }                  // print this in test logs so a failure can be replayed

    std::uint64_t next_u64() {                                     // SplitMix64
        std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform01() { return float(next_u64() >> 40) * (1.0f / 16777216.0f); }      // [0, 1), 24 random bits
    float uniform(float lo, float hi) { return lo + (hi - lo) * uniform01(); }
    int uniform_int(int lo, int hi) {                                                  // inclusive; tiny modulo bias is fine for tests
        return lo + int(next_u64() % std::uint64_t(hi - lo + 1));
    }
    float normal() {                                               // Box-Muller: mean 0, standard deviation 1
        float u1 = uniform01(), u2 = uniform01();
        if (u1 < 1e-7f) u1 = 1e-7f;                                // avoid log(0)
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
    }

    std::vector<float> uniform_vec(std::size_t n, float lo, float hi) { std::vector<float> v(n); for (auto& x : v) x = uniform(lo, hi); return v; }
    std::vector<float> normal_vec(std::size_t n) { std::vector<float> v(n); for (auto& x : v) x = normal(); return v; }
    // Small integers stored in float: every partial sum is exactly representable, so ANY summation order gives the SAME result.
    std::vector<float> small_int_vec(std::size_t n, int max_abs) { std::vector<float> v(n); for (auto& x : v) x = float(uniform_int(-max_abs, max_abs)); return v; }
    std::vector<int> int_vec(std::size_t n, int lo, int hi) { std::vector<int> v(n); for (auto& x : v) x = uniform_int(lo, hi); return v; }
    std::vector<std::uint32_t> u32_vec(std::size_t n) { std::vector<std::uint32_t> v(n); for (auto& x : v) x = std::uint32_t(next_u64()); return v; }

private:
    std::uint64_t seed_, state_;
};

} // namespace ref
```

`lab/reference.h`:

```cpp
// reference.h — CPU reference versions of map, reduce, scan, sort, plus comparison helpers.
// Rule: the reference is written for CLARITY, uses the STL, and is the thing a GPU result is checked against.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace ref {

// ── map ───────────────────────────────────────────────────────
template <typename T, typename Op>
std::vector<T> map(const std::vector<T>& in, Op op) {
    std::vector<T> out(in.size());
    std::transform(in.begin(), in.end(), out.begin(), op);
    return out;
}

// ── reduce ────────────────────────────────────────────────────
// 1. The "truth": accumulate in long double. Use this as the reference for float sums.
inline long double reduce_truth(const std::vector<float>& v) {
    return std::accumulate(v.begin(), v.end(), 0.0L);
}
// 2. Plain left-to-right float sum: what a naive loop gives.
inline float reduce_sequential(const std::vector<float>& v) {
    return std::accumulate(v.begin(), v.end(), 0.0f);
}
// 3. GPU-shaped: split into `chunks` partial sums (one per block), then combine the partials pairwise (a tree).
inline float reduce_tree(const std::vector<float>& v, std::size_t chunks) {
    std::vector<float> partial(chunks, 0.0f);
    const std::size_t per = (v.size() + chunks - 1) / chunks;
    for (std::size_t c = 0; c < chunks; ++c) {
        const std::size_t lo = c * per, hi = std::min(v.size(), lo + per);
        float s = 0.0f;
        for (std::size_t i = lo; i < hi; ++i) s += v[i];
        partial[c] = s;
    }
    for (std::size_t width = chunks; width > 1; width = (width + 1) / 2) {          // pairwise tree over the partials
        const std::size_t half = (width + 1) / 2;
        for (std::size_t i = 0; i + half < width; ++i) partial[i] += partial[i + half];
    }
    return partial[0];
}

// ── scan ──────────────────────────────────────────────────────
template <typename T>
std::vector<T> scan_inclusive(const std::vector<T>& in) {
    std::vector<T> out(in.size());
    std::inclusive_scan(in.begin(), in.end(), out.begin());
    return out;
}
template <typename T>
std::vector<T> scan_exclusive(const std::vector<T>& in) {
    std::vector<T> out(in.size());
    std::exclusive_scan(in.begin(), in.end(), out.begin(), T{});
    return out;
}
// GPU-shaped inclusive scan: (1) scan each block locally, (2) scan the block totals, (3) add each block's offset.
template <typename T>
std::vector<T> scan_inclusive_blocked(const std::vector<T>& in, std::size_t block) {
    std::vector<T> out(in.size());
    const std::size_t nblocks = (in.size() + block - 1) / block;
    std::vector<T> totals(nblocks);
    for (std::size_t b = 0; b < nblocks; ++b) {                                    // phase 1: local scans
        const std::size_t lo = b * block, hi = std::min(in.size(), lo + block);
        std::inclusive_scan(in.begin() + lo, in.begin() + hi, out.begin() + lo);
        totals[b] = out[hi - 1];
    }
    std::vector<T> offsets = scan_exclusive(totals);                               // phase 2: scan of block totals
    for (std::size_t b = 1; b < nblocks; ++b) {                                    // phase 3: add offsets
        const std::size_t lo = b * block, hi = std::min(in.size(), lo + block);
        for (std::size_t i = lo; i < hi; ++i) out[i] += offsets[b];
    }
    return out;
}

// ── sort ──────────────────────────────────────────────────────
template <typename T>
std::vector<T> sort_ref(std::vector<T> v) { std::sort(v.begin(), v.end()); return v; }     // by value: the caller's data is untouched

// LSD radix sort of 32-bit keys, 8 bits per pass: the algorithm GPU libraries (CUB, Thrust) use for integer keys.
inline std::vector<std::uint32_t> radix_sort(std::vector<std::uint32_t> keys) {
    std::vector<std::uint32_t> tmp(keys.size());
    for (int shift = 0; shift < 32; shift += 8) {
        std::size_t count[257] = {};
        for (std::uint32_t k : keys) ++count[((k >> shift) & 0xFF) + 1];           // histogram of this digit
        for (int d = 0; d < 256; ++d) count[d + 1] += count[d];                    // exclusive scan → starting offsets
        for (std::uint32_t k : keys) tmp[count[(k >> shift) & 0xFF]++] = k;        // stable scatter
        keys.swap(tmp);
    }
    return keys;
}

// ── comparison ────────────────────────────────────────────────
struct Diff { double max_abs = 0, max_rel = 0; std::size_t mismatches = 0; };

template <typename T>
Diff compare(const std::vector<T>& got, const std::vector<T>& want, double rtol, double atol) {
    Diff d;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = double(got[i]), w = double(want[i]);
        const double abs_err = std::fabs(g - w);
        const double rel_err = abs_err / (std::fabs(w) > 1e-30 ? std::fabs(w) : 1.0);
        d.max_abs = std::max(d.max_abs, abs_err);
        d.max_rel = std::max(d.max_rel, rel_err);
        if (abs_err > atol + rtol * std::fabs(w)) ++d.mismatches;                  // the same rule as numpy.allclose
    }
    return d;
}

} // namespace ref
```

`lab/main.cpp`:

```cpp
// lab/main.cpp — test the reference library against itself and time sort
#include <chrono>
#include <cstdio>
#include "datagen.h"
#include "reference.h"

static int g_failed = 0;
static void check(const char* name, bool ok, const char* detail = "") {
    std::printf("  [%s] %s %s\n", ok ? "PASS" : "FAIL", name, detail);
    if (!ok) ++g_failed;
}

int main() {
    ref::DataGen gen(2025);
    std::printf("seed = %llu (print it, so a failing run can be replayed)\n\n", (unsigned long long)gen.seed());

    // ── generator is reproducible ──
    ref::DataGen g1(5), g2(5);
    check("same seed → same data", g1.uniform_vec(1000, 0, 1) == g2.uniform_vec(1000, 0, 1));
    ref::DataGen g3(6);
    check("different seed → different data", ref::DataGen(5).uniform_vec(10, 0, 1) != g3.uniform_vec(10, 0, 1));

    // ── map ──
    std::printf("map:\n");
    auto x = gen.uniform_vec(100000, -1.0f, 1.0f);
    auto sq = ref::map(x, [](float v) { return v * v; });
    bool map_ok = true;
    for (std::size_t i = 0; i < x.size(); ++i) map_ok = map_ok && sq[i] == x[i] * x[i];
    check("map x*x matches a hand loop", map_ok);

    // ── reduce ──
    std::printf("reduce:\n");
    auto ints = gen.small_int_vec(1 << 20, 100);                                   // exact in float
    float s_seq = ref::reduce_sequential(ints);
    float s_tree = ref::reduce_tree(ints, 256);
    long double s_truth = ref::reduce_truth(ints);
    char buf[160];
    std::snprintf(buf, sizeof buf, "(sequential %.0f, tree %.0f, truth %.0Lf)", s_seq, s_tree, s_truth);
    check("small integers: every order gives the same exact sum", s_seq == float(s_truth) && s_tree == float(s_truth), buf);

    auto nrm = gen.normal_vec(1 << 20);
    long double truth = ref::reduce_truth(nrm);
    float seq = ref::reduce_sequential(nrm), tree = ref::reduce_tree(nrm, 256);
    std::printf("  normal data, 2^20 floats, long double truth = %.6Lf\n", truth);
    std::printf("    sequential float sum = %.6f   |error| = %.3e\n", seq, double(std::fabs(seq - truth)));
    std::printf("    tree (256 blocks)    = %.6f   |error| = %.3e\n", tree, double(std::fabs(tree - truth)));
    check("both are close to the truth (tolerance 1e-2 absolute)", std::fabs(seq - truth) < 1e-2 && std::fabs(tree - truth) < 1e-2);

    // ── scan ──
    std::printf("scan:\n");
    auto vi = gen.int_vec(100003, -5, 5);                                          // size NOT a multiple of the block size
    auto inc = ref::scan_inclusive(vi), exc = ref::scan_exclusive(vi), blk = ref::scan_inclusive_blocked(vi, 256);
    check("blocked scan == std::inclusive_scan (integers, exact)", inc == blk);
    bool rel = (exc[0] == 0);
    for (std::size_t i = 1; i < vi.size(); ++i) rel = rel && (exc[i] == inc[i - 1]);
    check("exclusive[i] == inclusive[i-1], exclusive[0] == 0", rel);
    check("last inclusive element == total sum", inc.back() == std::accumulate(vi.begin(), vi.end(), 0));

    // ── sort ──
    std::printf("sort:\n");
    auto keys = gen.u32_vec(1 << 20);
    auto t0 = std::chrono::steady_clock::now();
    auto a = ref::sort_ref(keys);
    auto t1 = std::chrono::steady_clock::now();
    auto b = ref::radix_sort(keys);
    auto t2 = std::chrono::steady_clock::now();
    check("radix sort == std::sort (1M keys)", a == b);
    check("input vector untouched by sort_ref", !std::is_sorted(keys.begin(), keys.end()));
    std::printf("  std::sort: %.1f ms, radix_sort (4 passes): %.1f ms (1M uint32 keys)\n",
                std::chrono::duration<double, std::milli>(t1 - t0).count(), std::chrono::duration<double, std::milli>(t2 - t1).count());

    // ── the comparison helper detects a deliberate bug ──
    std::printf("compare():\n");
    auto good = x, bad = x;
    bad[777] += 0.01f;
    auto d_good = ref::compare(good, x, 1e-6, 1e-6), d_bad = ref::compare(bad, x, 1e-6, 1e-6);
    check("identical vectors: 0 mismatches", d_good.mismatches == 0);
    std::snprintf(buf, sizeof buf, "(max abs error %.3g, %zu mismatch)", d_bad.max_abs, d_bad.mismatches);
    check("a planted error at index 777 is found", d_bad.mismatches == 1, buf);

    std::printf("\n%s (%d failed)\n", g_failed == 0 ? "ALL TESTS PASSED" : "SOME TESTS FAILED", g_failed);
    return g_failed;
}
```

Output:

```
seed = 2025 (print it, so a failing run can be replayed)

  [PASS] same seed → same data 
  [PASS] different seed → different data 
map:
  [PASS] map x*x matches a hand loop 
reduce:
  [PASS] small integers: every order gives the same exact sum (sequential -148408, tree -148408, truth -148408)
  normal data, 2^20 floats, long double truth = 86.186622
    sequential float sum = 86.177734   |error| = 8.887e-03
    tree (256 blocks)    = 86.188110   |error| = 1.489e-03
  [PASS] both are close to the truth (tolerance 1e-2 absolute)
scan:
  [PASS] blocked scan == std::inclusive_scan (integers, exact)
  [PASS] exclusive[i] == inclusive[i-1], exclusive[0] == 0
  [PASS] last inclusive element == total sum
sort:
  [PASS] radix sort == std::sort (1M keys)
  [PASS] input vector untouched by sort_ref
  std::sort: 60.4 ms, radix_sort (4 passes): 13.6 ms (1M uint32 keys)
compare():
  [PASS] identical vectors: 0 mismatches
  [PASS] a planted error at index 777 is found (max abs error 0.01, 1 mismatch)

ALL TESTS PASSED (0 failed)
```

(The timings vary from run to run.) The program also compiles and passes with `clang++`.

### What each part teaches

| Piece | Lesson |
|---|---|
| `DataGen` with SplitMix64 and Box–Muller | portable, seeded data; **print the seed** |
| `small_int_vec` | exact float sums, so you can use `==` |
| `reduce_truth` (`long double`) | a **more precise reference** than the thing being tested |
| `reduce_tree(v, 256)` | the shape of a GPU reduction: per-block partial sums, then a pairwise tree |
| the two error lines | on 2^20 normal values the **tree sum is about 6× closer** to the truth (`1.5e-3` vs `8.9e-3`) than a plain left-to-right float sum. Adding in a different order changes the *rounding*, and pairwise sums accumulate less error. This is a first look at Chapter 24 |
| `scan_inclusive_blocked` | the three-phase scan every GPU uses: local scans, scan of block totals, add offsets. Tested on a size (`100003`) that is **not** a multiple of the block size (`256`) |
| `radix_sort` | 4 passes of: histogram → exclusive scan → stable scatter. This is what CUB and Thrust do for integer keys; it was about 4× faster than `std::sort` here |
| `compare()` with `atol + rtol * abs(want)` | the same acceptance rule as NumPy's `allclose`; a single planted error was found |

### Honest notes

- The error numbers (`8.9e-3`, `1.5e-3`) depend on the data and the seed. The *ordering* (tree more accurate than sequential) is typical for random data, but not a theorem for every input.
- The test tolerance `1e-2` is close to the sequential error (`8.9e-3`). It passes for this seed; for another seed or a larger `n` it might not. That is exactly why Chapter 24 derives tolerances from the data size instead of guessing.
- `DataGen::normal()` uses `std::log`, `std::sqrt`, `std::cos`, whose last-bit results can differ between math libraries. The *integers* and *uniform* values are bit-identical everywhere; the normal values are identical on one platform and *nearly* identical on others.

---

## 19.9 The STL in CUDA code

All code in this section is **untested reference** (no `nvcc` here).

### The standard host pattern

```cpp
// untested reference
std::vector<float> h(n);
std::iota(h.begin(), h.end(), 0.0f);

float* d = nullptr;
cudaMalloc(&d, n * sizeof(float));                                        // Chapter 7 + Chapter 14: wrap this in a unique_ptr
cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice);
kernel<<<blocks, 256>>>(d, n);
cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);       // h must already have size n!
cudaFree(d);

auto want = ref::map(input, op);                                          // Section 19.8: the CPU reference
auto diff = ref::compare(h, want, 1e-5, 1e-6);
```

`cudaMemcpy` to `h.data()` writes into memory that must **already exist**: `std::vector<float> h; ... cudaMemcpy(h.data(), ...)` on an empty vector (or after only `reserve`) writes past the end.

### Thrust: the STL on the GPU

```cpp
// untested reference
#include <thrust/device_vector.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

thrust::host_vector<float> h = ...;
thrust::device_vector<float> d = h;                  // copy host → device
float sum = thrust::reduce(d.begin(), d.end(), 0.0f);
thrust::inclusive_scan(d.begin(), d.end(), d.begin());
thrust::sort(d.begin(), d.end());
thrust::host_vector<float> back = d;                 // copy device → host
```

Everything you learned about iterators, half-open ranges and the `init` argument carries over. Note the same **`init` type** trap: `thrust::reduce(d.begin(), d.end(), 0)` on `float` data accumulates in `int`.

### libcu++

`libcu++` (`cuda::std::`) provides **device-usable** versions of parts of the standard library: `cuda::std::array`, `cuda::std::span`, `cuda::std::optional`, `cuda::std::tuple`, type traits and atomics. Use these in kernels where `std::` equivalents are not marked `__host__ __device__`.

---

## 19.10 The CUDA connection

| This chapter | In CUDA |
|---|---|
| `std::vector<float> h(n); h.data()` | the standard host buffer for `cudaMemcpy` (size argument is in **bytes**) |
| `reserve` / `resize` | `cudaMemcpy` into a vector needs elements that exist: `resize`, not `reserve` |
| Flat `vector<float>` with `i * cols + j` | the layout of every matrix you send to the device |
| `vector<bool>` has no `data()` | use `vector<unsigned char>` for flag arrays |
| Pointer invalidation | a stale `h.data()` after `push_back` is a use-after-free |
| `std::span`, `std::array` | views and fixed-size data; `cuda::std::` versions in kernels |
| `transform`, `reduce`, `scan`, `sort` | CPU reference versions of the four most common GPU primitives; Thrust and CUB provide the GPU versions |
| `accumulate` `init` type | the same trap in `thrust::reduce` |
| `inclusive_scan` / `exclusive_scan` | used for stream compaction and radix sort |
| Seeded `DataGen` | reproducible test inputs; print the seed |
| `compare()` with tolerances | how you decide "the GPU result is correct" |

---

## 19.11 Hands-On Labs

Set up once:

```bash
mkdir -p ~/cpp-for-cuda/ch19/lab && cd ~/cpp-for-cuda/ch19
```

### Lab 1 — Vector growth (15 min)

Type in `vector_basics.cpp`. Run it, then change the element type to `std::vector<std::string>` and print the capacity sequence. Is it the same? Add `v.reserve(100)` before the loop and count reallocations again.

### Lab 2 — Stale pointer (15 min)

Compile `vector_basics.cpp` with `-g -fsanitize=address,undefined -DTRY_USE_STALE`. Find in the report the line that freed the old buffer. Then compile with `-D_GLIBCXX_ASSERTIONS -DTRY_RESERVE_THEN_INDEX` and read the assertion.

### Lab 3 — array and span (20 min)

Type in `array_span.cpp` (`-std=c++20`). Write `float sum_span(std::span<const float>)` yourself and call it with a `vector`, an `array`, a C array, and `v.subspan(2)`. Then try the `-DTRY_WRONG_EXTENT` build and read the error.

### Lab 4 — Algorithms (30 min)

Type in `algorithms.cpp`. Predict every output before running. Then write an `erase-remove` that deletes all multiples of 3 **without** looking at the chapter's version.

### Lab 5 — The accumulate trap (10 min)

Write a program that sums `{0.1f, 0.2f, 0.3f}` with `accumulate(…, 0)`, `accumulate(…, 0.0f)` and `accumulate(…, 0.0)`. Print the three results with `%.9g`. Explain each.

### Lab 6 — Ranges (20 min)

Type in `ranges20.cpp` (`-std=c++20`). Write a pipeline that takes `iota(1, 100)`, keeps multiples of 7, squares them and takes the first 5. Print them.

### Lab 7 — Random data (20 min)

Type in `random_data.cpp`. Change the seed of the `mt19937` and watch the first outputs change. Check that rerunning with the same seed gives the same numbers. Compile with `clang++` as well; diff the outputs.

### Lab 8 ⭐ — Reference library (60 min)

Type in the three lab files and build:

```bash
cd ~/cpp-for-cuda/ch19/lab
g++ -std=c++17 -O2 -Wall -Wextra main.cpp -o ref_test && ./ref_test
```

Then do Exercises 5, 6 and 9.

### Lab 9 — Sanitizers (10 min)

```bash
for f in vector_basics algorithms random_data lab/main; do
  g++ -std=c++17 -g -fsanitize=address,undefined -Ilab $f.cpp -o san && ./san > /dev/null && echo "$f clean"
done
for f in array_span ranges20; do
  g++ -std=c++20 -g -fsanitize=address,undefined $f.cpp -o san && ./san > /dev/null && echo "$f clean"
done
```

All six programs ran clean when this chapter was written.

---

## 19.12 Common Pitfalls

| # | Pitfall | Fix |
|---|---|---|
| 1 | `cudaMemcpy` size in **elements** instead of **bytes** | `n * sizeof(T)` |
| 2 | Copying into `h.data()` of an empty / reserved-only vector | `resize(n)` or construct with `n` |
| 3 | Using a pointer/iterator after `push_back`/`resize`/`reserve` | re-fetch `.data()`; or reserve up front |
| 4 | `reserve` then `operator[]` | `reserve` creates no elements; use `resize` |
| 5 | `std::vector<bool>` as a device array | `std::vector<unsigned char>` |
| 6 | `vector<vector<float>>` for a matrix | one flat `vector<float>` and `i * cols + j` |
| 7 | `accumulate(b, e, 0)` on floats | `0.0f` / `0.0` |
| 8 | Using `reduce` and expecting the same float result as `accumulate` | `reduce` order is unspecified; compare with a tolerance |
| 9 | Forgetting `erase` after `remove_if` | erase–remove idiom |
| 10 | `std::sort` on a `std::list` | `list.sort()` or copy to a vector |
| 11 | Holding a `span`/view longer than its data | views do not own; keep the source alive |
| 12 | Comparing floats with `==` | tolerance (`atol + rtol * abs(want)`), or exact small-integer data |
| 13 | Testing only sizes that are multiples of the block size | also test `n`, `n+1`, `n-1`, `1`, `0` |
| 14 | Unseeded or time-seeded test data, no printed seed | fixed seed, print it |
| 15 | Expecting identical `std::normal_distribution` output across libraries | write your own generator for portable data |
| 16 | `device_vector[i]` in a host loop | copy to a `host_vector` first |

---

## 19.13 Exercises

### Easy

1. Create `std::vector<int> v(10)`, fill it with `1..10` using `std::iota`, and print the sum with `std::accumulate`.
2. Print the capacity of a vector after each of 20 `push_back`s. Then repeat after `reserve(20)`.
3. Write `std::array<float, 3> cross(std::array<float, 3>, std::array<float, 3>)`.
4. What does `std::accumulate(v.begin(), v.end(), 0)` return for `std::vector<double>{0.5, 0.5}`? Why?

### Medium

5. Add `ref::histogram(const std::vector<int>& in, int bins)` to `reference.h` for values in `[0, bins)`, and test that the counts add up to `n`.
6. Add `ref::stream_compact(in, pred)` that returns the kept elements using an **exclusive scan of the predicate flags** to compute output positions (the GPU way). Check it against `remove_if` + `erase`.
7. Write `std::span<const float>`-based `max_abs_diff(a, b)` that asserts the sizes match.
8. Use ranges: `iota(0, n) | transform(...) | filter(...)` to list all `i < 100` with `i*i % 7 == 2`.

### Challenging

9. Extend `compare` to also report the **index of the first mismatch** and print the neighbours `got[i-1..i+1]` vs `want[i-1..i+1]`. (This is the most useful debugging output you can have for a kernel.)
10. Write `ref::scan_inclusive_tree(in)` using the **Hillis–Steele** algorithm (log₂ n steps, each adding the element `2^k` positions back). Verify against `std::inclusive_scan`.
11. Measure `std::sort`, your radix sort, and `std::sort(std::execution::par, ...)` (if you have TBB) on `1<<20`, `1<<22`, and `1<<24` keys. Plot or tabulate; where does radix win?

---

## 19.14 Quiz

1. What is the difference between `reserve(100)` and `resize(100)`?
2. Why is `std::vector<std::vector<float>>` a bad matrix type for CUDA?
3. What is the unit of the size argument of `cudaMemcpy`?
4. What does `v.data()` return, and when is it invalidated?
5. Why does `std::vector<bool>` not work with `cudaMemcpy`?
6. What does `[begin, end)` mean?
7. What does `std::remove_if` do, and what must you call afterward?
8. What is the result of `std::accumulate(f.begin(), f.end(), 0)` for float data, and why?
9. What is the difference between inclusive and exclusive scan? Which one gives "how many came before me"?
10. Why might `std::reduce` give a different float answer than `std::accumulate`?
11. What does a `std::span` own?
12. Which part of `<random>` is guaranteed identical on every compiler: the engine or the distribution?
13. Why test with `n = 100003` instead of `100000`?
14. Why compute the reference sum in `long double`?

<details><summary><b>Answers</b></summary>

1. `reserve(100)` allocates capacity for 100 but the size stays 0 (no elements exist). `resize(100)` changes the size: it creates 100 value-initialised elements.
2. Every row is a separate heap allocation, so the data is not contiguous: you cannot copy it with one `cudaMemcpy`, and cache behavior is worse. Use one flat vector with `i * cols + j`.
3. **Bytes**: `n * sizeof(T)`.
4. A pointer to the contiguous buffer. Any operation that reallocates (`push_back`, `insert`, `resize`, `reserve` past the capacity) invalidates it.
5. It is a bit-packed specialization with proxy elements and no `data()` returning `bool*`. Use `vector<unsigned char>`.
6. A half-open range: `begin` is included, `end` is one past the last element and is never dereferenced.
7. It moves the kept elements to the front and returns the new logical end; the size is unchanged. Call `erase(new_end, v.end())`.
8. The `int` init makes the accumulator an `int`, so each partial sum is truncated (`{0.5,1.5,2.5,3.5}` gives 6, not 8). Use `0.0f`.
9. Inclusive: `out[i]` includes `in[i]`. Exclusive: `out[i]` is the sum of the elements before `i` (starting with the init). The exclusive scan gives "how many came before me".
10. `reduce` may add in any order (it is built for parallel execution), and floating-point addition is not associative, so rounding differs.
11. Nothing: it is a non-owning pointer + length. The data must outlive it.
12. The **engine** (for example `mt19937`). Distributions are implementation-defined.
13. A size that is not a multiple of the block size exercises the "partial last block" path, where most kernel bugs hide.
14. It is a more precise reference, so the error you measure belongs to the thing being tested, not to the reference.

</details>

---

## 19.15 Cheat Sheet

```cpp
// vector
std::vector<float> h(n);          // n zeroed elements       h.reserve(n);  // capacity only
h.data()  h.size()  h.capacity()  h.resize(m)  h.clear()  h.shrink_to_fit()
cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);   // BYTES
// flat 2D: m[i * cols + j]       // flags: std::vector<unsigned char>, NOT vector<bool>

// array / span
std::array<float, 3> a{1, 2, 3};            // fixed size, in the type
void f(std::span<const float> v);           // C++20: pointer + length; v.subspan(o, n), first(n), last(n)

// algorithms: ranges are [begin, end)
std::iota(b, e, 0);   std::fill(b, e, x);    std::copy(b, e, out);   std::transform(b, e, out, op);
std::sort(b, e);      std::stable_partition(b, e, pred);
auto it = std::min_element(b, e);  idx = it - b;
v.erase(std::remove_if(v.begin(), v.end(), pred), v.end());       // erase–remove

// numeric (init type == accumulator type!)
std::accumulate(b, e, 0.0f);   std::reduce(b, e, 0.0f);   std::transform_reduce(b1, e1, b2, 0.0f);
std::inclusive_scan(b, e, out);   std::exclusive_scan(b, e, out, 0);

// C++20 ranges
std::ranges::sort(v);   v | std::views::filter(p) | std::views::transform(f) | std::views::take(3);

// random: engine is portable, distributions are not
std::mt19937 gen(seed);                     // print the seed!
```

### Host → CUDA mapping

| Host C++ (this chapter) | CUDA use |
|---|---|
| `std::vector<T>` + `.data()` | host buffer for `cudaMemcpy` |
| `thrust::host_vector` / `device_vector` | same interface on host / device |
| `transform`, `reduce`, `inclusive_scan`, `sort` | `thrust::` equivalents; CPU reference versions |
| `iota` | `thrust::sequence` |
| `std::span` / `std::array` | `cuda::std::span` / `cuda::std::array` in kernels |
| tree reduction, blocked scan, radix sort | the algorithms behind CUB and Thrust |
| `compare(got, want, rtol, atol)` | accept/reject a GPU result |

**Next:** Chapter 20 — Error Handling Strategies
