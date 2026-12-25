# Chapter 6: Arrays, Memory Layout and Multidimensional Indexing ⭐

> **Part 1 — Foundations** · Prerequisites: Chapters 1–5 · Estimated time: 7–9 hours
> GPU memory is one long, flat array of bytes. Every matrix, image and tensor you put there must be mapped onto it with index arithmetic. This chapter teaches that arithmetic.

---

## Learning Objectives

By the end of this chapter you will be able to:

1. Explain how C++ lays out 1D and 2D arrays in memory
2. Flatten 2D and 3D coordinates into a 1D index, and convert back
3. Explain **row-major** vs **column-major** order, and measure why access order matters
4. Describe data with **strides**, and build sub-matrix, column, transposed and downsampled **views** without copying
5. Use **pitched** (padded) rows, and implement `malloc_pitch` / `memcpy_2d` like CUDA's `cudaMallocPitch` / `cudaMemcpy2D`
6. Explain why flat allocations beat jagged `float**` arrays, especially for GPUs
7. Decompose a 2D problem into blocks and threads, the way a CUDA 2D grid does
8. Implement transpose, a 2D stencil, matrix-vector and matrix-matrix multiply on flat arrays
9. Convert between image and tensor layouts (HWC/CHW, NHWC/NCHW)

---

## 6.1 Arrays: A Quick Recap

An array is a **contiguous** block of same-type elements. Element `i` lives at `base + i * sizeof(T)` (Chapter 5).

```cpp
float a[5] = {1, 2, 3};          // C array, fixed size, rest are zero: {1, 2, 3, 0, 0}
float z[100] = {};               // all zeros

#include <array>
std::array<float, 5> b{};        // fixed size, knows its size (b.size()), doesn't decay

#include <vector>
std::vector<float> v(n, 0.0f);   // runtime size, on the heap, v.data() gives the raw pointer
```

| | C array `T a[N]` | `std::array<T, N>` | `std::vector<T>` |
|---|---|---|---|
| Size known at | Compile time | Compile time | Runtime |
| Storage | Stack (if local) | Stack (if local) | **Heap** |
| Knows its size? | Only in scope (decays to a pointer) | Yes | Yes |
| Raw pointer | `a` | `b.data()` | `v.data()` |
| Use for | Small fixed tables, kernels | Small fixed data | **Most host-side buffers** |

All three are **contiguous**, so all three can hand a `T*` to code that expects a pointer plus a size, including `cudaMemcpy`. Chapter 7 covers heap allocation, and Chapter 19 covers `std::vector` in depth. In this chapter we mostly use `std::vector` for storage and raw pointers for access.

---

## 6.2 How 2D Arrays Are Stored

C++ stores a 2D array **row by row**, with each row directly after the previous one:

```cpp
// layout2d.cpp
#include <cstdio>

int main() {
    float a[3][4];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c)
            a[r][c] = r * 10 + c;

    const char* base = reinterpret_cast<const char*>(&a[0][0]);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            long offset = reinterpret_cast<const char*>(&a[r][c]) - base;
            std::printf("a[%d][%d]=%2.0f @+%2ld  ", r, c, a[r][c], offset);
        }
        std::printf("\n");
    }

    // The same memory, viewed as one flat array of 12 floats
    const float* flat = &a[0][0];
    std::printf("flat: ");
    for (int i = 0; i < 12; ++i) std::printf("%2.0f ", flat[i]);
    std::printf("\n");
    return 0;
}
```

```
a[0][0]= 0 @+ 0  a[0][1]= 1 @+ 4  a[0][2]= 2 @+ 8  a[0][3]= 3 @+12  
a[1][0]=10 @+16  a[1][1]=11 @+20  a[1][2]=12 @+24  a[1][3]=13 @+28  
a[2][0]=20 @+32  a[2][1]=21 @+36  a[2][2]=22 @+40  a[2][3]=23 @+44  
flat:  0  1  2  3 10 11 12 13 20 21 22 23 
```

```
What you imagine:              What memory actually holds:

      col 0  1  2  3
row 0  [ 0  1  2  3 ]          ┌──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┐
row 1  [10 11 12 13 ]   ──►    │ 0│ 1│ 2│ 3│10│11│12│13│20│21│22│23│
row 2  [20 21 22 23 ]          └──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┘
                                 └── row 0 ─┘└── row 1 ─┘└── row 2 ─┘
```

The compiler turns `a[r][c]` into `*(&a[0][0] + r * 4 + c)`. The **2D syntax is just arithmetic on a 1D array.** Built-in 2D arrays need their dimensions fixed at compile time, which is rarely what you want. So real code (and all GPU code) allocates **one flat buffer** and does the arithmetic itself.

> (Strictly speaking, walking from row 0 into row 1 through `&a[0][0]` is a gray area in the C++ standard, though every compiler supports it. Allocating flat storage from the start, as below, sidesteps the question entirely.)

---

## 6.3 Flattening: From Coordinates to an Index ⭐

### 2D

For a matrix with `H` rows and `W` columns, stored row-major:

```
idx = row * W + col                   (row, col) → idx
row = idx / W,   col = idx % W        idx → (row, col)
```

`W` (the number of columns) is called the **leading dimension** or **row stride**: how far you jump to move down one row.

### 3D

For a volume of `D × H × W` (depth, height, width):

```
idx = (z * H + y) * W + x  =  z*(H*W) + y*W + x
x = idx % W,   y = (idx / W) % H,   z = idx / (W * H)
```

```cpp
// flatten.cpp
#include <cstddef>
#include <cstdio>

// 2D: (row, col) <-> idx for a matrix with 'width' columns
inline std::size_t idx2(std::size_t row, std::size_t col, std::size_t width) {
    return row * width + col;
}

// 3D: (z, y, x) <-> idx for a volume of depth x height x width
inline std::size_t idx3(std::size_t z, std::size_t y, std::size_t x,
                        std::size_t height, std::size_t width) {
    return (z * height + y) * width + x;
}

int main() {
    const std::size_t H = 3, W = 5;
    std::printf("2D, %zux%zu:\n", H, W);
    for (std::size_t r = 0; r < H; ++r) {
        for (std::size_t c = 0; c < W; ++c) std::printf("%3zu", idx2(r, c, W));
        std::printf("\n");
    }

    // Inverse: idx -> (row, col)
    std::size_t idx = 13;
    std::printf("idx %zu -> row %zu, col %zu\n", idx, idx / W, idx % W);

    // 3D round trip over every element
    const std::size_t D = 4, Hh = 3, Ww = 5;
    std::size_t errors = 0;
    for (std::size_t z = 0; z < D; ++z)
        for (std::size_t y = 0; y < Hh; ++y)
            for (std::size_t x = 0; x < Ww; ++x) {
                std::size_t i  = idx3(z, y, x, Hh, Ww);
                std::size_t xx = i % Ww;
                std::size_t yy = (i / Ww) % Hh;
                std::size_t zz = i / (Ww * Hh);
                if (xx != x || yy != y || zz != z) ++errors;
            }
    std::printf("3D %zux%zux%zu round trip errors: %zu, idx3(2,1,3) = %zu\n",
                D, Hh, Ww, errors, idx3(2, 1, 3, Hh, Ww));
    return 0;
}
```

```
2D, 3x5:
  0  1  2  3  4
  5  6  7  8  9
 10 11 12 13 14
idx 13 -> row 2, col 3
3D 4x3x5 round trip errors: 0, idx3(2,1,3) = 38
```

Check `idx3(2, 1, 3)` by hand: `2 * (3*5) + 1 * 5 + 3 = 30 + 5 + 3 = 38`. ✓

### The general rule: strides

Every N-dimensional layout is described by a **stride** per dimension: how many elements you skip when that coordinate increases by 1.

```
idx = i₀·stride₀ + i₁·stride₁ + … + iₙ₋₁·strideₙ₋₁
```

| Layout | Shape | Strides (elements) |
|---|---|---|
| Row-major 2D | (H, W) | (W, 1) |
| Column-major 2D | (H, W) | (1, H) |
| Row-major 3D | (D, H, W) | (H·W, W, 1) |
| Image HWC | (H, W, C) | (W·C, C, 1) |

The **last** dimension in row-major order has stride 1. It's the **fastest-varying** (contiguous) dimension. That fact is the key to performance (section 6.4) and to coalesced GPU access (section 6.11).

> ⚠️ **Overflow reminder (Chapter 2):** `row * W + col` with `int`s overflows past ~2.1 billion elements. Use `size_t` or cast before multiplying: `static_cast<size_t>(row) * W + col`.

---

## 6.4 Row-Major vs Column-Major

The same matrix can be stored two ways:

```
Matrix:   [ a b c ]
          [ d e f ]

Row-major (C, C++, NumPy default, PyTorch):   a b c d e f      idx = r * W + c
Column-major (Fortran, MATLAB, Julia, BLAS,   a d b e c f      idx = c * H + r
              cuBLAS, LAPACK):
```

Neither is "right". What matters is that **traversal order matches storage order**.

### Measured: why access order matters

```cpp
// traverse.cpp
#include <chrono>
#include <cstdio>
#include <vector>

int main() {
    const int N = 4096;                                 // 4096 x 4096 floats = 64 MB
    std::vector<float> m(static_cast<size_t>(N) * N, 1.0f);

    auto time = [&](const char* name, auto&& body) {
        auto t0 = std::chrono::steady_clock::now();
        float s = body();
        auto t1 = std::chrono::steady_clock::now();
        std::printf("%-28s %8.1f ms  (sum = %.0f)\n", name,
                    std::chrono::duration<double, std::milli>(t1 - t0).count(), s);
    };

    time("row by row (stride 1)", [&] {
        float s = 0;
        for (int r = 0; r < N; ++r)
            for (int c = 0; c < N; ++c) s += m[static_cast<size_t>(r) * N + c];
        return s;
    });
    time("column by column (stride N)", [&] {
        float s = 0;
        for (int c = 0; c < N; ++c)
            for (int r = 0; r < N; ++r) s += m[static_cast<size_t>(r) * N + c];
        return s;
    });
    return 0;
}
```

(`time` is a **lambda**, a small unnamed function stored in a variable. Chapter 18 covers lambdas. Here it just times the code you give it.)

```
row by row (stride 1)            20.3 ms  (sum = 16777216)
column by column (stride N)     220.2 ms  (sum = 16777216)
```

**Same data, same arithmetic, same answer, 11× slower.** The CPU loads memory in **cache lines** of 64 bytes (16 floats). Row-by-row traversal uses all 16 floats of each line it loads. Column-by-column jumps 16 KB per step, so it uses **one float per line** and throws the other 15 away. Chapter 21 explains caches in depth.

> 🎯 GPUs have the same principle at a larger scale. A warp of 32 threads reading 32 **consecutive** floats is served by a few wide memory transactions (**coalesced**). Reading 32 floats a whole row apart needs up to 32 separate transactions. Getting this right is often the biggest performance factor in a CUDA kernel.

---

## 6.5 Strides and Views: Same Memory, Different Shapes

A **view** describes existing memory with a base pointer, a shape and strides. It **owns nothing and copies nothing**. By changing only those numbers, one buffer can be seen as a sub-block, a single column, a transposed matrix or a downsampled grid:

```cpp
// views.cpp
#include <cstddef>
#include <cstdio>

// A non-owning view of 2D data: base pointer + shape + strides (in elements)
struct View2D {
    float* base;
    int rows, cols;
    std::ptrdiff_t row_stride, col_stride;

    float& at(int r, int c) const { return base[r * row_stride + c * col_stride]; }
};

void print(const char* name, const View2D& v) {
    std::printf("%s (%dx%d, strides %td,%td):\n", name, v.rows, v.cols, v.row_stride, v.col_stride);
    for (int r = 0; r < v.rows; ++r) {
        for (int c = 0; c < v.cols; ++c) std::printf("%4.0f", v.at(r, c));
        std::printf("\n");
    }
}

int main() {
    const int H = 4, W = 6;
    float data[H * W];
    for (int i = 0; i < H * W; ++i) data[i] = static_cast<float>(i);

    View2D full{data, H, W, W, 1};                       // the whole matrix
    View2D sub{data + 1 * W + 2, 2, 3, W, 1};            // 2x3 block starting at (1, 2)
    View2D transposed{data, W, H, 1, W};                 // swap shape AND strides: no copy!
    View2D column3{data + 3, H, 1, W, 1};                // one column
    View2D every_other{data, H / 2, W / 2, 2 * W, 2};    // downsample by 2 in each direction

    print("full", full);
    print("sub-block at (1,2)", sub);
    print("transposed view", transposed);
    print("column 3", column3);
    print("every other row/col", every_other);

    sub.at(0, 0) = -1.0f;                                // writing through a view changes the original
    std::printf("after sub.at(0,0) = -1: data[1*W+2] = %g\n", data[1 * W + 2]);
    return 0;
}
```

(`at` is a **member function**, a function that belongs to the struct. Chapter 11 covers classes. For now, read `v.at(r, c)` as "compute the index from `v`'s fields".)

```
full (4x6, strides 6,1):
   0   1   2   3   4   5
   6   7   8   9  10  11
  12  13  14  15  16  17
  18  19  20  21  22  23
sub-block at (1,2) (2x3, strides 6,1):
   8   9  10
  14  15  16
transposed view (6x4, strides 1,6):
   0   6  12  18
   1   7  13  19
   2   8  14  20
   3   9  15  21
   4  10  16  22
   5  11  17  23
column 3 (4x1, strides 6,1):
   3
   9
  15
  21
every other row/col (2x3, strides 12,2):
   0   2   4
  12  14  16
after sub.at(0,0) = -1: data[1*W+2] = -1
```

| View | Base | Shape | Strides | Trick |
|---|---|---|---|---|
| Sub-block at (r₀, c₀) | `data + r₀*W + c₀` | (h, w) | (W, 1) | Move the base, keep the row stride |
| Transpose | `data` | (W, H) | (1, W) | Swap shape **and** strides |
| Column c | `data + c` | (H, 1) | (W, —) | Stride W between elements |
| Downsample by 2 | `data` | (H/2, W/2) | (2W, 2) | Double both strides |

Notice the sub-block's row stride is still **W**, not 3. A sub-matrix's rows aren't contiguous with each other. This "base pointer + leading dimension" pattern is exactly how BLAS and cuBLAS describe sub-matrices (the `lda`, `ldb`, `ldc` parameters).

> 💡 This is how NumPy and PyTorch work internally: `x.T`, `x[1:3, 2:5]` and `x[::2, ::2]` create views with new strides. Only `.contiguous()` / `.copy()` actually move data. A transposed view is free to create, but **slow to traverse**, because its fast dimension now has stride W (section 6.4).

---

## 6.6 Pitched (Padded) Rows

Sometimes each row is given **extra padding** so every row starts at an aligned address. The distance between rows is then the **pitch** (in bytes), which is larger than the row's actual width.

```
width = 100 floats = 400 bytes,  pitch = 512 bytes (rounded up to a multiple of 128)

         ┌────────────── 400 bytes of data ─────────────┬── 112 pad ──┐
row 0    │ 0   1   2  ...                           99  │ ░░░░░░░░░░░ │   offset    0
row 1    │ 100 101 ...                              199 │ ░░░░░░░░░░░ │   offset  512
row 2    │ 200 ...                                  299 │ ░░░░░░░░░░░ │   offset 1024
         └──────────────────────────────────────────────┴─────────────┘
         ◄──────────────────────── pitch = 512 bytes ─────────────────►
```

Why waste memory? Because aligned rows make memory accesses faster. Every row starts on a boundary the hardware likes, so loads that begin a row are never split across memory transactions.

Access with a pitch:

```cpp
float* row_ptr = reinterpret_cast<float*>(reinterpret_cast<char*>(base) + r * pitch);  // pitch is in BYTES
float value = row_ptr[c];
```

Let's implement CUDA-style helpers:

```cpp
// pitch.cpp
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Like cudaMallocPitch: allocate 'height' rows of 'width_bytes', padding each row
// so every row starts on an 'align'-byte boundary. Returns the row pitch in BYTES.
int malloc_pitch(void** ptr, std::size_t* pitch, std::size_t width_bytes, std::size_t height,
                 std::size_t align = 128) {
    *pitch = (width_bytes + align - 1) / align * align;          // round up to a multiple of align
    *ptr = std::aligned_alloc(align, *pitch * height);
    return *ptr ? 0 : 1;
}

// Like cudaMemcpy2D: copy 'height' rows of 'width_bytes' between buffers with different pitches
void memcpy_2d(void* dst, std::size_t dpitch, const void* src, std::size_t spitch,
               std::size_t width_bytes, std::size_t height) {
    auto* d = static_cast<unsigned char*>(dst);
    auto* s = static_cast<const unsigned char*>(src);
    for (std::size_t r = 0; r < height; ++r)
        std::memcpy(d + r * dpitch, s + r * spitch, width_bytes);
}

int main() {
    const std::size_t W = 100, H = 4;                              // 100 floats per row = 400 bytes
    float* host = static_cast<float*>(std::malloc(W * H * sizeof(float)));   // tightly packed
    for (std::size_t i = 0; i < W * H; ++i) host[i] = static_cast<float>(i);

    float* padded = nullptr;
    std::size_t pitch = 0;
    malloc_pitch(reinterpret_cast<void**>(&padded), &pitch, W * sizeof(float), H);
    std::printf("row = %zu bytes, pitch = %zu bytes (%zu floats), wasted per row = %zu bytes\n",
                W * sizeof(float), pitch, pitch / sizeof(float), pitch - W * sizeof(float));

    memcpy_2d(padded, pitch, host, W * sizeof(float), W * sizeof(float), H);

    // Access element (r, c): step by PITCH bytes per row, not by W floats
    for (std::size_t r = 0; r < H; ++r) {
        const float* row = reinterpret_cast<const float*>(reinterpret_cast<const char*>(padded) + r * pitch);
        std::printf("row %zu starts at offset %4zu: row[0] = %3.0f, row[99] = %3.0f\n",
                    r, r * pitch, row[0], row[99]);
    }
    std::free(host);
    std::free(padded);
    return 0;
}
```

```
row = 400 bytes, pitch = 512 bytes (128 floats), wasted per row = 112 bytes
row 0 starts at offset    0: row[0] =   0, row[99] =  99
row 1 starts at offset  512: row[0] = 100, row[99] = 199
row 2 starts at offset 1024: row[0] = 200, row[99] = 299
row 3 starts at offset 1536: row[0] = 300, row[99] = 399
```

Notice that `memcpy_2d` has **two different pitches**: the packed host buffer (400 bytes per row) and the padded buffer (512 bytes per row). A single `memcpy` of the whole block would be wrong, because the rows would land in the wrong places.

> 🎯 These match CUDA's API almost exactly:
> ```cpp
> cudaMallocPitch(&d_ptr, &pitch, width * sizeof(float), height);       // the GPU picks the pitch
> cudaMemcpy2D(d_ptr, pitch, h_ptr, width * sizeof(float),               // dst, dpitch, src, spitch
>              width * sizeof(float), height, cudaMemcpyHostToDevice);    // width in bytes, rows, kind
> // in the kernel:
> float* row = (float*)((char*)d_ptr + r * pitch);
> ```
> The #1 pitch bug is treating the pitch as a count of **elements** instead of **bytes**.

---

## 6.7 Flat vs Jagged Arrays

There are two ways to build a runtime-sized 2D array:

```cpp
// jagged.cpp
#include <cstdio>
#include <cstdlib>

int main() {
    const int H = 4, W = 3;

    // Jagged: an array of row pointers, each row allocated separately
    float** jag = static_cast<float**>(std::malloc(H * sizeof(float*)));
    for (int r = 0; r < H; ++r) jag[r] = static_cast<float*>(std::malloc(W * sizeof(float)));

    // Flat: one allocation, rows back to back
    float* flat = static_cast<float*>(std::malloc(H * W * sizeof(float)));

    std::printf("jagged row starts:  ");
    for (int r = 0; r < H; ++r) std::printf("%p ", (void*)jag[r]);
    std::printf("\nflat row starts:    ");
    for (int r = 0; r < H; ++r) std::printf("%p ", (void*)(flat + r * W));
    std::printf("\n");

    long gap = reinterpret_cast<char*>(jag[1]) - reinterpret_cast<char*>(jag[0]);
    std::printf("jagged: gap between rows = %ld bytes (a row is only %zu bytes), allocations = %d\n",
                gap, W * sizeof(float), H + 1);
    std::printf("flat:   gap between rows = %zu bytes, allocations = 1\n", W * sizeof(float));

    for (int r = 0; r < H; ++r) std::free(jag[r]);
    std::free(jag);
    std::free(flat);
    return 0;
}
```

```
jagged row starts:  0x559fa5a9f2d0 0x559fa5a9f2f0 0x559fa5a9f310 0x559fa5a9f330 
flat row starts:    0x559fa5a9f350 0x559fa5a9f35c 0x559fa5a9f368 0x559fa5a9f374 
jagged: gap between rows = 32 bytes (a row is only 12 bytes), allocations = 5
flat:   gap between rows = 12 bytes, allocations = 1
```

```
Jagged (float**)                         Flat (float*)
┌─────┐    ┌───────┐                     ┌───────┬───────┬───────┬───────┐
│ ptr ├───►│ row 0 │                     │ row 0 │ row 1 │ row 2 │ row 3 │
├─────┤    └───────┘   ┌───────┐         └───────┴───────┴───────┴───────┘
│ ptr ├───────────────►│ row 1 │           one block, idx = r * W + c
├─────┤                └───────┘
│ ptr ├──► ... rows scattered anywhere in memory
```

| | Jagged `float**` | Flat `float*` |
|---|---|---|
| Allocations | H + 1 | 1 |
| Rows contiguous? | No: rows are scattered, with allocator overhead between them | Yes |
| Access cost | Two memory loads (row pointer, then element) | One load + arithmetic |
| Copy to GPU | H + 1 copies, **and the row pointers must be rewritten to device addresses** | **One `cudaMemcpy`** |
| Rows of different lengths? | Yes | Only with an extra offsets array |
| Cache / coalescing | Poor | Good |

> 💡 **Rule:** for GPU work, always use **one flat buffer + index arithmetic**. A `float**` copied to the GPU is useless, because the row pointers inside it are **host addresses**, which the GPU can't follow (Chapter 5, section 5.16).

---

## 6.8 Decomposing 2D Work into Blocks and Threads

CUDA organizes threads in a 2D (or 3D) **grid of blocks**. Each thread computes its own `(row, col)` from its block and thread coordinates. Let's simulate that on the CPU and see which block owns each element:

```cpp
// grid2d.cpp
#include <cstdio>

// Simulate a CUDA-style 2D launch on the CPU: which block and thread computes each element?
int main() {
    const int rows = 6, cols = 10;          // the matrix
    const int bx = 4, by = 4;               // block size: 4 x 4 threads
    const int grid_x = (cols + bx - 1) / bx;   // ceil-div in each dimension
    const int grid_y = (rows + by - 1) / by;
    char owner[rows][cols];

    int idle = 0;
    for (int block_y = 0; block_y < grid_y; ++block_y)
        for (int block_x = 0; block_x < grid_x; ++block_x)
            for (int thread_y = 0; thread_y < by; ++thread_y)
                for (int thread_x = 0; thread_x < bx; ++thread_x) {
                    int col = block_x * bx + thread_x;      // x -> columns
                    int row = block_y * by + thread_y;      // y -> rows
                    if (row < rows && col < cols)           // 2D bounds check
                        owner[row][col] = static_cast<char>('A' + block_y * grid_x + block_x);
                    else
                        ++idle;
                }

    std::printf("grid = %d x %d blocks of %d x %d threads, idle threads = %d\n", grid_x, grid_y, bx, by, idle);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) std::printf(" %c", owner[r][c]);
        std::printf("\n");
    }
    return 0;
}
```

```
grid = 3 x 2 blocks of 4 x 4 threads, idle threads = 36
 A A A A B B B B C C
 A A A A B B B B C C
 A A A A B B B B C C
 A A A A B B B B C C
 D D D D E E E E F F
 D D D D E E E E F F
```

What to notice:
- **Ceiling division in each dimension** (Chapter 3): 10 columns ÷ 4 → 3 blocks across, 6 rows ÷ 4 → 2 blocks down.
- **x maps to columns, y maps to rows.** By convention `x` is the fastest-varying thread index, so it goes with the contiguous dimension (columns in row-major). Consecutive `thread_x` values touch consecutive addresses, which is what makes GPU access coalesced.
- Blocks C, D, E and F hang off the edge. 6 blocks × 16 threads = 96 threads for 60 elements, so **36 threads are idle** and must be stopped by the **2D bounds check**.

> 🎯 The real kernel version of those four nested loops:
> ```cpp
> dim3 block(16, 16);
> dim3 grid((cols + 15) / 16, (rows + 15) / 16);
> kernel<<<grid, block>>>(d_data, rows, cols);
>
> __global__ void kernel(float* data, int rows, int cols) {
>     int col = blockIdx.x * blockDim.x + threadIdx.x;
>     int row = blockIdx.y * blockDim.y + threadIdx.y;
>     if (row < rows && col < cols) data[row * cols + col] *= 2.0f;
> }
> ```
> The two outer loops become `blockIdx`, the two inner loops become `threadIdx`, and the hardware runs them all in parallel.

---

## 6.9 Indexing Patterns

### Neighbors and boundaries (stencils)

Many algorithms (blur, edge detection, physics simulations) compute each output from a **neighborhood** of inputs. Near the edges some neighbors don't exist, so you need a **boundary policy**:

| Policy | Neighbor index for `c - 1` when `c = 0` | Used for |
|---|---|---|
| **Clamp** (replicate edge) | `0` | Images |
| **Wrap** (periodic) | `W - 1` | Physics with periodic boundaries (Chapter 3's `wrap()`) |
| **Zero** (constant) | Treat the value as 0 | Convolutions in neural networks (zero padding) |
| **Skip** | Compute only interior points | Simple solvers |

```cpp
// stencil2d.cpp
#include <cstdio>

inline int clamp(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// 3x3 box blur; out-of-range neighbors are clamped to the nearest edge pixel
void blur3x3(const float* in, float* out, int H, int W) {
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c) {
            float sum = 0.0f;
            for (int dr = -1; dr <= 1; ++dr)
                for (int dc = -1; dc <= 1; ++dc) {
                    int rr = clamp(r + dr, 0, H - 1);
                    int cc = clamp(c + dc, 0, W - 1);
                    sum += in[rr * W + cc];
                }
            out[r * W + c] = sum / 9.0f;
        }
}

int main() {
    const int H = 5, W = 7;
    float img[H * W] = {}, out[H * W];
    img[2 * W + 3] = 9.0f;                    // one bright pixel in the middle
    img[0 * W + 0] = 9.0f;                    // and one in the corner
    blur3x3(img, out, H, W);
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) std::printf("%5.2f", out[r * W + c]);
        std::printf("\n");
    }
    return 0;
}
```

```
 4.00 2.00 0.00 0.00 0.00 0.00 0.00
 2.00 1.00 1.00 1.00 1.00 0.00 0.00
 0.00 0.00 1.00 1.00 1.00 0.00 0.00
 0.00 0.00 1.00 1.00 1.00 0.00 0.00
 0.00 0.00 0.00 0.00 0.00 0.00 0.00
```

The middle pixel spreads evenly into a 3×3 square of 1.00s. The corner pixel gives **4.00** at (0,0), because clamping makes the corner pixel count **four times** in its own neighborhood: (−1,−1), (−1,0), (0,−1) and (0,0) all clamp to (0,0). Boundary policies change results, so choose one deliberately.

> 💡 On a GPU, a stencil's neighbor offsets (`r ± 1`) are why a block loads a **tile plus a "halo"** border of extra elements into shared memory.

### Tiles

A **tile** is a fixed-size sub-block. Tiling turns `(row, col)` into a pair of coordinates:

```
tile_row = row / T,    within_row = row % T        row = tile_row * T + within_row
tile_col = col / T,    within_col = col % T        col = tile_col * T + within_col
```

This is exactly blocks and threads again: `blockIdx` is the tile, and `threadIdx` is the position inside it.

---

## 6.10 Core Matrix Operations on Flat Arrays

### Transpose, naive and tiled

```cpp
// transpose.cpp
#include <chrono>
#include <cstdio>
#include <vector>

void transpose_naive(const float* in, float* out, int rows, int cols) {
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            out[static_cast<size_t>(c) * rows + r] = in[static_cast<size_t>(r) * cols + c];
}

void transpose_tiled(const float* in, float* out, int rows, int cols, int T) {
    for (int r0 = 0; r0 < rows; r0 += T)                 // loop over tiles
        for (int c0 = 0; c0 < cols; c0 += T)
            for (int r = r0; r < r0 + T && r < rows; ++r)    // loop inside one tile
                for (int c = c0; c < c0 + T && c < cols; ++c)
                    out[static_cast<size_t>(c) * rows + r] = in[static_cast<size_t>(r) * cols + c];
}

int main() {
    const int R = 4096, C = 4096;
    std::vector<float> in(static_cast<size_t>(R) * C), a(in.size()), b(in.size());
    for (size_t i = 0; i < in.size(); ++i) in[i] = static_cast<float>(i);

    auto t0 = std::chrono::steady_clock::now();
    transpose_naive(in.data(), a.data(), R, C);
    auto t1 = std::chrono::steady_clock::now();
    transpose_tiled(in.data(), b.data(), R, C, 32);
    auto t2 = std::chrono::steady_clock::now();

    bool same = (a == b);
    bool correct = a[static_cast<size_t>(7) * R + 3] == in[static_cast<size_t>(3) * C + 7];
    std::printf("naive: %.1f ms   tiled (32x32): %.1f ms   same result: %d   spot check: %d\n",
                std::chrono::duration<double, std::milli>(t1 - t0).count(),
                std::chrono::duration<double, std::milli>(t2 - t1).count(), same, correct);
    return 0;
}
```

```
naive: 190.5 ms   tiled (32x32): 69.9 ms   same result: 1   spot check: 1
```

(Times vary between runs. A second run gave 309 ms vs 91 ms. The ratio of about 3× is what's consistent.)

**Why transpose is hard:** reading `in` row by row is contiguous, but writing `out[c * rows + r]` jumps a whole row per step. **One side of a transpose is always strided.** Tiling keeps a 32×32 block of both arrays in cache while working on it, so the strided writes hit cache instead of RAM.

> 🎯 Matrix transpose is *the* classic CUDA optimization exercise. A naive kernel has uncoalesced writes. The fix is the same idea: load a tile into **shared memory** (`__shared__ float tile[32][33];`, where the extra column avoids "bank conflicts"), then write it out transposed and coalesced.

### Matrix-vector and matrix-matrix multiply, in both layouts

```cpp
// matmul.cpp
#include <cstdio>

// y = A x       A is M x K (row-major), x has K elements, y has M
void matvec(const float* A, const float* x, float* y, int M, int K) {
    for (int i = 0; i < M; ++i) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += A[i * K + k] * x[k];
        y[i] = sum;
    }
}

// C = A B       A is M x K, B is K x N, C is M x N (all row-major)
void matmul(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) sum += A[i * K + k] * B[k * N + j];
            C[i * N + j] = sum;
        }
}

// The same product when every matrix is stored COLUMN-major (the cuBLAS / Fortran convention)
void matmul_colmajor(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) sum += A[k * M + i] * B[j * K + k];
            C[j * M + i] = sum;
        }
}

int main() {
    const int M = 2, K = 3, N = 2;
    float A[M * K] = {1, 2, 3,
                      4, 5, 6};                 // 2x3, row-major
    float B[K * N] = {7,  8,
                      9, 10,
                      11, 12};                  // 3x2, row-major
    float x[K] = {1, 0, -1};
    float y[M], C[M * N];

    matvec(A, x, y, M, K);
    std::printf("A x = [%g, %g]\n", y[0], y[1]);

    matmul(A, B, C, M, N, K);
    std::printf("A B (row-major)    = [[%g, %g], [%g, %g]]\n", C[0], C[1], C[2], C[3]);

    // Store A and B column-major and multiply again
    float Acm[M * K], Bcm[K * N], Ccm[M * N];
    for (int i = 0; i < M; ++i) for (int k = 0; k < K; ++k) Acm[k * M + i] = A[i * K + k];
    for (int k = 0; k < K; ++k) for (int j = 0; j < N; ++j) Bcm[j * K + k] = B[k * N + j];
    matmul_colmajor(Acm, Bcm, Ccm, M, N, K);
    std::printf("A B (column-major) = [[%g, %g], [%g, %g]]   raw memory: %g %g %g %g\n",
                Ccm[0], Ccm[2], Ccm[1], Ccm[3], Ccm[0], Ccm[1], Ccm[2], Ccm[3]);

    // The cuBLAS trick: a row-major matrix IS its transpose in column-major.
    // So computing B^T A^T in column-major gives (AB)^T column-major = AB row-major.
    float T[M * N];
    matmul_colmajor(B, A, T, N, M, K);   // pass row-major B and A, swap the order
    std::printf("trick: B^T A^T col-major, read as row-major = [[%g, %g], [%g, %g]]\n", T[0], T[1], T[2], T[3]);
    return 0;
}
```

```
A x = [-2, -2]
A B (row-major)    = [[58, 64], [139, 154]]
A B (column-major) = [[58, 64], [139, 154]]   raw memory: 58 139 64 154
trick: B^T A^T col-major, read as row-major = [[58, 64], [139, 154]]
```

Three things to take away:

1. **The math is identical. Only the index formulas change.** Row-major `A[i][k]` is `A[i*K + k]`. Column-major is `A[k*M + i]`.
2. The column-major result holds the **same matrix**, but its raw memory order is `58 139 64 154` (down the columns).
3. **The cuBLAS trick:** a row-major M×N matrix, read as column-major, *is* its N×M transpose. Since (AB)ᵀ = BᵀAᵀ, you can get a row-major `C = AB` from a column-major library by **passing B and A in swapped order** and swapping M and N. No transposes or copies needed. This is how virtually every C++ program calls `cublasSgemm` on row-major data.

> 💡 In naive `matmul`, the inner loop reads `B[k * N + j]` with stride N, the slow pattern from section 6.4. Reordering the loops (i, k, j) fixes that on the CPU. Chapter 21 measures it, and Chapter 27's capstone builds a tiled version.

---

## 6.11 Images and Tensors: Layout Conventions

An RGB image has three dimensions: height, width and channel. There are two common layouts:

```cpp
// layouts.cpp
#include <cstdio>

int main() {
    const int H = 2, W = 3, C = 3;              // a tiny 2x3 RGB image
    unsigned char hwc[H * W * C];               // interleaved: R G B R G B ...
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < C; ++c)
                hwc[(y * W + x) * C + c] = static_cast<unsigned char>(10 * (y * W + x) + c);

    unsigned char chw[C * H * W];               // planar: all R, then all G, then all B
    for (int c = 0; c < C; ++c)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                chw[(c * H + y) * W + x] = hwc[(y * W + x) * C + c];

    std::printf("HWC (interleaved): ");
    for (int i = 0; i < H * W * C; ++i) std::printf("%d ", hwc[i]);
    std::printf("\nCHW (planar):      ");
    for (int i = 0; i < H * W * C; ++i) std::printf("%d ", chw[i]);
    std::printf("\n");
    return 0;
}
```

```
HWC (interleaved): 0 1 2 10 11 12 20 21 22 30 31 32 40 41 42 50 51 52 
CHW (planar):      0 10 20 30 40 50 1 11 21 31 41 51 2 12 22 32 42 52 
```

(Each value encodes `10 × pixel + channel`, so `31` means pixel 3, channel G.)

| Layout | Index of (y, x, c) | Who uses it |
|---|---|---|
| **HWC** (interleaved) | `(y*W + x)*C + c` | Image files, OpenCV, displays, `uchar4`/`float4` pixel types |
| **CHW** (planar) | `(c*H + y)*W + x` | Many classic deep-learning frameworks |
| **NCHW** (batch of CHW) | `((n*C + c)*H + y)*W + x` | PyTorch default, cuDNN's traditional default |
| **NHWC** (batch of HWC) | `((n*H + y)*W + x)*C + c` | TensorFlow default. Often preferred for Tensor Core convolutions. |

HWC versus CHW is the image version of **AoS vs SoA** (Array of Structures vs Structure of Arrays), which Chapter 8 covers in depth. Converting between them is a common GPU kernel: it's really a transpose.

---

## 6.12 CUDA Connection

| Chapter 6 concept | CUDA usage |
|---|---|
| Flat buffers | All device memory is a flat byte array: `cudaMalloc(&d, H * W * sizeof(float))` |
| `idx = row * W + col` | `data[row * width + col]` inside kernels |
| 2D grid decomposition | `col = blockIdx.x*blockDim.x + threadIdx.x; row = blockIdx.y*blockDim.y + threadIdx.y;` |
| x = fastest dimension | Map `threadIdx.x` to the **contiguous** dimension (columns in row-major) for **coalesced** access |
| 2D bounds check | `if (row < H && col < W)` |
| `dim3` | `dim3 block(16, 16); dim3 grid((W+15)/16, (H+15)/16);`, ceil-div per dimension |
| Pitch | `cudaMallocPitch`, `cudaMemcpy2D`, `(float*)((char*)base + row * pitch)`. Pitch is in **bytes**. |
| 3D | `cudaMalloc3D`, `cudaPitchedPtr`, 3D grids with `blockIdx.z` |
| Column-major | cuBLAS, cuSOLVER and cuSPARSE (for dense parts) are column-major. Use the swap trick for row-major data. |
| Leading dimension | `lda`, `ldb`, `ldc` parameters in cuBLAS = row/column strides (section 6.5) |
| Strided views | Sub-matrices passed to cuBLAS via base pointer + leading dimension. Strided batched GEMM. |
| Jagged arrays | Avoid: host row pointers are meaningless on the device |
| Transpose | Classic shared-memory tiling exercise, with `tile[32][33]` padding |
| Stencils | Load a tile + halo into `__shared__` memory |
| Tensor layouts | NCHW vs NHWC in cuDNN. HWC images as `uchar4`. |

---

## Hands-On Labs

```bash
mkdir -p ~/cpp-for-cuda/ch06 && cd ~/cpp-for-cuda/ch06
```

Compile with `-std=c++17 -Wall -Wextra -g -fsanitize=address,undefined` for correctness labs, and with `-O2` (no sanitizers) for timing labs.

### Lab 1 — See the Layout

1. Run `layout2d.cpp`.
2. Change it to a `double a[2][3][4]` 3D array. Print the byte offset of every element and confirm it equals `((z*3 + y)*4 + x) * 8`.
3. Print `sizeof(a)`, `sizeof(a[0])` and `sizeof(a[0][0])`. Explain each.

### Lab 2 — An Index Helper Library

Write `index.h` with `inline` functions (Chapter 4) and test each one in `main` by round-tripping every element of a small array:

```cpp
size_t idx2(size_t r, size_t c, size_t W);
void   unidx2(size_t idx, size_t W, size_t* r, size_t* c);
size_t idx3(size_t z, size_t y, size_t x, size_t H, size_t W);
void   unidx3(size_t idx, size_t H, size_t W, size_t* z, size_t* y, size_t* x);
size_t idx_colmajor(size_t r, size_t c, size_t H);
size_t idx_nchw(size_t n, size_t c, size_t y, size_t x, size_t C, size_t H, size_t W);
```

Bonus: write a generic `size_t idx_nd(const size_t* coords, const size_t* strides, int ndim)`, plus `void row_major_strides(const size_t* shape, size_t* strides, int ndim)` that computes the strides from a shape.

### Lab 3 — Measure Access Order

1. Run `traverse.cpp` at `-O2`.
2. Repeat for N = 256, 1024, 4096 and 8192. At which size does the column-order penalty appear? (Hint: compare the matrix size with your CPU's cache sizes. Run `lscpu | grep cache`.)
3. Store the matrix column-major instead and repeat. Which loop order is fast now?

### Lab 4 — Views

1. Run `views.cpp`.
2. Add views for: the **last row**, the **main diagonal** (what's the stride?), a **horizontally flipped** matrix (negative column stride, base at the end of the first row), and the **bottom-right 2×2 block**.
3. Write `void fill(const View2D& v, float value)` and `float sum(const View2D& v)`. Use them to zero out a sub-block of the original matrix through a view, then print the full matrix.
4. Write `View2D transpose(const View2D& v)` that returns a transposed view of **any** view. Check that transposing twice gives the original.

### Lab 5 — Pitched Memory

1. Run `pitch.cpp` with ASan.
2. Write `float& at_pitched(float* base, size_t pitch, size_t r, size_t c)`.
3. Write a function that adds 1 to every element of a pitched H×W buffer. Verify that the **padding bytes are never touched**: fill the whole allocation with a sentinel value like `-999.0f` first, then check the padding still holds it afterwards.
4. Copy a 100×4 sub-region out of a 200×10 packed matrix into a pitched buffer with `memcpy_2d`. (Hint: `src` = address of the first element of the sub-region, `spitch` = the full matrix's row size in bytes.)

### Lab 6 — 2D Grid Simulation

1. Run `grid2d.cpp`.
2. Change the block size to 8×2 and then 3×5. Predict the grid size and idle thread count before running.
3. Write `void launch_2d(int rows, int cols, int bx, int by, void (*kernel)(int row, int col, float* data, int cols), float* data)` that runs the four nested loops and calls `kernel` for every in-bounds `(row, col)`. Implement two kernels with it: "set each element to `row * 100 + col`" and "double each element". (This is your CPU stand-in for `kernel<<<grid, block>>>`, which Chapter 23 will extend.)

### Lab 7 — Stencils and Boundaries

1. Run `stencil2d.cpp`.
2. Add a `BoundaryMode` parameter (`CLAMP`, `WRAP`, `ZERO`) and implement all three. Run each on the corner-pixel image and explain the difference at (0,0).
3. Implement a 3×3 **Sobel** edge detector (`Gx = [[-1,0,1],[-2,0,2],[-1,0,1]]`, `Gy` = its transpose, output `sqrt(Gx² + Gy²)`) on a 16×16 image with a vertical edge down the middle. Print the result.

### Lab 8 — Transpose and Matmul

1. Run `transpose.cpp` at `-O2` and try tile sizes 8, 16, 32, 64 and 128. Which is fastest on your machine?
2. Run `matmul.cpp`. Then write `matmul_ikj` (loop order i, k, j) and verify it produces the same result as `matmul`. Benchmark both on 512×512 matrices. (Results may differ in the last few bits. Compare with a tolerance, as in Chapter 2.)
3. Verify the cuBLAS swap trick on random 3×5 × 5×4 matrices: compare `matmul` (row-major) with `matmul_colmajor(B, A, …)` element by element.

---

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| `r * W + c` with the **wrong W** (using H, or the sub-matrix width) | Scrambled data | Name it: `row_stride` / leading dimension |
| Row-major and column-major mixed up | Results look transposed | Know each library's convention (cuBLAS = column-major) |
| Traversing against the storage order | 10× slower code | Make the inner loop walk the stride-1 dimension |
| Pitch treated as elements, not bytes | Wrong rows, out of bounds | `(char*)base + r * pitch` |
| One `memcpy` for pitched data | Rows misplaced | Use a row-by-row 2D copy |
| `int` overflow in `r * W + c` | Negative index on big arrays | `size_t`, cast before multiplying |
| `float**` sent to the GPU | Illegal address | Flat buffer + indices |
| Missing 2D bounds check | Out-of-bounds writes at the edges | `if (row < H && col < W)` |
| `x` mapped to rows | Uncoalesced GPU access | `threadIdx.x` → contiguous dimension |
| Unplanned boundary handling | Neighbors read out of bounds | Pick clamp / wrap / zero / skip explicitly |

---

## Exercises

**Easy**
1. A 1080×1920 RGB image is stored HWC with 1 byte per channel. What's the byte offset of the green channel of pixel (row 100, col 200)? What would it be in CHW?
2. For a 5×7 row-major matrix, which `(row, col)` is index 23?
3. What are the strides of a row-major 2×3×4 array? Of a column-major one?

**Medium**
4. Write `void rotate90(const float* in, float* out, int H, int W)` (clockwise). What is the shape of `out`? Express it as an index formula first.
5. Implement `void im2col(const float* img, float* cols, int H, int W, int K)`, which copies every K×K patch of an H×W image into a column of a matrix (valid patches only). Print the matrix for a 4×4 image and K = 2. (This is how many GPU libraries turn convolution into a matrix multiply.)
6. Write NHWC ↔ NCHW conversion functions for a batch of N images and verify the round trip.

**Challenging**
7. Implement `void transpose_inplace(float* m, int N)` for a square matrix without a second buffer, then a tiled version. Benchmark both against the out-of-place tiled transpose.
8. Implement a **2D prefix sum** (summed-area table): `S[r][c]` = the sum of all elements above and to the left, inclusive. Then use it to compute the sum of any rectangle in O(1) with four lookups. Verify against brute force for 100 random rectangles. (Summed-area tables are used in fast box filters on GPUs.)

---

## Quiz

1. How is `float a[3][4]` laid out in memory?
2. Write the flat index for `(row, col)` in a row-major H×W matrix, and the inverse.
3. Write the flat index for `(z, y, x)` in a D×H×W volume.
4. What are the strides of a row-major H×W matrix? Of its transposed view?
5. Why was column-by-column traversal 11× slower?
6. What is a "leading dimension"?
7. What is a pitch, and in what unit does CUDA express it?
8. Why is a `float**` jagged array a bad fit for GPUs?
9. For a 2D CUDA launch, which thread index should map to columns in a row-major matrix, and why?
10. How many blocks of 16×16 threads cover a 1000×600 (rows × cols) image?
11. Why is one side of a transpose always strided?
12. Which storage order does cuBLAS use, and how do you compute a row-major C = A·B with it?
13. Give the index formula for NCHW.

<details>
<summary><b>Answers</b></summary>

1. Row by row: `a[0][0..3]`, then `a[1][0..3]`, then `a[2][0..3]`. That's 12 contiguous floats.
2. `idx = row * W + col`. `row = idx / W`, `col = idx % W`.
3. `(z * H + y) * W + x`.
4. Row-major: (W, 1). Transposed view: shape (W, H), strides (1, W).
5. Each step jumped W floats (16 KB), so every 64-byte cache line was loaded to use only 4 bytes. Row order uses the whole line.
6. The distance (in elements) between the starts of consecutive rows (row-major) or columns (column-major). For a full matrix it's W (or H). For a sub-matrix it's the parent matrix's dimension.
7. The byte distance between the starts of consecutive rows, including padding. CUDA expresses it in **bytes**.
8. It needs many allocations and copies, rows aren't contiguous, every access needs an extra pointer load, and the row pointers are host addresses that are invalid on the device.
9. `threadIdx.x`. Consecutive threads in a warp then access consecutive addresses (coalesced), because columns are the contiguous dimension.
10. `ceil(600/16) × ceil(1000/16) = 38 × 63 = 2394` blocks (grid.x = 38 for columns, grid.y = 63 for rows).
11. Reading row r of the input means writing column r of the output (or vice versa). Rows and columns can't both be contiguous in the same layout.
12. Column-major. Call it with the operands swapped (B first, then A) and M and N swapped. The column-major result BᵀAᵀ = (AB)ᵀ is exactly AB in row-major.
13. `((n * C + c) * H + y) * W + x`.

</details>

---

## Cheat Sheet

```cpp
// ── Flat indexing (row-major) ───────────────────────────────
idx = row * W + col;                     row = idx / W;  col = idx % W;
idx = (z * H + y) * W + x;
idx = static_cast<size_t>(row) * W + col;     // avoid int overflow

// ── Column-major ────────────────────────────────────────────
idx = col * H + row;                     // Fortran / BLAS / cuBLAS

// ── Strides & views ─────────────────────────────────────────
// element(i, j) = base[i * row_stride + j * col_stride]
// sub-block at (r0,c0): base + r0*W + c0, strides (W, 1)
// transpose view:       swap shape and strides → (1, W)
// column c:             base + c, stride W

// ── Pitched rows (pitch in BYTES) ──────────────────────────
float* row = reinterpret_cast<float*>(reinterpret_cast<char*>(base) + r * pitch);
pitch = (width_bytes + align - 1) / align * align;

// ── 2D work decomposition ───────────────────────────────────
grid_x = (cols + bx - 1) / bx;   grid_y = (rows + by - 1) / by;
col = block_x * bx + thread_x;   row = block_y * by + thread_y;   // x → contiguous dim
if (row < rows && col < cols) { ... }

// ── Tensor layouts ──────────────────────────────────────────
HWC : (y*W + x)*C + c            CHW : (c*H + y)*W + x
NCHW: ((n*C + c)*H + y)*W + x    NHWC: ((n*H + y)*W + x)*C + c

// ── Rules ───────────────────────────────────────────────────
// 1. One flat buffer, never float** for GPU data
// 2. Inner loop / threadIdx.x walks the stride-1 dimension
// 3. Always bounds-check both dimensions
```

| CUDA | Meaning |
|---|---|
| `dim3 block(16,16), grid((W+15)/16, (H+15)/16)` | 2D launch, ceil-div per dimension |
| `blockIdx.x*blockDim.x + threadIdx.x` | Global column (x) |
| `cudaMallocPitch(&p, &pitch, wBytes, h)` | Padded 2D allocation (pitch in bytes) |
| `cudaMemcpy2D(dst, dpitch, src, spitch, wBytes, h, kind)` | Row-by-row copy |
| `cublasSgemm(..., B, ldb, A, lda, ..., C, ldc)` with N and M swapped | Row-major C = A·B via column-major cuBLAS |
| `__shared__ float tile[32][33]` | Padded shared-memory tile for transpose |

---

**Next:** Chapter 7 — Dynamic Memory and Memory Safety ⭐
