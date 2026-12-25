# Chapter 26 — Reading CUDA-Flavored C++

> **Part 4 — Bridge to CUDA** · Prerequisites: Chapters 1–25 · Estimated time: 7–8 hours

Twenty-five chapters of C++ and CPU parallelism lead here. **CUDA C++ is C++ with a handful of extensions**: a few qualifiers, one launch syntax, four built-in variables, and a list of things you may not do in code that runs on the GPU. This chapter is the dictionary. Every concept you already know appears again, in CUDA spelling, and by the end you can read a `.cu` file line by line and say what runs where, what lives in which memory, and what is illegal.

---

## Learning Objectives

After this chapter you can:

- Explain what **`nvcc`** does with a `.cu` file (host path and device path) and what `__CUDACC__` and `__CUDA_ARCH__` mean.
- Use the four **function qualifiers**, `__global__`, `__device__`, `__host__` and `__host__ __device__`, and say who may call whom.
- Use the **variable qualifiers** `__shared__` (static and dynamic), `__constant__`, `__device__` and `__managed__`, and map each to a memory space from Chapter 21.
- Read and write the **launch syntax** `kernel<<<grid, block, sharedBytes, stream>>>(args)`, and explain it as an ordinary function call with extra data.
- Use **`dim3`**, **`threadIdx`**, **`blockIdx`**, **`blockDim`** and **`gridDim`** as plain structs and compute 1-D, 2-D and grid-stride indices.
- List what C++ **is and is not allowed in device code**, and recognize the compiler error for each violation.
- Apply the **host/device sharing patterns**: `__host__ __device__` functions, functors, kernel templates, `#ifdef __CUDA_ARCH__`.
- **Translate** Chapter 23's CPU-simulator kernels into real `.cu` files.

---

## 26.0 What was tested here, and what was not (read this first)

**There is no `nvcc` and no GPU on this machine.** Everything else in the course was compiled and run; this chapter needed a different strategy, and you should know exactly what it proves.

I built two **test rigs** (their source is in the appendix, Section 26.13) and used them on every `.cu` file in the chapter:

| Rig | What it is | What it verifies |
|---|---|---|
| **A. clang's CUDA front end** (`clang++ -x cuda -fsyntax-only`, host pass and device pass, with a small stub header instead of the CUDA toolkit) | the real *language rules* of CUDA C++, implemented by a real compiler | syntax, qualifiers, who may call whom, what is allowed in device code, the `<<<>>>` syntax, type checking of kernel calls |
| **B. a CPU emulation header** (`cuda_emu.h` + a 75-line rewriter `cu2cpp.py`) that runs the **unchanged `.cu` files** with `g++` | every thread of a block is a real `std::thread`; `__syncthreads()` is a real barrier; `__shared__` is shared by the block; blocks run one at a time | the **logic** of kernels and host code: indexing, guards, shared-memory tiles, reductions, atomics, RAII wrappers, the runtime-API calls |

What this chapter **cannot** show you, because it needs the real thing: whether `nvcc` accepts a file (its diagnostics differ from clang's), any run on a GPU, **performance** (the emulator is slower than a plain loop, by construction), the exact device memory model (in the emulator a "device pointer" can be dereferenced on the host, which a real GPU forbids), warps and divergence, and nvcc-specific behaviour such as FMA contraction. **Where I describe `nvcc` flags or CUDA limits I am quoting the CUDA documentation as I know it, and I mark them "untested".** Every correct program ran clean under ASan and UBSan in the emulator (and TSan, for `vadd`, `stencil` and `qualifiers`), and every file except the deliberately wrong ones was accepted by clang's CUDA front end for both the host and the device side. (`bad_guard.cu` and `bad_sync.cu` are *meant* to fail at run time; clang accepts them, because these are run-time bugs, not language errors.)

> **If you have a GPU:** the labs tell you what to compile with real `nvcc`. The files are written as real CUDA, not as emulator code: `#include <cuda_runtime.h>`, `<<<...>>>`, `cudaMalloc`.

---

## 26.1 The compilation model: one file, two compilers

A `.cu` file is C++ source that contains **host code** (runs on the CPU) and **device code** (runs on the GPU). `nvcc` is a compiler *driver*: it splits the file, sends the host part to your ordinary host compiler (`g++`, Chapter 1), compiles the device part for the GPU, and **embeds the GPU binary into the host executable**. You run one program.

```
                         ┌─ host code ──────────► host compiler (g++) ──┐
   file.cu ─── nvcc ─────┤                                               ├─► one executable
                         └─ device code ─► device compiler ─► PTX / SASS ┘   (GPU code embedded in it)
```

Two predefined macros tell code **which pass it is in**:

| Macro | Defined when | Use |
|---|---|---|
| `__CUDACC__` | the file is being compiled by `nvcc` (both passes) | "this is CUDA code" |
| `__CUDA_ARCH__` | **only** in the *device* pass (its value is the target compute capability, e.g. 700) | `#ifdef __CUDA_ARCH__` inside a `__host__ __device__` function selects a device-only code path |

Typical command lines (untested here; check your toolkit's manual):

```bash
nvcc -O2 -std=c++17 -arch=sm_70 vadd.cu -I lab -o vadd      # -arch=sm_XX: the GPU generation you compile for
nvcc -O2 -std=c++17 -lineinfo vadd.cu -o vadd               # source lines in profilers (Chapter 25)
nvcc -g -G -std=c++17 vadd.cu -o vadd_debug                 # host + device debug info for cuda-gdb (slow kernels)
nvcc --fmad=false ...                                        # no fused multiply-add (Chapter 24)
```

> This is the same model as Chapter 1 (preprocess, compile, link), with a second compiler for the device side. **Host code in a `.cu` file is just C++** and everything in Chapters 1–25 applies to it unchanged.

---

## 26.2 Function qualifiers: where does this function run, and who calls it?

| Qualifier | Runs on | Callable from | Notes |
|---|---|---|---|
| `__global__` | **device** | **host** (with `<<<>>>`) | a **kernel**; must return `void`; the launch is **asynchronous** |
| `__device__` | device | device (kernels and other device functions) | cannot be called from the host |
| `__host__` | host | host | the default for a function with no qualifier |
| `__host__ __device__` | **both** (compiled twice) | host and device | one source, two compiled versions |

Read the table as a call matrix. A host function can call a `__global__` function only through a launch; a `__global__` or `__device__` function can call `__device__` and `__host__ __device__` functions; **nothing on the device can call a host-only function.** The compiler enforces it (Section 26.7 shows the actual error messages).

Here is the first lab, a vector add, side by side with the Chapter 23 simulator version it replaces:

```cpp
// Chapter 23 (CPU simulator):
auto vadd = [&](const Ctx& c) {                                   // one call per simulated thread; captures A, B, C, n by reference
    unsigned i = c.blockIdx.x * c.blockDim.x + c.threadIdx.x;
    if (i < n) C[i] = A[i] + B[i];
};
launch(grid, block, vadd);
```

```cpp
// vadd.cu - vector add, translated from the Chapter 23 simulator lambda into a real CUDA kernel
// Build with a GPU toolkit:   nvcc -O2 -std=c++17 vadd.cu -I lab -o vadd
#include <cstdio>
#include <vector>
#include "cuda_check.h"
#include "device_buffer.h"

// Chapter 23:   auto vadd = [&](const Ctx& c) { unsigned i = c.blockIdx.x * c.blockDim.x + c.threadIdx.x;  if (i < n) C[i] = A[i] + B[i]; };
// CUDA:         the same body, with the built-in variables instead of the Ctx parameter
__global__ void vadd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;       // global thread index
    if (i < n) c[i] = a[i] + b[i];                       // the guard: the last block is partly empty
}

int main() {
    const int n = 100003;                                // NOT a multiple of the block size, on purpose
    std::vector<float> h_a(n), h_b(n);
    for (int i = 0; i < n; ++i) { h_a[i] = static_cast<float>(i); h_b[i] = 2.0f * static_cast<float>(i); }

    DeviceBuffer<float> d_a(n), d_b(n), d_c(n);          // cudaMalloc; cudaFree happens automatically
    d_a.copy_from_host(h_a);
    d_b.copy_from_host(h_b);
    d_c.zero();

    const int block = 256;
    const int grid = (n + block - 1) / block;            // ceiling division: enough blocks to cover n
    std::printf("n = %d, block = %d, grid = %d  (%d threads launched, %d idle in the last block)\n",
                n, block, grid, grid * block, grid * block - n);
    vadd<<<grid, block>>>(d_a.get(), d_b.get(), d_c.get(), n);
    CUDA_CHECK_KERNEL();

    std::vector<float> h_c = d_c.to_host();
    int bad = 0;
    for (int i = 0; i < n; ++i) if (h_c[i] != h_a[i] + h_b[i]) ++bad;      // one IEEE addition per element: bit-identical
    std::printf("vector add: %s (%d mismatches)\n", bad == 0 ? "PASS" : "FAIL", bad);

    // A launch with an impossible configuration does NOT stop the program and returns nothing: you must ask.
    vadd<<<grid, 2048>>>(d_a.get(), d_b.get(), d_c.get(), n);              // 2048 threads per block is above the limit of 1024
    cudaError_t e = cudaGetLastError();
    std::printf("launch with 2048 threads per block: %s\n", e == cudaSuccess ? "no error (!)" : cudaGetErrorString(e));
    return bad == 0 ? 0 : 1;
}
```

Output (CPU emulation; the file is also accepted by clang's CUDA front end, host and device pass):

```
n = 100003, block = 256, grid = 391  (100096 threads launched, 93 idle in the last block)
vector add: PASS (0 mismatches)
launch with 2048 threads per block: invalid configuration argument
```

What changed from the simulator version, and why:

- **The `Ctx` parameter disappeared.** `blockIdx`, `blockDim`, `threadIdx` are **built-in variables** that are simply *there* inside a kernel (Section 26.5).
- **The lambda captures became parameters.** The simulator's `[&]` captured `std::vector`s by reference. A real kernel runs on a different processor with its own memory, so everything it uses must be **passed as an argument or live in device memory**: here, three raw `float*` and an `int`. *You cannot capture host data.*
- **The memory had to be moved.** `DeviceBuffer<float>` (Chapters 12–14 applied to `cudaMalloc`/`cudaFree`, listed in Section 26.8) allocates device memory, `copy_from_host` / `to_host` call `cudaMemcpy`.
- **`CUDA_CHECK_KERNEL()`** = `cudaGetLastError()` + `cudaDeviceSynchronize()` (Chapter 25: launches are asynchronous and return no status).
- The **guard `if (i < n)`** is still needed: 391 blocks × 256 threads is 93 more threads than elements.

The last line of the output shows a configuration error. A launch with an impossible configuration (CUDA allows at most 1024 threads per block; untested here, from the programming guide) **does not stop the program and returns nothing**: you find out only by calling `cudaGetLastError()`. In the emulator I modeled the real behaviour (nothing runs, the error is recorded); the message text is the one I recall from the CUDA documentation for that error (untested).

---

## 26.3 Variable qualifiers and the memory spaces

```cpp
// qualifiers.cu - a tour of the CUDA C++ qualifiers and the host/device code-sharing patterns
// Build with a GPU toolkit:   nvcc -O2 -std=c++17 qualifiers.cu -I lab -o qualifiers
#include <cmath>
#include <cstdio>
#include <type_traits>
#include <vector>
#include "cuda_check.h"
#include "device_buffer.h"

#define HD __host__ __device__                           // the usual shorthand

// =========================================================== 1. function qualifiers
HD float clampf(float x, float lo, float hi) {           // compiled TWICE: once for the CPU, once for the GPU
    return x < lo ? lo : (x > hi ? hi : x);
}
__device__ float scale_dev(float x, float s) {           // GPU only: callable from kernels and other device functions
    return x * s;
}
__host__ double host_sum(const std::vector<float>& v) {  // CPU only (this is also the default with no qualifier)
    double s = 0;
    for (float x : v) s += x;                            // std::vector, double accumulation: all fine on the host
    return s;
}
HD const char* compiled_for() {                          // the SAME source behaves differently in each compilation pass
#ifdef __CUDA_ARCH__
    return "device";                                     // only the device pass defines __CUDA_ARCH__
#else
    return "host";
#endif
}

// =========================================================== 2. variable qualifiers
__constant__ float c_weights[3];                         // device constant memory: written by the host, read-only in kernels
__device__ int d_hits;                                   // a global variable in device memory
__managed__ int m_value;                                 // unified ("managed") memory: visible to host AND device

// =========================================================== 3. kernels
// a kernel that uses __constant__ data, a HD helper and a __device__ helper
__global__ void weighted3(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float l = in[i > 0 ? i - 1 : 0], c = in[i], r = in[i < n - 1 ? i + 1 : n - 1];
        out[i] = clampf(scale_dev(c_weights[0] * l + c_weights[1] * c + c_weights[2] * r, 1.0f), 0.0f, 1.0e9f);
    }
}

// a kernel TEMPLATE taking a functor by value (Chapter 16 + Chapter 18); the functor's operator() must be __host__ __device__
struct Square  { HD float operator()(float x) const { return x * x; } };
struct AddBias { float bias; HD float operator()(float x) const { return x + bias; } };
template <class F>
__global__ void map_kernel(const float* in, float* out, int n, F f) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f(in[i]);
}

// dynamic shared memory: the size is the third launch parameter; __launch_bounds__ promises at most 256 threads per block
__global__ void __launch_bounds__(256) block_sum(const float* in, float* partial, int n) {
    extern __shared__ float s[];                         // size decided at launch time
    float local = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) local += in[i];   // grid-stride loop
    s[threadIdx.x] = local;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();                                 // outside the if: every thread reaches every barrier
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = s[0];
}

// 2-D indexing with dim3 and the built-in variables
__global__ void fill_coords(int* out, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;       // x runs along the row (fastest-varying: coalesced access)
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < w && y < h) out[y * w + x] = y * 1000 + x;
}

__global__ void count_above(const float* in, int n, float thr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && in[i] > thr) atomicAdd(&d_hits, 1);     // many threads, one counter: needs an atomic (Chapter 22)
}

__global__ void set_managed() {
    if (blockIdx.x == 0 && threadIdx.x == 0) m_value = 42;
}

static int g_fail = 0;
static void check(const char* name, bool ok) { std::printf("  %-48s %s\n", name, ok ? "PASS" : "FAIL"); g_fail += !ok; }

int main() {
    static_assert(std::is_trivially_copyable_v<Square> && std::is_trivially_copyable_v<AddBias>,
                  "kernel arguments are copied byte-for-byte to the device");

    const int n = 10000;
    std::vector<float> h_in(n);
    for (int i = 0; i < n; ++i) h_in[i] = static_cast<float>(i % 17);
    DeviceBuffer<float> d_in(n), d_out(n);
    d_in.copy_from_host(h_in);
    const int block = 256, grid = (n + block - 1) / block;

    std::printf("host function compiled_for() says: %s\n\n", compiled_for());

    // ---- __constant__ + weighted3
    const float w[3] = {0.25f, 0.5f, 0.25f};
    CUDA_CHECK(cudaMemcpyToSymbol(c_weights, w, sizeof w));
    weighted3<<<grid, block>>>(d_in.get(), d_out.get(), n);
    CUDA_CHECK_KERNEL();
    {
        std::vector<float> got = d_out.to_host();
        double worst = 0;
        for (int i = 0; i < n; ++i) {
            float l = h_in[i > 0 ? i - 1 : 0], c = h_in[i], r = h_in[i < n - 1 ? i + 1 : n - 1];
            float want = clampf(w[0] * l + w[1] * c + w[2] * r, 0.0f, 1.0e9f);          // the SAME clampf, called on the host
            worst = std::fmax(worst, std::fabs(double(got[i]) - want) / std::fmax(1e-30, std::fabs(double(want))));
        }
        check("__constant__ weights, HD + __device__ helpers", worst < 1e-6);            // tolerance, not ==  (Chapter 24: FMA!)
    }

    // ---- functor kernels (template deduces F from the last argument)
    map_kernel<<<grid, block>>>(d_in.get(), d_out.get(), n, Square{});
    CUDA_CHECK_KERNEL();
    {
        std::vector<float> got = d_out.to_host();
        bool ok = true;
        for (int i = 0; i < n; ++i) ok = ok && got[i] == h_in[i] * h_in[i];
        check("template kernel + Square functor", ok);
    }
    map_kernel<<<grid, block>>>(d_in.get(), d_out.get(), n, AddBias{0.5f});
    CUDA_CHECK_KERNEL();
    {
        std::vector<float> got = d_out.to_host();
        bool ok = true;
        for (int i = 0; i < n; ++i) ok = ok && got[i] == h_in[i] + 0.5f;
        check("template kernel + AddBias{0.5f} functor", ok);
    }

    // ---- dynamic shared memory reduction, one partial per block, summed on the host in a fixed order
    {
        const int blocks = 32;
        DeviceBuffer<float> d_partial(blocks);
        block_sum<<<blocks, 256, 256 * sizeof(float)>>>(d_in.get(), d_partial.get(), n);
        CUDA_CHECK_KERNEL();
        std::vector<float> p = d_partial.to_host();
        double total = 0;
        for (float x : p) total += x;
        double want = host_sum(h_in);
        check("block_sum with extern __shared__ (dynamic)", std::fabs(total - want) <= 1e-6 * std::fabs(want));
        std::printf("    sum = %.1f (reference %.1f)\n", total, want);
    }

    // ---- 2-D grid
    {
        const int W = 45, H = 70;                                       // awkward sizes on purpose
        DeviceBuffer<int> d_c(W * H);
        dim3 b2(16, 16);
        dim3 g2((W + b2.x - 1) / b2.x, (H + b2.y - 1) / b2.y);          // 3 x 5 blocks of 16 x 16 threads
        fill_coords<<<g2, b2>>>(d_c.get(), W, H);
        CUDA_CHECK_KERNEL();
        std::vector<int> c = d_c.to_host();
        bool ok = true;
        for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) ok = ok && c[y * W + x] == y * 1000 + x;
        check("2-D dim3 grid, 45 x 70", ok);
        std::printf("    grid = (%u, %u, %u), block = (%u, %u, %u)\n", g2.x, g2.y, g2.z, b2.x, b2.y, b2.z);
    }

    // ---- __device__ global variable + atomicAdd
    {
        int zero = 0;
        CUDA_CHECK(cudaMemcpyToSymbol(d_hits, &zero, sizeof zero));
        count_above<<<grid, block>>>(d_in.get(), n, 8.0f);
        CUDA_CHECK_KERNEL();
        int hits = -1;
        CUDA_CHECK(cudaMemcpyFromSymbol(&hits, d_hits, sizeof hits));
        int want = 0;
        for (float x : h_in) want += x > 8.0f;
        check("__device__ counter with atomicAdd", hits == want);
    }

    // ---- __managed__
    m_value = 0;
    set_managed<<<1, 32>>>();
    CUDA_CHECK(cudaDeviceSynchronize());                                 // REQUIRED before the host reads a managed variable
    check("__managed__ variable written by a kernel", m_value == 42);

    std::printf("\n%s\n", g_fail == 0 ? "all qualifier demos PASS" : "SOME DEMOS FAILED");
    return g_fail;
}
```

```
host function compiled_for() says: host

  __constant__ weights, HD + __device__ helpers    PASS
  template kernel + Square functor                 PASS
  template kernel + AddBias{0.5f} functor          PASS
  block_sum with extern __shared__ (dynamic)       PASS
    sum = 79974.0 (reference 79974.0)
  2-D dim3 grid, 45 x 70                           PASS
    grid = (3, 5, 1), block = (16, 16, 1)
  __device__ counter with atomicAdd                PASS
  __managed__ variable written by a kernel         PASS

all qualifier demos PASS
```

| Declaration | Memory space | Visible to | Lifetime | Chapter 21 analogue |
|---|---|---|---|---|
| ordinary local variable in a kernel | **registers** (or "local memory" if it spills) | one thread | the thread | a local variable in a register |
| `__shared__ float tile[128];` (inside a kernel) | **shared memory**: a small, fast, on-chip scratchpad | all threads of **one block** | the block | the cache tile you blocked for by hand |
| `extern __shared__ float s[];` + the third launch parameter | shared memory, **size chosen at launch** | one block | the block | same |
| `__constant__ float c[3];` (file scope) | **constant memory**: read-only for kernels, cached | all threads | the program | a `const` table everyone reads |
| `__device__ int counter;` (file scope) | **global memory** (device DRAM) | all threads of all blocks, and the host through `cudaMemcpy*Symbol` | the program | the big array in DRAM |
| `__managed__ int v;` (file scope) | **unified (managed) memory** | host **and** device | the program | memory both sides can touch |
| pointer from `cudaMalloc` | global memory | device (the host only holds the address) | until `cudaFree` | `malloc`, but on the other side |

Points to read carefully in the example:

- **`__shared__` inside a kernel is one copy per block**, shared by all the threads of that block, not one per thread. Writes by one thread become visible to the others only after **`__syncthreads()`** (the barrier you used in Chapter 23). In the emulator a `__shared__` array is simply a `static` array, which is *exactly* what the Chapter 23 simulator's `Block::shared<T>()` modeled.
- **`extern __shared__`** takes its size from the third launch parameter: `block_sum<<<32, 256, 256 * sizeof(float)>>>(...)`. The size is *bytes*.
- **`__constant__` data** is written from the host with `cudaMemcpyToSymbol(c_weights, w, sizeof w)` (note: you pass the symbol itself, not its address).
- **A `__device__` global needs atomics** when many threads update it: `atomicAdd(&d_hits, 1)` (Chapter 22). Without it you lose updates.
- **After a kernel writes a `__managed__` variable, call `cudaDeviceSynchronize()` before the host reads it**; the launch is asynchronous.
- `compiled_for()` printed `host` because it was called from `main`. Called from a kernel it would return `"device"`, because the **same source is compiled twice** and `__CUDA_ARCH__` exists only in the device pass. (The emulator has no device pass, so I only called it from the host.)
- **Tolerance, not `==`:** the check of `weighted3` uses a relative tolerance because nvcc fuses `a*b + c` into FMA by default, so GPU and CPU results can differ in the last bit (Chapter 24).

> **Mini-glossary.** *Register*: private to a thread, fastest. *Shared memory*: per block, fast, programmer-managed. *Global memory*: whole device, large, slow (the DRAM of Chapter 21). *Constant memory*: read-only broadcast. *Local memory*: despite the name, it lives in global memory: it is where a thread's registers spill.

---

## 26.4 The launch syntax, as C++

```cpp
kernel<<<grid, block, sharedBytes, stream>>>(arg1, arg2, ...);
```

It looks alien, but it is **an ordinary function call with four extra pieces of data in front of the arguments**:

| Part | Type | Meaning | Default |
|---|---|---|---|
| `grid` | `dim3` (or an `int`) | number of **blocks**, in up to 3 dimensions | required |
| `block` | `dim3` (or an `int`) | number of **threads per block**, in up to 3 dimensions | required |
| `sharedBytes` | `size_t` | dynamic shared memory per block, in bytes | `0` |
| `stream` | `cudaStream_t` | the queue the launch goes into (Chapter 25: the `Stream` class) | `0`, the default stream |

`grid` and `block` can be plain integers (`<<<391, 256>>>`) because `dim3` has an implicit constructor from `unsigned` with the other two components defaulting to 1. Total threads = `grid.x*grid.y*grid.z * block.x*block.y*block.z`.

```cpp
// launch_lowering.cu - what a launch asks for: a grid, a block, dynamic shared bytes and a stream, all given as plain data.
//   kernel<<<grid, block, sharedBytes, stream>>>(a, b, c);
// (nvcc turns the <<<...>>> into ordinary runtime-library calls; Chapter 23's simulator did the same job with launch(grid, block, lambda).)
#include <cstdio>
#include "cuda_check.h"

__global__ void scale(float* x, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

int main() {
    const int n = 1000;
    float* d_x;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_x), n * sizeof(float)));
    float h[n];
    for (int i = 0; i < n; ++i) h[i] = 1.0f;
    CUDA_CHECK(cudaMemcpy(d_x, h, sizeof h, cudaMemcpyHostToDevice));

    // The ordinary way:
    scale<<<(n + 127) / 128, 128>>>(d_x, 3.0f, n);
    CUDA_CHECK_KERNEL();

    // What a launch ASKS FOR, as data: a grid, a block, a number of dynamic shared bytes, a stream.
    dim3 grid((n + 127) / 128);          // dim3 is a plain struct {x, y, z}; missing components default to 1
    dim3 block(128);
    std::printf("grid  = (%u, %u, %u) -> %u blocks\n", grid.x, grid.y, grid.z, grid.x * grid.y * grid.z);
    std::printf("block = (%u, %u, %u) -> %u threads per block\n", block.x, block.y, block.z, block.x * block.y * block.z);
    std::printf("total = %u threads for %d elements\n", grid.x * grid.y * grid.z * block.x * block.y * block.z, n);

    scale<<<grid, block, 0, 0>>>(d_x, 2.0f, n);          // all four parameters spelled out (0 shared bytes, default stream)
    CUDA_CHECK_KERNEL();

    CUDA_CHECK(cudaMemcpy(h, d_x, sizeof h, cudaMemcpyDeviceToHost));
    std::printf("h[0] = %g, h[999] = %g (expected 6)\n", h[0], h[999]);
    CUDA_CHECK(cudaFree(d_x));
    return h[0] == 6.0f && h[999] == 6.0f ? 0 : 1;
}
```

```
grid  = (8, 1, 1) -> 8 blocks
block = (128, 1, 1) -> 128 threads per block
total = 1024 threads for 1000 elements
h[0] = 6, h[999] = 6 (expected 6)
```

### How the launch becomes C++

`nvcc` turns `<<<...>>>` into ordinary runtime-library calls that record the configuration and then invoke the kernel (conceptually `cudaLaunchKernel(kernelPtr, grid, block, argsArray, sharedBytes, stream)`; untested reference). My rewriter for the emulator does the same job in one line. For `vadd<<<grid, block>>>(d_a.get(), d_b.get(), d_c.get(), n)` it generated:

```cpp
cuda_emu::launch(grid, block, 0, [](auto&&... a) { vadd(a...); }, d_a.get(), d_b.get(), d_c.get(), n);
```

That is **exactly the shape of Chapter 23's `launch(grid, block, kernel)`**, with the kernel arguments added. The generic lambda `[](auto&&... a) { vadd(a...); }` lets the compiler deduce a kernel template's arguments from the call, as nvcc does.

### The rules of a launch

1. **Asynchronous.** The call returns as soon as the work is queued (Chapter 25). Synchronize (or use events) before you read results or stop a clock.
2. **No return value, no exception.** A `__global__` function returns `void`. A bad configuration is reported only through `cudaGetLastError()`.
3. **Arguments are copied by value** to the device when the kernel starts: they must be **trivially copyable** (Chapter 8's plain structs; Chapter 13). Pointers are copied as addresses (so they must be *device* addresses). References, `std::vector`, `std::string`, smart pointers and anything with a non-trivial copy constructor do not belong in a kernel's parameter list. (The total size of the arguments is limited: a few kilobytes, with newer toolkits allowing more; untested, check the guide.) `qualifiers.cu` has a `static_assert(std::is_trivially_copyable_v<Square>)` for exactly this reason.
4. **Limits** (CUDA programming guide, untested here): at most **1024 threads per block** in total; a grid may be much larger (up to about 2³¹−1 blocks in x, 65 535 in y and z); threads are executed in groups of **32 (a warp)**, so block sizes should be multiples of 32.
5. **Rounding up.** The number of blocks is the **ceiling division** `(n + block - 1) / block`, and the kernel **guards** the tail with `if (i < n)`.

---

## 26.5 Built-in variables and `dim3`

Inside a kernel there are four variables you never declare:

| Variable | Type | Meaning |
|---|---|---|
| `threadIdx` | `uint3` | this thread's position **inside its block** (`.x`, `.y`, `.z`) |
| `blockIdx` | `uint3` | this block's position **inside the grid** |
| `blockDim` | `dim3` | the **block's shape**: threads per block in each dimension |
| `gridDim` | `dim3` | the **grid's shape**: blocks in each dimension |

`uint3` and `dim3` are **plain structs of three unsigned integers** (Chapter 8). You can read the members, copy them, and, for `dim3`, construct them: `dim3 g(3, 5);` is `(3, 5, 1)`. They are what Chapter 23's `Ctx` simulated:

| Chapter 23 simulator | CUDA |
|---|---|
| `c.threadIdx.x`, `c.blockIdx.x`, `c.blockDim.x`, `c.gridDim.x` | `threadIdx.x`, `blockIdx.x`, `blockDim.x`, `gridDim.x` |
| `c.global_x()` | `blockIdx.x * blockDim.x + threadIdx.x` |
| `c.grid_size_x()` | `gridDim.x * blockDim.x` (the grid-stride step) |
| `launch(grid, block, kernel)` | `kernel<<<grid, block>>>(args)` |
| `launch_sync(grid, block, shmem, kernel)` + `Block&` | `kernel<<<grid, block, shmem>>>` + `__shared__` + `__syncthreads()` |
| `blk.shared<T>()` | `extern __shared__ T s[];` |
| `blk.sync()` | `__syncthreads()` |
| `atomicAdd(&x, v)` | `atomicAdd(&x, v)` (the same name on purpose) |
| `launch_par(..., T)` (blocks on host threads) | the hardware scheduler runs blocks on its multiprocessors |
| lambda capturing vectors by `[&]` | **pointer parameters** to device memory |

### The index formulas

```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;                       // 1-D global index
int x = blockIdx.x * blockDim.x + threadIdx.x;                       // 2-D: x along the row (fastest-varying)
int y = blockIdx.y * blockDim.y + threadIdx.y;
int idx = y * width + x;                                             //     row-major flat index (Chapter 6)
for (int i = blockIdx.x * blockDim.x + threadIdx.x;                  // grid-stride loop: any n, any grid size
     i < n; i += gridDim.x * blockDim.x) { ... }
```

In `qualifiers.cu` the 2-D launch for a `45 × 70` matrix used `dim3 b2(16, 16)` and `dim3 g2((W + 15) / 16, (H + 15) / 16)`, which printed `grid = (3, 5, 1), block = (16, 16, 1)`: 15 blocks of 256 threads cover the 3 150 elements, and the guard `if (x < w && y < h)` discards the extra threads. **Use `x` for the contiguous (column) index**: threads with consecutive `threadIdx.x` should touch consecutive addresses (Chapter 21's spatial locality, which on a GPU is called *coalescing*).

---

## 26.6 Lab: the stencil, translated

Chapter 23's 1-D stencil, now as two real kernels: one reading from global memory, one using a **shared-memory tile with halo**:

```cpp
// stencil.cu - 3-point stencil, translated from Chapter 23: first from global memory, then with a shared-memory tile and halo
// Build with a GPU toolkit:   nvcc -O2 -std=c++17 stencil.cu -I lab -o stencil
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include "cuda_check.h"
#include "device_buffer.h"

// One function, compiled for BOTH sides: the host reference and the kernels use the same clamping rule.
__host__ __device__ inline int clampi(int i, int lo, int hi) { return i < lo ? lo : (i > hi ? hi : i); }

// ---- version 1: every thread reads its three inputs from global memory ----------------------------------------
__global__ void stencil_global(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (in[clampi(i - 1, 0, n - 1)] + in[i] + in[clampi(i + 1, 0, n - 1)]) / 3.0f;
}

// ---- version 2: the block loads a tile (plus one halo cell on each side) into __shared__ memory once ------------
constexpr int TB = 128;                                  // threads per block; the tile has TB + 2 cells
__global__ void stencil_shared(const float* in, float* out, int n) {
    __shared__ float tile[TB + 2];                       // one copy per BLOCK, visible to all its threads
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    tile[threadIdx.x + 1] = in[clampi(i, 0, n - 1)];     // every thread loads its own cell (clamped: safe past the end)
    if (threadIdx.x == 0)      tile[0]      = in[clampi(i - 1, 0, n - 1)];      // left halo
    if (threadIdx.x == TB - 1) tile[TB + 1] = in[clampi(i + 1, 0, n - 1)];      // right halo
    __syncthreads();                                     // ALL threads of the block must reach this line (note: no early return above it)
    if (i < n) out[i] = (tile[threadIdx.x] + tile[threadIdx.x + 1] + tile[threadIdx.x + 2]) / 3.0f;
}

static std::vector<float> cpu_reference(const std::vector<float>& a) {
    const int n = static_cast<int>(a.size());
    std::vector<float> r(n);
    for (int i = 0; i < n; ++i) r[i] = (a[clampi(i - 1, 0, n - 1)] + a[i] + a[clampi(i + 1, 0, n - 1)]) / 3.0f;
    return r;
}

static double max_rel_error(const std::vector<float>& want, const std::vector<float>& got) {   // Chapter 24: compare with a tolerance
    double worst = 0;
    for (size_t i = 0; i < want.size(); ++i)
        worst = std::max(worst, std::fabs(double(got[i]) - double(want[i])) / std::max(1e-30, std::fabs(double(want[i]))));
    return worst;
}

int main() {
    const int n = 100003;
    std::vector<float> h_in(n);
    for (int i = 0; i < n; ++i) h_in[i] = static_cast<float>((i * 37) % 101);
    const std::vector<float> want = cpu_reference(h_in);

    DeviceBuffer<float> d_in(n), d_out(n);
    d_in.copy_from_host(h_in);

    const int grid = (n + TB - 1) / TB;
    int failures = 0;

    d_out.zero();
    stencil_global<<<grid, TB>>>(d_in.get(), d_out.get(), n);
    CUDA_CHECK_KERNEL();
    double e1 = max_rel_error(want, d_out.to_host());
    std::printf("stencil_global : max relative error %.3g  %s\n", e1, e1 <= 1e-6 ? "PASS" : "FAIL");
    failures += e1 > 1e-6;

    d_out.zero();
    stencil_shared<<<grid, TB>>>(d_in.get(), d_out.get(), n);
    CUDA_CHECK_KERNEL();
    double e2 = max_rel_error(want, d_out.to_host());
    std::printf("stencil_shared : max relative error %.3g  %s\n", e2, e2 <= 1e-6 ? "PASS" : "FAIL");
    failures += e2 > 1e-6;
    return failures;
}
```

```
stencil_global : max relative error 0  PASS
stencil_shared : max relative error 0  PASS
```

Things to notice:

- **The same `clampi`** is declared `__host__ __device__` and is called by the kernels *and* by `cpu_reference`. One definition, no chance for the two sides to disagree about the edge rule.
- In the shared version **every thread loads one cell, thread 0 also loads the left halo, thread `TB-1` also loads the right halo**; then the barrier; then each thread reads three neighbours **from shared memory**, which is much faster than three global reads. Each element of `in` is now read from global memory about once instead of three times.
- The **bounds guard comes after `__syncthreads()`** and the loads use `clampi` so they are always legal. *No thread returns before the barrier*; see Section 26.9.
- The comparison is a **relative tolerance** (Chapter 24). Here it came out exactly 0 because the CPU and the emulated "GPU" perform identical operations; on a real GPU, with FMA and different instruction selection, a small nonzero error is normal.

---

## 26.7 What C++ is allowed in device code?

The short version: **the *language* is nearly all there; the *library* mostly is not**, and some language features are restricted because the GPU has no operating system, no exceptions machinery and no big stack.

### Fine on the device (tested with `allowed.cu`)

```cpp
// allowed.cu - C++ that IS fine inside device code (everything here compiles for host and device)
// Build with a GPU toolkit:   nvcc -O2 -std=c++17 allowed.cu -I lab -o allowed
#include <cstdio>
#include <vector>
#include "cuda_check.h"
#include "device_buffer.h"

namespace geom {                                          // namespaces, structs, operator overloading, constexpr: all fine
struct Vec3 {
    float x, y, z;
    __host__ __device__ constexpr Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    __host__ __device__ constexpr Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    __host__ __device__ constexpr float dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
};
}  // namespace geom

enum class Mode : int { Sum, Product };                   // enum class: fine

template <class T, int N>                                 // class templates, fixed-size arrays: fine (std::array is NOT guaranteed)
struct FixedArray {
    T v[N];
    __host__ __device__ T& operator[](int i) { return v[i]; }
    __host__ __device__ constexpr int size() const { return N; }
};

__host__ __device__ long long fact(int n) { return n <= 1 ? 1 : n * fact(n - 1); }   // recursion: allowed (the stack is small!)

struct Shape {                                            // virtual functions: allowed on objects CREATED in device code.
    __host__ __device__ virtual float area() const = 0;   // (An object built on the host and copied to the device has a host vtable
    __host__ __device__ virtual ~Shape() {}               //  pointer: calling virtuals on it is undefined behaviour.)
};
struct Square : Shape {
    float s;
    __host__ __device__ explicit Square(float s_) : s(s_) {}
    __host__ __device__ float area() const override { return s * s; }
};

template <class T>
__host__ __device__ T pick(Mode m, T a, T b) {
    if constexpr (sizeof(T) >= 4) return m == Mode::Sum ? a + b : a * b;     // if constexpr, auto, templates: fine
    else return a;
}

__global__ void everything(float* out) {
    int i = threadIdx.x;
    geom::Vec3 a{1.0f, 2.0f, 3.0f}, b{4.0f, 5.0f, 6.0f};
    geom::Vec3 c = a + b * 2.0f;                                              // operator overloading on the GPU
    FixedArray<int, 4> arr{{1, 2, 3, 4}};
    int s = 0;
    for (int k = 0; k < arr.size(); ++k) s += arr[k];
    Square sq(2.0f + i);                                                      // created here, in device code: virtual call is OK
    const Shape& shape = sq;
    auto twice = [](float x) { return 2.0f * x; };                            // a plain lambda INSIDE device code: fine
    out[i * 6 + 0] = c.dot(geom::Vec3{1, 0, 0});                              // 1 + 8 = 9
    out[i * 6 + 1] = static_cast<float>(fact(5));                             // 120
    out[i * 6 + 2] = static_cast<float>(s);                                   // 10
    out[i * 6 + 3] = shape.area();                                            // (2 + i)^2
    out[i * 6 + 4] = twice(3.5f);                                             // 7
    out[i * 6 + 5] = pick(Mode::Product, 3.0f, 4.0f);                         // 12
}

int main() {
    const int T = 4;
    DeviceBuffer<float> d_out(T * 6);
    everything<<<1, T>>>(d_out.get());
    CUDA_CHECK_KERNEL();
    std::vector<float> h = d_out.to_host();
    int bad = 0;
    for (int i = 0; i < T; ++i) {
        const float want[6] = {9.0f, 120.0f, 10.0f, (2.0f + i) * (2.0f + i), 7.0f, 12.0f};
        for (int k = 0; k < 6; ++k) bad += h[i * 6 + k] != want[k];
    }
    std::printf("thread 0: %g %g %g %g %g %g\n", h[0], h[1], h[2], h[3], h[4], h[5]);
    std::printf("thread 3: %g %g %g %g %g %g\n", h[18], h[19], h[20], h[21], h[22], h[23]);
    std::printf("allowed C++ in a kernel: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad;
}
```

```
thread 0: 9 120 10 4 7 12
thread 3: 9 120 10 25 7 12
allowed C++ in a kernel: PASS
```

This kernel uses a struct with overloaded `operator+` and `operator*` (Chapter 15), a `constexpr` member function, an `enum class`, a class template with a fixed-size array, **recursion** (`fact`), a **virtual function** on an object created in the kernel, a plain **lambda defined inside the kernel**, `auto`, and `if constexpr`. Clang's CUDA front end accepted all of it for both host and device, and the emulator produced the expected values (`9 120 10 (2+i)² 7 12`).

### Not allowed, or restricted

I wrote one tiny file per rule and gave it to clang's CUDA front end. These are the **real first error messages** (nvcc's wording differs):

| You wrote, inside device code | clang's CUDA front end said |
|---|---|
| a call to a `__host__` function | `error: no matching function for call to 'host_helper'` … `note: candidate function not viable: call to __host__ function from __global__ function` |
| `throw 1;` | `error: cannot use 'throw' in __global__ function` |
| `std::vector<int> v; v.push_back(...)` | `error: no matching constructor for initialization of 'std::vector<int>'` … `candidate constructor not viable: call to __host__ function from __global__ function` |
| `std::cout << p[0]` | `error: invalid operands to binary expression ('ostream' ... and 'int')` (every `operator<<` is host-only) |
| reading an ordinary global `int g_host_counter;` | `error: reference to __host__ variable 'g_host_counter' in __global__ function` |
| `__global__ int k(int x)` | `error: kernel function type 'int (int)' must have void return type` |
| calling a kernel as `k(p);` from host code | `error: call to global function 'k' not configured` |
| launching a `__device__` function: `helper<<<1, 1>>>(p);` | `error: reference to __device__ function 'helper' in __host__ function` |

Notice the **pattern in the standard-library rows**: nothing special is "forbidden" about `std::vector`; its member functions are simply `__host__` functions, and device code may not call host functions. The rule is always the call matrix of Section 26.2.

Summary of the rules, with what I tested and what I am quoting:

| Feature | Device code | Status |
|---|---|---|
| exceptions (`throw`, `try`/`catch`) | **not supported** | `throw` rejected by clang (above) |
| RTTI (`typeid`, `dynamic_cast`) | **not supported** by nvcc per the CUDA guide | clang's syntax-only check **did not** reject `dynamic_cast`: I could not confirm this one. Do not use it |
| `std::vector`, `std::string`, `std::map`, iostream | **host-only** | rejected by clang (above) |
| most of `<algorithm>`, `<memory>`, smart pointers, `std::function` | host-only unless the toolkit marks them device-capable; **do not assume** | untested |
| `printf` | **allowed** in kernels (output order between threads is unspecified) | CUDA guide, untested |
| recursion | **allowed**, but each thread's stack is small and fixed | accepted by clang (`fact`) |
| `virtual` functions | **allowed** only for objects **constructed in device code**; an object built on the host and copied over has a host vtable pointer, and calling a virtual on it is undefined behaviour | accepted by clang |
| `new` / `delete` / `malloc` in a kernel | allowed (a small device heap), **slow**; avoid | CUDA guide, untested |
| lambdas **inside** device code | fine | accepted by clang |
| lambdas **defined on the host and passed to a kernel** | need an nvcc flag (`--extended-lambda`) and have restrictions | CUDA guide, untested |
| `constexpr` functions | callable from device code with nvcc's `--expt-relaxed-constexpr`; `__host__ __device__ constexpr` always works | CUDA guide, untested |
| standard math (`sqrtf`, `expf`, `fmaf`, …) | the CUDA math library provides device versions | declared in the stub, untested for accuracy |
| static initializers / constructors for device globals | restricted | not tested |
| **`libcu++`** (`#include <cuda/std/array>`, namespace `cuda::std`) | NVIDIA's device-capable subset of the standard library: `array`, `tuple`, `optional`, `atomic`, `span`... | the replacement for the host-only parts of `std`; untested here |

### What a kernel argument may be

It is **copied to the device byte for byte**. So: arithmetic types, pointers to device memory, and **trivially copyable structs/functors** (Chapter 8's plain-old-data, Chapter 18's captureless functors). Not allowed or meaningless: references to host objects, `std::vector`, `std::string`, `std::unique_ptr`, a struct that owns memory. **This is why Chapter 12–14's RAII types live on the host** and hand the kernel a *raw pointer* (`d_buf.get()`).

---

## 26.8 Host/device code-sharing patterns

The point of CUDA C++ being C++ is that you can **write the algorithm once** and use it on both sides, then test it on the CPU.

### 1. `__host__ __device__` helpers

```cpp
#define HD __host__ __device__
HD float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
HD constexpr float mix(float a, float b, float t) { return a + t * (b - a); }
```

Both the kernel and the CPU reference call the same function (`clampf` in `qualifiers.cu`, `clampi` in `stencil.cu`). Differences you must still expect: the two compiled versions may be fused differently (Chapter 24).

### 2. Functors and kernel templates (Chapters 16 and 18)

```cpp
struct Square { HD float operator()(float x) const { return x * x; } };
template <class F> __global__ void map_kernel(const float* in, float* out, int n, F f) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f(in[i]);
}
map_kernel<<<grid, block>>>(d_in, d_out, n, Square{});            // F deduced from the argument
```

A functor is a **trivially copyable struct** with a `__host__ __device__` `operator()`: it travels to the device as a kernel argument. This is how you write one `map` and reuse it with different operations, and it is how Thrust and CUB (NVIDIA's template libraries) work. (A `std::function` could not be passed: it is not trivially copyable and not device-callable.)

### 3. Conditional code per pass

```cpp
HD const char* compiled_for() {
#ifdef __CUDA_ARCH__
    return "device";
#else
    return "host";
#endif
}
```

Use sparingly: it is for things like using a device intrinsic (`__fmaf_rn`) in the device pass and `std::fma` in the host pass. **Keep the two branches semantically equal**, or your CPU reference no longer tests your kernel.

### 4. Host-side RAII around device resources (Chapters 12–14, 20)

```cpp
// device_buffer.h - RAII owner of device memory (Chapters 12-14 applied to cudaMalloc/cudaFree)
#pragma once
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>
#include "cuda_check.h"

template <class T>
class DeviceBuffer {
    static_assert(std::is_trivially_copyable_v<T>, "device memory is copied with memcpy: T must be trivially copyable");
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t n) : n_(n) { CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&p_), n * sizeof(T))); }
    ~DeviceBuffer() { if (p_) cudaFree(p_); }                       // a destructor must not throw: ignore the status here
    DeviceBuffer(const DeviceBuffer&) = delete;                     // two owners would double-free
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : p_(std::exchange(o.p_, nullptr)), n_(std::exchange(o.n_, 0)) {}
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) { if (p_) cudaFree(p_); p_ = std::exchange(o.p_, nullptr); n_ = std::exchange(o.n_, 0); }
        return *this;
    }
    T* get() const { return p_; }                                   // the raw pointer is what a kernel receives
    std::size_t size() const { return n_; }
    void copy_from_host(const std::vector<T>& h) { CUDA_CHECK(cudaMemcpy(p_, h.data(), n_ * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> to_host() const { std::vector<T> h(n_); CUDA_CHECK(cudaMemcpy(h.data(), p_, n_ * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
    void zero() { CUDA_CHECK(cudaMemset(p_, 0, n_ * sizeof(T))); }
private:
    T* p_ = nullptr;
    std::size_t n_ = 0;
};
```

```cpp
// cuda_check.h - CUDA_CHECK for every runtime call, and a helper for the "launch, then check" idiom
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err_ = (call);                                                                 \
        if (err_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d: '%s' failed: %s\n", __FILE__, __LINE__, #call,            \
                         cudaGetErrorString(err_));                                                \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

// After a kernel launch: cudaGetLastError() reports a bad launch configuration at once;
// cudaDeviceSynchronize() reports errors that happened WHILE the kernel ran. Debug builds: use both after every launch.
#define CUDA_CHECK_KERNEL()                \
    do {                                   \
        CUDA_CHECK(cudaGetLastError());    \
        CUDA_CHECK(cudaDeviceSynchronize()); \
    } while (0)
```

`DeviceBuffer<T>` is move-only (two owners would double-free), frees in its destructor (a destructor must not throw, so it ignores the status), and requires `T` to be trivially copyable because device memory is filled with `memcpy`-like copies. `CUDA_CHECK` reports **file, line and expression** (Chapter 25).

### 5. A workflow that makes CUDA debugging easier

1. Write the kernel body as an **`HD` function of the thread index and plain pointers**.
2. Test it on the CPU: call it from a loop (Chapter 23's simulator), or run the whole `.cu` file on the emulator in this chapter.
3. Run **ASan** on that CPU version: it finds out-of-bounds indexing (Section 26.10) with source lines, long before `compute-sanitizer`.
4. Then launch on the GPU and compare with `verify()` (Chapter 24).

---

## 26.9 Where it goes wrong: three bugs, seen from the CPU side

### Bug 1 — the missing guard

```cpp
// bad_guard.cu - the most common first CUDA bug: no bounds guard, and n is not a multiple of the block size
#include <cstdio>
#include "cuda_check.h"

__global__ void fill(float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = 1.0f;                                       // BUG: missing  if (i < n)
}

int main() {
    const int n = 1000, block = 256, grid = (n + block - 1) / block;     // 4 blocks = 1024 threads for 1000 elements
    float* d_out;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), n * sizeof(float)));
    fill<<<grid, block>>>(d_out, n);
    CUDA_CHECK_KERNEL();                                 // on a real GPU this often reports NOTHING: the 24 stray writes land in padding
    std::puts("finished, no error reported");
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
```

With `n = 1000` and 4 blocks of 256, 24 threads write past the end. Clang even warns, usefully, that **`n` is an unused parameter**. Run in the emulator:

```
double free or corruption (out)
Aborted
```

The program does not fail at the bad write; it fails later, at `cudaFree`, when the allocator finds its bookkeeping overwritten. **This is what makes out-of-bounds kernels hard on a real GPU too**: a stray write often lands in padding or in a neighbouring allocation, the launch reports success, and the damage appears later in a different place. With AddressSanitizer on the emulated build, the error is found at the exact line:

```
==12282==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x5210000010c4 ...
WRITE of size 4 at 0x5210000010c4 thread T242
    #0 0x55ccba42bdb0 in fill(float*, int) prog.cpp:7
```

On the GPU, the tool for this is `compute-sanitizer --tool memcheck` (Chapter 25). **Always guard with `if (i < n)`.**

### Bug 2 — `__syncthreads()` not reached by all threads

```cpp
// bad_sync.cu - the classic __syncthreads() bug: some threads of the block return before the barrier
#include <cstdio>
#include "cuda_check.h"

__global__ void broken(const float* in, float* out, int n) {
    __shared__ float tile[64];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;                                  // BUG: threads past the end leave; the rest wait at the barrier forever
    tile[threadIdx.x] = in[i];
    __syncthreads();
    out[i] = tile[(threadIdx.x + 1) % 64];
}

int main() {
    const int n = 100;                                   // the second block (64 threads) has only 36 valid elements
    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_in), n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), n * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_in, 0, n * sizeof(float)));
    broken<<<2, 64>>>(d_in, d_out, n);
    CUDA_CHECK_KERNEL();
    std::puts("finished (real CUDA: undefined behaviour, possibly a hang)");
    return 0;
}
```

Threads past the end of the data `return` before the barrier, so the rest of the block waits for threads that never arrive. The rule in CUDA is that **every thread of the block must execute the same `__syncthreads()`**; violating it is undefined behaviour (often a hang). My emulator detects it, which a real GPU does not:

```
cuda_emu: __syncthreads() was not reached by all threads of the block (undefined behaviour / hang in CUDA)
Aborted
```

The fix, used in `stencil_shared` and `block_sum`: **no early `return` before a barrier**; clamp the loads so out-of-range threads do harmless work, put the barrier outside any `if`, and guard only the final write.

### Bug 3 — device pointers and host pointers are different things

In real CUDA, dereferencing a `cudaMalloc` pointer on the host, or a host pointer in a kernel, is an error (or a crash). **My emulator cannot catch this**, because both are ordinary memory here. This is the one place where the rig is *more forgiving than the real thing*; on a GPU, only data you `cudaMemcpy` (or put in managed memory) is visible to the other side. Name pointers `h_` and `d_` as the examples do, and let `DeviceBuffer` hide the `cudaMalloc`.

---

## 26.10 The CUDA connection: every chapter, in CUDA syntax

This chapter *is* the connection. Here is where each earlier idea reappears:

| Chapter | Idea | In CUDA |
|---|---|---|
| 1 | compile, link; host compiler | `nvcc` splits host/device; host code is ordinary C++ |
| 2–3 | types, integer indexing, bit tricks | `int`/`unsigned` index math; signed-vs-unsigned bugs in `blockIdx.x * blockDim.x + threadIdx.x` |
| 4 | functions, by-value passing | `__device__` functions; kernel arguments copied by value |
| 5–7 | pointers, arrays, dynamic memory | raw device pointers; `cudaMalloc`/`cudaFree`/`cudaMemcpy`; out-of-bounds writes |
| 8 | structs, alignment, SoA/AoS | trivially copyable kernel arguments; coalescing favours SoA |
| 9–10 | preprocessor, multi-file builds | `HD` macros, `__CUDACC__`; separate compilation of `.cu` files |
| 11–14 | classes, RAII, move, smart pointers | host-side `DeviceBuffer`, streams/events wrappers; **kernels see only raw pointers and PODs** |
| 15 | operator overloading, math types | `float3`-style vector types with `HD` operators (`geom::Vec3`) |
| 16–17 | templates, `constexpr` | kernel templates; compile-time block sizes (`TB`); `if constexpr` |
| 18 | lambdas, functors | `__host__ __device__` functors passed to templated kernels |
| 19 | STL | host-only containers; `libcu++` / Thrust for device-side equivalents |
| 20 | error handling | `CUDA_CHECK` + `cudaGetLastError()` after every launch |
| 21 | cache hierarchy, locality | registers → shared memory → global memory; coalescing; tiling |
| 22 | threads, atomics, barriers, races | warps/blocks, `atomicAdd`, `__syncthreads()`, shared-memory races |
| 23 | parallel patterns | map, stencil, reduction, histogram, scan, grid-stride loops |
| 24 | floating point | FMA by default, `--use_fast_math`, `verify()` with tolerances |
| 25 | timing, profiling, debugging | events, Nsight, `cuda-gdb`, `compute-sanitizer` |

---

## 26.11 Hands-On Labs

Set up once:

```bash
mkdir -p ~/cpp-for-cuda/ch26/lab ~/cpp-for-cuda/ch26/bad && cd ~/cpp-for-cuda/ch26
```

Copy the rig from the appendix into `lab/` (`cuda_emu.h`, `cu2cpp.py`, `run_emu.sh`, `clang_cuda_stub.h`, `syntax_check.sh`, and `emu_include/cuda_runtime.h`, `stub_include/cuda_runtime.h`, each of which contains just `#pragma once` and an `#include` of its parent header), plus `lab/cuda_check.h` and `lab/device_buffer.h` from Section 26.8.

### Lab 1 ⭐ — Vector add (30 min)

Type in `vadd.cu`. Run it with `lab/run_emu.sh vadd.cu -I lab`; type-check it with `lab/syntax_check.sh vadd.cu`. Then: (a) change the block size to 100 (not a multiple of 32) and 1024; (b) delete the `if (i < n)` guard and run under `-fsanitize=address`; (c) swap the two `<<<>>>` arguments so the block has `grid` threads: what happens and which call tells you?

**If you have a GPU:** `nvcc -O2 -std=c++17 vadd.cu -I lab -o vadd && ./vadd`, then time it with the `cudaEvent` idiom of Chapter 25 (with a warm-up launch) and compute the effective bandwidth.

### Lab 2 ⭐ — The stencil (45 min)

Type in `stencil.cu`. Then: (a) change the stencil radius to 2 (a 5-point average): how many halo cells does the tile need on each side, and which `threadIdx` values load them? (b) add a `stencil_naive` that **returns early** `if (i >= n) return;` before the barrier and see the emulator's diagnosis; (c) make `TB` a template parameter of the kernel.

### Lab 3 — Translate the rest of the Chapter 23 simulator (60–90 min)

Chapter 23's `sim_demo.cpp` has more kernels than the lab asked for. Translate **each** into a `.cu` file using the table in Section 26.5, and verify against a CPU reference with a tolerance:

1. SAXPY with a **grid-stride loop** and a *small* grid (4 blocks × 32 threads for 100 003 elements).
2. 2-D **transpose** with `dim3(16, 16)` blocks on a 70 × 45 matrix.
3. **Block reduction** with `extern __shared__` and one `atomicAdd` per block.
4. **Histogram** with a per-block shared histogram merged into global memory with atomics.
5. **Tiled matrix multiply** (64 × 64, 16 × 16 tiles).

### Lab 4 — Break the rules on purpose (30 min)

Recreate each of the eight files from the table in Section 26.7 and run `lab/syntax_check.sh` on them. Add **three of your own** (for example: `__shared__` at file scope used from the host; a `__global__` function with a default argument that depends on a host function; passing a `std::vector` as a kernel argument) and record the message for each.

### Lab 5 — Functors (30 min)

In `qualifiers.cu`, add a `Saxpy` functor with `alpha` as a member and use it with `map_kernel` through a **second input** (change `map_kernel` to a `binary_map_kernel`). Then try to pass a `std::function<float(float)>` as the functor and read the error clang gives.

### Lab 6 — Run it under every tool (20 min)

Compile each `.cu` file through the emulator with `-fsanitize=address,undefined`, and `-fsanitize=thread` for those that use shared memory. Explain, for `bad_sync.cu` and `bad_guard.cu`, why plain execution and the sanitizer give different pictures.

---

## 26.12 Common Pitfalls

| # | Pitfall | Fix |
|---|---|---|
| 1 | No bounds guard (`if (i < n)`) | always guard; round the grid *up*, never down |
| 2 | Early `return` before `__syncthreads()` | keep barriers unconditional; clamp loads; guard only the writes |
| 3 | Calling a host function (or using `std::vector`, iostream) in device code | only `__device__` / `__host__ __device__` functions; raw pointers and plain structs |
| 4 | Capturing host objects in a kernel (as the simulator's `[&]` did) | pass pointers to device memory and trivially copyable values |
| 5 | Passing a non-trivially-copyable argument (reference, `std::vector`, smart pointer) | pass `.get()` / `.data()` of a device buffer |
| 6 | Dereferencing a host pointer on the device (or the reverse) | `h_`/`d_` naming, `DeviceBuffer`, `cudaMemcpy` |
| 7 | Timing or reading results right after an asynchronous launch | `cudaDeviceSynchronize()` / events (Chapter 25) |
| 8 | Reading a `__managed__` variable before synchronizing | synchronize first |
| 9 | Forgetting that a launch returns no error | `cudaGetLastError()` after every launch (`CUDA_CHECK_KERNEL`) |
| 10 | Block size above 1024 threads, or not a multiple of 32 | choose 128 / 256 / 512 |
| 11 | Many threads updating one global variable without atomics | `atomicAdd`, or per-block partials |
| 12 | A `__shared__` array without a barrier between write and read | `__syncthreads()` after the writes, and before reuse |
| 13 | Sizing `extern __shared__` in elements instead of **bytes** | `n * sizeof(T)` as the third launch parameter |
| 14 | Comparing GPU output with `==` | tolerance (`verify()`, Chapter 24): FMA is on by default |
| 15 | Using `virtual` functions on an object created on the host and copied to the device | construct such objects in device code, or avoid virtuals |
| 16 | `#ifdef __CUDA_ARCH__` branches that compute different things | keep both branches equivalent so the CPU reference still tests the kernel |
| 17 | Passing the symbol's address to `cudaMemcpyToSymbol` | pass the symbol itself: `cudaMemcpyToSymbol(c_weights, w, sizeof w)` |
| 18 | Assuming "it ran in the emulator" means "it works on the GPU" | the emulator checks logic only: not device memory, warps, nvcc diagnostics, performance |

---

## 26.13 Appendix — the test rig (source)

These files are the rig behind every result in this chapter. They are small on purpose; reading them is a good exercise in how much of CUDA's *programming model* is just C++.

### `lab/cuda_emu.h` — run `.cu` files on the CPU (C++20)

```cpp
// cuda_emu.h - run real-looking CUDA source on the CPU, with only g++.   Requires C++20.
//
// It is NOT CUDA. It is a teaching rig, a more faithful cousin of Chapter 23's cuda_sim.h:
//   * the qualifiers (__global__, __device__, __host__, __shared__ ...) become C++ keywords or nothing
//   * threadIdx / blockIdx / blockDim / gridDim are variables, set per thread
//   * every thread of a block is a real std::thread, so __syncthreads() is a real barrier
//   * blocks run ONE AT A TIME (so a "__shared__" array can simply be a static array)
//   * kernel launches are lowered by cu2cpp.py:  k<<<g, b, shmem, stream>>>(args)  ->  cuda_emu::launch(g, b, shmem, k, args)
//   * the runtime API (cudaMalloc, cudaMemcpy, ...) is plain host memory
// Things it cannot reproduce: separate device memory (a "device" pointer can be dereferenced on the host here),
// asynchronous launches (a launch here finishes before it returns), warps, real performance, nvcc's diagnostics.
#pragma once
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <type_traits>
#include <vector>

#define __CUDACC__ 1
#define __host__
#define __device__
#define __global__
#define __managed__
#define __constant__
#define __shared__ static           // function-local: ONE copy shared by all threads (blocks run one at a time)
#define __forceinline__ inline
#define __launch_bounds__(...)

struct uint3 { unsigned x, y, z; };
struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned vx = 1, unsigned vy = 1, unsigned vz = 1) : x(vx), y(vy), z(vz) {}
};

inline thread_local uint3 threadIdx{0, 0, 0};
inline thread_local uint3 blockIdx{0, 0, 0};
inline dim3 blockDim{1, 1, 1};              // set by launch() before the threads start
inline dim3 gridDim{1, 1, 1};

// ------------------------------------------------------------------------------------------- runtime API
typedef int cudaError_t;
enum { cudaSuccess = 0, cudaErrorInvalidConfiguration = 9, cudaErrorInvalidValue = 1 };
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
typedef void* cudaStream_t;
typedef struct { std::chrono::steady_clock::time_point t; } *cudaEvent_t;

namespace cuda_emu {
inline cudaError_t g_last_error = cudaSuccess;
inline std::function<void()> g_sync;                  // set by launch(): "arrive at the block barrier and wait"
inline std::atomic<int> g_n_sync{0}, g_n_end{0};
inline void* g_dynamic_shared = nullptr;
inline void* dynamic_shared() { return g_dynamic_shared; }          // what "extern __shared__ T s[];" turns into
}  // namespace cuda_emu

inline const char* cudaGetErrorString(cudaError_t e) {
    switch (e) {
        case cudaSuccess: return "no error";
        case cudaErrorInvalidConfiguration: return "invalid configuration argument";
        case cudaErrorInvalidValue: return "invalid argument";
        default: return "unknown error";
    }
}
inline cudaError_t cudaGetLastError() { cudaError_t e = cuda_emu::g_last_error; cuda_emu::g_last_error = cudaSuccess; return e; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }    // launches already finished
inline cudaError_t cudaMalloc(void** p, size_t bytes) { *p = std::malloc(bytes); return *p ? cudaSuccess : cudaErrorInvalidValue; }
inline cudaError_t cudaMallocManaged(void** p, size_t bytes) { return cudaMalloc(p, bytes); }
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { std::memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemset(void* p, int v, size_t n) { std::memset(p, v, n); return cudaSuccess; }
template <class T> cudaError_t cudaMemcpyToSymbol(T& symbol, const void* src, size_t n, size_t offset = 0, cudaMemcpyKind = cudaMemcpyHostToDevice) {
    std::memcpy(reinterpret_cast<char*>(&symbol) + offset, src, n); return cudaSuccess;
}
template <class T> cudaError_t cudaMemcpyFromSymbol(void* dst, const T& symbol, size_t n, size_t offset = 0, cudaMemcpyKind = cudaMemcpyDeviceToHost) {
    std::memcpy(dst, reinterpret_cast<const char*>(&symbol) + offset, n); return cudaSuccess;
}
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = new std::remove_pointer_t<cudaEvent_t>(); return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t = nullptr) { e->t = std::chrono::steady_clock::now(); return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
    *ms = std::chrono::duration<float, std::milli>(b->t - a->t).count(); return cudaSuccess;
}

// ------------------------------------------------------------------------------------------- device functions
inline void __syncthreads() {
    cuda_emu::g_n_sync.fetch_add(1, std::memory_order_relaxed);
    cuda_emu::g_sync();
}
template <class T> T atomicAdd(T* addr, T v) {
    std::atomic_ref<T> r(*addr);
    if constexpr (std::is_integral_v<T>) return r.fetch_add(v, std::memory_order_relaxed);
    else { T old = r.load(std::memory_order_relaxed); while (!r.compare_exchange_weak(old, old + v, std::memory_order_relaxed)) {} return old; }
}

// ------------------------------------------------------------------------------------------- the launch
namespace cuda_emu {
template <class K, class... A>
void launch(dim3 grid, dim3 block, size_t shared_bytes, K kernel, A... args) {
    const unsigned nthreads = block.x * block.y * block.z;
    const unsigned nblocks = grid.x * grid.y * grid.z;
    if (nthreads == 0 || nthreads > 1024 || nblocks == 0) { g_last_error = cudaErrorInvalidConfiguration; return; }   // nothing runs
    blockDim = block; gridDim = grid;
    std::vector<std::max_align_t> dyn((shared_bytes + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t) + 1);
    g_dynamic_shared = dyn.data();
    g_n_sync = 0; g_n_end = 0;
    // The barrier's completion step runs once per phase, after every thread arrived. If some threads arrived at the END of
    // the kernel while others arrived at __syncthreads(), the kernel violates CUDA's rule (every thread must reach it).
    auto on_phase = [] {
        if (g_n_sync.load() > 0 && g_n_end.load() > 0) {
            std::fprintf(stderr, "cuda_emu: __syncthreads() was not reached by all threads of the block (undefined behaviour / hang in CUDA)\n");
            std::abort();
        }
        g_n_sync = 0; g_n_end = 0;
    };
    std::barrier<decltype(on_phase)> bar(static_cast<std::ptrdiff_t>(nthreads), on_phase);
    g_sync = [&bar] { bar.arrive_and_wait(); };
    std::vector<std::thread> ts;
    for (unsigned t = 0; t < nthreads; ++t)
        ts.emplace_back([&, t] {
            threadIdx = {t % block.x, (t / block.x) % block.y, t / (block.x * block.y)};
            for (unsigned b = 0; b < nblocks; ++b) {
                blockIdx = {b % grid.x, (b / grid.x) % grid.y, b / (grid.x * grid.y)};
                kernel(args...);
                g_n_end.fetch_add(1);
                bar.arrive_and_wait();                      // end of block: the next block starts only when all threads are done
            }
        });
    for (auto& th : ts) th.join();
}
}  // namespace cuda_emu
```

### `lab/cu2cpp.py` — rewrite `<<<>>>` and `extern __shared__` so `g++` can compile the file

```python
#!/usr/bin/env python3
"""cu2cpp.py - rewrite CUDA-only syntax so that g++ can compile a .cu file against cuda_emu.h.

  kernel<<<grid, block>>>(args)                 ->  cuda_emu::launch(grid, block, 0, [](auto&&... a){ kernel(a...); }, args)
  kernel<<<grid, block, shmem, stream>>>(args)  ->  the same, with shmem
  extern __shared__ T name[];                   ->  T* name = (T*)cuda_emu::dynamic_shared();

usage: cu2cpp.py in.cu out.cpp
"""
import re, sys

def split_top_level(s):
    parts, depth, cur = [], 0, ''
    for ch in s:
        if ch in '([{': depth += 1
        if ch in ')]}': depth -= 1
        if ch == ',' and depth == 0:
            parts.append(cur.strip()); cur = ''
        else:
            cur += ch
    parts.append(cur.strip())
    return parts

LAUNCH = re.compile(r'([A-Za-z_][\w:]*(?:\s*<[^<>;()]*>)?)\s*<<<(.*?)>>>\s*\(', re.S)

def mask(src):
    """Same length as src, but comments and string literals are blanked, so the regex never matches inside them."""
    out, i, n = [], 0, len(src)
    while i < n:
        if src.startswith('//', i):
            j = src.find('\n', i); j = n if j < 0 else j
            out.append(' ' * (j - i)); i = j
        elif src.startswith('/*', i):
            j = src.find('*/', i + 2); j = n if j < 0 else j + 2
            out.append(''.join(c if c == '\n' else ' ' for c in src[i:j])); i = j
        elif src[i] == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == '\\' else 1
            j = min(j + 1, n)
            out.append(' ' * (j - i)); i = j
        else:
            out.append(src[i]); i += 1
    return ''.join(out)

def rewrite_launches(src):
    out, pos = [], 0
    masked = mask(src)
    while True:
        m = LAUNCH.search(masked, pos)
        if not m: out.append(src[pos:]); break
        out.append(src[pos:m.start()])
        name, cfg = m.group(1).strip(), split_top_level(src[m.start(2):m.end(2)])
        if len(cfg) < 2 or len(cfg) > 4: raise SystemExit(f'bad launch configuration: <<<{src[m.start(2):m.end(2)]}>>>')
        grid, block = cfg[0], cfg[1]
        shmem = cfg[2] if len(cfg) > 2 else '0'
        # empty argument list?  kernel<<<g,b>>>()
        rest = masked[m.end():]
        empty = rest.lstrip().startswith(')')
        # a generic lambda lets the compiler deduce a kernel template's arguments from the call, exactly as nvcc does
        out.append(f'cuda_emu::launch({grid}, {block}, {shmem}, [](auto&&... a) {{ {name}(a...); }}' + ('' if empty else ', '))
        pos = m.end()
    return ''.join(out)

EXTERN_SHARED = re.compile(r'extern\s+__shared__\s+([\w\s:]+?)\s+(\w+)\s*\[\s*\]\s*;')

def main():
    src = open(sys.argv[1]).read()
    src = rewrite_launches(src)
    src = EXTERN_SHARED.sub(lambda m: f'{m.group(1)}* {m.group(2)} = reinterpret_cast<{m.group(1)}*>(cuda_emu::dynamic_shared());', src)
    open(sys.argv[2], 'w').write(src)

if __name__ == '__main__':
    main()
```

### `lab/run_emu.sh` — rewrite, compile and run

```
#!/bin/sh
# run_emu.sh file.cu [extra g++ flags]  -- compile a .cu file with g++ + cuda_emu.h and run it on the CPU
set -e
here=$(cd "$(dirname "$0")" && pwd)
src=$1; shift
tmp=$(mktemp -d)
python3 "$here/cu2cpp.py" "$src" "$tmp/prog.cpp"
g++ -std=c++20 -O1 -g -Wall -Wextra -pthread -I "$here/emu_include" -I "$(dirname "$src")" -I "$here" "$@" "$tmp/prog.cpp" -o "$tmp/prog"
"$tmp/prog"
rc=$?
rm -rf "$tmp"
exit $rc
```

### `lab/clang_cuda_stub.h` — enough CUDA declarations for clang's front end

```cpp
// clang_cuda_stub.h - just enough CUDA declarations for clang's CUDA FRONT END to parse and type-check .cu files
// WITHOUT a CUDA toolkit installed. Used only for syntax/semantic checks (-fsyntax-only); nothing here can run.
//   clang++ -x cuda -nocudainc -nocudalib --cuda-path=/nonexistent -include clang_cuda_stub.h \
//           --cuda-host-only   -fsyntax-only file.cu       (host side)
//           --cuda-device-only --cuda-gpu-arch=sm_70 ...   (device side: checks what device code may call)
#pragma once
#include <cstddef>
#include <stdlib.h>   // clang's cuda_wrappers/new expects malloc/free to be declared already

#define __CUDACC__ 1
#define __constant__ __attribute__((constant))
#define __device__   __attribute__((device))
#define __global__   __attribute__((global))
#define __host__     __attribute__((host))
#define __shared__   __attribute__((shared))
#define __managed__  __device__    // clang only honours "managed" with a real CUDA setup; for syntax checks a device global is close enough
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#define __forceinline__ inline __attribute__((always_inline))

struct uint3 { unsigned x, y, z; };
struct dim3 {
    unsigned x, y, z;
    __host__ __device__ constexpr dim3(unsigned vx = 1, unsigned vy = 1, unsigned vz = 1) : x(vx), y(vy), z(vz) {}
};
extern "C" int __cudaPushCallConfiguration(dim3 gridDim, dim3 blockDim, size_t sharedMem = 0, void* stream = 0);
extern "C" int cudaConfigureCall(dim3 gridDim, dim3 blockDim, size_t sharedMem = 0, void* stream = 0);   // what the <<<>>> lowering calls when clang assumes an old CUDA version

extern __device__ const uint3 threadIdx, blockIdx, blockDim, gridDim;
extern __device__ const int warpSize;

typedef int cudaError_t;
enum { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
typedef struct CUstream_st* cudaStream_t;
typedef struct CUevent_st* cudaEvent_t;
extern "C" {
cudaError_t cudaMalloc(void** p, size_t bytes);
cudaError_t cudaFree(void* p);
cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind);
cudaError_t cudaMemset(void* p, int value, size_t bytes);
cudaError_t cudaMallocManaged(void** p, size_t bytes);
cudaError_t cudaEventDestroy(cudaEvent_t);
cudaError_t cudaDeviceSynchronize();
cudaError_t cudaGetLastError();
const char* cudaGetErrorString(cudaError_t e);
cudaError_t cudaEventCreate(cudaEvent_t*);
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = 0);
cudaError_t cudaEventSynchronize(cudaEvent_t);
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t);
}
extern "C" __device__ void __syncthreads();
template <class T> cudaError_t cudaMemcpyToSymbol(const T& symbol, const void* src, size_t count, size_t offset = 0, cudaMemcpyKind kind = cudaMemcpyHostToDevice);
template <class T> cudaError_t cudaMemcpyFromSymbol(void* dst, const T& symbol, size_t count, size_t offset = 0, cudaMemcpyKind kind = cudaMemcpyDeviceToHost);
__device__ int atomicAdd(int* addr, int v);
__device__ unsigned atomicAdd(unsigned* addr, unsigned v);
__device__ float atomicAdd(float* addr, float v);
__device__ float sqrtf(float);
__device__ float fmaf(float, float, float);
__device__ float expf(float);
```

### `lab/syntax_check.sh` — type-check a `.cu` file (host pass and device pass)

```
#!/bin/sh
# syntax_check.sh file.cu  -- let clang's CUDA front end type-check a .cu file, host side and device side (no CUDA toolkit needed)
here=$(cd "$(dirname "$0")" && pwd)
src=$1; shift
flags="-x cuda -nocudainc -nocudalib --cuda-path=/nonexistent -std=c++17 -Wall -Wextra -include $here/clang_cuda_stub.h -I $here/stub_include -I $(dirname "$src") -I $here -fsyntax-only"
rc=0
clang++ $flags --cuda-host-only "$@" "$src" || rc=1
clang++ $flags --cuda-device-only --cuda-gpu-arch=sm_70 "$@" "$src" || rc=1
exit $rc
```

Known limitations of the rig, beyond Section 26.0: the rewriter is a regular-expression tool (it skips comments and strings, but not preprocessor tricks); the stub declares only what these programs use; clang's front end accepted `dynamic_cast` and was lenient with `__managed__` variables, so it is *not* a substitute for `nvcc`.

---

## 26.14 Exercises

### Easy

1. A kernel is launched with `<<<(n + 255) / 256, 256>>>` for `n = 1000`. How many blocks and how many threads? How many threads do no useful work?
2. What is the type of `threadIdx`? Of `blockDim`? Can you assign to `threadIdx.x`?
3. Which of these is legal inside a `__global__` function: calling a `__device__` function, a `__host__` function, a `__host__ __device__` function, another `__global__` function through `<<<>>>`? (Answer from the call matrix; the last one is a hard question: look it up, it is called *dynamic parallelism*.)
4. Why can a kernel not take a `std::vector<float>&` parameter?
5. What does `__syncthreads()` guarantee, and what must be true of the threads that call it?

### Medium

6. Write a 2-D kernel `add2d(const float* a, const float* b, float* c, int w, int h)` and its launch for an arbitrary `w × h`. Verify it through the emulator.
7. Translate Chapter 23's `histogram` kernel: a shared-memory histogram per block, merged into a global one. How many `atomicAdd`s hit global memory per block? How does this compare with the naive version (one global atomic per element)?
8. Write `template <int BLOCK> __global__ void reduce(const float*, float*, int)` using `__shared__ float s[BLOCK]` (static) instead of `extern __shared__`. What is the advantage of knowing `BLOCK` at compile time? (Chapter 17.)
9. Add a `__host__ __device__` function `safe_div(a, b)` that returns 0 when `b == 0`, and use it from both a kernel and a CPU reference. Add a test with `b == 0`.

### Challenging

10. Extend `cuda_emu.h` with **dynamic parallelism** or with **a `cudaStream_t` that actually queues launches** (use the `Stream` from Chapter 25). What breaks in the rewriter?
11. Make the emulator detect **host/device pointer confusion**: allocate `cudaMalloc` memory with `mmap` + `mprotect(PROT_NONE)` while "host code" runs, and unprotect it only inside `launch()`. What happens to `cudaMemcpy`?
12. Write a **race detector** for the emulator: record, per `__shared__` address, which thread wrote it and in which barrier phase, and report a read by another thread in the same phase. Test it on `stencil_shared` with the `__syncthreads()` removed.

---

## 26.15 Quiz

1. What does `nvcc` do with a `.cu` file?
2. What is the difference between `__CUDACC__` and `__CUDA_ARCH__`?
3. State the call matrix: who may call a `__global__`, a `__device__` and a `__host__` function?
4. What does `__host__ __device__` do, and why use it?
5. Why must a kernel return `void`?
6. What are the four parts of `<<<A, B, C, D>>>`, and which have defaults?
7. Why can `<<<391, 256>>>` use plain integers?
8. How many copies of a `__shared__` array exist when a kernel runs with 100 blocks of 256 threads?
9. What decides the size of `extern __shared__`, and in which unit?
10. Name three kinds of C++ that cannot be used in device code and the reason for each.
11. A kernel is launched with `block = 2048`. What happens, and how do you notice?
12. Why is the `if (i < n)` guard needed even when you computed the grid size correctly?
13. Why must `__syncthreads()` not be inside a conditional that some threads skip?
14. In this chapter's emulator, a missing guard caused `double free or corruption` at `cudaFree`. Why did the error surface there and not at the bad write?
15. Which of these may be a kernel argument: `int`, `float*`, `std::vector<int>`, a struct of three floats, `std::unique_ptr<float>`, a functor with a `float` member?
16. What does the Chapter 23 simulator's `blk.shared<T>()` correspond to in CUDA, and `blk.sync()`?
17. Give two things this chapter's test rigs verify, and two they cannot.

<details><summary><b>Answers</b></summary>

1. It splits the file: host code goes to the host compiler (such as `g++`), device code is compiled for the GPU, and the result is embedded into one executable.
2. `__CUDACC__` is defined whenever `nvcc` compiles the file (both passes); `__CUDA_ARCH__` is defined only in the device pass, with the compute-capability number, so it distinguishes the two compiled versions of a `__host__ __device__` function.
3. A `__global__` function is called from the host with `<<<>>>` (and, with dynamic parallelism, from the device); a `__device__` function is called from device code; a `__host__` function is called from host code. `__host__ __device__` functions can be called from both. Device code may not call host-only functions.
4. It compiles the function twice, once for each side, so the same source can be called by a kernel and by host code, for example a shared helper and the CPU reference that tests the kernel.
5. A launch is asynchronous: the host continues immediately, so there is no caller waiting to receive a value (and no way to return one from thousands of threads); results go through memory.
6. A = grid (blocks), B = block (threads per block), C = dynamic shared memory in bytes (default 0), D = stream (default 0, the default stream). A and B are required.
7. `dim3` has an implicit constructor from an unsigned integer whose other two components default to 1, so `391` becomes `dim3(391, 1, 1)`.
8. One per block: 100 copies (each block has its own, shared by its 256 threads). Not 256 × 100.
9. The third launch parameter, in bytes: `threads * sizeof(T)`, not a count of elements.
10. Examples: exceptions (no unwinding machinery on the device); `std::vector`/`std::string`/iostream (host-only functions, they allocate through host facilities and call host code); RTTI (not supported per the guide); and arguments that are not trivially copyable (kernel arguments are copied byte for byte).
11. Over the limit of 1024 threads per block: nothing runs and the launch records `invalid configuration argument`; you notice only by calling `cudaGetLastError()` right after the launch.
12. The grid is rounded up to whole blocks, so the last block usually has threads past the end of the data; without the guard they read or write out of bounds.
13. Every thread of the block must reach the same barrier. If some threads skip it (for example by returning early), the others wait for threads that never arrive: undefined behaviour, often a hang.
14. The stray writes landed in memory next to the allocation (the allocator's bookkeeping); nothing checks each write, and the allocator only discovers the corruption when it inspects its metadata in `free`. A sanitizer checks every access and reports at the bad write.
15. `int`, `float*` (a device pointer), a struct of three floats and a functor with a `float` member (all trivially copyable). Not `std::vector<int>` and not `std::unique_ptr<float>`.
16. `blk.shared<T>()` corresponds to `__shared__ T s[N]` (static) or `extern __shared__ T s[]` (dynamic); `blk.sync()` corresponds to `__syncthreads()`.
17. Verified: the *logic* of kernels and host code (indexing, guards, tiles, reductions, atomics, API usage) and the *language rules* (qualifiers, call matrix, what device code may use). Not verified: that `nvcc` accepts the code, performance, real device memory separation, warps and divergence, nvcc-specific FMA behaviour.

</details>

---

## 26.16 Cheat Sheet

```
nvcc:   host code -> g++     device code -> GPU binary     one executable.      __CUDACC__ (both)   __CUDA_ARCH__ (device pass only)

FUNCTIONS    __global__  kernel: runs on device, launched from host with <<<>>>, returns void, ASYNCHRONOUS
             __device__  device only, called from device code
             __host__    host only (the default)
             __host__ __device__  (HD)  compiled for both; the sharing tool
             device code may NOT call host-only functions

VARIABLES    local          -> registers (per thread)
             __shared__     -> per BLOCK, fast; needs __syncthreads() between write and read
             extern __shared__ T s[];   size = 3rd launch parameter, in BYTES
             __constant__   -> read-only for kernels; cudaMemcpyToSymbol(sym, src, bytes)
             __device__ T g;  global in device memory; many writers -> atomicAdd
             __managed__ T m; unified memory; cudaDeviceSynchronize() before the host reads it

LAUNCH       kernel<<<grid, block, sharedBytes, stream>>>(args);       grid = (n + block - 1) / block
             grid, block: dim3 or int.   block <= 1024 threads (multiple of 32).   errors: cudaGetLastError(), NOT a return value
BUILT-INS    threadIdx (in block)  blockIdx (in grid)  blockDim  gridDim      uint3 / dim3 are plain structs {x, y, z}
             i = blockIdx.x * blockDim.x + threadIdx.x        grid-stride: i += gridDim.x * blockDim.x
             x = along the row (contiguous), y = row.         idx = y * width + x

DEVICE C++   OK: structs, templates, constexpr, operators, recursion (small stack), lambdas inside, virtuals on device-built objects
             NO: exceptions, RTTI, std::vector/string/iostream, host functions   libcu++ (cuda::std) = the device-capable subset
ARGUMENTS    copied by value: trivially copyable only (ints, floats, raw device pointers, PODs, functors). No references / vectors / smart pointers.

RULES        guard with if (i < n)  |  __syncthreads() reached by ALL threads of the block  |  cudaGetLastError() after every launch
             sync before timing or reading results  |  compare with a tolerance, not ==  |  RAII on the host (DeviceBuffer), raw pointers into kernels
```

### Chapter 23 simulator → CUDA

| Simulator | CUDA |
|---|---|
| `launch(grid, block, lambda)` | `kernel<<<grid, block>>>(args)` |
| `const Ctx& c` | built-in variables |
| `c.global_x()` / `c.grid_size_x()` | `blockIdx.x*blockDim.x+threadIdx.x` / `gridDim.x*blockDim.x` |
| `launch_sync(..., shmem, lambda)` + `Block&` | `<<<grid, block, shmem>>>` + `__shared__` / `extern __shared__` |
| `blk.sync()` | `__syncthreads()` |
| `[&]` captures of `std::vector` | pointer arguments to device memory |
| `atomicAdd(&x, v)` | `atomicAdd(&x, v)` |

**Next:** Chapter 27 — Capstone: CPU Reference Library for CUDA
