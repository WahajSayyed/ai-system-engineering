# Chapter 8: Structs, Alignment and Data Layout

> **Part 1 — Foundations** · Prerequisites: Chapters 1–7 · Estimated time: 5–7 hours
> On a GPU, *how* your data sits in memory often matters more than *what* you compute on it. This chapter teaches you to see the bytes behind every struct: where the padding goes, what alignment buys you, and why "Structure of Arrays" is the default layout in high-performance CUDA code.

---

## Learning Objectives

By the end of this chapter you will be able to:

1. Define structs and initialize them with aggregate and designated initializers
2. Predict `sizeof`, `alignof` and every member's `offsetof` for any struct, and explain where padding goes and why
3. Reorder fields to remove wasted padding
4. Use `alignas` to over-align types, and allocate over-aligned memory on the heap
5. Explain what packed structs are for, and why misaligned access is undefined behavior
6. Explain how aligned vector types (`float4`, `int2`) turn into single wide load instructions
7. Convert an Array of Structures (AoS) into a Structure of Arrays (SoA), and measure the difference
8. Simulate GPU memory **coalescing** and calculate load efficiency for any access pattern
9. Use unions correctly, and reinterpret bits safely with `memcpy` and `std::bit_cast`
10. Tell which structs can be copied byte-for-byte to a GPU, and deep-copy structs that contain pointers
11. Pack data (bit packing, bit-fields, quantization) to move fewer bytes

Build everything in this chapter with `-std=c++20` (designated initializers, `std::bit_cast` and template lambdas need it).

---

## 8.1 Struct Basics and Aggregate Initialization

A `struct` groups related values under one name. The members are laid out in memory **in declaration order**.

```cpp
// basics.cpp — struct basics and aggregate initialization
#include <cstdio>

struct Particle {
    float x, y, z;      // position
    float vx, vy, vz;   // velocity
    float mass;
    int   id;
};

struct Dim3 {           // like CUDA's dim3: unspecified members default to 1
    unsigned x = 1, y = 1, z = 1;
};

void print(const Particle& p) {                 // pass by const reference: no copy
    std::printf("id=%d pos=(%.1f, %.1f, %.1f) vel=(%.1f, %.1f, %.1f) m=%.1f\n",
                p.id, p.x, p.y, p.z, p.vx, p.vy, p.vz, p.mass);
}

void step(Particle* p, float dt) {              // pointer: modifies the caller's object
    p->x += p->vx * dt;
    p->y += p->vy * dt;
    p->z += p->vz * dt;
}

int main() {
    Particle a{1, 2, 3, 0.5f, 0, -1, 2.0f, 7};  // aggregate init, in declaration order
    Particle b{};                               // every member zero
    Particle c{1, 2, 3};                        // the rest are zero
    Particle d{.x = 5, .vx = 1, .mass = 1, .id = 9};   // designated (C++20), in order

    print(a); print(b); print(c); print(d);

    step(&a, 2.0f);
    print(a);

    Particle e = a;                             // copy: member-by-member
    e.id = 100;
    std::printf("a.id=%d e.id=%d (independent copies)\n", a.id, e.id);

    Particle swarm[3] = {{0,0,0, 1,0,0, 1,0}, {0,0,0, 0,1,0, 1,1}, {0,0,0, 0,0,1, 1,2}};
    for (auto& p : swarm) step(&p, 1.0f);
    for (const auto& p : swarm) print(p);

    Dim3 block{256};                            // y and z keep their default of 1
    Dim3 grid{64, 32};
    std::printf("block=(%u,%u,%u) grid=(%u,%u,%u)\n",
                block.x, block.y, block.z, grid.x, grid.y, grid.z);
}
```

```bash
g++ -std=c++20 -Wall -Wextra -O2 basics.cpp -o basics && ./basics
```

```
id=7 pos=(1.0, 2.0, 3.0) vel=(0.5, 0.0, -1.0) m=2.0
id=0 pos=(0.0, 0.0, 0.0) vel=(0.0, 0.0, 0.0) m=0.0
id=0 pos=(1.0, 2.0, 3.0) vel=(0.0, 0.0, 0.0) m=0.0
id=9 pos=(5.0, 0.0, 0.0) vel=(1.0, 0.0, 0.0) m=1.0
id=7 pos=(2.0, 2.0, 1.0) vel=(0.5, 0.0, -1.0) m=2.0
a.id=7 e.id=100 (independent copies)
id=0 pos=(1.0, 0.0, 0.0) vel=(1.0, 0.0, 0.0) m=1.0
id=1 pos=(0.0, 1.0, 0.0) vel=(0.0, 1.0, 0.0) m=1.0
id=2 pos=(0.0, 0.0, 1.0) vel=(0.0, 0.0, 1.0) m=1.0
block=(256,1,1) grid=(64,32,1)
```

Things to notice:

| Syntax | Meaning |
|---|---|
| `Particle a{1, 2, 3, ...}` | **Aggregate initialization**: values are assigned to members in declaration order |
| `Particle b{}` | Every member is zero-initialized. Prefer this to `Particle b;`, which leaves the members uninitialized (garbage) |
| `Particle c{1, 2, 3}` | Members you leave out are zero-initialized |
| `Particle d{.x = 5, .vx = 1}` | **Designated initializers** (C++20). Names must appear in declaration order, and the rest are zeroed |
| `unsigned x = 1, ...` | **Default member initializers**. `Dim3 block{256}` keeps `y = z = 1` |
| `Particle e = a` | Copying a struct copies every member |

`-Wextra` warns `missing initializer for member 'Particle::vx'` for `c` and `d`. The code is legal, and the missing members really are zero. The warning exists to catch a member you forgot by accident. Leaving members out on purpose, as here, is fine.

> 🎯 **CUDA alert:** `Dim3` mimics CUDA's built-in `dim3`, whose members also default to 1. That is why `kernel<<<blocks, 256>>>` works: the `256` becomes `dim3(256, 1, 1)`. You will also pass your own structs to kernels **by value** all the time: `kernel<<<g, b>>>(params)`. Kernel arguments are copied into a special parameter memory on launch, so a small struct of sizes, pointers and constants is the normal way to give a kernel its inputs.

---

## 8.2 Padding: Why `sizeof` Isn't the Sum of the Fields

Every type has an **alignment requirement**, `alignof(T)`: its address must be a multiple of that number. The CPU (and the GPU) reads aligned data in one access. Misaligned data may need two accesses, a slow path, or may simply be illegal.

The compiler applies three rules to every struct:

1. Each member is placed at the next offset that is a multiple of **its own** alignment, inserting **padding** bytes if necessary.
2. The struct's alignment is the **largest** alignment of any member.
3. `sizeof` is rounded up to a multiple of the struct's alignment (**tail padding**), so that every element of an array is also aligned.

```cpp
// padding.cpp — sizeof vs the sum of the fields
#include <cstdio>
#include <cstddef>   // offsetof
#include <cstdint>

struct Bad {         // fields in a careless order
    char     flag;   // 1 byte
    double   value;  // 8 bytes, needs 8-byte alignment
    char     tag;    // 1 byte
    int32_t  count;  // 4 bytes, needs 4-byte alignment
    char     kind;   // 1 byte
};

struct Good {        // same fields, largest alignment first
    double   value;
    int32_t  count;
    char     flag;
    char     tag;
    char     kind;
};

#define SHOW(T, m) std::printf("  %-6s offset %2zu  size %zu  align %zu\n", #m, \
                               offsetof(T, m), sizeof(T::m), alignof(decltype(T::m)))

int main() {
    std::printf("Bad:  sizeof = %zu, alignof = %zu, sum of fields = %zu\n",
                sizeof(Bad), alignof(Bad), 1 + 8 + 1 + 4 + 1ul);
    SHOW(Bad, flag); SHOW(Bad, value); SHOW(Bad, tag); SHOW(Bad, count); SHOW(Bad, kind);

    std::printf("Good: sizeof = %zu, alignof = %zu, sum of fields = %zu\n",
                sizeof(Good), alignof(Good), 8 + 4 + 1 + 1 + 1ul);
    SHOW(Good, value); SHOW(Good, count); SHOW(Good, flag); SHOW(Good, tag); SHOW(Good, kind);

    const std::size_t n = 1'000'000;
    std::printf("1M elements: Bad = %zu MB, Good = %zu MB\n",
                n * sizeof(Bad) / 1'000'000, n * sizeof(Good) / 1'000'000);

    Good arr[2];
    std::printf("&arr[0] = %p, &arr[1] = %p, distance = %td bytes\n",
                (void*)&arr[0], (void*)&arr[1],
                reinterpret_cast<char*>(&arr[1]) - reinterpret_cast<char*>(&arr[0]));
}
```

```bash
g++ -std=c++20 -Wall -Wextra -O2 padding.cpp -o padding && ./padding
```

```
Bad:  sizeof = 32, alignof = 8, sum of fields = 15
  flag   offset  0  size 1  align 1
  value  offset  8  size 8  align 8
  tag    offset 16  size 1  align 1
  count  offset 20  size 4  align 4
  kind   offset 24  size 1  align 1
Good: sizeof = 16, alignof = 8, sum of fields = 15
  value  offset  0  size 8  align 8
  count  offset  8  size 4  align 4
  flag   offset 12  size 1  align 1
  tag    offset 13  size 1  align 1
  kind   offset 14  size 1  align 1
1M elements: Bad = 32 MB, Good = 16 MB
&arr[0] = 0x7ffedd87a9c0, &arr[1] = 0x7ffedd87a9d0, distance = 16 bytes
```

The same 15 bytes of data take **32 bytes** in one order and **16 bytes** in the other. Here is the byte map (`.` is padding):

```
Bad (32 bytes)
offset:  0         8                16    20      24              32
         F . . . . . . . V V V V V V V V T . . . C C C C K . . . . . . .
         flag  ←7 pad→  value            tag ←3→ count   kind ←7 tail pad→

Good (16 bytes)
offset:  0               8       12      16
         V V V V V V V V C C C C F T K .
         value           count   f t k  ←1 tail pad
```

**The rule of thumb: order members from largest alignment to smallest.** Then padding can only appear at the end.

Let the compiler show you where padding is added with `-Wpadded`:

```bash
g++ -std=c++20 -Wpadded -c padding.cpp -o /dev/null
```
```
padding.cpp:8:14: warning: padding struct to align 'Bad::value' [-Wpadded]
padding.cpp:10:14: warning: padding struct to align 'Bad::count' [-Wpadded]
padding.cpp:6:8: warning: padding struct size to alignment boundary with 7 bytes [-Wpadded]
padding.cpp:14:8: warning: padding struct size to alignment boundary with 1 bytes [-Wpadded]
```

Two more tools from the program:

- `offsetof(Type, member)` (from `<cstddef>`) gives the byte offset of a member. It is what you use when you need to describe a struct's layout to another system, for example a GPU vertex buffer.
- `alignof(T)` gives the alignment requirement.

Typical sizes and alignments on x86-64 (and on NVIDIA GPUs, which use the same values for the basic types):

| Type | `sizeof` | `alignof` |
|---|---|---|
| `char`, `int8_t`, `bool` | 1 | 1 |
| `short`, `int16_t`, `__half` (CUDA) | 2 | 2 |
| `int`, `float`, `int32_t` | 4 | 4 |
| `long` (Linux), `double`, `int64_t`, pointers | 8 | 8 |
| `long double` (x86-64 Linux) | 16 | 16 |

> 🎯 **CUDA alert:** Padding is not just wasted RAM. Every padding byte is copied by `cudaMemcpy` and loaded through the memory bus by every kernel that reads the struct. GPU kernels are usually **memory-bandwidth bound**, so a struct with 50% padding can make a kernel nearly twice as slow. Also, the host compiler and `nvcc`'s device compiler must agree on a struct's layout, and they do for ordinary types. Structs you `cudaMemcpy` should therefore contain only plain fixed-size types (`int32_t`, `float`, pointers), never `long` (which is 4 bytes on Windows and 8 on Linux).

---

## 8.3 `alignas`: Asking for More Alignment

You can raise (never lower) a type's or variable's alignment with `alignas(N)`, where N is a power of two.

```cpp
// aligned.cpp — alignof, alignas and aligned allocation
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <cstddef>

struct float3 { float x, y, z; };                     // 12 bytes, 4-byte aligned
struct alignas(16) float4 { float x, y, z, w; };      // 16 bytes, 16-byte aligned (like CUDA)
struct alignas(8)  int2   { int x, y; };              // 8 bytes, 8-byte aligned (like CUDA)
struct alignas(16) float3a { float x, y, z; };        // padded to 16 for vector loads

struct alignas(64) PaddedCounter {                    // one cache line per counter
    long value;
};

bool aligned_to(const void* p, std::size_t a) {
    return reinterpret_cast<std::uintptr_t>(p) % a == 0;
}

int main() {
    std::printf("%-14s sizeof alignof\n", "type");
    std::printf("%-14s %6zu %7zu\n", "float3", sizeof(float3), alignof(float3));
    std::printf("%-14s %6zu %7zu\n", "float4", sizeof(float4), alignof(float4));
    std::printf("%-14s %6zu %7zu\n", "int2", sizeof(int2), alignof(int2));
    std::printf("%-14s %6zu %7zu\n", "float3a", sizeof(float3a), alignof(float3a));
    std::printf("%-14s %6zu %7zu\n", "PaddedCounter", sizeof(PaddedCounter), alignof(PaddedCounter));
    std::printf("%-14s %6zu %7zu\n", "max_align_t", sizeof(std::max_align_t), alignof(std::max_align_t));

    float3 v3[4];
    float4 v4[4];
    for (int i = 0; i < 4; ++i)
        std::printf("v3[%d] 16-aligned? %-3s   v4[%d] 16-aligned? %s\n",
                    i, aligned_to(&v3[i], 16) ? "yes" : "no",
                    i, aligned_to(&v4[i], 16) ? "yes" : "no");

    // Heap: malloc guarantees alignof(max_align_t) (16 on x86-64)
    void* m = std::malloc(100);
    // aligned_alloc: alignment must be a power of two, and size a multiple of it
    void* a = std::aligned_alloc(256, 4096);
    // C++17: new respects alignas for over-aligned types
    PaddedCounter* pc = new PaddedCounter[4];
    std::printf("malloc 16-aligned? %s | aligned_alloc 256-aligned? %s | new PaddedCounter 64-aligned? %s\n",
                aligned_to(m, 16) ? "yes" : "no", aligned_to(a, 256) ? "yes" : "no",
                aligned_to(pc, 64) ? "yes" : "no");
    std::free(m);
    std::free(a);
    delete[] pc;
}
```

```bash
g++ -std=c++20 -Wall -Wextra -O2 aligned.cpp -o aligned && ./aligned
```

```
type           sizeof alignof
float3             12       4
float4             16      16
int2                8       8
float3a            16      16
PaddedCounter      64      64
max_align_t        32      16
v3[0] 16-aligned? yes   v4[0] 16-aligned? yes
v3[1] 16-aligned? no    v4[1] 16-aligned? yes
v3[2] 16-aligned? no    v4[2] 16-aligned? yes
v3[3] 16-aligned? no    v4[3] 16-aligned? yes
malloc 16-aligned? yes | aligned_alloc 256-aligned? yes | new PaddedCounter 64-aligned? yes
```

What this shows:

- **`float3` is 12 bytes with 4-byte alignment.** In an array, only every fourth element starts on a 16-byte boundary (`v3[0]` happened to land on one). A 16-byte vector load of a `float3` is impossible in general.
- **`alignas(16) float4`** is 16 bytes and every element is 16-byte aligned. The CPU (and GPU) can load it with **one** instruction.
- **`float3a`**: adding `alignas(16)` to a 12-byte struct pads it to 16. You trade 25% more memory for single-instruction loads. That trade is often worth it, as we'll see in 8.5.
- **`alignas(64)`**: one object per 64-byte **cache line**. Chapter 22 uses this to prevent *false sharing* between threads.

Alignment of heap memory:

| Allocation | Alignment you get |
|---|---|
| `malloc`, `new` (ordinary types) | `alignof(std::max_align_t)`, 16 bytes on x86-64 |
| `std::aligned_alloc(A, size)` (C++17) | `A`, which must be a power of two. `size` must be a multiple of `A`. Free with `free` |
| `new T` where `T` has `alignas(A)` (C++17) | `A`. The compiler calls the aligned version of `operator new` for you |
| `cudaMalloc` | At least **256 bytes** |

> 🎯 **CUDA alert:** CUDA's built-in vector types are declared exactly like the ones above. `float2` and `int2` are 8-byte aligned, `float4`, `int4` and `double2` are 16-byte aligned, and `float3` and `int3` are only 4-byte aligned (12 bytes). CUDA spells `alignas(16)` as `__align__(16)`, though standard `alignas` works too. Because `cudaMalloc` returns 256-byte-aligned pointers, element 0 of any device array is always suitably aligned for any vector type.

---

## 8.4 Packed Structs: No Padding, and Misaligned Members

Sometimes you need a struct to match an **external byte format** exactly: a file header, a network packet or a hardware register. Compilers let you remove padding:

```cpp
// packed.cpp — packing removes padding, and creates misaligned members
#include <cstdio>
#include <cstdint>
#include <cstring>

struct Normal {
    uint8_t  type;
    uint32_t length;
    uint16_t flags;
};

#pragma pack(push, 1)                 // MSVC/GCC/Clang: no padding until pop
struct PackedPragma {
    uint8_t  type;
    uint32_t length;
    uint16_t flags;
};
#pragma pack(pop)

struct __attribute__((packed)) PackedAttr {   // GCC/Clang spelling
    uint8_t  type;
    uint32_t length;
    uint16_t flags;
};

void bump(uint32_t* p) { *p += 1; }   // assumes p is 4-byte aligned

int main() {
    std::printf("Normal %zu bytes, PackedPragma %zu bytes, PackedAttr %zu bytes\n",
                sizeof(Normal), sizeof(PackedPragma), sizeof(PackedAttr));

    // A byte stream from a file or network: type(1) length(4) flags(2)
    const unsigned char wire[7] = {0x02, 0x10, 0x00, 0x00, 0x00, 0x01, 0x80};

    PackedAttr h;
    std::memcpy(&h, wire, sizeof h);  // layout matches the wire format exactly
    std::printf("type=%u length=%u flags=0x%04x\n", h.type, h.length, h.flags);

    alignas(4) PackedAttr arr[2]{};  // the array starts 4-aligned, so .length (offset 1) is not
    // Taking the address of a packed member gives a misaligned pointer:
    uint32_t* p = &arr[0].length;     // GCC warns: -Waddress-of-packed-member
    std::printf("&arr[0].length %% 4 = %zu\n", reinterpret_cast<std::uintptr_t>(p) % 4);
    bump(p);                          // UB: misaligned access (UBSan reports it)
    std::printf("length = %u\n", arr[0].length);
}
```

```bash
g++ -std=c++20 -Wall -Wextra -g -fsanitize=undefined packed.cpp -o packed && ./packed
```

```
packed.cpp: In function 'int main()':
packed.cpp:41:19: warning: taking address of packed member of 'PackedAttr' may result in an unaligned pointer value [-Waddress-of-packed-member]
Normal 12 bytes, PackedPragma 7 bytes, PackedAttr 7 bytes
type=2 length=16 flags=0x8001
&arr[0].length % 4 = 1
packed.cpp:26:26: runtime error: load of misaligned address 0x7ffc143eabf1 for type 'uint32_t', which requires 4 byte alignment
packed.cpp:26:29: runtime error: store to misaligned address 0x7ffc143eabf1 for type 'uint32_t', which requires 4 byte alignment
length = 1
```

(UBSan also prints a hex dump of the memory around each address. It's omitted here.)

- **Packed structs are fine when you access members by name** (`h.length`). The compiler knows the member is misaligned and generates safe code.
- **They are dangerous through pointers.** `bump()` receives a plain `uint32_t*` and assumes it is 4-byte aligned. On x86 the misaligned access happens to work (slowly), so the program printed `length = 1`. But it is undefined behavior, and on ARM, on older CPUs, and on the GPU it can crash or read the wrong data.
- **Packed structs are a host-side tool for parsing byte streams.** For compute data, use natural alignment.

> 🎯 **CUDA alert:** A misaligned access on the GPU is a hard error. The kernel stops with `cudaErrorMisalignedAddress` ("misaligned address"), and `compute-sanitizer` reports the exact load. The classic way to cause it is to `reinterpret_cast<float4*>` a pointer that isn't 16-byte aligned, such as `ptr + 1`. Never send packed structs to a kernel.

---

## 8.5 Vector Types and Wide Loads

Why does alignment matter so much? Because aligned data can be moved in **wide** instructions. Look at what the compiler generates when copying a `float3` versus a `float4`:

```cpp
// vecload.cpp — aligned vector types become single wide loads
// Build: g++ -std=c++20 -O2 -S -masm=intel vecload.cpp -o vecload.s
struct float3 { float x, y, z; };
struct alignas(16) float4 { float x, y, z, w; };

void copy3(float3* __restrict__ dst, const float3* __restrict__ src, int i) { dst[i] = src[i]; }
void copy4(float4* __restrict__ dst, const float4* __restrict__ src, int i) { dst[i] = src[i]; }
```

```bash
g++ -std=c++20 -O2 -S -masm=intel vecload.cpp -o vecload.s
```

```asm
_Z5copy3P6float3PKS_i:                     ; float3: two loads + two stores
    movsx   rdx, edx
    lea     rax, [rdx+rdx*2]               ; i * 3
    sal     rax, 2                         ; * 4  → i * 12 bytes
    mov     rdx, QWORD PTR [rsi+rax]       ; load x, y  (8 bytes)
    mov     QWORD PTR [rdi+rax], rdx
    mov     edx, DWORD PTR 8[rsi+rax]      ; load z     (4 bytes)
    mov     DWORD PTR 8[rdi+rax], edx
    ret
_Z5copy4P6float4PKS_i:                     ; float4: one load + one store
    movsx   rdx, edx
    sal     rdx, 4                         ; i * 16 bytes: a shift, not a multiply
    movdqa  xmm0, XMMWORD PTR [rsi+rdx]    ; ONE aligned 16-byte load
    movaps  XMMWORD PTR [rdi+rdx], xmm0    ; ONE aligned 16-byte store
    ret
```

`movdqa`/`movaps` are the **aligned** 16-byte moves. The compiler may only use them because `alignas(16)` promises the address is a multiple of 16. The element size of 16 also turns the index arithmetic into a shift.

The GPU works the same way, but the stakes are higher. Each thread can load 4, 8 or 16 bytes in a single instruction (`LDG.E.32`, `LDG.E.64`, `LDG.E.128` in the GPU's assembly language, SASS). Fewer, wider loads mean fewer instructions in flight for the same number of bytes, which often gives a measurable speedup in memory-bound kernels.

| Element | Per-thread load on GPU | Instructions per element |
|---|---|---|
| `float` | 32-bit | 1 |
| `float2` (8-aligned) | 64-bit | 1 |
| `float3` (4-aligned, 12 bytes) | 3 × 32-bit (or 64 + 32) | 2–3 |
| `float4` (16-aligned) | 128-bit | 1 |

> 🎯 **CUDA alert:** A well-known optimization is **vectorized loads**: treat a `float*` array as a `float4*` and let each thread process four floats at once:
> ```cpp
> // n floats; the pointer must be 16-byte aligned (cudaMalloc guarantees this for element 0)
> const float4* in4 = reinterpret_cast<const float4*>(in);
> int i = blockIdx.x * blockDim.x + threadIdx.x;
> if (i < n / 4) { float4 v = in4[i]; /* use v.x, v.y, v.z, v.w */ }
> // ...and handle the n % 4 leftover elements separately
> ```
> Two conditions must hold: the base pointer is 16-byte aligned, and you handle the tail when `n` isn't a multiple of 4. Storing 3D positions as `float4` (with a spare `w`, often used for mass) instead of `float3` is common for the same reason.

---

## 8.6 Array of Structures vs Structure of Arrays ⭐

This is the most important idea in the chapter. There are two ways to store a million particles:

```cpp
// AoS — Array of Structures: one struct per object
struct Particle { float x, y, z, vx, vy, vz, mass, charge; };
Particle particles[N];                 // particles[i].x

// SoA — Structure of Arrays: one array per field
struct Particles { float *x, *y, *z, *vx, *vy, *vz, *mass, *charge; };
Particles p;                           // p.x[i]
```

In memory:

```
AoS:  x0 y0 z0 vx0 vy0 vz0 m0 q0 | x1 y1 z1 vx1 vy1 vz1 m1 q1 | x2 ...
      └──────── particle 0 ──────┘ └──────── particle 1 ──────┘

SoA:  x:  x0 x1 x2 x3 x4 x5 x6 x7 x8 ...
      y:  y0 y1 y2 y3 y4 y5 y6 y7 y8 ...
      vx: vx0 vx1 vx2 vx3 ...
```

Memory isn't fetched one float at a time. The CPU loads whole 64-byte **cache lines**, and the GPU loads 32-byte **sectors**. If your loop only needs `x` and `vx`, then with AoS every cache line you load is 75% fields you don't use. With SoA, every byte loaded is a byte you use.

```cpp
// aos_soa.cpp — Array of Structures vs Structure of Arrays
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

// ── AoS: one struct per particle, an array of structs ───────────────
struct Particle {
    float x, y, z;
    float vx, vy, vz;
    float mass, charge;
};                                          // 32 bytes

// ── SoA: one array per field ────────────────────────────────────────
struct Particles {
    std::vector<float> x, y, z, vx, vy, vz, mass, charge;
    explicit Particles(std::size_t n)
        : x(n), y(n), z(n), vx(n), vy(n), vz(n), mass(n), charge(n) {}
};

// Kernel A: move along x only (touches 2 of 8 fields)
void move_x_aos(Particle* p, std::size_t n, float dt) {
    for (std::size_t i = 0; i < n; ++i) p[i].x += p[i].vx * dt;
}
void move_x_soa(float* __restrict__ x, const float* __restrict__ vx, std::size_t n, float dt) {
    for (std::size_t i = 0; i < n; ++i) x[i] += vx[i] * dt;
}

// Kernel B: full integration (touches 6 of 8 fields)
void integrate_aos(Particle* p, std::size_t n, float dt) {
    for (std::size_t i = 0; i < n; ++i) {
        p[i].x += p[i].vx * dt;
        p[i].y += p[i].vy * dt;
        p[i].z += p[i].vz * dt;
    }
}
void integrate_soa(Particles& s, std::size_t n, float dt) {
    move_x_soa(s.x.data(), s.vx.data(), n, dt);
    move_x_soa(s.y.data(), s.vy.data(), n, dt);
    move_x_soa(s.z.data(), s.vz.data(), n, dt);
}

template <class F>
double best_ms(F f, int reps = 7) {
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        f();
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (ms < best) best = ms;
    }
    return best;
}

int main() {
    const std::size_t n = 32'000'000;       // 1 GB per layout: far bigger than any cache
    const float dt = 0.01f;

    std::vector<Particle> aos(n);
    Particles soa(n);
    for (std::size_t i = 0; i < n; ++i) {
        float v = 0.001f * static_cast<float>(i % 1000);
        aos[i] = {0, 0, 0, v, -v, 2 * v, 1, 1};
        soa.vx[i] = v; soa.vy[i] = -v; soa.vz[i] = 2 * v;
        soa.mass[i] = 1; soa.charge[i] = 1;
    }

    double a1 = best_ms([&] { move_x_aos(aos.data(), n, dt); });
    double s1 = best_ms([&] { move_x_soa(soa.x.data(), soa.vx.data(), n, dt); });
    double a2 = best_ms([&] { integrate_aos(aos.data(), n, dt); });
    double s2 = best_ms([&] { integrate_soa(soa, n, dt); });

    // Bytes the hardware must move (read + write of whole cache lines)
    double aos_bytes = 2.0 * n * sizeof(Particle);       // every line read and written back
    double soa1_bytes = n * 4.0 * 3;                     // read x, read vx, write x
    double soa2_bytes = n * 4.0 * 9;                     // three times that

    std::printf("%-22s %8s %8s %8s\n", "kernel", "AoS ms", "SoA ms", "speedup");
    std::printf("%-22s %8.2f %8.2f %7.2fx\n", "move_x (2 of 8 fields)", a1, s1, a1 / s1);
    std::printf("%-22s %8.2f %8.2f %7.2fx\n", "integrate (6 of 8)", a2, s2, a2 / s2);
    std::printf("bytes moved: AoS %.0f MB per kernel, SoA %.0f MB (move_x), %.0f MB (integrate)\n",
                aos_bytes / 1e6, soa1_bytes / 1e6, soa2_bytes / 1e6);

    // Check that both layouts computed the same thing
    double err = 0;
    for (std::size_t i = 0; i < n; i += 9973)
        err += std::abs(aos[i].x - soa.x[i]) + std::abs(aos[i].z - soa.z[i]);
    std::printf("checksum difference: %g\n", err);
}
```

```bash
g++ -std=c++20 -O3 -Wall -Wextra aos_soa.cpp -o aos_soa && ./aos_soa
```

```
kernel                   AoS ms   SoA ms  speedup
move_x (2 of 8 fields)    80.23    17.47    4.59x
integrate (6 of 8)        89.94    56.42    1.59x
bytes moved: AoS 2048 MB per kernel, SoA 384 MB (move_x), 1152 MB (integrate)
checksum difference: 0
```

(This needs about 2.5 GB of RAM. If you have less, lower `n`, but keep both layouts well above your L3 cache size, or the cache will hide the difference.)

How to read the results:

- **The speedup follows the bytes.** For `move_x`, AoS has to drag all 2048 MB through the memory system, while SoA moves 384 MB. That's a 5.3× ratio in bytes and a 4.6× speedup in time. When a loop is memory-bound, **bytes moved is the cost model**.
- **The gain shrinks as you use more fields.** `integrate` uses 6 of 8 fields, so AoS wastes only 2 of every 8 floats and SoA wins by 1.6×. If a loop used all 8 fields, the two layouts would move the same bytes.
- **SoA also vectorizes.** `x[i] += vx[i] * dt` over contiguous arrays turns into SIMD instructions that process 4 or 8 floats at a time. The AoS loop has to gather fields with a stride of 32 bytes.

When does AoS win?

- When you access **all** (or most) fields of one object together, especially at **random** indices. One cache line brings in the whole object.
- When objects are passed around individually (e.g. an event queue).

A middle ground, **AoSoA** (Array of Structures of Arrays), stores small fixed-size blocks: `struct Block { float x[8], y[8], z[8], ...; }; Block blocks[N/8];`. It keeps SoA's contiguous fields inside each block and AoS's locality across fields. It is used in some SIMD and GPU codes. You'll try it in Lab 4.

> 🎯 **CUDA alert:** On a GPU, the gap is usually **even bigger** than on the CPU, because 32 threads of a warp load at the same moment. With SoA, thread `t` reads `x[t]`, the 32 addresses are adjacent, and the hardware combines them into a few transactions. This is **coalescing**, and the next section simulates it. **SoA is the default layout for GPU data.**

---

## 8.7 Simulating Coalescing

Here is the rule for how a GPU services a warp's memory request, simplified: **global memory is fetched in 32-byte sectors. A warp's 32 loads cost as many sectors as the distinct sectors their addresses touch.** Let's compute that for the access patterns we've seen.

```cpp
// coalesce.cpp — simulate how a GPU warp's loads turn into memory transactions
// A warp is 32 threads. The GPU fetches global memory in 32-byte "sectors".
// Efficiency = bytes the threads asked for / bytes the hardware had to fetch.
#include <cstdio>
#include <cstddef>
#include <set>

constexpr int WARP = 32;
constexpr std::size_t SECTOR = 32;

struct Particle { float x, y, z, vx, vy, vz, mass, charge; };   // 32 bytes
struct float3   { float x, y, z; };                             // 12 bytes

// Each thread t loads `bytes` bytes starting at base + t * stride
void analyze(const char* label, std::size_t base, std::size_t stride, std::size_t bytes) {
    std::set<std::size_t> sectors;
    for (int t = 0; t < WARP; ++t) {
        std::size_t first = base + t * stride;
        std::size_t last  = first + bytes - 1;
        for (std::size_t s = first / SECTOR; s <= last / SECTOR; ++s) sectors.insert(s);
    }
    std::size_t requested = WARP * bytes;
    std::size_t fetched   = sectors.size() * SECTOR;
    std::printf("%-34s %3zu sectors  %5zu B fetched  %4zu B used  %5.1f%%\n",
                label, sectors.size(), fetched, requested, 100.0 * requested / fetched);
}

int main() {
    std::printf("Each thread of one warp reads one value:\n");
    analyze("SoA: x[t]",                    0, sizeof(float),    sizeof(float));
    analyze("AoS: p[t].x  (32-byte struct)", 0, sizeof(Particle), sizeof(float));
    analyze("AoS: v[t].x  (12-byte float3)", 0, sizeof(float3),   sizeof(float));
    analyze("SoA, base offset by 4 bytes",  4, sizeof(float),    sizeof(float));
    analyze("SoA, stride 2: x[2*t]",        0, 2 * sizeof(float), sizeof(float));
    std::printf("\nEach thread reads a whole element:\n");
    analyze("float4: v[t] (one 16-byte load)", 0, 16, 16);
    analyze("AoS: p[t] (whole 32-byte struct)", 0, sizeof(Particle), sizeof(Particle));
}
```

```bash
g++ -std=c++20 -O2 -Wall -Wextra coalesce.cpp -o coalesce && ./coalesce
```

```
Each thread of one warp reads one value:
SoA: x[t]                            4 sectors    128 B fetched   128 B used  100.0%
AoS: p[t].x  (32-byte struct)       32 sectors   1024 B fetched   128 B used   12.5%
AoS: v[t].x  (12-byte float3)       12 sectors    384 B fetched   128 B used   33.3%
SoA, base offset by 4 bytes          5 sectors    160 B fetched   128 B used   80.0%
SoA, stride 2: x[2*t]                8 sectors    256 B fetched   128 B used   50.0%

Each thread reads a whole element:
float4: v[t] (one 16-byte load)     16 sectors    512 B fetched   512 B used  100.0%
AoS: p[t] (whole 32-byte struct)    32 sectors   1024 B fetched  1024 B used  100.0%
```

This little table explains a large part of GPU performance tuning:

- **SoA, consecutive threads → consecutive addresses: 100%.** This is a perfectly *coalesced* access.
- **AoS reading one field: 12.5%.** The warp fetches 1 KB to use 128 bytes. A kernel written like this runs at about one-eighth of the GPU's memory bandwidth.
- **Misaligned base: 80%.** The warp spills into one extra sector. That's why `cudaMalloc` aligns to 256 bytes, and why you should keep row starts aligned (the pitch from Chapter 6).
- **Strided access: 50% at stride 2, getting worse as the stride grows.** This is the same mechanism that made the naive transpose slow in Chapter 6.
- **Reading whole elements is efficient at the sector level.** Even AoS reaches 100% if every thread uses the entire struct. That's the exception mentioned in 8.6. (A 32-byte struct still takes at least two 16-byte load instructions per thread, so `float4`-sized elements are the sweet spot.)

> 🎯 **CUDA alert:** Nsight Compute reports this directly. Look for "Global Load Efficiency", or in newer versions the "sectors per request" metric and the "uncoalesced global accesses" warning. Ideal for 4-byte loads is 4 sectors per request, exactly as our simulation shows. When a profile shows 32, look at your data layout first.

---

## 8.8 Unions and Type Punning

A `union` is like a struct whose members all start at offset 0 and **share** the same storage. Its size is the size of the largest member. Unions are used for two different things:

1. **Saving space** when an object holds one of several types at a time (a *tagged union*)
2. **Type punning**: reading the bytes of one type as another, e.g. the bits of a `float` as an integer

```cpp
// punning.cpp — reading the bits of one type as another
#include <bit>        // std::bit_cast (C++20)
#include <cstdint>
#include <cstdio>
#include <cstring>

union FloatBits {     // all members share the same storage
    float    f;
    uint32_t u;
};

// 1) union punning: write one member, read another.
//    Defined in C, UNDEFINED in C++ (GCC and Clang document that they allow it).
uint32_t bits_union(float f)  { FloatBits fb; fb.f = f; return fb.u; }

// 2) pointer cast: breaks the strict aliasing rule → UB, can miscompile
uint32_t bits_cast(float f)   { return *reinterpret_cast<uint32_t*>(&f); }

// 3) memcpy: always defined; the compiler turns it into a single register move
uint32_t bits_memcpy(float f) { uint32_t u; std::memcpy(&u, &f, sizeof u); return u; }

// 4) std::bit_cast: defined, constexpr, checks the sizes match at compile time
uint32_t bits_bitcast(float f) { return std::bit_cast<uint32_t>(f); }

// A tagged union: a union plus a field that says which member is active
struct Value {
    enum class Kind : uint8_t { Int, Float } kind;
    union { int32_t i; float f; };      // anonymous union: members accessed as v.i, v.f
};

void print(const Value& v) {
    if (v.kind == Value::Kind::Int) std::printf("int %d\n", v.i);
    else                            std::printf("float %g\n", v.f);
}

int main() {
    float x = -1.5f;
    std::printf("union   0x%08x\n", bits_union(x));
    std::printf("memcpy  0x%08x\n", bits_memcpy(x));
    std::printf("bitcast 0x%08x\n", bits_bitcast(x));

    constexpr uint32_t one = std::bit_cast<uint32_t>(1.0f);   // works at compile time
    static_assert(one == 0x3f800000);

    // Fields of an IEEE-754 float, via bit_cast
    uint32_t u = std::bit_cast<uint32_t>(x);
    std::printf("sign=%u exponent=%u (unbiased %d) mantissa=0x%06x\n",
                u >> 31, (u >> 23) & 0xff, int((u >> 23) & 0xff) - 127, u & 0x7fffff);

    std::printf("sizeof(FloatBits)=%zu sizeof(Value)=%zu\n", sizeof(FloatBits), sizeof(Value));
    Value a{Value::Kind::Int, {42}};
    Value b{Value::Kind::Float, {}};
    b.f = 2.5f;
    print(a); print(b);
}
```

```bash
g++ -std=c++20 -O2 -Wall -Wextra punning.cpp -o punning && ./punning
```

```
punning.cpp: In function 'uint32_t bits_cast(float)':
punning.cpp:17:41: warning: dereferencing type-punned pointer will break strict-aliasing rules [-Wstrict-aliasing]
union   0xbfc00000
memcpy  0xbfc00000
bitcast 0xbfc00000
sign=1 exponent=127 (unbiased 0) mantissa=0x400000
sizeof(FloatBits)=4 sizeof(Value)=8
int 42
float 2.5
```

All four approaches printed the same bits here, but they are not equally valid:

| Technique | C | C++ | Notes |
|---|---|---|---|
| Union: write `f`, read `u` | ✅ Defined | ❌ UB | GCC and Clang document that they allow it, but it isn't portable C++ |
| `*reinterpret_cast<uint32_t*>(&f)` | ❌ UB | ❌ UB | Breaks **strict aliasing** (Chapter 5). The compiler may reorder or delete the access. GCC even warns |
| `std::memcpy(&u, &f, 4)` | ✅ | ✅ | Always correct, and compiles to a single register move |
| `std::bit_cast<uint32_t>(f)` | — | ✅ C++20 | Correct, works in `constexpr`, and checks that the sizes match |

**Use `std::bit_cast`** (or `memcpy` before C++20). Use unions only as tagged unions, where you read the member you last wrote. In C++17 and later, `std::variant` is a type-safe tagged union for host code.

> 🎯 **CUDA alert:** Device code has the bit-cast built in as intrinsics: `__float_as_uint(f)`, `__uint_as_float(u)`, `__float_as_int`, `__int_as_float`, `__double_as_longlong`. They are used in atomics on floats (compare-and-swap on the integer bits), in fast math tricks, and in packing keys for radix sort. `__half` (FP16) and `__nv_bfloat16` are 2-byte types that you'll often reinterpret too, with `__half_as_ushort` and friends.

---

## 8.9 Which Structs Can Be Copied to a GPU?

`cudaMemcpy` copies **bytes**. A struct survives a byte copy only if its bytes *are* its value. The standard library can check that for you:

```cpp
// deepcopy.cpp — which structs can be copied byte-by-byte (to a GPU)?
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

struct Vec3   { float x, y, z; };
struct Mesh   { float* vertices; int count; };          // holds a POINTER
struct Named  { std::string name; float value; };       // holds an object with a pointer inside
struct Batch  { std::vector<float> data; };

// Our simulated "device" from Chapter 5: a separate memory pool
static unsigned char device_pool[1 << 16];
static std::size_t   device_top = 0;
void* fake_cuda_malloc(std::size_t bytes) { void* p = device_pool + device_top; device_top += bytes; return p; }
void  fake_memcpy_h2d(void* dst, const void* src, std::size_t bytes) { std::memcpy(dst, src, bytes); }
bool  is_device_ptr(const void* p) {
    auto c = static_cast<const unsigned char*>(p);
    return c >= device_pool && c < device_pool + sizeof device_pool;
}

int main() {
    std::printf("%-6s trivially_copyable=%d standard_layout=%d\n", "Vec3",
                std::is_trivially_copyable_v<Vec3>, std::is_standard_layout_v<Vec3>);
    std::printf("%-6s trivially_copyable=%d standard_layout=%d\n", "Mesh",
                std::is_trivially_copyable_v<Mesh>, std::is_standard_layout_v<Mesh>);
    std::printf("%-6s trivially_copyable=%d\n", "Named", std::is_trivially_copyable_v<Named>);
    std::printf("%-6s trivially_copyable=%d\n", "Batch", std::is_trivially_copyable_v<Batch>);

    // ── Shallow copy: Mesh is trivially copyable, but its pointer points to HOST memory
    float host_verts[6] = {0, 1, 2, 3, 4, 5};
    Mesh h_mesh{host_verts, 6};
    Mesh* d_mesh = static_cast<Mesh*>(fake_cuda_malloc(sizeof(Mesh)));
    fake_memcpy_h2d(d_mesh, &h_mesh, sizeof(Mesh));
    std::printf("\nshallow: d_mesh in device pool? %d   d_mesh->vertices in device pool? %d\n",
                is_device_ptr(d_mesh), is_device_ptr(d_mesh->vertices));
    std::printf("         → a kernel dereferencing d_mesh->vertices would read a HOST address\n");

    // ── Deep copy: copy the array first, then a struct that points to the device copy
    float* d_verts = static_cast<float*>(fake_cuda_malloc(sizeof host_verts));
    fake_memcpy_h2d(d_verts, host_verts, sizeof host_verts);
    Mesh staging{d_verts, 6};                      // host-side struct holding a DEVICE pointer
    fake_memcpy_h2d(d_mesh, &staging, sizeof(Mesh));
    std::printf("deep:    d_mesh->vertices in device pool? %d   vertices[5] = %.0f\n",
                is_device_ptr(d_mesh->vertices), d_mesh->vertices[5]);

    // ── Guard your transfer function at compile time
    auto upload = []<class T>(const T& obj) {
        static_assert(std::is_trivially_copyable_v<T>, "cannot memcpy this type to the device");
        void* d = fake_cuda_malloc(sizeof(T));
        fake_memcpy_h2d(d, &obj, sizeof(T));
        return static_cast<T*>(d);
    };
    upload(Vec3{1, 2, 3});
    // upload(Named{"a", 1});   // ← compile error: static_assert fails
    std::printf("Vec3 uploaded; uncomment the Named line to see the static_assert\n");
}
```

```bash
g++ -std=c++20 -O2 -Wall -Wextra deepcopy.cpp -o deepcopy && ./deepcopy
```

```
Vec3   trivially_copyable=1 standard_layout=1
Mesh   trivially_copyable=1 standard_layout=1
Named  trivially_copyable=0
Batch  trivially_copyable=0

shallow: d_mesh in device pool? 1   d_mesh->vertices in device pool? 0
         → a kernel dereferencing d_mesh->vertices would read a HOST address
deep:    d_mesh->vertices in device pool? 1   vertices[5] = 5
Vec3 uploaded; uncomment the Named line to see the static_assert
```

Uncommenting the `Named` line gives:

```
deepcopy.cpp:51:28: error: static assertion failed: cannot memcpy this type to the device
```

Three levels of "copyable":

1. **`Vec3`: plain data.** Trivially copyable, no pointers. Safe to `cudaMemcpy` and to pass to kernels by value.
2. **`Mesh`: trivially copyable, but it contains a pointer.** The byte copy *compiles and runs*, but the copy's pointer still holds a **host** address. On a real GPU, a kernel that follows it reads garbage or crashes with an illegal-address error. You must do a **deep copy**: copy the array to the device first, then upload a struct that holds the *device* pointer (built on the host in a "staging" struct, as in the program).
3. **`Named`, `Batch`: not trivially copyable.** `std::string` and `std::vector` own heap memory through internal pointers, and have constructors and destructors. Copying their bytes is meaningless, even on the host. **Never `cudaMemcpy` an STL container object**, only the elements it holds: `v.data()` and `v.size() * sizeof(T)`.

> 🎯 **CUDA alert:** The deep-copy problem is everywhere in CUDA: a sparse matrix (CSR) struct holds three pointers, a mesh holds vertex and index arrays, a tree holds child pointers. The usual solutions are: **(a)** flatten nested data into SoA arrays plus indices instead of pointers (indices survive copying; pointers don't); **(b)** a "device view" struct holding raw device pointers and sizes, built on the host and passed by value to kernels; or **(c)** unified memory (`cudaMallocManaged`), where one pointer is valid on both sides. Option (b) is what libraries like Thrust and CUTLASS do internally.

---

## 8.10 Packing Data to Move Fewer Bytes

If bytes moved is the cost, then **smaller data is faster data**. Four common techniques:

```cpp
// pack.cpp — packing data to move fewer bytes
#include <cstdint>
#include <cstdio>
#include <cmath>

// 1) Four 8-bit color channels in one 32-bit word (like CUDA's uchar4)
struct alignas(4) uchar4 { uint8_t x, y, z, w; };

uint32_t pack_rgba(uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    return uint32_t(r) | uint32_t(g) << 8 | uint32_t(b) << 16 | uint32_t(a) << 24;
}
uint8_t channel(uint32_t px, int c) { return (px >> (8 * c)) & 0xff; }

// 2) Bit-fields: the compiler does the shifting and masking for you
struct Voxel {
    uint32_t material : 8;    // 0..255
    uint32_t density  : 12;   // 0..4095
    uint32_t visited  : 1;
    uint32_t level    : 4;
    uint32_t reserved : 7;    // 8 + 12 + 1 + 4 + 7 = 32 bits
};

// 3) Quantization: store a float in [-1, 1] as an int8 (4x less memory)
int8_t quantize(float v)   { return static_cast<int8_t>(std::lround(v * 127.0f)); }
float  dequantize(int8_t q) { return q / 127.0f; }

// 4) Two 16-bit indices in one 32-bit word (e.g. an edge between two vertices)
uint32_t pack2(uint16_t a, uint16_t b) { return uint32_t(a) << 16 | b; }

int main() {
    uint32_t px = pack_rgba(255, 128, 0, 200);
    std::printf("packed pixel 0x%08x → r=%u g=%u b=%u a=%u\n",
                px, channel(px, 0), channel(px, 1), channel(px, 2), channel(px, 3));
    std::printf("sizeof(uchar4)=%zu alignof=%zu\n", sizeof(uchar4), alignof(uchar4));

    Voxel v{};
    v.material = 42; v.density = 3000; v.visited = 1; v.level = 9;
    std::printf("sizeof(Voxel)=%zu material=%u density=%u visited=%u level=%u\n",
                sizeof(Voxel), v.material, v.density, v.visited, v.level);
    v.density = 5000;                        // too big for 12 bits: wraps modulo 4096
    std::printf("density after storing 5000: %u\n", v.density);

    float samples[] = {-1.0f, -0.333f, 0.0f, 0.5f, 0.999f};
    for (float s : samples) {
        int8_t q = quantize(s);
        std::printf("%7.3f → %4d → %8.5f (error %.5f)\n", s, q, dequantize(q),
                    std::fabs(s - dequantize(q)));
    }

    uint32_t e = pack2(1234, 56789);
    std::printf("edge 0x%08x → %u, %u\n", e, e >> 16, e & 0xffff);

    const double n = 100e6;
    std::printf("100M normals: float3 %.0f MB, half3 %.0f MB, int8x3 %.0f MB\n",
                n * 12 / 1e6, n * 6 / 1e6, n * 3 / 1e6);
}
```

```bash
g++ -std=c++20 -O2 -Wall -Wextra pack.cpp -o pack && ./pack
```

```
pack.cpp:40:17: warning: conversion from 'uint32_t' {aka 'unsigned int'} to 'short unsigned int:12' changes value from '5000' to '904' [-Woverflow]
packed pixel 0xc80080ff → r=255 g=128 b=0 a=200
sizeof(uchar4)=4 alignof=4
sizeof(Voxel)=4 material=42 density=3000 visited=1 level=9
density after storing 5000: 904
 -1.000 → -127 → -1.00000 (error 0.00000)
 -0.333 →  -42 → -0.33071 (error 0.00229)
  0.000 →    0 →  0.00000 (error 0.00000)
  0.500 →   64 →  0.50394 (error 0.00394)
  0.999 →  127 →  1.00000 (error 0.00100)
edge 0x04d2ddd5 → 1234, 56789
100M normals: float3 1200 MB, half3 600 MB, int8x3 300 MB
```

| Technique | Saves | Watch out for |
|---|---|---|
| Manual bit packing (shifts and masks, Chapter 3) | Combine small fields into one word | Must document the layout. Byte order matters when the data leaves the machine |
| Bit-fields (`uint32_t density : 12;`) | Same, but the compiler writes the shifts | Silent wraparound (5000 → 904, though GCC warned). Layout is implementation-defined, so never use them for file formats. You can't take a member's address |
| Quantization (float → int8/int16) | 2–4× less memory | Precision loss: here up to 1/254 ≈ 0.004 |
| Lower-precision floats (FP16, BF16, Chapter 2) | 2× less than float | Smaller range or precision |

> 🎯 **CUDA alert:** This is exactly why deep learning moved to FP16, BF16, FP8 and INT8. Memory bandwidth and capacity, not arithmetic, usually limit large models. CUDA provides `uchar4` (4-byte aligned, like ours), `__half2` (two FP16 values in 4 bytes, processed by one instruction), and packed INT8 dot products like `__dp4a`, which works on four int8 values packed into a 32-bit word. Packing two 16-bit indices into one 32-bit word is common in graph and mesh kernels.

---

## 8.11 Choosing a Data Layout: A Checklist

When you design data for a CPU loop or a GPU kernel, ask:

1. **Which fields does the hot loop touch?** If it's a subset, use SoA, or split hot and cold fields into separate structs.
2. **Is access sequential or random?** Sequential favors SoA. Random access to whole objects favors AoS.
3. **Can each element fit an aligned 4/8/16-byte type?** Prefer `float2`/`float4` over `float3`. Pad to 16 bytes if needed.
4. **Is there padding?** Order fields largest-first, check with `sizeof` and `-Wpadded`, and pin the layout with `static_assert(sizeof(T) == 16)`.
5. **Does it contain pointers?** Plan the deep copy, or replace pointers with indices.
6. **Can it be smaller?** Indices as `int32` instead of `int64`, flags packed into bits, FP16 or INT8 where precision allows.

---

## 8.12 CUDA Connection

| Chapter 8 concept | CUDA |
|---|---|
| Aggregate init, default members | `dim3 grid(64, 32)` with unspecified dimensions = 1. Kernel parameter structs |
| Pass struct by value | Kernel arguments are copied to parameter memory at launch (traditionally up to 4 KB total, larger on recent toolkits and GPUs) |
| `sizeof` / padding | Padding bytes are copied by `cudaMemcpy` and loaded by every kernel. Wasted bandwidth |
| `alignas(16)` | `__align__(16)`. Built-in `float4`, `int4`, `double2` are 16-aligned; `float2`, `int2` are 8-aligned |
| `float3` problem | `float3` is 12 bytes and 4-aligned, so loads are split. Use `float4` with a spare `w` |
| Heap alignment | `cudaMalloc` returns ≥ 256-byte-aligned memory |
| Misaligned access (UB on CPU) | Hard error on GPU: `cudaErrorMisalignedAddress` |
| Wide loads (`movaps`) | 128-bit vectorized loads `LDG.E.128` via `reinterpret_cast<float4*>` |
| AoS vs SoA | SoA → coalesced loads; AoS → strided, uncoalesced loads. SoA is the GPU default |
| Sector simulation | 32-byte sectors, 128-byte L1 lines. Nsight Compute "sectors per request" |
| `std::bit_cast` | `__float_as_uint`, `__uint_as_float`, `__half_as_ushort` intrinsics |
| Trivially copyable | Only trivially copyable types may be `cudaMemcpy`'d or passed to kernels by value. Never STL containers |
| Deep copy | Copy arrays first, then a struct of device pointers. Or use indices, or `cudaMallocManaged` |
| Packing / quantization | `uchar4`, `__half2`, `__nv_bfloat16`, FP8, `__dp4a` for INT8 |

---

## Hands-On Labs

```bash
mkdir -p ~/cpp-for-cuda/ch08 && cd ~/cpp-for-cuda/ch08
```

Unless noted, build with `g++ -std=c++20 -Wall -Wextra -O2`.

### Lab 1 — Predict, Then Measure

For each struct, **write down** `sizeof`, `alignof` and every offset on paper first. Then check with a program using `offsetof`.

```cpp
struct A { char c; int i; char d; };
struct B { int i; char c; char d; };
struct C { char c; double d; int i; };
struct D { double d; int i; char c; };
struct E { char c[3]; short s; };
struct F { int i; A a; char c; };        // a struct inside a struct
struct G { float x, y, z; };
struct alignas(16) H { float x, y, z; };
```

1. Reorder `A` and `C` for minimal size. Add `static_assert(sizeof(...) == N)` lines that lock in your result.
2. Compile with `-Wpadded` and match each warning to the padding in your drawings.
3. How big is `F`? Notice that an embedded struct keeps its own alignment and tail padding.

### Lab 2 — Alignment on the Heap

1. Run `aligned.cpp`.
2. Allocate 100 `float4`s with `new float4[100]` and check that every element is 16-aligned.
3. Allocate a `float*` with `malloc`, then check the alignment of `p + 1`, `p + 2`, `p + 4`. Which ones could legally be reinterpreted as `float4*`?
4. Write `bool can_vectorize(const float* p)` that returns whether `p` is 16-byte aligned. Use it to write a function that sums an array with `float4`-sized steps when aligned, and falls back to scalar code otherwise. Remember the leftover tail.

### Lab 3 — Parse a Binary Header

A BMP image file starts with a 14-byte header: `char sig[2]` ("BM"), `uint32_t file_size`, `uint32_t reserved`, `uint32_t data_offset`.

1. Declare it as a normal struct and print `sizeof`. Why isn't it 14?
2. Declare it as a packed struct, `static_assert(sizeof(...) == 14)`, and parse this byte array with `memcpy`:
   ```cpp
   const unsigned char bmp[14] = {'B','M', 0x36,0x00,0x0C,0x00, 0,0,0,0, 0x36,0,0,0};
   ```
   Expected output: `file_size = 786486`, `data_offset = 54`.
3. Now do it **without** a packed struct: `memcpy` each field from its offset into a normally aligned struct. That version is portable and has no misalignment risk.
4. Run `packed.cpp` under `-fsanitize=undefined` and read the misalignment report.

### Lab 4 — AoS to SoA: Particle Simulation ⭐

1. Run `aos_soa.cpp` and record your numbers.
2. Extend both layouts with a real simulation step: gravity on `vy` (`vy -= 9.81f * dt`), then position update, then a floor bounce (`if (y < 0) { y = -y; vy = -vy * 0.9f; }`). Run 100 steps on 4M particles in both layouts, and confirm the final positions match exactly.
3. Add a third layout, **AoSoA** with blocks of 8: `struct Block { float x[8], y[8], z[8], vx[8], vy[8], vz[8], mass[8], charge[8]; };`. Benchmark `move_x` and the full step. Where does it land between AoS and SoA?
4. Add a "kinetic energy" reduction `0.5 * m * (vx² + vy² + vz²)` that reads 4 fields. Predict the AoS/SoA speedup from bytes moved before you measure.
5. Compile once with `-O3 -march=native` and once with `-O3 -fno-tree-vectorize`. How much of SoA's advantage comes from vectorization rather than bytes?

### Lab 5 — Coalescing Analyzer

1. Run `coalesce.cpp`.
2. Add these patterns and predict the efficiency before running:
   - A warp reading `x[t]` where `x` starts at an offset of 64 bytes (aligned to a sector)
   - A row-major 2D array `a[row * W + col]` where **thread t reads row t** at column 0 (W = 1024). This is the "column access" from Chapter 6
   - `float2` loads (8 bytes per thread)
   - The AoSoA layout from Lab 4, reading `x` for 32 consecutive particles
3. Extend `analyze` to also count **128-byte cache lines** touched. When do lines and sectors tell different stories?

### Lab 6 — Deep Copy a Sparse Matrix

A CSR sparse matrix is `struct Csr { int rows, nnz; int* row_ptr; int* col_idx; float* values; };`.

1. Build a small CSR matrix on the host (4×4 with 6 nonzeros).
2. Using the `fake_cuda_malloc` / `fake_memcpy_h2d` functions and `is_device_ptr` from `deepcopy.cpp`, perform a correct deep copy: three arrays, then the struct with device pointers. Assert that every pointer in the uploaded struct is in the device pool.
3. Write `Csr download(const Csr* d)` that does the reverse.
4. Write the matching `free` function. How many "device allocations" does one matrix need? (In real CUDA, that is four `cudaMalloc` calls and four `cudaFree` calls to get right.)

### Lab 7 — Pack It

1. Run `pack.cpp`.
2. Store 10 million 3D unit vectors as `float3`, as `int16_t[3]` quantized to [-32767, 32767], and as `int8_t[3]`. Report memory size, maximum reconstruction error, and the time to sum all x components for each layout.
3. Pack a voxel `(material: 6 bits, density: 10 bits, x: 16 bits)` into a `uint32_t` with manual shifts, and again with bit-fields. Verify both give the same values for 1000 random voxels. Then print the raw `uint32_t` of the bit-field version via `std::bit_cast`. Is the field order what you expected?

---

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| Assuming `sizeof(struct) == sum of fields` | Wrong byte counts in `memcpy`/`cudaMemcpy`, wrong file I/O | Always use `sizeof(T)`. Lock layouts with `static_assert` |
| Careless field order | 30–50% wasted memory and bandwidth | Largest alignment first. Check with `-Wpadded` |
| `Particle p;` (no braces) | Members hold garbage | `Particle p{};` |
| Using `float3` for bulk data | Split, slower loads | `float4` with a spare `w`, or SoA |
| Taking the address of a packed member | Misaligned pointer: UB, a crash on the GPU | Access packed members by name, or `memcpy` fields |
| `reinterpret_cast<float4*>(p + 1)` | Misaligned vector load | Only cast 16-byte-aligned addresses. Handle head and tail with scalar code |
| AoS for data accessed field-by-field | 8× wasted bandwidth on GPU (12.5% efficiency) | SoA |
| Union or pointer-cast type punning in C++ | UB, miscompiles at high optimization | `std::bit_cast` / `memcpy` |
| `cudaMemcpy` of a struct holding pointers | Device code dereferences host addresses | Deep copy, indices, or managed memory |
| `cudaMemcpy` of a `std::vector` object | Copies the vector's internal pointers, not the data | Copy `v.data()`, `v.size() * sizeof(T)` bytes |
| Bit-fields for file or network formats | Different layout on another compiler | Explicit shifts and masks |
| `long` in shared host/device structs | 4 bytes on Windows, 8 on Linux | Fixed-width types: `int32_t`, `int64_t` |

---

## Exercises

**Easy**
1. What are `sizeof` and `alignof` of `struct S { char a; double b; char c; };`? Reorder it to minimize the size.
2. Why must `sizeof(T)` be a multiple of `alignof(T)`? (Hint: think about `T arr[2]`.)
3. Write a designated initializer for `Dim3` that sets only `z = 4`. What are `x` and `y`?
4. Use `std::bit_cast` to print the bit pattern of `0.1f`, `-0.0f` and `INFINITY`.

**Medium**
5. Write a `constexpr` function that computes the padded size of a struct from a list of `(size, align)` pairs, following the three rules of 8.2. Verify it against `sizeof` for the structs in Lab 1 with `static_assert`.
6. A kernel processes `struct Ray { float3 origin; float3 dir; float tmin, tmax; };` (32 bytes). Each thread reads one ray. Redesign it as two `float4`s and compute the number of load instructions per ray before and after.
7. Write the SoA version of `struct Pixel { uint8_t r, g, b, a; };` for a 4K image, and a function that converts an image from AoS to SoA. When would the AoS (`uchar4`) version actually be better for a GPU kernel?
8. Write `template <class T> void upload(const T& obj)` that refuses (with `static_assert`) types that aren't trivially copyable, and add a second check that warns when `sizeof(T) > 4096`, the traditional kernel-parameter limit.

**Challenging**
9. Write a generic `SoA<Fields...>`-style container for the particle fields that stores one `std::vector<float>` per field and provides `p.x(i)`, `p.vx(i)` accessors. Use templates or macros, your choice (Chapter 9's X-macros make this neat). Benchmark it against hand-written SoA: is there any overhead at `-O2`?
10. Extend `coalesce.cpp` into a tool that reads a **list of addresses** (one per thread, from a file) and reports sectors, lines and efficiency. Use it to analyze the naive and tiled transpose from Chapter 6: generate the addresses that the 32 threads of one warp would read and write in each version.

---

## Quiz

1. State the three rules the compiler uses to lay out a struct.
2. What are `sizeof` and `alignof` of `struct { char a; int b; char c; }`, and how do you shrink it?
3. Why does a struct have tail padding?
4. What does `alignas(16)` guarantee, and what does the compiler gain from it?
5. Why is `float3` worse than `float4` for GPU loads, even though it is smaller?
6. When are packed structs appropriate, and what is dangerous about them?
7. Explain AoS vs SoA. Which one does a GPU kernel usually want, and why?
8. In the benchmark, why did SoA win by 4.6× for `move_x` but only 1.6× for `integrate`?
9. A warp reads `p[t].x` from an array of 32-byte structs. How many 32-byte sectors are fetched, and what is the efficiency?
10. Why is `*reinterpret_cast<uint32_t*>(&f)` undefined behavior, and what should you use instead?
11. `struct Mesh { float* v; int n; };` is trivially copyable. Why is `cudaMemcpy`-ing it still wrong?
12. Name two ways to reduce the bytes a kernel moves, besides fixing the layout.

<details>
<summary><b>Answers</b></summary>

1. (a) Each member is placed at an offset that is a multiple of its own alignment, with padding inserted before it if needed. (b) The struct's alignment is the largest member alignment. (c) `sizeof` is rounded up to a multiple of the struct's alignment.
2. `sizeof` = 12 (1 + 3 pad + 4 + 1 + 3 tail pad), `alignof` = 4. Order it `int b; char a; char c;` to get 8.
3. So that every element of an array of the struct is correctly aligned. `arr[1]` starts `sizeof(T)` bytes after `arr[0]`, so `sizeof(T)` must be a multiple of `alignof(T)`.
4. The object's address is a multiple of 16 (and `sizeof` is padded to a multiple of 16). The compiler can use aligned 16-byte vector loads and stores (`movaps`, or `LDG.E.128` on the GPU), and index arithmetic becomes a shift.
5. `float3` is 12 bytes with only 4-byte alignment, so it can't be loaded with one 128-bit instruction. It takes two or three loads. `float4` is one aligned 16-byte load.
6. For matching external byte layouts (file headers, network packets) on the host. Members can be misaligned, so taking their address and dereferencing it through an ordinary pointer is undefined behavior, which crashes on strict-alignment hardware including GPUs.
7. AoS stores whole objects one after another (`p[i].x`). SoA stores each field in its own array (`x[i]`). GPU kernels usually want SoA, because consecutive threads then read consecutive addresses, the loads coalesce, and no bandwidth is spent on unused fields.
8. Speed follows bytes moved. `move_x` uses 2 of 8 fields, so AoS moves 5.3× more bytes than SoA. `integrate` uses 6 of 8, so the ratio is only about 1.8×.
9. 32 sectors (1024 bytes) for 128 useful bytes: 12.5% efficiency.
10. It accesses a `float` object through a `uint32_t` lvalue, violating the strict aliasing rule. The optimizer may reorder or drop the access. Use `std::bit_cast<uint32_t>(f)` (C++20) or `memcpy` (on the device: `__float_as_uint`).
11. The byte copy copies the pointer *value*, which is a host address. Device code following it reads invalid memory. You must copy the array to the device and upload a struct containing the device pointer (deep copy), or use indices or managed memory.
12. Any two of: lower-precision types (FP16, BF16, INT8), quantization, bit packing of small fields, smaller index types (`int32` instead of `int64`), removing padding, splitting hot and cold fields.

</details>

---

## Cheat Sheet

```cpp
// ── Initialization ──────────────────────────────────────────────
Particle p{};                              // all members zero (always use braces)
Particle q{1, 2, 3};                       // the rest zero
Particle r{.x = 1, .mass = 2};             // C++20 designated, in declaration order
struct Dim3 { unsigned x = 1, y = 1, z = 1; };   // default member initializers

// ── Layout inspection ───────────────────────────────────────────
sizeof(T); alignof(T); offsetof(T, member);      // <cstddef>
static_assert(sizeof(T) == 16, "layout changed");
// g++ -Wpadded   → shows every padding insertion

// ── Alignment ───────────────────────────────────────────────────
struct alignas(16) float4 { float x, y, z, w; };  // CUDA: __align__(16)
void* p = std::aligned_alloc(256, bytes);        // bytes % 256 == 0; free() it
T* t = new T[n];                                 // honors alignas(T) since C++17

// ── Packing (external formats only) ─────────────────────────────
#pragma pack(push, 1) ... #pragma pack(pop)
struct __attribute__((packed)) Header { ... };

// ── Safe type punning ───────────────────────────────────────────
uint32_t u = std::bit_cast<uint32_t>(f);         // C++20, constexpr
std::memcpy(&u, &f, sizeof u);                   // pre-C++20

// ── Copyable to the GPU? ────────────────────────────────────────
static_assert(std::is_trivially_copyable_v<T>);  // plus: no host pointers inside!

// ── AoS → SoA ───────────────────────────────────────────────────
struct P  { float x, y, z; };      P  aos[N];   // aos[i].x
struct Ps { float *x, *y, *z; };   Ps soa;      // soa.x[i]  ← GPU default
```

| Host (this chapter) | CUDA |
|---|---|
| `alignas(16)` | `__align__(16)`, built-in `float4`/`int4` |
| `float3` (12 B, align 4) | `float3`: avoid in bulk arrays. Prefer `float4` |
| 16-byte `movaps` | 128-bit `LDG.E.128` vectorized loads |
| Misaligned access = UB | `cudaErrorMisalignedAddress` |
| SoA, sequential access | Coalesced loads: 4 sectors per warp for 4-byte loads |
| AoS, one field | 32 sectors per warp: 12.5% efficiency |
| `std::bit_cast` | `__float_as_uint`, `__uint_as_float` |
| Deep copy | Device pointers in a host-built struct, or `cudaMallocManaged` |
| Quantization | FP16/BF16/FP8, `__half2`, `__dp4a` |

---

**Next:** Chapter 9 — The Preprocessor and Macros
