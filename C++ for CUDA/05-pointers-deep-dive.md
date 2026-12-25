# Chapter 5: Pointers — Deep Dive ⭐

> **Part 1 — Foundations** · Prerequisites: Chapters 1–4 · Estimated time: 8–10 hours
> This is one of the most important chapters for CUDA. Almost every line of CUDA host code moves pointers around, and every kernel works through them.

---

## Learning Objectives

By the end of this chapter you will be able to:

1. Explain what a pointer is and use `&` (address-of) and `*` (dereference) correctly
2. Read and write pointer declarations without confusion, including tricky ones like `int (*p)[4]`
3. Use `nullptr`, and explain why uninitialized and dangling pointers are dangerous
4. Do **pointer arithmetic** and explain why `p + 1` moves by `sizeof(*p)` bytes
5. Explain the relationship between arrays and pointers: decay, `p[i] == *(p + i)`, one-past-the-end
6. Use `void*` and `unsigned char*` for type-independent byte operations (`memcpy`, `memset`)
7. Use a **pointer to a pointer** (`T**`) so a function can change the caller's pointer, which is exactly how `cudaMalloc` works
8. Apply `const` to pointers in all four combinations
9. Explain **aliasing** and use `__restrict__` safely
10. Check and reason about **alignment**, the basis of vectorized `float4` loads
11. Find pointer bugs fast with AddressSanitizer
12. Build a small simulation of CUDA's memory API (`Malloc`, `Memcpy`, kernels) using only pointers

---

## 5.1 What Is a Pointer?

Every variable lives at some **address** in memory (Chapter 2). A **pointer** is a variable whose value **is an address**.

| Operator | Name | Meaning |
|---|---|---|
| `&x` | address-of | "Where does `x` live?" |
| `*p` | dereference | "The thing that lives at address `p`" |

```cpp
// basics.cpp
#include <cstdio>

int main() {
    int x = 42;
    int* p = &x;            // p holds the address of x

    std::printf("x        = %d\n", x);
    std::printf("&x       = %p\n", static_cast<void*>(&x));
    std::printf("p        = %p\n", static_cast<void*>(p));
    std::printf("*p       = %d\n", *p);
    std::printf("&p       = %p   (p has its own address)\n", static_cast<void*>(&p));
    std::printf("sizeof(x) = %zu, sizeof(p) = %zu\n", sizeof(x), sizeof(p));

    *p = 100;               // write through the pointer
    std::printf("after *p = 100:  x = %d\n", x);

    int y = 7;
    p = &y;                 // a pointer can be re-pointed
    *p += 1;
    std::printf("after p = &y; *p += 1:  x = %d, y = %d\n", x, y);
    return 0;
}
```

```
x        = 42
&x       = 0x7fff73cd2478
p        = 0x7fff73cd2478
*p       = 42
&p       = 0x7fff73cd2480   (p has its own address)
sizeof(x) = 4, sizeof(p) = 8
after *p = 100:  x = 100
after p = &y; *p += 1:  x = 100, y = 8
```

(Your addresses will differ, and change between runs because of address-space randomization.)

### The picture

```
          name    address            value
        ┌──────┬──────────────────┬──────────────────┐
        │  x   │ 0x7fff73cd2478   │ 42               │ ◄──┐
        ├──────┼──────────────────┼──────────────────┤    │  p "points to" x
        │  p   │ 0x7fff73cd2480   │ 0x7fff73cd2478 ──┼────┘
        └──────┴──────────────────┴──────────────────┘
```

Three facts to lock in:
1. A pointer is **just a number**: an address. On a 64-bit system it's always **8 bytes**, whatever it points to.
2. The pointer's **type** (`int*`, `float*`) tells the compiler **how to interpret** the bytes at that address and **how far `p + 1` moves** (section 5.4).
3. A pointer is a variable too. It has its own address (`&p`), which is why pointers to pointers exist (section 5.8).

> `%p` expects a `void*`, which is why we cast with `static_cast<void*>(p)`.

---

## 5.2 Declaration Syntax and Its Traps

```cpp
int* p;      // p is a pointer to int
int *p;      // identical. The space doesn't matter.
int * p;     // identical.
```

**The trap:** the `*` belongs to the **variable**, not the type:

```cpp
int* a, b;     // a is int*, but b is a plain int!
int *a, *b;    // both are pointers
```

Declare one pointer per line and the problem disappears.

### The two meanings of `*` and `&`

| Context | `*` means | `&` means |
|---|---|---|
| In a **declaration** | "is a pointer": `int* p` | "is a reference": `int& r` |
| In an **expression** | "dereference": `*p = 5` | "address of": `&x` |
| Between two values | multiply: `a * b` | bitwise AND: `a & b` |

---

## 5.3 Null, Wild and Dangling Pointers

### `nullptr`: "points to nothing"

```cpp
// nullptr_demo.cpp
#include <cstdio>

void f(int)   { std::printf("f(int)\n"); }
void f(int*)  { std::printf("f(int*)\n"); }

int main() {
    f(0);          // 0 is an int
    f(nullptr);    // nullptr is a pointer: picks the right overload
    int* p = nullptr;
    if (p == nullptr) std::printf("p is null, safe to check\n");
    if (!p)           std::printf("same check, shorter\n");
    std::printf("about to dereference null...\n");
    std::fflush(stdout);
    return *p;     // crash
}
```

```
f(int)
f(int*)
p is null, safe to check
same check, shorter
about to dereference null...
Segmentation fault
```

- Use **`nullptr`** (C++11). The old `NULL` and `0` are integers, and they pick the wrong overload.
- Checking for null is cheap and safe. **Dereferencing null is undefined behavior**, usually a segfault.
- Initialize every pointer: either to a valid address or to `nullptr`.

### The three bad pointers

| Kind | What it is | Example |
|---|---|---|
| **Null** | Explicitly points to nothing | `int* p = nullptr;` (safe to *check*, not to dereference) |
| **Wild** (uninitialized) | Contains garbage, which might be any address | `int* p; *p = 5;` |
| **Dangling** | Pointed to something that no longer exists | A pointer to a freed buffer or to a returned function's local |

Wild and dangling pointers are worse than null, because they often **don't crash immediately**. They silently corrupt other data. Section 5.14 shows how to catch them.

---

## 5.4 Pointer Arithmetic ⭐

Adding an integer to a pointer moves it by **whole elements**, not bytes:

> `p + k` points `k * sizeof(*p)` bytes further.

```cpp
// arith.cpp
#include <cstdio>

int main() {
    char   c[4] = {};
    int    i[4] = {};
    double d[4] = {};

    char*   pc = c;
    int*    pi = i;
    double* pd = d;

    std::printf("%-8s %-16s %-16s %-16s %s\n", "type", "p", "p + 1", "p + 2", "step");
    std::printf("%-8s %-16p %-16p %-16p %td bytes\n", "char*",
                (void*)pc, (void*)(pc + 1), (void*)(pc + 2), (char*)(pc + 1) - (char*)pc);
    std::printf("%-8s %-16p %-16p %-16p %td bytes\n", "int*",
                (void*)pi, (void*)(pi + 1), (void*)(pi + 2), (char*)(pi + 1) - (char*)pi);
    std::printf("%-8s %-16p %-16p %-16p %td bytes\n", "double*",
                (void*)pd, (void*)(pd + 1), (void*)(pd + 2), (char*)(pd + 1) - (char*)pd);

    // Pointer difference counts ELEMENTS, not bytes
    std::printf("(pi + 3) - pi = %td elements\n", (pi + 3) - pi);
    return 0;
}
```

```
type     p                p + 1            p + 2            step
char*    0x7fff6884c2d4   0x7fff6884c2d5   0x7fff6884c2d6   1 bytes
int*     0x7fff6884c2a0   0x7fff6884c2a4   0x7fff6884c2a8   4 bytes
double*  0x7fff6884c2b0   0x7fff6884c2b8   0x7fff6884c2c0   8 bytes
(pi + 3) - pi = 3 elements
```

```
int* pi:   pi       pi+1     pi+2     pi+3
            │        │        │        │
            ▼        ▼        ▼        ▼
          ┌────────┬────────┬────────┬────────┐
          │ i[0]   │ i[1]   │ i[2]   │ i[3]   │      each box = 4 bytes
          └────────┴────────┴────────┴────────┘
byte:     +0       +4       +8       +12
```

### What you can do with pointers

| Operation | Result | Valid when |
|---|---|---|
| `p + k`, `p - k`, `p += k`, `++p` | Pointer | Result stays inside the same array, or exactly one past its end |
| `p - q` | `std::ptrdiff_t` (number of **elements** between them) | Both point into the same array |
| `p < q`, `p == q` | `bool` | Same array (`==` / `!=` always work) |
| `p + q` | ❌ Not allowed | Adding two addresses is meaningless |
| `p * 2` | ❌ Not allowed | |

> 💡 **Byte offsets:** to move by a number of **bytes** (not elements), go through `char*`:
> ```cpp
> float* f = ...;
> float* g = reinterpret_cast<float*>(reinterpret_cast<char*>(f) + 64);   // 64 bytes forward
> ```
> You'll see this pattern when carving one big buffer into several pieces (e.g., CUDA shared memory).

---

## 5.5 Pointers and Arrays

### Indexing **is** pointer arithmetic

```cpp
// index_equiv.cpp
#include <cstdio>

int main() {
    int a[5] = {10, 20, 30, 40, 50};
    int* p = a;                                  // array decays to pointer to first element

    std::printf("a[2] = %d, *(a + 2) = %d, p[2] = %d, *(p + 2) = %d, 2[a] = %d\n",
                a[2], *(a + 2), p[2], *(p + 2), 2[a]);

    // Walking an array with a pointer
    for (int* q = a; q != a + 5; ++q) std::printf("%d ", *q);   // a + 5 = one past the end
    std::printf("\n");

    int* mid = &a[2];
    std::printf("mid[-1] = %d, mid[1] = %d\n", mid[-1], mid[1]);  // negative index is fine if in bounds
    return 0;
}
```

```
a[2] = 30, *(a + 2) = 30, p[2] = 30, *(p + 2) = 30, 2[a] = 30
10 20 30 40 50 
mid[-1] = 20, mid[1] = 40
```

The language **defines** `p[i]` as `*(p + i)`. That's why the odd-looking `2[a]` works: it's `*(2 + a)`. (Never write that in real code.)

### One-past-the-end

`a + 5` points **just past** the last element. You may **compute** and **compare** it (it's the standard "end" marker for loops and STL iterators), but you must **never dereference** it.

### Array-to-pointer decay

In most expressions, an array name **decays** into a pointer to its first element and **loses its size**:

```cpp
// decay.cpp
#include <cstdio>

void print_size(float arr[]) {                  // looks like an array... it's a float*
    std::printf("inside function: sizeof(arr) = %zu\n", sizeof(arr));
}

template <size_t N>
void print_size_ref(float (&arr)[N]) {          // reference to array: size is preserved
    std::printf("by reference:    N = %zu, sizeof(arr) = %zu\n", N, sizeof(arr));
}

int main() {
    float data[100];
    std::printf("in main:         sizeof(data) = %zu, elements = %zu\n",
                sizeof(data), sizeof(data) / sizeof(data[0]));
    print_size(data);
    print_size_ref(data);
    return 0;
}
```

```
in main:         sizeof(data) = 400, elements = 100
inside function: sizeof(arr) = 8
by reference:    N = 100, sizeof(arr) = 400
```

GCC even warns: `'sizeof' on array function parameter 'arr' will return size of 'float*'`.

> 💡 **The rule:** a function that receives a pointer **cannot know how many elements there are**. Always pass the size alongside it: `void f(float* data, size_t n)`. This is exactly the signature style of every CUDA kernel.

### Pointers vs arrays: not the same thing

| | `float a[100];` | `float* p = a;` |
|---|---|---|
| `sizeof` | 400 (the whole array) | 8 (just the address) |
| Can be re-pointed? | No | Yes: `p = other;` |
| Storage | Holds 100 floats | Holds one address |
| `&a` / `&p` | Type `float (*)[100]` | Type `float**` |

---

## 5.6 Pointers to Structs and `->`

```cpp
// struct_ptr.cpp
#include <cstdio>

struct Particle { float x, y, vx, vy; };

void step(Particle* p, int n, float dt) {
    for (int i = 0; i < n; ++i) {
        p[i].x += p[i].vx * dt;          // p[i] is a Particle: use '.'
        Particle* q = &p[i];
        q->y += q->vy * dt;              // q is a pointer: use '->' (same as (*q).y)
    }
}

int main() {
    Particle ps[2] = {{0, 0, 1, 2}, {5, 5, -1, 0}};
    step(ps, 2, 0.5f);
    for (const Particle& p : ps) std::printf("(%g, %g)\n", p.x, p.y);
    return 0;
}
```

```
(0.5, 1)
(4.5, 5)
```

`q->y` is shorthand for `(*q).y`. The parentheses are needed because `.` binds tighter than `*`.

---

## 5.7 `void*` and Byte-Level Access

`void*` is a **generic pointer**: an address with no type attached.

- **Any** object pointer converts to `void*` automatically.
- `void*` converts back only with an **explicit** `static_cast` (in C++).
- You **can't dereference** a `void*` or do arithmetic on it. The compiler doesn't know the element size.

```cpp
// voidptr_err.cpp
int main() {
    float x = 1.0f;
    void* v = &x;
    float y = *v;          // error: can't dereference void*
    float* f = v;          // error in C++ (allowed in C): needs a cast
    return 0;
}
```
```
error: 'void*' is not a pointer-to-object type
error: invalid conversion from 'void*' to 'float*' [-fpermissive]
```

Why does it exist? For functions that handle **raw bytes, whatever the type**: `malloc`, `free`, `memcpy`, `memset`, and in CUDA `cudaMalloc`, `cudaMemcpy`, `cudaMemset`. To work on the bytes, you convert to `unsigned char*`, which may legally view the bytes of any object:

```cpp
// voidptr.cpp
#include <cstddef>
#include <cstdio>
#include <cstdlib>

// Copy 'bytes' bytes from src to dst, whatever the type: works through unsigned char*
void my_memcpy(void* dst, const void* src, std::size_t bytes) {
    auto* d = static_cast<unsigned char*>(dst);
    auto* s = static_cast<const unsigned char*>(src);
    for (std::size_t i = 0; i < bytes; ++i) d[i] = s[i];
}

void my_memset(void* dst, int value, std::size_t bytes) {
    auto* d = static_cast<unsigned char*>(dst);
    for (std::size_t i = 0; i < bytes; ++i) d[i] = static_cast<unsigned char>(value);
}

int main() {
    float src[4] = {1.5f, 2.5f, 3.5f, 4.5f};
    float dst[4];
    my_memcpy(dst, src, sizeof(src));                 // float* converts to void* automatically
    std::printf("dst = %g %g %g %g\n", dst[0], dst[1], dst[2], dst[3]);

    int counts[4];
    my_memset(counts, 0, sizeof(counts));             // zero bytes -> zero ints
    std::printf("counts = %d %d %d %d\n", counts[0], counts[1], counts[2], counts[3]);
    my_memset(counts, 1, sizeof(counts));             // every BYTE = 1, not every int!
    std::printf("memset(1) -> counts[0] = %d (0x%08X)\n", counts[0], counts[0]);

    void* raw = std::malloc(16 * sizeof(float));      // malloc returns void*
    float* f = static_cast<float*>(raw);              // C++ requires an explicit cast back
    f[0] = 3.14f;
    std::printf("f[0] = %g\n", f[0]);
    std::free(raw);
    return 0;
}
```

```
dst = 1.5 2.5 3.5 4.5
counts = 0 0 0 0
memset(1) -> counts[0] = 16843009 (0x01010101)
f[0] = 3.14
```

> ⚠️ **The memset trap:** `memset` sets **bytes**, not elements. `memset(ints, 1, ...)` makes each int `0x01010101` = 16,843,009. Only `0` is safe for any type (all-zero bits are `0` for ints and `0.0f` for floats). **`cudaMemset` has exactly the same behavior.** To fill with any other value, you need a loop or a kernel.

> 💡 Notice the parameter **order and units**: `memcpy(dst, src, bytes)`. The destination comes first and the count is in **bytes**. `cudaMemcpy(dst, src, bytes, kind)` follows the same convention. A very common bug is passing an element count (`n`) instead of a byte count (`n * sizeof(float)`).

---

## 5.8 Pointer to Pointer: Changing the Caller's Pointer ⭐

Chapter 4 showed that arguments are **copies**. That applies to pointers too. A function that receives `float* p` gets a copy of the **address**, so it can change the data `p` points to, but **not the caller's pointer itself**.

To let a function set the caller's pointer, pass **the address of the pointer**: a `float**`.

```cpp
// ptr_to_ptr.cpp
#include <cstdio>
#include <cstdlib>

// WRONG: 'p' is a copy of the caller's pointer. Changing it changes only the copy.
void alloc_wrong(float* p, int n) {
    p = static_cast<float*>(std::malloc(n * sizeof(float)));
}

// RIGHT: receive the ADDRESS of the caller's pointer, then write through it.
int alloc_right(float** p, int n) {
    *p = static_cast<float*>(std::malloc(n * sizeof(float)));
    return (*p != nullptr) ? 0 : 1;           // 0 = success, like cudaSuccess
}

// Generic version, shaped exactly like cudaMalloc(void** devPtr, size_t size)
int my_malloc(void** p, std::size_t bytes) {
    *p = std::malloc(bytes);
    return (*p != nullptr) ? 0 : 1;
}

int main() {
    float* a = nullptr;
    alloc_wrong(a, 10);
    std::printf("after alloc_wrong: a = %p  (still null, and the memory leaked)\n", (void*)a);

    float* b = nullptr;
    int err = alloc_right(&b, 10);
    std::printf("after alloc_right: b = %p, err = %d\n", (void*)b, err);

    float* c = nullptr;
    err = my_malloc(reinterpret_cast<void**>(&c), 10 * sizeof(float));   // the classic cast
    std::printf("after my_malloc:   c = %p, err = %d\n", (void*)c, err);

    std::free(b);
    std::free(c);
    return 0;
}
```

```
after alloc_wrong: a = (nil)  (still null, and the memory leaked)
after alloc_right: b = 0x561a1804e2e0, err = 0
after my_malloc:   c = 0x561a1804e310, err = 0
```

```
alloc_wrong(a, 10)                         alloc_right(&b, 10)

main:  a = nullptr                         main:  b = nullptr ◄─────────────┐
                                                  (writes here via *p) ──┐  │
alloc_wrong: p = nullptr (a COPY)          alloc_right: p = &b ──────────┼──┘
             p = malloc(...)  ← only the                *p = malloc(...)  ┘
             copy changes; a stays null
```

### Why `cudaMalloc` looks like this

```cpp
cudaError_t cudaMalloc(void** devPtr, size_t size);
```

The return value is already used for the **error code**, so the new pointer has to come back through an **output parameter**. The parameter is `void**` because the function doesn't know your element type. You'll see both forms in CUDA code:

```cpp
float* d_a = nullptr;
cudaMalloc((void**)&d_a, n * sizeof(float));   // classic C-style cast
cudaMalloc(&d_a, n * sizeof(float));           // also works in C++: the CUDA runtime header
                                               // provides a template overload taking T**
```

You've now written `my_malloc` with the same shape, so `cudaMalloc` holds no surprises.

### Other uses of `T**`

- **Arrays of pointers**, e.g. `char** argv` (Chapter 4) is an array of C strings.
- **"Jagged" 2D arrays**: `float** rows` where each row is allocated separately. This is slow and awkward on GPUs, which prefer one flat block (Chapter 6).

---

## 5.9 `const` and Pointers

With pointers there are **two** things that can be `const`: the **data** and the **pointer itself**.

```cpp
// const_ptr.cpp
int main() {
    int x = 1, y = 2;

    const int* a = &x;         // pointer to const int: can't change *a, can change a
    // *a = 5;                 // error
    a = &y;                    // OK

    int* const b = &x;         // const pointer to int: can change *b, can't change b
    *b = 5;                    // OK
    // b = &y;                 // error

    const int* const c = &x;   // const pointer to const int: neither
    // *c = 5;                 // error
    // c = &y;                 // error

    return *a + *b + *c;
}
```

Uncommenting the error lines gives:
```
error: assignment of read-only location '* a'
error: assignment of read-only variable 'b'
```

**Read declarations right to left:**

| Declaration | Read as | Change data? | Re-point? |
|---|---|---|---|
| `int* p` | p is a pointer to int | ✅ | ✅ |
| `const int* p` | p is a pointer to an int that is const | ❌ | ✅ |
| `int const* p` | (same as above) | ❌ | ✅ |
| `int* const p` | p is a const pointer to int | ✅ | ❌ |
| `const int* const p` | p is a const pointer to a const int | ❌ | ❌ |

The rule: **`const` applies to what's on its left**, or to what's on its right if nothing is on its left.

### `const` correctness

- `T*` converts to `const T*` automatically (adding a promise is safe).
- `const T*` does **not** convert to `T*` (that would break the promise). You'd need `const_cast`, and **writing through it to an object that was originally `const` is undefined behavior**.
- Mark every read-only pointer parameter `const`: `void saxpy(float a, const float* x, float* y, size_t n)`. In CUDA kernels this also helps the compiler choose the read-only data path.

---

## 5.10 Pointers vs References

| | Pointer `T* p` | Reference `T& r` |
|---|---|---|
| Can be null? | Yes (`nullptr`) | No (must refer to an object) |
| Can be re-pointed? | Yes | No, bound forever at initialization |
| Syntax to access | `*p`, `p->m`, `p[i]` | Just `r`, `r.m` |
| Arithmetic? | Yes | No |
| Can express "an array"? | Yes (pointer + size) | Not really |
| Typical use | Arrays, optional objects, C/CUDA APIs, ownership (Ch 14) | "Modify this argument", "don't copy this argument" |

**Rule of thumb:** use references for function parameters that must refer to a single, existing object. Use pointers for arrays, for "maybe nothing", and for anything crossing into C or CUDA APIs.

---

## 5.11 Aliasing and `__restrict__` ⭐

Two pointers **alias** when they point to overlapping memory. The compiler must assume pointers of compatible types *might* alias, unless it can prove otherwise.

### Aliasing changes results

```cpp
// aliasing.cpp
#include <cstdio>

// Adds *b to every element of a
void add_scalar(float* a, const float* b, int n) {
    for (int i = 0; i < n; ++i) a[i] += *b;
}

int main() {
    float a[4] = {1, 2, 3, 4};
    float b = 10;
    add_scalar(a, &b, 4);                       // no overlap
    std::printf("separate: %g %g %g %g\n", a[0], a[1], a[2], a[3]);

    float c[4] = {1, 2, 3, 4};
    add_scalar(c, &c[0], 4);                    // b points INTO a: they alias
    std::printf("aliased:  %g %g %g %g\n", c[0], c[1], c[2], c[3]);
    return 0;
}
```

```
separate: 11 12 13 14
aliased:  2 4 5 6
```

With aliasing, the first iteration changes `c[0]` from 1 to 2, **which is also `*b`**. Every later iteration adds 2, not 1. The function is still *correct C++*, so the compiler must preserve this behavior.

### The cost of "might alias"

Because `*b` could change whenever `a[i]` is written, the compiler must **reload `*b` on every iteration**. Compare the generated loops (`-O2 -fno-tree-vectorize` to keep them simple):

```asm
_Z9add_plainPfPKfi:                 ; void add_plain(float* a, const float* b, int n)
	...
.L3:                                ; ── loop ──
	movss	(%rdi), %xmm0           ; load a[i]
	addss	(%rsi), %xmm0           ; load *b AGAIN and add   ← reloaded every iteration
	addq	$4, %rdi
	movss	%xmm0, -4(%rdi)         ; store a[i]
	cmpq	%rax, %rdi
	jne	.L3

_Z12add_restrictPfPKfi:             ; same function with __restrict__
	...
	movss	(%rsi), %xmm1           ; load *b ONCE, before the loop
.L8:                                ; ── loop ──
	movss	(%rdi), %xmm0           ; load a[i]
	addq	$4, %rdi
	addss	%xmm1, %xmm0            ; add the register copy
	movss	%xmm0, -4(%rdi)
	cmpq	%rax, %rdi
	jne	.L8
```

Possible aliasing also blocks or complicates **vectorization**. Recall from Chapter 1:
```
loop versioned for vectorization because of possible aliasing
```
The compiler generated **two versions** of the loop plus a runtime overlap check. With `__restrict__` that line disappears.

### `__restrict__`: a promise to the compiler

```cpp
void add_restrict(float* __restrict__ a, const float* __restrict__ b, int n) {
    for (int i = 0; i < n; ++i) a[i] += *b;
}

void saxpy(float s, const float* __restrict__ x, float* __restrict__ y, int n) {
    for (int i = 0; i < n; ++i) y[i] = s * x[i] + y[i];
}
```

`__restrict__` means: **"for the lifetime of this pointer, the memory it accesses is accessed only through it."** In other words, the pointers don't overlap.

- C has the standard keyword `restrict`. Standard C++ doesn't, but GCC, Clang, MSVC and **nvcc** all support `__restrict__` (MSVC also spells it `__restrict`).
- It's a **promise, not a check**. Nothing verifies it.

### Breaking the promise is undefined behavior

```cpp
// restrict_lie.cpp
#include <cstdio>

void add_plain(float* a, const float* b, int n) {
    for (int i = 0; i < n; ++i) a[i] += *b;
}
void add_restrict(float* __restrict__ a, const float* __restrict__ b, int n) {
    for (int i = 0; i < n; ++i) a[i] += *b;
}

int main() {
    float x[4] = {1, 2, 3, 4}, y[4] = {1, 2, 3, 4};
    add_plain(x, &x[0], 4);          // aliasing, but allowed: correct (if surprising) answer
    add_restrict(y, &y[0], 4);       // aliasing after promising there is none: undefined behavior
    std::printf("plain:    %g %g %g %g\n", x[0], x[1], x[2], x[3]);
    std::printf("restrict: %g %g %g %g\n", y[0], y[1], y[2], y[3]);
    return 0;
}
```

```
== -O0
plain:    2 4 5 6
restrict: 2 4 5 6
== -O2
plain:    2 4 5 6
restrict: 2 3 4 5
```

At `-O0` both give the same answer. At `-O2` the optimizer **trusted your promise**, loaded `*b` once (value 1), and produced a different result. This is the worst kind of bug: it appears only in optimized builds.

> 💡 **Use `__restrict__` when you're sure the buffers are separate**, which is the normal case for "input array → output array" functions and kernels. Don't use it for in-place operations where input and output are the same buffer.

### Strict aliasing (a reminder from Chapter 2)

Separately, the compiler assumes pointers to **unrelated types** (e.g., `float*` and `int*`) never point to the same object. That's why `*(uint32_t*)&f` is undefined behavior and `memcpy` / `std::bit_cast` are the correct tools. `char*` and `unsigned char*` are the exception: they may alias anything.

---

## 5.12 Alignment

Every type has an **alignment** requirement: its address must be a multiple of `alignof(T)`. Hardware loads memory fastest, and sometimes only correctly, at aligned addresses.

```cpp
// alignment.cpp
#include <cstdint>
#include <cstdio>
#include <cstdlib>

struct alignas(16) Float4 { float x, y, z, w; };      // like CUDA's float4: 16 bytes, 16-byte aligned

bool is_aligned(const void* p, std::size_t alignment) {
    return reinterpret_cast<std::uintptr_t>(p) % alignment == 0;
}

int main() {
    float* data = static_cast<float*>(std::calloc(64, sizeof(float)));   // calloc = malloc + zero-fill
    std::printf("alignof(float) = %zu, alignof(double) = %zu, alignof(Float4) = %zu\n",
                alignof(float), alignof(double), alignof(Float4));
    std::printf("calloc result %p: 16-byte aligned? %d\n", (void*)data, is_aligned(data, 16));
    for (int off = 0; off < 5; ++off) {
        std::printf("data + %d -> %p  16-aligned? %d\n", off, (void*)(data + off), is_aligned(data + off, 16));
    }

    float* big = static_cast<float*>(std::aligned_alloc(256, 1024 * sizeof(float)));  // like cudaMalloc's 256-byte alignment
    std::printf("aligned_alloc(256) -> %p  256-aligned? %d\n", (void*)big, is_aligned(big, 256));

    // Vectorized copy: treat 4 floats as one 16-byte Float4 (only valid when aligned!)
    float* src = big;
    float* dst = big + 512;
    const Float4* src4 = reinterpret_cast<const Float4*>(src);
    Float4*       dst4 = reinterpret_cast<Float4*>(dst);
    for (int i = 0; i < 64; ++i) src[i] = static_cast<float>(i);
    for (int i = 0; i < 64 / 4; ++i) dst4[i] = src4[i];               // 16 copies of 16 bytes
    std::printf("dst[0..5] = %g %g %g %g %g %g ... dst[63] = %g\n",
                dst[0], dst[1], dst[2], dst[3], dst[4], dst[5], dst[63]);

    std::free(data);
    std::free(big);
    return 0;
}
```

```
alignof(float) = 4, alignof(double) = 8, alignof(Float4) = 16
calloc result 0x5651be9be2a0: 16-byte aligned? 1
data + 0 -> 0x5651be9be2a0  16-aligned? 1
data + 1 -> 0x5651be9be2a4  16-aligned? 0
data + 2 -> 0x5651be9be2a8  16-aligned? 0
data + 3 -> 0x5651be9be2ac  16-aligned? 0
data + 4 -> 0x5651be9be2b0  16-aligned? 1
aligned_alloc(256) -> 0x5651be9bf400  256-aligned? 1
dst[0..5] = 0 1 2 3 4 5 ... dst[63] = 63
```

Key points:
- To test alignment, convert the pointer to an integer with `std::uintptr_t` (an unsigned integer big enough to hold an address) and use `%`. Or, for powers of two, `& (alignment - 1)` (Chapter 3).
- `malloc` / `calloc` return memory aligned for any standard type (16 bytes on x86-64). `std::aligned_alloc(alignment, size)` gives more. (Its `size` must be a multiple of `alignment`.)
- `data + 1` is still a valid `float*` (4-byte aligned), but **not** 16-byte aligned. Reading it as a `Float4` would be misaligned.
- The vectorized copy moves **16 bytes per step** instead of 4. That's 4× fewer load/store instructions, as long as the alignment holds.

> 🎯 **CUDA connection:** `cudaMalloc` returns addresses aligned to **at least 256 bytes**. CUDA's `float4` is 16-byte aligned, and kernels often use `reinterpret_cast<float4*>(ptr)` to load 4 floats in **one 128-bit instruction**, a standard bandwidth optimization. But `d_ptr + 1` cast to `float4*` is misaligned and fails at runtime with a "misaligned address" error. Chapter 8 covers alignment inside structs.

---

## 5.13 Reading Complex Declarations

Use the **right-left rule**: start at the name, go right when you can, go left when you must, and jump out of parentheses when done.

| Declaration | Read as |
|---|---|
| `int* p` | p is a pointer to int |
| `int** pp` | pp is a pointer to a pointer to int |
| `int* arr[3]` | arr is an array of 3 pointers to int |
| `int (*row)[4]` | row is a pointer to an array of 4 ints |
| `float (*fp)(int)` | fp is a pointer to a function taking int and returning float |
| `const float* const* p` | p is a pointer to a const pointer to const float |
| `float* (*f)(float*, int)` | f is a pointer to a function taking (float*, int) and returning float* |

```cpp
// decls.cpp
#include <cstdio>

int main() {
    int  a[3][4] = {{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}};
    int* arr_of_ptrs[3];            // array of 3 pointers to int
    int (*ptr_to_row)[4] = a;       // pointer to an array of 4 ints (one row)

    for (int r = 0; r < 3; ++r) arr_of_ptrs[r] = a[r];

    std::printf("sizeof(arr_of_ptrs) = %zu  (3 pointers)\n", sizeof(arr_of_ptrs));
    std::printf("sizeof(ptr_to_row)  = %zu  (1 pointer)\n", sizeof(ptr_to_row));
    std::printf("sizeof(*ptr_to_row) = %zu (a row of 4 ints)\n", sizeof(*ptr_to_row));
    std::printf("ptr_to_row[2][1] = %d, (*(ptr_to_row + 1))[0] = %d\n",
                ptr_to_row[2][1], (*(ptr_to_row + 1))[0]);
    std::printf("ptr_to_row + 1 moves %td bytes\n",
                reinterpret_cast<char*>(ptr_to_row + 1) - reinterpret_cast<char*>(ptr_to_row));
    return 0;
}
```

```
sizeof(arr_of_ptrs) = 24  (3 pointers)
sizeof(ptr_to_row)  = 8  (1 pointer)
sizeof(*ptr_to_row) = 16 (a row of 4 ints)
ptr_to_row[2][1] = 10, (*(ptr_to_row + 1))[0] = 5
ptr_to_row + 1 moves 16 bytes
```

`ptr_to_row + 1` jumps a **whole row** (16 bytes), because its element type is "array of 4 ints". This is how C++ computes 2D array addresses, and Chapter 6 makes that math explicit.

> 💡 When a declaration gets hard to read, name the parts with `using`:
> ```cpp
> using Row = int[4];
> Row* ptr_to_row = a;                // same as int (*ptr_to_row)[4]
> using BinOp = float (*)(float, float);
> ```

---

## 5.14 Pointer Bugs and AddressSanitizer

Pointer bugs are **undefined behavior**. They may crash, corrupt data silently, or appear to work until the day they don't. Don't hunt them by eye. Use **AddressSanitizer (ASan)**:

```bash
g++ -std=c++17 -g -O0 -fsanitize=address -fno-omit-frame-pointer bugs.cpp -o bugs
```

```cpp
// bugs.cpp
#include <cstdio>
#include <cstdlib>
#include <cstring>

int* dangling_stack() {
    int local[4] = {1, 2, 3, 4};
    return local;                        // BUG 1: pointer to a dead stack frame
}

int main(int argc, char** argv) {
    int which = (argc > 1) ? std::atoi(argv[1]) : 0;

    if (which == 1) {                    // use after free
        float* p = static_cast<float*>(std::malloc(4 * sizeof(float)));
        std::free(p);
        p[0] = 1.0f;
    } else if (which == 2) {             // heap out of bounds
        float* p = static_cast<float*>(std::malloc(4 * sizeof(float)));
        p[4] = 1.0f;                     // valid indices: 0..3
        std::free(p);
    } else if (which == 3) {             // double free
        float* p = static_cast<float*>(std::malloc(16));
        std::free(p);
        std::free(p);
    } else if (which == 4) {             // dangling stack pointer
        int* q = dangling_stack();
        std::printf("%d\n", q[0]);
    } else {
        std::printf("usage: ./bugs 1|2|3|4\n");
    }
    return 0;
}
```

ASan reports (trimmed):

```
=== ./bugs 1
ERROR: AddressSanitizer: heap-use-after-free on address 0x502000000010
WRITE of size 4 at 0x502000000010 thread T0
    #0 in main /home/claude/ch05/bugs.cpp:16
0x502000000010 is located 0 bytes inside of 16-byte region [0x502000000010,0x502000000020)

=== ./bugs 2
ERROR: AddressSanitizer: heap-buffer-overflow on address 0x502000000020
WRITE of size 4 at 0x502000000020 thread T0
    #0 in main /home/claude/ch05/bugs.cpp:19
0x502000000020 is located 0 bytes after 16-byte region [0x502000000010,0x502000000020)

=== ./bugs 3
ERROR: AddressSanitizer: attempting double-free on 0x502000000010 in thread T0:
    #1 in main /home/claude/ch05/bugs.cpp:24

=== ./bugs 4
ERROR: AddressSanitizer: SEGV on unknown address 0x000000000000
The signal is caused by a READ memory access.
    #0 in main /home/claude/ch05/bugs.cpp:27
```

Each report gives you **the kind of bug, the exact line, and the size and position relative to the buffer**. "0 bytes after 16-byte region" tells you that you wrote exactly one element past a 4-float array.

Bug 4 is interesting. The compiler warned (`address of local variable 'local' returned`), then GCC deliberately made the function **return `nullptr`**, so the bug crashes loudly instead of silently reading garbage. Other compilers may not do this. Don't rely on it.

| Bug | Cause | Prevention |
|---|---|---|
| Null dereference | Using a pointer that is `nullptr` | Check before use, return errors |
| Wild pointer | Uninitialized pointer | Always initialize (`= nullptr`) |
| Out-of-bounds | Wrong index or size, off-by-one | Pass sizes, bounds checks, ASan |
| Use-after-free | Using memory after `free` / `delete` | Set to `nullptr` after freeing, RAII (Chapter 12) |
| Double free | Freeing twice | Set to `nullptr` after freeing (`free(nullptr)` is a safe no-op) |
| Dangling stack pointer | Returning the address of a local | Return by value, heap allocation |
| Memory leak | Losing the last pointer to allocated memory | RAII, smart pointers (Chapters 12–14) |
| Restrict violation | `__restrict__` on overlapping buffers | Only promise what's true |
| Misalignment | Casting `char*`/`float*` to a wider aligned type | Check with `uintptr_t % align` |

> 🎯 On the GPU, the equivalent tool is **`compute-sanitizer`** (`compute-sanitizer ./app`). It reports out-of-bounds and misaligned accesses in kernels with the thread and block that caused them.

---

## 5.15 Putting It Together: A Fake GPU Memory API

Before touching CUDA, let's **simulate** its memory model with only what this chapter covered. The "device" is a big byte array that host code must not touch directly. We give it CUDA-shaped functions:

```cpp
// fake_gpu.cpp — a CPU simulation of CUDA's memory API, built only from pointers
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

// ---- The "device": one big byte array that host code must not touch directly ----
namespace fake {
constexpr std::size_t kHeapBytes = 1 << 20;            // 1 MB of "GPU memory"
alignas(256) unsigned char g_heap[kHeapBytes];
std::size_t g_top = 0;                                  // bump allocator: next free byte

enum Error { Success = 0, ErrorMemoryAllocation = 2, ErrorInvalidValue = 1 };
enum CopyKind { HostToDevice, DeviceToHost, DeviceToDevice };

bool is_device_ptr(const void* p) {
    auto addr  = reinterpret_cast<std::uintptr_t>(p);
    auto begin = reinterpret_cast<std::uintptr_t>(g_heap);
    return addr >= begin && addr < begin + kHeapBytes;
}

// Same shape as cudaMalloc(void** devPtr, size_t size)
Error Malloc(void** dev_ptr, std::size_t bytes) {
    std::size_t start = (g_top + 255) & ~std::size_t(255);    // round up to 256-byte alignment
    if (start + bytes > kHeapBytes) return ErrorMemoryAllocation;
    *dev_ptr = g_heap + start;                                // write the caller's pointer
    g_top = start + bytes;
    return Success;
}

// Same shape as cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind)
Error Memcpy(void* dst, const void* src, std::size_t bytes, CopyKind kind) {
    bool ok = (kind == HostToDevice   &&  is_device_ptr(dst) && !is_device_ptr(src)) ||
              (kind == DeviceToHost   && !is_device_ptr(dst) &&  is_device_ptr(src)) ||
              (kind == DeviceToDevice &&  is_device_ptr(dst) &&  is_device_ptr(src));
    if (!ok) return ErrorInvalidValue;
    std::memcpy(dst, src, bytes);
    return Success;
}

// A "kernel": receives device pointers by value and works through them
void vec_add_kernel(const float* a, const float* b, float* c, int n) {
    if (!is_device_ptr(a) || !is_device_ptr(b) || !is_device_ptr(c)) {
        std::printf("  kernel error: illegal address (host pointer passed to kernel)\n");
        return;
    }
    for (int i = 0; i < n; ++i) c[i] = a[i] + b[i];
}
}  // namespace fake

#define CHECK(call)                                                              \
    do {                                                                         \
        fake::Error e = (call);                                                  \
        if (e != fake::Success) std::printf("  %s failed with error %d (line %d)\n", #call, e, __LINE__); \
    } while (0)

int main() {
    const int n = 8;
    const std::size_t bytes = n * sizeof(float);
    float h_a[n], h_b[n], h_c[n] = {};
    for (int i = 0; i < n; ++i) { h_a[i] = static_cast<float>(i); h_b[i] = 10.0f * i; }

    // 1. Allocate "device" buffers through void**
    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    CHECK(fake::Malloc(reinterpret_cast<void**>(&d_a), bytes));
    CHECK(fake::Malloc(reinterpret_cast<void**>(&d_b), bytes));
    CHECK(fake::Malloc(reinterpret_cast<void**>(&d_c), bytes));
    std::printf("d_a = %p, d_b = %p, d_c = %p\n", (void*)d_a, (void*)d_b, (void*)d_c);

    // 2. Copy inputs host -> device, run the "kernel", copy the result back
    CHECK(fake::Memcpy(d_a, h_a, bytes, fake::HostToDevice));
    CHECK(fake::Memcpy(d_b, h_b, bytes, fake::HostToDevice));
    fake::vec_add_kernel(d_a, d_b, d_c, n);
    CHECK(fake::Memcpy(h_c, d_c, bytes, fake::DeviceToHost));
    std::printf("h_c = ");
    for (float v : h_c) std::printf("%g ", v);
    std::printf("\n");

    // 3. Pointer arithmetic on device pointers: process only the second half
    fake::vec_add_kernel(d_a + n / 2, d_b + n / 2, d_c + n / 2, n / 2);

    // 4. Classic mistakes
    std::printf("Mistake A: wrong copy direction\n");
    CHECK(fake::Memcpy(h_c, d_c, bytes, fake::HostToDevice));
    std::printf("Mistake B: host pointer passed to the kernel\n");
    fake::vec_add_kernel(h_a, d_b, d_c, n);
    std::printf("Mistake C: running out of device memory\n");
    float* d_huge = nullptr;
    CHECK(fake::Malloc(reinterpret_cast<void**>(&d_huge), 2 << 20));
    return 0;
}
```

```bash
g++ -std=c++17 -Wall -Wextra -fsanitize=address,undefined -g fake_gpu.cpp -o fake_gpu && ./fake_gpu
```
```
d_a = 0x557f69cddf00, d_b = 0x557f69cde000, d_c = 0x557f69cde100
h_c = 0 11 22 33 44 55 66 77 
Mistake A: wrong copy direction
  fake::Memcpy(h_c, d_c, bytes, fake::HostToDevice) failed with error 1 (line 84)
Mistake B: host pointer passed to the kernel
  kernel error: illegal address (host pointer passed to kernel)
Mistake C: running out of device memory
  fake::Malloc(reinterpret_cast<void**>(&d_huge), 2 << 20) failed with error 2 (line 89)
```

Every concept from this chapter appears: `void**` output parameters, `void*` byte copies, `const` inputs, pointer comparison with `uintptr_t`, 256-byte alignment with a mask, pointer arithmetic (`d_a + n / 2`), and an error-checking macro. Notice the device addresses are exactly **0x100 = 256 bytes apart**: the alignment at work.

The real CUDA program has the **same structure**. Only the function names change: `cudaMalloc`, `cudaMemcpy`, `kernel<<<...>>>`, `cudaFree`.

---

## 5.16 CUDA Connection

### Host pointers vs device pointers

The single most important pointer fact in CUDA:

> A device pointer and a host pointer have the **same C++ type** (`float*`), but they point into **different memories**. The compiler can't tell them apart. You must.

```
        CPU (host)                                  GPU (device)
   ┌──────────────────────┐   PCIe / NVLink   ┌──────────────────────┐
   │ host RAM             │ ◄───────────────► │ device memory (HBM)  │
   │  h_a ──► [1 2 3 4]   │   cudaMemcpy      │  d_a ──► [1 2 3 4]   │
   └──────────────────────┘                   └──────────────────────┘
     host code may use *h_a                     kernels may use d_a[i]
     host code must NOT use *d_a                kernels must NOT use h_a[i]
```

| Mistake | What happens |
|---|---|
| Host code dereferences a device pointer (`d_a[0] = 1;`) | Segfault or garbage on the CPU |
| A kernel dereferences a host pointer | Kernel fails with "an illegal memory access was encountered" |
| Wrong `cudaMemcpy` direction | `cudaErrorInvalidValue`, or silently wrong data |
| Bytes vs elements: `cudaMemcpy(d, h, n, ...)` | Copies only `n` bytes (a quarter of a float array) |

Naming convention used almost everywhere: **`h_` prefix for host pointers, `d_` prefix for device pointers.**

> (Exceptions exist: **unified/managed memory** (`cudaMallocManaged`) and **mapped pinned memory** give pointers valid on both sides, and some newer systems let kernels access ordinary host memory. They come later. Learn the strict model first.)

With 64-bit **Unified Virtual Addressing (UVA)**, host and device allocations never share an address, so the runtime can tell them apart. `cudaPointerGetAttributes` reports which memory a pointer belongs to, and `cudaMemcpyDefault` infers the copy direction. That's exactly what our `is_device_ptr` simulated.

### Chapter 5 ↔ CUDA map

| Chapter 5 concept | CUDA usage |
|---|---|
| `T**` output parameter | `cudaMalloc(&d_ptr, bytes)`, `cudaMallocHost(&h_ptr, bytes)` |
| `void*` + byte counts | `cudaMemcpy(dst, src, bytes, kind)`, `cudaMemset(ptr, 0, bytes)` (bytes, like `memset`!) |
| Pointer + size | Every kernel signature: `kernel(const float* in, float* out, int n)` |
| Pointer arithmetic | `kernel<<<g, b>>>(d_a + offset, ...)` processes a sub-range. Address math on the host is fine. Just don't dereference. |
| Byte offsets via `char*` | Carving one `extern __shared__` buffer into several arrays |
| `const T*` | Read-only kernel inputs |
| `__restrict__` | `const float* __restrict__ in` lets nvcc use the read-only data cache (also reachable explicitly with `__ldg(&in[i])`) |
| Alignment | `cudaMalloc` is ≥256-byte aligned. `float4`/`int4` loads need 16-byte alignment: `reinterpret_cast<const float4*>(in)[i]`. |
| Pointer to struct, `->` | Arrays of structs on the device. Structs of pointers passed by value (SoA, Chapter 8). |
| `nullptr` | Optional kernel inputs, freed pointers (`cudaFree(nullptr)` is a no-op) |
| ASan | `compute-sanitizer` for kernels |
| `uintptr_t` checks | Alignment assertions before vectorized loads |

A taste of real CUDA host code. Read it and notice that you already understand every pointer operation in it:

```cpp
const int n = 1 << 20;
const size_t bytes = n * sizeof(float);

float* h_a = static_cast<float*>(malloc(bytes));         // host pointer
float* d_a = nullptr;                                    // device pointer (same type!)
cudaMalloc(&d_a, bytes);                                 // T** output parameter

cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);     // void* + bytes + direction
scale<<<(n + 255) / 256, 256>>>(d_a, 2.0f, n);           // pointer passed by value
scale<<<(n/2 + 255) / 256, 256>>>(d_a + n/2, 0.5f, n/2); // pointer arithmetic: second half only
cudaMemcpy(h_a, d_a, bytes, cudaMemcpyDeviceToHost);

cudaFree(d_a);
free(h_a);
```

---

## Hands-On Labs

```bash
mkdir -p ~/cpp-for-cuda/ch05 && cd ~/cpp-for-cuda/ch05
```

Compile **every** lab with `-std=c++17 -Wall -Wextra -g -fsanitize=address,undefined` unless told otherwise.

### Lab 1 — Pointer Fundamentals

1. Run `basics.cpp`. Draw the memory diagram (names, addresses, values) on paper for the state after each `printf`.
2. Add a `double d = 3.5;` and a `double* pd = &d;`. Print `sizeof(pd)`. Is it different from `sizeof(p)`? Why not?
3. Write `void swap_ptrs(int** a, int** b)` that swaps **which variables two pointers point to** (not the values). Test that after the swap, `*p1` and `*p2` are exchanged but `x` and `y` are unchanged.
4. Declare `int* a, b;` and print `sizeof(a)` and `sizeof(b)`. Explain the result.

### Lab 2 — Pointer Arithmetic and Arrays

1. Run `arith.cpp` and `index_equiv.cpp`.
2. Write these functions **using only pointers** (no `[]` indexing):
   - `float sum(const float* begin, const float* end)`, which loops until `begin == end`
   - `const float* find_max(const float* begin, const float* end)`, which returns a pointer to the largest element
   - `void reverse(float* begin, float* end)`, which swaps from both ends toward the middle
3. Call `sum(a + 2, a + 7)` on a 10-element array. Which elements are summed?
4. Use `find_max` and pointer subtraction to print the **index** of the maximum.
5. Make one deliberate off-by-one error (`end + 1`) and read the ASan report.

### Lab 3 — Byte-Level Tools

1. Run `voidptr.cpp`.
2. Add `void my_memmove(void* dst, const void* src, size_t bytes)` that works correctly even when the regions **overlap**. (Hint: if `dst > src`, copy backwards. Compare addresses as `unsigned char*`.) Test it by shifting an array left and right by 2 elements within itself.
3. Write `void hexdump(const void* p, size_t bytes)` that prints each byte in hex, 16 per line. Use it on an `int` array, a `float` array and a `struct { char c; int i; double d; }`. Can you spot the float bit patterns from Chapter 2 and the padding bytes in the struct (Chapter 8 preview)?
4. Write `void fill_float(float* p, size_t n, float v)` and explain why `memset` can't do this for `v = 1.0f`.

### Lab 4 — `cudaMalloc`-Style Allocation

1. Run `ptr_to_ptr.cpp`. Explain in one sentence why `alloc_wrong` leaks memory.
2. Write a tiny tracking allocator:
   ```cpp
   int  tracked_malloc(void** p, size_t bytes);   // like cudaMalloc
   int  tracked_free(void* p);                    // like cudaFree
   void report_leaks();                           // prints any block never freed
   ```
   Keep a fixed array of up to 64 `{void* ptr; size_t bytes;}` records. Return error codes for: size 0, table full, freeing a pointer you never allocated, and double free.
3. Use it to allocate three buffers, free two, and call `report_leaks()`.
4. Rewrite the calls using a template wrapper so callers don't need the cast:
   ```cpp
   template <typename T>
   int tracked_malloc(T** p, size_t bytes) { return tracked_malloc(reinterpret_cast<void**>(p), bytes); }
   ```
   (This is how the CUDA runtime's C++ overload of `cudaMalloc` works. Templates are explained in Chapter 16.)

### Lab 5 — `const` Correctness

Add `const` everywhere it belongs, without changing behavior. Then make sure that trying to modify a read-only argument inside each function causes a compile error:

```cpp
float dot(float* a, float* b, int n);
void  scale(float* data, int n, float factor);
void  copy(float* dst, float* src, int n);
int   count_if_greater(float* data, int n, float threshold);
char* find_char(char* str, char c);      // hint: what should the return type be if str is const?
```

Bonus: write a two-overload version of `find_char` (one for `const char*`, one for `char*`), like `std::strchr` in C++.

### Lab 6 — Aliasing and `__restrict__`

1. Run `aliasing.cpp` and `restrict_lie.cpp` at `-O0` and `-O2` (**without** sanitizers for this lab).
2. Put both versions of `saxpy` (plain and `__restrict__`) in `restrict.cpp`. Compile with `-O3 -fopt-info-vec-optimized`. Which loop is "versioned for possible aliasing"?
3. Write `void blur3(const float* in, float* out, int n)` where `out[i] = (in[i-1] + in[i] + in[i+1]) / 3` for interior points. Call it with **separate** buffers, and then **in place** (`blur3(a, a, n)`). Are the results the same? Should this function be marked `__restrict__`? Write a comment explaining the contract.

### Lab 7 — Alignment and Vectorized Copies

1. Run `alignment.cpp`.
2. Write `void copy_vec4(float* dst, const float* src, size_t n)` that:
   - asserts both pointers are 16-byte aligned (`assert` + `uintptr_t`)
   - copies `n / 4` `Float4` chunks
   - copies the remaining `n % 4` floats one by one (the "tail")
3. Write `copy_any(float* dst, const float* src, size_t n)` that works for **unaligned** pointers too. Copy single floats until `src` is 16-byte aligned (the "head"), then use `copy_vec4`, then handle the tail. (Assume `dst` and `src` have the same misalignment.)
4. Test with offsets 0, 1, 2, 3 into an aligned buffer and lengths 0, 1, 3, 4, 17, 1000. Verify each result against a simple loop.

### Lab 8 — The Fake GPU

1. Type in `fake_gpu.cpp` and run it with ASan + UBSan.
2. Add `Error Free(void* dev_ptr)`. A bump allocator can't really free, so just validate that the pointer is a device pointer and return `ErrorInvalidValue` otherwise.
3. Add `Error Memset(void* dev_ptr, int value, size_t bytes)` with the same byte semantics as `cudaMemset`. Show that `Memset(d_a, 1, bytes)` doesn't produce `1.0f`.
4. Add a `scale_kernel(float* data, float factor, int n)` and run a full pipeline: H2D copy → `scale_kernel` on the second half only (pointer arithmetic) → D2H copy → verify on the host.
5. Add a **bytes vs elements** mistake on purpose: `Memcpy(d_a, h_a, n, HostToDevice)` with `n` elements instead of bytes. Which values arrive wrong? Why is this bug silent?

---

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| `int* a, b;` | `b` isn't a pointer | One declaration per line |
| Uninitialized pointer | Random crashes or corruption | Always initialize, `= nullptr` |
| Dereferencing `nullptr` | Segfault | Check first |
| `sizeof(ptr)` to get an array size | Always 8 | Pass the size explicitly |
| Changing the caller's pointer through `T*` | Change doesn't stick, leak | Pass `T**` (or `T*&`) |
| `memset(ptr, 1, ...)` to fill ints/floats | Values like 16843009 | Loop, `std::fill`, or a kernel |
| Element count instead of byte count | Partial copies | `n * sizeof(T)` |
| Returning the address of a local | Dangling pointer | Return by value or heap-allocate |
| Use-after-free, double free | Corruption, crashes | `p = nullptr` after free, RAII (Ch 12) |
| `__restrict__` on overlapping buffers | Wrong results only at `-O2` | Promise only what's true |
| Casting `float*` to `float4*` at an unaligned address | Misaligned access error | Check alignment, handle head/tail |
| Dereferencing a device pointer on the host (CUDA) | Segfault | `h_` / `d_` naming, copy first |

---

## Exercises

**Easy**
1. What does this print, and why? `int a[] = {5, 6, 7}; int* p = a + 1; std::printf("%d %d %d", *p, p[-1], *(p + 1));`
2. Write `void zero(float* p, size_t n)` three ways: with `[]`, with pointer increment, and with `memset`. Why is `memset` safe here?
3. Given `double* p` holding address `0x1000`, what are `p + 3` and `(char*)p + 3`?

**Medium**
4. Write `int* partition(int* begin, int* end, int pivot)` that moves all elements `< pivot` to the front and returns a pointer to the first element `>= pivot`. Use only pointers.
5. Write `void split_buffer(float* base, size_t total, size_t n_a, float** a, float** b)` that carves one allocation into two arrays `a` (`n_a` floats) and `b` (the rest), with `b` rounded up to a 16-byte boundary. Return the sub-pointers through `float**`. (This is how CUDA programs carve shared memory.)
6. Explain the difference between `const float** p`, `float* const* p` and `float** const p`. Write a line that compiles for one and fails for another.

**Challenging**
7. Implement a **strided view**: `float get(const float* base, size_t stride_bytes, size_t i)` reads element `i` where consecutive elements are `stride_bytes` apart (go through `const char*`). Use it to read the `y` field of every `Particle` in an array (`stride = sizeof(Particle)`, `base = &ps[0].y`). This is how GPU libraries describe interleaved data.
8. Extend the fake GPU with a **real free list**: `Free` marks blocks as reusable, and `Malloc` reuses the first free block big enough (first-fit). Keep 256-byte alignment. Write a test that allocates, frees and reallocates in a pattern that would fail with the bump allocator.

---

## Quiz

1. What is the value of a pointer? What is its size on a 64-bit system?
2. If `int* p` holds `0x1000`, what does `p + 2` hold?
3. Why is `a[i]` equivalent to `*(a + i)`?
4. What does `sizeof(arr)` give for an array parameter `float arr[]` in a function, and why?
5. Can you dereference a one-past-the-end pointer? Can you compute it?
6. Why can't you dereference a `void*`?
7. What does `memset(int_array, 1, sizeof(int_array))` set each `int` to?
8. Why does `cudaMalloc` take a `void**`?
9. Explain `const float* p` vs `float* const p`.
10. What does `__restrict__` promise? What happens if the promise is false?
11. How do you check whether a pointer is 16-byte aligned?
12. Read aloud: `int (*p)[8]`. What does `p + 1` advance by?
13. Name four bugs AddressSanitizer can detect.
14. Host and device pointers have the same type. How do you keep them apart, and what happens if you mix them up?
15. Why is `cudaMemcpy(d_a, h_a, n, cudaMemcpyHostToDevice)` (with `n` = element count of a float array) a bug?

<details>
<summary><b>Answers</b></summary>

1. An address in memory. 8 bytes.
2. `0x1008` (2 × `sizeof(int)` = 8 bytes further).
3. The language defines the subscript operator as `*(a + i)`. An array name decays to a pointer to its first element.
4. 8 (the size of a pointer). Array parameters are adjusted to pointers, so the function only receives an address.
5. No. Yes, you may compute and compare it (it's the standard end marker).
6. The compiler doesn't know what type is stored there, so it doesn't know how many bytes to read or how to interpret them.
7. `0x01010101` = 16,843,009, because `memset` sets every byte.
8. It needs to return both an error code (the return value) and the new pointer, so the pointer comes back through an output parameter. `void` because it doesn't know your element type, and the extra `*` because it must modify your pointer variable.
9. `const float* p`: the floats are read-only, but `p` can be re-pointed. `float* const p`: the floats can be changed, but `p` is fixed.
10. That, during the pointer's lifetime, the memory it accesses isn't accessed through any other pointer (no overlap). If false: undefined behavior, typically wrong results in optimized builds.
11. `reinterpret_cast<std::uintptr_t>(p) % 16 == 0` (or `& 15` == 0).
12. "p is a pointer to an array of 8 ints." `p + 1` advances by `8 * sizeof(int)` = 32 bytes.
13. Heap buffer overflow, use-after-free, double free, stack buffer overflow, use-after-return/scope, memory leaks (any four).
14. By convention (`h_`/`d_` prefixes) and discipline. Host code dereferencing a device pointer crashes or reads garbage. A kernel dereferencing a host pointer triggers an illegal memory access error.
15. `cudaMemcpy` counts **bytes**. It copies only `n` bytes = `n / 4` floats, and the rest of the device array keeps stale data. It should be `n * sizeof(float)`.

</details>

---

## Cheat Sheet

```cpp
// ── Basics ───────────────────────────────────────────────────
int x = 5;
int* p = &x;        // address-of
*p = 7;             // dereference
int* q = nullptr;   // points to nothing (always initialize)
if (q) { ... }      // null check

// ── Arithmetic (in elements) ────────────────────────────────
p + k               // k * sizeof(*p) bytes further
p[i] == *(p + i)
q - p               // ptrdiff_t: number of elements
a + n               // one past the end: compare, never dereference
(char*)p + bytes    // byte offsets

// ── Arrays ──────────────────────────────────────────────────
void f(float* data, size_t n);      // always pass the size
sizeof(arr) / sizeof(arr[0])        // only works where arr is a real array

// ── void* and bytes ─────────────────────────────────────────
void* v = p;                        // implicit
float* f = static_cast<float*>(v);  // explicit back
memcpy(dst, src, n * sizeof(T));    // dst first, BYTES
memset(p, 0, bytes);                // only 0 is safe for every type

// ── Changing the caller's pointer ───────────────────────────
int my_malloc(void** out, size_t bytes) { *out = malloc(bytes); ... }
float* d = nullptr;  my_malloc((void**)&d, bytes);   // like cudaMalloc

// ── const ───────────────────────────────────────────────────
const T* p;         // read-only data
T* const p;         // fixed pointer
const T* const p;   // both
// read right to left; const applies to its left

// ── Aliasing ────────────────────────────────────────────────
void k(const float* __restrict__ in, float* __restrict__ out, int n);  // promise: no overlap

// ── Alignment ───────────────────────────────────────────────
alignof(T)
reinterpret_cast<std::uintptr_t>(p) % 16 == 0
std::aligned_alloc(256, bytes)      // bytes must be a multiple of 256

// ── Declarations (right-left rule) ──────────────────────────
int* a[3];          // array of 3 pointers
int (*r)[4];        // pointer to array of 4 ints
float (*fp)(int);   // pointer to function

// ── Debugging ───────────────────────────────────────────────
// g++ -g -O0 -fsanitize=address,undefined -fno-omit-frame-pointer
```

| CUDA | Chapter 5 concept |
|---|---|
| `float* d_a; cudaMalloc(&d_a, bytes);` | `T**` output parameter |
| `cudaMemcpy(dst, src, bytes, kind)` | `void*` + byte count + direction |
| `cudaMemset(d, 0, bytes)` | Byte-wise, like `memset` |
| `kernel<<<g,b>>>(d_a + off, n - off)` | Pointer arithmetic on device pointers |
| `const float* __restrict__ in` | Read-only, no aliasing → read-only cache |
| `reinterpret_cast<const float4*>(in)` | 16-byte vector loads (alignment!) |
| `h_` / `d_` prefixes | Keep host and device pointers apart |
| `compute-sanitizer ./app` | ASan for kernels |

---

**Next:** Chapter 6 — Arrays, Memory Layout and Multidimensional Indexing ⭐
