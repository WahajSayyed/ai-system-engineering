# Chapter 7: Dynamic Memory and Memory Safety ⭐

> **Part 1 — Foundations** · Prerequisites: Chapters 1–6 · Estimated time: 6–8 hours
> Every CUDA program allocates memory twice (on the host and on the device), copies between the two, and must free everything exactly once. This chapter builds those habits on the CPU, where the tools that catch mistakes are excellent.

---

## Learning Objectives

By the end of this chapter you will be able to:

1. Describe the memory regions of a running program: code, data, BSS, heap and stack
2. Choose between stack and heap storage, and explain the trade-offs
3. Use `malloc`, `calloc`, `realloc` and `free` correctly, including failure handling
4. Use `new`/`delete` and `new[]`/`delete[]`, and explain how they differ from `malloc`/`free`
5. Use `memcpy`, `memmove` and `memset` correctly (bytes, direction, overlap)
6. Recognize and fix every common memory bug: leaks, double free, use-after-free, overflows, uninitialized reads, mismatched deallocation, invalid free
7. Explain **undefined behavior**, and why "it worked" proves nothing
8. Catch memory bugs with AddressSanitizer, LeakSanitizer, UBSan and Valgrind
9. Measure the cost of allocation, and explain why you should allocate once and reuse
10. Write the full **allocate → copy → compute → copy back → verify → free** pipeline that every CUDA program follows

---

## 7.1 The Memory Map of a Running Program

When your program runs, the operating system gives it a **virtual address space** divided into regions:

```cpp
// regions.cpp
#include <cstdio>
#include <cstdlib>

int g_initialized = 42;          // data segment
int g_zeroed;                    // bss segment (zero-initialized)
const char* g_text = "hello";    // the string literal lives in read-only data

void some_function() {}

int main() {
    int local = 1;                                   // stack
    static int s_local = 2;                          // data segment (static lifetime)
    int* heap = static_cast<int*>(std::malloc(sizeof(int)));   // heap

    std::printf("code   (function)       %p\n", reinterpret_cast<void*>(&some_function));
    std::printf("rodata (string literal) %p\n", static_cast<const void*>(g_text));
    std::printf("data   (global init)    %p\n", static_cast<void*>(&g_initialized));
    std::printf("data   (static local)   %p\n", static_cast<void*>(&s_local));
    std::printf("bss    (global zero)    %p\n", static_cast<void*>(&g_zeroed));
    std::printf("heap   (malloc)         %p\n", static_cast<void*>(heap));
    std::printf("stack  (local)          %p\n", static_cast<void*>(&local));
    std::free(heap);
    return 0;
}
```

```
code   (function)       0x55f5d52d81a9
rodata (string literal) 0x55f5d52d9004
data   (global init)    0x55f5d52db010
data   (static local)   0x55f5d52db014
bss    (global zero)    0x55f5d52db024
heap   (malloc)         0x55f6037432a0
stack  (local)          0x7ffc7e66f09c
```

```
 high addresses  0x7ffc...  ┌──────────────────────┐
                            │ STACK                │ locals, parameters, return addresses
                            │   ↓ grows downward   │ automatic lifetime, ~8 MB limit
                            ├──────────────────────┤
                            │        (free)        │
                            ├──────────────────────┤
                            │   ↑ grows upward     │
                            │ HEAP                 │ malloc / new: you control the lifetime
                 0x55f6...  ├──────────────────────┤ can be gigabytes
                            │ BSS                  │ zero-initialized globals and statics
                            │ DATA                 │ initialized globals and statics
                            │ RODATA               │ string literals, constants (read-only)
 low addresses   0x55f5...  │ TEXT (code)          │ machine instructions (read-only)
                            └──────────────────────┘
```

| Region | What lives there | Lifetime | Size |
|---|---|---|---|
| **Text** | Compiled code | Whole program | Fixed |
| **Rodata** | String literals, `const` globals | Whole program | Fixed. **Writing to it crashes.** |
| **Data / BSS** | Globals, `static` variables | Whole program | Fixed at compile time |
| **Heap** | `malloc`, `new`, `std::vector` storage | **Until you free it** | Up to available RAM |
| **Stack** | Local variables, function frames | **Until the function returns** | Small (8 MB on Linux by default) |

The addresses confirm the picture: code, constants and globals are close together near the bottom, the heap sits just above them, and the stack is far away at the top.

---

## 7.2 Stack vs Heap

| | Stack | Heap |
|---|---|---|
| Allocate | Automatic (declare a variable) | Explicit (`malloc`, `new`) |
| Free | Automatic (function returns) | **Explicit** (`free`, `delete`), or RAII (Chapter 12) |
| Speed | Essentially free (move the stack pointer) | A function call into the allocator |
| Size | Small, fixed (~8 MB) | Large (GBs) |
| Size known at | Compile time (normally) | Runtime |
| Typical bugs | Stack overflow, returning a pointer to a local | Leaks, double free, use-after-free |

**Use the stack** for small, fixed-size, short-lived data: counters, small structs, small fixed arrays.
**Use the heap** for large data, sizes known only at runtime, and data that must outlive the function that created it, like every big array you'll send to a GPU.

```cpp
void f(int n) {
    float small[16];                    // stack: fine
    float big[10'000'000];              // stack: 40 MB → stack overflow (Chapter 4)
    std::vector<float> v(n);            // heap (managed by vector): fine for any n
    float* p = static_cast<float*>(std::malloc(n * sizeof(float)));   // heap: you must free it
    std::free(p);
}
```

---

## 7.3 C-Style Allocation: `malloc`, `calloc`, `realloc`, `free`

```cpp
#include <cstdlib>
void* std::malloc(size_t bytes);                    // uninitialized bytes
void* std::calloc(size_t count, size_t elem_size);  // zero-filled
void* std::realloc(void* p, size_t new_bytes);      // resize, may move
void  std::free(void* p);                           // release (free(nullptr) is a no-op)
```

```cpp
// c_alloc.cpp
#include <cstdio>
#include <cstdlib>

int main() {
    const std::size_t n = 5;

    // malloc: uninitialized bytes
    float* a = static_cast<float*>(std::malloc(n * sizeof(float)));
    if (a == nullptr) { std::fprintf(stderr, "malloc failed\n"); return 1; }

    // calloc: count and element size, memory is zeroed
    int* counts = static_cast<int*>(std::calloc(n, sizeof(int)));
    if (counts == nullptr) { std::free(a); return 1; }
    std::printf("calloc'd counts: %d %d %d %d %d\n", counts[0], counts[1], counts[2], counts[3], counts[4]);

    for (std::size_t i = 0; i < n; ++i) a[i] = static_cast<float>(i);

    // realloc: grow to 10 elements; old contents are kept, the block may MOVE
    float* old_address = a;
    float* bigger = static_cast<float*>(std::realloc(a, 10 * sizeof(float)));
    if (bigger == nullptr) { std::free(a); std::free(counts); return 1; }   // a is still valid on failure
    a = bigger;
    std::printf("realloc: moved? %s, a[4] = %g\n", (a != old_address) ? "yes" : "no", a[4]);

    std::free(a);
    std::free(counts);
    std::free(nullptr);           // freeing nullptr is a safe no-op
    std::printf("done\n");
    return 0;
}
```

```
calloc'd counts: 0 0 0 0 0
realloc: moved? yes, a[4] = 4
done
```

Rules:
1. **Sizes are in bytes.** Always write `n * sizeof(T)`.
2. **Check for `nullptr`.** Allocation can fail.
3. **`malloc` memory is uninitialized.** Its contents are garbage until you write them. Use `calloc` if you need zeros.
4. **`realloc` may move the block.** Every old pointer into it becomes dangling. Never write `p = realloc(p, ...)`: if it fails it returns `nullptr`, and you've lost your only pointer to the old block (a leak). Use a temporary, as above.
5. Every `malloc`/`calloc`/`realloc` needs **exactly one** matching `free`.

### Building a growable buffer with `realloc`

Here is the core idea behind `std::vector`: keep a **capacity** larger than the **size**, and grow geometrically:

```cpp
// growbuf.cpp
#include <cstdio>
#include <cstdlib>

// A minimal growable float buffer: the core idea behind std::vector
struct FloatBuffer {
    float* data = nullptr;
    std::size_t size = 0;       // elements in use
    std::size_t capacity = 0;   // elements allocated
};

bool push_back(FloatBuffer* b, float value) {
    if (b->size == b->capacity) {
        std::size_t new_cap = (b->capacity == 0) ? 4 : b->capacity * 2;     // geometric growth
        float* p = static_cast<float*>(std::realloc(b->data, new_cap * sizeof(float)));
        if (!p) return false;                                               // old block still valid
        std::printf("  grow: %zu -> %zu elements%s\n", b->capacity, new_cap,
                    (p != b->data && b->data) ? " (block moved)" : "");
        b->data = p;
        b->capacity = new_cap;
    }
    b->data[b->size++] = value;
    return true;
}

void destroy(FloatBuffer* b) {
    std::free(b->data);
    b->data = nullptr;
    b->size = b->capacity = 0;
}

int main() {
    FloatBuffer buf;
    for (int i = 0; i < 100; ++i) push_back(&buf, static_cast<float>(i));
    std::printf("size = %zu, capacity = %zu, data[99] = %g\n", buf.size, buf.capacity, buf.data[99]);
    destroy(&buf);
    return 0;
}
```

```
  grow: 0 -> 4 elements
  grow: 4 -> 8 elements (block moved)
  grow: 8 -> 16 elements (block moved)
  grow: 16 -> 32 elements (block moved)
  grow: 32 -> 64 elements (block moved)
  grow: 64 -> 128 elements (block moved)
size = 100, capacity = 128, data[99] = 99
```

100 insertions needed only **6 allocations**, thanks to doubling. And the block **moved** almost every time, which is why pointers into a `std::vector` become invalid when it grows.

---

## 7.4 C++ Allocation: `new` and `delete`

`new` does two things: **allocate** memory and **construct** the object. `delete` does the reverse: **destruct**, then **free**.

```cpp
// new_delete.cpp
#include <cstdio>
#include <new>

struct Sensor {
    int id;
    Sensor()  : id(0) { std::printf("  Sensor() constructor\n"); }
    ~Sensor()         { std::printf("  ~Sensor() destructor\n"); }
};

int main() {
    std::printf("new / delete (one object):\n");
    Sensor* s = new Sensor;          // allocates AND constructs
    delete s;                        // destructs AND frees

    std::printf("new[] / delete[] (array of 3):\n");
    Sensor* arr = new Sensor[3];     // 3 constructor calls
    delete[] arr;                    // 3 destructor calls: must use delete[]

    std::printf("plain types:\n");
    float* f = new float[4]{1.0f, 2.0f};    // {} initializes: {1, 2, 0, 0}
    std::printf("  f = %g %g %g %g\n", f[0], f[1], f[2], f[3]);
    delete[] f;

    std::printf("allocation failure:\n");
    try {
        std::size_t huge = static_cast<std::size_t>(1) << 62;   // 4 exabytes
        char* p = new char[huge];
        delete[] p;
    } catch (const std::bad_alloc& e) {
        std::printf("  new threw std::bad_alloc: %s\n", e.what());
    }
    char* q = new (std::nothrow) char[static_cast<std::size_t>(1) << 62];
    std::printf("  new(std::nothrow) returned %p\n", static_cast<void*>(q));
    return 0;
}
```

```
new / delete (one object):
  Sensor() constructor
  ~Sensor() destructor
new[] / delete[] (array of 3):
  Sensor() constructor
  Sensor() constructor
  Sensor() constructor
  ~Sensor() destructor
  ~Sensor() destructor
  ~Sensor() destructor
plain types:
  f = 1 2 0 0
allocation failure:
  new threw std::bad_alloc: std::bad_alloc
  new(std::nothrow) returned (nil)
```

(Constructors and destructors are covered in Chapter 11. For now: they're functions that run automatically when an object is created and destroyed.)

### `malloc`/`free` vs `new`/`delete`

| | `malloc` / `free` | `new` / `delete` |
|---|---|---|
| Size | Bytes: `malloc(n * sizeof(T))` | Element count: `new T[n]` |
| Returns | `void*` (needs a cast) | `T*` (typed) |
| Runs constructors and destructors? | **No** | Yes |
| On failure | Returns `nullptr` | **Throws** `std::bad_alloc` (or returns `nullptr` with `std::nothrow`) |
| Resize | `realloc` | No equivalent (allocate new, copy, delete old) |
| Pairing | `malloc` ↔ `free` | `new` ↔ `delete`, `new[]` ↔ `delete[]` |

> ⚠️ **Never mix them.** `free` on `new` memory, `delete` on `malloc` memory, or `delete` on `new[]` memory are all undefined behavior. ASan reports them as **alloc-dealloc-mismatch** (section 7.7).

> 💡 **Modern C++ advice:** you'll rarely write `new`/`delete` yourself. Use `std::vector` for arrays, and smart pointers (Chapter 14) or RAII classes (Chapter 12) for everything else. You still need to understand raw allocation, because CUDA's API (`cudaMalloc`/`cudaFree`) is a raw C-style API, and you'll wrap it yourself in Chapter 12.

---

## 7.5 Copying and Filling Memory

```cpp
#include <cstring>
void* std::memcpy (void* dst, const void* src, size_t bytes);   // regions must NOT overlap
void* std::memmove(void* dst, const void* src, size_t bytes);   // overlap allowed
void* std::memset (void* dst, int byte_value, size_t bytes);    // sets every BYTE
```

Recap from Chapter 5:
- **Destination first**, count in **bytes**.
- `memset` sets **bytes**: only `0` is safe for every type.
- `memcpy` with **overlapping** regions is undefined behavior. Use `memmove`. ASan catches the mistake:

```
ERROR: AddressSanitizer: memcpy-param-overlap: memory ranges [0x7fa64e000042,0x7fa64e00004a) and [0x7fa64e000040, 0x7fa64e000048) overlap
```

> 🎯 `cudaMemcpy(dst, src, bytes, kind)` and `cudaMemset(ptr, byte, bytes)` follow exactly the same conventions.

---

## 7.6 Ownership and Lifetime

Every heap allocation needs an **owner**: the piece of code responsible for freeing it. Most memory bugs are really **ownership bugs**:

| Ownership mistake | Bug |
|---|---|
| Nobody frees it | **Leak** |
| Two parts of the code both free it | **Double free** |
| One part frees it while another still uses it | **Use-after-free** |

Rules that prevent these in C-style code:
1. **Whoever allocates, frees**, unless ownership is explicitly handed over (and documented).
2. **Pair allocation and freeing visibly**: allocate at the top of a function, free at the bottom.
3. **One exit path for cleanup**: if a function can fail halfway, all paths must free what was allocated so far (section 7.10).
4. **Initialize pointers to `nullptr`, and reset them to `nullptr` after freeing.** Then `free(p)` twice is harmless, and use-after-free becomes a null dereference (a loud crash, not silent corruption).

Chapters 12–14 automate all of this with **RAII**: an object owns the memory, and its destructor frees it, so you can't forget. Writing it by hand once first is how you appreciate why that matters.

---

## 7.7 The Memory Bug Catalog

Chapter 5 showed four bugs (use-after-free, heap overflow, double free, dangling stack pointer). Here are six more, all caught by ASan:

```cpp
// bug_zoo.cpp
#include <cstdio>
#include <cstdlib>
#include <cstring>

float g_table[4];

void leak()               { float* p = new float[100]; p[0] = 1.0f; }               // never freed
void mismatch()           { float* p = new float[4]; delete p; }                    // new[] with delete
void stack_overflow_buf() { int a[4] = {}; volatile int i = 4; a[i] = 1; }          // writes a[4]
void global_overflow()    { volatile int i = 4; g_table[i] = 1.0f; }                // writes g_table[4]
void overlap_memcpy()     { char s[16] = "abcdefghijklmno"; volatile std::size_t n = 8; std::memcpy(s + 2, s, n); }   // overlap
void invalid_free()       { float x = 0; float* p = &x; std::free(p); }             // not from malloc

int main(int argc, char** argv) {
    int which = (argc > 1) ? std::atoi(argv[1]) : 0;
    switch (which) {
        case 1: leak(); break;
        case 2: mismatch(); break;
        case 3: stack_overflow_buf(); break;
        case 4: global_overflow(); break;
        case 5: overlap_memcpy(); break;
        case 6: invalid_free(); break;
        default: std::printf("usage: ./bug_zoo 1..6\n");
    }
    return 0;
}
```

(`volatile` stops the compiler from detecting the bug at compile time or optimizing it away, so the runtime tool gets to see it.)

```bash
g++ -std=c++17 -g -O0 -fsanitize=address -fno-omit-frame-pointer bug_zoo.cpp -o bug_zoo
for i in 1 2 3 4 5 6; do ./bug_zoo $i; done
```

ASan's reports (trimmed to the key lines):

```
=== 1  (leak)
ERROR: LeakSanitizer: detected memory leaks
Direct leak of 400 byte(s) in 1 object(s) allocated from:
    #1 in leak() bug_zoo.cpp:7
SUMMARY: AddressSanitizer: 400 byte(s) leaked in 1 allocation(s).

=== 2  (mismatch)
ERROR: AddressSanitizer: alloc-dealloc-mismatch (operator new [] vs operator delete)
    #1 in mismatch() bug_zoo.cpp:8

=== 3  (stack overflow)
ERROR: AddressSanitizer: stack-buffer-overflow on address 0x7f667ae00050
    #0 in stack_overflow_buf() bug_zoo.cpp:9

=== 4  (global overflow)
ERROR: AddressSanitizer: global-buffer-overflow on address 0x55b4048600f0
    #0 in global_overflow() bug_zoo.cpp:10
0x55b4048600f0 is located 0 bytes after global variable 'g_table' defined in 'bug_zoo.cpp:5:7' of size 16

=== 5  (overlapping memcpy)
ERROR: AddressSanitizer: memcpy-param-overlap: memory ranges [...42,...4a) and [...40, ...48) overlap
    #1 in overlap_memcpy() bug_zoo.cpp:11

=== 6  (invalid free)
ERROR: AddressSanitizer: attempting free on address which was not malloc()-ed
    #1 in invalid_free() bug_zoo.cpp:12
Address ... is located in stack of thread T0
```

The compiler also caught bug 6 at compile time:
```
warning: 'void free(void*)' called on unallocated object 'x' [-Wfree-nonheap-object]
```

### The complete catalog

| Bug | What happens | Detected by |
|---|---|---|
| **Memory leak** | Memory is never freed. The program's memory use grows until it runs out. | LSan (part of ASan), Valgrind |
| **Double free** | Allocator data structures are corrupted, causing crashes later | ASan, Valgrind |
| **Use-after-free** | Reads garbage or corrupts whatever reused the block | ASan, Valgrind |
| **Heap buffer overflow** | Corrupts neighboring heap blocks | ASan, Valgrind (partly) |
| **Stack buffer overflow** | Corrupts other locals and return addresses (a security hole) | ASan |
| **Global buffer overflow** | Corrupts other globals | ASan |
| **Uninitialized read** | Results depend on garbage | **Valgrind**, MSan (Clang). **Not ASan.** |
| **alloc-dealloc mismatch** | `delete` on `new[]`, `free` on `new`, ... | ASan |
| **Invalid free** | Freeing a stack, global or offset pointer | ASan, compiler warning |
| **memcpy overlap** | Unpredictable copy result | ASan, Valgrind |
| **Dangling stack pointer** | Using a dead function's local | Compiler warning, ASan (`detect_stack_use_after_return`) |

### Uninitialized reads need a different tool

```cpp
// uninit.cpp
#include <cstdio>
#include <cstdlib>

int main() {
    float* data = static_cast<float*>(std::malloc(4 * sizeof(float)));
    data[0] = 1.0f; data[1] = 2.0f; data[2] = 3.0f;        // data[3] is never written
    float sum = 0.0f;
    for (int i = 0; i < 4; ++i) sum += data[i];
    if (sum > 6.0f) std::printf("big sum: %g\n", sum);      // decision depends on garbage
    else            std::printf("small sum: %g\n", sum);
    std::free(data);
    return 0;
}
```

```
normal build:  small sum: 6
ASan build:    small sum: 5.62745        ← same program, different answer, and no ASan error!
```

`data[3]` happened to be `0` in the normal build. ASan's allocator fills new memory with a garbage pattern, so the result changed, but **ASan doesn't report uninitialized reads**. Valgrind does:

```bash
valgrind --track-origins=yes ./uninit
```
```
Conditional jump or move depends on uninitialised value(s)
   at 0x109229: main (uninit.cpp:9)
 Uninitialised value was created by a heap allocation
   at 0x4846828: malloc (in /usr/libexec/valgrind/vgpreload_memcheck-amd64-linux.so)
   by 0x10919E: main (uninit.cpp:5)
```

It points to the line where the garbage **affected a decision** (line 9) and the line where the memory **came from** (line 5).

---

## 7.8 Undefined Behavior: "It Worked" Proves Nothing

**Undefined behavior (UB)** means the C++ standard places **no requirements** on what happens. The program may crash, give wrong results, give right results, or behave differently tomorrow, on another compiler, or at another optimization level.

```cpp
// it_worked.cpp
#include <cstdio>
#include <cstdlib>

int main() {
    float* p = static_cast<float*>(std::malloc(4 * sizeof(float)));
    for (int i = 0; i < 4; ++i) p[i] = 1.0f;
    p[5] = 42.0f;                                     // out of bounds write: no crash
    std::printf("p[5] = %g   (looks fine!)\n", p[5]);  // out of bounds read: no crash
    std::free(p);
    std::printf("program finished normally\n");
    return 0;
}
```

```
p[5] = 42   (looks fine!)
program finished normally
exit 0
```

It "works". It printed the right number and exited with status 0. With ASan:

```
ERROR: AddressSanitizer: heap-buffer-overflow on address 0x502000000024
    #0 in main it_worked.cpp:7
```

The write went into memory the allocator uses for bookkeeping or for another block. In a larger program, that corruption surfaces **later, somewhere unrelated**: a crash in a different function, or a wrong number that nobody notices.

Common sources of UB you've met so far:

| Chapter | Undefined behavior |
|---|---|
| 2 | Signed integer overflow, shifting by ≥ the bit width, type punning via pointer casts |
| 4 | Returning a reference or pointer to a local |
| 5 | Null/wild/dangling dereference, out-of-bounds pointer arithmetic, breaking a `__restrict__` promise, misaligned access |
| 7 | Every bug in the catalog above |

> 💡 **Mindset:** you can't test your way out of UB by running the program and checking the output. Use **tools** (sanitizers, Valgrind, warnings) as a routine part of building, not just when something breaks.

> 🎯 On the GPU, UB is even quieter. An out-of-bounds write in a kernel often doesn't crash. It overwrites another buffer, and the wrong result shows up later or not at all. **`compute-sanitizer`** is the GPU's equivalent of ASan + Valgrind.

---

## 7.9 The Tool Belt

| Tool | How to use | Finds | Slowdown |
|---|---|---|---|
| **Compiler warnings** | `-Wall -Wextra` | Many bugs at compile time | None |
| **AddressSanitizer (ASan)** | `-fsanitize=address -fno-omit-frame-pointer -g` | Overflows (heap/stack/global), use-after-free, double free, mismatch, invalid free, overlap | ~2× |
| **LeakSanitizer (LSan)** | Included with ASan on Linux (runs at exit) | Leaks | Small |
| **UBSan** | `-fsanitize=undefined` | Signed overflow, bad shifts, misalignment, null deref, ... | Small |
| **Valgrind memcheck** | `valgrind --leak-check=full --track-origins=yes ./app` (no recompile, but build with `-g`) | Uninitialized reads, leaks, invalid accesses | 20–50× |
| **MemorySanitizer (MSan)** | `clang++ -fsanitize=memory` | Uninitialized reads (faster than Valgrind) | ~3× |

Practical workflow:
```bash
# Everyday development build: catch most bugs immediately
g++ -std=c++17 -Wall -Wextra -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer *.cpp -o app

# Occasional deep check for uninitialized memory (plain build, no sanitizers)
g++ -std=c++17 -g -O0 *.cpp -o app_plain && valgrind --leak-check=full --track-origins=yes ./app_plain
```

> ⚠️ Don't run Valgrind on an ASan-built binary. They conflict. Build a plain version for Valgrind.

---

## 7.10 The Host-Side Pipeline: The Shape of Every CUDA Program ⭐

Every CUDA program follows the same seven steps. Here they are with only `malloc`, `memcpy` and `free`. The "device" buffers are ordinary heap memory for now:

```cpp
// pipeline.cpp — the host-side shape of every CUDA program, using only malloc/memcpy/free
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// "Device" side: in CUDA these would be cudaMalloc'd buffers and a kernel
void compute(const float* in_a, const float* in_b, float* out, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) out[i] = in_a[i] * 2.0f + in_b[i];
}

int run(std::size_t n) {
    const std::size_t bytes = n * sizeof(float);
    int status = 1;                                   // assume failure until the end

    // Every pointer starts as nullptr, so cleanup is always safe
    float *h_a = nullptr, *h_b = nullptr, *h_out = nullptr;      // "host" buffers
    float *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;      // "device" buffers
    std::size_t errors = 0;

    // 1. Allocate
    h_a = static_cast<float*>(std::malloc(bytes));
    h_b = static_cast<float*>(std::malloc(bytes));
    h_out = static_cast<float*>(std::malloc(bytes));
    d_a = static_cast<float*>(std::malloc(bytes));
    d_b = static_cast<float*>(std::malloc(bytes));
    d_out = static_cast<float*>(std::malloc(bytes));
    if (!h_a || !h_b || !h_out || !d_a || !d_b || !d_out) {
        std::fprintf(stderr, "allocation failed\n");
        goto cleanup;
    }

    // 2. Initialize inputs on the host
    for (std::size_t i = 0; i < n; ++i) { h_a[i] = static_cast<float>(i); h_b[i] = 1.0f; }

    // 3. Copy host -> "device"
    std::memcpy(d_a, h_a, bytes);
    std::memcpy(d_b, h_b, bytes);

    // 4. Compute on the "device"
    compute(d_a, d_b, d_out, n);

    // 5. Copy "device" -> host
    std::memcpy(h_out, d_out, bytes);

    // 6. Verify against a CPU reference
    for (std::size_t i = 0; i < n; ++i) {
        float expected = h_a[i] * 2.0f + h_b[i];
        if (std::fabs(h_out[i] - expected) > 1e-5f * std::fabs(expected)) ++errors;
    }
    std::printf("n = %zu, errors = %zu, h_out[n-1] = %g\n", n, errors, h_out[n - 1]);
    status = (errors == 0) ? 0 : 1;

cleanup:                                              // 7. Free everything, exactly once
    std::free(d_out); std::free(d_b); std::free(d_a);
    std::free(h_out); std::free(h_b); std::free(h_a);
    return status;
}

int main(int argc, char** argv) {
    std::size_t n = (argc > 1) ? std::strtoul(argv[1], nullptr, 10) : 1'000'000;
    return run(n);
}
```

```bash
g++ -std=c++17 -Wall -Wextra -g -fsanitize=address,undefined pipeline.cpp -o pipeline && ./pipeline; echo "exit code: $?"
```
```
n = 1000000, errors = 0, h_out[n-1] = 2e+06
exit code: 0
```

And a clean bill of health from Valgrind (plain build):
```
n = 1000, errors = 0, h_out[n-1] = 1999
     in use at exit: 0 bytes in 0 blocks
   total heap usage: 7 allocs, 7 frees, 28,096 bytes allocated
 ERROR SUMMARY: 0 errors from 0 contexts (suppressed: 0 from 0)
```

(7 allocations: our 6 buffers plus one `printf` makes internally for its output buffer.)

### The single-exit cleanup pattern

The `goto cleanup` pattern is common in C and C-style CUDA code:
- Initialize **every** pointer to `nullptr` at the top.
- On any failure, jump to `cleanup`.
- `cleanup` frees everything. Freeing a `nullptr` is a no-op, so it's correct no matter how far the function got.

It works, but it's fragile: add a buffer and forget to add its `free`, and you have a leak. Chapter 12 replaces it with **RAII**, where buffers free themselves.

### The same program in CUDA (preview)

| Step | This chapter | CUDA |
|---|---|---|
| 1. Allocate host | `malloc` | `malloc`, or `cudaMallocHost` (pinned) |
| 1. Allocate device | `malloc` | **`cudaMalloc(&d_a, bytes)`** |
| 3. Host → device | `memcpy(d_a, h_a, bytes)` | **`cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice)`** |
| 4. Compute | `compute(...)` | **`kernel<<<grid, block>>>(...)`** |
| 5. Device → host | `memcpy(h_out, d_out, bytes)` | **`cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost)`** |
| 6. Verify | CPU loop | CPU loop (the same code!) |
| 7. Free | `free` | **`cudaFree(d_a)`**, `free(h_a)` |

---

## 7.11 The Cost of Allocation

Allocation isn't free. It involves the allocator's bookkeeping and, for large blocks, the operating system.

```cpp
// alloc_cost.cpp
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void process(float* buf, std::size_t n) {             // stand-in for real work
    for (std::size_t i = 0; i < n; i += 1024) buf[i] = static_cast<float>(i);
}

int main() {
    const std::size_t n = 4 * 1024 * 1024;            // 16 MB of floats
    const int iters = 200;

    // A: allocate and free inside the loop
    auto t0 = Clock::now();
    for (int it = 0; it < iters; ++it) {
        float* buf = static_cast<float*>(std::malloc(n * sizeof(float)));
        process(buf, n);
        std::free(buf);
    }
    double a = ms_since(t0);

    // B: allocate once, reuse
    t0 = Clock::now();
    float* buf = static_cast<float*>(std::malloc(n * sizeof(float)));
    for (int it = 0; it < iters; ++it) process(buf, n);
    std::free(buf);
    double b = ms_since(t0);

    std::printf("allocate every iteration: %8.2f ms\n", a);
    std::printf("allocate once, reuse:     %8.2f ms   (%.1fx faster)\n", b, a / b);

    // First touch: the OS hands out physical pages lazily, on first write
    const std::size_t big = 256u * 1024 * 1024;       // 256 MB
    char* mem = static_cast<char*>(std::malloc(big));
    t0 = Clock::now(); std::memset(mem, 1, big); double first = ms_since(t0);
    t0 = Clock::now(); std::memset(mem, 2, big); double second = ms_since(t0);
    volatile char sink = mem[big / 2];                 // use the result so memset isn't optimized away
    std::printf("memset 256 MB: first touch %.1f ms, second time %.1f ms (byte = %d)\n",
                first, second, sink);
    std::free(mem);
    return 0;
}
```

```
allocate every iteration:    12.82 ms
allocate once, reuse:         7.63 ms   (1.7x faster)
memset 256 MB: first touch 148.6 ms, second time 31.9 ms (byte = 2)
```

Two lessons:

1. **Allocating inside a hot loop costs time, even with a good allocator.** Here the CPU allocator is smart (it recycles the freed block), so the penalty is "only" 1.7×.
2. **First touch is expensive.** `malloc` of a big block only reserves *address space*. The operating system supplies real physical pages the first time each one is written (a **page fault** per 4 KB page). The first `memset` took **4.7× longer** than the second, purely because of page faults.

> 🎯 **On the GPU, this lesson is much stronger.** `cudaMalloc` and `cudaFree` are **far** more expensive than `malloc`/`free`, and `cudaFree` **synchronizes the device** (it waits for all GPU work to finish). Allocating and freeing inside a loop can destroy performance. The rules:
> - Allocate device buffers **once**, up front. Reuse them for every iteration.
> - When you need dynamic allocation, use the **stream-ordered allocator** (`cudaMallocAsync` / `cudaFreeAsync`) with a memory pool, or your own pool.
> - First-touch page faults have a GPU counterpart too: **unified memory** (`cudaMallocManaged`) migrates pages on demand the first time the GPU touches them.

---

## 7.12 CUDA Connection

| Chapter 7 concept | CUDA |
|---|---|
| `malloc` / `free` | `cudaMalloc(&d, bytes)` / `cudaFree(d)`. Raw, untyped, byte-sized, and **expensive** |
| Allocation failure → `nullptr` | `cudaMalloc` returns `cudaErrorMemoryAllocation`. Check every call. |
| `calloc` (zeroed) | `cudaMalloc` + `cudaMemset(d, 0, bytes)`. Device memory isn't zeroed for you. |
| `realloc` | No equivalent: allocate new, `cudaMemcpy` device-to-device, free old |
| `memcpy` | `cudaMemcpy(dst, src, bytes, kind)`, `cudaMemcpyAsync` |
| `memset` | `cudaMemset` (byte-wise!) |
| Heap usage info | `cudaMemGetInfo(&free_bytes, &total_bytes)` |
| Page-locked memory | `cudaMallocHost` / `cudaFreeHost` (**pinned** host memory: faster transfers, required for async overlap) |
| First-touch / lazy pages | `cudaMallocManaged` (unified memory, migrated on demand) |
| Allocate once, reuse | Essential: `cudaFree` synchronizes the device. Use `cudaMallocAsync` pools for dynamic needs. |
| `new` inside functions | Device code can call `malloc`/`new` inside kernels, from a small device heap (8 MB by default, `cudaDeviceSetLimit(cudaLimitMallocHeapSize, ...)`). It's slow, so avoid it in hot paths. |
| Ownership, single-exit cleanup | Same discipline for device pointers. RAII wrappers in Chapter 12. |
| ASan / Valgrind | `compute-sanitizer --tool memcheck` (out-of-bounds, misaligned), `--tool initcheck` (uninitialized device memory), `--tool racecheck` (shared-memory races), `--leak-check full` (unfreed `cudaMalloc`s) |
| UB "it worked" | Out-of-bounds kernel writes often silently corrupt other buffers. Always verify against a CPU reference. |

---

## Hands-On Labs

```bash
mkdir -p ~/cpp-for-cuda/ch07 && cd ~/cpp-for-cuda/ch07
```

Unless noted, build with `-std=c++17 -Wall -Wextra -g -fsanitize=address,undefined -fno-omit-frame-pointer`.

### Lab 1 — Map Your Memory

1. Run `regions.cpp`. Sort the printed addresses and check that they match the memory-map diagram.
2. Add a second local variable in a function called from `main` and print its address. Is it higher or lower than `main`'s local? What does that tell you about stack growth?
3. Allocate a 1 KB block and a 1 GB block with `malloc` and print both addresses. Are they near each other? (Large blocks are usually obtained directly from the OS with `mmap`, in a different area.)
4. Run `cat /proc/self/maps` from your program with `std::system("cat /proc/self/maps")` and find the `[heap]` and `[stack]` lines.

### Lab 2 — `malloc` Family Practice

1. Run `c_alloc.cpp`.
2. Write `float* make_range(size_t n, float start, float step)` that allocates and fills an array and returns it (the **caller** owns it). Document that in a comment. Call it, use it, and free it.
3. Write `bool resize(float** p, size_t old_n, size_t new_n)` with `realloc`. New elements should be zero. It must not leak or lose data if `realloc` fails.
4. Run `growbuf.cpp`. Add `pop_back`, `clear` and `shrink_to_fit` (realloc down to `size`).

### Lab 3 — `new`/`delete` and Mismatches

1. Run `new_delete.cpp`.
2. Change `delete[] arr;` to `delete arr;` and run with ASan. Read the report.
3. Allocate with `malloc` and free with `delete`. What does ASan say?
4. Write a loop that allocates 1 GB blocks with `new` until `std::bad_alloc` is thrown, counting how many succeed. Free them all afterwards. (Careful: run it only on a machine where that's acceptable, or limit memory first with `ulimit -v 4000000`.)

### Lab 4 — The Bug Zoo

1. Run every case of `bug_zoo.cpp` under ASan and match each report to the catalog in section 7.7.
2. Fix each bug.
3. Rebuild without sanitizers and run `valgrind --leak-check=full ./bug_zoo 1`. Compare Valgrind's leak report with LSan's.
4. Run `uninit.cpp` normally, under ASan and under Valgrind. Then fix it with `calloc`, and confirm Valgrind is clean.

### Lab 5 — Find the Bugs

This function has **five** memory bugs. Find them by reading first, then confirm with ASan and Valgrind, then fix them all:

```cpp
#include <cstdlib>
#include <cstring>

float* normalize_copy(const float* in, int n) {
    float* out = (float*)malloc(n);                         // bug?
    float max_val;                                          // bug?
    for (int i = 0; i <= n; ++i)                            // bug?
        if (in[i] > max_val) max_val = in[i];
    for (int i = 0; i < n; ++i) out[i] = in[i] / max_val;
    return out;
}

int main() {
    float data[8] = {1, 5, 3, 8, 2, 7, 4, 6};
    float* a = normalize_copy(data, 8);
    float* b = a;
    free(a);
    b[0] = 0.0f;                                            // bug?
    normalize_copy(data, 8);                                // bug?
    return 0;
}
```

### Lab 6 — The Pipeline

1. Type in `pipeline.cpp` and run it with ASan, then with Valgrind (plain build).
2. Simulate a failure: make the 5th allocation fail (replace it with `nullptr` when `n > 500`). Confirm that cleanup still frees the first four and that LSan reports no leaks.
3. Add a second "kernel" stage: `scale(d_out, 0.5f, n)` runs on the "device" before copying back. Update the verification.
4. Refactor so the "device" buffers are allocated **once** and the pipeline runs 10 times with different inputs. Time both versions with `std::chrono`.
5. Keep this file. When you reach CUDA, you'll change about 8 lines to turn it into a real GPU program.

### Lab 7 — Allocation Cost

1. Run `alloc_cost.cpp` at `-O2` (no sanitizers).
2. Change the buffer size to 4 KB, 64 KB, 1 MB and 64 MB. How does the allocate-per-iteration penalty change?
3. Replace `malloc` with `calloc` in variant A. Is it slower? Why might `calloc` of a large block be surprisingly fast? (Hint: fresh pages from the OS are already zero.)
4. Build a simple **arena allocator**: one big block, a `bump` function that hands out aligned chunks, and a `reset` that frees everything at once. Use it in variant A and compare.

---

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| `malloc(n)` instead of `malloc(n * sizeof(T))` | Heap overflow | Always multiply by `sizeof` |
| Not checking for `nullptr` | Crash on allocation failure | Check every allocation |
| Reading `malloc` memory before writing it | Garbage, inconsistent results | `calloc`, or initialize explicitly |
| `p = realloc(p, ...)` | Leak on failure | Use a temporary |
| Keeping pointers into a block across `realloc` / `vector` growth | Dangling pointers | Re-fetch pointers after growth, or use indices |
| Mixing `new`/`free`, `malloc`/`delete`, `new[]`/`delete` | alloc-dealloc mismatch | Pair them correctly, or avoid raw allocation |
| Early `return` that skips `free` | Leaks | Single-exit cleanup, RAII (Ch 12) |
| Freeing twice | Double free | `p = nullptr` after `free` |
| `memcpy` with overlapping ranges | Unpredictable results | `memmove` |
| Allocating in hot loops | Slow, very slow with `cudaMalloc` | Allocate once, reuse, pool |
| Trusting "it worked" | Hidden UB | Sanitizers and Valgrind as routine |

---

## Exercises

**Easy**
1. Write `char* my_strdup(const char* s)` that returns a heap copy of a C string. Who must free it?
2. Allocate an array of 10 `int`s with `new[]`, fill it with squares, print it and free it correctly.
3. Explain why `free(p); p = nullptr;` makes a later accidental `free(p)` harmless.

**Medium**
4. Write `float** alloc_matrix_jagged(int H, int W)` and `void free_matrix_jagged(float**, int H)`. Then write `float* alloc_matrix_flat(int H, int W)`. Use Valgrind's "total heap usage" line to compare the number of allocations (connects to Chapter 6, section 6.7).
5. Write a `read_all_numbers(FILE* f, size_t* count)` function that reads an unknown number of floats from a file into a growing buffer (using `realloc` doubling) and returns it.
6. Make `pipeline.cpp` allocate all six buffers as **one** big block and carve it into six pieces with pointer arithmetic. How does the cleanup code change?

**Challenging**
7. Write a **leak-tracking allocator**: `void* track_malloc(size_t, const char* file, int line)` and `void track_free(void*)`, plus a macro `TMALLOC(n)` that passes `__FILE__`/`__LINE__` automatically. At exit, print every allocation that was never freed, with where it was allocated. (Preview of Chapter 9's macros.)
8. Implement a **fixed-size block pool**: pre-allocate N blocks of B bytes and keep a free list *inside* the unused blocks (each free block stores a pointer to the next). `pool_alloc` and `pool_free` should be O(1). Benchmark it against `malloc`/`free` for 10M allocate/free pairs of 64-byte blocks. (GPU memory pools are built on the same idea.)

---

## Quiz

1. Name the five main memory regions of a process and what lives in each.
2. Why does `float big[10'000'000];` inside a function crash, while `std::vector<float> big(10'000'000);` doesn't?
3. What's the difference between `malloc` and `calloc`?
4. Why is `p = realloc(p, n)` dangerous?
5. Give three differences between `new`/`delete` and `malloc`/`free`.
6. What happens if you `delete` memory allocated with `new[]`?
7. Which bug can Valgrind find that ASan can't?
8. What is undefined behavior, and why doesn't "the output was correct" prove its absence?
9. Why is it safe to call `free(nullptr)`, and how does the single-exit cleanup pattern rely on that?
10. Why was the first `memset` of a 256 MB block 4.7× slower than the second?
11. List the seven steps of the host-side pipeline.
12. Why should you never call `cudaMalloc`/`cudaFree` inside a performance-critical loop?
13. What does `compute-sanitizer` do?

<details>
<summary><b>Answers</b></summary>

1. Text (code), rodata (string literals, constants), data/BSS (globals and statics, initialized or zeroed), heap (dynamic allocations), stack (locals, function frames).
2. The array is 40 MB on the stack, which is limited to ~8 MB → stack overflow. The vector stores its elements on the heap.
3. `malloc(bytes)` returns uninitialized memory. `calloc(count, size)` takes a count and element size and returns zero-filled memory.
4. If `realloc` fails it returns `nullptr` and leaves the old block allocated. Assigning that to `p` loses the only pointer to the old block, which is a leak.
5. Any three of: `new` takes an element count and returns a typed pointer, while `malloc` takes bytes and returns `void*`. `new`/`delete` run constructors and destructors. `new` throws `std::bad_alloc` on failure, while `malloc` returns `nullptr`. Only `malloc` memory can be resized with `realloc`.
6. Undefined behavior. Destructors of elements after the first don't run, and the allocator may be corrupted. ASan reports alloc-dealloc-mismatch.
7. Reads of uninitialized memory (MSan in Clang can too).
8. Behavior the standard doesn't define, so anything may happen. A UB program can produce correct output by accident on one run, compiler or optimization level, and fail on another.
9. The standard defines `free(nullptr)` as a no-op. Initializing every pointer to `nullptr` means the cleanup block can free all pointers unconditionally, however far the function got before failing.
10. `malloc` only reserves address space. The first write to each 4 KB page causes a page fault, and the OS supplies a physical page. The second `memset` touched pages that were already mapped.
11. Allocate (host and device) → initialize inputs → copy host → device → compute → copy device → host → verify → free.
12. They're expensive, and `cudaFree` synchronizes the whole device, serializing all GPU work. Allocate once and reuse, or use `cudaMallocAsync` memory pools.
13. It's a runtime checker for CUDA programs: memcheck (out-of-bounds/misaligned accesses), initcheck (uninitialized device memory), racecheck (shared-memory races), synccheck, and leak checking of device allocations.

</details>

---

## Cheat Sheet

```cpp
// ── C allocation ─────────────────────────────────────────────
T* p = static_cast<T*>(std::malloc(n * sizeof(T)));    // uninitialized
T* z = static_cast<T*>(std::calloc(n, sizeof(T)));     // zeroed
T* tmp = static_cast<T*>(std::realloc(p, m * sizeof(T)));
if (tmp) p = tmp;                                      // never p = realloc(p, ...)
std::free(p);  p = nullptr;                            // free(nullptr) is a no-op

// ── C++ allocation ──────────────────────────────────────────
T* o = new T;         delete o;
T* a = new T[n]{};    delete[] a;                      // [] must match
T* q = new (std::nothrow) T[n];                        // nullptr instead of throwing
// Prefer std::vector / smart pointers / RAII (Chapters 12–14)

// ── Bytes ───────────────────────────────────────────────────
std::memcpy (dst, src, bytes);    // no overlap
std::memmove(dst, src, bytes);    // overlap OK
std::memset (dst, 0, bytes);      // byte-wise: only 0 is universal

// ── Single-exit cleanup ─────────────────────────────────────
float *a = nullptr, *b = nullptr;
if (!(a = alloc()) || !(b = alloc())) goto cleanup;
...
cleanup: std::free(b); std::free(a);

// ── Tools ───────────────────────────────────────────────────
// g++ -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer   (ASan + LSan + UBSan)
// valgrind --leak-check=full --track-origins=yes ./app_plain       (uninitialized reads)
```

| Host (this chapter) | CUDA |
|---|---|
| `malloc(bytes)` | `cudaMalloc(&d, bytes)` |
| `free(p)` | `cudaFree(d)` (synchronizes!) |
| `memcpy(dst, src, bytes)` | `cudaMemcpy(dst, src, bytes, kind)` |
| `memset(p, 0, bytes)` | `cudaMemset(d, 0, bytes)` |
| Pages on first touch | `cudaMallocManaged` migration |
| Arena / pool | `cudaMallocAsync` + memory pools |
| ASan / Valgrind | `compute-sanitizer` |

---

**Next:** Chapter 8 — Structs, Alignment and Data Layout
