# Chapter 14: Smart Pointers and Custom Deleters ⭐

> **Part 2 — Modern C++ for CUDA Host and Device Code** · Prerequisites: Chapters 1–13 · Estimated time: 6–8 hours

In Chapters 12 and 13 you wrote RAII owners by hand: `HostBuffer`, `DeviceBuffer`, `Stream`. Each took a destructor, deleted copies, a move constructor and a move assignment. That's the right tool for a resource you'll use all over a project. But for the dozens of smaller cases (one temporary device array, a library handle, an object chosen at run time) the standard library already ships the finished product: **smart pointers**.

A smart pointer is the Chapter 12–13 pattern, written once and made generic: it owns a pointer, frees it in its destructor, and (for `unique_ptr`) is movable but not copyable. Add a **custom deleter** and the same class manages anything that has a "free" function, including `cudaFree`.

---

## Learning Objectives

By the end of this chapter you will be able to:

1. Use `std::unique_ptr` and `std::make_unique` for exclusive ownership, including arrays and polymorphic objects
2. Transfer ownership with `std::move`, and choose between passing an owner, an object, or a raw pointer
3. Explain why `unique_ptr` has zero overhead, and verify it in the generated code
4. Write custom deleters as a function pointer, a functor and a lambda, and predict the size cost of each
5. Use `std::shared_ptr` and `std::make_shared` for shared ownership, and explain the control block and reference counting
6. Break reference cycles with `std::weak_ptr`, and use it for caches
7. Measure what shared ownership costs, and know when not to use it
8. Say precisely when a raw pointer is correct: as a **non-owning view**
9. Wrap device memory and streams in one line with `unique_ptr` and a CUDA deleter, and know when your own class from Chapter 13 is the better choice

---

## 14.1 Owners and Observers

Every pointer in a program plays one of two roles:

| Role | Meaning | Who destroys the object? |
|---|---|---|
| **Owner** | Responsible for the object's lifetime | The owner, when it dies |
| **Observer** (non-owning view) | Just looks at, or uses, the object | Nobody. It must not outlive the owner |

Raw pointers can't say which role they play. `float* p` might own a `new[]` block, point into a vector, or be a device address. Smart pointers put the **owner role in the type**: if you see `std::unique_ptr<T>`, the code is telling you "I own this"; if you see `T*`, it says "I only look". The rule this chapter builds toward (from the C++ Core Guidelines):

> **Owning pointers are smart pointers. Raw pointers (and references) are non-owning.** Don't write `new` or `delete` in ordinary code.

---

## 14.2 `std::unique_ptr`: Exclusive Ownership

`std::unique_ptr<T>` (header `<memory>`) owns exactly one object. When it is destroyed, it deletes the object. It can be **moved but not copied**, which is the Chapter 13 "owner" shape.

```cpp
// unique_basics.cpp — std::unique_ptr: one owner, freed automatically, movable, not copyable
#include <cstdio>
#include <memory>
#include <utility>
#include <vector>

struct Tensor {
    int id;
    explicit Tensor(int i) : id(i) { std::printf("    Tensor %d created\n", id); }
    ~Tensor()                      { std::printf("    Tensor %d destroyed\n", id); }
};

std::unique_ptr<Tensor> make_tensor(int id) {      // factory: ownership goes to the caller
    return std::make_unique<Tensor>(id);
}

void inspect(const Tensor& t) { std::printf("    inspect sees Tensor %d\n", t.id); }   // observes only
void consume(std::unique_ptr<Tensor> t) {          // sink: takes ownership
    std::printf("    consume got Tensor %d\n", t->id);
}                                                  // ...and destroys it here

int main() {
    std::printf("sizeof(Tensor*) = %zu, sizeof(unique_ptr<Tensor>) = %zu\n",
                sizeof(Tensor*), sizeof(std::unique_ptr<Tensor>));

    std::printf("1. scope ends -> deleted:\n");
    {
        auto a = std::make_unique<Tensor>(1);
        std::printf("    a->id = %d, (*a).id = %d, a.get() = %p\n", a->id, (*a).id, (void*)a.get());
    }

    std::printf("2. move transfers ownership:\n");
    auto b = make_tensor(2);
    auto c = std::move(b);
    std::printf("    b is %s, c->id = %d\n", b ? "set" : "null", c->id);

    std::printf("3. observe vs consume:\n");
    inspect(*c);                                   // pass the object, not the owner
    consume(std::move(c));                         // explicit hand-over
    std::printf("    after consume, c is %s\n", c ? "set" : "null");

    std::printf("4. reset and release:\n");
    auto d = std::make_unique<Tensor>(4);
    d.reset(new Tensor(5));                        // deletes 4, now owns 5
    d.reset();                                     // deletes 5, now null
    auto e = std::make_unique<Tensor>(6);
    Tensor* raw = e.release();                     // e gives up ownership WITHOUT deleting
    std::printf("    released raw Tensor %d: now I must delete it myself\n", raw->id);
    delete raw;

    std::printf("5. arrays: unique_ptr<T[]> calls delete[]\n");
    auto arr = std::make_unique<float[]>(1000);    // value-initialized: all zeros
    arr[10] = 3.5f;
    std::printf("    arr[10] = %.1f, arr[0] = %.1f\n", arr[10], arr[0]);

    std::printf("6. a vector of owners:\n");
    std::vector<std::unique_ptr<Tensor>> batch;
    for (int i = 7; i <= 9; ++i) batch.push_back(std::make_unique<Tensor>(i));
    batch.erase(batch.begin());                    // destroys Tensor 7
    std::printf("    batch holds %zu tensors\n", batch.size());

    std::printf("end of main:\n");
#ifdef TRY_COPY
    auto f = batch[0];
#endif
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 unique_basics.cpp -o unique_basics && ./unique_basics
```
```
sizeof(Tensor*) = 8, sizeof(unique_ptr<Tensor>) = 8
1. scope ends -> deleted:
    Tensor 1 created
    a->id = 1, (*a).id = 1, a.get() = 0x55922d3ba2c0
    Tensor 1 destroyed
2. move transfers ownership:
    Tensor 2 created
    b is null, c->id = 2
3. observe vs consume:
    inspect sees Tensor 2
    consume got Tensor 2
    Tensor 2 destroyed
    after consume, c is null
4. reset and release:
    Tensor 4 created
    Tensor 5 created
    Tensor 4 destroyed
    Tensor 5 destroyed
    Tensor 6 created
    released raw Tensor 6: now I must delete it myself
    Tensor 6 destroyed
5. arrays: unique_ptr<T[]> calls delete[]
    arr[10] = 3.5, arr[0] = 0.0
6. a vector of owners:
    Tensor 7 created
    Tensor 8 created
    Tensor 9 created
    Tensor 7 destroyed
    batch holds 2 tensors
end of main:
    Tensor 8 destroyed
    Tensor 9 destroyed
```

Copying is a compile-time error, exactly like `HostBuffer` in Chapter 12:

```
unique_basics.cpp:64:21: error: use of deleted function 'std::unique_ptr<_Tp, _Dp>::unique_ptr(const std::unique_ptr<_Tp, _Dp>&) [with _Tp = Tensor; ...]'
```

The operations you'll use:

| Operation | Effect |
|---|---|
| `std::make_unique<T>(args...)` | Allocates and constructs a `T`; returns `unique_ptr<T>`. **Prefer this to `new`** |
| `std::make_unique<T[]>(n)` | Array form; elements are value-initialized (zeros for `float`) |
| `p->x`, `*p`, `p[i]` (arrays only) | Access, like a raw pointer |
| `p.get()` | The raw pointer, **non-owning**. Don't `delete` it, and don't store it past `p`'s life |
| `p.reset()` / `p.reset(q)` | Delete the current object; optionally take ownership of `q` |
| `p.release()` | **Give up** ownership without deleting. Returns the raw pointer, and now you must free it |
| `if (p)` | `true` if non-null |
| `std::move(p)` | Hand ownership to another `unique_ptr` (the source becomes null) |

### Passing and returning owners

The signature tells the whole story:

| Signature | Meaning |
|---|---|
| `void f(const Tensor& t)` or `void f(const Tensor* t)` | **Observe**: caller keeps ownership. The function doesn't care what kind of owner the caller uses |
| `void f(std::unique_ptr<Tensor> t)` | **Consume**: ownership moves into `f`; the caller writes `f(std::move(p))` |
| `std::unique_ptr<Tensor> f()` | **Factory**: ownership moves out to the caller. Returning a local needs no `std::move` (Chapter 13) |
| `void f(std::unique_ptr<Tensor>& t)` | "I may replace what you own". Rare |
| `void f(const std::unique_ptr<Tensor>& t)` | **Almost always wrong.** It says nothing a `const Tensor&` wouldn't, and it forces callers to use a `unique_ptr` |

> **Default rule:** functions that only *use* an object take `T&` or `T*`, never the smart pointer. Smart pointers appear in parameter lists only when ownership changes hands.

---

## 14.3 Zero Overhead

`sizeof(unique_ptr<Tensor>)` is 8, the same as a raw pointer. Is the generated code as fast, too? Compile a manual `new[]`/`delete[]` function and its `unique_ptr` twin:

```cpp
// zero_cost.cpp — compare the machine code of manual new/delete and unique_ptr
#include <memory>

float use(float* p);                         // defined elsewhere: the compiler can't see inside

float manual(int n) {
    float* p = new float[n];
    float r = use(p);                        // if use() throws, p leaks
    delete[] p;
    return r;
}

float smart(int n) {
    std::unique_ptr<float[]> p(new float[n]);  // same allocation as manual()
    return use(p.get());                     // freed on return AND if use() throws
}
```

```bash
g++ -std=c++17 -O2 -S -masm=intel zero_cost.cpp
```

`manual()` and `smart()` compile to the same calls in the same order. The normal (non-throwing) path of `smart()` is:

```asm
_Z5smarti:
	movabs	rax, 2305843009213693950     ; n too large for new[]?   (same check in manual)
	push	rbp
	movsx	rdi, edi
	push	rbx
	sub	rsp, 24
	cmp	rax, rdi
	jb	.L8
	sal	rdi, 2                       ; n * sizeof(float)
	call	_Znam@PLT                    ; operator new[]
	mov	rdi, rax
	mov	rbx, rax
	call	_Z3usePf@PLT                 ; use(p.get())
	mov	rdi, rbx
	movss	DWORD PTR 12[rsp], xmm0
	call	_ZdaPv@PLT                   ; operator delete[]   <- the destructor, inlined
	movss	xmm0, DWORD PTR 12[rsp]
	add	rsp, 24
	pop	rbx
	pop	rbp
	ret
```

The difference from `manual()` is one extra `push`/`pop` pair and a **cleanup landing pad** placed out of the way (`.L10: mov rdi, rbx; call _ZdaPv; ... _Unwind_Resume`). The landing pad only runs if `use()` throws: it's exactly the code `manual()` was missing, and it's the leak from Chapter 12.

> **`unique_ptr` costs nothing at run time and fixes the exception leak.** It's the default choice for ownership.

---

## 14.4 Owning Polymorphic Objects

Chapter 11 introduced virtual functions. Objects whose type is chosen at run time live on the heap and are used through a base-class pointer, which is the classic use of `unique_ptr<Base>`: a CPU vs GPU backend picked from a command-line flag.

```cpp
// backend.cpp — unique_ptr<Base> owning a runtime-chosen implementation
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

class Backend {                                    // interface (Chapter 11)
public:
    virtual ~Backend() = default;                  // REQUIRED: deleted through Base*
    virtual const char* name() const = 0;
    virtual void saxpy(float a, const float* x, float* y, int n) = 0;
};

class CpuBackend : public Backend {
public:
    CpuBackend()  { std::printf("  [cpu] init\n"); }
    ~CpuBackend() override { std::printf("  [cpu] shutdown\n"); }
    const char* name() const override { return "cpu"; }
    void saxpy(float a, const float* x, float* y, int n) override {
        for (int i = 0; i < n; ++i) y[i] = a * x[i] + y[i];
    }
};

class SimGpuBackend : public Backend {             // pretends to own a GPU context
public:
    SimGpuBackend()  { std::printf("  [sim-gpu] create context\n"); }
    ~SimGpuBackend() override { std::printf("  [sim-gpu] destroy context\n"); }
    const char* name() const override { return "sim-gpu"; }
    void saxpy(float a, const float* x, float* y, int n) override {
        for (int i = 0; i < n; ++i) y[i] = a * x[i] + y[i];   // "kernel"
    }
};

std::unique_ptr<Backend> make_backend(const char* which) {
    if (std::strcmp(which, "cpu") == 0)     return std::make_unique<CpuBackend>();
    if (std::strcmp(which, "sim-gpu") == 0) return std::make_unique<SimGpuBackend>();
    throw std::invalid_argument(std::string("unknown backend: ") + which);
}

int main(int argc, char** argv) {
    const char* which = argc > 1 ? argv[1] : "sim-gpu";
    std::vector<float> x(4, 1.0f), y(4, 2.0f);
    try {
        std::unique_ptr<Backend> be = make_backend(which);   // unique_ptr<Derived> -> unique_ptr<Base>
        be->saxpy(3.0f, x.data(), y.data(), 4);
        std::printf("  %s: y[0] = %.1f\n", be->name(), y[0]);
    } catch (const std::exception& e) {
        std::printf("  error: %s\n", e.what());
    }
    std::printf("done\n");
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 backend.cpp -o backend
./backend; ./backend cpu; ./backend tpu
```
```
  [sim-gpu] create context
  sim-gpu: y[0] = 5.0
  [sim-gpu] destroy context
done
  [cpu] init
  cpu: y[0] = 5.0
  [cpu] shutdown
done
  error: unknown backend: tpu
done
```

- `make_unique<SimGpuBackend>()` returns `unique_ptr<SimGpuBackend>`, which **converts implicitly** to `unique_ptr<Backend>` (a derived-to-base conversion).
- The base class **must have a virtual destructor** (Chapter 11). Without it, destroying through `Backend*` never runs `~SimGpuBackend`, so the GPU context would never be destroyed.
- Each path ends in the right cleanup: normal return, early `catch`, even an unknown backend name.

---

## 14.5 Custom Deleters

`std::unique_ptr<T>` calls `delete` by default. Its full type is `std::unique_ptr<T, Deleter>`, and the **deleter** can be anything callable with a `T*`. That makes `unique_ptr` a general RAII wrapper for *any* acquire/release pair: `fopen`/`fclose`, `malloc`/`free`, a C library's `open`/`close`, and `cudaMalloc`/`cudaFree`.

```cpp
// deleters.cpp — three ways to give unique_ptr a custom "delete", and what each costs
#include <cstdio>
#include <cstdlib>
#include <memory>

// A C-style API with its own create/destroy pair (think: a library handle)
struct Handle { int id; };
Handle* lib_open(int id) { std::printf("    lib_open(%d)\n", id); return new Handle{id}; }
void    lib_close(Handle* h) { std::printf("    lib_close(%d)\n", h->id); delete h; }

// 1) a function pointer
using HandleFnPtr = std::unique_ptr<Handle, void (*)(Handle*)>;

// 2) a functor (a struct with operator()): stateless, so it takes no space
struct HandleCloser {
    void operator()(Handle* h) const { lib_close(h); }
};
using HandleFunctor = std::unique_ptr<Handle, HandleCloser>;

// 3) a lambda (Chapter 18): its type is unique and unnamed, so we use decltype
auto close_lambda = [](Handle* h) { lib_close(h); };
using HandleLambda = std::unique_ptr<Handle, decltype(close_lambda)>;

// 4) a functor WITH state: it carries data, so the unique_ptr grows
struct LoggingCloser {
    const char* tag;
    void operator()(Handle* h) const { std::printf("    [%s] closing\n", tag); lib_close(h); }
};

// The classic: FILE* closed by fclose. A functor is better than decltype(&std::fclose):
// smaller, inlinable, and (since C++20) taking the address of a std function isn't guaranteed to work
struct FileCloser { void operator()(std::FILE* f) const { std::fclose(f); } };
using FilePtr = std::unique_ptr<std::FILE, FileCloser>;
#ifdef TRY_FCLOSE_PTR
using FilePtr2 = std::unique_ptr<std::FILE, decltype(&std::fclose)>;
#endif
// and malloc'd memory released by free
struct FreeDeleter { void operator()(void* p) const { std::free(p); } };

int main() {
    std::printf("sizes: raw=%zu fnptr=%zu functor=%zu lambda=%zu stateful=%zu\n",
                sizeof(Handle*), sizeof(HandleFnPtr), sizeof(HandleFunctor),
                sizeof(HandleLambda), sizeof(std::unique_ptr<Handle, LoggingCloser>));

    std::printf("function pointer:\n");
    { HandleFnPtr h(lib_open(1), lib_close); }      // the deleter must be passed in

    std::printf("functor:\n");
    { HandleFunctor h(lib_open(2)); }               // default-constructed deleter

    std::printf("lambda:\n");
    { HandleLambda h(lib_open(3), close_lambda); }

    std::printf("stateful functor:\n");
    { std::unique_ptr<Handle, LoggingCloser> h(lib_open(4), LoggingCloser{"session-A"}); }

    std::printf("null pointers are never passed to the deleter:\n");
    { HandleFunctor h(nullptr); }                   // prints nothing

    std::printf("FILE* with fclose:\n");
    {
        FilePtr f(std::fopen("/tmp/ch14.txt", "w"));
        if (f) std::fprintf(f.get(), "written through unique_ptr\n");
        std::printf("    file open: %s\n", f ? "yes" : "no");
    }                                               // fclose runs here

    std::printf("malloc'd array with free:\n");
    {
        std::unique_ptr<float[], FreeDeleter> p(static_cast<float*>(std::malloc(100 * sizeof(float))));
        p[0] = 1.0f;
        std::printf("    p[0] = %.1f\n", p[0]);
    }
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 deleters.cpp -o deleters && ./deleters
```
```
sizes: raw=8 fnptr=16 functor=8 lambda=8 stateful=16
function pointer:
    lib_open(1)
    lib_close(1)
functor:
    lib_open(2)
    lib_close(2)
lambda:
    lib_open(3)
    lib_close(3)
stateful functor:
    lib_open(4)
    [session-A] closing
    lib_close(4)
null pointers are never passed to the deleter:
FILE* with fclose:
    file open: yes
malloc'd array with free:
    p[0] = 1.0
```

The deleter is part of the type, so its size is part of the smart pointer's size:

| Deleter style | Example | `sizeof(unique_ptr)` | Notes |
|---|---|---|---|
| Default | `std::default_delete<T>` | 8 | |
| **Stateless functor** | `struct Closer { void operator()(T*) const {...} };` | **8** | Empty class: no storage. The call is inlined. **Best choice.** |
| **Captureless lambda** | `auto f = [](T* p){...};` + `decltype(f)` | **8** | Same as a functor, with less typing (Chapter 18) |
| Function pointer | `void (*)(T*)` | **16** | Stores the pointer, and the call is indirect. You must pass it to every constructor |
| Stateful functor / capturing lambda | `struct { const char* tag; ... }` | 8 + state | Needed when the deleter needs data (e.g. a device ID) |

Things to know:

- **The deleter is never called on a null pointer**, so `unique_ptr(nullptr)` and moved-from objects are safe. Chapter 13's "guard `cudaStreamDestroy(nullptr)`" is built in.
- **Prefer a functor over `decltype(&std::fclose)`.** Compiling `std::unique_ptr<std::FILE, decltype(&std::fclose)>` gives `warning: ignoring attributes on template argument 'int (*)(FILE*)' [-Wignored-attributes]` (glibc adds attributes to `fclose`), and since C++20 taking the address of a standard-library function is no longer guaranteed to work. The same trick is fine for your own functions and for C APIs like `cudaFree` that have a single overload. If the name is overloaded, `decltype(&name)` is ambiguous, so use a functor.
- A deleter's `operator()` should be `noexcept`. It runs in a destructor (Chapter 12).
- For `unique_ptr<T[], D>` the deleter receives a `T*`. A deleter taking `void*` (like `free` or `cudaFree`) works because `T*` converts to `void*`.

---

## 14.6 `std::shared_ptr`: Shared Ownership

Sometimes there really are several owners, and the object must live until the **last one** is done: a weight tensor used by several inference sessions, a texture shared by several scenes. `std::shared_ptr<T>` keeps a **reference count**. Copying it increments the count, destroying a copy decrements it, and the object is deleted when the count reaches zero.

```cpp
// shared_basics.cpp — std::shared_ptr: shared ownership with a reference count
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <new>
#include <vector>

// Count every heap allocation in the program by replacing the global operator new/delete.
// (noinline keeps GCC's new/delete-pairing checker from seeing malloc/free inside them.)
static int g_allocs = 0;
[[gnu::noinline]] void* operator new(std::size_t n) {
    ++g_allocs;
    if (void* p = std::malloc(n)) return p;
    throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, std::size_t) noexcept { std::free(p); }

struct Weights {
    float data[256];
    Weights()  { std::printf("    Weights created\n"); }
    ~Weights() { std::printf("    Weights destroyed\n"); }
};

struct Session {                                   // several sessions share one set of weights
    const char* name;
    std::shared_ptr<const Weights> w;
};

int main() {
    std::printf("sizeof(shared_ptr<Weights>) = %zu (object pointer + control-block pointer)\n",
                sizeof(std::shared_ptr<Weights>));

    std::printf("1. reference counting:\n");
    {
        auto w = std::make_shared<Weights>();
        std::printf("    use_count = %ld\n", w.use_count());
        std::vector<Session> sessions;
        sessions.push_back({"A", w});
        sessions.push_back({"B", w});
        std::printf("    after 2 sessions: use_count = %ld\n", w.use_count());
        w.reset();                                 // the creator lets go...
        std::printf("    creator reset: use_count = %ld (sessions keep it alive)\n",
                    sessions[0].w.use_count());
        sessions.pop_back();
        std::printf("    session B gone: use_count = %ld\n", sessions[0].w.use_count());
        std::printf("    destroying the last session:\n");
    }

    std::printf("2. make_shared vs shared_ptr(new T):\n");
    g_allocs = 0;
    { auto a = std::make_shared<Weights>(); }
    std::printf("    make_shared:      %d heap allocation(s)\n", g_allocs);
    g_allocs = 0;
    { std::shared_ptr<Weights> b(new Weights); }
    std::printf("    shared_ptr(new):  %d heap allocation(s)\n", g_allocs);

    std::printf("3. copying vs moving a shared_ptr:\n");
    auto s = std::make_shared<int>(42);
    auto copy = s;                                 // count 1 -> 2 (an atomic increment)
    auto moved = std::move(copy);                  // count unchanged, copy becomes null
    std::printf("    use_count = %ld, copy is %s\n", s.use_count(), copy ? "set" : "null");

    std::printf("4. unique_ptr converts to shared_ptr (not the other way):\n");
    std::unique_ptr<int> u = std::make_unique<int>(7);
    std::shared_ptr<int> sh = std::move(u);
    std::printf("    sh = %d, use_count = %ld, u is %s\n", *sh, sh.use_count(), u ? "set" : "null");

    std::printf("5. a custom deleter is NOT part of shared_ptr's type:\n");
    {
        std::shared_ptr<int> p1(new int(1), [](int* p) { std::printf("    lambda deleter\n"); delete p; });
        std::shared_ptr<int> p2 = std::make_shared<int>(2);
        std::vector<std::shared_ptr<int>> mixed{p1, p2};   // same type, different deleters
        std::printf("    mixed holds %zu, sizeof still %zu\n", mixed.size(), sizeof(p1));
    }
    std::printf("end of main\n");
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 shared_basics.cpp -o shared_basics && ./shared_basics
```
```
sizeof(shared_ptr<Weights>) = 16 (object pointer + control-block pointer)
1. reference counting:
    Weights created
    use_count = 1
    after 2 sessions: use_count = 3
    creator reset: use_count = 2 (sessions keep it alive)
    session B gone: use_count = 1
    destroying the last session:
    Weights destroyed
2. make_shared vs shared_ptr(new T):
    Weights created
    Weights destroyed
    make_shared:      1 heap allocation(s)
    Weights created
    Weights destroyed
    shared_ptr(new):  2 heap allocation(s)
3. copying vs moving a shared_ptr:
    use_count = 2, copy is null
4. unique_ptr converts to shared_ptr (not the other way):
    sh = 7, use_count = 1, u is null
5. a custom deleter is NOT part of shared_ptr's type:
    mixed holds 2, sizeof still 16
    lambda deleter
end of main
```

(The file replaces the global `operator new` to count allocations. Don't do that in real code.)

How it works:

```
 shared_ptr A ─┐              ┌──────────────────────────┐
 shared_ptr B ─┼─► control ──►│ strong count = 3         │
 shared_ptr C ─┘   block      │ weak count   = 1         │
        │                     │ deleter, allocator       │
        └──────► object       └──────────────────────────┘
```

- A `shared_ptr` is **two pointers** (16 bytes): one to the object, one to a heap **control block** holding the counts and the deleter.
- **`make_shared<T>(args...)` allocates the object and the control block together in one allocation** (1 vs 2 above). It's faster and safer than `shared_ptr<T>(new T)`. Prefer it.
- The **deleter is type-erased** into the control block. It's *not* part of `shared_ptr`'s type: `shared_ptr<int>` with a lambda deleter and one with the default deleter are the same type and can sit in the same `vector`. (`unique_ptr` does it the other way round: zero overhead, the deleter is in the type.)
- A `unique_ptr` converts to a `shared_ptr` by move, so factories can return `unique_ptr` and callers decide whether they need to share. The reverse is impossible.
- Copying increments the count with an **atomic** operation, so counts are thread-safe. The **pointed-to object isn't** thread-safe: two threads writing to it still race (Chapter 22).
- `use_count()` is for debugging and logging. Don't build program logic on it.

`shared_ptr<float[]>` (an array) is supported since C++17: `std::shared_ptr<float[]>(new float[n])`.

---

## 14.7 `std::weak_ptr`: Observing Without Owning

`shared_ptr` has one famous failure mode: **reference cycles**. If A owns B and B owns A, the counts never reach zero:

```cpp
// weak_ptr.cpp — reference cycles leak; weak_ptr observes without owning
#include <cstdio>
#include <map>
#include <memory>
#include <string>

// ── 1. A cycle of shared_ptrs is never freed ───────────────────────
struct NodeStrong {
    const char* name;
    std::shared_ptr<NodeStrong> other;                 // owns its neighbour
    explicit NodeStrong(const char* n) : name(n) {}
    ~NodeStrong() { std::printf("    ~NodeStrong %s\n", name); }
};
struct NodeWeak {
    const char* name;
    std::weak_ptr<NodeWeak> other;                     // only observes its neighbour
    explicit NodeWeak(const char* n) : name(n) {}
    ~NodeWeak() { std::printf("    ~NodeWeak %s\n", name); }
};

// ── 2. A cache that doesn't keep entries alive by itself ───────────
struct Module {                                        // e.g. a compiled kernel module
    std::string name;
    explicit Module(std::string n) : name(std::move(n)) { std::printf("    compile %s\n", name.c_str()); }
    ~Module() { std::printf("    unload  %s\n", name.c_str()); }
};

class ModuleCache {
public:
    std::shared_ptr<Module> get(const std::string& name) {
        if (auto sp = cache_[name].lock()) {           // still alive somewhere? reuse it
            std::printf("    cache hit  %s\n", name.c_str());
            return sp;
        }
        auto sp = std::make_shared<Module>(name);      // expired or never built: build it
        cache_[name] = sp;                             // store a weak reference only
        return sp;
    }
private:
    std::map<std::string, std::weak_ptr<Module>> cache_;
};

int main() {
    std::printf("1a. strong cycle:\n");
    {
        auto a = std::make_shared<NodeStrong>("a");
        auto b = std::make_shared<NodeStrong>("b");
        a->other = b;
        b->other = a;
        std::printf("    use_count a=%ld b=%ld\n", a.use_count(), b.use_count());
    }
    std::printf("    (no destructors ran: both nodes leaked)\n");

    std::printf("1b. weak links:\n");
    {
        auto a = std::make_shared<NodeWeak>("a");
        auto b = std::make_shared<NodeWeak>("b");
        a->other = b;
        b->other = a;
        std::printf("    use_count a=%ld b=%ld\n", a.use_count(), b.use_count());
        if (auto peer = a->other.lock())               // lock(): get a shared_ptr if alive
            std::printf("    a's neighbour is %s\n", peer->name);
    }

    std::printf("2. weak_ptr after the object dies:\n");
    std::weak_ptr<int> w;
    {
        auto s = std::make_shared<int>(99);
        w = s;
        std::printf("    expired=%d, *lock()=%d\n", w.expired(), *w.lock());
    }
    std::printf("    expired=%d, lock() is %s\n", w.expired(), w.lock() ? "set" : "null");

    std::printf("3. a module cache with weak_ptr:\n");
    ModuleCache cache;
    {
        auto m1 = cache.get("gemm");
        auto m2 = cache.get("gemm");                   // shared, not recompiled
        std::printf("    m1 == m2? %s\n", m1 == m2 ? "yes" : "no");
    }                                                  // last user gone -> unloaded
    auto m3 = cache.get("gemm");                       // expired -> rebuilt
    std::printf("end of main\n");
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 weak_ptr.cpp -o weak_ptr && ./weak_ptr
```
```
1a. strong cycle:
    use_count a=2 b=2
    (no destructors ran: both nodes leaked)
1b. weak links:
    use_count a=1 b=1
    a's neighbour is b
    ~NodeWeak b
    ~NodeWeak a
2. weak_ptr after the object dies:
    expired=0, *lock()=99
    expired=1, lock() is null
3. a module cache with weak_ptr:
    compile gemm
    cache hit  gemm
    m1 == m2? yes
    unload  gemm
    compile gemm
end of main
    unload  gemm
```

Valgrind confirms the leak in 1a: `definitely lost: 40 bytes in 1 blocks` and `indirectly lost: 40 bytes in 1 blocks`.

A **`weak_ptr` observes** a `shared_ptr`-managed object **without keeping it alive**. It doesn't change the strong count. You can't dereference it directly. Instead you call `lock()`, which returns a `shared_ptr` if the object is still alive, or an empty one if it's gone. That check-and-acquire step is atomic, so there's no gap in which the object could die.

Use `weak_ptr` for:

- **Back-pointers** in shared structures (child → parent, observer → subject), which breaks cycles
- **Caches**: the `ModuleCache` above hands out shared modules but doesn't keep them alive on its own. When the last user releases `gemm`, it's unloaded. The next `get` rebuilds it. This is the pattern behind caches of compiled kernels, loaded textures and cuBLAS handles
- **"Is it still there?"** checks via `expired()`/`lock()`

---

## 14.8 What Sharing Costs

A reference count isn't free. Every copy of a `shared_ptr` does an atomic increment and decrement, and these are slow when several threads touch the same counter:

```cpp
// shared_cost.cpp — what reference counting costs, and how to avoid paying it
#include <chrono>
#include <cstdio>
#include <memory>
#include <thread>

struct Params { float scale = 1.0f; };

// noinline: force a real call per iteration, as in code spread over several files
[[gnu::noinline]] float by_value(std::shared_ptr<Params> p)       { return p->scale; }
[[gnu::noinline]] float by_cref(const std::shared_ptr<Params>& p) { return p->scale; }
[[gnu::noinline]] float by_ref(const Params& p)                   { return p.scale; }

template <class F>
double time_ms(F f) {
    auto t0 = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main() {
    const int N = 50'000'000;
    auto p = std::make_shared<Params>();
    volatile float sink = 0;                         // stop the loops being optimized away

    std::printf("one thread, %d calls:\n", N);
    double v = time_ms([&] { for (int i = 0; i < N; ++i) sink = sink + by_value(p); });
    double c = time_ms([&] { for (int i = 0; i < N; ++i) sink = sink + by_cref(p); });
    double r = time_ms([&] { for (int i = 0; i < N; ++i) sink = sink + by_ref(*p); });
    std::printf("  shared_ptr by value : %7.1f ms  (atomic ++ and -- per call)\n", v);
    std::printf("  shared_ptr by const&: %7.1f ms\n", c);
    std::printf("  const Params&       : %7.1f ms\n", r);

    // Two threads copying the SAME shared_ptr fight over one counter's cache line
    const int M = 20'000'000;
    auto copier = [M](const std::shared_ptr<Params>& src) {
        for (int i = 0; i < M; ++i) { std::shared_ptr<Params> tmp = src; (void)tmp; }
    };
    auto q = std::make_shared<Params>();
    double shared_counter = time_ms([&] {
        std::thread t1(copier, std::cref(p)), t2(copier, std::cref(p));
        t1.join(); t2.join();
    });
    double separate = time_ms([&] {
        std::thread t1(copier, std::cref(p)), t2(copier, std::cref(q));
        t1.join(); t2.join();
    });
    std::printf("two threads, %d copies each:\n", M);
    std::printf("  same shared_ptr     : %7.1f ms\n", shared_counter);
    std::printf("  different ones      : %7.1f ms\n", separate);
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 -pthread shared_cost.cpp -o shared_cost && ./shared_cost
```
```
one thread, 50000000 calls:
  shared_ptr by value :   289.1 ms  (atomic ++ and -- per call)
  shared_ptr by const&:   139.4 ms
  const Params&       :   143.3 ms
two threads, 20000000 copies each:
  same shared_ptr     :  1719.8 ms
  different ones      :   356.2 ms
```

(Numbers from this 2-vCPU machine; a second run gave 308.9 / 149.5 / 147.5 ms and 1432.6 / 372.6 ms.)

- **Passing by value doubles the cost** of a call (atomic `++`/`--` on each call). Passing `const shared_ptr&` or the object itself is as fast as a plain reference.
- **Two threads copying the same `shared_ptr` ran roughly 4–5× slower (3.8× in a second run)** than two threads copying different ones, because both cores fight over one cache line (the counter). This is the same false-sharing physics as Chapter 8's coalescing discussion, on the CPU side.

(libstdc++ only uses atomic instructions when the program is linked with threads. Single-threaded programs without `-pthread` get cheaper non-atomic counts. Don't depend on that.)

Choose in this order:

1. **Plain object or `std::vector`** (no pointer at all)
2. **`unique_ptr`**, the default for heap objects. 90%+ of owning pointers should be this
3. **`shared_ptr`**, only when ownership is *truly* shared and the lifetime of the last owner isn't known in advance

A good test: "can I name the one object that owns this?" If yes, use `unique_ptr` and hand out raw observers. `shared_ptr` is often a sign that ownership wasn't designed.

---

## 14.9 When Raw Pointers Are Still Correct

Raw pointers and references are the right type for **non-owning access**, and they're everywhere in GPU code:

```cpp
// raw_views.cpp — owners vs observers: when a raw pointer is exactly right
#include <cstdio>
#include <memory>
#include <vector>

// Observers: functions that only USE the data take raw pointers / references / spans.
// They work with ANY owner: unique_ptr, shared_ptr, vector, a stack array, device memory...
float sum(const float* x, int n) {                 // like a kernel: pointer + size
    float s = 0;
    for (int i = 0; i < n; ++i) s += x[i];
    return s;
}
void scale(float* x, int n, float a) { for (int i = 0; i < n; ++i) x[i] *= a; }

struct Layer {
    std::unique_ptr<float[]> weights;              // the owner
    int n;
    const float* view() const { return weights.get(); }   // non-owning access
};

int main() {
    auto owned = std::make_unique<float[]>(4);
    for (int i = 0; i < 4; ++i) owned[i] = float(i + 1);
    std::vector<float> vec{1, 2, 3, 4};
    float stack[4] = {1, 2, 3, 4};
    auto shared = std::shared_ptr<float[]>(new float[4]{1, 2, 3, 4});

    scale(owned.get(), 4, 2.0f);                   // pass the raw pointer: ownership stays put
    std::printf("sum(unique_ptr) = %.0f\n", sum(owned.get(), 4));
    std::printf("sum(vector)     = %.0f\n", sum(vec.data(), 4));
    std::printf("sum(stack)      = %.0f\n", sum(stack, 4));
    std::printf("sum(shared_ptr) = %.0f\n", sum(shared.get(), 4));

    Layer layer{std::make_unique<float[]>(3), 3};
    const float* w = layer.view();                 // fine while `layer` lives
    std::printf("layer weights sum = %.0f\n", sum(w, layer.n));

#ifdef DANGLE
    const float* dangling;
    {
        auto tmp = std::make_unique<float[]>(4);
        dangling = tmp.get();                      // observer outlives the owner...
    }
    std::printf("dangling[0] = %.1f\n", dangling[0]);   // use-after-free
#endif
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 raw_views.cpp -o raw_views && ./raw_views
```
```
sum(unique_ptr) = 20
sum(vector)     = 10
sum(stack)      = 10
sum(shared_ptr) = 10
layer weights sum = 0
```

`sum(const float* x, int n)` works with **every** kind of owner (a `unique_ptr`, a `vector`, a stack array and a `shared_ptr`) because it only needs to *see* the floats. It's also the shape of a CUDA kernel's parameter list.

The one danger: an observer that outlives its owner. Compile with `-DDANGLE -fsanitize=address`:

```
==269==ERROR: AddressSanitizer: heap-use-after-free on address 0x502000000090 ...
READ of size 4 at 0x502000000090 thread T0
    #0 0x55e846d10073 in main /home/claude/ch14/raw_views.cpp:44
freed by thread T0 here:
    #0 ... in operator delete[](void*)
    #1 ... std::default_delete<float []>::operator()<float>(float*) const
```

Smart pointers don't make `get()` pointers safe. They make *ownership* safe. A summary of what to use for what:

| You have… | Use |
|---|---|
| One owner of a heap object or array | `unique_ptr<T>` / `unique_ptr<T[]>` |
| Several owners, last one cleans up | `shared_ptr<T>` |
| A cache or back-link that must not keep things alive | `weak_ptr<T>` |
| A function that merely uses an object | `T&`, `const T&`, `T*` |
| An optional observer ("might be absent") | `T*` (nullable), as the pointer value is the optional |
| A buffer + length that a function reads or writes | `T*, size_t n` (or `std::span`, Chapter 19) |
| A kernel parameter | Raw `T*`: a smart pointer can't cross into device code |
| Memory you didn't allocate (a pointer into someone else's array, a mapped device address) | Raw `T*`. There is nothing to free |
| A stack object, a vector element, a member | None. Just use the object |

---

## 14.10 Lab Centerpiece: `unique_ptr<float[], Deleter>` on a Simulated Device ⭐

The curriculum lab: *create `unique_ptr<float[], Deleter>` that calls a custom "free" function. Simulate a device allocator with logging.*

`dev::malloc` / `dev::free` act like `cudaMalloc` / `cudaFree`: plain functions that hand out raw pointers, with a capacity limit and a log of every call. `DeviceDeleter` is a stateless functor. `make_device<T>(n)` is the `make_unique` of this world.

```cpp
// device_alloc.h — a simulated device allocator with logging (the Chapter 14 lab)
// dev_malloc / dev_free behave like cudaMalloc / cudaFree: plain C functions that
// hand out raw pointers. Everything else in the lab wraps them with unique_ptr.
#pragma once
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <new>

namespace dev {
inline bool verbose = true;
inline std::size_t capacity = std::size_t(256) << 20;     // a 256 MiB "device"
inline std::map<void*, std::size_t> live;                 // pointer -> bytes
inline std::size_t live_bytes = 0;
inline int n_malloc = 0, n_free = 0, n_bad_free = 0;

inline void* malloc(std::size_t bytes, const char* tag = "") {
    if (live_bytes + bytes > capacity) {
        if (verbose) std::printf("    [dev] malloc %8zu B %-8s FAILED (out of memory)\n", bytes, tag);
        return nullptr;
    }
    void* p = std::aligned_alloc(256, (bytes + 255) / 256 * 256);
    live[p] = bytes;
    live_bytes += bytes;
    ++n_malloc;
    if (verbose) std::printf("    [dev] malloc %8zu B %-8s -> %p\n", bytes, tag, p);
    return p;
}

inline void free(void* p) {
    if (!p) return;
    auto it = live.find(p);
    if (it == live.end()) {                               // double free or foreign pointer
        ++n_bad_free;
        std::printf("    [dev] free %p  ERROR: not a live device allocation\n", p);
        return;
    }
    if (verbose) std::printf("    [dev] free   %8zu B          <- %p\n", it->second, p);
    live_bytes -= it->second;
    live.erase(it);
    std::free(p);
    ++n_free;
}

inline void report(const char* when) {
    std::printf("  [dev %s] live=%zu (%zu B) mallocs=%d frees=%d bad_frees=%d\n",
                when, live.size(), live_bytes, n_malloc, n_free, n_bad_free);
}
}  // namespace dev

// ── The custom deleter: a stateless functor, so DevicePtr is as small as a raw pointer ──
struct DeviceDeleter {
    void operator()(void* p) const noexcept { dev::free(p); }
};

// unique_ptr<T[], Deleter>: array form (no operator* / ->, but operator[] — though on a
// REAL device you could not dereference it on the host at all)
template <class T>
using DevicePtr = std::unique_ptr<T[], DeviceDeleter>;

// Factory in the style of make_unique: allocate, check, wrap — nothing can leak in between
template <class T>
DevicePtr<T> make_device(std::size_t n, const char* tag = "") {
    void* p = dev::malloc(n * sizeof(T), tag);
    if (!p) throw std::bad_alloc();
    return DevicePtr<T>(static_cast<T*>(p));
}
```

```cpp
// lab_device_ptr.cpp — unique_ptr<float[], DeviceDeleter> over a logging device allocator
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>
#include "device_alloc.h"

// A "kernel": receives raw pointers only, never an owner
void saxpy_kernel(int n, float a, const float* x, const float* y, float* out) {
    for (int i = 0; i < n; ++i) out[i] = a * x[i] + y[i];
}

// Same deleter written as a function pointer and as a lambda, to compare
void dev_free_fn(float* p) { dev::free(p); }
auto dev_free_lambda = [](float* p) { dev::free(p); };

float run_saxpy(int n, bool fail_validation) {
    auto x   = make_device<float>(n, "x");
    auto y   = make_device<float>(n, "y");
    auto out = make_device<float>(n, "out");
    for (int i = 0; i < n; ++i) { x[i] = 1.0f; y[i] = 2.0f; }   // fake "upload"
    saxpy_kernel(n, 3.0f, x.get(), y.get(), out.get());
    if (fail_validation) throw std::runtime_error("validation failed");
    return out[0];
}                                                  // out, y, x freed here, in that order

int main() {
    std::printf("sizes: raw=%zu  functor=%zu  fnptr=%zu  lambda=%zu\n", sizeof(float*),
                sizeof(DevicePtr<float>),
                sizeof(std::unique_ptr<float[], void (*)(float*)>),
                sizeof(std::unique_ptr<float[], decltype(dev_free_lambda)>));

    std::printf("1. normal run:\n");
    std::printf("  result = %.1f\n", run_saxpy(1 << 20, false));
    dev::report("after 1");

    std::printf("2. exception after the kernel:\n");
    try { run_saxpy(1 << 20, true); }
    catch (const std::exception& e) { std::printf("  caught: %s\n", e.what()); }
    dev::report("after 2");

    std::printf("3. out of memory on the 3rd allocation:\n");
    try { run_saxpy(30 << 20, false); }            // 3 x 120 MiB > 256 MiB
    catch (const std::bad_alloc&) { std::printf("  caught: bad_alloc\n"); }
    dev::report("after 3");

    std::printf("4. ownership moves, release() and reset():\n");
    {
        auto a = make_device<float>(256, "a");
        DevicePtr<float> b = std::move(a);         // move: no allocation, no copy
        std::printf("  a is %s, b is %s\n", a ? "set" : "null", b ? "set" : "null");
        b.reset();                                 // free now, explicitly
        auto c = make_device<float>(256, "c");
        float* raw = c.release();                  // c no longer owns it...
        std::printf("  released %p: I must free it myself\n", (void*)raw);
        dev::free(raw);                            // ...so free it by hand
    }
    dev::report("after 4");

    std::printf("5. a vector of device buffers (one per layer):\n");
    dev::verbose = false;
    {
        std::vector<DevicePtr<float>> layers;
        for (int i = 0; i < 6; ++i) layers.push_back(make_device<float>(1 << 16));
        dev::report("6 layers");
    }
    dev::report("after 5");
    dev::verbose = true;

    std::printf("6. function-pointer and lambda deleters work the same way:\n");
    {
        std::unique_ptr<float[], void (*)(float*)> f(
            static_cast<float*>(dev::malloc(64, "fnptr")), dev_free_fn);
        std::unique_ptr<float[], decltype(dev_free_lambda)> l(
            static_cast<float*>(dev::malloc(64, "lambda")), dev_free_lambda);
    }
    dev::report("after 6");

    std::printf("7. the one bug unique_ptr cannot stop: two owners made from one raw pointer\n");
    {
        float* raw = static_cast<float*>(dev::malloc(64, "shared"));
        DevicePtr<float> p1(raw);
        DevicePtr<float> p2(raw);                  // WRONG: a second owner of the same pointer
    }
    dev::report("after 7");
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 lab_device_ptr.cpp -o lab_device_ptr && ./lab_device_ptr
```
```
sizes: raw=8  functor=8  fnptr=16  lambda=8
1. normal run:
    [dev] malloc  4194304 B x        -> 0x5589fa049300
    [dev] malloc  4194304 B y        -> 0x5589fa449400
    [dev] malloc  4194304 B out      -> 0x5589fa849500
    [dev] free    4194304 B          <- 0x5589fa849500
    [dev] free    4194304 B          <- 0x5589fa449400
    [dev] free    4194304 B          <- 0x5589fa049300
  result = 5.0
  [dev after 1] live=0 (0 B) mallocs=3 frees=3 bad_frees=0
2. exception after the kernel:
    [dev] malloc  4194304 B x        -> 0x5589fa449400
    [dev] malloc  4194304 B y        -> 0x5589fa849500
    [dev] malloc  4194304 B out      -> 0x5589fac49600
    [dev] free    4194304 B          <- 0x5589fac49600
    [dev] free    4194304 B          <- 0x5589fa849500
    [dev] free    4194304 B          <- 0x5589fa449400
  caught: validation failed
  [dev after 2] live=0 (0 B) mallocs=6 frees=6 bad_frees=0
3. out of memory on the 3rd allocation:
    [dev] malloc 125829120 B x        -> 0x7f256ebff100
    [dev] malloc 125829120 B y        -> 0x7f25673fe100
    [dev] malloc 125829120 B out      FAILED (out of memory)
    [dev] free   125829120 B          <- 0x7f25673fe100
    [dev] free   125829120 B          <- 0x7f256ebff100
  caught: bad_alloc
  [dev after 3] live=0 (0 B) mallocs=8 frees=8 bad_frees=0
4. ownership moves, release() and reset():
    [dev] malloc     1024 B a        -> 0x5589fa049400
  a is null, b is set
    [dev] free       1024 B          <- 0x5589fa049400
    [dev] malloc     1024 B c        -> 0x5589fa049400
  released 0x5589fa049400: I must free it myself
    [dev] free       1024 B          <- 0x5589fa049400
  [dev after 4] live=0 (0 B) mallocs=10 frees=10 bad_frees=0
5. a vector of device buffers (one per layer):
  [dev 6 layers] live=6 (1572864 B) mallocs=16 frees=10 bad_frees=0
  [dev after 5] live=0 (0 B) mallocs=16 frees=16 bad_frees=0
6. function-pointer and lambda deleters work the same way:
    [dev] malloc       64 B fnptr    -> 0x5589fa049900
    [dev] malloc       64 B lambda   -> 0x5589fa049b00
    [dev] free         64 B          <- 0x5589fa049b00
    [dev] free         64 B          <- 0x5589fa049900
  [dev after 6] live=0 (0 B) mallocs=18 frees=18 bad_frees=0
7. the one bug unique_ptr cannot stop: two owners made from one raw pointer
    [dev] malloc       64 B shared   -> 0x5589fa049900
    [dev] free         64 B          <- 0x5589fa049900
    [dev] free 0x5589fa049900  ERROR: not a live device allocation
  [dev after 7] live=0 (0 B) mallocs=19 frees=19 bad_frees=1
```

(The addresses differ from run to run. Valgrind and ASan + UBSan report a clean run.)

What to notice:

1. **Scenarios 1–3:** `run_saxpy` has no cleanup code. The three buffers are released in reverse order on success, on an exception and when the third allocation fails. After each, `live=0`. That's Chapter 12's pipeline, in 3 lines of ownership code.
2. **`make_device` checks before it wraps.** The pointer goes into a `unique_ptr` the instant `dev::malloc` returns, with nothing in between that could throw and leak it.
3. **Scenario 4:** `release()` hands the pointer back unfreed, a deliberate "escape hatch" for passing ownership to a C API that will free it later. After `release()` you're the owner again.
4. **Scenario 5:** a `std::vector<DevicePtr<float>>` works because `unique_ptr` is movable (Chapter 13). Six layers, six allocations, no copies, all freed.
5. **Scenario 6:** the three deleter styles behave the same, and the sizes line shows the difference: the function pointer makes the smart pointer twice as big.
6. **Scenario 7: `unique_ptr` can't protect you from yourself.** Two `unique_ptr`s built from the same raw pointer both think they're the owner. The simulated allocator catches the second `free` with `bad_frees=1`. Real `cudaFree` would return `cudaErrorInvalidValue`. The rule: **a raw pointer goes into exactly one owner, immediately** (that's what `make_device` and `make_unique` enforce).

> 🎯 **CUDA alert:** On a real GPU, `x[i] = 1.0f` from the host on a `cudaMalloc` pointer would crash: device memory isn't addressable from host code. The simulated device uses host memory so the lab can fill buffers. In real code, you'd `cudaMemcpy` the data in, or run a kernel to fill it. `unique_ptr<float[], D>::operator[]` exists for host arrays. For device pointers you'd use `unique_ptr<float, D>` (no `[]`) as in 14.11, and pass `.get()` to kernels.

---

## 14.11 The One-Liner for CUDA

The curriculum's CUDA connection: `std::unique_ptr<float, decltype(&cudaFree)>` is a common one-line RAII wrapper for device memory. Here it is on the fake runtime from Chapters 12–13, along with the better functor version, streams, and a `shared_ptr` for shared weights:

```cpp
// cuda_unique.cpp — smart pointers as one-line RAII for CUDA resources (fake runtime)
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#include "fake_cuda.h"                       // real GPU: #include <cuda_runtime.h>

// ── 1. The famous one-liner: the deleter is a pointer to cudaFree ───────────────
using CudaPtrFn = std::unique_ptr<float, decltype(&cudaFree)>;   // cudaError_t (*)(void*)

// ── 2. The better version: a functor (8 bytes, inlined, and it can report errors) ─
struct CudaFree {
    void operator()(void* p) const noexcept {
        if (cudaError_t e = cudaFree(p); e != cudaSuccess)
            std::fprintf(stderr, "cudaFree failed: %s\n", cudaGetErrorString(e));
    }
};
template <class T>
using cuda_unique_ptr = std::unique_ptr<T, CudaFree>;

template <class T>
cuda_unique_ptr<T> make_cuda_unique(std::size_t n) {
    void* p = nullptr;
    if (cudaError_t e = cudaMalloc(&p, n * sizeof(T)); e != cudaSuccess)
        throw std::runtime_error(std::string("cudaMalloc: ") + cudaGetErrorString(e));
    return cuda_unique_ptr<T>(static_cast<T*>(p));
}

// ── 3. Streams: cudaStream_t is already a pointer type, so own what it points to ─
struct StreamDestroy {
    void operator()(cudaStream_t s) const noexcept { cudaStreamDestroy(s); }
};
using StreamPtr = std::unique_ptr<std::remove_pointer_t<cudaStream_t>, StreamDestroy>;

StreamPtr make_stream() {
    cudaStream_t s = nullptr;
    if (cudaStreamCreate(&s) != cudaSuccess) throw std::runtime_error("cudaStreamCreate");
    return StreamPtr(s);                     // unique_ptr never calls the deleter on nullptr,
}                                            // so the moved-from guard of Ch 13 is built in

// A "kernel" takes raw pointers: what .get() returns
void fill_kernel(float* out, std::size_t n, float v) { for (std::size_t i = 0; i < n; ++i) out[i] = v; }

int main() {
    const std::size_t n = 1 << 20;
    std::printf("sizeof: fn-pointer deleter = %zu, functor deleter = %zu, stream ptr = %zu\n",
                sizeof(CudaPtrFn), sizeof(cuda_unique_ptr<float>), sizeof(StreamPtr));

    std::printf("1. unique_ptr<float, decltype(&cudaFree)>:\n");
    {
        float* raw = nullptr;
        cudaMalloc(reinterpret_cast<void**>(&raw), n * sizeof(float));
        CudaPtrFn d(raw, &cudaFree);         // must pass &cudaFree every time
        fill_kernel(d.get(), n, 1.0f);
        fake::report("inside ");
    }
    fake::report("after  ");

    std::printf("2. make_cuda_unique + a stream, moved into a struct:\n");
    struct Workspace {                       // Rule of Zero: movable, not copyable, no leaks
        cuda_unique_ptr<float> a, b;
        StreamPtr stream;
    };
    {
        Workspace ws{make_cuda_unique<float>(n), make_cuda_unique<float>(n), make_stream()};
        Workspace moved = std::move(ws);     // hands over 2 pointers + 1 stream, nothing else
        std::vector<float> host(n);
        fill_kernel(moved.a.get(), n, 2.5f);
        cudaMemcpy(host.data(), moved.a.get(), n * sizeof(float), cudaMemcpyDeviceToHost);
        std::printf("  host[0] = %.1f, ws.a is %s\n", host[0], ws.a ? "set" : "null");
        fake::report("inside ");
    }
    fake::report("after  ");

    std::printf("3. shared_ptr: one weight buffer used by two inference sessions\n");
    {
        std::shared_ptr<float> weights(make_cuda_unique<float>(n));   // unique -> shared, keeps CudaFree
        std::shared_ptr<float> session_a = weights, session_b = weights;
        weights.reset();
        std::printf("  use_count = %ld\n", session_a.use_count());
        session_a.reset();
        fake::report("1 left ");
    }
    fake::report("after  ");

    std::printf("4. out of memory is an exception, and nothing leaks:\n");
    try {
        auto a = make_cuda_unique<float>(200 << 20);                  // 800 MiB
        auto b = make_cuda_unique<float>(200 << 20);                  // exceeds the 1 GiB fake GPU
    } catch (const std::exception& e) {
        std::printf("  caught: %s\n", e.what());
    }
    fake::report("after  ");
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 cuda_unique.cpp -o cuda_unique && ./cuda_unique
```
```
sizeof: fn-pointer deleter = 16, functor deleter = 8, stream ptr = 8
1. unique_ptr<float, decltype(&cudaFree)>:
[fake GPU inside ] live: 1 allocs, 0 streams | mallocs=1 frees=0 memcpys=0 (0 MiB)
[fake GPU after  ] live: 0 allocs, 0 streams | mallocs=1 frees=1 memcpys=0 (0 MiB)
2. make_cuda_unique + a stream, moved into a struct:
  host[0] = 2.5, ws.a is null
[fake GPU inside ] live: 2 allocs, 1 streams | mallocs=3 frees=1 memcpys=1 (4 MiB)
[fake GPU after  ] live: 0 allocs, 0 streams | mallocs=3 frees=3 memcpys=1 (4 MiB)
3. shared_ptr: one weight buffer used by two inference sessions
  use_count = 2
[fake GPU 1 left ] live: 1 allocs, 0 streams | mallocs=4 frees=3 memcpys=1 (4 MiB)
[fake GPU after  ] live: 0 allocs, 0 streams | mallocs=4 frees=4 memcpys=1 (4 MiB)
4. out of memory is an exception, and nothing leaks:
  caught: cudaMalloc: out of memory
[fake GPU after  ] live: 0 allocs, 0 streams | mallocs=5 frees=5 memcpys=1 (4 MiB)
```

(Valgrind reports a clean run.)

What the four scenarios show:

1. **The one-liner works, with a cost.** `decltype(&cudaFree)` makes the pointer 16 bytes (it stores the function pointer), and every constructor needs `&cudaFree`. It also **ignores `cudaFree`'s return value**, so errors vanish silently.
2. **The functor version (`CudaFree`)** is 8 bytes, can't be forgotten at construction, and reports failures. `StreamPtr` applies the same idea to `cudaStream_t`: since the handle is already a pointer, `unique_ptr<std::remove_pointer_t<cudaStream_t>, StreamDestroy>` owns the thing it points to. A `Workspace` struct holding two buffers and a stream is **movable and non-copyable with no code written** (Rule of Zero from Chapter 12 + moves from Chapter 13).
3. **`shared_ptr` from a `unique_ptr`:** the weight buffer was allocated once (`mallocs` went up by 1), shared by two "sessions", and freed once when the last reference dropped. The `CudaFree` deleter travelled into the control block automatically.
4. **Out-of-memory is an exception and leaks nothing**: the first `make_cuda_unique` was released during unwinding.

### `unique_ptr` wrapper or your own class?

| | `unique_ptr<T, CudaFree>` | `DeviceBuffer<T>` (Chapter 13) |
|---|---|---|
| Lines of code | ~10 for all resource types | ~60 per resource type |
| Knows its **size** | ✗ (you carry `n` separately) | ✓ |
| Bounds-checked `upload()`/`download()` | ✗ | ✓ |
| Moves, no copies, no leaks | ✓ | ✓ |
| Works for streams, events, handles | ✓ (one alias each) | needs a class each |
| Best for | Quick temporaries, handles, prototypes | The central buffer type of a project |

Many real codebases do both: `unique_ptr` with deleters for handles (`cublasHandle_t`, `cudnnHandle_t`, streams) and a small `DeviceBuffer` class for typed, sized memory. The class can even hold a `unique_ptr<T, CudaFree>` plus a size as members, so it follows the Rule of Zero and gets correct moves for free.

> 🎯 **CUDA alert:** On a real GPU:
> - **Kernels only receive raw pointers.** `<<<grid, block>>>(d.get(), n)`. A `unique_ptr` is a host object with a destructor and can't be passed to a `__global__` function.
> - **`cudaFree` is a function with one overload in the C API**, so `decltype(&cudaFree)` compiles. Overloaded or templated CUDA wrappers (some `cudaMalloc` helpers in `cuda_runtime.h` are templates) need a functor.
> - **`cudaFreeHost`, `cudaFreeArray`, `cudaFreeAsync`** are different deleters for different allocation kinds. Pinned memory from `cudaMallocHost` must be released with `cudaFreeHost`, not `cudaFree`. Encode the kind in the type with one alias per kind (`PinnedPtr<T>`, `DevicePtr<T>`), so mixing them is a compile error.
> - **Order of destruction and streams:** `cudaFree` synchronizes the device. For stream-ordered code, use `cudaMallocAsync`/`cudaFreeAsync` with a **stateful deleter** that stores the stream, which is a legitimate reason to have deleter state (16 bytes).
> - **Don't make global/static smart pointers to GPU memory.** They're destroyed after `main` returns, possibly after the CUDA runtime shut down (Chapters 11–12).
> - **Thrust and libraries** already manage their own memory: `thrust::device_vector` is an RAII owner. Use smart pointers for what libraries *don't* wrap.

---

## 14.12 CUDA Connection

| Chapter 14 concept | CUDA |
|---|---|
| `unique_ptr<T, Deleter>` | `unique_ptr<float, CudaFree>`: one-line RAII for `cudaMalloc` memory |
| Custom deleter | `cudaFree`, `cudaFreeHost`, `cudaStreamDestroy`, `cudaEventDestroy`, `cublasDestroy`, `cudnnDestroy` |
| Functor / captureless lambda deleter | 8-byte handle: same size as the raw pointer |
| Stateful deleter | Stream or device ID stored in the deleter (`cudaFreeAsync(ptr, stream)`) |
| `release()` / `get()` | Hand a pointer to a C API / pass it to a kernel |
| `shared_ptr` + control block | Weights or textures shared by several sessions or streams |
| `weak_ptr` | Caches of loaded modules, compiled kernels or cuBLAS handles |
| `shared_ptr` cost | Don't share per-element or per-launch; share large long-lived objects |
| Raw pointer = non-owning view | **Every kernel parameter** is a raw pointer; the owner stays on the host |
| `unique_ptr<Base>` | Runtime-selected CPU / GPU / multi-GPU backends |
| Move-only owners in containers | `std::vector<unique_ptr<float, CudaFree>>` for per-layer buffers |

---

## Hands-On Labs

```bash
mkdir -p ~/cpp-for-cuda/ch14 && cd ~/cpp-for-cuda/ch14
```

Build with `g++ -std=c++17 -Wall -Wextra -O2`. Check memory with `-fsanitize=address,undefined` or `valgrind --leak-check=full`. Add `-pthread` where threads are used.

### Lab 1 — `unique_ptr` Basics

1. Run `unique_basics.cpp`. Add print statements to confirm exactly when each `Tensor` is destroyed.
2. Replace every `std::make_unique` with `std::unique_ptr<Tensor>(new Tensor(...))` and back. What does `make_unique` still do better in C++17? (In C++11/14 it was also safer in calls like `f(std::unique_ptr<A>(new A), g())`, where `g()` could throw between the `new` and the wrap.)
3. Pass a `unique_ptr` by value without `std::move` and read the compile error. Then pass by `const unique_ptr&` and explain why it works but is poor style.
4. Write `std::unique_ptr<float[]> load_file(const char* path, size_t& n)` that reads a binary file into a `make_unique<float[]>` array and returns it. Use it, then confirm zero leaks with valgrind.

### Lab 2 — Polymorphic Ownership

1. Run `backend.cpp` with each argument. Remove `virtual` from `~Backend()` and rerun under valgrind and `-fsanitize=address`. What goes wrong?
2. Add a third backend `MultiGpuBackend` that owns a `std::vector<std::unique_ptr<Backend>>` of per-device sub-backends and splits `saxpy` across them. Which Chapter 12 rule makes it need no destructor?
3. Add `std::unique_ptr<Backend> clone() const` to the interface (the "virtual copy constructor" idiom) and implement it in each backend.

### Lab 3 — Custom Deleters

1. Run `deleters.cpp`. Add a fifth deleter, a capturing lambda `[tag](Handle* h){...}`, and check `sizeof`. Explain the number.
2. Build the `FILE*` example with `decltype(&std::fclose)` (`-DTRY_FCLOSE_PTR`) and read the warning. Then compile with `-std=c++20` and see if it still works on your compiler.
3. Write `using MallocPtr = std::unique_ptr<T, FreeDeleter>` as a template alias, plus `make_malloc<T>(n)` that returns `MallocPtr<T>` aligned to 64 bytes with `aligned_alloc`. Check alignment with `reinterpret_cast<uintptr_t>`.
4. Make a deleter that **counts** how many times it ran (a global counter) and prove with an exception that it runs exactly once per owner.

### Lab 4 — `shared_ptr` and `weak_ptr`

1. Run `shared_basics.cpp`. Print `use_count()` after each statement in section 1 and draw the control block's count over time.
2. Make the three `Session` objects share weights, then remove the sessions one by one in a different order each time. Does the order matter?
3. Run `weak_ptr.cpp`. Build the leaking cycle in a `Parent`/`Child` pair (parent owns children in a `vector<shared_ptr<Child>>`, child stores a pointer to parent). Show the leak with valgrind, then fix it with `weak_ptr` and confirm the destructors run.
4. Extend `ModuleCache` with a method that counts live modules by checking which `weak_ptr`s aren't expired. Then add one that removes expired entries.

### Lab 5 — Cost of Sharing

1. Run `shared_cost.cpp` three times. Compare the variance of the single-thread and two-thread numbers.
2. Compile without `-pthread` and run it (comment out the threaded part). What changes for the by-value case? (Hint: libstdc++ checks whether threads are in use.)
3. Add a test that passes a `unique_ptr` observed as `Params*` through `by_ptr(const Params*)`. Rank all four styles.

### Lab 6 — Simulated Device Allocator ⭐

1. Type in `device_alloc.h` and `lab_device_ptr.cpp`. Run them under valgrind and ASan + UBSan.
2. Add `make_device_zeroed<T>(n)` that also fills the memory with zeros through a simulated `dev::memset`.
3. Change `DeviceDeleter` to hold a **device ID** and print it when freeing. Make `make_device<T>(n, dev_id)` pass it along. Check `sizeof(DevicePtr<float>)` and explain it.
4. Write `struct Model { std::vector<DevicePtr<float>> layers; }` and a function `Model build(const std::vector<size_t>& sizes)`. Make the 4th allocation fail and show that the first 3 are released.
5. Reproduce scenario 7's double free, then prevent it by wrapping the raw pointer in a single factory, so the only way to get a `DevicePtr` is `make_device`.

### Lab 7 — CUDA Smart Pointers ⭐

1. Type in `cuda_unique.cpp` and `fake_cuda.h`, then run them.
2. Add `PinnedPtr<T>` using fake `cudaMallocHost`/`cudaFreeHost` functions (with tracking, as in Chapter 12). Show that handing a pinned pointer to a `DevicePtr` is a compile error because the types differ.
3. Add `EventPtr` for `cudaEvent_t` and use two events with a `StreamPtr` to time a "kernel".
4. Write `class DeviceArray { cuda_unique_ptr<float> ptr_; size_t n_; ... }` with `upload`, `download`, `size()`, `span()`. Check with `static_assert` that it's nothrow-movable and non-copyable, and that it needs no special members written.
5. *(Real GPU)* Replace the fake header with `<cuda_runtime.h>`, replace `fill_kernel` with a `__global__` kernel launched on `.get()`, and run under `compute-sanitizer --leak-check full`.

---

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| Two smart pointers built from one raw pointer | Double free (`cudaErrorInvalidValue`) | Wrap each raw pointer in exactly one owner, immediately (`make_unique`) |
| Using `new`/`delete` in ordinary code | Leaks on exceptions and early returns | `make_unique` / `make_shared` |
| `delete`-ing (or `cudaFree`-ing) a `get()` pointer | Double free when the owner dies | `get()` is for observing and kernels only |
| Keeping a `get()` pointer after the owner is gone | Use-after-free | Observers must not outlive owners |
| `release()` and forgetting to free | Leak | Only use `release()` when handing ownership to something that frees it |
| `const unique_ptr<T>&` / `shared_ptr` parameters that merely observe | Ties callers to your ownership choice | Take `T&` / `T*` |
| Passing `shared_ptr` by value in hot paths | 2× call overhead; atomic contention across threads | Pass `const shared_ptr&` or the object itself |
| Shared ownership in both directions | Reference cycle, silent leak | `weak_ptr` for back-references |
| Base class without a virtual destructor behind `unique_ptr<Base>` | Derived part never destroyed | `virtual ~Base() = default;` |
| `make_unique<float[]>(n)` for huge arrays you'll overwrite | Wasted time zero-filling | C++20: `std::make_unique_for_overwrite<float[]>(n)` |
| Deleter that throws | `std::terminate` | `noexcept` deleters; log instead |
| `unique_ptr<T, void(*)(T*)>` everywhere | 16-byte pointers, indirect calls | A stateless functor or captureless lambda |
| Wrong deleter for the allocation (`cudaFree` on `cudaMallocHost` memory) | Errors or corruption | One type alias per allocation kind |
| Making `shared_ptr` from `this` | Two independent control blocks → double delete | `std::enable_shared_from_this` (or avoid) |
| Smart pointer passed into a `__global__` function | Compile error | Pass `.get()` |

---

## Exercises

**Easy**
1. What's the difference between an owner and an observer? Which smart pointer or raw type would you use for each?
2. Why is `sizeof(unique_ptr<T>)` equal to `sizeof(T*)` while `sizeof(shared_ptr<T>)` is twice that?
3. What does `p.release()` do, and how does it differ from `p.reset()`?
4. A function reads a buffer and returns a number. Should its parameter be `unique_ptr<float[]>`, `const unique_ptr<float[]>&`, or `const float*`? Why?

**Medium**
5. Write `template <class T> using HostPtr = std::unique_ptr<T[], FreeDeleter>;` with `make_host<T>(n)` using `aligned_alloc(256, ...)`, the same alignment `cudaMalloc` gives (Chapter 8). Compare its size and speed with `HostBuffer<T>`.
6. Implement a function `std::vector<std::unique_ptr<Backend>> make_all_backends()` and call `saxpy` on each. Explain every ownership transfer.
7. Show with a small program why `f(std::shared_ptr<T>(new T), g())` could leak in old C++ standards when `g()` throws, and how `make_shared` fixes it.
8. Write a `ResourceCache<Key, Resource>` using `std::map<Key, std::weak_ptr<Resource>>` that builds resources on demand via a factory function passed to `get()`. Test it with 3 keys and prove that resources are rebuilt after their last user is gone.

**Challenging**
9. Implement your own `unique_ptr<T, Deleter>` with `get`, `release`, `reset`, `operator*`, `operator->`, `operator bool`, move operations and a deleter stored using the **empty base optimization** (inherit from `Deleter`) so a stateless deleter costs nothing. Verify `sizeof(MyUnique<int, Functor>) == sizeof(int*)`. (Preview of Chapter 16.)
10. Implement a minimal `shared_ptr<T>` with an atomic count in a heap control block, copy, move, and a custom deleter stored via type erasure (a virtual function in a control-block base class). Test with the fake GPU tracker that a shared device buffer is freed exactly once however many copies exist, including copies made on two threads.

---

## Quiz

1. State the "owner vs observer" rule for raw pointers and smart pointers.
2. What can you do with a `unique_ptr` that you can't do with a raw pointer, and vice versa?
3. How do you give up ownership from a `unique_ptr`? What must you do next?
4. What's the size of `unique_ptr<float, decltype(&cudaFree)>` and why? How can you shrink it?
5. When does a `unique_ptr` call its deleter and when doesn't it?
6. Why must `Backend` have a virtual destructor in `unique_ptr<Backend>`?
7. What's in a `shared_ptr`'s control block? Why is `make_shared` faster than `shared_ptr<T>(new T)`?
8. What is a reference cycle? Why doesn't `shared_ptr` free it, and how does `weak_ptr` fix it?
9. What does `weak_ptr::lock()` return, and why is it better than `expired()` followed by dereferencing?
10. Why does passing a `shared_ptr` by value slow a program down, and why is it worse with several threads?
11. Is the deleter part of a `unique_ptr`'s type? Of a `shared_ptr`'s type? What's the consequence of each?
12. Give three situations where a raw pointer is still the right choice.
13. In scenario 7 of the lab, why can't `unique_ptr` prevent the double free?
14. Why can a CUDA kernel not take a `unique_ptr` parameter, and what does it take instead?

<details>
<summary><b>Answers</b></summary>

1. Owning pointers should be smart pointers (or RAII classes) so lifetime is automatic; raw pointers and references are for non-owning access and never `delete`/`free` anything.
2. A `unique_ptr` frees its object automatically, so it can't leak on exceptions or early returns, and it documents ownership. But it can't be copied, only moved. A raw pointer can be copied and compared freely, can point into the middle of an array or at memory someone else owns, and can be passed to C APIs and kernels.
3. `release()` returns the raw pointer and makes the `unique_ptr` null, without deleting. You're now responsible for freeing it (or handing it to a new owner).
4. 16 bytes: the pointer plus the stored function pointer. Use a stateless functor (or captureless lambda) deleter, so the deleter is an empty type and the size becomes 8.
5. It calls the deleter on destruction, `reset()`, and move-assignment over a non-null target, whenever the stored pointer is non-null. It never calls it on a null pointer (so moved-from objects are safe).
6. The object is deleted through a `Backend*`. Without a virtual destructor, only `~Backend` runs and the derived class's destructor (e.g. destroying a GPU context) is skipped: undefined behavior.
7. Strong and weak reference counts, the deleter, and the allocator. `make_shared` allocates the object and the control block in one heap allocation instead of two.
8. A set of `shared_ptr`s that own each other in a loop, so each count stays ≥ 1 and nothing is destroyed. A `weak_ptr` doesn't contribute to the strong count, so making one direction of the link weak lets the counts reach zero.
9. A `shared_ptr` that is non-empty if the object is still alive, empty otherwise. The check and the acquisition happen atomically. With `expired()` then dereference, the object could be destroyed by another thread in between.
10. Each copy does an atomic increment and decrement. With several threads sharing one counter, the cores keep invalidating each other's copy of that cache line, which made the shared-counter case roughly 4× slower in our measurements.
11. For `unique_ptr`: yes (zero overhead and the deleter can be inlined, but different deleters make different types). For `shared_ptr`: no, it's type-erased into the control block, so differently-deleted `shared_ptr<T>`s are the same type, at the cost of the control block and an indirect call.
12. Any three of: non-owning function parameters; pointing into memory owned elsewhere (e.g. into a vector or a mapped device address); optional observers; kernel parameters; C API interop.
13. Both `unique_ptr`s were constructed from the same raw pointer, and each correctly believes it is the unique owner. The type system can't know the pointer is already owned. The only defense is discipline: put every raw pointer into exactly one owner immediately (factory functions).
14. Kernel parameters are copied byte-for-byte to the device, and a `unique_ptr` is a host object with a destructor that calls a host API. Kernels take raw device pointers (from `.get()`), spans or plain structs.

</details>

---

## Cheat Sheet

```cpp
#include <memory>

// ── unique_ptr: the default owner ────────────────────────────────
auto p  = std::make_unique<T>(args...);        // one object
auto a  = std::make_unique<float[]>(n);        // array, zero-initialized
p->f(); *p; a[i];  p.get();  p.reset();  T* raw = p.release();  if (p) {...}
auto q = std::move(p);                         // transfer; p is now null
void consume(std::unique_ptr<T> x);            // takes ownership: consume(std::move(p))
void use(const T& x);                          // observes:        use(*p)
std::unique_ptr<Base> b = std::make_unique<Derived>();   // needs virtual ~Base()

// ── Custom deleters ──────────────────────────────────────────────
struct Free { void operator()(void* p) const noexcept { std::free(p); } };   // size 8
auto lam = [](Handle* h) { lib_close(h); };                                   // size 8
std::unique_ptr<Handle, decltype(lam)>    h1(lib_open(), lam);
std::unique_ptr<Handle, void (*)(Handle*)> h2(lib_open(), lib_close);         // size 16
std::unique_ptr<float, decltype(&cudaFree)> d(raw, &cudaFree);                // size 16, ignores errors

// ── shared_ptr / weak_ptr ────────────────────────────────────────
auto s = std::make_shared<T>(args...);         // 1 allocation (object + control block)
auto s2 = s;  s.use_count();                   // atomic ++ / --
std::weak_ptr<T> w = s;                        // observes, no ownership
if (auto sp = w.lock()) {...}                  // alive? get a shared_ptr
std::shared_ptr<int> sh = std::move(uniq);     // unique -> shared (one way only)

// ── Choosing ─────────────────────────────────────────────────────
//   plain object / vector  >  unique_ptr  >  shared_ptr
//   observe: T&, const T&, T*      kernels: raw T*
```

| Host (this chapter) | CUDA |
|---|---|
| `unique_ptr<T, Deleter>` | `unique_ptr<T, CudaFree>` (device memory), `StreamPtr`, `EventPtr`, `CublasHandlePtr` |
| `make_unique` | `make_cuda_unique<T>(n)`: `cudaMalloc` + wrap in one step |
| `get()` | Pointer passed to `<<<…>>>` kernels and C APIs |
| Functor deleter (8 B) | Same size as a bare device pointer |
| Stateful deleter | Stream / device ID for `cudaFreeAsync` |
| `shared_ptr` | Weights shared by sessions, last user frees |
| `weak_ptr` | Module / kernel / handle caches |
| `unique_ptr<Base>` | Runtime-selected backends |
| `release()` | Hand a pointer to a library that frees it |

---

**Next:** Chapter 15 — Operator Overloading and Small Math Types
