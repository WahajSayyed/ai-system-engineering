# CS149: Parallel Computing — Lecture 11
## Wrapping Up Spark, and an Introduction to Cache Coherence

> Course: Stanford CS149 (Parallel Computing)
> Topics: (1) Spark/RDD fusion, fault tolerance, scale-up vs. scale-out; (2) Cache review + Cache Coherence (through the MSI protocol setup — continued next lecture)

---

## 0. Housekeeping

- Lecture ordering got shuffled: DNN-optimization content (Lecture 10) was originally scheduled later, but Assignment 3/4 timing shifted, so it came earlier than planned. No major content impact — just an FYI on why the sequence feels slightly out of order.

---

## PART 1: Finishing Spark

### 1.1 Recap: Why Spark Exists

- **Cluster computing recap:** independent nodes, each with its own OS and independent memory, communicating via **message passing** (not shared memory).
- **Motivating problem:** applications that make heavy use of **intermediate data** — e.g., iterative algorithms, or repeated ad-hoc queries over the same dataset.
- **MapReduce's fault-tolerance mechanism:** write intermediate data to **HDFS** (Hadoop Distributed File System), which is fault-tolerant via replication — but disk is roughly **100x slower** than memory, so this is a poor fit for iterative/interactive workloads.
- **Spark's key abstraction: RDD (Resilient Distributed Dataset)** — a read-only, ordered collection of records, built via a chain of **transformations** from data originally loaded from HDFS (e.g., extract lines → filter mobile views → filter Safari views → count). An **action** (like `count`) produces a final result (e.g., a scalar) rather than another RDD.

### 1.2 Locality Optimization #1: Fusion

- Two major mechanisms for optimizing locality (both already seen in the DNN lecture): **fusion** and **tiling**.
  - **Fusion** minimizes external memory accesses and increases arithmetic intensity by combining operations so intermediate results never leave fast memory. (Directly analogous to the Flash Attention example — a combination of fusion and tiling.)
- **Why RDDs enable fusion:** Spark transformations are bulk, declarative operations, so the Spark runtime can analyze the full chain and decide how to execute it efficiently — e.g., fusing "load lines → lowercase → filter mobile views → count" into a single pass that reads one line at a time and keeps everything else resident in memory, instead of materializing each intermediate RDD.

### 1.3 Narrow vs. Wide Dependencies

- **Narrow dependency:** each partition of a derived RDD depends on only a **single** partition of its parent RDD (e.g., `lower` partition 0 depends only on `lines` partition 0). This is what allows fusion — the whole chain can run locally on one node with **no cross-node communication**.
- **Wide dependency:** a partition of the derived RDD depends on **multiple** partitions across different nodes (e.g., `groupByKey`, which needs data from every partition to form groups). Wide dependencies require communication and **block fusion**.

#### Example: Avoiding Communication on a Join

- A naive `join` between two RDDs generally requires all-to-all communication, since any key could exist in any partition of either RDD.
- **Optimization:** if both RDDs are partitioned using the **same hash partitioner** (so a given key always lands in the same partition number in both RDDs), the join becomes a **narrow dependency** — the Spark runtime detects the matching partitioners and can fuse the join without cross-node communication.
- **Caveat raised in discussion:** this doesn't address potential **load imbalance** (a key with far more entries in one RDD than the other) — communication avoidance and load balance are separate concerns; communication cost is usually the bigger first-order issue.

### 1.4 Fault Tolerance via Lineage

- **Lineage** = the log of deterministic, functional transformations that describe how to (re)construct any RDD, starting from the original HDFS-backed data.
- Because RDDs are **read-only** and transformations are **functional** (never mutate inputs), any RDD can always be **recomputed** from the persisted (replicated, fault-tolerant) source data plus its lineage.
- **Why not materialize every intermediate RDD?** Only materialize what the user actually asked for; other intermediates can be recomputed on demand — you fuse as much as possible and avoid unnecessarily persisting data the user didn't request.
- **Recovery example:** if a node crashes mid-computation and some partitions are lost, Spark **replays the lineage** (the coarse-grained log of transformations) starting from the replicated source data to regenerate exactly the lost partitions — no need to re-run the entire job from scratch.
  - The lineage/log itself is tracked by a (presumably reliable/replicated) master node.
- **Boundary of the abstraction:** if you write code that breaks Spark's functional/immutable model (e.g., mutating inputs directly instead of using RDD transformations), you lose Spark's fault-tolerance guarantees — "you're on your own."

### 1.5 Performance: Spark vs. Hadoop

- Benchmark examples from the original Spark paper (~2012): **logistic regression** and **k-means**.
- **Hadoop:** first iteration ~80 seconds; subsequent iterations don't improve much, since each iteration requires an HDFS read *and* write. A binary (vs. text) in-memory representation helps marginally but disk access is still required.
- **Spark:** only needs the initial HDFS read; results are written straight to memory, so subsequent iterations are dramatically faster — **roughly 1–2 orders of magnitude** speedup, consistent with the memory-vs-disk bandwidth gap discussed earlier in the course.
- **Ecosystem:** Spark's RDD abstraction underlies several higher-level, domain-specific frameworks:
  - **Spark SQL** — database-style query processing.
  - **MLlib** — distributed machine learning.
  - **GraphX** — graph analytics (e.g., BFS-style operations, used in earlier iterations of this course's assignments).

### 1.6 Scale Up vs. Scale Out — And a Word of Caution

- **Scale out:** connecting independent nodes/servers over a network (no shared memory) — this is what Spark/distributed systems target.
- **Scale up:** connecting multiple cores within a **shared-memory** system (the model used throughout most of the rest of this course).
- **Motivation for scale-out systems:** handling datasets too large to fit in a single server's memory.
  - A single modern server might have on the order of **0.5–2 TB** of main memory.
- **Caution — don't over-apply distributed systems:** studies sometimes used datasets that easily fit in memory on one machine (e.g., ~5.7 GB Twitter graph, ~14.7 GB synthetic graph), yet still ran them on distributed frameworks.
  - Example data point: 20 iterations of PageRank on an in-memory-sized graph ran on **128 cores** via Spark but was still **~2x slower** than a single-threaded run — the distributed-system overhead outweighed the benefit.
- **Quote (paraphrased):** researcher Frank McSherry has criticized the big-data-systems community for prioritizing scalability as a goal in itself, sometimes creating overheads and then building elaborate mechanisms just to reduce those self-inflicted overheads — arguing that raw performance, not scalability alone, should be the primary metric.
- **Practical takeaway:** if your data doesn't actually require a distributed system (i.e., it fits comfortably in a single machine's memory), a single well-optimized machine will typically outperform a distributed cluster for that workload. Distributed systems make sense once you're dealing with hundreds of terabytes or more.

---

## PART 2: Introduction to Cache Coherence

### 2.1 Why This Matters

- Cache coherence has both **performance** and **correctness** implications, and directly affects how software developers must reason about shared-memory parallel programs.
- On modern chips, a large fraction of die area (30%+) is dedicated to cache — reflecting how critical locality/caching is to performance (off-chip memory access can cost hundreds of cycles of stalled compute).

### 2.2 Cache Review: The Three C's of Cache Misses

Quick review building on earlier lectures, using a 16-value array example and a generic cache-line-based cache:

- **Cache line:** a block of contiguous bytes/words moved as a unit. Reasons for cache lines:
  1. Exploit **spatial locality**.
  2. More efficient/cheaper to implement cache coherence and to move data in bulk (matches DRAM's bulk data-path granularity) than moving individual words.
- **Cold miss:** the very first access to an address — the cache has never seen it, so it can't possibly be present ("the cache is cold" with respect to that address).
- **Spatial locality example patterns:** sequential data access, and also **instruction fetch streams** (not just data).
- **Temporal locality example patterns:** repeatedly accessing the same address — e.g., a loop counter variable, or repeated stack accesses during recursive calls.
- **Capacity miss:** when the working set exceeds what the cache can hold, forcing eviction/replacement of a line that will be needed again later.
- **Conflict miss (the "third C"):** from the **three C's model** (cold, capacity, conflict), attributed to researcher **Mark Hill**.
  - Caches limit **associativity** — the number of possible locations ("ways") a given line can occupy — to make lookups cheap.
  - **Worked example (Intel Skylake, as in the "myth" cluster machines):**
    - L1 data cache: 32 KB, **8-way set associative**, per core.
    - L2 cache: per core, connected via a **ring interconnect** across cores.
    - L3 cache: shared, 8 MB.
    - Cache-line size: 64 bytes → a 32 KB L1 cache holds **512 lines**.
    - Fully associative lookup would mean checking all 512 possible locations for a given line — expensive. Limiting to **8 ways** means only 8 locations need to be checked, but this causes extra misses (conflict misses) that wouldn't occur with full associativity, when multiple lines competing for the same limited "buckets" evict each other even though the cache isn't globally full.
  - **Trade-off:** higher set-associativity → lower conflict-miss rate, but more expensive/complex lookup hardware. (Discussion noted this doesn't necessarily scale monotonically with cache size across a real design — e.g., set-associativity choices for L1/L2/L3 aren't simply "bigger cache → higher associativity.")

### 2.3 Cache Line Anatomy and Write Policies

- A cache line has two parts:
  - **Data** — the actual cached bytes.
  - **Metadata** — including:
    - **Tag**: encodes the memory address (line) that this cached data corresponds to. Caches are best thought of as **content-addressable**: given an address from the processor, the cache compares it against all stored tags to determine hit/miss — the internal array index/location doesn't matter, only whether some line's tag matches.
    - **Dirty bit**: indicates whether the cached copy has been modified relative to main memory.

- **Write-back vs. write-through:**
  - **Write-through:** every write to the cache is also immediately written to main memory. No dirty bit needed, since memory is always up to date.
  - **Write-back:** writes only update the cache (setting the dirty bit); the update is propagated to main memory later, typically when the line is evicted/replaced.

- **Write-allocate vs. no-write-allocate:**
  - On a **write miss**, write-allocate says: fetch the full line from memory (like a read miss) and then apply the write on top of it, so the rest of the line's bytes stay valid/coherent — as opposed to writing only to main memory and not bringing the line into cache.

- **Worked example — write-allocate, write-back cache, on a write miss (writing value `1` to address X):**
  1. Processor issues the write; it misses in the cache.
  2. The cache selects a location for the new line. If that location currently holds a **dirty** line, that dirty data is the *only* up-to-date copy in the system — it must be **written back to main memory** before being evicted (never simply dropped).
  3. Since this is write-allocate, the cache fetches the rest of the line's data from main memory (a read-miss-style fill).
  4. The write value is applied to the appropriate word in the now-resident line.
  5. The line's **dirty bit is set to 1**.

### 2.4 The Shared-Memory Correctness Problem

- **Intuitive expectation:** a load of address X should return the value from the **most recent** write to X — across all threads/processors.
- **The problem caches introduce:** once each processor has its **own private cache**, the same address can exist as multiple, independently-updatable copies simultaneously (in various caches and in main memory).

#### Walkthrough Example (from the lecture)

A shared variable `foo` at address X, with three processors (P1, P2, P3), each with a private cache, connected to main memory:

1. P1 loads X → cache miss → fetches `0` from memory.
2. P2 loads X → cache miss → also gets `0`.
3. P1 stores `1` to X → cache hit (write-back) → P1's cache now holds `1` (memory still has `0`).
4. P3 loads X → cache miss → gets `0` from memory (stale, since P1's update hasn't propagated).
5. P3 stores `2` to X → cache hit → P3's cache now holds `2`.
6. P2 loads X → cache hit in its own cache → gets `0` (stale).
7. P1 loads some other address Y, causing a **capacity miss** that evicts its cached copy of X (value `1`) back to memory.

**End state:** memory has `X = 1`; P3's cache has `X = 2`; P2's cache has `X = 0`; P1 no longer has X cached at all. Four different "truths" about the value of X exist simultaneously — clearly broken.

- **Important clarification:** this is **not** a problem that locks alone can fix. Even with perfectly synchronized (non-overlapping) writes, each processor could still write only to its *own* private cache, leaving the system globally inconsistent — synchronization of access ordering and coherence of cached copies are **separate, independent issues**.
- **Not unique to multiprocessors:** even a single-CPU system can see incoherence — e.g., a DMA-based I/O device writing directly into a memory buffer that's also cached can leave a stale cached copy. This occurs rarely enough that it can sometimes be patched with software (e.g., explicitly flushing relevant cache lines), but that approach doesn't scale to actively-shared, frequently-modified memory across many processors.

### 2.5 Coherence Invariants

- The core semantic goal: reads of address X should return the value of the **last write**, per the program order in which each thread issued its accesses — with all threads' writes interleaved into a single consistent global order for that address.
- Coherence is defined **per memory location** (or per cache line) — you serialize the sequence of accesses to *that* address such that every subsequent read sees the most recent write in the serialization, until the next write occurs.

**Two key invariants for a coherent system:**

1. **Single-Writer, Multiple-Reader (SWMR) invariant:** for any given address/cache line, at any point in time the system is in exactly one of two kinds of "epochs":
   - A **read-write epoch**: exactly **one** processor may hold/modify that line.
   - A **read-only epoch**: **any number** of processors may hold read-only copies simultaneously.
2. **Data-value invariant:** the value seen by all readers in a read-only epoch must be exactly the value produced by the **most recent write** of the preceding read-write epoch.

- There must be some explicit **mechanism for switching** between read-write and read-only epochs (e.g., something akin to a flush, though more efficient mechanisms exist — this is the subject of coherence protocols).

### 2.6 Implementing Coherence: Design Space Overview

- **Software-based approaches** (e.g., using OS-managed virtual memory page granularity) are possible but slow, and introduce a separate problem called **false sharing** (to be covered later).
- **Goal:** a **fine-grained, hardware-based** solution operating at cache-line granularity.
- **Two classic hardware approaches**, to be covered starting with the first:
  1. **Snooping** — the classic/historically first approach (covered first here — "more interesting and easier to understand").
  2. **Directory-based coherence** — the approach most common in large modern systems (covered in a later lecture).

#### Why Not Just Use a Single Shared Cache?

- Eliminates the multiple-copies problem by construction, but:
  - **Bandwidth bottleneck:** all processors contend for the same cache, which doesn't scale to many cores.
  - **Destructive interference:** one processor's accesses can evict another (unrelated) processor's data, causing extra capacity/conflict-style misses.
  - **Constructive interference is also possible:** e.g., a parallel `for` loop with interleaved iterations across processors accessing nearby data can benefit from another processor's fetch (this cuts both ways).
- Shared caches are impractical at **L1** but are used at **L2** in some designs — example given: the **Sun Niagara 2** processor, which used a shared L2 cache connected via a **crossbar** interconnect for bandwidth. Crossbars don't scale well (wiring cost grows **quadratically** with core count — an all-to-all network), which capped this design around 8 cores.

### 2.7 Snooping-Based Cache Coherence — Setting Up the Idea

- **Basic structure:** each processor has a private cache; caches are connected via a shared **interconnect** (a set of wires enabling communication among caches and memory). Each processor issues loads/stores to its own cache; each cache also **listens ("snoops")** on the interconnect for coherence-related messages triggered by other processors' actions.

#### A Naive Write-Through + Invalidate Scheme

- On a write, the writing cache **broadcasts an invalidation message** for that address: any other cache holding that line discards (invalidates) its copy.
- **Problem:** since this is write-through, **every write** must also appear on the interconnect — this quickly exhausts available bandwidth, making it a low-performance solution.

#### Moving to a Bus + Write-Back Design

- Switch the interconnect to a **bus**, which has two properties crucial for coherence:
  1. **Serialization:** a bus allows only **one transaction at a time** — this is *not* generally true for a ring or an arbitrary network, but is inherent to a bus. This gives a natural, built-in serialization point for coherence.
  2. **Broadcast:** every transaction placed on the bus is visible to all connected caches simultaneously ("like the air in the room").
- **Goal for a write-back coherence scheme:** ensure that whenever a processor writes a line, it is the **only** processor in the system currently allowed to do so — i.e., enforce the single-writer part of the SWMR invariant.
  - One way to represent this: exclusive ownership indicated via the line's **dirty bit** — but the coherence protocol must guarantee that **at most one cache** in the whole system can have a given line's dirty bit set at any time.
- This enforcement mechanism is a **cache coherence protocol**: hardware logic that watches both (a) the local processor's loads/stores and (b) messages from other caches arriving via the bus, and manages **per-line coherence state** accordingly.

### 2.8 Introducing MSI (Setup Only — Continued Next Lecture)

- **Protocol goals:**
  1. Ensure a processor can obtain **exclusive access** before writing.
  2. Correctly **locate the most recent copy** of a cache line on a miss (since main memory may be stale if another cache holds a dirty/modified copy).

- **MSI protocol — three per-line states** (name = the three states):
  - **M (Modified):** valid in exactly **one** cache; that cache's copy is the only up-to-date one (equivalent to "dirty"/exclusive).
  - **S (Shared):** the line may be present, **read-only**, in **multiple** caches simultaneously.
  - **I (Invalid):** the line is not present/not valid in this cache.

- **Two categories of events the protocol must react to:**
  - **Processor-initiated operations** (local, from this core): `PrRead`, `PrWrite`.
  - **Bus transactions** (from the interconnect, triggered by *other* processors' actions):
    - `BusRd` — "give me a copy of this line, I want to **read** it."
    - `BusRdX` (bus read exclusive) — "give me a copy of this line, I want to **write** it" (need the full line's data before modifying part of it, plus exclusive ownership).
    - `BusWB` (bus write-back) — "I'm writing a dirty line back to memory" (e.g., because it's being evicted).

**To be continued Thursday:** working through exactly how these three states transition in response to the two processor operations and three bus transactions to maintain coherence.

---

## Summary / Mental Model

| Section | Core idea |
|---|---|
| Spark fusion | Bulk, declarative transformations let the runtime fuse narrow-dependency chains, avoiding materialization of intermediate data — same fusion/tiling locality principles as GPU kernel optimization, applied at cluster scale |
| Spark fault tolerance | RDDs are immutable + transformations are deterministic/functional → a lineage log (not the data itself) is enough to reconstruct any lost partition after a failure |
| Scale up vs. scale out | Shared-memory multicore (scale up) vs. networked independent nodes (scale out); don't reach for distributed systems if your data fits comfortably on one machine — overhead often dominates |
| Cache misses (3 C's) | Cold (never seen this address), capacity (working set > cache size), conflict (limited associativity causes avoidable evictions) |
| Cache line metadata | Tag (identifies which memory line is cached — caches are content-addressable) + dirty bit (write-back tracking) |
| Write policies | write-back vs. write-through (when memory gets updated); write-allocate vs. no-write-allocate (whether a write-miss pulls in the full line) |
| Coherence problem | Private caches create multiple, independently-mutable copies of the same address — synchronization/locking alone does **not** solve this; it's an orthogonal issue |
| Coherence invariants | Single-Writer-Multiple-Reader (SWMR) + Data-Value invariant (readers see the last write) |
| Coherence approaches | Software (page-granularity, slow) vs. hardware (fine-grained, cache-line-based): **snooping** (bus-based, broadcast + serialization) vs. **directory-based** (later lecture) |
| MSI protocol (intro) | States: Modified (exclusive/dirty, 1 cache), Shared (read-only, many caches), Invalid (not present). Transitions driven by local `PrRead`/`PrWrite` and bus `BusRd`/`BusRdX`/`BusWB` — details next lecture |

### Key terms introduced
- RDD, transformation, action, lineage, narrow vs. wide dependency
- Scale up vs. scale out
- Three C's of cache misses: cold, capacity, conflict; set associativity
- Tag, dirty bit; write-back/write-through; write-allocate/no-write-allocate
- Cache coherence, SWMR invariant, data-value invariant
- Snooping, bus serialization + broadcast
- MSI protocol: Modified / Shared / Invalid; `PrRead`/`PrWrite`; `BusRd`/`BusRdX`/`BusWB`

## Q & A
---
## *Q1: What is dirty bit or line in cache?*
*Ans:* 
A dirty bit in cache memory is a bit that tells whether a cache line has been modified after being loaded from main memory (RAM).

### 1. What is a dirty bit?

- Dirty bit = 0: The cache line has not been modified. Its data matches the corresponding data in RAM.
- Dirty bit = 1: The cache line has been modified. Its data is different from the corresponding data in RAM.

### 2. Example

Suppose a variable `X = 10` is stored in RAM and copied into the cache.

<img width="652" height="474" alt="image" src="https://github.com/user-attachments/assets/86589076-1844-4fc2-9a6c-1eb17af843a7" />


### 3. What is a dirty line?

A dirty line is a cache line whose dirty bit is set to 1, meaning its data has been modified and has not yet been written back to main memory.

A cache line is a block of data stored in the cache, along with metadata such as its tag and status bits.

### 4. Why is the dirty bit important?

When the cache needs to replace a cache line, the dirty bit determines what happens:

| Dirty bit | Action during replacement |
| --- | --- |
| `0` | The line can be discarded without writing it to RAM. |
| `1` | The modified data must be written back to RAM before the line is discarded. |

This is commonly used in a write-back cache, where changes are written to RAM only when necessary.

### Remember for exams

- Dirty bit: A status bit indicating whether a cache line has been modified.
- Dirty line: A cache line containing modified data that has not yet been written back to main memory.
- Clean line: A cache line whose data matches the corresponding data in main memory.
---
---
## *Q2: what is set associativity and lookup in cache?*
*Ans:*
In cache memory, set associativity tells us how data is organized in the cache, while lookup is the process of checking whether the required data is present in the cache.

### 1. What is set associativity?

Set associativity is a cache organization technique in which the cache is divided into multiple sets, and each set contains a fixed number of cache lines (also called ways).

For example, in a 2-way set-associative cache, each set contains 2 cache lines.

### Example: 2-way set-associative cache

<img width="645" height="276" alt="image" src="https://github.com/user-attachments/assets/3e45f41a-bcd5-4073-8365-8ea894f04394" />

### Types of cache associativity

- Direct-mapped cache (1-way): Each memory block can go into only one specific cache line.
- 2-way set associative: Each memory block maps to one set but can occupy either of two lines in that set.
- 4-way set associative: Each memory block maps to one set but can occupy any of four lines in that set.
- Fully associative: A memory block can be stored in any cache line.

Higher associativity generally reduces conflict misses, but it can require more complex hardware.

### 2. What is cache lookup?

Cache lookup is the process of searching the cache to determine whether the requested memory block is present.

The CPU address is generally divided into three fields:

<img width="650" height="94" alt="image" src="https://github.com/user-attachments/assets/c73cc6ef-464e-4ce7-9df9-7041b4e36da1" />

### Steps in cache lookup

1. The CPU generates a memory address.
2. The set index selects the relevant cache set.
3. The cache compares the address tag with the tags of the valid lines in that set.
4. If a valid line has a matching tag, it is a cache hit.
5. If no valid line matches, it is a cache miss, and the data must be fetched from a lower level of memory.

In a 4-way set-associative cache, the four tags in the selected set can be checked in parallel.

### 3. Example of cache lookup

Suppose the CPU requests memory block 25, and the block maps to Set 1.

| Set 1 cache line | Stored tag | Match? |
| --- | --- | --- |
| Way 0 | 7 | No |
| Way 1 | 12 | No |
| Way 2 | 25 | Yes |
| Way 3 | 18 | No |

The cache finds tag 25 in Way 2, so the result is a cache hit.

If none of the tags matched, the result would be a cache miss.

### 4. Difference between set associativity and lookup

| Set associativity | Cache lookup |
| --- | --- |
| Describes how cache lines are organized. | Describes how the cache searches for data. |
| Determines which lines a memory block can occupy. | Determines whether the requested block is present. |
| Example: 2-way or 4-way. | Example: cache hit or cache miss. |

Easy way to remember:

- Set associativity = Where can the data be stored?
- Cache lookup = Is the data already present?
---
---
## *Q3: What is Cache Coherence Problem?*
### What is the Cache Coherence Problem?

The cache coherence problem occurs in a multiprocessor system when multiple CPUs or cores have their own caches, and the same memory location is stored in more than one cache. If one core modifies its copy, the other caches may contain outdated or inconsistent data.

In simple words, cache coherence ensures that different caches do not use inconsistent copies of the same data.

### 1. Example of the cache coherence problem

Suppose two CPU cores have separate caches, and the variable `X = 10` is stored in RAM.

<img width="644" height="599" alt="image" src="https://github.com/user-attachments/assets/8a24a5bd-3b05-4da7-86c7-e29d5ec3be1c" />

This inconsistency is called the cache coherence problem.

### 2. Why does the cache coherence problem occur?

It occurs because:

- Multiple CPU cores can cache the same memory location.
- Each core may modify its own cached copy.
- Changes made in one cache may not immediately be reflected in other caches or RAM.
- Other cores may continue reading stale data.

### 3. How is the cache coherence problem solved?

Cache coherence protocols keep cached copies consistent.

Two common protocols are:

- MESI protocol: Each cache line has one of four states: Modified, Exclusive, Shared, or Invalid.
- Snooping protocol: Caches monitor shared memory transactions to detect changes and update or invalidate their copies as needed.

For example, if Core 1 modifies `X`, a coherence protocol can invalidate Core 2's old copy. When Core 2 accesses `X` again, it obtains the updated value.

### 4. Short answer

Cache coherence problem: It is the problem of maintaining consistency among multiple cached copies of the same memory location in a multiprocessor system. When one processor updates its cached copy, other processors may have outdated copies. Cache coherence protocols, such as MESI, solve this problem by updating or invalidating cached copies.

Remember: Multiple caches + same data + inconsistent values = cache coherence problem.
---
---
## *Q3. How is the cache coherence problem solved?*
The cache coherence problem is solved using cache coherence protocols, which ensure that when one CPU core modifies shared data, other CPU cores do not continue using outdated copies.

The two common approaches are snooping protocols and directory-based protocols.

## 1. Snooping protocol

In a snooping protocol, each cache monitors (or snoops on) shared memory transactions to detect when another CPU core changes a cache line.

For example:

1. CPU Core 1 and CPU Core 2 both have `X = 10` in their caches.
2. Core 1 changes `X = 20`.
3. The coherence protocol informs other caches about the change.
4. Core 2's old copy is invalidated or updated.
5. When Core 2 reads `X` again, it obtains the latest value.

<img width="647" height="419" alt="image" src="https://github.com/user-attachments/assets/03d0c1bf-e6a7-4cc6-a212-3815313880f9" />

### 2. Directory-based protocol

In a directory-based protocol, a central or distributed directory keeps track of which caches hold copies of each memory block.

When a core wants to modify shared data:

- The directory identifies other caches holding that data.
- It sends invalidation messages to those caches.
- Once the required coherence actions are complete, the core can modify the data safely.

This approach is useful in systems with many processors because it avoids requiring every cache to monitor all shared transactions.

### 3. MESI protocol

MESI is a widely used cache coherence protocol. Each cache line can have one of four states:

| State | Meaning |
| --- | --- |
| M — Modified | The cache has changed the data; main memory may be outdated. |
| E — Exclusive | Only this cache holds the line, and it matches main memory. |
| S — Shared | Multiple caches may hold the line, and the copies are clean. |
| I — Invalid | The cache line is not valid and must not be used as current data. |

For example, if Core 1 wants to modify a shared cache line, the protocol can invalidate the copies held by other cores before granting exclusive write access.

### 4. Short explanation

The cache coherence problem is solved using cache coherence protocols such as MESI, implemented through snooping or directory-based mechanisms. These protocols maintain consistency between cached copies by invalidating outdated copies or updating them when another processor modifies shared data.

### Key point: When one CPU core changes shared data, other cores must be prevented from using stale copies.

---

---
## *Q5: What is Write-Back and Write-Through Cache?*
---
## *Q6: What is Write-Allocate and Write-No-Allocate Cache?*
---
