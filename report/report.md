# High-performance and Balanced Parallel Graph Coloring — Project Report

CS3006 Parallel and Distributed Computing, Fall 2026. Base paper #17: Giannoula
et al., *High-performance and balanced parallel graph coloring on multicore
platforms*, J. Supercomputing 79:6373-6421, 2023.

**Group:** [Group Name], Section C — Zoya Ahmad (23i-0805), Zarpash Nasim ([Roll No.])

> Author split (see `docs/WORKPLAN.md`): **R1 (Zoya)** — Sections 1-3 and 5a.
> **R2 (Zarpash)** — Sections 4, 6, 7, 8 and the README. Sections marked
> *[R1]* are drafted by Zoya; this file is the shared skeleton.

---

## 1. Problem and paper summary  *[R1]*

**The problem.** Distance-1 vertex colouring assigns every vertex of an undirected
graph `G = (V, E)` a small integer colour so that no edge joins two vertices of the
same colour. Each colour class is then an independent set, which is why colouring
is used for *chromatic scheduling*: the classes are processed one after another
and all vertices inside a class in parallel, with no data races (Louvain community
detection, sparse Jacobians, register allocation). Three properties of a colouring
matter to the application: the **number of colours** (= number of sequential
steps; minimising it is NP-hard), the **running time** of the colouring kernel
(pure overhead for the application), and the **balance** of the class sizes (a tiny
class leaves cores idle in its step). The sequential reference is first-fit
**Greedy**: visit the vertices in order, mark the neighbours' colours as forbidden
and take the smallest free colour; it uses at most `Δ + 1` colours.

**Why parallel Greedy is hard.** Two adjacent vertices handled by different threads
can read each other's (still empty) colour at the same moment and pick the same
colour. Prior schemes fix such conflicts *lazily*: IterSolve (Boman et al. 2005)
colours everything speculatively, then detects conflicts in a second pass and
recolours the losers in another round — two barriers and at least two full graph
passes per round, and each conflict is handled long after its data left the cache.
The balancing schemes (CLU, VFF, Recoloring) have the same structure.

**The paper (Giannoula et al. 2023).** ColorTM rests on three ideas:

1. **Speculation with a tiny critical section.** For vertex `v` the thread reads
   all neighbour colours *without* synchronisation and computes a candidate `k`.
   Only "is `k` still legal?" and the write `c[v] = k` are synchronised.
2. **Critical adjacent vertices.** The validation only has to look at neighbours
   that belong to *another thread* and were *still uncoloured* when `k` was
   computed: a same-thread neighbour cannot change while `v` is being processed,
   and a coloured neighbour never changes again. With one thread the critical set
   is always empty, so ColorTM *is* Greedy.
3. **Eager conflict resolution with HTM.** The validation runs inside an Intel TSX
   (RTM) hardware transaction whose read set is the critical neighbours' colours
   and whose write set is `c[v]`. If it fails, the thread retries `v` immediately,
   while `v`'s neighbourhood is still in L1/L2. One parallel pass, no barrier.
   Unlike per-vertex locks, two transactions that only *read* the same neighbour
   commit in parallel.

BalColorTM applies the same structure to balancing: from an initial colouring with
`C` colours it computes the ideal class size `b = |V| / C` and moves vertices of
over-full classes to the smallest permissible under-full class, validated in a
transaction, never adding a colour. On a 56-thread Haswell server the paper reports
ColorTM 12.98× faster on average than prior colouring schemes (2.84× over
IterSolve alone) and 1.34–1.67× faster than its own lock-based variant ColorLock;
BalColorTM is 1.78× faster than prior balancing schemes.

**Why we replace the transaction.** Intel disabled TSX by microcode on most client
CPUs and AMD never implemented it; our machine (Section 5a) has no `rtm` flag in
`/proc/cpuinfo`. The paper's own numbers also show that ColorLock already captures
most of the gain, i.e. the *algorithmic* ideas matter more than HTM. We therefore
keep ideas 1–3 and replace the transaction with a lock-free **TENTATIVE/FINAL
protocol built only from OpenMP sequentially consistent atomics** (ColorAtomic,
BalColorAtomic, Section 3). It keeps the property HTM gave the paper — validators
only *read* neighbour words, so readers of a shared neighbour do not serialise —
without needing special hardware.

## 2. Scope and the MPI extension  *[R1 + note]*

**What we implemented.**

| Component | Role | Owner |
|---|---|---|
| Greedy (first-fit) | Sequential reference: correctness anchor and speedup baseline | Zoya |
| IterSolve | Prior-art lazy baseline (speculate, detect, recolour in rounds) | Zarpash |
| ColorLock | The paper's own non-HTM variant: speculative + eager, `omp_lock_t` in increasing id order | Zarpash |
| **ColorAtomic** | **Our contribution:** ColorTM with the transaction replaced by the TENTATIVE/FINAL protocol | Zoya |
| CLU | Prior-art balancing baseline (one over-full class at a time) | Zarpash |
| **BalColorAtomic** | **Our contribution:** BalColorTM with the same protocol plus atomic slot reservation | Zoya |
| Harness | Loaders, binary CSR (`.csrbin`), 1D partition, validator, MPI driver, CLI, scripts | both |

All engines implement one *local engine contract* (WORKPLAN §3), so the same code
runs alone at `P = 1` and inside every MPI rank.

**The MPI extension.** The proposal treated MPI as out of scope (the paper is a
shared-memory paper); the course requires a distributed run, so we added a
distributed layer *on top of* the unchanged shared-memory engines: a 1D block
partition, a boundary-colour exchange and the Boman et al. conflict rounds
(Section 4). The shared-memory engines decide everything *inside* a rank; the MPI
layer only fixes conflicts on edges *between* ranks. The paper's contribution is
therefore measured cleanly at `P = 1`, and the distributed results show what the
hybrid program costs on top.

**Deliberately excluded.** The HTM code path (no RTM on our CPU); SeqSolve,
IterSolveR, VFF and Recoloring (IterSolve and CLU represent their families); the
community-detection application and NUMA experiments (need a server); graphs that
do not fit in 12 GB.

**Changes from the proposal.** (i) MPI added, as above. (ii) The optimisations
proposed as C3 — dynamic scheduling, a bitset forbidden set, degree ordering — were
dropped to make time for the MPI layer; all engines use the paper's static
per-thread blocks and a stamped forbidden array. (iii) The graph set was reduced to
the two extremes of the paper's range: the near-regular **road_usa** and the
power-law **soc-LiveJournal1**, both from SuiteSparse. (iv) Threads are not pinned
(`mpirun --bind-to none`, `OMP_PROC_BIND` unset): with `P > 1` ranks sharing one
CPU, Open MPI's default binding put all threads of a rank on one core (Section 5a).

## 3. Shared-memory engine design and correctness  *[R1]*

Member 2's baselines IterSolve and ColorLock are summarised in Section 4.3, since
they share the distributed layer's conflict rule. This section describes our two
engines (`src/engine_coloratomic.cpp`, `src/balance_atomic.cpp`) and Greedy
(`src/greedy.cpp`).

### 3.1 Greedy

For each vertex in order, stamp the colours of its already-coloured neighbours
into a `forbidden` array and take the first unstamped colour. The array has
`Δ + 1` entries (a vertex of degree `d` needs at most colours `0..d`) and is never
cleared: each vertex uses a new stamp value, so "forbidden" means
`forbidden[k] == stamp`. Greedy is the speedup baseline and the exact reference
for ColorAtomic at `T = 1`.

### 3.2 ColorAtomic: colour-word states

Each vertex has one `int32_t` colour word in a shared array, accessed only with
OpenMP atomics. It holds one of three states:

| State | Encoding | Meaning |
|---|---|---|
| NONE | `-1` | not coloured |
| TENTATIVE(k) | `(1 << 30) \| k` | `v` has announced it wants `k`, not yet validated |
| FINAL(k) | `k` | `k` is `v`'s colour for good; never changes again |

Colours are at most `Δ < 2^30`, so bit 30 is free. Only FINAL values ever leave the
engine.

### 3.3 ColorAtomic: per-thread loop

Thread `t` colours a static block of the vertices to colour (as in the paper).
"Owned by another thread" is a slot-range test when the engine colours the whole
local block (every `P = 1` run and every first MPI round), and an `owner[]` array
in later MPI rounds where only a subset is recoloured.

```
for v in my block:
  RETRY:
    stamp++ ; critical = {}
    for u in N(v):                               // speculation: relaxed reads
        x = atomic_read_relaxed(c[u])
        if u is a ghost (other rank):  forbid colour(x) if coloured; continue
        if x != NONE: forbid colour(x)          // FINAL or TENTATIVE: avoid it
        if x is NONE or TENTATIVE and u is owned by another thread:
            critical += u
    k = smallest colour not forbidden            // first fit
    if critical is empty:                        // nobody can race with v
        atomic_write_relaxed(c[v], FINAL(k)); next v
    atomic_write_seq_cst(c[v], TENTATIVE(k))     // publish intent FIRST
    for u in critical:                           // validation: seq_cst reads
        x = atomic_read_seq_cst(c[u])
        if x == TENTATIVE(k) and u > v:          // v has priority, but u may
            waits++                              //   not have seen v yet:
            spin (pause) while c[u] == TENTATIVE(k)   // wait for u to decide
        if x == FINAL(k):                 withdraw   // u already owns k
        if x == TENTATIVE(k) and u < v:   withdraw   // smaller id wins
    atomic_write_seq_cst(c[v], FINAL(k)); next v
  withdraw:
    atomic_write_seq_cst(c[v], NONE); retries++
    goto RETRY                                   // eager: data still cached
```

Compared with the proposal's pseudocode, the implementation adds the relaxed /
seq_cst split: speculation uses relaxed atomic reads (an ordinary `mov` on x86,
but no data race), and only the publish-and-validate step uses seq_cst (the
TENTATIVE store compiles to `xchg`, which drains the store buffer). On a single
thread every critical set is empty, so the engine performs exactly Greedy's
writes; our tests check that ColorAtomic at `T = 1` produces **exactly the Greedy
colouring** (every vertex the same colour) on every test graph and on both large
graphs.

### 3.4 Why ColorAtomic is correct

*Only critical neighbours need validating.* A neighbour that was FINAL when read
never changes. A neighbour owned by the same thread cannot change while that
thread is working on `v`. A neighbour not being coloured in this call (owner `-1`)
does not change either, and ghosts are read-only during the call. Every other
neighbour — NONE or TENTATIVE and owned by another thread — is in the critical set
and is re-read with seq_cst during validation.

*Two adjacent vertices cannot both keep `k`.* Let `v` and `u` be adjacent, in
different threads, and both want `k`. Each stores TENTATIVE(k) into its own word
*before* reading the other's word. All seq_cst accesses appear in one global order
on which all threads agree; whichever store comes first in that order is visible to
the other thread's later read. So at least one of the two sees the other's
TENTATIVE(k) or FINAL(k) (the pattern of Dekker's mutual-exclusion algorithm).
With weaker ordering, the x86 store buffer could let both reads miss both stores,
and both would keep `k`. Now say `u < v`:

- if `v` (the larger id) sees `u`'s TENTATIVE(k) or FINAL(k), it withdraws;
- if only `u` sees `v`'s TENTATIVE(k), `u` **waits** until `v`'s word changes. `v`
  did not see `u`, so `v` finalises `k`; `u` then reads FINAL(k) and withdraws.

Either way at most one of them keeps `k`. The *wait* is essential: without it, `u`
would skip `v`'s TENTATIVE(k) and both could finalise. We built that deliberately
broken version (`-DBROKEN_NO_WAIT`) and confirmed that our stress tests catch it
with invalid colourings, while the correct build produced none in the same runs.

*The relaxed store on the fast path is safe.* It is used only when the critical set
is empty, i.e. every other-thread neighbour was already FINAL. Those neighbours
will never be validated again, so no thread can ever need to see `v`'s write in any
particular order.

*No deadlock.* A thread only ever waits for a *larger* id, so every chain of waits
is strictly increasing and ends at a vertex that is not waiting.

*Progress.* A vertex that withdraws because of TENTATIVE(k) or FINAL(k) finds `k`
forbidden on its retry, since the winner still holds it. Among the vertices
currently being attempted, the one with the smallest id never waits and can only
withdraw because a neighbour became FINAL — a permanent step forward. Hence the
threads as a whole always make progress (the protocol is lock-free). In practice
retries are rare: at `P = 1` ColorAtomic retried at most 12 times in a run (out of
millions of vertices), and at most 10,799 in any single run of the grid (the `retries` column of
`results/raw/grid.csv`).

### 3.5 BalColorAtomic

Input: a valid colouring with `C` colours (we use ColorAtomic's). With
`b = ⌊n / C⌋`, a class is *over-full* if its size is `> b` and *under-full* if it
is `< b`; only vertices of over-full classes move, into the smallest permissible
under-full class. Class sizes are kept in a shared array updated with
`omp atomic capture`, and both ends of a move are **reserved** so that the size
test and the update are one indivisible step:

- *entering* class `k`: `old = size[k]++`; if `old >= b` the class was already
  full, so give the slot back (`size[k]--`) and try the next class;
- *leaving* class `j`: `old = size[j]--`; if `old <= b` the class is no longer
  over-full, so give it back and leave `v` where it is.

This closes the race we pointed out in the paper's pseudocode (Section 1.6 of our
proposal), where the "still under-full?" check is separate from the size update, so
concurrent movers can overshoot `b`. With reservations an under-full class never
grows above `b` and an over-full class never shrinks below `b`, so the over-full and
under-full sets can be fixed once, from the input sizes. No new colour is ever
introduced. A move uses the same TENTATIVE/FINAL protocol as ColorAtomic, with two
changes: a vertex always holds a colour, so a withdrawing vertex writes back its
**old** colour (not NONE); and a neighbour is critical if it belongs to another
thread and is TENTATIVE *or* sits in an over-full class (only those can still move —
under-full classes only receive). We also built two broken variants (no waiting,
and no reservation); the stress tests catch both.

---

## 4. Distributed design (MPI layer)

### 4.1 Partitioning and data layout

Each of the `P` MPI ranks owns a contiguous **1D block** of the vertices,
`[lo, hi)` with block sizes differing by at most one. A rank reads **only its own
slice** of the binary CSR file (`.csrbin`) and never materialises the whole
graph, so even `P = 16` fits comfortably in the 12 GB experiment machine. From
its slice each rank builds a *local part*: its CSR rows (neighbour ids kept
**global**), a per-vertex interior/boundary flag, the sorted list of **ghost**
vertices (remote neighbours), and, per other rank, the `send_to` / `recv_from`
lists of boundary vertices whose colours must be exchanged. The colour array on a
rank is laid out as *local slots* `[0, n_local)` followed by read-only *ghost
slots*; `nbr_slot[e]` gives the slot of each adjacency entry directly, so an
engine never searches for a ghost while colouring.

### 4.2 The round loop (Boman et al. 2005)

Ranks cannot read each other's memory, so conflicts on **cut edges** (edges whose
endpoints are on different ranks) are resolved in rounds:

1. **Colour.** The local shared-memory engine colours this round's still-uncoloured
   local vertices, treating already-known ghost colours as forbidden. (At `P = 1`
   this is just the engine on the whole graph; the loop runs once.)
2. **Exchange.** Every rank refreshes its ghost colours with a single
   `MPI_Alltoallv`. The partition guarantees that rank *q*'s `send_to[r]` lines up
   element-for-element with rank *r*'s `recv_from[q]`, so **only colours travel**,
   no vertex ids: the position in the buffer identifies the vertex. The send/recv
   counts, displacements and the local-slot / ghost-slot index tables are
   precomputed once; each round only copies colour values in and out.
3. **Resolve.** On every cut edge whose two endpoints now have the **same** colour,
   the endpoint with the **larger global vertex id** un-colours itself. Both ranks
   apply this identical rule to their own endpoint, so they agree on who recolours
   **without any extra message**.
4. **Terminate.** `MPI_Allreduce` sums the number of such conflicts across ranks;
   the loop stops when it reaches 0. The conflict is counted once, by the owner of
   the loser, so the reduced count is the exact number of cut conflicts that round.

**Why it terminates.** Consider the globally smallest-id vertex involved in any
cut conflict: it is never the larger id, so it keeps its colour and is finalised;
its conflicting neighbours recolour next round and must avoid it. Each round
finalises at least that vertex, so the active set strictly shrinks — the same
monotone argument as the shared-memory IterSolve, one level up.

### 4.3 One conflict rule, three layers

The "larger id recolours" rule is used identically inside IterSolve
(shared-memory, between threads) and in the MPI driver (between ranks), which
keeps the whole program easy to reason about:

- **IterSolve** (baseline): speculatively colour every active vertex in parallel,
  then detect same-colour edges; the larger-id endpoint recolours next internal
  round. Relaxed OpenMP atomics on the colour array make the speculative reads
  race-free; the barrier between the two phases makes the detection see the final
  colours.
- **ColorLock** (baseline): speculate a colour, then lock the vertex and its
  *critical* neighbours (uncoloured neighbours owned by another thread) with
  `omp_lock_t` acquired in **increasing global-id order** (so no deadlock),
  validate, write, unlock, and retry eagerly. With `T = 1` the critical set is
  always empty, so ColorLock reproduces first-fit **Greedy exactly** — a useful
  correctness anchor.
- **ColorAtomic** (contribution, *[R1]*): the lock-free TENTATIVE/FINAL protocol.

### 4.4 Timing and metrics

`MPI_Wtime` is read after an `MPI_Barrier` on both sides of the kernel; total,
compute (inside the engine) and communication (exchange + `Allreduce`) times are
each reduced with `MPI_Allreduce(MAX)` across ranks, because the wall-clock the
user waits for is the slowest rank. We also record the number of distributed
rounds, cut conflicts per round, the global number of colours (`Allreduce(MAX)+1`)
and the colour-class RSD. For the LLC-miss study the CLI drives
`perf stat --control` so that perf counts **only** the colouring call, not the
~0.4 GB graph load that precedes it.

### 4.5 Validation

Two checks confirm correctness (`src/validate.*`, `src/dist_validate.*`). The fast
distributed check has each rank scan its own local and cut edges for a same-colour
clash and `MPI_Allreduce`s the error count into the CSV `valid` column — cheap
enough for every grid cell. For small graphs a second check gathers all colours to
rank 0 and runs the full sequential B1 validator; the stress tests confirm the two
agree and that both catch a deliberately broken engine.

---

## 5. Experimental setup

### 5a. Machine and build  *[R1]*

All timed numbers come from this one machine (Zoya's laptop), run on AC power with
other programs closed.

| | |
|---|---|
| CPU | Intel Core i5-1135G7 (Tiger Lake), 2.4 GHz base / 4.2 GHz max, 1 socket |
| Cores / threads | 4 physical cores × 2 hardware threads = **8 hardware threads** |
| Caches | 8 MiB shared L3 |
| HTM | none (no `rtm` flag in `/proc/cpuinfo`) |
| RAM | 12 GB |
| OS / kernel | Ubuntu 23.04, Linux 6.2.0-39-generic |
| Compiler | GCC 12.3.0 via Open MPI's `mpicxx`; OpenMP = GCC libgomp |
| MPI | Open MPI 4.1.4 |
| Flags | `-O3 -march=native -fopenmp -Wall -Wextra` (C++17; GCC 12's default `gnu++17`), zero warnings |
| Launch | `OMP_NUM_THREADS=T mpirun --oversubscribe --bind-to none -np P ...` |
| perf | `perf` 6.2, `kernel.perf_event_paranoid=1` for the LLC-miss study |

**Why `--bind-to none` on every run.** By default Open MPI 4.1 binds each rank to
one physical core when `P <= 2`, so all `T` threads of a rank share that core's two
hardware threads. On road_usa with ColorAtomic at `P = 1, T = 8` this made a run
2.8× slower (1051 ms bound vs 371 ms unbound). Open MPI also counts *physical
cores* (4) as slots, so `P = 8` needs `--oversubscribe` even though `P × T = 8`
does not exceed the hardware threads. We therefore pass both flags to every run and
let the OS scheduler place threads. Oversubscribed cells (`P × T > 8`) are still
marked in every plot.

**Datasets** (as computed by our loader after symmetrising and removing self-loops
and duplicate entries):

| Graph | Type | `n` | `m` (undirected) | max degree | avg degree |
|---|---|---|---|---|---|
| road_usa | road network, near-regular | 23,947,347 | 28,854,312 | 9 | 2.4 |
| soc-LiveJournal1 | social network, power-law | 4,847,571 | 42,851,237 | 20,333 | 17.7 |

Both are downloaded from the SuiteSparse Matrix Collection and converted once into
our binary CSR format (`.csrbin`), so each MPI rank reads only its own slice and
loading is never part of a timed region. For soc-LiveJournal1 the loader dropped
518,382 self-loops and 51,248,308 duplicate entries (the directed SNAP graph listed
many edges in both directions).

### 5b. Grid and method  *[R2]*

The grid is `P in {1,2,4,8,16}` × `T in {1,2,4,8}` × engines {IterSolve,
ColorLock, ColorAtomic} × {road_usa, soc-LiveJournal1}, each cell **1 warm-up +
5 timed** runs; we report the **median** of the 5. Reference: sequential Greedy
(`P=1, T=1`), against which all speedups are measured. Balancing runs: CLU vs
BalColorAtomic at `P=1, T in {1,2,4,8}` on the ColorAtomic output of each dataset.
`n` and `m` are reported as our own loader computes them after symmetrising and
removing self-loops and duplicates. Because the largest configuration is
`16 × 8 = 128` software threads on a far smaller machine, many cells
**oversubscribe** the CPU; those cells (`P x T > hardware threads`) are marked in
every table and heatmap and are read as an *overhead* study, not scaling. The
exact commands are in `results/raw/grid.meta` and the README.

---

## 6. Results

Machine: Intel Core i5-1135G7, 4 cores / **8 hardware threads** (`nproc = 8`),
8 MiB L3, 12 GB RAM, Ubuntu 23.04, g++ 12.3 via Open MPI 4.1.4 (full specs:
`results/raw/README.md`). All values are the **median of the 5 timed runs**;
speedup is relative to sequential Greedy (`P=1, T=1`): **1092 ms** on road_usa,
**843 ms** on soc-LiveJournal1. All 690 rows report `valid=1`. Figures are in
`results/plots/`, regenerated by `python3 scripts/plot.py`.

**6.1 Best configuration and speedup** (`speedup_heatmaps.png`,
`efficiency_heatmaps.png`). On the regular graph **road_usa**, ColorAtomic is the
clear winner — **326 ms at P=1, T=8 (3.35x)** — ahead of IterSolve (549 ms, 1.99x,
at P=2 T=4) and ColorLock (658 ms, 1.66x). This matches **H1**. On the power-law
**soc-LiveJournal1**, the order flips: **IterSolve wins at 355 ms, P=1 T=8
(2.38x)**, ahead of ColorAtomic (479 ms, 1.76x), while ColorLock barely beats
Greedy (829 ms, 1.02x). So **H1 holds only on the regular graph**; Section 7
explains why.

**6.2 Processes do not help on one laptop** (`time_vs_workers.png`, **H3**). For
every engine and dataset the best time is at **P=1** (e.g. ColorAtomic's best is
326 ms on road_usa and 479 ms on soc-LiveJournal1, both at P=1); adding MPI ranks
on a single 8-thread machine only adds exchange rounds and communication. The
`time_vs_workers` curves rise, not fall, once `P x T` passes 8.

**6.3 Rounds and colours** (`rounds_colors.png`). Distributed rounds grow with P:
for ColorAtomic at T=1, road_usa needs **1/2/3/4/5** rounds at P=1/2/4/8/16, while
soc-LiveJournal1 grows faster, **1/2/4/7/9** — its hubs create far more cut
conflicts. Colours stay at **5** on road_usa and grow slightly, **325 -> 330**, on
soc-LiveJournal1 (**H4**: parallelism costs a few extra colours only on the hard
graph).

**6.4 Oversubscription** (**H5**). Every cell with `P x T > 8` is hatched in the
heatmaps and is slower; those cells are an overhead study (scheduling + extra
rounds), not scaling.

**6.5 Balancing** (`balancing_table.png`, `balancing.csv`). Both CLU and
BalColorAtomic cut the colour-class RSD to near zero at an unchanged colour count:
road_usa **~94% -> 0.0%**, soc-LiveJournal1 **~900% -> ~0.05%**. Their *timing*,
however, depends sharply on the dataset — see Section 7.3.

## 7. Bottleneck and scaling analysis

**7.1 Regular vs power-law (H2).** road_usa (max degree ~9, few cross-rank edges)
reaches 3.35x and needs only up to 5 rounds. soc-LiveJournal1 is power-law: a few
hub vertices put many edges across the cut, so rounds climb to 9 at P=16 and the
threads are poorly balanced, which is why no engine beats ~2.4x and efficiency is
low. The extra cost is dominated by the *number of rounds* (each a full
`MPI_Alltoallv` + `Allreduce`), not by the size of a single exchange.

**7.2 Local synchronisation — the A9 perf study** (`perf stat`, P=1,
`results/perf/`). On **road_usa at T=8, ColorAtomic runs in the fewest cycles
(15.6 B, vs 23.2 B ColorLock and 25.9 B IterSolve) and with far fewer
LLC-load-misses (6.3 M, vs IterSolve's 16.3 M — 2.6x fewer)**, at IPC 1.03. This
supports the paper's claim that eager, critical-neighbour checking is
cache-friendly: ColorAtomic touches much less memory than IterSolve's
speculate-all sweeps over the whole frontier. On **soc-LiveJournal1 at T=8,
IterSolve is faster in wall time (355 vs 479 ms)** even though its cycle and LLC
counts are higher (16.2 B / 58 M vs ColorAtomic's 14.6 B / 43 M). ColorAtomic
barely synchronises here (**0-2 waits and 3-7 retries per run**), so the gap is
**load imbalance**: ColorAtomic keeps the paper's static per-thread blocks
(`schedule(static)`), and on a power-law graph the hub vertices concentrate on a
few threads, while IterSolve's `schedule(dynamic, 64)` keeps all eight threads
busy. Dynamic scheduling for ColorAtomic (our dropped C3 idea) is the obvious next
step. So the cache advantage carries over to the power-law graph, but the
wall-time win does not: load balance matters more there.

**7.3 Balancer contention.** The balancing times expose a shared-counter
bottleneck. On **road_usa the balancers get *slower* with more threads** — CLU
1.1 s at T=1 but 3.2 s at T=2, BalColorAtomic similar — because road_usa uses only
**5 colours**, so all threads hammer the same five class-size counters
(contention and false sharing). On **soc-LiveJournal1 (325 colours) the counters
are spread out, so balancing instead speeds up** with threads (BalColorAtomic
2.85 s -> 0.78 s from T=1 to T=8). This is the clearest single illustration in the
study that the balancing cost is dominated by contention on the shared class-size
array, not by the moves themselves.

## 8. Limitations and future work  *[R2]*

- **Single machine / oversubscription.** All 128-thread configurations are
  emulated on one laptop; the high-`P x T` cells measure scheduling and
  communication overhead, not true parallel scaling. A second platform (a 2-node
  cluster) would separate the two; the scripts run unchanged there.
- **ThreadSanitizer under GCC.** GCC's libgomp is not TSan-annotated, so the TSan
  build reports false positives on OpenMP barriers (it even flags sequential
  Greedy). The authoritative race check is therefore the empirical stress grid
  (100 reps on cliques/dense graphs at every `P x T`); a Clang + libarcher
  toolchain would make the TSan build clean.
- **1D block partition.** Partitioning is a simple contiguous block, not
  edge-cut-minimising; a graph partitioner (e.g. METIS) would reduce cut edges and
  rounds, especially on soc-LiveJournal1 — left as future work to keep the
  distributed layer explainable.
- **CLU balancing** cannot move a vertex when every under-full colour is used by a
  neighbour (e.g. a star's leaves), so it is a weaker baseline than BalColorAtomic
  by design.

---

## Appendix

- Reproduction commands: see `README.md` ("Reproduce the experiments").
- Raw data: `results/raw/grid.csv` (+ `grid.meta` with the machine and exact
  commands); figures: `results/plots/`; perf output: `results/perf/`.

## AI assistance disclosure

AI assistance (Claude, Anthropic) was used to help plan the work, draft
documentation and this report, and write and test code; all algorithms,
correctness arguments and experiments were reviewed by the authors, and every
timed number comes from our own runs.
