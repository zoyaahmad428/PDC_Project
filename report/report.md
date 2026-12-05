# Lock-Free Parallel and Distributed Graph Coloring without TSX — Project Report

CS3006 Parallel and Distributed Computing, Fall 2026 · **Group 08, Section C** —
Zoya Ahmad (23i-0805), Zarpash Nasim (23i-0027). Base paper #17: Giannoula et al.,
*High-performance and balanced parallel graph coloring on multicore platforms* [1].

## 1. Problem and selected paper

**Problem.** Distance-1 vertex colouring gives every vertex of an undirected graph
a small integer colour so that no edge joins two vertices of the same colour. Each
colour class is an independent set, so applications (community detection, sparse
Jacobians) process the classes one after another and the vertices of a class in
parallel. What matters is the **number of colours**, the **running time** of the
colouring kernel and the **balance** of the class sizes. The sequential reference is
first-fit **Greedy**: take the smallest colour not used by a neighbour (at most
`Δ + 1` colours). Parallelising it is hard: two adjacent vertices on different
threads can read each other's empty colour at the same moment and pick the same
colour. Prior schemes such as IterSolve [2] fix such conflicts *lazily* — colour
everything, detect conflicts in a second pass, recolour in another round — paying
barriers and extra graph passes long after the data has left the cache.

**The paper.** ColorTM [1] rests on three ideas: (1) *speculation with a tiny
critical section* — read neighbour colours without synchronisation and only
validate the chosen colour; (2) *critical neighbours* — only neighbours owned by
another thread and still uncoloured can race with `v`, so only they are re-checked
(with one thread the set is empty and ColorTM *is* Greedy); (3) *eager resolution
with HTM* — the validation runs inside an Intel TSX transaction and on failure the
vertex is retried immediately, while its neighbourhood is still cached.
BalColorTM applies the same structure to balancing the class sizes without adding
colours. The paper reports ColorTM 12.98× faster than prior schemes on a 56-thread
server, and 1.34–1.67× faster than its own lock-based variant ColorLock.

**Why we replace the transaction.** Intel disabled TSX on most client CPUs; our
i5-1135G7 has no `rtm` flag. ColorLock already captures most of the paper's gain,
so the *algorithmic* ideas matter more than HTM. We keep ideas 1–3 and replace the
transaction with a **lock-free TENTATIVE/FINAL protocol built only from OpenMP
sequentially consistent atomics** (ColorAtomic, BalColorAtomic), and add an **MPI
layer** so the program runs as a hybrid MPI + OpenMP code.

## 2. Methodology and baselines

| Component | Role | Owner |
|---|---|---|
| Greedy | Sequential reference; speedup baseline and correctness anchor | Zoya |
| IterSolve [2] | Prior-art lazy baseline: speculate, detect, recolour (larger id loses) | Zarpash |
| ColorLock [1] | Paper's non-HTM variant: lock critical neighbours in increasing id order | Zarpash |
| **ColorAtomic** | **Contribution:** ColorTM with the TENTATIVE/FINAL protocol | Zoya |
| CLU | Prior-art balancing baseline | Zarpash |
| **BalColorAtomic** | **Contribution:** BalColorTM with the same protocol + slot reservation | Zoya |
| Harness | Binary CSR loader, 1D partition, validators, MPI driver, scripts | both |

All engines implement one local-engine interface, so the same code runs alone at
`P = 1` and inside every MPI rank: the engines decide everything *inside* a rank,
and the MPI layer only fixes conflicts on edges *between* ranks. The paper's
contribution is therefore measured cleanly at `P = 1`. Out of scope: the HTM path
(no hardware), other baselines (SeqSolve, VFF, Recoloring — IterSolve and CLU
represent their families), NUMA servers, and graphs larger than 12 GB of RAM. To
make time for MPI we dropped the proposal's optional optimisations (dynamic
scheduling, bitset, degree ordering); all engines use the paper's static per-thread
blocks and a stamped forbidden array.

## 3. Parallel implementation

### 3.1 ColorAtomic

Each vertex has one `int32_t` colour word, accessed only with OpenMP atomics:
**NONE** (`-1`, uncoloured), **TENTATIVE(k)** (`(1<<30)|k`, wants `k`, not yet
validated) and **FINAL(k)** (`k`, never changes again). Each thread colours a static
block of vertices:

```
for v in my block:
  RETRY: read neighbour colours (relaxed atomics); forbid every colour seen
         critical = neighbours that are NONE/TENTATIVE and owned by another thread
         k = smallest free colour
         if critical is empty: store FINAL(k) (relaxed); next v
         store TENTATIVE(k) (seq_cst)                 // publish intent first
         for u in critical:  x = load(c[u]) (seq_cst)
             if x == TENTATIVE(k) and u > v: spin while c[u] == TENTATIVE(k)
             if x == FINAL(k) or (x == TENTATIVE(k) and u < v):
                 store NONE (seq_cst); retries++; goto RETRY   // eager retry
         store FINAL(k) (seq_cst)
```

**Correctness.** A neighbour that was FINAL never changes, and a same-thread
neighbour cannot change while `v` is processed, so only critical neighbours need
re-checking. If adjacent `u < v` both want `k`, each *stores* TENTATIVE(k) *before
loading* the other's word. All seq_cst accesses have one global order, so at least
one of them sees the other (Dekker's pattern; with weaker ordering the x86 store
buffer could hide both stores). If `v` sees `u`, `v` withdraws; if only `u` sees
`v`, `u` **waits** until `v` finalises and then withdraws. Either way at most one
keeps `k`. A thread only ever waits for a *larger* id, so wait chains are strictly
increasing and **cannot deadlock**; the smallest-id active vertex never waits, so
the threads as a whole always make progress (lock-free). With `T = 1` every critical
set is empty and ColorAtomic performs exactly Greedy's writes.

### 3.2 BalColorAtomic

From a valid colouring with `C` colours and target size `b = ⌊n/C⌋`, vertices of
over-full classes move to the smallest permissible under-full class, never adding a
colour. Class sizes live in a shared array, and **both ends of a move are reserved
with `omp atomic capture`**: entering class `k` does `old = size[k]++` and gives the
slot back if `old >= b`; leaving class `j` does `old = size[j]--` and gives it back
if `old <= b`. The size test and the update are thus one indivisible step, which
closes a race we found in the paper's pseudocode (concurrent movers overshooting
`b`). The move itself uses the TENTATIVE/FINAL protocol; a withdrawing vertex
restores its old colour.

### 3.3 Distributed layer (MPI)

Each of the `P` ranks owns a contiguous **1D block** of vertices and reads only its
own slice of the binary CSR file. Remote neighbours become read-only **ghost**
slots; send/receive index tables are precomputed once. Conflicts on **cut edges**
are resolved in rounds (Boman et al. [2]):

1. **Colour** the still-uncoloured local vertices with the local engine, treating
   known ghost colours as forbidden.
2. **Exchange** ghost colours with one `MPI_Alltoallv`; buffers line up element for
   element, so only colours travel, no vertex ids.
3. **Resolve**: on a cut edge with equal colours the endpoint with the **larger
   global id** uncolours itself; both ranks apply the same rule, so no extra message
   is needed.
4. **Terminate** when `MPI_Allreduce` of the conflict count is 0.

The smallest-id vertex in any conflict always keeps its colour, so every round
finalises at least one vertex and the loop terminates. Times are taken with
`MPI_Wtime` between barriers and reduced with `MPI_Allreduce(MAX)`; compute and
communication time, rounds, colours and the class-size RSD are recorded per run.

## 4. Correctness validation

- **Every run is validated.** Each rank scans its local and cut edges for a
  same-colour clash and the error count is `MPI_Allreduce`d into the CSV `valid`
  column. **All 690 timed grid runs report `valid = 1`.** For small graphs a second
  check gathers all colours to rank 0 and runs a sequential validator.
- **Stress tests** (`scripts/stress.sh`): every engine × `P × T` configuration × 100
  reps on the small test graphs and generated cliques (K32, K64), plus a
  ThreadSanitizer build.
- **Negative tests:** deliberately broken builds (ColorAtomic without the wait;
  BalColorAtomic without the wait or without reservation) are caught by the stress
  tests with invalid colourings, while the correct builds produce none.
- **Greedy equivalence:** at `T = 1` ColorAtomic produces exactly the Greedy colouring
  (every vertex identical) on all test graphs and both large graphs.

## 5. Experimental setup

| | |
|---|---|
| Machine | Intel Core i5-1135G7, 4 cores / **8 hardware threads**, 8 MiB L3, 12 GB RAM, no HTM |
| Software | Ubuntu 23.04, GCC 12.3 via Open MPI 4.1.4 `mpicxx`, `-O3 -march=native -fopenmp` (C++17), zero warnings |
| Launch | `OMP_NUM_THREADS=T mpirun --oversubscribe --bind-to none -np P ...` |

| Graph | Type | `n` | `m` (undirected) | max deg |
|---|---|---|---|---|
| road_usa | road network, near-regular | 23,947,347 | 28,854,312 | 9 |
| soc-LiveJournal1 | social network, power-law | 4,847,571 | 42,851,237 | 20,333 |

Both graphs come from the SuiteSparse Matrix Collection [3] (soc-LiveJournal1
originally from SNAP [4]), symmetrised and converted once to a binary CSR file so
loading is never timed. The grid is `P ∈ {1,2,4,8,16}` × `T ∈ {1,2,4,8}` × {IterSolve,
ColorLock, ColorAtomic} × both graphs, plus Greedy (`P = 1, T = 1`) and the balancing
runs (CLU vs BalColorAtomic, `P = 1`, `T ∈ {1,2,4,8}`): 138 cells, each **1 warm-up +
5 timed** runs; we report the **median**. Cells with `P × T > 8` oversubscribe the CPU
and are hatched in the plots. We pass `--bind-to none` because Open MPI's default
binding put all threads of a rank on one core, making ColorAtomic on road_usa 2.8×
slower (1051 ms vs 371 ms).

## 6. Results and analysis

Speedups are relative to Greedy: **1092 ms** on road_usa and **843 ms** on
soc-LiveJournal1. Figures are in `results/plots/` (speedup and efficiency heatmaps,
time vs workers, communication vs compute, rounds/colours, balancing table).

| Best configuration | road_usa | soc-LiveJournal1 |
|---|---|---|
| ColorAtomic | **326 ms, 3.35×** (P=1, T=8) | 479 ms, 1.76× (P=1, T=8) |
| IterSolve | 549 ms, 1.99× (P=2, T=4) | **355 ms, 2.38×** (P=1, T=8) |
| ColorLock | 658 ms, 1.66× | 829 ms, 1.02× |

![Speedup over Greedy for every P × T cell; hatched cells are oversubscribed (P × T > 8).](../results/plots/speedup_heatmaps.png)

**Regular vs power-law.** On road_usa ColorAtomic is the clear winner. The `perf
stat` study at `P = 1, T = 8` explains why: it uses the fewest cycles (**15.6 B**, vs
23.2 B ColorLock and 25.9 B IterSolve) and **2.6× fewer LLC-load-misses** than
IterSolve (6.3 M vs 16.3 M) — eager checking of a few critical neighbours touches far
less memory than IterSolve's repeated sweeps, as the paper claims. On
soc-LiveJournal1 the order flips: **IterSolve wins (355 vs 479 ms)** even though
ColorAtomic still uses fewer cycles (14.6 B vs 16.2 B) and LLC misses (43 M vs
58 M). ColorAtomic barely synchronises there (0–2 waits, 3–7 retries per run); the
gap is **load imbalance** — its static per-thread blocks concentrate the hub
vertices on a few threads, while IterSolve's `schedule(dynamic, 64)` keeps all eight
threads busy.

**Processes do not help on one laptop.** For every engine and graph the best time is
at **P = 1**. Extra ranks on an 8-thread machine add exchange rounds and
communication, not cores; the curves rise once `P × T > 8`. Rounds grow with `P`:
for ColorAtomic at `T = 1`, road_usa needs 1/2/3/4/5 rounds at P = 1/2/4/8/16 and
soc-LiveJournal1 1/2/4/7/9, because its hubs put many edges across the cut. Colours
stay at 5 on road_usa and grow only from 325 to 330 on soc-LiveJournal1.

**Balancing.** Both balancers cut the class-size RSD to near zero without adding
colours: road_usa ~94% → 0.0%, soc-LiveJournal1 ~950% → 0.03–0.09%. On
soc-LiveJournal1 (325 colours) BalColorAtomic scales from 2.85 s at `T = 1` to
**0.78 s at `T = 8`, 2.1× faster than CLU (1.67 s)**. On road_usa (only 5 colours)
both balancers get *slower* with threads (CLU 1.1 s at `T = 1`, 3.2 s at `T = 2`):
all threads hammer the same five size counters. Balancing cost is dominated by
contention on the shared class-size array, not by the moves.

## 7. Limitations and future work

All runs are on one laptop, so high-`P × T` cells measure overhead, not true
distributed scaling; the scripts run unchanged on a cluster. ColorAtomic needs
dynamic scheduling to win on power-law graphs. A 1D block partition ignores edge
cuts; a partitioner such as METIS would cut rounds on soc-LiveJournal1. GCC's libgomp
is not TSan-annotated, so the stress grid, not TSan, is our authoritative race check.

## 8. Conclusion

The paper's speedup does not need transactional memory: one atomic word per vertex
with a TENTATIVE/FINAL protocol keeps eager, critical-neighbour validation lock-free
and deadlock-free on a CPU without TSX. ColorAtomic is the fastest engine on the
regular road network (3.35× over Greedy, fewest cycles and cache misses), but on a
power-law graph load balance decides and dynamically scheduled IterSolve wins.
BalColorAtomic balances classes to near-zero RSD and beats CLU where its counters are
not contended. The hybrid MPI layer is correct and terminates, but on one
shared-memory machine `P = 1` is best. All 690 runs produced valid colourings.

## References

1. C. Giannoula, A. Peppas, G. Goumas, N. Koziris. High-performance and balanced
   parallel graph coloring on multicore platforms. *J. Supercomputing* 79:6373–6421,
   2023.
2. E. G. Boman, D. Bozdağ, Ü. Çatalyürek, A. H. Gebremedhin, F. Manne. A scalable
   parallel graph coloring algorithm for distributed memory computers. *Euro-Par*
   2005.
3. T. A. Davis, Y. Hu. The University of Florida Sparse Matrix Collection. *ACM
   TOMS* 38(1), 2011. https://sparse.tamu.edu
4. J. Leskovec, A. Krevl. SNAP Datasets: Stanford Large Network Dataset
   Collection, 2014. https://snap.stanford.edu/data
5. C. Giannoula. ColorTM source code. https://github.com/cgiannoula/ColorTM

## Appendix

- **Reproduction:** see `README.md` ("Reproduce the experiments"). Raw data:
  `results/raw/grid.csv` (690 rows) and `grid.meta`; figures: `results/plots/`;
  perf output: `results/perf/`.
- **Tools and libraries:** Open MPI 4.1.4, GCC 12.3 / libgomp (OpenMP), Linux `perf`;
  plots made with Python (pandas, matplotlib). The authors' ColorTM repository [5]
  was used only to understand the algorithms; our code is written independently.
- **AI assistance disclosure:** AI assistance (Claude, Anthropic) was used to help
  plan the work, draft documentation and this report, and write and test code; all
  algorithms, correctness arguments and experiments were reviewed by the authors,
  and every timed number comes from our own runs.
