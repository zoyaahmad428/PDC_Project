# High-performance and Balanced Parallel Graph Coloring — Project Report

CS3006 Parallel and Distributed Computing, Fall 2026. Base paper #17: Giannoula
et al., *High-performance and balanced parallel graph coloring on multicore
platforms*, J. Supercomputing 79:6373-6421, 2023.

**Group:** PDC_group08, Section C — Zoya Ahmad (23i-0805), Zarpash Nasim (23i-0027)

> Author split (see `docs/WORKPLAN.md`): **R1 (Zoya)** — Sections 1-3 and 5a.
> **R2 (Zarpash)** — Sections 4, 6, 7, 8 and the README. Sections marked
> *[R1]* are drafted by Zoya; this file is the shared skeleton.

---

## 1. Problem and paper summary  *[R1]*

*(Zoya: the colouring problem, ColorTM/BalColorTM, the TSX transaction, and why
we replace it.)*

## 2. Scope and the MPI extension  *[R1 + note]*

*(Zoya: scope and the shared-memory contribution.)* The proposal treated MPI as
out of scope; the course requires a distributed run, so we added a distributed
layer on top of the shared-memory engines. Its design is Section 4.

## 3. Shared-memory engine design and correctness  *[R1]*

*(Zoya: ColorAtomic TENTATIVE/FINAL protocol, pseudocode, correctness argument.
Member 2's baseline engines IterSolve and ColorLock are summarised in Section 4.3
since they share the distributed layer's conflict rule.)*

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

*(Zoya: CPU model, physical cores and hardware threads, RAM, OS and kernel,
compiler and version, MPI implementation and version. All timed numbers come
from this one machine.)*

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
step. So the cache advantage does not carry over to the power-law graph.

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
