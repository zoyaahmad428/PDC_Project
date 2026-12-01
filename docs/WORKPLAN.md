# Work Plan and Task Division (v2: hybrid MPI + OpenMP)

CS3006 PDC semester project: Paper #17 (ColorTM / BalColorTM). Final submission due **Friday 4 December 2026**.

> **What changed from v1 (1 Dec):** the experiments must now run on a grid of **1, 2, 4, 8, 16 MPI processes x 1, 2, 4, 8 OpenMP threads**, on **two datasets**. The proposal treated MPI as out of scope, so this plan adds a **distributed layer**: each MPI rank colors its part of the graph with our shared-memory engines (ColorAtomic, ColorLock, IterSolve), and the ranks fix conflicts on edges between ranks by exchanging boundary colors. The full experiment specification is in [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md).

---

## 0. Overview

### What we are building

```
                    +--------------------------------------------+
  graph file  --->  |  rank 0 .. rank P-1 (MPI, one block each)  |
                    |   +--------------------------------------+ |
                    |   | local engine with T OpenMP threads:  | |
                    |   |  ColorAtomic / ColorLock / IterSolve | |
                    |   +--------------------------------------+ |
                    |   boundary-color exchange + conflict fix   |
                    +--------------------------------------------+
                                       |
                             validator, CSV results
```

- **Inside a rank (shared memory):** the paper's ideas. Speculate, check only critical neighbours, retry eagerly. This is where our ColorAtomic contribution lives.
- **Between ranks (distributed memory):** ranks cannot read each other's memory, so cross-rank conflicts are handled in rounds, as in Boman et al. 2005 (the distributed algorithm IterSolve came from). Color, exchange boundary colors, the endpoint with the larger global id recolors, repeat until there are no conflicts.

### Who owns what

| | Member A: Zoya Ahmad (23i-0805) | Member B: [Member 2 Name] ([Roll No.]) |
|---|---|---|
| **Role** | Graph data and the **shared-memory engines** (our contribution) | The **distributed MPI layer**, baselines and the **experiment pipeline** |
| **Code** | Loaders (SuiteSparse `.mtx`, SNAP edge list), CSR, binary cache, partitioning + ghost/boundary lists, Greedy, ColorAtomic, BalColorAtomic, sync counters | MPI driver (rounds, boundary exchange, conflict resolution, termination), IterSolve, ColorLock, CLU, validator, test graphs, CLI |
| **Experiments** | `perf stat` cache-miss study, retry/wait statistics, stress tests of ColorAtomic | Grid runner script, dataset download, plotting |
| **Report** | Paper summary, local-engine design, ColorAtomic correctness argument | Distributed design, experimental setup, results and bottleneck analysis, README |
| **Slides / demo** | Paper, contribution, protocol | Distributed layer, results, live run |

The split is balanced so each person owns one big piece (Zoya: ColorAtomic; Member 2: the MPI layer) plus smaller supporting pieces.

---

## 1. Schedule and task list

Tick a box when the task is merged into `main`. **Depends on** means do not start until that task is merged; until then, code against the interfaces in Section 3.

### Day 1: Tue 1 Dec, evening (foundation, both in parallel)

| ID | Owner | Task | Depends on | Done when |
|---|---|---|---|---|
| A1 | Zoya | Loaders: SuiteSparse Matrix Market (`.mtx`) **and** SNAP edge list (`.txt`, `#` comments). Both: symmetrize, drop self-loops and duplicates, relabel to 0..n-1, build CSR | none | Prints n, m, max/avg degree for both formats |
| A2 | Zoya | Binary CSR file (header + offsets + adj) so loading is outside timing, and **any rank can read only its own slice** | A1 | Rank r reads vertices [lo, hi) without loading the whole graph |
| A3 | Zoya | `stats.h`: shared counters struct (fields in Section 3) | none | Merged first thing, Day 1 |
| B1 | Member 2 | Validator: every vertex colored, no edge with equal colors, colors <= max degree + 1, color-class sizes and RSD | none | Catches a hand-made invalid coloring |
| B2 | Member 2 | Hand-checkable graphs in `data/small/` (P6, C5, K1,5, K3,3, K5, Petersen, 8-vertex example) with expected Greedy colors in `data/small/README.md` | none | Committed |
| B3 | Member 2 | `scripts/get_data.sh`: download road_usa (SuiteSparse) and soc-LiveJournal1 (SNAP) into `data/large/`, then convert both to binary CSR | A1 (for conversion) | Both `.csrbin` files exist |

- [ ] A1  - [ ] A2  - [ ] A3  - [ ] B1  - [ ] B2  - [ ] B3

### Day 2: Wed 2 Dec (engines and distributed layer)

| ID | Owner | Task | Depends on | Done when |
|---|---|---|---|---|
| A4 | Zoya | Partitioning: 1D block split of vertices across P ranks; per rank, mark **interior** vertices (all neighbours local) and **boundary** vertices; build ghost lists (which remote vertices each rank needs, and which of its own vertices each other rank needs) | A2 | For P = 1..16 on the small graphs, ghost lists match a hand check |
| A5 | Zoya | Sequential **Greedy** (reference, P = 1, T = 1) | A1 | Valid on all graphs |
| A6 | Zoya | **ColorAtomic** local engine (NONE / TENTATIVE / FINAL, seq_cst, smaller id wins, larger waits; ghost colors are read-only and count as forbidden) with retry/wait counters | A3, A5 | Valid; with T = 1 and P = 1 output == Greedy |
| B4 | Member 2 | **MPI driver**: `MPI_Init_thread(FUNNELED)`, each rank loads its slice; loop: (1) local engine colors uncolored local vertices, (2) exchange boundary colors with `MPI_Alltoallv` (only the master thread calls MPI), (3) on every cut edge with equal colors the endpoint with the larger global id becomes uncolored, (4) `MPI_Allreduce` of the conflict count; stop at 0. Record rounds, comm time, compute time | A2, A4 (can start against a stub engine) | Valid colorings for P = 1..16 on small graphs |
| B5 | Member 2 | **IterSolve** local engine | A3 | Valid at T = 1..8 |
| B6 | Member 2 | **ColorLock** local engine (`omp_lock_t` per vertex, ordered acquisition) | A3 | Valid; T = 1 output == Greedy |
| B7 | Member 2 | CLI `main`: `--graph --engine --threads --reps`, run with `mpirun -np P`; rank 0 prints one CSV line per run (Section 3) | B4 | Runs end-to-end on a small graph |

- [ ] A4  - [ ] A5  - [ ] A6  - [ ] B4  - [ ] B5  - [ ] B6  - [ ] B7

### Day 3: Thu 3 Dec (correctness, balancing, full runs)

| ID | Owner | Task | Depends on | Done when |
|---|---|---|---|---|
| A7 | Zoya | Stress tests: 100 reps per small/dense graph, all P x T on the grid, cliques; ThreadSanitizer build (P = 1); deliberately broken ColorAtomic (no waiting) must be caught | A6, B4 | `scripts/stress.sh` passes; broken version fails |
| A8 | Zoya | **BalColorAtomic** (P = 1, T = 1,2,4,8; `omp atomic capture` slot reservation, never exceeds b) | A6 | Same #colors as input, RSD drops, valid |
| B8 | Member 2 | **CLU** balancing baseline (P = 1, T = 1,2,4,8) | B1 | Valid, same #colors as input |
| B9 | Member 2 | Distributed validation: after the final round each rank checks its local and cut edges; `MPI_Allreduce` of the error count; for small graphs also gather to rank 0 and run the full validator | B4, B1 | Every grid run reports `valid=1` |
| B10 | Member 2 | `scripts/run_grid.sh`: the full grid from `EXPERIMENT_PLAN.md`, 1 warm-up + 5 timed runs, all CSV into `results/raw/` | B7, B3 | One CSV with every run; **start the long runs Thursday evening** |
| A9 | Zoya | `perf stat` LLC-miss runs, P = 1 (IterSolve vs ColorLock vs ColorAtomic) and retry/wait statistics | A6, B5, B6 | Output in `results/perf/` |

- [ ] A7  - [ ] A8  - [ ] B8  - [ ] B9  - [ ] B10  - [ ] A9

### Day 4: Fri 4 Dec (analysis and submission)

| ID | Owner | Task |
|---|---|---|
| B11 | Member 2 | `scripts/plot.py`: speedup and efficiency heatmaps (P x T), time breakdown (compute vs communication), rounds, #colors; median of 5 |
| R1 | Zoya | Report: problem and paper summary, scope (and the MPI scope change), local-engine design + pseudocode, correctness argument |
| R2 | Member 2 | Report: distributed design, setup (CPU, RAM, OS, compiler, MPI version, flags), results, bottlenecks, limitations; README build/run/reproduce |
| R3 | Both | 5-7 slides, AI disclosure, `demo-links`, ZIP `PDC_C_GroupXX.zip`, compile-test from a clean clone |

- [ ] B11  - [ ] R1  - [ ] R2  - [ ] R3

### If we fall behind: what to cut, in this order

1. Bitset and dynamic-scheduling variants (already removed from this plan; add back only if there is time).
2. `perf stat` study (A9).
3. BalColorAtomic and CLU (A8, B8): mention as future work.
4. Reduce reps from 5 to 3.

**Never cut:** Greedy, ColorAtomic, the MPI layer, the validator, the two datasets or the full P x T grid. These are the required parts.

---

## 2. Repository layout and file ownership

```
src/        C++ sources (ownership below)
tests/      stress tests and test drivers           (Zoya: stress; Member 2: validator tests)
scripts/    get_data.sh, run_grid.sh, plot.py       (Member 2); stress.sh, perf.sh (Zoya)
data/small/ hand-checkable graphs, committed        (Member 2)
data/large/ road_usa, soc-LiveJournal1, git-ignored (downloaded by scripts/get_data.sh)
results/    raw/ CSVs, perf/, plots/                (both)
docs/       this plan, EXPERIMENT_PLAN.md, milestone 2 proposal and slides
report/     final report                            (both)
```

| File in `src/` | Owner |
|---|---|
| `graph.h`, `graph.cpp` (loaders, CSR, binary file, slice reading) | Zoya |
| `partition.h`, `partition.cpp` (block split, interior/boundary, ghost lists) | Zoya |
| `stats.h` | Zoya |
| `greedy.cpp` | Zoya |
| `engine_coloratomic.cpp` | Zoya |
| `balance_atomic.cpp` | Zoya |
| `engine_colorlock.cpp` | Member 2 |
| `engine_itersolve.cpp` | Member 2 |
| `engines.h` (declarations of all engines) | Member 2 creates on Day 2; each owner adds their own line |
| `distributed.h`, `distributed.cpp` (MPI rounds, exchange, conflicts) | Member 2 |
| `validate.h`, `validate.cpp` | Member 2 |
| `balance_clu.cpp` | Member 2 |
| `main.cpp` | Member 2 |

Only the owner edits a file; the other member suggests changes in the PR review.

---

## 3. Shared interfaces (agree on Day 1, before writing engines)

These contracts let both members work at the same time. Do not change one without telling the other.

**Global graph.** Undirected, symmetrized, no self-loops or duplicate edges, vertex ids 0..n-1 (32-bit). CSR: `offsets` (n+1 entries, 64-bit since m can exceed 2^31 entries in future graphs) and `adj` (2m entries, 32-bit).

**Binary CSR file** (written by A2, read by every rank): header {magic, n, 2m}, then `offsets`, then `adj`. Rank r computes its block [lo, hi) and seeks directly to `offsets[lo..hi]` and the matching part of `adj`.

**Local part on each rank** (built by A4): the global ids [lo, hi) it owns, its CSR rows with neighbour ids kept **global**, a flag per vertex (interior or boundary), the list of ghost vertices (remote neighbours) and, for each other rank, the list of local boundary vertices that rank needs.

**Color array on each rank.** Colors of local vertices plus a read-only copy of ghost colors. Color ids start at 0; `-1` = uncolored. Engine-internal states (TENTATIVE flag bits) must never leave the engine.

**Local engine contract** (what Member 2's driver calls, what both members' engines implement): given the local part, the current color array (local + ghost), the list of local vertices to color this round, the thread count T and a stats object, the engine colors exactly those vertices so that there are **no conflicts among local vertices** and no conflict with any **already-colored** ghost. Conflicts with ghosts that change in the same round are the driver's job.

**Conflict rule between ranks** (both sides must apply the same rule, so no message is needed): on a cut edge (u local, w ghost) with equal colors, the vertex with the **larger global id** becomes uncolored and is recolored next round.

**Stats object** (`stats.h`): total time, compute time, communication time (ms); rounds; colors (global max + 1 via `MPI_Allreduce`); retries; waits; total critical-set size; cross-rank conflicts per round.

**CSV line** (one per timed run, printed by rank 0):
```
dataset,graph,n,m,engine,procs,threads,rep,time_ms,compute_ms,comm_ms,rounds,colors,rsd_pct,retries,waits,cut_conflicts,valid
```

---

## 4. Git workflow

1. Do not commit directly to `main`; one branch per task (`a6-coloratomic`, `b4-mpi-driver`, ...).
2. Open a pull request; the **other member reviews and merges** and must be able to explain the code afterwards.
3. Before merging: builds with `mpicxx -O3 -march=native -fopenmp -Wall -Wextra` and the validator passes on all `data/small/` graphs.
4. Commit messages start with the task ID: `B4: add boundary color exchange`.
5. Never commit `data/large/`, `.csrbin` files, binaries or build output.

## 5. Daily sync (10 minutes)

Each evening, both members post in the group chat: tasks merged today, tasks blocked and on what, tomorrow's tasks. If an interface in Section 3 needs to change, agree in the chat first and update this file in the same PR.

## 6. Rules from the project guide

- Every number comes from our own runs; nothing copied from the paper or the authors' repository.
- Acknowledge https://github.com/cgiannoula/ColorTM in the README; mark any adapted fragment in the source.
- Time only the kernel, not loading, allocation or printing; report the median of repeated runs.
- Report CPU, cores/threads, RAM, OS, compiler, MPI implementation and flags.
- Disclose AI assistance in the report.
- Both members must be able to explain the paper, every algorithm, the MPI and OpenMP parallelization, and the results at the demo.
