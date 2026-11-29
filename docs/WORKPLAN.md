# Work Plan and Task Division

CS3006 PDC semester project: Paper #17 (ColorTM / BalColorTM). Final submission due **Friday 4 December 2026**.

Two members, each owning half the code. Every PR is reviewed by the other member, so both of us can explain any file at the demo.

| | Member A: Zoya Ahmad (23i-0805) | Member B: [Member 2 Name] ([Roll No.]) |
|---|---|---|
| **Owns** | Graph core and the **new algorithms** (our contribution) | **Baselines, testing and experiments** |
| Code | Graph loader + CSR, Greedy, ColorAtomic, BalColorAtomic, bitset + dynamic-schedule variants, sync counters | Validator, hand-checkable test graphs, CLI driver, IterSolve, ColorLock, CLU, stress tests, experiment + plot scripts |
| Report | Paper summary, design of ColorAtomic / BalColorAtomic, correctness argument | Experimental setup, results, bottleneck analysis, README |
| Slides / demo | Paper, contribution, protocol | Correctness evidence, results, live run |

---

## 1. Task list

Tick a box when the task is merged into `main`. "Depends on" means do not start until that task is merged.

### Day 1: Mon 30 Nov (foundation)

| ID | Owner | Task | Depends on | Done when |
|---|---|---|---|---|
| A1 | Zoya | Matrix Market (`.mtx`) loader: read, symmetrize, drop self-loops, build CSR | none | Loads a test `.mtx` and prints n, m, max/avg degree |
| A2 | Zoya | Binary CSR cache (save/load) so loading is excluded from timing | A1 | Second load reads the cache |
| A3 | Zoya | Sequential **Greedy** (first-fit) | A1 | Valid on all test graphs |
| B1 | Member 2 | **Validator** (every vertex colored, no conflicting edge, colors <= max degree + 1) and color-class statistics (count, RSD of class sizes) | none | Catches a hand-made invalid coloring |
| B2 | Member 2 | Hand-checkable test graphs in `data/small/`: P6, C5, star K1,5, K3,3, K5, Petersen, 8-vertex example; expected Greedy colors noted in `data/small/README.md` | none | Files committed with expected results |
| B3 | Member 2 | CLI driver `main`: `--graph`, `--algo`, `--threads`, `--reps`, `--schedule`; prints CSV line (see Section 3) | A1 | Runs Greedy end-to-end |

- [ ] A1  - [ ] A2  - [ ] A3  - [ ] B1  - [ ] B2  - [ ] B3

### Day 2: Tue 1 Dec (parallel coloring)

| ID | Owner | Task | Depends on | Done when |
|---|---|---|---|---|
| A4 | Zoya | **ColorAtomic** (NONE / TENTATIVE / FINAL, seq_cst atomics, smaller-id wins, larger waits) with retry/wait counters | A3, B1 | Valid on all graphs; 1 thread output == Greedy |
| B4 | Member 2 | **IterSolve** (speculate, detect, recolor; OpenMP + barriers) | A1, B1 | Valid on all graphs, 1 to max threads |
| B5 | Member 2 | **ColorLock** (per-vertex `omp_lock_t`, locks taken in increasing id order) | A1, B1 | Valid; 1 thread output == Greedy |

- [ ] A4  - [ ] B4  - [ ] B5

### Day 3: Wed 2 Dec (balancing, optimizations, stress)

| ID | Owner | Task | Depends on | Done when |
|---|---|---|---|---|
| A5 | Zoya | **BalColorAtomic** (same protocol + `omp atomic capture` slot reservation, never exceeds b) | A4 | Same #colors as input coloring, RSD drops, valid |
| A6 | Zoya | ColorAtomic variants: bitset forbidden set (`__builtin_ctzll`); chunk-relative critical set for `schedule(dynamic)` | A4 | Both valid; selectable from CLI |
| B6 | Member 2 | **CLU** balancing baseline | B1, A3 | Valid, same #colors as input |
| B7 | Member 2 | Stress tests: 100 reps per graph at 1x and 2x hardware threads, dense random graphs and cliques; ThreadSanitizer build; deliberately broken protocol (no waiting) must be caught | A4, B5 | `scripts/stress.sh` passes; broken version fails |
| B8 | Member 2 | `scripts/get_data.sh`: download the 6 SuiteSparse graphs + R-MAT generator | none | Graphs in `data/large/` (git-ignored) |

- [ ] A5  - [ ] A6  - [ ] B6  - [ ] B7  - [ ] B8

### Day 4: Thu 3 Dec (experiments)

| ID | Owner | Task | Depends on | Done when |
|---|---|---|---|---|
| A7 | Zoya | `perf stat` LLC-miss runs (IterSolve vs ColorAtomic); retry/wait/critical-set statistics | A4, B4 | Raw output saved in `results/` |
| B9 | Member 2 | `scripts/run_experiments.sh`: strong scaling 1..max threads, all variants, all graphs, 1 warm-up + 5 timed runs, CSV to `results/` | B3, B8 | One CSV with every run |
| B10 | Member 2 | `scripts/plot.py`: speedup, efficiency, #colors, RSD plots + summary tables (median of 5) | B9 | PNGs in `results/plots/` |

- [ ] A7  - [ ] B9  - [ ] B10

### Day 5: Fri 4 Dec (submission)

| ID | Owner | Task |
|---|---|---|
| R1 | Zoya | Report: problem & paper summary, scope, design + pseudocode, correctness argument |
| R2 | Member 2 | Report: experimental setup, results, bottlenecks, limitations; README (build, run, reproduce) |
| R3 | Both | Slides (5-7), AI-assistance disclosure, `demo-links`, ZIP `PDC_C_GroupXX.zip`, test that it compiles from a clean clone |

- [ ] R1  - [ ] R2  - [ ] R3

---

## 2. Repository layout and who touches what

```
src/        C++ sources (see ownership table below)
tests/      test drivers and stress tests                   (Member 2)
scripts/    build, data download, experiments, plotting     (Member 2; A7 perf script: Zoya)
data/small/ hand-checkable graphs, committed                (Member 2)
data/large/ SuiteSparse graphs, git-ignored                 (downloaded by scripts/get_data.sh)
results/    raw CSVs, perf output, plots                    (both)
docs/       work plan, milestone 2 proposal and slides
report/     final report source and PDF                     (both)
```

| File in `src/` | Owner |
|---|---|
| `graph.h`, `graph.cpp` (CSR, loader, cache) | Zoya |
| `greedy.cpp` | Zoya |
| `coloratomic.cpp` | Zoya |
| `balance_atomic.cpp` | Zoya |
| `validate.h`, `validate.cpp` | Member 2 |
| `itersolve.cpp` | Member 2 |
| `colorlock.cpp` | Member 2 |
| `balance_clu.cpp` | Member 2 |
| `main.cpp` (CLI driver) | Member 2 |
| `stats.h` (shared counters struct) | Zoya writes it on Day 1, both use it |

Only the owner edits a file; the other member suggests changes in the PR review. This avoids merge conflicts.

---

## 3. Shared interfaces (agree before Day 2)

These are the contracts both members code against, so work can happen in parallel. Agree on them on Day 1 and do not change them without telling the other member.

**Graph (CSR).** Undirected, symmetrized, no self-loops, 32-bit vertex ids.
- `n`: number of vertices
- `offsets`: size n+1; neighbours of v are `adj[offsets[v] .. offsets[v+1]-1]`
- `adj`: size 2m (each undirected edge stored in both directions)

**Coloring.** A `std::vector<int>` of size n; color ids start at 0; `-1` means uncolored. Internal states (e.g. TENTATIVE flag bits) must never appear in the returned vector.

**Algorithm functions.** Every coloring algorithm takes the graph, the thread count and a stats object, and returns a coloring. Every balancing algorithm takes the graph, a valid coloring (modified in place), the thread count and a stats object. Each function times only its own kernel.

**Stats object** (filled by every algorithm): kernel time in ms, number of colors, retries, waits, total critical-set size, rounds (IterSolve only).

**CSV output line** (one per timed run, written by `main`):
```
graph,n,m,algo,schedule,threads,rep,time_ms,colors,rsd_pct,retries,waits,valid
```

---

## 4. Git workflow

1. Never commit directly to `main` after the initial scaffold.
2. One branch per task: `a4-coloratomic`, `b5-colorlock`, etc.
3. Open a pull request; the **other member reviews and merges**. The reviewer must be able to explain the code afterwards.
4. Before merging: it compiles with `-Wall -Wextra` and the validator passes on all `data/small/` graphs.
5. Commit messages: `A4: add tentative/final validation loop`.
6. Never commit `data/large/`, binaries or build output (see `.gitignore`).

## 5. Rules from the project guide to keep in mind

- No timing numbers from the paper or the authors' repo; every number comes from our own runs.
- Acknowledge https://github.com/cgiannoula/ColorTM in the README; mark any adapted fragment in the source.
- Measure the kernel only (not loading, allocation, printing); report the median of repeated runs.
- Report CPU, cores/threads, RAM, OS, compiler and flags.
- Disclose AI assistance in the report.
- Both members must be able to explain the paper, every algorithm, the parallelization strategy and the results at the demo.
