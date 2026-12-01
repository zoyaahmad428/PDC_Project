# Experiment Plan

What we run, on which data, and what we report. Member 2 writes the download, grid and plot scripts; **Zoya runs every final experiment on her laptop** (native Ubuntu, 12 GB RAM) so all numbers come from one machine. See [`WORKPLAN.md`](WORKPLAN.md) Section 1a.

## 1. Datasets (two)

| | Dataset 1 | Dataset 2 |
|---|---|---|
| Source | **SuiteSparse Matrix Collection** (the source used by the paper), https://sparse.tamu.edu | **SuiteSparse Matrix Collection, SNAP group** (originally from SNAP, Stanford), https://sparse.tamu.edu/MM/SNAP/soc-LiveJournal1.tar.gz |
| Graph | `road_usa` (DIMACS10 group) | `soc-LiveJournal1` (SNAP group) |
| Kind | US road network: very regular, max degree 9 | Social network: power-law, a few vertices with huge degree |
| Size in the paper's Table 1 | 23,947,347 vertices, 57,708,624 nonzeros | 4,847,571 vertices, 68,993,773 nonzeros |
| File format | Matrix Market (`.mtx`) | Matrix Market (`.mtx`) |
| Why | The easy case: few conflicts, good balance | The hard case: many conflicts around hubs, load imbalance between ranks and threads |

We report n and m as computed by **our own loader** after symmetrizing and removing self-loops and duplicates.

Both graphs are also in the paper's evaluation, so we can discuss our trends next to theirs (without copying their numbers).

The hand-checkable graphs in `data/small/` are used **only for correctness**, not for timing.

## 2. The grid

| Parameter | Values |
|---|---|
| MPI processes P | 1, 2, 4, 8, 16 |
| OpenMP threads per process T | 1, 2, 4, 8 |
| Local engine | IterSolve, ColorLock, ColorAtomic |
| Dataset | road_usa, soc-LiveJournal1 |
| Repetitions | 1 warm-up (discarded) + 5 timed |

That is 5 x 4 = **20 configurations** per engine and dataset, so 20 x 3 x 2 = 120 cells and 720 timed runs, plus the reference runs below.

**Reference runs:** sequential Greedy (P = 1, T = 1) on both datasets, 5 reps. All speedups are relative to Greedy.

**Balancing runs (shared memory only):** CLU vs BalColorAtomic at P = 1, T = 1, 2, 4, 8, on the ColorAtomic output of each dataset.

### Example commands (final syntax set by the CLI, task B7)

```
export OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_PLACES=cores
mpirun -np 8 --map-by slot:PE=4 --bind-to core ./color --graph data/large/road_usa.csrbin --engine coloratomic --threads 4 --reps 6
```

If P x T is larger than the machine's hardware threads, use `--oversubscribe --bind-to none`.

## 3. Hardware caveat: oversubscription

The largest configuration is 16 x 8 = **128** threads. A laptop has far fewer hardware threads, so many grid cells **oversubscribe** the CPU (more software threads than hardware threads). We will:

1. Run the full grid as required.
2. Record the machine's physical cores and hardware threads in the report.
3. Mark every cell where P x T > hardware threads in the tables and heatmaps (e.g. hatched or greyed).
4. Treat those cells as an **overhead study** (scheduling, communication, extra rounds), not as scaling results.
5. If the two-node cluster from Assignment 3 or a lab machine is available, run the grid there too and report it as a second platform.

## 4. Metrics

| Metric | How | Why |
|---|---|---|
| Total time | `MPI_Wtime`, barrier before and after the kernel, max over ranks | Main performance number |
| Compute vs communication time | Timers around local engine and around exchange + `Allreduce` | Shows where time goes as P grows |
| Speedup S | T_greedy / T_(P,T) | Required by the guide |
| Efficiency E | S / (P x T) | Required by the guide |
| Rounds | Count of distributed rounds until 0 cut conflicts | Cost of the distributed fix-up |
| Cut conflicts per round | `MPI_Allreduce` sum | Explains extra rounds |
| Number of colors | Global max + 1 | Quality cost of parallelism |
| Color-class RSD | std / mean of class sizes, % | Balance (the paper's metric) |
| Retries, waits, critical-set size | ColorAtomic / ColorLock counters | Explains local synchronization cost |
| LLC misses | `perf stat -e LLC-load-misses`, P = 1 | Tests the paper's "eager is cache-friendly" claim |
| Valid | Distributed validator | Every run must be 1 |

## 5. Plots and tables (task B11)

1. **Speedup heatmap** P x T, one per engine per dataset (6 heatmaps), oversubscribed cells marked.
2. **Efficiency heatmap**, same layout.
3. **Line plot:** time vs total workers (P x T) for the three engines, one per dataset.
4. **Stacked bars:** compute vs communication time for P = 1..16 at a fixed T (e.g. T = 2).
5. **Rounds and number of colors** vs P.
6. **Balancing table:** RSD and time for CLU vs BalColorAtomic.
7. **Summary table** of medians for the report appendix.

## 6. Hypotheses to test (and to discuss honestly if they fail)

- H1. At P = 1, ColorAtomic is at least as fast as ColorLock and faster than IterSolve as T grows.
- H2. road_usa scales better than soc-LiveJournal1 for every engine, because it has fewer conflicts and better balance.
- H3. As P grows, communication time and the number of rounds increase, so for a fixed total of workers, fewer processes with more threads (e.g. P = 2, T = 8) beat many processes with few threads (P = 16, T = 1).
- H4. The number of colors grows slightly with P x T.
- H5. Oversubscribed cells get slower, not faster.

## 7. Reproducibility checklist

- [ ] CPU model, physical cores, hardware threads, RAM
- [ ] OS and kernel version, compiler and version, MPI implementation and version
- [ ] Exact compile flags and `mpirun` commands (saved in `results/raw/README.md`)
- [ ] Raw CSVs committed in `results/raw/`
- [ ] Plots regenerate from the CSVs with one command
