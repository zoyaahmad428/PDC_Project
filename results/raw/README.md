# results/raw - final experiment grid (task A10)

Raw output of `scripts/run_grid.sh` (task B10). Run by Zoya on her laptop in a
single uninterrupted pass (no restarts), on AC power, with other programs closed.

| File | Content |
|---|---|
| `grid.csv`  | One line per timed run, columns as in WORKPLAN Section 3 (header in line 1). 690 rows = 138 cells x 5 timed runs (each cell: 1 discarded warm-up + 5 timed). All 690 rows have `valid=1`. |
| `grid.meta` | Metadata written by `run_grid.sh` (UTC start time, host, nproc, grid lists, reps). |
| `grid.log`  | Console log of the run (one `>>` line per cell; no warnings or errors). |

The perf-counter study (task A9) is separate, in `results/perf/` (branch `a9-perf`).

## Grid

- Coloring: engines `itersolve`, `colorlock`, `coloratomic` x P = 1, 2, 4, 8, 16 x
  T = 1, 2, 4, 8 x datasets `road_usa`, `soc-LiveJournal1` (120 cells).
- Greedy reference: `greedy` at P = 1, T = 1, per dataset (2 cells). All speedups
  are relative to it.
- Balancing: color with ColorAtomic, then rebalance with `clu` or
  `balcoloratomic` at P = 1, T = 1, 2, 4, 8, per dataset (16 cells). In these rows
  the `engine` column is the balancer and `time_ms` is the balancing time only.
- Cells with P x T > 8 (the hardware threads) are oversubscribed; mark them when
  plotting.

## Machine

| | |
|---|---|
| CPU | 11th Gen Intel Core i5-1135G7 @ 2.40 GHz (max 4.2 GHz), 1 socket |
| Cores / threads | 4 physical cores, 2 hardware threads per core = 8 hardware threads (`nproc` = 8) |
| L3 cache | 8 MiB |
| RAM | 12 GB (11 GiB usable) |
| OS | Ubuntu 23.04 |
| Kernel | Linux 6.2.0-39-generic |
| Compiler | g++ (Ubuntu 12.3.0-1ubuntu1~23.04) 12.3.0, via Open MPI's `mpicxx`; OpenMP = GCC libgomp |
| MPI | Open MPI 4.1.4 |
| Power | On AC (charger connected) for the whole run |

## Datasets

`data/large/<name>.csrbin`, from the SuiteSparse Matrix Collection archives
that `scripts/get_data.sh` uses, converted with `src/convert.cpp`; symmetrized, self-loops and duplicate edges removed:

| Dataset | n | m (undirected edges) | max degree |
|---|---|---|---|
| road_usa (DIMACS10) | 23,947,347 | 28,854,312 | 9 |
| soc-LiveJournal1 (SNAP, via SuiteSparse) | 4,847,571 | 42,851,237 | 20,333 |

## Code version and flags

- Code: `main` at commit `796300f` (includes the fix that always passes
  `--oversubscribe --bind-to none`).
- Build (done by `run_grid.sh`):
  `mpicxx -O3 -march=native -fopenmp -Wall -Wextra <all src/*.cpp except convert.cpp> -o build/color`
  (zero warnings; g++ 12 defaults to C++17).
- Every cell is launched as
  `OMP_NUM_THREADS=T mpirun --oversubscribe --bind-to none -np P build/color --graph data/large/<dataset>.csrbin --threads T --reps 6 --dataset <dataset> --engine <engine> [--balance clu|balcoloratomic]`
- Time: from 2026-12-02 20:44 UTC to 22:04 UTC (about 1 h 20 min).

## Exact commands

```bash
# data/large/*.csrbin were made on 2026-12-01 from the same SuiteSparse archives
# that scripts/get_data.sh downloads, converted with the same tool:
#   convert <name>.mtx data/large/<name>.csrbin   (src/convert.cpp, reads back and verifies)
# On a new machine, run scripts/get_data.sh instead.
scripts/run_grid.sh --dry-run  # checked: 138 commands, all with --oversubscribe --bind-to none
nohup setsid bash scripts/run_grid.sh > results/raw/grid.log 2>&1 < /dev/null &
```

Completeness check after the run (every cell has exactly 5 rows, all valid):

```bash
awk -F, 'NR>1{c[$1" "$5" "$6" "$7]++; if($18!=1)bad++}
         END{for(k in c) if(c[k]!=5) print "BAD", k, c[k]; print length(c), "cells,", bad+0, "invalid"}' results/raw/grid.csv
# -> 138 cells, 0 invalid
```
