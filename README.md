# Eager Speculative Graph Coloring without Hardware Transactional Memory

CS3006 Parallel and Distributed Computing, Fall 2026: research-based semester project.

**Base paper (#17):** C. Giannoula, A. Peppas, G. Goumas, N. Koziris. *High-performance and balanced parallel graph coloring on multicore platforms.* The Journal of Supercomputing 79:6373-6421, 2023. doi:10.1007/s11227-022-04894-6

**Group:** [Group Name], Section [C]
- Zoya Ahmad (23i-0805)
- Zarpash Nasim ([Roll No.])

## What this project does

The paper's ColorTM and BalColorTM algorithms color a graph in parallel by speculating a color, validating it against a few "critical" neighbours inside an Intel TSX hardware transaction, and retrying eagerly on conflict. TSX is disabled or absent on most current CPUs, so we keep the paper's algorithmic ideas but replace the hardware transaction with a lock-free **TENTATIVE / FINAL protocol built from OpenMP seq_cst atomics** (ColorAtomic, BalColorAtomic). We compare against sequential Greedy, IterSolve, the paper's lock-based ColorLock and the CLU balancing scheme.

The program is **hybrid MPI + OpenMP**: each MPI rank colors its block of the graph with one of the shared-memory engines (ColorAtomic, ColorLock or IterSolve), and ranks resolve conflicts on edges between them by exchanging boundary colors in rounds. Experiments cover **1, 2, 4, 8, 16 MPI processes x 1, 2, 4, 8 threads** on two datasets: `road_usa` from the SuiteSparse Matrix Collection and `soc-LiveJournal1` from SNAP (SuiteSparse SNAP group).

- Task division and schedule: [`docs/WORKPLAN.md`](docs/WORKPLAN.md)
- Experiment grid, datasets and metrics: [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md)
- Milestone 2 proposal and slides: [`docs/milestone2/`](docs/milestone2/)
- Final report: [`report/report.md`](report/report.md)

## Requirements

- A C++17 compiler with OpenMP and an MPI implementation (we use `mpicxx` from **Open MPI**; MPICH also works). On Windows, build and run inside **WSL (Ubuntu)** or any native Linux.
  - Ubuntu: `sudo apt install build-essential libopenmpi-dev openmpi-bin`
- Python 3 with **pandas** and **matplotlib**, for the plots only (`pip install pandas matplotlib`).
- About 8 GB free disk to download and convert the two large graphs (not needed for the small graphs).

## Build

From the repository root, with the exact flags used throughout the project (C++17, `-O3 -march=native`, OpenMP, warnings as a quality gate — the code builds with **zero warnings**):

```sh
# the main program -> ./color
mpicxx -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra \
    src/main.cpp src/distributed.cpp src/graph.cpp src/partition.cpp \
    src/greedy.cpp src/engine_itersolve.cpp src/engine_colorlock.cpp \
    src/engine_coloratomic.cpp src/balance_clu.cpp src/balance_atomic.cpp \
    -o color

# the .mtx/.txt -> .csrbin converter -> ./convert
mpicxx -std=c++17 -O3 -march=native -fopenmp \
    src/convert.cpp src/graph.cpp -o convert
```

`scripts/run_grid.sh` builds `./color` for you, so for a full experiment run you only need the commands under **Reproduce** below.

## Run

Graphs are first converted to a binary CSR cache (`.csrbin`) so that file loading is never inside the timed kernel. Then the program is launched with `mpirun`:

```sh
./convert data/small/petersen.mtx petersen.csrbin
mpirun -np 4 ./color --graph petersen.csrbin --engine coloratomic --threads 2 --reps 6
```

`-np P` sets the number of MPI processes; `--threads T` the OpenMP threads per process.

| Flag | Meaning |
|---|---|
| `--graph <file.csrbin>` | graph to color (binary CSR; make it with `./convert`) |
| `--engine <name>` | `greedy` \| `itersolve` \| `colorlock` \| `coloratomic` |
| `--threads <T>` | OpenMP threads per process (default 1) |
| `--reps <N>` | total runs; the first is a discarded warm-up, the other N-1 are timed (default 6 = 1 warm-up + 5 timed) |
| `--dataset <label>` | label written in the CSV `dataset` column (default: the graph's file name) |
| `--balance <name>` | after coloring, rebalance and time it: `clu` \| `balcoloratomic` (shared memory, `-np 1`) |
| `--header` | print the CSV header line and exit |
| `--perf-ctl <fifo>` / `--perf-ack <fifo>` | FIFOs of `perf stat --control=fifo:ctl,ack`, so perf counts only the coloring kernel (used by the A9 study) |

Rank 0 prints **one CSV line per timed run** (header via `--header`):

```
dataset,graph,n,m,engine,procs,threads,rep,time_ms,compute_ms,comm_ms,rounds,colors,rsd_pct,retries,waits,cut_conflicts,valid
```

`valid` is `1` only if the distributed validator confirms a proper, complete coloring. If `P x T` exceeds the machine's hardware threads, add `--oversubscribe --bind-to none` to `mpirun`.

## Reproduce the experiments

All timed numbers in the report come from **one machine** (see [`docs/WORKPLAN.md`](docs/WORKPLAN.md) Section 1a). One command regenerates each stage:

```sh
# 1. Download road_usa and soc-LiveJournal1 and convert them to .csrbin.
#    Checks free disk, converts one graph at a time, asks before deleting raw files.
scripts/get_data.sh

# 2. Run the full grid (engines x P x T x datasets, 1 warm-up + 5 timed) plus the
#    Greedy reference and the CLU/BalColorAtomic balancing runs. Resumable, and
#    scripts/run_grid.sh --dry-run prints every command without running it.
scripts/run_grid.sh                 # -> results/raw/grid.csv (+ grid.meta)

# 3. Regenerate every plot and table from the CSV (median of the 5 timed runs).
python3 scripts/plot.py             # -> results/plots/

# 4. perf stat LLC-miss study at P=1 (ColorAtomic vs ColorLock vs IterSolve).
scripts/perf.sh                     # -> results/perf/

# 5. Correctness stress tests: full P x T grid x 100 reps on small/dense graphs,
#    a ThreadSanitizer build, and a broken-ColorAtomic negative test. Exits
#    non-zero on any failure.
scripts/stress.sh
```

## Repository layout

```
src/        C++ sources: loaders + CSR (graph), binary cache (convert), 1D partition
            (partition), engines (greedy, engine_itersolve, engine_colorlock,
            engine_coloratomic), balancers (balance_clu, balance_atomic), the MPI
            driver (distributed), validators (validate, dist_validate), CLI (main)
tests/      validator unit test
scripts/    get_data.sh, run_grid.sh, plot.py, stress.sh, perf.sh, tsan.supp
data/small/ hand-checkable graphs (committed) + expected Greedy colors
data/large/ road_usa and soc-LiveJournal1 (not committed; see scripts/get_data.sh)
results/    raw/ CSVs, perf/ perf output, plots/ generated figures
docs/       work plan, experiment plan, milestone 2 proposal and slides
report/     final report
```

## Attribution

- Base paper and its reference implementation, https://github.com/cgiannoula/ColorTM, used only to understand the algorithms. Any adapted fragment is marked in the source.
- Graphs: SuiteSparse Matrix Collection, https://sparse.tamu.edu (road_usa, and soc-LiveJournal1 from its SNAP group), and SNAP, https://snap.stanford.edu/data.
- AI assistance (Claude, Anthropic) was used for planning and drafting; disclosed in the report.
