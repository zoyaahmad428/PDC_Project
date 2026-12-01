# Eager Speculative Graph Coloring without Hardware Transactional Memory

CS3006 Parallel and Distributed Computing, Fall 2026: research-based semester project.

**Base paper (#17):** C. Giannoula, A. Peppas, G. Goumas, N. Koziris. *High-performance and balanced parallel graph coloring on multicore platforms.* The Journal of Supercomputing 79:6373-6421, 2023. doi:10.1007/s11227-022-04894-6

**Group:** [Group Name], Section [C]
- Zoya Ahmad (23i-0805)
- [Member 2 Name] ([Roll No.])

## What this project does

The paper's ColorTM and BalColorTM algorithms color a graph in parallel by speculating a color, validating it against a few "critical" neighbours inside an Intel TSX hardware transaction, and retrying eagerly on conflict. TSX is disabled or absent on most current CPUs, so we keep the paper's algorithmic ideas but replace the hardware transaction with a lock-free **TENTATIVE / FINAL protocol built from OpenMP seq_cst atomics** (ColorAtomic, BalColorAtomic). We compare against sequential Greedy, IterSolve, the paper's lock-based ColorLock and the CLU balancing scheme.

The program is **hybrid MPI + OpenMP**: each MPI rank colors its block of the graph with one of the shared-memory engines (ColorAtomic, ColorLock or IterSolve), and ranks resolve conflicts on edges between them by exchanging boundary colors in rounds. Experiments cover **1, 2, 4, 8, 16 MPI processes x 1, 2, 4, 8 threads** on two datasets: `road_usa` from the SuiteSparse Matrix Collection and `soc-LiveJournal1` from SNAP.

- Task division and schedule: [`docs/WORKPLAN.md`](docs/WORKPLAN.md)
- Experiment grid, datasets and metrics: [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md)
- Milestone 2 proposal and slides: [`docs/milestone2/`](docs/milestone2/)

## Status

Implementation in progress. See the checklists in `docs/WORKPLAN.md`.

## Build

_To be written (task R2): compiler and version, dependencies, exact build command._

## Run

_To be written (task R2): CLI usage, input format, expected output, reproduction steps._

## Repository layout

```
src/        C++ sources
tests/      test drivers and stress tests
scripts/    build, data download, experiments, plotting
data/small/ hand-checkable graphs
data/large/ road_usa and soc-LiveJournal1 (not committed; see scripts/get_data.sh)
results/    raw measurements and plots
docs/       work plan, milestone 2 proposal and slides
report/     final report
```

## Attribution

- Base paper and its reference implementation, https://github.com/cgiannoula/ColorTM, used only to understand the algorithms. Any adapted fragment is marked in the source.
- Graphs: SuiteSparse Matrix Collection, https://sparse.tamu.edu, and SNAP, https://snap.stanford.edu/data.
- AI assistance (Claude, Anthropic) was used for planning and drafting documents; disclosed in the report.
