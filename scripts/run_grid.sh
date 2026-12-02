#!/usr/bin/env bash
# run_grid.sh - run the full experiment grid (task B10). Owner: Member 2.
#
# Runs every cell of the grid in EXPERIMENT_PLAN.md and appends one CSV line per
# timed run to results/raw/grid.csv:
#   * coloring grid: engines x P x T x datasets, 1 warm-up + 5 timed runs;
#   * Greedy reference runs (P=1, T=1) on each dataset;
#   * balancing runs: CLU vs BalColorAtomic at P=1, T=1..8 on each dataset's
#     ColorAtomic output.
#
# Design goals (WORKPLAN B10):
#   * runs unchanged on any machine: no hard-coded paths (everything is derived
#     from this script's location), and the P / T / engine / dataset lists are
#     the variables at the top;
#   * --dry-run prints every command it would run, without running anything;
#   * resumable: a cell already present in grid.csv (same dataset, engine, P, T)
#     is skipped, so the run can be stopped and restarted;
#   * uses --oversubscribe --bind-to none when P*T exceeds the hardware threads,
#     and records nproc (and the machine) in results/raw/grid.meta.

set -uo pipefail

# ============================ configuration ================================
PROCS="${GRID_PROCS:-1 2 4 8 16}"
THREADS="${GRID_THREADS:-1 2 4 8}"
ENGINES="${GRID_ENGINES:-itersolve colorlock coloratomic}"
DATASETS="${GRID_DATASETS:-road_usa soc-LiveJournal1}"   # <name> -> data/large/<name>.csrbin
BALANCERS="${GRID_BALANCERS:-clu balcoloratomic}"        # balancing runs (P=1)
REPS="${GRID_REPS:-6}"                                    # 1 warm-up + 5 timed
# ===========================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SRC="$ROOT/src"
DATA="${GRID_DATA_DIR:-$ROOT/data/large}"
BUILD="$ROOT/build"
COLOR="$BUILD/color"
OUT_DIR="$ROOT/results/raw"
CSV="$OUT_DIR/grid.csv"
COLOR_SRC="$SRC/main.cpp $SRC/distributed.cpp $SRC/graph.cpp $SRC/partition.cpp \
           $SRC/greedy.cpp $SRC/engine_itersolve.cpp $SRC/engine_colorlock.cpp \
           $SRC/engine_coloratomic.cpp $SRC/balance_clu.cpp $SRC/balance_atomic.cpp"

DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1

NPROC="$(nproc)"

say() { printf '\n==> %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }

# Build the color binary (skipped in --dry-run).
if [ "$DRY" = 0 ]; then
    command -v mpicxx >/dev/null 2>&1 || die "mpicxx not found"
    command -v mpirun >/dev/null 2>&1 || die "mpirun not found"
    mkdir -p "$BUILD" "$OUT_DIR"
    say "building $COLOR"
    # shellcheck disable=SC2086
    mpicxx -O3 -march=native -fopenmp -Wall -Wextra $COLOR_SRC -o "$COLOR" || die "build failed"
    # Fresh CSV gets the header; an existing one is appended to (resumable).
    [ -f "$CSV" ] || "$COLOR" --header > "$CSV"
    # Record the machine so oversubscribed cells can be interpreted later.
    {
        echo "# run_grid.sh metadata"
        echo "date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "host=$(hostname)"
        echo "nproc=$NPROC"
        echo "grid_procs=$PROCS"
        echo "grid_threads=$THREADS"
        echo "reps=$REPS"
    } > "$OUT_DIR/grid.meta"
fi

# Timed rows a complete cell should have: --reps N prints N-1 (1 is a warm-up),
# or N when N==1. A cell is "done" only when all of them are present, so a cell
# killed partway through is re-run on resume (Zoya's note).
EXPECT_ROWS=$(( REPS >= 2 ? REPS - 1 : REPS ))

# Is this cell already complete in the CSV? (dataset=$1 engine=$2 P=$3 T=$4)
cell_done() {
    [ -f "$CSV" ] || return 1
    awk -F, -v d="$1" -v e="$2" -v p="$3" -v t="$4" -v need="$EXPECT_ROWS" \
        '$1==d && $5==e && $6==p && $7==t { c++ } END { exit (c>=need ? 0 : 1) }' "$CSV"
}

# Run (or print) one cell.
#   $1 dataset   $2 csrbin   $3 key (the engine name as it appears in the CSV,
#   used for the resume check)   $4 P   $5 T   $6.. the color CLI flags.
run_cell() {
    local dataset="$1" csrbin="$2" key="$3" P="$4" T="$5"; shift 5
    local args="$*"

    # Always oversubscribe and unbind. Without --oversubscribe, Open MPI treats
    # physical cores as slots and refuses cells like P=8 on a 4-core machine
    # (P*T=8 is not > nproc, so the old P*T>nproc test missed it). Without
    # --bind-to none it pins each rank to one core, so P=1/2 with several
    # threads pile onto a single core and run much slower. plot.py still marks
    # oversubscribed cells (P*T > nproc) from the recorded nproc. (Zoya, A10.)
    local mpiopt="--oversubscribe --bind-to none"

    local cmd="OMP_NUM_THREADS=$T mpirun $mpiopt -np $P $COLOR --graph $csrbin --threads $T --reps $REPS --dataset $dataset $args"

    if cell_done "$dataset" "$key" "$P" "$T"; then
        echo "# skip (already in CSV): $dataset $key P=$P T=$T"
        return
    fi
    if [ "$DRY" = 1 ]; then
        echo "$cmd"
    else
        echo ">> $dataset $key P=$P T=$T"
        eval "$cmd" >> "$CSV" || echo "WARNING: cell failed: $dataset $key P=$P T=$T" >&2
    fi
}

# A balancing cell: color with ColorAtomic, then balance; CSV engine = balancer.
run_balance_cell() {
    local dataset="$1" csrbin="$2" balancer="$3" T="$4"
    run_cell "$dataset" "$csrbin" "$balancer" 1 "$T" "--engine coloratomic --balance $balancer"
}

say "grid: engines={$ENGINES} P={$PROCS} T={$THREADS} datasets={$DATASETS} reps=$REPS nproc=$NPROC $([ $DRY = 1 ] && echo '(dry-run)')"

for ds in $DATASETS; do
    csrbin="$DATA/$ds.csrbin"
    if [ "$DRY" = 0 ] && [ ! -f "$csrbin" ]; then
        echo "WARNING: $csrbin not found (run scripts/get_data.sh first); skipping $ds" >&2
        continue
    fi

    # 1. Coloring grid.
    for e in $ENGINES; do
        for P in $PROCS; do
            for T in $THREADS; do
                run_cell "$ds" "$csrbin" "$e" "$P" "$T" "--engine $e"
            done
        done
    done

    # 2. Greedy reference (sequential, P=1 T=1): all speedups are relative to it.
    run_cell "$ds" "$csrbin" greedy 1 1 "--engine greedy"

    # 3. Balancing runs (P=1): CLU vs BalColorAtomic on the ColorAtomic output.
    for bal in $BALANCERS; do
        for T in $THREADS; do
            run_balance_cell "$ds" "$csrbin" "$bal" "$T"
        done
    done
done

if [ "$DRY" = 1 ]; then
    say "dry-run complete (nothing executed)"
else
    say "done. results in $CSV"
    wc -l "$CSV"
fi
