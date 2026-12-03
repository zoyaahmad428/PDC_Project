#!/usr/bin/env bash
# perf.sh - hardware-counter study at P = 1 (task A9). Owner: Zoya.
#
# Question (EXPERIMENT_PLAN Section 4, "LLC misses"): is eager speculative
# coloring (ColorAtomic) more cache-friendly than the lazy IterSolve and the
# lock-based ColorLock, as the ColorTM paper claims?
#
# For every dataset x engine x thread count this runs ONE process (P = 1)
# under
#     perf stat -e LLC-load-misses,cycles,instructions --delay=-1 --control ...
# perf starts with its counters DISABLED; the program (main.cpp, B7) writes
# "enable" / "disable" to the control FIFO around each timed kernel, so the
# warm-up run is not counted. The counts are summed over the timed reps.
#
# Output, in results/perf/ (raw files, nothing post-processed):
#   <dataset>_<engine>_T<threads>.perf  perf stat output (CSV mode, -x,)
#   <dataset>_<engine>_T<threads>.csv   the program's own CSV lines (times,
#                                       retries, waits, valid) for those reps
#   machine.txt                         CPU / kernel / perf / compiler info
#
# Usage:   scripts/perf.sh                  (defaults below)
#          THREADS="8" REPS=6 scripts/perf.sh
# Needs:   kernel.perf_event_paranoid <= 2 for user-space counting, e.g.
#          sudo sysctl kernel.perf_event_paranoid=1   (resets on reboot)
#          and the .csrbin files from scripts/get_data.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASETS="${DATASETS:-road_usa soc-LiveJournal1}"
ENGINES="${ENGINES:-itersolve colorlock coloratomic}"
THREADS="${THREADS:-1 8}"   # 1 = no contention, 8 = all hardware threads
REPS="${REPS:-6}"           # main.cpp: 1 warm-up (not counted) + REPS-1 timed
EVENTS="${EVENTS:-LLC-load-misses,cycles,instructions}"
OUT="${OUT:-$ROOT/results/perf}"
BIN="$ROOT/bin/color"

die() { echo "perf.sh: $*" >&2; exit 1; }

command -v perf >/dev/null 2>&1 || die "perf not found (apt install linux-tools-\$(uname -r))"
paranoid=$(cat /proc/sys/kernel/perf_event_paranoid)
[ "$paranoid" -le 2 ] || die "kernel.perf_event_paranoid=$paranoid; run: sudo sysctl kernel.perf_event_paranoid=1"

# Build the program (same flags as everywhere in the project).
mkdir -p "$ROOT/bin" "$OUT"
srcs=$(ls "$ROOT"/src/*.cpp | grep -v '/convert\.cpp$')
mpicxx -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra $srcs -o "$BIN"

# Every requested event must be supported, or the numbers silently say
# "<not supported>"; check once up front.
if perf stat -x, -e "$EVENTS" true 2>&1 | grep -q 'not supported'; then
    die "an event in '$EVENTS' is not supported on this CPU"
fi

{
    echo "date:     $(date -Is)"
    echo "cpu:      $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')"
    echo "hw thr:   $(nproc)"
    echo "kernel:   $(uname -r)"
    echo "perf:     $(perf --version)"
    echo "compiler: $(mpicxx --version | head -1)"
    echo "power:    $(cat /sys/class/power_supply/ADP*/online 2>/dev/null | head -1) (1 = on AC)"
    echo "events:   $EVENTS   reps: $REPS (1 warm-up)   threads: $THREADS"
} > "$OUT/machine.txt"

FIFO_DIR=$(mktemp -d)
trap 'rm -rf "$FIFO_DIR"' EXIT
CTL="$FIFO_DIR/ctl"; ACK="$FIFO_DIR/ack"
mkfifo "$CTL" "$ACK"

for ds in $DATASETS; do
    graph="$ROOT/data/large/$ds.csrbin"
    [ -f "$graph" ] || die "missing $graph (run scripts/get_data.sh)"
    for eng in $ENGINES; do
        for t in $THREADS; do
            tag="${ds}_${eng}_T${t}"
            echo "== $tag"
            # P = 1 as an MPI singleton (no mpirun), so perf follows exactly
            # one process. OMP_PROC_BIND is left unset, as in the grid runs.
            perf stat -x, -e "$EVENTS" --delay=-1 \
                --control "fifo:$CTL,$ACK" -o "$OUT/$tag.perf" -- \
                "$BIN" --graph "$graph" --engine "$eng" --threads "$t" \
                --reps "$REPS" --dataset "$ds" \
                --perf-ctl "$CTL" --perf-ack "$ACK" > "$OUT/$tag.csv"
            cat "$OUT/$tag.perf" | grep -v '^#' | grep -v '^$' | cut -d, -f1,3 | sed 's/^/   /'
            awk -F, '$18 != 1 { bad = 1 } END { exit bad }' "$OUT/$tag.csv" \
                || die "$tag: a run was NOT valid"
        done
    done
done
echo "done: raw output in $OUT"
