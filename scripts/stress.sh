#!/usr/bin/env bash
# stress.sh - correctness stress tests (task B12). Owner: Member 2 (Zarpash).
#
# Runs on a development machine (not Zoya's timed-experiment laptop). It builds
# the program four ways and hammers it to shake out any coloring bug or data
# race. It prints a summary and exits NON-ZERO if anything fails.
#
#   1. unit test        - the B1 validator unit test (tests/test_validate.cpp).
#   2. grid stress      - every engine x every P x every T on the grid, on the
#                         small graphs + generated cliques, REPS reps each, with
#                         --oversubscribe. The CLI exits non-zero on an invalid
#                         coloring, so this is the authoritative, empirical race
#                         and correctness check: a real race corrupts a coloring
#                         and the distributed validator catches it.
#   3. ThreadSanitizer  - a -fsanitize=thread build, run at P = 1. See the note
#                         below: under GCC's libgomp TSan emits false positives,
#                         so this step is best-effort unless STRESS_TSAN_STRICT=1
#                         (use that only with a TSan-aware OpenMP, e.g. Clang +
#                         libarcher).
#   4. negative test    - a ColorAtomic built with -DBROKEN_NO_WAIT (the flag
#                         Zoya added in A6, which removes the "u > v waits" rule)
#                         MUST produce an invalid coloring on a hard case, i.e.
#                         our validation must CATCH a deliberately broken engine.
#
# Config is env-overridable (defaults match the experiment grid); a normal run
# needs no arguments.

set -uo pipefail   # not -e: we catch failures ourselves and keep going

# ============================ configuration ================================
PROCS="${STRESS_PROCS:-1 2 4 8 16}"
THREADS="${STRESS_THREADS:-1 2 4 8}"
ENGINES="${STRESS_ENGINES:-greedy itersolve colorlock coloratomic}"
REPS="${STRESS_REPS:-100}"               # reps per (graph, engine, P, T)
CLIQUES="${STRESS_CLIQUES:-32 64}"       # extra dense test graphs K_n
TSAN_STRICT="${STRESS_TSAN_STRICT:-0}"   # 1 => TSan races are fatal (Clang/archer)
# ===========================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SRC="$ROOT/src"
BUILD="$ROOT/build"
CSR="$BUILD/stress_csr"
FLAGS="-O3 -march=native -fopenmp -Wall -Wextra"
# color = main + driver + all coloring engines (what the CLI dispatches to)
COLOR_SRC="$SRC/main.cpp $SRC/distributed.cpp $SRC/graph.cpp $SRC/partition.cpp \
           $SRC/greedy.cpp $SRC/engine_itersolve.cpp $SRC/engine_colorlock.cpp \
           $SRC/engine_coloratomic.cpp"

fails=0
say()  { printf '\n==> %s\n' "$*"; }
fail() { printf 'FAIL: %s\n' "$*" >&2; fails=$((fails + 1)); }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 2; }

command -v mpicxx  >/dev/null 2>&1 || die "mpicxx not found"
command -v mpirun  >/dev/null 2>&1 || die "mpirun not found"
mkdir -p "$BUILD" "$CSR"

# ---- 1. Build everything ----
say "building (normal, broken, tsan, converter, unit test)"
mpicxx $FLAGS $COLOR_SRC -o "$BUILD/color"                         || die "build color failed"
mpicxx $FLAGS -DBROKEN_NO_WAIT $COLOR_SRC -o "$BUILD/color-broken" || die "build color-broken failed"
mpicxx -O1 -g -fopenmp -fsanitize=thread $COLOR_SRC -o "$BUILD/color-tsan" || die "build color-tsan failed"
mpicxx -std=c++17 -O3 -march=native -fopenmp "$SRC/convert.cpp" "$SRC/graph.cpp" -o "$BUILD/convert" || die "build convert failed"
mpicxx $FLAGS "$SRC/validate.cpp" "$ROOT/tests/test_validate.cpp" -o "$BUILD/test_validate" || die "build test_validate failed"

# ---- Prepare graphs: small graphs + generated cliques ----
gen_clique() {  # $1 = n  -> writes K<n>.mtx
    # Assign n on its own line first: using $n in the same `local` as it is
    # defined would expand the OUTER n, not this argument.
    local n="$1"
    local out="$CSR/K$n.mtx"
    local e=$(( n * (n - 1) / 2 ))
    local i j
    {
        echo "%%MatrixMarket matrix coordinate pattern symmetric"
        echo "% clique K$n"
        echo "$n $n $e"
        for ((i = 1; i <= n; i++)); do for ((j = i + 1; j <= n; j++)); do echo "$i $j"; done; done
    } > "$out"
}
say "converting test graphs"
GRAPHS=()
for f in "$ROOT"/data/small/*.mtx; do
    n=$(basename "$f" .mtx)
    "$BUILD/convert" "$f" "$CSR/$n.csrbin" >/dev/null 2>&1 && GRAPHS+=("$n")
done
for k in $CLIQUES; do
    gen_clique "$k"
    "$BUILD/convert" "$CSR/K$k.mtx" "$CSR/K$k.csrbin" >/dev/null 2>&1 && GRAPHS+=("K$k")
done
printf '   graphs: %s\n' "${GRAPHS[*]}"

# ---- 2. Unit test (B1 validator) ----
say "unit test: validator"
if "$BUILD/test_validate" >/dev/null; then echo "  validator unit test OK"; else fail "validator unit test"; fi

# ---- 3. Grid stress: every engine x P x T, REPS reps, validated ----
say "grid stress: engines={$ENGINES} P={$PROCS} T={$THREADS} reps=$REPS"
total=0; bad=0
for g in "${GRAPHS[@]}"; do
    for e in $ENGINES; do
        for P in $PROCS; do
            for T in $THREADS; do
                total=$((total + 1))
                # --reps (REPS+1): 1 warm-up + REPS validated timed runs; the
                # CLI returns non-zero if ANY of them is an invalid coloring.
                if ! mpirun --oversubscribe -np "$P" "$BUILD/color" \
                        --graph "$CSR/$g.csrbin" --engine "$e" --threads "$T" \
                        --reps $((REPS + 1)) >/dev/null 2>&1; then
                    bad=$((bad + 1)); fail "invalid coloring: $g $e P=$P T=$T"
                fi
            done
        done
    done
done
echo "  grid stress: $((total - bad))/$total configurations all-valid"

# ---- 4. ThreadSanitizer build at P = 1 ----
say "ThreadSanitizer (P=1); see scripts/tsan.supp for the GCC/libgomp caveat"
export TSAN_OPTIONS="halt_on_error=0 exitcode=66 suppressions=$SCRIPT_DIR/tsan.supp"
# setarch -R disables ASLR, which TSan needs on recent kernels (else it aborts
# with "unexpected memory mapping"). Fall back to no wrapper if setarch is absent.
WRAP="setarch -R"; command -v setarch >/dev/null 2>&1 || WRAP=""
tsan_races=0
for e in $ENGINES; do
    $WRAP "$BUILD/color-tsan" --graph "$CSR/petersen.csrbin" --engine "$e" --threads 8 --reps 2 >/dev/null 2>"$BUILD/tsan.$e.log"
    r=$(grep -c "WARNING: ThreadSanitizer" "$BUILD/tsan.$e.log" 2>/dev/null || echo 0)
    tsan_races=$((tsan_races + r))
    echo "  $e: $r race report(s)"
done
if [ "$tsan_races" -gt 0 ]; then
    if [ "$TSAN_STRICT" = "1" ]; then
        fail "ThreadSanitizer reported $tsan_races race(s) (STRICT mode)"
    else
        echo "  NOTE: $tsan_races report(s) remain - expected GCC/libgomp false positives"
        echo "        (not counted as failures; set STRESS_TSAN_STRICT=1 with Clang+libarcher"
        echo "         to enforce zero). The grid stress above is the real race check."
    fi
fi

# ---- 5. Negative test: a broken ColorAtomic MUST be caught ----
say "negative test: broken ColorAtomic (-DBROKEN_NO_WAIT) must be flagged invalid"
bigK="K${CLIQUES##* }"   # the largest generated clique = hardest case
caught=0
for attempt in 1 2 3; do
    if ! mpirun --oversubscribe -np 1 "$BUILD/color-broken" \
            --graph "$CSR/$bigK.csrbin" --engine coloratomic --threads 8 \
            --reps 51 >/dev/null 2>&1; then
        caught=1; break   # non-zero exit = an invalid coloring was detected
    fi
done
if [ "$caught" = "1" ]; then
    echo "  OK: validation caught the broken ColorAtomic on $bigK"
else
    fail "broken ColorAtomic was NOT caught (negative test) - our validation may be too weak, or the bug did not trigger; try a larger clique or more reps"
fi

# ---- Summary ----
rm -rf "$CSR"
say "stress summary: $fails failure(s)"
[ "$fails" -eq 0 ] || exit 1
echo "ALL STRESS TESTS PASSED"
