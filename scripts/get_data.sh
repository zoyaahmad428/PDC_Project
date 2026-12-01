#!/usr/bin/env bash
# get_data.sh - download the two large graphs and convert them to .csrbin
# (task B3). Owner: Member 2 (Zarpash). Runs on Zoya's laptop (Section 1a).
#
# Both datasets come from the SuiteSparse Matrix Collection as a .tar.gz that
# unpacks to <name>/<name>.mtx. (soc-LiveJournal1 is taken from SuiteSparse's
# SNAP group, not from snap.stanford.edu, so both graphs use one source and
# one Matrix Market loader.) Each graph is converted to data/large/<name>.csrbin
# with Zoya's converter (src/convert.cpp), which also reads the file back and
# verifies it.
#
# What it does, in order, for each dataset:
#   1. if data/large/<name>.csrbin already exists, skip it (so re-running is
#      quick and safe once the graphs are converted);
#   2. check free disk and stop if finishing this graph would leave < MIN_FREE_GB;
#   3. download the .tar.gz (skipped if already downloaded);
#   4. extract the .mtx (skipped if already extracted);
#   5. convert to .csrbin and verify;
#   6. offer to delete the raw download (never deletes without asking).
#
# Usage:  scripts/get_data.sh [--help]
# No arguments and no hard-coded home paths: the dataset list and thresholds
# are the variables just below, and all paths are derived from this script's
# own location, so it runs unchanged from any clone.

set -euo pipefail

# ============================ configuration ================================
# One line per dataset: "name|suitesparse_group|peak_working_GB".
# peak_working_GB is a rough high-water mark (download + extracted .mtx +
# conversion working set) used only for the disk-space check below.
#
# The three settings can be overridden from the environment (used only for
# testing the script against a tiny local graph); with nothing set they use
# the real defaults below, so a normal run needs no arguments or variables.
if [[ -n "${GET_DATA_DATASETS:-}" ]]; then
    IFS=';' read -r -a DATASETS <<< "$GET_DATA_DATASETS"
else
    DATASETS=(
        "road_usa|DIMACS10|3"
        "soc-LiveJournal1|SNAP|5"
    )
fi

MIN_FREE_GB="${GET_DATA_MIN_FREE_GB:-4}"              # stop if a graph would leave less free
BASE_URL="${GET_DATA_BASE_URL:-https://sparse.tamu.edu/MM}"  # SuiteSparse MM tarballs
# ===========================================================================

# Paths derived from where this script lives (scripts/ is directly under the
# repo root), so there are no machine-specific paths.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SRC_DIR="$REPO_ROOT/src"
DATA_DIR="$REPO_ROOT/data/large"
BUILD_DIR="$REPO_ROOT/build"
CONVERT="$BUILD_DIR/convert"

say()  { printf '\n==> %s\n' "$*"; }
err()  { printf 'ERROR: %s\n' "$*" >&2; }
die()  { err "$*"; exit 1; }

print_help() {
    sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

# Free space, in whole GB (floored), on the filesystem that holds $1.
free_gb() {
    # -P: portable columns; -k: 1 KiB blocks. Column 4 is "available".
    df -Pk "$1" | awk 'NR==2 { printf "%d", int($4/1024/1024) }'
}

# Stop before processing a graph if finishing it would drop free space below
# MIN_FREE_GB. $1 = name (for the message), $2 = peak working GB for this graph.
require_disk() {
    local name="$1" peak="$2" avail remain
    avail="$(free_gb "$DATA_DIR")"
    remain=$(( avail - peak ))
    say "disk check for $name: ${avail} GB free, ~${peak} GB needed, ~${remain} GB would remain"
    if (( remain < MIN_FREE_GB )); then
        die "not enough disk for $name: finishing it would leave ~${remain} GB free, below the ${MIN_FREE_GB} GB minimum. Free some space and re-run."
    fi
}

# Build the converter once if it is not already built.
build_converter() {
    if [[ -x "$CONVERT" ]]; then
        return
    fi
    command -v mpicxx >/dev/null 2>&1 || die "mpicxx not found; install an MPI toolchain (e.g. libopenmpi-dev) first."
    say "building the converter -> $CONVERT"
    mkdir -p "$BUILD_DIR"
    mpicxx -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra \
        "$SRC_DIR/convert.cpp" "$SRC_DIR/graph.cpp" -o "$CONVERT"
}

# Download $BASE_URL/<group>/<name>.tar.gz into data/large, unless present.
download() {
    local name="$1" group="$2"
    local url="$BASE_URL/$group/$name.tar.gz"
    local tarball="$DATA_DIR/$name.tar.gz"
    if [[ -f "$tarball" ]]; then
        say "download: $name.tar.gz already present, skipping"
        return
    fi
    say "downloading $url"
    # Download to a .part file and rename only on success, so an interrupted
    # download is never mistaken for a complete one on the next run.
    if command -v curl >/dev/null 2>&1; then
        curl -L --fail --retry 3 -o "$tarball.part" "$url"
    elif command -v wget >/dev/null 2>&1; then
        wget -O "$tarball.part" "$url"
    else
        die "need curl or wget to download datasets."
    fi
    mv "$tarball.part" "$tarball"
}

# Extract <name>/<name>.mtx from the tarball, unless already extracted.
extract() {
    local name="$1"
    local tarball="$DATA_DIR/$name.tar.gz"
    local mtx="$DATA_DIR/$name/$name.mtx"
    if [[ -f "$mtx" ]]; then
        say "extract: $name.mtx already present, skipping"
        return
    fi
    say "extracting $name.tar.gz"
    tar -xzf "$tarball" -C "$DATA_DIR"
    [[ -f "$mtx" ]] || die "expected $mtx inside the tarball but it is not there."
}

# Convert <name>.mtx to <name>.csrbin and verify, unless the .csrbin exists.
convert_one() {
    local name="$1"
    local mtx="$DATA_DIR/$name/$name.mtx"
    local csrbin="$DATA_DIR/$name.csrbin"
    say "converting $name -> $name.csrbin"
    "$CONVERT" "$mtx" "$csrbin"
    say "$name.csrbin contents:"
    "$CONVERT" --info "$csrbin"
}

# After a successful conversion, offer to delete the raw files to free disk.
# Never deletes without an explicit yes; if there is no terminal to ask at
# (e.g. run from cron), it keeps the files.
offer_delete_raw() {
    local name="$1"
    local tarball="$DATA_DIR/$name.tar.gz"
    local extracted="$DATA_DIR/$name"
    local present=()
    [[ -f "$tarball" ]] && present+=("$tarball")
    [[ -d "$extracted" ]] && present+=("$extracted")
    (( ${#present[@]} )) || return

    if [[ ! -t 0 ]]; then
        say "keeping raw files for $name (no terminal to confirm deletion): ${present[*]}"
        return
    fi
    printf '\nDelete raw download for %s to free disk?\n  %s\n[y/N] ' "$name" "${present[*]}"
    local ans
    read -r ans
    if [[ "$ans" == "y" || "$ans" == "Y" ]]; then
        rm -rf "${present[@]}"
        say "deleted raw files for $name"
    else
        say "kept raw files for $name"
    fi
}

process_dataset() {
    local name="$1" group="$2" peak="$3"
    local csrbin="$DATA_DIR/$name.csrbin"
    say "=== $name ($group) ==="
    if [[ -f "$csrbin" ]]; then
        say "$name.csrbin already exists, nothing to do"
        return
    fi
    require_disk "$name" "$peak"
    download "$name" "$group"
    extract "$name"
    convert_one "$name"
    offer_delete_raw "$name"
}

main() {
    if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
        print_help
        exit 0
    fi
    mkdir -p "$DATA_DIR"
    build_converter
    # One graph at a time (peak conversion memory is ~2-3 GB on a 12 GB laptop).
    for entry in "${DATASETS[@]}"; do
        IFS='|' read -r name group peak <<< "$entry"
        process_dataset "$name" "$group" "$peak"
    done
    say "done. .csrbin files are in $DATA_DIR"
    ls -lh "$DATA_DIR"/*.csrbin 2>/dev/null || true
}

main "$@"
