#!/usr/bin/env python3
"""plot.py - turn results/raw/grid.csv into all plots and tables (task B11).

Owner: Member 2 (Zarpash). Uses only pandas and matplotlib. One command
regenerates everything:

    python3 scripts/plot.py                     # defaults below
    python3 scripts/plot.py --csv X --out Y

From the CSV (18 columns, WORKPLAN Section 3) it takes the MEDIAN of the timed
runs per cell and produces, in results/plots/:
  * speedup_heatmaps.png     - speedup S = T_greedy / T(P,T), P x T per engine/dataset
  * efficiency_heatmaps.png  - efficiency E = S / (P x T), same layout
  * time_vs_workers.png      - median time vs total workers (P x T), per dataset
  * comm_vs_compute.png      - compute vs communication time, stacked, over P at a fixed T
  * rounds_colors.png        - distributed rounds and number of colors vs P
  * balancing_table.png/.csv - RSD and time, CLU vs BalColorAtomic vs ColorAtomic
  * summary_medians.csv       - every cell's medians, for the report appendix
Oversubscribed cells (P x T > nproc) are marked with '*' and a red hatch.
"""
import argparse
import os
import sys

import pandas as pd
import matplotlib
matplotlib.use("Agg")           # no display: we only write files
import matplotlib.pyplot as plt

ENGINES = ["itersolve", "colorlock", "coloratomic"]   # the coloring engines
PROCS = [1, 2, 4, 8, 16]
THREADS = [1, 2, 4, 8]
BALANCERS = ["clu", "balcoloratomic"]
FIXED_T = 2                     # the T used for the compute/comm stacked bars


def read_nproc(meta_path):
    """Hardware-thread count recorded by run_grid.sh (to mark oversubscription)."""
    try:
        with open(meta_path) as f:
            for line in f:
                if line.startswith("nproc="):
                    return int(line.split("=", 1)[1])
    except OSError:
        pass
    return None


def cell(med, dataset, engine, P, T, col="time_ms"):
    """Median value of `col` for one (dataset, engine, P, T) cell, or NaN."""
    r = med[(med.dataset == dataset) & (med.engine == engine) &
            (med.procs == P) & (med.threads == T)]
    return float(r[col].iloc[0]) if len(r) else float("nan")


def draw_heatmap(ax, mat, title, nproc, fmt):
    """One P x T heatmap with per-cell labels; oversubscribed cells marked."""
    im = ax.imshow(mat, aspect="auto", origin="lower", cmap="viridis")
    ax.set_xticks(range(len(THREADS)))
    ax.set_xticklabels(THREADS)
    ax.set_yticks(range(len(PROCS)))
    ax.set_yticklabels(PROCS)
    ax.set_xlabel("threads T")
    ax.set_ylabel("procs P")
    ax.set_title(title)
    for i, P in enumerate(PROCS):
        for j, T in enumerate(THREADS):
            v = mat[i][j]
            if v != v:          # NaN: cell not in the CSV
                continue
            over = nproc is not None and P * T > nproc
            ax.text(j, i, fmt.format(v) + ("*" if over else ""),
                    ha="center", va="center", color="white", fontsize=8)
            if over:            # red hatch overlay on oversubscribed cells
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                           hatch="///", edgecolor="red", lw=0.0))
    return im


def heatmap_grid(med, datasets, nproc, out, kind):
    """kind = 'speedup' or 'efficiency': a datasets x engines grid of heatmaps."""
    nd, ne = len(datasets), len(ENGINES)
    fig, axes = plt.subplots(nd, ne, figsize=(4 * ne, 3.4 * nd), squeeze=False)
    for di, ds in enumerate(datasets):
        gt = cell(med, ds, "greedy", 1, 1)      # Greedy reference time
        for ei, e in enumerate(ENGINES):
            mat = [[float("nan")] * len(THREADS) for _ in PROCS]
            for i, P in enumerate(PROCS):
                for j, T in enumerate(THREADS):
                    t = cell(med, ds, e, P, T)
                    if t == t and t > 0 and gt == gt:
                        s = gt / t
                        mat[i][j] = s if kind == "speedup" else s / (P * T)
            fmt = "{:.1f}" if kind == "speedup" else "{:.2f}"
            im = draw_heatmap(axes[di][ei], mat, f"{e}\n{ds}", nproc, fmt)
            fig.colorbar(im, ax=axes[di][ei], fraction=0.046, pad=0.04)
    fig.suptitle(f"{kind.capitalize()} (P x T)   * = oversubscribed (P x T > nproc={nproc})")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(out, f"{kind}_heatmaps.png"), dpi=120)
    plt.close(fig)


def time_vs_workers(med, datasets, out):
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4), squeeze=False)
    for di, ds in enumerate(datasets):
        ax = axes[0][di]
        for e in ENGINES:
            xs, ys = [], []
            for P in PROCS:
                for T in THREADS:
                    t = cell(med, ds, e, P, T)
                    if t == t:
                        xs.append(P * T)
                        ys.append(t)
            pts = sorted(zip(xs, ys))
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=e)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("total workers (P x T)")
        ax.set_ylabel("median time (ms)")
        ax.set_title(ds)
        ax.legend()
        ax.grid(True, which="both", ls=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "time_vs_workers.png"), dpi=120)
    plt.close(fig)


def comm_vs_compute(med, datasets, out):
    nd, ne = len(datasets), len(ENGINES)
    fig, axes = plt.subplots(nd, ne, figsize=(4 * ne, 3.4 * nd), squeeze=False)
    for di, ds in enumerate(datasets):
        for ei, e in enumerate(ENGINES):
            ax = axes[di][ei]
            comp = [cell(med, ds, e, P, FIXED_T, "compute_ms") for P in PROCS]
            comm = [cell(med, ds, e, P, FIXED_T, "comm_ms") for P in PROCS]
            x = range(len(PROCS))
            ax.bar(x, comp, label="compute")
            ax.bar(x, comm, bottom=[c if c == c else 0 for c in comp], label="communication")
            ax.set_xticks(list(x))
            ax.set_xticklabels(PROCS)
            ax.set_xlabel("procs P")
            ax.set_ylabel("median time (ms)")
            ax.set_title(f"{e}\n{ds} (T={FIXED_T})")
            ax.legend()
    fig.suptitle(f"Compute vs communication time at T={FIXED_T}")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(out, "comm_vs_compute.png"), dpi=120)
    plt.close(fig)


def rounds_colors(med, datasets, out):
    nd = len(datasets)
    fig, axes = plt.subplots(nd, 2, figsize=(10, 3.6 * nd), squeeze=False)
    for di, ds in enumerate(datasets):
        for e in ENGINES:
            rounds = [cell(med, ds, e, P, 1, "rounds") for P in PROCS]
            colors = [cell(med, ds, e, P, 1, "colors") for P in PROCS]
            axes[di][0].plot(PROCS, rounds, marker="o", label=e)
            axes[di][1].plot(PROCS, colors, marker="o", label=e)
        for k, name in ((0, "distributed rounds"), (1, "number of colors")):
            axes[di][k].set_xscale("log", base=2)
            axes[di][k].set_xticks(PROCS)
            axes[di][k].set_xticklabels(PROCS)
            axes[di][k].set_xlabel("procs P (T=1)")
            axes[di][k].set_ylabel(name)
            axes[di][k].set_title(f"{name} - {ds}")
            axes[di][k].legend()
            axes[di][k].grid(True, ls=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "rounds_colors.png"), dpi=120)
    plt.close(fig)


def balancing_table(med, datasets, out):
    """RSD and time for ColorAtomic (baseline) vs CLU vs BalColorAtomic, P=1."""
    rows = []
    for ds in datasets:
        for T in THREADS:
            base_rsd = cell(med, ds, "coloratomic", 1, T, "rsd_pct")
            row = {"dataset": ds, "T": T, "coloratomic_rsd": base_rsd}
            for b in BALANCERS:
                row[f"{b}_rsd"] = cell(med, ds, b, 1, T, "rsd_pct")
                row[f"{b}_time_ms"] = cell(med, ds, b, 1, T, "time_ms")
            rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(out, "balancing.csv"), index=False)

    # Render the same table as an image for the report/slides.
    fig, ax = plt.subplots(figsize=(1.6 * len(tab.columns), 0.5 * len(tab) + 1))
    ax.axis("off")
    disp = tab.round(3).astype(str)
    t = ax.table(cellText=disp.values, colLabels=disp.columns, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(8)
    t.scale(1, 1.3)
    ax.set_title("Balancing: RSD (%) and time (ms), P=1")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "balancing_table.png"), dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Regenerate all plots from grid.csv")
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    ap.add_argument("--csv", default=os.path.join(root, "results", "raw", "grid.csv"))
    ap.add_argument("--meta", default=os.path.join(root, "results", "raw", "grid.meta"))
    ap.add_argument("--out", default=os.path.join(root, "results", "plots"))
    args = ap.parse_args()

    if not os.path.exists(args.csv):
        sys.exit(f"ERROR: {args.csv} not found (run scripts/run_grid.sh first)")
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(args.csv)
    df = df[df["valid"] == 1]                       # never plot an invalid run
    # Median over the timed repetitions per (dataset, engine, P, T).
    med = df.groupby(["dataset", "engine", "procs", "threads"],
                     as_index=False).median(numeric_only=True)
    med.to_csv(os.path.join(args.out, "summary_medians.csv"), index=False)

    datasets = sorted(med["dataset"].unique())
    nproc = read_nproc(args.meta)

    heatmap_grid(med, datasets, nproc, args.out, "speedup")
    heatmap_grid(med, datasets, nproc, args.out, "efficiency")
    time_vs_workers(med, datasets, args.out)
    comm_vs_compute(med, datasets, args.out)
    rounds_colors(med, datasets, args.out)
    balancing_table(med, datasets, args.out)
    print(f"wrote plots and tables to {args.out}")


if __name__ == "__main__":
    main()
