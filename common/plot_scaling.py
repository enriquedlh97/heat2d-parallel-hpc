"""Generate scaling figures from the per-part `results/timings.csv` files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


# NVIDIA L4 spec-sheet numbers used for the roofline and bandwidth plots.
L4_PEAK_FP64_GFLOPS = 489.6   # NVIDIA L4 datasheet, FP64 boost
L4_PEAK_BW_GBS = 300.0        # 24 GB GDDR6, 192-bit, 12 Gbps

# Heat-equation Jacobi arithmetic intensity (AI = FLOPs / bytes).
# Per interior cell per iteration:
#   - 4 FP64 reads (the four neighbours), 1 FP64 write
#   - 4 FLOPs (3 adds + 1 mul)
# Bytes touched: 16 (lower bound, perfect cache reuse) to 40 (no reuse).
# Both ends are well below the L4 ridge point (~1.6 FLOP/byte for FP64).
HEAT_FLOPS_PER_CELL = 4
HEAT_BYTES_PER_CELL_BEST = 16
HEAT_BYTES_PER_CELL_WORST = 40


def load_csv(path: Path, expected_cols: int = 7) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "trial" not in df.columns:
        df["trial"] = 1
    if "sweep" not in df.columns:
        df["sweep"] = "baseline"
    return df


def aggregate(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    return (
        df.groupby(group_cols, as_index=False)["seconds"]
        .agg(["mean", "std", "count"])
        .reset_index(drop=False)
    )


def parse_threads_or_ranks(config: str) -> int | None:
    for prefix in ("threads=", "ranks="):
        if config.startswith(prefix):
            try:
                return int(config[len(prefix):])
            except ValueError:
                return None
    return None


def plot_openmp_strong(omp_df: pd.DataFrame, serial_df: pd.DataFrame,
                       fig_dir: Path) -> None:
    if omp_df.empty:
        return
    df = omp_df[omp_df["sweep"] == "strong"].copy()
    df["threads"] = df["config"].apply(parse_threads_or_ranks)
    agg = aggregate(df, ["N", "threads"])

    serial_baseline = (
        serial_df.groupby("N", as_index=False)["seconds"].mean()
        .rename(columns={"seconds": "serial_seconds"})
    )

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax2 = ax1.twinx()
    colors = {1024: "tab:blue", 2048: "tab:red"}
    for N, sub in agg.groupby("N"):
        sub = sub.sort_values("threads")
        ts = serial_baseline.loc[serial_baseline["N"] == N, "serial_seconds"]
        if ts.empty:
            continue
        t_serial = float(ts.iloc[0])
        speedup_mean = t_serial / sub["mean"]
        speedup_err = speedup_mean * (sub["std"] / sub["mean"])
        ax1.errorbar(sub["threads"], speedup_mean, yerr=speedup_err,
                     marker="o", linewidth=2, capsize=4,
                     color=colors.get(N, "gray"),
                     label=f"OpenMP, N={N}")
        eff = speedup_mean / sub["threads"]
        ax2.plot(sub["threads"], eff, ":", marker="s", alpha=0.5,
                 color=colors.get(N, "gray"))

    threads_axis = sorted(agg["threads"].unique())
    ax1.plot(threads_axis, threads_axis, "k--", alpha=0.4, label="ideal")

    ax1.set_xlabel("OpenMP threads")
    ax1.set_ylabel("Speedup vs serial baseline")
    ax2.set_ylabel("Parallel efficiency (dotted)", color="gray")
    ax2.set_ylim(0, 1.5)
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log", base=2)
    ax1.set_xticks(threads_axis)
    ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.set_title("OpenMP strong scaling (3-trial mean +/- stddev)")
    # Legend below the plot: only collision-free zone for a twin-axis plot.
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center",
               bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=9,
               frameon=True, framealpha=1.0)
    ax1.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(fig_dir / "openmp_strong.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_openmp_weak(omp_df: pd.DataFrame, fig_dir: Path) -> None:
    if omp_df.empty:
        return
    df = omp_df[omp_df["sweep"] == "weak"].copy()
    if df.empty:
        return
    df["threads"] = df["config"].apply(parse_threads_or_ranks)
    agg = aggregate(df, ["threads", "N"]).sort_values("threads")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(agg["threads"], agg["mean"], yerr=agg["std"],
                marker="o", linewidth=2, capsize=4, color="tab:red",
                label="OpenMP weak scaling")

    ideal = agg["mean"].iloc[0]
    ax.axhline(ideal, linestyle="--", alpha=0.4, color="black", label="ideal (constant)")

    ax.set_xlabel("OpenMP threads (N grows so cells/thread is constant)")
    ax.set_ylabel("Wall time (s)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(agg["threads"])
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    for _, row in agg.iterrows():
        ax.annotate(f"N={int(row['N'])}",
                    (row["threads"], row["mean"]),
                    textcoords="offset points", xytext=(0, 8), ha="center",
                    fontsize=8)
    ymax = float((agg["mean"] + agg["std"].fillna(0)).max())
    ax.set_ylim(top=ymax * 1.15)
    ax.set_title("OpenMP weak scaling (3-trial mean +/- stddev)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "openmp_weak.png", dpi=150)
    plt.close(fig)


def plot_mpi_strong(mpi_df: pd.DataFrame, serial_df: pd.DataFrame,
                    fig_dir: Path) -> None:
    if mpi_df.empty:
        return
    df = mpi_df[mpi_df["sweep"] == "strong"].copy()
    df["ranks"] = df["config"].apply(parse_threads_or_ranks)
    agg = aggregate(df, ["N", "ranks"])
    serial_baseline = (
        serial_df.groupby("N", as_index=False)["seconds"].mean()
        .rename(columns={"seconds": "serial_seconds"})
    )

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax2 = ax1.twinx()
    colors = {1024: "tab:blue", 2048: "tab:red"}
    for N, sub in agg.groupby("N"):
        sub = sub.sort_values("ranks")
        ts = serial_baseline.loc[serial_baseline["N"] == N, "serial_seconds"]
        if ts.empty:
            continue
        t_serial = float(ts.iloc[0])
        speedup_mean = t_serial / sub["mean"]
        speedup_err = speedup_mean * (sub["std"] / sub["mean"])
        ax1.errorbar(sub["ranks"], speedup_mean, yerr=speedup_err,
                     marker="o", linewidth=2, capsize=4,
                     color=colors.get(N, "gray"),
                     label=f"MPI, N={N}")
        eff = speedup_mean / sub["ranks"]
        ax2.plot(sub["ranks"], eff, ":", marker="s", alpha=0.5,
                 color=colors.get(N, "gray"))

    ranks_axis = sorted(agg["ranks"].unique())
    ax1.plot(ranks_axis, ranks_axis, "k--", alpha=0.4, label="ideal")
    ax1.set_xlabel("MPI ranks (across 2 nodes)")
    ax1.set_ylabel("Speedup vs serial baseline")
    ax2.set_ylabel("Parallel efficiency (dotted)", color="gray")
    ax2.set_ylim(0, 1.5)
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log", base=2)
    ax1.set_xticks(ranks_axis)
    ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.set_title("MPI strong scaling (3-trial mean +/- stddev)")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center",
               bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=9,
               frameon=True, framealpha=1.0)
    ax1.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(fig_dir / "mpi_strong.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_mpi_weak(mpi_df: pd.DataFrame, fig_dir: Path) -> None:
    if mpi_df.empty:
        return
    df = mpi_df[mpi_df["sweep"] == "weak"].copy()
    if df.empty:
        return
    df["ranks"] = df["config"].apply(parse_threads_or_ranks)
    agg = aggregate(df, ["ranks", "N"]).sort_values("ranks")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(agg["ranks"], agg["mean"], yerr=agg["std"],
                marker="o", linewidth=2, capsize=4, color="tab:red",
                label="MPI weak scaling")
    ideal = agg["mean"].iloc[0]
    ax.axhline(ideal, linestyle="--", alpha=0.4, color="black", label="ideal (constant)")
    ax.set_xlabel("MPI ranks (N grows so cells/rank is constant)")
    ax.set_ylabel("Wall time (s)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(agg["ranks"])
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    for _, row in agg.iterrows():
        ax.annotate(f"N={int(row['N'])}",
                    (row["ranks"], row["mean"]),
                    textcoords="offset points", xytext=(0, 8), ha="center",
                    fontsize=8)
    ymax = float((agg["mean"] + agg["std"].fillna(0)).max())
    ax.set_ylim(top=ymax * 1.15)
    ax.set_title("MPI weak scaling (3-trial mean +/- stddev)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "mpi_weak.png", dpi=150)
    plt.close(fig)


def plot_blocksize(blocksize_csv: Path, fig_dir: Path) -> None:
    if not blocksize_csv.exists():
        return
    df = pd.read_csv(blocksize_csv)
    if df.empty:
        return
    agg = (df.groupby("block", as_index=False)["seconds"]
             .agg(["mean", "std", "count"])
             .reset_index(drop=False)
             .sort_values("block"))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    blocks = agg["block"].astype(int)
    means = agg["mean"]
    stds = agg["std"]
    bars = ax.bar([f"{b}x{b}" for b in blocks], means, yerr=stds,
                  capsize=5, color="tab:purple", alpha=0.85)
    ymax = float((means + stds).max())
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, m + s + ymax * 0.015,
                f"{m * 1000:.1f} ms", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, ymax * 1.18)
    ax.set_xlabel("CUDA block size (threads per block = block x block)")
    ax.set_ylabel("Wall time at N=2048, niter=500 (s)")
    ax.set_title("CUDA tiled kernel: block-size sensitivity\n"
                 "(3-trial mean +/- stddev)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "cuda_blocksize.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cuda_kernels(cuda_df: pd.DataFrame, fig_dir: Path) -> None:
    if cuda_df.empty:
        return
    df = cuda_df.copy()
    df["kernel"] = df["config"].str.replace("kernel=", "", regex=False)
    df = df[df["kernel"].isin(["naive", "tiled"])]
    agg = aggregate(df, ["kernel", "N"]).sort_values(["kernel", "N"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7),
                                   gridspec_kw={"height_ratios": [3, 2]},
                                   sharex=True)

    for kernel, sub in agg.groupby("kernel"):
        ax1.errorbar(sub["N"], sub["mean"], yerr=sub["std"],
                     marker="o", linewidth=2, capsize=4,
                     label=f"CUDA {kernel}")
    ax1.set_ylabel("Wall time (s)")
    ax1.set_yscale("log", base=10)
    ax1.set_title("CUDA naive vs shared-memory tiled (3-trial mean +/- stddev)")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.3, which="both")

    naive = agg[agg["kernel"] == "naive"].set_index("N")["mean"]
    tiled = agg[agg["kernel"] == "tiled"].set_index("N")["mean"]
    common = sorted(set(naive.index) & set(tiled.index))
    ratio = (tiled.loc[common] / naive.loc[common])
    ax2.axhline(1.0, linestyle="--", color="gray", alpha=0.6,
                label="naive == tiled")
    ax2.plot(common, ratio.values, marker="o", color="tab:purple",
             linewidth=2, label="tiled / naive")
    # Working set = 2 * N^2 * 8 bytes; equals 48 MB at N = sqrt(48 MB / 16 B) = 1773.
    n_l2 = int(np.sqrt((48 * 1024 * 1024) / 16))
    ax2.axvline(n_l2, linestyle=":", color="red", alpha=0.6,
                label=f"working set = L4 L2 ({n_l2} cells per side)")
    ax2.set_xlabel("Grid size N (NxN)")
    ax2.set_ylabel("Tiled / naive")
    ax2.set_xscale("log", base=2)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig(fig_dir / "cuda_kernels.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def best_at_golden(df: pd.DataFrame, label: str) -> tuple[str, float, float] | None:
    if df.empty:
        return None
    sub = df[(df["N"] == 2048) & (df["niter"] == 500)].copy()
    if "sweep" in sub.columns:
        sub = sub[sub["sweep"].isin(["strong", "baseline"])]
    if sub.empty:
        return None
    by_config = aggregate(sub, ["config"])
    best = by_config.loc[by_config["mean"].idxmin()]
    return f"{label}\n({best['config']})", float(best["mean"]), float(best["std"])


def plot_cross_paradigm(parts: dict[str, pd.DataFrame], fig_dir: Path) -> None:
    items: list[tuple[str, float, float]] = []
    for label, df in parts.items():
        b = best_at_golden(df, label)
        if b is not None:
            items.append(b)
    if not items:
        return
    items.sort(key=lambda x: x[1])
    labels = [x[0] for x in items]
    means = np.array([x[1] for x in items])
    errs = np.array([x[2] for x in items])

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(labels, means, yerr=errs, capsize=5,
           color=["tab:gray", "tab:blue", "tab:purple", "tab:green",
                  "tab:orange", "tab:red", "tab:brown", "tab:pink"][:len(items)])
    for i, (m, e) in enumerate(zip(means, errs)):
        ax.text(i, (m + e) * 1.15, f"{m:.2f}s",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Wall time at N=2048, niter=500 (s)")
    ax.set_title("Cross-paradigm comparison at the golden config\n"
                 "(N=2048, niter=500, 3-trial mean +/- stddev)")
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.3, which="both")
    ax.set_ylim(bottom=means.min() / 10, top=(means + errs).max() * 1.6)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(fig_dir / "cross_paradigm.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def effective_bandwidth(seconds: float, N: int, niter: int) -> float:
    # Lower bound: each iter reads u once and writes u_new once,
    # ignoring cache reuse of neighbour cells. Bytes/iter = 2 * N * N * 8.
    bytes_total = 2 * N * N * 8 * niter
    return bytes_total / seconds / 1e9  # GB/s


def plot_bandwidth(parts: dict[str, pd.DataFrame], fig_dir: Path) -> None:
    items: list[tuple[str, float]] = []
    for label, df in parts.items():
        b = best_at_golden(df, label)
        if b is None:
            continue
        bw = effective_bandwidth(b[1], 2048, 500)
        items.append((b[0], bw))
    if not items:
        return
    items.sort(key=lambda x: -x[1])
    labels = [x[0] for x in items]
    bws = np.array([x[1] for x in items])

    fig, ax = plt.subplots(figsize=(9, 5))
    # Each bar's denominator must match the hardware the run actually
    # uses: GPU runs against L4 GDDR6 peak; serial / OpenMP against
    # single-socket Cascadelake DDR4-2933; MPI against 2-socket
    # Cascadelake aggregate (the run spans 2 nodes); mpi4py against
    # single-socket EPYC DDR4-3200 (it runs on the GPU-partition node).
    gpu_labels = ("CUDA", "CuPy", "Numba")
    cascadelake_socket_peak = 140.0  # 6-channel DDR4-2933 per socket
    epyc_socket_peak = 205.0  # 8-channel DDR4-3200, AMD EPYC 7R13

    def hw_for(label: str) -> tuple[float, str]:
        if label.startswith(gpu_labels):
            return L4_PEAK_BW_GBS, "L4"
        if label.startswith("MPI\n"):
            return 2 * cascadelake_socket_peak, "2-socket DDR4"
        if label.startswith("mpi4py"):
            return epyc_socket_peak, "EPYC DDR4"
        return cascadelake_socket_peak, "DDR4"

    bar_colors = ["tab:orange" if l.startswith(gpu_labels) else "tab:blue"
                  for l in labels]
    bars = ax.bar(labels, bws, color=bar_colors)
    ax.axhline(L4_PEAK_BW_GBS, linestyle="--", color="tab:orange", alpha=0.7,
               label=f"L4 GDDR6 peak ({L4_PEAK_BW_GBS:.0f} GB/s) - GPU bars")
    ax.axhline(cascadelake_socket_peak, linestyle=":", color="tab:blue", alpha=0.7,
               label=f"Cascadelake DDR4 socket peak (~{cascadelake_socket_peak:.0f} GB/s)")
    ymax = max(L4_PEAK_BW_GBS, float(bws.max())) * 1.25
    ax.set_ylim(0, ymax)
    for bar, bw, label in zip(bars, bws, labels):
        peak, peak_name = hw_for(label)
        text = f"{bw:.0f} GB/s\n({bw / peak * 100:.0f}% of {peak_name})"
        ax.text(bar.get_x() + bar.get_width() / 2, bw + ymax * 0.015,
                text, ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Effective memory bandwidth (GB/s)")
    ax.set_title("Effective memory bandwidth at N=2048, niter=500\n"
                 "(2 * N^2 * 8 bytes/iter, lower bound, ignores cache reuse)")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(fig_dir / "bandwidth.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roofline(cuda_df: pd.DataFrame, fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))

    ai = np.logspace(-3, 2, 200)  # 0.001 to 100 FLOP/byte
    mem_roof = ai * L4_PEAK_BW_GBS
    compute_roof = np.full_like(ai, L4_PEAK_FP64_GFLOPS)
    roof = np.minimum(mem_roof, compute_roof)
    ax.plot(ai, roof, "k-", linewidth=2, label="L4 FP64 roofline")

    ridge_ai = L4_PEAK_FP64_GFLOPS / L4_PEAK_BW_GBS
    ax.axvline(ridge_ai, linestyle=":", color="gray", alpha=0.5)
    ax.text(ridge_ai * 1.1, L4_PEAK_FP64_GFLOPS * 0.5,
            f"ridge\n{ridge_ai:.2f} FLOP/B", fontsize=8, color="gray")

    ai_best = HEAT_FLOPS_PER_CELL / HEAT_BYTES_PER_CELL_BEST
    ai_worst = HEAT_FLOPS_PER_CELL / HEAT_BYTES_PER_CELL_WORST
    ax.axvspan(ai_worst, ai_best, alpha=0.2, color="tab:red",
               label=f"heat Jacobi AI ({ai_worst:.2f}-{ai_best:.2f} FLOP/B)")

    if not cuda_df.empty:
        df = cuda_df[(cuda_df["N"] == 2048) & (cuda_df["niter"] == 500)].copy()
        df["kernel"] = df["config"].str.replace("kernel=", "", regex=False)
        # Each kernel transports 2*N^2*8 bytes/iter (one read + one write per
        # cell, redundant reads absorbed by the L4's 48 MB L2). Effective AI
        # is 4 FLOPs / 16 bytes = 0.25 FLOP/byte. both kernels
        # operate at this point, distinguished only by wall time.
        bytes_per_iter = 2 * 2048 * 2048 * 8
        # Both kernels land at the same (AI, GFLOPS) point; jitter the AI
        # marginally and use hollow vs filled styles so both are visible.
        kernel_styles = {
            "naive": {"jitter": 0.93, "marker": "o", "edge": "tab:blue",
                      "face": "white", "size": 14, "lw": 2},
            "tiled": {"jitter": 1.07, "marker": "D", "edge": "tab:orange",
                      "face": "tab:orange", "size": 9, "lw": 1.5},
        }
        for kernel, sub in df.groupby("kernel"):
            t_mean = sub["seconds"].mean()
            total_flops = HEAT_FLOPS_PER_CELL * 2048 * 2048 * 500
            achieved_gflops = total_flops / t_mean / 1e9
            achieved_bw_gbs = bytes_per_iter * 500 / t_mean / 1e9
            ai_marker = achieved_gflops / achieved_bw_gbs
            s = kernel_styles[kernel]
            ax.plot(ai_marker * s["jitter"], achieved_gflops, s["marker"],
                    markersize=s["size"], markerfacecolor=s["face"],
                    markeredgecolor=s["edge"], markeredgewidth=s["lw"],
                    label=(f"CUDA {kernel}: {achieved_gflops:.1f} GFLOPS at "
                           f"AI={ai_marker:.2f} ({achieved_bw_gbs:.0f} GB/s, "
                           f"{achieved_bw_gbs/L4_PEAK_BW_GBS*100:.0f}% of peak)"))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOP/byte)")
    ax.set_ylabel("Performance (GFLOPS, FP64)")
    ax.set_title("Roofline: NVIDIA L4 (sm_89, 24 GB GDDR6)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
              ncol=2, fontsize=9, frameon=True, framealpha=1.0)
    ax.grid(alpha=0.3, which="both")
    ax.set_xlim(1e-3, 1e2)
    ax.set_ylim(1, L4_PEAK_FP64_GFLOPS * 2)
    fig.tight_layout()
    fig.savefig(fig_dir / "roofline.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-dir", type=Path,
                    default=Path(__file__).resolve().parent.parent,
                    help="Project root containing serial/, openmp/, etc.")
    args = ap.parse_args()

    project = args.project_dir
    fig_dir = project / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    serial_df = load_csv(project / "serial" / "results" / "timings.csv")
    openmp_df = load_csv(project / "openmp" / "results" / "timings.csv")
    mpi_df    = load_csv(project / "mpi" / "results" / "timings.csv")
    cuda_df   = load_csv(project / "cuda" / "results" / "timings.csv")
    addl_df   = load_csv(project / "additional" / "results" / "timings.csv")

    print("Loaded rows:")
    print(f"  serial:     {len(serial_df)}")
    print(f"  openmp:     {len(openmp_df)}")
    print(f"  mpi:        {len(mpi_df)}")
    print(f"  cuda:       {len(cuda_df)}")
    print(f"  additional: {len(addl_df)}")

    plot_openmp_strong(openmp_df, serial_df, fig_dir)
    plot_openmp_weak(openmp_df, fig_dir)
    plot_mpi_strong(mpi_df, serial_df, fig_dir)
    plot_mpi_weak(mpi_df, fig_dir)
    plot_cuda_kernels(cuda_df, fig_dir)
    plot_blocksize(project / "cuda" / "results" / "blocksize.csv", fig_dir)

    parts = {
        "Serial":          serial_df,
        "OpenMP":          openmp_df,
        "MPI":             mpi_df,
        "CUDA":            cuda_df,
    }
    # Canonical display names (avoids `.capitalize()` mangling "Cupy" / "Mpi4py").
    canonical = {"cupy": "CuPy", "numba": "Numba", "mpi4py": "mpi4py"}
    if not addl_df.empty:
        for impl in addl_df["impl"].unique():
            parts[canonical.get(impl, impl.capitalize())] = addl_df[addl_df["impl"] == impl]

    plot_cross_paradigm(parts, fig_dir)
    plot_bandwidth(parts, fig_dir)
    plot_roofline(cuda_df, fig_dir)

    print(f"\nFigures written to: {fig_dir}")
    for png in sorted(fig_dir.glob("*.png")):
        print(f"  {png.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
