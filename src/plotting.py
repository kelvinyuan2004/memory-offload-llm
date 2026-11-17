from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.hardware import get_project_root

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
})


CPU_COLOR = "#2ca02c"


def _plot_against_cpu_baseline(ax, df, metric, std_col, color, marker, offload_label, unit):
    """
    Draws offloaded configs (gpu_layers > 0) as one connected line, and the pure-CPU run (0% GPU)
    as a separate green reference point plus a dashed baseline across the panel. The two are
    different execution regimes, so they are never joined by a line. Each offloaded point is
    annotated with its speedup/slowdown relative to the CPU baseline (lower latency is better).
    """
    xs = np.arange(len(df))
    vals = df[metric].to_numpy(dtype=float)
    errs = df[std_col].to_numpy(dtype=float) if std_col in df else None
    offloaded = (df["gpu_layers"] > 0).to_numpy()

    ax.errorbar(xs[offloaded], vals[offloaded], yerr=None if errs is None else errs[offloaded],
                capsize=4, marker=marker, linewidth=2.2, markersize=7, color=color, label=offload_label)

    cpu_val = None
    if (~offloaded).any():
        cpu_val = vals[~offloaded][0]
        ax.axhline(cpu_val, color=CPU_COLOR, linestyle="--", linewidth=1.6, zorder=1)
        # linestyle="--" draws nothing for a single point, but gives the legend entry a dashed
        # segment through the marker, so one entry explains both the green point and the line.
        ax.errorbar(xs[~offloaded], vals[~offloaded], yerr=None if errs is None else errs[~offloaded],
                    capsize=4, marker="D", markersize=8, linestyle="--", linewidth=1.6, color=CPU_COLOR,
                    label=f"Pure CPU baseline, 0% GPU ({cpu_val:.0f} {unit})")

    for x, v, is_off in zip(xs, vals, offloaded):
        text = f"{v:.0f} ms"
        if is_off and cpu_val is not None:
            ratio = cpu_val / v
            text += f"\n({ratio:.1f}× faster)" if ratio >= 1 else f"\n({1 / ratio:.1f}× slower)"
        ax.annotate(text, (x, v), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9,
                    zorder=5, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))

    ax.set_ylim(0, vals.max() * 1.45)  # headroom so the legend never covers point labels


def plot_offload_scaling(
    df: pd.DataFrame,
    scale: str = "full",
    save_dir: str | Path | None = None,
) -> plt.Figure:
    """Renders Figure 1: Prefill TTFT speedup vs. Decode ITL PCIe bottleneck crossover."""
    x_pct = (df["gpu_fraction"] * 100).round().astype(int)
    labels = [f"{p}%\n({g}/{t} L)" for p, g, t in zip(x_pct, df["gpu_layers"], df["total_layers"])]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    _plot_against_cpu_baseline(ax1, df, "ttft_ms", "ttft_std_ms", color="#1f77b4", marker="o",
                               offload_label="GPU offload (ratio vs. CPU)", unit="ms")
    ax1.set_ylabel("Prefill Time-To-First-Token (ms)")
    ax1.set_title("(a) Prefill Phase (L=128, BLAS-3 GEMM)\nAmortized Weight Transfer")

    _plot_against_cpu_baseline(ax2, df, "itl_ms", "itl_std_ms", color="#d62728", marker="s",
                               offload_label="GPU offload (ratio vs. CPU)", unit="ms/tok")
    ax2.set_ylabel("Decode Inter-Token Latency (ms/token)")
    ax2.set_title("(b) Autoregressive Decode (B=1, BLAS-2 GEMV)\nPCIe Weight-Streaming Bottleneck")

    for ax in (ax1, ax2):
        ax.set_xticks(range(len(df)))
        ax.set_xticklabels(labels)
        ax.set_xlabel("GPU Layer Residency")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper right")
        ax.set_xlim(-0.5, len(df) - 0.5)  # keep end-point labels inside the axes

    fig.tight_layout()
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig1_offload_scaling_{scale}.{ext}", dpi=300, bbox_inches="tight")
    return fig


def plot_mixed_precision_roofline(
    df: pd.DataFrame,
    scale: str = "full",
    save_dir: str | Path | None = None,
) -> plt.Figure:
    """Renders Figure 2: Pinned/Mixed-Precision H2D Compression & Blocked-Gamma Amortization."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))

    g1 = df[df["gamma_block"] == 1].copy()
    bar_labels = [f"{r['precision']}\n({r['host_memory']})" for _, r in g1.iterrows()]
    x = np.arange(len(g1))

    h2d_vals = g1["step_pcie_h2d_ms"].values
    comp_vals = g1["step_dequant_gemm_ms"].values
    totals = g1["step_total_offload_ms"].values

    ax1.bar(x, h2d_vals, width=0.55, color="#e15759", label="PCIe H2D DMA Stall (ms)")
    ax1.bar(x, comp_vals, width=0.55, bottom=h2d_vals, color="#4e79a7", label="GPU Dequant + GEMV Compute (ms)")
    stds = g1["step_total_std_ms"].values if "step_total_std_ms" in g1 else np.zeros_like(totals)
    if "step_total_std_ms" in g1:
        ax1.errorbar(x, totals, yerr=stds, fmt="none", ecolor="black", capsize=4)
    for idx, tot in enumerate(totals):
        bub = g1.iloc[idx]["bubble_pct"]
        # Anchor the label above the top of the error bar so the bar never crosses the text.
        ax1.annotate(f"{tot:.0f} ms\n({bub:.0f}% I/O)", (idx, tot + stds[idx]), textcoords="offset points",
                     xytext=(0, 5), ha="center", fontsize=8.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(bar_labels)
    ax1.set_ylabel("Offload Latency, 16 Spilled Layers (ms)")
    ax1.set_title(r"(a) Host-Memory Pinning & Mixed Precision ($\gamma$=1)" "\nPer-layer microbenchmark, extrapolated")
    ax1.legend(loc="upper right")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax1.set_ylim(0, (totals + stds).max() * 1.24)

    fp16_g = df[(df["precision"] == "FP16") & (df["host_memory"] == "Pinned")].sort_values("gamma_block")
    gammas = fp16_g["gamma_block"].values
    step_totals = fp16_g["step_total_offload_ms"].values
    amortized = step_totals / gammas

    x_g = np.arange(len(gammas))
    width = 0.35
    ax2.bar(x_g - width / 2, step_totals, width=width, color="#59a14f", label="Total Blocked Step Time (FP16 Pinned)")
    ax2.bar(x_g + width / 2, amortized, width=width, color="#f28e2b",
            label="Amortized Latency / Candidate Token (if all accepted)")

    int4_g16 = df[(df["precision"] == "INT4") & (df["host_memory"] == "Pinned") & (df["gamma_block"] == 16)]
    if not int4_g16.empty:
        i4_tot = int4_g16["step_total_offload_ms"].values[0]
        ax2.axhline(i4_tot, color="#b07aa1", linestyle=":", linewidth=2.0,
                    label=rf"INT4 Pinned ($\gamma$=16): {i4_tot:.1f} ms ({i4_tot/16:.1f} ms/tok)")

    for idx, (st, am) in enumerate(zip(step_totals, amortized)):
        ax2.annotate(f"{st:.0f}ms", (idx - width / 2, st), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8.5)
        ax2.annotate(f"{am:.1f}ms", (idx + width / 2, am), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8.5)

    ax2.set_xticks(x_g)
    ax2.set_xticklabels([rf"$\gamma$ = {g}" for g in gammas])
    ax2.set_ylabel("Latency (ms)")
    ax2.set_xlabel(r"Speculative Verification Block Size ($\gamma$)")
    ax2.set_title(r"(b) Batched Verification Cost vs. Block Size $\gamma$")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax2.set_ylim(0, step_totals.max() * 1.75)  # headroom so the legend never covers bar labels

    fig.tight_layout()
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig2_mixed_precision_roofline_{scale}.{ext}", dpi=300, bbox_inches="tight")
    return fig