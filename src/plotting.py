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


def plot_offload_scaling(
    df: pd.DataFrame,
    scale: str = "full",
    save_dir: str | Path | None = None,
) -> plt.Figure:
    """Renders Figure 1: Prefill TTFT speedup vs. Decode ITL PCIe bottleneck crossover."""
    x_pct = (df["gpu_fraction"] * 100).round().astype(int)
    labels = [f"{p}%\n({g}/{t} L)" for p, g, t in zip(x_pct, df["gpu_layers"], df["total_layers"])]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ttft_err = df["ttft_std_ms"] if "ttft_std_ms" in df else None
    ax1.errorbar(range(len(df)), df["ttft_ms"], yerr=ttft_err, capsize=4,
                 marker="o", linewidth=2.2, markersize=7, color="#1f77b4")
    for idx, val in enumerate(df["ttft_ms"]):
        ax1.annotate(f"{val:.0f} ms", (idx, val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax1.set_xticks(range(len(df)))
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Prefill Time-To-First-Token (ms)")
    ax1.set_xlabel("GPU Layer Residency")
    ax1.set_title("(a) Prefill Phase (L=128, BLAS-3 GEMM)\nAmortized Weight Transfer")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.set_ylim(0, df["ttft_ms"].max() * 1.18)
    ax1.set_xlim(-0.5, len(df) - 0.5)  # keep end-point labels inside the axes

    # Draw the red line through OFFLOADED configs only; the 0% row is pure CPU (a different regime),
    # so connecting it to 25% would imply a continuous trend that does not exist.
    xs = np.arange(len(df))
    offloaded = (df["gpu_layers"] > 0).values
    itl_err = df["itl_std_ms"].values if "itl_std_ms" in df else None
    ax2.errorbar(xs[offloaded], df["itl_ms"].values[offloaded],
                 yerr=itl_err[offloaded] if itl_err is not None else None, capsize=4,
                 marker="s", linewidth=2.2, markersize=7, color="#d62728", label="Offloaded Decode ITL (B=1)")
    cpu_rows = df[df["gpu_layers"] == 0]
    if not cpu_rows.empty:
        cpu_itl = cpu_rows["itl_ms"].values[0]
        ax2.axhline(cpu_itl, color="#2ca02c", linestyle="--", linewidth=1.8,
                    label=f"Pure CPU Baseline, FP16 ({cpu_itl:.1f} ms/tok)")
        ax2.plot(xs[~offloaded], df["itl_ms"].values[~offloaded], marker="o", markersize=8,
                 linestyle="none", color="#2ca02c")

    for idx, val in enumerate(df["itl_ms"]):
        ax2.annotate(f"{val:.0f} ms", (idx, val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax2.set_xticks(range(len(df)))
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Decode Inter-Token Latency (ms/token)")
    ax2.set_xlabel("GPU Layer Residency")
    ax2.set_title("(b) Autoregressive Decode (B=1, BLAS-2 GEMV)\nPCIe Weight-Streaming Bottleneck")
    ax2.legend(loc="upper right")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.set_ylim(0, df["itl_ms"].max() * 1.45)  # headroom so the legend never covers point labels
    ax2.set_xlim(-0.5, len(df) - 0.5)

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
    if "step_total_std_ms" in g1:
        ax1.errorbar(x, totals, yerr=g1["step_total_std_ms"].values, fmt="none", ecolor="black", capsize=4)
    for idx, tot in enumerate(totals):
        bub = g1.iloc[idx]["bubble_pct"]
        ax1.annotate(f"{tot:.0f} ms\n({bub:.0f}% I/O)", (idx, tot), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=8.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(bar_labels)
    ax1.set_ylabel("Offload Latency, 16 Spilled Layers (ms)")
    ax1.set_title(r"(a) Host-Memory Pinning & Mixed Precision ($\gamma$=1)" "\nPer-layer microbenchmark, extrapolated")
    ax1.legend(loc="upper right")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax1.set_ylim(0, totals.max() * 1.24)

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
    ax2.set_title("(b) Communication-Avoiding Blocked Verification")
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