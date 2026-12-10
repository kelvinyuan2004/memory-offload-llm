import json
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

# Paper-wide color meaning, identical in every figure (validated categorical set: all-pairs
# colorblind separation dE >= 9.2, normal-vision dE >= 24):
GPU_COLOR = "#2a78d6"       # blue   - GPU work / GPU-offloaded configurations
TRANSFER_COLOR = "#eb6834"  # orange - PCIe host->GPU weight copies
CPU_COLOR = "#1baf7a"       # aqua   - CPU work / pure-CPU baseline
NEUTRAL_LIGHT = "#bdbcb6"   # totals and other non-identity marks
NEUTRAL_DARK = "#52514e"    # secondary text, reference lines, error bars
GRID_COLOR = "#e4e3df"      # solid hairline grid, recessive


def _style_grid(ax, axis: str = "both") -> None:
    ax.grid(True, axis=axis, color=GRID_COLOR, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)


def _plot_against_cpu_baseline(ax, df, metric, std_col, color, marker, offload_label, unit):
    """
    Draws offloaded configs (gpu_layers > 0) as one connected line, and the pure-CPU run (0% GPU)
    as a separate green reference point plus a dashed baseline across the panel. The two are
    different execution regimes, so they are never joined by a line. Each offloaded point is
    annotated with its speedup/slowdown relative to the CPU baseline (lower latency is better).
    Sized for one ACL column (Figure 1 is 3.1 in wide).
    """
    xs = np.arange(len(df))
    vals = df[metric].to_numpy(dtype=float)
    errs = df[std_col].to_numpy(dtype=float) if std_col in df else None
    offloaded = (df["gpu_layers"] > 0).to_numpy()

    ax.errorbar(xs[offloaded], vals[offloaded], yerr=None if errs is None else errs[offloaded],
                capsize=2, marker=marker, linewidth=1.4, markersize=4, color=color, label=offload_label)

    cpu_val = None
    if (~offloaded).any():
        cpu_val = vals[~offloaded][0]
        ax.axhline(cpu_val, color=CPU_COLOR, linestyle="--", linewidth=1.0, zorder=1)
        # linestyle="--" draws nothing for a single point, but gives the legend entry a dashed
        # segment through the marker, so one entry explains both the green point and the line.
        ax.errorbar(xs[~offloaded], vals[~offloaded], yerr=None if errs is None else errs[~offloaded],
                    capsize=2, marker="D", markersize=4.5, linestyle="--", linewidth=1.0, color=CPU_COLOR,
                    label="CPU only (0% residency)")
        ax.annotate(f"{cpu_val:.0f}", (0, cpu_val), textcoords="offset points", xytext=(6, 3), ha="left",
                    va="bottom", fontsize=6.3, color=CPU_COLOR, zorder=5)

    for x, v, is_off in zip(xs, vals, offloaded):
        if not is_off:
            continue  # the CPU point gets its own label above
        text = f"{v:.0f}"
        if cpu_val is not None:
            ratio = cpu_val / v
            text += f"\n{ratio:.1f}\u00d7 faster" if ratio >= 1 else f"\n{1 / ratio:.1f}\u00d7 slower"
        ax.annotate(text, (x, v), textcoords="offset points", xytext=(0, 5), ha="center", va="bottom",
                    fontsize=6.3, linespacing=1.0, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))

    ax.set_ylim(0, vals.max() * 1.42)  # headroom for the point labels (the legend sits above the panels)


def plot_offload_scaling(
    df: pd.DataFrame,
    scale: str = "full",
    save_dir: str | Path | None = None,
) -> plt.Figure:
    """Renders Figure 1 at paper size (one ACL column, 3.1 in): (a) prefill TTFT, (b) decode ITL."""
    x_pct = (df["gpu_fraction"] * 100).round().astype(int)
    labels = [f"{p}%\n({g}/{t})" for p, g, t in zip(x_pct, df["gpu_layers"], df["total_layers"])]

    with plt.rc_context({"font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 6.5}):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.1, 3.7), sharex=True)

        # Same entity, same color in both panels: GPU offload is always blue, pure CPU always aqua.
        _plot_against_cpu_baseline(ax1, df, "ttft_ms", "ttft_std_ms", color=GPU_COLOR, marker="o",
                                   offload_label="Offloaded (ratio vs. CPU)", unit="ms")
        ax1.set_ylabel("TTFT (ms)")
        ax1.set_title("(a) Prefill: time to first token", loc="left")

        _plot_against_cpu_baseline(ax2, df, "itl_ms", "itl_std_ms", color=GPU_COLOR, marker="o",
                                   offload_label="Offloaded (ratio vs. CPU)", unit="ms/token")
        ax2.set_ylabel("ITL (ms/token)")
        ax2.set_title("(b) Decode: inter-token latency", loc="left")
        ax2.set_xticks(range(len(df)))
        ax2.set_xticklabels(labels)
        ax2.set_xlabel("GPU layer residency (layers on GPU / total)")

        for ax in (ax1, ax2):
            _style_grid(ax)
            ax.set_xlim(-0.5, len(df) - 0.5)  # keep end-point labels inside the axes

        # One shared legend above both panels, so it never covers a point label.
        handles, names = ax1.get_legend_handles_labels()
        fig.legend(handles, names, loc="upper center", ncol=2, frameon=False, handlelength=1.8,
                   columnspacing=1.2, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(h_pad=0.6, rect=(0, 0, 1, 0.95))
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

    ax1.bar(x, h2d_vals, width=0.55, color=TRANSFER_COLOR, edgecolor="white", linewidth=1.0,
            label="PCIe host→GPU copy (ms)")
    ax1.bar(x, comp_vals, width=0.55, bottom=h2d_vals, color=GPU_COLOR, edgecolor="white", linewidth=1.0,
            label="GPU dequant + GEMV compute (ms)")
    stds = g1["step_total_std_ms"].values if "step_total_std_ms" in g1 else np.zeros_like(totals)
    if "step_total_std_ms" in g1:
        ax1.errorbar(x, totals, yerr=stds, fmt="none", ecolor=NEUTRAL_DARK, capsize=4)
    for idx, tot in enumerate(totals):
        bub = g1.iloc[idx]["bubble_pct"]
        # Anchor the label above the top of the error bar so the bar never crosses the text.
        ax1.annotate(f"{tot:.0f} ms\n({bub:.0f}% I/O)", (idx, tot + stds[idx]), textcoords="offset points",
                     xytext=(0, 5), ha="center", fontsize=8.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(bar_labels)
    # Spill size from the data: the benchmark offloads num_layers // 2 layers, which differs by model
    # (16 for OPT-6.7B, 20 for OPT-13B). INT8/INT4 move the same weights in fewer bytes.
    spill_gb = float(g1.loc[g1["precision"] == "FP16", "pcie_spill_mb"].iloc[0]) / 1000.0
    ax1.set_ylabel(f"Offload Latency for {spill_gb:.1f} GB of FP16 Weights (ms)")
    ax1.set_title(r"(a) Host-Memory Pinning & Mixed Precision ($\gamma$=1)" "\nPer-layer microbenchmark, extrapolated")
    ax1.legend(loc="upper right")
    _style_grid(ax1, axis="y")
    ax1.set_ylim(0, (totals + stds).max() * 1.24)

    fp16_g = df[(df["precision"] == "FP16") & (df["host_memory"] == "Pinned")].sort_values("gamma_block")
    gammas = fp16_g["gamma_block"].values
    step_totals = fp16_g["step_total_offload_ms"].values
    amortized = step_totals / gammas

    x_g = np.arange(len(gammas))
    width = 0.35
    # Neutrals here on purpose: panel (a) already uses orange = transfer and blue = GPU compute,
    # so reusing those hues for "total" and "per-token" would imply the wrong meaning.
    ax2.bar(x_g - width / 2, step_totals, width=width, color=NEUTRAL_LIGHT, edgecolor="white", linewidth=1.0,
            label="Total Blocked Step Time (FP16 Pinned)")
    ax2.bar(x_g + width / 2, amortized, width=width, color=NEUTRAL_DARK, edgecolor="white", linewidth=1.0,
            label="Amortized Latency / Candidate Token (if all accepted)")

    int4_g16 = df[(df["precision"] == "INT4") & (df["host_memory"] == "Pinned") & (df["gamma_block"] == 16)]
    if not int4_g16.empty:
        i4_tot = int4_g16["step_total_offload_ms"].values[0]
        ax2.axhline(i4_tot, color=NEUTRAL_DARK, linestyle=":", linewidth=1.6,
                    label=rf"INT4 Pinned ($\gamma$=16): {i4_tot:.1f} ms ({i4_tot/16:.1f} ms/tok)")

    for idx, (st, am) in enumerate(zip(step_totals, amortized)):
        if abs(st - am) <= 0.01 * st:
            # gamma = 1: both bars are the same number, so one label centered over the pair
            ax2.annotate(f"{st:.0f} ms", (idx, st), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8.5)
            continue
        ax2.annotate(f"{st:.0f} ms", (idx - width / 2, st), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8.5)
        ax2.annotate(f"{am:.1f} ms", (idx + width / 2, am), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8.5)

    ax2.set_xticks(x_g)
    ax2.set_xticklabels([rf"$\gamma$ = {g}" for g in gammas])
    ax2.set_ylabel("Latency (ms)")
    ax2.set_xlabel(r"Speculative Verification Block Size ($\gamma$)")
    ax2.set_title(r"(b) Batched Verification Cost vs. Block Size $\gamma$")
    ax2.legend(loc="upper right", fontsize=8.5)
    _style_grid(ax2, axis="y")
    ax2.set_ylim(0, step_totals.max() * 1.75)  # headroom so the legend never covers bar labels

    fig.tight_layout()
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig2_mixed_precision_roofline_{scale}.{ext}", dpi=300, bbox_inches="tight")
    return fig

# ---------------------------------------------------------------------------------------------
# Figure 2a: one decode step as a two-lane timeline, rendered from the torch.profiler trace
# ---------------------------------------------------------------------------------------------
_GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}
_HOST_CATS = {"cpu_op", "cuda_runtime", "cuda_driver"}
_STAGING_CALLS = {"cudaMemcpyAsync", "cudaMemcpy"}


def load_trace_events(trace_path: str | Path) -> pd.DataFrame:
    """
    Loads complete ('X') events from a torch.profiler Chrome trace (times converted to ms) and
    classifies them into two lanes: 'gpu' (the CUDA stream) and 'cpu' (the busiest host thread).
    kind: h2d (host->GPU copy) | compute (kernel) | other_gpu | staging (host thread inside
    cudaMemcpy*) | sync | host (any other host op).
    """
    with open(trace_path) as f:
        data = json.load(f)
    events = data["traceEvents"] if isinstance(data, dict) else data
    rows = []
    for e in events:
        if e.get("ph") != "X" or "dur" not in e:
            continue
        cat = str(e.get("cat", "")).lower()
        if cat in _GPU_CATS or cat in _HOST_CATS:
            rows.append((cat, str(e.get("name", "")), e.get("pid"), e.get("tid"),
                         float(e["ts"]) / 1000.0, float(e["dur"]) / 1000.0))
    df = pd.DataFrame(rows, columns=["cat", "name", "pid", "tid", "start", "dur"])
    if df.empty:
        raise ValueError(f"No kernel/memcpy/host events found in {trace_path}")
    df["end"] = df["start"] + df["dur"]

    host = df[df["cat"].isin(_HOST_CATS)]
    main_pid, main_tid = host.groupby(["pid", "tid"]).size().idxmax()
    is_gpu = df["cat"].isin(_GPU_CATS)
    is_main = (df["pid"] == main_pid) & (df["tid"] == main_tid) & ~is_gpu
    df = df[is_gpu | is_main].copy()
    df["lane"] = np.where(df["cat"].isin(_GPU_CATS), "gpu", "cpu")

    df["kind"] = "host"
    gpu = df["lane"] == "gpu"
    df.loc[gpu, "kind"] = "other_gpu"
    df.loc[gpu & (df["cat"] == "kernel"), "kind"] = "compute"
    df.loc[gpu & df["name"].str.contains("HtoD"), "kind"] = "h2d"
    df.loc[~gpu & df["name"].isin(_STAGING_CALLS), "kind"] = "staging"
    df.loc[~gpu & df["name"].str.contains("Synchronize"), "kind"] = "sync"
    return df.sort_values("start").reset_index(drop=True)


def _merge_intervals(starts, ends) -> list[list[float]]:
    merged: list[list[float]] = []
    for s, e in sorted(zip(starts, ends)):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def _busy_ms(intervals, lo, hi) -> float:
    return sum(max(0.0, min(e, hi) - max(s, lo)) for s, e in intervals)


def _find_step_boundary(df: pd.DataFrame, layers_shown: int, tensors_per_layer: int):
    """
    A step boundary is the end of a cudaDeviceSynchronize that (a) has host->GPU copies before it
    (the previous step's offloaded layers), (b) is followed by GPU kernels before the next copy
    (the GPU-resident layers), and (c) has enough copies after it to show `layers_shown` layers.
    """
    syncs = df[(df["lane"] == "cpu") & df["name"].str.contains("DeviceSynchronize")]["end"].to_numpy()
    h2d = df[df["kind"] == "h2d"]["start"].to_numpy()
    need = tensors_per_layer * layers_shown + 1
    for b in syncs:
        after = h2d[h2d >= b]
        if (h2d < b).sum() == 0 or len(after) < need:
            continue
        resident = df[(df["kind"] == "compute") & (df["start"] >= b) & (df["start"] < after[0])]
        if not resident.empty:
            return b, after, resident
    raise ValueError(
        "Could not find a decode-step boundary followed by GPU-resident layers and "
        f"{layers_shown} offloaded layers ({tensors_per_layer} copies each). Try --layers 1, or check "
        "that the trace came from run_bubble_profiler.py with 0 < gpu_fraction < 1."
    )


def _bracket(ax, x0, x1, y, text, tick=0.06) -> None:
    ax.plot([x0, x0, x1, x1], [y - tick, y, y, y - tick], color=NEUTRAL_DARK, linewidth=0.8,
            solid_joinstyle="miter", clip_on=False)
    ax.text((x0 + x1) / 2, y + 0.05, text, ha="center", va="bottom", color="#0b0b0b", linespacing=1.15)


def plot_decode_timeline(
    trace_path: str | Path,
    scale: str = "full",
    save_dir: str | Path | None = None,
    layers_shown: int = 2,
    tensors_per_layer: int = 16,
    resident_layers: int | None = None,
    pre_ms: float = 10.0,
    min_visible_ms: float = 0.12,
) -> plt.Figure:
    """
    Renders Figure 2a at paper size (one ACL column pair, 6.3 in): the end of one decode step,
    the GPU-resident layers of the next, then `layers_shown` offloaded layers, as a CPU lane and a
    GPU lane. Every number in the annotations is measured from the trace.
    Kernels shorter than `min_visible_ms` are drawn at that width so they stay visible
    (state this in the caption; Perfetto does the same).
    """
    df = load_trace_events(trace_path)
    b, h2d_after, resident = _find_step_boundary(df, layers_shown, tensors_per_layer)
    t_end = h2d_after[tensors_per_layer * layers_shown] + 3.0
    win = df[(df["end"] > b - pre_ms) & (df["start"] < t_end)]
    rel = lambda t: t - b  # noqa: E731  (time measured from the step boundary)

    gpu = win[win["lane"] == "gpu"]
    cpu = win[win["lane"] == "cpu"]
    gpu_busy = _merge_intervals(gpu["start"], gpu["end"])

    res_lo, res_hi = resident["start"].min(), resident["end"].max()
    layers = []
    for k in range(layers_shown):
        lo, hi = h2d_after[k * tensors_per_layer], h2d_after[(k + 1) * tensors_per_layer]
        copies = gpu[(gpu["kind"] == "h2d") & (gpu["start"] >= lo) & (gpu["start"] < hi)]
        period = hi - lo
        layers.append({
            "lo": lo, "hi": hi, "period": period,
            "copy_pct": copies["dur"].sum() / period * 100,
            "idle_pct": (period - _busy_ms(gpu_busy, lo, hi)) / period * 100,
        })

    lane_y = {"cpu": 1.0, "gpu": 0.0}
    h = 0.56
    with plt.rc_context({"font.size": 7.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 8, "legend.fontsize": 7.5}):
        fig, ax = plt.subplots(figsize=(6.3, 2.35))

        # CPU lane: any host activity (aqua), then the time spent inside cudaMemcpy* (orange) on top.
        host_busy = _merge_intervals(cpu["start"], cpu["end"])
        ax.broken_barh([(rel(s), e - s) for s, e in host_busy], (lane_y["cpu"] - h / 2, h),
                       facecolors=CPU_COLOR, edgecolor="none")
        st = cpu[cpu["kind"] == "staging"]
        ax.broken_barh([(rel(s), d) for s, d in zip(st["start"], st["dur"])], (lane_y["cpu"] - h / 2, h),
                       facecolors=TRANSFER_COLOR, edgecolor="white", linewidth=0.6)

        # GPU lane: copies (orange, white surface gap between back-to-back copies) and kernels (blue).
        for kind, color, edge in (("other_gpu", NEUTRAL_LIGHT, 0.0), ("h2d", TRANSFER_COLOR, 0.6),
                                  ("compute", GPU_COLOR, 0.0)):
            sub = gpu[gpu["kind"] == kind]
            widths = np.maximum(sub["dur"].to_numpy(), min_visible_ms if kind == "compute" else 0.0)
            ax.broken_barh(list(zip(rel(sub["start"].to_numpy()), widths)), (lane_y["gpu"] - h / 2, h),
                           facecolors=color, edgecolor="white", linewidth=edge)

        # Step boundary and measured brackets.
        ax.axvline(0, color=NEUTRAL_DARK, linewidth=0.8, zorder=0)
        ax.text(0.8, 0.5, "← step boundary", ha="left", va="center", color=NEUTRAL_DARK)
        res_label = f"{resident_layers} GPU-resident" if resident_layers else "GPU-resident"
        _bracket(ax, rel(res_lo), rel(res_hi), 1.42, f"{res_label}\nlayers: {res_hi - res_lo:.0f} ms")
        for k, L in enumerate(layers):
            text = (f"1 offloaded layer: {L['period']:.0f} ms\n"
                    f"{L['copy_pct']:.0f}% copying weights") if k == 0 \
                else f"1 offloaded layer\n{L['period']:.0f} ms"
            _bracket(ax, rel(L["lo"]), rel(L["hi"]) - 0.4, 1.42, text)

        ax.set_yticks([lane_y["cpu"], lane_y["gpu"]])
        ax.set_yticklabels(["CPU\nhost thread", "GPU\nCUDA stream"])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.45, 2.05)
        ax.set_xlim(-pre_ms, rel(t_end))
        ax.set_xlabel("Time from start of decode step (ms)")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(NEUTRAL_DARK)
        _style_grid(ax, axis="x")

        from matplotlib.patches import Patch
        ax.legend(handles=[
            Patch(color=TRANSFER_COLOR, label="Host→GPU weight copy (CPU: blocked staging)"),
            Patch(color=GPU_COLOR, label="GPU kernels"),
            Patch(color=CPU_COLOR, label="Other host work"),
        ], loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=3, frameon=False,
            handlelength=1.2, columnspacing=1.2)
        fig.tight_layout()

    print(f"[timeline] step boundary at {b:.2f} ms (trace clock); GPU-resident block {res_hi - res_lo:.1f} ms")
    for k, L in enumerate(layers):
        print(f"[timeline] offloaded layer {k}: {L['period']:.1f} ms | copy {L['copy_pct']:.1f}% "
              f"| GPU idle {L['idle_pct']:.1f}%")
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig2a_decode_timeline_{scale}.{ext}", dpi=300, bbox_inches="tight")
    return fig


# Figure 3 only: prompt domains are identities that appear nowhere else, so they take categorical
# slots the semantic colors above do not use (validated with the CPU aqua: all-pairs CVD dE >= 9.1).
WIKI_COLOR = "#6250d6"      # violet - WikiText prompts
CODE_COLOR = "#eda100"      # amber  - code (HumanEval) prompts; low contrast, so lines are direct-labeled
DOMAIN_STYLE = {"wikitext": ("WikiText", WIKI_COLOR), "structured": ("Code (HumanEval)", CODE_COLOR)}


def plot_speculative_scaling(sweeps: dict, scale: str, save_dir=None, cost_fraction: float = 0.5):
    """Figure 3 from run_speculative.py outputs, one CSV per GPU residency.

    sweeps: {gpu_fraction: DataFrame of speculative_sweep_<scale>_frac<NNN>.csv}. Each CSV is
    self-contained (its own same-session gamma = 0 baseline), so curves are only ever divided within
    their own file.
    (a) Speedup over offloaded greedy vs. draft length gamma, per domain (color) and residency
        (line style); pure-CPU parity lines, one per domain, are drawn only for a residency whose CSV
        holds a same-session CPU baseline, and only those curves should be read against them.
    (b) Cost of one draft + verify round at `cost_fraction`, averaged over the two domains: the draft
        model (GPU work, blue) grows with gamma while the offloaded verify pass (dominated by PCIe
        weight copies, orange) stays nearly flat. Dashed line: one plain greedy decode step.
    """
    fracs = sorted(sweeps)
    styles = {f: ls for f, ls in zip(fracs, ["-", "--", ":", "-."])}
    markers = {f: m for f, m in zip(fracs, ["o", "s", "^", "D"])}

    with plt.rc_context({"font.size": 7.5, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "legend.fontsize": 7}):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.55), gridspec_kw={"width_ratios": [1.2, 1.0]})

        # ---- (a) speedup vs. gamma ----
        ymax, end_labels = 1.0, []
        for f in fracs:
            df = sweeps[f]
            off = df[(df["target_placement"] == "offloaded") & (df["gamma"] > 0)]
            for dom, (name, color) in DOMAIN_STYLE.items():
                d = off[off["domain"] == dom].sort_values("gamma")
                if d.empty:
                    continue
                ax1.plot(d["gamma"], d["speedup"], linestyle=styles[f], marker=markers[f], color=color, linewidth=1.8,
                         markersize=4.8, markeredgecolor="white", markeredgewidth=0.8, zorder=3)
                last = d.iloc[-1]
                end_labels.append([float(last["speedup"]), f"{name.split(' ')[0]}, {f:.0%}"])
                ymax = max(ymax, float(d["speedup"].max()))
        # Direct labels at the right end, nudged apart so they never overlap.
        end_labels.sort()
        min_gap = 0.075 * ymax * 1.25
        for i in range(1, len(end_labels)):
            end_labels[i][0] = max(end_labels[i][0], end_labels[i - 1][0] + min_gap)
        x_end = float(max(sweeps[fracs[0]]["gamma"]))
        for y, text in end_labels:
            ax1.annotate(text, (x_end, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=6.8,
                         color=NEUTRAL_DARK)

        ax1.hlines(1.0, 0.8, x_end * 1.15, color=NEUTRAL_DARK, linestyle="--", linewidth=0.9, zorder=2)
        ax1.annotate("offloaded greedy ($\\gamma$ = 0)", (1, 1.0), xytext=(0, -9), textcoords="offset points",
                     fontsize=6.8, color=NEUTRAL_DARK)
        # Pure-CPU parity, one line per domain AND per residency. Each curve is a speedup over the
        # offloaded greedy step of its own residency, so the CPU line it is read against must use that
        # same denominator: parity = greedy ITL at that residency / CPU ITL. The CPU ITL does not depend
        # on residency, so it is measured once (in whichever CSV holds CPU rows) and reused for every
        # residency; the caption must say the CPU time comes from that run.
        cpu_itl = {}
        for f in fracs:
            df = sweeps[f]
            if "cpu_itl_ms" in df.columns and (df["target_placement"] == "cpu").any():
                for dom in DOMAIN_STYLE:
                    rows = df[(df["target_placement"] == "offloaded") & (df["domain"] == dom)]
                    if not rows.empty and dom not in cpu_itl:
                        cpu_itl[dom] = float(rows["cpu_itl_ms"].iloc[0])
        parity_handles, parity_vals = [], {dom: [] for dom in DOMAIN_STYLE}
        for f in fracs:
            df = sweeps[f]
            base = df[(df["target_placement"] == "offloaded") & (df["gamma"] == 0)]
            pair = []
            for k, (dom, (name, color)) in enumerate(DOMAIN_STYLE.items()):
                b = base[base["domain"] == dom]
                if b.empty or dom not in cpu_itl:
                    continue
                parity = float(b["t_base_ms"].iloc[0] / cpu_itl[dom])
                # Offset dashes so two near-equal lines both stay visible.
                ax1.hlines(parity, 0.8, x_end * 1.04, color=color, linestyle=(k * 1.6, (1.6, 1.6)),
                           linewidth=1.2, zorder=2)
                parity_vals[dom].append(parity)
                pair.append(parity)
                ymax = max(ymax, parity)
            if pair:
                # One direct label per residency, so each pair of CPU lines says which curves it belongs to.
                ax1.annotate(f"CPU, {f:.0%}", (0.84, max(pair)), xytext=(0, 2), textcoords="offset points",
                             fontsize=6.0, color=NEUTRAL_DARK, va="bottom")
        for dom, (name, color) in DOMAIN_STYLE.items():
            if parity_vals[dom]:  # values go in the caption; the legend only names the line
                parity_handles.append(plt.Line2D([], [], color=color, linestyle=(0, (1.6, 1.6)), linewidth=1.2,
                                                 label=f"{name.split(' ')[0]} on CPU"))
        ax1.set_xscale("log", base=2)
        gammas = sorted(int(g) for g in sweeps[fracs[0]]["gamma"].unique() if g > 0)
        ax1.set_xticks(gammas)
        ax1.set_xticklabels([str(g) for g in gammas])
        ax1.set_xlim(0.8, x_end * 4.2)  # room for the direct labels inside the axes
        ax1.set_ylim(0, ymax * (1.4 if not parity_handles else 1.6))
        ax1.set_xlabel("Draft length $\\gamma$ (tokens drafted per round)")
        ax1.set_ylabel("Speedup over offloaded greedy ($\\times$)")
        ax1.set_title("(a) Decode speedup vs. draft length", loc="left")
        left = [plt.Line2D([], [], color=c, linewidth=1.8, label=n) for n, c in DOMAIN_STYLE.values()]
        right = [plt.Line2D([], [], color=NEUTRAL_DARK, linestyle=styles[f], marker=markers[f], markersize=4,
                            linewidth=1.2, label=f"{f:.0%} of layers on GPU") for f in fracs]
        left += parity_handles[0::2]
        right += parity_handles[1::2]
        blank = plt.Line2D([], [], linestyle="none", label=" ")
        rows = max(len(left), len(right))
        handles = left + [blank] * (rows - len(left)) + right + [blank] * (rows - len(right))
        ax1.legend(handles=handles, loc="upper left", frameon=False, ncol=2, fontsize=6.3, handlelength=1.8,
                   handletextpad=0.5, columnspacing=0.7, labelspacing=0.3, borderaxespad=0.3)
        _style_grid(ax1, "y")

        # ---- (b) round cost at cost_fraction ----
        df = sweeps[cost_fraction] if cost_fraction in sweeps else sweeps[fracs[0]]
        frac_used = cost_fraction if cost_fraction in sweeps else fracs[0]
        off = df[df["target_placement"] == "offloaded"]
        t_base = float(off[off["gamma"] == 0]["t_base_ms"].mean())
        per_g = off[off["gamma"] > 0].groupby("gamma")[["t_draft_ms", "t_verify_ms", "t_other_ms"]].mean()
        xs = np.arange(len(per_g))
        draft = per_g["t_draft_ms"].to_numpy()
        verify = (per_g["t_verify_ms"] + per_g["t_other_ms"]).to_numpy()
        ax2.bar(xs, draft, width=0.62, color=GPU_COLOR, edgecolor="white", linewidth=1.0, label="draft (GPU)",
                zorder=3)
        ax2.bar(xs, verify, bottom=draft, width=0.62, color=TRANSFER_COLOR, edgecolor="white", linewidth=1.0,
                label="verify (offloaded target)", zorder=3)
        for x, total in zip(xs, draft + verify):
            ax2.annotate(f"{total:.0f}", (x, total), xytext=(0, 2.5), textcoords="offset points", ha="center",
                         fontsize=6.8, color=NEUTRAL_DARK)
        ax2.axhline(t_base, color=NEUTRAL_DARK, linestyle="--", linewidth=0.9, zorder=4,
                    label=f"one greedy step ({t_base:.0f} ms)")
        ax2.set_xticks(xs)
        ax2.set_xticklabels([str(int(g)) for g in per_g.index])
        ax2.set_xlabel("Draft length $\\gamma$")
        ax2.set_ylabel("Time per round (ms)")
        ax2.set_ylim(0, float((draft + verify).max()) * 1.65)  # room for the legend above the bar labels
        ax2.set_title(f"(b) Cost of one round at {frac_used:.0%} on GPU", loc="left")
        ax2.legend(loc="upper left", frameon=False, ncol=1, fontsize=6.5, handlelength=1.8)
        _style_grid(ax2, "y")
        fig.tight_layout(w_pad=1.6)

    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig3_speculative_{scale}.{ext}", dpi=300, bbox_inches="tight")
    return fig


# Figure 4: one marker shape per model, one color per host-memory type (pinned takes the PCIe-copy
# orange because decode time here is almost all host->GPU copies; pageable stays neutral).
HOST_MEMORY_STYLE = {"pageable": ("pageable", NEUTRAL_DARK, "none"), "pinned": ("pinned", TRANSFER_COLOR, TRANSFER_COLOR)}
MODEL_MARKERS = ["o", "s", "^", "D"]


def plot_host_memory(sweeps: dict, save_dir=None, name: str = "fig4_host_memory"):
    """Figure 4 from run_offload_sweep.py --host-memory pageable pinned outputs (one machine only).

    sweeps: {model label: DataFrame of offload_sweep_<scale>_pinned_vs_pageable.csv}. Decode time per
    token is plotted against the weights copied host->GPU per token (pcie_spill_mb_per_step), so both
    model sizes share one axis. A least-squares line through the origin per host-memory type gives the
    effective end-to-end copy bandwidth (1 / slope). Never mix CSVs from different machines here: the
    slope is a property of one PCIe link.
    """
    with plt.rc_context({"font.size": 7.5, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "legend.fontsize": 6.8}):
        fig, ax = plt.subplots(figsize=(3.1, 2.4))
        all_df = []
        for i, (label, df) in enumerate(sweeps.items()):
            d = df[df["gpu_layers"] < df["total_layers"]].copy()
            d["gb"] = d["pcie_spill_mb_per_step"] / 1000.0
            d["model"], d["marker"] = label, MODEL_MARKERS[i % len(MODEL_MARKERS)]
            all_df.append(d)
        data = pd.concat(all_df, ignore_index=True)
        x_max = float(data["gb"].max()) * 1.08

        fit_handles = []
        for hm, (hm_label, color, face) in HOST_MEMORY_STYLE.items():
            d = data[data["host_memory"] == hm]
            if d.empty:
                continue
            slope = float((d["gb"] * d["itl_ms"]).sum() / (d["gb"] ** 2).sum())  # ms per GB, through origin
            ax.plot([0, x_max], [0, slope * x_max], color=color, linestyle="--", linewidth=0.9, zorder=2)
            fit_handles.append(plt.Line2D([], [], linestyle="--", color=color, linewidth=0.9, marker="o",
                                          markersize=4, markerfacecolor=face if face != "none" else "white",
                                          label=f"{hm_label} host memory (fit: {1000.0 / slope:.1f} GB/s)"))
            for _, r in d.iterrows():
                ax.errorbar(r["gb"], r["itl_ms"], yerr=r["itl_std_ms"], fmt=r["marker"], color=color,
                            markerfacecolor=face if face != "none" else "white", markeredgecolor=color,
                            markeredgewidth=1.1, markersize=4.8, ecolor=NEUTRAL_DARK, elinewidth=0.7, capsize=1.8,
                            zorder=3)

        handles = [plt.Line2D([], [], linestyle="none", marker=m, color=NEUTRAL_DARK, markerfacecolor="white",
                              markersize=4.8, label=label)
                   for label, m in data.drop_duplicates("model")[["model", "marker"]].itertuples(index=False)]
        handles += fit_handles
        ax.legend(handles=handles, loc="upper left", frameon=False, handlelength=2.0, labelspacing=0.3,
                  borderaxespad=0.3)
        ax.set_xlim(0, x_max)
        ax.set_ylim(0, float((data["itl_ms"] + data["itl_std_ms"]).max()) * 1.3)
        ax.set_xlabel("Weights copied host$\\rightarrow$GPU per token (GB)")
        ax.set_ylabel("Decode time per token (ms)")
        _style_grid(ax, "y")
        fig.tight_layout()

    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    return fig
