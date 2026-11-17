"""
Sanity-checks regenerated Module A results before they go into the outline, slides, or report.

Usage (from the repo root, after running the three benchmark scripts and plot_figures.py):
    python scripts/validate_results.py --scale full

Checks, in order:
  1. Provenance  - every CSV exists, was written by the FIXED code (new columns present),
                   uses rebuilt prompts (Hub sources, not fallback), and all came from one machine.
  2. Physics     - bandwidths below the PCIe 4.0 x16 ceiling, pinned beats pageable, decode ITL scales
                   linearly with spilled layers, time components add up, etc.
  3. Consistency - the profiled step matches the unprofiled sweep at the same GPU fraction.
  4. Old -> new  - prints every outline number next to its regenerated value, so you know what to update.

Exit code is 1 if any FAIL is found. WARN means "look at this", not "broken".
Depends only on pandas, so it also runs on a laptop without a GPU.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

PCIE4_X16_CEILING_GBPS = 31.5        # 16 GT/s x 16 lanes x 128/130 encoding / 8 bits
TENSORS_PER_OPT_LAYER = 16           # q,k,v,out (w+b) + fc1,fc2 (w+b) + 2 LayerNorms (w+b)
MODEL = {"proxy": {"num_layers": 24, "layer_mb": 100.66}, "full": {"num_layers": 32, "layer_mb": 402.65}}

# Numbers currently quoted in the project outline (full scale), for the old -> new table.
OLD_FULL = {
    "sweep": {0.0: (12413.30, 242.31), 0.25: (1551.04, 1407.30), 0.5: (935.36, 941.12), 0.75: (515.37, 476.98)},
    "bubble": {"wall_step_ms": 1026.18, "pcie_h2d_ms": 683.08, "gpu_compute_ms": 32.39,
               "unattributed_host_ms": 310.71, "effective_pcie_gbps": 9.43},
    "mixed": {("FP16", "Pageable", 1): 544.63, ("FP16", "Pinned", 1): 287.64, ("INT8", "Pageable", 1): 314.63,
              ("INT8", "Pinned", 1): 184.82, ("INT4", "Pageable", 1): 199.57, ("INT4", "Pinned", 1): 154.99,
              ("FP16", "Pinned", 8): 285.52, ("FP16", "Pinned", 16): 286.83, ("FP16", "Pinned", 32): 286.71,
              ("INT8", "Pinned", 16): 183.12, ("INT4", "Pinned", 16): 151.01},
}

NEW_COLUMNS = {
    "offload_sweep": ["ttft_std_ms", "itl_std_ms", "num_prompts"],
    "bubble_breakdown": ["unattributed_host_ms", "h2d_calls_per_step", "profiled_wall_step_ms", "other_copy_ms"],
    "mixed_precision_roofline": ["step_total_std_ms", "step_overlap_bound_ms", "amortized_ms_per_token"],
}

findings = []


def report(level: str, area: str, msg: str) -> None:
    findings.append((level, area, msg))


def ok(cond: bool, area: str, good: str, bad: str, level: str = "FAIL") -> bool:
    report("PASS" if cond else level, area, good if cond else bad)
    return cond


def load(name: str, scale: str):
    csv_path, meta_path = RES / f"{name}_{scale}.csv", RES / f"{name}_{scale}_meta.json"
    if not ok(csv_path.exists(), name, f"{csv_path.name} found", f"{csv_path.name} missing"):
        return None, None
    df = pd.read_csv(csv_path)
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
    ok(meta is not None, name, f"{meta_path.name} found", f"{meta_path.name} missing")
    missing = [c for c in NEW_COLUMNS[name] if c not in df.columns]
    ok(not missing, name, "CSV was produced by the fixed code",
       f"CSV predates the fixes (missing columns {missing}); rerun this benchmark")
    return df, meta


def check_provenance(metas: dict) -> None:
    for name, meta in metas.items():
        if not meta:
            continue
        pm = meta.get("prompt_meta")
        ok(isinstance(pm, dict) and pm.get("wiki_source") == "hub" and "code_source" in pm, name,
           f"prompts rebuilt from Hub sources ({pm})",
           f"prompt metadata is {pm!r}; rebuild prompts with setup_assets.py and rerun")
    fields = ["cuda_device", "torch", "transformers", "is_wsl", "kernel", "torch_cpu_threads"]
    fingerprints = {n: tuple(m.get(f) for f in fields) for n, m in metas.items() if m}
    if not fingerprints:
        report("WARN", "machine", "no metadata files, so cannot confirm all results come from one machine")
        return
    ok(len(set(fingerprints.values())) <= 1, "machine", f"all results from one machine/env: {dict(zip(fields, next(iter(fingerprints.values()), ())))}",
       f"results come from different machines/environments: {fingerprints}")


def check_sweep(df: pd.DataFrame, scale: str) -> None:
    a = "offload_sweep"
    if "num_prompts" in df:
        n = int(df["num_prompts"].min())
        ok(n >= 10, a, f"{n} prompts per configuration", f"only {n} prompts per configuration (use 10)", "WARN")
    cpu = df[df["gpu_layers"] == 0]
    off = df[df["gpu_layers"] > 0].sort_values("gpu_layers")
    if len(off) >= 2:
        itl = off["itl_ms"].tolist()
        ok(all(x > y for x, y in zip(itl, itl[1:])), a, "decode ITL falls as more layers move to the GPU",
           f"decode ITL is not monotonic in GPU layers: {itl}")
        x = MODEL[scale]["num_layers"] - off["gpu_layers"]
        slope = ((x - x.mean()) * (off["itl_ms"] - off["itl_ms"].mean())).sum() / ((x - x.mean()) ** 2).sum()
        intercept = off["itl_ms"].mean() - slope * x.mean()
        resid = off["itl_ms"] - (intercept + slope * x)
        r2 = 1 - (resid ** 2).sum() / ((off["itl_ms"] - off["itl_ms"].mean()) ** 2).sum()
        gbps = MODEL[scale]["layer_mb"] / slope if slope > 0 else float("nan")
        ok(r2 > 0.98, a, f"ITL linear in spilled layers: slope {slope:.1f} ms/layer, intercept {intercept:.1f} ms, "
                         f"R^2={r2:.4f} (implied end-to-end {gbps:.2f} GB/s)",
           f"ITL not linear in spilled layers (R^2={r2:.3f}); check for VRAM pressure or noisy runs", "WARN")
    if not cpu.empty and not off.empty:
        cpu_itl = cpu["itl_ms"].iloc[0]
        ok((off["itl_ms"] > cpu_itl).all(), a, f"every offloaded config decodes slower than pure CPU ({cpu_itl:.1f} ms/tok)",
           "at least one offloaded config now decodes FASTER than pure CPU; the outline's key takeaway changes", "WARN")
        best = off["ttft_ms"].min()
        report("INFO", a, f"best prefill speedup over CPU: {cpu['ttft_ms'].iloc[0] / best:.1f}x")
    if "itl_std_ms" in df:
        cv = (df["itl_std_ms"] / df["itl_ms"]).max() * 100
        ok(cv < 5, a, f"run-to-run ITL variation <= {cv:.1f}%", f"ITL variation up to {cv:.1f}%; check for background load", "WARN")


def check_bubble(df: pd.DataFrame, sweep: pd.DataFrame | None, scale: str) -> None:
    a, r = "bubble_breakdown", df.iloc[0]
    cpu_layers = round(r["pcie_spill_mb"] / MODEL[scale]["layer_mb"])
    expected_calls = cpu_layers * TENSORS_PER_OPT_LAYER
    ok(abs(r["h2d_calls_per_step"] - expected_calls) < 0.5, a,
       f"{r['h2d_calls_per_step']:.0f} H2D copies per step = {cpu_layers} layers x {TENSORS_PER_OPT_LAYER} tensors",
       f"{r['h2d_calls_per_step']:.0f} H2D copies per step, expected {expected_calls}", "WARN")
    ok(3 < r["effective_pcie_gbps"] < PCIE4_X16_CEILING_GBPS, a, f"pageable H2D at {r['effective_pcie_gbps']:.2f} GB/s",
       f"{r['effective_pcie_gbps']:.2f} GB/s is outside the physically plausible range")
    device = r["pcie_h2d_ms"] + r["gpu_compute_ms"] + r["other_copy_ms"]
    ok(device <= r["wall_step_ms"], a, f"device time {device:.1f} ms fits inside the {r['wall_step_ms']:.1f} ms step",
       f"device time {device:.1f} ms exceeds the unprofiled wall time {r['wall_step_ms']:.1f} ms "
       "(profiler inflated device times); report the residual as approximate", "WARN")
    ok(r["profiled_wall_step_ms"] >= r["wall_step_ms"] * 0.98, a,
       f"profiler overhead {r['profiled_wall_step_ms'] - r['wall_step_ms']:.1f} ms/step excluded from host time",
       "profiled step faster than unprofiled step; rerun, timings are noisy", "WARN")
    if sweep is not None:
        frac_rows = sweep[(sweep["gpu_layers"] == MODEL[scale]["num_layers"] - cpu_layers)]
        if not frac_rows.empty:
            itl = frac_rows["itl_ms"].iloc[0]
            diff = abs(r["wall_step_ms"] - itl) / itl * 100
            ok(diff < 10, a, f"profiled step ({r['wall_step_ms']:.1f} ms) matches sweep ITL ({itl:.1f} ms) within {diff:.1f}%",
               f"profiled step ({r['wall_step_ms']:.1f} ms) differs from sweep ITL ({itl:.1f} ms) by {diff:.1f}%", "WARN")


def check_mixed(df: pd.DataFrame, scale: str) -> None:
    a = "mixed_precision_roofline"
    over = df[df["effective_pcie_gbps"] >= PCIE4_X16_CEILING_GBPS]
    ok(over.empty, a, f"all H2D bandwidths below the {PCIE4_X16_CEILING_GBPS} GB/s PCIe 4.0 x16 ceiling",
       f"rows exceed the PCIe ceiling (measurement error): {over[['precision', 'host_memory', 'gamma_block']].values.tolist()}")
    g1 = df[df["gamma_block"] == 1]
    for prec, grp in g1.groupby("precision"):
        pin, pag = grp[grp["host_memory"] == "Pinned"], grp[grp["host_memory"] == "Pageable"]
        if not pin.empty and not pag.empty:
            p, q = pin["effective_pcie_gbps"].iloc[0], pag["effective_pcie_gbps"].iloc[0]
            ok(p > q, a, f"{prec}: pinned {p:.2f} GB/s > pageable {q:.2f} GB/s ({p / q:.2f}x)",
               f"{prec}: pinned ({p:.2f}) is not faster than pageable ({q:.2f})")
    n_off = MODEL[scale]["num_layers"] // 2
    for _, r in df.iterrows():
        exp_mb = MODEL[scale]["layer_mb"] * r["bit_width"] / 16 * n_off
        if abs(r["pcie_spill_mb"] - exp_mb) > 1.0 or abs(r["op_intensity_flop_byte"] - 16 * r["gamma_block"] / r["bit_width"]) > 0.01:
            report("FAIL", a, f"{r['precision']}/{r['host_memory']}/gamma={r['gamma_block']}: bytes or I(gamma,b) inconsistent")
    for prec, grp in df[df["host_memory"] == "Pinned"].groupby("precision"):
        base = grp[grp["gamma_block"] == 1]
        if base.empty:
            continue
        b, b_std = base["step_total_offload_ms"].iloc[0], base["step_total_std_ms"].iloc[0]
        for _, r in grp[grp["gamma_block"] > 1].iterrows():
            delta = (r["step_total_offload_ms"] - b) / b * 100
            tol = max(3.0, 3 * (b_std + r["step_total_std_ms"]) / b * 100)
            ok(abs(delta) <= tol, a, f"{prec} pinned gamma={r['gamma_block']}: {delta:+.1f}% vs gamma=1 (flat within +/-{tol:.1f}%)",
               f"{prec} pinned gamma={r['gamma_block']}: {delta:+.1f}% vs gamma=1 (not flat; the gamma-invariance claim needs rewording)", "WARN")


def check_artifacts(scale: str) -> None:
    newest_csv = max((p.stat().st_mtime for p in RES.glob(f"*_{scale}.csv")), default=0)
    for fig in (f"fig1_offload_scaling_{scale}.pdf", f"fig2_mixed_precision_roofline_{scale}.pdf"):
        p = RES / fig
        ok(p.exists() and p.stat().st_mtime >= newest_csv, "figures", f"{fig} regenerated after the CSVs",
           f"{fig} missing or older than the CSVs; run plot_figures.py --scale {scale}", "WARN")
    traces = sorted(RES.glob(f"trace_{scale}_frac*.json"))
    ok(bool(traces) and traces[-1].stat().st_mtime >= newest_csv - 3600, "trace", f"Perfetto trace present ({traces[-1].name if traces else ''})",
       "Perfetto trace missing or stale; rerun run_bubble_profiler.py", "WARN")


def old_vs_new(sweep, bubble, mixed) -> list[str]:
    lines = ["", "Outline numbers to update (old -> new):"]
    if sweep is not None:
        for _, r in sweep.iterrows():
            old = OLD_FULL["sweep"].get(round(float(r["gpu_fraction"]), 2))
            if old:
                lines.append(f"  Finding 1, {r['gpu_fraction']:.0%} GPU: TTFT {old[0]:.2f} -> {r['ttft_ms']:.2f} ms | "
                             f"ITL {old[1]:.2f} -> {r['itl_ms']:.2f} ms/tok")
    if bubble is not None:
        r = bubble.iloc[0]
        for k, old in OLD_FULL["bubble"].items():
            lines.append(f"  Finding 2, {k}: {old} -> {r.get(k, 'n/a (rerun with fixed code)')}")
    if mixed is not None:
        for _, r in mixed.iterrows():
            old = OLD_FULL["mixed"].get((r["precision"], r["host_memory"], int(r["gamma_block"])))
            if old:
                lines.append(f"  Finding 3, {r['precision']} {r['host_memory']} gamma={int(r['gamma_block'])}: total {old:.2f} -> "
                             f"{r['step_total_offload_ms']:.2f} ms ({r['effective_pcie_gbps']:.2f} GB/s)")
        try:
            pag = mixed.query("precision=='FP16' and host_memory=='Pageable' and gamma_block==1")["step_total_offload_ms"].iloc[0]
            i4 = mixed.query("precision=='INT4' and host_memory=='Pinned' and gamma_block==1")["step_total_offload_ms"].iloc[0]
            pin = mixed.query("precision=='FP16' and host_memory=='Pinned' and gamma_block==1")["step_total_offload_ms"].iloc[0]
            lines.append(f"  Headline 'Pinned + INT4': 3.51x -> {pag / i4:.2f}x vs FP16 pageable ({pin / i4:.2f}x vs FP16 pinned)")
        except IndexError:
            pass
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scale", choices=["proxy", "full"], default="full")
    args = ap.parse_args()

    sweep, m1 = load("offload_sweep", args.scale)
    bubble, m2 = load("bubble_breakdown", args.scale)
    mixed, m3 = load("mixed_precision_roofline", args.scale)
    check_provenance({"offload_sweep": m1, "bubble_breakdown": m2, "mixed_precision_roofline": m3})
    if sweep is not None and "num_prompts" in sweep:
        check_sweep(sweep, args.scale)
    if bubble is not None and "unattributed_host_ms" in bubble:
        check_bubble(bubble, sweep, args.scale)
    if mixed is not None and "step_total_std_ms" in mixed:
        check_mixed(mixed, args.scale)
    check_artifacts(args.scale)

    width = max(len(a) for _, a, _ in findings)
    for level, area, msg in findings:
        print(f"[{level:4s}] {area:<{width}}  {msg}")
    if args.scale == "full":
        print("\n".join(old_vs_new(sweep, bubble, mixed)))
    n_fail = sum(1 for lvl, _, _ in findings if lvl == "FAIL")
    n_warn = sum(1 for lvl, _, _ in findings if lvl == "WARN")
    print(f"\n{n_fail} FAIL, {n_warn} WARN, {sum(1 for lvl, _, _ in findings if lvl == 'PASS')} PASS")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()