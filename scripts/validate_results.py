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

Module B (speculative decoding, E2 pinned offload, E6 host overhead) is checked from whatever of its
files exist in results/ and in one level of sub-folders (e.g. results/pod_rtx4090/):
  5. Speculative sweeps - fixed code (used-token counting), tau within [1, gamma + 1], speedup and ITL
                   arithmetic, same output length as greedy, mismatches only at flagged FP16 ties,
                   verification cost nearly flat in gamma, CPU / pageable baselines consistent, and
                   acceptance (tau) identical across residencies on the same prompts.
  6. E2 / E6     - both host-memory modes measured per residency, the pinned weights really pinned,
                   pinned not slower than pageable, host-overhead numbers internally consistent.
Every Module B CSV is self-contained (its baselines come from the same session); the machine that
produced each file is printed, and nothing is ever compared across files from different machines.

    python scripts/validate_results.py --scale full                 # Module A + Module B
    python scripts/validate_results.py --scale full --module b      # Module B only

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
MODEL = {"proxy": {"num_layers": 24, "layer_mb": 100.66}, "full": {"num_layers": 32, "layer_mb": 402.65},
         "large": {"num_layers": 40, "layer_mb": 629.15}}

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


# ======================================================================================
# Module B
# ======================================================================================
MACHINE_FIELDS = ["cuda_device", "is_wsl", "kernel", "torch", "transformers"]


def _meta_for(csv_path: Path):
    meta_path = csv_path.with_name(csv_path.stem + "_meta.json")
    return json.loads(meta_path.read_text()) if meta_path.exists() else None


def _machine(meta) -> str:
    if not meta:
        return "unknown machine (no _meta.json)"
    m = {f: meta.get(f) for f in MACHINE_FIELDS}
    return (f"{m['cuda_device']} ({'WSL2' if m['is_wsl'] else 'native Linux'}, torch {m['torch']}, "
            f"transformers {m['transformers']})")


def _module_b_files(pattern: str) -> list:
    return sorted(list(RES.glob(pattern)) + [p for p in RES.glob(f"*/{pattern}") if p.parent.name != "logs"])


def _close(a: float, b: float, rel: float = 2e-3) -> bool:
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-9)


def check_speculative(path: Path, scale: str) -> pd.DataFrame | None:
    a = f"spec:{path.parent.name + '/' if path.parent != RES else ''}{path.stem.replace('speculative_sweep_', '')}"
    df, meta = pd.read_csv(path), _meta_for(path)
    ok(meta is not None, a, f"metadata found; machine: {_machine(meta)}", f"{path.stem}_meta.json missing")
    if meta:
        pm = meta.get("prompt_meta")
        ok(isinstance(pm, dict) and pm.get("wiki_source") == "hub", a, "prompts built from Hub sources",
           f"prompt metadata is {pm!r}")
    if not ok("tokens_discarded" in df.columns, a, "written by the fixed engine (used-token counting)",
              "CSV predates the used-token fix (no tokens_discarded column); rerun run_speculative.py"):
        return None
    off = df[df["target_placement"] == "offloaded"]
    mm_path = path.with_name(path.name.replace("speculative_sweep_", "speculative_mismatches_").replace(".csv", ".json"))
    mismatches = json.loads(mm_path.read_text()) if mm_path.exists() else []

    for dom, d in off.groupby("domain"):
        base = d[d["gamma"] == 0]
        if not ok(len(base) == 1, a, f"{dom}: same-session greedy baseline present",
                  f"{dom}: {len(base)} gamma = 0 rows (expected 1)"):
            continue
        b = base.iloc[0]
        ok(_close(b["speedup"], 1.0) and _close(b["tau"], 1.0), a, f"{dom}: baseline speedup = tau = 1",
           f"{dom}: baseline row has speedup {b['speedup']} / tau {b['tau']}")
        spec = d[d["gamma"] > 0]
        bad_tau = spec[(spec["tau"] < 1 - 1e-9) | (spec["tau"] > spec["gamma"] + 1 + 1e-9)]
        ok(bad_tau.empty, a, f"{dom}: tau within [1, gamma + 1] for every gamma",
           f"{dom}: tau out of range at gamma {bad_tau['gamma'].tolist()}")
        arith = all(_close(r["speedup"], r["t_base_ms"] / r["itl_eff_ms"]) and
                    _close(r["itl_eff_ms"], r["t_round_ms"] * r["num_rounds"] / r["tokens_committed"])
                    for _, r in spec.iterrows())
        ok(arith, a, f"{dom}: speedup = T_base / ITL_eff and ITL_eff = round time / used tokens",
           f"{dom}: speedup or ITL_eff arithmetic inconsistent")
        lengths = set(d["tokens_committed"].astype(int))
        ok(len(lengths) == 1, a, f"{dom}: every gamma produced the same output length as greedy ({lengths.pop() if len(lengths) == 1 else ''} tokens)",
           f"{dom}: output lengths differ across gamma: {sorted(set(d['tokens_committed'].astype(int)))}")
        g_max = spec[spec["gamma"] == spec["gamma"].max()]
        if not g_max.empty:
            ratio = g_max["t_verify_ms"].iloc[0] / b["t_base_ms"]
            ok(ratio < 1.25, a, f"{dom}: verifying gamma = {int(g_max['gamma'].iloc[0])} costs {ratio:.2f}x one greedy step",
               f"{dom}: verification at gamma = {int(g_max['gamma'].iloc[0])} costs {ratio:.2f}x one greedy step "
               "(expected near 1x when the step is transfer-bound)", "WARN")
        best = spec.loc[spec["speedup"].idxmax()]
        report("INFO", a, f"{dom}: best speedup {best['speedup']:.2f}x at gamma = {int(best['gamma'])} "
                          f"(tau {best['tau']:.2f}, ITL {best['itl_eff_ms']:.1f} vs {b['t_base_ms']:.1f} ms/tok)")
        if "cpu_itl_ms" in d.columns and d["cpu_itl_ms"].notna().all():
            ok(all(_close(r["speedup_vs_cpu"], r["cpu_itl_ms"] / r["itl_eff_ms"], 5e-3) for _, r in d.iterrows()),
               a, f"{dom}: speedup_vs_cpu = CPU ITL / ITL_eff (same-session CPU baseline {d['cpu_itl_ms'].iloc[0]:.1f} ms/tok)",
               f"{dom}: speedup_vs_cpu inconsistent")
        if "speedup_vs_pageable" in d.columns and d["speedup_vs_pageable"].notna().all():
            ok(all(_close(r["speedup_vs_pageable"], r["pageable_itl_ms"] / r["itl_eff_ms"], 5e-3) for _, r in d.iterrows()),
               a, f"{dom}: speedup_vs_pageable consistent (pageable greedy {d['pageable_itl_ms'].iloc[0]:.1f} ms/tok)",
               f"{dom}: speedup_vs_pageable inconsistent")

    n_prompts = off["num_prompts"].iloc[0] if not off.empty else 0
    short = off[off["prompts_matching_greedy"] < n_prompts]
    real = [m for m in mismatches if not m.get("suspected_fp16_tie")]
    if short.empty:
        report("PASS", a, "every run reproduced plain greedy output exactly")
    else:
        ties = [f"{m['domain']} g={m['gamma']} p={m['prompt_idx']} token {m['index']}" for m in mismatches if m.get("suspected_fp16_tie")]
        ok(not real, a, f"{len(mismatches)} mismatch(es), all flagged FP16 ties ({'; '.join(ties)})",
           f"{len(real)} mismatch(es) that are NOT FP16 ties: {real}",
           level="FAIL")
    if (off["host_memory"] == "pinned").any():
        cpu_layers = off["total_layers"].iloc[0] - off["gpu_layers"].iloc[0]
        expected = cpu_layers * MODEL[scale]["layer_mb"]
        pinned = float(off["pinned_mb"].iloc[0])
        ok(pinned >= 0.9 * expected, a, f"{pinned:.0f} MB of offloaded weights pinned ({cpu_layers} layers)",
           f"only {pinned:.0f} of {expected:.0f} MB pinned")
    return df


def check_tau_across_files(sweeps: dict) -> None:
    """Acceptance depends on the prompts and the models, not the residency: same prompts -> same tau."""
    groups = {}
    for path, df in sweeps.items():
        off = df[(df["target_placement"] == "offloaded") & (df["gamma"] > 0)]
        machine = _machine(_meta_for(path))
        for _, r in off.iterrows():
            groups.setdefault((r["domain"], int(r["gamma"])), []).append((path.stem, machine, float(r["tau"])))
    if not groups or all(len(v) < 2 for v in groups.values()):
        return
    worst = max((max(t for *_, t in v) - min(t for *_, t in v), k) for k, v in groups.items() if len(v) > 1)
    ok(worst[0] < 0.05, "spec:tau", f"tau agrees across files to within {worst[0]:.4f} (same prompts give the same acceptance)",
       f"tau differs by {worst[0]:.3f} at {worst[1]} across files; on another GPU, FP16 near-ties can shift "
       "a few continuations, so check the mismatch lists", "WARN")


def check_e2(path: Path, scale: str) -> None:
    a = f"E2:{path.parent.name + '/' if path.parent != RES else ''}{path.stem}"
    df, meta = pd.read_csv(path), _meta_for(path)
    ok(meta is not None, a, f"metadata found; machine: {_machine(meta)}", f"{path.stem}_meta.json missing")
    errors = df[df["error"].notna()] if "error" in df.columns else df.iloc[0:0]
    ok(errors.empty, a, "no failed pinned loads",
       f"pinned load failed at fraction(s) {errors['gpu_fraction'].tolist()}: {errors['error'].iloc[0] if not errors.empty else ''}", "WARN")
    good = df.drop(errors.index)
    for frac, g in good.groupby("gpu_fraction"):
        pag, pin = g[g["host_memory"] == "pageable"], g[g["host_memory"] == "pinned"]
        if pag.empty or pin.empty:
            report("WARN", a, f"{frac:.0%}: only {g['host_memory'].tolist()} measured")
            continue
        cpu_layers = int(pin["total_layers"].iloc[0] - pin["gpu_layers"].iloc[0])
        ok(float(pin["pinned_mb"].iloc[0]) >= 0.9 * cpu_layers * MODEL[scale]["layer_mb"], a,
           f"{frac:.0%}: {float(pin['pinned_mb'].iloc[0]):.0f} MB pinned for {cpu_layers} offloaded layers",
           f"{frac:.0%}: pinned only {float(pin['pinned_mb'].iloc[0]):.0f} MB")
        r = pag["itl_ms"].iloc[0] / pin["itl_ms"].iloc[0]
        ok(r >= 0.95, a, f"{frac:.0%}: decode ITL pageable {pag['itl_ms'].iloc[0]:.1f} vs pinned {pin['itl_ms'].iloc[0]:.1f} ms/tok "
                         f"({r:.2f}x)", f"{frac:.0%}: pinned decode is SLOWER than pageable ({r:.2f}x); check the run", "WARN")
    for mode, g in good.groupby("host_memory"):
        itl = g.sort_values("gpu_layers")["itl_ms"].tolist()
        ok(all(x > y for x, y in zip(itl, itl[1:])), a, f"{mode}: ITL falls as more layers move to the GPU",
           f"{mode}: ITL not monotonic in GPU layers: {itl}", "WARN")


def check_e6(path: Path) -> None:
    a = f"E6:{path.parent.name + '/' if path.parent != RES else ''}{path.stem}"
    df = pd.read_csv(path)
    for _, r in df.iterrows():
        sane = (r["span_ms_per_step"] >= r["gpu_busy_ms_per_step"] >= 0) and r["alloc_free_ms_per_step"] >= 0
        ok(sane, a, f"{r['trace']}: span {r['span_ms_per_step']:.0f} >= GPU busy {r['gpu_busy_ms_per_step']:.0f} ms/step",
           f"{r['trace']}: inconsistent times {r.to_dict()}")
        idle = r["gpu_idle_ms_per_step"]
        report("INFO", a, f"{r['trace']}: GPU idle {idle:.0f} ms/step; cudaMalloc+cudaFree {r['alloc_free_ms_per_step']:.1f} ms "
                          f"({r['alloc_free_calls_per_step']:.0f} calls) = {r['alloc_free_ms_per_step'] / idle:.0%} of it" if idle > 0 else
                          f"{r['trace']}: no GPU idle time")


def check_module_b(scale: str) -> None:
    sweeps = {}
    for path in _module_b_files(f"speculative_sweep_{scale}_frac*.csv"):
        if path.name.endswith("_meta.json"):
            continue
        df = check_speculative(path, scale)
        if df is not None:
            sweeps[path] = df
    if not sweeps:
        report("WARN", "module B", f"no speculative_sweep_{scale}_frac*.csv files found")
    check_tau_across_files(sweeps)
    for path in _module_b_files(f"offload_sweep_{scale}_pinned_vs_pageable.csv"):
        check_e2(path, scale)
    for path in _module_b_files(f"host_overhead_{scale}*.csv"):
        check_e6(path)
    machines = sorted({_machine(_meta_for(p)) for p in list(sweeps) + _module_b_files(f"offload_sweep_{scale}_pinned_vs_pageable.csv")})
    report("INFO", "machines", f"Module B files come from {len(machines)} machine(s): " + " | ".join(machines) +
           ". Each file holds its own baselines; never divide numbers across machines.")


def main() -> None:
    global RES
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scale", choices=["proxy", "full", "large"], default="full")
    ap.add_argument("--module", choices=["a", "b", "all"], default="all")
    ap.add_argument("--results-dir", type=Path, default=None, help="Default: <repo>/results")
    args = ap.parse_args()
    if args.results_dir:
        RES = args.results_dir

    sweep = bubble = mixed = None
    if args.module in ("a", "all"):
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
    if args.module in ("b", "all"):
        check_module_b(args.scale)

    width = max(len(a) for _, a, _ in findings)
    for level, area, msg in findings:
        print(f"[{level:4s}] {area:<{width}}  {msg}")
    if args.scale == "full" and args.module in ("a", "all"):
        print("\n".join(old_vs_new(sweep, bubble, mixed)))
    n_fail = sum(1 for lvl, _, _ in findings if lvl == "FAIL")
    n_warn = sum(1 for lvl, _, _ in findings if lvl == "WARN")
    print(f"\n{n_fail} FAIL, {n_warn} WARN, {sum(1 for lvl, _, _ in findings if lvl == 'PASS')} PASS")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
