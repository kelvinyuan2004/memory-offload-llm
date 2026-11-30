"""[E6] Where does the host time in an offloaded decode step go? Reads torch.profiler Chrome traces.

Checks the "cudaFree thrashing" explanation for the ~200 ms of unattributed host time per step by
summing, per decode step, the host thread's CUDA runtime/driver API calls by name (allocator calls,
copies, synchronizations, kernel launches) next to the GPU's own copy and kernel time. CPU only, no
GPU needed; takes seconds. Pass the pageable and pinned traces from the same session to compare them:

    python scripts/analyze_host_overhead.py results/trace_full_frac0.5_pageable.json \
        results/trace_full_frac0.5_pinned.json --steps 3

Writes results/host_overhead.csv (one row per trace) and prints the per-step breakdown.
Interpretation is up to you: this only reports where the time was spent.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}
API_CATS = {"cuda_runtime", "cuda_driver"}
HOST_CATS = {"cpu_op"} | API_CATS
ALLOC_RE = re.compile(r"^(cudaMalloc|cudaFree|cuMemAlloc|cuMemFree|cudaMallocHost|cudaFreeHost|"
                      r"cudaHostAlloc|cudaHostRegister|cudaHostUnregister|cuMemHostAlloc|cuMemHostRegister)")
COPY_RE = re.compile(r"^(cudaMemcpy|cuMemcpy)")
SYNC_RE = re.compile(r"Synchronize")
LAUNCH_RE = re.compile(r"^(cudaLaunchKernel|cuLaunchKernel|cudaLaunchKernelExC)")


def _load(path: Path) -> list:
    with open(path) as f:
        data = json.load(f)
    events = data["traceEvents"] if isinstance(data, dict) else data
    return [e for e in events if e.get("ph") == "X" and "dur" in e and "ts" in e]


def _union_ms(intervals) -> float:
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total / 1000.0


def analyze(path: Path, steps: int) -> dict:
    events = _load(path)
    cat = lambda e: str(e.get("cat", "")).lower()
    host = [e for e in events if cat(e) in HOST_CATS]
    if not host:
        raise ValueError(f"{path}: no host events (cpu_op / cuda_runtime) in this trace")
    counts = defaultdict(int)
    for e in host:
        counts[(e.get("pid"), e.get("tid"))] += 1
    main = max(counts, key=counts.get)                     # the busiest host thread runs the model
    api = [e for e in host if cat(e) in API_CATS and (e.get("pid"), e.get("tid")) == main]
    gpu = [e for e in events if cat(e) in GPU_CATS]

    by_name = defaultdict(lambda: [0, 0.0])
    for e in api:
        by_name[e["name"]][0] += 1
        by_name[e["name"]][1] += float(e["dur"]) / 1000.0

    def total(regex):
        hits = [(n, c, ms) for n, (c, ms) in by_name.items() if regex.search(n)]
        return sum(c for _, c, _ in hits), sum(ms for _, _, ms in hits)

    alloc_calls, alloc_ms = total(ALLOC_RE)
    copy_calls, copy_ms = total(COPY_RE)
    sync_calls, sync_ms = total(SYNC_RE)
    launch_calls, launch_ms = total(LAUNCH_RE)

    h2d = [e for e in gpu if cat(e) == "gpu_memcpy" and "htod" in e["name"].lower()]
    kernels = [e for e in gpu if cat(e) == "kernel"]
    main_events = [e for e in host if (e.get("pid"), e.get("tid")) == main] + gpu
    t0 = min(float(e["ts"]) for e in main_events)
    t1 = max(float(e["ts"]) + float(e["dur"]) for e in main_events)
    span_ms = (t1 - t0) / 1000.0
    gpu_busy_ms = _union_ms([(float(e["ts"]), float(e["ts"]) + float(e["dur"])) for e in gpu])
    per = lambda x: round(x / steps, 2)

    top = sorted(by_name.items(), key=lambda kv: -kv[1][1])[:8]
    return {
        "trace": path.name,
        "steps": steps,
        "span_ms_per_step": per(span_ms),
        "gpu_busy_ms_per_step": per(gpu_busy_ms),
        "gpu_idle_ms_per_step": per(span_ms - gpu_busy_ms),
        "h2d_device_ms_per_step": per(sum(float(e["dur"]) for e in h2d) / 1000.0),
        "kernel_ms_per_step": per(_union_ms([(float(e["ts"]), float(e["ts"]) + float(e["dur"])) for e in kernels])),
        "copy_api_host_ms_per_step": per(copy_ms),
        "copy_api_calls_per_step": per(copy_calls),
        "sync_ms_per_step": per(sync_ms),
        "alloc_free_ms_per_step": per(alloc_ms),
        "alloc_free_calls_per_step": per(alloc_calls),
        "launch_ms_per_step": per(launch_ms),
        "launch_calls_per_step": per(launch_calls),
        "all_api_ms_per_step": per(sum(ms for _, ms in by_name.values())),
        "top_api_calls": "; ".join(f"{n} x{c / steps:.0f} = {ms / steps:.1f} ms" for n, (c, ms) in top),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E6: host-time breakdown of profiled decode steps.")
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--steps", type=int, default=3, help="Decode steps inside each trace (profiler --steps).")
    parser.add_argument("--out", type=Path, default=Path("results/host_overhead.csv"))
    args = parser.parse_args()

    rows = []
    for path in args.traces:
        if not path.exists():
            print(f"[skip] {path} not found")
            continue
        rows.append(analyze(path, args.steps))
    if not rows:
        print("No traces analyzed.")
        sys.exit(1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with open(args.out, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join('"' + str(r[k]).replace('"', "'") + '"' if k == "top_api_calls" else str(r[k])
                             for k in keys) + "\n")

    for r in rows:
        print(f"\n=== {r['trace']} (per decode step, {r['steps']} steps) ===")
        for k in keys[2:-1]:
            print(f"  {k:<28} {r[k]}")
        print(f"  top API calls: {r['top_api_calls']}")
    print(f"\n[results] Wrote {args.out}")


if __name__ == "__main__":
    main()
