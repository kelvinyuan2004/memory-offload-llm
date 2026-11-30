"""Figure 4: pinned vs. pageable host memory (from run_offload_sweep.py --host-memory pageable pinned).

    python scripts/plot_host_memory.py --scales full large --results-dir results/pod_rtx4090

Reads <results-dir>/offload_sweep_<scale>_pinned_vs_pageable.csv for each scale and writes
<results-dir>/fig4_host_memory.pdf/png. All CSVs must come from the same machine.
"""
import argparse
from pathlib import Path

import pandas as pd

from src.hardware import get_project_root
from src.plotting import plot_host_memory

LABELS = {"proxy": "proxy", "full": "OPT-6.7B", "large": "OPT-13B"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 4 (pinned vs. pageable host memory).")
    parser.add_argument("--scales", nargs="+", choices=list(LABELS), default=["full", "large"])
    parser.add_argument("--results-dir", type=Path, default=None, help="Where the CSVs are (default: results/).")
    args = parser.parse_args()

    res = args.results_dir or (get_project_root() / "results")
    sweeps = {}
    for scale in args.scales:
        path = res / f"offload_sweep_{scale}_pinned_vs_pageable.csv"
        if not path.exists():
            raise SystemExit(f"missing {path}; run scripts/run_offload_sweep.py --scale {scale} "
                             "--host-memory pageable pinned first")
        sweeps[LABELS[scale]] = pd.read_csv(path)
    plot_host_memory(sweeps, save_dir=res)
    print(f"[fig4] wrote {res / 'fig4_host_memory.pdf'} (+ .png)")


if __name__ == "__main__":
    main()
