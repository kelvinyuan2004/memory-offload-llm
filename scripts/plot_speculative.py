"""Figure 3: speculative decoding on the offloaded target (from scripts/run_speculative.py outputs).

    python scripts/plot_speculative.py --scale full                       # 50% and 75% residency
    python scripts/plot_speculative.py --scale full --fractions 0.5 --tag pinned

Reads results/speculative_sweep_<scale>_frac<NNN>[_<tag>].csv for each residency and writes
results/fig3_speculative_<scale>[_<tag>].pdf/png. Each CSV carries its own same-session baseline.
"""
import argparse
from pathlib import Path

import pandas as pd

from src.hardware import get_project_root
from src.plotting import plot_speculative_scaling


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 3 (speculative decoding scaling).")
    parser.add_argument("--scale", choices=["proxy", "full", "large"], default="full")
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.5, 0.75])
    parser.add_argument("--tag", default="", help="Suffix of the sweep files, e.g. pinned (default: none).")
    parser.add_argument("--results-dir", type=Path, default=None, help="Where the CSVs are (default: results/).")
    args = parser.parse_args()

    res = args.results_dir or (get_project_root() / "results")
    suffix = f"_{args.tag}" if args.tag else ""
    sweeps = {}
    for f in args.fractions:
        path = res / f"speculative_sweep_{args.scale}_frac{round(f * 100):03d}{suffix}.csv"
        if not path.exists():
            raise SystemExit(f"missing {path}; run scripts/run_speculative.py --gpu-fraction {f} first")
        sweeps[f] = pd.read_csv(path)
    fig = plot_speculative_scaling(sweeps, scale=args.scale + suffix, save_dir=res)
    print(f"[fig3] wrote {res / f'fig3_speculative_{args.scale}{suffix}.pdf'} (+ .png)")


if __name__ == "__main__":
    main()
