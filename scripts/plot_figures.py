import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from src.hardware import get_project_root
from src.plotting import plot_mixed_precision_roofline, plot_offload_scaling


def main() -> None:
    parser = argparse.ArgumentParser(description="Render PDF/PNG figures from logged CSV results.")
    parser.add_argument("--scale", choices=["proxy", "full", "large"], default="full")
    parser.add_argument("--results-dir", type=Path, default=None, help="Where the CSVs are (default: results/).")
    args = parser.parse_args()

    res_dir = args.results_dir or (get_project_root() / "results")
    sweep_csv = res_dir / f"offload_sweep_{args.scale}.csv"
    mp_csv = res_dir / f"mixed_precision_roofline_{args.scale}.csv"

    if sweep_csv.exists():
        fig1 = plot_offload_scaling(pd.read_csv(sweep_csv), scale=args.scale, save_dir=res_dir)
        plt.close(fig1)
        print(f"Saved {res_dir / f'fig1_offload_scaling_{args.scale}.pdf'}")

    if mp_csv.exists():
        fig2 = plot_mixed_precision_roofline(pd.read_csv(mp_csv), scale=args.scale, save_dir=res_dir)
        plt.close(fig2)
        print(f"Saved {res_dir / f'fig2_mixed_precision_roofline_{args.scale}.pdf'}")


if __name__ == "__main__":
    main()
