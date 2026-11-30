"""Renders Figure 2a (decode-step timeline) from the torch.profiler trace written by run_bubble_profiler.py."""
import argparse
from pathlib import Path

from src.hardware import get_project_root
from src.models import MODEL_CONFIGS
from src.plotting import plot_decode_timeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=["proxy", "full", "large"], default="full")
    parser.add_argument("--gpu-fraction", type=float, default=0.5)
    parser.add_argument("--trace", type=str, default=None,
                        help="Defaults to <results-dir>/trace_<scale>_frac<gpu-fraction>.json")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="Where the trace is and the figure goes (default: results/).")
    parser.add_argument("--layers", type=int, default=2, help="Offloaded layers to show after the GPU-resident block")
    parser.add_argument("--tensors-per-layer", type=int, default=16, help="Host->GPU copies per OPT decoder layer")
    args = parser.parse_args()

    results = args.results_dir or (get_project_root() / "results")
    trace = Path(args.trace) if args.trace else results / f"trace_{args.scale}_frac{args.gpu_fraction}.json"
    resident = int(round(args.gpu_fraction * MODEL_CONFIGS[args.scale]["num_layers"]))
    plot_decode_timeline(trace, scale=args.scale, save_dir=results, layers_shown=args.layers,
                         tensors_per_layer=args.tensors_per_layer, resident_layers=resident)
    print(f"Saved {results / f'fig2a_decode_timeline_{args.scale}.pdf'}")


if __name__ == "__main__":
    main()
