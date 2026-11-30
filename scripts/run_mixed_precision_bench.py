import argparse
from src.hardware import save_run_metadata
from src.profiling import run_mixed_precision_roofline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Mixed-Precision, Pinned DMA & Blocked-Gamma Roofline Benchmark.")
    parser.add_argument("--scale", choices=["proxy", "full", "large"], default="full")
    args = parser.parse_args()

    df = run_mixed_precision_roofline(scale=args.scale, save_csv=True)
    print("\n" + df.to_string(index=False))
    save_run_metadata(f"mixed_precision_roofline_{args.scale}", vars(args))


if __name__ == "__main__":
    main()