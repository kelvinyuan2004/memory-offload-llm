import argparse
from src.hardware import save_run_metadata
from src.profiling import run_residency_sweep


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep GPU/CPU residency fractions and log TTFT & ITL.")
    parser.add_argument("--scale", choices=["proxy", "full"], default="proxy")
    parser.add_argument("--fractions", type=float, nargs="+", default=None)
    parser.add_argument("--num-prompts", type=int, default=10)
    parser.add_argument("--decode-steps", type=int, default=16)
    args = parser.parse_args()

    df = run_residency_sweep(
        scale=args.scale,
        fractions=args.fractions,
        num_prompts=args.num_prompts,
        decode_steps=args.decode_steps,
        save_csv=True,
    )
    print("\n" + df.to_string(index=False))
    save_run_metadata(f"offload_sweep_{args.scale}", vars(args))


if __name__ == "__main__":
    main()