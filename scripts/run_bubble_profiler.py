import argparse
from src.hardware import save_run_metadata
from src.profiling import profile_decode_bubbles


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture Perfetto Chrome trace and PCIe H2D bubble breakdown.")
    parser.add_argument("--scale", choices=["proxy", "full"], default="proxy")
    parser.add_argument("--gpu-fraction", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()

    df, top_events = profile_decode_bubbles(
        scale=args.scale,
        gpu_fraction=args.gpu_fraction,
        profile_steps=args.steps,
        save_outputs=True,
    )
    print("\n" + df.to_string(index=False))
    print("\nTop 10 CUDA Events by Device Time:\n" + top_events)
    save_run_metadata(f"bubble_breakdown_{args.scale}", vars(args))


if __name__ == "__main__":
    main()