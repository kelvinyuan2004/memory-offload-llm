import argparse
from src.hardware import save_run_metadata
from src.profiling import profile_decode_bubbles


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture Perfetto Chrome trace and PCIe H2D bubble breakdown.")
    parser.add_argument("--scale", choices=["proxy", "full", "large"], default="proxy")
    parser.add_argument("--gpu-fraction", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--host-memory", nargs="+", choices=["pageable", "pinned"], default=["pageable"],
                        help="E2: 'pageable pinned' profiles both in this session, writing "
                             "trace_<scale>_frac<f>_<mode>.json and bubble_breakdown_<scale>_<mode>.csv.")
    args = parser.parse_args()

    # Default (pageable only) keeps the Module A output names; E2 tags every output with its mode.
    tagged = args.host_memory != ["pageable"]
    for mode in args.host_memory:
        tag = f"_{mode}" if tagged else ""
        df, top_events = profile_decode_bubbles(
            scale=args.scale,
            gpu_fraction=args.gpu_fraction,
            profile_steps=args.steps,
            save_outputs=True,
            pinned=(mode == "pinned"),
            tag=tag,
        )
        print(f"\n=== {mode} ===\n" + df.to_string(index=False))
        print("\nTop 10 CUDA Events by Device Time:\n" + top_events)
        save_run_metadata(f"bubble_breakdown_{args.scale}{tag}", vars(args))


if __name__ == "__main__":
    main()