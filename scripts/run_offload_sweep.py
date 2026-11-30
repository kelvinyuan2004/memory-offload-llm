import argparse
from src.hardware import save_run_metadata
from src.profiling import run_residency_sweep


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep GPU/CPU residency fractions and log TTFT & ITL.")
    parser.add_argument("--scale", choices=["proxy", "full", "large"], default="proxy")
    parser.add_argument("--fractions", type=float, nargs="+", default=None)
    parser.add_argument("--num-prompts", type=int, default=10)
    parser.add_argument("--decode-steps", type=int, default=16)
    parser.add_argument("--host-memory", nargs="+", choices=["pageable", "pinned"], default=["pageable"],
                        help="E2: 'pageable pinned' measures both back to back at every fraction in this "
                             "session and writes offload_sweep_<scale>_pinned_vs_pageable.csv.")
    args = parser.parse_args()

    df = run_residency_sweep(
        scale=args.scale,
        fractions=args.fractions,
        num_prompts=args.num_prompts,
        decode_steps=args.decode_steps,
        save_csv=True,
        host_memory=args.host_memory,
    )
    print("\n" + df.to_string(index=False))
    name = f"offload_sweep_{args.scale}" + ("" if args.host_memory == ["pageable"] else "_pinned_vs_pageable")
    save_run_metadata(name, vars(args))


if __name__ == "__main__":
    main()