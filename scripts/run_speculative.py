"""[Module B] Greedy speculative decoding on the offloaded target: correctness check and gamma sweep.

Correctness test first (proxy scale; exits 1 on any mismatch vs. plain greedy that is not a flagged FP16 tie):
    python scripts/run_speculative.py --scale proxy --check

Sweep (writes results/speculative_sweep_<scale>_frac<NNN>.csv, speculative_rounds_<scale>_frac<NNN>.csv,
speculative_mismatches_<scale>_frac<NNN>.json and speculative_sweep_<scale>_frac<NNN>_meta.json,
where NNN is the GPU residency in percent, so runs at different residencies never overwrite each other):
    python scripts/run_speculative.py --scale full --gpu-fraction 0.5 --gammas 1 2 4 8 16 \
        --domains wikitext structured

The gamma = 0 greedy baseline is always measured in the same session, interleaved per prompt.
Add --cpu-baseline to also time the pure-CPU target in the same session (needs host RAM for the
whole model). Timings are only comparable within one CSV; never divide across machines/sessions.
"""
import argparse
import json
import sys

from src.hardware import get_project_root, save_run_metadata
from src.speculative import add_cpu_baseline, run_speculative_sweep

CHECK_GAMMAS = [1, 4, 16]


def main() -> None:
    parser = argparse.ArgumentParser(description="Speculative decoding on an offloaded target model.")
    parser.add_argument("--scale", choices=["proxy", "full", "large"], default="proxy")
    parser.add_argument("--gpu-fraction", type=float, default=0.5)
    parser.add_argument("--gammas", type=int, nargs="+", default=None,
                        help="Draft lengths (default 1 2 4 8 16; with --check, 1 4 16).")
    parser.add_argument("--domains", nargs="+", default=["wikitext", "structured"],
                        choices=["wikitext", "structured"])
    parser.add_argument("--num-prompts", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--ignore-eos", action="store_true",
                        help="Always generate exactly --max-new-tokens (do not stop at EOS).")
    parser.add_argument("--cpu-baseline", action="store_true",
                        help="Also time the pure-CPU greedy target in this session (adds speedup_vs_cpu).")
    parser.add_argument("--tie-margin", type=float, default=0.1,
                        help="Top1-top2 logit gap below which a mismatch is flagged as a suspected FP16 tie.")
    parser.add_argument("--check", action="store_true",
                        help="Correctness test only: compare against greedy, write no CSV, exit 1 on mismatch.")
    parser.add_argument("--tag", default="", help="Optional extra suffix after _frac<NNN> in output file names (e.g. rep2).")
    parser.add_argument("--pinned", action="store_true",
                        help="E5: offloaded target weights in pinned host memory (adds _pinned to output names).")
    parser.add_argument("--pageable-baseline", action="store_true",
                        help="With --pinned: also time plain greedy on the pageable target in this session "
                             "(adds pageable_itl_ms and speedup_vs_pageable).")
    args = parser.parse_args()
    if args.pageable_baseline and not args.pinned:
        parser.error("--pageable-baseline only makes sense with --pinned")

    if args.gammas is None:
        args.gammas = CHECK_GAMMAS if args.check else [1, 2, 4, 8, 16]
    if any(g < 1 for g in args.gammas):
        parser.error("--gammas must all be >= 1 (gamma = 0 is always measured as the baseline)")

    summary, rounds, mismatches = run_speculative_sweep(
        scale=args.scale,
        gpu_fraction=args.gpu_fraction,
        gammas=args.gammas,
        domains=args.domains,
        num_prompts=args.num_prompts,
        max_new_tokens=args.max_new_tokens,
        stop_at_eos=not args.ignore_eos,
        cpu_baseline=False,   # timed below, after the offloaded results are safely on disk
        tie_margin=args.tie_margin,
        pinned=args.pinned,
        pageable_baseline=args.pageable_baseline and not args.check,
    )

    show = ["target_placement", "domain", "gamma", "tau", "k_mean", "t_draft_ms", "t_verify_ms",
            "itl_eff_ms", "t_base_ms", "speedup", "prompts_matching_greedy"]
    if "speedup_vs_pageable" in summary.columns:
        show += ["pageable_itl_ms", "speedup_vs_pageable"]
    print("\n" + summary[show].to_string(index=False))

    total = len(args.domains) * args.num_prompts * len(args.gammas)
    print(f"\nCorrectness: {total - len(mismatches)}/{total} (domain, gamma, prompt) runs equal plain greedy.")
    for mm in mismatches:
        print(f"  MISMATCH {mm}")

    if args.check:
        # A batched (gamma + 1)-position FP16 pass can round differently from one-token greedy and flip
        # a near-tie argmax. Those are flagged as suspected_fp16_tie and are not engine bugs; a real cache
        # or acceptance bug shows up as a mismatch with a large top1-top2 gap and still fails the check.
        real = [m for m in mismatches if not m.get("suspected_fp16_tie")]
        if mismatches and not real:
            print(f"({len(mismatches)} mismatch(es) are suspected FP16 ties, not engine bugs)")
        print("PASSED" if not real else f"FAILED: {len(real)} mismatch(es) that are not FP16 ties, see above.")
        sys.exit(1 if real else 0)

    suffix = (f"_frac{round(args.gpu_fraction * 100):03d}" + ("_pinned" if args.pinned else "")
              + (f"_{args.tag}" if args.tag else ""))
    name = f"speculative_sweep_{args.scale}{suffix}"
    res = get_project_root() / "results"
    res.mkdir(parents=True, exist_ok=True)
    summary.to_csv(res / f"{name}.csv", index=False)
    rounds.to_csv(res / f"speculative_rounds_{args.scale}{suffix}.csv", index=False)
    (res / f"speculative_mismatches_{args.scale}{suffix}.json").write_text(json.dumps(mismatches, indent=2))
    print(f"[results] Wrote {name}.csv, speculative_rounds_{args.scale}{suffix}.csv, "
          f"speculative_mismatches_{args.scale}{suffix}.json")
    save_run_metadata(name, vars(args))

    if args.cpu_baseline:
        # Needs host RAM for the whole model, so it runs only after the results above are saved:
        # if it is killed for memory, the offloaded results survive (just without the CPU columns).
        summary = add_cpu_baseline(summary, args.scale, args.domains, args.num_prompts, args.max_new_tokens,
                                   stop_at_eos=not args.ignore_eos, tie_margin=args.tie_margin)
        summary.to_csv(res / f"{name}.csv", index=False)
        cols = ["target_placement", "domain", "gamma", "itl_eff_ms", "cpu_itl_ms", "speedup_vs_cpu"]
        print("\n" + summary[cols].to_string(index=False))
        print(f"[results] Added the same-session pure-CPU baseline to {name}.csv")


if __name__ == "__main__":
    main()
