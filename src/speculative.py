"""Module B: greedy speculative decoding on an offloaded target model.

A small draft model (fully on the GPU) proposes `gamma` tokens; the offloaded target checks all
of them in ONE forward pass over gamma + 1 positions, so one PCIe weight transfer can yield
several tokens. Output must equal plain greedy decoding of the target, token for token.

Cache invariant (kept after every round, for both models):
    the KV cache holds every committed token EXCEPT the newest one,
    which is the next round's input.
`seq` below always holds prompt + committed tokens, so the invariant is
    cache_len == len(seq) - 1   for the target, and   <= len(seq) - 1   for the draft
(the draft may lag by one token after a fully accepted round; the missing tokens are fed
to it at the start of the next draft phase).

Timing: every phase is bracketed with sync_timer(). Prefill (target and draft) is timed
separately and excluded from per-token decode numbers for both greedy and speculative runs.
"""
from __future__ import annotations

import inspect
import math
import statistics
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from src.hardware import sync_timer
from src.models import get_model_input_device

Top2 = Tuple[int, float, int, float]  # (top1 token, top1 logit, top2 token, top2 logit)


# --------------------------------------------------------------------------------------
# Data records
# --------------------------------------------------------------------------------------
@dataclass
class RoundRecord:
    k: int                 # accepted draft tokens this round, 0..gamma
    t_draft_ms: float      # draft phase: catch-up feed + gamma single-token draft passes
    t_verify_ms: float     # target forward over gamma + 1 positions + argmax
    t_other_ms: float      # accept / commit / KV-cache rollback / logit logging
    useful: int = 0        # of the k + 1 committed tokens, those within max_new_tokens and up to the first
                           # EOS; only these count toward ITL (the final round can overshoot the limit)


@dataclass
class GenerationResult:
    tokens: List[int]                  # new tokens only (prompt excluded)
    top2: List[Top2]                   # target's top-2 logits behind each committed token
    prefill_ms: float                  # target prefill (the first new token comes from here)
    decode_ms: float                   # greedy: all single-token steps; speculative: all rounds
    decode_steps: int                  # greedy: target passes timed; speculative: rounds
    gamma: int = 0                     # 0 = plain greedy
    draft_prefill_ms: float = 0.0
    rounds: List[RoundRecord] = field(default_factory=list)


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def _as_cache(past_key_values):
    """Returns a Cache object that supports crop(); converts legacy tuples on old transformers."""
    if hasattr(past_key_values, "crop"):
        return past_key_values
    if isinstance(past_key_values, tuple):
        from transformers import DynamicCache
        return DynamicCache.from_legacy_cache(past_key_values)
    raise TypeError(f"Unsupported past_key_values type {type(past_key_values)}; need a DynamicCache.")


def _cache_len(cache) -> int:
    return int(cache.get_seq_length())


def _crop(cache, keep: int) -> None:
    """Crops the cache to `keep` tokens. Uses a NEGATIVE count (tokens to remove), which every
    transformers version accepts: <= 5.23 also allowed a positive final length, >= 5.24 does not."""
    remove = _cache_len(cache) - keep
    if remove > 0:
        cache.crop(-remove)


_CACHE_KWARG: Dict[type, str] = {}


def _forward(model, input_ids: torch.Tensor, cache=None):
    """model(input_ids, <cache>, use_cache=True) -> (logits, cache), across transformers versions:
    the cache kwarg/output is `past_key_values` up to 5.23 and `cache` from 5.24 on."""
    kwargs = {"use_cache": True}
    if cache is not None:
        cls = type(model)
        if cls not in _CACHE_KWARG:
            params = inspect.signature(cls.forward).parameters
            _CACHE_KWARG[cls] = "cache" if "cache" in params else "past_key_values"
        kwargs[_CACHE_KWARG[cls]] = cache
    out = model(input_ids=input_ids, **kwargs)
    new_cache = out.get("cache") if out.get("cache") is not None else out.get("past_key_values")
    return out.logits, _as_cache(new_cache)


def _top2_rows(logits: torch.Tensor) -> List[Top2]:
    """logits: [n, vocab] -> top-2 (token, value) per row, as Python floats."""
    vals, idx = torch.topk(logits.float(), 2, dim=-1)
    vals, idx = vals.tolist(), idx.tolist()
    return [(i[0], v[0], i[1], v[1]) for i, v in zip(idx, vals)]


def _model_device(model) -> torch.device:
    return next(model.parameters()).device


def _truncate(tokens: List[int], top2: List[Top2], max_new_tokens: int, eos_token_id: Optional[int]):
    """Cut at max_new_tokens and after the first EOS (inclusive)."""
    tokens, top2 = tokens[:max_new_tokens], top2[:max_new_tokens]
    if eos_token_id is not None and eos_token_id in tokens:
        cut = tokens.index(eos_token_id) + 1
        tokens, top2 = tokens[:cut], top2[:cut]
    return tokens, top2


# --------------------------------------------------------------------------------------
# Plain greedy decoding (the gamma = 0 baseline and the correctness reference)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def greedy_generate(
    target,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 64,
    eos_token_id: Optional[int] = None,
) -> GenerationResult:
    """One target forward pass per token. decode_ms / decode_steps is T_base (ms/token)."""
    dev = get_model_input_device(target)
    prompt = prompt_ids.view(1, -1).to(dev)

    t0 = sync_timer()
    logits, cache = _forward(target, prompt)
    logits = logits[0, -1:]
    tok = int(logits.argmax(dim=-1))
    t1 = sync_timer()

    tokens, top2 = [tok], _top2_rows(logits)

    steps = 0
    t2 = sync_timer()
    while len(tokens) < max_new_tokens and tok != eos_token_id:
        logits, cache = _forward(target, torch.tensor([[tok]], device=dev), cache)
        logits = logits[0, -1:]
        tok = int(logits.argmax(dim=-1))
        tokens.append(tok)
        top2.extend(_top2_rows(logits))
        steps += 1
    t3 = sync_timer()

    return GenerationResult(
        tokens=tokens,
        top2=top2,
        prefill_ms=(t1 - t0) * 1e3,
        decode_ms=(t3 - t2) * 1e3,
        decode_steps=steps,
        gamma=0,
    )


# --------------------------------------------------------------------------------------
# Speculative decoding
# --------------------------------------------------------------------------------------
@torch.no_grad()
def speculative_generate(
    target,
    draft,
    prompt_ids: torch.Tensor,
    gamma: int,
    max_new_tokens: int = 64,
    eos_token_id: Optional[int] = None,
) -> GenerationResult:
    """Greedy speculative decoding. Every round commits k + 1 tokens (k accepted drafts + 1 target token)."""
    assert gamma >= 1, "gamma must be >= 1 (use greedy_generate for gamma = 0)"
    t_dev = get_model_input_device(target)
    d_dev = _model_device(draft)
    prompt = prompt_ids.view(1, -1)
    n_prompt = prompt.shape[1]

    # ---- Target prefill: produces the first new token (same as greedy) ----
    t0 = sync_timer()
    logits, t_cache = _forward(target, prompt.to(t_dev))
    logits = logits[0, -1:]
    first = int(logits.argmax(dim=-1))
    t1 = sync_timer()
    top2 = _top2_rows(logits)

    # ---- Draft prefill on the prompt ----
    t2 = sync_timer()
    _, d_cache = _forward(draft, prompt.to(d_dev))
    t3 = sync_timer()

    seq: List[int] = prompt[0].tolist() + [first]   # prompt + all committed tokens
    t_len = n_prompt                                  # target cache length (== len(seq) - 1)
    d_len = n_prompt                                  # draft cache length  (<= len(seq) - 1)
    rounds: List[RoundRecord] = []
    done = first == eos_token_id or max_new_tokens <= 1

    while not done:
        n = len(seq)
        assert t_len == n - 1 and _cache_len(t_cache) == t_len, (
            f"target cache invariant broken: len={_cache_len(t_cache)}, tracked={t_len}, expected={n - 1}")
        assert d_len <= n - 1 and _cache_len(d_cache) == d_len, (
            f"draft cache invariant broken: len={_cache_len(d_cache)}, tracked={d_len}, max={n - 1}")

        # ---- 1. Draft: feed whatever the draft cache is missing (1 token, or 2 after a full
        #         accept), then generate gamma tokens one at a time. Tokens stay on the GPU. ----
        ts = sync_timer()
        feed = torch.tensor([seq[d_len:]], device=d_dev)
        drafted = []
        for _ in range(gamma):
            dlogits, d_cache = _forward(draft, feed, d_cache)
            feed = dlogits[:, -1:, :].argmax(dim=-1)        # [1, 1]
            drafted.append(feed)
        draft_tokens = torch.cat(drafted, dim=1)            # [1, gamma]
        d_len = n + gamma - 1                                # d_gamma was never fed to the draft
        te = sync_timer()

        # ---- 2. Verify: ONE target pass over [last committed, d1 .. d_gamma] ----
        verify_in = torch.cat(
            [torch.tensor([[seq[-1]]], device=t_dev), draft_tokens.to(t_dev)], dim=1)
        vlogits, t_cache = _forward(target, verify_in, t_cache)
        vlogits = vlogits[0]                                 # [gamma + 1, vocab]
        preds = vlogits.argmax(dim=-1).tolist()              # preds[i] = target's next token after position i
        t_len = n + gamma
        tv = sync_timer()

        # ---- 3. Accept: longest prefix where draft == target argmax ----
        d_list = draft_tokens[0].tolist()
        k = 0
        while k < gamma and d_list[k] == preds[k]:
            k += 1

        # ---- 4. Commit: k accepted drafts + the target's token at position k ----
        seq.extend(d_list[:k] + [preds[k]])
        top2.extend(_top2_rows(vlogits[: k + 1]))
        del vlogits

        # ---- 5. Roll back both caches to len(seq) - 1 ----
        keep = len(seq) - 1                                  # == n + k
        if t_len > keep:
            _crop(t_cache, keep)
            t_len = keep
        if d_len > keep:
            _crop(d_cache, keep)
            d_len = keep
        tc = sync_timer()

        new = seq[n:]
        useful = min(k + 1, max(0, max_new_tokens - (n - n_prompt)))    # n - n_prompt: committed before
        if eos_token_id is not None and eos_token_id in new[:useful]:
            useful = new.index(eos_token_id) + 1
        rounds.append(RoundRecord(
            k=k,
            t_draft_ms=(te - ts) * 1e3,
            t_verify_ms=(tv - te) * 1e3,
            t_other_ms=(tc - tv) * 1e3,
            useful=useful,
        ))

        if len(seq) - n_prompt >= max_new_tokens or (eos_token_id is not None and eos_token_id in new):
            done = True

    tokens, top2 = _truncate(seq[n_prompt:], top2, max_new_tokens, eos_token_id)
    return GenerationResult(
        tokens=tokens,
        top2=top2,
        prefill_ms=(t1 - t0) * 1e3,
        decode_ms=sum(r.t_draft_ms + r.t_verify_ms + r.t_other_ms for r in rounds),
        decode_steps=len(rounds),
        gamma=gamma,
        draft_prefill_ms=(t3 - t2) * 1e3,
        rounds=rounds,
    )


# --------------------------------------------------------------------------------------
# Correctness: speculative vs. greedy
# --------------------------------------------------------------------------------------
def first_mismatch(ref: GenerationResult, spec: GenerationResult, tie_margin: float = 0.1) -> Optional[dict]:
    """Returns None if outputs are identical, else details of the first differing token
    with both runs' top-2 logits (a small top1-top2 margin suggests an FP16 tie flip)."""
    n = min(len(ref.tokens), len(spec.tokens))
    for i in range(n):
        if ref.tokens[i] != spec.tokens[i]:
            r, s = ref.top2[i], spec.top2[i]
            ref_margin, spec_margin = r[1] - r[3], s[1] - s[3]
            return {
                "index": i,
                "reason": "token",
                "greedy_token": ref.tokens[i],
                "spec_token": spec.tokens[i],
                "greedy_top2": list(r),
                "spec_top2": list(s),
                "greedy_margin": round(ref_margin, 5),
                "spec_margin": round(spec_margin, 5),
                "suspected_fp16_tie": bool(
                    {r[0], r[2]} == {s[0], s[2]} and min(ref_margin, spec_margin) < tie_margin),
            }
    if len(ref.tokens) != len(spec.tokens):
        return {"index": n, "reason": "length", "greedy_len": len(ref.tokens), "spec_len": len(spec.tokens)}
    return None


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------
def acceptance_stats(ks: Sequence[int], gamma: int) -> dict:
    """tau = mean(k + 1), measured directly; per-position acceptance
    alpha_i = P(draft token i accepted | tokens 1..i-1 accepted) = #(k >= i) / #(k >= i - 1)."""
    ks = np.asarray(ks, dtype=np.int64)
    if ks.size == 0:
        return {"tau": float("nan"), "k_mean": float("nan"), "k_std": float("nan"), "acc_pos": []}
    acc_pos = []
    for i in range(1, gamma + 1):
        denom = int((ks >= i - 1).sum())
        acc_pos.append(float((ks >= i).sum()) / denom if denom else float("nan"))
    return {
        "tau": float((ks + 1).mean()),
        "k_mean": float(ks.mean()),
        "k_std": float(ks.std(ddof=1)) if ks.size > 1 else 0.0,
        "acc_pos": acc_pos,
    }


def _std(xs: List[float]) -> float:
    xs = [x for x in xs if not math.isnan(x)]
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


# --------------------------------------------------------------------------------------
# Running on loaded models (model-agnostic, also used by the CPU unit test)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def warmup(target, draft, prompt_ids: torch.Tensor, gamma: int) -> None:
    """Untimed: absorbs CUDA context / cuBLAS init and accelerate's first-call hook setup,
    for single-token, gamma+1-token and draft shapes."""
    greedy_generate(target, prompt_ids, max_new_tokens=3)
    if draft is not None:
        speculative_generate(target, draft, prompt_ids, gamma=gamma, max_new_tokens=2 * gamma + 2)
    sync_timer()


def run_on_models(
    target,
    draft,
    prompts_by_domain: Dict[str, torch.Tensor],
    gammas: Iterable[int],
    max_new_tokens: int = 64,
    eos_token_id: Optional[int] = None,
    tie_margin: float = 0.1,
    verbose: bool = True,
) -> dict:
    """For each prompt: greedy reference (= gamma 0 timing), then every gamma, interleaved so
    slow drift (thermals, background load) hits baseline and speculative runs equally.

    Returns {"greedy": {(domain, p): result}, "spec": {(domain, gamma, p): result}, "mismatches": [...]}.
    """
    gammas = list(gammas)
    out = {"greedy": {}, "spec": {}, "mismatches": []}
    for domain, prompts in prompts_by_domain.items():
        for p in range(prompts.shape[0]):
            ref = greedy_generate(target, prompts[p], max_new_tokens, eos_token_id)
            out["greedy"][(domain, p)] = ref
            line = [f"  [{domain} #{p}] greedy {ref.decode_ms / max(ref.decode_steps, 1):.1f} ms/tok"]
            for g in gammas:
                res = speculative_generate(target, draft, prompts[p], g, max_new_tokens, eos_token_id)
                out["spec"][(domain, g, p)] = res
                mm = first_mismatch(ref, res, tie_margin)
                tau = acceptance_stats([r.k for r in res.rounds], g)["tau"]
                line.append(f"g={g}: tau {tau:.2f}{' MISMATCH' if mm else ''}")
                if mm:
                    mm.update({"domain": domain, "gamma": g, "prompt_idx": p})
                    out["mismatches"].append(mm)
            if verbose:
                print(" | ".join(line))
                for mm in out["mismatches"]:
                    if mm["domain"] == domain and mm["prompt_idx"] == p:
                        print(f"      MISMATCH {mm}")
    return out


def summarize(raw: dict, gammas: Iterable[int]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregates run_on_models() output.

    summary: one row per (domain, gamma), gamma = 0 is the same-session greedy baseline.
      ITL_eff = sum(round time) / sum(useful tokens), where useful excludes tokens the last round
                committed past max_new_tokens or after EOS (they are discarded, so they must not count).
                tau = mean(k + 1) stays the raw acceptance statistic, so ITL_eff can exceed round / tau.
      speedup = T_base / ITL_eff
    rounds: one row per speculative round (k and phase timings), for later analysis/figures.
    """
    gammas = list(gammas)
    max_g = max(gammas) if gammas else 0
    domains = sorted({d for d, _ in raw["greedy"]}, key=list(dict.fromkeys(d for d, _ in raw["greedy"])).index)
    rows, round_rows = [], []

    for domain in domains:
        refs = [r for (d, _), r in raw["greedy"].items() if d == domain]
        steps = sum(r.decode_steps for r in refs)
        t_base = sum(r.decode_ms for r in refs) / steps if steps else float("nan")
        t_base_std = _std([r.decode_ms / r.decode_steps for r in refs if r.decode_steps])
        base_row = {
            "domain": domain, "gamma": 0, "num_prompts": len(refs),
            "num_rounds": steps, "tokens_committed": steps, "tokens_discarded": 0,
            "tau": 1.0, "tau_prompt_std": 0.0, "k_mean": 0.0, "k_std": 0.0,
            "t_draft_ms": 0.0, "t_verify_ms": t_base, "t_other_ms": 0.0, "t_round_ms": t_base,
            "itl_eff_ms": t_base, "itl_eff_prompt_std_ms": t_base_std,
            "t_base_ms": t_base, "t_base_std_ms": t_base_std,
            "speedup": 1.0, "tokens_per_sec": 1e3 / t_base if steps else float("nan"),
            "prefill_ms": statistics.mean(r.prefill_ms for r in refs), "draft_prefill_ms": 0.0,
            "prompts_matching_greedy": len(refs),
        }
        base_row.update({f"acc_pos_{i}": float("nan") for i in range(1, max_g + 1)})
        rows.append(base_row)

        for g in gammas:
            results = {p: r for (d, gg, p), r in raw["spec"].items() if d == domain and gg == g}
            all_rounds = [rr for r in results.values() for rr in r.rounds]
            st = acceptance_stats([rr.k for rr in all_rounds], g)
            n_tok = sum(rr.useful for rr in all_rounds)
            n_overshoot = sum(rr.k + 1 for rr in all_rounds) - n_tok
            t_total = sum(rr.t_draft_ms + rr.t_verify_ms + rr.t_other_ms for rr in all_rounds)
            itl_eff = t_total / n_tok if n_tok else float("nan")
            per_prompt_tau = [acceptance_stats([rr.k for rr in r.rounds], g)["tau"] for r in results.values()]
            per_prompt_itl = [
                sum(rr.t_draft_ms + rr.t_verify_ms + rr.t_other_ms for rr in r.rounds) / sum(rr.useful for rr in r.rounds)
                for r in results.values() if r.rounds
            ]
            n_match = sum(
                1 for p in results
                if not any(m["domain"] == domain and m["gamma"] == g and m["prompt_idx"] == p for m in raw["mismatches"])
            )
            mean = lambda attr: statistics.mean(getattr(rr, attr) for rr in all_rounds) if all_rounds else float("nan")
            row = {
                "domain": domain, "gamma": g, "num_prompts": len(results),
                "num_rounds": len(all_rounds), "tokens_committed": n_tok, "tokens_discarded": n_overshoot,
                "tau": st["tau"], "tau_prompt_std": _std(per_prompt_tau),
                "k_mean": st["k_mean"], "k_std": st["k_std"],
                "t_draft_ms": mean("t_draft_ms"), "t_verify_ms": mean("t_verify_ms"),
                "t_other_ms": mean("t_other_ms"),
                "t_round_ms": t_total / len(all_rounds) if all_rounds else float("nan"),
                "itl_eff_ms": itl_eff, "itl_eff_prompt_std_ms": _std(per_prompt_itl),
                "t_base_ms": t_base, "t_base_std_ms": t_base_std,
                "speedup": t_base / itl_eff if n_tok else float("nan"),
                "tokens_per_sec": 1e3 / itl_eff if n_tok else float("nan"),
                "prefill_ms": statistics.mean(r.prefill_ms for r in results.values()),
                "draft_prefill_ms": statistics.mean(r.draft_prefill_ms for r in results.values()),
                "prompts_matching_greedy": n_match,
            }
            row.update({f"acc_pos_{i}": (st["acc_pos"][i - 1] if i <= g else float("nan"))
                        for i in range(1, max_g + 1)})
            rows.append(row)

            for p, r in sorted(results.items()):
                for i, rr in enumerate(r.rounds):
                    round_rows.append({
                        "domain": domain, "gamma": g, "prompt_idx": p, "round_idx": i, "k": rr.k,
                        "useful": rr.useful,
                        "t_draft_ms": rr.t_draft_ms, "t_verify_ms": rr.t_verify_ms, "t_other_ms": rr.t_other_ms,
                    })

    summary = pd.DataFrame(rows)
    float_cols = summary.select_dtypes("float").columns
    summary[float_cols] = summary[float_cols].round(4)
    rounds = pd.DataFrame(round_rows)
    if not rounds.empty:
        rcols = ["t_draft_ms", "t_verify_ms", "t_other_ms"]
        rounds[rcols] = rounds[rcols].round(3)
    return summary, rounds


_META_COLS = ["scale", "target_id", "draft_id", "target_placement", "gpu_fraction", "gpu_layers", "total_layers",
              "pcie_spill_mb_per_step", "max_new_tokens", "host_memory", "pinned_mb"]


def add_cpu_baseline(
    summary: pd.DataFrame,
    scale: str,
    domains: Iterable[str],
    num_prompts: int,
    max_new_tokens: int = 64,
    stop_at_eos: bool = True,
    tie_margin: float = 0.1,
) -> pd.DataFrame:
    """Times plain greedy on the pure-CPU target (whole model in host RAM) on the same prompts, and
    returns `summary` with cpu_itl_ms / speedup_vs_cpu columns plus the CPU rows appended.
    Kept separate from run_speculative_sweep so a caller can save the offloaded results first: this
    step needs host RAM for the entire model and is the one most likely to be killed for memory."""
    from src.dataset import load_eval_prompts
    from src.hardware import cleanup_memory
    from src.models import load_target_model

    prompts = {d: load_eval_prompts(domain=d, num_prompts=num_prompts) for d in domains}
    first = next(iter(prompts.values()))[0]
    cleanup_memory()
    print("=== Same-session pure-CPU greedy baseline (gpu_fraction = 0) ===")
    cpu_target = load_target_model(scale=scale, gpu_fraction=0.0)
    eos = cpu_target.config.eos_token_id if stop_at_eos else None
    warmup(cpu_target, None, first, gamma=1)
    cpu_raw = run_on_models(cpu_target, None, prompts, [], max_new_tokens, eos, tie_margin)
    cpu_summary, _ = summarize(cpu_raw, [])
    del cpu_target
    cleanup_memory()

    summary = summary.copy()
    cpu_itl = dict(zip(cpu_summary["domain"], cpu_summary["t_base_ms"]))
    summary["cpu_itl_ms"] = summary["domain"].map(cpu_itl)
    summary["speedup_vs_cpu"] = (summary["cpu_itl_ms"] / summary["itl_eff_ms"]).round(4)
    meta = {c: summary.iloc[0][c] for c in _META_COLS if c in summary.columns}
    cpu_meta = {**meta, "target_placement": "cpu", "gpu_fraction": 0.0, "gpu_layers": 0,
                "pcie_spill_mb_per_step": 0.0, "host_memory": "n/a", "pinned_mb": 0.0}
    for col, val in reversed(list(cpu_meta.items())):
        cpu_summary.insert(0, col, val)
    cpu_summary["cpu_itl_ms"] = cpu_summary["t_base_ms"]
    cpu_summary["speedup_vs_cpu"] = 1.0
    return pd.concat([summary, cpu_summary], ignore_index=True)


# --------------------------------------------------------------------------------------
# Full sweep with the shared loaders (what scripts/run_speculative.py calls)
# --------------------------------------------------------------------------------------
def run_speculative_sweep(
    scale: str = "proxy",
    gpu_fraction: float = 0.5,
    gammas: Iterable[int] = (1, 2, 4, 8, 16),
    domains: Iterable[str] = ("wikitext", "structured"),
    num_prompts: int = 10,
    max_new_tokens: int = 64,
    stop_at_eos: bool = True,
    cpu_baseline: bool = False,
    tie_margin: float = 0.1,
    pinned: bool = False,
    pageable_baseline: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[dict]]:
    """Loads target (offloaded at gpu_fraction) + draft, runs greedy and speculative decoding on
    every prompt, and returns (summary_df, rounds_df, mismatches). All timings come from this one
    session. With cpu_baseline=True, the offloaded target is then freed and a pure-CPU target is
    timed in the same session, adding cpu_itl_ms and speedup_vs_cpu columns.

    pinned (E5): the target's offloaded weights sit in pinned host memory. pageable_baseline (with
    pinned): afterwards, plain greedy on the usual pageable target is timed in the same session,
    adding pageable_itl_ms and speedup_vs_pageable (the combined pinned + speculative gain)."""
    from src.dataset import load_eval_prompts
    from src.hardware import cleanup_memory, detect_hardware, set_deterministic_env
    from src.models import MODEL_CONFIGS, get_offload_summary, load_draft_model, load_target_model

    set_deterministic_env()
    gammas = list(gammas)
    cfg = MODEL_CONFIGS[scale]
    hw = detect_hardware()
    prompts = {d: load_eval_prompts(domain=d, num_prompts=num_prompts) for d in domains}

    cleanup_memory()
    target = load_target_model(scale=scale, gpu_fraction=gpu_fraction, pin_offloaded=pinned)
    draft = load_draft_model(scale=scale)
    summary_info = get_offload_summary(target, scale=scale)
    eos = target.config.eos_token_id if stop_at_eos else None
    print(f"=== Speculative sweep: {cfg['target_id']} ({summary_info['gpu_layers']}/{summary_info['total_layers']} "
          f"layers on GPU, {summary_info['pcie_spill_mb_per_step']} MB spill/step) + {cfg['draft_id']} "
          f"on {hw.device_name} | gammas={gammas} | {max_new_tokens} new tokens ===")

    first = next(iter(prompts.values()))[0]
    warmup(target, draft, first, gamma=max(gammas) if gammas else 1)
    raw = run_on_models(target, draft, prompts, gammas, max_new_tokens, eos, tie_margin)
    summary, rounds = summarize(raw, gammas)

    placement = ("cpu" if summary_info["gpu_layers"] == 0
                 else "gpu" if summary_info["cpu_layers"] == 0 else "offloaded")
    meta_cols = {
        "scale": scale, "target_id": cfg["target_id"], "draft_id": cfg["draft_id"],
        "target_placement": placement, "gpu_fraction": gpu_fraction,
        "gpu_layers": summary_info["gpu_layers"], "total_layers": summary_info["total_layers"],
        "pcie_spill_mb_per_step": summary_info["pcie_spill_mb_per_step"], "max_new_tokens": max_new_tokens,
        "host_memory": "pinned" if pinned else "pageable",
        "pinned_mb": getattr(target, "_pinned_offload_mb", 0.0),
    }
    for col, val in reversed(list(meta_cols.items())):
        summary.insert(0, col, val)

    if pinned and pageable_baseline:
        del target, draft
        cleanup_memory()
        print("=== Same-session pageable greedy baseline (same residency, weights NOT pinned) ===")
        pg_target = load_target_model(scale=scale, gpu_fraction=gpu_fraction, pin_offloaded=False)
        warmup(pg_target, None, first, gamma=1)
        pg_raw = run_on_models(pg_target, None, prompts, [], max_new_tokens, eos, tie_margin)
        pg_summary, _ = summarize(pg_raw, [])
        del pg_target
        cleanup_memory()
        pg_itl = dict(zip(pg_summary["domain"], pg_summary["t_base_ms"]))
        summary["pageable_itl_ms"] = summary["domain"].map(pg_itl)
        summary["speedup_vs_pageable"] = (summary["pageable_itl_ms"] / summary["itl_eff_ms"]).round(4)
        target = draft = None   # so the cpu_baseline branch below can `del` them safely

    if cpu_baseline:
        del target, draft
        summary = add_cpu_baseline(summary, scale, list(prompts), num_prompts, max_new_tokens, stop_at_eos, tie_margin)

    if not rounds.empty:
        rounds.insert(0, "gpu_fraction", gpu_fraction)
        rounds.insert(0, "scale", scale)
    return summary, rounds, raw["mismatches"]
