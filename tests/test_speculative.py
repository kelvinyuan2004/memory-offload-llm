"""CPU-only logic test for src/speculative.py: no GPU, no downloads, runs in seconds.

Uses tiny randomly initialised OPT models in float64 (so batched vs. one-at-a-time passes cannot
flip an argmax) and checks that speculative output equals plain greedy output token for token in
three regimes:
  * draft == target      -> every draft accepted (k = gamma): exercises the draft catch-up path
  * draft = noisy target -> mixed k: exercises KV-cache rollback
  * unrelated draft      -> mostly k = 0
plus EOS stopping and the per-position acceptance formula.

    python tests/test_speculative.py        (or: pytest tests/)
"""
import copy
import sys
from pathlib import Path

import torch
from transformers import OPTConfig, OPTForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.speculative import acceptance_stats, greedy_generate, run_on_models, speculative_generate, summarize  # noqa: E402

VOCAB, PROMPT_LEN, N_PROMPTS = 96, 24, 4
GAMMAS = [1, 2, 4, 16]


def _tiny_opt(seed: int, layers: int = 2) -> OPTForCausalLM:
    torch.manual_seed(seed)
    cfg = OPTConfig(
        vocab_size=VOCAB, hidden_size=64, word_embed_proj_dim=64, ffn_dim=128,
        num_hidden_layers=layers, num_attention_heads=4, max_position_embeddings=512,
        init_std=0.3, pad_token_id=1, bos_token_id=2, eos_token_id=2,
    )
    cfg._attn_implementation = "eager"
    return OPTForCausalLM(cfg).double().eval()


def _noisy_copy(model, scale: float, seed: int):
    torch.manual_seed(seed)
    noisy = copy.deepcopy(model)
    with torch.no_grad():
        for p in noisy.parameters():
            p.add_(scale * p.std() * torch.randn_like(p))
    return noisy


def _prompts(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(3, VOCAB, (N_PROMPTS, PROMPT_LEN), generator=g)


def _check_regime(target, draft, max_new_tokens=40, eos=None):
    raw = run_on_models(target, draft, {"toy": _prompts(0)}, GAMMAS, max_new_tokens, eos, verbose=False)
    assert not raw["mismatches"], raw["mismatches"]
    for (_, g, _), res in raw["spec"].items():
        assert all(0 <= r.k <= g for r in res.rounds)
        if eos is None:
            assert len(res.tokens) == max_new_tokens
    summary, rounds = summarize(raw, GAMMAS)
    assert (summary["prompts_matching_greedy"] == N_PROMPTS).all()
    return raw, summary


def test_identical_draft_accepts_everything():
    target = _tiny_opt(1)
    raw, summary = _check_regime(target, copy.deepcopy(target))
    for (_, g, _), res in raw["spec"].items():
        # every round but possibly the last is a full accept
        assert all(r.k == g for r in res.rounds[:-1]), [r.k for r in res.rounds]
    assert (summary[summary.gamma > 0]["tau"] > 1).all()


def test_noisy_draft_partial_acceptance():
    target = _tiny_opt(1)
    raw, summary = _check_regime(target, _noisy_copy(target, 0.15, seed=7))
    ks = [r.k for (_, g, _), res in raw["spec"].items() if g >= 4 for r in res.rounds]
    assert 0 < sum(ks) and min(ks) < 4, f"expected mixed acceptance, got {ks}"


def test_unrelated_draft():
    _check_regime(_tiny_opt(1), _tiny_opt(2, layers=1))


def test_eos_stopping_matches_greedy():
    target = _tiny_opt(1)
    draft = _noisy_copy(target, 0.15, seed=7)
    ref = greedy_generate(target, _prompts(0)[0], max_new_tokens=40)
    eos = ref.tokens[len(ref.tokens) // 2]          # a token greedy actually emits mid-sequence
    ref_eos = greedy_generate(target, _prompts(0)[0], max_new_tokens=40, eos_token_id=eos)
    assert ref_eos.tokens[-1] == eos and len(ref_eos.tokens) < 40
    for g in GAMMAS:
        spec = speculative_generate(target, draft, _prompts(0)[0], g, max_new_tokens=40, eos_token_id=eos)
        assert spec.tokens == ref_eos.tokens, (g, spec.tokens, ref_eos.tokens)


def test_useful_tokens_match_output():
    """Only tokens that end up in the output may count toward ITL: the last round can commit past
    max_new_tokens (or past EOS), and those discarded tokens must not inflate the speedup."""
    target = _tiny_opt(1)
    for draft in (copy.deepcopy(target), _noisy_copy(target, 0.15, seed=7)):
        for max_new in (7, 40):
            for g in GAMMAS:
                res = speculative_generate(target, draft, _prompts(0)[0], g, max_new_tokens=max_new)
                assert sum(r.useful for r in res.rounds) == len(res.tokens) - 1, (g, max_new)
    # with EOS mid-sequence
    ref = greedy_generate(target, _prompts(0)[0], max_new_tokens=40)
    eos = ref.tokens[len(ref.tokens) // 2]
    for g in GAMMAS:
        res = speculative_generate(target, copy.deepcopy(target), _prompts(0)[0], g, max_new_tokens=40, eos_token_id=eos)
        assert sum(r.useful for r in res.rounds) == len(res.tokens) - 1, ("eos", g)


def test_acceptance_stats():
    st = acceptance_stats([0, 1, 2, 2], gamma=2)
    assert st["tau"] == 2.25
    # pos 1: 3 of 4 rounds accepted d1; pos 2: of those 3, 2 accepted d2
    assert st["acc_pos"] == [0.75, 2 / 3]


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"All {len(tests)} tests passed.")
