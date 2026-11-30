"""Tests for E2's pinned offload: src/pinning.py and load_target_model(pin_offloaded=True).

  * test_finds_and_pins_offloaded_weights, test_nothing_offloaded_raises: CPU only, no torch needed.
    Stand-in objects shaped like accelerate's hooks (PrefixedDataset -> OffloadedWeightsLoader ->
    state dict) check that every offloaded CPU weight is found once and replaced in place.
  * test_pinned_matches_pageable_on_gpu: needs a CUDA GPU and the proxy model (skipped otherwise).
    Loads OPT-1.3B at 50% residency, pageable then pinned, and requires identical greedy tokens.
    Fails if pinning raises (for example WSL2's pinned-memory limit). The ms/token it prints is a
    sanity check only; E2's numbers come from run_offload_sweep.py --host-memory pageable pinned.

    python tests/test_pinned_offload.py        (or: pytest tests/)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.pinning import find_offloaded_weight_dicts, pin_offloaded_weights  # noqa: E402


# ---- stand-ins for torch tensors and accelerate's hook objects ----
class _Device:
    def __init__(self, kind):
        self.type = kind


class _Tensor:
    def __init__(self, numel, device="cpu", pinned=False):
        self._numel, self.device, self._pinned = numel, _Device(device), pinned

    def numel(self):
        return self._numel

    def element_size(self):
        return 2

    def is_pinned(self):
        return self._pinned

    def pin_memory(self):
        return _Tensor(self._numel, "cpu", pinned=True)


class OffloadedWeightsLoader:
    def __init__(self, state_dict):
        self.state_dict = state_dict


class PrefixedDataset:
    def __init__(self, dataset, prefix):
        self.dataset, self.prefix = dataset, prefix


class AlignDevicesHook:
    def __init__(self, offload, weights_map):
        self.offload, self.weights_map = offload, weights_map


class SequentialHook:
    def __init__(self, *hooks):
        self.hooks = list(hooks)


class _Module:
    def __init__(self, hook=None, children=()):
        self._children = list(children)
        if hook is not None:
            self._hf_hook = hook

    def modules(self):
        yield self
        for child in self._children:
            yield from child.modules()


def _toy_model():
    """One GPU layer (non-offloading hook) and two offloaded layers sharing one weights loader."""
    sd = {"layers.1.w": _Tensor(1000), "layers.1.b": _Tensor(10),
          "layers.2.w": _Tensor(1000), "layers.2.b": _Tensor(10, pinned=True)}
    loader = OffloadedWeightsLoader(sd)
    gpu_layer = _Module(AlignDevicesHook(False, None))
    off_1 = _Module(AlignDevicesHook(True, PrefixedDataset(loader, "layers.1.")))
    off_2 = _Module(SequentialHook(AlignDevicesHook(True, PrefixedDataset(PrefixedDataset(loader, "layers."), "2."))))
    return _Module(children=[gpu_layer, off_1, off_2]), sd


def test_finds_and_pins_offloaded_weights():
    model, sd = _toy_model()
    assert len(find_offloaded_weight_dicts(model)) == 1, "the shared loader must be found exactly once"
    stats = pin_offloaded_weights(model)
    assert stats["tensors_pinned"] == 3 and stats["already_pinned"] == 1, stats
    assert stats["pinned_mb"] == round(2020 * 2 / 1e6, 2), stats
    assert all(t.is_pinned() for t in sd.values()), "entries must be replaced in the loader's own dict"


def test_nothing_offloaded_raises():
    model = _Module(children=[_Module(AlignDevicesHook(False, None))])
    try:
        pin_offloaded_weights(model)
    except RuntimeError:
        return
    raise AssertionError("pin_offloaded_weights must raise when it finds nothing to pin")


def test_pinned_matches_pageable_on_gpu():
    import torch
    if not torch.cuda.is_available():
        print("SKIP test_pinned_matches_pageable_on_gpu: no CUDA GPU")
        return
    from src.dataset import load_eval_prompts
    from src.hardware import cleanup_memory, set_deterministic_env
    from src.models import load_target_model
    from src.speculative import greedy_generate

    set_deterministic_env()
    prompt = load_eval_prompts(domain="wikitext", num_prompts=1)[0]
    results = {}
    for pinned in (False, True):
        model = load_target_model(scale="proxy", gpu_fraction=0.5, pin_offloaded=pinned)
        if pinned:
            assert model._pinned_offload_mb > 0, "nothing was pinned"
        greedy_generate(model, prompt, max_new_tokens=3)                      # untimed warm-up
        results[pinned] = greedy_generate(model, prompt, max_new_tokens=24)
        del model
        cleanup_memory()

    per_tok = {k: r.decode_ms / max(r.decode_steps, 1) for k, r in results.items()}
    print(f"  proxy, 50% residency: pageable {per_tok[False]:.1f} ms/tok, pinned {per_tok[True]:.1f} ms/tok "
          f"({per_tok[False] / per_tok[True]:.2f}x, sanity check only)")
    assert results[True].tokens == results[False].tokens, "pinned and pageable outputs differ"


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"All {len(tests)} tests passed.")
