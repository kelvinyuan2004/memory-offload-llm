"""E2: pin the host-side weights of decoder layers that accelerate offloads to the CPU.

With a device_map that puts some decoder layers on "cpu", accelerate keeps those layers' weights in
a CPU state dict (its "weights map") and copies each tensor to the GPU in a pre-forward hook on every
forward pass. Those CPU tensors are ordinary pageable memory, so every copy goes through the driver's
bounce buffer (the ~9 GB/s path). Replacing them with page-locked (pinned) copies lets the DMA engine
read them directly (the ~20 GB/s path in the mixed-precision microbenchmark). The values, and so the
model's outputs, do not change; tests/test_pinned_offload.py checks that on the real model.

This module only walks accelerate's hook objects and never imports torch or accelerate itself, so
its search logic is easy to test and fails loudly (instead of silently pinning nothing) if a future
accelerate version stores offloaded weights differently.
"""
from __future__ import annotations

from typing import Dict, List, Optional


def _hooks_of(module) -> List[object]:
    """accelerate attaches one hook as module._hf_hook; a SequentialHook keeps several in .hooks."""
    hook = getattr(module, "_hf_hook", None)
    if hook is None:
        return []
    inner = getattr(hook, "hooks", None)
    return list(inner) if inner is not None else [hook]


def _tensor_dict_of(weights_map) -> Optional[dict]:
    """Unwraps PrefixedDataset(.dataset) -> OffloadedWeightsLoader(.state_dict) -> the in-memory dict."""
    wm = weights_map
    for _ in range(8):
        if wm is None:
            return None
        if isinstance(wm, dict):
            return wm
        sd = getattr(wm, "state_dict", None)
        if isinstance(sd, dict):
            return sd
        wm = getattr(wm, "dataset", None)
    return None


def find_offloaded_weight_dicts(model) -> List[dict]:
    """Every distinct CPU weight dict behind an offloading accelerate hook (normally exactly one)."""
    seen, dicts = set(), []
    for module in model.modules():
        for hook in _hooks_of(module):
            if not getattr(hook, "offload", False):
                continue
            d = _tensor_dict_of(getattr(hook, "weights_map", None))
            if d is not None and id(d) not in seen:
                seen.add(id(d))
                dicts.append(d)
    return dicts


def pin_offloaded_weights(model) -> Dict[str, float]:
    """Replaces every pageable CPU tensor in accelerate's offload weights map(s) with a pinned copy.

    Returns {"tensors_pinned", "already_pinned", "pinned_mb"} (MB = 1e6 bytes, like layer_fp16_mb).
    Raises RuntimeError if no offloaded CPU weights were found. torch raises its own error if the
    OS refuses to page-lock that much memory (WSL2 limits pinned memory).
    """
    pinned = already = 0
    nbytes = 0
    for d in find_offloaded_weight_dicts(model):
        for key in list(d.keys()):
            t = d[key]
            if getattr(getattr(t, "device", None), "type", None) != "cpu" or not hasattr(t, "pin_memory"):
                continue
            if t.is_pinned():
                already += 1
            else:
                d[key] = t.pin_memory()
                pinned += 1
            nbytes += t.numel() * t.element_size()
    if nbytes == 0:
        raise RuntimeError(
            "pin_offloaded_weights: found no CPU-offloaded weights behind accelerate hooks. "
            "Either nothing is offloaded at this residency, or this accelerate version stores "
            "offloaded weights differently (look at type(model.model.decoder.layers[-1]._hf_hook))."
        )
    return {"tensors_pinned": pinned, "already_pinned": already, "pinned_mb": round(nbytes / 1e6, 2)}
