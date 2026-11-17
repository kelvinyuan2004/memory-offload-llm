import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_CONFIGS = {
    "proxy": {
        "target_id": "facebook/opt-1.3b",
        "draft_id": "facebook/opt-125m",
        "num_layers": 24,
        "hidden_size": 2048,
        "layer_fp16_mb": 100.66,   # 12 * 2048^2 * 2 bytes / 1e6
        "max_fp16_gpu_layers_12gb": 24,
    },
    "full": {
        "target_id": "facebook/opt-6.7b",
        "draft_id": "facebook/opt-125m",
        "num_layers": 32,
        "hidden_size": 4096,
        "layer_fp16_mb": 402.65,   # 12 * 4096^2 * 2 bytes / 1e6
        "max_fp16_gpu_layers_12gb": 24,
    },
}


def _from_pretrained_cached(model_id: str, **kwargs):
    """Loads strictly from local HF disk cache if available; falls back to Hub only if missing."""
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, **kwargs)
    except OSError:
        return AutoModelForCausalLM.from_pretrained(model_id, local_files_only=False, **kwargs)


def build_opt_device_map(gpu_fraction: float, total_layers: int) -> dict:
    """
    Deterministically assigns exactly round(gpu_fraction * total_layers) decoder
    layers to cuda:0 and the remaining layers to CPU RAM for weight-streaming offload.
    """
    assert 0.0 <= gpu_fraction <= 1.0, "gpu_fraction must be between 0.0 and 1.0"
    num_gpu_layers = int(round(gpu_fraction * total_layers))

    if num_gpu_layers == 0:
        return {"": "cpu"}

    device_map = {
        "model.decoder.embed_tokens": "cuda:0",
        "model.decoder.embed_positions": "cuda:0",
        "model.decoder.final_layer_norm": "cuda:0",
        "lm_head": "cuda:0",
    }
    for i in range(total_layers):
        device_map[f"model.decoder.layers.{i}"] = (
            "cuda:0" if i < num_gpu_layers else "cpu"
        )
    return device_map


def load_target_model(
    scale: str = "proxy",
    gpu_fraction: float = 0.5,
    dtype: torch.dtype = torch.float16,
):
    """Loads the Target OPT model with a deterministic GPU/CPU layer split."""
    assert scale in MODEL_CONFIGS, f"Scale must be one of {list(MODEL_CONFIGS.keys())}"
    cfg = MODEL_CONFIGS[scale]
    device_map = build_opt_device_map(gpu_fraction, cfg["num_layers"])

    model = _from_pretrained_cached(
        cfg["target_id"],
        dtype=dtype,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )
    model.eval()
    return model


def load_draft_model(
    scale: str = "proxy",
    device: str = "cuda:0",
    dtype: torch.dtype = torch.float16,
):
    """Loads the small Draft OPT model pinned 100% in GPU VRAM."""
    assert scale in MODEL_CONFIGS, f"Scale must be one of {list(MODEL_CONFIGS.keys())}"
    cfg = MODEL_CONFIGS[scale]

    draft = _from_pretrained_cached(
        cfg["draft_id"],
        dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    draft.eval()
    return draft


def get_offload_summary(model, scale: str = "proxy") -> dict:
    """Inspects hf_device_map to return exact layer counts and PCIe transfer volume per step."""
    cfg = MODEL_CONFIGS[scale]
    hf_map = getattr(model, "hf_device_map", {"": "cpu"})

    if "" in hf_map and hf_map[""] == "cpu":
        gpu_layers = 0
        cpu_layers = cfg["num_layers"]
    else:
        gpu_layers = sum(
            1 for k, v in hf_map.items()
            if k.startswith("model.decoder.layers.") and str(v) in ["0", "cuda:0"]
        )
        cpu_layers = cfg["num_layers"] - gpu_layers

    layer_mb = cfg["layer_fp16_mb"]
    return {
        "scale": scale,
        "target_id": cfg["target_id"],
        "total_layers": cfg["num_layers"],
        "gpu_layers": gpu_layers,
        "cpu_layers": cpu_layers,
        "gpu_layer_mb": round(gpu_layers * layer_mb, 2),
        "pcie_spill_mb_per_step": round(cpu_layers * layer_mb, 2),
    }