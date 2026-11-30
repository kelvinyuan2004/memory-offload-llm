from typing import Dict
import torch
from transformers import AutoModelForCausalLM
from src.hardware import detect_hardware

MODEL_CONFIGS: Dict[str, dict] = {
    "proxy": {
        "target_id": "facebook/opt-1.3b",
        "draft_id": "facebook/opt-125m",
        "num_layers": 24,
        "hidden_size": 2048,
        "vocab_size": 50272,
        "layer_fp16_mb": 100.66,   # 12 * 2048^2 * 2 bytes / 1e6
        "non_layer_fp16_mb": 210.0,
    },
    "full": {
        "target_id": "facebook/opt-6.7b",
        "draft_id": "facebook/opt-125m",
        "num_layers": 32,
        "hidden_size": 4096,
        "vocab_size": 50272,
        "layer_fp16_mb": 402.65,   # 12 * 4096^2 * 2 bytes / 1e6
        "non_layer_fp16_mb": 830.0,
    },
    "large": {
        "target_id": "facebook/opt-13b",
        "draft_id": "facebook/opt-125m",
        "num_layers": 40,
        "hidden_size": 5120,
        "vocab_size": 50272,
        "layer_fp16_mb": 629.15,   # 12 * 5120^2 * 2 bytes / 1e6
        "non_layer_fp16_mb": 1050.0,
    },
}


def _from_pretrained_cached(model_id: str, **kwargs):
    """Loads from local HuggingFace disk cache first; falls back to Hub only if missing."""
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, **kwargs)
    except OSError:
        return AutoModelForCausalLM.from_pretrained(model_id, local_files_only=False, **kwargs)


def resolve_safe_gpu_layers(scale: str, gpu_fraction: float, enforce_vram_cap: bool = True) -> int:
    """
    Computes target GPU decoder layer count and clamps to safe physical VRAM capacity
    so smaller GPUs never trigger silent OS shared-memory driver paging.
    """
    assert 0.0 <= gpu_fraction <= 1.0, "gpu_fraction must be in [0.0, 1.0]"
    cfg = MODEL_CONFIGS[scale]
    hw = detect_hardware()

    if not hw.has_cuda or gpu_fraction == 0.0:
        return 0

    requested_layers = int(round(gpu_fraction * cfg["num_layers"]))
    if not enforce_vram_cap:
        return requested_layers

    # Reserve non-decoder footprint (embeddings + lm_head + single streamed layer workspace)
    available_for_layers_mb = max(0.0, hw.safe_vram_budget_mb - cfg["non_layer_fp16_mb"])
    max_safe_layers = min(cfg["num_layers"], int(available_for_layers_mb // cfg["layer_fp16_mb"]))

    if requested_layers > max_safe_layers:
        print(
            f"  [VRAM Guard] Clamping requested {requested_layers}/{cfg['num_layers']} GPU layers "
            f"to {max_safe_layers}/{cfg['num_layers']} to stay within {hw.safe_vram_budget_mb:.0f} MB "
            f"safe budget on {hw.device_name}."
        )
        return max_safe_layers
    return requested_layers


def build_opt_device_map(num_gpu_layers: int, total_layers: int, gpu_device: str = "cuda:0") -> dict:
    """Deterministically maps layers [0, num_gpu_layers) to GPU and remaining layers to CPU RAM."""
    if num_gpu_layers <= 0:
        return {"": "cpu"}
    if num_gpu_layers >= total_layers:
        return {"": gpu_device}

    device_map = {
        "model.decoder.embed_tokens": gpu_device,
        "model.decoder.embed_positions": gpu_device,
        "model.decoder.final_layer_norm": gpu_device,
        "lm_head": gpu_device,
    }
    for idx in range(total_layers):
        device_map[f"model.decoder.layers.{idx}"] = (
            gpu_device if idx < num_gpu_layers else "cpu"
        )
    return device_map


def load_target_model(
    scale: str = "proxy",
    gpu_fraction: float = 0.5,
    dtype: torch.dtype = torch.float16,
    enforce_vram_cap: bool = True,
    cpu_dtype: torch.dtype | None = None,
    pin_offloaded: bool = False,
):
    """Loads the Target OPT model with a deterministic, hardware-safe GPU/CPU layer split.

    cpu_dtype: optional dtype override used ONLY for the pure-CPU baseline (gpu_fraction=0),
    e.g. torch.float32, because the i9-12900K has no native FP16 arithmetic.
    pin_offloaded: E2. Moves the CPU-side weights of offloaded layers into pinned (page-locked)
    host memory, so accelerate's per-forward host-to-GPU copies use the direct DMA path. Raises if
    less than 90% of the expected offloaded bytes could be pinned. No effect when nothing is offloaded.
    """
    assert scale in MODEL_CONFIGS, f"Scale must be one of {list(MODEL_CONFIGS.keys())}"
    cfg = MODEL_CONFIGS[scale]
    hw = detect_hardware()

    num_gpu_layers = resolve_safe_gpu_layers(scale, gpu_fraction, enforce_vram_cap=enforce_vram_cap)
    device_map = build_opt_device_map(num_gpu_layers, cfg["num_layers"], gpu_device=hw.device_str)
    if num_gpu_layers == 0 and cpu_dtype is not None:
        dtype = cpu_dtype

    model = _from_pretrained_cached(
        cfg["target_id"],
        dtype=dtype,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )
    model.eval()
    _assert_dtype(model, dtype)

    model._pinned_offload_mb = 0.0
    if pin_offloaded:
        cpu_layers = cfg["num_layers"] - num_gpu_layers
        if num_gpu_layers == 0 or cpu_layers == 0:
            print("  [Pinned] Nothing is offloaded at this residency; pin_offloaded has no effect.")
        else:
            from src.pinning import pin_offloaded_weights
            stats = pin_offloaded_weights(model)
            expected_mb = cpu_layers * cfg["layer_fp16_mb"]
            if stats["pinned_mb"] < 0.9 * expected_mb:
                raise RuntimeError(
                    f"Pinned only {stats['pinned_mb']:.0f} MB of the expected {expected_mb:.0f} MB "
                    f"of offloaded weights ({cpu_layers} layers); refusing to report this as a pinned run."
                )
            model._pinned_offload_mb = stats["pinned_mb"]
            print(f"  [Pinned] {stats['pinned_mb']:.0f} MB of offloaded weights ({cpu_layers} layers) "
                  f"now in page-locked host memory ({stats['tensors_pinned']} tensors).")
    return model


def _assert_dtype(model, expected: torch.dtype) -> None:
    """Guards against older transformers versions silently ignoring `dtype=` and loading FP32."""
    found = {p.dtype for p in model.parameters() if p.is_floating_point()}
    assert found == {expected}, f"Expected all parameters in {expected}, found {found}"


def load_draft_model(
    scale: str = "proxy",
    device: str | None = None,
    dtype: torch.dtype = torch.float16,
):
    """Loads the small Draft OPT model pinned in target device memory."""
    assert scale in MODEL_CONFIGS, f"Scale must be one of {list(MODEL_CONFIGS.keys())}"
    cfg = MODEL_CONFIGS[scale]
    target_device = device if device is not None else detect_hardware().device_str

    draft = _from_pretrained_cached(
        cfg["draft_id"],
        dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(target_device)
    draft.eval()
    _assert_dtype(draft, dtype)
    return draft


def get_model_input_device(model) -> str:
    """Inspects ground-truth embedding parameter residency to determine where input_ids belong."""
    embed_device = next(model.model.decoder.embed_tokens.parameters()).device
    return str(embed_device)


def get_offload_summary(model, scale: str = "proxy") -> dict:
    """
    Queries ground-truth PyTorch parameter devices across all decoder layers
    (ignoring accelerate's internal meta-device placeholders on offloaded CPU hooks).
    """
    cfg = MODEL_CONFIGS[scale]
    total_layers = cfg["num_layers"]
    gpu_layers = 0

    for layer in model.model.decoder.layers:
        param_dev = next(layer.parameters()).device
        if param_dev.type == "cuda":
            gpu_layers += 1

    cpu_layers = total_layers - gpu_layers
    layer_mb = cfg["layer_fp16_mb"]
    return {
        "scale": scale,
        "target_id": cfg["target_id"],
        "total_layers": total_layers,
        "gpu_layers": gpu_layers,
        "cpu_layers": cpu_layers,
        "actual_gpu_fraction": round(gpu_layers / total_layers, 4),
        "gpu_layer_mb": round(gpu_layers * layer_mb, 2),
        "pcie_spill_mb_per_step": round(cpu_layers * layer_mb, 2),
    }