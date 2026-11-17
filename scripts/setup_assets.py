import argparse
import os
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

import torch
from huggingface_hub import snapshot_download
from src.dataset import build_prompt_datasets, load_eval_prompts
from src.hardware import cleanup_memory, detect_hardware
from src.models import MODEL_CONFIGS, get_model_input_device, get_offload_summary, load_draft_model, load_target_model

PYTORCH_PATTERNS = ["*.json", "*.bin", "*.safetensors", "*.txt", "*.model"]


def prefetch_repo(repo_id: str) -> None:
    try:
        snapshot_download(repo_id=repo_id, allow_patterns=PYTORCH_PATTERNS, local_files_only=True)
        print(f"      -> Found {repo_id} in local cache.")
    except Exception:
        print(f"      -> Downloading {repo_id} (PyTorch files only)...")
        snapshot_download(repo_id=repo_id, allow_patterns=PYTORCH_PATTERNS, local_files_only=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-fetch weights, build prompts, and run hardware verification.")
    parser.add_argument("--scale", choices=["proxy", "full"], default="proxy")
    parser.add_argument("--rebuild-prompts", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()

    cfg = MODEL_CONFIGS[args.scale]
    hw = detect_hardware()
    print(f"=== Asset Setup: scale='{args.scale}' on {hw.device_name} ({hw.total_vram_mb:.0f} MB VRAM) ===")

    build_prompt_datasets(cfg["target_id"], force_rebuild=args.rebuild_prompts)
    print("[2/3] Verifying local HuggingFace model caches...")
    prefetch_repo(cfg["draft_id"])
    prefetch_repo(cfg["target_id"])

    if args.download_only:
        return

    print("[3/3] Running hardware smoke test...")
    sample = load_eval_prompts(num_prompts=1)
    draft = load_draft_model(scale=args.scale)
    with torch.no_grad():
        draft_shape = tuple(draft(sample.to(hw.device_str)).logits.shape)
    del draft
    cleanup_memory()

    target = load_target_model(scale=args.scale, gpu_fraction=0.5 if hw.has_cuda else 0.0)
    summary = get_offload_summary(target, scale=args.scale)
    with torch.no_grad():
        target_shape = tuple(target(sample.to(get_model_input_device(target))).logits.shape)

    print(f"      Split: {summary['gpu_layers']}/{summary['total_layers']} GPU layers | Spill: {summary['pcie_spill_mb_per_step']} MB/step")
    print(f"      PASSED! Target logits: {target_shape}, Draft logits: {draft_shape}")


if __name__ == "__main__":
    main()