import os
import gc
import sys
import argparse
import importlib.util

# Enable fast Rust-based parallel downloads automatically if hf_transfer is installed
if importlib.util.find_spec("hf_transfer") is not None:
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models import (
    MODEL_CONFIGS,
    load_target_model,
    load_draft_model,
    get_offload_summary,
)

# Only download PyTorch weights and tokenizer configs (skip TensorFlow .h5 and Flax .msgpack)
PYTORCH_ALLOW_PATTERNS = [
    "*.json",
    "*.bin",
    "*.safetensors",
    "*.txt",
    "*.model",
]


def build_prompt_datasets(
    tokenizer,
    data_dir: str = "data",
    num_per_domain: int = 10,
    seq_len: int = 128,
    force_rebuild: bool = False,
):
    os.makedirs(data_dir, exist_ok=True)
    default_path = os.path.join(data_dir, "eval_prompts_128.pt")
    domain_path = os.path.join(data_dir, "eval_prompts_by_domain.pt")

    if os.path.exists(default_path) and os.path.exists(domain_path) and not force_rebuild:
        existing = torch.load(default_path, weights_only=True)
        print(
            f"[1/3] Found existing prompt datasets at {default_path} "
            f"(shape={tuple(existing.shape)}). Skipping rebuild."
        )
        return

    print(f"[1/3] Building deterministic prompt datasets (seq_len={seq_len})...")

    # 1. Unstructured Open-Ended Text (Salesforce/wikitext)
    wiki_tensors = []
    try:
        ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        for row in ds_wiki:
            text = row["text"].strip()
            if len(text.split()) > 150:
                toks = tokenizer(
                    text, return_tensors="pt", truncation=True, max_length=seq_len
                ).input_ids
                if toks.shape[1] == seq_len:
                    wiki_tensors.append(toks)
                if len(wiki_tensors) == num_per_domain:
                    break
    except Exception as e:
        print(f"      [Notice] Hub dataset fetch skipped ({e}); using local fallback prose.")
        fallback_prose = (
            "In computer architecture, the memory hierarchy separates computer storage into a "
            "hierarchy based on response time. Since response time, complexity, and capacity "
            "are related, the levels may also be distinguished by their performance and "
            "controlling technologies. High-performance computing systems rely on maximizing "
            "data locality within high-bandwidth memory while minimizing synchronous transfers "
            "across peripheral component interconnects during iterative numerical execution. "
        ) * 5
        wiki_tensors = [
            tokenizer(
                fallback_prose, return_tensors="pt", truncation=True, max_length=seq_len
            ).input_ids
            for _ in range(num_per_domain)
        ]

    wiki_batch = torch.cat(wiki_tensors, dim=0)  # Shape: [10, 128]

    # 2. Structured Technical / Code-Like Text (for high-acceptance speculative testing)
    structured_samples = [
        (
            "def matrix_multiply_block(A, B, block_size=32):\n"
            "    M, K = A.shape\n"
            "    K2, N = B.shape\n"
            "    assert K == K2\n"
            "    C = [[0.0 for _ in range(N)] for _ in range(M)]\n"
            "    for i in range(0, M, block_size):\n"
            "        for j in range(0, N, block_size):\n"
            "            for k in range(0, K, block_size):\n"
            "                for ii in range(i, min(i + block_size, M)):\n"
            "                    for jj in range(j, min(j + block_size, N)):\n"
            "                        acc = C[ii][jj]\n"
            "                        for kk in range(k, min(k + block_size, K)):\n"
            "                            acc += A[ii][kk] * B[kk][jj]\n"
            "                        C[ii][jj] = acc\n"
            "    return C\n"
        ) * 3
        for _ in range(num_per_domain)
    ]
    struct_tensors = [
        tokenizer(
            s, return_tensors="pt", truncation=True, max_length=seq_len
        ).input_ids
        for s in structured_samples
    ]
    struct_batch = torch.cat(struct_tensors, dim=0)  # Shape: [10, 128]

    torch.save(wiki_batch, default_path)
    torch.save({"wikitext": wiki_batch, "structured": struct_batch}, domain_path)

    print(f"      Saved {tuple(wiki_batch.shape)} default tensor to {default_path}")
    print(f"      Saved domain-split tensors (wikitext & structured) to {domain_path}")


def prefetch_model_repo(repo_id: str):
    """Checks local disk cache first; only connects to HF Hub if files are missing."""
    try:
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=PYTORCH_ALLOW_PATTERNS,
            local_files_only=True,
        )
        print(f"      -> Found {repo_id} in local cache. Skipping network check.")
    except Exception:
        print(f"      -> Downloading {repo_id} (PyTorch checkpoints only)...")
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=PYTORCH_ALLOW_PATTERNS,
            local_files_only=False,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Download models, build deterministic prompts, and run setup verification."
    )
    parser.add_argument(
        "--scale",
        choices=["proxy", "full"],
        default="proxy",
        help="'proxy' uses OPT-1.3B (~2.6GB); 'full' uses OPT-6.7B (~13.4GB).",
    )
    parser.add_argument(
        "--rebuild-prompts",
        action="store_true",
        help="Force rebuilding the prompt dataset tensors even if they already exist.",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Only download datasets and model checkpoints without loading into GPU/CPU memory.",
    )
    args = parser.parse_args()

    cfg = MODEL_CONFIGS[args.scale]
    fast_dl = os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") == "1"
    print(
        f"=== Setting up environment for scale='{args.scale}' "
        f"({cfg['target_id']} + {cfg['draft_id']}) | hf_transfer={fast_dl} ==="
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg["target_id"])
    build_prompt_datasets(
        tokenizer,
        data_dir="data",
        num_per_domain=10,
        seq_len=128,
        force_rebuild=args.rebuild_prompts,
    )

    print(
        f"[2/3] Pre-fetching Draft ({cfg['draft_id']}) and "
        f"Target ({cfg['target_id']}) checkpoints..."
    )
    prefetch_model_repo(cfg["draft_id"])
    prefetch_model_repo(cfg["target_id"])

    if args.download_only:
        print("[3/3] --download-only specified. All checkpoints cached successfully!")
        return

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gpu_frac = 0.5 if torch.cuda.is_available() else 0.0
    print(f"[3/3] Running hardware setup verification on {device} (gpu_fraction={gpu_frac})...")

    prompts = torch.load("data/eval_prompts_128.pt", weights_only=True)
    sample_input = prompts[:1].to(device)

    # 1. Verify Draft Model first, then free memory before loading 13.4GB Target Model
    draft = load_draft_model(scale=args.scale, device=device)
    with torch.no_grad():
        draft_out = draft(sample_input)
    draft_shape = tuple(draft_out.logits.shape)
    del draft, draft_out
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Verify Target Model with 50% GPU / 50% CPU deterministic offload
    target = load_target_model(scale=args.scale, gpu_fraction=gpu_frac)
    summary = get_offload_summary(target, scale=args.scale)
    print(
        f"      Offload Summary -> GPU Layers: {summary['gpu_layers']}/{summary['total_layers']} "
        f"({summary['gpu_layer_mb']} MB) | CPU Layers: {summary['cpu_layers']}/{summary['total_layers']} "
        f"(PCIe Spill: {summary['pcie_spill_mb_per_step']} MB/step)"
    )

    with torch.no_grad():
        target_out = target(sample_input)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    print(
        f"      Setup verification PASSED! Target logits: {tuple(target_out.logits.shape)}, "
        f"Draft logits: {draft_shape}"
    )


if __name__ == "__main__":
    main()