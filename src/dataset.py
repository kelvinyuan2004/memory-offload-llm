from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from src.hardware import get_project_root


def build_prompt_datasets(
    tokenizer_id: str,
    data_dir: str | Path | None = None,
    num_per_domain: int = 10,
    seq_len: int = 128,
    force_rebuild: bool = False,
) -> Path:
    target_dir = Path(data_dir) if data_dir is not None else (get_project_root() / "data")
    target_dir.mkdir(parents=True, exist_ok=True)

    default_path = target_dir / "eval_prompts_128.pt"
    domain_path = target_dir / "eval_prompts_by_domain.pt"

    if default_path.exists() and domain_path.exists() and not force_rebuild:
        existing = torch.load(default_path, weights_only=True)
        print(f"[1/3] Found existing prompt datasets at {default_path} (shape={tuple(existing.shape)}).")
        return default_path

    print(f"[1/3] Building deterministic prompt datasets (seq_len={seq_len})...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, local_files_only=True)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, local_files_only=False)

    wiki_tensors = []
    try:
        ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        for row in ds_wiki:
            text = row["text"].strip()
            if len(text.split()) > 150:
                toks = tokenizer(text, return_tensors="pt", truncation=True, max_length=seq_len).input_ids
                if toks.shape[1] == seq_len:
                    wiki_tensors.append(toks)
                if len(wiki_tensors) == num_per_domain:
                    break
    except Exception as exc:
        print(f"      [Notice] Hub dataset fetch skipped ({exc}); using deterministic local fallback prose.")
        fallback_prose = (
            "In computer architecture, the memory hierarchy separates computer storage into a "
            "hierarchy based on response time. High-performance computing systems rely on maximizing "
            "data locality within high-bandwidth memory while minimizing synchronous transfers "
            "across peripheral component interconnects during iterative numerical execution. "
        ) * 6
        wiki_tensors = [
            tokenizer(fallback_prose, return_tensors="pt", truncation=True, max_length=seq_len).input_ids
            for _ in range(num_per_domain)
        ]

    wiki_batch = torch.cat(wiki_tensors, dim=0)

    structured_code = (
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
    struct_tensors = [
        tokenizer(structured_code, return_tensors="pt", truncation=True, max_length=seq_len).input_ids
        for _ in range(num_per_domain)
    ]
    struct_batch = torch.cat(struct_tensors, dim=0)

    torch.save(wiki_batch, default_path)
    torch.save({"wikitext": wiki_batch, "structured": struct_batch}, domain_path)
    print(f"      Saved {tuple(wiki_batch.shape)} prompt tensors to {target_dir}")
    return default_path


def load_eval_prompts(
    domain: str = "wikitext",
    num_prompts: int = 5,
    data_dir: str | Path | None = None,
) -> torch.Tensor:
    """Loads pre-tokenized [N, 128] evaluation prompts from disk."""
    target_dir = Path(data_dir) if data_dir is not None else (get_project_root() / "data")
    domain_path = target_dir / "eval_prompts_by_domain.pt"
    default_path = target_dir / "eval_prompts_128.pt"

    if domain_path.exists():
        domains = torch.load(domain_path, weights_only=True)
        assert domain in domains, f"Domain '{domain}' must be one of {list(domains.keys())}"
        prompts = domains[domain]
    elif default_path.exists():
        prompts = torch.load(default_path, weights_only=True)
    else:
        raise FileNotFoundError(
            f"Prompt tensors not found in '{target_dir}'. Run 'python scripts/setup_assets.py' first."
        )
    return prompts[:num_prompts]