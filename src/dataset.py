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
    allow_fallback: bool = False,
) -> Path:
    target_dir = Path(data_dir) if data_dir is not None else (get_project_root() / "data")
    target_dir.mkdir(parents=True, exist_ok=True)

    default_path = target_dir / "eval_prompts_128.pt"
    domain_path = target_dir / "eval_prompts_by_domain.pt"

    if default_path.exists() and domain_path.exists() and not force_rebuild:
        existing = torch.load(domain_path, weights_only=True)
        expected = (num_per_domain, seq_len)
        shapes_ok = all(
            d in existing and tuple(existing[d].shape) == expected for d in ("wikitext", "structured")
        )
        if shapes_ok and "meta" in existing:
            print(f"[1/3] Found existing prompt datasets at {domain_path} (meta={existing['meta']}).")
            return default_path
        print(f"[1/3] Cached prompts are stale or missing metadata (expected {expected}); rebuilding.")

    print(f"[1/3] Building deterministic prompt datasets (seq_len={seq_len})...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, local_files_only=True)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, local_files_only=False)

    # --- WikiText: at most ONE paragraph per article, so prompts are genuinely distinct ---
    wiki_tensors, used_articles, article = [], set(), None
    wiki_source = "hub"
    try:
        ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        for row in ds_wiki:
            text = row["text"].strip()
            if text.startswith("= ") and not text.startswith("= ="):  # top-level article title line
                article = text
                continue
            if article in used_articles or len(text.split()) <= 150:
                continue
            toks = tokenizer(text, return_tensors="pt", truncation=True, max_length=seq_len).input_ids
            if toks.shape[1] == seq_len:
                wiki_tensors.append(toks)
                used_articles.add(article)
            if len(wiki_tensors) == num_per_domain:
                break
        if len(wiki_tensors) < num_per_domain:
            raise RuntimeError(f"Only found {len(wiki_tensors)} qualifying WikiText paragraphs.")
    except Exception as exc:
        if not allow_fallback:
            raise RuntimeError(
                "WikiText prompts could not be built from the Hub. Fix network/DNS and rerun, "
                "or pass allow_fallback=True for a smoke test only (NOT for reported results)."
            ) from exc
        wiki_source = "fallback"
        print(f"      [WARNING] Hub dataset fetch failed ({exc}); using local fallback prose (smoke test only).")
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

    # --- Structured code: N DISTINCT HumanEval problems, no verbatim repetition ---
    # Each window is [BOS] + the 127 tokens ending ~16 tokens into the function body, so the
    # continuation the models must predict is real code rather than docstring text.
    bos = tokenizer.bos_token_id
    body_offset = 16
    struct_tensors = []
    ds_code = load_dataset("openai/openai_humaneval", split="test")
    for row in ds_code:
        ids = tokenizer(row["prompt"] + row["canonical_solution"], add_special_tokens=False).input_ids
        n_prompt = len(tokenizer(row["prompt"], add_special_tokens=False).input_ids)
        end = n_prompt + body_offset
        if end < seq_len - 1 or end > len(ids):
            continue
        window = [bos] + ids[end - (seq_len - 1):end]
        struct_tensors.append(torch.tensor([window], dtype=torch.long))
        if len(struct_tensors) == num_per_domain:
            break
    if len(struct_tensors) < num_per_domain:
        raise RuntimeError(f"Only found {len(struct_tensors)} HumanEval problems long enough for seq_len={seq_len}.")
    struct_batch = torch.cat(struct_tensors, dim=0)

    meta = {"wiki_source": wiki_source, "code_source": "openai/openai_humaneval", "seq_len": seq_len}
    torch.save(wiki_batch, default_path)
    torch.save({"wikitext": wiki_batch, "structured": struct_batch, "meta": meta}, domain_path)
    print(f"      Saved wikitext {tuple(wiki_batch.shape)} + structured {tuple(struct_batch.shape)} to {target_dir} ({meta})")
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
        valid = [k for k in domains if k != "meta"]
        assert domain in valid, f"Domain '{domain}' must be one of {valid}"
        prompts = domains[domain]
        if domains.get("meta", {}).get("wiki_source") == "fallback" and domain == "wikitext":
            print("[WARNING] WikiText prompts are the local FALLBACK text; do not report these results.")
    elif default_path.exists() and domain == "wikitext":
        prompts = torch.load(default_path, weights_only=True)
    else:
        raise FileNotFoundError(
            f"Prompt tensors for domain '{domain}' not found in '{target_dir}'. "
            "Run 'python scripts/setup_assets.py' first."
        )
    if num_prompts > prompts.shape[0]:
        raise ValueError(f"Requested {num_prompts} prompts but only {prompts.shape[0]} exist for '{domain}'.")
    return prompts[:num_prompts]