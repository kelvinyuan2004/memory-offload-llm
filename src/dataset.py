import os
import torch


def load_eval_prompts(
    domain: str = "wikitext",
    num_prompts: int = 5,
    data_dir: str = "data",
) -> torch.Tensor:
    """
    Loads pre-tokenized [N, 128] prompt tensors from disk.
    domain can be 'wikitext' (open-ended) or 'structured' (code/math).
    """
    domain_path = os.path.join(data_dir, "eval_prompts_by_domain.pt")
    default_path = os.path.join(data_dir, "eval_prompts_128.pt")

    if os.path.exists(domain_path):
        domains = torch.load(domain_path, weights_only=True)
        assert domain in domains, f"Domain '{domain}' not in {list(domains.keys())}"
        prompts = domains[domain]
    elif os.path.exists(default_path):
        prompts = torch.load(default_path, weights_only=True)
    else:
        raise FileNotFoundError(
            f"Prompt tensors not found in '{data_dir}/'. Run 'python scripts/setup_assets.py' first."
        )

    return prompts[:num_prompts]