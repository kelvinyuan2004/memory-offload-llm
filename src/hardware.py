import gc
import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path
import torch


@dataclass(frozen=True)
class HardwareSpec:
    has_cuda: bool
    device_str: str
    device_name: str
    total_vram_mb: float
    safe_vram_budget_mb: float


def get_project_root() -> Path:
    """Returns the absolute path to the repository root regardless of current working directory."""
    return Path(__file__).resolve().parent.parent


def detect_hardware(device_index: int = 0, vram_headroom_ratio: float = 0.85) -> HardwareSpec:
    """Dynamically inspects available GPU/CPU hardware and computes safe VRAM residency limits."""
    if torch.cuda.is_available() and device_index < torch.cuda.device_count():
        props = torch.cuda.get_device_properties(device_index)
        total_mb = props.total_memory / 1e6
        return HardwareSpec(
            has_cuda=True,
            device_str=f"cuda:{device_index}",
            device_name=props.name,
            total_vram_mb=round(total_mb, 2),
            safe_vram_budget_mb=round(total_mb * vram_headroom_ratio, 2),
        )
    return HardwareSpec(
        has_cuda=False,
        device_str="cpu",
        device_name="CPU-Only Host",
        total_vram_mb=0.0,
        safe_vram_budget_mb=0.0,
    )


def set_deterministic_env(seed: int = 999, cpu_threads: int = 8) -> None:
    """Pins the intra-op CPU thread count and RNG seeds.

    Note: OMP_NUM_THREADS / MKL_NUM_THREADS are read when torch is imported, so setting them
    here (after import) has no effect. torch.set_num_threads() is what actually takes effect.
    Thread-to-core placement (P-core vs E-core) is NOT controlled; record it as a caveat.
    """
    torch.set_num_threads(cpu_threads)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cleanup_memory() -> None:
    """Releases unreferenced Python objects and flushes the PyTorch CUDA caching allocator."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        # Also release pinned host blocks that PyTorch's host allocator keeps cached after the
        # tensors are freed (E2 pins GBs of weights per model load). Private API, so guarded.
        host_empty = getattr(torch._C, "_host_emptyCache", None)
        if host_empty is not None:
            host_empty()
        torch.cuda.synchronize()


def sync_timer() -> float:
    """Synchronizes active CUDA streams before returning a high-resolution wall-clock timestamp."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def save_run_metadata(name: str, args: dict) -> Path:
    """Writes results/<name>_meta.json recording exactly how a result CSV was produced."""
    import transformers

    meta = {
        "args": args,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_cpu_threads": torch.get_num_threads(),
        "is_wsl": "microsoft" in platform.uname().release.lower(),
        "kernel": platform.uname().release,
    }
    prompt_file = get_project_root() / "data" / "eval_prompts_by_domain.pt"
    if prompt_file.exists():
        meta["prompt_meta"] = torch.load(prompt_file, weights_only=True).get("meta", "MISSING (pre-fix prompts)")
    path = get_project_root() / "results" / f"{name}_meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2))
    print(f"[meta] Wrote {path}")
    return path