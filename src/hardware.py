import gc
import os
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
    """Pins CPU thread counts and RNG seeds for reproducible DDR bandwidth and token trajectories."""
    os.environ["OMP_NUM_THREADS"] = str(cpu_threads)
    os.environ["MKL_NUM_THREADS"] = str(cpu_threads)
    torch.set_num_threads(cpu_threads)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cleanup_memory() -> None:
    """Releases unreferenced Python objects and flushes the PyTorch CUDA caching allocator."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def sync_timer() -> float:
    """Synchronizes active CUDA streams before returning a high-resolution wall-clock timestamp."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()