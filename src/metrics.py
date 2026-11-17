import os
import gc
import time
import torch


def set_deterministic_env(seed: int = 42, cpu_threads: int = 8):
    """
    Locks random seeds and pins CPU thread count to physical P-cores
    for reproducible DDR memory bandwidth and speculative trajectories.
    """
    os.environ["OMP_NUM_THREADS"] = str(cpu_threads)
    os.environ["MKL_NUM_THREADS"] = str(cpu_threads)
    torch.set_num_threads(cpu_threads)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cleanup_memory():
    """Frees Python references and clears the PyTorch CUDA caching allocator."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def sync_timer() -> float:
    """Synchronizes CUDA stream if active and returns high-resolution wall-clock time in seconds."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()