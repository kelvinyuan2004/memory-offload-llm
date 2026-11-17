from pathlib import Path
from typing import Iterable, List, Tuple
import pandas as pd
import torch
from torch.profiler import ProfilerActivity, profile

from src.dataset import load_eval_prompts
from src.hardware import cleanup_memory, detect_hardware, get_project_root, set_deterministic_env, sync_timer
from src.models import MODEL_CONFIGS, get_model_input_device, get_offload_summary, load_target_model


@torch.no_grad()
def measure_ttft_and_itl(
    model,
    prompts: torch.Tensor,
    decode_steps: int = 16,
    warmup_steps: int = 2,
) -> dict:
    """Measures mean Prefill TTFT (ms) and steady-state Decode ITL (ms/token) on a loaded model."""
    input_device = get_model_input_device(model)
    ttft_list: List[float] = []
    itl_list: List[float] = []

    for idx in range(prompts.shape[0]):
        input_ids = prompts[idx : idx + 1].to(input_device)

        t0 = sync_timer()
        out = model(input_ids=input_ids, use_cache=True)
        t1 = sync_timer()
        ttft_list.append((t1 - t0) * 1000.0)

        past_kv = out.past_key_values
        next_token = out.logits[:, -1:, :].argmax(dim=-1)

        for _ in range(warmup_steps):
            out = model(input_ids=next_token, past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
            next_token = out.logits[:, -1:, :].argmax(dim=-1)

        t2 = sync_timer()
        for _ in range(decode_steps):
            out = model(input_ids=next_token, past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
            next_token = out.logits[:, -1:, :].argmax(dim=-1)
        t3 = sync_timer()

        itl_list.append(((t3 - t2) * 1000.0) / decode_steps)

    mean_ttft = sum(ttft_list) / len(ttft_list)
    mean_itl = sum(itl_list) / len(itl_list)
    return {
        "ttft_ms": round(mean_ttft, 2),
        "itl_ms": round(mean_itl, 2),
        "tokens_per_sec": round(1000.0 / mean_itl, 2),
    }


def run_residency_sweep(
    scale: str = "proxy",
    fractions: Iterable[float] | None = None,
    num_prompts: int = 3,
    decode_steps: int = 16,
    save_csv: bool = True,
) -> pd.DataFrame:
    """Sweeps GPU residency fractions and returns a DataFrame of Prefill TTFT and Decode ITL."""
    set_deterministic_env()
    hw = detect_hardware()

    if fractions is None:
        if not hw.has_cuda:
            fractions = [0.0]
        elif scale == "proxy":
            fractions = [0.0, 0.5, 1.0]
        else:
            fractions = [0.0, 0.25, 0.5, 0.75]

    prompts = load_eval_prompts(domain="wikitext", num_prompts=num_prompts)
    rows = []

    for frac in fractions:
        cleanup_memory()
        model = load_target_model(scale=scale, gpu_fraction=frac)
        summary = get_offload_summary(model, scale=scale)
        metrics = measure_ttft_and_itl(model, prompts=prompts, decode_steps=decode_steps)

        row = {**summary, "gpu_fraction": frac, **metrics}
        rows.append(row)
        print(
            f"  [frac={frac:.2f}] GPU Layers: {row['gpu_layers']}/{row['total_layers']} | "
            f"Spill: {row['pcie_spill_mb_per_step']} MB | "
            f"TTFT: {row['ttft_ms']} ms | ITL: {row['itl_ms']} ms/tok ({row['tokens_per_sec']} tok/s)"
        )
        del model
        cleanup_memory()

    df = pd.DataFrame(rows)
    if save_csv:
        out_dir = get_project_root() / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / f"offload_sweep_{scale}.csv", index=False)
    return df


def profile_decode_bubbles(
    scale: str = "proxy",
    gpu_fraction: float = 0.5,
    profile_steps: int = 3,
    warmup_steps: int = 3,
    save_outputs: bool = True,
) -> Tuple[pd.DataFrame, str]:
    """
    Profiles steady-state offloaded decode steps using torch.profiler, exports a Perfetto trace,
    and decomposes wall-clock latency into PCIe H2D DMA, active GPU compute, and CPU hook overhead.
    """
    hw = detect_hardware()
    if not hw.has_cuda:
        raise RuntimeError("CUDA device required to profile PCIe H2D DMA and GPU compute bubbles.")

    set_deterministic_env()
    cleanup_memory()

    model = load_target_model(scale=scale, gpu_fraction=gpu_fraction)
    summary = get_offload_summary(model, scale=scale)
    prompts = load_eval_prompts(domain="wikitext", num_prompts=1)
    input_ids = prompts[:1].to(get_model_input_device(model))

    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=True)
        past_kv = out.past_key_values
        next_token = out.logits[:, -1:, :].argmax(dim=-1)
        for _ in range(warmup_steps):
            out = model(input_ids=next_token, past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
            next_token = out.logits[:, -1:, :].argmax(dim=-1)

    t0 = sync_timer()
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        with_stack=False,
    ) as prof:
        for _ in range(profile_steps):
            with torch.no_grad():
                out = model(input_ids=next_token, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                next_token = out.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize()
    t1 = sync_timer()

    wall_step_ms = ((t1 - t0) * 1000.0) / profile_steps
    key_avgs = prof.key_averages()

    # Sum strictly hardware-level CUDA kernels & DMA events (self_cpu_time_total == 0)
    h2d_us = 0.0
    compute_us = 0.0
    for evt in key_avgs:
        dev_us = float(getattr(evt, "self_device_time_total", getattr(evt, "self_cuda_time_total", 0.0)))
        cpu_us = float(getattr(evt, "self_cpu_time_total", 0.0))
        if dev_us <= 0.0 or cpu_us > 0.0:
            continue
        if "memcpy" in evt.key.lower():
            h2d_us += dev_us
        else:
            compute_us += dev_us

    h2d_step_ms = (h2d_us / 1000.0) / profile_steps
    compute_step_ms = (compute_us / 1000.0) / profile_steps
    cpu_overhead_ms = max(0.0, wall_step_ms - (h2d_step_ms + compute_step_ms))

    total_cuda_ms = h2d_step_ms + compute_step_ms
    cuda_bubble_pct = (h2d_step_ms / total_cuda_ms * 100.0) if total_cuda_ms > 0 else 0.0
    wall_bubble_pct = ((wall_step_ms - compute_step_ms) / wall_step_ms * 100.0) if wall_step_ms > 0 else 0.0
    eff_gbps = (
        (summary["pcie_spill_mb_per_step"] / 1000.0) / (h2d_step_ms / 1000.0)
        if h2d_step_ms > 0
        else 0.0
    )

    df = pd.DataFrame([{
        "scale": scale,
        "gpu_fraction": summary["actual_gpu_fraction"],
        "pcie_spill_mb": summary["pcie_spill_mb_per_step"],
        "wall_step_ms": round(wall_step_ms, 2),
        "pcie_h2d_ms": round(h2d_step_ms, 2),
        "gpu_compute_ms": round(compute_step_ms, 2),
        "cpu_hook_overhead_ms": round(cpu_overhead_ms, 2),
        "pcie_share_of_cuda_pct": round(cuda_bubble_pct, 2),
        "sm_idle_bubble_pct": round(wall_bubble_pct, 2),
        "effective_pcie_gbps": round(eff_gbps, 2),
    }])

    if save_outputs:
        out_dir = get_project_root() / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        trace_path = out_dir / f"trace_{scale}_frac{gpu_fraction}.json"
        prof.export_chrome_trace(str(trace_path))
        df.to_csv(out_dir / f"bubble_breakdown_{scale}.csv", index=False)

    top_events_table = key_avgs.table(sort_by="self_cuda_time_total", row_limit=10)
    del model
    cleanup_memory()
    return df, top_events_table


@torch.no_grad()
def benchmark_layer_offload_config(
    d_model: int,
    num_offloaded_layers: int,
    precision: str,
    pin_memory: bool,
    gamma: int,
    device_str: str = "cuda:0",
    iters: int = 20,
    warmup: int = 5,
) -> dict:
    """
    Micro-benchmarks PCIe H2D DMA + algebraically refactored dequantization + blocked GEMM
    for an OPT decoder layer (12 * d_model^2 params) using strictly pre-allocated GPU buffers.
    """
    cleanup_memory()
    num_params = 12 * (d_model ** 2)
    rows_dim = 3 * d_model
    cols_dim = 4 * d_model
    cols_half = cols_dim // 2

    x_gpu = torch.randn((gamma, rows_dim), dtype=torch.float16, device=device_str)
    out_buf = torch.empty((gamma, cols_dim), dtype=torch.float16, device=device_str)

    if precision == "fp16":
        bytes_per_param = 2.0
        cpu_weight = torch.empty((rows_dim, cols_dim), dtype=torch.float16, pin_memory=pin_memory)
        w_gpu_buf = torch.empty((rows_dim, cols_dim), dtype=torch.float16, device=device_str)
    elif precision == "int8":
        bytes_per_param = 1.0
        cpu_weight = torch.empty((rows_dim, cols_dim), dtype=torch.int8, pin_memory=pin_memory)
        w_gpu_buf = torch.empty((rows_dim, cols_dim), dtype=torch.int8, device=device_str)
        w_fp16_buf = torch.empty((rows_dim, cols_dim), dtype=torch.float16, device=device_str)
        scale_gpu = torch.ones((1, cols_dim), dtype=torch.float16, device=device_str)
    elif precision == "int4":
        bytes_per_param = 0.5
        cpu_weight = torch.empty((rows_dim, cols_half), dtype=torch.uint8, pin_memory=pin_memory)
        w_gpu_buf = torch.empty((rows_dim, cols_half), dtype=torch.uint8, device=device_str)
        unpack_u8_buf = torch.empty((rows_dim, cols_dim), dtype=torch.uint8, device=device_str)
        w_fp16_buf = torch.empty((rows_dim, cols_dim), dtype=torch.float16, device=device_str)
        scale_gpu = torch.ones((1, cols_dim), dtype=torch.float16, device=device_str)
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    start_h2d = torch.cuda.Event(enable_timing=True)
    end_h2d = torch.cuda.Event(enable_timing=True)
    end_compute = torch.cuda.Event(enable_timing=True)

    h2d_ms_list: List[float] = []
    compute_ms_list: List[float] = []

    for i in range(warmup + iters):
        torch.cuda.synchronize()
        start_h2d.record()
        w_gpu_buf.copy_(cpu_weight, non_blocking=pin_memory)
        end_h2d.record()

        if precision == "fp16":
            torch.matmul(x_gpu, w_gpu_buf, out=out_buf)
        elif precision == "int8":
            w_fp16_buf.copy_(w_gpu_buf)
            torch.matmul(x_gpu, w_fp16_buf, out=out_buf)
            out_buf.mul_(scale_gpu)
        elif precision == "int4":
            torch.bitwise_and(w_gpu_buf, 0x0F, out=unpack_u8_buf[:, :cols_half])
            torch.bitwise_right_shift(w_gpu_buf, 4, out=unpack_u8_buf[:, cols_half:])
            w_fp16_buf.copy_(unpack_u8_buf)
            torch.matmul(x_gpu, w_fp16_buf, out=out_buf)
            row_sum_corr = x_gpu.sum(dim=-1, keepdim=True) * 8.0
            out_buf.sub_(row_sum_corr).mul_(scale_gpu)

        end_compute.record()
        torch.cuda.synchronize()

        if i >= warmup:
            h2d_ms_list.append(start_h2d.elapsed_time(end_h2d))
            compute_ms_list.append(end_h2d.elapsed_time(end_compute))

    layer_h2d_ms = sum(h2d_ms_list) / len(h2d_ms_list)
    layer_compute_ms = sum(compute_ms_list) / len(compute_ms_list)
    layer_mb = (num_params * bytes_per_param) / 1e6

    step_h2d_ms = layer_h2d_ms * num_offloaded_layers
    step_compute_ms = layer_compute_ms * num_offloaded_layers
    step_total_ms = step_h2d_ms + step_compute_ms
    spill_mb = layer_mb * num_offloaded_layers
    eff_gbps = (spill_mb / 1000.0) / (step_h2d_ms / 1000.0) if step_h2d_ms > 0 else 0.0
    bit_width = int(bytes_per_param * 8)

    del cpu_weight, w_gpu_buf, x_gpu, out_buf
    cleanup_memory()

    return {
        "precision": precision.upper(),
        "bit_width": bit_width,
        "host_memory": "Pinned" if pin_memory else "Pageable",
        "gamma_block": gamma,
        "op_intensity_flop_byte": round((16.0 * gamma) / bit_width, 2),
        "pcie_spill_mb": round(spill_mb, 2),
        "step_pcie_h2d_ms": round(step_h2d_ms, 2),
        "step_dequant_gemm_ms": round(step_compute_ms, 2),
        "step_total_offload_ms": round(step_total_ms, 2),
        "bubble_pct": round(step_h2d_ms / step_total_ms * 100.0, 2),
        "effective_pcie_gbps": round(eff_gbps, 2),
    }


def run_mixed_precision_roofline(
    scale: str = "full",
    configs: List[Tuple[str, bool, int]] | None = None,
    save_csv: bool = True,
) -> pd.DataFrame:
    """Runs the full host-memory pinning, mixed-precision, and blocked-gamma sweep."""
    hw = detect_hardware()
    if not hw.has_cuda:
        raise RuntimeError("CUDA device required to benchmark PCIe DMA and GPU GEMM roofline.")

    set_deterministic_env()
    cfg = MODEL_CONFIGS[scale]
    d_model = cfg["hidden_size"]
    offloaded_layers = cfg["num_layers"] // 2

    if configs is None:
        configs = [
            ("fp16", False, 1),
            ("fp16", True, 1),
            ("int8", False, 1),
            ("int8", True, 1),
            ("int4", False, 1),
            ("int4", True, 1),
            ("fp16", True, 8),
            ("fp16", True, 16),
            ("fp16", True, 32),
            ("int8", True, 16),
            ("int4", True, 16),
        ]

    rows = []
    for prec, pinned, gamma in configs:
        row = benchmark_layer_offload_config(
            d_model=d_model,
            num_offloaded_layers=offloaded_layers,
            precision=prec,
            pin_memory=pinned,
            gamma=gamma,
            device_str=hw.device_str,
        )
        rows.append(row)
        print(
            f"  [{row['precision']:4s} | {row['host_memory']:8s} | gamma={gamma:2d}] "
            f"I={row['op_intensity_flop_byte']:5.1f} FLOP/B | "
            f"H2D={row['step_pcie_h2d_ms']:6.2f} ms ({row['effective_pcie_gbps']:5.2f} GB/s) | "
            f"Compute={row['step_dequant_gemm_ms']:5.2f} ms | Total={row['step_total_offload_ms']:6.2f} ms"
        )

    df = pd.DataFrame(rows)
    if save_csv:
        out_dir = get_project_root() / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / f"mixed_precision_roofline_{scale}.csv", index=False)
    return df