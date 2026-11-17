# Memory-Centric Systems & Offloading Strategies

Empirical profiling and hardware-algorithm co-design for running oversized language models across the PCIe memory hierarchy. This repository evaluates **Mixed-Precision Weight Offloading** (reducing PCIe byte volume per step) and **Communication-Avoiding Blocked Speculative Verification** (transforming sequential PCIe-bound GEMV steps into batched BLAS-3 GEMM verification passes).

---

## 1. Environment Setup

Clone the repository, create the dedicated Conda environment (`memory-offload-llm`), and install the repository in editable mode (`pip install -e .`) so both CLI scripts and interactive notebooks can import `src` cleanly:

```bash
git clone https://github.com/kelvinyuan2004/memory-offload-llm
cd memory-offload-llm

# 1. Create and activate the Python 3.11 environment
conda create --name memory-offload-llm python=3.11 -y
conda activate memory-offload-llm

# 2. Install PyTorch 2.6+ with CUDA 12.4 support FIRST
# (PyTorch >= 2.6.0 is required to load legacy .bin checkpoints securely)
pip install --upgrade "torch>=2.6.0" torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)

# 3. Install repository dependencies and register `src` as an editable package
pip install -r requirements.txt
pip install -e .
```

### Verify Hardware & PCIe Configuration

Run the verification one-liner to confirm PyTorch sees your CUDA device:

```bash
python -c "import torch, transformers, accelerate; print('Torch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None', '| VRAM (GB):', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))"
```

Check the GPU PCIe link generation and lane width:

```bash
nvidia-smi --query-gpu=name,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current --format=csv
```

> **WSL2 DNS Troubleshooting:** If `conda` or `pip` fails with `Temporary failure in name resolution` inside WSL2, reset the WSL DNS resolver with:
> `echo -e "nameserver 1.1.1.1\nnameserver 8.8.8.8" | sudo tee /etc/resolv.conf`

---

## 2. One-Command Asset Setup & Setup Verification

All dataset tokenization, prompt padding/truncation (`L_prefill = 128`), and model weight caching are handled by `scripts/setup_assets.py`. To support both lightweight laptop development and full-scale GPU benchmarking without code changes, choose between two scales:

| Scale Mode | Target Model | Draft Model (On-VRAM Predictor) | Total Disk / RAM Footprint | Intended Use |
| :--- | :--- | :--- | :--- | :--- |
| `--scale proxy` | `facebook/opt-1.3b` (24 layers) | `facebook/opt-125m` (12 layers) | ~2.8 GB | Fast local development, debugging speculative loops, or machines with limited disk/VRAM |
| `--scale full` | `facebook/opt-6.7b` (32 layers) | `facebook/opt-125m` (12 layers) | ~13.7 GB | Full hardware benchmarking on any larger GPU node (e.g., 12 GB+ VRAM, PCIe 4.0 x16) |

Run the setup script for your target environment:

For rapid development / laptop testing:
```bash
python scripts/setup_assets.py --scale proxy
```

For full-scale benchmarking on any larger node:
```bash
python scripts/setup_assets.py --scale full
```

What `setup_assets.py` does automatically:
1. Downloads the tokenizer and builds deterministic evaluation prompt tensors (`data/eval_prompts_128.pt` and domain-split `data/eval_prompts_by_domain.pt`, gitignored).
2. Pre-fetches the Draft and Target PyTorch checkpoints into your local HuggingFace cache (skipping redundant network checks on subsequent runs).
3. Executes a hardware setup verification running a 50%-GPU / 50%-CPU offloaded forward pass to verify `accelerate` hooks and device placement.

---

## 3. Repository Structure & Module Ownership

```text
memory-offload-llm/
├── pyproject.toml                     # Editable package config (`pip install -e .`)
├── README.md                          # Setup instructions, architecture overview, and CLI usage
├── requirements.txt                   # Pinned Python dependencies
├── src/
│   ├── __init__.py
│   ├── hardware.py                    # Runtime GPU/VRAM introspection, seed controls & sync timers
│   ├── models.py                      # Deterministic device_map builder, VRAM guard & cached loaders
│   ├── dataset.py                     # Deterministic prompt dataset builder & domain loader
│   ├── profiling.py                   # Residency sweep, Perfetto bubble profiler & roofline engines
│   └── plotting.py                    # Reusable Matplotlib figure generators (Notebook + PDF/PNG)
├── scripts/
│   ├── setup_assets.py                # One-command model downloader, prompt builder & setup verification
│   ├── run_offload_sweep.py           # [Module A] GPU residency sweep (0%-100%) logging TTFT & ITL
│   ├── run_bubble_profiler.py         # [Module A] Exports torch.profiler Chrome trace & H2D stall metrics
│   ├── run_mixed_precision_bench.py   # [Module A] Pinned vs. Pageable DMA, INT8/INT4 & blocked-gamma bench
│   ├── run_speculative.py             # [Module B] Blocked GEMM speculative verification & gamma sweeps
│   └── plot_figures.py                # Renders publication-ready PDF/PNG figures from results/*.csv
├── notebooks/
│   └── 01_offload_and_roofline_analysis.ipynb  # Interactive driver notebook for profiling & figures
├── data/                              # Pre-tokenized prompt tensors (populated by setup_assets.py)
└── results/                           # Output CSV logs, Perfetto traces (.json), and figures (.pdf/.png)
```

---

## 4. Running Benchmarks & Interactive Notebooks

All core benchmarking and plotting routines live in `src/` and can be driven either via the interactive Jupyter notebook (`notebooks/01_offload_and_roofline_analysis.ipynb`) or via the CLI wrappers in `scripts/`:

```bash
# 1. Sweep GPU/CPU residency fractions (logs TTFT & Decode ITL to results/offload_sweep_<scale>.csv)
python scripts/run_offload_sweep.py --scale full --fractions 0.0 0.25 0.5 0.75

# 2. Capture Perfetto Chrome trace (.json) & PCIe H2D compute bubble breakdown
python scripts/run_bubble_profiler.py --scale full --gpu-fraction 0.5

# 3. Benchmark Pinned vs. Pageable DMA, Mixed-Precision (FP16/INT8/INT4) & Blocked Verification (gamma)
python scripts/run_mixed_precision_bench.py --scale full

# 4. Generate publication-ready PDF & PNG figures from logged CSVs
python scripts/plot_figures.py --scale full
```

To explore results interactively in JupyterLab or VS Code:

```bash
jupyter lab notebooks/01_offload_and_roofline_analysis.ipynb
```

---

## 5. Reproducibility & Hardware Controls

To ensure consistent measurements across devices without device-specific hardcoding:
* **Dynamic VRAM Guard & Ground-Truth Layer Mapping (`src/hardware.py`, `src/models.py`):** Instead of relying on dynamic `max_memory` heuristics, `build_opt_device_map()` pins exact decoder layer indices (`0` to `K-1` on GPU, `K` to `L-1` on CPU), while `resolve_safe_gpu_layers()` inspects available physical VRAM at runtime to prevent silent OS shared-memory driver paging. At `--scale full` (`opt-6.7b`), each FP16 decoder layer is ~402.65 MB, guaranteeing exact and repeatable PCIe transfer volumes.
* **Offline-First Execution:** Once `scripts/setup_assets.py` completes, all model and prompt loaders resolve strictly from local disk caches first, avoiding network jitter during latency sweeps.
* **Controlled Host Execution:** Benchmark runs lock random seeds, synchronize CUDA streams around timed windows, and pin CPU thread counts (`OMP_NUM_THREADS`) for repeatable DDR and PCIe bandwidth measurements.
