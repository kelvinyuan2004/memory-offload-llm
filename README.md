# Memory-Centric Systems & Offloading Strategies

Empirical profiling and hardware-algorithm co-design for running oversized language models across the PCIe memory hierarchy. This repository evaluates **Mixed-Precision Weight Offloading** (reducing PCIe byte volume per step) and **Communication-Avoiding Blocked Speculative Verification** (transforming sequential PCIe-bound GEMV steps into batched BLAS-3 GEMM verification passes).

---

## 1. Environment Setup

Clone the repository and create the dedicated Conda environment (`memory-offload-llm`):

```bash
git clone <YOUR_REPO_URL>
cd memory-offload-llm

# 1. Create and activate the Python 3.11 environment
conda create --name memory-offload-llm python=3.11 -y
conda activate memory-offload-llm

# 2. Install PyTorch 2.6+ with CUDA 12.4 support FIRST
# (PyTorch >= 2.6.0 is required to load legacy .bin checkpoints securely)
pip install --upgrade "torch>=2.6.0" torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)

# 3. Install repository dependencies
pip install -r requirements.txt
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
| `--scale full` | `facebook/opt-6.7b` (32 layers) | `facebook/opt-125m` (12 layers) | ~13.7 GB | Full hardware benchmarking on the primary RTX 4070 (12 GB VRAM, PCIe 4.0 x16) testbed |

Run the setup script for your target environment:

For rapid development / laptop testing:
```bash
python scripts/setup_assets.py --scale proxy
```
For full-scale benchmarking on ~~the RTX 4070~~ any larger node:
```bash
python scripts/setup_assets.py --scale full
```

What `setup_assets.py` does automatically:
1. Downloads the tokenizer and builds a deterministic evaluation prompt tensor at `data/eval_prompts_128.pt` (gitignored).
2. Pre-fetches the Draft and Target model checkpoints into your local HuggingFace cache.
3. Executes a hardware setup verification running a 50%-GPU / 50%-CPU offloaded forward pass to verify `accelerate` hooks and device placement.

---

## 3. Repository Structure & Module Ownership

```text
memory-offload-llm/
├── README.md                  # Setup instructions, architecture overview, and CLI usage
├── requirements.txt           # Pinned Python dependencies
├── src/
│   ├── __init__.py
│   ├── models.py              # Deterministic device_map builder & unified Target/Draft loaders
│   ├── dataset.py             # Evaluation prompt loader
│   └── metrics.py             # CUDA event timers, TTFT/ITL loggers, and seed controls
├── scripts/
│
