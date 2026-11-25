# Memory-Centric Systems & Offloading Strategies

Empirical profiling and hardware-algorithm co-design for running oversized language models across the PCIe memory hierarchy. This repository evaluates **Mixed-Precision Weight Offloading** (reducing PCIe byte volume per step) and **Communication-Avoiding Blocked Speculative Verification** (transforming sequential PCIe-bound GEMV steps into batched BLAS-3 GEMM verification passes).

---

## 1. Environment Setup

Clone the repository, create the dedicated Conda environment (`memory-offload-llm`), and install the repository in editable mode (`pip install -e .`) so both CLI scripts and interactive notebooks can import `src` cleanly:

```bash
git clone <YOUR_REPO_URL>
cd memory-offload-llm

# 1. Create and activate the Python 3.11 environment
conda create --name memory-offload-llm python=3.11 -y
conda activate memory-offload-llm

# 2. Install PyTorch 2.6 with CUDA 12.4 support FIRST
# (PyTorch >= 2.6.0 is required to load legacy .bin checkpoints securely;
#  2.6.0 is the exact version used for the reported results)
pip install "torch==2.6.0" torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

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

> **Note:** GPUs drop to a lower PCIe link generation when idle, so `pcie.link.gen.current` may read Gen1 at rest. Run the query while a benchmark is active to confirm Gen4 x16.

> **WSL2 DNS Troubleshooting:** If `conda` or `pip` fails with `Temporary failure in name resolution` inside WSL2, reset the WSL DNS resolver with:
> `echo -e "nameserver 1.1.1.1\nnameserver 8.8.8.8" | sudo tee /etc/resolv.conf`

> **WSL2 Memory Limit:** WSL2 caps Linux RAM below the host total by default. `--scale full` needs roughly 16 GB free inside WSL2 (the pure-CPU 0% run holds the entire 13.4 GB FP16 model in host RAM). If runs are killed or the sweep hangs at 0%, raise the limit in `%UserProfile%\.wslconfig` (e.g. `[wsl2]` / `memory=24GB`) and run `wsl --shutdown`.

---

## 2. One-Command Asset Setup & Setup Verification

All dataset tokenization, fixed-length prompt selection (`L_prefill = 128` tokens), and model weight caching are handled by `scripts/setup_assets.py`. To support both lightweight laptop development and full-scale GPU benchmarking without code changes, choose between two scales:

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
1. Downloads the tokenizer and builds deterministic evaluation prompt tensors (`data/eval_prompts_128.pt` and domain-split `data/eval_prompts_by_domain.pt`, gitignored):
   * `"wikitext"`: 10 prose prompts from the WikiText-2 test split, **at most one paragraph per article**.
   * `"structured"`: 10 **distinct** Python prompts from HumanEval (`openai/openai_humaneval`), each window ending ~16 tokens into the function body so the continuation is real code.
   * The first build **requires internet access** to the HuggingFace Hub. If a download fails, the script stops with an error rather than silently substituting placeholder text. (`--allow-fallback` exists for offline smoke tests only; never report results built with it.)
   * Old prompt files without source metadata are rebuilt automatically; use `--rebuild-prompts` to force a rebuild.
2. Pre-fetches the Draft and Target PyTorch checkpoints into your local HuggingFace cache (skipping redundant network checks on subsequent runs).
3. Executes a hardware setup verification: checks both prompt domains contain distinct prompts, confirms models loaded in FP16, runs a 50%-GPU / 50%-CPU offloaded forward pass to verify `accelerate` hooks and device placement, and asserts the Draft and Target share a vocabulary (required for speculative verification).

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
│   ├── speculative.py                 # [Module B] Greedy speculative decoding engine, acceptance stats & sweep
│   └── plotting.py                    # Reusable Matplotlib figure generators (Notebook + PDF/PNG)
├── scripts/
│   ├── setup_assets.py                # One-command model downloader, prompt builder & setup verification
│   ├── run_offload_sweep.py           # [Module A] GPU residency sweep (0%-75% at full scale) logging TTFT & ITL
│   ├── run_bubble_profiler.py         # [Module A] Exports torch.profiler Chrome trace & H2D stall metrics
│   ├── run_mixed_precision_bench.py   # [Module A] Pinned vs. Pageable DMA, INT8/INT4 & blocked-gamma bench
│   ├── run_speculative.py             # [Module B] Correctness check (--check) & gamma sweep with same-session baseline
│   ├── plot_figures.py                # Renders publication-ready PDF/PNG figures from results/*.csv
│   ├── plot_trace_timeline.py         # Renders the decode-step execution timeline (Fig. 2a) from the profiler trace
│   └── validate_results.py            # Provenance, physics & consistency checks on results/ before reporting
├── tests/
│   └── test_speculative.py            # CPU-only logic test of the speculative engine (tiny random models, no downloads)
├── notebooks/
│   └── 01_offload_and_roofline_analysis.ipynb  # Interactive driver notebook for profiling & figures
├── data/                              # Pre-tokenized prompt tensors (populated by setup_assets.py)
└── results/                           # Output CSV logs, Perfetto traces (.json), and figures (.pdf/.png)
```

---

## 4. Running Benchmarks & Interactive Notebooks

All core benchmarking and plotting routines live in `src/` and can be driven either via the interactive Jupyter notebook (`notebooks/01_offload_and_roofline_analysis.ipynb`) or via the CLI wrappers in `scripts/`:

```bash
# 1. Sweep GPU/CPU residency fractions (logs TTFT & Decode ITL, mean +/- std, to results/offload_sweep_<scale>.csv)
#    100% is not possible at full scale: OPT-6.7B (13.4 GB) exceeds 12 GB VRAM, so the VRAM guard caps it.
python scripts/run_offload_sweep.py --scale full --fractions 0.0 0.25 0.5 0.75 --num-prompts 10 --decode-steps 16

# 2. Capture Perfetto Chrome trace (.json) & PCIe H2D compute bubble breakdown
python scripts/run_bubble_profiler.py --scale full --gpu-fraction 0.5 --steps 3

# 3. Benchmark Pinned vs. Pageable DMA, Mixed-Precision (FP16/INT8/INT4) & Blocked Verification (gamma)
#    NOTE: this is a single-layer microbenchmark (no accelerate hooks) extrapolated to 16 offloaded layers;
#    its absolute times are NOT comparable to the end-to-end decode ITL from step 1.
python scripts/run_mixed_precision_bench.py --scale full

# 4. Generate publication-ready PDF & PNG figures from logged CSVs
python scripts/plot_figures.py --scale full

# 5. Render the decode-step execution timeline (CPU host thread vs. GPU stream) from the trace of step 2
python scripts/plot_trace_timeline.py --scale full --gpu-fraction 0.5

# 6. Check provenance, physical plausibility & cross-run consistency before quoting any number
python scripts/validate_results.py --scale full
```

Every benchmark script also writes `results/<name>_meta.json` recording the exact arguments, library versions, CPU thread count, GPU name, WSL2 status, and prompt sources used for that CSV. Commit these alongside the CSVs.

| Output (in `results/`) | Produced by | Contents |
| :--- | :--- | :--- |
| `fig1_offload_scaling_<scale>.pdf/.png` | `plot_figures.py` | Prefill vs. decode latency across GPU residency, with ratios to the pure-CPU baseline |
| `fig2_mixed_precision_roofline_<scale>.pdf/.png` | `plot_figures.py` | Pinned vs. pageable, FP16/INT8/INT4 step breakdown; verification cost vs. block size gamma |
| `fig2a_decode_timeline_<scale>.pdf/.png` | `plot_trace_timeline.py` | Execution timeline of one decode step: GPU-resident layers, then offloaded layers, with measured copy share and GPU idle time. Kernels shorter than 0.12 ms are drawn at 0.12 ms so they remain visible. |
| `trace_<scale>_frac<f>.json` | `run_bubble_profiler.py` | Raw Chrome trace; open in https://ui.perfetto.dev (W/S zoom, A/D pan) |
| `speculative_sweep_<scale>.csv` | `run_speculative.py` | One row per (domain, gamma); gamma = 0 is the same-session greedy baseline. tau, per-position acceptance `acc_pos_i`, T_draft / T_verify per round, effective ITL, speedup, greedy-match count |
| `speculative_rounds_<scale>.csv` | `run_speculative.py` | One row per speculative round: k and phase timings, for distributions and figures |
| `speculative_mismatches_<scale>.json` | `run_speculative.py` | Every output that differed from plain greedy, with both runs' top-2 logits (empty list = all matched) |

All figures share one color meaning: **blue = GPU work, orange = PCIe host→GPU copies, aqua = CPU work**.

> **Large files:** the Chrome trace can be tens to hundreds of MB. GitHub rejects files over 100 MB, so check its size before committing; if it is large, keep it out of git (`.gitignore`) or use Git LFS, and commit the figure and CSVs instead.

### Reproducing the Reported Results

The numbers in the report were collected on the reference testbed below. Absolute latencies depend on the GPU, PCIe link, host memory, and OS. On different hardware, expect the same *trends* (prefill speedup, decode slower than pure CPU, pinned > pageable, latency roughly flat in gamma), but not the same milliseconds.

| Component | Reference Testbed |
| :--- | :--- |
| GPU | NVIDIA GeForce RTX 4070 (12 GB GDDR6X), PCIe 4.0 x16 |
| CPU | Intel Core i9-12900K (benchmarks use 8 PyTorch CPU threads) |
| Host RAM | `<fill in: capacity, DDR4/DDR5, speed>` |
| OS | Windows + WSL2 (kernel 6.18.58.1-microsoft-standard-WSL2, `<fill in: Ubuntu version>`), NVIDIA driver `<fill in>` |
| Software | Python 3.11, PyTorch 2.6.0+cu124, transformers 5.23.0; see `requirements.txt` and `results/*_meta.json` |
| Measured links | Pinned host→GPU 19.8 GB/s, pageable 9.0–9.4 GB/s (PCIe 4.0 x16 theoretical: 31.5 GB/s) |

Run order (the sweep depends on the prompts; the other benchmarks do not):
1. `python scripts/setup_assets.py --scale full`
2. The six commands above, in order. Keep the machine idle (no video playback or games): background load measurably lowers transfer bandwidth (~4% in our tests).

Approximate runtimes on the reference testbed: residency sweep ~20 min, bubble profiler ~5 min, mixed-precision benchmark ~5 min (mostly model loading); figures and validation take seconds.

> **Benchmark pitfall:** host buffers used for transfer benchmarks must hold real data. Untouched pageable buffers (`torch.empty`, never written) inflated pageable bandwidth by ~1.4× in our tests (11.2–11.9 vs. 8.0–8.4 GB/s), most likely because unwritten pages are backed by the OS zero page; pinned bandwidth was unaffected. `benchmark_layer_offload_config()` therefore fills host weights with random data first.

> **Combining Module A and Module B results:** only compare or combine numbers measured **on the same machine**. In particular, the autoregressive (gamma = 0) baseline for speculative-decoding speedups must be measured with the same offloaded model setup and hardware as the speculative runs. `run_speculative.py` does this automatically: it times plain greedy decoding on every prompt in the same session; never divide by the ITL from step 1 or the microbenchmark from step 3.

### Module B: Speculative Decoding

The draft model (OPT-125m, fully on the GPU) proposes gamma tokens; the offloaded target checks all of them in **one** forward pass over gamma + 1 positions, so one PCIe weight transfer can commit several tokens. Each round commits the k accepted draft tokens plus one token from the target, then crops both KV caches back to the committed length. Output is greedy and must equal plain greedy decoding token for token.

```bash
# 0. Logic test on a laptop (no GPU, no downloads, seconds)
python tests/test_speculative.py

# 1. Correctness test (do this first): gamma 1, 4, 16 must equal plain greedy for 64 new tokens on every
#    prompt of both domains. Writes nothing; exits 1 on any mismatch, printing both runs' top-2 logits.
python scripts/run_speculative.py --scale proxy --check

# 2. Sweep: greedy baseline (gamma = 0) + gamma 1 2 4 8 16, both domains, 10 prompts, 64 new tokens
python scripts/run_speculative.py --scale full --gpu-fraction 0.5 --gammas 1 2 4 8 16 --domains wikitext structured

# Optional: also time the pure-CPU target in the same session (adds cpu_itl_ms, speedup_vs_cpu; needs host RAM
# for the whole model), and tag the outputs so runs at other residencies do not overwrite each other
python scripts/run_speculative.py --scale full --gpu-fraction 0.75 --cpu-baseline --tag frac075
```

How the numbers are defined (all from one session):
* **tau** = mean(k + 1) over all rounds, measured directly: tokens committed per target pass.
* **acc_pos_i** = share of rounds where draft token i was accepted, given tokens 1 to i - 1 were. Do not plug mean(k / gamma) into a geometric-series formula; that assumes equal acceptance at every position.
* **T_draft, T_verify, T_other** = mean per-round time of the draft phase, the target verification pass, and accept/commit/cache-rollback bookkeeping, each bracketed by `sync_timer()`. Prefill is excluded for both greedy and speculative runs.
* **itl_eff_ms** = total round time / total committed tokens; **speedup** = `t_base_ms / itl_eff_ms`, where `t_base_ms` is the greedy ITL measured in the same session.
* To beat pure CPU, tau must exceed offloaded ITL / CPU ITL before draft cost (on the RTX 4070: 4.0 at 50% residency, 2.0 at 75%). Recompute this on any other machine from its own runs.

Notes:
* Use `--scale proxy` for development and the correctness test; switch to `--scale full` only after `--check` passes.
* A rare mismatch can be an FP16 tie: the batched verification pass flips an argmax that one-at-a-time decoding would not. These are flagged `suspected_fp16_tie` (top-1/top-2 logit gap below `--tie-margin`) and kept in the mismatch log.
* `--ignore-eos` always generates exactly `--max-new-tokens`; by default generation stops at the end-of-sequence token, as greedy does.
* transformers API drift is handled in `src/speculative.py`: the cache keyword is `past_key_values` up to 5.23 and `cache` from 5.24, and `DynamicCache.crop()` only accepts a negative count (tokens to remove) from 5.24 on.

To explore results interactively in JupyterLab or VS Code:

```bash
jupyter lab notebooks/01_offload_and_roofline_analysis.ipynb
```

---

## 5. Reproducibility & Hardware Controls

To ensure consistent measurements across devices without device-specific hardcoding:
* **Dynamic VRAM Guard & Ground-Truth Layer Mapping (`src/hardware.py`, `src/models.py`):** Instead of relying on dynamic `max_memory` heuristics, `build_opt_device_map()` pins exact decoder layer indices (`0` to `K-1` on GPU, `K` to `L-1` on CPU), while `resolve_safe_gpu_layers()` inspects available physical VRAM at runtime to prevent silent OS shared-memory driver paging. At `--scale full` (`opt-6.7b`), each FP16 decoder layer is ~402.65 MB, guaranteeing exact and repeatable PCIe transfer volumes.
* **Offline-First Execution:** Once `scripts/setup_assets.py` completes, all model and prompt loaders resolve strictly from local disk caches first, avoiding network jitter during latency sweeps.
* **Controlled Host Execution:** Benchmark runs lock random seeds, synchronize CUDA streams around timed windows, run untimed warm-up passes before measuring, and fix the PyTorch CPU thread count (`torch.set_num_threads(8)`). Thread-to-core placement (Performance vs. Efficiency cores on hybrid Intel CPUs) is left to the OS and is not controlled.
* **Pure-CPU Baseline Precision:** The 0% GPU baseline runs in FP16. CPUs without native FP16 arithmetic (including the i9-12900K) execute FP16 math on a slower path, which mainly penalizes compute-bound prefill; memory-bound decode is largely unaffected.