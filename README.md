# Pinned Memory and Speculative Decoding for Offloaded LLMs

Code, raw results, and run logs for the ECE226 (UCSD) final report *Pinned Memory and Speculative Decoding for Offloaded LLMs* by Yunhui Hu, Aditya Kamat, and Kelvin Yuan.

When a language model does not fit in GPU memory, some of its decoder layers stay in host RAM and their weights are copied over PCIe before each forward pass. This repository measures what that costs on consumer-class hardware (OPT-6.7B on an RTX 4070 under WSL2, OPT-13B on a rented RTX 4090 server) and tests two ways to reduce it:

* **Pinned host memory:** keeping the offloaded weights in page-locked memory so the GPU can copy them directly, without the driver's pageable staging copy.
* **Greedy speculative decoding:** a small draft model (OPT-125M) that lives entirely on the GPU proposes γ tokens, and the offloaded target verifies them in one forward pass, so one copy of the offloaded weights yields several tokens. Outputs are checked token by token against plain greedy decoding.

Headline results from the report: during offloaded decoding, copying takes 75–94% of each decode step and the GPU sits idle for about 97–99% of it. On the RTX 4090, pinning lowers inter-token latency by 1.7–1.8×. At 50% residency (γ = 16), speculative decoding is 3.0× faster on WikiText prompts and 3.7× faster on code prompts. Combined, the two give about 4.0–4.7× (the combination was measured across sessions, so it is approximate).

---

## Where each result in the report comes from

The figure **file names** predate the report and do not match its figure numbers; use this table.

| In the report | File | Data | Command |
| :--- | :--- | :--- | :--- |
| Figure 1: decode-step timeline (OPT-13B, RTX 4090, 50%, pageable) | `results/pod_rtx4090/fig2a_decode_timeline_large.pdf` | `results/pod_rtx4090/trace_large_frac0.5.json`, `bubble_breakdown_large.csv` | `python scripts/plot_trace_timeline.py --scale large --gpu-fraction 0.5 --results-dir results/pod_rtx4090` |
| Figure 2: TTFT and ITL vs. residency (OPT-6.7B, RTX 4070) | `results/fig1_offload_scaling_full.pdf` | `results/offload_sweep_full.csv` | `python scripts/plot_figures.py --scale full` |
| Figure 3: decode time vs. bytes copied, pinned vs. pageable (RTX 4090) | `results/pod_rtx4090/fig4_host_memory.pdf` | `results/pod_rtx4090/offload_sweep_{full,large}_pinned_vs_pageable.csv` | `python scripts/plot_host_memory.py --results-dir results/pod_rtx4090` |
| Figure 4: speculative decoding speedup and round cost (OPT-13B, RTX 4090) | `results/pod_rtx4090/fig3_speculative_large.pdf` | `results/pod_rtx4090/speculative_sweep_large_frac0{50,75}.csv`, `speculative_rounds_large_frac050.csv` | `python scripts/plot_speculative.py --scale large --results-dir results/pod_rtx4090` |
| Table 1: hardware | — | `results/pod_rtx4090/logs/*/environment.txt`, `results/logs/pcie_probe/rtx4070_wsl2.txt`, `results/**/*_meta.json` | — |
| Table 2: host-to-GPU copy bandwidth | — | RTX 4070: `results/logs/pcie_probe/rtx4070_wsl2.txt`; RTX 4090: `results/pod_rtx4090/logs/pod_large_20261129_0322/a_mixed.log` (H2D rows); A100: `results/logs/pcie_probe/a100_pod.txt` | see [Copy-bandwidth probe](#copy-bandwidth-probe) |
| §2.4: WSL2 pinned-memory cap (1024–1120 MiB) | — | `results/logs/pcie_probe/rtx4070_wsl2.txt` (single allocation), `rtx4070_wsl2_pinned_cap.txt` (32 MiB blocks) | — |
| §3.1: decode-step breakdown | — | RTX 4090: `results/pod_rtx4090/bubble_breakdown_large.csv`; RTX 4070: `results/bubble_breakdown_full.csv` | `run_bubble_profiler.py` |
| §3.2: pinned vs. pageable ITL and profiled copy bandwidth | — | `results/pod_rtx4090/offload_sweep_*_pinned_vs_pageable.csv`, `bubble_breakdown_{full,large}_{pageable,pinned}.csv` | `run_offload_sweep.py` / `run_bubble_profiler.py --host-memory pageable pinned` |
| §3.3: speculative decoding on the RTX 4070, output mismatches | — | `results/speculative_sweep_full_frac0{50,75}.csv`, `results/**/speculative_mismatches_*.json` | `run_speculative.py` |
| §3.4: pinning + speculative decoding | — | `results/pod_rtx4090/speculative_sweep_large_frac050_pinned.csv` vs. `speculative_sweep_large_frac050.csv` | `run_speculative.py --pinned --pageable-baseline` |
| §4: NUMA binding check on the RTX 4090 server | — | `results/logs/pcie_probe/rtx4090_pod.txt` | — |

Every run folder under `results/logs/` and `results/pod_rtx4090/logs/` contains `summary.txt` (the exact commands, start/end times, and pass/fail), plus `git_status.txt`, and where the code had uncommitted changes, `uncommitted.diff`. Pod runs also record `git_head.txt` and `environment.txt` (nvidia-smi, PCIe link, NUMA topology, memory).

---

## 1. Environment Setup

Clone the repository, create the dedicated Conda environment (`memory-offload-llm`), and install the repository in editable mode (`pip install -e .`) so both CLI scripts and interactive notebooks can import `src` cleanly:

```bash
git clone https://github.com/kelvinyuan2004/memory-offload-llm.git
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

> **Note:** GPUs drop to a lower PCIe link generation when idle, so `pcie.link.gen.current` may read Gen1 at rest. Use `pcie.link.gen.max`, or run the query while a copy benchmark is active.

> **WSL2 DNS Troubleshooting:** If `conda` or `pip` fails with `Temporary failure in name resolution` inside WSL2, reset the WSL DNS resolver with:
> `echo -e "nameserver 1.1.1.1\nnameserver 8.8.8.8" | sudo tee /etc/resolv.conf`

> **WSL2 Memory Limit:** WSL2 caps Linux RAM below the host total by default. `--scale full` needs roughly 16 GB free inside WSL2 (the pure-CPU 0% run holds the entire 13.3 GB FP16 model in host RAM). If runs are killed or the sweep hangs at 0%, raise the limit in `%UserProfile%\.wslconfig` (e.g. `[wsl2]` / `memory=24GB`) and run `wsl --shutdown`.

> **WSL2 Pinned-Memory Cap:** on our desktop, WSL2 allowed only 1024–1120 MiB of pinned host memory (see `results/logs/pcie_probe/`), far below the 3.2–18.9 GB the pinning experiments need. Run the pinned experiments on native Linux.

---

## 2. One-Command Asset Setup & Setup Verification

All dataset tokenization, fixed-length prompt selection (`L_prefill = 128` tokens), and model weight caching are handled by `scripts/setup_assets.py`. Choose one of three scales:

| Scale Mode | Target Model | Draft Model (On-VRAM Predictor) | Target Size (FP16) | Intended Use |
| :--- | :--- | :--- | :--- | :--- |
| `--scale proxy` | `facebook/opt-1.3b` (24 layers) | `facebook/opt-125m` (12 layers) | ~2.6 GB | Fast local development, debugging speculative loops, or machines with limited disk/VRAM |
| `--scale full` | `facebook/opt-6.7b` (32 layers) | `facebook/opt-125m` (12 layers) | ~13.3 GB | The RTX 4070 (12 GB) results, and the OPT-6.7B pinning runs on the RTX 4090 |
| `--scale large` | `facebook/opt-13b` (40 layers) | `facebook/opt-125m` (12 layers) | ~25.7 GB | The RTX 4090 (24 GB) results; the pure-CPU 0% run needs the whole model in host RAM |

Run the setup script for your target scale, for example:

```bash
python scripts/setup_assets.py --scale proxy   # development
python scripts/setup_assets.py --scale full    # OPT-6.7B
python scripts/setup_assets.py --scale large   # OPT-13B
```

What `setup_assets.py` does automatically:
1. Downloads the tokenizer and builds deterministic evaluation prompt tensors (`data/eval_prompts_128.pt` and domain-split `data/eval_prompts_by_domain.pt`, gitignored):
   * `"wikitext"`: 10 prose prompts from the WikiText-2 test split, **at most one paragraph per article**, each cut to 128 tokens.
   * `"structured"`: 10 **distinct** Python prompts from HumanEval (`openai/openai_humaneval`). Each is a 128-token window ending ~16 tokens into the reference solution's function body, so the continuation is real code; problems too short for a full window are skipped.
   * The first build **requires internet access** to the HuggingFace Hub. If a download fails, the script stops with an error rather than silently substituting placeholder text. (`--allow-fallback` exists for offline smoke tests only; never report results built with it.)
   * Old prompt files without source metadata are rebuilt automatically; use `--rebuild-prompts` to force a rebuild.
2. Pre-fetches the Draft and Target PyTorch checkpoints into your local HuggingFace cache (skipping redundant network checks on subsequent runs).
3. Executes a hardware setup verification: checks both prompt domains contain distinct prompts, confirms models loaded in FP16, runs a 50%-GPU / 50%-CPU offloaded forward pass to verify `accelerate` hooks and device placement, and asserts the Draft and Target share a vocabulary (required for speculative verification).

---

## 3. Repository Structure & Module Ownership

```text
memory-offload-llm/
├── pyproject.toml                     # Editable package config (`pip install -e .`)
├── README.md                          # Setup instructions, results map, and CLI usage
├── requirements.txt                   # Pinned Python dependencies
├── src/
│   ├── __init__.py
│   ├── hardware.py                    # Runtime GPU/VRAM introspection, seed controls, sync timers & run metadata
│   ├── models.py                      # Deterministic device_map builder, VRAM guard & cached loaders
│   ├── pinning.py                     # Pins the offloaded weight tensors in page-locked host memory
│   ├── dataset.py                     # Deterministic prompt dataset builder & domain loader
│   ├── profiling.py                   # Residency sweep, Perfetto bubble profiler & roofline engines
│   ├── speculative.py                 # [Module B] Greedy speculative decoding engine, acceptance stats & sweep
│   └── plotting.py                    # Reusable Matplotlib figure generators (Notebook + PDF/PNG)
├── scripts/
│   ├── setup_assets.py                # One-command model downloader, prompt builder & setup verification
│   ├── run_offload_sweep.py           # [Module A] Residency sweep logging TTFT & ITL; --host-memory for pinned vs. pageable
│   ├── run_bubble_profiler.py         # [Module A] torch.profiler Chrome trace & H2D stall breakdown; --host-memory too
│   ├── run_mixed_precision_bench.py   # [Module A] Single-layer pinned vs. pageable copy, FP16/INT8/INT4 & gamma microbenchmark
│   ├── run_speculative.py             # [Module B] Correctness check (--check), gamma sweep, CPU and pinned variants
│   ├── analyze_host_overhead.py       # Host-time breakdown of profiled decode steps (from the traces)
│   ├── plot_figures.py                # Offload-scaling figure (report Fig. 2) and the roofline figure
│   ├── plot_trace_timeline.py         # Decode-step execution timeline (report Fig. 1)
│   ├── plot_host_memory.py            # Pinned vs. pageable decode time vs. bytes copied (report Fig. 3)
│   ├── plot_speculative.py            # Speculative decoding speedup and round cost (report Fig. 4)
│   └── validate_results.py            # Provenance, physics & consistency checks on results/ before reporting
├── tests/
│   ├── test_speculative.py            # CPU-only logic test of the speculative engine (tiny random models, no downloads)
│   └── test_pinned_offload.py         # GPU test: pinned and pageable offloading give identical outputs
├── notebooks/
│   └── 01_offload_and_roofline_analysis.ipynb  # Interactive driver notebook for profiling & figures
├── data/                              # Pre-tokenized prompt tensors (populated by setup_assets.py, gitignored)
└── results/
    ├── *.csv, *_meta.json, fig*.pdf   # RTX 4070 desktop results (OPT-6.7B)
    ├── logs/<run>/                    # Desktop run logs: summary.txt, telemetry, git state
    ├── logs/pcie_probe/               # Copy-bandwidth probes, link checks & the WSL2 pinned-memory cap
    └── pod_rtx4090/                   # RTX 4090 server results (OPT-13B and OPT-6.7B), traces & logs/
```

---

## 4. Running Benchmarks & Interactive Notebooks

All core benchmarking and plotting routines live in `src/` and can be driven either via the interactive Jupyter notebook (`notebooks/01_offload_and_roofline_analysis.ipynb`) or via the CLI wrappers in `scripts/`. Benchmark scripts write into `results/`; the plotting and validation scripts take `--results-dir` to read from another folder such as `results/pod_rtx4090/`.

### Module A: cost of offloading (RTX 4070 desktop, `--scale full`)

```bash
# 1. Sweep GPU/CPU residency fractions (logs TTFT & Decode ITL, mean +/- std, to results/offload_sweep_<scale>.csv)
#    100% is not possible at full scale: OPT-6.7B (13.3 GB) exceeds 12 GB VRAM, so the VRAM guard caps it.
python scripts/run_offload_sweep.py --scale full --fractions 0.0 0.25 0.5 0.75 --num-prompts 10 --decode-steps 16

# 2. Capture Perfetto Chrome trace (.json) & PCIe H2D compute bubble breakdown
python scripts/run_bubble_profiler.py --scale full --gpu-fraction 0.5 --steps 3

# 3. Benchmark Pinned vs. Pageable DMA, Mixed-Precision (FP16/INT8/INT4) & Blocked Verification (gamma)
#    NOTE: this is a single-layer microbenchmark (no accelerate hooks) extrapolated to the offloaded layers;
#    its absolute times are NOT comparable to the end-to-end decode ITL from step 1.
python scripts/run_mixed_precision_bench.py --scale full

# 4. Generate PDF & PNG figures from logged CSVs
python scripts/plot_figures.py --scale full

# 5. Render the decode-step execution timeline (CPU host thread vs. GPU stream) from the trace of step 2
python scripts/plot_trace_timeline.py --scale full --gpu-fraction 0.5

# 6. Host-time breakdown of the profiled steps
python scripts/analyze_host_overhead.py results/trace_full_frac0.5.json --out results/host_overhead_full.csv

# 7. Check provenance, physical plausibility & cross-run consistency before quoting any number
python scripts/validate_results.py --scale full
```

Every benchmark script also writes `results/<name>_meta.json` recording the exact arguments, library versions, CPU thread count, GPU name, WSL2 status, and prompt sources used for that CSV. Commit these alongside the CSVs.

### Pinned host memory

`--host-memory pageable pinned` runs both modes back to back in the same session, so they see the same machine conditions; the report compares pinned against pageable only within these paired files. `src/pinning.py` pins every offloaded weight tensor once after loading, and the pinned copies are reused for every token.

```bash
python tests/test_pinned_offload.py   # needs a GPU and enough pinned memory (fails under the WSL2 cap)
python scripts/run_offload_sweep.py --scale large --fractions 0.75 0.5 0.25 --host-memory pageable pinned
python scripts/run_bubble_profiler.py --scale large --gpu-fraction 0.5 --host-memory pageable pinned
python scripts/plot_host_memory.py --results-dir results/pod_rtx4090
```

### Module B: Speculative Decoding

The draft model (OPT-125m, fully on the GPU) proposes gamma tokens; the offloaded target checks all of them in **one** forward pass over gamma + 1 positions, so one PCIe weight transfer can commit several tokens. Each round commits the k accepted draft tokens plus one token from the target, then crops both KV caches back to the committed length. Output is greedy and must equal plain greedy decoding token for token.

```bash
# 0. Logic test on a laptop (no GPU, no downloads, seconds)
python tests/test_speculative.py

# 1. Correctness test (do this first): gamma 1, 4, 16 must equal plain greedy for 64 new tokens on every
#    prompt of both domains. Writes nothing; exits 1 on any mismatch, printing both runs' top-2 logits.
python scripts/run_speculative.py --scale proxy --check

# 2. Sweep as run on the RTX 4070: greedy baseline (gamma = 0) plus each gamma, both domains, 10 prompts,
#    64 new tokens. --cpu-baseline also times the pure-CPU target in the same session (needs host RAM for
#    the whole model). Outputs are named speculative_*_<scale>_frac<NNN>[_pinned][_<tag>].
python scripts/run_speculative.py --scale full --gpu-fraction 0.5 --gammas 1 2 4 8 16 32 --cpu-baseline
python scripts/run_speculative.py --scale full --gpu-fraction 0.75 --gammas 1 2 4 8 16 32

# 3. Pinned target weights, with a same-session pageable greedy baseline (needs native Linux)
python scripts/run_speculative.py --scale large --gpu-fraction 0.5 --gammas 2 4 8 16 --pinned --pageable-baseline

# 4. Figure
python scripts/plot_speculative.py --scale large --results-dir results/pod_rtx4090
```

How the numbers are defined (all from one session):
* **tau** = mean(k + 1) over all rounds, measured directly: tokens committed per target pass.
* **acc_pos_i** = share of rounds where draft token i was accepted, given tokens 1 to i - 1 were. Do not plug mean(k / gamma) into a geometric-series formula; that assumes equal acceptance at every position.
* **T_draft, T_verify, T_other** = mean per-round time of the draft phase, the target verification pass, and accept/commit/cache-rollback bookkeeping, each bracketed by `sync_timer()`. Prefill is excluded for both greedy and speculative runs.
* **itl_eff_ms** = total round time / total committed tokens; **speedup** = `t_base_ms / itl_eff_ms`, where `t_base_ms` is the greedy ITL measured in the same session.
* To beat pure CPU, tau must exceed offloaded ITL / CPU ITL before draft cost (on the RTX 4070: 4.0 at 50% residency, 2.0 at 75%). Recompute this on any other machine from its own runs.

Notes:
* Use `--scale proxy` for development and the correctness test; switch to `--scale full` or `large` only after `--check` passes.
* A rare mismatch can be an FP16 tie: the batched verification pass flips an argmax that one-at-a-time decoding would not. These are flagged `suspected_fp16_tie` (top-1/top-2 logit gap below `--tie-margin`) and kept in the mismatch log. The report has one such case per model.
* `--ignore-eos` always generates exactly `--max-new-tokens`; by default generation stops at the end-of-sequence token, as greedy does.
* transformers API drift is handled in `src/speculative.py`: the cache keyword is `past_key_values` up to 5.23 and `cache` from 5.24, and `DynamicCache.crop()` only accepts a negative count (tokens to remove) from 5.24 on.

### RTX 4090 server runs (`results/pod_rtx4090/`)

These ran in a separate clone on a rented RunPod RTX 4090 server, and their outputs were copied into `results/pod_rtx4090/`. The commands below are taken from the two runs' `summary.txt` files.

```bash
# OPT-13B (pod_large_20261129_0322)
python scripts/setup_assets.py --scale large
python scripts/run_offload_sweep.py --scale large --fractions 0.0 0.25 0.5 0.75 --num-prompts 10 --decode-steps 16
python scripts/run_bubble_profiler.py --scale large --gpu-fraction 0.5 --steps 3
python scripts/run_speculative.py --scale large --gpu-fraction 0.5 --gammas 2 4 8 16 --cpu-baseline
python scripts/run_speculative.py --scale large --gpu-fraction 0.5 --gammas 2 4 8 16 --pinned --pageable-baseline
python scripts/run_offload_sweep.py --scale large --fractions 0.75 0.5 0.25 --host-memory pageable pinned
python scripts/run_bubble_profiler.py --scale large --gpu-fraction 0.5 --host-memory pageable pinned
python scripts/analyze_host_overhead.py results/trace_large_frac0.5.json results/trace_large_frac0.5_pageable.json results/trace_large_frac0.5_pinned.json --out results/host_overhead_large_pod.csv
python scripts/run_mixed_precision_bench.py --scale large
python scripts/run_speculative.py --scale large --gpu-fraction 0.75 --gammas 2 4 8 16
python scripts/run_speculative.py --scale full --gpu-fraction 0.5 --gammas 4 8 16 --tag pageable

# OPT-6.7B pinning runs (pod_20261129_0051)
python tests/test_pinned_offload.py
python scripts/run_offload_sweep.py --scale full --fractions 0.75 0.5 0.25 --host-memory pageable pinned
python scripts/run_bubble_profiler.py --scale full --gpu-fraction 0.5 --host-memory pageable pinned
python scripts/run_speculative.py --scale full --gpu-fraction 0.5 --gammas 1 2 4 8 16 32 --pinned --pageable-baseline
python scripts/analyze_host_overhead.py results/trace_full_frac0.5_pageable.json results/trace_full_frac0.5_pinned.json --out results/host_overhead_full_pod.csv
```

### Copy-bandwidth probe

Table 2's RTX 4070 and A100 numbers come from this probe: 10 timed copies of a 512 MiB buffer of random data (untouched buffers inflate pageable results; see the pitfall below), reported in GB/s with 1 GB = 10^9 bytes. The RTX 4090 column comes from `run_mixed_precision_bench.py`'s copies of OPT-13B's offloaded weights (`a_mixed.log`).

```bash
python - <<'EOF'
import torch, time
n = 512 * 2**20
dev = torch.empty(n, dtype=torch.uint8, device="cuda")
for name, pin in (("pageable", False), ("pinned", True)):
    h = torch.randint(0, 255, (n,), dtype=torch.uint8)
    h = h.pin_memory() if pin else h
    dev.copy_(h); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(10): dev.copy_(h)
    torch.cuda.synchronize()
    print(f"{name:8s} host-to-GPU {10 * n / (time.perf_counter() - t) / 1e9:5.1f} GB/s")
EOF
```

The raw outputs, the PCIe link checks, and the WSL2 pinned-memory cap tests are in `results/logs/pcie_probe/`. Some were recovered from terminal output after the fact; each file's header says where it came from.

### Outputs

| Output (in `results/`) | Produced by | Contents |
| :--- | :--- | :--- |
| `fig1_offload_scaling_<scale>.pdf/.png` | `plot_figures.py` | Prefill vs. decode latency across GPU residency, with ratios to the pure-CPU baseline (report Fig. 2) |
| `fig2_mixed_precision_roofline_<scale>.pdf/.png` | `plot_figures.py` | Pinned vs. pageable, FP16/INT8/INT4 step breakdown; verification cost vs. block size gamma (not in the report) |
| `fig2a_decode_timeline_<scale>.pdf/.png` | `plot_trace_timeline.py` | Execution timeline of one decode step: GPU-resident layers, then offloaded layers, with measured copy share and GPU idle time. Kernels shorter than 0.12 ms are drawn at 0.12 ms so they remain visible (report Fig. 1). |
| `fig3_speculative_<scale>.pdf/.png` | `plot_speculative.py` | Speedup vs. gamma at each residency with CPU-only lines, and per-round draft/verify cost (report Fig. 4) |
| `fig4_host_memory.pdf/.png` | `plot_host_memory.py` | Decode time per token vs. bytes copied, pinned vs. pageable, with through-origin fits (report Fig. 3) |
| `offload_sweep_<scale>[_pinned_vs_pageable].csv` | `run_offload_sweep.py` | TTFT and ITL (mean, std) per residency; paired pinned/pageable rows with `--host-memory` |
| `bubble_breakdown_<scale>[_<mode>].csv` | `run_bubble_profiler.py` | Copy, compute and idle time per decode step, and effective copy bandwidth |
| `trace_<scale>_frac<f>[_<mode>].json` | `run_bubble_profiler.py` | Raw Chrome trace; open in https://ui.perfetto.dev (W/S zoom, A/D pan) |
| `host_overhead_<scale>*.csv` | `analyze_host_overhead.py` | Host-time breakdown of the profiled decode steps |
| `speculative_sweep_<scale>_frac<NNN>*.csv` | `run_speculative.py` | One row per (domain, gamma); gamma = 0 is the same-session greedy baseline. tau, per-position acceptance `acc_pos_i`, T_draft / T_verify per round, effective ITL, speedup, greedy-match count |
| `speculative_rounds_<scale>_frac<NNN>*.csv` | `run_speculative.py` | One row per speculative round: k and phase timings, for distributions and figures |
| `speculative_mismatches_<scale>_frac<NNN>*.json` | `run_speculative.py` | Every output that differed from plain greedy, with both runs' top-2 logits (empty list = all matched) |

All figures share one color meaning: **blue = GPU work, orange = PCIe host→GPU copies, aqua = CPU work**.

> **Large files:** Chrome traces are 9–16 MB each here (GitHub rejects files over 100 MB). The RTX 4090 traces in `results/pod_rtx4090/` are committed because Figure 1 is drawn from them; traces from local runs (`results/trace_*.json`) are gitignored and can be regenerated with `run_bubble_profiler.py`.

### Reproducing the Reported Results

The numbers in the report were collected on the two machines below. Absolute latencies depend on the GPU, PCIe link, host memory, and OS. On different hardware, expect the same *trends* (prefill speedup, decode slower than pure CPU at low residency, pinned > pageable, round time roughly flat in gamma), but not the same milliseconds.

| Component | Desktop (RTX 4070) | Server (RTX 4090, RunPod) |
| :--- | :--- | :--- |
| GPU | NVIDIA GeForce RTX 4070 (12 GB GDDR6X), PCIe Gen4 x16 | NVIDIA GeForce RTX 4090 (24 GB), PCIe Gen3 x16, attached to NUMA node 1 |
| CPU | Intel Core i9-12900K (benchmarks use 8 PyTorch CPU threads) | 80 logical CPUs, model not recorded (8 PyTorch CPU threads) |
| Host RAM | 32 GB DDR5-6000 | 251 GiB |
| OS / driver | Windows + WSL2 (Ubuntu 24.04.1 LTS, kernel 6.18.58.1-microsoft-standard-WSL2), NVIDIA driver 595.97 | Linux container, NVIDIA driver 595.112.07 |
| Software | Python 3.11, PyTorch 2.6.0+cu124, transformers 5.23.0 | PyTorch 2.6.0, transformers 5.23.0 (see `*_meta.json`) |
| Measured copy bandwidth | Pinned 18.5–21.6 GB/s, pageable 8.0–8.6 GB/s (link maximum 31.5 GB/s per direction) | Pinned 7.9 GB/s, pageable 4.6–4.7 GB/s (link maximum 15.75 GB/s per direction) |

Run order (the sweeps depend on the prompts; the other benchmarks do not):
1. `python scripts/setup_assets.py --scale <full|large>`
2. The commands above for that machine, in order. Keep the machine idle (no video playback or games): background load measurably lowers transfer bandwidth (~4% in our tests).

Approximate runtimes on the RTX 4070 desktop: residency sweep ~20 min, bubble profiler ~5 min, mixed-precision benchmark ~5 min (mostly model loading), each speculative sweep ~0.5–1.2 h; figures and validation take seconds.

> **Benchmark pitfall:** host buffers used for transfer benchmarks must hold real data. Untouched pageable buffers (`torch.empty`, never written) inflated pageable bandwidth by ~1.4× in our tests (11.2–11.9 vs. 8.0–8.4 GB/s), most likely because unwritten pages are backed by the OS zero page; pinned bandwidth was unaffected. `benchmark_layer_offload_config()` therefore fills host weights with random data first.

> **Combining results:** only compare or combine numbers measured **on the same machine**, and for pinned vs. pageable, in the same session (pageable timings varied between sessions on the RTX 4090). The autoregressive (gamma = 0) baseline for speculative-decoding speedups must be measured with the same offloaded model setup and hardware as the speculative runs. `run_speculative.py` does this automatically: it times plain greedy decoding on every prompt in the same session; never divide by the ITL from the residency sweep or the microbenchmark.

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
