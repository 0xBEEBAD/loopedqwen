# Looped Qwen3.8-27B (`mlx-serve`, Pure `mlx-lm`, & `vLLM`)

**Bringing `Inkling-2-Mini`'s recurrent latent-pass + native MTP architectural benefits to frozen `Qwen3.8-27B` via a `240 MB` (`0.23%` / `62.85M`-parameter) gated workspace adapter — with public HuggingFace weights and zero-fork plugins for Apple Silicon (`mlx-serve` & `mlx-lm`) and NVIDIA CUDA (`vLLM`).**

- **HuggingFace Weights & MTP Sidecar:** [`sliderforthewin/Looped-Qwen3.8-27B`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B)
- **macOS Installer & Prebuilt `.dmg` / `.dylib`:** [GitHub Releases (`v3.1.0`)](https://github.com/jasontitus/loopedqwen/releases/latest)
- **Zero-Fork `mlx-serve` Plugin (`v26.11.4+`):** [`plugins/looped_qwen38/`](plugins/looped_qwen38/README.md) (`T=3 + LoopCD-Hidden + BF16 MTP`)
- **Zero-Fork `vLLM` Plugin (`vllm.general_plugins`):** [`vllm_looped_qwen38/`](vllm_looped_qwen38/README.md) (auto-downloads `v3.1` adapter)

![Official 80k Benchmark Scorecard](assets/charts/01_hero_benchmark_comparison.png)

---

## Quickstart — Run in One Command

### Option A: Apple Silicon Mac (`mlx-serve` — Works with Homebrew & Existing `Qwen3.8` Installs)

Already use `brew install mlx-serve` (or `MLX-Serve.app`) and already pulled `Qwen 3.8`? Or starting fresh on a Mac? Run **one script** (zero Python `pip` packages needed):

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_mac.sh | bash
```

What this does automatically:
1. **Reuses your existing `mlx-serve`** (`/opt/homebrew/bin/mlx-serve` or `MLX-Serve.app`), or installs `mlx-serve v26.11.4+` via Homebrew / standalone release if missing.
2. **Installs & conformance-checks `liblooped_qwen38.dylib`** (`v0.3.1` with `LoopCD-Hidden` + calibrated BF16 MTP) into `~/.mlx-serve/plugins/`.
3. **Reuses any `Qwen3.8-27B` already in `~/.mlx-serve/models/` or `~/.cache/huggingface/hub/` with `0 GB` base re-download** (otherwise pulls `4-bit` on `<36 GB` Macs, `6-bit` on `36–47 GB` Macs, or `8-bit` on `48 GB+` Macs).
4. **Downloads the `240 MB` `v3.1` adapter + `810 MB` calibrated BF16 MTP sidecar**, creates a zero-copy pack at `~/.mlx-serve/models/Looped-Qwen3.8-27B`, and starts `http://127.0.0.1:11234`.

Once installed, `Looped-Qwen3.8-27B` works everywhere in `mlx-serve`:

```bash
mlx-serve run Looped-Qwen3.8-27B               # interactive terminal chat
mlx-serve serve                                # on-demand server + Web UI + MLX-Serve.app
mlx-serve launch claude                        # run Claude Code / Codex / OpenCode against it
~/.local/bin/looped-qwen --passes 2 --omega 0  # switch recurrent passes (T=1/2/3) or LoopCD
```

*(Prefer a graphical disk image? Download **`Looped-Qwen3.8-Mac-Installer.dmg`** from [Releases](https://github.com/jasontitus/loopedqwen/releases/latest) and open `Install Looped Qwen3.8.command`.)*

---

### Option B: Apple Silicon Mac — Pure Python (`mlx-lm`, No `mlx-serve` Binary)

Want to run purely in Python (`mlx` + `mlx-lm`) without installing `mlx-serve`?

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_mac.sh | bash -s -- --python
```

Or from a local `git clone` (automatically reuses any `Qwen3.8-27B` cached in `~/.mlx-serve/models` or `~/.cache/huggingface/hub`):

```bash
pip install -r requirements.txt
python3 scripts/run_mlx.py --prompt "Find all positive integers n such that n^2 + 19n + 89 is a perfect square."
```

---

### Option C: NVIDIA CUDA GPUs (`vLLM` — 1-Line Auto-Installer, 2-Line `pip`, or `Docker`)

**1. One-line CUDA installer** (detects GPU count & VRAM: selects `BF16` on `80 GB+` H100/H200/A100, or `FP8` on `48 GB` L40S/A6000 and `2×24 GB` RTX 4090s with automatic `--tensor-parallel-size`):

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_cuda.sh | bash
```

**2. Existing `vLLM` environment (2 commands — `v3.1` adapter auto-downloads from HuggingFace):**

```bash
pip install "git+https://github.com/jasontitus/loopedqwen.git#subdirectory=vllm_looped_qwen38"

# 80 GB+ GPU (BF16) — swap to Qwen/Qwen3.8-27B-FP8 on 48 GB GPUs (or add --tensor-parallel-size 2 on 2x24 GB):
vllm serve Qwen/Qwen3.8-27B \
  --hf-overrides '{"architectures":["LoopedQwen3_5ForCausalLM"]}' \
  --dtype bfloat16 \
  --max-model-len 81920
```

**3. Docker:**

```bash
docker build -f docker/vllm_looped/Dockerfile -t looped-qwen38-vllm .
docker run --gpus all --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/workspace/.cache/huggingface \
  looped-qwen38-vllm
```

---

## Official `80k` Uncapped Public Benchmark Scorecard (`v3` / `v3.1` + `LoopCD`)

Evaluated under official `Qwen3.8` sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `max_tokens=80,000`) on EvalScope (`LiveCodeBench v6`, `AIME 2024`, `AIME 2025`, `GPQA Diamond`, `MMLU-Pro`) and greedy `pass@1` on EvalPlus (`HumanEval+`, `MBPP+`, `HumanEvalFix`), alongside unmodified **Base `Inkling-2-Mini` (`3p`)** on `mlx-serve v26.11.4`:

| Public Benchmark | `Qwen3.8-27B` (`T=1`) | Looped Unguided (`T=2` / `T=3`, `ω=0`) | **Looped + `LoopCD-Hidden` / `v3.1` Best** | Base `Inkling-2-Mini` (`3p`) | Token Delta (`T=1 → Looped`) |
|---|---:|---:|---:|---:|---:|
| **LiveCodeBench v6** (`175`, `80k`) | `72.6%` (`31,566` tok) | `73.1%` (`T=2`) / **`78.9%` (`15,117` tok, `T=3`)** | `73.3% →` **`85.0%`** *(`v3.1 T=2`, `n=60` @ `64k`)*;<br>`56.7% →` **`80.0%`** *(`T=3 + LoopCD`, `n=60` @ `24k`)* | **`82.3%`** (`23,205` tok) | **`-52%` to `-58%` tok** (`-35%` vs Ink) |
| **AIME 2024** (`30`, `80k`) | `93.3%` (`20,184` tok) | **`96.7%` (`9,526` tok `T=2` / `11,477` tok `T=3`, `0` caps)** | `83.3% →` **`93.3%` @ `24k`** *(`v3.1 T=2 + LoopCD`, `9,009` tok)* | — | **`-53%` tok** |
| **AIME 2025** (`30`, `80k`) | **`90.0%`** (`19,567` tok)<br>*(`73.3%` @ `24k`)* | `86.7%` (`12,255` tok `v3 T=3`; `9,137` tok `v3.1 T=3`) | `73.3% →` **`90.0%` @ `24k`** *(`v3.1 T=3 + LoopCD`, `9,957` tok)*;<br>`90.0% →` **`93.3%` @ `64k`** *(`v3.1 ckpt_300 T=2`)* | **`96.7%`** (`17,158` tok) | **`-49%` tok** |
| **MMLU-Pro** (`500`, `80k`) | `82.2%` (`4,968` tok) | `80.0%` (`T=2`) / **`83.2%` (`1,580` tok, `T=3`)** | `86.0% →` **`89.3%`** *(`v3 T=3 + LoopCD`, `n=150` @ `24k`, `1,432` tok)* | — | **`-68%` to `-69%` tok** |
| **HumanEvalFix** (`164`, `<think>`) | **`98.8%`** (`2,289` tok) | `93.3%` (`T=2`) / `95.1%` (`254` tok, `T=3`) | **`97.0%` (`159/164`)** *(`v3 T=3 + LoopCD`, `223` tok)*;<br>**`96.3%`** *(`v3 T=2 + LoopCD` & `v3.1 T=4`)* | — | **`-90%` tok** |
| **HumanEval+ (`<think>`)** (`164`, greedy) | `81.7%` (`1,878` tok) | `82.3%` (`T=2`) / **`82.9%` (`640` tok, `T=3`)** | **`82.9%`** (`640` tok) | **`90.2%`** *(med. effort)* | **`-66%` tok** |
| **MBPP+ Direct** (`378`, no-think) | `77.5%` (`108` tok) | **`79.6%` (`93` tok, `T=2`, `+2.1 pp`)** | **`79.6%`** *(`ω=0` on Direct)* | `77.8%` (`395` tok) | **`-14%` vs Base** (`-76%` vs Ink) |
| **HumanEval+ Direct** (`164`, no-think) | `79.9%` (`255` tok) | **`81.7%` (`254` tok, `T=2`, `+1.8 pp`, `0` caps)** | **`81.7%`** *(`ω=0` on Direct)* | **`82.9%`** (`562` tok) | `-0.6%` vs Base (`-55%` vs Ink) |
| **MBPP+ (`<think>`)** (`378`, greedy) | **`83.6%`** (`2,254` tok) | `83.1%` (`810` tok `T=2` / `707` tok `T=3`) | `83.1%` *(ties `24k` Base `83.1%`)* | `81.2%` (`499` tok) | **`-64%` to `-69%` tok** |
| **GPQA Diamond** (`198`, `80k`) | **`86.9%`** (`18,655` tok)<br>*(`80.8%` @ `24k`)* | `80.8%` (`4,740` tok `T=2`) / `82.3%` (`4,940` tok `T=3`) | **Ties `24k` Base `80.8%`** in `3.6×` fewer tok;<br>`Gate-50`: `68% →` **`80%`** *(`T=3 + LoopCD`)* & **`82%`** *(`T=4`)* | `86.6%` *(pub)* (`87.5%` @ `63/72`, `10,409` tok) | **`-73%` tok** |

> **Update (`LoopCD-Hidden` + `v3.1`):** Thanks to [`@beamivalice`](https://github.com/beamivalice) (author of [`sushi`](https://github.com/beamivalice/sushi)) for highlighting Apple's **LoopCD** paper ([`arXiv:2610.02185`](https://arxiv.org/abs/2610.02185)) and adding `LoopCD` support to `mlx-serve` ([`ddalcu/mlx-serve#1348`](https://github.com/ddalcu/mlx-serve/pull/1348)). Adding `LoopCD-Hidden` (`0` extra FLOPs, `0` extra cache) at `T=3` (`ω=0.15, ref="prev"`) lifts `v3.1` **`+3.2 pp` across `314` thinking items (`+15 / -5`)** and is now built into **both** `liblooped_qwen38.dylib` (`mlx-serve`) and `vllm_looped_qwen38` (`vLLM`). See [`docs/V31_AND_LOOPCD_REVIEW.md`](docs/V31_AND_LOOPCD_REVIEW.md) for the full isolated ablation.

---

## Twice the Core Depth — Half the Surface Tokens

![Token Compression and MTP Speed Parity](assets/charts/02_speed_and_latency_breakthrough.png)

1. **52%–71% Reasoning Token Compression:** Looping middle layers `24..39` (`16` hybrid GatedDeltaNet + Gated Attention blocks) shifts iterative refinement into 5120-d latent representations, cutting visible Chain-of-Thought tokens by more than half across `LiveCodeBench v6` (`31.6k → 13.1k`/`15.1k`), `AIME 2024` (`20.2k → 9.5k`), and `MMLU-Pro` (`5.0k → 1.6k`).
2. **Calibrated BF16 MTP Speculative Decoding:** Calibrating Qwen3.8's native 1-layer BF16 Multi-Token Prediction (`MTP`) head (`model-mtp.safetensors`) on `LoopedQwen38`'s pre-norm hidden states achieves **`3.57` accepted draft tokens/round (`4.57` tok/step)** — delivering **`36.7 tok/s`** single-stream at `T=2` vs. **`37.1 tok/s`** at `T=1` on Apple M5 Max (`99%` per-token throughput parity).

![Selective T=3 Depth Scaling & v3.1 Recovery](assets/charts/03_depth_scaling_and_efficiency.png)

---

## Building From Source & Running Tests (No 27B Download Required)

![Architecture and Zero-Fork Serving Plugins](assets/charts/04_architecture_and_training_card.png)

```bash
# 1. Build the macOS arm64 Zig plugin from source (auto-fetches mlx-serve-plugin-kit-26.11.4 + Zig 0.17.0)
./plugins/looped_qwen38/build_from_source.sh

# 2. Run miniature MLX & vLLM architectural invariant suites (< 50 MB RAM, no model weights needed)
python3 tests/test_flash_loop_invariants.py
python3 tests/test_vllm_flash_plugin.py
```

---

## Repository Map

- [`install_mac.sh`](install_mac.sh) & [`scripts/build_mac_dmg.sh`](scripts/build_mac_dmg.sh) — One-command Apple Silicon installer (`mlx-serve` & `--python` modes) and `.dmg` builder
- [`install_cuda.sh`](install_cuda.sh) & [`docker/vllm_looped/Dockerfile`](docker/vllm_looped/Dockerfile) — One-command NVIDIA CUDA (`vLLM`) installer and Docker image
- [`plugins/looped_qwen38/`](plugins/looped_qwen38/README.md) — Standalone zero-fork `mlx-serve v26.11.4+` Zig plugin (`liblooped_qwen38.dylib` `v0.3.1` with `LoopCD-Hidden` + `BF16 MTP`)
- [`vllm_looped_qwen38/`](vllm_looped_qwen38/README.md) — Standalone zero-fork `vLLM` Python plugin (`vllm.general_plugins`) for `Qwen3.8-27B` and `Qwen3.8-Flash-Next`
- [`scripts/export_mlx_serve_pack.py`](scripts/export_mlx_serve_pack.py) & [`scripts/run_mlx.py`](scripts/run_mlx.py) — Zero-copy `mlx-serve` pack exporter and pure-Python `mlx-lm` runner
- [`looped_qwen38.py`](looped_qwen38.py), [`looped_qwen38_flash.py`](looped_qwen38_flash.py), & [`speculative.py`](speculative.py) — MLX `gated_workspace` wrappers (`Qwen3.8-27B` & `Qwen3.8-Flash-Next`), log-space WY GatedDeltaNet chunk scan, and MTP/DFlash2 speculative decoding
- [`train_loop.py`](train_loop.py), [`scripts/train_flash_loop.py`](scripts/train_flash_loop.py), & [`train_drafter.py`](train_drafter.py) — Stage 1 SFT, Stage 2 RLVR, and BF16 MTP drafter training
- [`runs/v3_bugopt/V3_SCORECARD.md`](runs/v3_bugopt/V3_SCORECARD.md) & [`docs/V31_AND_LOOPCD_REVIEW.md`](docs/V31_AND_LOOPCD_REVIEW.md) — Complete `80k` benchmark scorecard and `v3.1 + LoopCD` ablations
