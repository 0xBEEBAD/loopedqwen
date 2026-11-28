# Looped Qwen3.8-27B (`mlx-serve` & `vLLM` Plugins)

**Bringing `Inkling-2-Mini`'s recurrent latent-pass + native MTP architectural benefits to frozen `Qwen3.8-27B` via a `240 MB` (`0.23%` / `62.85M`-parameter) gated workspace adapter — with public HuggingFace weights and zero-fork plugins for both `mlx-serve` and `vLLM`.**

- **HuggingFace Weights & MTP Sidecar:** [`sliderforthewin/Looped-Qwen3.8-27B`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B)
- **Zero-Fork `mlx-serve` Plugin (`v26.11.4+`):** [`plugins/looped_qwen38/`](plugins/looped_qwen38/README.md) (`mlx-serve plugin install liblooped_qwen38.dylib --yes`)
- **Zero-Fork `vLLM` Plugin (`vllm.general_plugins`):** [`vllm_looped_qwen38/`](vllm_looped_qwen38/) (`pip install -e ./vllm_looped_qwen38`)

![Official 80k Benchmark Scorecard](assets/charts/01_hero_benchmark_comparison.png)

---

## Official `80k` Uncapped Public Benchmark Scorecard (`v3` `ckpt_final`)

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

> **Update (`LoopCD-Hidden` + `v3.1`):** Thanks to [`@beamivalice`](https://github.com/beamivalice) (author of [`sushi`](https://github.com/beamivalice/sushi)) for highlighting Apple's **LoopCD** paper ([`arXiv:2610.02185`](https://arxiv.org/abs/2610.02185)) and adding `LoopCD` support to `mlx-serve` ([`ddalcu/mlx-serve#1348`](https://github.com/ddalcu/mlx-serve/pull/1348)). Adding `LoopCD-Hidden` (`0` extra FLOPs, `0` extra cache) at `T=3` (`ω=0.15, ref="prev"`) lifts `v3.1` **`+3.2 pp` across `314` thinking items (`+15 / -5`)** and is now the default in `vllm_looped_qwen38`. See [docs/V31_AND_LOOPCD_REVIEW.md](docs/V31_AND_LOOPCD_REVIEW.md) for the full isolated ablation.

---

## Twice the Core Depth — Half the Surface Tokens

![Token Compression and MTP Speed Parity](assets/charts/02_speed_and_latency_breakthrough.png)

1. **52%–71% Reasoning Token Compression:** Looping middle layers `24..39` (`16` hybrid GatedDeltaNet + Gated Attention blocks) shifts iterative refinement into 5120-d latent representations, cutting visible Chain-of-Thought tokens by more than half across `LiveCodeBench v6` (`31.6k → 13.1k`/`15.1k`), `AIME 2024` (`20.2k → 9.5k`), and `MMLU-Pro` (`5.0k → 1.6k`).
2. **Calibrated BF16 MTP Speculative Decoding:** Calibrating Qwen3.8's native 1-layer BF16 Multi-Token Prediction (`MTP`) head (`model-mtp.safetensors`) on `LoopedQwen38`'s pre-norm hidden states achieves **`3.57` accepted draft tokens/round (`4.57` tok/step)** — delivering **`36.7 tok/s`** single-stream at `T=2` vs. **`37.1 tok/s`** at `T=1` on Apple M5 Max (`99%` per-token throughput parity).

![Selective T=3 Depth Scaling & v3.1 Recovery](assets/charts/03_depth_scaling_and_efficiency.png)

---

## Architecture & Zero-Fork Serving Plugins

![Architecture and Zero-Fork Serving Plugins](assets/charts/04_architecture_and_training_card.png)

### 1. Apple Silicon (`mlx-serve v26.11.4+` Dynamic Plugin — No Fork Required)

```bash
# Install the prebuilt macOS arm64 plugin into ~/.mlx-serve/plugins/
mlx-serve plugin install liblooped_qwen38.dylib --yes

# Enable external plugins if not already enabled
echo '{"enabled": true}' > ~/.mlx-serve/plugins.json

# Export a zero-copy symlinked pack over mlx-community/Qwen3.8-27B-4bit (or -8bit)
python3 scripts/export_mlx_serve_pack.py \
  --base-model ~/.cache/huggingface/hub/models--mlx-community--Qwen3.8-27B-4bit/snapshots/<hash> \
  --adapter ckpt_final.safetensors \
  --mtp model-mtp.safetensors \
  --out ./Looped-Qwen3.8-27B-4bit-pack \
  --num-passes 2

# Serve with native Metal GatedDeltaNet + BF16 MTP speculative decoding (set LOOPED_QWEN38_NUM_PASSES=3 for T=3)
mlx-serve serve --model "$PWD/Looped-Qwen3.8-27B-4bit-pack" --port 8080
```

### 2. NVIDIA CUDA GPUs (`vLLM` `general_plugins` Package — No Fork Required)

```bash
pip install -e ./vllm_looped_qwen38

# Defaults to T=3 + LoopCD-Hidden (omega=0.15, ref="prev")
VLLM_LOOPED_CKPT=/path/to/v3.1/ckpt_200.safetensors \
vllm serve Qwen/Qwen3.8-27B \
  --hf-overrides '{"architectures": ["LoopedQwen3_5ForCausalLM"]}' \
  --dtype bfloat16 \
  --max-model-len 81920
```

---

## Repository Map

- [`plugins/looped_qwen38/`](plugins/looped_qwen38/README.md) — Standalone zero-fork `mlx-serve v26.11.4+` Zig plugin (`liblooped_qwen38.dylib`)
- [`vllm_looped_qwen38/`](vllm_looped_qwen38/) — Standalone zero-fork `vLLM` Python plugin (`vllm.general_plugins`)
- [`looped_qwen38.py`](looped_qwen38.py) & [`speculative.py`](speculative.py) — Reference MLX `gated_workspace` wrapper, log-space WY GatedDeltaNet chunk scan, and `Qwen38MTPHead`
- [`train_loop.py`](train_loop.py), [`train_rlvr.py`](train_rlvr.py), [`train_drafter.py`](train_drafter.py) — Stage 1 SFT, Stage 2 GRPO RLVR, and BF16 MTP drafter training
- [`runs/v3_bugopt/V3_SCORECARD.md`](runs/v3_bugopt/V3_SCORECARD.md) — Complete `80k` uncapped external benchmark scorecard and ablations
- [`scripts/generate_release_charts.py`](scripts/generate_release_charts.py) & [`scripts/generate_twitter_cards.py`](scripts/generate_twitter_cards.py) — Reproducible SVG + 2× Retina PNG chart & 16:9 X card generators
- [`release/HUGGINGFACE_MODEL_CARD.md`](release/HUGGINGFACE_MODEL_CARD.md) & [`release/ANNOUNCEMENT_DRAFTS.md`](release/ANNOUNCEMENT_DRAFTS.md) — HuggingFace model card and social launch drafts
