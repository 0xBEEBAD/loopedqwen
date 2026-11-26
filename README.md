# Looped Qwen3.8-27B on Apple Silicon (`MLX` + `mlx-serve`)

**Retrofitting recurrent test-time depth (`gated_workspace`, 62.8M params / 0.23% of 27B) onto frozen 8-bit `Qwen3.8-27B` — trained in 600 steps on a single 128 GB Mac, paired with a calibrated BF16 MTP drafter and a native Zig `mlx-serve` plugin.**

At **`T=2`**, `LoopedQwen38` v2 (`ckpt_600`) beats both **stock `Qwen3.8-27B` (`T=1`)** and **unmodified base `Inkling-2-Mini` (`3p`)** on **HumanEval+ (`93.3%`)**, gains **`+4.4 pp` on zero-shot AIME 2022–24 (`+10.0 pp` at `T=3` on AIME 2024 with zero AIME training data)**, and **answers faster end-to-end than stock `T=1`** for a single user (`36.7` vs `37.1 tok/s` with calibrated BF16 MTP + `4%–51%` fewer tokens across public suites).

![Public Benchmark Scorecard](assets/charts/01_hero_benchmark_comparison.png)

---

## Headline Public Results (`ckpt_600` · Greedy `pass@1`, Third-Party Suites Only)

| Public Benchmark | Stock `Qwen3.8-27B` (`T=1`) | **Looped v2 `T=2`** (`ckpt_600`) | Looped v2 `T=3` (`ckpt_600`) | Base `Inkling-2-Mini` (`3p`) | `T=2` Wall-Clock vs `T=1` *(B=1 M5 Max)* |
|---|---:|---:|---:|---:|---|
| **HumanEval+ (`n=164`, 80×, `<think>`)** | `150/164` (`91.5%`, `725` tok) | **`153/164` (`93.3%`, `+1.8 pp`)** | `150/164` (`91.5%`) | `148/164` (`90.2%`) | **`18% faster`** (`16.1 s` vs `19.5 s`) |
| **MBPP+ (`n=378`, 80×, `<think>`)** | `312/378` (`82.5%`, `589` tok) | **`313/378` (`82.8%`, `+0.3 pp`)** | — | *queued overnight* | `~1.0×` (`16.3 s` vs `15.9 s`) |
| **AIME 2022–2024 (`n=90`, `4k` cap, OOD)** | `46/90` (`51.1%`, `3,377` tok) | **`50/90` (`55.6%`, `+4.4 pp`)** | **`50/90` (`55.6%`, `-19%` caps)** | *queued (`16k` grid)* | **`3% faster`** (`88.4 s` vs `91.0 s`) |
| **↳ AIME 2024 (`n=30`, `4k` cap, OOD)** | `16/30` (`53.3%`) | **`18/30` (`60.0%`, `+6.7 pp`)** | **`19/30` (`63.3%`, `+10.0 pp`)** | *queued (`16k` grid)* | Monotonic `T=1 → 2 → 3` scaling |
| **GSM8K Visible CoT (`n=45`, `1024`-tok)** | `44/45` (`97.8%`, `398` tok) | **`45/45` (`100.0%`, `-50%` tok)** | **`45/45` (`100.0%`)** | `485/500` (`97.0%`) | **`1.9× faster`** (`5.5 s` vs `10.7 s`) |
| **LiveCodeBench v6 (`n=175`, `3k` cap)** | `93/175` (`53.1%`, `42` caps) | **`90/168` (`53.6%`, `+0.5 pp`)** | *`16k` grid running* | *queued (`16k` grid)* | `16k` uncapped grid running overnight |
| **MBPP+ Direct (`n=378`, thinking off)** | **`293/378` (`77.5%`, `9` caps)** | `284/378` (`75.1%`, **`0` caps**, `-51%` tok) | — | *queued overnight* | **`2.0× faster`** (`1.35 s` vs `2.71 s`) |
| **HumanEval+ Direct (`n=164`, thinking off)** | **`154/164` (`93.9%`, `3` caps)** | `142/164` (`86.6%`, **`1` cap**, `-20%` tok) | — | *queued overnight* | **`19% faster`** (`5.55 s` vs `6.83 s`) |

> **Full 3-way comparable grid running now** across 3 Macs (M5 Max + M2 Max + M1 Ultra): `16k AIME 2024 & 2025 (60)`, `16k GPQA Diamond (198)`, `16k LiveCodeBench v6 (175)`, and unmodified **base `Inkling-2-Mini`** on the exact same prompts and graders. See [runs/V2_SCORECARD.md](runs/V2_SCORECARD.md) for full breakdowns and raw JSONL evidence.

---

## Twice the Core Depth — Yet Faster to Every Answer

![End-to-End Time to Answer and Token Compression](assets/charts/02_speed_and_latency_breakthrough.png)

A common knock against recurrent-depth ("looped") LLMs is that looping costs extra FLOPs per token. Two co-designed pieces flip that trade-off here:

1. **Calibrated BF16 MTP Keeps `T=2` at `99%` of Base Speed:** Calibrating Qwen3.8's native 1-layer BF16 MTP head on `LoopedQwen38`'s pre-norm hidden states achieves **`3.57` draft tokens accepted per round (`4.57` tokens/step)** at `T=2` — delivering **`36.7 tok/s`** single-stream on M5 Max vs. **`37.1 tok/s`** for stock `T=1` with **100% bit-exact greedy parity**.
2. **Latent Reasoning Compresses Output Length:** Shifting intermediate computation into hidden states cuts tokens by **`18.5%` on HumanEval+**, **`50%` on GSM8K CoT**, and **`51%` on MBPP+ Direct** — so wall-clock time-to-answer is **net faster** than stock `Qwen3.8-27B`.

![Selective T=3 Depth Scaling](assets/charts/03_depth_scaling_and_efficiency.png)

---

## Architecture & Three-Way Model Comparison

![Three-Way Model Comparison and Architecture](assets/charts/04_architecture_and_training_card.png)

- **Exact `T=1` Identity, Non-Collapsed `T ≥ 2`:** `WorkspaceEntry` interpolates the full 5120-d RMS-matched core state `s_{p-1}` against the frozen prelude `anchor` with zero-init gates and `(pass_idx, remaining_passes)` conditioning across 16 `CrossPassMixer`s and pass-gated rank-16 LoRAs.
- **Log-Space WY Matrix-Parallel GatedDeltaNet Scan:** Replaced MLX's sequential token-by-token GatedDeltaNet training loop with a checkpointed log-space WY block scan (**12.2× faster per layer**, `<1e-8` gradient parity) + 64-token chunked `lm_head` CE & top-128 sparse KL retention across `T ∈ {2, 3, 4}` — fitting in **`47.68 GB` peak RAM** on a single Mac.
- **Zero Base-Weight Duplication:** The distributable release is just **`~1.0 GB`** (`240 MB` `ckpt_600.safetensors` + `790 MB` calibrated BF16 `model-mtp.safetensors`) symlinked alongside any local `Qwen3.8-27B-8bit` checkpoint.

---

## Quickstart (`mlx-serve` on Apple Silicon)

```bash
# 1. Patch & build mlx-serve with native LoopedQwen38 support (Zig 0.17.1)
cp patches/mlx-serve-looped-qwen38/looped.zig <mlx-serve>/src/plugins/qwen3_5/looped.zig
python patches/mlx-serve-looped-qwen38/apply_patch.py <mlx-serve>
(cd <mlx-serve> && zig build check && zig build -Doptimize=ReleaseFast)

# 2. Export a zero-copy symlinked pack (base 8-bit Qwen3.8-27B + ckpt_600 + calibrated BF16 MTP)
python scripts/export_mlx_serve_pack.py \
  --base-model models/Qwen3.8-27B-8bit \
  --checkpoint runs/v2_coder/ckpt_600.safetensors \
  --mtp runs/v2_coder/model-mtp.safetensors \
  --out runs/v2_coder/mlx_serve_pack

# 3. Serve at T=2 (switch num_passes to 1, 2, or 3 on the fly — no extra packs)
<mlx-serve>/zig-out/bin/mlx-serve \
  --model "$PWD/runs/v2_coder/mlx_serve_pack" \
  --host 127.0.0.1 --port 11234 --max-concurrent 24 --timeout 14400 \
  --config-overrides '{"looped_qwen":{"num_passes":2}}'
```

---

## Honest Caveats & Trade-Offs

- **`T=2` is the recommended default; `T=3` is selective:** `T=3` gave a strong monotonic jump on zero-shot AIME 2024 (`53.3% → 60.0% → 63.3%`) and cut AIME cap hits `-19%`, whereas HumanEval+ peaked at `T=2` (`93.3%` vs `91.5%` at `T=3`).
- **Use `T=2` with `<think>` enabled; keep `T=1` for no-think Direct coding:** With `<think>` on, `T=2` wins across every completed public benchmark (`HumanEval+ +1.8 pp`, `MBPP+ +0.3 pp`, `AIME 2022–24 +4.4 pp`, `AIME 2024 +6.7 pp → +10.0 pp at T=3`). With thinking disabled, `T=2` aggressively strips inline comments/prose (`-20%` to `-51%` tokens, fewer caps) and trails stock `T=1` on `MBPP+ Direct` (`-2.4 pp`) and `HumanEval+ Direct` (`-7.3 pp`). Because `T=1` is bit-identical to stock Qwen3.8, you can switch per mode with zero extra weights.
- **Dense 27B vs. MoE footprint:** `LoopedQwen38` wraps a 27B dense 8-bit backbone (`~29.8 GB`) vs. `Inkling-2-Mini`'s `~20 GB` sparse MoE (`3.4B–5.4B` active).

---

## Repository Map

- [`looped_qwen38.py`](looped_qwen38.py) — v2 `gated_workspace` model wrapper, log-space WY GatedDeltaNet chunk scan, `MTP` & `DFlash2` hooks
- [`speculative.py`](speculative.py) — $O(1)$ zero-copy `ArraysCache` + `KVCache` rollback, `Qwen38MTPHead`, `DFlashTargetAdapter`
- [`train_loop.py`](train_loop.py) & [`train_drafter.py`](train_drafter.py) — Single-Mac MLX loop trainer & BF16 MTP drafter calibrator
- [`patches/mlx-serve-looped-qwen38/`](patches/mlx-serve-looped-qwen38/README.md) — Native Zig `qwen3_5` plugin (`looped.zig` + `apply_patch.py`)
- [`scripts/generate_release_charts.py`](scripts/generate_release_charts.py) & [`scripts/generate_twitter_cards.py`](scripts/generate_twitter_cards.py) — Reproducible SVG + 2× Retina PNG chart & 16:9 X card generators
- [`runs/V2_SCORECARD.md`](runs/V2_SCORECARD.md) — Complete scorecard, SHA-256 provenance, and raw per-item JSONL results
- [`release/HUGGINGFACE_MODEL_CARD.md`](release/HUGGINGFACE_MODEL_CARD.md) & [`release/ANNOUNCEMENT_DRAFTS.md`](release/ANNOUNCEMENT_DRAFTS.md) — Public model card and announcement drafts
