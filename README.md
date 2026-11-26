# Looped Qwen3.8-27B on Apple Silicon (`MLX` + `mlx-serve`)

**Retrofitting recurrent test-time depth (`gated_workspace`, 62.8M params) onto frozen 8-bit `Qwen3.8-27B` — trained in 600 steps on a single 128 GB Mac, paired with a calibrated BF16 MTP drafter and a native Zig `mlx-serve` plugin.**

At **`T=2`**, `LoopedQwen38` v2 (`ckpt_600`) beats both **stock `Qwen3.8-27B` (`T=1`)** and **base `Inkling-2-Mini` (`3p`)** on HumanEval+ (`93.3%`), gains **`+4.4 pp` on zero-shot AIME (`+10.0 pp` at `T=3` on AIME 2024 with zero AIME training data)**, and **answers faster end-to-end than stock `T=1`** for a single user (`36.7` vs `37.1 tok/s` with calibrated BF16 MTP + `18.5%–78%` shorter `<think>` chains).

![Benchmark Scorecard](assets/charts/01_hero_benchmark_comparison.png)

---

## Headline Results (`ckpt_600` · Greedy `pass@1`)

| Benchmark | Stock `Qwen3.8-27B` (`T=1`) | **Looped v2 `T=2`** (`ckpt_600`) | Looped v2 `T=3` (`ckpt_600`) | Base `Inkling-2-Mini` (`3p`) | `T=2` Interactive Latency vs `T=1` *(M5 `mlx-serve` + MTP)* |
|---|---:|---:|---:|---:|---|
| **HumanEval+ (`n=164`, 80×)** | `150/164` (`91.5%`, `725` tok) | **`153/164` (`93.3%`, `+1.8 pp`)** | `150/164` (`91.5%`) | `148/164` (`90.2%`) | **`18% faster`** (`16.1 s` vs `19.5 s`) |
| **AIME 2022–2024 (`n=90`, `4k` cap, OOD)** | `46/90` (`51.1%`, `3,377` tok) | **`50/90` (`55.6%`, `+4.4 pp`)** | **`50/90` (`55.6%`, `-19%` caps)** | *queued (`16k` grid)* | **`3% faster`** (`88.4 s` vs `91.0 s`) |
| **↳ AIME 2024 (`n=30`, `4k` cap, OOD)** | `16/30` (`53.3%`) | **`18/30` (`60.0%`, `+6.7 pp`)** | **`19/30` (`63.3%`, `+10.0 pp`)** | *queued (`16k` grid)* | Monotonic `T=1 → 2 → 3` depth scaling |
| **GSM8K Visible CoT (`n=45`, `1024`-tok)** | `44/45` (`97.8%`, `398` tok) | **`45/45` (`100.0%`, `-50%` tok)** | **`45/45` (`100.0%`)** | `485/500` (`97.0%`) | **`1.9× faster`** (`5.5 s` vs `10.7 s`) |
| **Coding Test — Think (`n=100`, held-out)** | `86/100` (`86.0%`, `1,304` tok) | **`100/100` (`100.0%`, `-78%` tok)** | **`100/100` (`100.0%`)** | — | **`4.5× faster`** (`7.8 s` vs `35.1 s`) |
| **Coding Test — Direct (`n=100`, held-out)** | `85/100` (`85.0%`, `218` tok) | **`100/100` (`100.0%`, `-6%` tok)** | **`100/100` (`100.0%`)** | — | **`5% faster`** (`5.6 s` vs `5.9 s`) |
| **LiveCodeBench v6 (`n=175`, `3k` cap)** | `93/175` (`53.1%`, `42` caps) | **`90/168` (`53.6%`, `+0.5 pp`)** | *finishing (`16k` running)* | *queued (`16k` grid)* | `16k` uncapped grid running overnight |

> **Full comparable leaderboard grid running now** across 3 Macs (M5 Max + M2 Max + M1 Ultra): `HumanEval+ Direct (164)`, `MBPP+ Direct & Think (378)`, `16k AIME 2024 & 2025 (60)`, `16k GPQA Diamond (198)`, `16k LiveCodeBench v6 (175)`, and unmodified **base `Inkling-2-Mini`** on the exact same prompts and graders. See [runs/V2_SCORECARD.md](runs/V2_SCORECARD.md) for live numbers and raw JSONL evidence.

---

## Why `T=2` Runs Faster End-to-End Than Stock `T=1`

![Speed and End-to-End Latency](assets/charts/02_speed_and_latency_breakthrough.png)

A common knock against recurrent-depth ("looped") LLMs is that looping costs extra FLOPs per token. Two co-designed pieces flip that trade-off here:

1. **Joint `LoopMTP` Training + 400-Step BF16 MTP Calibration:** Qwen3.8 ships with a native 1-layer Multi-Token Prediction (MTP) head. Calibrating it on `LoopedQwen38`'s pre-norm coda hidden states pushes `mlx-serve` MTP acceptance to **`3.57` draft tokens accepted per round (`4.57` tokens/step)** at `T=2` — lifting M5 Max single-stream decode from `11.0 tok/s` (Python) to **`36.7 tok/s`**, virtually matching stock `T=1` (`37.1 tok/s`) with **100% bit-exact greedy parity**.
2. **Latent Reasoning Compresses `<think>` Chains:** Because multi-step planning shifts into the recurrent hidden state, `T=2` uses **18.5% fewer tokens on HumanEval+**, **50% fewer on GSM8K CoT**, and **78% fewer on held-out coding** — so wall-clock time-to-answer is **net faster** than stock `Qwen3.8-27B`.

![Depth Scaling and Token Efficiency](assets/charts/03_depth_scaling_and_efficiency.png)

---

## Architecture & Single-Mac Engineering

![Architecture and Training Card](assets/charts/04_architecture_and_training_card.png)

- **Exact `T=1` Identity, Non-Collapsed `T ≥ 2`:** `WorkspaceEntry` interpolates the full 5120-d RMS-matched core state `s_{p-1}` against the frozen prelude `anchor` with zero-init gates and `(pass_idx, remaining_passes)` conditioning across 16 `CrossPassMixer`s and pass-gated rank-16 LoRAs.
- **Log-Space WY Matrix-Parallel GatedDeltaNet Scan:** Replaced MLX's sequential token-by-token GatedDeltaNet training loop with a checkpointed log-space WY block scan (**12.2× faster per layer**, `<1e-8` gradient parity, immune to float32 `1/g` VJP underflow) + 64-token chunked `lm_head` CE & top-128 sparse KL retention across all depths `T ∈ {2, 3, 4}`.
- **Zero Base-Weight Duplication:** The distributable release is just **`~1.0 GB`** (`240 MB` `ckpt_600.safetensors` + `790 MB` calibrated BF16 `model-mtp.safetensors`) symlinked alongside any local `Qwen3.8-27B-8bit` checkpoint.

---

## Quickstart (`mlx-serve` on Apple Silicon)

```bash
# 1. Patch & build mlx-serve with native LoopedQwen38 support (Zig 0.17.1, CPU-only build)
cp patches/mlx-serve-looped-qwen38/looped.zig <mlx-serve>/src/plugins/qwen3_5/looped.zig
python patches/mlx-serve-looped-qwen38/apply_patch.py <mlx-serve>
(cd <mlx-serve> && zig build check && zig build -Doptimize=ReleaseFast)

# 2. Export a zero-copy symlinked pack (base 8-bit Qwen3.8-27B + ckpt_600 + calibrated BF16 MTP)
python scripts/export_mlx_serve_pack.py \
  --base-model models/Qwen3.8-27B-8bit \
  --checkpoint runs/v2_coder/ckpt_600.safetensors \
  --mtp runs/v2_coder/model-mtp.safetensors \
  --out runs/v2_coder/mlx_serve_pack

# 3. Serve at T=2 (change num_passes to 1, 2, 3, or 4 on the fly — no extra packs)
<mlx-serve>/zig-out/bin/mlx-serve \
  --model "$PWD/runs/v2_coder/mlx_serve_pack" \
  --host 127.0.0.1 --port 11234 --max-concurrent 24 --timeout 1800 \
  --config-overrides '{"looped_qwen":{"num_passes":2}}'
```

Verify bit-exact parity against Python `LoopedQwen38`:
```bash
python scripts/verify_mlx_serve_parity.py --dump-ref --passes 1,2,3 --max-tokens 64
python scripts/verify_mlx_serve_parity.py --check-server --server http://127.0.0.1:11234 --T 2 --bench-conc 16
```

---

## Honest Caveats & Trade-Offs

- **`T=2` is the recommended daily driver; `T=3` is task-dependent:** `T=3` gave a strong monotonic jump on zero-shot AIME 2024 (`53.3% → 60.0% → 63.3%`) and cut AIME cap hits by 19%, but matched `T=1` on HumanEval+ (`91.5%`) and trailed `T=2` on `3k`-capped LiveCodeBench v6.
- **Dense vs. MoE footprint:** `LoopedQwen38` wraps a 27B dense 8-bit backbone (`~29.8 GB`), vs. `Inkling-2-Mini`'s `~20 GB` sparse MoE (`3.4–5.4B` active). Base `Inkling-2-Mini` keeps an edge in memory footprint and raw MoE tok/s, while `LoopedQwen38` (`T=2`) wins on HumanEval+ accuracy (`93.3%` vs `90.2%`), GSM8K (`100%` vs `97.0%`), and multi-pass stability (no off-pass collapse).
- **Tight vs. uncapped budgets:** Our initial AIME (`4k`) and LiveCodeBench v6 (`3k`) sweeps test token-constrained reasoning; uncapped `16k` runs (`effort=xhigh`) are underway for direct comparison with official 16k–32k leaderboard numbers.

---

## Repository Map

- [`looped_qwen38.py`](looped_qwen38.py) — v2 `gated_workspace` model wrapper, log-space WY GatedDeltaNet chunk scan, `MTP` & `DFlash2` hooks
- [`speculative.py`](speculative.py) — $O(1)$ zero-copy `ArraysCache` + `KVCache` rollback, `Qwen38MTPHead`, `DFlashTargetAdapter`
- [`train_loop.py`](train_loop.py) & [`train_drafter.py`](train_drafter.py) — Single-Mac MLX loop trainer & BF16 MTP drafter calibrator
- [`patches/mlx-serve-looped-qwen38/`](patches/mlx-serve-looped-qwen38/README.md) — Native Zig `qwen3_5` plugin (`looped.zig` + `apply_patch.py`)
- [`scripts/export_mlx_serve_pack.py`](scripts/export_mlx_serve_pack.py), [`scripts/verify_mlx_serve_parity.py`](scripts/verify_mlx_serve_parity.py), [`scripts/eval_public_mlx_serve.py`](scripts/eval_public_mlx_serve.py) — Zero-copy pack export, parity verification, and high-throughput `mlx-serve` benchmark harness
- [`scripts/generate_release_charts.py`](scripts/generate_release_charts.py) — Reproducible SVG + 2× Retina PNG chart generator
- [`runs/V2_SCORECARD.md`](runs/V2_SCORECARD.md) — Complete scorecard, SHA-256 provenance, and raw per-item JSONL results
- [`release/HUGGINGFACE_MODEL_CARD.md`](release/HUGGINGFACE_MODEL_CARD.md) & [`release/ANNOUNCEMENT_DRAFTS.md`](release/ANNOUNCEMENT_DRAFTS.md) — Ready-to-publish HF model card and announcement copy
