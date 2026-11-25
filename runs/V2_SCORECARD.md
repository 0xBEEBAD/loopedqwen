# Looped Qwen3.8-27B v2 (`v2_coder`) Scorecard

Training & evaluation log for the v2 `gated_workspace` adapter (`runs/v2_coder/ckpt_600.safetensors`, `62,853,632` trainable parameters) trained on Apple M1 Ultra (128 GB) over the frozen 8-bit `Qwen3.8-27B` backbone with joint `LoopMTP` supervision (`--lam-mtp 0.15`), all-depth top-128 sparse KL retention (`T in {2, 3, 4}`), and `DFlash2` tap alignment (`--lam-dflash 0.02`).

## Training & Drafter Calibration Summary

- **Backbone:** `models/Qwen3.8-27B-8bit` + extracted 15-tensor BF16 native MTP head (`models/Qwen3.8-27B-8bit/mtp/weights.safetensors`)
- **Dataset pools:** 1,200 verified coding + 1,941 distilled Qwen3.8-27B coding/SWE/logic `<think>` traces (`data/distilled_coding.jsonl`) + 1,200 mixed latent tasks + 303 code/tool retention + 300 GSM8K CoT retention
- **Optimization & memory:** 600 steps (`--grad-accum 2 --seq-len 768 --thinking-mix 0.60`), log-space WY matrix-parallel chunked `GatedDeltaNet` scan + 64-token chunked `lm_head` CE & sparse KL; peak unified memory **`47.68 GB`** (zero SSD swap).
  - Steps `0–19` mean loss: **`1.070`** (`mtp_ce = 1.235`)
  - Steps `550–599` mean loss: **`0.207`** (`mtp_ce = 0.286`, `kl = 0.052`)
- **BF16 MTP Drafter Calibration (`train_drafter.py --mode mtp --depth 2 --steps 400`):** Adapted stock MTP via rank-16 LoRA (0 WD on 1D RMSNorms) and exported merged 15-tensor BF16 `runs/v2_coder/drafter/model-mtp.safetensors` (`loss: 1.65 → ~0.35`, full-sequence `draft_top1_agree: 72% → 85%–92%`).

## Completed `ckpt_600` Paired Test Evaluations (`BatchGenerator`, `batch_size=8`, `prefill_batch_size=1`)

| Evaluation | `T=1` (Stock) | `T=2` (`ckpt_600`) | `T=3` (`ckpt_600`) | Paired Delta (`T=2/3` vs `T=1`) |
|---|---:|---:|---:|---|
| **[Coding Test — Thinking (`medium`, `n=100`)](v2_coder/eval_coding_think/coding_results.jsonl)** | `86/100` (`86.0%`, `14` caps, `1,304` tok/item) | **`100/100` (`100.0%`, `0` caps, `285` tok/item)** | **`100/100` (`100.0%`, `0` caps, `285` tok/item)** | **`+14 / -0` (`+14.0 pp`)**, **`78%` fewer tokens** |
| **[Coding Test — Direct (`off`, `n=100`)](v2_coder/eval_coding_direct/coding_results.jsonl)** | `85/100` (`85.0%`, `0` caps, `218` tok/item) | **`100/100` (`100.0%`, `0` caps, `205` tok/item)** | **`100/100` (`100.0%`, `0` caps, `205` tok/item)** | **`+15 / -0` (`+15.0 pp`)**, `0` stock cap hits |
| **GSM8K Visible CoT (`n=45`, `1024`-tok cap)** | *in progress (`14/15` block 1)* | *in progress (`15/15` block 1, `220` vs `439` tok)* | *in progress (`15/15` block 1, `312` tok)* | *updating upon completion* |

## Early `ckpt_100` Validation Diagnostics ([summary.json](v2_coder/early_eval_100/summary.json))

- **Latent & Gate Activation (`T=1..4`, `n=8` `val`):** Monotonically contracting non-collapsed refinement (`rel_drift = 5.90% → 3.99% → 3.47%`), stable norms (`69.8 → 70.3 → 72.0 → 71.6`), active `workspace_entry` (`g_state_norm = 0.301`, `g_mix_norm = 0.336`).
- **Instruct Retention Probe (`n=30` `val`):** `T=2` top-1 agree **`94.2%`** (`kl = 0.172`), `T=3` top-1 agree **`93.0%`** (`kl = 0.164`, fixing v1's unregularized `T≥3` drift).
- **Direct Coding `val` (`n=20`, stock BF16 MTP):** `T=1`: `19/20` (`78.2%` MTP accept) → `T=2`: **`20/20`** (**`98.7%`** MTP accept) → `T=3`: **`20/20`** (**`99.9%`** MTP accept).

## Queued Out-of-Distribution Hard Benchmarks (`scripts/eval_public_coding.py`)

1. **LiveCodeBench v6** (`175` real 2025 problems: `43` easy, `52` medium, `80` hard)
2. **AIME** (`90` competition math problems in `data/aime.parquet`)
3. **HumanEval+** (`164` problems, 80x EvalPlus edge cases)
