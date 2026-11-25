# Looped Qwen3.8-27B v2 (`v2_coder`) Scorecard

Training & evaluation log for the v2 `gated_workspace` adapter (`runs/v2_coder/ckpt_600.safetensors`, `62,853,632` trainable parameters) trained on Apple M1 Ultra (128 GB) over the frozen 8-bit `Qwen3.8-27B` backbone with joint `LoopMTP` supervision (`--lam-mtp 0.15`), all-depth top-128 sparse KL retention (`T in {2, 3, 4}`), and `DFlash2` tap alignment (`--lam-dflash 0.02`).

## Training & Drafter Calibration Summary

- **Backbone:** `models/Qwen3.8-27B-8bit` + extracted 15-tensor BF16 native MTP head (`models/Qwen3.8-27B-8bit/mtp/weights.safetensors`)
- **Dataset pools:** 1,200 verified coding + 1,941 distilled Qwen3.8-27B coding/SWE/logic `<think>` traces (`data/distilled_coding.jsonl`) + 1,200 mixed latent tasks + 303 code/tool retention + 300 GSM8K CoT retention
- **Optimization & memory:** 600 steps (`--grad-accum 2 --seq-len 768 --thinking-mix 0.60`), log-space WY matrix-parallel chunked `GatedDeltaNet` scan + 64-token chunked `lm_head` CE & sparse KL; peak unified memory **`47.68 GB`** (zero SSD swap).
  - Steps `0–19` mean loss: **`1.070`** (`mtp_ce = 1.235`)
  - Steps `550–599` mean loss: **`0.207`** (`mtp_ce = 0.286`, `kl = 0.052`)
- **BF16 MTP Drafter Calibration (`train_drafter.py --mode mtp --depth 2 --steps 400`):** Adapted stock MTP via rank-16 LoRA (0 WD on 1D RMSNorms) and exported merged 15-tensor BF16 `runs/v2_coder/drafter/model-mtp.safetensors` (`loss: 1.65 → ~0.35`, full-sequence `draft_top1_agree: 72% → 85%–92%`).

## Completed Step 4 Paired Test Evaluations (`ckpt_600`, `BatchGenerator`, `batch_size=8`, `prefill_batch_size=1`)

| Evaluation | `T=1` (Stock) | `T=2` (`ckpt_600`) | `T=3` (`ckpt_600`) | Paired Delta (`T=2` vs `T=1`) |
|---|---:|---:|---:|---|
| **[Coding Test — Thinking (`medium`, `n=100`)](v2_coder/eval_coding_think/coding_results.jsonl)** | `86/100` (`86.0%`, `14` caps, `1,304` tok) | **`100/100` (`100.0%`, `0` caps, `285` tok)** | **`100/100` (`100.0%`, `0` caps, `285` tok)** | **`+14 / -0` (`+14.0 pp`)**, **`78%` fewer tokens** |
| **[Coding Test — Direct (`off`, `n=100`)](v2_coder/eval_coding_direct/coding_results.jsonl)** | `85/100` (`85.0%`, `0` caps, `218` tok) | **`100/100` (`100.0%`, `0` caps, `205` tok)** | **`100/100` (`100.0%`, `0` caps, `205` tok)** | **`+15 / -0` (`+15.0 pp`)**, `0` stock cap hits |
| **[GSM8K Visible CoT (`off`, `n=45`, `1024`-tok)](v2_coder/eval_gsm8k_cot/gsm8k_cot.jsonl)** | `44/45` (`97.8%`, `0` caps, `398` tok) | **`45/45` (`100.0%`, `0` caps, `201` tok)** | **`45/45` (`100.0%`, `0` caps, `282` tok)** | **`+1 / -0` (`+2.2 pp`)**, **`50%` fewer tokens** |
| **[GSM8K Thinking (`medium`, `n=45`, `1024`-tok)](v2_coder/eval_gsm8k_think/gsm8k_cot.jsonl)** | `44/45` (`97.8%`, `1` cap, `350` tok) | **`45/45` (`100.0%`, `0` caps, `350` tok)** | `44/45` (`97.8%`, `0` caps, `345` tok) | **`+1 / -0` (`+2.2 pp`)**, `0` cap hits |
| **Step 4 Combined (`n=290` paired items)** | `259/290` (`89.3%`, `15` caps) | **`290/290` (`100.0%`, `0` caps)** | **`289/290` (`99.7%`, `0` caps)** | **`+31 / -0` (`+10.7 pp`)** |

### Single-Stream Calibrated BF16 MTP Probe ([mtp_b1_probe.json](v2_coder/mtp_b1_probe.json), `n=8` coding test items)

| Depth | Calibrated MTP Acceptance | Single-Stream (`B=1`) Speed | Relative to `T=1` |
|---|---:|---:|---:|
| **`T=1` (Stock)** | `99.1%` | `9.3 tok/s` | `1.00x` |
| **`T=2` (`ckpt_600`)** | **`100.0%`** | `7.4 tok/s` | `0.80x` |
| **`T=3` (`ckpt_600`)** | **`100.0%`** | `6.6 tok/s` | `0.71x` |

## Early `ckpt_100` Validation Diagnostics ([summary.json](v2_coder/early_eval_100/summary.json))

- **Latent & Gate Activation (`T=1..4`, `n=8` `val`):** Monotonically contracting non-collapsed refinement (`rel_drift = 5.90% → 3.99% → 3.47%`), stable norms (`69.8 → 70.3 → 72.0 → 71.6`), active `workspace_entry` (`g_state_norm = 0.301`, `g_mix_norm = 0.336`).
- **Instruct Retention Probe (`n=30` `val`):** `T=2` top-1 agree **`94.2%`** (`kl = 0.172`), `T=3` top-1 agree **`93.0%`** (`kl = 0.164`, fixing v1's unregularized `T≥3` drift).
- **Direct Coding `val` (`n=20`, stock BF16 MTP):** `T=1`: `19/20` (`78.2%` MTP accept) → `T=2`: **`20/20`** (**`98.7%`** MTP accept) → `T=3`: **`20/20`** (**`99.9%`** MTP accept).

## Archive & Provenance (Step 5)

- **Local self-contained bundle:** `archive/local_v2_coder_600/` (verified via `shasum -a 256 -c SHA256SUMS`; v1 backup `archive/local_gate4_winner/` preserved untouched)
- **`ckpt_600.safetensors` SHA-256:** `b870386115f94c0f685728471795d84ccf9be4fd1880c9de385bdebcabfeec8f`
- **`ckpt_600.json` SHA-256:** `5594ac8ec4e35a543b0b17b48f746c21732909caaf16303ed5c1f8763a7ef823`
- **Bundled drafter:** `model-mtp.safetensors` (15-tensor merged BF16 MTP head calibrated at `T=2`)

## Public Local-Model Reference Table (Apples-to-Apples Benchmarks In Progress)

> `eval_coding.py` tests the in-repo held-out bug-fix & invariant suite (`data/coding_tasks.py`). External models below report standardized public benchmarks; **LiveCodeBench v6**, **AIME**, and **HumanEval+** are running now on `ckpt_600` (`T=1, 2, 3`) for direct apples-to-apples comparison.

| Model | Architecture & Local Footprint | GSM8K | LiveCodeBench v6 | HumanEval / HE+ | SWE-bench (Verified / Pro / DeepSWE 1.1) | Terminal-Bench 2.1 | Token Efficiency vs Base Qwen3.8 |
|---|---|---:|---:|---:|---|---:|---|
| **Qwen3.8-27B** *(Base, Apache 2.0)* | 27B dense VLM (`~29 GB` 8-bit MLX) | `97.8%` *(44/45 CoT)* | `90.3%` *(official)* / `76.8%` *(UkisAI)* | `90%+` | Pro `61.7%` / QwenSWE `79.0%` / DeepSWE `42.2%` | `69.2%–73.0%` | Baseline |
| **Swift 1.5 (UkisAI)** *(Qwen3.8-27B FT)* | 27B dense FT (`~29 GB` 8-bit) | — | `81.7%` *(+5.0 pp in UkisAI harness)* | — | Aider 1st-try `30.8%` vs `27.1%` base | — | `~40%–45%` fewer `<think>` tokens |
| **ThinkingCap (BottleCap AI)** *(Qwen3.8-27B FT)* | 27B dense FT (`~29 GB` 8-bit) | — | — | — | Matches base Aider retry (`~77.6%`) | — | `~37%–40%` fewer median tokens |
| **Inkling 2 Mini** *(Thinking Machines Lab, Nov 2026)* | 26.4B MoE / `3.4B–5.4B` active, **Looped 3x** (`~20 GB`, `1M` ctx) | `96.5%–97.7%` | — | `90%–92%` | Verified `79.2%` / Pro v2 Hard `77.9%` / DeepSWE `48.2%` | `~71.6%` | Native 3x looped MoE (`25–100+ tok/s` w/ DSpark) |
| **Looped Qwen3.8-27B v2 (`ckpt_600`, `T=2`)** | 27B dense + Looped 16-layer core + calibrated BF16 MTP (`~29.8 GB`) | **`100.0%` (`45/45` CoT & `<think>`)** | *running now (`175`)* | *queued (`164`)* | In-repo coding `test`: **`100.0%` (`200/200`)** vs `85.5%` stock | — | **`78%` fewer** coding `<think>` tokens; **`50%` fewer** GSM8K CoT tokens |

## Hard Out-of-Distribution Public Benchmarks (`scripts/eval_public_coding.py` — Running Now)

1. **LiveCodeBench v6** (`175` real 2025 problems: `43` easy, `52` medium, `80` hard — *running block 1/11 now*)
2. **AIME** (`90` competition math problems in `data/aime.parquet`)
3. **HumanEval+** (`164` problems, 80x EvalPlus edge cases — direct comparison vs `Inkling 2 Mini` `90%–92%`)
