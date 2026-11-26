# Looped Qwen3.8-27B v2 (`v2_coder`) Scorecard

Evaluation and provenance log for the v2 `gated_workspace` adapter (`runs/v2_coder/ckpt_600.safetensors`, `62,853,632` trainable parameters, `0.23%` of 27B) trained on Apple M1 Ultra (128 GB) over the frozen 8-bit `Qwen3.8-27B` backbone with joint `LoopMTP` supervision (`--lam-mtp 0.15`), all-depth top-128 sparse KL retention (`T in {2, 3, 4}`), and a calibrated 15-tensor BF16 native MTP head (`runs/v2_coder/model-mtp.safetensors`).

> **Strict Separation Policy:** All headline metrics and public charts report **100% public third-party benchmarks only**. Internal in-distribution training diagnostics (`data/coding_tasks.py`) are kept strictly in the **Internal Diagnostics Appendix** at the bottom and excluded from public comparison claims.

---

## 1. Public Third-Party Benchmarks (`mlx-serve` · Greedy `pass@1`)

### Completed Public Benchmarks (Head-to-Head Model Comparison)

| Benchmark | Stock `Qwen3.8-27B` (`T=1`) | **Looped v2 `T=2`** (`ckpt_600`) | Looped v2 `T=3` (`ckpt_600`) | Base `Inkling-2-Mini` (`3p`) | `T=2` End-to-End Latency vs `T=1` *(B=1 M5 Max MTP)* |
|---|---:|---:|---:|---:|---|
| **[HumanEval+ (`n=164`, 80×, `<think>`)](v2_coder/eval_public/humaneval_plus.jsonl)** | `150/164` (`91.5%`, `4` caps, `725` tok) | **`153/164` (`93.3%`, `+1.8 pp`, `1` cap, `591` tok)** | `150/164` (`91.5%`, `2` caps) | `148/164` (`90.2%`) | **`18% faster`** (`16.1 s` vs `19.5 s`) |
| **MBPP+ Direct (`n=378`, 80×, thinking off)** | **`293/378` (`77.5%`, `9` caps, `100` tok)** | `284/378` (`75.1%`, `-2.4 pp`, **`0` caps**, **`49` tok**) | — | *queued overnight* | **`2.0× faster`** (`1.35 s` vs `2.71 s`; **`28% faster` batch**) |
| **[AIME 2022–2024 (`n=90`, `4k` cap, OOD)](v2_coder/eval_public/aime.jsonl)** | `46/90` (`51.1%`, `31` caps, `3,377` tok) | **`50/90` (`55.6%`, `+4.4 pp`, `3,243` tok)** | **`50/90` (`55.6%`, `25` caps `-19%`)** | *queued (`16k` grid)* | **`3% faster`** (`88.4 s` vs `91.0 s`) |
| **↳ AIME 2024 (`n=30`, `4k` cap, OOD)** | `16/30` (`53.3%`, `10` caps) | **`18/30` (`60.0%`, `+6.7 pp`)** | **`19/30` (`63.3%`, `+10.0 pp`, `7` caps)** | *queued (`16k` grid)* | Monotonic `T=1 → 2 → 3` scaling |
| **[GSM8K Visible CoT (`n=45`, `1024`-tok)](v2_coder/eval_gsm8k_cot/gsm8k_cot.jsonl)** | `44/45` (`97.8%`, `398` tok) | **`45/45` (`100.0%`, `-50%` tok, `201` tok)** | **`45/45` (`100.0%`)** | `485/500` (`97.0%`) | **`1.9× faster`** (`5.5 s` vs `10.7 s`) |
| **[GSM8K Thinking (`n=45`, `1024`-tok)](v2_coder/eval_gsm8k_think/gsm8k_cot.jsonl)** | `44/45` (`97.8%`, `1` cap, `350` tok) | **`45/45` (`100.0%`, `0` caps, `350` tok)** | `44/45` (`97.8%`, `0` caps) | — | `~1.0×` (`9.5 s` vs `9.4 s`) |
| **LiveCodeBench v6 (`n=175`, `3k` cap)** | `93/175` (`53.1%`, `42` caps, `2,100` tok) | **`90/168` (`53.6%`, `+0.5 pp`)** | *replaced by `16k` grid* | *queued (`16k` grid)* | `16k` uncapped grid running overnight |

### Detailed Per-Benchmark Public Breakdowns

1. **HumanEval+ (`n=164`, Full 80× EvalPlus, `thinking=True`, `effort=medium` — COMPLETE):**
   - `T=1` (Stock): `150/164` (`91.5%`), `4` caps, `724.8` mean tok, `109.7 tok/s` batch (`7.56 s/item`), `19.5 s` B=1 MTP.
   - **`T=2` (`ckpt_600`):** **`153/164` (`93.3%`, `+1.8 pp`, `+5/-2` paired, `-21%` errors)**, **`1` cap (`-75%`)**, **`590.5` mean tok (`-18.5%`)**, `76.2 tok/s` batch (`9.61 s/item`), **`16.1 s` B=1 MTP (`18% faster`)**.
   - `T=3` (`ckpt_600`): `150/164` (`91.5%`, `+4/-4`), `2` caps (`-50%`), `588.9` mean tok (`-18.7%`), `69.1 tok/s` batch (`10.62 s/item`), `19.9 s` B=1 MTP.
   - Base `Inkling-2-Mini` (`3p`, unmodified snapshot `ed40e7da`): `148/164` (`90.2%`).

2. **MBPP+ Direct (`n=378`, Full EvalPlus, `thinking=False` — COMPLETE on M5 Max):**
   - `T=1` (Stock): **`293/378` (`77.5%`)**, `9` caps, `100.4` mean tok, `56.7 tok/s` batch (`669.9 s` wall, `1.77 s/item`).
   - `T=2` (`ckpt_600`): `284/378` (`75.1%`, `-2.4 pp`), **`0` caps (`-100%`)**, **`49.4` mean tok (`-50.8%`)**, `38.8 tok/s` batch (**`480.7 s` wall = `28% faster`**, `1.27 s/item`, **`2.0× faster` B=1**).

3. **AIME 2022–2024 (`n=90`, `4k` cap, `thinking=True`, `effort=medium` — COMPLETE, ZERO AIME training data):**
   - `T=1`: `46/90` (`51.1%`) — `2022: 15/30`, `2023: 15/30`, `2024: 16/30 (53.3%)`, `31` caps, `3,376.7` tok, `131.6 tok/s` (`25.7 s/item`).
   - **`T=2`:** **`50/90` (`55.6%`, `+4.4 pp`, `+12/-8`)** — `2022: 17/30`, `2023: 15/30`, **`2024: 18/30 (60.0%, +6.7 pp)`**, `32` caps, `3,243.2` tok, `101.6 tok/s` (`31.9 s/item`, `88.4 s` vs `91.0 s` B=1 = `3% faster`).
   - **`T=3`:** **`50/90` (`55.6%`, `+4.4 pp`, `+11/-7`)** — `2022: 15/30`, `2023: 16/30`, **`2024: 19/30 (63.3%, +10.0 pp, +6/-3)`**, **`25` caps (`-19%`)**, **`3,210.5` tok**, `86.0 tok/s` (`37.3 s/item`).

### Overnight 3-Mac Comparable Grid (In Progress — Unmodified Base `Inkling-2-Mini` Included)

- **M5 Max (`128 GB`):** `HumanEval+ Direct` (`T=2` complete `142/164 = 86.6%`, `T=1` backfilling 11 server-restart aborted rows) → `MBPP+ Direct` (**COMPLETE**) → `MBPP+ Think` (`n=378`, running now: `T=1` at `296/378 = 84.1%`, `114 tok/s`) → `16k AIME 2024 & 2025` (`T=1, 2, 3`) → `16k LiveCodeBench v6` (`88..174`, `T=1, 2`) → **Unmodified Base `thinkingmachines/Inkling-2-Mini` (`3p`)** across all 8 benchmarks.
- **M2 Max (`64 GB`):** `16k GPQA Diamond` (`n=198`, `xhigh`, `T=1, 2`; `T=1` at `16/198 = 100.0%`, `26.2 tok/s`).
- **M1 Ultra (`128 GB`):** `16k LiveCodeBench v6` (`0..87`, `xhigh`, `T=1, 2`, `conc=4`, `4h` timeout).

---

## 2. Single-Stream Speed & Parity (`mlx-serve` + Calibrated BF16 MTP, M5 Max 128 GB)

| Depth | `B=1` Speed (`mlx-serve` + MTP) | Relative to Stock `T=1` | MTP Acceptance (`avg/round`) | `conc=16` Batch Speed | Greedy Parity vs Python |
|---|---:|---:|---:|---:|---|
| **`T=1` (Stock Qwen3.8-27B)** | **`37.1 tok/s`** | `1.00×` | `3.0–3.5` tok/round | `109.7–134.3 tok/s` | **100% bit-exact** |
| **`T=2` (`ckpt_600`)** | **`36.7 tok/s`** | **`0.99×`** | **`3.57` tok/round (`4.57` tok/step)** | `76.2–104.1 tok/s` | **100% bit-exact** |
| **`T=3` (`ckpt_600`)** | **`29.6 tok/s`** | `0.80×` | **`3.00` tok/round (`4.00` tok/step)** | `68.7–86.0 tok/s` | 2/3 bit-exact (1 float tie) |

---

## 3. Training, Calibration & Archive Provenance

- **Backbone:** `models/Qwen3.8-27B-8bit` + extracted 15-tensor BF16 native MTP head.
- **Training mix:** 1,200 verified coding + 1,941 distilled Qwen3.8-27B coding/SWE/logic `<think>` traces (`data/distilled_coding.jsonl`, `p50=2,633 chars`) + 1,200 mixed latent tasks + 303 code/tool retention + 300 GSM8K CoT retention.
- **Single-Mac run:** 600 steps (`--grad-accum 2 --seq-len 768 --thinking-mix 0.60`), log-space WY matrix-parallel chunked `GatedDeltaNet` scan (`12.2×` faster) + 64-token chunked `lm_head` CE & sparse KL; peak unified memory **`47.68 GB`** on 1× M1 Ultra (`loss: 1.070 → 0.207`, `mtp_ce: 1.235 → 0.286`, `kl = 0.052`).
- **BF16 MTP Drafter Calibration (`train_drafter.py --mode mtp --depth 2 --steps 400`):** Merged 15-tensor BF16 `runs/v2_coder/model-mtp.safetensors` (`loss: 1.65 → ~0.35`, `draft_top1_agree: 72% → 85%–92%`).
- **Local archive (`archive/local_v2_coder_600/`, verified via `SHA256SUMS`):**
  - `ckpt_600.safetensors`: `b870386115f94c0f685728471795d84ccf9be4fd1880c9de385bdebcabfeec8f`
  - `ckpt_600.json`: `5594ac8ec4e35a543b0b17b48f746c21732909caaf16303ed5c1f8763a7ef823`

---

## 4. Appendix — Internal Training Diagnostics (In-Distribution, Not for Public Claims)

> These held-out test splits come from our own synthetic/verified bug-fix task generator ([data/coding_tasks.py](../data/coding_tasks.py)) and early `ckpt_100` probes. They verify adapter convergence, non-collapse, and retention, and are **excluded** from public comparison charts.

| Internal Diagnostic (`ckpt_600`) | `T=1` (Stock) | `T=2` (`ckpt_600`) | `T=3` (`ckpt_600`) | Notes |
|---|---:|---:|---:|---|
| [In-Repo Coding Test — Think (`n=100`)](v2_coder/eval_coding_think/coding_results.jsonl) | `86/100` (`14` caps, `1,304` tok) | `100/100` (`0` caps, `285` tok) | `100/100` (`0` caps, `285` tok) | In-distribution held-out seeds (`-78%` tok) |
| [In-Repo Coding Test — Direct (`n=100`)](v2_coder/eval_coding_direct/coding_results.jsonl) | `85/100` (`0` caps, `218` tok) | `100/100` (`0` caps, `205` tok) | `100/100` (`0` caps, `205` tok) | In-distribution held-out seeds |
| [Early `ckpt_100` Latent & Retention Probe](v2_coder/early_eval_100/summary.json) | baseline | `94.2%` top-1 agree (`kl=0.172`) | `93.0%` top-1 agree (`kl=0.164`) | Contracting drift `5.90% → 3.99% → 3.47%` |
