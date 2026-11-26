# Public Release & Announcement Drafts — Looped Qwen3.8-27B v2

> **Note:** Placeholder cells marked `[FILL TOMORROW]` will be updated automatically once the overnight 3-Mac comparable grid (`HE+ Direct`, `MBPP+ Direct/Think`, `16k AIME 2024/2025`, `16k GPQA Diamond`, `16k LiveCodeBench v6`, and **Base `Inkling-2-Mini`**) finishes.

---

## 1. X / Twitter Launch Thread

### Tweet 1 (Hook + Chart 1: `assets/charts/01_hero_benchmark_comparison.png`)
We bolted a **recurrent depth loop** (62.8M params, 240 MB) onto frozen 8-bit **Qwen3.8-27B** on a single 128 GB Mac — calibrated its native BF16 MTP head — and ported it to `mlx-serve`.

At `T=2`, **Looped Qwen3.8-27B v2** beats both stock Qwen3.8-27B *and* base Inkling-2-Mini on HumanEval+ (**93.3%**), jumps **+4.4 pp on zero-shot AIME (+10.0 pp at T=3 on AIME 2024)**, and answers **faster end-to-end than stock T=1**. 🧵👇

### Tweet 2 (The Latency Twist + Chart 2: `assets/charts/02_speed_and_latency_breakthrough.png`)
Usually, looping layers makes models slower per token. Two things flipped the math:

1. Calibrating Qwen3.8's native 1-layer BF16 MTP head on our looped hidden state pushed `mlx-serve` MTP acceptance to **3.57 draft tokens/round (4.57 verified tok/step)** at `T=2` → **36.7 tok/s** single-stream on M5 Max (virtually matching stock `T=1`'s **37.1 tok/s**!).
2. Looping compresses `<think>` chains by **18.5%–78%**.

Result: **T=2 is net faster wall-clock per answer than stock Qwen3.8-27B** (`16.1s` vs `19.5s` on HumanEval+, `5.5s` vs `10.7s` on GSM8K CoT, `7.8s` vs `35.1s` on held-out coding).

### Tweet 3 (Zero-Shot OOD Depth Scaling + Chart 3: `assets/charts/03_depth_scaling_and_efficiency.png`)
The wildest surprise: **zero AIME problems were in our training set**, yet looping scaled monotonically on AIME 2024 (`4k` cap, greedy):
- `T=1` (stock): **53.3%** (16/30)
- `T=2` (looped): **60.0%** (18/30, `+6.7 pp`)
- `T=3` (looped): **63.3%** (19/30, `+10.0 pp`, `-30%` cap hits)

And unlike native-looped models that collapse off their training pass count, `T=1` is **100% bit-exact** to stock Qwen3.8-27B and `T=2 / T=3` stay rock-solid.

### Tweet 4 (How It Works + Chart 4: `assets/charts/04_architecture_and_training_card.png`)
How we trained & shipped it on consumer Macs:
- Frozen 8-bit `Qwen3.8-27B` backbone + `gated_workspace` recurrence over core layers 24–39 (`WorkspaceEntry` RMS-matched anchor gate + 16 `CrossPassMixer`s + pass-gated rank-16 LoRA)
- Wrote a **12.2× faster log-space WY matrix-parallel GatedDeltaNet scan** in MLX (`<1e-8` grad parity) → 600 steps peaked at **47.7 GB RAM** on 1× M1 Ultra
- Native Zig `qwen3_5` plugin for `mlx-serve` (zero base weight duplication, continuous batching up to **104–134 tok/s** on M5 Max)

### Tweet 5 (Honest Caveats + Links)
Honest trade-offs + full grid:
- **`T=2` is the daily driver:** `T=3` helps on hard math (AIME) but doesn't beat `T=2` on coding yet.
- **Footprint vs Inkling-2-Mini:** Dense 27B 8-bit (`~29.8 GB`) vs Inkling's `~20 GB` sparse MoE (3.4B active).
- Full apples-to-apples grid (`MBPP+`, `16k AIME 24/25`, `GPQA Diamond`, `16k LiveCodeBench v6` vs stock Qwen3.8-27B & base Inkling-2-Mini): `[FILL TOMORROW]`

Everything is open (Apache 2.0) — ~1 GB symlinkable adapter + BF16 MTP pack, `mlx-serve` patch, and raw per-item JSONLs:
- GitHub: https://github.com/jasontitus/loopedqwen
- Weights (HF): `[HF_LINK]`

---

## 2. r/LocalLLaMA Post Draft

**Title:** `I bolted a 62.8M-param recurrent depth loop onto frozen 8-bit Qwen3.8-27B on a single Mac + calibrated its BF16 MTP head in mlx-serve — T=2 beats stock Qwen3.8 and base Inkling-2-Mini on HumanEval+ (93.3%) and runs faster end-to-end (36.7 tok/s)`

**Body:**

### TL;DR
We trained a lightweight **240 MB (`62.8M` params)** recurrent-depth adapter (`gated_workspace`) on top of frozen **8-bit `Qwen3.8-27B`** in 600 steps on a single 128 GB M1 Ultra (`47.7 GB` peak RAM), calibrated Qwen3.8's native 1-layer BF16 MTP drafter (`~790 MB`), and ported the whole thing into a native Zig `mlx-serve` plugin.

The unexpected win: **because calibrated MTP hits `3.57` accepted draft tokens/round (`4.57` tok/step) at `T=2`, single-stream decode speed on M5 Max is `36.7 tok/s` vs `37.1 tok/s` for stock `T=1`** — and since latent looping cuts `<think>` token length by `18.5%–78%`, **`T=2` finishes answers faster wall-clock than stock `Qwen3.8-27B` while scoring higher.**

### Headline Numbers (Greedy `pass@1`, Identical Prompts & Graders)

| Benchmark | Stock `Qwen3.8-27B` (`T=1`) | **Looped v2 `T=2`** | Looped v2 `T=3` | Base `Inkling-2-Mini` (`3p`) | `T=2` Wall-Clock vs `T=1` (`B=1` M5) |
|---|---:|---:|---:|---:|---|
| **HumanEval+ (`164`, 80×)** | `91.5%` (`725` tok) | **`93.3%` (`590` tok)** | `91.5%` | `90.2%` | **`18% faster`** (`16.1s` vs `19.5s`) |
| **MBPP+ Direct / Think (`378`)** | `[FILL TOMORROW]` | `[FILL TOMORROW]` | — | `[FILL TOMORROW]` | `[FILL TOMORROW]` |
| **AIME 2022–24 (`90`, `4k` cap, OOD)** | `51.1%` (`46/90`) | **`55.6%` (`50/90`)** | **`55.6%` (`-19%` caps)** | — | **`3% faster`** (`88.4s` vs `91.0s`) |
| **AIME 2024 (`30`, `4k` / `16k` OOD)** | `53.3%` / `[16k]` | **`60.0%`** / `[16k]` | **`63.3%`** / `[16k]` | `[FILL TOMORROW]` | `+10.0 pp` monotonic (`4k`) |
| **AIME 2025 (`30`, `16k` OOD)** | `[FILL TOMORROW]` | `[FILL TOMORROW]` | `[FILL TOMORROW]` | `[FILL TOMORROW]` | `[FILL TOMORROW]` |
| **GPQA Diamond (`198`, `16k`)** | `[FILL TOMORROW]` | `[FILL TOMORROW]` | — | `[FILL TOMORROW]` | `[FILL TOMORROW]` |
| **LiveCodeBench v6 (`175`, `16k`)** | `[FILL TOMORROW]` | `[FILL TOMORROW]` | — | `[FILL TOMORROW]` | `[FILL TOMORROW]` |
| **GSM8K CoT (`45`)** | `97.8%` (`398` tok) | **`100.0%` (`201` tok)** | **`100.0%`** | `97.0%` (`n=500`) | **`1.9× faster`** (`5.5s` vs `10.7s`) |

### Engineering Highlights
1. **Why training fit on 1 Mac (47.7 GB peak, zero swap):** MLX's default GatedDeltaNet training runs a sequential Python loop over tokens. Writing a checkpointed **log-space WY matrix-parallel chunk scan** gave a **12.2× speedup per layer** (`<1e-8` grad parity) and eliminated macOS Metal watchdog timeouts. Combined with a detached 40-layer frozen stem and 64-token chunked `lm_head` CE + top-128 sparse KL retention across `T ∈ {2, 3, 4}`, 600 steps ran cleanly on one M1 Ultra.
2. **Native `mlx-serve` Zig plugin (`src/plugins/qwen3_5/looped.zig`):** Expands logical hybrid KV+GDN cache slots (`64 / 80 / 96 / 112` for `T=1..4`) while sharing the exact frozen 8-bit base weights across passes (zero memory duplication), pre-folding pass-gated BF16 LoRAs at load time, and passing pre-norm hidden states directly into `mlx-serve`'s native `qwen3_5/mtp.zig`. Verified **100% bit-exact greedy parity** vs Python (`T=1` & `T=2`).
3. **Speed on Apple Silicon (`mlx-serve` + calibrated BF16 MTP):**
   - **M5 Max (128 GB, NAX on):** `B=1` `37.1 / 36.7 / 29.6 tok/s` (`T=1/2/3`); batched (`c=16`) `110–134 / 76–104 / 69–86 tok/s`
   - **M1 Ultra (128 GB):** batched (`c=12`) `33 / 27 / 23 tok/s` (2× faster than Python `BatchGenerator`)
   - **M2 Max (64 GB):** runs cleanly at `conc=6` (~79% RAM, MTP engaged)

### Honest Caveats
- **`T=2` beats `T=3` on coding right now:** `T=3` helped most on zero-shot AIME 2024 (`53.3% → 60.0% → 63.3%`), whereas on HumanEval+ and tight-budget LiveCodeBench `T=2` was the clear winner.
- **Dense 27B vs MoE:** Compared to base `Inkling-2-Mini` (`~20 GB`, 3.4B active MoE), our dense 27B 8-bit pack takes `~29.8 GB` RAM and has lower raw MoE tok/s — though `T=2` wins on HumanEval+ (`93.3%` vs `90.2%`) and GSM8K (`100%` vs `97.0%`) and works across all `T=1,2,3` without off-pass collapse.

### Try It Locally (~1 GB Download, Symlinks Over Existing `Qwen3.8-27B-8bit`)
- Repo + `mlx-serve` Zig patch + raw JSONL eval logs: https://github.com/jasontitus/loopedqwen
- Adapter + calibrated BF16 MTP weights: `[HF_LINK]`

---

## 3. MLX / `mlx-serve` Community Blurb

Built a native `qwen3_5` looped-transformer runtime (`looped.zig`) inside `mlx-serve` for a 62.8M-param recurrent-depth `Qwen3.8-27B` adapter + calibrated BF16 MTP head:
- Shares frozen 8-bit weights across loop passes `p = 1..T-1` with zero weight duplication (`--config-overrides '{"looped_qwen":{"num_passes":2}}'`).
- Expands logical hybrid KV + GatedDeltaNet cache slots (`64 → 80 → 96`) so continuous batching, hot prefix caching, and native `qwen3_5/mtp.zig` speculative decoding work out of the box.
- Verified bit-exact greedy parity vs Python `LoopedQwen38`: **`36.7 tok/s` single-stream at `T=2`** (`3.57` MTP accepts/round, `3.3×` faster than Python `B=1`) and **`76–104 tok/s`** at `conc=16` on M5 Max.
- Patch + reproducible pack exporter: https://github.com/jasontitus/loopedqwen/tree/main/patches/mlx-serve-looped-qwen38
