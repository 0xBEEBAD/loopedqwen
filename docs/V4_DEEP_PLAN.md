# Looped Qwen3.8-27B v4 (`v4_deep`) — Deep Recurrence (`T = 4..8+`) Plan

> **Purpose:** Separate post-v3 research & engineering plan for scaling **Looped Qwen3.8-27B** from `T = 2..3` (`80–96` effective layers) to **`T = 4..8` (`112–176` effective layers)** without diluting our fast `T=2` daily-driver adapter in `v3_bugopt`.

---

## 1. Motivation: Vertical Prefill Depth (`T = 5+`) vs. Horizontal CoT (`<think>`)

In `v2_coder` and `v3_bugopt`, recurrent depth already demonstrated two distinct scaling regimes:
- **Efficiency + accuracy at `T = 2` (`80` layers):** `+10.0 pp` on `LiveCodeBench v6` (`24k`) with `-39.4%` fewer tokens, `+1.7 pp` on `GPQA Diamond` with `-64.3%` fewer tokens (`0` cap hits vs. `12` at `T=1`), and `+2.1 pp` on `MMLU-Pro`.
- **Unsaturated monotonic scaling at `T = 3` (`96` layers) on hard math:** On `AIME 2025` (`24k` official sampling), accuracy climbed `70.0% (T=1) → 70.0% (T=2, -17% tokens) → 76.7% (T=3, +6.7 pp)`, with `20/20` (`100%`) accuracy on uncapped `T=3` completions.

Why explore **`T = 5..8` (`128–176` effective layers)** as a dedicated `v4_deep` track instead of merely generating longer `<think>` chains?
1. **Parallel Multi-Hop Prefill Over Large Repo Contexts (`O(1)` Serial Decode Cost):**
   - `<think>` tokens apply compute *horizontally* one token at a time during autoregressive decode (`20,000` tokens ≈ `25–30s` single-stream latency).
   - `T = 5..6` applies `128–144` sequential hybrid GatedDeltaNet + Full-Attention layers **across all `16k–32k` prompt tokens simultaneously in parallel during prefill** (`<0.6s` on H200) before emitting token 1 — enabling 5–6 hops of cross-file call-graph, type, and invariant propagation even in Direct (`thinking=False`) or `low`-effort low-latency modes.
2. **Near-Zero Memory Footprint in `vllm_looped_qwen38`:**
   - Base weights are shared 100% by reference (**`0 GB` extra base weights** at any `T`).
   - Each extra 16-layer core pass (`12` GatedDeltaNet + `4` Full-Attention layers, `4` KV heads) adds only **`+16 KB/token`** of BF16 KV cache (`+1.0 GB` per `64k` sequence) and **`+38 MB/seq`** of `O(1)` GatedDeltaNet recurrent state. Even **`T = 6` (`144` layers)** easily fits `64k–80k` context at `B = 16–24` on a single 141 GB H200.

---

## 2. Why `T = 5+` Needs Dedicated Design (What Breaks Out-of-the-Box Today)

While `LoopConfig.max_passes = 8` (`7` extra-pass slots `0..6` in [looped_qwen38.py](../looped_qwen38.py#L282)) already allocates parameter tensors up to `T = 8`, training `v3` at `--max-train-passes 4` leaves three bottlenecks for `T ≥ 5`:

1. **Untrained Per-Pass Gate Slots (`slots 3..6 == 0`):**
   - Training `T ∈ {2, 3, 4}` updates `p_idx, rem_idx ∈ {0, 1, 2}` (`pass_delta`, `rem_delta`, `g_state_pass/rem`, `gamma_pass/rem`), leaving indices `3..6` (`T = 5..8`) at exact `0.0` (and raising `IndexError` if `T > 8`).
   - At `T = 5+`, intermediate passes miss trained "scratchpad (`rem ≥ 3`)" vs. "final commit (`rem = 0`)" specialization.
2. **Hidden-State Drift Into the Frozen 24-Layer Coda (`L40–63`):**
   - Although `WorkspaceEntry` uses `tanh(g_state)` + `_rms_match` to prevent norm explosion, iterating a learned operator beyond its trained horizon (`T > T_train`) shifts feature directions entering frozen `L40`.
3. **Adapter Capacity Contention (`T = 2` vs. `T = 6`):**
   - Forcing a single rank-16 shared core LoRA (`62.85M` params) to simultaneously optimize 1-step refinement (`T = 2`) and 5-step iterative search (`T = 6`) softens `T = 2` sharpness, and `T = 6` backward passes exceed 80 GB H100 memory at `seq_len ≥ 4096` (requiring 141 GB H200 for training).

---

## 3. `v4_deep` Architectural Upgrades

### 3.1 Safe Slot Clamping + Smooth Progress Conditioning (`(p / (T-1))`)
- **Immediate 2-line inference guard (`vllm_looped_qwen38` & `looped_qwen38.py`):**
  Clamp `p_eff = min(p_idx, max_trained_idx)` and `rem_eff = min(rem_idx, max_trained_idx)` so any checkpoint trained up to `T_train` can be evaluated cleanly at arbitrary `T > T_train` (including `T > 8`) using its deepest learned interior slot (`p_idx = 2, rem_idx = 2`) before its final commit slot (`rem_idx = 0`).
- **`v4` Continuous Depth Basis:**
  Parameterize pass gates as a smooth 4-basis function of normalized loop progress $\tau = \frac{p - 1}{\max(1, T - 2)} \in [0, 1]$ (`[1, \tau, 1-\tau, \tau(1-\tau)]`) plus bounded per-pass residual slots. Every basis receives dense gradients even at `T = 2..4`, enabling smooth zero-shot interpolation/extrapolation to `T = 6..8`.

### 3.2 Split Fast/Deep LoRA Regime (Zero `T = 2` Dilution)
- Freeze (or lightly anchor) `v3_bugopt` as the canonical `T = 2..3` adapter, or add a lightweight **deep-interior LoRA delta** active only when `rem_idx ≥ 2` (`T ≥ 4` early/middle passes) while `rem_idx == 0` (final commit pass) shares the calibrated coda interface.

### 3.3 Coda-Interface Stability Loss + Optional Adaptive Halting (`ACT`)
- **Pass-Invariance Coda Anchor:** Penalize excessive cosine/RMS jump between consecutive passes $\|s_p - s_{p-1}\|_2 / \|s_{p-1}\|_2$ for $p \ge 3$ unless task CE/reward improves, encouraging contractive fixed-point refinement so `T = 6` never degrades easy prompts.
- **Confidence / KL Early-Exit Probe (Inference-Time Adaptive `T`):**
  Using a tiny linear probe (or `WorkspaceEntry` state delta norm $\|s_p - s_{p-1}\|$), dynamically run `T = 2` on routine boilerplate tokens and `T = 5..6` on high-uncertainty branch/bug/math tokens — delivering `T = 6` reasoning depth at `~T = 2.4` average cost.

---

## 4. Target Benchmarks Where `v4_deep` (`T = 5..8`) Should Excel

1. **Multi-File Repository Bug Localization & Patching (`8k–32k` Prefill):**
   - `SWE-bench Verified / Lite` (single-shot & agentless localization + patch), `DebugBench` multi-bug, and cross-module Python/TypeScript invariant tracing under both `<think>` and Direct/low-latency budgets.
2. **Competition Math & Combinatorial Reasoning:**
   - `AIME 2024` & `AIME 2025` (`avg@4` at `64k/80k`), `HMMT Feb 2025`, and `GPQA Diamond` (`n=198`).
3. **Multi-Hop State-Machine / Pointer / Execution Simulation:**
   - 8–16 hop pointer chasing, bitmask FSMs, and dynamic-programming trace verification with `thinking=False` (pure latent vertical computation, where horizontal CoT is disabled).

---

## 5. Staged Execution Plan, Budget & Go/No-Go Gates

| Stage | Goal & Action | Hardware | Wall Time | Est. Cost | Go / No-Go Gate |
|---|---|---|---:|---:|---|
| **Gate 0 — Zero-Training `T = 1..6` Scaling Sweep** | Add `min(idx, 2)` slot clamping to `vllm_looped_qwen38` and sweep `T = 1, 2, 3, 4, 5, 6` on `v3` (`ckpt_final`) across `AIME 2025`, `AIME 2024`, and multi-file bug-fix (`n=100`). | `1× H200 141GB` | `~20 min` | **`~$1.80`** | Check if `T = 4` beats `T = 3` and measure exact `T = 5, 6` drift curve before spending training dollars. |
| **Stage 1 — `v4_deep` `T = 2..6` Curriculum SFT** | Warm-start from `v3/ckpt_final` on `1× H200 141GB` (`seq_len = 4096→6144`, `--max-train-passes 6`, smooth $\tau$-conditioning + coda contractive loss, `500` steps) on multi-file repo repair + hard math/algo. | `1× H200 141GB` | `~2.2 hrs` | **`~$8–$11`** | `T = 5` strictly beats `T = 3` on multi-file bug localization & `AIME` with `≤ 0.5 pp` drift at `T = 2`. |
| **Stage 2 — Depth-Contrastive GSPO RLVR (`T = 5 > T = 2/3`)** | Generate `vLLM` rollouts at `T = 5` vs. `T = 2` (`~1,000 tok/s` on H200) on hard repo-bug + algorithmic tasks where `T = 2` fails; run `200` GSPO steps rewarding `T = 5 > T = 2` breakthroughs. | `1× H200 141GB` | `~1.5 hrs` | **`~$6–$8`** | Monotonic accuracy curve `T = 1 < T = 2 < T = 3 < T = 5` on hard math & multi-file debugging. |
| **Stage 3 — Adaptive-`T` Router + MTP Alignment** | Calibrate state-delta early-exit threshold (`T ∈ {2, 4, 6}` per prompt/chunk) + `400`-step BF16 MTP drafter update. | `1× H200 141GB` | `~0.6 hrs` | **`~$2.50`** | Matches `T = 5–6` accuracy at `~T = 2.5` mean compute (`≥ 32 tok/s` local `mlx-serve`). |

**Total `v4_deep` Exploration Budget:** **`~$1.80` for Gate 0**, and **`~$18–$23` total** (~4.5 hours on H200) if Gate 0 gives the green light.
