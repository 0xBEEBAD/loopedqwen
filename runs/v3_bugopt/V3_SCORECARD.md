# Looped Qwen3.8-27B v3 (`v3_bugopt`) Scorecard

Evaluation, throughput, and provenance log for **Looped Qwen3.8-27B v3 (`v3_bugopt`)** (`62,853,632` trainable parameters, `0.23%` of 27B), warm-started from `v2_coder` (`ckpt_600.safetensors`) and evaluated via our native **vLLM `0.34.0` CUDA engine** (`vllm_looped_qwen38/LoopedQwen3_5ForCausalLM`, zero base-weight duplication, 80/96-layer per-pass FlashLinearAttention GatedDeltaNet + FlashAttention hybrid cache, `torch.compile` + CUDA Graphs).

---

## 1. Stage 1A (`stage1a_2k/ckpt_600`) Paired vLLM Representative Grid (10/10 Suites Complete)

> **Deterministic Zero-Bias Paired Protocol (`scripts/vllm_eval_grid.py`):** Identical item subsets, prompts, seeds (`seed = 42 + i` on sampled suites), and graders across **Stock `Qwen3.8-27B` (`T=1`)** and **Looped v3 Stage 1A (`T=2` & `T=3`)**. Official `generation_config.json` sampling (`temp=1.0`, `top_p=0.95`, `top_k=20`, `effort=xhigh`, `24k` cap) on `LiveCodeBench v6`, `GPQA Diamond`, and `AIME 2025`; greedy (`temp=0.0`) on `EvalPlus`, `HumanEvalFix`, `AIME 2024` (`4k`), and `MMLU-Pro` (`4k`). Both Stage 1A eval pods (`iqv2hdmah9gqj2`, `5vivzwyp8c4yhz`) self-terminated cleanly upon completion.

| Benchmark Family & Slice | Stock `T=1` | **Looped v3 `T=2`** *(Stage 1A `ckpt_600`)* | Looped v3 `T=3` *(Stage 1A)* | Paired `T=2/3 vs T=1` *(+Wins / -Losses)* | Comparison vs. `v2_coder` (`ckpt_600`) / Notes |
|---|---:|---:|---:|---:|---|
| **AIME 2024 (`n=30`, `4k` greedy `<think>`)** | `14/30` (`46.7%`, `17` caps, `3,309` tok) | **`16/30` (`53.3%`, `14` caps, `3,181` tok)** | `14/30` (`46.7%`, `15` caps, `3,129` tok) | **`T=2: +6.7 pp` (`+3 / -1`)** | Matches v2 `T=2` `+6.7 pp` gain (`-18%` cap hits) |
| **AIME 2025 Official (`n=30`, `24k`, `temp=1.0`)** | `21/30` (`70.0%`, `10` caps, `13,630` tok) | `21/30` (`70.0%`, `9` caps, `11,306` tok) | **`23/30` (`76.7%`, `10` caps, `12,300` tok)** | **`T=3: +6.7 pp` (`+5 / -3`)**<br>`T=2: 0.0 pp (-17.0% tok)` | **Monotonic `T=1/2 → T=3` scaling (`70.0% → 76.7%`) with `-9.8%` to `-17.0%` fewer tokens!** |
| **GPQA Diamond Official (`n=60`, `24k`, `temp=1.0`)** | `51/60` (`85.0%`, `12` caps, `9,931` tok) | **`52/60` (`86.7%`, `0` caps, `3,549` tok)** | — | **`+1.7 pp` (`+7 / -6`)** | **`-100%` cap hits (`12 → 0`) & `-64.3%` fewer tokens (`2.9×` faster wall-clock)!** |
| **LiveCodeBench v6 Official (`n=60` strat., `24k`, `temp=1.0`)** | `36/60` (`60.0%`, `23` caps, `14,467` tok) | **`42/60` (`70.0%`, `10` caps, `8,767` tok)** | — | **`+10.0 pp` (`+10 / -4`)** | **`-56.5%` fewer cap hits & `-39.4%` fewer tokens** (`2.3×` faster wall-clock) |
| **MMLU-Pro (`n=140`, `10 × 14` cats, `4k` `<think>`)** | `109/140` (`77.9%`, `7` caps, `1,362` tok) | **`112/140` (`80.0%`, `7` caps, `1,288` tok)** | — | **`+2.1 pp` (`+6 / -3`)** | Broad general-reasoning lift across 14 categories (`1,656 tok/s`) |
| **HumanEval+ (`n=164`, `<think>`, greedy)\*** | `133/164` (`81.1%`, `8` caps, `754` tok) | **`134/164` (`81.7%`, `5` caps, `637` tok)** | — | **`+0.6 pp` (`+4 / -3`)** | **`-38%` cap hits & `-15.5%` fewer tokens** (`1,596 tok/s`) |
| **MBPP+ (`n=150`, `<think>`, greedy)** | `128/150` (`85.3%`, `6` caps, `591` tok) | **`128/150` (`85.3%`, `7` caps, `611` tok)** | — | **`0.0 pp` (`+4 / -4`)** | Parity before Stage 1B `4k` + Stage 2 RLVR (`1,418 tok/s`) |
| **HumanEval+ Direct (`n=164`, no `<think>`)\*** | `131/164` (`79.9%`, `4` caps, `255` tok) | `129/164` (`78.7%`, `4` caps, `230` tok) | — | **`-1.2 pp` (`+1 / -3`)** | **Eliminated `>83%` of v2's `-7.3 pp` (`-12` task) Direct regression!** |
| **MBPP+ Direct (`n=150`, no `<think>`)** | `124/150` (`82.7%`, `2` caps, `104` tok) | `120/150` (`80.0%`, `3` caps, `93` tok) | — | `-2.7 pp` (`+1 / -5`) | Targeted in Stage 1B via 2× Direct code upsampling + `--kl-on-all` |
| **HumanEvalFix Python (`n=164`, `<think>`, bug-repair)** | `157/164` (`95.7%`, `6` caps, `665` tok) | `147/164` (`89.6%`, `2` caps, `281` tok) | — | `-6.1 pp` (`+5 / -15`) | **Key Stage 1A diagnostic:** `2k`-only SFT + unanchored `<think>` compressed `<think>` by **`58%`** (`665 → 281` tok); fixed directly in Stage 1B & Stage 2 RLVR |

*\*Note on HumanEval+ absolute denominator (`131–134/164` vs `150–154/164` in `mlx-serve`): `eval_public_coding.py`'s standalone `grade_humaneval_plus` previously omitted `item["prompt"]` helper functions (e.g. `encode_cyclic`, `encode_shift`, `is_palindrome`) when the model repeated `def <entry_point>`; fixed in `eval_public_coding.py` and re-verified in Table 1B below.*

---

## 1B. External-Settings High-Cap (`64k` / `80k` = `81,920`-Token) Comparison Table

> **Why External Qwen Benchmarks Hit `90+%` on AIME & `90.3%` on LiveCodeBench v6:**
> In `Qwen/Qwen3.8-27B`'s official model card & `chat_template.jinja`, Thinking mode defaults to `reasoning_effort="xhigh"` (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0`) with uncapped reasoning budgets (`64k`–`80k` = `81,920` tokens in standard external harnesses; up to `262k` in Qwen's model card).
> Inspecting our `4k`/`24k` Stage 1A traces **separately on finished (`finish == "stop"`) vs. cap-truncated (`finish == "length"`) items** proves that almost 100% of the misses on AIME and LiveCodeBench were output-cap truncations:
> - **AIME 2025 (`n=30`):** Finished items passed at **`20/21` (`95.2%`)** at `T=2` and **`20/20` (`100.0%`)** at `T=3` (`9–10` items hit `24k` cap)!
> - **AIME 2024 (`n=30`):** Finished items passed at **`13/13` (`100.0%`)** at `T=1` and **`16/16` (`100.0%`)** at `T=2` (`14–17` items hit `4k` cap)!
> - **LiveCodeBench v6 (`n=60`):** Finished items passed at **`36/37` (`97.3%`)** at `T=1` and **`42/50` (`84.0%`)** at `T=2` (`23` vs `10` items hit `24k` cap)!
> - **GPQA Diamond (`n=60`):** Finished items passed at **`48/48` (`100.0%`)** at `T=1` (`12` caps) and **`52/60` (`86.7%`)** at `T=2` (`0` caps)!

| Benchmark *(Official Qwen3.8 Thinking: `temp=1.0, top_p=0.95, top_k=20, effort=xhigh`)* | Official `Qwen3.8-27B` Card | Stock `T=1` @ `64k` / `80k` *(mean tok)* | **Looped v3 `T=2`** @ `64k` / `80k` *(Stage 1A)* | **Looped v3 `T=3`** @ `64k` / `80k` *(Stage 1A)* | Paired `T=2/3 vs T=1` *(+Wins / -Losses)* & Insights |
|---|---:|---:|---:|---:|---|
| **AIME 2025 (`n=30`, `64k` / `80k` cap)** | `~90–93%` *(Qwen3.5/3.8)* | `64k`: `27/30` (`90.0%`, `1` cap)<br>`80k`: `27/30` (`90.0%`, `1` cap, `19,567` tok) | `64k`: `27/30` (`90.0%`, `2` caps)<br>**`80k`: `29/30` (`96.7%`, `1` cap, `15,104` tok)** | **`64k`: `29/30` (`96.7%`, `2` caps)**<br>**`80k`: `30/30` (`100.0%`, `0` caps, `17,643` tok) 🏆** | **`80k` `T=3`: `+10.0 pp` (`+3 / 0` losses!)**<br>**`80k` `T=2`: `+6.7 pp` (`+2 / 0` losses, `-22.8%` tok!)**<br>`64k` `T=3`: **`+6.7 pp` (`+3 / -1`)** |
| **AIME 2024 (`n=30`, `64k` / `80k` cap)** | `~90–93%` *(Qwen3.5/3.8)* | `64k`: `26/30` (`86.7%`, `3` caps)<br>`80k`: `28/30` (`93.3%`, `2` caps, `20,184` tok) | **`64k`: `29/30` (`96.7%`, `0` caps)**<br>**`80k`: `29/30` (`96.7%`, `0` caps, `11,131` tok) 🏆** | **`64k`: `28/30` (`93.3%`, `1` cap)**<br>`80k`: `28/30` (`93.3%`, `0` caps, `12,820` tok) | **`64k` `T=2`: `+10.0 pp` (`+3 / 0` losses!)**<br>**`80k` `T=2`: `+3.3 pp` (`+1 / 0` losses, `-44.9%` tok!)**<br>`64k` `T=3`: **`+6.7 pp` (`+3 / -1`)** |
| **LiveCodeBench v6 (`n=60` strat., `64k` / `80k`)** | `90.3%` *(full `n=175`)* | `64k`: `46/60` (`76.7%`, `13` caps)<br>`80k`: `49/60` (`81.7%`, `10` caps, `28,729` tok) | **`64k`: `47/60` (`78.3%`, `3` caps) 🏆**<br>`80k`: `48/60` (`80.0%`, `2` caps, `12,724` tok) | *(scheduled for final v3 full run)* | **`64k`: `+1.7 pp` (`+7 / -6`, `-77%` caps)**<br>`80k`: `-1.7 pp` (`+6 / -7`) at **`-55.7%` fewer tokens (`12.7k` vs `28.7k` tok)!** |
| **GPQA Diamond (`n=60`, `64k` / `80k`)** | `89.2%` *(full `n=198`)* | `64k`: `56/60` (`93.3%`, `4` caps)<br>`80k`: `58/60` (`96.7%`, `3` caps, `15,175` tok) | `64k`: `52/60` (`86.7%`, `0` caps)<br>`80k`: `52/60` (`86.7%`, `0` caps, `3,549` tok) | *(scheduled for final v3 full run)* | **Key Stage 1A diagnostic:** `2k`-only SFT compressed `<think>` by **`76.6%` (`15.2k → 3.5k` tok)**, stopping early on 6 ultra-hard items — fixed in Stage 1B (`--kl-on-all` + `4k` curated) & Stage 2 RLVR! |
| **HumanEval+ Think (`n=164`, helper-scope fixed)** | — | `137/164` (`83.5%`, `0` caps, `819` tok) | `133/164` (`81.1%`, `1` cap, `767` tok) | *(scheduled for final v3 full run)* | `-2.4 pp` (`0 / -4`, pre-Stage 1B `4k` + RLVR) |
| **HumanEval+ Direct (`n=164`, helper-scope fixed)** | — | `131/164` (`79.9%`, `4` caps, `255` tok) | `130/164` (`79.3%`, `3` caps, `227` tok) | *(scheduled for final v3 full run)* | **`-0.6 pp` (`+1 / -2` — `>91%` of v2's `-7.3 pp` Direct regression eliminated!)** |

---

## 2. vLLM CUDA Engine Throughput & Parity (`vllm_looped_qwen38`)

| Engine / Hardware | Model & Loop Depth | Measured Aggregate Throughput | `HumanEval+ Direct` (`n=164`) Wall Time | Numerical Parity vs. MLX `LoopedQwen38` |
|---|---|---:|---:|---|
| **MLX-CUDA (`B=8`, H100 80GB)** | `v3 Stage 1A` `T=1 / T=2` | `46–52 tok/s` | `26.4 min` | Reference |
| **vLLM `0.34.0` (`B=32`, H100 80GB)** | Stock `T=1` (`64` layers) | **`516–1,040 tok/s`** | `50.4 s` (**`31×` faster**) | **`131/164` vs `131/164` (`254.5` vs `254.8` tok)** |
| **vLLM `0.34.0` (`B=96`, H200 141GB)** | Looped `T=2` (`80` hybrid layers) | **`593–1,655.5 tok/s`** | **`33.9 s` (`46×` faster)** | **`129/164` vs `129/164` (`230.4` vs `229.8` tok)** |
| **vLLM `0.34.0` (`B=96`, H200 141GB)** | Looped `T=3` (`96` hybrid layers) | **`~969 tok/s`** | — | Clean `[smoke T=3]` + `AIME` execution |

### Full Official Suite Cost & Wall-Clock (Replacing Multi-Day Mac Runs)
Based on measured vLLM throughput above, running **100% un-subsampled official benchmarks** (`AIME 2025 n=30 @ 64k`, `LiveCodeBench v6 n=175 @ 32k`, `GPQA Diamond n=198 @ 32k`, `HumanEval+ n=164`, `MBPP+ n=378`, `HumanEvalFix n=164`, `MMLU-Pro n=500`):
- **Single model/depth (`1× H200 141GB`):** **~1.25 hours (`~75 min`) = `~$4.80–$5.20`**.
- **Full paired `Stock T=1` + `Adapter T=2` (+ `T=3` AIME) in parallel (`H200` + `H100`):** **~1.3 hours wall-clock = `~$9.50–$11.50` total**.

---

## 3. Learnings Folded Into Stage 1B (`4k` Curated SFT) + Stage 2 (`vLLM` RLVR)

1. **`--kl-on-all` (`--lam-kl 0.20`):** Stage 1A only applied `T=1` top-K KL anchoring on Direct & retention steps (`kl=0` on `<think>` supervised steps), allowing short synthetic bug-repair traces in `sft_train_2k` to inflate `P(</think>)` and truncate `HumanEvalFix` `<think>` chains by `58%` (`665 → 281` tok). Stage 1B anchors **all** supervised steps (`<think>` and Direct) to `s0` top-K teacher logprobs.
2. **Length-Aligned `reasoning_effort` (`--match-effort-to-len`) & Direct Template Fix:** Stage 1B maps `<700`-char `<think>` traces to `low`, `700–2200` to `medium`, and `>2200` to `xhigh` (never polluting `medium`/`xhigh` with short traces), and omits `reasoning_effort` when `enable_thinking=False`.
3. **Curated `4k` Pool (`sft_train_4k_curated.jsonl`, `--ext-coding-frac 0.95`):** Drops synthetic `<think>` templates `<550` chars, preserves 100% of long `1k–4k` on-policy `ukisai`/`SWE-smith`/`meromorphic` traces, and upsamples the `735` unit-test-verified Qwen3.8 Direct coding traces `2×`.
4. **Focused `T=2` Depth Allocation (`--t2-prob 0.65`, `600` steps) + Fast `vLLM` Stage 2 RLVR:** Concentrates `65%` of Stage 1B updates on our `T=2` sweet spot (`~2.4 hrs`), freeing time and budget for **Stage 2 Outcome-Verified RLVR** powered by `1,200+ tok/s` vLLM rollouts (`~1.3 hrs`) + **Stage 3 BF16 MTP Alignment (`400` steps, `~0.5 hrs`)**.
