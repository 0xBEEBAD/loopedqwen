# Looped Qwen3.8-27B on MLX (v2 Coding + MTP + DFlash2)

Recurrent-depth architecture and training suite around `Qwen/Qwen3.8-27B` on Apple Silicon (`MLX`), engineered to improve multi-step coding, bug-fixing, and invariant reasoning while preserving Qwen3.8's RL-trained `<think>` priors and fast speculative decoding (`MTP` and `DFlash2`).

## Core Modules

- [`looped_qwen38.py`](looped_qwen38.py) — v2 `gated_workspace` wrapper: full-width (`5120`-d) zero-init anchor-grounded recurrence, `(pass_idx, remaining)` conditioning, routing + output LoRA across Full Attention (`q/k/v/o`) and Gated DeltaNet (`in_proj_qkv`, `in_proj_b`, `in_proj_a`, `out_proj`), `bfloat16` eval fast path, detached 40-layer stem, and `MTP` / `DFlash2` hidden-state hooks.
- [`speculative.py`](speculative.py) — $O(1)$ zero-copy `ArraysCache` + `KVCache` snapshot/rollback, `Qwen38MTPHead` extraction & lossless `mtp_speculative_stream` (with Deferred-Commit Snapshot Verification and `--think-cap`), and `DFlashTargetAdapter` (`target_layer_ids = [5, 19, 33, 47, 61]`) + `dflash_speculative_generate`.
- [`train_loop.py`](train_loop.py) — Coding-first trainer combining `<think>` (`low`/`medium`/`xhigh`) and direct modes, detached stem + top-$K$ sparse KL retention across all depths `T in {2, 3, 4}`, pre-`lm_head` slicing, gradient accumulation, joint `LoopMTP` supervision, and `DFlash2` tap alignment.
- [`train_drafter.py`](train_drafter.py) — Fast post-loop `MTP` head LoRA/from-scratch calibration (exporting standard merged BF16 `model-mtp.safetensors`) and `DFlash2` tap-bridge calibration.
- [`data/coding_tasks.py`](data/coding_tasks.py), [`scripts/fetch_hf_qwen38_traces.py`](scripts/fetch_hf_qwen38_traces.py) & [`scripts/distill_coding_traces.py`](scripts/distill_coding_traces.py) — Runtime-verified bug-fixing & invariant-preservation generators, instant Hugging Face `Qwen3.8-27B` trace fetcher/AST-filter, and local batched distillation.
- [`scripts/serve_loop.py`](scripts/serve_loop.py) & [`scripts/eval_coding.py`](scripts/eval_coding.py) — OpenAI-compatible endpoint (`qwen38-t<N>-{off,low,medium,xhigh}` with `--enable-mtp`) and paired unit-test coding evaluator.

## Runbooks, Archiving & Historical Evidence

- [Handoff, v2 coding training & MTP/DFlash2 runbook](HANDOFF.md)
- [Archived Gate 4 winning adapter (`gate4-cotret-300`) & rollback guide](archive/gate4_cotret_300/README.md) ([GitHub Release weights](https://github.com/jasontitus/loopedqwen/releases/tag/gate4-cotret-300))
- [`scripts/archive_adapter.py`](scripts/archive_adapter.py) — Snapshot any local checkpoint + JSON + SHA-256 + git/runtime provenance into `archive/local_<name>/` (or publish to GitHub Releases)
- [Gate 3 / Gate 4 results and protocol history](runs/RESULTS.md)
