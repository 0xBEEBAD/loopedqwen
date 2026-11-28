# Changelog

## `v3.1.0` — Turnkey Mac & CUDA Installers, Everyday User Guide, `LoopCD-Hidden`, & `Qwen3.8-Flash-Next` (2026-11-28)

### Highlights for AI Users
- **One-Command Mac Installer (`install_mac.sh`) & `.dmg` Disk Image (`Looped-Qwen3.8-Mac-Installer.dmg`):** Sets up `Looped-Qwen3.8-27B` end-to-end on Apple Silicon and automatically opens the built-in browser chat console (`http://127.0.0.1:11234`) when ready.
- **Zero Re-Download for Existing `mlx-serve` & Homebrew Users:** Automatically detects `/opt/homebrew/bin/mlx-serve` / `MLX-Serve.app` and reuses any `Qwen3.8-27B` pack already downloaded in `~/.mlx-serve/models/` or `~/.cache/huggingface/hub/` (`0 GB` base download, zero Python `pip` dependencies).
- **One-Command NVIDIA CUDA Installer (`install_cuda.sh`) & Zero-Config `vLLM` Plugin (`v0.3.1`):** Automatically selects `BF16` (`80 GB+` GPUs) vs. `FP8` (`48 GB` / `2×24 GB` GPUs with automatic `--tensor-parallel-size`) and auto-downloads the `240 MB` `v3.1` adapter from HuggingFace.
- **Plain-English Everyday AI User Guide (`docs/USER_GUIDE.md`):** Step-by-step instructions for Browser Chat, `MLX-Serve.app`, Claude Code, Cursor, Cline / Roo Code, Continue, OpenWebUI, and cloud GPUs.

### Model, Plugin, & Architecture Upgrades
- **`v3.1` Stop-Guard Adapter + `LoopCD-Hidden` (`arXiv:2610.02185`):** Native `LoopCD-Hidden` (`ω = 0.15` for `T >= 3`) is now built into **both** `liblooped_qwen38.dylib` (`v0.3.1` for `mlx-serve`) and `vllm_looped_qwen38` (`v0.3.1` for `vLLM`), lifting `v3.1` `+3.2 pp` across `314` thinking items (`0` extra FLOPs, `0` extra KV/SSM cache).
- **Looped `Qwen3.8-Flash-Next` (`qwen4_exp`) Support:** Added full MLX (`qwen4_exp_mlx.py`, `looped_qwen38_flash.py`, `scripts/train_flash_loop.py`) and zero-fork `vLLM` (`modeling_looped_qwen4_exp.py`) support for looping 4-stream Hyper-Connections + 512-expert MoE + QSA + PLE models with MTP and DFlash2 speculative decoding.

### Resolved Build & Setup Issues
1. **Fixed external Zig source builds (`plugins/looped_qwen38/build.zig.zon`):** Replaced a hardcoded local path with relative `mlx-serve-plugin-kit` and added `./plugins/looped_qwen38/build_from_source.sh` (which auto-downloads `mlx-serve-plugin-kit-26.11.4` and its pinned Zig `0.17.0` toolchain).
2. **Fixed `--adapter` CLI argument error in `scripts/export_mlx_serve_pack.py`:** Added `--adapter` as a first-class alias for `--checkpoint`, matching all README examples.
3. **Eliminated manual HuggingFace `<hash>` path hunting & `.json` sidecar crashes:** `export_mlx_serve_pack.py` now defaults to `--base-model auto` (scanning `~/.mlx-serve/models` and HuggingFace cache or resolving repo IDs directly), auto-downloads `v3.1/ckpt_200.safetensors` + `model-mtp.safetensors`, and falls back cleanly if a sibling `.json` metadata file is omitted.
4. **Fixed uncalibrated `drafter/` & stock `mtp.*` collisions on `mlx-serve` Qwen3.8 packs:** `export_mlx_serve_pack.py` now skips base `drafter/` directories and strips stock `mtp.*` shard index entries when attaching our Looped-calibrated `model-mtp.safetensors`.
5. **Fixed `mlx-serve` launch command mismatch:** Standardized `mlx-serve --model ...` / `mlx-serve run Looped-Qwen3.8-27B` across all docs and exported packs directly to `~/.mlx-serve/models/Looped-Qwen3.8-27B`.
6. **Fixed silent `T=1` zero-init fallback in `vllm_looped_qwen38`:** When `VLLM_LOOPED_CKPT` is unset, `vllm_looped_qwen38` now auto-downloads `v3.1/ckpt_200.safetensors` from `sliderforthewin/Looped-Qwen3.8-27B` instead of silently running zero-initialized adapters.
7. **Added pure-Python Mac runner without `mlx-serve`:** Added `install_mac.sh --python`, `scripts/run_mlx.py`, and root `requirements.txt` for users who want standalone Python `mlx-lm` execution.
