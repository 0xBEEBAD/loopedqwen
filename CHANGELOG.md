# Changelog

## `v3.1.2` — Plugin `0.3.5` (Bonsai MTP Fix `0% → 78%`), Safe Pack Exporter, & `vLLM`/MLX Guards (2026-11-28)

### Key Improvements & Bug Fixes (`liblooped_qwen38` `v0.3.5`, PRs #1–#3)
1. **Synced `liblooped_qwen38.dylib` to `v0.3.5` with `CommunityServe/plugins` catalog (PR #3):**
   - Replaced custom unrotated Bonsai MTP head construction with host-rotated `Weight.side/.block`, saving ~`1.3 GB` RAM and fixing **Ternary Bonsai 2.5 27B (`1.76-bit`) MTP draft acceptance from `0.0%` → `71.8%–79.3%`** (`+41%` faster `<think>` decode on a `24 GB` M4 Pro Mac mini at `12.5 GB` peak Unified Memory with `32k` context).
   - Generalized `LoopCD` `ref_pass` (`1..T-1`), added per-model `loopcd` settings parsing, added LoopCD parameters to `CacheFacts.layout_namespace`, added `resident_bytes` adapter billing, hardened config validation, and fixed double-free error paths in `mtp.zig` and `plugin.zig` while keeping `thinking_default = .on` and `effort_vocab = .qwen38`.
   - Built against `mlx-serve-plugin-kit-26.11.4` (`Zig 0.17.0`), passed Zig unit tests + `mlx-serve plugin check` (`26.11.4`).
2. **Exporter symlink protection & regression tests (PR #2):**
   - `scripts/export_mlx_serve_pack.py` now routes all pack-owned JSON writes through `write_pack_file()` (never modifying base model files through stale symlinks), refuses `--out` dirs overlapping the base model (`check_out_dir()`), and drops stale base links (`remove_base_links()`), verified by 8 stdlib regression tests in `tests/test_export_mlx_serve_pack.py`.
3. **Checkpoint compatibility, `TP=1` enforcement, atomic hot-swap, & opt-in loop guards (PR #1):**
   - Added `LoopConfig.from_metadata` / `FlashLoopConfig.from_metadata` in `scripts/run_mlx.py`, strict `TP=1` checks in `install_cuda.sh`, CUDA-Graph-safe `cd_thinking_buf` + 1D packed batch isolation for `LoopCD-Hidden`, two-phase atomic `reload_loop_adapters()`, `T_max` pass-slot clamping, and opt-in `loop_guards.py` / `form_a_u1_quant.py` modules.
4. **Added MIT `LICENSE`**.

---

## `v3.1.1` — `mlx-serve` Reasoning/Sampler Defaults, `24 GB` Mac `16k` Context, `2.6×` MTP Fix, & Bonsai Hadamard Support (2026-11-28)

### Key Improvements & Bug Fixes (`liblooped_qwen38` `v0.3.4`)
1. **Enabled `<think>` reasoning & `temp = 0.6` by default in `mlx-serve` (`config.zig`, `export_mlx_serve_pack.py`):**
   - Fixed `p.chat.thinking_default` from `.off` → **`.on`**, set `p.chat.effort_vocab = .qwen38`, and updated exported `generation_config.json` from `"temperature": 1.0` → **`0.6`**. Previously, default chat requests ran with `thinking=false` and `temp=1.0` unless manually overridden.
2. **Restored full `16,384`-token context window & prefix cache on `24 GB` Macs (`install_mac.sh`, `export_mlx_serve_pack.py`):**
   - Stripped un-loaded `vision_tower.*` keys and `vision_config` from exported text packs (~`850 MB` of phantom weight billing saved on `mxfp4` / multimodal base packs).
   - On `< 32 GB` Macs (`24 GB`), `install_mac.sh` now defaults to `--no-mtp` (`--mtp` to force) + `--ctx-size 16384 --kv-quant 8`, freeing `~2.1 GB` so `mlx-serve` no longer clamps context to `890` tokens or `0 MB` hot-cache.
3. **Fixed `[Load::eval_gpu]` bug that disabled BF16 MTP speculative decoding (`mtp.zig`, `plugin.zig`):**
   - `mlx_load_safetensors` now loads `model-mtp.safetensors` and `loop_adapter.safetensors` on a CPU stream (`mlx_default_cpu_stream_new()`), restoring **`2.2×–2.6×` faster single-stream decode** on `32 GB+` Macs.
4. **Fixed `install_mac.sh` Homebrew `mlx-serve` detection & `plugin check` path:**
   - Fixed `find_compatible_mlx_serve` when `mlx-serve plugin --help` exits with code `1` (preventing duplicate standalone downloads when Homebrew `mlx-serve 26.11.4` is already installed) and fixed `plugin check` after `plugin install` strips the `lib` prefix.
5. **Added native Prism Bonsai 2.5 27B (`prism_hadamard_qwen35`) & Loop-Aware Mixed `4/6/8-bit` + `G1/G2` Gauge support:**
   - `liblooped_qwen38.dylib` (`v0.3.4`) now natively executes `block=1024` signed Walsh-Hadamard rotations (`mlx_hadamard_transform`) on `2-bit` ternary Bonsai packs (including chunked unrotated `8-bit` MTP head construction), fixed `6-bit` `_linear_dims` in `looped_qwen38.py`, and added `scripts/build_loop_mixed_pack.py`.

---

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
