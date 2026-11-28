# `looped_qwen38` — Zero-Fork `mlx-serve` Plugin for Looped Qwen3.8-27B

Standalone dynamic plugin (`liblooped_qwen38.dylib`) for [`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve) (`v26.11.4+`) implementing **Looped Qwen3.8-27B** (`v3`) recurrent core execution (`T=1 / 2 / 3`) + native 1-layer BF16 Multi-Token Prediction (`MTP`) speculative decoding.

No fork or source build of `mlx-serve` is required. Standard un-looped `Qwen3.5` / `Qwen3.6` / `Qwen3.8` checkpoints continue to run on `mlx-serve`'s built-in `qwen3_5` plugin (`looped_qwen38` claims `.by_marker` only when `loop_adapter.safetensors` or `"looped_qwen"` is present).

## Quick Install (Prebuilt macOS arm64 `.dylib`)

Download `liblooped_qwen38.dylib` from [`sliderforthewin/Looped-Qwen3.8-27B`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) and install into stock `mlx-serve v26.11.4+`:

```bash
mlx-serve plugin install liblooped_qwen38.dylib --yes
```

Ensure external plugins are enabled in `~/.mlx-serve/plugins.json`:

```json
{
  "enabled": true
}
```

Then export a zero-copy pack over `mlx-community/Qwen3.8-27B-4bit` (or `-8bit`) and serve:

```bash
python3 scripts/export_mlx_serve_pack.py \
  --base-model ~/.cache/huggingface/hub/models--mlx-community--Qwen3.8-27B-4bit/snapshots/<hash> \
  --adapter ckpt_final.safetensors \
  --mtp model-mtp.safetensors \
  --out ./Looped-Qwen3.8-27B-4bit-pack \
  --num-passes 2

mlx-serve serve --model $(pwd)/Looped-Qwen3.8-27B-4bit-pack --port 8080
```

To switch recurrent depth at launch (`T=1`, `T=2`, or `T=3`):

```bash
LOOPED_QWEN38_NUM_PASSES=3 mlx-serve serve --model $(pwd)/Looped-Qwen3.8-27B-4bit-pack --port 8080
```

## Build & Conformance Check from Source

Using `mlx-serve-plugin-kit-26.11.4` (ships Zig `0.17.0` in `.zig-toolchain/`):

```bash
# Point build.zig.zon's .mlx_serve_kit dependency at your extracted mlx-serve-plugin-kit-26.11.4
zig build -Doptimize=ReleaseFast
zig build test
mlx-serve plugin check ./zig-out/lib/liblooped_qwen38.dylib
```
