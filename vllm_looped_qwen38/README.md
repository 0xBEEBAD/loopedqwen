# `vllm-looped-qwen38` — Zero-Fork CUDA `vLLM` Plugin

Standalone `vllm.general_plugins` package for **Looped Qwen3.8-27B** (`LoopedQwen3_5ForCausalLM` / `LoopedQwen3_5ForConditionalGeneration`) and **Looped Qwen3.8-Flash-Next** (`LoopedQwen4ExpForCausalLM` / `LoopedQwen4ExpForConditionalGeneration`).

- **Zero base-weight duplication:** Extra recurrent passes share pass-0 projections by reference (`0` extra GB of trunk weights; works cleanly with BF16, FP8, and quantized weights).
- **Auto-downloaded `240 MB` `v3.1` adapter:** When `VLLM_LOOPED_CKPT` is unset, `vllm_looped_qwen38` automatically downloads `v3.1/ckpt_200.safetensors` + `v3.1/ckpt_200.json` from [`sliderforthewin/Looped-Qwen3.8-27B`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) via `huggingface_hub`.
- **Native V1 Hybrid KV + GatedDeltaNet Cache + `LoopCD-Hidden`:** Defaults to `T=3` with `LoopCD-Hidden` (`omega=0.15, ref="prev", rms_match=True`), full continuous batching, prefix caching, and CUDA Graphs.

## 2-Command Quickstart (NVIDIA GPU)

```bash
pip install "git+https://github.com/jasontitus/loopedqwen.git#subdirectory=vllm_looped_qwen38"

# 80 GB+ GPU (H100 / H200 / A100-80GB) — BF16:
vllm serve Qwen/Qwen3.8-27B \
  --hf-overrides '{"architectures":["LoopedQwen3_5ForCausalLM"]}' \
  --dtype bfloat16 \
  --max-model-len 81920
```

For **48 GB GPUs** (`L40S`, `RTX 6000 Ada`, `A6000`) or **2×24 GB GPUs** (`2× RTX 4090` with `--tensor-parallel-size 2`), use the official FP8 base checkpoint:

```bash
vllm serve Qwen/Qwen3.8-27B-FP8 \
  --hf-overrides '{"architectures":["LoopedQwen3_5ForCausalLM"]}' \
  --max-model-len 65536
```

## Runtime Environment Variables

| Variable | Default | Description |
|---|---|---|
| `VLLM_LOOPED_CKPT` | `v3.1` *(auto-downloaded)* | `"v3.1"`, `"v3"`, `"org/repo:path.safetensors"`, `/local/path/ckpt.safetensors`, or `"none"` (zero-init `T=1` identity) |
| `VLLM_LOOPED_NUM_PASSES` | `3` | Recurrent core passes `T` (`1`, `2`, `3`, or `4`) |
| `VLLM_LOOPED_CD_OMEGA` | `0.15` *(when `T>=3`)* | `LoopCD-Hidden` extrapolation weight (`0.0` disables) |
| `VLLM_LOOPED_CD_REF` | `prev` | `"prev"` (`m_{T-2}`) or `"first"` (`m_0`) |
| `VLLM_LOOPED_CD_RMS_MATCH` | `1` | Per-token RMS matching to `m_{T-1}` (`1` or `0`) |
