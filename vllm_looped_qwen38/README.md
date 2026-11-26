# `vllm-looped-qwen38`: Native vLLM CUDA Plugin for Looped Qwen3.8-27B

Serves **Looped Qwen3.8-27B** (`gated_workspace` recurrent depth `T ∈ {1, 2, 3, 4}`) on NVIDIA GPUs inside upstream **vLLM** (`v0.34+`) with:
- **Zero base weight duplication:** Core passes `p = 1..T-1` share the frozen pass-0 weights by reference (0 extra GB of base weights; compatible with BF16 and FP8).
- **Native hybrid KV + FlashLinearAttention GatedDeltaNet state caching:** Every pass `p` registers a distinct layer prefix so vLLM's V1 Hybrid Cache Manager allocates independent KV & GDN states per pass with full continuous batching (`B=64+`) and CUDA Graphs.
- **Pre-folded pass gates & LoRAs:** `(pass_delta, rem_delta)` and `(g_state, g_mix, gamma, delta_kappa)` are pre-folded once at load time so `forward()` has zero dynamic indexing.

## Quick Start

```bash
pip install -e ./vllm_looped_qwen38

# Serve Qwen/Qwen3.8-27B at T=2 with your trained looped adapter:
VLLM_LOOPED_CKPT=/workspace/runs/v3_bugopt/stage1a_2k/ckpt_600.safetensors \
VLLM_LOOPED_NUM_PASSES=2 \
vllm serve Qwen/Qwen3.8-27B \
  --hf-overrides '{"architectures": ["LoopedQwen3_5ForCausalLM"]}' \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --port 8000
```
