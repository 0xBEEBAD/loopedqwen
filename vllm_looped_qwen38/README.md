# `vllm-looped-qwen38`: Native vLLM CUDA Plugin for Looped Qwen3.8-27B

Serves **Looped Qwen3.8-27B** (`gated_workspace` recurrent depth `T ∈ {1, 2, 3, 4}`) on NVIDIA GPUs inside upstream **vLLM** (`v0.34+`) with:
- **Zero base weight duplication:** Core passes `p = 1..T-1` share the frozen pass-0 weights by reference (0 extra GB of base weights; compatible with BF16 and FP8).
- **Native hybrid KV + FlashLinearAttention GatedDeltaNet state caching:** Every pass `p` registers a distinct layer prefix so vLLM's V1 Hybrid Cache Manager allocates independent KV & GDN states per pass with full continuous batching (`B=64+`) and CUDA Graphs.
- **Pre-folded pass gates & LoRAs:** `(pass_delta, rem_delta)` and `(g_state, g_mix, gamma, delta_kappa)` are pre-folded once at load time so `forward()` has zero dynamic indexing.
- **Zero-overhead `LoopCD-Hidden` (`arXiv:2610.02185`):** Defaults to `T=3` (`96` effective layers) with `LoopCD-Hidden` (`omega=0.15`, `ref="prev"`, RMS-matched at `L40`; `0` extra FLOPs, `0` extra cache), plus live CUDA-Graph-safe hot-swapping via `vllm_looped_qwen38.worker_ext.LoopedWorkerExtension`.

## Quick Start

```bash
pip install -e ./vllm_looped_qwen38

# Serve Qwen/Qwen3.8-27B with the default T=3 + LoopCD (omega=0.15, ref="prev") profile:
VLLM_LOOPED_CKPT=/workspace/runs/v31_recovery/ckpt_200.safetensors \
vllm serve Qwen/Qwen3.8-27B \
  --hf-overrides '{"architectures": ["LoopedQwen3_5ForCausalLM"]}' \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --port 8000

# Optional overrides (e.g. RAM-constrained T=2 unguided profile):
#   VLLM_LOOPED_NUM_PASSES=2 VLLM_LOOPED_CD_OMEGA=0.0
```
