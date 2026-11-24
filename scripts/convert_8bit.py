"""One-off: convert the bf16 Qwen3.8-27B checkpoint to 8-bit MLX."""
import sys
import time

import mlx.core as mx

SRC = "~/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
DST = "models/Qwen3.8-27B-8bit"

from mlx_lm.convert import convert

mx.reset_peak_memory()
t0 = time.time()
convert(SRC, DST, quantize=True, q_bits=8, q_group_size=64, dtype="bfloat16")
print(f"convert_seconds={time.time()-t0:.1f}")
print(f"peak_memory_gb={mx.get_peak_memory()/1e9:.2f}")
