---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
  - mlx
  - apple-silicon
  - looped-transformer
  - recurrent-depth
  - speculative-decoding
  - mtp
  - coding
  - qwen3.8
library_name: mlx
---

# Looped Qwen3.8-27B v2 (`ckpt_600` + Calibrated BF16 MTP)

A **62.8M-parameter (`240 MB`, `0.23%` of 27B) recurrent-depth adapter** (`gated_workspace`) plus a **calibrated 15-tensor BF16 Multi-Token Prediction (MTP) drafter (`~790 MB`)** that bolts test-time latent looping onto a frozen 8-bit `Qwen3.8-27B` backbone on Apple Silicon (`MLX` and `mlx-serve`).

- **Zero base-weight duplication:** Symlinks against your existing `Qwen3.8-27B-8bit` checkpoint (`~1.0 GB` download total).
- **Exact `T=1` bit-identity:** Setting `num_passes=1` reproduces stock `Qwen3.8-27B` bit-for-bit.
- **Faster end-to-end answers at `T=2`:** Calibrated BF16 MTP achieves **`3.57` draft accepts/round (`4.57` tokens/step)**, reaching **`36.7 tok/s` single-stream on M5 Max** (`99%` of stock `T=1`'s `37.1 tok/s`) while cutting tokens by `4%–51%` across public benchmarks.

## Files & SHA-256 Provenance

| File | Size | Description | SHA-256 |
|---|---:|---|---|
| `ckpt_600.safetensors` | `240 MB` | v2 `gated_workspace` loop adapter (682 FP32 tensors, `62,853,632` params) | `b870386115f94c0f685728471795d84ccf9be4fd1880c9de385bdebcabfeec8f` |
| `ckpt_600.json` | `<1 KB` | Exact `LoopConfig` architecture & training metadata | `5594ac8ec4e35a543b0b17b48f746c21732909caaf16303ed5c1f8763a7ef823` |
| `model-mtp.safetensors` | `~790 MB` | Calibrated 15-tensor BF16 native Qwen3.8 MTP head (`T=2` aligned) | *(see `SHA256SUMS`)* |

## Public Benchmark Summary (Greedy `pass@1`, Third-Party Suites Only)

| Public Benchmark | Stock `Qwen3.8-27B` (`T=1`) | **Looped v2 `T=2`** | Looped v2 `T=3` | Base `Inkling-2-Mini` (`3p`) | Interactive `B=1` Time (`T=1` → `T=2`) |
|---|---:|---:|---:|---:|---|
| **HumanEval+ (`n=164`, 80×, `<think>`)** | `91.5%` (`150/164`) | **`93.3%` (`153/164`, `+1.8 pp`)** | `91.5%` (`150/164`) | `90.2%` (`148/164`) | `19.5 s` → **`16.1 s` (`18% faster`)** |
| **MBPP+ (`n=378`, 80×, `<think>`)** | `82.5%` (`312/378`) | **`82.8%` (`313/378`, `+0.3 pp`)** | — | *queued* | `15.9 s` → `16.3 s` (`~1.0×`) |
| **AIME 2022–2024 (`n=90`, `4k` cap, zero-shot OOD)** | `51.1%` (`46/90`) | **`55.6%` (`50/90`, `+4.4 pp`)** | **`55.6%` (`50/90`, `-19%` caps)** | *pending `16k` grid* | `91.0 s` → **`88.4 s` (`3% faster`)** |
| **↳ AIME 2024 (`n=30`, `4k` cap, zero-shot OOD)** | `53.3%` (`16/30`) | **`60.0%` (`18/30`, `+6.7 pp`)** | **`63.3%` (`19/30`, `+10.0 pp`)** | *pending `16k` grid* | Monotonic depth scaling |
| **GSM8K Visible CoT (`n=45`, `1024`-tok)** | `97.8%` (`44/45`) | **`100.0%` (`45/45`, `-50%` tok)** | **`100.0%` (`45/45`)** | `97.0%` (`485/500`) | `10.7 s` → **`5.5 s` (`1.9× faster`)** |
| **LiveCodeBench v6 (`n=175`, `3k` cap)** | `53.1%` (`93/175`) | **`53.6%` (`90/168`)** | *`16k` running* | *queued* | — |
| **MBPP+ Direct (`n=378`, thinking off)** | **`77.5%` (`293/378`, `9` caps)** | `75.1%` (`284/378`, **`0` caps**, `-51%` tok) | — | *queued* | `2.71 s` → **`1.35 s` (`2.0× faster`)** |
| **HumanEval+ Direct (`n=164`, thinking off)** | **`93.9%` (`154/164`, `3` caps)** | `86.6%` (`142/164`, **`1` cap**, `-20%` tok) | — | *queued* | `6.83 s` → **`5.55 s` (`19% faster`)** |
| **AIME 2024 & 2025 (`16k` uncapped)** | *running* | *queued* | *queued* | *queued* | — |
| **GPQA Diamond (`n=198`, `16k` uncapped)** | *running* | *queued* | — | *queued* | — |
| **LiveCodeBench v6 (`n=175`, `16k` uncapped)** | *running* | *queued* | — | *queued* | — |

## Quick Usage with `mlx-serve`

```bash
git clone https://github.com/jasontitus/loopedqwen
cd loopedqwen

# Export zero-copy pack over your local Qwen3.8-27B-8bit directory
python scripts/export_mlx_serve_pack.py \
  --base-model /path/to/Qwen3.8-27B-8bit \
  --checkpoint ckpt_600.safetensors \
  --mtp model-mtp.safetensors \
  --out ./mlx_serve_pack

# Serve at T=2 with native continuous batching + BF16 MTP
mlx-serve --model "$PWD/mlx_serve_pack" \
  --host 127.0.0.1 --port 11234 --max-concurrent 24 --timeout 14400 \
  --config-overrides '{"looped_qwen":{"num_passes":2}}'
```

Full code, training scripts, Zig `mlx-serve` plugin patch, and raw per-item evaluation JSONLs: https://github.com/jasontitus/loopedqwen
