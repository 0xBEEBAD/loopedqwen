"""vLLM V1 WorkerExtension for zero-restart in-place hot-swapping of
LoopedQwen3.8 adapters (`0.2s`) and `LoopCD-Hidden` `omega` (`0.001s`).

Preserves all buffer `data_ptr()`s so captured CUDA Graphs and `torch.compile`
artifacts remain 100% valid across swaps without engine restarts.
"""
from __future__ import annotations


class LoopedWorkerExtension:
    """Mixin attached to vLLM GPUWorker via `worker_extension_cls`."""

    def _unwrap_causal_lm(self):
        mr = getattr(self, "model_runner", None)
        model = getattr(mr, "model", None) if mr is not None else getattr(self, "model", None)
        model = getattr(model, "_orig_mod", model)
        if hasattr(model, "reload_loop_adapters"):
            return model
        if hasattr(model, "language_model") and hasattr(model.language_model, "reload_loop_adapters"):
            return model.language_model
        raise RuntimeError(f"Could not locate LoopedQwen3_5ForCausalLM on {type(model)}")

    def reload_loop_adapters(self, ckpt_path: str) -> str:
        lm = self._unwrap_causal_lm()
        return lm.reload_loop_adapters(ckpt_path)

    def set_loop_cd_omega(self, omega: float) -> float:
        lm = self._unwrap_causal_lm()
        return lm.set_loop_cd_omega(float(omega))
