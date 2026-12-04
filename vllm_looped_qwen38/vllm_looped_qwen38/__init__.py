"""vLLM general plugin registering Looped Qwen3.8-27B architectures."""
from __future__ import annotations


def register() -> None:
    """Register Looped Qwen3.8-27B (`qwen3_5`) and Looped Qwen3.8-Flash-Next
    (`qwen4_exp`) architectures using lazy string imports so parent processes
    never initialize CUDA early.
    """
    import importlib.util
    import os
    from vllm import ModelRegistry

    # Isolate vLLM AOT/Inductor compile cache per `(num_passes, control_t1)` topology
    # so 64L (`control_t1`), 80L (`T=2`), and 96L (`T=3`) never collide on cached AOT graphs.
    ctrl = os.environ.get("VLLM_LOOPED_CONTROL_T1", "0").strip().lower() in ("1", "true", "yes")
    num_p = "1" if ctrl else os.environ.get("VLLM_LOOPED_NUM_PASSES", "auto").strip()
    topo_tag = f"loop_T{num_p}_ctrl{int(ctrl)}"
    base_cache = os.path.expanduser(os.environ.get("VLLM_CACHE_ROOT", "~/.cache/vllm"))
    if topo_tag not in base_cache:
        os.environ["VLLM_CACHE_ROOT"] = os.path.join(base_cache, topo_tag)

    ModelRegistry.register_model(
        "LoopedQwen3_5ForCausalLM",
        "vllm_looped_qwen38.modeling_looped_qwen3_5:LoopedQwen3_5ForCausalLM",
    )
    ModelRegistry.register_model(
        "LoopedQwen3_5ForConditionalGeneration",
        "vllm_looped_qwen38.modeling_looped_qwen3_5:LoopedQwen3_5ForConditionalGeneration",
    )
    import sys
    try:
        has_qwen4 = (
            "vllm.model_executor.models.qwen4_exp" in sys.modules
            or importlib.util.find_spec("vllm.model_executor.models.qwen4_exp") is not None
        )
    except (ModuleNotFoundError, ValueError):
        has_qwen4 = "vllm.model_executor.models.qwen4_exp" in sys.modules
    if has_qwen4:
        ModelRegistry.register_model(
            "LoopedQwen4ExpForCausalLM",
            "vllm_looped_qwen38.modeling_looped_qwen4_exp:LoopedQwen4ExpForCausalLM",
        )
        ModelRegistry.register_model(
            "LoopedQwen4ExpForConditionalGeneration",
            "vllm_looped_qwen38.modeling_looped_qwen4_exp:LoopedQwen4ExpForConditionalGeneration",
        )
