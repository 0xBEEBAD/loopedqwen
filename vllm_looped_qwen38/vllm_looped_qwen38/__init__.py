"""vLLM general plugin registering Looped Qwen3.8-27B architectures."""
from __future__ import annotations


def register() -> None:
    """Register LoopedQwen3_5ForCausalLM and LoopedQwen3_5ForConditionalGeneration
    using lazy string imports so parent processes never initialize CUDA early.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "LoopedQwen3_5ForCausalLM",
        "vllm_looped_qwen38.modeling_looped_qwen3_5:LoopedQwen3_5ForCausalLM",
    )
    ModelRegistry.register_model(
        "LoopedQwen3_5ForConditionalGeneration",
        "vllm_looped_qwen38.modeling_looped_qwen3_5:LoopedQwen3_5ForConditionalGeneration",
    )
