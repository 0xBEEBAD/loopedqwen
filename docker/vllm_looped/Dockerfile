# Pre-baked vLLM CUDA image with `vllm-looped-qwen38` plugin installed.
# Uses official `vllm/vllm-openai:latest` (which includes fused FlashLinearAttention
# GatedDeltaNet kernels, FlashAttention, V1 Hybrid Cache, and CUDA Graphs).
FROM vllm/vllm-openai:latest

ENV PYTHONUNBUFFERED=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    HF_HOME=/workspace/.cache/huggingface

RUN python3 -m pip install --no-cache-dir hf_transfer pyarrow httpx safetensors

# Copy & install the vllm_looped_qwen38 plugin package (entry point: vllm.general_plugins)
COPY vllm_looped_qwen38 /opt/vllm_looped_qwen38
RUN python3 -m pip install --no-cache-dir --no-deps -e /opt/vllm_looped_qwen38

# Reset entrypoint to bash so RunPod SSH + scripts work seamlessly
ENTRYPOINT []
CMD ["/bin/bash"]
WORKDIR /workspace
