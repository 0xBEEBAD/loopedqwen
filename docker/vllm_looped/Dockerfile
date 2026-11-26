# Pre-baked vLLM CUDA image with `vllm-looped-qwen38` plugin + RunPod SSH daemon.
FROM vllm/vllm-openai:latest

ENV PYTHONUNBUFFERED=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    HF_HOME=/workspace/.cache/huggingface

RUN python3 -m pip install --no-cache-dir hf_transfer pyarrow httpx safetensors

COPY vllm_looped_qwen38 /opt/vllm_looped_qwen38
RUN python3 -m pip install --no-cache-dir --no-deps -e /opt/vllm_looped_qwen38

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      openssh-server git rsync curl ca-certificates \
    && mkdir -p /var/run/sshd /root/.ssh \
    && chmod 700 /root/.ssh \
    && rm -rf /var/lib/apt/lists/* \
    && printf '#!/usr/bin/env bash\nset -e\nmkdir -p /var/run/sshd /root/.ssh /workspace\nchmod 700 /root/.ssh\nif [ -n "${PUBLIC_KEY:-}" ]; then\n  echo "$PUBLIC_KEY" > /root/.ssh/authorized_keys\n  chmod 600 /root/.ssh/authorized_keys\nfi\nenv | grep -E "^(HF_|GITHUB_|RUNPOD_|CUDA_|NVIDIA_|PATH=|LD_LIBRARY_PATH=)" > /etc/rp_environment || true\nssh-keygen -A >/dev/null 2>&1 || true\nexec /usr/sbin/sshd -D -e\n' > /start_runpod.sh \
    && chmod +x /start_runpod.sh

EXPOSE 22
ENTRYPOINT ["/start_runpod.sh"]
CMD []
WORKDIR /workspace
