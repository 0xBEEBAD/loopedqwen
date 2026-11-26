#!/usr/bin/env python3
"""Autonomous RunPod runner for Looped Qwen3.8-27B v3 Stage 1A + Stage 1B + Stage 3 MTP.

Safety guarantees:
  * Uses pre-baked image `jasontitus/loopedqwen-v3:cu128` (zero pip install time).
  * Downloads Qwen/Qwen3.8-27B + warm-start checkpoints + verified v3_data/ from
    private HF repo `sliderforthewin/loopedqwen-v3-staging` in ~95 seconds.
  * Syncs EVERY saved checkpoint (`ckpt_*.safetensors` + `train.jsonl`) to
    `sliderforthewin/loopedqwen-v3-staging` immediately after save so ephemeral
    Community Cloud crashes can never lose progress.
  * Enforces a hard wall-clock timeout (`--max-hours`) and unconditionally
    terminates the RunPod pod in a `finally:` block so it can never be left billing.
  * Downloads final Stage 1B checkpoint + calibrated BF16 MTP head + training logs
    back to local `runs/v3_bugopt/`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runpod_v3_smoke import (
    create_pod,
    read_gh_token,
    read_hf_token,
    read_runpod_key,
    ssh_run,
    terminate_pod,
    wait_for_ssh,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", default="NVIDIA H100 80GB HBM3")
    ap.add_argument("--cloud", default="COMMUNITY", choices=["COMMUNITY", "SECURE", "ALL"])
    ap.add_argument("--image", default="jasontitus/loopedqwen-v3:cu128")
    ap.add_argument("--hf-repo", default="sliderforthewin/loopedqwen-v3-staging")
    ap.add_argument("--steps-1a", type=int, default=600)
    ap.add_argument("--steps-1b", type=int, default=1200)
    ap.add_argument("--steps-mtp", type=int, default=400)
    ap.add_argument("--memory-limit-gb", type=float, default=75.0)
    ap.add_argument("--max-hours", type=float, default=7.5)
    ap.add_argument("--local-out", default="runs/v3_bugopt")
    args = ap.parse_args()

    api_key = read_runpod_key()
    hf_token = read_hf_token()
    gh_token = read_gh_token()
    ssh_pub = (Path.home() / ".ssh/id_ed25519.pub").read_text().strip()

    candidates = [(args.gpu, args.cloud)]
    if args.gpu == "NVIDIA H100 80GB HBM3" and args.cloud == "COMMUNITY":
        candidates.extend([
            ("NVIDIA H100 80GB HBM3", "ALL"),
            ("NVIDIA H200", "COMMUNITY"),
        ])

    pod_id = None
    host = ""
    port = 0
    t_start = time.time()
    try:
        for gpu_type, cloud_type in candidates:
            try:
                cand_id = create_pod(
                    api_key,
                    gpu_type=gpu_type,
                    image=args.image,
                    cloud_type=cloud_type,
                    hf_token=hf_token,
                    gh_token=gh_token,
                    ssh_pub=ssh_pub,
                )
            except RuntimeError as exc:
                if "SUPPLY_CONSTRAINT" in str(exc):
                    print(f"[train] Supply constraint on {gpu_type} ({cloud_type}), trying next...", flush=True)
                    continue
                raise

            print(f"[train] Probing GPU & MLX-CUDA on pod {cand_id} ({gpu_type}, {cloud_type})...", flush=True)
            try:
                cand_host, cand_port = wait_for_ssh(api_key, cand_id, timeout_s=360)
                ssh_ok = False
                for _ in range(15):
                    if ssh_run(cand_host, cand_port, "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && python3 -c 'import mlx.core as mx; assert mx.cuda.is_available(); print(\"MLX_CUDA_OK\", mx.__version__)'", timeout_s=45) == 0:
                        ssh_ok = True
                        break
                    time.sleep(5)
                if ssh_ok:
                    pod_id, host, port = cand_id, cand_host, cand_port
                    break
                print(f"[train] Host failed MLX-CUDA preflight on {cand_id}; terminating and trying next candidate...", flush=True)
                terminate_pod(api_key, cand_id)
            except Exception as exc:
                print(f"[train] Preflight error on {cand_id} ({exc}); terminating and trying next candidate...", flush=True)
                try:
                    terminate_pod(api_key, cand_id)
                except Exception:
                    pass
        if not pod_id:
            raise RuntimeError("No healthy MLX-CUDA GPU available on RunPod")

        post_ckpt_1a = (
            f"python3 -c \"import os; from pathlib import Path; from huggingface_hub import HfApi; "
            f"api=HfApi(); p=Path('{{ckpt}}'); "
            f"api.upload_file(path_or_fileobj=str(p), path_in_repo=f'v3_runs/stage1a_2k/{{p.name}}', repo_id='{args.hf_repo}'); "
            f"j=p.with_suffix('.json'); j.exists() and api.upload_file(path_or_fileobj=str(j), path_in_repo=f'v3_runs/stage1a_2k/{{j.name}}', repo_id='{args.hf_repo}'); "
            f"tl=p.parent/'train.jsonl'; tl.exists() and api.upload_file(path_or_fileobj=str(tl), path_in_repo='v3_runs/stage1a_2k/train.jsonl', repo_id='{args.hf_repo}')\""
        )
        post_ckpt_1b = (
            f"python3 -c \"import os; from pathlib import Path; from huggingface_hub import HfApi; "
            f"api=HfApi(); p=Path('{{ckpt}}'); "
            f"api.upload_file(path_or_fileobj=str(p), path_in_repo=f'v3_runs/stage1b_4k/{{p.name}}', repo_id='{args.hf_repo}'); "
            f"j=p.with_suffix('.json'); j.exists() and api.upload_file(path_or_fileobj=str(j), path_in_repo=f'v3_runs/stage1b_4k/{{j.name}}', repo_id='{args.hf_repo}'); "
            f"tl=p.parent/'train.jsonl'; tl.exists() and api.upload_file(path_or_fileobj=str(tl), path_in_repo='v3_runs/stage1b_4k/train.jsonl', repo_id='{args.hf_repo}')\""
        )

        remote_script = f"""set -euo pipefail
nvidia-smi
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
export HF_HUB_ENABLE_HF_TRANSFER=1
if [ -z "${{GITHUB_TOKEN:-}}" ] && [ -r /proc/1/environ ]; then
  eval "$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN)=' | sed 's/^/export /')" || true
fi

REPO_URL="https://x-access-token:${{GITHUB_TOKEN}}@github.com/jasontitus/loopedqwen.git"
rm -rf /workspace/loopedqwen
git clone --branch feat/v3-bugopt --single-branch "$REPO_URL" /workspace/loopedqwen
cd /workspace/loopedqwen
bash scripts/runpod_v3_setup.sh

echo "=== Downloading v3 dataset from {args.hf_repo} ==="
python3 -c "
from huggingface_hub import hf_hub_download
for fname in ['sft_train_2k.jsonl', 'sft_train_4k.jsonl', 'manifest.json']:
    hf_hub_download(repo_id='{args.hf_repo}', filename=f'v3_data/{{fname}}', local_dir='data/v3_bugopt')
"
mv data/v3_bugopt/v3_data/* data/v3_bugopt/
ls -lh data/v3_bugopt/

echo "================ PHASE 1A: seq_len=2048, {args.steps_1a} steps ================"
python3 -u train_loop.py \
  --model Qwen/Qwen3.8-27B \
  --resume runs/v2_coder/ckpt_600.safetensors \
  --mtp-weights runs/v2_coder/model-mtp.safetensors \
  --code-data data/v3_bugopt/sft_train_2k.jsonl \
  --ext-coding-frac 0.85 --drop-truncated --respect-item-thinking --kl-on-direct \
  --n-coding 200 --n-per-latent-task 200 \
  --steps {args.steps_1a} --grad-accum 2 --seq-len 2048 --delta-chunk-size 64 \
  --lr 3e-5 --lora-lr 1e-5 \
  --lam-kl 0.15 --lam-mtp 0.15 --lam-dflash 0.02 \
  --thinking-mix 0.80 --ret-frac 0.25 --max-train-passes 4 \
  --memory-limit-gb {args.memory_limit_gb} --ckpt-every 150 --auto-resume \
  --post-ckpt-cmd {post_ckpt_1a!r} \
  --out runs/v3_bugopt/stage1a_2k

echo "================ PHASE 1B: seq_len=4096, {args.steps_1b} steps ================"
python3 -u train_loop.py \
  --model Qwen/Qwen3.8-27B \
  --resume runs/v3_bugopt/stage1a_2k/ckpt_{args.steps_1a}.safetensors \
  --mtp-weights runs/v2_coder/model-mtp.safetensors \
  --code-data data/v3_bugopt/sft_train_4k.jsonl \
  --ext-coding-frac 0.85 --drop-truncated --respect-item-thinking --kl-on-direct \
  --n-coding 200 --n-per-latent-task 200 \
  --steps {args.steps_1b} --grad-accum 2 --seq-len 4096 --delta-chunk-size 128 \
  --lr 2e-5 --lora-lr 7e-6 \
  --lam-kl 0.15 --lam-mtp 0.15 --lam-dflash 0.02 \
  --thinking-mix 0.80 --ret-frac 0.25 --max-train-passes 4 \
  --memory-limit-gb {args.memory_limit_gb} --ckpt-every 200 --auto-resume \
  --post-ckpt-cmd {post_ckpt_1b!r} \
  --out runs/v3_bugopt/stage1b_4k

echo "================ STAGE 3: BF16 MTP Drafter Re-Calibration ({args.steps_mtp} steps) ================"
python3 -u train_drafter.py \
  --model Qwen/Qwen3.8-27B \
  --checkpoint runs/v3_bugopt/stage1b_4k/ckpt_{args.steps_1b}.safetensors \
  --mtp-weights runs/v2_coder/model-mtp.safetensors \
  --code-data data/v3_bugopt/sft_train_2k.jsonl \
  --mode mtp --depth 2 --steps {args.steps_mtp} \
  --out runs/v3_bugopt/drafter_stage1

python3 -c "
from pathlib import Path
from huggingface_hub import HfApi
api = HfApi()
for p in Path('runs/v3_bugopt/drafter_stage1').glob('*'):
    if p.is_file():
        api.upload_file(path_or_fileobj=str(p), path_in_repo=f'v3_runs/drafter_stage1/{{p.name}}', repo_id='{args.hf_repo}')
print('Uploaded calibrated MTP drafter!')
"
echo "================ ALL V3 STAGE 1 + MTP COMPLETE ================"
"""
        # Write remote script & launch detached with hard timeout so brief SSH drops cannot abort training
        max_secs = int(args.max_hours * 3600)
        wrapper = (
            f"cat <<'EOF_V3_TRAIN' > /workspace/run_train.sh\n{remote_script}\nEOF_V3_TRAIN\n"
            f"chmod +x /workspace/run_train.sh\n"
            f"nohup bash -c 'timeout {max_secs} bash /workspace/run_train.sh > /workspace/train.log 2>&1; echo $? > /workspace/train.rc' < /dev/null > /dev/null 2>&1 &\n"
            f"sleep 2 && ps aux | grep run_train.sh | grep -v grep\n"
        )
        assert ssh_run(host, port, wrapper, timeout_s=60) == 0, "Failed to launch remote run_train.sh"
        print(f"[train] Detached training started on pod {pod_id}. Polling progress every 60s (cap={args.max_hours}h)...", flush=True)

        deadline = t_start + max_secs + 120
        rc = 1
        while time.time() < deadline:
            time.sleep(60)
            try:
                out = subprocess.check_output(
                    [
                        "ssh",
                        "-i", str(Path.home() / ".ssh/id_ed25519"),
                        "-p", str(port),
                        "-o", "StrictHostKeyChecking=no",
                        "-o", "UserKnownHostsFile=/dev/null",
                        "-o", "ConnectTimeout=15",
                        f"root@{host}",
                        "if [ -f /workspace/train.rc ]; then echo DONE:$(cat /workspace/train.rc); fi; tail -n 6 /workspace/train.log 2>/dev/null || true",
                    ],
                    text=True,
                    timeout=30,
                )
            except Exception as exc:
                print(f"[poll] Transient SSH error ({exc}); retrying in 60s...", flush=True)
                continue

            lines = [ln for ln in out.splitlines() if ln.strip()]
            done_rc = None
            for ln in lines:
                if ln.startswith("DONE:"):
                    done_rc = int(ln.split(":", 1)[1].strip())
            tail = " | ".join(ln for ln in lines if not ln.startswith("DONE:"))[-260:]
            print(f"[poll {(time.time()-t_start)/60:.1f}m] {tail}", flush=True)
            if done_rc is not None:
                rc = done_rc
                break

        print(f"[train] Remote training finished with code {rc} after {(time.time() - t_start)/3600:.2f}h", flush=True)

        # Pull final artifacts back to local runs/v3_bugopt from private HF repo
        local_out = Path(args.local_out)
        local_out.mkdir(parents=True, exist_ok=True)
        subprocess.call([
            sys.executable, "-c",
            f"from huggingface_hub import snapshot_download; "
            f"snapshot_download(repo_id='{args.hf_repo}', allow_patterns=['v3_runs/*'], local_dir='{local_out}')"
        ])
        sys.exit(rc)
    finally:
        if pod_id:
            try:
                terminate_pod(api_key, pod_id)
            except Exception as exc:
                print(f"[CRITICAL] Failed to terminate pod {pod_id}: {exc}", flush=True)


if __name__ == "__main__":
    main()
