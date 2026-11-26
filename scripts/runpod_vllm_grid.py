#!/usr/bin/env python3
"""Launch a RunPod H200 141GB (preferred for 24k batching) or H100 80GB pod
using `jasontitus/loopedqwen-vllm:latest`, run the 60s smoke gate + ~$8-$10
representative 9-benchmark grid (`scripts/vllm_eval_grid.py`), sync all JSONLs
to HF & local `runs/v3_bugopt/vllm_eval_stage1a_600/`, and unconditionally
terminate the pod via dual pod-side + local kill-switches.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runpod_v3_eval import scp_to
from runpod_v3_smoke import (
    read_gh_token,
    read_hf_token,
    read_runpod_key,
    ssh_run,
    terminate_pod,
    wait_for_ssh,
)
from runpod_v3_train import create_train_pod, pod_is_alive


def pod_alive_safe(api_key: str, pod_id: str, retries: int = 3) -> bool:
    """Retry transient RunPod GraphQL hiccups before concluding pod self-terminated."""
    for _ in range(retries):
        if pod_is_alive(api_key, pod_id):
            return True
        time.sleep(2)
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="jasontitus/loopedqwen-vllm:latest")
    ap.add_argument("--hf-repo", default="sliderforthewin/loopedqwen-v3-staging")
    ap.add_argument("--ckpt-hf-prefix", default="v3_runs/stage1a_2k")
    ap.add_argument("--ckpt-name", default="ckpt_600")
    ap.add_argument("--passes", default="1,2,3")
    ap.add_argument("--max-mins", type=int, default=135, help="Hard cap (~$8-$11 max)")
    ap.add_argument("--local-out", default="runs/v3_bugopt/vllm_eval_stage1a_600")
    args = ap.parse_args()

    api_key = read_runpod_key()
    hf_token = read_hf_token()
    gh_token = read_gh_token()
    ssh_pub = (Path.home() / ".ssh/id_ed25519.pub").read_text().strip()

    # Prefer H200 141GB (85 GB KV+GDN cache -> ~2x faster & cheaper total $ on 24k batching),
    # falling back cleanly to H100 80GB.
    candidates = [
        ("NVIDIA H200", "COMMUNITY"),
        ("NVIDIA H100 80GB HBM3", "COMMUNITY"),
        ("NVIDIA H200", "ALL"),
        ("NVIDIA H100 80GB HBM3", "ALL"),
    ]

    pod_id = None
    host = ""
    port = 0
    rc = 1
    t0 = time.time()
    local_out = Path(args.local_out)
    local_out.mkdir(parents=True, exist_ok=True)

    try:
        for gpu_type, cloud_type in candidates:
            try:
                cand_id = create_train_pod(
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
                    print(f"[vllm-grid] Supply constraint on {gpu_type} ({cloud_type}), trying next...", flush=True)
                    continue
                raise

            print(f"[vllm-grid] Probing CUDA & vLLM plugin on {cand_id} ({gpu_type}, {cloud_type})...", flush=True)
            try:
                cand_host, cand_port = wait_for_ssh(api_key, cand_id, timeout_s=480)
                ok = False
                for _ in range(15):
                    if ssh_run(
                        cand_host,
                        cand_port,
                        "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && "
                        "python3 -c 'import torch, vllm; from vllm.plugins import load_general_plugins; load_general_plugins(); from vllm import ModelRegistry; assert torch.cuda.is_available(); assert \"LoopedQwen3_5ForCausalLM\" in ModelRegistry.get_supported_archs(); print(\"VLLM_PLUGIN_OK\", vllm.__version__)'",
                        timeout_s=60,
                    ) == 0:
                        ok = True
                        break
                    time.sleep(5)
                if ok:
                    pod_id, host, port = cand_id, cand_host, cand_port
                    break
                terminate_pod(api_key, cand_id)
            except Exception as exc:
                print(f"[vllm-grid] Preflight failed on {cand_id}: {exc}", flush=True)
                try:
                    terminate_pod(api_key, cand_id)
                except Exception:
                    pass

        if not pod_id:
            raise RuntimeError("No healthy H200/H100 GPU available for vLLM grid")

        # Clone repo & copy benchmark files (~135 MB total, takes ~10-15s)
        prep_cmd = """set -euo pipefail
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
if [ -r /proc/1/environ ]; then
  eval "$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN|RUNPOD_API_KEY|RUNPOD_POD_ID)=' | sed 's/^/export /')" || true
fi
REPO_URL="https://x-access-token:${GITHUB_TOKEN}@github.com/jasontitus/loopedqwen.git"
rm -rf /workspace/loopedqwen
git clone --branch feat/v3-bugopt --single-branch "$REPO_URL" /workspace/loopedqwen
# Re-install editable plugin from latest git branch so any repo updates take effect immediately
python3 -m pip install --no-deps -e /workspace/loopedqwen/vllm_looped_qwen38
mkdir -p /workspace/loopedqwen/data/public_benchmarks /workspace/loopedqwen/runs/v3_bugopt/eval_ckpt
"""
        assert ssh_run(host, port, prep_cmd, timeout_s=120) == 0

        for rel in (
            "data/aime.parquet",
            "data/public_benchmarks/test-00000-of-00001-5973903632b82d40.parquet",
            "data/public_benchmarks/mbpp_plus.jsonl",
            "data/public_benchmarks/aime_2025.jsonl",
            "data/public_benchmarks/gpqa_diamond.jsonl",
            "data/public_benchmarks/test6.jsonl",
        ):
            assert scp_to(host, port, rel, f"/workspace/loopedqwen/{rel}") == 0

        max_secs = args.max_mins * 60
        remote_script = f"""#!/usr/bin/env bash
set -euo pipefail
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
export HF_HUB_ENABLE_HF_TRANSFER=1
if [ -r /proc/1/environ ]; then
  eval "$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN|RUNPOD_API_KEY|RUNPOD_POD_ID)=' | sed 's/^/export /')" || true
fi

self_terminate() {{
  local ec=$?
  echo "$ec" > /workspace/vllm_grid.rc
  echo "[vllm-pod] Exiting ($ec). Uploading results to HF & self-terminating pod ${{RUNPOD_POD_ID:-unknown}}..."
  python3 -c "
import os, json, urllib.request
from pathlib import Path
try:
    from huggingface_hub import HfApi
    api = HfApi()
    out_d = Path('/workspace/loopedqwen/runs/v3_bugopt/vllm_eval_stage1a_600')
    if out_d.exists():
        for p in out_d.glob('*'):
            if p.is_file():
                api.upload_file(path_or_fileobj=str(p), path_in_repo=f'v3_runs/vllm_eval_stage1a_600/{{p.name}}', repo_id='{args.hf_repo}')
    lp = Path('/workspace/vllm_grid.log')
    if lp.exists():
        api.upload_file(path_or_fileobj=str(lp), path_in_repo='v3_runs/vllm_eval_stage1a_600/vllm_grid.log', repo_id='{args.hf_repo}')
except Exception as e:
    print('upload warn:', e)
key = os.environ.get('RUNPOD_API_KEY', '')
pid = os.environ.get('RUNPOD_POD_ID', '')
if key and pid:
    req = urllib.request.Request(
        f'https://api.runpod.io/graphql?api_key={{key}}',
        data=json.dumps({{'query': 'mutation($id: String!) {{ podTerminate(input: {{podId: $id}}) }}', 'variables': {{'id': pid}}}}).encode(),
        headers={{'Content-Type': 'application/json', 'User-Agent': 'v3-vllm-self-terminate'}},
    )
    try:
        urllib.request.urlopen(req, timeout=20).read()
        print('[vllm-pod] Self-terminated pod', pid)
    except Exception as e:
        print('[vllm-pod] Self-terminate error:', e)
" || true
}}
trap 'exit 143' TERM INT
trap self_terminate EXIT

cd /workspace/loopedqwen
python3 -c "
from huggingface_hub import snapshot_download, hf_hub_download
snapshot_download('Qwen/Qwen3.8-27B')
for ext in ('.safetensors', '.json'):
    hf_hub_download(repo_id='{args.hf_repo}', filename='{args.ckpt_hf_prefix}/{args.ckpt_name}' + ext, local_dir='runs/v3_bugopt/eval_ckpt')
"
mv runs/v3_bugopt/eval_ckpt/{args.ckpt_hf_prefix}/* runs/v3_bugopt/eval_ckpt/

python3 -u scripts/vllm_eval_grid.py \\
  --model Qwen/Qwen3.8-27B \\
  --ckpt runs/v3_bugopt/eval_ckpt/{args.ckpt_name}.safetensors \\
  --passes {args.passes} \\
  --out-dir runs/v3_bugopt/vllm_eval_stage1a_600 \\
  --hf-repo {args.hf_repo}
"""
        wrapper = (
            f"cat <<'EOF_VLLM_GRID' > /workspace/run_vllm_grid.sh\n{remote_script}\nEOF_VLLM_GRID\n"
            f"chmod +x /workspace/run_vllm_grid.sh\n"
            f"nohup timeout --signal=TERM {max_secs} bash /workspace/run_vllm_grid.sh > /workspace/vllm_grid.log 2>&1 < /dev/null &\n"
            f"sleep 2 && ps aux | grep run_vllm_grid.sh | grep -v grep\n"
        )
        assert ssh_run(host, port, wrapper, timeout_s=60) == 0
        print(f"[vllm-grid] Detached vLLM grid started on pod {pod_id} (dual kill-switch, cap={args.max_mins}m). Polling every 60s...", flush=True)

        deadline = t0 + max_secs + 180
        while time.time() < deadline:
            time.sleep(60)
            if not pod_alive_safe(api_key, pod_id):
                print(f"[vllm-poll {(time.time()-t0)/60:.1f}m] Pod {pod_id} self-terminated!", flush=True)
                pod_id = None
                rc = 0
                break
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
                        "if [ -f /workspace/vllm_grid.rc ]; then echo DONE:$(cat /workspace/vllm_grid.rc); fi; tail -n 8 /workspace/vllm_grid.log 2>/dev/null || true",
                    ],
                    text=True,
                    timeout=30,
                )
            except Exception as exc:
                print(f"[vllm-poll {(time.time()-t0)/60:.1f}m] Transient SSH error ({exc}); retrying...", flush=True)
                continue
            lines = [ln for ln in out.splitlines() if ln.strip()]
            done_rc = None
            for ln in lines:
                if ln.startswith("DONE:"):
                    done_rc = int(ln.split(":", 1)[1].strip())
            tail = " | ".join(ln for ln in lines if not ln.startswith("DONE:"))[-280:]
            print(f"[vllm-poll {(time.time()-t0)/60:.1f}m] {tail}", flush=True)
            if done_rc is not None:
                rc = done_rc
                break
    finally:
        if pod_id and pod_alive_safe(api_key, pod_id, retries=2):
            try:
                terminate_pod(api_key, pod_id)
            except Exception as exc:
                print(f"[CRITICAL] Failed to terminate pod {pod_id}: {exc}", flush=True)

    print(f"[download] Syncing vllm_eval_stage1a_600 from {args.hf_repo} -> {local_out} ...", flush=True)
    subprocess.call([
        sys.executable, "-c",
        f"from huggingface_hub import snapshot_download; "
        f"snapshot_download(repo_id='{args.hf_repo}', allow_patterns=['v3_runs/vllm_eval_stage1a_600/*'], local_dir='{local_out}')"
    ])
    sys.exit(rc)


if __name__ == "__main__":
    main()
