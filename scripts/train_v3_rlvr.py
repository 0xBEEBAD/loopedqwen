#!/usr/bin/env python3
"""Stage 2 — vLLM-Accelerated Outcome-Verified RLVR (GSPO + T=1 KL + LoopMTP)
for Looped Qwen3.8-27B v3 (`v3_bugopt`).

Combines `vllm_looped_qwen38` (`1,200+ tok/s` batched CUDA rollout generation) with
`LoopedQwen38` MLX-CUDA training in two isolated phases so PyTorch/vLLM and MLX never
compete for GPU memory:

  * Phase 1 (`--phase rollouts`, run under `/opt/vllm/bin/python`):
    1. Loads `rlvr_pool.jsonl` (unit-tested KodCode / LeetCode / MBPP-train tasks,
       zero-contamination deduped against all 3,929 public benchmark prompts) PLUS
       subprocess-verified multi-condition bug-repair tasks (`_gen_multifile_bugfix`).
    2. Probes Stock `T=1` greedy on the sampled prompts (~2 min) to identify hard
       tasks where Stock `T=1` fails (`pass_t1 == False`).
    3. Generates `G=6` on-policy group rollouts per prompt across `T=2` (70%) and
       `T=3` (30%), covering both `<think>` (75%) and Direct `enable_thinking=False` (25%).
    4. Executes every candidate solution in an isolated Python subprocess (`timeout=3.5s`)
       and computes leave-one-out RLOO / GSPO advantages with:
         - `+1.00` unit-test pass reward
         - `+0.30` depth-contrastive bonus (`T=2/3` passes where `T=1` failed)
         - `+0.08` clean-stop bonus (`finish == "stop"` when `passed`)
         - `-0.25` premature-`<think>` compression penalty (`<350` chars & failed)

  * Phase 2 (`--phase update`, run under MLX-CUDA `python3`):
    1. Warm-starts `LoopedQwen38` from `stage1b_4k/ckpt_600.safetensors`.
    2. Pre-computes exact reference Stage 1B sequence NLL `old_ce` (`no_grad`, ~2.5 min).
    3. Optimizes Qwen's clipped Group Sequence Policy Optimization (GSPO) surrogate:
         `ratio = exp(clip(old_ce - ce_theta, -2, 2))`
         `L_GSPO = -min(ratio * A, clip(ratio, 1-eps, 1+eps) * A) + 0.5 * beta * (old_ce - ce_theta)^2`
       jointly with `T=1` top-K sparse KL anchoring (`--lam-kl 0.20`), `LoopMTP`
       supervision (`--lam-mtp 0.12`), and 20% retention steps (`DFlash2` + `GSM8K`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "vllm_looped_qwen38"))


def verify_rlvr_item(problem: dict, raw_text: str, thinking: bool, timeout_s: float = 3.5) -> Tuple[bool, str]:
    from distill_v3_direct import extract_python_code, verify_problem_solution

    if thinking:
        if "</think>" not in raw_text:
            return False, "unclosed_think"
        body = raw_text.rpartition("</think>")[2]
    else:
        body = raw_text.rpartition("</think>")[2] if "</think>" in raw_text else raw_text

    code = extract_python_code(body)
    if not code or len(code) < 12:
        return False, "empty_code"

    if problem.get("harness") == "bugfix":
        script = f"{code}\n\n{problem['test_code']}\n"
        with tempfile.TemporaryDirectory(prefix="v3_bf_") as td:
            p = Path(td) / "run_bf.py"
            p.write_text(script)
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(p)],
                    cwd=td,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                return (proc.returncode == 0), ("ok" if proc.returncode == 0 else "assert_fail")
            except Exception as exc:
                return False, str(exc)[:80]

    return verify_problem_solution(problem, code, timeout_s=timeout_s)


def _grade_worker(payload: Tuple[int, dict, str, bool]) -> Tuple[int, bool, str]:
    idx, prob, txt, thinking = payload
    ok, reason = verify_rlvr_item(prob, txt, thinking)
    return idx, ok, reason


def build_bugfix_rlvr_items(n_items: int, seed: int = 1234) -> List[dict]:
    from build_v3_dataset import _gen_multifile_bugfix, _verify_bugfix_worker

    rng = random.Random(seed)
    out: List[dict] = []
    attempts = 0
    while len(out) < n_items and attempts < n_items * 3:
        attempts += 1
        item, ver_payload = _gen_multifile_bugfix(rng)
        ok, _ = _verify_bugfix_worker(ver_payload)
        if not ok:
            continue
        _, _, tests = ver_payload
        out.append({
            "id": f"v3_bugfix_rlvr:{len(out)}",
            "source": "v3_verified_multifile_bugfix",
            "harness": "bugfix",
            "prompt": item["prompt"],
            "test_code": tests,
            "prefix_code": "",
            "entry_point": "",
            "force_thinking": True,
        })
    return out


def _vllm_subproc_generate(
    *,
    model_id: str,
    ckpt: str,
    T: int,
    prompts: List[str],
    sampling_dicts: List[dict],
    tmp_dir: Path,
    tag: str,
) -> List[dict]:
    in_p = tmp_dir / f"vllm_in_{tag}_T{T}.json"
    out_p = tmp_dir / f"vllm_out_{tag}_T{T}.json"
    in_p.write_text(json.dumps({"model": model_id, "prompts": prompts, "sp": sampling_dicts}))

    worker_code = """
import json, sys, torch
from vllm import LLM, ModelRegistry, SamplingParams
from vllm.plugins import load_general_plugins

in_path, out_path, T_str, use_override = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1"
load_general_plugins()
assert "LoopedQwen3_5ForCausalLM" in ModelRegistry.get_supported_archs()
data = json.loads(open(in_path).read())
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
max_num_seqs = 64 if vram_gb >= 110 else 24
kw = dict(
    model=data["model"],
    dtype="bfloat16",
    max_model_len=6144,
    gpu_memory_utilization=0.93,
    max_num_seqs=max_num_seqs,
    enable_prefix_caching=True,
    additional_config={"gdn_prefill_backend": "triton"},
)
if use_override:
    kw["hf_overrides"] = {"architectures": ["LoopedQwen3_5ForCausalLM"]}
llm = LLM(**kw)
sps = [SamplingParams(**d) for d in data["sp"]]
outs = llm.generate(data["prompts"], sps)
res = []
for o in outs:
    g = o.outputs[0]
    res.append({
        "prompt_token_ids": list(o.prompt_token_ids),
        "token_ids": list(g.token_ids),
        "text": g.text,
        "finish": str(g.finish_reason or "stop"),
    })
open(out_path, "w").write(json.dumps(res))
"""
    env = os.environ.copy()
    env["VLLM_LOOPED_NUM_PASSES"] = str(T)
    if T > 1:
        env["VLLM_LOOPED_CKPT"] = str(Path(ckpt).resolve())
    else:
        env.pop("VLLM_LOOPED_CKPT", None)

    cmd = [sys.executable, "-u", "-c", worker_code, str(in_p), str(out_p), str(T), "1" if T > 1 else "0"]
    rc = subprocess.call(cmd, env=env)
    if rc != 0:
        raise RuntimeError(f"vLLM subprocess {tag} T={T} failed with rc={rc}")
    return json.loads(out_p.read_text())


def run_rollout_phase(args: argparse.Namespace) -> Path:
    from transformers import AutoTokenizer

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rollout_file = out_dir / "rollouts_verified.jsonl"
    if rollout_file.exists() and rollout_file.stat().st_size > 4096 and not args.overwrite_rollouts:
        print(f"[rlvr-rollouts] Reusing existing {rollout_file}", flush=True)
        return rollout_file

    rng = random.Random(args.seed)
    pool_rows = [json.loads(l) for l in Path(args.rlvr_pool).read_text().splitlines() if l.strip()]
    rng.shuffle(pool_rows)
    n_bugfix = max(40, int(args.num_prompts * 0.25))
    bugfix_rows = build_bugfix_rlvr_items(n_bugfix, seed=args.seed)
    selected_probs = bugfix_rows + pool_rows[: max(1, args.num_prompts - len(bugfix_rows))]
    rng.shuffle(selected_probs)
    print(
        f"[rlvr-rollouts] Assembled {len(selected_probs)} unit-tested tasks "
        f"({len(bugfix_rows)} bug-repair + {len(selected_probs) - len(bugfix_rows)} KodCode/LeetCode/MBPP)",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model)
    meta_list: List[dict] = []
    t1_prompts: List[str] = []
    t1_sps: List[dict] = []

    for i, prob in enumerate(selected_probs):
        thinking = True if prob.get("force_thinking") else (rng.random() < args.thinking_mix)
        effort = rng.choice(("medium", "xhigh")) if thinking else None
        T_target = 2 if rng.random() < args.t2_prob else 3
        kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": thinking}
        if thinking and effort:
            kw["reasoning_effort"] = effort
        try:
            p_str = tok.apply_chat_template([{"role": "user", "content": prob["prompt"]}], **kw)
        except TypeError:
            kw.pop("reasoning_effort", None)
            p_str = tok.apply_chat_template([{"role": "user", "content": prob["prompt"]}], **kw)

        max_tok = 3584 if thinking else 1280
        meta_list.append({
            "idx": i,
            "prob": prob,
            "thinking": thinking,
            "effort": effort,
            "T": T_target,
            "prompt_str": p_str,
            "max_tok": max_tok,
        })
        t1_prompts.append(p_str)
        t1_sps.append({"temperature": 0.0, "top_p": 1.0, "max_tokens": max_tok})

    tmp_dir = out_dir / "_tmp_vllm"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print(f"[rlvr-rollouts] Probing Stock T=1 greedy baseline across {len(t1_prompts)} prompts ...", flush=True)
    t0 = time.time()
    t1_outs = _vllm_subproc_generate(
        model_id=args.model,
        ckpt=args.resume,
        T=1,
        prompts=t1_prompts,
        sampling_dicts=t1_sps,
        tmp_dir=tmp_dir,
        tag="probe_t1",
    )
    t1_pass: Dict[int, bool] = {}
    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
        futs = []
        for m, o in zip(meta_list, t1_outs):
            txt = f"<think>\n{o['text']}" if (m["thinking"] and not o["text"].lstrip().startswith("<think>")) else o["text"]
            futs.append(ex.submit(_grade_worker, (m["idx"], m["prob"], txt, m["thinking"])))
        for f in as_completed(futs):
            idx, ok, _ = f.result()
            t1_pass[idx] = ok
    print(
        f"[rlvr-rollouts] Stock T=1 baseline pass rate: {sum(t1_pass.values())}/{len(t1_pass)} "
        f"({100*sum(t1_pass.values())/max(1,len(t1_pass)):.1f}%) in {time.time()-t0:.1f}s",
        flush=True,
    )

    # Generate G group rollouts at T=2 and T=3
    group_rollouts: Dict[int, List[dict]] = {m["idx"]: [] for m in meta_list}
    for T_cur in (2, 3):
        sub_metas = [m for m in meta_list if m["T"] == T_cur]
        if not sub_metas:
            continue
        g_prompts: List[str] = []
        g_sps: List[dict] = []
        g_map: List[Tuple[int, int]] = []
        for m in sub_metas:
            for g in range(args.group_size):
                g_prompts.append(m["prompt_str"])
                g_sps.append({
                    "temperature": 0.85,
                    "top_p": 0.95,
                    "top_k": 20,
                    "max_tokens": m["max_tok"],
                    "seed": 1000 * m["idx"] + g + 17,
                })
                g_map.append((m["idx"], g))

        print(f"[rlvr-rollouts] Generating {len(g_prompts)} group rollouts at T={T_cur} (G={args.group_size}) ...", flush=True)
        tg = time.time()
        g_outs = _vllm_subproc_generate(
            model_id=args.model,
            ckpt=args.resume,
            T=T_cur,
            prompts=g_prompts,
            sampling_dicts=g_sps,
            tmp_dir=tmp_dir,
            tag=f"group_T{T_cur}",
        )
        print(f"[rlvr-rollouts] Generated {len(g_outs)} T={T_cur} rollouts in {time.time()-tg:.1f}s; grading ...", flush=True)

        grade_jobs = []
        meta_by_id = {m["idx"]: m for m in sub_metas}
        for k, ((midx, _), o) in enumerate(zip(g_map, g_outs)):
            m = meta_by_id[midx]
            txt = f"<think>\n{o['text']}" if (m["thinking"] and not o["text"].lstrip().startswith("<think>")) else o["text"]
            grade_jobs.append((k, m["prob"], txt, m["thinking"]))

        graded_k: Dict[int, Tuple[bool, str]] = {}
        with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
            for f in as_completed([ex.submit(_grade_worker, jb) for jb in grade_jobs]):
                k, ok, rsn = f.result()
                graded_k[k] = (ok, rsn)

        for k, ((midx, g), o) in enumerate(zip(g_map, g_outs)):
            m = meta_by_id[midx]
            ok, rsn = graded_k[k]
            raw_t = o["text"]
            think_part = raw_t.partition("</think>")[0] if "</think>" in raw_t else (raw_t if m["thinking"] else "")
            rew = 1.0 if ok else 0.0
            if ok and not t1_pass.get(midx, False):
                rew += 0.30  # Depth-contrastive T=2/3 > T=1 bonus!
            if ok and o["finish"] == "stop":
                rew += 0.08  # Clean-stop bonus
            if m["thinking"] and (not ok) and len(think_part.strip()) < 350:
                rew -= 0.25  # Penalize premature </think> truncation

            group_rollouts[midx].append({
                "g": g,
                "passed": ok,
                "reason": rsn,
                "reward": rew,
                "finish": o["finish"],
                "prompt_ids": o["prompt_token_ids"],
                "gen_ids": o["token_ids"],
            })

    # Build balanced training dataset of positive & contrastive negative trajectories
    selected_trajs: List[dict] = []
    n_depth_wins = 0
    n_mixed_groups = 0
    for m in meta_list:
        midx = m["idx"]
        grp = group_rollouts[midx]
        if len(grp) < 2:
            continue
        rews = [x["reward"] for x in grp]
        n_pass = sum(1 for x in grp if x["passed"])
        pt1 = t1_pass.get(midx, False)

        if 0 < n_pass < len(grp):
            n_mixed_groups += 1
            mean_r = sum(rews) / len(rews)
            std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rews) / len(rews)) + 0.10
            for x in grp:
                # Leave-one-out RLOO baseline
                loo = (sum(rews) - x["reward"]) / (len(rews) - 1)
                x["adv"] = (x["reward"] - loo) / std_r

            # Pick shortest clean passing trajectory + highest-token/cleanest failing contrast
            pos_cands = [x for x in grp if x["passed"] and len(x["prompt_ids"]) + len(x["gen_ids"]) <= args.seq_len]
            neg_cands = [x for x in grp if (not x["passed"]) and o_len_ok(x, args.seq_len)]
            if pos_cands:
                best_pos = min(pos_cands, key=lambda z: len(z["gen_ids"]))
                selected_trajs.append(_pack_traj(m, best_pos, pt1, min(1.5, max(0.25, best_pos["adv"]))))
                if not pt1:
                    n_depth_wins += 1
            if pos_cands and neg_cands:
                best_neg = neg_cands[0]
                selected_trajs.append(_pack_traj(m, best_neg, pt1, max(-0.35, min(-0.10, best_neg["adv"]))))
        elif n_pass == len(grp) and (not pt1):
            # All G T=2/3 rollouts solved a problem that Stock T=1 failed! Pure gold depth win!
            pos_cands = [x for x in grp if len(x["prompt_ids"]) + len(x["gen_ids"]) <= args.seq_len]
            if pos_cands:
                best_pos = min(pos_cands, key=lambda z: len(z["gen_ids"]))
                selected_trajs.append(_pack_traj(m, best_pos, pt1, 1.15))
                n_depth_wins += 1

    rng.shuffle(selected_trajs)
    with rollout_file.open("w") as f:
        for tr in selected_trajs:
            f.write(json.dumps(tr) + "\n")

    n_pos = sum(1 for t in selected_trajs if t["adv"] > 0)
    n_neg = len(selected_trajs) - n_pos
    print(
        f"[rlvr-rollouts] Saved {len(selected_trajs)} verified GSPO trajectories "
        f"({n_pos} positive, {n_neg} negative, {n_mixed_groups} mixed groups, "
        f"{n_depth_wins} T>T1 depth-contrastive wins) -> {rollout_file}",
        flush=True,
    )
    return rollout_file


def o_len_ok(x: dict, seq_len: int) -> bool:
    tot = len(x["prompt_ids"]) + len(x["gen_ids"])
    return len(x["gen_ids"]) >= 16 and tot <= seq_len


def _pack_traj(m: dict, x: dict, pass_t1: bool, adv: float) -> dict:
    p_ids = x["prompt_ids"]
    full_ids = (p_ids + x["gen_ids"])
    return {
        "T": int(m["T"]),
        "thinking": bool(m["thinking"]),
        "passed": bool(x["passed"]),
        "pass_t1": bool(pass_t1),
        "adv": round(float(adv), 4),
        "prompt_len": len(p_ids),
        "ids": full_ids,
    }


def run_update_phase(args: argparse.Namespace, rollout_file: Path) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load

    from data.coding_tasks import CODING_RETENTION_ITEMS
    from data.latent_tasks import build_train
    from looped_qwen38 import (
        LoopedQwen38,
        LoopConfig,
        install_chunked_gated_delta_training,
    )
    from speculative import attach_mtp, resolve_mtp_file
    from train_loop import (
        _valid_dflash_taps,
        chunked_sparse_kl_loss,
        encode_retention,
        extract_topk_teacher,
        load_cot_ret,
        lr_at,
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    mx.random.seed(args.seed)

    if args.delta_chunk_size > 0:
        install_chunked_gated_delta_training(args.delta_chunk_size)

    trajs = [json.loads(l) for l in rollout_file.read_text().splitlines() if l.strip()]
    trajs = [t for t in trajs if t["prompt_len"] < len(t["ids"]) - 4 and len(t["ids"]) <= args.seq_len]
    if not trajs:
        raise RuntimeError(f"No valid trajectories in {rollout_file}")

    base, tok = load(args.model)
    cfg = LoopConfig(
        num_passes=4,
        mode="gated_workspace",
        mixer_rank=128,
        entry_rank=128,
        lora_rank=16,
        lora_targets="routing_and_out",
        coda_lora_rank=16,
        coda_lora_layers=12,
        deep_supervision=True,
        grad_checkpoint=True,
        max_passes=8,
    )
    model = LoopedQwen38(base, cfg)
    assert args.resume and Path(args.resume).exists(), f"Missing Stage 1B --resume: {args.resume}"
    model.load_adapters(args.resume, strict=False)
    print(f"[rlvr-update] Warm-started from {args.resume}", flush=True)

    mtp_file = resolve_mtp_file(args.model, args.mtp_weights)
    if mtp_file is not None and args.lam_mtp > 0.0:
        attach_mtp(model, mtp_weights_path=mtp_file, freeze_pretrained=True)

    mx.set_cache_limit(2 * 1024**3)
    if args.memory_limit_gb > 0:
        try:
            mx.set_memory_limit(int(args.memory_limit_gb * (1024**3)))
        except Exception:
            pass

    # Cap trajectories needed for single-epoch / 2-epoch training and precompute exact Stage 1B old_ce!
    max_needed = min(len(trajs), max(64, args.steps * args.grad_accum))
    trajs = trajs[:max_needed]
    print(f"[rlvr-update] Pre-computing reference Stage 1B sequence NLL across {len(trajs)} rollouts ...", flush=True)
    model.eval()
    t_ref = time.time()
    for idx_t, tr in enumerate(trajs):
        ids_mx = mx.array([tr["ids"][: args.seq_len]], dtype=mx.int32)
        plen = int(tr["prompt_len"])
        T_tr = int(tr["T"])
        anchor, s0, _ = model.compute_stem(ids_mx)
        h_last = model.forward_from_stem(
            anchor,
            s0,
            num_passes=T_tr,
            deep_supervision=False,
            logit_slice=slice(plen - 1, -1),
            skip_lm_head=True,
        )
        ce_ref = model.chunked_lm_ce_loss(h_last, ids_mx[:, plen:], chunk_size=64)
        mx.eval(ce_ref)
        tr["old_ce"] = float(ce_ref.item())
        del anchor, s0, h_last, ce_ref, ids_mx
        if (idx_t + 1) % 50 == 0:
            mx.clear_cache()
            print(f"  [ref-nll] {idx_t + 1}/{len(trajs)} ({time.time() - t_ref:.1f}s)", flush=True)
    mx.clear_cache()

    model.train()
    dflash_taps = _valid_dflash_taps(model)
    latent_all = build_train(100, seed=args.seed, difficulty="mixed")
    ret_bank = [x for x in latent_all if x["task"] == "ret"] + list(CODING_RETENTION_ITEMS)
    cot_items = load_cot_ret(args.cot_ret, 200) if Path(args.cot_ret).exists() else []

    params = model.trainable_state()
    def _is_lora(k: str) -> bool:
        return ("lora_" in k) or ("pass_delta" in k) or ("rem_delta" in k)

    opt_groups = [
        ("gate_nowd", [k for k in params if not _is_lora(k) and LoopedQwen38.is_no_weight_decay_key(k)], optim.AdamW(learning_rate=args.lr, weight_decay=0.0), args.lr),
        ("gate_wd", [k for k in params if not _is_lora(k) and not LoopedQwen38.is_no_weight_decay_key(k)], optim.AdamW(learning_rate=args.lr, weight_decay=0.01), args.lr),
        ("lora_wd", [k for k in params if _is_lora(k) and not LoopedQwen38.is_no_weight_decay_key(k)], optim.AdamW(learning_rate=args.lora_lr, weight_decay=0.01), args.lora_lr),
        ("lora_nowd", [k for k in params if _is_lora(k) and LoopedQwen38.is_no_weight_decay_key(k)], optim.AdamW(learning_rate=args.lora_lr, weight_decay=0.0), args.lora_lr),
    ]
    for _, keys, opt, _ in opt_groups:
        if keys:
            opt.init({k: params[k] for k in keys})

    eps_clip = float(args.eps_clip)
    beta_ref = float(args.beta_ref)
    lam_kl = float(args.lam_kl)
    lam_mtp = float(args.lam_mtp)
    use_mtp = model.mtp is not None and lam_mtp > 0.0

    def gspo_loss_fn(
        anchor: mx.array,
        s0: mx.array,
        ids: mx.array,
        prompt_len: int,
        T: int,
        old_ce: float,
        adv: float,
        is_ret: bool,
        kl_window: int,
        ref_idx: Optional[mx.array],
        ref_top_lp: Optional[mx.array],
    ):
        if is_ret:
            L = ids.shape[1]
            l_slice = slice(max(0, L - kl_window), L)
            got_normed = model.forward_from_stem(
                anchor, s0, num_passes=T, deep_supervision=False, logit_slice=l_slice, skip_lm_head=True
            )
            kl = chunked_sparse_kl_loss(model, got_normed, ref_idx, ref_top_lp, chunk_size=64)
            return lam_kl * kl, (mx.array(0.0), kl, mx.array(0.0), mx.array(1.0))

        ce_slice = slice(prompt_len - 1, -1)
        need_mtp = bool(use_mtp and (ids.shape[1] - prompt_len) >= 2 and adv > 0.0)
        out_f = model.forward_from_stem(
            anchor,
            s0,
            num_passes=T,
            deep_supervision=False,
            logit_slice=ce_slice,
            skip_lm_head=True,
            return_hidden=need_mtp,
        )
        h_last, hid_full = out_f if need_mtp else (out_f, None)
        tgt = ids[:, prompt_len:]
        ce_theta = model.chunked_lm_ce_loss(h_last, tgt, chunk_size=64)

        # Clipped Group Sequence Policy Optimization (GSPO) surrogate
        log_r = mx.clip(mx.array(old_ce, dtype=mx.float32) - ce_theta, -1.5, 1.5)
        ratio = mx.exp(log_r)
        adv_arr = mx.array(adv, dtype=mx.float32)
        surr1 = ratio * adv_arr
        surr2 = mx.clip(ratio, 1.0 - eps_clip, 1.0 + eps_clip) * adv_arr
        pg_loss = -mx.minimum(surr1, surr2)

        # Guard against entropy collapse on negative advantages when NLL is already high
        if adv < 0.0:
            pg_loss = mx.where(ce_theta < 1.8, pg_loss, mx.array(0.0, dtype=mx.float32))
        else:
            # Light SFT stabilization on 100%-unit-test-verified positive winners
            pg_loss = pg_loss + 0.08 * ce_theta

        ref_drift = 0.5 * beta_ref * ((mx.array(old_ce, dtype=mx.float32) - ce_theta) ** 2)
        total = pg_loss + ref_drift

        kl = mx.array(0.0)
        if ref_idx is not None and ref_top_lp is not None and lam_kl > 0.0:
            kl_w = int(ref_idx.shape[1])
            kl = chunked_sparse_kl_loss(model, h_last[:, -kl_w:, :], ref_idx, ref_top_lp, chunk_size=64)
            total = total + (0.5 * lam_kl) * kl

        mtp_loss = mx.array(0.0)
        if need_mtp and hid_full is not None:
            mtp_normed = model.mtp_forward(hid_full[:, prompt_len - 1 : -2, :], ids[:, prompt_len:-1], return_normed=True)
            mtp_loss = model.chunked_lm_ce_loss(mtp_normed, ids[:, prompt_len + 1 :], chunk_size=64)
            total = total + lam_mtp * mtp_loss

        return total, (ce_theta, kl, mtp_loss, ratio)

    loss_and_grad = nn.value_and_grad(model, gspo_loss_fn)
    log_path = out / "rlvr_train.jsonl"
    cursor = 0

    with log_path.open("w") as logf:
        for step in range(args.steps):
            t0 = time.time()
            accum_grads = {k: mx.zeros_like(v) for k, v in model.trainable_state().items()}
            losses, ratios, kls = [], [], []

            for _ in range(args.grad_accum):
                is_ret = (rng.random() < args.ret_frac) and bool(ret_bank or cot_items)
                if is_ret:
                    it = rng.choice(cot_items if (cot_items and rng.random() < 0.4) else ret_bank)
                    ids = encode_retention(tok, it, args.seq_len, enable_thinking=(rng.random() < 0.6))
                    plen, T_cur, old_ce, adv = 0, (2 if rng.random() < 0.7 else 3), 0.0, 0.0
                else:
                    tr = trajs[cursor % len(trajs)]
                    cursor += 1
                    ids = mx.array([tr["ids"][: args.seq_len]], dtype=mx.int32)
                    plen, T_cur, old_ce, adv = int(tr["prompt_len"]), int(tr["T"]), float(tr["old_ce"]), float(tr["adv"])

                anchor, s0, _ = model.compute_stem(ids)
                mx.eval(anchor, s0)

                ref_idx = ref_top_lp = None
                L = ids.shape[1]
                if is_ret:
                    l_slice = slice(max(0, L - args.kl_window), L)
                    ref_logits = model.head_from_core(s0, ablate_coda_lora=True, ckpt=False, logit_slice=l_slice)
                    ref_idx, ref_top_lp = extract_topk_teacher(ref_logits, k=128)
                    del ref_logits
                    mx.eval(ref_idx, ref_top_lp)
                elif lam_kl > 0.0:
                    ce_len = max(0, (L - 1) - (plen - 1))
                    if ce_len > 0:
                        w = min(ce_len, args.kl_window)
                        ref_logits = model.head_from_core(
                            s0, ablate_coda_lora=True, ckpt=False, logit_slice=slice((L - 1) - w, L - 1)
                        )
                        ref_idx, ref_top_lp = extract_topk_teacher(ref_logits, k=128)
                        del ref_logits
                        mx.eval(ref_idx, ref_top_lp)

                (loss, aux), grads = loss_and_grad(
                    anchor, s0, ids, plen, T_cur, old_ce, adv, is_ret, args.kl_window, ref_idx, ref_top_lp
                )
                flat_g = dict(tree_flatten(grads))
                ce_v, kl_v, mtp_v, ratio_v = aux
                mx.eval(loss, ce_v, kl_v, mtp_v, ratio_v, *flat_g.values())

                inv_acc = 1.0 / float(args.grad_accum)
                for k in accum_grads:
                    if k in flat_g:
                        accum_grads[k] = accum_grads[k] + flat_g[k] * inv_acc
                mx.eval(*accum_grads.values())
                losses.append(float(loss.item()))
                ratios.append(float(ratio_v.item()))
                kls.append(float(kl_v.item()))
                del anchor, s0, grads, flat_g, ref_idx, ref_top_lp
                mx.clear_cache()

            sq_sum = sum(mx.sum(g.astype(mx.float32) * g.astype(mx.float32)) for g in accum_grads.values())
            gnorm = mx.sqrt(sq_sum)
            mx.eval(gnorm)
            gnorm_val = float(gnorm.item())
            clip_scale = mx.minimum(1.0, 1.0 / (gnorm + 1e-6))
            clipped = {k: g * clip_scale for k, g in accum_grads.items()}

            scale = lr_at(step, args.steps)
            cur_params = model.trainable_state()
            upd = {}
            for _, keys, opt, base_lr in opt_groups:
                if not keys:
                    continue
                opt.learning_rate = base_lr * scale
                upd.update(opt.apply_gradients({k: clipped[k] for k in keys}, {k: cur_params[k] for k in keys}))
            model.load_weights(list(upd.items()), strict=False)
            mx.eval(model.trainable_parameters(), *[opt.state for _, keys, opt, _ in opt_groups if keys])
            mx.clear_cache()

            rec = {
                "step": step,
                "loss": round(sum(losses) / len(losses), 4),
                "ratio": round(sum(ratios) / len(ratios), 4),
                "kl": round(sum(kls) / len(kls), 4),
                "grad_norm": round(gnorm_val, 4),
                "sec": round(time.time() - t0, 2),
                "peak_gb": round(mx.get_peak_memory() / 1e9, 2),
            }
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(
                f"[rlvr step {step:3d}/{args.steps}] loss={rec['loss']:.4f} ratio={rec['ratio']:.3f} "
                f"kl={rec['kl']:.4f} gnorm={rec['grad_norm']:.3f} {rec['sec']:.1f}s peak={rec['peak_gb']:.2f}GB",
                flush=True,
            )

            if (step + 1) % args.ckpt_every == 0 or (step + 1) == args.steps:
                ck_p = out / f"ckpt_{step + 1}.safetensors"
                model.save_adapters(str(ck_p), extra={"step": step + 1, "stage": "v3_stage2_rlvr"})
                if (step + 1) == args.steps:
                    final_p = out / "ckpt_final.safetensors"
                    model.save_adapters(str(final_p), extra={"step": step + 1, "stage": "v3_stage2_rlvr"})
                if args.post_ckpt_cmd:
                    subprocess.call(args.post_ckpt_cmd.replace("{ckpt}", str(ck_p)), shell=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=["rollouts", "update", "all"], default="all")
    ap.add_argument("--vllm-python", default="/opt/vllm/bin/python")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--resume", required=True, help="Stage 1B adapter safetensors")
    ap.add_argument("--mtp-weights", default="runs/v2_coder/model-mtp.safetensors")
    ap.add_argument("--rlvr-pool", default="data/v3_bugopt/rlvr_pool.jsonl")
    ap.add_argument("--cot-ret", default="data/gsm8k_train.parquet")
    ap.add_argument("--num-prompts", type=int, default=480)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--thinking-mix", type=float, default=0.75)
    ap.add_argument("--t2-prob", type=float, default=0.70)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--delta-chunk-size", type=int, default=128)
    ap.add_argument("--kl-window", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.2e-5)
    ap.add_argument("--lora-lr", type=float, default=4e-6)
    ap.add_argument("--eps-clip", type=float, default=0.20)
    ap.add_argument("--beta-ref", type=float, default=0.04)
    ap.add_argument("--lam-kl", type=float, default=0.20)
    ap.add_argument("--lam-mtp", type=float, default=0.12)
    ap.add_argument("--ret-frac", type=float, default=0.20)
    ap.add_argument("--memory-limit-gb", type=float, default=75.0)
    ap.add_argument("--ckpt-every", type=int, default=125)
    ap.add_argument("--post-ckpt-cmd", default=None)
    ap.add_argument("--overwrite-rollouts", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs/v3_bugopt/stage2_rlvr")
    args = ap.parse_args()

    out_dir = Path(args.out)
    rollout_file = out_dir / "rollouts_verified.jsonl"

    if args.phase == "rollouts":
        run_rollout_phase(args)
    elif args.phase == "update":
        run_update_phase(args, rollout_file)
    else:
        # Delegate rollout phase to --vllm-python subprocess, then run MLX update in-process!
        cmd = [
            args.vllm_python, "-u", str(Path(__file__).resolve()),
            "--phase", "rollouts",
            "--model", args.model,
            "--resume", args.resume,
            "--rlvr-pool", args.rlvr_pool,
            "--num-prompts", str(args.num_prompts),
            "--group-size", str(args.group_size),
            "--thinking-mix", str(args.thinking_mix),
            "--t2-prob", str(args.t2_prob),
            "--seq-len", str(args.seq_len),
            "--seed", str(args.seed),
            "--out", str(out_dir),
        ]
        if args.overwrite_rollouts:
            cmd.append("--overwrite-rollouts")
        rc = subprocess.call(cmd)
        if rc != 0:
            raise SystemExit(f"Rollout phase failed with rc={rc}")
        run_update_phase(args, rollout_file)


if __name__ == "__main__":
    main()
