"""Looped Qwen3.8-Flash-Next (``qwen4_exp``) training entrypoint.

Wraps frozen ``Qwen3.8-Flash-Next`` (4-bit/8-bit/FP8/BF16 + SSD-mmapped 51.2B
``ngram-table.safetensors`` sidecar) with ``LoopedQwen38Flash``, reusing all
dataset builders, ``chunked_sparse_kl_loss``, and ``--lam-stop`` stopping guards
from ``train_loop.py`` while honoring ``qwen4_exp``'s 4-stream Hyper-Connection,
0-aligned QSA ``Qwen4ExpMTP`` (`pos_offset=1`), and 48-layer ``(5, 15, 25, 35, 45)``
``DFlash2`` contracts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from looped_qwen38 import install_chunked_gated_delta_training
from looped_qwen38_flash import (
    DFLASH2_FLASH_DEFAULT_LAYERS,
    FlashLoopConfig,
    LoopedQwen38Flash,
)
from qwen4_exp_mlx import load_qwen4_exp_model
from speculative import attach_mtp, resolve_mtp_file
from train_loop import (
    CODING_RETENTION_ITEMS,
    build_coding_split,
    build_train,
    chunked_sparse_kl_loss,
    encode_retention,
    encode_supervised,
    extract_topk_teacher,
    load_cot_ret,
    load_external_coding_dataset,
    lr_at,
    pass_weights,
    sample_depth,
)


def build_flash_step_loss(
    model: LoopedQwen38Flash,
    *,
    lam_kl: float,
    lam_mtp: float,
    lam_dflash: float,
    dflash_taps: Tuple[int, ...] = DFLASH2_FLASH_DEFAULT_LAYERS,
    stop_token_id: Optional[int] = None,
    lam_stop: float = 0.0,
):
    use_mtp = model.mtp is not None and lam_mtp > 0.0
    use_dflash = len(dflash_taps) > 0 and lam_dflash > 0.0

    def loss_fn(
        ids: mx.array,
        anchor: mx.array,
        s0: mx.array,
        stem_taps: Dict[int, mx.array],
        prompt_len: int,
        weights: List[float],
        is_ret: bool,
        apply_kl: bool,
        ref_idx: Optional[mx.array],
        ref_top_lp: Optional[mx.array],
        ref_taps: Optional[Dict[int, mx.array]],
        ref_stop_lp: Optional[mx.array] = None,
    ):
        T = len(weights)
        L = int(ids.shape[1])
        ce_slice = slice(0, L) if is_ret else slice(prompt_len - 1, -1)
        ce_targets = ids[:, prompt_len:]
        need_mtp = bool(use_mtp and not is_ret and (L - prompt_len) >= 2)
        need_taps = bool(use_dflash and ref_taps is not None)
        active_passes = [p for p, w in enumerate(weights) if w > 0.0]

        fwd_out = model.forward_from_stem(
            anchor,
            s0,
            num_passes=T,
            deep_supervision=True,
            decode_passes=active_passes,
            logit_slice=ce_slice,
            skip_lm_head=True,
            return_hidden=need_mtp,
            capture_layers=dflash_taps if need_taps else None,
            stem_captured=stem_taps if need_taps else None,
        )

        if need_mtp and need_taps:
            head_list, hid_full, cur_taps = fwd_out
        elif need_mtp:
            head_list, hid_full = fwd_out
            cur_taps = None
        elif need_taps:
            head_list, cur_taps = fwd_out
            hid_full = None
        else:
            head_list = fwd_out
            hid_full = None
            cur_taps = None
        if not isinstance(head_list, list):
            head_list = [head_list]

        total = mx.array(0.0, dtype=mx.float32)
        ce_terms = []
        if not is_ret:
            for p, h_p in enumerate(head_list):
                if h_p is None or weights[p] == 0.0:
                    continue
                ce_p = model.chunked_lm_ce_loss(h_p, ce_targets, chunk_size=128)
                ce_terms.append(ce_p)
                total = total + weights[p] * ce_p

        kl = mx.array(0.0, dtype=mx.float32)
        if is_ret and ref_idx is not None and ref_top_lp is not None:
            for p, h_p in enumerate(head_list):
                if h_p is None or weights[p] == 0.0:
                    continue
                kl_w = int(ref_idx.shape[1])
                kl_p = chunked_sparse_kl_loss(
                    model,
                    h_p[:, -kl_w:, :],
                    ref_idx,
                    ref_top_lp,
                    chunk_size=64,
                    stop_token_id=stop_token_id,
                    ref_stop_lp=ref_stop_lp,
                    lam_stop=lam_stop,
                )
                kl = kl + weights[p] * kl_p
            total = total + lam_kl * kl
        elif apply_kl and ref_idx is not None and ref_top_lp is not None:
            h_last = head_list[-1]
            kl_w = int(ref_idx.shape[1])
            kl = chunked_sparse_kl_loss(
                model,
                h_last[:, -kl_w:, :],
                ref_idx,
                ref_top_lp,
                chunk_size=64,
                stop_token_id=stop_token_id,
                ref_stop_lp=ref_stop_lp,
                lam_stop=lam_stop,
            )
            total = total + (0.5 * lam_kl) * kl

        # Full-prefix 0-aligned QSA MTP supervision (pos_offset=1, slice AFTER MTP!)
        mtp_loss = mx.array(0.0, dtype=mx.float32)
        if need_mtp and hid_full is not None:
            mtp_normed = model.mtp_forward(
                hid_full[:, :-1, :],
                ids[:, 1:],
                pos_offset=1,
                logit_slice=slice(prompt_len - 1, -1),
                return_normed=True,
            )
            mtp_tgt = ids[:, prompt_len + 1 :]
            mtp_loss = model.chunked_lm_ce_loss(mtp_normed, mtp_tgt, chunk_size=64)
            total = total + lam_mtp * mtp_loss

        dflash_loss = mx.array(0.0, dtype=mx.float32)
        if need_taps and cur_taps is not None and ref_taps is not None:
            terms = []
            for lid in dflash_taps:
                if lid >= model.cfg.core_start and lid in cur_taps and lid in ref_taps:
                    diff = cur_taps[lid].astype(mx.float32) - mx.stop_gradient(
                        ref_taps[lid].astype(mx.float32)
                    )
                    terms.append(mx.mean(diff * diff))
            if terms:
                dflash_loss = sum(terms) / float(len(terms))
                total = total + lam_dflash * dflash_loss

        return total, (ce_terms, kl, mtp_loss, dflash_loss)

    return loss_fn


def _valid_flash_dflash_taps(model: LoopedQwen38Flash) -> Tuple[int, ...]:
    n_layers = len(model.layers)
    return tuple(l for l in DFLASH2_FLASH_DEFAULT_LAYERS if 0 <= l < n_layers)


def restore_flat_adamw_state(opt: optim.Optimizer, sub: List[Tuple[str, mx.array]]) -> None:
    """Restore `tree_flatten(opt.state)` entries into a flat dotted-key `AdamW`
    without calling `tree_unflatten` (which splits `.` into nested dicts and sets
    `opt._initialized = False`, silently resetting all `m`/`v` moments to zero).
    """
    for rk, rv in sub:
        if rk in ("step", "learning_rate"):
            opt.state[rk] = rv
        elif "." in rk:
            pkey, slot = rk.rsplit(".", 1)
            entry = opt.state.get(pkey)
            if isinstance(entry, dict):
                entry[slot] = rv


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="Local Qwen3.8-Flash-Next checkpoint directory")
    ap.add_argument("--mtp-weights", default=None)
    ap.add_argument("--mtp-lora-rank", type=int, default=0)
    ap.add_argument("--resume", default=None, help="Adapter .safetensors checkpoint to warm-start from")
    ap.add_argument("--core-start", type=int, default=16)
    ap.add_argument("--core-end", type=int, default=32)
    ap.add_argument("--coda-lora-layers", type=int, default=8)
    ap.add_argument("--mode", default="gated_workspace", choices=["gated_workspace", "anchor_reset", "residual_refine"])
    ap.add_argument("--lora-targets", default="routing_and_out", choices=["routing_and_out", "out_only"])
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--delta-chunk-size", type=int, default=64)
    ap.add_argument("--max-train-passes", type=int, default=4)
    ap.add_argument("--force-passes", type=int, default=0)
    ap.add_argument("--t2-prob", type=float, default=0.25)
    ap.add_argument("--multi-coda-ds", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--mixer-rank", type=int, default=128)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--router-lora-rank", type=int, default=16)
    ap.add_argument("--no-router-lora", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-lr", type=float, default=3e-5)
    ap.add_argument("--lam-kl", type=float, default=0.1)
    ap.add_argument("--lam-mtp", type=float, default=0.15)
    ap.add_argument("--lam-dflash", type=float, default=0.0)
    ap.add_argument("--lam-stop", type=float, default=0.05)
    ap.add_argument("--kl-window", type=int, default=128)
    ap.add_argument("--kl-topk", type=int, default=64)
    ap.add_argument("--kl-on-direct", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--kl-on-all", action="store_true")
    ap.add_argument("--ret-frac", type=float, default=0.25)
    ap.add_argument("--thinking-mix", type=float, default=0.65)
    ap.add_argument("--respect-item-thinking", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--match-effort-to-len", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--drop-truncated", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--n-coding", type=int, default=400)
    ap.add_argument("--n-per-latent-task", type=int, default=200)
    ap.add_argument("--code-data", default=None)
    ap.add_argument("--ext-coding-frac", type=float, default=0.35)
    ap.add_argument("--cot-ret", default=None)
    ap.add_argument("--cot-ret-n", type=int, default=200)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--memory-limit-gb", type=float, default=0.0)
    ap.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--out", default="runs/flash_v1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    mx.random.seed(args.seed)
    if args.delta_chunk_size > 0:
        install_chunked_gated_delta_training(args.delta_chunk_size)

    base, tok = load_qwen4_exp_model(args.model)
    cfg = FlashLoopConfig(
        core_start=args.core_start,
        core_end=args.core_end,
        num_passes=args.max_train_passes,
        mode=args.mode,
        mixer_rank=args.mixer_rank,
        entry_rank=args.mixer_rank,
        lora_rank=args.lora_rank,
        lora_targets=args.lora_targets,
        lora_moe_router=not args.no_router_lora,
        router_lora_rank=args.router_lora_rank,
        coda_lora_rank=args.lora_rank,
        coda_lora_layers=args.coda_lora_layers,
        enable_dflash_bridges=args.lam_dflash > 0.0,
        deep_supervision=True,
        grad_checkpoint=True,
        max_passes=max(8, args.max_train_passes),
    )
    model = LoopedQwen38Flash(base, cfg)
    mtp_file = resolve_mtp_file(args.model, args.mtp_weights)
    if args.lam_mtp > 0.0 and (mtp_file is not None or model.mtp is not None):
        attach_mtp(
            model,
            mtp_weights_path=mtp_file,
            lora_rank=args.mtp_lora_rank,
            freeze_pretrained=True,
        )
        print(f"attached frozen Qwen4ExpMTP head (mtp_lora_rank={args.mtp_lora_rank})", flush=True)
    if args.resume:
        model.load_adapters(args.resume, strict=False)
        print(f"resumed / warm-started Flash adapters from {args.resume}", flush=True)

    model.train()
    print(f"LoopedQwen38Flash initialized: {model.num_trainable_parameters():,} trainable params", flush=True)

    coding_items = build_coding_split("train", args.n_coding, seed=args.seed)
    ext_coding = load_external_coding_dataset(args.code_data) if args.code_data else []
    latent_all = build_train(args.n_per_latent_task, seed=args.seed, difficulty="mixed")
    latent_tasks = [x for x in latent_all if x["task"] != "ret"]
    ret_bank = [x for x in latent_all if x["task"] == "ret"] + list(CODING_RETENTION_ITEMS)
    cot_items = load_cot_ret(args.cot_ret, args.cot_ret_n) if (args.cot_ret and Path(args.cot_ret).exists()) else []

    params = model.trainable_state()

    def _is_lora_group(k: str) -> bool:
        return ("lora_" in k) or ("pass_delta" in k) or ("rem_delta" in k)

    gate_nowd_keys = [
        k for k in params if not _is_lora_group(k) and LoopedQwen38Flash.is_no_weight_decay_key(k)
    ]
    gate_wd_keys = [
        k for k in params if not _is_lora_group(k) and not LoopedQwen38Flash.is_no_weight_decay_key(k)
    ]
    lora_wd_keys = [
        k for k in params if _is_lora_group(k) and not LoopedQwen38Flash.is_no_weight_decay_key(k)
    ]
    lora_nowd_keys = [
        k for k in params if _is_lora_group(k) and LoopedQwen38Flash.is_no_weight_decay_key(k)
    ]

    opt_groups = [
        ("gate_nowd", gate_nowd_keys, optim.AdamW(learning_rate=args.lr, weight_decay=0.0), args.lr),
        ("gate_wd", gate_wd_keys, optim.AdamW(learning_rate=args.lr, weight_decay=0.01), args.lr),
        ("lora_wd", lora_wd_keys, optim.AdamW(learning_rate=args.lora_lr, weight_decay=0.01), args.lora_lr),
        ("lora_nowd", lora_nowd_keys, optim.AdamW(learning_rate=args.lora_lr, weight_decay=0.0), args.lora_lr),
    ]
    for _, keys, opt, _ in opt_groups:
        if keys:
            opt.init({k: params[k] for k in keys})

    dflash_taps = _valid_flash_dflash_taps(model) if args.lam_dflash > 0.0 else ()
    stop_toks = tok.encode("</think>", add_special_tokens=False)
    stop_token_id = int(stop_toks[-1]) if (args.lam_stop > 0.0 and stop_toks) else None
    loss_fn = build_flash_step_loss(
        model,
        lam_kl=args.lam_kl,
        lam_mtp=args.lam_mtp,
        lam_dflash=args.lam_dflash,
        dflash_taps=dflash_taps,
        stop_token_id=stop_token_id,
        lam_stop=args.lam_stop,
    )
    loss_and_grad = nn.value_and_grad(model, loss_fn)

    mx.set_cache_limit(2 * 1024**3)
    if args.memory_limit_gb > 0:
        try:
            mx.set_memory_limit(int(args.memory_limit_gb * (1024**3)))
        except Exception:
            pass
    mx.clear_cache()
    mx.reset_peak_memory()

    efforts = ("low", "medium", "xhigh")
    log_path = out / "train.jsonl"
    resume_st_path = out / "_resume_state.safetensors"
    resume_meta_path = out / "_resume_meta.pkl"
    start_step = 0

    if args.auto_resume and resume_st_path.exists() and resume_meta_path.exists():
        meta_blob = pickle.loads(resume_meta_path.read_bytes())
        start_step = int(meta_blob["next_step"])
        rng.setstate(meta_blob["rng_state"])
        saved_arrays = dict(mx.load(str(resume_st_path)))
        model.load_weights([(k[6:], v) for k, v in saved_arrays.items() if k.startswith("model.")], strict=False)
        for gname, keys, opt, _ in opt_groups:
            if not keys:
                continue
            pfx = f"opt.{gname}."
            sub = [(k[len(pfx) :], v) for k, v in saved_arrays.items() if k.startswith(pfx)]
            if sub:
                restore_flat_adamw_state(opt, sub)
        mx.eval(model.trainable_parameters(), *[opt.state for _, keys, opt, _ in opt_groups if keys])

    with log_path.open("a") as logf:
        for step in range(start_step, args.steps):
            t0 = time.time()
            accum_grads: Dict[str, mx.array] = {
                k: mx.zeros_like(v) for k, v in model.trainable_state().items()
            }
            step_losses: List[float] = []
            step_kls: List[float] = []
            step_mtps: List[float] = []
            step_taps: List[float] = []
            sampled_Ts: List[int] = []

            micro_target = 1 if args.dry_run else max(1, args.grad_accum)
            for _ in range(micro_target):
                T = args.force_passes if args.force_passes > 0 else sample_depth(rng, args.max_train_passes, args.t2_prob)
                sampled_Ts.append(T)
                weights = pass_weights(T, final_only=not args.multi_coda_ds)
                use_think = rng.random() < args.thinking_mix
                effort = rng.choice(efforts)
                is_ret = rng.random() < args.ret_frac and bool(ret_bank or cot_items)

                if is_ret:
                    if ext_coding and rng.random() < 0.35:
                        item = rng.choice(ext_coding)
                    elif cot_items and rng.random() < 0.35:
                        item = rng.choice(cot_items)
                    else:
                        item = rng.choice(ret_bank + coding_items[:100])
                    ids = encode_retention(tok, item, args.seq_len, enable_thinking=use_think, reasoning_effort=effort)
                    prompt_len = 0
                    chosen_think = use_think
                else:
                    ext_p = max(0.0, min(1.0, float(args.ext_coding_frac))) if ext_coding else 0.0
                    code_cut = ext_p + 0.54 * (1.0 - ext_p)
                    encoded = None
                    chosen_think = use_think
                    for _try in range(16):
                        r_pool = rng.random()
                        cand = (
                            rng.choice(ext_coding)
                            if (ext_coding and r_pool < ext_p)
                            else (rng.choice(coding_items) if r_pool < code_cut else rng.choice(latent_tasks))
                        )
                        cand_think = bool(cand.get("reasoning")) if args.respect_item_thinking else use_think
                        cand_effort = effort
                        if cand_think and args.match_effort_to_len:
                            r_toks = len(tok.encode(cand.get("reasoning") or "", add_special_tokens=False))
                            cand_effort = "low" if r_toks < 2048 else ("medium" if r_toks < 8192 else "xhigh")
                        encoded = encode_supervised(
                            tok,
                            cand,
                            args.seq_len,
                            enable_thinking=cand_think,
                            reasoning_effort=cand_effort,
                            drop_truncated=args.drop_truncated,
                        )
                        if encoded is not None:
                            chosen_think = cand_think
                            break
                    if encoded is None:
                        chosen_think = False
                        encoded = encode_supervised(tok, rng.choice(latent_tasks), args.seq_len, enable_thinking=False)
                    assert encoded is not None
                    ids, prompt_len = encoded

                # 1. Run frozen 32-layer stem (embed+tile + prelude L0..15 + pass-0 core L16..31) outside autograd
                anchor, s0, stem_cap = model.compute_stem(
                    ids, capture_layers=dflash_taps if (is_ret and dflash_taps) else None
                )
                mx.eval(anchor, s0, *stem_cap.values())

                # 2. Compute T=1 teacher top-K logprobs outside autograd when needed
                ref_idx = ref_top_lp = ref_taps = ref_stop_lp = None
                step_is_direct_sup = (not is_ret) and (not chosen_think)
                want_sup_kl = (not is_ret) and args.lam_kl > 0.0 and (
                    args.kl_on_all or (step_is_direct_sup and args.kl_on_direct)
                )
                if is_ret:
                    L = int(ids.shape[1])
                    l_slice = slice(max(0, L - args.kl_window), L)
                    if dflash_taps:
                        ref_logits, coda_taps = model.head_from_core(
                            s0,
                            ablate_coda_lora=True,
                            ckpt=False,
                            logit_slice=l_slice,
                            capture_layers=dflash_taps,
                        )
                        ref_taps = {k: mx.stop_gradient(v) for k, v in {**stem_cap, **coda_taps}.items()}
                    else:
                        ref_logits = model.head_from_core(
                            s0, ablate_coda_lora=True, ckpt=False, logit_slice=l_slice
                        )
                    ref_idx, ref_top_lp = extract_topk_teacher(ref_logits, k=args.kl_topk)
                    if stop_token_id is not None:
                        rl_f32 = ref_logits.astype(mx.float32)
                        ref_stop_lp = mx.stop_gradient(rl_f32[..., stop_token_id] - mx.logsumexp(rl_f32, axis=-1))
                    del ref_logits
                    mx.eval(ref_idx, ref_top_lp, *([ref_stop_lp] if ref_stop_lp is not None else []), *(ref_taps.values() if ref_taps else []))
                elif want_sup_kl:
                    L = int(ids.shape[1])
                    ce_len = max(0, (L - 1) - (prompt_len - 1))
                    if ce_len > 0:
                        w = min(ce_len, args.kl_window)
                        l_slice = slice((L - 1) - w, L - 1)
                        ref_logits = model.head_from_core(
                            s0, ablate_coda_lora=True, ckpt=False, logit_slice=l_slice
                        )
                        ref_idx, ref_top_lp = extract_topk_teacher(ref_logits, k=args.kl_topk)
                        if stop_token_id is not None and chosen_think:
                            rl_f32 = ref_logits.astype(mx.float32)
                            ref_stop_lp = mx.stop_gradient(rl_f32[..., stop_token_id] - mx.logsumexp(rl_f32, axis=-1))
                        del ref_logits
                        mx.eval(ref_idx, ref_top_lp, *([ref_stop_lp] if ref_stop_lp is not None else []))

                for attempt in range(4):
                    try:
                        (loss, aux), grads = loss_and_grad(
                            ids,
                            anchor,
                            s0,
                            stem_cap,
                            prompt_len,
                            weights,
                            is_ret,
                            want_sup_kl and (ref_idx is not None),
                            ref_idx,
                            ref_top_lp,
                            ref_taps,
                            ref_stop_lp,
                        )
                        flat_g = dict(tree_flatten(grads))
                        ce_terms, kl_v, mtp_v, tap_v = aux
                        mx.eval(loss, kl_v, mtp_v, tap_v, *flat_g.values())
                        break
                    except RuntimeError as exc:
                        if "METAL" in str(exc) and attempt < 3:
                            mx.clear_cache()
                            time.sleep(1.0)
                            continue
                        raise

                inv_acc = 1.0 / float(micro_target)
                for k in accum_grads:
                    if k in flat_g:
                        accum_grads[k] = accum_grads[k] + flat_g[k] * inv_acc
                mx.eval(*accum_grads.values())
                mx.synchronize()
                step_losses.append(float(loss.item()))
                step_kls.append(float(kl_v.item()))
                step_mtps.append(float(mtp_v.item()))
                step_taps.append(float(tap_v.item()))
                del anchor, s0, stem_cap, grads, flat_g, ref_idx, ref_top_lp, ref_taps, ref_stop_lp
                mx.clear_cache()

            sq_sum = sum(mx.sum(g.astype(mx.float32) * g.astype(mx.float32)) for g in accum_grads.values())
            gnorm = mx.sqrt(sq_sum)
            mx.eval(gnorm)
            gnorm_val = float(gnorm.item())
            loss_mean = sum(step_losses) / len(step_losses)
            if not math.isfinite(gnorm_val) or not math.isfinite(loss_mean):
                raise RuntimeError(f"Non-finite Flash training state at step {step}: loss={loss_mean}, gnorm={gnorm_val}")
            clip_scale = mx.minimum(1.0, 1.0 / (gnorm + 1e-6))
            clipped = {k: g * clip_scale for k, g in accum_grads.items()}

            scale = lr_at(step, args.steps)
            cur_params = model.trainable_state()
            upd: Dict[str, mx.array] = {}
            for _, keys, opt, base_lr in opt_groups:
                if not keys:
                    continue
                opt.learning_rate = base_lr * scale
                upd.update(
                    opt.apply_gradients(
                        {k: clipped[k] for k in keys},
                        {k: cur_params[k] for k in keys},
                    )
                )
            model.load_weights(list(upd.items()), strict=False)
            mx.eval(model.trainable_parameters(), *[opt.state for _, keys, opt, _ in opt_groups if keys])
            mx.clear_cache()

            rec = {
                "step": step,
                "Ts": sampled_Ts,
                "loss": loss_mean,
                "kl": sum(step_kls) / len(step_kls),
                "mtp_ce": sum(step_mtps) / len(step_mtps),
                "dflash_align": sum(step_taps) / len(step_taps),
                "grad_norm": gnorm_val,
                "lr_scale": scale,
                "sec": time.time() - t0,
                "peak_gb": mx.get_peak_memory() / 1e9,
            }
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(
                f"step {step:4d} Ts={sampled_Ts} loss={rec['loss']:.4f} "
                f"kl={rec['kl']:.4f} mtp={rec['mtp_ce']:.4f} gnorm={rec['grad_norm']:.3f} "
                f"{rec['sec']:.1f}s peak={rec['peak_gb']:.2f}GB",
                flush=True,
            )
            if (step + 1) % args.ckpt_every == 0 or step + 1 == args.steps:
                p = out / f"ckpt_{step + 1}.safetensors"
                model.save_adapters(str(p), extra={"step": step + 1, "T_max": args.max_train_passes})
                print(f"  saved {p}", flush=True)
            if args.auto_resume and not args.dry_run and ((step + 1) % 10 == 0):
                bundle: Dict[str, mx.array] = {f"model.{k}": v for k, v in model.trainable_state().items()}
                for gname, keys, opt, _ in opt_groups:
                    if not keys:
                        continue
                    for ok, ov in tree_flatten(opt.state):
                        if isinstance(ov, mx.array):
                            bundle[f"opt.{gname}.{ok}"] = ov
                tmp_st = out / "_resume_state.tmp.safetensors"
                tmp_meta = out / "_resume_meta.tmp.pkl"
                mx.save_safetensors(str(tmp_st), bundle)
                tmp_meta.write_bytes(pickle.dumps({"next_step": step + 1, "rng_state": rng.getstate()}))
                os.replace(tmp_st, resume_st_path)
                os.replace(tmp_meta, resume_meta_path)
            if args.dry_run and step >= 1:
                break

    if resume_st_path.exists():
        resume_st_path.unlink()
    if resume_meta_path.exists():
        resume_meta_path.unlink()
    print("done")


if __name__ == "__main__":
    main()
