"""Train the loop adapters on synthetic latent tasks with deep supervision.

Only the FP32 mixers, per-pass LoRA and coda LoRA are trainable; the 8-bit base
is frozen.  Loss = sum_p w_p * CE(answer) + lambda_kl * KL(retention || base).

Usage:
  python train_loop.py --steps 300 --seq-len 512 --out runs/gate3
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten


from data.latent_tasks import build_train
from looped_qwen38 import LoopedQwen38, LoopConfig


def pass_weights(T: int) -> list[float]:
    """Pass 0 is the frozen base; deeper passes get more weight."""
    if T <= 1:
        return [1.0]
    raw = [float(p) for p in range(1, T)]
    s = sum(raw)
    return [0.0] + [r / s for r in raw]


COT_PROMPT = (
    "Solve the math word problem. Think step by step, then write the final "
    "answer as: #### <number>\n\nProblem: {q}\nAnswer:"
)


def load_cot_ret(path: str, n: int) -> list[dict]:
    """Full CoT traces from GSM8K train (disjoint from every eval split)."""
    import pyarrow.parquet as pq

    rows = pq.read_table(path).to_pylist()[:n]
    out = []
    for r in rows:
        ans = re.sub(r"<<[^>]*>>", "", r["answer"]).strip()
        out.append({"prompt": COT_PROMPT.format(q=r["question"].strip()), "answer": ans})
    return out


def encode(tok, item, seq_len: int):
    msgs = [{"role": "user", "content": item["prompt"]}]
    prompt_ids = tok.apply_chat_template(
        msgs, add_generation_prompt=True, enable_thinking=False
    )
    ans_ids = tok.encode(" " + item["answer"], add_special_tokens=False)
    ids = (prompt_ids + ans_ids)[:seq_len]
    prompt_len = min(len(prompt_ids), len(ids) - 1)
    return mx.array([ids]), prompt_len


def encode_ret(tok, item: dict, seq_len: int):
    msgs = [{"role": "user", "content": item["prompt"]}]
    pids = tok.apply_chat_template(
        msgs, add_generation_prompt=True, enable_thinking=False
    )
    ids = pids
    if item.get("answer"):
        aids = tok.encode(" " + item["answer"], add_special_tokens=False)
        ids = (pids + aids)[:seq_len]
    ids = ids[:seq_len]
    return mx.array([ids])


def make_loss(model, lam_kl: float):
    def loss_fn(ids, prompt_len, weights, ret_ids, is_ret):
        T = len(weights)
        logits = model.forward(
            ids,
            num_passes=T,
            deep_supervision=not is_ret,
            decode_passes=(
                [p for p, w in enumerate(weights) if w > 0] if not is_ret else None
            ),
        )
        total = mx.array(0.0)
        ce_terms = []
        if not is_ret:
            for p, lg in enumerate(logits):
                if lg is None or weights[p] == 0:
                    continue
                sl = lg[:, prompt_len - 1 : -1, :]
                tgt = ids[:, prompt_len:]
                ce = nn.losses.cross_entropy(
                    sl.reshape(-1, sl.shape[-1]), tgt.reshape(-1)
                ).mean()
                total = total + weights[p] * ce
                ce_terms.append(ce)
        kl = mx.array(0.0)
        if ret_ids is not None:
            got = logits if is_ret else model.forward(
                ret_ids, num_passes=T, deep_supervision=False
            )
            ref = mx.stop_gradient(
                model.forward(ret_ids, num_passes=1, deep_supervision=False)
            )
            # The T=1 reference flips the shared adapter flags off; restore the
            # main pass state so checkpoint recompute in backward stays correct.
            model._set_core_lora_active(True)
            model._set_coda_lora_active(T > 1)
            k = min(192, got.shape[1])
            def _logsm(x):
                return x - mx.logsumexp(x, axis=-1, keepdims=True)

            lp_got = _logsm(got[:, -k:])
            lp_ref = _logsm(ref[:, -k:])
            kl = (mx.softmax(lp_ref, axis=-1) * (lp_ref - lp_got)).sum(-1).mean()
            total = total + lam_kl * kl
        return total, (ce_terms, kl)

    return loss_fn


def lr_at(step: int, steps: int, warmup_frac: float = 0.05) -> float:
    w = max(1, int(steps * warmup_frac))
    if step < w:
        return (step + 1) / w
    t = (step - w) / max(1, steps - w)
    return 0.5 * (1.0 + math.cos(math.pi * t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3.8-27B-8bit")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seq-len", type=int, default=320)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-lr", type=float, default=3e-5)
    ap.add_argument("--lam-kl", type=float, default=0.1)
    ap.add_argument("--out", default="runs/gate3")
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-per-task", type=int, default=400)
    ap.add_argument("--cot-ret", default="data/gsm8k_train.parquet")
    ap.add_argument("--cot-ret-n", type=int, default=200)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    mx.random.seed(args.seed)

    from mlx_lm import load

    base, tok = load(args.model)
    cfg = LoopConfig(num_passes=4, deep_supervision=True, grad_checkpoint=True)
    model = LoopedQwen38(base, cfg)
    model.train()
    print(f"trainable params: {model.num_trainable_parameters():,}", flush=True)

    items = build_train(args.n_per_task, seed=args.seed)
    task_items = [x for x in items if x["task"] != "ret"]
    ret_items = [x for x in items if x["task"] == "ret"]
    cot_items = []
    if args.cot_ret and Path(args.cot_ret).exists():
        cot_items = load_cot_ret(args.cot_ret, args.cot_ret_n)
    print(
        f"data: {len(task_items)} task + {len(ret_items)} retention "
        f"+ {len(cot_items)} cot-retention",
        flush=True,
    )

    # Two AdamW groups on the flat parameter dict.  MultiOptimizer rebuilds
    # nested trees with string keys, which breaks on lists of modules, so the
    # split is done on flat paths and written back with load_weights.
    gates = optim.AdamW(learning_rate=args.lr)
    lora = optim.AdamW(learning_rate=args.lora_lr)
    params = dict(tree_flatten(model.trainable_parameters()))
    gate_keys = [k for k in params if "lora_" not in k]
    lora_keys = [k for k in params if "lora_" in k]
    gates.init({k: params[k] for k in gate_keys})
    lora.init({k: params[k] for k in lora_keys})

    loss_and_grad = nn.value_and_grad(model, make_loss(model, args.lam_kl))
    log_path = out / "train.jsonl"
    logf = open(log_path, "a")
    mx.set_cache_limit(4 * 1024**3)
    mx.clear_cache()
    mx.reset_peak_memory()

    for step in range(args.steps):
        t0 = time.time()
        r = rng.random()
        T = 2 if r < 0.45 else (3 if r < 0.8 else 4)
        weights = pass_weights(T)
        is_ret = rng.random() < 0.2 and bool(ret_items)
        if is_ret:
            T = 2  # keep the retention graph (got + T=1 ref) small
        if is_ret:
            pool = cot_items if (cot_items and rng.random() < 0.5) else ret_items
            ret_ids = encode_ret(tok, rng.choice(pool), args.seq_len)
            ids, prompt_len = ret_ids, 0
        else:
            ids, prompt_len = encode(tok, rng.choice(task_items), args.seq_len)
            ret_ids = None

        (loss, aux), grads = loss_and_grad(
            ids, prompt_len, weights, ret_ids, is_ret
        )
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        scale = lr_at(step, args.steps)
        gates.learning_rate = args.lr * scale
        lora.learning_rate = args.lora_lr * scale
        flat_g = dict(tree_flatten(grads))
        params = dict(tree_flatten(model.trainable_parameters()))
        missing = [k for k in params if k not in flat_g]
        if missing:
            print(
                f"  step {step} T={T} ret={is_ret}: {len(missing)} params "
                f"without grad, e.g. {missing[:2]}",
                flush=True,
            )
            for k in missing:
                flat_g[k] = mx.zeros_like(params[k])
        upd = {}
        upd.update(
            gates.apply_gradients(
                {k: flat_g[k] for k in gate_keys},
                {k: params[k] for k in gate_keys},
            )
        )
        upd.update(
            lora.apply_gradients(
                {k: flat_g[k] for k in lora_keys},
                {k: params[k] for k in lora_keys},
            )
        )
        model.load_weights(list(upd.items()), strict=False)
        mx.eval(loss, model.trainable_parameters(), gates.state, lora.state)
        mx.clear_cache()

        ce_terms, kl = aux
        rec = {
            "step": step,
            "T": T,
            "mode": "ret" if is_ret else "task",
            "loss": loss.item(),
            "ce": [float(c) for c in ce_terms],
            "kl": float(kl),
            "lr_scale": scale,
            "sec": time.time() - t0,
            "peak_gb": mx.get_peak_memory() / 1e9,
        }
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        print(
            f"step {step:4d} T={T} {rec['mode']} loss={rec['loss']:.4f} "
            f"ce={[round(c,3) for c in rec['ce']]} kl={rec['kl']:.4f} "
            f"{rec['sec']:.1f}s peak={rec['peak_gb']:.1f}GB",
            flush=True,
        )
        if (step + 1) % args.ckpt_every == 0 or step + 1 == args.steps:
            p = out / f"ckpt_{step+1}.safetensors"
            model.save_adapters(str(p), extra={"step": step + 1, "T_max": 4})
            print(f"  saved {p}", flush=True)
        if args.dry_run and step >= 1:
            break

    logf.close()
    print("done")


if __name__ == "__main__":
    main()
