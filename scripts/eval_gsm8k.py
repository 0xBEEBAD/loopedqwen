"""External GSM8K exact-match evaluation (greedy).

Loads ONE model; adapters are optional.  Each T reuses the same items so the
arms are paired.

  python scripts/eval_gsm8k.py --passes 1,2,3 --n 200 --tag base
  python scripts/eval_gsm8k.py --passes 1,2,3,4 --n 200 --checkpoint runs/gate3/ckpt_300.safetensors --tag looped
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx
import pyarrow.parquet as pq

NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
NUM_RE = re.compile(NUMBER)
COT_ANSWER = re.compile(rf"^[ \t]*####[ \t]+({NUMBER})[ \t]*$", re.MULTILINE)
DIRECT = (
    "Solve the math word problem. Reply with only the final number.\n\n"
    "Problem: {q}\nAnswer:"
)
COT = (
    "Solve the math word problem. Think step by step, then write the final "
    "answer as: #### <number>\n\nProblem: {q}\nAnswer:"
)


def _canonical_number(text: str) -> str:
    whole, _, fraction = text.replace(",", "").lstrip("+-").partition(".")
    whole = whole.lstrip("0") or "0"
    fraction = fraction.rstrip("0")
    if fraction:
        whole += "." + fraction
    return "-" + whole if text.startswith("-") and whole != "0" else whole


def final_number(text: str, *, style: str, thinking: bool, capped: bool) -> str | None:
    _, close, answer = text.rpartition("</think>")
    if not close:
        if thinking or "<think>" in text:
            return None
        answer = text
    if "<think>" in answer:
        return None
    if capped and not answer.endswith("\n"):
        answer = answer.rpartition("\n")[0]
    if style == "direct":
        match = NUM_RE.fullmatch(answer.strip())
        return _canonical_number(match.group()) if match else None
    matches = COT_ANSWER.findall(answer)
    return _canonical_number(matches[-1]) if matches else None


def gold_number(ans: str) -> str:
    return _canonical_number(ans.split("####")[-1].strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3.8-27B-8bit")
    ap.add_argument("--parquet", default="data/gsm8k_test.parquet")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--passes", default="1")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--max-tokens", type=int, default=12)
    ap.add_argument("--style", choices=["direct", "cot"], default="direct")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "xhigh"], default="xhigh")
    ap.add_argument("--few-shot", type=int, default=0)
    ap.add_argument("--ablate-adapters", action="store_true")
    ap.add_argument("--mtp", action="store_true", help="Use lossless BF16 MTP speculative greedy decoding")
    ap.add_argument("--mtp-weights", default=None)
    args = ap.parse_args()

    from mlx_lm import load

    table = pq.read_table(args.parquet).to_pylist()
    items = table[: args.n]
    base, tok = load(args.model)
    base.eval()
    eos = tok.eos_token_ids
    model = base
    if args.checkpoint or args.mtp:
        from dataclasses import replace
        from looped_qwen38 import LoopedQwen38, LoopConfig

        max_p = max(int(x) for x in args.passes.split(","))
        meta_p = Path(args.checkpoint).with_suffix(".json") if args.checkpoint else None
        if meta_p and meta_p.is_file():
            meta = json.loads(meta_p.read_text())
            cfg = LoopConfig.from_metadata(meta, num_passes=max_p)
        else:
            cfg = LoopConfig(num_passes=max_p)
        model = LoopedQwen38(base, cfg)
        if args.checkpoint:
            model.load_adapters(args.checkpoint)
        model.ablate_adapters = args.ablate_adapters
        if args.mtp:
            from speculative import attach_mtp, resolve_mtp_file

            mtp_file = resolve_mtp_file(args.model, args.mtp_weights)
            if mtp_file is None:
                raise FileNotFoundError("MTP weights not found; pass --mtp-weights")
            attach_mtp(model, mtp_weights_path=mtp_file, freeze_pretrained=True)
        model.eval()

    fs_prefix = ""
    if args.few_shot:
        train = pq.read_table("data/gsm8k_train.parquet").to_pylist()[: args.few_shot]
        for ex in train:
            ans = re.sub(r"<<[^>]*>>", "", ex["answer"]).strip()
            fs_prefix += f"Question: {ex['question'].strip()}\nAnswer: {ans}\n\n"

    out = Path("runs") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    output = out / f"gsm8k_{args.style}.jsonl"
    with output.open("w", buffering=1) as results:
        run(args, model, tok, eos, items, fs_prefix, results)
    print(f"wrote {output}")


def run(args, model, tok, eos, items, fs_prefix, results):
    for T in [int(x) for x in args.passes.split(",")]:
        n_ok = 0
        t_arm = time.time()
        gen_tokens = 0
        for i, it in enumerate(items):
            start = time.perf_counter()
            q = (it.get("question") or it["problem"]).strip()
            if fs_prefix:
                text_prompt = fs_prefix + f"Question: {q}\nAnswer:"
            else:
                text_prompt = (DIRECT if args.style == "direct" else COT).format(q=q)
            msgs = [{"role": "user", "content": text_prompt}]
            ids = tok.apply_chat_template(
                msgs, add_generation_prompt=True,
                enable_thinking=bool(args.thinking),
                reasoning_effort=args.reasoning_effort,
            )
            if getattr(args, "mtp", False):
                from speculative import mtp_speculative_generate

                out_ids, stats = mtp_speculative_generate(
                    model,
                    list(ids),
                    num_passes=T,
                    max_tokens=args.max_tokens,
                    eos_token_ids=list(eos),
                )
                finish = stats.finish_reason
            else:
                tokens = mx.array([ids])
                cache = (
                    model.make_loop_cache(T)
                    if hasattr(model, "make_loop_cache")
                    else model.make_cache()
                )
                kw = {"num_passes": T} if hasattr(model, "make_loop_cache") else {}
                logits = model(tokens, cache=cache, **kw)
                cur = logits[:, -1:]
                out_ids = []
                finish = "length"
                for step in range(args.max_tokens):
                    nxt = mx.argmax(cur, axis=-1)
                    mx.eval(nxt)
                    tid = nxt.item()
                    if tid in eos:
                        finish = "stop"
                        break
                    out_ids.append(tid)
                    if step + 1 == args.max_tokens:
                        break
                    logits = model(nxt, cache=cache, **kw)
                    cur = logits[:, -1:]
            gen_tokens += len(out_ids)
            text = tok.decode(out_ids)
            pred = final_number(
                text, style=args.style, thinking=args.thinking, capped=finish == "length"
            )
            gold = gold_number(it["answer"])
            ok = pred == gold
            n_ok += int(ok)
            row = {
                "T": T,
                "i": i,
                "ok": ok,
                "pred": pred,
                "gold": gold,
                "text": text,
                "finish": finish,
                "tokens": len(out_ids),
                "seconds": time.perf_counter() - start,
            }
            results.write(json.dumps(row) + "\n")
            print(
                f"  T={T} {i+1}/{len(items)} acc={n_ok/(i+1):.3f} "
                f"{row['tokens']} tokens {row['seconds']:.1f}s {finish}",
                flush=True,
            )
        acc = n_ok / len(items)
        dt = time.time() - t_arm
        print(
            f"T={T} gsm8k-{args.style} acc={acc:.4f} ({n_ok}/{len(items)}) "
            f"{dt/len(items):.2f}s/item {gen_tokens/len(items):.1f} tok/item"
        )
        summary = {
            "summary": True,
            "T": T,
            "acc": acc,
            "thinking": args.thinking,
            "reasoning_effort": args.reasoning_effort if args.thinking else None,
            "max_tokens": args.max_tokens,
            "model": args.model,
            "checkpoint": args.checkpoint,
            "parquet": args.parquet,
            "style": args.style,
            "sec_per_item": dt / len(items),
            "tok_per_item": gen_tokens / len(items),
        }
        results.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
