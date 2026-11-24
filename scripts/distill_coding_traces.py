"""Generate on-policy verified coding + concise <think> traces from stock Qwen3.8.

Why on-policy self-distillation matters for Looped Qwen3.8-27B:
  1. Keeps Qwen3.8's RL-trained coding style, syntax habits, and tool conventions
     100% in-distribution (avoiding cross-family SFT drift).
  2. Preserves hidden-state & token calibration with stock MTP and DFlash2 heads.
  3. Compresses verbose ``xhigh`` reasoning into clean trajectories that pass
     unit tests, which ``train_loop.py --code-data`` distills into ``T=2..4``.

Usage:
  python scripts/distill_coding_traces.py --model models/Qwen3.8-27B-8bit \
      --n 400 --effort medium --out data/distilled_coding.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx
from data.coding_tasks import build_coding_split, load_external_coding_dataset, run_code_tests

CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_python_code(text: str) -> str:
    matches = CODE_BLOCK_RE.findall(text)
    return matches[-1].strip() if matches else text.strip()


def split_think(text: str) -> tuple[Optional[str], str]:
    if "</think>" in text:
        before, _, after = text.rpartition("</think>")
        reasoning = before.replace("<think>", "").strip()
        return reasoning, after.strip()
    return None, text.strip()


def compact_reasoning(reasoning: Optional[str], max_chars: int = 1600) -> Optional[str]:
    """Trim redundant backtracking paragraphs while keeping core invariant checks."""
    if not reasoning:
        return None
    if len(reasoning) <= max_chars:
        return reasoning
    paras = [p.strip() for p in reasoning.split("\n\n") if p.strip()]
    if len(paras) <= 2:
        return reasoning[:max_chars].rsplit("\n", 1)[0].strip()
    kept = [paras[0]]
    tail_budget = max_chars - len(paras[0]) - 4
    tail: list[str] = []
    used = 0
    for p in reversed(paras[1:]):
        if used + len(p) + 2 > tail_budget and tail:
            break
        tail.append(p)
        used += len(p) + 2
    kept.extend(reversed(tail))
    return "\n\n".join(kept)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="models/Qwen3.8-27B-8bit")
    ap.add_argument("--prompts", default=None, help="Optional external prompt JSONL/Parquet")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--effort", choices=["low", "medium", "xhigh"], default="medium")
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--max-think-chars", type=int, default=1600)
    ap.add_argument("--out", default="data/distilled_coding.jsonl")
    args = ap.parse_args()

    from mlx_lm import load

    model, tok = load(args.model)
    model.eval()
    eos_ids = set(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])

    if args.prompts:
        source_items = load_external_coding_dataset(args.prompts, limit=args.n)
    else:
        source_items = build_coding_split("train", args.n, seed=args.seed)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    t0 = time.time()

    with out_path.open("w", buffering=1) as fh:
        for idx, item in enumerate(source_items):
            msgs = [{"role": "user", "content": item["prompt"]}]
            ids = tok.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                enable_thinking=True,
                reasoning_effort=args.effort,
            )
            cache = model.make_cache()
            logits = model(mx.array([ids]), cache=cache)
            cur = logits[:, -1:]
            out_ids = []
            for step in range(args.max_tokens):
                nxt = mx.argmax(cur, axis=-1)
                mx.eval(nxt)
                tid = int(nxt.item())
                if tid in eos_ids:
                    break
                out_ids.append(tid)
                if step + 1 < args.max_tokens:
                    logits = model(nxt, cache=cache)
                    cur = logits[:, -1:]

            raw_text = tok.decode(out_ids)
            reasoning, answer = split_think(raw_text)
            if not answer:
                continue

            if item.get("tests"):
                code = extract_python_code(answer)
                if not run_code_tests(code, item["tests"]):
                    continue

            rec = {
                "task": "code_distilled",
                "prompt": item["prompt"],
                "reasoning": compact_reasoning(reasoning, args.max_think_chars),
                "answer": answer,
            }
            fh.write(json.dumps(rec) + "\n")
            kept += 1
            print(
                f"[{idx + 1}/{len(source_items)}] kept={kept} "
                f"tokens={len(out_ids)} elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    print(f"distilled {kept}/{len(source_items)} verified coding traces -> {out_path}")


if __name__ == "__main__":
    main()
