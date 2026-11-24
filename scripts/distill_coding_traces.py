"""Generate on-policy verified coding + concise <think> traces from stock Qwen3.8.

Why on-policy self-distillation matters for Looped Qwen3.8-27B:
  1. Keeps Qwen3.8's RL-trained coding style, syntax habits, and tool conventions
     100% in-distribution (avoiding cross-family SFT drift).
  2. Preserves hidden-state & token calibration with stock MTP and DFlash2 heads.
  3. Compresses verbose reasoning into concise trajectories (via ``--effort low``
     and ``--think-cap``) that pass unit tests and fit inside ``train_loop.py``'s
     sequence window without wasting decode budget.

Fast path:
  * Automatically enables lossless BF16 MTP speculative decoding when
    ``<model>/mtp/weights.safetensors`` (or ``--mtp-weights``) is present.
  * Resumes from existing ``--out`` JSONL by default (preserving already-verified
    traces) and stops early once ``--target-kept`` verified traces are on disk.

Usage:
  python scripts/distill_coding_traces.py --model models/Qwen3.8-27B-8bit \
      --target-kept 80 --effort low --think-cap 400 --out data/distilled_coding.jsonl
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
from data.coding_tasks import (
    build_coding_split,
    load_external_coding_dataset,
    run_code_tests,
)
from looped_qwen38 import LoopConfig, LoopedQwen38
from speculative import (
    SpecDecodeStats,
    attach_mtp,
    mtp_speculative_stream,
    resolve_mtp_file,
)

CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_python_code(text: str) -> str:
    matches = CODE_BLOCK_RE.findall(text)
    return matches[-1].strip() if matches else text.strip()


def split_think(text: str, thinking_enabled: bool = True) -> tuple[Optional[str], str]:
    if "</think>" in text:
        before, _, after = text.rpartition("</think>")
        reasoning = before.replace("<think>", "").strip()
        return reasoning, after.strip()
    if "<think>" in text or thinking_enabled:
        # Unclosed <think> block (hit max_tokens before </think>)
        return text.replace("<think>", "").strip(), ""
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


def _decode_pipelined_fallback(
    model,
    prompt_ids: list[int],
    max_tokens: int,
    eos_ids: set[int],
    think_end_ids: Optional[list[int]] = None,
    think_cap: Optional[int] = None,
) -> list[int]:
    """Async-pipelined greedy decode fallback when no MTP weights are present."""
    cache = model.make_cache()
    logits = model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)
    nxt = mx.argmax(logits[:, -1:], axis=-1)
    mx.async_eval(nxt)

    out_ids: list[int] = []
    think_closed = not bool(think_end_ids)
    end_seq = list(think_end_ids) if think_end_ids else []

    while len(out_ids) < max_tokens:
        tid = int(nxt.item())
        if tid in eos_ids:
            break
        out_ids.append(tid)
        if not think_closed and end_seq and out_ids[-len(end_seq) :] == end_seq:
            think_closed = True

        if len(out_ids) >= max_tokens:
            break

        if (
            not think_closed
            and think_cap is not None
            and len(out_ids) >= think_cap
            and end_seq
            and len(out_ids) + len(end_seq) < max_tokens
        ):
            think_closed = True
            inj = mx.array([[tid, *end_seq]], dtype=mx.int32)
            logits = model(inj, cache=cache)
            out_ids.extend(end_seq)
            nxt = mx.argmax(logits[:, -1:], axis=-1)
            mx.async_eval(nxt)
            continue

        logits = model(nxt, cache=cache)
        nxt = mx.argmax(logits[:, -1:], axis=-1)
        mx.async_eval(nxt)

    return out_ids


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="models/Qwen3.8-27B-8bit")
    ap.add_argument("--mtp-weights", default=None, help="Optional explicit MTP safetensors path")
    ap.add_argument("--no-mtp", action="store_true", help="Disable BF16 MTP speculative acceleration")
    ap.add_argument("--num-draft-tokens", type=int, default=1)
    ap.add_argument("--prompts", default=None, help="Optional external prompt JSONL/Parquet")
    ap.add_argument("--n", type=int, default=300, help="Candidate prompt pool size")
    ap.add_argument(
        "--target-kept",
        type=int,
        default=80,
        help="Stop once this many verified traces are on disk (0 = run all --n prompts)",
    )
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--effort", choices=["low", "medium", "xhigh"], default="low")
    ap.add_argument("--think-cap", type=int, default=400, help="Gracefully close </think> at N tokens (0 disables)")
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--max-think-chars", type=int, default=1600)
    ap.add_argument("--no-resume", action="store_true", help="Overwrite --out instead of resuming")
    ap.add_argument("--out", default="data/distilled_coding.jsonl")
    args = ap.parse_args()

    from mlx_lm import load

    mx.set_cache_limit(2 * 1024**3)
    base, tok = load(args.model)
    base.eval()
    eos_ids = set(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])
    eos_list = list(eos_ids)
    think_end_ids = (
        tok.encode("</think>\n\n", add_special_tokens=False)
        if args.think_cap and args.think_cap > 0
        else None
    )
    eff_think_cap = args.think_cap if (args.think_cap and args.think_cap > 0) else None

    mtp_model: Optional[LoopedQwen38] = None
    if not args.no_mtp:
        mtp_file = resolve_mtp_file(args.model, args.mtp_weights)
        if mtp_file is not None:
            mtp_model = LoopedQwen38(
                base,
                LoopConfig(
                    num_passes=1,
                    lora_rank=0,
                    coda_lora_rank=0,
                    per_pass_conditioning=False,
                ),
            )
            attach_mtp(mtp_model, mtp_weights_path=mtp_file, freeze_pretrained=True)
            mtp_model.eval()
            print(f"[distill] Enabled lossless BF16 MTP speculative decoding ({mtp_file})", flush=True)

    if args.prompts:
        source_items = load_external_coding_dataset(args.prompts, limit=args.n)
    else:
        source_items = build_coding_split("train", args.n, seed=args.seed)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen_prompts: set[str] = set()
    kept = 0
    file_mode = "w"
    if not args.no_resume and out_path.exists():
        with out_path.open("r") as existing_fh:
            for line in existing_fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    if "prompt" in row:
                        seen_prompts.add(row["prompt"])
                        kept += 1
                except json.JSONDecodeError:
                    continue
        file_mode = "a"
        if kept:
            print(f"[distill] Resuming with {kept} existing verified traces in {out_path}", flush=True)

    target_goal = args.target_kept if args.target_kept > 0 else len(source_items)
    if kept >= target_goal:
        print(f"[distill] Already have {kept} >= {target_goal} verified traces -> {out_path}", flush=True)
        return

    t0 = time.time()
    with out_path.open(file_mode, buffering=1) as fh:
        for idx, item in enumerate(source_items):
            if kept >= target_goal:
                break
            if item["prompt"] in seen_prompts:
                continue

            item_t0 = time.time()
            msgs = [{"role": "user", "content": item["prompt"]}]
            ids = tok.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                enable_thinking=True,
                reasoning_effort=args.effort,
            )

            stats = SpecDecodeStats()
            if mtp_model is not None:
                out_ids = [
                    s.token
                    for s in mtp_speculative_stream(
                        mtp_model,
                        ids,
                        max_tokens=args.max_tokens,
                        num_draft=args.num_draft_tokens,
                        eos_token_ids=eos_list,
                        think_end_tokens=think_end_ids,
                        think_cap=eff_think_cap,
                        stats_out=stats,
                    )
                ]
            else:
                out_ids = _decode_pipelined_fallback(
                    base,
                    ids,
                    max_tokens=args.max_tokens,
                    eos_ids=eos_ids,
                    think_end_ids=think_end_ids,
                    think_cap=eff_think_cap,
                )
            mx.clear_cache()

            dt = max(1e-3, time.time() - item_t0)
            tok_s = len(out_ids) / dt
            mtp_note = (
                f" acc={stats.acceptance_rate:.0%}" if mtp_model is not None else ""
            )

            raw_text = tok.decode(out_ids)
            reasoning, answer = split_think(raw_text)
            if not answer:
                print(
                    f"[{idx + 1}/{len(source_items)}] SKIP(no_answer) kept={kept}/{target_goal} "
                    f"tokens={len(out_ids)} ({tok_s:.1f} tok/s{mtp_note}) item={dt:.1f}s",
                    flush=True,
                )
                continue

            if item.get("tests"):
                code = extract_python_code(answer)
                if not run_code_tests(code, item["tests"]):
                    print(
                        f"[{idx + 1}/{len(source_items)}] SKIP(test_fail) kept={kept}/{target_goal} "
                        f"tokens={len(out_ids)} ({tok_s:.1f} tok/s{mtp_note}) item={dt:.1f}s",
                        flush=True,
                    )
                    continue

            rec = {
                "task": "code_distilled",
                "prompt": item["prompt"],
                "reasoning": compact_reasoning(reasoning, args.max_think_chars),
                "answer": answer,
            }
            fh.write(json.dumps(rec) + "\n")
            seen_prompts.add(item["prompt"])
            kept += 1
            print(
                f"[{idx + 1}/{len(source_items)}] KEPT kept={kept}/{target_goal} "
                f"tokens={len(out_ids)} ({tok_s:.1f} tok/s{mtp_note}) "
                f"item={dt:.1f}s total={time.time() - t0:.1f}s",
                flush=True,
            )

    print(f"distilled {kept} verified coding traces -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
