"""Paired coding & invariant-preservation evaluation with sandboxed unit tests.

Compares stock Qwen3.8 vs Looped Qwen3.8 across depths ``T=1,2,3,4`` and
reasoning modes (``off``, ``low``, ``medium``, ``xhigh``), optionally measuring
MTP self-speculative throughput and acceptance rate on identical items.

Usage:
  python scripts/eval_coding.py --passes 1,2,3 --n 100 \
      --checkpoint runs/v2_coder/ckpt_2000.safetensors --thinking --effort medium
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx
from data.coding_tasks import build_coding_split, run_code_tests
from looped_qwen38 import LoopConfig, LoopedQwen38
from speculative import attach_mtp, mtp_speculative_generate, resolve_mtp_file

CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_candidate_code(text: str, thinking: bool) -> str | None:
    if "</think>" in text:
        _, _, body = text.rpartition("</think>")
    elif thinking or "<think>" in text:
        return None
    else:
        body = text
    blocks = CODE_BLOCK_RE.findall(body)
    if blocks:
        return blocks[-1].strip()
    stripped = body.strip()
    return stripped if stripped.startswith("def ") else None


def decode_standard(model, tokens: mx.array, T: int, max_tokens: int, eos_ids: set[int]):
    cache = (
        model.make_loop_cache(T)
        if hasattr(model, "make_loop_cache")
        else model.make_cache()
    )
    kw = {"num_passes": T} if hasattr(model, "make_loop_cache") else {}
    logits = model(tokens, cache=cache, **kw)
    cur = logits[:, -1:]
    out_ids: list[int] = []
    finish = "length"
    for step in range(max_tokens):
        nxt = mx.argmax(cur, axis=-1)
        mx.eval(nxt)
        tid = int(nxt.item())
        if tid in eos_ids:
            finish = "stop"
            break
        out_ids.append(tid)
        if step + 1 < max_tokens:
            logits = model(nxt, cache=cache, **kw)
            cur = logits[:, -1:]
    return out_ids, finish, None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="models/Qwen3.8-27B-8bit")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--passes", default="1,2")
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--effort", choices=["low", "medium", "xhigh"], default="low")
    ap.add_argument("--mtp", action="store_true", help="Decode using native MTP speculation")
    ap.add_argument("--mtp-weights", default=None)
    ap.add_argument("--think-cap", type=int, default=1024)
    ap.add_argument("--tag", default="coding_eval")
    args = ap.parse_args()

    from mlx_lm import load

    items = build_coding_split(args.split, args.n)
    base, tok = load(args.model)
    base.eval()
    eos_ids = set(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])
    passes = [int(x) for x in args.passes.split(",")]

    if args.checkpoint:
        meta_file = Path(args.checkpoint).with_suffix(".json")
        if meta_file.is_file():
            meta = json.loads(meta_file.read_text())
            cfg = LoopConfig.from_metadata(meta, num_passes=max(passes))
        else:
            cfg = LoopConfig(num_passes=max(passes))
        model = LoopedQwen38(base, cfg)
        model.load_adapters(args.checkpoint, strict=False)
    else:
        model = LoopedQwen38(base, LoopConfig(num_passes=max(passes)))

    if args.mtp:
        mtp_file = resolve_mtp_file(args.model, args.mtp_weights)
        if mtp_file is None:
            raise FileNotFoundError("MTP weights not found; pass --mtp-weights")
        attach_mtp(model, mtp_weights_path=mtp_file, freeze_pretrained=True)

    model.eval()
    think_end = (
        tok.encode("</think>\n\n", add_special_tokens=False)
        if args.thinking and args.think_cap
        else None
    )

    out_dir = Path("runs") / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "coding_results.jsonl"

    with out_file.open("w", buffering=1) as fh:
        for T in passes:
            n_pass = 0
            caps = 0
            tot_tokens = 0
            accept_rates = []
            t_arm = time.perf_counter()

            for i, it in enumerate(items):
                t0 = time.perf_counter()
                msgs = [{"role": "user", "content": it["prompt"]}]
                ids = tok.apply_chat_template(
                    msgs,
                    add_generation_prompt=True,
                    enable_thinking=bool(args.thinking),
                    reasoning_effort=args.effort,
                )
                if args.mtp:
                    out_ids, stats = mtp_speculative_generate(
                        model,
                        ids,
                        num_passes=T,
                        max_tokens=args.max_tokens,
                        eos_token_ids=list(eos_ids),
                        think_end_tokens=think_end,
                        think_cap=args.think_cap if args.thinking else None,
                    )
                    finish = stats.finish_reason
                    accept_rates.append(stats.acceptance_rate)
                else:
                    out_ids, finish, stats = decode_standard(
                        model, mx.array([ids]), T, args.max_tokens, eos_ids
                    )

                elapsed = time.perf_counter() - t0
                tot_tokens += len(out_ids)
                caps += int(finish == "length")
                text = tok.decode(out_ids)
                code = extract_candidate_code(text, args.thinking)
                passed = bool(code and run_code_tests(code, it["tests"]))
                n_pass += int(passed)

                row = {
                    "T": T,
                    "i": i,
                    "subtask": it["subtask"],
                    "passed": passed,
                    "finish": finish,
                    "tokens": len(out_ids),
                    "seconds": elapsed,
                    "tok_per_s": len(out_ids) / max(1e-6, elapsed),
                    "mtp_accept": stats.acceptance_rate if stats else None,
                }
                fh.write(json.dumps(row) + "\n")
                print(
                    f"  T={T} {i + 1}/{len(items)} pass@1={n_pass / (i + 1):.3f} "
                    f"{len(out_ids)} tok ({row['tok_per_s']:.1f} tok/s) {finish}",
                    flush=True,
                )

            arm_sec = time.perf_counter() - t_arm
            summary = {
                "summary": True,
                "T": T,
                "pass_at_1": n_pass / len(items),
                "passed": n_pass,
                "n": len(items),
                "cap_hits": caps,
                "thinking": args.thinking,
                "effort": args.effort if args.thinking else None,
                "mtp": args.mtp,
                "mean_mtp_accept": (
                    sum(accept_rates) / len(accept_rates) if accept_rates else None
                ),
                "tok_per_item": tot_tokens / len(items),
                "sec_per_item": arm_sec / len(items),
                "effective_tok_per_s": tot_tokens / max(1e-6, arm_sec),
            }
            fh.write(json.dumps(summary) + "\n")
            print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
