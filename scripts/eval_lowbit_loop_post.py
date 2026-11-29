"""Follow-up Low-Bit Quantization & Bonsai Loop Benchmark + Apple Silicon Memory/Speed Matrix.

Completes the full publishable matrix on top of `eval_hard18_and_bonsai.py`:
  1. Evaluates `uniform_4bit_T1_stock` (4-bit Non-Looped T=1) on the exact same Hard-18 set
     so both `4-bit` (15.2 GB) and `1.76-bit Ternary Bonsai 2.5 27B` (5.93 GB) have exact,
     same-hardware M2 Non-Looped vs. Looped accuracy + token-count comparisons.
  2. Measures exact Apple Silicon Unified Memory (`ri_phys_footprint` & `ri_lifetime_max_phys_footprint`
     via `libSystem.proc_pid_rusage` RUSAGE_INFO_V4, capturing Metal IOGPU wired buffers),
     ~1.5k-token prefill tok/s, direct decode tok/s, <think> decode tok/s, and MTP draft acceptance
     across 8-bit, Mixed 4/6/8+Gauge, 4-bit (T=1/2/3, MTP on & --no-mtp), and Bonsai 2.5 27B
     (T=1/2/3, MTP on & --no-mtp).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

_LIBSYS = ctypes.CDLL("/usr/lib/libSystem.B.dylib")


def get_macos_memory_gb(pid: int) -> dict[str, float]:
    """Return RSS, live Unified Memory (`phys_footprint`), and peak Unified Memory in GB."""
    buf = (ctypes.c_uint64 * 64)()
    rc = _LIBSYS.proc_pid_rusage(int(pid), 4, ctypes.byref(buf))
    if rc != 0:
        return {"rss_gb": 0.0, "phys_footprint_gb": 0.0, "peak_phys_footprint_gb": 0.0}
    gib = float(1024**3)
    return {
        "rss_gb": round(buf[8] / gib, 2),
        "phys_footprint_gb": round(buf[9] / gib, 2),
        "peak_phys_footprint_gb": round(buf[30] / gib, 2),
    }


def pack_disk_gb(pack_dir: Path) -> float:
    seen: set[Path] = set()
    total = 0
    for p in pack_dir.iterdir():
        if p.name.endswith(".safetensors"):
            rp = p.resolve()
            if rp not in seen and rp.is_file():
                seen.add(rp)
                total += rp.stat().st_size
    return round(total / (1024**3), 2)


def kv_and_gdn_budget(num_passes: int) -> dict[str, float]:
    # 64-layer Qwen3.8 / Bonsai: prelude=24 (18 GDN, 6 Attn), core=16 (12 GDN, 4 Attn), coda=24 (18 GDN, 6 Attn)
    gdn_slots = 18 + 12 * num_passes + 18
    attn_slots = 6 + 4 * num_passes + 6
    # GDN slot: 48 * 128 * 128 * 2B = 1.5 MB state (+ conv negligible)
    gdn_fixed_mb = round(gdn_slots * 1.5, 1)
    # Full-attn KV per token: 4 kv_heads * 256 dim * 2 (K+V) * 2B (BF16) = 4096 B = 4 KB/slot/tok
    kv_bf16_mb_per_1k = round(attn_slots * 4.0, 1)
    kv_q8_mb_per_1k = round(attn_slots * 2.1, 1)
    return {
        "cache_slots": gdn_slots + attn_slots,
        "gdn_fixed_mb": gdn_fixed_mb,
        "kv_bf16_mb_per_1k_tok": kv_bf16_mb_per_1k,
        "kv_q8_mb_per_1k_tok": kv_q8_mb_per_1k,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--port", type=int, default=11234)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    from scripts.eval_public_coding import (
        build_aime_prompt,
        build_he_prompt,
        build_lcb_prompt,
        extract_code,
        grade_aime,
        grade_humaneval_plus,
        grade_livecodebench,
    )
    from scripts.eval_public_mlx_serve import build_gpqa_prompt, grade_gpqa

    out_dir = root / "runs" / "mixed468_exp" / "hard18"
    out_dir.mkdir(parents=True, exist_ok=True)
    server_url = f"http://127.0.0.1:{args.port}"
    mlx_bin = root / "mlx-serve-bin" / "mlx-serve"
    exporter = root / "scripts" / "export_mlx_serve_pack.py"

    ckpt = root / "runs/v3_bugopt/v31_recovery/ckpt_200.safetensors"
    if not ckpt.is_file():
        ckpt = root / "runs/v31_recovery/ckpt_200.safetensors"
    mtp = root / "runs/v31_recovery/model-mtp-v3.safetensors"

    # Build missing T=1 / T=2 / no-MTP packs for 4-bit, 8-bit, and Bonsai
    u4_base = Path.home() / ".mlx-serve/models/ddalcu/Qwen3.8-27B-MLX-Serve-4bit"
    if not u4_base.is_dir():
        u4_base = root / "runs/mixed468_exp/pack_uniform_4bit"
    ref8_base = root / "models/Qwen3.8-27B-8bit"
    bonsai_base = root / "runs/bonsai_exp/Ternary-Bonsai-2.5-27B-mlx-2bit"

    pack_specs = [
        ("u4_T1_mtp", u4_base, 1, 0.0, True),
        ("u4_T1_nomtp", u4_base, 1, 0.0, False),
        ("u4_T2_mtp", u4_base, 2, 0.0, True),
        ("u4_T3_nomtp", u4_base, 3, 0.15, False),
        ("r8_T1_mtp", ref8_base, 1, 0.0, True),
        ("b2_T1_nomtp", bonsai_base, 1, 0.0, False),
        ("b2_T2_nomtp", bonsai_base, 2, 0.0, False),
        ("b2_T3_nomtp", bonsai_base, 3, 0.15, False),
    ]
    built_packs: dict[str, Path] = {
        "r8_T3_mtp": root / "runs/mixed468_exp/pack_ref_8bit",
        "mx_T3_mtp": root / "runs/mixed468_exp/pack_mixed468_gauged",
        "u4_T3_mtp": root / "runs/mixed468_exp/pack_uniform_4bit",
        "b2_T1_mtp": root / "runs/bonsai_exp/pack_bonsai_T1_stock",
        "b2_T2_mtp": root / "runs/bonsai_exp/pack_bonsai_T2_looped",
        "b2_T3_mtp": root / "runs/bonsai_exp/pack_bonsai_T3_loopcd",
    }
    matrix_dir = out_dir / "matrix_packs"
    matrix_dir.mkdir(parents=True, exist_ok=True)
    for tag, base_p, passes, omega, use_mtp in pack_specs:
        if not base_p.is_dir():
            continue
        dst = matrix_dir / f"pack_{tag}"
        cmd = [
            sys.executable,
            str(exporter),
            "--base-model",
            str(base_p),
            "--checkpoint",
            str(ckpt),
            "--num-passes",
            str(passes),
            "--loop-cd-omega",
            str(omega),
            "--out",
            str(dst),
        ]
        cmd.extend(["--mtp", str(mtp)] if use_mtp else ["--no-mtp"])
        subprocess.run(cmd, check=True)
        built_packs[tag] = dst

    def start_srv(pack_dir: Path, log_path: Path, max_conc: int = 1, extra_args: list[str] | None = None) -> subprocess.Popen:
        subprocess.run(["pkill", "-9", "-f", f"mlx-serve.*{args.port}"], check=False)
        time.sleep(1.5)
        env = dict(os.environ)
        env["DYLD_LIBRARY_PATH"] = str(root / "mlx-serve-bin")
        fh = log_path.open("w")
        cmd = [
            str(mlx_bin),
            "--model",
            str(pack_dir),
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--max-concurrent",
            str(max_conc),
            "--timeout",
            "28800",
        ]
        if extra_args:
            cmd.extend(extra_args)
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
        for _ in range(150):
            if proc.poll() is not None:
                raise RuntimeError(f"mlx-serve exited early on {pack_dir.name}:\n{log_path.read_text()[-2500:]}")
            try:
                urllib.request.urlopen(f"{server_url}/v1/models", timeout=2).read()
                return proc
            except Exception:
                time.sleep(1.0)
        raise TimeoutError(f"Timed out waiting for mlx-serve on {pack_dir.name}")

    def post_json(path: str, payload: dict, timeout: float = 2400.0) -> dict:
        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            f"{server_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        return json.loads(urllib.request.urlopen(req, timeout=timeout).read())

    # 1. Run Hard-18 on `uniform_4bit_T1_stock` (4-bit Non-Looped T=1) for exact same-hardware Non-Looped vs Looped!
    tok = AutoTokenizer.from_pretrained(str(root / "models/Qwen3.8-27B-8bit"), local_files_only=True)

    lcb_all = [json.loads(l) for l in (root / "data/public_benchmarks/test6.jsonl").read_text().splitlines() if l.strip()]
    he_all = pq.read_table(str(root / "data/public_benchmarks/test-00000-of-00001-5973903632b82d40.parquet")).to_pylist()
    gpqa_all = [json.loads(l) for l in (root / "data/public_benchmarks/gpqa_diamond.jsonl").read_text().splitlines() if l.strip()]
    aime_all = [json.loads(l) for l in (root / "data/public_benchmarks/aime_2025.jsonl").read_text().splitlines() if l.strip()]

    questions: list[dict[str, Any]] = []
    for idx in (23, 25, 33, 35, 38, 39):
        r = lcb_all[idx]
        questions.append({"qid": f"LCB:{r.get('question_id', '')}:{r.get('difficulty', '')}", "suite": "LiveCodeBench v6 (Med/Hard)", "prompt": build_lcb_prompt(r), "item": r, "kind": "lcb", "max_tokens": 5120})
    for idx in (76, 95, 97, 101, 113, 132):
        r = he_all[idx]
        questions.append({"qid": f"HE+:{r['task_id']}", "suite": "HumanEval+ Hard (Think)", "prompt": build_he_prompt(r), "item": r, "kind": "he", "max_tokens": 4096})
    for idx in (1, 31, 64, 119):
        r = gpqa_all[idx]
        questions.append({"qid": f"GPQA:{idx}", "suite": "GPQA Diamond (Boundary)", "prompt": build_gpqa_prompt(r), "item": r, "kind": "gpqa", "max_tokens": 5120})
    for idx in (15, 20):
        r = aime_all[idx]
        questions.append({"qid": f"AIME25:{idx}", "suite": "AIME 2025", "prompt": build_aime_prompt(r), "item": r, "kind": "aime", "max_tokens": 6144})

    def grade_q(q: dict[str, Any], raw_text: str) -> bool:
        k = q["kind"]
        if k == "lcb":
            return grade_livecodebench(q["item"], extract_code(raw_text, True))
        if k == "he":
            return grade_humaneval_plus(q["item"], extract_code(raw_text, True))
        if k == "gpqa":
            return grade_gpqa(q["item"], raw_text)
        return grade_aime(q["item"], raw_text)

    u4_t1_dir = out_dir / "uniform_4bit_T1_stock"
    u4_t1_dir.mkdir(parents=True, exist_ok=True)
    u4_t1_res = u4_t1_dir / "results_18q.json"
    u4_t1_jsonl = u4_t1_dir / "items.jsonl"
    if not u4_t1_res.is_file() and "u4_T1_mtp" in built_packs:
        done_map: dict[int, dict] = {}
        if u4_t1_jsonl.is_file():
            for l in u4_t1_jsonl.read_text().splitlines():
                if l.strip():
                    r = json.loads(l)
                    done_map[int(r["idx"])] = r
        print(f"\n==================== [{time.strftime('%H:%M:%S')}] ARM: uniform_4bit_T1_stock (done={len(done_map)}/18) ====================", flush=True)
        proc = start_srv(built_packs["u4_T1_mtp"], u4_t1_dir / "server.log", max_conc=args.workers)
        try:
            mid = json.loads(urllib.request.urlopen(f"{server_url}/v1/models").read())["data"][0]["id"]
            todo = [(i, q) for i, q in enumerate(questions) if i not in done_map]

            def _ev(iq):
                idx, q = iq
                pstr = tok.apply_chat_template([{"role": "user", "content": q["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=True, reasoning_effort="xhigh")
                t0 = time.perf_counter()
                resp = post_json("/v1/completions", {"model": mid, "prompt": pstr, "max_tokens": q["max_tokens"], "temperature": 0.0})
                el = time.perf_counter() - t0
                ch = resp["choices"][0]
                ntoks = int((resp.get("usage") or {}).get("completion_tokens", 0))
                ok = grade_q(q, ch.get("text", ""))
                row = {"idx": idx, "qid": q["qid"], "suite": q["suite"], "passed": bool(ok), "tokens": ntoks, "finish": ch.get("finish_reason", ""), "seconds": round(el, 2)}
                print(f"  [uniform_4bit_T1_stock] ({idx+1:2d}/18) {q['qid']:26s} -> {'PASS' if ok else 'FAIL'} ({ntoks:4d} tok, {el:5.1f}s)", flush=True)
                return row

            t_start = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                for fut in concurrent.futures.as_completed([ex.submit(_ev, x) for x in todo]):
                    row = fut.result()
                    done_map[int(row["idx"])] = row
                    with u4_t1_jsonl.open("a") as fh:
                        fh.write(json.dumps(row) + "\n")
            items = [done_map[i] for i in sorted(done_map)]
            wall = time.perf_counter() - t_start
            mem = get_macos_memory_gb(proc.pid)
            u4_t1_res.write_text(json.dumps({"memory": mem, "wall_sec": round(wall, 2), "items": items}, indent=2) + "\n")
            print(f"  [uniform_4bit_T1_stock SUMMARY] {sum(r['passed'] for r in items)}/18 ({100*sum(r['passed'] for r in items)/18:.1f}%) | mean_tok={sum(r['tokens'] for r in items)/18:.0f}", flush=True)
        finally:
            proc.kill()
            proc.wait()

    # 2. Measure exact Speed & Unified-Memory Matrix across every quant x T x MTP setting
    long_code_ctx = ("# Reference module context\n" + "\n".join(
        f"def helper_fn_{k}(arr: list[int]) -> int:\n    return sum((v * {k + 3}) ^ {k} for v in arr)\n"
        for k in range(95)
    ))
    prefill_prompt = tok.apply_chat_template(
        [{"role": "user", "content": long_code_ctx + "\nSummarize the time complexity of calling all helpers once in 2 sentences."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    direct_prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Implement Dijkstra's shortest path algorithm and Kruskal's MST with Union-Find in Python with type annotations."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    think_prompt = tok.apply_chat_template(
        [{"role": "user", "content": questions[6]["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
        reasoning_effort="xhigh",
    )

    matrix_order = [
        ("8-bit (29 GB)", "r8_T1_mtp", 1, True),
        ("8-bit (29 GB)", "r8_T3_mtp", 3, True),
        ("Mixed 4/6/8+Gauge (17.7 GB)", "mx_T3_mtp", 3, True),
        ("4-bit (15.2 GB)", "u4_T1_mtp", 1, True),
        ("4-bit (15.2 GB)", "u4_T2_mtp", 2, True),
        ("4-bit (15.2 GB)", "u4_T3_mtp", 3, True),
        ("4-bit (15.2 GB)", "u4_T1_nomtp", 1, False),
        ("4-bit (15.2 GB)", "u4_T3_nomtp", 3, False),
        ("Bonsai 2.5 27B 1.76-bit (5.9 GB)", "b2_T1_mtp", 1, True),
        ("Bonsai 2.5 27B 1.76-bit (5.9 GB)", "b2_T2_mtp", 2, True),
        ("Bonsai 2.5 27B 1.76-bit (5.9 GB)", "b2_T3_mtp", 3, True),
        ("Bonsai 2.5 27B 1.76-bit (5.9 GB)", "b2_T1_nomtp", 1, False),
        ("Bonsai 2.5 27B 1.76-bit (5.9 GB)", "b2_T2_nomtp", 2, False),
        ("Bonsai 2.5 27B 1.76-bit (5.9 GB)", "b2_T3_nomtp", 3, False),
    ]

    matrix_out_file = out_dir / "speed_memory_matrix.json"
    existing_rows: dict[str, dict] = {}
    if matrix_out_file.is_file():
        for r in json.loads(matrix_out_file.read_text()):
            existing_rows[r["tag"]] = r

    results_list: list[dict] = []
    for label, tag, passes, has_mtp in matrix_order:
        if tag not in built_packs or not built_packs[tag].is_dir():
            continue
        if tag in existing_rows:
            results_list.append(existing_rows[tag])
            continue
        pdir = built_packs[tag]
        log_f = matrix_dir / f"srv_{tag}.log"
        extra = [] if has_mtp else ["--no-mtp"]
        proc = start_srv(pdir, log_f, max_conc=1, extra_args=extra)
        try:
            mid = json.loads(urllib.request.urlopen(f"{server_url}/v1/models").read())["data"][0]["id"]
            # Warmup
            post_json("/v1/completions", {"model": mid, "prompt": "Hello", "max_tokens": 8, "temperature": 0.0})
            idle_mem = get_macos_memory_gb(proc.pid)

            # ~1.5k-2k token prefill benchmark
            r_pre = post_json("/v1/completions", {"model": mid, "prompt": prefill_prompt, "max_tokens": 8, "temperature": 0.0})
            pre_toks = int(r_pre["usage"]["prompt_tokens"])

            # Direct decode benchmark (320 tokens)
            t0 = time.perf_counter()
            r_dir = post_json("/v1/completions", {"model": mid, "prompt": direct_prompt, "max_tokens": 320, "temperature": 0.0})
            dt_dir = time.perf_counter() - t0
            dir_toks = int(r_dir["usage"]["completion_tokens"])

            # <think> decode benchmark (320 tokens)
            t1 = time.perf_counter()
            r_thk = post_json("/v1/completions", {"model": mid, "prompt": think_prompt, "max_tokens": 320, "temperature": 0.0})
            dt_thk = time.perf_counter() - t1
            thk_toks = int(r_thk["usage"]["completion_tokens"])

            active_mem = get_macos_memory_gb(proc.pid)
            srv_txt = log_f.read_text()
            pre_matches = re.findall(r"\[prefill:\s*([0-9.]+)\s*tok/s,\s*decode:\s*([0-9.]+)\s*tok/s\]", srv_txt)
            prefill_tps = float(pre_matches[1][0]) if len(pre_matches) >= 2 else 0.0
            mtp_matches = re.findall(r"avg_per_round=([0-9.]+)\s+per_draft_pct=([0-9.]+)%", srv_txt)
            mtp_accept_pct = float(mtp_matches[-1][1]) if mtp_matches else 0.0

            row = {
                "tag": tag,
                "quant_tier": label,
                "num_passes": passes,
                "mtp_enabled": has_mtp,
                "disk_weights_gb": pack_disk_gb(pdir),
                "idle_phys_gb": idle_mem["phys_footprint_gb"],
                "active_phys_gb": active_mem["phys_footprint_gb"],
                "peak_phys_gb": active_mem["peak_phys_footprint_gb"],
                "rss_gb": active_mem["rss_gb"],
                "prefill_prompt_tokens": pre_toks,
                "prefill_tok_per_s": round(prefill_tps, 1),
                "direct_decode_tok_per_s": round(dir_toks / max(1e-6, dt_dir), 2),
                "think_decode_tok_per_s": round(thk_toks / max(1e-6, dt_thk), 2),
                "mtp_per_draft_pct": mtp_accept_pct,
                **kv_and_gdn_budget(passes),
            }
            results_list.append(row)
            matrix_out_file.write_text(json.dumps(results_list, indent=2) + "\n")
            print(
                f"  [MATRIX] {tag:14s} | disk={row['disk_weights_gb']:5.2f}G | "
                f"phys={row['active_phys_gb']:5.2f}G (peak {row['peak_phys_gb']:5.2f}G) | "
                f"prefill={row['prefill_tok_per_s']:5.1f} t/s | "
                f"decode(direct/think)={row['direct_decode_tok_per_s']:5.2f}/{row['think_decode_tok_per_s']:5.2f} t/s",
                flush=True,
            )
        finally:
            proc.kill()
            proc.wait()

    print("\n================ COMPLETE SPEED & UNIFIED MEMORY MATRIX ================", flush=True)
    for r in results_list:
        print(
            f"  {r['quant_tier']:32s} | T={r['num_passes']} | MTP={'ON ' if r['mtp_enabled'] else 'OFF'} | "
            f"Peak Unified RAM={r['peak_phys_gb']:5.2f} GB | KV(q8)={r['kv_q8_mb_per_1k_tok']:4.1f} MB/1k | "
            f"Prefill={r['prefill_tok_per_s']:5.1f} t/s | Decode={r['direct_decode_tok_per_s']:5.2f} t/s",
            flush=True,
        )


if __name__ == "__main__":
    main()
