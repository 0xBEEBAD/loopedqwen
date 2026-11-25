"""Create a zero-copy symlinked mlx-serve pack for LoopedQwen38.

Symlinks base quantized weights + tokenizer files from the base model dir,
symlinks the LoopedQwen38 adapter checkpoint (`ckpt_*.safetensors`) and
optional BF16 MTP drafter (`model-mtp.safetensors`), merges the adapter's
keys into `model.safetensors.index.json`, and writes `config.json` with a
`looped_qwen` config section.

Override `num_passes` at serve time without duplicating packs via:
  mlx-serve --model <pack_dir> --config-overrides '{"looped_qwen":{"num_passes":2}}'
"""
from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path


def safetensors_keys(path: Path) -> list[str]:
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    return sorted(k for k in hdr if k != "__metadata__")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", default="models/Qwen3.8-27B-8bit")
    ap.add_argument("--checkpoint", default="runs/v2_coder/ckpt_600.safetensors")
    ap.add_argument("--mtp", default="runs/v2_coder/model-mtp.safetensors")
    ap.add_argument("--num-passes", type=int, default=2)
    ap.add_argument("--out", default="runs/v2_coder/mlx_serve_pack")
    args = ap.parse_args()

    base = Path(args.base_model).resolve()
    ckpt = Path(args.checkpoint).resolve()
    meta_path = ckpt.with_suffix(".json")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    meta = json.loads(meta_path.read_text())
    lc = meta.get("loop_config", meta)

    # Symlink all base files except config.json, index, and stock mtp/
    skip = {"config.json", "model.safetensors.index.json", "model-mtp.safetensors", "mtp", ".DS_Store"}
    for item in sorted(base.iterdir()):
        if item.name in skip:
            continue
        dst = out / item.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(item, dst)

    # Symlink adapter checkpoint
    adapter_name = "loop_adapter.safetensors"
    dst_adapter = out / adapter_name
    if dst_adapter.is_symlink() or dst_adapter.exists():
        dst_adapter.unlink()
    os.symlink(ckpt, dst_adapter)

    # Symlink calibrated MTP drafter if present
    if args.mtp:
        mtp_path = Path(args.mtp).resolve()
        if mtp_path.is_file():
            dst_mtp = out / "model-mtp.safetensors"
            if dst_mtp.is_symlink() or dst_mtp.exists():
                dst_mtp.unlink()
            os.symlink(mtp_path, dst_mtp)
            print(f"linked MTP: {dst_mtp} -> {mtp_path}")

    # Merge model.safetensors.index.json
    base_idx_path = base / "model.safetensors.index.json"
    if base_idx_path.is_file():
        idx = json.loads(base_idx_path.read_text())
        weight_map = dict(idx.get("weight_map", {}))
    else:
        weight_map = {}
        for sf in sorted(base.glob("*.safetensors")):
            for k in safetensors_keys(sf):
                weight_map[k] = sf.name
        idx = {"metadata": {}, "weight_map": weight_map}

    adapter_keys = safetensors_keys(ckpt)
    for k in adapter_keys:
        weight_map[k] = adapter_name
    idx["weight_map"] = weight_map
    (out / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2) + "\n")

    # Write config.json with looped_qwen block
    cfg = json.loads((base / "config.json").read_text())
    cfg["looped_qwen"] = {
        "core_start": int(lc.get("core_start", 24)),
        "core_end": int(lc.get("core_end", 40)),
        "num_passes": int(args.num_passes),
        "lora_alpha": float(lc.get("lora_alpha", 32.0)),
        "coda_lora_layers": int(lc.get("coda_lora_layers", 12)),
        "mtp_pre_norm": True,
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"exported mlx-serve pack to {out} ({len(adapter_keys)} adapter tensors, default T={args.num_passes})")


if __name__ == "__main__":
    main()
