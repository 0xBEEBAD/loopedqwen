"""vLLM model implementation for Looped Qwen3.8-27B (`LoopedQwen3_5ForCausalLM`
and `LoopedQwen3_5ForConditionalGeneration`).

Key properties:
  * **Zero base weight duplication:** Extra core passes `p = 1..T-1` share the
    exact `LinearBase`, `conv1d`, `RMSNorm`, `A_log`, and `dt_bias` modules of
    pass-0 layers `core_start..core_end-1` by reference (0 extra GB of base
    weights; works with BF16, FP8, and quantized checkpoints without double
    `process_weights_after_loading`).
  * **Native per-pass hybrid KV + GatedDeltaNet state caching:** Every extra
    core pass layer gets its own unique vLLM `prefix`
    (`{prefix}.loop_pass_{p}.layers.{lid}`), so vLLM's V1 Hybrid Cache Manager
    automatically allocates independent FlashAttention KV cache and
    FlashLinearAttention GatedDeltaNet conv1d/SSM state per pass `p`, with full
    continuous batching (`B=64+`), prefix caching, and CUDA Graphs.
  * **Exact T=1 identity:** When `num_passes == 1`, the model runs the unmodified
    64-layer Qwen3.5 forward path with zero adapter overhead.

Configuration (either in `config.json` under `"looped_qwen"` / `--hf-overrides`
OR via environment variables):
  * `VLLM_LOOPED_CKPT`          — path to `ckpt_*.safetensors` (sibling `.json` auto-read)
  * `VLLM_LOOPED_NUM_PASSES`    — integer T >= 1 (default: `3`)
  * `VLLM_LOOPED_CD_OMEGA`      — LoopCD-Hidden extrapolation weight (default: `0.15` for `T >= 3`, `0.0` for `T < 3`)
  * `VLLM_LOOPED_CD_REF`        — `"prev"` (`m_{T-2}`, default) or `"first"` (`m_0`)
  * `VLLM_LOOPED_CD_RMS_MATCH`  — `"1"` (default) or `"0"`
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import safetensors.torch as st_torch
import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5ForCausalLMBase,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5Model,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper, maybe_prefix
from vllm.sequence import IntermediateTensors

from .layers import (
    PreFoldedCrossPassMixer,
    PreFoldedWorkspaceEntry,
    SlicedLoRALinear,
    fold_lora_pair,
    rms_match,
)

logger = init_logger(__name__)


@dataclass
class LoopedRuntimeConfig:
    ckpt_path: Optional[str] = None
    num_passes: int = 3
    core_start: int = 24
    core_end: int = 40
    mode: str = "gated_workspace"
    mixer_rank: int = 128
    entry_rank: int = 128
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_targets: str = "routing_and_out"
    coda_lora_rank: int = 16
    coda_lora_layers: int = 12
    per_pass_conditioning: bool = True
    fp32_lora_eval: bool = False
    loop_cd_omega: float = 0.15
    loop_cd_ref: str = "prev"        # "prev" (m_{T-2}) | "first" (m_0)
    loop_cd_rms_match: bool = True


DEFAULT_HF_ADAPTER_REPO = "sliderforthewin/Looped-Qwen3.8-27B"
_HF_VARIANT_PATHS = {
    "auto": ("v3.1/ckpt_200.safetensors", "v3.1/ckpt_200.json"),
    "v3.1": ("v3.1/ckpt_200.safetensors", "v3.1/ckpt_200.json"),
    "v3": ("ckpt_final.safetensors", "ckpt_final.json"),
}


def resolve_adapter_checkpoint(ckpt_spec: Optional[str]) -> Optional[str]:
    """Resolve `VLLM_LOOPED_CKPT` (local path, 'v3.1'/'v3' shorthand, 'org/repo:file',
    or None -> auto-download `v3.1/ckpt_200.safetensors` from HuggingFace Hub unless offline).
    """
    raw = (ckpt_spec or "").strip()
    if raw.lower() in ("none", "zero", "off", "false", "0"):
        return None
    if not raw:
        if (
            os.environ.get("HF_HUB_OFFLINE") == "1"
            or os.environ.get("VLLM_LOOPED_NO_AUTO_DOWNLOAD") == "1"
        ):
            return None
        raw = "v3.1"

    cand = Path(raw).expanduser()
    if cand.is_file():
        return str(cand.resolve())

    repo_id: Optional[str] = None
    ckpt_rel: Optional[str] = None
    meta_rel: Optional[str] = None
    if raw in _HF_VARIANT_PATHS:
        repo_id = os.environ.get("VLLM_LOOPED_HF_REPO", DEFAULT_HF_ADAPTER_REPO)
        ckpt_rel, meta_rel = _HF_VARIANT_PATHS[raw]
    elif raw == DEFAULT_HF_ADAPTER_REPO:
        repo_id = DEFAULT_HF_ADAPTER_REPO
        ckpt_rel, meta_rel = _HF_VARIANT_PATHS["v3.1"]
    elif ":" in raw and not cand.exists():
        repo_id, ckpt_rel = raw.split(":", 1)
        if ckpt_rel.endswith(".safetensors"):
            meta_rel = ckpt_rel[: -len(".safetensors")] + ".json"

    if repo_id and ckpt_rel:
        from huggingface_hub import hf_hub_download

        logger.info("Fetching Looped Qwen3.8 adapter %s:%s from HuggingFace Hub...", repo_id, ckpt_rel)
        local_ckpt = hf_hub_download(repo_id=repo_id, filename=ckpt_rel)
        if meta_rel:
            try:
                hf_hub_download(repo_id=repo_id, filename=meta_rel)
            except Exception:
                pass
        return local_ckpt

    return raw


def resolve_loop_config(
    vllm_config: VllmConfig,
    *,
    default_core_start: int = 24,
    default_core_end: int = 40,
    default_coda_lora_layers: int = 12,
    auto_download_default: bool = True,
) -> LoopedRuntimeConfig:
    hf_cfg = vllm_config.model_config.hf_config
    text_cfg = vllm_config.model_config.hf_text_config
    raw = (
        getattr(hf_cfg, "looped_qwen", None)
        or getattr(text_cfg, "looped_qwen", None)
        or {}
    )
    if not isinstance(raw, dict):
        raw = dict(raw)

    raw_ckpt = os.environ.get("VLLM_LOOPED_CKPT") or raw.get("ckpt_path")
    if raw_ckpt is None and not auto_download_default:
        ckpt_path = None
    else:
        ckpt_path = resolve_adapter_checkpoint(raw_ckpt)

    meta: dict = {}
    if ckpt_path:
        mp = Path(ckpt_path).with_suffix(".json")
        if mp.exists():
            meta = json.loads(mp.read_text())
    lc = dict(meta.get("loop_config", meta))
    lc.update({k: v for k, v in raw.items() if k != "ckpt_path"})

    env_t = os.environ.get("VLLM_LOOPED_NUM_PASSES", "").strip()
    if env_t:
        num_passes = int(env_t)
    elif "num_passes" in raw:
        num_passes = int(raw["num_passes"])
    else:
        num_passes = 3

    env_omega = os.environ.get("VLLM_LOOPED_CD_OMEGA", "").strip()
    if env_omega:
        cd_omega = float(env_omega)
    elif "loop_cd_omega" in raw:
        cd_omega = float(raw["loop_cd_omega"])
    elif "loop_cd_omega" in meta.get("loop_config", meta):
        cd_omega = float(lc["loop_cd_omega"])
    else:
        cd_omega = 0.15 if num_passes >= 3 else 0.0

    cd_ref = os.environ.get("VLLM_LOOPED_CD_REF", "").strip() or str(lc.get("loop_cd_ref", "prev"))
    env_rms = os.environ.get("VLLM_LOOPED_CD_RMS_MATCH", "").strip()
    cd_rms = (env_rms not in ("0", "false", "False")) if env_rms else bool(lc.get("loop_cd_rms_match", True))

    return LoopedRuntimeConfig(
        ckpt_path=ckpt_path,
        num_passes=num_passes,
        core_start=int(lc.get("core_start", default_core_start)),
        core_end=int(lc.get("core_end", default_core_end)),
        mode=str(lc.get("mode", "gated_workspace")),
        mixer_rank=int(lc.get("mixer_rank", 128)),
        entry_rank=int(lc.get("entry_rank", lc.get("mixer_rank", 128))),
        lora_rank=int(lc.get("lora_rank", 16)),
        lora_alpha=float(lc.get("lora_alpha", 32.0)),
        lora_targets=str(lc.get("lora_targets", "routing_and_out")),
        coda_lora_rank=int(lc.get("coda_lora_rank", 16)),
        coda_lora_layers=int(lc.get("coda_lora_layers", default_coda_lora_layers)),
        per_pass_conditioning=bool(lc.get("per_pass_conditioning", True)),
        fp32_lora_eval=bool(lc.get("fp32_lora_eval", False)),
        loop_cd_omega=cd_omega,
        loop_cd_ref=cd_ref,
        loop_cd_rms_match=cd_rms,
    )


def _share_layer_base_modules(dst_layer: Qwen3_5DecoderLayer, src_layer: Qwen3_5DecoderLayer) -> None:
    """Share every frozen weight-bearing submodule of `src_layer` into `dst_layer`
    by reference so extra passes use 0 extra base-weight VRAM while keeping
    distinct `Attention` and `QwenGatedDeltaNetAttention` cache instances.
    """
    dst_layer.input_layernorm = src_layer.input_layernorm
    dst_layer.post_attention_layernorm = src_layer.post_attention_layernorm

    # Share MLP projections (gate_up_proj + down_proj); MLP module itself stays distinct
    # so we can wrap its projections with pass-specific SlicedLoRALinear independently.
    dst_layer.mlp.gate_up_proj = src_layer.mlp.gate_up_proj
    dst_layer.mlp.down_proj = src_layer.mlp.down_proj

    if dst_layer.layer_type == "linear_attention":
        dst_la = dst_layer.linear_attn
        src_la = src_layer.linear_attn
        dst_la.in_proj_qkvz = src_la.in_proj_qkvz
        dst_la.in_proj_ba = src_la.in_proj_ba
        dst_la.out_proj = src_la.out_proj
        dst_la.conv1d = src_la.conv1d
        dst_la.A_log = src_la.A_log
        dst_la.dt_bias = src_la.dt_bias
        dst_la.norm = src_la.norm
    else:
        dst_sa = dst_layer.self_attn
        src_sa = src_layer.self_attn
        dst_sa.qkv_proj = src_sa.qkv_proj
        dst_sa.o_proj = src_sa.o_proj
        dst_sa.q_norm = src_sa.q_norm
        dst_sa.k_norm = src_sa.k_norm
        dst_sa.rotary_emb = src_sa.rotary_emb


def _attach_layer_loras(
    layer: Qwen3_5DecoderLayer,
    tensors: dict[str, torch.Tensor],
    *,
    key_prefix: str,
    lora_alpha: float,
    p_idx: Optional[int],
    rem_idx: Optional[int],
    per_pass: bool,
    fp32_eval: bool,
    dtype: torch.dtype,
    device: torch.device,
    config,
) -> int:
    """Wrap linear projections on `layer` with pre-folded `SlicedLoRALinear`s."""
    n_attached = 0

    def _to_dev(pair):
        return (pair[0].to(device=device), pair[1].to(device=device)) if pair is not None else None

    def _wrap_or_update(mod: nn.Module, slices) -> nn.Module:
        if isinstance(mod, SlicedLoRALinear):
            mod.update_slices_(slices)
            return mod
        return SlicedLoRALinear(mod, slices, fp32_eval=fp32_eval)

    if layer.layer_type == "linear_attention":
        la = layer.linear_attn
        key_dim = config.linear_num_key_heads * config.linear_key_head_dim
        val_dim = config.linear_num_value_heads * config.linear_value_head_dim
        qkv_dim = key_dim + key_dim + val_dim  # 2048 + 2048 + 6144 = 10240
        num_v_heads = config.linear_num_value_heads  # 48

        # in_proj_qkvz layout (Qwen3.5 gqa_interleaved_layout=False): [q, k, v, z]
        pair = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.linear_attn.in_proj_qkv",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
        ))
        if pair is not None:
            la.in_proj_qkvz = _wrap_or_update(la.in_proj_qkvz, [(0, qkv_dim, pair[0], pair[1])])
            n_attached += 1

        # in_proj_ba layout (Qwen3.5 gqa_interleaved_layout=False): [b (0:48), a (48:96)]
        ba_slices = []
        pb = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.linear_attn.in_proj_b",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
        ))
        if pb is not None:
            ba_slices.append((0, num_v_heads, pb[0], pb[1]))
        pa = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.linear_attn.in_proj_a",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
        ))
        if pa is not None:
            ba_slices.append((num_v_heads, 2 * num_v_heads, pa[0], pa[1]))
        if ba_slices:
            la.in_proj_ba = _wrap_or_update(la.in_proj_ba, ba_slices)
            n_attached += len(ba_slices)

        # out_proj (standalone)
        po = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.linear_attn.out_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
        ))
        if po is not None:
            la.out_proj = _wrap_or_update(la.out_proj, [(0, config.hidden_size, po[0], po[1])])
            n_attached += 1
    else:
        sa = layer.self_attn
        q_mult = 2 if getattr(config, "attn_output_gate", True) else 1
        q_dim = config.num_attention_heads * config.head_dim * q_mult  # 24 * 256 * 2 = 12288
        kv_dim = config.num_key_value_heads * config.head_dim          # 4 * 256 = 1024

        qkv_slices = []
        pq = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.self_attn.q_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
        ))
        if pq is not None:
            qkv_slices.append((0, q_dim, pq[0], pq[1]))
        pk = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.self_attn.k_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
        ))
        if pk is not None:
            qkv_slices.append((q_dim, q_dim + kv_dim, pk[0], pk[1]))
        pv = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.self_attn.v_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
        ))
        if pv is not None:
            qkv_slices.append((q_dim + kv_dim, q_dim + 2 * kv_dim, pv[0], pv[1]))
        if qkv_slices:
            sa.qkv_proj = _wrap_or_update(sa.qkv_proj, qkv_slices)
            n_attached += len(qkv_slices)

        po = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.self_attn.o_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
        ))
        if po is not None:
            sa.o_proj = _wrap_or_update(sa.o_proj, [(0, config.hidden_size, po[0], po[1])])
            n_attached += 1

    # MLP: gate_up_proj layout is [gate (0:I), up (I:2*I)]
    inter = config.intermediate_size
    pu = _to_dev(fold_lora_pair(
        tensors, f"{key_prefix}.mlp.up_proj",
        lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
    ))
    if pu is not None:
        layer.mlp.gate_up_proj = _wrap_or_update(
            layer.mlp.gate_up_proj, [(inter, 2 * inter, pu[0], pu[1])]
        )
        n_attached += 1

    pd = _to_dev(fold_lora_pair(
        tensors, f"{key_prefix}.mlp.down_proj",
        lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
    ))
    if pd is not None:
        layer.mlp.down_proj = _wrap_or_update(
            layer.mlp.down_proj, [(0, config.hidden_size, pd[0], pd[1])]
        )
        n_attached += 1

    return n_attached


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class LoopedQwen3_5Model(Qwen3_5Model):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError("LoopedQwen3_5Model currently requires tensor_parallel_size == 1")
        if get_pp_group().world_size != 1:
            raise ValueError("LoopedQwen3_5Model currently requires pipeline_parallel_size == 1")

        self.loop_cfg = resolve_loop_config(vllm_config)
        T = self.loop_cfg.num_passes
        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
        hidden = self.config.hidden_size

        self.loop_pass_layers = nn.ModuleList()
        self.workspace_entries = nn.ModuleList()
        self.cross_pass_mixers = nn.ModuleList()
        self.register_buffer("cd_omega_buf", torch.zeros(1, dtype=torch.float32), persistent=False)

        if T > 1:
            # Build virtual extra-pass layers one-by-one and immediately share
            # base weights by reference so transient peak memory stays < 1 GB.
            for p in range(1, T):
                pass_tag = chr(ord("a") + p)  # avoid digits before `.layers.{lid}` so extract_layer_index returns lid
                pass_layers = nn.ModuleList()
                pass_mixers = nn.ModuleList()
                for i in range(ce - cs):
                    lid = cs + i
                    extra_prefix = f"{prefix}.loop_pass_{pass_tag}.layers.{lid}"
                    extra_layer = Qwen3_5DecoderLayer(
                        vllm_config,
                        layer_type=self.config.layer_types[lid],
                        prefix=extra_prefix,
                    )
                    _share_layer_base_modules(extra_layer, self.layers[lid])
                    pass_layers.append(extra_layer)
                    pass_mixers.append(PreFoldedCrossPassMixer(hidden, self.loop_cfg.mixer_rank))
                self.loop_pass_layers.append(pass_layers)
                self.workspace_entries.append(
                    PreFoldedWorkspaceEntry(hidden, self.loop_cfg.entry_rank)
                )
                self.cross_pass_mixers.append(pass_mixers)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        self._loop_adapters_loaded = False

    def load_loop_adapters(self, ckpt_override: Optional[str] = None) -> None:
        """Load `ckpt_*.safetensors` and pre-fold all pass gates & LoRAs in-place."""
        if self.loop_cfg.num_passes <= 1:
            return
        if self._loop_adapters_loaded and ckpt_override is None:
            return
        ckpt_path = (
            resolve_adapter_checkpoint(ckpt_override)
            if ckpt_override is not None
            else self.loop_cfg.ckpt_path
        )
        if ckpt_override is not None:
            self.loop_cfg.ckpt_path = ckpt_path
        if not ckpt_path:
            logger.warning(
                "LoopedQwen3_5Model running with num_passes=%d but no VLLM_LOOPED_CKPT set; "
                "all adapters remain zero-initialized (exact T=1 identity).",
                self.loop_cfg.num_passes,
            )
            self._loop_adapters_loaded = True
            return

        tensors = st_torch.load_file(ckpt_path, device="cpu")
        T = self.loop_cfg.num_passes
        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
        dev = self.embed_tokens.weight.device
        dtype = self.embed_tokens.weight.dtype
        total_loras = 0

        for p in range(1, T):
            p_idx = p - 1
            rem_idx = T - 1 - p
            we = self.workspace_entries[p - 1]
            if next(we.buffers()).is_meta:
                we.to_empty(device=dev)
            else:
                we.to(dev)
            we.load_from_ckpt(
                tensors,
                p_idx=p_idx,
                rem_idx=rem_idx,
                per_pass=self.loop_cfg.per_pass_conditioning,
            )
            for i in range(ce - cs):
                mx = self.cross_pass_mixers[p - 1][i]
                if next(mx.buffers()).is_meta:
                    mx.to_empty(device=dev)
                else:
                    mx.to(dev)
                mx.load_from_ckpt(
                    tensors,
                    step_idx=i,
                    p_idx=p_idx,
                    rem_idx=rem_idx,
                    per_pass=self.loop_cfg.per_pass_conditioning,
                )
                n_l = _attach_layer_loras(
                    self.loop_pass_layers[p - 1][i],
                    tensors,
                    key_prefix=f"core_steps.{i}.layer",
                    lora_alpha=self.loop_cfg.lora_alpha,
                    p_idx=p_idx,
                    rem_idx=rem_idx,
                    per_pass=self.loop_cfg.per_pass_conditioning,
                    fp32_eval=self.loop_cfg.fp32_lora_eval,
                    dtype=dtype,
                    device=dev,
                    config=self.config,
                )
                total_loras += n_l

        # Attach coda LoRAs on layers ce .. ce + coda_lora_layers - 1 when T > 1
        n_coda_lora = min(self.loop_cfg.coda_lora_layers, len(self.layers) - ce)
        for j in range(n_coda_lora):
            n_l = _attach_layer_loras(
                self.layers[ce + j],
                tensors,
                key_prefix=f"coda.{j}",
                lora_alpha=self.loop_cfg.lora_alpha,
                p_idx=None,
                rem_idx=None,
                per_pass=False,
                fp32_eval=self.loop_cfg.fp32_lora_eval,
                dtype=dtype,
                device=dev,
                config=self.config,
            )
            total_loras += n_l

        if self.cd_omega_buf.is_meta:
            self.cd_omega_buf = torch.zeros(1, dtype=torch.float32, device=dev)
        elif self.cd_omega_buf.device != dev:
            self.cd_omega_buf = self.cd_omega_buf.to(device=dev, dtype=torch.float32)
        if ckpt_override is None:
            self.cd_omega_buf.fill_(float(self.loop_cfg.loop_cd_omega))

        self._loop_adapters_loaded = True
        logger.info(
            "Loaded LoopedQwen3.8 adapters from %s (T=%d, %d pre-folded LoRA hooks, cd_omega=%.3f, cd_ref=%s, cd_rms=%s)",
            ckpt_path,
            T,
            total_loras,
            float(self.cd_omega_buf.item()),
            self.loop_cfg.loop_cd_ref,
            self.loop_cfg.loop_cd_rms_match,
        )
        if float(self.cd_omega_buf.item()) != 0.0:
            print(
                f"[LoopCD] Active at L{ce}: T={T}, omega={float(self.cd_omega_buf.item())}, "
                f"ref={self.loop_cfg.loop_cd_ref}, rms_match={self.loop_cfg.loop_cd_rms_match}",
                flush=True,
            )

    @torch.no_grad()
    def set_loop_cd_omega(self, omega: float) -> float:
        """Hot-swap LoopCD-Hidden `omega` in-place (`0.001s`, CUDA-Graph safe)."""
        self.loop_cfg.loop_cd_omega = float(omega)
        self.cd_omega_buf.fill_(float(omega))
        print(
            f"[LoopCD] Updated omega={float(omega):.3f} (T={self.loop_cfg.num_passes}, ref={self.loop_cfg.loop_cd_ref})",
            flush=True,
        )
        return float(omega)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        T = self.loop_cfg.num_passes
        if T <= 1:
            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)

        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_input_ids(input_ids)
        residual = None

        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end

        # 1. Frozen prelude: layers 0 .. core_start - 1
        for lid in range(0, cs):
            hidden_states, residual = self.layers[lid](
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
        anchor = hidden_states + residual

        # 2. Frozen pass-0 core: layers core_start .. core_end - 1 (no LoRA, no mixer)
        hidden_states = anchor
        residual = None
        for lid in range(cs, ce):
            hidden_states, residual = self.layers[lid](
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
        m0 = hidden_states + residual
        m_prev = m0
        m_penult = m0

        # 3. Extra core passes p = 1 .. T - 1 with per-pass KV + GDN cache & pre-folded LoRAs
        for p in range(1, T):
            m_penult = m_prev
            x = self.workspace_entries[p - 1](anchor, m_prev)
            pass_layers = self.loop_pass_layers[p - 1]
            pass_mixers = self.cross_pass_mixers[p - 1]
            for i in range(ce - cs):
                x = pass_mixers[i](x, m_prev)
                h_out, res_out = pass_layers[i](
                    positions=positions,
                    hidden_states=x,
                    residual=None,
                )
                x = h_out + res_out
            m_prev = x

        # 3b. Optional LoopCD-Hidden (arXiv:2610.02185) before Coda L40..63 (0 extra FLOPs/KV, live hot-swappable)
        m_ref = m0 if self.loop_cfg.loop_cd_ref == "first" else m_penult
        omega = self.cd_omega_buf
        mf = m_prev.float()
        rf = m_ref.float()
        h_cd = mf + omega * (mf - rf)
        if self.loop_cfg.loop_cd_rms_match:
            h_cd = rms_match(h_cd, mf, eps=1e-6)
        m_prev = torch.where(omega != 0.0, h_cd.to(m_prev.dtype), m_prev)

        # 4. Coda: layers core_end .. num_hidden_layers - 1 (with coda LoRAs on first 12 layers)
        hidden_states = m_prev
        residual = None
        for lid in range(ce, len(self.layers)):
            hidden_states, residual = self.layers[lid](
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )

        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class LoopedQwen3_5ForCausalLM(Qwen3_5ForCausalLMBase):
    """Text-only Looped Qwen3.8-27B for vLLM.

    Automatically strips `model.language_model.`, `model.visual.`, and `mtp.`
    prefixes so it loads `Qwen/Qwen3.8-27B` directly without vision overhead.
    """

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.language_model.": "model.",
            "model.visual.": None,
            "visual.": None,
            "mtp.": None,
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # Build base Qwen3_5ForCausalLMBase but replace self.model with LoopedQwen3_5Model
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.scheduler_config = vllm_config.scheduler_config
        self.quant_config = vllm_config.quant_config
        self.config = config

        self.model = LoopedQwen3_5Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

        from vllm.model_executor.layers.logits_processor import LogitsProcessor
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)

        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        self.model.load_loop_adapters()
        # Wrapping coda / loop projections in `SlicedLoRALinear` shifts their parameter
        # qualnames from `...proj.weight` to `...proj.base.weight`; register the shifted
        # qualnames in `loaded` so `DefaultModelLoader.track_weights_loading` verifies cleanly.
        for name, _ in self.named_parameters():
            if name not in loaded and ".base." in name:
                orig_name = name.replace(".base.", ".")
                if orig_name in loaded:
                    loaded.add(name)
        return loaded

    def reload_loop_adapters(self, ckpt_path: str) -> str:
        """Hot-swap LoopedQwen3.8 adapter weights in-place (~0.2s, CUDA-Graph safe)."""
        self.model.load_loop_adapters(ckpt_override=ckpt_path)
        return ckpt_path

    def set_loop_cd_omega(self, omega: float) -> float:
        """Hot-swap LoopCD-Hidden `omega` in-place (~0.001s, CUDA-Graph safe)."""
        return self.model.set_loop_cd_omega(omega)


class LoopedQwen3_5ForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    """Multimodal wrapper using `LoopedQwen3_5ForCausalLM` as its language backbone.

    Note: for text-only serving & evals, prefer `LoopedQwen3_5ForCausalLM` via
    `--hf-overrides '{"architectures": ["LoopedQwen3_5ForCausalLM"]}'` to skip
    allocating the vision tower entirely.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
        from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer
        from vllm.tokenizers.registry import cached_tokenizer_from_config

        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.get_multimodal_config()

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        self.is_multimodal_pruning_enabled = (
            multimodal_config.is_multimodal_pruning_enabled()
        )
        self.video_pruning_rate = self.multimodal_config.video_pruning_rate
        self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)

        self.use_deepstack = hasattr(config.vision_config, "deepstack_visual_indexes")
        self.deepstack_num_level = (
            len(config.vision_config.deepstack_visual_indexes)
            if self.use_deepstack
            else 0
        )
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Qwen3_VisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=quant_config,
                input_norm=build_mm_input_norm(self.model_config),
                prefix=maybe_prefix(prefix, "visual"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = LoopedQwen3_5ForCausalLM(
                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )
