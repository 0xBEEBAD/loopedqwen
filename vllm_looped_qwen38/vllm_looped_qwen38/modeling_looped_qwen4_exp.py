"""vLLM model implementation for Looped Qwen3.8-Flash-Next (`LoopedQwen4ExpForCausalLM`
and `LoopedQwen4ExpForConditionalGeneration`).

Key invariants for `qwen4_exp` (48 layers, `hc_count=4`, 512-expert MoE, QSA + PLE):
  * **Zero 512-expert duplication & zero transient OOM:** Extra-pass `Qwen4ExpDecoderLayer`
    shells are constructed one layer at a time with immediate sharing of `mlp.experts`,
    `mlp.shared_expert_gate`, `attn_hyper_connection`, and `mlp_hyper_connection`,
    keeping `mlp` and `mlp.shared_expert` shells distinct for pass-specific LoRAs.
  * **Per-pass QSA + QSAIndexer + GDN cache isolation:** Every extra-pass QSA layer
    allocates its own `Attention(prefix=...)` AND its own `QSAIndexer(prefix=...)`
    (sharing only stateless `index_qk_proj`, `q_layernorm`, `k_layernorm`, `rotary_emb`),
    preventing pass `p >= 1` from overwriting pass `0`'s sparse-indexer cache in
    `forward_context`.
  * **PLE prelude enforcement & 4-stream HC recurrence:** Asserts all `ple_layer_ids`
    live inside `prelude` (`0..core_start-1`), tiles `embed_input_ids` / spliced
    multimodal embeddings `4x` before L0, applies ratio-preserving `LoopCD-Hidden`
    before Coda, and collapses via `self.hyper_connection_mixer` after L47.
"""
from __future__ import annotations

import gc
import inspect
from collections.abc import Iterable
from typing import Any, Optional

import safetensors.torch as st_torch
import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper, maybe_prefix
from vllm.sequence import IntermediateTensors

from .layers import (
    HCPreFoldedCrossPassMixer,
    HCPreFoldedWorkspaceEntry,
    SlicedLoRALinear,
    fold_lora_pair,
    rms_match,
)
from .modeling_looped_qwen3_5 import LoopedRuntimeConfig, resolve_loop_config

logger = init_logger(__name__)


def _resolve_flash_loop_config(vllm_config: VllmConfig) -> LoopedRuntimeConfig:
    return resolve_loop_config(
        vllm_config,
        default_core_start=16,
        default_core_end=32,
        default_coda_lora_layers=8,
    )


def _share_qwen4_layer_base_modules(dst_layer: nn.Module, src_layer: nn.Module) -> None:
    """Share all frozen weight-bearing submodules from `src_layer` into `dst_layer`
    while preserving distinct stateful cache owners (`linear_attn`, `self_attn.attn`,
    and `self_attn.indexer`) and distinct `mlp` / `shared_expert` shells for LoRA.
    """
    dst_layer.attn_hyper_connection = src_layer.attn_hyper_connection
    dst_layer.mlp_hyper_connection = src_layer.mlp_hyper_connection

    # MoE: share 512 routed experts + shared_expert_gate; keep `mlp` and `shared_expert`
    # shells distinct so pass-specific `mlp.gate` and `shared_expert.*` LoRAs don't alias.
    if hasattr(src_layer.mlp, "experts"):
        dst_layer.mlp.experts = src_layer.mlp.experts
    if hasattr(src_layer.mlp, "gate"):
        dst_layer.mlp.gate = src_layer.mlp.gate
    if hasattr(src_layer.mlp, "shared_expert_gate"):
        dst_layer.mlp.shared_expert_gate = src_layer.mlp.shared_expert_gate
    if hasattr(src_layer.mlp, "shared_expert") and hasattr(dst_layer.mlp, "shared_expert"):
        dst_se = dst_layer.mlp.shared_expert
        src_se = src_layer.mlp.shared_expert
        for attr in ("gate_up_proj", "gate_proj", "up_proj", "down_proj"):
            if hasattr(src_se, attr):
                setattr(dst_se, attr, getattr(src_se, attr))

    if getattr(src_layer, "layer_type", "") == "linear_attention" or hasattr(src_layer, "linear_attn"):
        dst_la = dst_layer.linear_attn
        src_la = src_layer.linear_attn
        for attr in (
            "in_proj_qkvz",
            "in_proj_ba",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_b",
            "in_proj_a",
            "out_proj",
            "conv1d",
            "A_log",
            "dt_bias",
            "norm",
        ):
            if hasattr(src_la, attr):
                setattr(dst_la, attr, getattr(src_la, attr))
    else:
        dst_sa = dst_layer.self_attn
        src_sa = src_layer.self_attn
        for attr in ("qkv_proj", "q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm", "rotary_emb"):
            if hasattr(src_sa, attr):
                setattr(dst_sa, attr, getattr(src_sa, attr))
        # CRITICAL: Keep `dst_sa.indexer` as its own distinct QSAIndexer instance
        # (owning its own `prefix` in vLLM's forward_context) and share ONLY its weights!
        if hasattr(src_sa, "indexer") and src_sa.indexer is not None and hasattr(dst_sa, "indexer") and dst_sa.indexer is not None:
            for i_attr in ("index_qk_proj", "q_layernorm", "k_layernorm", "rotary_emb"):
                if hasattr(src_sa.indexer, i_attr):
                    setattr(dst_sa.indexer, i_attr, getattr(src_sa.indexer, i_attr))


def _attach_qwen4_layer_loras(
    layer: nn.Module,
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
    config: Any,
) -> int:
    n_attached = 0

    def _to_dev(pair):
        return (pair[0].to(device=device), pair[1].to(device=device)) if pair is not None else None

    def _wrap_or_update(mod: nn.Module, slices) -> nn.Module:
        if isinstance(mod, SlicedLoRALinear):
            mod.update_slices_(slices)
            return mod
        return SlicedLoRALinear(mod, slices, fp32_eval=fp32_eval)

    hidden = int(config.hidden_size)
    if getattr(layer, "layer_type", "") == "linear_attention" or hasattr(layer, "linear_attn"):
        la = layer.linear_attn
        key_dim = int(config.linear_num_key_heads) * int(config.linear_key_head_dim)
        val_dim = int(config.linear_num_value_heads) * int(config.linear_value_head_dim)
        qkv_dim = 2 * key_dim + val_dim
        num_v = int(config.linear_num_value_heads)

        pqkv = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.linear_attn.in_proj_qkv",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
        ))
        pz = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.linear_attn.in_proj_z",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
        ))
        if hasattr(la, "in_proj_qkvz"):
            qkvz_slices = []
            if pqkv is not None:
                qkvz_slices.append((0, qkv_dim, pqkv[0], pqkv[1]))
            if pz is not None:
                qkvz_slices.append((qkv_dim, qkv_dim + val_dim, pz[0], pz[1]))
            if qkvz_slices:
                la.in_proj_qkvz = _wrap_or_update(la.in_proj_qkvz, qkvz_slices)
                n_attached += len(qkvz_slices)
        else:
            if pqkv is not None and hasattr(la, "in_proj_qkv"):
                la.in_proj_qkv = _wrap_or_update(la.in_proj_qkv, [(0, qkv_dim, pqkv[0], pqkv[1])])
                n_attached += 1
            if pz is not None and hasattr(la, "in_proj_z"):
                la.in_proj_z = _wrap_or_update(la.in_proj_z, [(0, val_dim, pz[0], pz[1])])
                n_attached += 1

        pb = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.linear_attn.in_proj_b",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
        ))
        pa = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.linear_attn.in_proj_a",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
        ))
        if hasattr(la, "in_proj_ba"):
            ba_slices = []
            if pb is not None:
                ba_slices.append((0, num_v, pb[0], pb[1]))
            if pa is not None:
                ba_slices.append((num_v, 2 * num_v, pa[0], pa[1]))
            if ba_slices:
                la.in_proj_ba = _wrap_or_update(la.in_proj_ba, ba_slices)
                n_attached += len(ba_slices)
        else:
            if pb is not None and hasattr(la, "in_proj_b"):
                la.in_proj_b = _wrap_or_update(la.in_proj_b, [(0, num_v, pb[0], pb[1])])
                n_attached += 1
            if pa is not None and hasattr(la, "in_proj_a"):
                la.in_proj_a = _wrap_or_update(la.in_proj_a, [(0, num_v, pa[0], pa[1])])
                n_attached += 1

        po = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.linear_attn.out_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
        ))
        if po is not None:
            la.out_proj = _wrap_or_update(la.out_proj, [(0, hidden, po[0], po[1])])
            n_attached += 1
    else:
        sa = layer.self_attn
        q_dim = int(config.num_attention_heads) * int(config.head_dim) * 2
        kv_dim = int(config.num_key_value_heads) * int(config.head_dim)
        pq = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.self_attn.q_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
        ))
        pk = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.self_attn.k_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
        ))
        pv = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.self_attn.v_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
        ))
        if hasattr(sa, "qkv_proj"):
            qkv_slices = []
            if pq is not None:
                qkv_slices.append((0, q_dim, pq[0], pq[1]))
            if pk is not None:
                qkv_slices.append((q_dim, q_dim + kv_dim, pk[0], pk[1]))
            if pv is not None:
                qkv_slices.append((q_dim + kv_dim, q_dim + 2 * kv_dim, pv[0], pv[1]))
            if qkv_slices:
                sa.qkv_proj = _wrap_or_update(sa.qkv_proj, qkv_slices)
                n_attached += len(qkv_slices)
        else:
            if pq is not None and hasattr(sa, "q_proj"):
                sa.q_proj = _wrap_or_update(sa.q_proj, [(0, q_dim, pq[0], pq[1])])
                n_attached += 1
            if pk is not None and hasattr(sa, "k_proj"):
                sa.k_proj = _wrap_or_update(sa.k_proj, [(0, kv_dim, pk[0], pk[1])])
                n_attached += 1
            if pv is not None and hasattr(sa, "v_proj"):
                sa.v_proj = _wrap_or_update(sa.v_proj, [(0, kv_dim, pv[0], pv[1])])
                n_attached += 1

        po = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.self_attn.o_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
        ))
        if po is not None:
            sa.o_proj = _wrap_or_update(sa.o_proj, [(0, hidden, po[0], po[1])])
            n_attached += 1

    # MoE router + shared_expert LoRA
    mlp = layer.mlp
    pr = _to_dev(fold_lora_pair(
        tensors, f"{key_prefix}.mlp.gate",
        lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
    ))
    if pr is not None and hasattr(mlp, "gate"):
        n_exp = int(config.num_experts)
        mlp.gate = _wrap_or_update(mlp.gate, [(0, n_exp, pr[0], pr[1])])
        n_attached += 1

    if hasattr(mlp, "shared_expert"):
        se = mlp.shared_expert
        se_inter = int(config.shared_expert_intermediate_size)
        pg = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.mlp.shared_expert.gate_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
        ))
        pu = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.mlp.shared_expert.up_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
        ))
        if hasattr(se, "gate_up_proj"):
            gu_slices = []
            if pg is not None:
                gu_slices.append((0, se_inter, pg[0], pg[1]))
            if pu is not None:
                gu_slices.append((se_inter, 2 * se_inter, pu[0], pu[1]))
            if gu_slices:
                se.gate_up_proj = _wrap_or_update(se.gate_up_proj, gu_slices)
                n_attached += len(gu_slices)
        else:
            if pg is not None and hasattr(se, "gate_proj"):
                se.gate_proj = _wrap_or_update(se.gate_proj, [(0, se_inter, pg[0], pg[1])])
                n_attached += 1
            if pu is not None and hasattr(se, "up_proj"):
                se.up_proj = _wrap_or_update(se.up_proj, [(0, se_inter, pu[0], pu[1])])
                n_attached += 1

        pd = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.mlp.shared_expert.down_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype,
        ))
        if pd is not None and hasattr(se, "down_proj"):
            se.down_proj = _wrap_or_update(se.down_proj, [(0, hidden, pd[0], pd[1])])
            n_attached += 1

    return n_attached


def build_qwen4_exp_classes():
    """Dynamically bind onto `vllm.model_executor.models.qwen4_exp` when present."""
    from vllm.model_executor.models import qwen4_exp as vq4

    Qwen4ExpModel = vq4.Qwen4ExpModel
    Qwen4ExpDecoderLayer = vq4.Qwen4ExpDecoderLayer
    Qwen4ExpForCausalLMBase = (
        getattr(vq4, "Qwen4ExpForCausalLM", None)
        or getattr(vq4, "Qwen4ExpForCausalLMBase", None)
    )
    if Qwen4ExpForCausalLMBase is None:
        raise ImportError(
            "vllm.model_executor.models.qwen4_exp lacks Qwen4ExpForCausalLM / Qwen4ExpForCausalLMBase"
        )
    Qwen4ExpForConditionalGenerationBase = vq4.Qwen4ExpForConditionalGeneration

    @support_torch_compile(
        dynamic_arg_dims={
            "input_ids": 0,
            "positions": -1,
            "intermediate_tensors": 0,
            "inputs_embeds": 0,
        }
    )
    class LoopedQwen4ExpModel(Qwen4ExpModel):
        def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            if get_tensor_model_parallel_world_size() != 1:
                raise ValueError("LoopedQwen4ExpModel currently requires tensor_parallel_size == 1")
            if get_pp_group().world_size != 1:
                raise ValueError("LoopedQwen4ExpModel currently requires pipeline_parallel_size == 1")

            self.loop_cfg = _resolve_flash_loop_config(vllm_config)
            T = self.loop_cfg.num_passes
            cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
            ple_ids = list(getattr(self.config, "ple_layer_ids", None) or [])
            for pid in ple_ids:
                if (int(pid) - 1) < 0 or (int(pid) - 1) >= cs:
                    raise ValueError(
                        f"PLE layer {pid} (0-indexed {int(pid)-1}) must precede core_start={cs}"
                    )

            hidden = int(self.config.hidden_size)
            hc_count = int(getattr(self.config, "hc_count", 4))
            hc_hidden = hidden * hc_count
            eps = float(getattr(self.config, "rms_norm_eps", 1e-6))

            self.loop_pass_layers = nn.ModuleList()
            self.workspace_entries = nn.ModuleList()
            self.cross_pass_mixers = nn.ModuleList()
            self.residual_gates = nn.ModuleList()
            self.register_buffer("cd_omega_buf", torch.zeros(1, dtype=torch.float32), persistent=False)

            layer_sig = inspect.signature(Qwen4ExpDecoderLayer.__init__)
            if T > 1:
                for p in range(1, T):
                    pass_tag = chr(ord("a") + p)
                    pass_layers = nn.ModuleList()
                    pass_mixers = nn.ModuleList()
                    for i in range(ce - cs):
                        lid = cs + i
                        extra_prefix = f"{prefix}.loop_pass_{pass_tag}.layers.{lid}"
                        kwargs: dict[str, Any] = {"prefix": extra_prefix}
                        if "vllm_config" in layer_sig.parameters:
                            kwargs["vllm_config"] = vllm_config
                        if "config" in layer_sig.parameters:
                            kwargs["config"] = self.config
                        if "layer_idx" in layer_sig.parameters:
                            kwargs["layer_idx"] = lid
                        if "layer_type" in layer_sig.parameters:
                            kwargs["layer_type"] = self.config.layer_types[lid]
                        extra_layer = Qwen4ExpDecoderLayer(**kwargs)
                        _share_qwen4_layer_base_modules(extra_layer, self.layers[lid])
                        pass_layers.append(extra_layer)
                        pass_mixers.append(
                            HCPreFoldedCrossPassMixer(hidden, hc_count, self.loop_cfg.mixer_rank, eps=eps)
                        )
                        gc.collect()
                    self.loop_pass_layers.append(pass_layers)
                    if self.loop_cfg.mode == "gated_workspace":
                        self.workspace_entries.append(
                            HCPreFoldedWorkspaceEntry(hidden, hc_count, self.loop_cfg.entry_rank, eps=eps)
                        )
                    elif self.loop_cfg.mode == "residual_refine":
                        gate_mod = nn.Module()
                        gate_mod.register_buffer("gate", torch.zeros(hc_hidden, dtype=torch.float32))
                        self.residual_gates.append(gate_mod)
                    self.cross_pass_mixers.append(pass_mixers)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            self._loop_adapters_loaded = False
            self._layer_fwd_params = set(inspect.signature(self.layers[0].forward).parameters)

        def _call_layer(
            self,
            layer: nn.Module,
            hidden_states: torch.Tensor,
            positions: torch.Tensor,
            ple_toks: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            kw: dict[str, Any] = {
                "positions": positions,
                "hidden_states": hidden_states,
            }
            if "ple_input_ids" in self._layer_fwd_params:
                kw["ple_input_ids"] = ple_toks
            elif "input_ids" in self._layer_fwd_params:
                kw["input_ids"] = ple_toks
            out = layer(**kw)
            if isinstance(out, tuple):
                if len(out) == 2 and out[1] is not None and isinstance(out[1], torch.Tensor):
                    return out[0] + out[1]
                return out[0]
            return out

        def load_loop_adapters(self, ckpt_override: Optional[str] = None) -> None:
            if self.loop_cfg.num_passes <= 1:
                return
            if self._loop_adapters_loaded and ckpt_override is None:
                return
            ckpt_path = ckpt_override or self.loop_cfg.ckpt_path
            if ckpt_override:
                self.loop_cfg.ckpt_path = ckpt_override
            if not ckpt_path:
                logger.warning(
                    "LoopedQwen4ExpModel running with num_passes=%d and no VLLM_LOOPED_CKPT; "
                    "adapters remain zero-initialized (exact T=1 identity).",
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
                if self.loop_cfg.mode == "gated_workspace":
                    we = self.workspace_entries[p - 1]
                    we.to_empty(device=dev) if next(we.buffers()).is_meta else we.to(dev)
                    we.load_from_ckpt(
                        tensors, p_idx=p_idx, rem_idx=rem_idx, per_pass=self.loop_cfg.per_pass_conditioning
                    )
                elif self.loop_cfg.mode == "residual_refine":
                    gm = self.residual_gates[p - 1]
                    gm.to_empty(device=dev) if next(gm.buffers()).is_meta else gm.to(dev)
                    rk = f"residual_gates.{p - 1}"
                    if rk in tensors:
                        gm.gate.copy_(tensors[rk].float())
                for i in range(ce - cs):
                    mx_mod = self.cross_pass_mixers[p - 1][i]
                    mx_mod.to_empty(device=dev) if next(mx_mod.buffers()).is_meta else mx_mod.to(dev)
                    mx_mod.load_from_ckpt(
                        tensors,
                        step_idx=i,
                        p_idx=p_idx,
                        rem_idx=rem_idx,
                        per_pass=self.loop_cfg.per_pass_conditioning,
                    )
                    total_loras += _attach_qwen4_layer_loras(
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

            n_coda = min(self.loop_cfg.coda_lora_layers, len(self.layers) - ce)
            for j in range(n_coda):
                total_loras += _attach_qwen4_layer_loras(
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

            if self.cd_omega_buf.is_meta:
                self.cd_omega_buf = torch.zeros(1, dtype=torch.float32, device=dev)
            elif self.cd_omega_buf.device != dev:
                self.cd_omega_buf = self.cd_omega_buf.to(device=dev, dtype=torch.float32)
            if ckpt_override is None:
                self.cd_omega_buf.fill_(float(self.loop_cfg.loop_cd_omega))
            self._loop_adapters_loaded = True
            logger.info(
                "Loaded LoopedQwen3.8-Flash-Next adapters from %s (T=%d, mode=%s, %d LoRA hooks, cd_omega=%.3f)",
                ckpt_path,
                T,
                self.loop_cfg.mode,
                total_loras,
                float(self.cd_omega_buf.item()),
            )

        @torch.no_grad()
        def set_loop_cd_omega(self, omega: float) -> float:
            self.loop_cfg.loop_cd_omega = float(omega)
            self.cd_omega_buf.fill_(float(omega))
            return float(omega)

        def forward(
            self,
            input_ids: torch.Tensor | None,
            positions: torch.Tensor,
            intermediate_tensors: IntermediateTensors | None = None,
            inputs_embeds: torch.Tensor | None = None,
            ple_input_ids: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> torch.Tensor | IntermediateTensors:
            T = self.loop_cfg.num_passes
            if T <= 1:
                fwd_kw: dict[str, Any] = {}
                if ple_input_ids is not None and "ple_input_ids" in inspect.signature(super().forward).parameters:
                    fwd_kw["ple_input_ids"] = ple_input_ids
                return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds, **fwd_kw)

            ple_toks = ple_input_ids if ple_input_ids is not None else input_ids
            if ple_toks is None and inputs_embeds is not None and hasattr(self, "reverse_embedding"):
                ple_toks = self.reverse_embedding(inputs_embeds)

            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)

            # Tile 4x AFTER embed / multimodal feature splice into 4 Hyper-Connection streams
            hc_count = int(getattr(self.config, "hc_count", 4))
            if hidden_states.shape[-1] == int(self.config.hidden_size):
                hidden_states = hidden_states.repeat(*([1] * (hidden_states.ndim - 1)), hc_count)

            cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end

            for lid in range(0, cs):
                hidden_states = self._call_layer(self.layers[lid], hidden_states, positions, ple_toks)
            anchor = hidden_states

            hidden_states = anchor
            for lid in range(cs, ce):
                hidden_states = self._call_layer(self.layers[lid], hidden_states, positions, None)
            m0 = hidden_states
            m_prev = m0
            m_penult = m0

            mode = self.loop_cfg.mode
            for p in range(1, T):
                m_penult = m_prev
                if mode == "gated_workspace":
                    x = self.workspace_entries[p - 1](anchor, m_prev)
                elif mode == "anchor_reset":
                    x = anchor
                else:
                    x = m_prev
                pass_layers = self.loop_pass_layers[p - 1]
                pass_mixers = self.cross_pass_mixers[p - 1]
                for i in range(ce - cs):
                    x = pass_mixers[i](x, m_prev)
                    x = self._call_layer(pass_layers[i], x, positions, None)
                if mode == "residual_refine":
                    g = self.residual_gates[p - 1].gate
                    xf = m_prev.float()
                    x = (xf + g * (x.float() - xf)).to(x.dtype)
                m_prev = x

            # Global ratio-preserving LoopCD-Hidden across all 4 Hyper-Connection streams
            m_ref = m0 if self.loop_cfg.loop_cd_ref == "first" else m_penult
            omega = self.cd_omega_buf
            mf = m_prev.float()
            rf = m_ref.float()
            h_cd = mf + omega * (mf - rf)
            if self.loop_cfg.loop_cd_rms_match:
                h_cd = rms_match(h_cd, mf, eps=1e-6)
            m_prev = torch.where(omega != 0.0, h_cd.to(m_prev.dtype), m_prev)

            hidden_states = m_prev
            for lid in range(ce, len(self.layers)):
                hidden_states = self._call_layer(self.layers[lid], hidden_states, positions, None)

            return self.hyper_connection_mixer(hidden_states)

    class LoopedQwen4ExpForCausalLM(Qwen4ExpForCausalLMBase):
        hf_to_vllm_mapper = WeightsMapper(
            orig_to_new_prefix={
                "model.language_model.": "model.",
                "model.visual.": None,
                "visual.": None,
                "mtp.": None,
            },
        )

        def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
            # Initialize nn.Module directly (never super().__init__) so Qwen4ExpModel
            # is instantiated ONCE with zero duplicate prefix registrations or 2x VRAM!
            nn.Module.__init__(self)
            config = vllm_config.model_config.hf_text_config
            self.vllm_config = vllm_config
            self.model_config = vllm_config.model_config
            self.scheduler_config = getattr(vllm_config, "scheduler_config", None)
            self.quant_config = getattr(vllm_config, "quant_config", None)
            self.config = config

            self.model = LoopedQwen4ExpModel(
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
            if getattr(config, "tie_word_embeddings", False):
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)

            self.logits_processor = LogitsProcessor(config.vocab_size)
            self.make_empty_intermediate_tensors = getattr(
                self.model, "make_empty_intermediate_tensors", lambda *a, **kw: {}
            )

        def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
            loader = AutoWeightsLoader(self)
            loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
            self.model.load_loop_adapters()
            for name, _ in self.named_parameters():
                if name not in loaded and ".base." in name:
                    orig_name = name.replace(".base.", ".")
                    if orig_name in loaded:
                        loaded.add(name)
            return loaded

        def reload_loop_adapters(self, ckpt_path: str) -> str:
            self.model.load_loop_adapters(ckpt_override=ckpt_path)
            return ckpt_path

        def set_loop_cd_omega(self, omega: float) -> float:
            return self.model.set_loop_cd_omega(omega)

    class LoopedQwen4ExpForConditionalGeneration(Qwen4ExpForConditionalGenerationBase):
        def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
            # Swap vq4's language-model symbol during super().__init__ so the VLM
            # base builds its vision tower + LoopedQwen4ExpForCausalLM ONCE with
            # zero duplicate static_forward_context layer prefixes!
            had_causal = hasattr(vq4, "Qwen4ExpForCausalLM")
            orig_causal = getattr(vq4, "Qwen4ExpForCausalLM", None)
            orig_model = vq4.Qwen4ExpModel
            vq4.Qwen4ExpForCausalLM = LoopedQwen4ExpForCausalLM
            vq4.Qwen4ExpModel = LoopedQwen4ExpModel
            try:
                super().__init__(vllm_config=vllm_config, prefix=prefix)
            finally:
                vq4.Qwen4ExpModel = orig_model
                if had_causal:
                    vq4.Qwen4ExpForCausalLM = orig_causal
                elif hasattr(vq4, "Qwen4ExpForCausalLM"):
                    delattr(vq4, "Qwen4ExpForCausalLM")

            if not isinstance(getattr(self, "language_model", None), LoopedQwen4ExpForCausalLM):
                with self._mark_language_model(vllm_config):
                    self.language_model = LoopedQwen4ExpForCausalLM(
                        vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
                    )
            self.make_empty_intermediate_tensors = (
                self.language_model.make_empty_intermediate_tensors
            )

        def reload_loop_adapters(self, ckpt_path: str) -> str:
            return self.language_model.reload_loop_adapters(ckpt_path)

        def set_loop_cd_omega(self, omega: float) -> float:
            return self.language_model.set_loop_cd_omega(omega)

    return (
        LoopedQwen4ExpModel,
        LoopedQwen4ExpForCausalLM,
        LoopedQwen4ExpForConditionalGeneration,
    )


def __getattr__(name: str):
    if name in (
        "LoopedQwen4ExpModel",
        "LoopedQwen4ExpForCausalLM",
        "LoopedQwen4ExpForConditionalGeneration",
    ):
        m_cls, c_cls, cg_cls = build_qwen4_exp_classes()
        globals()["LoopedQwen4ExpModel"] = m_cls
        globals()["LoopedQwen4ExpForCausalLM"] = c_cls
        globals()["LoopedQwen4ExpForConditionalGeneration"] = cg_cls
        return globals()[name]
    raise AttributeError(name)
