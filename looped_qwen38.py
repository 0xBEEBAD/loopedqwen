"""Looped Qwen3.8-27B: hybrid-safe variable-depth wrapper around the frozen
8-bit MLX checkpoint.

Structure (default, 64 layers = 16 macro-blocks of 4):

    prelude  layers  0..23   (6 macro-blocks, run once, frozen)
    core     layers 24..39   (4 macro-blocks, run T times)
    coda     layers 40..63   (6 macro-blocks, run once, frozen + optional LoRA)

Every pass through the core gets its own cache slots (ArraysCache for the
Gated DeltaNet layers, KVCache for the Gated Full Attention layers), so a
recurrent state is never shared between passes.

Identity at init: pass 0 is the stock core.  Passes p >= 1 re-enter from the
prelude anchor and add a zero-initialised FP32 low-rank message from the
previous pass (`gamma = 0`, `kappa = 1`) plus B=0 LoRA deltas.  Therefore
T=1/2/3 produce bit-identical logits before training.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.utils import checkpoint as checkpoint_module
from mlx.utils import tree_flatten

from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import ArraysCache, KVCache


@dataclass
class LoopConfig:
    core_start: int = 24
    core_end: int = 40
    num_passes: int = 2
    mode: str = "anchor_reset"  # or "residual_refine"
    mixer_rank: int = 64
    lora_rank: int = 16
    coda_lora_rank: int = 8
    coda_lora_layers: int = 8
    deep_supervision: bool = True
    grad_checkpoint: bool = True
    max_passes: int = 8

    def __post_init__(self):
        if self.core_start % 4 or self.core_end % 4:
            raise ValueError("core_start/core_end must be multiples of 4")
        if not (0 < self.core_start < self.core_end < 64):
            raise ValueError("require 0 < core_start < core_end < 64")
        if self.num_passes < 1:
            raise ValueError("num_passes must be >= 1")
        if self.mode not in ("anchor_reset", "residual_refine"):
            raise ValueError(f"unknown mode {self.mode!r}")
        if self.num_passes > self.max_passes:
            raise ValueError("num_passes exceeds max_passes")


class LoRALinear(nn.Module):
    """Frozen (possibly quantized) linear + FP32 rank-r delta, B = 0 init."""

    def __init__(self, base: nn.Module, in_dims: int, out_dims: int, rank: int):
        super().__init__()
        self.base = base
        self.rank = rank
        self.lora_a = (
            mx.random.normal((rank, in_dims)) * (1.0 / math.sqrt(in_dims))
        ).astype(mx.float32)
        self.lora_b = mx.zeros((out_dims, rank), dtype=mx.float32)
        self._active = True

    def set_active(self, active: bool):
        self._active = active

    def __call__(self, x: mx.array) -> mx.array:
        y = self.base(x)
        if self._active and self.rank > 0:
            delta = (x.astype(mx.float32) @ self.lora_a.T) @ self.lora_b.T
            y = y + delta.astype(y.dtype)
        return y


class CrossPassMixer(nn.Module):
    """Zero-initialised FP32 low-rank message from pass p-1.

        u = RMSNorm(m_prev); delta = B (A u)
        x' = x + (kappa - 1) * x + gamma * delta
    """

    def __init__(self, hidden: int, rank: int):
        super().__init__()
        self.norm = nn.RMSNorm(hidden)
        self.mix_a = (
            mx.random.normal((rank, hidden)) * (1.0 / math.sqrt(hidden))
        ).astype(mx.float32)
        # Small non-zero B, gamma = 0: output is exactly x at init (identity),
        # but d(loss)/d(gamma) = dL/dout . B(Au) != 0, so the gate can open.
        self.mix_b = (
            mx.random.normal((hidden, rank)) * 1e-3
        ).astype(mx.float32)
        self.gamma = mx.zeros((hidden,), dtype=mx.float32)
        self.kappa = mx.ones((hidden,), dtype=mx.float32)

    def __call__(self, x: mx.array, m_prev: mx.array) -> mx.array:
        u = self.norm(m_prev.astype(mx.float32))
        delta = (u @ self.mix_a.T) @ self.mix_b.T
        xf = x.astype(mx.float32)
        out = xf + (self.kappa - 1.0) * xf + self.gamma * delta
        return out.astype(x.dtype)


class CoreStep(nn.Module):
    """One core layer for a looped pass: mixer then frozen layer.

    Only used for passes p >= 1; pass 0 calls the raw layer so the stock
    forward is reproduced exactly and no mixer compute is wasted.
    """

    def __init__(self, layer: nn.Module, mixer: CrossPassMixer):
        super().__init__()
        self.layer = layer
        self.mixer = mixer

    def __call__(
        self, x: mx.array, m_prev: mx.array, fa_mask=None, ssm_mask=None, cache=None
    ):
        mask = ssm_mask if self.layer.is_linear else fa_mask
        return self.layer(self.mixer(x, m_prev), mask=mask, cache=cache)


class LoopedQwen38(nn.Module):
    def __init__(self, base: nn.Module, cfg: LoopConfig):
        super().__init__()
        base.freeze()
        self.cfg = cfg
        lm = base.language_model
        text = lm.model
        self.args = lm.args
        self.embed_tokens = text.embed_tokens
        self.norm = text.norm
        self.lm_head = lm.lm_head

        hidden = self.args.hidden_size
        self.prelude = list(text.layers[: cfg.core_start])
        core_layers = list(text.layers[cfg.core_start : cfg.core_end])
        self.coda = list(text.layers[cfg.core_end :])

        # Trainable modules are created after the base was frozen by the caller.
        self.ablate_adapters = False
        self.core_steps = [
            CoreStep(layer, CrossPassMixer(hidden, cfg.mixer_rank))
            for layer in core_layers
        ]
        for step in self.core_steps:
            self._wrap_layer_lora(step.layer, cfg.lora_rank)

        self._coda_lora_count = min(cfg.coda_lora_layers, len(self.coda))
        for layer in self.coda[: self._coda_lora_count]:
            self._wrap_layer_lora(layer, cfg.coda_lora_rank)

        self.residual_gates = (
            [mx.zeros((hidden,), dtype=mx.float32) for _ in range(cfg.max_passes - 1)]
            if cfg.mode == "residual_refine"
            else []
        )

    # ------------------------------------------------------------------ setup
    def _wrap_layer_lora(self, layer: nn.Module, rank: int):
        a = self.args
        hidden = a.hidden_size
        if layer.is_linear:
            mod = LoRALinear(
                layer.linear_attn.out_proj,
                a.linear_num_value_heads * a.linear_value_head_dim,
                hidden,
                rank,
            )
            layer.linear_attn.out_proj = mod
        else:
            mod = LoRALinear(
                layer.self_attn.o_proj,
                a.num_attention_heads * a.head_dim,
                hidden,
                rank,
            )
            layer.self_attn.o_proj = mod
        layer.mlp.down_proj = LoRALinear(
            layer.mlp.down_proj, a.intermediate_size, hidden, rank
        )

    @classmethod
    def from_pretrained(cls, model_path: str, cfg: LoopConfig):
        from mlx_lm import load

        base, tokenizer = load(model_path)
        base.freeze()
        return cls(base, cfg), tokenizer

    # ------------------------------------------------------------------ caches
    def _new_cache_for(self, layers) -> List[Any]:
        return [
            ArraysCache(size=2) if layer.is_linear else KVCache() for layer in layers
        ]

    def make_loop_cache(self, num_passes: Optional[int] = None) -> List[Any]:
        T = self.cfg.num_passes if num_passes is None else num_passes
        cache = self._new_cache_for(self.prelude)
        for _ in range(T):
            cache.extend(self._new_cache_for(self.core_layers))
        cache.extend(self._new_cache_for(self.coda))
        return cache

    @property
    def core_layers(self):
        return [step.layer for step in self.core_steps]

    @property
    def layers(self):
        return self.prelude + self.core_layers + self.coda

    def cache_slots(self, num_passes: Optional[int] = None) -> int:
        T = self.cfg.num_passes if num_passes is None else num_passes
        return len(self.prelude) + T * len(self.core_layers) + len(self.coda)

    def _split_cache(self, cache, T: int):
        n_pre = len(self.prelude)
        n_core = len(self.core_layers)
        n_coda = len(self.coda)
        expected = n_pre + T * n_core + n_coda
        if len(cache) != expected:
            raise ValueError(
                f"cache has {len(cache)} slots, expected {expected} "
                f"(prelude {n_pre} + {T} x core {n_core} + coda {n_coda})"
            )
        pre = cache[:n_pre]
        core = [
            cache[n_pre + p * n_core : n_pre + (p + 1) * n_core] for p in range(T)
        ]
        coda = cache[n_pre + T * n_core :]
        return pre, core, coda

    # ----------------------------------------------------------------- forward
    @staticmethod
    def _masks(h: mx.array, layers, caches):
        fa_cache = ssm_cache = None
        for layer, cache in zip(layers, caches):
            if layer.is_linear:
                if ssm_cache is None:
                    ssm_cache = cache
            elif fa_cache is None:
                fa_cache = cache
        return create_attention_mask(h, fa_cache), create_ssm_mask(h, ssm_cache)

    def _run_group(self, h: mx.array, layers, caches, ckpt: bool = False):
        fa_mask, ssm_mask = self._masks(h, layers, caches)
        for layer, cache in zip(layers, caches):
            mask = ssm_mask if layer.is_linear else fa_mask
            if ckpt:
                h = checkpoint_module(layer)(h, mask, cache)
            else:
                h = layer(h, mask=mask, cache=cache)
        return h

    def _set_core_lora_active(self, active: bool):
        for layer in self.core_layers:
            proj = (
                layer.linear_attn.out_proj if layer.is_linear else layer.self_attn.o_proj
            )
            proj.set_active(active)
            layer.mlp.down_proj.set_active(active)

    def _set_coda_lora_active(self, active: bool):
        for layer in self.coda[: self._coda_lora_count]:
            proj = (
                layer.linear_attn.out_proj if layer.is_linear else layer.self_attn.o_proj
            )
            proj.set_active(active)
            layer.mlp.down_proj.set_active(active)

    def unwrap_lora(self):
        """Restore the original frozen projections so the base model is pristine."""
        for layer in self.core_layers + self.coda[: self._coda_lora_count]:
            if layer.is_linear:
                layer.linear_attn.out_proj = layer.linear_attn.out_proj.base
            else:
                layer.self_attn.o_proj = layer.self_attn.o_proj.base
            layer.mlp.down_proj = layer.mlp.down_proj.base

    def forward(
        self,
        tokens: Optional[mx.array] = None,
        cache: Optional[List[Any]] = None,
        num_passes: Optional[int] = None,
        input_embeddings: Optional[mx.array] = None,
        deep_supervision: Optional[bool] = None,
        return_core: bool = False,
        cache_prelude: bool = False,
        decode_passes: Optional[Sequence[int]] = None,
        cut_frozen: bool = True,
        ablate_adapters: Optional[bool] = None,
    ):
        cfg = self.cfg
        ablate = self.ablate_adapters if ablate_adapters is None else ablate_adapters
        T = cfg.num_passes if num_passes is None else num_passes
        if T > cfg.max_passes:
            raise ValueError(f"T={T} > max_passes={cfg.max_passes}")
        ds = cfg.deep_supervision if deep_supervision is None else deep_supervision
        ds = bool(ds and T > 1 and cache is None)
        if cache is not None:
            pre_c, core_c, coda_c = self._split_cache(cache, T)
        else:
            pre_c = core_c = coda_c = None

        if input_embeddings is not None:
            h = input_embeddings
        else:
            h = self.embed_tokens(tokens)

        ckpt = bool(self.training and cfg.grad_checkpoint and cache is None)
        h = self._run_group(
            h, self.prelude, pre_c or [None] * len(self.prelude), ckpt=False
        )
        # The prelude is frozen: cut the graph so its activations are never
        # retained for backward.  Only d(loss)/d(core input) is unnecessary.
        if self.training and cut_frozen:
            h = mx.stop_gradient(h)
        anchor = h

        core_outs: List[mx.array] = []
        m_prev = None
        for p in range(T):
            x = anchor if (cfg.mode == "anchor_reset" or p == 0) else core_outs[-1]
            pass_caches = (
                core_c[p] if core_c is not None else [None] * len(self.core_layers)
            )
            if cfg.mode == "residual_refine":
                self._set_core_lora_active(p >= 1 and not ablate)
                out = self._run_group(
                    x, self.core_layers, pass_caches, ckpt=ckpt and p >= 1
                )
                if p >= 1:
                    g = self.residual_gates[p - 1]
                    xf = x.astype(mx.float32)
                    out = (xf + g * (out.astype(mx.float32) - xf)).astype(out.dtype)
            else:
                self._set_core_lora_active(p >= 1 and not ablate)
                if p == 0:
                    out = self._run_group(x, self.core_layers, pass_caches, ckpt=False)
                else:
                    fa_mask, ssm_mask = self._masks(x, self.core_layers, pass_caches)
                    out = x
                    for step, step_cache in zip(self.core_steps, pass_caches):
                        if ablate:
                            # Control arm: extra passes with no cross-pass
                            # message and no pass LoRA. Isolates depth from
                            # adapter shift.
                            out = step.layer(out, mask=fa_mask if not step.layer.is_linear else ssm_mask, cache=step_cache)
                            continue
                        if ckpt:
                            out = checkpoint_module(step)(
                                out, m_prev, fa_mask, ssm_mask, step_cache
                            )
                        else:
                            out = step(out, m_prev, fa_mask, ssm_mask, step_cache)
            if self.training and cut_frozen and p == 0:
                # Pass 0 is the frozen base core; downstream mixers only need
                # its value, never a gradient into it.
                out = mx.stop_gradient(out)
            core_outs.append(out)
            m_prev = out

        self._set_coda_lora_active(T > 1 and not ablate)
        if ds:
            keep = None if decode_passes is None else set(decode_passes)
            logits = [
                self._head(o, coda_c, ckpt, cut_frozen)
                if (keep is None or p in keep)
                else None
                for p, o in enumerate(core_outs)
            ]
        else:
            logits = self._head(core_outs[-1], coda_c, ckpt, cut_frozen)

        if return_core:
            return logits, core_outs
        return logits

    def _head(self, h: mx.array, coda_caches, ckpt: bool, cut_frozen: bool = True):
        caches = coda_caches if coda_caches is not None else [None] * len(self.coda)
        fa_mask, ssm_mask = self._masks(h, self.coda, caches)
        for i, (layer, cache) in enumerate(zip(self.coda, caches)):
            mask = ssm_mask if layer.is_linear else fa_mask
            if ckpt:
                # Recompute every coda layer in backward: the frozen tail's
                # activations are the dominant training-memory term.
                h = checkpoint_module(layer)(h, mask, cache)
            else:
                h = layer(h, mask=mask, cache=cache)
        return self.lm_head(self.norm(h))

    def __call__(
        self,
        tokens,
        cache=None,
        input_embeddings=None,
        deep_supervision=False,
        num_passes=None,
        return_core=False,
        decode_passes=None,
        cut_frozen=True,
        ablate_adapters=None,
    ):
        return self.forward(
            tokens,
            cache=cache,
            num_passes=num_passes,
            input_embeddings=input_embeddings,
            deep_supervision=deep_supervision,
            return_core=return_core,
            decode_passes=decode_passes,
            cut_frozen=cut_frozen,
            ablate_adapters=ablate_adapters,
        )

    # -------------------------------------------------------------- adapters
    def trainable_state(self) -> dict:
        return dict(tree_flatten(self.trainable_parameters()))

    def num_trainable_parameters(self) -> int:
        return sum(v.size for v in self.trainable_state().values())

    def save_adapters(self, path: str, extra: Optional[dict] = None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(path), self.trainable_state())
        meta = {"loop_config": asdict(self.cfg)}
        if extra:
            meta.update(extra)
        with open(path.with_suffix(".json"), "w") as f:
            json.dump(meta, f, indent=2)

    def load_adapters(self, path: str):
        weights = mx.load(str(path))
        current = self.trainable_state()
        missing = set(current) - set(weights)
        unexpected = set(weights) - set(current)
        if missing or unexpected:
            raise ValueError(
                f"adapter mismatch: missing={sorted(missing)[:5]} "
                f"unexpected={sorted(unexpected)[:5]}"
            )
        self.load_weights(list(weights.items()), strict=False)
        mx.eval(self.trainable_parameters())
