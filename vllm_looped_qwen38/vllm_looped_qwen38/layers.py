"""PyTorch/CUDA modules matching `looped_qwen38.py` mathematically bit-for-bit:
  * StandardRMSNorm (eps=1e-5, weight centered at 1.0, matching mlx.nn.RMSNorm)
  * PreFoldedWorkspaceEntry (FP32 RMS-matched anchor interpolation + entry gate)
  * PreFoldedCrossPassMixer (FP32 low-rank cross-pass message with delta_kappa)
  * SlicedLoRALinear (zero-copy wrapper around vLLM's fused QKV/GDN/MLP linears)

All `(p_idx, rem_idx)` pass gates are pre-folded once at checkpoint load time so
the hot forward path has zero dynamic indexing and is 100% compatible with
`torch.compile` and CUDA Graphs.
"""
from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple

import torch
from torch import nn


def _clamp_slot(idx: int, n_slots: int) -> int:
    cap = n_slots - 1
    env_cap = os.environ.get("VLLM_LOOPED_CLAMP_PASS_IDX", "").strip()
    if env_cap:
        cap = min(cap, int(env_cap))
    return max(0, min(int(idx), cap))


def rms_match(src: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Match per-token RMS norm of `src` to `ref` in FP32."""
    src_rms = torch.sqrt(torch.mean(src * src, dim=-1, keepdim=True) + eps)
    ref_rms = torch.sqrt(torch.mean(ref * ref, dim=-1, keepdim=True) + eps)
    return src * (ref_rms / src_rms)


def rms_per_stream(x: torch.Tensor, hc_count: int, eps: float = 1e-6) -> torch.Tensor:
    """Per-(token, stream) RMS in FP32 broadcast across each stream of width `D // hc_count`."""
    d = x.shape[-1] // hc_count
    grouped = x.reshape(*x.shape[:-1], hc_count, d)
    rms = torch.sqrt(torch.mean(grouped * grouped, dim=-1, keepdim=True) + eps)
    return rms.expand_as(grouped).reshape(x.shape)


class GroupedStandardRMSNorm(nn.Module):
    """Per-stream RMSNorm matching `qwen4_exp_mlx.GroupedRMSNorm(hc_count * hidden, hidden)`."""

    def __init__(self, dims: int, group_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dims = int(dims)
        self.group_size = int(group_size)
        self.eps = float(eps)
        self.register_buffer("weight", torch.ones(self.dims, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        grouped = x.reshape(*orig_shape[:-1], -1, self.group_size)
        normed = grouped * torch.rsqrt(torch.mean(grouped * grouped, dim=-1, keepdim=True) + self.eps)
        return normed.reshape(orig_shape) * self.weight


class HCPreFoldedWorkspaceEntry(nn.Module):
    """4-stream Hyper-Connection recurrent entry gate matching `HCWorkspaceEntry` bit-for-bit."""

    def __init__(self, hidden_size: int, hc_count: int, rank: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        hc_hidden = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), hc_hidden)
        self.norm_s = GroupedStandardRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        self.norm_a = GroupedStandardRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        self.register_buffer("entry_a_t", torch.zeros(hc_hidden * 2, eff_rank, dtype=torch.float32))
        self.register_buffer("entry_b_t", torch.zeros(eff_rank, hc_hidden, dtype=torch.float32))
        self.register_buffer("gs_eff", torch.zeros(hc_hidden, dtype=torch.float32))
        self.register_buffer("gm_eff", torch.zeros(hc_hidden, dtype=torch.float32))

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
    ) -> None:
        self.norm_s.weight.copy_(tensors["workspace_entry.norm_s.weight"].float())
        self.norm_a.weight.copy_(tensors["workspace_entry.norm_a.weight"].float())
        self.entry_a_t.copy_(tensors["workspace_entry.entry_a"].float().t().contiguous())
        self.entry_b_t.copy_(tensors["workspace_entry.entry_b"].float().t().contiguous())

        gs = tensors["workspace_entry.g_state_base"].float().clone()
        gm = tensors["workspace_entry.g_mix_base"].float().clone()
        if per_pass and "workspace_entry.g_state_pass" in tensors:
            ns = tensors["workspace_entry.g_state_pass"].shape[0]
            pi, ri = _clamp_slot(p_idx, ns), _clamp_slot(rem_idx, ns)
            gs = gs + tensors["workspace_entry.g_state_pass"][pi].float() + tensors["workspace_entry.g_state_rem"][ri].float()
            gm = gm + tensors["workspace_entry.g_mix_pass"][pi].float() + tensors["workspace_entry.g_mix_rem"][ri].float()
        self.gs_eff.copy_(torch.tanh(gs))
        self.gm_eff.copy_(gm)

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = anchor.dtype
        af = anchor.float()
        sf = s_prev.float()
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        s_hat = ns * rms_per_stream(af, self.hc_count, eps=1e-6)
        cat = torch.cat([ns, na], dim=-1)
        delta = (cat @ self.entry_a_t) @ self.entry_b_t
        out = af + self.gs_eff * (s_hat - af) + self.gm_eff * delta
        return out.to(orig_dtype)


class HCPreFoldedCrossPassMixer(nn.Module):
    """4-stream Hyper-Connection cross-pass mixer matching `HCCrossPassMixer` bit-for-bit."""

    def __init__(self, hidden_size: int, hc_count: int, rank: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        hc_hidden = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), hc_hidden)
        self.norm = GroupedStandardRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        self.register_buffer("mix_a_t", torch.zeros(hc_hidden, eff_rank, dtype=torch.float32))
        self.register_buffer("mix_b_t", torch.zeros(eff_rank, hc_hidden, dtype=torch.float32))
        self.register_buffer("g_eff", torch.zeros(hc_hidden, dtype=torch.float32))
        self.register_buffer("dk_eff", torch.zeros(hc_hidden, dtype=torch.float32))

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        step_idx: int,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
    ) -> None:
        pfx = f"core_steps.{step_idx}.mixer."
        self.norm.weight.copy_(tensors[f"{pfx}norm.weight"].float())
        self.mix_a_t.copy_(tensors[f"{pfx}mix_a"].float().t().contiguous())
        self.mix_b_t.copy_(tensors[f"{pfx}mix_b"].float().t().contiguous())

        g = tensors[f"{pfx}gamma"].float().clone()
        dk = tensors[f"{pfx}delta_kappa"].float().clone()
        if per_pass and f"{pfx}gamma_pass" in tensors:
            ns = tensors[f"{pfx}gamma_pass"].shape[0]
            pi, ri = _clamp_slot(p_idx, ns), _clamp_slot(rem_idx, ns)
            g = g + tensors[f"{pfx}gamma_pass"][pi].float() + tensors[f"{pfx}gamma_rem"][ri].float()
            dk = dk + tensors[f"{pfx}dkappa_pass"][pi].float() + tensors[f"{pfx}dkappa_rem"][ri].float()
        self.g_eff.copy_(g)
        self.dk_eff.copy_(dk)

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        u = self.norm(m_prev.float())
        delta = (u @ self.mix_a_t) @ self.mix_b_t
        xf = x.float()
        out = xf + self.dk_eff * xf + self.g_eff * delta
        return out.to(orig_dtype)


class StandardRMSNorm(nn.Module):
    """Exact match for `mlx.nn.RMSNorm(hidden, eps=1e-5)`."""

    def __init__(self, hidden: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("weight", torch.ones(hidden, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps) * self.weight


class PreFoldedWorkspaceEntry(nn.Module):
    """Anchor-grounded recurrent entry gate for a specific pass `p >= 1` of fixed `T`.

    Computes in FP32 (matching `WorkspaceEntry.__call__` in `looped_qwen38.py`):
        ns = norm_s(s_prev)
        na = norm_a(anchor)
        s_hat = rms_match(ns, anchor)
        delta = (cat([ns, na]) @ entry_a.T) @ entry_b.T
        out = anchor + tanh(g_state_eff) * (s_hat - anchor) + g_mix_eff * delta
    """

    def __init__(self, hidden: int, rank: int) -> None:
        super().__init__()
        self.norm_s = StandardRMSNorm(hidden, eps=1e-5)
        self.norm_a = StandardRMSNorm(hidden, eps=1e-5)
        self.register_buffer("entry_a_t", torch.zeros(hidden * 2, rank, dtype=torch.float32))
        self.register_buffer("entry_b_t", torch.zeros(rank, hidden, dtype=torch.float32))
        self.register_buffer("gs_eff", torch.zeros(hidden, dtype=torch.float32))
        self.register_buffer("gm_eff", torch.zeros(hidden, dtype=torch.float32))

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
    ) -> None:
        self.norm_s.weight.copy_(tensors["workspace_entry.norm_s.weight"].float())
        self.norm_a.weight.copy_(tensors["workspace_entry.norm_a.weight"].float())
        self.entry_a_t.copy_(tensors["workspace_entry.entry_a"].float().t().contiguous())
        self.entry_b_t.copy_(tensors["workspace_entry.entry_b"].float().t().contiguous())

        gs = tensors["workspace_entry.g_state_base"].float().clone()
        gm = tensors["workspace_entry.g_mix_base"].float().clone()
        if per_pass and "workspace_entry.g_state_pass" in tensors:
            ns = tensors["workspace_entry.g_state_pass"].shape[0]
            pi, ri = _clamp_slot(p_idx, ns), _clamp_slot(rem_idx, ns)
            gs = gs + tensors["workspace_entry.g_state_pass"][pi].float() + tensors["workspace_entry.g_state_rem"][ri].float()
            gm = gm + tensors["workspace_entry.g_mix_pass"][pi].float() + tensors["workspace_entry.g_mix_rem"][ri].float()
        self.gs_eff.copy_(torch.tanh(gs))
        self.gm_eff.copy_(gm)

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = anchor.dtype
        af = anchor.float()
        sf = s_prev.float()
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        s_hat = rms_match(ns, af, eps=1e-6)
        cat = torch.cat([ns, na], dim=-1)
        delta = (cat @ self.entry_a_t) @ self.entry_b_t
        out = af + self.gs_eff * (s_hat - af) + self.gm_eff * delta
        return out.to(orig_dtype)


class PreFoldedCrossPassMixer(nn.Module):
    """Low-rank cross-pass message for a specific `(pass p >= 1, core layer i)`."""

    def __init__(self, hidden: int, rank: int) -> None:
        super().__init__()
        self.norm = StandardRMSNorm(hidden, eps=1e-5)
        self.register_buffer("mix_a_t", torch.zeros(hidden, rank, dtype=torch.float32))
        self.register_buffer("mix_b_t", torch.zeros(rank, hidden, dtype=torch.float32))
        self.register_buffer("g_eff", torch.zeros(hidden, dtype=torch.float32))
        self.register_buffer("dk_eff", torch.zeros(hidden, dtype=torch.float32))

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        step_idx: int,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
    ) -> None:
        pfx = f"core_steps.{step_idx}.mixer."
        self.norm.weight.copy_(tensors[f"{pfx}norm.weight"].float())
        self.mix_a_t.copy_(tensors[f"{pfx}mix_a"].float().t().contiguous())
        self.mix_b_t.copy_(tensors[f"{pfx}mix_b"].float().t().contiguous())

        g = tensors[f"{pfx}gamma"].float().clone()
        dk = tensors[f"{pfx}delta_kappa"].float().clone()
        if per_pass and f"{pfx}gamma_pass" in tensors:
            ns = tensors[f"{pfx}gamma_pass"].shape[0]
            pi, ri = _clamp_slot(p_idx, ns), _clamp_slot(rem_idx, ns)
            g = g + tensors[f"{pfx}gamma_pass"][pi].float() + tensors[f"{pfx}gamma_rem"][ri].float()
            dk = dk + tensors[f"{pfx}dkappa_pass"][pi].float() + tensors[f"{pfx}dkappa_rem"][ri].float()
        self.g_eff.copy_(g)
        self.dk_eff.copy_(dk)

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        u = self.norm(m_prev.float())
        delta = (u @ self.mix_a_t) @ self.mix_b_t
        xf = x.float()
        out = xf + self.dk_eff * xf + self.g_eff * delta
        return out.to(orig_dtype)


class SlicedLoRALinear(nn.Module):
    """Wraps a frozen vLLM linear (`QKVParallelLinear`, `MergedColumnParallelLinear`,
    or `RowParallelLinear`) and adds one or more pre-folded BF16 low-rank LoRA
    deltas onto exact output column slices `[start:end]`.

    Proxies `quant_method` and other attributes to `self.base` so vLLM's fused
    Triton kernels (e.g. GDN gated RMSNorm) remain 100% enabled.
    """

    def __init__(
        self,
        base: nn.Module,
        slices: Sequence[Tuple[int, int, torch.Tensor, torch.Tensor]],
        *,
        fp32_eval: bool = False,
    ) -> None:
        super().__init__()
        self.base = base
        self.fp32_eval = fp32_eval
        # Tell vLLM fusion passes to pass unquantized Tensor inputs to this wrapper,
        # and intentionally omit `quant_method` so `process_weights_after_loading`
        # runs only on `self.base` (never passing this wrapper as a LinearBase).
        self.requires_unquantized_input = True
        self._ranges: List[Tuple[int, int]] = []

        for idx, (start, end, a_t, b_eff_t) in enumerate(slices):
            self._ranges.append((int(start), int(end)))
            self.register_buffer(f"a_t_{idx}", a_t.contiguous())
            self.register_buffer(f"b_t_{idx}", b_eff_t.contiguous())

        self._n_slices = len(self._ranges)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "quant_method":
                raise
            base = self._modules.get("base")
            if base is not None:
                return getattr(base, name)
            raise

    @torch.no_grad()
    def update_slices_(
        self,
        slices: Sequence[Tuple[int, int, torch.Tensor, torch.Tensor]],
    ) -> None:
        """Overwrite LoRA slice buffers in-place, preserving CUDA-Graph `data_ptr()`s."""
        assert len(slices) == self._n_slices, f"Slice count mismatch: {len(slices)} != {self._n_slices}"
        for idx, (start, end, a_t, b_eff_t) in enumerate(slices):
            assert (int(start), int(end)) == self._ranges[idx]
            getattr(self, f"a_t_{idx}").copy_(a_t)
            getattr(self, f"b_t_{idx}").copy_(b_eff_t)

    def forward(self, x: torch.Tensor):
        res = self.base(x)
        if isinstance(res, tuple):
            out, bias = res
            is_tuple = True
        else:
            out, bias = res, None
            is_tuple = False

        if self._n_slices == 0:
            return (out, bias) if is_tuple else out

        # Single full-width target (e.g. o_proj, out_proj, down_proj)
        if self._n_slices == 1 and self._ranges[0][0] == 0 and self._ranges[0][1] == out.shape[-1]:
            a_t = getattr(self, "a_t_0")
            b_t = getattr(self, "b_t_0")
            if self.fp32_eval:
                delta = ((x.float() @ a_t.float()) @ b_t.float()).to(out.dtype)
            else:
                delta = (x @ a_t.to(x.dtype)) @ b_t.to(x.dtype)
            out = out + delta
            return (out, bias) if is_tuple else out

        # Fused column-parallel target (qkv_proj, in_proj_qkvz, in_proj_ba, gate_up_proj)
        # Clone once so slice updates remain out-of-place & torch.compile / CUDA-Graph safe
        out = out.clone()
        for idx in range(self._n_slices):
            start, end = self._ranges[idx]
            a_t = getattr(self, f"a_t_{idx}")
            b_t = getattr(self, f"b_t_{idx}")
            if self.fp32_eval:
                delta = ((x.float() @ a_t.float()) @ b_t.float()).to(out.dtype)
            else:
                delta = (x @ a_t.to(x.dtype)) @ b_t.to(x.dtype)
            out[..., start:end] = out[..., start:end] + delta
        return (out, bias) if is_tuple else out


def fold_lora_pair(
    tensors: dict[str, torch.Tensor],
    key_prefix: str,
    *,
    lora_alpha: float,
    p_idx: Optional[int],
    rem_idx: Optional[int],
    per_pass: bool,
    dtype: torch.dtype = torch.bfloat16,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Load `(lora_a, lora_b)` and fold `scale * (1 + pass_delta[p] + rem_delta[r])`
    into `b_eff_t`, returning `(a_t [in, r], b_eff_t [r, out])` or `None` if absent.
    """
    ka = f"{key_prefix}.lora_a"
    kb = f"{key_prefix}.lora_b"
    if ka not in tensors or kb not in tensors:
        return None
    a = tensors[ka].float()  # (r, in)
    b = tensors[kb].float()  # (out, r)
    rank = a.shape[0]
    scale = (lora_alpha / float(rank)) if (rank > 0 and lora_alpha > 0.0) else (1.0 if rank > 0 else 0.0)

    gate = torch.ones(rank, dtype=torch.float32)
    if per_pass and p_idx is not None and rem_idx is not None:
        kp = f"{key_prefix}.pass_delta"
        kr = f"{key_prefix}.rem_delta"
        if kp in tensors and kr in tensors:
            ns = tensors[kp].shape[0]
            pi, ri = _clamp_slot(p_idx, ns), _clamp_slot(rem_idx, ns)
            gate = gate + tensors[kp][pi].float() + tensors[kr][ri].float()

    b_eff = b * (gate * scale).unsqueeze(0)  # (out, r)
    return a.t().to(dtype).contiguous(), b_eff.t().to(dtype).contiguous()
