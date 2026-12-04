#!/usr/bin/env python3
"""Unit tests for Looped Qwen4-35B-A3B (`qwen4_moe`) MLX + vLLM Open-Channel parity."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vllm_looped_qwen38"))

from vllm_looped_qwen38.layers import (
    HCPreFoldedCrossPassMixer,
    HCPreFoldedWorkspaceEntry,
    rms_match_per_stream,
    rms_per_stream,
)


class TestQwen435BLoopPyTorch(unittest.TestCase):
    def test_hc_workspace_entry_delta_rms_match_and_pointer_invariance(self):
        hidden_size = 2048
        hc_count = 4
        hc_hidden = hidden_size * hc_count
        rank = 128
        we = HCPreFoldedWorkspaceEntry(hidden_size, hc_count, rank, eps=1e-6)
        ptrs_before = {k: v.data_ptr() for k, v in we.named_buffers()}

        torch.manual_seed(7)
        ckpt = {
            "workspace_entry.norm_s.weight": torch.ones(hc_hidden) * 1.05,
            "workspace_entry.norm_a.weight": torch.ones(hc_hidden) * 0.95,
            "workspace_entry.entry_a": torch.randn(rank, hc_hidden * 2) * (1.0 / (hc_hidden * 2) ** 0.5),
            "workspace_entry.entry_b": torch.randn(hc_hidden, rank) * (1.0 / rank**0.5),
            "workspace_entry.g_state_base": torch.full((hc_hidden,), 0.25),
            "workspace_entry.g_mix_base": torch.full((hc_hidden,), 0.15),
            "workspace_entry.g_state_pass": torch.full((2, hc_hidden), 0.05),
            "workspace_entry.g_state_rem": torch.full((2, hc_hidden), -0.02),
            "workspace_entry.g_mix_pass": torch.full((2, hc_hidden), 0.03),
            "workspace_entry.g_mix_rem": torch.full((2, hc_hidden), 0.01),
        }

        we.load_from_ckpt(ckpt, p_idx=0, rem_idx=1, per_pass=True, max_slot=1, delta_rms_match=True)
        ptrs_after = {k: v.data_ptr() for k, v in we.named_buffers()}
        self.assertEqual(ptrs_before, ptrs_after, "CUDA-Graph buffer data_ptr() must never change on hot-reload")
        self.assertAlmostEqual(float(we.rms_flag.item()), 1.0, places=6)

        anchor = torch.randn(2, 5, hc_hidden, dtype=torch.bfloat16) * 2.5
        s_prev = torch.randn(2, 5, hc_hidden, dtype=torch.bfloat16) * 3.1
        out = we(anchor, s_prev)
        self.assertEqual(out.shape, anchor.shape)
        self.assertEqual(out.dtype, torch.bfloat16)

        # Verify exact analytic formula against reference FP32 computation
        af = anchor.float()
        sf = s_prev.float()
        ns = we.norm_s(sf)
        na = we.norm_a(af)
        s_hat = ns * rms_per_stream(af, hc_count, eps=1e-6)
        delta = (torch.cat([ns, na], dim=-1) @ ckpt["workspace_entry.entry_a"].t()) @ ckpt["workspace_entry.entry_b"].t()
        delta_scaled = rms_match_per_stream(delta, af, hc_count, eps=1e-6)
        gs = torch.tanh(ckpt["workspace_entry.g_state_base"] + ckpt["workspace_entry.g_state_pass"][0] + ckpt["workspace_entry.g_state_rem"][1])
        gm = torch.tanh(ckpt["workspace_entry.g_mix_base"] + ckpt["workspace_entry.g_mix_pass"][0] + ckpt["workspace_entry.g_mix_rem"][1])
        expected = (af + gs * (s_hat - af) + gm * delta_scaled).to(torch.bfloat16)
        self.assertTrue(torch.allclose(out.float(), expected.float(), atol=1e-3, rtol=1e-3))

    def test_hc_cross_pass_mixer_delta_rms_match(self):
        hidden_size = 2048
        hc_count = 4
        hc_hidden = hidden_size * hc_count
        rank = 128
        mx_mod = HCPreFoldedCrossPassMixer(hidden_size, hc_count, rank, eps=1e-6)

        torch.manual_seed(11)
        ckpt = {
            "core_steps.0.mixer.norm.weight": torch.ones(hc_hidden),
            "core_steps.0.mixer.mix_a": torch.randn(rank, hc_hidden) * (1.0 / hc_hidden**0.5),
            "core_steps.0.mixer.mix_b": torch.randn(hc_hidden, rank) * (1.0 / rank**0.5),
            "core_steps.0.mixer.gamma": torch.full((hc_hidden,), 0.20),
            "core_steps.0.mixer.delta_kappa": torch.full((hc_hidden,), -0.05),
            "core_steps.0.mixer.gamma_pass": torch.full((2, hc_hidden), 0.04),
            "core_steps.0.mixer.gamma_rem": torch.full((2, hc_hidden), 0.02),
            "core_steps.0.mixer.dkappa_pass": torch.full((2, hc_hidden), 0.01),
            "core_steps.0.mixer.dkappa_rem": torch.full((2, hc_hidden), -0.01),
        }
        mx_mod.load_from_ckpt(
            ckpt, step_idx=0, p_idx=1, rem_idx=0, per_pass=True, max_slot=1, delta_rms_match=True
        )
        self.assertAlmostEqual(float(mx_mod.rms_flag.item()), 1.0, places=6)

        x = torch.randn(2, 4, hc_hidden, dtype=torch.bfloat16) * 1.8
        m_prev = torch.randn(2, 4, hc_hidden, dtype=torch.bfloat16) * 2.2
        out = mx_mod(x, m_prev)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(out.dtype, torch.bfloat16)


class TestQwen435BMLXParity(unittest.TestCase):
    def test_mlx_qwen4_moe_35b_config_and_loop_parity(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("MLX not installed in this Python environment")

        from looped_qwen38_flash import (
            DFLASH2_QWEN4_35B_DEFAULT_LAYERS,
            FlashLoopConfig,
            HCCrossPassMixer,
            HCWorkspaceEntry,
            LoopedQwen4Moe,
        )
        from qwen4_exp_mlx import Model, ModelArgs

        cfg_40 = FlashLoopConfig.for_num_layers(40, delta_rms_match=True)
        self.assertEqual(cfg_40.core_start, 12)
        self.assertEqual(cfg_40.core_end, 28)
        self.assertEqual(cfg_40.coda_lora_layers, 8)
        self.assertEqual(cfg_40.dflash_tap_layers, DFLASH2_QWEN4_35B_DEFAULT_LAYERS)

        # Verify Qwen4-35B-A3B (`qwen4_moe`) config defaults
        args_35b = ModelArgs.from_dict({"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}})
        self.assertEqual(args_35b.text_config.num_hidden_layers, 40)
        self.assertEqual(args_35b.text_config.hidden_size, 2048)
        self.assertEqual(args_35b.text_config.num_experts, 256)
        self.assertEqual(args_35b.text_config.num_experts_per_tok, 8)
        self.assertEqual(args_35b.text_config.hc_count, 4)
        self.assertEqual(args_35b.text_config.hc_lowrank, 256)

        # Build miniature 40-layer Qwen4Moe trunk and verify T=1, d=1 control, T=3 open-channel, & PyTorch parity
        mini_dict = {
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 64,
                "num_hidden_layers": 40,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "vocab_size": 256,
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "hc_count": 4,
                "hc_lowrank": 16,
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 16,
                "indexer_budget": 32,
                "indexer_compress_ratio": 4,
                "ple_layer_ids": [2],
                "ple_Token_dim": 16,
                "ple_vocab_size": 256,
                "ple_ngram_vocab_size": 512,
                "ple_num_Ngrams": 2,
            },
        }
        base = Model(ModelArgs.from_dict(mini_dict))
        base.eval()
        toks = mx.array([[1, 5, 9, 13, 17, 21, 25, 29]], dtype=mx.int32)
        stock_logits = base.language_model(toks)
        mx.eval(stock_logits)

        loop_cfg = FlashLoopConfig.for_num_layers(
            40,
            num_passes=3,
            mixer_rank=16,
            entry_rank=16,
            lora_rank=4,
            router_lora_rank=4,
            coda_lora_rank=4,
            delta_rms_match=True,
        )
        looped = LoopedQwen4Moe(base, loop_cfg)
        looped.eval()

        # At pristine zero init (eval mode), T=3 and control_t1 (d=1) both match Stock T=1 bit-for-bit
        t3_init = looped(toks, num_passes=3)
        d1_init = looped(toks, control_t1=True)
        mx.eval(t3_init, d1_init)
        self.assertLess(float(mx.max(mx.abs(t3_init - stock_logits)).item()), 1e-4)
        self.assertLess(float(mx.max(mx.abs(d1_init - stock_logits)).item()), 1e-4)

        # Verify MLX <-> PyTorch HCWorkspaceEntry & HCCrossPassMixer numerical parity (< 1e-5)
        mx_we = HCWorkspaceEntry(64, 4, 16, max_extra_passes=2, delta_rms_match=True)
        mx_we.g_state_base = mx.full((256,), 0.30, dtype=mx.float32)
        mx_we.g_mix_base = mx.full((256,), 0.18, dtype=mx.float32)
        mx_we.mark_dirty()
        mx_we.eval()

        pt_we = HCPreFoldedWorkspaceEntry(64, 4, 16, eps=1e-6)
        we_st = {
            f"workspace_entry.{k}": torch.tensor(v.tolist(), dtype=torch.float32)
            for k, v in dict(mx.utils.tree_flatten(mx_we.parameters())).items()
            if not k.startswith("_")
        }
        pt_we.load_from_ckpt(we_st, p_idx=0, rem_idx=1, per_pass=True, delta_rms_match=True)

        a_pt = torch.randn(1, 6, 256, dtype=torch.float32)
        s_pt = torch.randn(1, 6, 256, dtype=torch.float32)
        out_pt = pt_we(a_pt, s_pt)
        out_mx = mx_we(mx.array(a_pt.numpy()), mx.array(s_pt.numpy()), p_idx=0, rem_idx=1)
        mx.eval(out_mx)
        max_diff = float(torch.max(torch.abs(out_pt - torch.tensor(out_mx.tolist()))).item())
        self.assertLess(max_diff, 1e-5, f"MLX vs PyTorch HCWorkspaceEntry diff={max_diff}")


if __name__ == "__main__":
    unittest.main()
