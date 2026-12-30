# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for SAIL online W8A8 FP8 projections (Module 2A)."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.quantization import (
    sail_online_w8a8_fp8 as sail_w8a8,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_loader.loader import PreshardedModelLoader
from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention, KimiK3MoE
from sglang.srt.runtime_context import override_platform
from sglang.srt.utils.log_utils import print_info_once
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _ToyLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, dtype=torch.bfloat16):
        super().__init__()
        self.quant_method = UnquantizedLinearMethod()
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features, dtype=dtype) * 0.05,
            requires_grad=False,
        )
        self.bias = None
        self.input_scale = None
        self.weight_scale = None

    def forward(self, x):
        return self.quant_method.apply(self, x, self.bias), None


class _ToyKdaAttention(nn.Module):
    """Minimal full-rank-gate KDA module exercising KimiK3DeltaAttention methods."""

    def __init__(self, hidden: int = 128, proj_size: int = 64, head_dim: int = 64):
        super().__init__()
        self.use_full_rank_gate = True
        self._qkvg_gate_float_shard = False
        self.use_fused_input_projection = True
        self._bfa_uses_block_fp8 = False
        self._bfa_uses_mxfp8 = False
        self._bfa_w = None
        self._bfa_f_b_w = None
        self._bfa_scale = None
        self._bfa_sail_online_w8a8 = False
        self.split_sizes = [3 * proj_size, proj_size]
        self.fused_qkvg_proj = _ToyLinear(hidden, 4 * proj_size)
        self.f_a_proj = _ToyLinear(hidden, head_dim)
        self.b_proj = _ToyLinear(hidden, 12)
        self.f_b_proj = _ToyLinear(head_dim, proj_size)

    def _merge_bfa_weights(self):
        return KimiK3DeltaAttention._merge_bfa_weights(self)

    def _merge_scaled_bfa_weights(self):
        return KimiK3DeltaAttention._merge_scaled_bfa_weights(self)

    def forward_qkvbfg_fused(self, hidden_states, defer_f_b: bool = False):
        return KimiK3DeltaAttention.forward_qkvbfg_fused(
            self, hidden_states, defer_f_b=defer_f_b
        )


def _emulate_gemm_nt_f8f8bf16(a, a_scale, b, b_scale, out):
    deq_a = a.float() * a_scale.float()
    deq_b = b.float() * b_scale.float()
    out.copy_((deq_a @ deq_b.t()).to(torch.bfloat16))


class TestSailOnlineW8A8Fp8(CustomTestCase):
    def setUp(self):
        super().setUp()
        torch.manual_seed(0)
        print_info_once.cache_clear()
        stack = ExitStack()
        self.addCleanup(stack.close)
        for env in (
            envs.SGLANG_SAIL_KIMI_DENSE_W8A8,
            envs.SGLANG_SAIL_KIMI_DENSE_W8A8_EXTRA,
            envs.SGLANG_SAIL_KIMI_KDA_FUSE_BFA_W8A8,
            envs.SGLANG_SAIL_DFLASH_MLP_W8A8,
        ):
            stack.enter_context(env.override(False))

    def test_default_off_zero_impact_and_no_fc_flag(self):
        self.assertFalse(envs.SGLANG_SAIL_KIMI_DENSE_W8A8.default)
        self.assertFalse(envs.SGLANG_SAIL_KIMI_DENSE_W8A8_EXTRA.default)
        self.assertFalse(envs.SGLANG_SAIL_KIMI_KDA_FUSE_BFA_W8A8.default)
        self.assertFalse(envs.SGLANG_SAIL_DFLASH_MLP_W8A8.default)
        self.assertFalse(hasattr(envs, "SGLANG_SAIL_DFLASH_FC_W8A8"))

        model = nn.Module()
        model.mlp = nn.Module()
        model.mlp.gate_up_proj = _ToyLinear(128, 128)
        model.mlp.down_proj = _ToyLinear(128, 128)
        model.fc = _ToyLinear(128, 128)
        with (
            override_platform(is_sail=True, device_sm=90),
            patch.object(sail_w8a8.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
        ):
            self.assertEqual(sail_w8a8.sail_enable_kimi_dense_fp8(model), 0)
            self.assertEqual(sail_w8a8.sail_enable_dflash_mlp_fp8(model), 0)
            self.assertEqual(
                sail_w8a8.sail_online_w8a8_shard_config_entries(
                    SimpleNamespace(hf_config=None)
                ),
                {},
            )
        for proj in (model.mlp.gate_up_proj, model.mlp.down_proj, model.fc):
            self.assertIs(type(proj.quant_method), UnquantizedLinearMethod)

    def test_presharded_shard_config_signature_isolation(self):
        loader = PreshardedModelLoader(LoadConfig())
        kimi_model_config = SimpleNamespace(
            quantization=None,
            dtype=torch.bfloat16,
            hf_config=SimpleNamespace(architectures=["KimiK3LinearForCausalLM"]),
        )
        fake_parallel = SimpleNamespace(
            tp_size=8,
            moe_ep_size=8,
            pp_size=1,
            moe_dense_tp_size=None,
            moe_dp_size=1,
            enable_dp_lm_head=False,
            dcp_enabled=False,
            dcp_replicate_q_proj=False,
        )
        fake_exec = SimpleNamespace(
            features=SimpleNamespace(enable_fp32_lm_head=False),
            moe=SimpleNamespace(
                ep_num_redundant_experts=0,
                enable_eplb=False,
                init_expert_location=None,
            ),
        )
        fake_runner = SimpleNamespace(is_flashinfer_cutedsl=lambda: False)
        fake_a2a = SimpleNamespace(is_none=lambda: True, is_flashinfer=lambda: False)

        def collect_subfolder():
            cfg = loader._collect_shard_config(kimi_model_config)
            return cfg, loader._build_subfolder_name(cfg)

        with (
            patch("sglang.srt.model_loader.loader.get_parallel", lambda: fake_parallel),
            patch("sglang.srt.model_loader.loader.get_exec", lambda: fake_exec),
            patch.object(loader, "_compute_structural_signature", lambda _mc: "meta0"),
            patch(
                "sglang.srt.layers.moe.utils.get_moe_runner_backend",
                lambda: fake_runner,
            ),
            patch(
                "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
                lambda: fake_a2a,
            ),
            patch(
                "sglang.srt.layers.dp_attention.get_moe_cp_size",
                lambda: 1,
            ),
        ):
            with override_platform(is_sail=True, device_sm=90):
                cfg_bf16, sub_bf16 = collect_subfolder()
                self.assertNotIn("sail_online_w8a8_fp8", cfg_bf16)

                with envs.SGLANG_SAIL_KIMI_DENSE_W8A8.override(True):
                    cfg_base, sub_base = collect_subfolder()
                    with envs.SGLANG_SAIL_KIMI_DENSE_W8A8_EXTRA.override(True):
                        _, sub_extra = collect_subfolder()
                    with envs.SGLANG_SAIL_KIMI_KDA_FUSE_BFA_W8A8.override(True):
                        _, sub_bfa = collect_subfolder()

                with envs.SGLANG_SAIL_DFLASH_MLP_W8A8.override(True):
                    _, sub_dflash = collect_subfolder()

            self.assertIn("sail_online_w8a8_fp8", cfg_base)
            self.assertEqual(
                len({sub_bf16, sub_base, sub_extra, sub_bfa, sub_dflash}), 5
            )

            # Non-SAIL platforms must keep the exact BF16 key even if flags are set.
            with (
                override_platform(is_sail=False, device_sm=90),
                envs.SGLANG_SAIL_KIMI_DENSE_W8A8.override(True),
                envs.SGLANG_SAIL_DFLASH_MLP_W8A8.override(True),
            ):
                cfg_non_sail, sub_non_sail = collect_subfolder()
                self.assertNotIn("sail_online_w8a8_fp8", cfg_non_sail)
                self.assertEqual(sub_non_sail, sub_bf16)

    def test_linear_accepts_prequant_fp8_and_apply_contract(self):
        layer = _ToyLinear(128, 64)
        w_bf16 = layer.weight.data.clone()
        method = sail_w8a8.SailOnlineW8A8Fp8LinearMethod(
            opt_hit_tag="SGLANG_SAIL_KIMI_DENSE_W8A8"
        )
        layer.quant_method = method

        # Before quantization: weight is still BF16 -> rejected.
        self.assertFalse(sail_w8a8.linear_accepts_prequant_fp8(None))
        self.assertFalse(sail_w8a8.linear_accepts_prequant_fp8(_ToyLinear(128, 64)))
        self.assertFalse(sail_w8a8.linear_accepts_prequant_fp8(layer))

        # Non-SAIL guard rejects process_weights_after_loading.
        with override_platform(is_sail=False, device_sm=90):
            with self.assertRaises(RuntimeError):
                method.process_weights_after_loading(layer)

        with override_platform(is_sail=True, device_sm=90):
            method.process_weights_after_loading(layer)
            self.assertEqual(tuple(layer.weight.shape), (128, 64))
            self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
            self.assertEqual(tuple(layer.weight_scale.shape), (1, 64))
            self.assertEqual(layer.weight_scale.dtype, torch.float32)
            self.assertIsNone(layer.input_scale)
            self.assertIsNotNone(layer._derived_weight_cache_error)
            self.assertIsNotNone(layer._weight_export_error)
            self.assertTrue(sail_w8a8.linear_accepts_prequant_fp8(layer))

            # Idempotent on repeated post-processing.
            w_ptr = layer.weight.data_ptr()
            method.process_weights_after_loading(layer)
            self.assertEqual(layer.weight.data_ptr(), w_ptr)

            # Negative acceptance cases.
            layer.input_scale = torch.tensor([1.0], dtype=torch.float32)
            self.assertFalse(sail_w8a8.linear_accepts_prequant_fp8(layer))
            layer.input_scale = None

            block_layer = _ToyLinear(128, 64)
            block_layer.quant_method = Fp8LinearMethod(
                Fp8Config(
                    is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
                )
            )
            block_layer.weight = nn.Parameter(
                torch.zeros(128, 64, dtype=torch.float8_e4m3fn), requires_grad=False
            )
            block_layer.weight_scale = nn.Parameter(
                torch.ones(1, 64, dtype=torch.float32), requires_grad=False
            )
            self.assertFalse(sail_w8a8.linear_accepts_prequant_fp8(block_layer))

            # Dynamic BF16 and pre-quantized tuple parity + [OPT_HIT] emission.
            x = torch.randn(4, 128, dtype=torch.bfloat16)
            qx, xs = sail_w8a8.quantize_per_channel_fp8(x)
            recorded_scales = []

            def spy_gemm(a, a_scale, b, b_scale, out):
                recorded_scales.append((tuple(a_scale.shape), tuple(b_scale.shape)))
                _emulate_gemm_nt_f8f8bf16(a, a_scale, b, b_scale, out)

            with (
                patch.object(sail_w8a8, "gemm_nt_f8f8bf16", spy_gemm),
                self.assertLogs("sglang.srt.utils.log_utils", level="INFO") as logs,
            ):
                out_dyn = method.apply(layer, x)
                with patch.object(
                    sail_w8a8,
                    "quantize_per_channel_fp8",
                    side_effect=AssertionError("must not re-quantize pre-quant tuple"),
                ):
                    out_pre = method.apply(layer, (qx, xs))
                    out_fp16 = method.apply(layer, (qx, xs, torch.float16))
                    out_empty = method.apply(layer, x[:0])

            self.assertTrue(
                any("[OPT_HIT] SGLANG_SAIL_KIMI_DENSE_W8A8" in m for m in logs.output)
            )
            self.assertEqual(recorded_scales[0], ((4, 1), (64, 1)))
            torch.testing.assert_close(out_dyn, out_pre, atol=0.0, rtol=0.0)
            self.assertEqual(out_fp16.dtype, torch.float16)
            self.assertEqual(tuple(out_empty.shape), (0, 64))

            ref = F.linear(x.float(), w_bf16.float())
            cos = F.cosine_similarity(
                out_dyn.float().flatten(), ref.flatten(), dim=0
            ).item()
            self.assertGreater(cos, 0.999)

    def test_merge_scaled_bfa_weights_timing_scale_alignment_and_reload(self):
        attn = _ToyKdaAttention(hidden=128, proj_size=64, head_dim=64)
        qkvg_ref = attn.fused_qkvg_proj.weight.data.clone()
        fa_ref = attn.f_a_proj.weight.data.clone()
        b_ref = attn.b_proj.weight.data.clone()

        with (
            override_platform(is_sail=True, device_sm=90),
            patch.object(sail_w8a8.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
            envs.SGLANG_SAIL_KIMI_DENSE_W8A8.override(True),
            envs.SGLANG_SAIL_KIMI_KDA_FUSE_BFA_W8A8.override(True),
        ):
            count = sail_w8a8.sail_enable_kimi_dense_fp8(attn)
            self.assertEqual(
                count, 1
            )  # fused_qkvg_proj only; b_proj/f_a_proj stay BF16
            self.assertIsInstance(
                attn.fused_qkvg_proj.quant_method,
                sail_w8a8.SailOnlineW8A8Fp8LinearMethod,
            )

            # 1. post_load_weights() runs BEFORE process_weights_after_loading():
            #    must NOT create a BF16 merged _bfa_w; must leave _bfa_scale None.
            attn._merge_bfa_weights()
            self.assertIsNone(attn._bfa_w)
            self.assertIsNone(attn._bfa_scale)
            self.assertIsNotNone(
                getattr(attn.fused_qkvg_proj, "_sail_post_fp8_weight_hooks", None)
            )

            # 2. process_weights_after_loading() quantizes fused_qkvg_proj and fires
            #    the post-FP8 hook, which builds _bfa_w & _bfa_scale with 128-row pad.
            attn.fused_qkvg_proj.quant_method.process_weights_after_loading(
                attn.fused_qkvg_proj
            )
            # 256 (qkvg) + 64 (f_a) + 12 (b) = 332 -> padded to 384 (multiple of 128)
            self.assertEqual(tuple(attn._bfa_w.shape), (384, 128))
            self.assertEqual(attn._bfa_w.dtype, torch.float8_e4m3fn)
            self.assertEqual(tuple(attn._bfa_scale.shape), (384, 1))
            self.assertEqual(attn._bfa_scale.dtype, torch.float32)
            self.assertEqual(attn._bfa_fa_size, 64)
            self.assertEqual(attn._bfa_b_size, 12)
            # Padding tail is zero weight + unit scale; f_a / b remain BF16.
            self.assertTrue(
                torch.equal(
                    attn._bfa_w[332:].view(torch.uint8),
                    torch.zeros_like(attn._bfa_w[332:]).view(torch.uint8),
                )
            )
            self.assertTrue(
                torch.equal(
                    attn._bfa_scale[332:], torch.ones_like(attn._bfa_scale[332:])
                )
            )
            self.assertEqual(attn.f_a_proj.weight.dtype, torch.bfloat16)
            self.assertEqual(attn.b_proj.weight.dtype, torch.bfloat16)
            # fused_qkvg_proj aliases the leading rows/scales of _bfa_w / _bfa_scale.
            self.assertTrue(
                torch.equal(
                    attn.fused_qkvg_proj.weight.t().contiguous().view(torch.uint8),
                    attn._bfa_w[:256].view(torch.uint8),
                )
            )
            self.assertTrue(
                torch.equal(
                    attn.fused_qkvg_proj.weight_scale.reshape(-1, 1),
                    attn._bfa_scale[:256],
                )
            )

            # 3. forward_qkvbfg_fused accepts both BF16 and pre-quantized tuples.
            x = torch.randn(3, 128, dtype=torch.bfloat16)
            qx, xs = sail_w8a8.quantize_per_channel_fp8(x)

            def fake_dg_gemm(lhs, rhs, out):
                _emulate_gemm_nt_f8f8bf16(lhs[0], lhs[1], rhs[0], rhs[1], out)

            with (
                patch(
                    "sglang.srt.layers.deep_gemm_wrapper.entrypoint.gemm_nt_f8f8bf16",
                    fake_dg_gemm,
                ),
                self.assertLogs("sglang.srt.utils.log_utils", level="INFO") as logs,
            ):
                qkv1, beta1, fg1, g1 = attn.forward_qkvbfg_fused(x, defer_f_b=True)
                qkv2, beta2, fg2, g2 = attn.forward_qkvbfg_fused(
                    (qx, xs), defer_f_b=True
                )

            self.assertTrue(
                any(
                    "[OPT_HIT] SGLANG_SAIL_KIMI_KDA_FUSE_BFA_W8A8" in m
                    for m in logs.output
                )
            )
            for t1, t2 in ((qkv1, qkv2), (beta1, beta2), (fg1, fg2), (g1, g2)):
                torch.testing.assert_close(t1, t2, atol=0.0, rtol=0.0)
            ref_qkvg = F.linear(x.float(), qkvg_ref.float())
            ref_fa = F.linear(x.float(), fa_ref.float())
            ref_b = F.linear(x.float(), b_ref.float())
            self.assertGreater(
                F.cosine_similarity(
                    torch.cat([qkv1, g1], dim=-1).float().flatten(),
                    ref_qkvg.flatten(),
                    dim=0,
                ).item(),
                0.999,
            )
            self.assertGreater(
                F.cosine_similarity(
                    fg1.float().flatten(), ref_fa.flatten(), dim=0
                ).item(),
                0.999,
            )
            self.assertGreater(
                F.cosine_similarity(
                    beta1.float().flatten(), ref_b.flatten(), dim=0
                ).item(),
                0.999,
            )

            # 4. Simulate PreshardedModelLoader reload: copy fresh weights then run hooks.
            bfa_w_ptr = attn._bfa_w.data_ptr()
            bfa_s_ptr = attn._bfa_scale.data_ptr()
            new_b = torch.randn_like(attn.b_proj.weight.data) * 0.05
            attn.b_proj.weight.data.copy_(new_b)
            sail_w8a8.run_post_fp8_weight_hooks(attn.fused_qkvg_proj)
            self.assertEqual(attn._bfa_w.data_ptr(), bfa_w_ptr)
            self.assertEqual(attn._bfa_scale.data_ptr(), bfa_s_ptr)
            expected_bq, expected_bs = sail_w8a8.quantize_per_channel_fp8(new_b)
            self.assertTrue(
                torch.equal(
                    attn._bfa_w[320:332].view(torch.uint8),
                    expected_bq.view(torch.uint8),
                )
            )
            torch.testing.assert_close(attn._bfa_scale[320:332], expected_bs)

    def test_dflash_mlp_w8a8_excludes_fc_and_kimi_extra_and_front_guard(self):
        # DFlash: only .mlp.{gate_up_proj,down_proj} are quantized; fc stays BF16.
        draft = nn.Module()
        draft.fc = _ToyLinear(256, 128)
        draft.layers = nn.ModuleList([nn.Module()])
        draft.layers[0].self_attn = nn.Module()
        draft.layers[0].self_attn.q_proj = _ToyLinear(128, 128)
        draft.layers[0].mlp = nn.Module()
        draft.layers[0].mlp.gate_up_proj = _ToyLinear(128, 256)
        draft.layers[0].mlp.down_proj = _ToyLinear(128, 128)

        with (
            override_platform(is_sail=True, device_sm=90),
            patch.object(sail_w8a8.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
            envs.SGLANG_SAIL_DFLASH_MLP_W8A8.override(True),
        ):
            self.assertEqual(sail_w8a8.sail_enable_dflash_mlp_fp8(draft), 2)
        self.assertIs(type(draft.fc.quant_method), UnquantizedLinearMethod)
        self.assertIs(
            type(draft.layers[0].self_attn.q_proj.quant_method), UnquantizedLinearMethod
        )
        self.assertEqual(
            draft.layers[0].mlp.gate_up_proj.quant_method._opt_hit_tag,
            "SGLANG_SAIL_DFLASH_MLP_W8A8",
        )
        self.assertEqual(
            draft.layers[0].mlp.down_proj.quant_method._opt_hit_tag,
            "SGLANG_SAIL_DFLASH_MLP_W8A8",
        )

        # Kimi base vs extra + _gemm_ag_up_eligible sync + _merge_front_weights guard.
        moe = nn.Module()
        moe.use_latent_moe = True
        moe._latent_dwdp = False
        moe._front_w = None
        moe._gemm_ag_up_eligible = True
        moe.moe_a2a_backend = SimpleNamespace(is_none=lambda: True)
        moe.shared_experts = nn.Module()
        moe.shared_experts.gate_up_proj = _ToyLinear(128, 256)
        moe.shared_experts.down_proj = _ToyLinear(128, 128)
        moe.gate = _ToyLinear(128, 64)
        moe.routed_expert_down_proj = _ToyLinear(128, 64)
        moe.routed_expert_up_proj = _ToyLinear(64, 128)
        moe.indexer = nn.Module()
        moe.indexer.q_proj = _ToyLinear(128, 128)

        with (
            override_platform(is_sail=True, device_sm=90),
            patch.object(sail_w8a8.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
            envs.SGLANG_SAIL_KIMI_DENSE_W8A8.override(True),
            envs.SGLANG_SAIL_KIMI_DENSE_W8A8_EXTRA.override(True),
        ):
            self.assertEqual(sail_w8a8.sail_enable_kimi_dense_fp8(moe), 4)
            self.assertFalse(moe._gemm_ag_up_eligible)
            self.assertIs(
                type(moe.indexer.q_proj.quant_method), UnquantizedLinearMethod
            )
            self.assertEqual(
                moe.routed_expert_down_proj.quant_method._opt_hit_tag,
                "SGLANG_SAIL_KIMI_DENSE_W8A8_EXTRA",
            )
            # _merge_front_weights must refuse BF16 merge across SAIL online FP8 layers.
            with override_platform(is_cuda=True, is_hip=False):
                KimiK3MoE._merge_front_weights(moe)
            self.assertIsNone(moe._front_w)


if __name__ == "__main__":
    unittest.main()
