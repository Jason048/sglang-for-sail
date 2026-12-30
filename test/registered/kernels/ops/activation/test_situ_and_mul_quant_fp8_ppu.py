# SPDX-License-Identifier: Apache-2.0
"""Compact unit, exact-math, adversarial, and CUDA-Graph tests for `situ_and_mul_quant_fp8_ppu`."""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.kernels.ops.activation import situ_and_mul
from sglang.kernels.ops.activation.situ_and_mul_quant_fp8_ppu import (
    _LOGGED_OPT_HITS,
    _jit_situ_and_mul_quant_fp8_ppu_module,
    _situ_and_mul_quant_fp8_ppu_op,
    situ_and_mul_quant_fp8_ppu,
    situ_and_mul_quant_fp8_ppu_covered,
)
from sglang.srt.environ import envs
from sglang.srt.layers.activation import SituAndMul
from sglang.srt.layers.quantization.w8a8_fp8 import (
    W8A8Fp8Config,
    W8A8Fp8LinearMethod,
)
from sglang.srt.models.kimi_k3 import KimiK3MLP
from sglang.srt.utils import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")
_REQUIRES_SAIL_SM89 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_sail() and get_device_sm() >= 89),
    reason="SM89+ SAIL/PPU with FP8 required",
)


def _exact_per_token_quant_fp8_ref(
    y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    y_f32 = y.float()
    amax = y_f32.abs().nan_to_num(nan=0.0).amax(dim=-1, keepdim=True)
    scale = (amax.double() * (1.0 / 448.0)).to(torch.float32)
    inv_scale = torch.where(
        scale >= 1.17549435e-38,
        (1.0 / scale.double()).to(torch.float32),
        torch.zeros_like(scale),
    )
    scaled = y_f32 * inv_scale
    q = torch.where(
        torch.isnan(scaled),
        scaled,
        scaled.clamp(-448.0, 448.0),
    ).to(torch.float8_e4m3fn)
    return q, scale


def test_situ_and_mul_quant_fp8_non_sail_guard_and_mlp_dispatch(caplog):
    jit_loader = getattr(
        _jit_situ_and_mul_quant_fp8_ppu_module,
        "__wrapped__",
        _jit_situ_and_mul_quant_fp8_ppu_module,
    )
    if hasattr(jit_loader, "cache_clear"):
        jit_loader.cache_clear()
    with patch(
        "sglang.kernels.ops.activation.situ_and_mul_quant_fp8_ppu.is_sail",
        return_value=False,
    ):
        with pytest.raises(RuntimeError, match="SAIL/PPU"):
            jit_loader()

    gate_up = torch.randn(4, 16, dtype=torch.bfloat16)
    quantized = (
        torch.empty((4, 8), dtype=torch.float8_e4m3fn),
        torch.ones((4, 1), dtype=torch.float32),
    )
    down_proj = Mock(return_value=(gate_up[:, :8], None))
    down_proj.input_is_parallel = True
    down_proj.input_scale = None
    down_proj.weight = torch.empty((8, 16), dtype=torch.float8_e4m3fn)
    down_proj.weight_scale = torch.ones((1, 16), dtype=torch.float32)
    down_proj.quant_method = W8A8Fp8LinearMethod(W8A8Fp8Config(True))

    mlp = SimpleNamespace(
        gate_up_proj=Mock(return_value=(gate_up, None)),
        act_fn=SituAndMul(beta=4.0, linear_beta=25.0),
        down_proj=down_proj,
    )
    with (
        patch("sglang.srt.models.kimi_k3.is_sail", return_value=True),
        envs.SGLANG_SAIL_FUSED_SITU_QUANT_FP8.override(True),
        patch(
            "sglang.srt.models.kimi_k3.get_forward",
            return_value=SimpleNamespace(sp_active=False),
        ),
        patch(
            "sglang.kernels.ops.activation.situ_and_mul_quant_fp8_ppu.situ_and_mul_quant_fp8_ppu_covered",
            return_value=True,
        ),
        patch(
            "sglang.kernels.ops.activation.situ_and_mul_quant_fp8_ppu.situ_and_mul_quant_fp8_ppu",
            return_value=quantized,
        ) as fused_fn,
    ):
        KimiK3MLP.forward(mlp, gate_up)
    fused_fn.assert_called_once_with(gate_up, beta=4.0, linear_beta=25.0)
    assert down_proj.call_args.args[0] is quantized

    # Verify single-shot [OPT_HIT] emission on hot-path dispatch.
    _LOGGED_OPT_HITS.discard("SGLANG_SAIL_FUSED_SITU_QUANT_FP8")
    fake_mod = SimpleNamespace(run=Mock())
    cpu_x = torch.empty((4, 16), dtype=torch.bfloat16)
    cpu_q = torch.empty((4, 8), dtype=torch.float8_e4m3fn)
    cpu_s = torch.empty((4, 1), dtype=torch.float32)
    with (
        caplog.at_level(
            logging.INFO,
            logger="sglang.kernels.ops.activation.situ_and_mul_quant_fp8_ppu",
        ),
        patch(
            "sglang.kernels.ops.activation.situ_and_mul_quant_fp8_ppu._jit_situ_and_mul_quant_fp8_ppu_module",
            return_value=fake_mod,
        ),
    ):
        _situ_and_mul_quant_fp8_ppu_op(cpu_x, cpu_q, cpu_s, 4.0, 25.0, True)
        _situ_and_mul_quant_fp8_ppu_op(cpu_x, cpu_q, cpu_s, 4.0, 25.0, True)
    assert caplog.text.count("[OPT_HIT] SGLANG_SAIL_FUSED_SITU_QUANT_FP8") == 1
    assert fake_mod.run.call_count == 2


@_REQUIRES_SAIL_SM89
@pytest.mark.parametrize(
    "M,inter,linear_beta",
    [
        (1, 256, 25.0),
        (5, 776, None),
        (13, 1536, 25.0),
        (17, 2048, 25.0),
        (64, 2048, None),
        (16, 4096, None),
        (17, 6144, 25.0),
        (440, 6144, 25.0),
        (640, 6144, None),
        (32, 12288, 25.0),
        (16, 28672, None),
    ],
)
def test_situ_and_mul_quant_fp8_exact_math(M, inter, linear_beta):
    torch.manual_seed(101 + M + inter)
    x = torch.randn(M, 2 * inter, dtype=torch.bfloat16, device="cuda") * 2.0
    if M >= 5:
        x[0].zero_()
        x[1].fill_(30.0)
        x[2].fill_(-30.0)
        x[3, :inter].fill_(-81.0)
        x[3, inter:].fill_(1.0)
        x[4].fill_(-0.0)
    assert situ_and_mul_quant_fp8_ppu_covered(x, 4.0, linear_beta)
    got_q, got_s = situ_and_mul_quant_fp8_ppu(x, beta=4.0, linear_beta=linear_beta)
    ref_q, ref_s = _exact_per_token_quant_fp8_ref(
        situ_and_mul(x, None, 4.0, linear_beta).contiguous()
    )
    torch.cuda.synchronize()
    assert torch.equal(got_s, ref_s) and torch.equal(
        got_q.view(torch.uint8), ref_q.view(torch.uint8)
    )


@_REQUIRES_SAIL_SM89
def test_situ_and_mul_quant_fp8_empty_alignment_and_guards():
    inter = 6144
    oq0, os0 = situ_and_mul_quant_fp8_ppu(
        torch.empty(0, 2 * inter, dtype=torch.bfloat16, device="cuda"), 4.0, 25.0
    )
    assert oq0.shape == (0, inter) and os0.shape == (0, 1)

    x4k = torch.randn(16, 8192, dtype=torch.bfloat16, device="cuda") * 2.0
    oq_8b = (
        torch.empty(16 * 4096 + 8, dtype=torch.uint8, device="cuda")[8:]
        .view(16, 4096)
        .view(torch.float8_e4m3fn)
    )
    os_4k = torch.empty(16, 1, dtype=torch.float32, device="cuda")
    _situ_and_mul_quant_fp8_ppu_op(x4k, oq_8b, os_4k, 4.0, 25.0, True)
    ref_q, ref_s = situ_and_mul_quant_fp8_ppu(x4k, beta=4.0, linear_beta=25.0)
    assert torch.equal(os_4k, ref_s) and torch.equal(
        oq_8b.view(torch.uint8), ref_q.view(torch.uint8)
    )

    x = torch.randn(16, 2 * inter, dtype=torch.bfloat16, device="cuda")
    oq, os_ = (
        torch.empty(16, inter, dtype=torch.float8_e4m3fn, device="cuda"),
        torch.empty(16, 1, dtype=torch.float32, device="cuda"),
    )
    for bad in (0.0, math.nan, math.inf, 1e40, 1e-40):
        assert not situ_and_mul_quant_fp8_ppu_covered(x, bad, 25.0)
        with pytest.raises(RuntimeError):
            _situ_and_mul_quant_fp8_ppu_op(x, oq, os_, bad, 25.0, True)
        with pytest.raises(RuntimeError):
            _situ_and_mul_quant_fp8_ppu_op(x, oq, os_, 4.0, bad, True)
    assert not situ_and_mul_quant_fp8_ppu_covered(
        torch.randn(2, 4, 2 * inter, dtype=torch.bfloat16, device="cuda"), 4.0, 25.0
    )
    alias_q = torch.empty(0, dtype=torch.float8_e4m3fn, device="cuda").set_(
        x.untyped_storage(), 0, (16, inter), (inter, 1)
    )
    with pytest.raises(RuntimeError):
        _situ_and_mul_quant_fp8_ppu_op(x, alias_q, os_, 4.0, 25.0, True)
    with pytest.raises(RuntimeError):
        _situ_and_mul_quant_fp8_ppu_op(
            x,
            torch.empty(16, inter + 16, dtype=torch.float8_e4m3fn, device="cuda")[
                :, :inter
            ],
            os_,
            4.0,
            25.0,
            True,
        )

    x_spec = torch.zeros(2, 2 * inter, dtype=torch.bfloat16, device="cuda")
    x_spec[0].fill_(float("nan"))
    x_spec[1].fill_(float("inf"))
    q_sp, s_sp = situ_and_mul_quant_fp8_ppu(x_spec, 4.0, 25.0)
    assert (
        s_sp[0].item() == 0.0
        and torch.isnan(q_sp[0].float()).all()
        and torch.isfinite(s_sp[1]).item()
    )


@_REQUIRES_SAIL_SM89
@pytest.mark.parametrize("M,inter", [(17, 2048), (440, 6144), (16, 28672)])
def test_situ_and_mul_quant_fp8_cuda_graph_replay(M, inter):
    x, oq, os_ = (
        torch.randn(M, 2 * inter, dtype=torch.bfloat16, device="cuda") * 2.0,
        torch.empty(M, inter, dtype=torch.float8_e4m3fn, device="cuda"),
        torch.empty(M, 1, dtype=torch.float32, device="cuda"),
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        _situ_and_mul_quant_fp8_ppu_op(x, oq, os_, 4.0, 25.0, True)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _situ_and_mul_quant_fp8_ppu_op(x, oq, os_, 4.0, 25.0, True)
    for _ in range(3):
        x.normal_(0, 2.0)
        oq.view(torch.uint8).fill_(0x7F)
        os_.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        ref_q, ref_s = situ_and_mul_quant_fp8_ppu(x, beta=4.0, linear_beta=25.0)
        assert torch.equal(os_, ref_s) and torch.equal(
            oq.view(torch.uint8), ref_q.view(torch.uint8)
        )
