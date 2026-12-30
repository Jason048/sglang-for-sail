# SPDX-License-Identifier: Apache-2.0
"""Fused SiTU (SoftCap-GLU) + per-token FP8 E4M3 quantization JIT wrapper."""

from __future__ import annotations

import logging
import math
import struct
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.custom_op import register_custom_op
from sglang.srt.utils.device import is_sail

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)
_LOGGED_OPT_HITS: set[str] = set()
_INT32_MAX = 2147483647


def situ_and_mul_quant_fp8_ppu_enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_SAIL_FUSED_SITU_QUANT_FP8.get()


def _is_valid_fp32_beta(val: float) -> bool:
    if not math.isfinite(val) or val == 0.0:
        return False
    try:
        f32 = struct.unpack("<f", struct.pack("<f", val))[0]
        return f32 != 0.0 and math.isfinite(
            struct.unpack("<f", struct.pack("<f", 1.0 / f32))[0]
        )
    except OverflowError:
        return False


def situ_and_mul_quant_fp8_ppu_covered(
    x: torch.Tensor, beta: float = 4.0, linear_beta: float | None = 25.0
) -> bool:
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[0] <= _INT32_MAX
        and (x.shape[1] % 2) == 0
        and _is_valid_fp32_beta(beta)
        and (linear_beta is None or _is_valid_fp32_beta(linear_beta))
    ):
        return False
    hidden_dim = int(x.shape[1]) // 2
    return (
        0 < hidden_dim <= (_INT32_MAX // 2)
        and (hidden_dim % 8) == 0
        and x.stride(1) == 1
        and x.stride(0) >= 0
        and (x.stride(0) % 8) == 0
        and (x.numel() == 0 or (x.data_ptr() != 0 and (x.data_ptr() % 16) == 0))
    )


@cache_once
def _jit_situ_and_mul_quant_fp8_ppu_module() -> Module:
    if not is_sail():
        raise RuntimeError("situ_and_mul_quant_fp8_ppu is only supported on SAIL/PPU")
    return load_jit(
        "situ_and_mul_quant_fp8_ppu",
        cuda_files=["kimi_k3/situ_and_mul_quant_fp8_ppu.cuh"],
        cuda_wrappers=[("run", "sglang::situ_and_mul_quant_fp8_ppu::run")],
        extra_cuda_cflags=["-O3"],
    )


@register_custom_op(
    op_name="situ_and_mul_quant_fp8_ppu", mutates_args=["out_q", "out_s"]
)
def _situ_and_mul_quant_fp8_ppu_op(
    x_2d: torch.Tensor,
    out_q: torch.Tensor,
    out_s: torch.Tensor,
    beta: float,
    linear_beta: float,
    has_linear_beta: bool,
) -> None:
    if x_2d.shape[0] <= 0:
        return
    if "SGLANG_SAIL_FUSED_SITU_QUANT_FP8" not in _LOGGED_OPT_HITS:
        _LOGGED_OPT_HITS.add("SGLANG_SAIL_FUSED_SITU_QUANT_FP8")
        logger.info("[OPT_HIT] SGLANG_SAIL_FUSED_SITU_QUANT_FP8")
    _jit_situ_and_mul_quant_fp8_ppu_module().run(
        x_2d, out_q, out_s, float(beta), float(linear_beta), bool(has_linear_beta)
    )


def situ_and_mul_quant_fp8_ppu(
    x: torch.Tensor, beta: float = 4.0, linear_beta: float | None = 25.0
) -> tuple[torch.Tensor, torch.Tensor]:
    hidden_dim = int(x.shape[-1]) // 2
    x_2d = (
        x
        if (x.ndim == 2 and x.stride(1) == 1)
        else x.contiguous().view(-1, hidden_dim * 2)
    )
    num_tokens = int(x_2d.shape[0])
    out_q = torch.empty(
        (num_tokens, hidden_dim), dtype=torch.float8_e4m3fn, device=x.device
    )
    out_s = torch.empty((num_tokens, 1), dtype=torch.float32, device=x.device)
    has_linear_beta = linear_beta is not None
    if num_tokens > 0:
        _situ_and_mul_quant_fp8_ppu_op(
            x_2d,
            out_q,
            out_s,
            float(beta),
            float(linear_beta) if has_linear_beta else 0.0,
            has_linear_beta,
        )
    return out_q, out_s
