# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.environ import envs
from sglang.srt.utils.custom_op import register_custom_op
from sglang.srt.utils.device import is_sail
from sglang.srt.utils.log_utils import print_info_once

_SUPPORTED_HEADS = (6, 12)


def kda_gate_norm_interleave_fp8_enabled() -> bool:
    """Whether fused KDA gate+norm+interleave+FP8 quantization is enabled on SAIL."""
    return is_sail() and envs.SGLANG_SAIL_FUSE_KDA_GATE_NORM_INTERLEAVE_FP8.get()


def kda_gate_norm_interleave_fp8_covered(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    cp_size: int,
    gathered_rows: int,
    *,
    g_rank_major: bool = False,
) -> bool:
    if (
        not g_rank_major
        or cp_size <= 0
        or gathered_rows <= 0
        or (gathered_rows % cp_size) != 0
        or x.ndim != 3
        or gate.ndim != 3
        or x.shape[1] not in _SUPPORTED_HEADS
        or x.shape[2] != 128
        or x.shape[0] > gathered_rows
        or gate.shape != (gathered_rows, x.shape[1], 128)
        or weight.shape != (128,)
        or not weight.is_contiguous()
    ):
        return False
    return all(
        t.is_cuda
        and t.device == x.device
        and t.dtype == torch.bfloat16
        and (t.data_ptr() % 16) == 0
        and (
            t is weight
            or (t.stride(2) == 1 and (t.stride(0) % 8) == 0 and (t.stride(1) % 8) == 0)
        )
        for t in (x, gate, weight)
    )


@cache_once
def _jit_kda_gate_norm_interleave_fp8_module():
    if not is_sail():
        raise RuntimeError(
            "kda_gate_norm_interleave_fp8_ppu is only supported on SAIL/PPU"
        )
    return load_jit(
        "kda_gate_norm_interleave_fp8_ppu",
        cuda_files=["kimi_k3/kda_gate_norm_interleave_fp8_ppu.cuh"],
        cuda_wrappers=[
            (
                "kda_gate_norm_interleave_fp8",
                "sglang::kda_gate_norm_interleave_fp8_ppu::kda_gate_norm_interleave_fp8",
            )
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"] if is_sail() else ["-O3"],
    )


@register_custom_op(
    op_name="kda_gate_norm_interleave_fp8_ppu", mutates_args=["out_q", "out_s"]
)
def _kda_gate_norm_interleave_fp8_op(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    out_q: torch.Tensor,
    out_s: torch.Tensor,
    eps: float,
    cp_size: int,
    rank_rows: int,
) -> None:
    print_info_once("[OPT_HIT] SGLANG_SAIL_FUSE_KDA_GATE_NORM_INTERLEAVE_FP8")
    _jit_kda_gate_norm_interleave_fp8_module().kda_gate_norm_interleave_fp8(
        x, gate, weight, out_q, out_s, float(eps), int(cp_size), int(rank_rows)
    )


def kda_gate_norm_interleave_fp8_ppu(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    cp_size: int,
    gathered_rows: int,
    *,
    g_rank_major: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not g_rank_major:
        raise ValueError("kda_gate_norm_interleave_fp8_ppu requires g_rank_major=True")
    out_q = torch.empty(
        (gathered_rows, int(x.shape[1]) * int(x.shape[2])),
        dtype=torch.float8_e4m3fn,
        device=x.device,
    )
    out_s = torch.empty((gathered_rows, 1), dtype=torch.float32, device=x.device)
    if gathered_rows > 0:
        _kda_gate_norm_interleave_fp8_op(
            x,
            gate,
            weight,
            out_q,
            out_s,
            float(eps),
            int(cp_size),
            int(gathered_rows // cp_size),
        )
    return out_q, out_s
