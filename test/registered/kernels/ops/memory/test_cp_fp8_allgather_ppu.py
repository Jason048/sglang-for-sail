# SPDX-License-Identifier: Apache-2.0
"""Unit, edge-case, adversarial, contract, and CUDA-Graph tests for Module 2B:
CP FP8 AllGather, Rank-Major KDA, and Fused KDA Gate-Norm-Interleave FP8."""

from __future__ import annotations

import os
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.attention.fla.kda_gate_norm_interleave_fp8_ppu import (
    _jit_kda_gate_norm_interleave_fp8_module,
    kda_gate_norm_interleave_fp8_covered,
    kda_gate_norm_interleave_fp8_enabled,
    kda_gate_norm_interleave_fp8_ppu,
)
from sglang.kernels.ops.memory.cp_fp8_allgather_ppu import (
    _jit_cp_fp8_allgather_ppu_module,
    _quant_pack_op,
    interleave_fa_beta_ppu,
    interleave_fa_beta_ppu_covered,
    quant_fp8_pack_local,
    unpack_interleave_fp8,
)
from sglang.srt.environ import envs
from sglang.srt.utils import get_device_sm
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=90, suite="extra-test-1-gpu-ppu")

HAS_SM89_CUDA = torch.cuda.is_available() and is_sail() and get_device_sm() >= 89


def _require_sm89_cuda() -> None:
    if not HAS_SM89_CUDA:
        pytest.skip("SM89+ CUDA/PPU device with FP8 support required")


def _cp_rank_rows(total_tokens: int, cp_size: int) -> int:
    r = (total_tokens + cp_size - 1) // cp_size
    return (
        ((r + cp_size - 1) // cp_size) * cp_size if total_tokens % cp_size != 0 else r
    )


def _to_rank_major(
    x_logical: torch.Tensor, cp_size: int, rank_rows: int
) -> torch.Tensor:
    out = x_logical.new_zeros((cp_size * rank_rows, *x_logical.shape[1:]))
    for r in range(cp_size):
        out[r * rank_rows : r * rank_rows + len(x_logical[r::cp_size])] = x_logical[
            r::cp_size
        ]
    return out


# ---------------------------------------------------------------------------
# CPU-runnable API, isolation, and downstream consumer contract tests
# ---------------------------------------------------------------------------


def test_mod2b_flags_default_off_and_api_exports(monkeypatch):
    from sglang.srt.layers.cp.interleave import cp_rank_major_kda_enabled
    from sglang.srt.layers.cp.utils import (
        all_gather_fp8_rank_major,
        cp_gather_full_sequence_states_fp8,
        cp_gather_rank_major_states_fp8,
    )

    for var in (
        "SGLANG_SAIL_CP_QUANT_BEFORE_ALLGATHER",
        "SGLANG_SAIL_CP_RANK_MAJOR_KDA",
        "SGLANG_SAIL_FUSE_KDA_GATE_NORM_INTERLEAVE_FP8",
    ):
        monkeypatch.delenv(var, raising=False)

    assert not envs.SGLANG_SAIL_CP_QUANT_BEFORE_ALLGATHER.get()
    assert not envs.SGLANG_SAIL_CP_RANK_MAJOR_KDA.get()
    assert not envs.SGLANG_SAIL_FUSE_KDA_GATE_NORM_INTERLEAVE_FP8.get()
    assert not cp_rank_major_kda_enabled()
    assert not kda_gate_norm_interleave_fp8_enabled()
    assert callable(all_gather_fp8_rank_major)
    assert callable(cp_gather_full_sequence_states_fp8)
    assert callable(cp_gather_rank_major_states_fp8)

    monkeypatch.setenv("SGLANG_SAIL_CP_RANK_MAJOR_KDA", "1")
    monkeypatch.setenv("SGLANG_SAIL_FUSE_KDA_GATE_NORM_INTERLEAVE_FP8", "1")
    assert cp_rank_major_kda_enabled() is is_sail()
    assert kda_gate_norm_interleave_fp8_enabled() is is_sail()


def test_mod2b_jit_loaders_reject_non_sail():
    with (
        patch(
            "sglang.kernels.ops.memory.cp_fp8_allgather_ppu.is_sail",
            return_value=False,
        ),
        pytest.raises(RuntimeError, match="SAIL/PPU"),
    ):
        _jit_cp_fp8_allgather_ppu_module.__wrapped__()

    with (
        patch(
            "sglang.kernels.ops.attention.fla.kda_gate_norm_interleave_fp8_ppu.is_sail",
            return_value=False,
        ),
        pytest.raises(RuntimeError, match="SAIL/PPU"),
    ):
        _jit_kda_gate_norm_interleave_fp8_module.__wrapped__()


def _make_fake_linear(*, accepts_fp8: bool, bias=None):
    from sglang.srt.hardware_backend.sail.quantization.sail_online_w8a8_fp8 import (
        SailOnlineW8A8Fp8LinearMethod,
    )
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    mod = torch.nn.Module()
    mod.bias = bias
    mod.input_scale = None
    if accepts_fp8:
        mod.quant_method = SailOnlineW8A8Fp8LinearMethod()
        mod.weight = torch.nn.Parameter(
            torch.zeros((64, 128), dtype=torch.float8_e4m3fn), requires_grad=False
        )
        mod.weight_scale = torch.nn.Parameter(
            torch.ones((1, 128), dtype=torch.float32), requires_grad=False
        )
    else:
        mod.quant_method = UnquantizedLinearMethod()
        mod.weight = torch.nn.Parameter(
            torch.zeros((128, 64), dtype=torch.bfloat16), requires_grad=False
        )
    return mod


def _make_cp_batch(
    *,
    total_tokens: int = 256,
    cp_size: int = 16,
    gather_index=None,
    real_tokens: int | None = None,
):
    from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata

    rank_rows = _cp_rank_rows(total_tokens, cp_size)
    meta = InterleaveContextParallelMetadata(
        per_rank_actual_token=[rank_rows] * cp_size,
        max_rank_len=[rank_rows] * cp_size,
        total_seq_lens=total_tokens,
        bs=1,
        gather_index=gather_index,
        graph_num_tokens=None,
    )
    mode = SimpleNamespace(
        is_context_parallel_extend=lambda: True,
        is_idle=lambda: False,
    )
    return SimpleNamespace(
        forward_mode=mode,
        attn_cp_metadata=meta,
        global_num_token_non_padded_cpu=real_tokens,
    )


def test_kda_and_mla_downstream_consumer_contract(monkeypatch):
    from sglang.srt.models.kimi_k3 import (
        KimiK3DecoderLayer,
        KimiK3DeltaAttention,
        KimiK3MLAAttention,
        KimiK3MLP,
    )

    class _StubKdaAttn(KimiK3DeltaAttention):
        def __init__(
            self,
            *,
            has_bfa: bool,
            qkvg_fp8: bool,
            o_proj_fp8: bool,
            use_full_rank_gate: bool = True,
        ):
            torch.nn.Module.__init__(self)
            self.use_full_rank_gate = use_full_rank_gate
            self._qkvg_gate_float_shard = False
            self._bfa_w = (
                torch.zeros((128, 64), dtype=torch.float8_e4m3fn) if has_bfa else None
            )
            self._bfa_scale = (
                torch.ones((128, 1), dtype=torch.float32) if has_bfa else None
            )
            self.fused_qkvg_proj = _make_fake_linear(accepts_fp8=qkvg_fp8)
            self.o_proj = _make_fake_linear(accepts_fp8=o_proj_fp8)

    class _StubMlaAttn(KimiK3MLAAttention):
        def __init__(
            self,
            *,
            fused_qkv_a_fp8: bool,
            has_indexer: bool,
            use_output_gate: bool = True,
            g_proj_fp8: bool = False,
        ):
            torch.nn.Module.__init__(self)
            self.fused_qkv_a_proj_with_mqa = _make_fake_linear(
                accepts_fp8=fused_qkv_a_fp8
            )
            self.indexer = object() if has_indexer else None
            self.use_output_gate = use_output_gate
            if use_output_gate:
                self.g_proj = _make_fake_linear(accepts_fp8=g_proj_fp8)

    class _StubDenseMlp(KimiK3MLP):
        def __init__(self, *, gate_up_fp8: bool):
            torch.nn.Module.__init__(self)
            self.gate_up_proj = _make_fake_linear(accepts_fp8=gate_up_fp8)
            self.down_proj = _make_fake_linear(accepts_fp8=gate_up_fp8)

    class _StubLayer(KimiK3DecoderLayer):
        def __init__(self, self_attn, mlp=None):
            torch.nn.Module.__init__(self)
            self.self_attn = self_attn
            self.mlp = mlp if mlp is not None else _StubDenseMlp(gate_up_fp8=True)
            self.attn_boundary = object()
            self.ffn_boundary = object()
            self.next_full_attention_layer_id = None

    par = SimpleNamespace(attn_cp_size=16)
    fb_aligned = _make_cp_batch(total_tokens=256, cp_size=16, real_tokens=256)
    fb_ragged = _make_cp_batch(
        total_tokens=137,
        cp_size=16,
        gather_index=torch.arange(137, dtype=torch.long),
    )

    with (
        patch("sglang.srt.models.kimi_k3.is_sail", return_value=True),
        patch("sglang.srt.layers.cp.interleave.is_sail", return_value=True),
        patch("sglang.srt.models.kimi_k3.is_cp_active", return_value=True),
        patch("sglang.srt.models.kimi_k3.get_parallel", return_value=par),
        patch(
            "sglang.srt.models.kimi_k3.get_forward",
            return_value=SimpleNamespace(sp_active=False),
        ),
        patch(
            "sglang.srt.models.kimi_k3.is_in_breakable_cuda_graph", return_value=False
        ),
        patch(
            "sglang.srt.models.kimi_k3.boundary_uses_attn_cp_gather", return_value=True
        ),
    ):
        # 1. KDA: 256-aligned with fused FP8 _bfa_w + FP8 o_proj -> rank_major
        monkeypatch.setenv("SGLANG_SAIL_CP_QUANT_BEFORE_ALLGATHER", "1")
        monkeypatch.setenv("SGLANG_SAIL_CP_RANK_MAJOR_KDA", "1")
        kda_full = _StubLayer(
            _StubKdaAttn(has_bfa=True, qkvg_fp8=True, o_proj_fp8=True)
        )
        fmt, rm = kda_full._select_sail_attn_prepare_format(fb_aligned)
        assert fmt == "sail_cp_fp8_rank_major" and rm == (16, 16, 256)

        # KDA ragged tail falls back from rank_major to seq FP8
        fmt, rm = kda_full._select_sail_attn_prepare_format(fb_ragged)
        assert fmt == "sail_cp_fp8_seq" and rm is None

        # KDA with BF16 o_proj refuses rank_major (falls back to seq FP8)
        kda_bf16_o = _StubLayer(
            _StubKdaAttn(has_bfa=True, qkvg_fp8=True, o_proj_fp8=False)
        )
        fmt, rm = kda_bf16_o._select_sail_attn_prepare_format(fb_aligned)
        assert fmt == "sail_cp_fp8_seq" and rm is None

        # KDA without fused _bfa_w requires BF16 alongside FP8 for unfused f_a/b_proj
        kda_unfused = _StubLayer(
            _StubKdaAttn(has_bfa=False, qkvg_fp8=True, o_proj_fp8=True)
        )
        fmt, rm = kda_unfused._select_sail_attn_prepare_format(fb_aligned)
        assert fmt == "sail_cp_fp8_seq_with_bf16" and rm is None

        # KDA with BF16 fused_qkvg_proj fails closed to standard BF16 gather
        kda_bf16 = _StubLayer(
            _StubKdaAttn(has_bfa=False, qkvg_fp8=False, o_proj_fp8=False)
        )
        assert kda_bf16._select_sail_attn_prepare_format(fb_aligned) == ("", None)

        # 2. MLA: indexer is not None MUST force sail_cp_fp8_seq_with_bf16
        mla_with_indexer = _StubLayer(
            _StubMlaAttn(
                fused_qkv_a_fp8=True,
                has_indexer=True,
                use_output_gate=True,
                g_proj_fp8=True,
            )
        )
        assert mla_with_indexer._select_sail_attn_prepare_format(fb_aligned) == (
            "sail_cp_fp8_seq_with_bf16",
            None,
        )

        # MLA without indexer but BF16 g_proj also forces sail_cp_fp8_seq_with_bf16
        mla_bf16_gate = _StubLayer(
            _StubMlaAttn(
                fused_qkv_a_fp8=True,
                has_indexer=False,
                use_output_gate=True,
                g_proj_fp8=False,
            )
        )
        assert mla_bf16_gate._select_sail_attn_prepare_format(fb_aligned) == (
            "sail_cp_fp8_seq_with_bf16",
            None,
        )

        # MLA without indexer and FP8 g_proj can use pure sail_cp_fp8_seq
        mla_pure_fp8 = _StubLayer(
            _StubMlaAttn(
                fused_qkv_a_fp8=True,
                has_indexer=False,
                use_output_gate=True,
                g_proj_fp8=True,
            )
        )
        assert mla_pure_fp8._select_sail_attn_prepare_format(fb_aligned) == (
            "sail_cp_fp8_seq",
            None,
        )

        # MLA with BF16 fused_qkv_a_proj_with_mqa fails closed to ""
        mla_bf16 = _StubLayer(
            _StubMlaAttn(
                fused_qkv_a_fp8=False,
                has_indexer=False,
                use_output_gate=False,
            )
        )
        assert mla_bf16._select_sail_attn_prepare_format(fb_aligned) == ("", None)

        # 3. Dense KimiK3MLP consumer contract
        assert kda_full._select_sail_ffn_prepare_format(fb_aligned) == (
            "sail_cp_fp8_rank_major"
        )
        mlp_bf16_layer = _StubLayer(
            _StubKdaAttn(has_bfa=True, qkvg_fp8=True, o_proj_fp8=True),
            mlp=_StubDenseMlp(gate_up_fp8=False),
        )
        assert mlp_bf16_layer._select_sail_ffn_prepare_format(fb_aligned) == ""

        # 4. Flags OFF -> fail closed immediately
        monkeypatch.setenv("SGLANG_SAIL_CP_QUANT_BEFORE_ALLGATHER", "0")
        monkeypatch.setenv("SGLANG_SAIL_CP_RANK_MAJOR_KDA", "0")
        assert kda_full._select_sail_attn_prepare_format(fb_aligned) == ("", None)
        assert mla_pure_fp8._select_sail_attn_prepare_format(fb_aligned) == ("", None)
        assert kda_full._select_sail_ffn_prepare_format(fb_aligned) == ""


def test_mla_attend_keeps_bf16_for_indexer_and_fp8_for_qkv_latent():
    """Verify _attend hands prequantized FP8 to AttentionInputs while handing BF16 to MLA."""
    from sglang.srt.layers.layer_boundary import get_attn_tp_context
    from sglang.srt.models.kimi_k3 import KimiK3DecoderLayer, KimiK3MLAAttention

    observed: dict = {}

    class _RecordingMla(KimiK3MLAAttention):
        def __init__(self):
            torch.nn.Module.__init__(self)

        def prepare_qkv_latent(self, hidden_states, forward_batch):
            observed["latent_input"] = hidden_states
            return hidden_states[0]

        def forward(self, *, hidden_states, positions, forward_batch, zero_allocator):
            observed["attn_input"] = hidden_states
            get_attn_tp_context().fetch_qkv_latent()
            return hidden_states

    class _RecordingLayer(KimiK3DecoderLayer):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.self_attn = _RecordingMla()
            self.next_full_attention_layer_id = None

    layer = _RecordingLayer()
    fb = _make_cp_batch(total_tokens=16, cp_size=4)
    bf16_x = torch.randn((16, 64), dtype=torch.bfloat16)
    fp8_pair = (
        torch.zeros((16, 64), dtype=torch.float8_e4m3fn),
        torch.ones((16, 1), dtype=torch.float32),
    )

    with patch(
        "sglang.srt.models.kimi_k3.maybe_prefetch_next_kimi_full_attention_kv",
        return_value=None,
    ):
        out = layer._attend(
            bf16_x,
            positions=torch.arange(16),
            forward_batch=fb,
            zero_allocator=None,
            prequantized_input=fp8_pair,
        )

    assert observed["latent_input"] is fp8_pair
    assert observed["attn_input"] is bf16_x
    assert not isinstance(observed["attn_input"], tuple)
    assert out is bf16_x


# ---------------------------------------------------------------------------
# SM89+ CUDA / PPU kernel numerical, edge-case, adversarial, and graph tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "H", [7168, 12288]
)  # Exercises both kRegResident=true (<=8192) and false (>8192)
def test_cp_fp8_quant_pack_special_and_tiny_scales_exact(H):
    _require_sm89_cuda()
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8

    torch.manual_seed(31 + H)
    M_local, M_phys = 8, 12
    x = torch.randn(M_local, H, dtype=torch.bfloat16, device="cuda") * 2.5
    x[0].zero_()  # +0.0
    x[1].fill_(-0.0)  # -0.0
    x[2].fill_(1e-35)  # tiny valid scale (~2.23e-38f <= 1e-37f)
    x[3, 0] = 1e-38  # subnormal scale
    x[3, 1:].zero_()
    x[4].fill_(float("inf"))  # +Inf
    x[5].fill_(float("-inf"))  # -Inf
    x[6].fill_(float("nan"))  # all-NaN

    packed = quant_fp8_pack_local(x, M_local, M_phys)
    q_got, s_got = unpack_interleave_fp8(
        packed, hidden_dim=H, cp_size=1, rank_rows=M_phys, total_tokens=M_local
    )
    q_ref, s_ref = sglang_per_token_quant_fp8(x)
    torch.cuda.synchronize()

    assert torch.equal(torch.isinf(s_got), torch.isinf(s_ref)), (
        f"inf mismatch for H={H}"
    )
    assert torch.equal(torch.isnan(s_got), torch.isnan(s_ref)), (
        f"nan mismatch for H={H}"
    )
    finite_mask = torch.isfinite(s_got)
    assert torch.allclose(
        s_got[finite_mask], s_ref[finite_mask], rtol=1e-6, atol=1e-44
    ), f"scale mismatch for H={H}"
    assert (q_got[3].view(torch.uint8) == 0).all(), (
        f"subnormal row 3 produced non-zero/NaN for H={H}"
    )
    non_subnormal = [0, 1, 2, 4, 5, 6, 7]
    q_diff = (
        q_got[non_subnormal].view(torch.uint8).to(torch.int16)
        - q_ref[non_subnormal].view(torch.uint8).to(torch.int16)
    ).abs()
    assert int(q_diff.max().item()) <= 1, f"q mismatch > 1 ULP for H={H}"

    pad_bytes = packed[M_local:].view(torch.uint8)
    assert (pad_bytes == 0).all()


@pytest.mark.parametrize("cp_size", [3, 16])
@pytest.mark.parametrize("idx_dtype", [None, torch.int32, torch.int64])
def test_cp_fp8_unpack_nonpow2_and_gather_index(cp_size, idx_dtype):
    _require_sm89_cuda()
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8

    torch.manual_seed(91 + cp_size)
    H = 7168
    total_tokens = 137
    base, extra = divmod(total_tokens, cp_size)
    lens = [base + int(r < extra) for r in range(cp_size)]
    rank_rows = max(lens)
    x_logical = torch.randn(total_tokens, H, dtype=torch.bfloat16, device="cuda") * 2.0

    packed_shards = []
    for r in range(cp_size):
        raw_r = x_logical[r:total_tokens:cp_size].contiguous()
        packed_shards.append(quant_fp8_pack_local(raw_r, lens[r], rank_rows))
    gathered = torch.cat(packed_shards, dim=0)

    gather_idx = None
    logical_sel = None
    if idx_dtype is not None:
        logical_sel = torch.tensor([0, 17, 63, 136], dtype=torch.long, device="cuda")
        gather_idx = (
            (logical_sel % cp_size) * rank_rows + (logical_sel // cp_size)
        ).to(idx_dtype)

    out_rows = int(gather_idx.shape[0]) if gather_idx is not None else total_tokens
    q_got, s_got = unpack_interleave_fp8(
        gathered,
        hidden_dim=H,
        cp_size=cp_size,
        rank_rows=rank_rows,
        total_tokens=out_rows,
        gather_index=gather_idx,
    )
    ref_in = x_logical[logical_sel] if logical_sel is not None else x_logical
    q_ref, s_ref = sglang_per_token_quant_fp8(ref_in.contiguous())
    torch.cuda.synchronize()

    assert torch.allclose(s_got, s_ref, rtol=1e-6, atol=1e-44)
    q_diff = (
        q_got.view(torch.uint8).to(torch.int16)
        - q_ref.view(torch.uint8).to(torch.int16)
    ).abs()
    assert int(q_diff.max().item()) <= 1

    if idx_dtype is not None:
        oob_idx = torch.tensor(
            [-1, int(gather_idx[0].item()), cp_size * rank_rows],
            dtype=idx_dtype,
            device="cuda",
        )
        q_oob, s_oob = unpack_interleave_fp8(
            gathered,
            hidden_dim=H,
            cp_size=cp_size,
            rank_rows=rank_rows,
            total_tokens=3,
            gather_index=oob_idx,
        )
        torch.cuda.synchronize()
        assert (q_oob[0].view(torch.uint8) == 0).all() and float(s_oob[0].item()) == 0.0
        assert (q_oob[2].view(torch.uint8) == 0).all() and float(s_oob[2].item()) == 0.0
        assert torch.equal(s_oob[1:2], s_got[0:1])
        assert torch.equal(q_oob[1:2].view(torch.uint8), q_got[0:1].view(torch.uint8))


def test_cp_fp8_quant_pack_adversarial_guards():
    _require_sm89_cuda()
    H = 7168
    x = torch.randn(16, H, dtype=torch.bfloat16, device="cuda")
    packed_ok = torch.empty(16, (H + 16) // 2, dtype=torch.bfloat16, device="cuda")

    alias_out = torch.empty(0, dtype=torch.bfloat16, device="cuda")
    alias_out.set_(x.untyped_storage(), 0, (16, (H + 16) // 2), ((H + 16) // 2, 1))
    with pytest.raises(RuntimeError):
        _quant_pack_op(x, alias_out, 16, 16)

    mod = _jit_cp_fp8_allgather_ppu_module()
    with pytest.raises(RuntimeError):
        mod.quant_pack(x, packed_ok, 0, -1)
    bad_empty = torch.empty(0, H + 4, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError):
        mod.quant_pack(
            bad_empty,
            torch.empty(0, (H + 16) // 2, dtype=torch.bfloat16, device="cuda"),
            0,
            0,
        )

    empty_in = torch.empty(0, H, dtype=torch.bfloat16, device="cuda")
    empty_out = quant_fp8_pack_local(empty_in, 0, 0)
    assert empty_out.shape == (0, (H + 16) // 2)


def test_cp_fp8_quant_pack_cuda_graph_nan_poisoned_replay():
    _require_sm89_cuda()
    M, H = 440, 7168
    x = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 2.0
    packed = torch.empty(M, (H + 16) // 2, dtype=torch.bfloat16, device="cuda")

    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        _quant_pack_op(x, packed, M, M)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _quant_pack_op(x, packed, M, M)
    torch.cuda.synchronize()

    for _ in range(10):
        x.copy_(torch.randn_like(x) * 2.0)
        packed.view(torch.uint8).fill_(0x7F)
        g.replay()
        torch.cuda.synchronize()
        ref = quant_fp8_pack_local(x, M, M)
        assert torch.equal(packed.view(torch.uint8), ref.view(torch.uint8))


def test_all_gather_fp8_rank_major():
    _require_sm89_cuda()
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
    from sglang.srt.layers.cp.interleave import all_gather_fp8_rank_major

    torch.manual_seed(42)
    for total_tokens, cp_size, hidden_dim in [
        (256, 16, 7168),
        (137, 16, 7168),
        (64, 1, 7168),
    ]:
        base, extra = divmod(total_tokens, cp_size)
        lens = [base + int(r < extra) for r in range(cp_size)]
        rank_rows = (
            ((max(lens) + cp_size - 1) // cp_size) * cp_size
            if cp_size > 1
            else total_tokens
        )
        x_log = torch.randn(
            (total_tokens, hidden_dim), device="cuda", dtype=torch.bfloat16
        )
        shards, wires, scales = [], [], []
        for r in range(cp_size):
            pad = x_log.new_zeros((rank_rows, hidden_dim))
            pad[: lens[r]] = x_log[r:total_tokens:cp_size]
            qr, sr = sglang_per_token_quant_fp8(pad)
            shards.append(pad)
            wires.append(qr.view(torch.bfloat16))
            scales.append(sr)
        ref_q, ref_s = sglang_per_token_quant_fp8(x_log)

        class _TwoAG:
            world_size, rank_in_group, _call = cp_size, 0, 0

            def all_gather_into_tensor(self, out, inp):
                src = wires if self._call == 0 else scales
                assert torch.equal(inp.view(torch.uint8), src[0].view(torch.uint8))
                out.copy_(torch.cat([inp] + src[1:], dim=0))
                self._call += 1

        with patch(
            "sglang.srt.layers.cp.interleave.is_allocation_symmetric",
            return_value=False,
        ):
            rm_q, rm_s = all_gather_fp8_rank_major(
                shards[0],
                _TwoAG(),
                local_logical_len=lens[0],
                physical_rank_len=rank_rows,
            )
        idx = torch.arange(total_tokens, device="cuda", dtype=torch.long)
        phys = (idx % cp_size) * rank_rows + (idx // cp_size)
        assert (
            rm_q.is_contiguous()
            and rm_s.is_contiguous()
            and torch.equal(rm_q[phys].view(torch.uint8), ref_q.view(torch.uint8))
            and torch.equal(rm_s[phys], ref_s)
        )
    eq, es = all_gather_fp8_rank_major(
        torch.empty((0, 7168), device="cuda", dtype=torch.bfloat16),
        SimpleNamespace(world_size=16, rank_in_group=0),
        local_logical_len=0,
        physical_rank_len=0,
    )
    assert eq.shape == (0, 7168) and es.shape == (0, 1)


def test_interleave_fa_beta_ppu():
    _require_sm89_cuda()
    torch.manual_seed(456)
    for T, cp_size, fa_d, beta_d, pcols in [
        (256, 16, 128, 6, 4608),
        (137, 16, 128, 6, 3072),
        (97, 3, 128, 8, 3072),
        (64, 4, 24, 3, 1024),
    ]:
        rank_rows = _cp_rank_rows(T, cp_size)
        fused_log = torch.randn(
            (T, ((pcols + fa_d + beta_d + 63) // 64) * 64),
            device="cuda",
            dtype=torch.bfloat16,
        )
        fused_rm = _to_rank_major(fused_log, cp_size, rank_rows)
        fa_rm, beta_rm = (
            fused_rm[:, pcols : pcols + fa_d],
            fused_rm[:, pcols + fa_d : pcols + fa_d + beta_d],
        )
        assert interleave_fa_beta_ppu_covered(fa_rm, beta_rm, cp_size, rank_rows, T)
        if fa_d == 24:
            assert not interleave_fa_beta_ppu_covered(
                fa_rm[:, :20], beta_rm, cp_size, rank_rows, T
            )
        fa_out, beta_out = interleave_fa_beta_ppu(fa_rm, beta_rm, cp_size, rank_rows, T)
        assert torch.equal(
            fa_out.view(torch.uint16),
            fused_log[:, pcols : pcols + fa_d].contiguous().view(torch.uint16),
        ) and torch.equal(
            beta_out.view(torch.uint16),
            fused_log[:, pcols + fa_d : pcols + fa_d + beta_d]
            .contiguous()
            .view(torch.uint16),
        )
    efa, eb = interleave_fa_beta_ppu(
        torch.empty((16, 128), device="cuda", dtype=torch.bfloat16),
        torch.empty((16, 6), device="cuda", dtype=torch.bfloat16),
        16,
        1,
        0,
    )
    assert efa.shape == (0, 128) and eb.shape == (0, 6)


def test_kda_gate_norm_interleave_fp8_g_rank_major():
    _require_sm89_cuda()
    from sglang.kernels.ops.attention.fla.layernorm_gated import rms_norm_ref
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8

    torch.manual_seed(789)
    for T, cp_size, H in [(256, 16, 6), (256, 16, 12), (137, 16, 6), (97, 3, 12)]:
        rank_rows = _cp_rank_rows(T, cp_size)
        g_rows, g_dim = cp_size * rank_rows, H * 128
        x_log = torch.randn((T, H, 128), device="cuda", dtype=torch.bfloat16)
        fused_log = torch.randn(
            (T, g_dim * 4 + 256), device="cuda", dtype=torch.bfloat16
        )
        fused_rm = _to_rank_major(fused_log, cp_size, rank_rows)
        g_log, g_rm, w = (
            fused_log[:, 3 * g_dim : 4 * g_dim].unflatten(-1, (H, 128)),
            fused_rm[:, 3 * g_dim : 4 * g_dim].unflatten(-1, (H, 128)),
            torch.randn((128,), device="cuda", dtype=torch.bfloat16),
        )
        assert not kda_gate_norm_interleave_fp8_covered(
            x_log, g_log, w, cp_size, g_rows, g_rank_major=False
        ) and kda_gate_norm_interleave_fp8_covered(
            x_log, g_rm, w, cp_size, g_rows, g_rank_major=True
        )
        gq, gs = kda_gate_norm_interleave_fp8_ppu(
            x_log, g_rm, w, 1e-6, cp_size, g_rows, g_rank_major=True
        )
        ref_y = rms_norm_ref(
            x_log,
            w,
            None,
            z=g_log,
            eps=1e-6,
            norm_before_gate=True,
            activation="sigmoid",
        ).view(T, g_dim)
        _, rs = sglang_per_token_quant_fp8(ref_y)
        idx = torch.arange(T, device="cuda", dtype=torch.long)
        phys = (idx % cp_size) * rank_rows + (idx // cp_size)
        torch.testing.assert_close(gs[phys], rs, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(
            gq[phys].float() * gs[phys], ref_y.float(), rtol=0.15, atol=0.15
        )
    for H in (6, 12):
        tq, ts = kda_gate_norm_interleave_fp8_ppu(
            torch.ones((4, H, 128), device="cuda", dtype=torch.bfloat16),
            torch.full((4, H, 128), -80.0, device="cuda", dtype=torch.bfloat16),
            torch.ones((128,), device="cuda", dtype=torch.bfloat16),
            1e-6,
            2,
            4,
            g_rank_major=True,
        )
        assert torch.all(ts > 0) and torch.all(tq.float() > 400.0)
    eq, es = kda_gate_norm_interleave_fp8_ppu(
        torch.empty((0, 6, 128), device="cuda", dtype=torch.bfloat16),
        torch.empty((0, 6, 128), device="cuda", dtype=torch.bfloat16),
        torch.ones((128,), device="cuda", dtype=torch.bfloat16),
        1e-6,
        16,
        0,
        g_rank_major=True,
    )
    assert eq.shape == (0, 768) and es.shape == (0, 1)


@pytest.mark.skipif(
    os.environ.get("WORLD_SIZE") != "16" or os.environ.get("LOCAL_RANK") is None,
    reason="Run explicitly with torchrun on a 16-rank SAIL group",
)
@pytest.mark.parametrize("total_tokens", [256, 137], ids=["regular", "indexed-tail"])
def test_cp16_fp8_collective(total_tokens, monkeypatch):
    _require_sm89_cuda()
    import torch.distributed as dist

    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
    from sglang.srt.layers.cp import base, interleave

    local_rank = int(os.environ["LOCAL_RANK"])
    assert is_sail() and local_rank < torch.cuda.device_count()
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    assert get_device_sm() >= 89
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    try:
        cp_size, rank = dist.get_world_size(), dist.get_rank()
        assert cp_size == 16
        strategy = interleave.InterleaveCPStrategy(cp_size)
        wire = []

        def gather(out, inp):
            wire.append((tuple(inp.shape), inp.dtype))
            dist.all_gather_into_tensor(out, inp)

        group = SimpleNamespace(world_size=cp_size, all_gather_into_tensor=gather)
        parallel = SimpleNamespace(attn_cp_rank=rank, attn_cp_group=group)
        monkeypatch.setattr(base, "get_parallel", lambda: parallel)
        monkeypatch.setattr(interleave, "get_parallel", lambda: parallel)
        monkeypatch.setattr(interleave, "is_allocation_symmetric", lambda: False)
        monkeypatch.setattr(interleave, "attn_cp_all_gather_into_tensor", gather)

        width, rank_rows = 7168, 16
        rows = torch.arange(total_tokens, device=device)
        cols = torch.arange(width, device=device)
        full = (((cols + rows[:, None] * 7) % 31 - 15) * (rows[:, None] + 1)).to(
            torch.bfloat16
        )
        live_shard = full[rank::cp_size]
        local = full.new_full((rank_rows, width), float("nan"))
        local[: len(live_shard)] = live_shard
        metadata = strategy.build_metadata(total_tokens, [total_tokens])
        metadata.per_rank_logical_token = metadata.per_rank_actual_token
        metadata.per_rank_actual_token = metadata.max_rank_len = [rank_rows] * cp_size
        physical = (rows % cp_size) * rank_rows + rows // cp_size
        if total_tokens % cp_size:
            metadata.gather_index = physical.flip(0).contiguous()
            ref_input = full.flip(0)
        else:
            ref_input = full
        batch = SimpleNamespace(attn_cp_metadata=metadata)
        ref_q, ref_s = sglang_per_token_quant_fp8(ref_input.contiguous())

        for flag, return_bf16 in (("1", False), ("0", False), ("1", True)):
            monkeypatch.setenv("SGLANG_SAIL_CP_QUANT_BEFORE_ALLGATHER", flag)
            wire.clear()
            got = strategy.gather_hidden_states_fp8(
                local, batch, return_bf16=return_bf16
            )
            if return_bf16:
                got, restored = got
                assert torch.equal(restored, ref_input)
            q, scale = got
            wire_width = (width + 16) // 2 if flag == "1" and not return_bf16 else width
            assert wire == [((rank_rows, wire_width), torch.bfloat16)]
            assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))
            assert torch.equal(scale, ref_s)

        if metadata.gather_index is None:
            wire.clear()
            q, scale = strategy.gather_hidden_states_fp8_rank_major(local, batch)
            assert wire == [
                ((rank_rows, width // 2), torch.bfloat16),
                ((rank_rows, 1), torch.float32),
            ]
            assert torch.equal(q.view(torch.uint8)[physical], ref_q.view(torch.uint8))
            assert torch.equal(scale[physical], ref_s)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
