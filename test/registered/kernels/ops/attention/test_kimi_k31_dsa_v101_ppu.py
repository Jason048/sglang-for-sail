# SPDX-License-Identifier: Apache-2.0
"""1-GPU PPU correctness & gating tests for DSA BF16 paged TopK v2 and persistent verify metadata."""

from __future__ import annotations

import logging
import math
import os
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Dict, Optional
from unittest.mock import patch

import pytest
import torch

from sglang.srt.utils import get_device_sm
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=90, suite="extra-test-1-gpu-ppu")


@contextmanager
def temp_env(**updates: Optional[str]):
    saved: Dict[str, Optional[str]] = {k: os.environ.get(k) for k in updates}
    for k, v in updates.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _has_sm89_sail() -> bool:
    return bool(torch.cuda.is_available() and is_sail() and get_device_sm() >= 89)


class _WideTableProbeBackend:
    """Minimal harness to exercise DeepseekSparseAttnBackend wide-table gating."""

    def __init__(
        self,
        *,
        topk_v2: bool,
        max_kv_len: int = 128,
        dsa_fp4_index_k: bool = True,
    ) -> None:
        self.physical_page_size = 64
        self.hisparse_coordinator = None
        self.speculative_num_draft_tokens = 5
        self.dsa_index_kpool = 1
        self.use_fused_topk = True
        self.dsa_fp4_index_k = dsa_fp4_index_k
        self.dsa_topk_backend = SimpleNamespace(
            should_use_topk_v2=lambda: topk_v2,
            is_sgl_kernel=lambda: True,
        )
        self.dsa_index_topk = 2048
        self.max_kv_len = max_kv_len
        self.req_to_token = torch.empty((1, max_kv_len), dtype=torch.int32)
        self._memory_saver_adapter = SimpleNamespace(region=lambda **_: nullcontext())
        self._trtllm_fused_q = False
        self._flashmla_kv_pad_q_in_place = False
        self.dsa_decode_impl = "flashmla_sparse"
        self.device = torch.device("cpu")
        self.real_page_span = 64
        self._multi_ctas_kv_counter_buffer = None

    def _ensure_multi_ctas_kv_counter_capacity(self, num_query_rows: int) -> None:
        return None


def test_env_flags_default_off_and_non_sail_jit_guard() -> None:
    """Both opt-in flags default False and JIT loader fails closed off SAIL."""
    from sglang.kernels.ops.attention.dsv4 import topk as dsv4_topk
    from sglang.srt.environ import envs

    for name in (
        "SGLANG_SAIL_DSA_SPLIT_TOPK_BF16",
        "SGLANG_SAIL_DSA_PERSISTENT_METADATA",
    ):
        field = getattr(envs, name)
        for raw, expected in ((None, False), ("1", True), ("0", False)):
            with temp_env(**{name: raw}):
                assert field.get() is expected

    jit_loader = getattr(
        dsv4_topk._jit_topk_v2_bf16_module,
        "__wrapped__",
        dsv4_topk._jit_topk_v2_bf16_module,
    )
    if hasattr(jit_loader, "cache_clear"):
        jit_loader.cache_clear()
    with patch.object(dsv4_topk, "is_sail", return_value=False):
        with pytest.raises(RuntimeError, match="SAIL/PPU"):
            jit_loader()


def test_dsa_drop_wide_page_table_gating_and_null_guards(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """CPU-safe verification of wide page-table omission guard and null-safe replay."""
    import sglang.srt.layers.attention.dsa.dsa_metadata_manager as dmm
    import sglang.srt.layers.attention.dsa_backend as db
    from sglang.srt.layers.attention.dsa.dsa_backend_mtp_precompute import (
        PrecomputedMetadata,
    )
    from sglang.srt.model_executor.forward_mode import ForwardMode

    def _eval_drop_wide(
        sail_on: bool,
        meta_flag: str,
        algo: str,
        topk_v2: bool,
        split_bf16: str = "0",
        fp4_index: bool = True,
    ) -> tuple[bool, Optional[torch.Tensor], Optional[torch.Tensor]]:
        probe = _WideTableProbeBackend(
            topk_v2=topk_v2, max_kv_len=192, dsa_fp4_index_k=fp4_index
        )
        with (
            temp_env(
                SGLANG_SAIL_DSA_PERSISTENT_METADATA=meta_flag,
                SGLANG_SAIL_DSA_SPLIT_TOPK_BF16=split_bf16,
            ),
            patch.object(db, "_is_sail", sail_on),
            patch.object(db, "_is_hip", False),
            patch.object(db, "is_cuda", return_value=True),
            patch.object(
                db,
                "get_spec",
                return_value=SimpleNamespace(speculative_algorithm=algo),
            ),
        ):
            db.DeepseekSparseAttnBackend.init_cuda_graph_state(
                probe, max_bs=2, max_num_tokens=10
            )
        return (
            probe.dsa_drop_wide_page_table,
            probe.decode_cuda_graph_metadata["page_table"],
            probe.decode_cuda_graph_metadata["real_page_table"],
        )

    # Works both with explicit topk_v2=True and with default PPU topk_v2=False
    # when SGLANG_SAIL_DSA_SPLIT_TOPK_BF16=1 and FP4 indexer (BF16 logits) is on.
    for on_case in (
        (True, "1", "DFLASH", True, "0", True),
        (True, "1", "DFLASH", False, "1", True),
    ):
        drop_on, pt_on, rpt_on = _eval_drop_wide(*on_case)
        assert drop_on is True
        assert pt_on is None
        assert rpt_on is not None and rpt_on.shape == (10, 3)

    for case in (
        (False, "1", "DFLASH", True, "0", True),
        (True, "0", "DFLASH", True, "0", True),
        (True, "1", "EAGLE", True, "0", True),
        (True, "1", "DFLASH", False, "0", True),
        (True, "1", "DFLASH", False, "1", False),
    ):
        drop, pt, rpt = _eval_drop_wide(*case)
        assert drop is False
        assert pt is not None and pt.shape == (10, 192)
        assert rpt is None

    # _graph_page_table_width handles omitted page_table_1 cleanly.
    width_probe = _WideTableProbeBackend(topk_v2=True, max_kv_len=256)
    assert (
        db.DeepseekSparseAttnBackend._graph_page_table_width(
            width_probe, SimpleNamespace(page_table_1=None)
        )
        == 256
    )
    assert (
        db.DeepseekSparseAttnBackend._graph_page_table_width(
            width_probe,
            SimpleNamespace(page_table_1=torch.empty((2, 128), dtype=torch.int32)),
        )
        == 128
    )

    # _copy_base_replay_buffers skips page_table_1 copy cleanly when omitted.
    bs, next_n, num_pages = 2, 3, 4
    expanded = bs * next_n
    for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
        rows = bs if mode == ForwardMode.DECODE else expanded
        precomputed = PrecomputedMetadata(
            cache_seqlens=torch.arange(10, 10 + bs, dtype=torch.int32),
            cu_seqlens_k=torch.tensor([0, 10, 21], dtype=torch.int32),
            req_pool_indices=torch.arange(bs, dtype=torch.int64),
            page_indices=torch.zeros((rows, 16), dtype=torch.int32),
            real_page_table=torch.arange(rows * num_pages, dtype=torch.int32).view(
                rows, num_pages
            ),
            seqlens_expanded=torch.arange(1, 1 + rows, dtype=torch.int32),
            dsa_cache_seqlens=torch.arange(1, 1 + rows, dtype=torch.int32),
            dsa_cu_seqlens_k=torch.arange(0, rows + 1, dtype=torch.int32),
            seqlens_expanded_size=rows,
            max_len=16,
            max_seqlen_k=16,
            flashmla_metadata=None,
        )
        dst = SimpleNamespace(
            cache_seqlens_int32=torch.full((bs,), -1, dtype=torch.int32),
            cu_seqlens_k=torch.zeros(bs + 1, dtype=torch.int32),
            page_table_1=None,
            dsa_cache_seqlens_int32=torch.full((rows,), -1, dtype=torch.int32),
            dsa_seqlens_expanded=torch.full((rows,), -1, dtype=torch.int32),
            dsa_cu_seqlens_k=torch.zeros(rows + 1, dtype=torch.int32),
            real_page_table=torch.full((rows, num_pages), -1, dtype=torch.int32),
            flashmla_metadata=None,
        )
        with (
            patch.object(dmm, "is_cuda", return_value=True),
            patch.object(dmm, "_is_hip", False),
        ):
            dmm.DSAMetadataManagementMixin._copy_base_replay_buffers(
                SimpleNamespace(), bs, dst, precomputed, mode
            )
        assert torch.equal(dst.cache_seqlens_int32, precomputed.cache_seqlens)
        assert torch.equal(dst.real_page_table, precomputed.real_page_table)
        assert torch.equal(dst.dsa_cache_seqlens_int32, precomputed.dsa_cache_seqlens)
        if mode == ForwardMode.TARGET_VERIFY:
            assert torch.equal(dst.dsa_seqlens_expanded, precomputed.seqlens_expanded)


def test_dsa_topk_backend_bf16_v2_dispatch_and_alignment_guards() -> None:
    """Verify DSATopKBackend BF16 v2 routing, default-off isolation, and alignment guards."""
    from sglang.kernels.ops.attention.dsv4 import topk as dsv4_topk
    from sglang.srt.layers.attention.dsa import dsa_topk_backend as tb

    rows, width, topk, page_size = 4, 128, 16, 64
    lengths = torch.tensor([64, 96, 128, 32], dtype=torch.int32)
    real_pt = torch.zeros((rows, width // page_size), dtype=torch.int32)
    meta = SimpleNamespace(
        real_page_table=real_pt,
        page_size=page_size,
        page_table_1=torch.zeros((rows, width), dtype=torch.int32),
        topk_v2_plan=torch.zeros((rows + 1, 2), dtype=torch.int32),
    )
    aligned_bf16 = torch.randn((rows, width), dtype=torch.bfloat16)
    assert aligned_bf16.data_ptr() % 16 == 0 and aligned_bf16.stride(0) % 8 == 0
    misaligned_ptr = torch.randn((rows, width + 8), dtype=torch.bfloat16)[
        :, 1 : width + 1
    ]
    assert misaligned_ptr.data_ptr() % 16 != 0
    misaligned_stride = torch.randn((rows, width + 2), dtype=torch.bfloat16)[:, :width]
    assert misaligned_stride.stride(0) % 8 != 0

    def _run_dispatch(
        logits: torch.Tensor,
        *,
        sail_on: bool,
        split_flag: str,
        v2_flag: str = "1",
        with_real_pt: bool = True,
    ) -> tuple[int, int]:
        call_meta = SimpleNamespace(
            real_page_table=real_pt if with_real_pt else None,
            page_size=page_size,
            page_table_1=meta.page_table_1,
            topk_v2_plan=meta.topk_v2_plan,
        )
        with (
            temp_env(
                SGLANG_DSA_FUSE_TOPK="1",
                SGLANG_OPT_USE_TOPK_V2=v2_flag,
                SGLANG_SAIL_DSA_SPLIT_TOPK_BF16=split_flag,
            ),
            patch.object(tb, "is_sail", return_value=sail_on),
            patch.object(dsv4_topk, "topk_transform_paged_v2_bf16") as bf16_mock,
            patch.object(
                tb,
                "_topk_transform_v2_paged",
                return_value=torch.zeros((rows, topk), dtype=torch.int32),
            ) as fp32_v2_mock,
        ):
            tb.DSATopKBackend.SGL_KERNEL.topk_transform(
                logits=logits,
                lengths=lengths,
                topk=topk,
                topk_transform_method=tb.TopkTransformMethod.PAGED,
                attn_metadata=call_meta,
            )
        return bf16_mock.call_count, fp32_v2_mock.call_count

    # Active SAIL + opt-in + aligned BF16 routes to fused BF16 v2 paged kernel.
    assert _run_dispatch(aligned_bf16, sail_on=True, split_flag="1") == (1, 0)
    # Default-off flag preserves stock FP32 v2 path.
    assert _run_dispatch(aligned_bf16, sail_on=True, split_flag="0") == (0, 1)
    # Non-SAIL stays strictly isolated from SAIL BF16 v2 kernel.
    assert _run_dispatch(aligned_bf16, sail_on=False, split_flag="1") == (0, 1)
    # Misaligned base pointer or row stride falls back cleanly.
    assert _run_dispatch(misaligned_ptr, sail_on=True, split_flag="1") == (0, 1)
    assert _run_dispatch(misaligned_stride, sail_on=True, split_flag="1") == (0, 1)
    # FP32 logits stay on stock FP32 v2 path even when BF16 flag is enabled.
    assert _run_dispatch(aligned_bf16.float(), sail_on=True, split_flag="1") == (0, 1)


def _assert_topk_exact(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    logical_topk: torch.Tensor,
    physical_topk: torch.Tensor,
    block_table: torch.Tensor,
    page_size: int = 64,
    topk: int = 2048,
) -> None:
    valid = (logical_topk >= 0) & (logical_topk < block_table.shape[1] * page_size)
    safe = torch.where(valid, logical_topk, 0)
    ref_phys = torch.where(
        valid,
        torch.gather(block_table, 1, (safe // page_size).long()) * page_size
        + (safe % page_size),
        -1,
    ).to(torch.int32)
    assert torch.equal(physical_topk, ref_phys)

    for r, kv_len in enumerate(seq_lens.tolist()):
        n = min(topk, kv_len)
        assert (logical_topk[r, n:] == -1).all()
        assert (physical_topk[r, n:] == -1).all()
        if n == 0:
            continue
        sel = logical_topk[r, :n]
        assert int(sel.min().item()) >= 0
        assert int(sel.max().item()) < kv_len
        assert torch.unique(sel).numel() == n
        row_scores = logits[r, :kv_len].float()
        ref_vals, _ = torch.topk(row_scores, k=n, sorted=True)
        got_vals = row_scores[sel.long()].sort(descending=True).values
        assert torch.equal(got_vals, ref_vals)
        if kv_len > n:
            cutoff = ref_vals[-1]
            strictly_above = torch.nonzero(row_scores > cutoff, as_tuple=False).squeeze(
                -1
            )
            assert set(strictly_above.cpu().tolist()).issubset(set(sel.cpu().tolist()))


def _invert_paged_indices(
    physical_topk: torch.Tensor, block_table: torch.Tensor, page_size: int
) -> torch.Tensor:
    num_pages = block_table.shape[1]
    inv = torch.empty_like(block_table).scatter_(
        1,
        block_table.long(),
        torch.arange(num_pages, dtype=torch.int32, device=block_table.device).expand_as(
            block_table
        ),
    )
    return torch.where(
        physical_topk >= 0,
        inv.gather(1, (physical_topk.clamp(min=0) // page_size).long()) * page_size
        + (physical_topk.clamp(min=0) % page_size),
        -1,
    ).to(torch.int32)


def test_topk_v2_bf16_paged_numerical_parity_ties_sentinels_and_1m(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Exactness of topk_v2_bf16.cuh::transform_paged across short, 1M, ties, and -inf."""
    if not _has_sm89_sail():
        pytest.skip("SM89+ SAIL PPU required")

    from sglang.kernels.ops.attention.dsv4 import topk as dsv4_topk

    dev, page_size, topk = torch.device("cuda"), 64, 2048
    torch.manual_seed(2026)

    dsv4_topk._LOGGED_OPT_HITS.discard("SGLANG_SAIL_DSA_SPLIT_TOPK_BF16")
    with (
        temp_env(SGLANG_SAIL_DSA_SPLIT_TOPK_BF16="1"),
        caplog.at_level(logging.INFO, logger=dsv4_topk.__name__),
    ):
        # 1) Register-short (<=8192), register-long (16384), streaming (32768), and 1M span.
        for width, seq_vals in (
            (8_192, [0, 1, 63, 2048, 2049, 8_191, 8_192]),
            (16_384, [0, 512, 2048, 8_193, 16_384]),
            (32_768, [0, 64, 2048, 2049, 16_385, 32_768]),
            (1_048_704, [0, 63, 2049, 131_072, 1_048_500]),
        ):
            rows, num_pages = len(seq_vals), math.ceil(width / page_size)
            logits = torch.randn((rows, width), dtype=torch.bfloat16, device=dev)
            # Poison columns past seq_len with +inf to verify boundary masking.
            for r, kv_len in enumerate(seq_vals):
                if kv_len < width:
                    logits[r, kv_len:] = float("inf")
            seq_lens = torch.tensor(seq_vals, dtype=torch.int32, device=dev)
            block_table = torch.stack(
                [
                    torch.randperm(num_pages, dtype=torch.int32, device=dev)
                    for _ in range(rows)
                ]
            )
            out_log = torch.full((rows, topk), -999, dtype=torch.int32, device=dev)
            out_fused = torch.full((rows, topk), -999, dtype=torch.int32, device=dev)
            dsv4_topk.topk_transform_paged_v2_bf16(
                logits, seq_lens, None, out_log, page_size
            )
            dsv4_topk.topk_transform_paged_v2_bf16(
                logits, seq_lens, block_table, out_fused, page_size
            )
            torch.cuda.synchronize()
            assert not (out_log == -999).any() and not (out_fused == -999).any()
            fused_log = _invert_paged_indices(out_fused, block_table, page_size)
            _assert_topk_exact(
                logits, seq_lens, fused_log, out_fused, block_table, page_size, topk
            )
            # Also verify page_tables=None logical output matches exact top-k.
            log_phys = torch.where(
                out_log >= 0,
                block_table.gather(1, (out_log.clamp(min=0) // page_size).long())
                * page_size
                + (out_log.clamp(min=0) % page_size),
                -1,
            ).to(torch.int32)
            _assert_topk_exact(
                logits, seq_lens, out_log, log_phys, block_table, page_size, topk
            )

        # 2) Heavy ties (>8192 overflow of smem candidate cache), -inf/+inf sentinels,
        # signed zeros (-0.0/+0.0), and 16B-aligned strided view (stride > width).
        width, pad = 24_576, 64
        padded = torch.full(
            (4, width + pad), float("-inf"), dtype=torch.bfloat16, device=dev
        )
        logits_edge = padded[:, :width]
        assert logits_edge.stride(0) == width + pad and logits_edge.stride(0) % 8 == 0
        # Row 0: massive tie at 1.0 (>8192 tied elements) + 128 strict winners at 2.0.
        logits_edge[0].fill_(1.0)
        logits_edge[0, 17:145] = 2.0
        # Row 1: mostly -inf sentinels with 1024 finite values and 16 +inf sentinels.
        logits_edge[1, :1024] = torch.linspace(
            -3.0, 3.0, 1024, dtype=torch.bfloat16, device=dev
        )
        logits_edge[1, 5000:5016] = float("inf")
        # Row 2: signed zeros (-0.0 and +0.0) + small positive/negative subnormals/normals.
        logits_edge[2, ::2] = torch.tensor(-0.0, dtype=torch.bfloat16, device=dev)
        logits_edge[2, 1::2] = torch.tensor(0.0, dtype=torch.bfloat16, device=dev)
        logits_edge[2, 100:600] = 0.0625
        # Row 3: all -inf sentinels.
        logits_edge[3].fill_(float("-inf"))

        edge_lens = torch.tensor(
            [width, width - 37, 16_384, 4096], dtype=torch.int32, device=dev
        )
        num_pages = width // page_size
        block_table = torch.stack(
            [torch.randperm(num_pages, dtype=torch.int32, device=dev) for _ in range(4)]
        )
        out_edge = torch.full((4, topk), -999, dtype=torch.int32, device=dev)
        dsv4_topk.topk_transform_paged_v2_bf16(
            logits_edge, edge_lens, block_table, out_edge, page_size
        )
        torch.cuda.synchronize()
        edge_log = _invert_paged_indices(out_edge, block_table, page_size)
        _assert_topk_exact(
            logits_edge, edge_lens, edge_log, out_edge, block_table, page_size, topk
        )

    opt_hits = [
        rec.message
        for rec in caplog.records
        if "[OPT_HIT] SGLANG_SAIL_DSA_SPLIT_TOPK_BF16" in rec.message
    ]
    assert len(opt_hits) == 1


def test_persistent_metadata_verify_1m_v2p_and_cross_length_replay(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Bit-exactness of SGLANG_SAIL_DSA_PERSISTENT_METADATA at 1M, v2p, and replay."""
    if not _has_sm89_sail():
        pytest.skip("SM89+ SAIL PPU required")

    from sglang.kernels.ops.attention.dsa import metadata as dsa_meta

    dev, page_size, next_n, topk, max_seqlen_k = (
        torch.device("cuda"),
        64,
        5,
        2048,
        1_048_585,
    )
    het = [0, 63, 64, 65, 131_008, 131_071, 131_072, 160_000, 1_048_500]
    bs = len(het)
    expanded = bs * next_n
    max_pages = math.ceil(max_seqlen_k / page_size)
    num_pool_rows = bs + 6
    pages_base = (
        torch.arange(max_pages, dtype=torch.int32, device=dev)[None, :]
        + torch.arange(num_pool_rows, dtype=torch.int32, device=dev)[:, None] * 17
        + 3
    )
    req_to_tok = torch.full(
        (num_pool_rows, max_seqlen_k), -1, dtype=torch.int32, device=dev
    )
    req_to_tok[:, torch.arange(0, max_seqlen_k, page_size, device=dev)] = (
        pages_base * page_size
    )

    specs = (
        ("cache_seqlens", (bs,), -99),
        ("cu_seqlens_k", (bs + 1,), -99),
        ("seqlens_expanded", (expanded,), -99),
        ("dsa_cache_seqlens", (expanded,), -99),
        ("dsa_cu_seqlens_k", (expanded + 1,), -99),
        ("real_page_table", (expanded, max_pages), -777),
        ("paged_mqa_ctx_lens_2d", (bs, next_n), -99),
    )

    def _run_once(
        flag: str,
        seq_vals: list[int],
        req_vals: list[int],
        *,
        out: Optional[Dict[str, torch.Tensor]] = None,
        v2p: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if out is None:
            out = {
                k: torch.full(s, fill, dtype=torch.int32, device=dev)
                for k, s, fill in specs
            }
        seq_lens = torch.tensor(seq_vals, dtype=torch.int32, device=dev)
        req_pool = torch.tensor(req_vals, dtype=torch.int32, device=dev)
        with temp_env(SGLANG_SAIL_DSA_PERSISTENT_METADATA=flag):
            dsa_meta.fused_dsa_target_verify_metadata(
                seq_lens=seq_lens,
                req_pool_indices=req_pool,
                req_to_token=req_to_tok,
                page_table_1=None,
                bs=bs,
                max_seqlen_k=max_seqlen_k,
                dsa_index_topk=topk,
                physical_page_size=page_size,
                next_n=next_n,
                v2p=v2p,
                **out,
            )
        torch.cuda.synchronize()
        return out

    def _assert_parity(
        out_fused: Dict[str, torch.Tensor],
        out_ref: Dict[str, torch.Tensor],
        seq_vals: list[int],
    ) -> None:
        for k in (
            "cache_seqlens",
            "cu_seqlens_k",
            "seqlens_expanded",
            "dsa_cache_seqlens",
            "dsa_cu_seqlens_k",
            "paged_mqa_ctx_lens_2d",
        ):
            assert torch.equal(out_fused[k], out_ref[k]), f"Mismatch on {k}"
        rpt_fused = out_fused["real_page_table"]
        rpt_ref = out_ref["real_page_table"]
        for r, s_len in enumerate(seq_vals):
            live = min(math.ceil((s_len + next_n) / page_size), max_pages)
            for d in range(next_n):
                row = r * next_n + d
                assert torch.equal(rpt_fused[row, :live], rpt_ref[row, :live]), (
                    f"Page-table mismatch at req={r}, draft={d}, live={live}"
                )

    req_a = [bs + 2 - i for i in range(bs)]
    dsa_meta._LOGGED_OPT_HITS.discard("SGLANG_SAIL_DSA_PERSISTENT_METADATA")
    with caplog.at_level(logging.INFO, logger=dsa_meta.__name__):
        # 1) 1M heterogeneous parity (no v2p).
        out_ref = _run_once("0", het, req_a)
        out_fused = _run_once("1", het, req_a)
        _assert_parity(out_fused, out_ref, het)

        # 2) Virtual-to-physical (v2p) parity including unmapped (-1) pages.
        num_v_pages = int(pages_base.max().item()) + 1
        v2p = (
            torch.arange(num_v_pages, dtype=torch.int64, device=dev) * 3 + 5
        ) % num_v_pages
        v2p[::19] = -1
        out_ref_v2p = _run_once("0", het, req_a, v2p=v2p)
        out_fused_v2p = _run_once("1", het, req_a, v2p=v2p)
        _assert_parity(out_fused_v2p, out_ref_v2p, het)

        # 3) Cross-length in-place CUDA-graph-style replay safety on reused buffers:
        #    long -> short -> medium with distinct req_pool_indices.
        shared_bufs = {
            k: torch.full(s, fill, dtype=torch.int32, device=dev)
            for k, s, fill in specs
        }
        replay_schedule = (
            (het, req_a),
            ([0, 1, 5, 63, 64, 65, 128, 255, 512], list(range(bs))),
            (
                [1024, 65, 131_072, 0, 262_144, 63, 8192, 65_536, 524_288],
                [(i + 3) % num_pool_rows for i in range(bs)],
            ),
        )
        for seq_vals, req_vals in replay_schedule:
            _run_once("1", seq_vals, req_vals, out=shared_bufs)
            ref_step = _run_once("0", seq_vals, req_vals)
            _assert_parity(shared_bufs, ref_step, seq_vals)

    opt_hits = [
        rec.message
        for rec in caplog.records
        if "[OPT_HIT] SGLANG_SAIL_DSA_PERSISTENT_METADATA" in rec.message
    ]
    assert len(opt_hits) == 1
