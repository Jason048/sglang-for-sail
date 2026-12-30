# SPDX-License-Identifier: Apache-2.0
"""Raw-ring KDA ReplaySSM verify, lazy commit, async overlap & UnifiedPool tests on SAIL SM89."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import List, Optional
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.utils import get_device_sm
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=120, suite="extra-test-1-gpu-ppu")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_sail() and get_device_sm() >= 89),
    reason="SAIL KDA ReplaySSM raw-ring tests require SM89+ SAIL PPU",
)


@dataclass
class _MockSpecState:
    conv: List[torch.Tensor]
    temporal: torch.Tensor
    intermediate_conv_window: List[torch.Tensor]
    replayssm_rawv: torch.Tensor
    replayssm_rawk: torch.Tensor
    replayssm_g: torch.Tensor
    replayssm_beta: torch.Tensor
    _is_unified_mamba_pool: bool = False


def _make_verify_inputs(
    total_tokens: int, H: int, device: torch.device, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    return tuple(
        torch.randn(s, dtype=torch.bfloat16, device=device, generator=g) * 0.5
        for s in (
            (1, total_tokens, H, 128),
            (1, total_tokens, H, 128),
            (1, total_tokens, H, 128),
            (1, total_tokens, H, 128),
            (1, total_tokens, H),
        )
    )


def _make_tracks(B: int, device: torch.device, *pairs):
    tr = torch.full((B,), -1, dtype=torch.int32, device=device)
    st = torch.full((B,), -1, dtype=torch.int32, device=device)
    for row, slot, step in pairs:
        tr[row], st[row] = slot, step
    return tr, st


def _ref_kda_verify_and_write_raw_ring(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    indices: torch.Tensor,
    rawv: torch.Tensor,
    rawk: torch.Tensor,
    g_ring: torch.Tensor,
    beta_ring: torch.Tensor,
    lower_bound: float,
    ring_indices: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    draft_token_num: Optional[int] = None,
) -> torch.Tensor:
    """Reference FP32 recurrence matching v1.0.1 Triton verify and raw-ring writes."""
    B = int(indices.numel())
    N = int(q.shape[1])
    L = int(rawv.shape[-2])
    out = torch.zeros_like(q)
    scale = 128.0**-0.5
    exp_A = torch.exp(A_log.float())  # [H]
    dt_f = dt_bias.float()  # [H, 128]
    for batch in range(B):
        if query_start_loc is not None:
            t0 = int(query_start_loc[batch].item())
            t1 = int(query_start_loc[batch + 1].item())
            seq_T = max(0, min(t1 - t0, N - t0))
            if draft_token_num is not None:
                seq_T = min(seq_T, draft_token_num)
        else:
            seq_T = N // B
            t0 = batch * seq_T
        slot = int(indices[batch].item())
        if slot < 0 or slot >= state.shape[0] or seq_T <= 0:
            continue
        rslot = int(ring_indices[batch].item()) if ring_indices is not None else slot
        h = state[slot].float().clone()  # [H, 128, 128]
        for step in range(seq_T):
            tok = t0 + step
            qf = q[0, tok].float()  # [H, 128]
            kf = k[0, tok].float()
            vf = v[0, tok].float()
            af = a[0, tok].float()
            bf = b[0, tok].float()  # [H]
            g_t = lower_bound * torch.sigmoid(exp_A[:, None] * (af + dt_f))
            beta_t = torch.sigmoid(bf)
            if 0 <= rslot < rawv.shape[0] and step < L:
                rawv[rslot, :, step, :] = v[0, tok]
                rawk[rslot, :, step, :] = k[0, tok]
                g_ring[rslot, :, step, :] = g_t
                beta_ring[rslot, :, step] = beta_t
            qn = qf / torch.sqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6) * scale
            kn = kf / torch.sqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
            h = h * torch.exp(g_t)[:, None, :]
            proj = (h * kn[:, None, :]).sum(dim=-1)  # [H, 128]
            u = beta_t[:, None] * (vf - proj)
            h = h + u[:, :, None] * kn[:, None, :]
            y = (h * qn[:, None, :]).sum(dim=-1)
            out[0, tok] = y.to(torch.bfloat16)
    return out


def _ref_raw_ring_commit(
    state: torch.Tensor,
    rawv: torch.Tensor,
    rawk: torch.Tensor,
    g_ring: torch.Tensor,
    beta_ring: torch.Tensor,
    indices: torch.Tensor,
    accepts: torch.Tensor,
    tracks: Optional[torch.Tensor] = None,
    steps: Optional[torch.Tensor] = None,
    ring_indices: Optional[torch.Tensor] = None,
    null_block_id: int = -1,
) -> torch.Tensor:
    out = state.clone()
    HV = state.shape[2]
    HK = rawk.shape[2]
    group = HV // HK
    L = rawv.shape[-2]
    for b in range(indices.shape[0]):
        slot = int(indices[b].item())
        n = min(int(accepts[b].item()), L)
        if slot <= null_block_id or slot >= state.shape[1] or n <= 0:
            continue
        rslot = int(ring_indices[b].item()) if ring_indices is not None else slot
        if rslot < 0 or rslot >= rawv.shape[1]:
            continue
        tr = int(tracks[b].item()) if tracks is not None else null_block_id
        ts = int(steps[b].item()) if steps is not None else -1
        h = out[:, slot].float()  # [Layers, HV, 128, 128]
        for t in range(n):
            k_raw = rawk[:, rslot, :, t, :].float()  # [Layers, HK, 128]
            if group > 1:
                k_raw = k_raw.repeat_interleave(group, dim=1)
            kn = k_raw / torch.sqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + 1e-6)
            d = torch.exp(g_ring[:, rslot, :, t, :].float())  # [Layers, HV, 128]
            v_t = rawv[:, rslot, :, t, :].float()  # [Layers, HV, 128]
            beta_t = beta_ring[:, rslot, :, t].float()  # [Layers, HV]
            h = h * d.unsqueeze(-2)
            proj = (h * kn.unsqueeze(-2)).sum(dim=-1)
            u = beta_t.unsqueeze(-1) * (v_t - proj)
            h = h + u.unsqueeze(-1) * kn.unsqueeze(-2)
            if tr > null_block_id and t == ts:
                out[:, tr] = h.to(out.dtype)
        out[:, slot] = h.to(out.dtype)
    return out


class _RawRingKdaHarness:
    def __init__(
        self,
        *,
        layers: int = 2,
        slots: int = 96,
        H: int = 12,
        T: int = 7,
        L: int = 16,
        D: int = 0,
        conv_slots: int = 33,
        state_dtype: torch.dtype = torch.float32,
        seed: int = 0,
    ):
        from sglang.kernels.jit import kda_replayssm_ppu as kda

        torch.manual_seed(seed)
        dev = torch.device("cuda:0")
        self.kda = kda
        self.device = dev
        self.layers = layers
        self.slots = slots
        self.H = H
        self.T = T
        self.L = L
        self.lb = -5.0
        self.state_dtype = state_dtype
        self.A_log = torch.randn((layers, H), dtype=torch.float32, device=dev) * 0.2
        self.dt_bias = (
            torch.randn((layers, H, 128), dtype=torch.float32, device=dev) * 0.2
        )
        self.state_init = (
            torch.randn((layers, slots, H, 128, 128), dtype=state_dtype, device=dev)
            * 0.2
        )
        self.state_ref = self.state_init.clone()
        self.state_lazy = self.state_init.clone()
        self.rawv_ref = torch.zeros(
            (layers, slots, H, L, 128), dtype=torch.bfloat16, device=dev
        )
        self.rawk_ref = torch.zeros(
            (layers, slots, H, L, 128), dtype=torch.bfloat16, device=dev
        )
        self.g_ref = torch.zeros(
            (layers, slots, H, L, 128), dtype=torch.float32, device=dev
        )
        self.beta_ref = torch.zeros(
            (layers, slots, H, L), dtype=torch.float32, device=dev
        )
        self.rawv_lazy = torch.zeros_like(self.rawv_ref)
        self.rawk_lazy = torch.zeros_like(self.rawk_ref)
        self.g_lazy = torch.zeros_like(self.g_ref)
        self.beta_lazy = torch.zeros_like(self.beta_ref)
        self.tbl = kda.get_or_create_lazy_commit_table(
            self.state_lazy, num_slots=slots, reset=True
        )
        kda.reset_lazy_verify_call_count(dev)
        self.conv_ref = self.conv_lazy = self.inter_ref = self.inter_lazy = (
            self.spec_lazy
        ) = None
        if D > 0:
            self.conv_lazy = torch.randn(
                (layers, slots, 3, D), dtype=torch.bfloat16, device=dev
            )
            self.conv_ref = self.conv_lazy.clone()
            self.inter_lazy = torch.zeros(
                (layers, conv_slots, T, 3, D), dtype=torch.bfloat16, device=dev
            )
            self.inter_ref = torch.zeros_like(self.inter_lazy)
            self.spec_lazy = _MockSpecState(
                conv=[self.conv_lazy],
                temporal=self.state_lazy,
                intermediate_conv_window=[self.inter_lazy],
                replayssm_rawv=self.rawv_lazy,
                replayssm_rawk=self.rawk_lazy,
                replayssm_g=self.g_lazy,
                replayssm_beta=self.beta_lazy,
            )

    def verify(
        self,
        q,
        k,
        v,
        a,
        b,
        idx,
        *,
        lazy: bool,
        mp=None,
        ref: bool = False,
        allow_lazy: bool = True,
        ring_indices=None,
        query_start_loc=None,
        draft_token_num=None,
    ):
        if mp is not None:
            mp.setenv("SGLANG_SAIL_KDA_VERIFY_TC_WY", "1")
            mp.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1" if lazy else "0")
        st, rv, rk, gr, bt = (
            (self.state_ref, self.rawv_ref, self.rawk_ref, self.g_ref, self.beta_ref)
            if ref
            else (
                self.state_lazy,
                self.rawv_lazy,
                self.rawk_lazy,
                self.g_lazy,
                self.beta_lazy,
            )
        )
        return [
            self.kda.target_verify(
                q=q,
                k=k,
                v=v,
                a=a,
                b=b,
                A_log=self.A_log[l],
                dt_bias=self.dt_bias[l],
                ssm_states=st[l],
                cache_indices=idx,
                rawv=rv[l],
                rawk=rk[l],
                g_ring=gr[l],
                beta_ring=bt[l],
                lower_bound=self.lb,
                ring_indices=ring_indices,
                query_start_loc=query_start_loc,
                draft_token_num=draft_token_num,
                allow_lazy=allow_lazy,
            )
            for l in range(self.layers)
        ]

    def step_ref(
        self,
        q,
        k,
        v,
        a,
        b,
        idx,
        acc,
        mp,
        *,
        tr=None,
        st=None,
        active_idx=None,
        last_step=None,
        inter_data=None,
    ):
        from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
            fused_conv_window_scatter_with_mask,
        )

        outs = self.verify(q, k, v, a, b, idx, lazy=False, mp=mp, ref=True)
        ia = active_idx if active_idx is not None else idx
        self.kda.commit(
            self.state_ref,
            self.rawv_ref,
            self.rawk_ref,
            self.g_ref,
            self.beta_ref,
            ia,
            acc,
            tr,
            st,
        )
        if inter_data is not None:
            self.inter_ref.copy_(inter_data)
            self.inter_lazy.copy_(inter_data)
            fused_conv_window_scatter_with_mask(
                self.conv_ref, self.inter_ref, ia, last_step
            )
            if tr is not None:
                fused_conv_window_scatter_with_mask(
                    self.conv_ref, self.inter_ref, tr, st
                )
        return outs


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("T", [2, 4, 7, 8])
def test_raw_ring_tc_wy_verify_and_triton_ppu_commit_parity(
    monkeypatch, state_dtype, T
):
    """Verify TC-WY raw-ring writer matches reference and is 100% ABI-compatible with
    both upstream Triton commit and PPU C++ raw-ring commit (at v1.0.1 default L=16)."""
    from sglang.kernels.jit import kda_replayssm_ppu as kda
    from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import (
        commit_kda_replayssm_spec_all_layers,
    )

    monkeypatch.setenv("SGLANG_SAIL_KDA_VERIFY_TC_WY", "1")
    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "0")
    device = torch.device("cuda:0")
    layers, slots, H, L, B = 2, 48, 12, 16, 8
    torch.manual_seed(100 + T)
    A_log = torch.randn((layers, H), dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn((layers, H, 128), dtype=torch.float32, device=device) * 0.2
    state_init = (
        torch.randn((layers, slots, H, 128, 128), dtype=state_dtype, device=device)
        * 0.2
    )
    q, k, v, a, b = _make_verify_inputs(B * T, H, device, seed=200 + T)
    indices = torch.arange(1, B + 1, dtype=torch.int32, device=device)
    indices[-1] = -1
    accepts = torch.randint(1, T + 1, (B,), dtype=torch.int32, device=device)
    tracks, steps = _make_tracks(B, device, (0, 32, 0), (3, 33, int(accepts[3]) - 1))

    rawv_tc = torch.zeros(
        (layers, slots, H, L, 128), dtype=torch.bfloat16, device=device
    )
    rawk_tc = torch.zeros(
        (layers, slots, H, L, 128), dtype=torch.bfloat16, device=device
    )
    g_tc = torch.zeros((layers, slots, H, L, 128), dtype=torch.float32, device=device)
    beta_tc = torch.zeros((layers, slots, H, L), dtype=torch.float32, device=device)
    rawv_ref = torch.zeros_like(rawv_tc)
    rawk_ref = torch.zeros_like(rawk_tc)
    g_ref = torch.zeros_like(g_tc)
    beta_ref = torch.zeros_like(beta_tc)

    for l in range(layers):
        out_ref = _ref_kda_verify_and_write_raw_ring(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=A_log[l],
            dt_bias=dt_bias[l],
            state=state_init[l],
            indices=indices,
            rawv=rawv_ref[l],
            rawk=rawk_ref[l],
            g_ring=g_ref[l],
            beta_ring=beta_ref[l],
            lower_bound=-5.0,
        )
        out_tc = kda.target_verify(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=A_log[l],
            dt_bias=dt_bias[l],
            ssm_states=state_init[l],
            cache_indices=indices,
            rawv=rawv_tc[l],
            rawk=rawk_tc[l],
            g_ring=g_tc[l],
            beta_ring=beta_tc[l],
            lower_bound=-5.0,
            allow_lazy=False,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out_tc.float(), out_ref.float(), rtol=2e-2, atol=2e-2
        )
        assert torch.equal(rawv_tc[l], rawv_ref[l])
        assert torch.equal(rawk_tc[l], rawk_ref[l])
        torch.testing.assert_close(g_tc[l], g_ref[l], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(beta_tc[l], beta_ref[l], rtol=1e-4, atol=1e-4)

    # Cross-ABI proof: commit TC-WY raw rings with BOTH Triton commit AND PPU commit.
    state_triton = state_init.clone()
    state_ppu = state_init.clone()
    commit_kda_replayssm_spec_all_layers(
        checkpoint_state=state_triton,
        rawv_cache=rawv_tc,
        rawk_cache=rawk_tc,
        gk_cache=g_tc,
        beta_cache=beta_tc,
        ssm_state_indices=indices,
        accept_lens=accepts,
        max_cache_len=L,
        num_k_heads=H,
        mamba_track_indices=tracks,
        mamba_steps_to_track=steps,
        null_block_id=-1,
    )
    kda.commit(
        state_ppu,
        rawv_tc,
        rawk_tc,
        g_tc,
        beta_tc,
        indices,
        accepts,
        tracks,
        steps,
        None,
        -1,
    )
    torch.cuda.synchronize()
    tol = 1e-4 if state_dtype == torch.float32 else 1e-2
    torch.testing.assert_close(
        state_ppu.float(), state_triton.float(), rtol=1e-3, atol=tol
    )


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_ragged_unequal_length_verify_and_request_ring(monkeypatch, state_dtype):
    """Unequal-length ragged verify (`query_start_loc` + uncovered tail rows) and
    request-scoped `ring_indices` match exact reference for every accept_len."""
    from sglang.kernels.jit import kda_replayssm_ppu as kda

    monkeypatch.setenv("SGLANG_SAIL_KDA_VERIFY_TC_WY", "1")
    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "0")
    device = torch.device("cuda:0")
    verify_lens = [1, 4, 2, 7, 3, 8, 5, 6]
    B = len(verify_lens)
    draft_token_num = 8
    tail_pad = 5
    total_tokens = sum(verify_lens) + tail_pad
    layers, slots, ring_slots, H, L = 2, 32, 16, 12, 16
    torch.manual_seed(303)

    qsl = torch.tensor(
        [0] + [sum(verify_lens[: i + 1]) for i in range(B)],
        dtype=torch.int32,
        device=device,
    )
    indices = torch.arange(2, B + 2, dtype=torch.int32, device=device)
    ring_indices = torch.arange(1, B + 1, dtype=torch.int32, device=device)
    A_log = torch.randn((layers, H), dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn((layers, H, 128), dtype=torch.float32, device=device) * 0.2
    state_init = (
        torch.randn((layers, slots, H, 128, 128), dtype=state_dtype, device=device)
        * 0.2
    )
    q, k, v, a, b = _make_verify_inputs(total_tokens, H, device, seed=304)

    rawv_got = torch.zeros(
        (layers, ring_slots, H, L, 128), dtype=torch.bfloat16, device=device
    )
    rawk_got = torch.zeros(
        (layers, ring_slots, H, L, 128), dtype=torch.bfloat16, device=device
    )
    g_got = torch.zeros(
        (layers, ring_slots, H, L, 128), dtype=torch.float32, device=device
    )
    beta_got = torch.zeros(
        (layers, ring_slots, H, L), dtype=torch.float32, device=device
    )
    rawv_ref = torch.zeros_like(rawv_got)
    rawk_ref = torch.zeros_like(rawk_got)
    g_ref = torch.zeros_like(g_got)
    beta_ref = torch.zeros_like(beta_got)

    for l in range(layers):
        out_ref = _ref_kda_verify_and_write_raw_ring(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=A_log[l],
            dt_bias=dt_bias[l],
            state=state_init[l],
            indices=indices,
            rawv=rawv_ref[l],
            rawk=rawk_ref[l],
            g_ring=g_ref[l],
            beta_ring=beta_ref[l],
            lower_bound=-5.0,
            ring_indices=ring_indices,
            query_start_loc=qsl,
            draft_token_num=draft_token_num,
        )
        out_got = kda.target_verify(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=A_log[l],
            dt_bias=dt_bias[l],
            ssm_states=state_init[l],
            cache_indices=indices,
            rawv=rawv_got[l],
            rawk=rawk_got[l],
            g_ring=g_got[l],
            beta_ring=beta_got[l],
            lower_bound=-5.0,
            ring_indices=ring_indices,
            query_start_loc=qsl,
            draft_token_num=draft_token_num,
            allow_lazy=False,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out_got.float(), out_ref.float(), rtol=2e-2, atol=2e-2
        )
        assert (out_got[:, sum(verify_lens) :] == 0).all()
        assert torch.equal(rawv_got[l], rawv_ref[l])
        assert torch.equal(rawk_got[l], rawk_ref[l])

    accepts = torch.tensor(verify_lens, dtype=torch.int32, device=device)
    state_got = state_init.clone()
    kda.commit(
        state_got,
        rawv_got,
        rawk_got,
        g_got,
        beta_got,
        indices,
        accepts,
        None,
        None,
        ring_indices,
        -1,
    )
    state_ref = _ref_raw_ring_commit(
        state_init,
        rawv_ref,
        rawk_ref,
        g_ref,
        beta_ref,
        indices,
        accepts,
        ring_indices=ring_indices,
    )
    torch.cuda.synchronize()
    tol = 1e-4 if state_dtype == torch.float32 else 1e-2
    torch.testing.assert_close(
        state_got.float(), state_ref.float(), rtol=1e-3, atol=tol
    )


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("capture_lazy", [True, False], ids=["lazy", "eager"])
def test_acceptance_input_4_slot_reuse_and_cuda_graph_replay(
    monkeypatch, request, state_dtype, capture_lazy
):
    """Acceptance Input #4: lazy verify -> finish request & immediately reuse its freed
    slot -> replay captured CUDA graph with zero state bleed into the new request."""
    from sglang.kernels.ops.attention.linear import kda_replayssm_spec_decode as kda_sd
    from sglang.srt.mem_cache.memory_pool import _LazyCommitSafeMambaSlotAllocator

    B, active_bs, D = 32, 24, 256
    h = _RawRingKdaHarness(
        layers=2,
        slots=48,
        H=12,
        T=7,
        L=16,
        D=D,
        conv_slots=B + 1,
        state_dtype=state_dtype,
        seed=404,
    )
    h.kda.clear_captured_graph_lazy_state(h.device)
    request.addfinalizer(lambda: h.kda.clear_captured_graph_lazy_state(h.device))
    request.addfinalizer(
        lambda: kda_sd.wait_pending_kda_commit(h.device, flush_lazy=True)
    )

    alloc = _LazyCommitSafeMambaSlotAllocator(
        size=active_bs,
        device=str(h.device),
        temporal=h.state_lazy,
        clear_slots_in_table=True,
    )
    active_slots = alloc.alloc(active_bs)
    assert active_slots is not None and alloc.available_size() == 0

    idx_buf = torch.full((B,), -1, dtype=torch.int32, device=h.device)
    idx_buf[:active_bs] = active_slots.to(torch.int32)
    q_buf, k_buf, v_buf, a_buf, b_buf = _make_verify_inputs(
        B * h.T, h.H, h.device, seed=410
    )

    monkeypatch.setenv("SGLANG_SAIL_KDA_VERIFY_TC_WY", "1")
    monkeypatch.setenv("SGLANG_SAIL_KDA_COMMIT_OVERLAP", "1" if capture_lazy else "0")
    h.verify(
        q_buf, k_buf, v_buf, a_buf, b_buf, idx_buf, lazy=capture_lazy, mp=monkeypatch
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_outs = h.verify(
            q_buf, k_buf, v_buf, a_buf, b_buf, idx_buf, lazy=capture_lazy
        )
    assert h.kda.get_captured_graph_is_lazy(h.device, B) is capture_lazy

    if not capture_lazy:
        lookup = Mock(wraps=h.kda.get_captured_graph_is_lazy)
        monkeypatch.setattr(h.kda, "get_captured_graph_is_lazy", lookup)

    h.state_lazy.copy_(h.state_init)
    h.state_ref.copy_(h.state_init)
    h.kda.get_or_create_lazy_commit_table(h.state_lazy, num_slots=h.slots, reset=True)

    # Step 1: replay graph and commit (records pending lazy commits when capture_lazy=True).
    q1, k1, v1, a1, b1 = _make_verify_inputs(B * h.T, h.H, h.device, seed=411)
    for dst, src in zip((q_buf, k_buf, v_buf, a_buf, b_buf), (q1, k1, v1, a1, b1)):
        dst.copy_(src)
    accepts1 = torch.randint(
        1, h.T + 1, (active_bs,), dtype=torch.int32, device=h.device
    )
    accepts1[0] = 5
    inter1 = torch.randn(
        (h.layers, B + 1, h.T, 3, D), dtype=torch.bfloat16, device=h.device
    )
    outs_ref1 = h.step_ref(
        q1,
        k1,
        v1,
        a1,
        b1,
        idx_buf,
        accepts1,
        monkeypatch,
        active_idx=idx_buf[:active_bs],
        last_step=accepts1 - 1,
        inter_data=inter1,
    )
    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
    if capture_lazy:
        kda_sd.wait_pending_kda_commit(
            h.device, flush_lazy=False, mark_ring_mutated=True
        )
    else:
        h.kda.clear_last_verify_lazy(h.device)
        lookup.reset_mock()
    graph.replay()
    kda_sd.commit_kda_replayssm_after_verify(
        spec_state=h.spec_lazy,
        state_batch_indices=idx_buf[:active_bs],
        accept_lens=accepts1,
        last_correct_step_indices=accepts1 - 1,
        verify_batch_size=B,
        draft_token_num=h.T,
    )
    if not capture_lazy:
        lookup.assert_called_once_with(idx_buf[:active_bs].device, B)
    assert h.kda.has_pending_lazy_commit(h.device) is capture_lazy
    torch.cuda.synchronize()
    for l in range(h.layers):
        torch.testing.assert_close(
            graph_outs[l][:, : active_bs * h.T].float(),
            outs_ref1[l][:, : active_bs * h.T].float(),
            rtol=2e-2,
            atol=2e-2,
        )

    # Step 2: finish request 0, immediately free slot_r, re-alloc exact same slot_r,
    # and initialize brand-new request state in slot_r.
    slot_r = active_slots[:1]
    alloc.free(slot_r)
    reused = alloc.alloc(1)
    assert reused is not None and int(reused.item()) == int(slot_r.item())
    r_id = int(reused.item())
    # Verify old request 0's pending commit was flushed and cleared before reuse.
    assert int(h.tbl.pending_accept[r_id].item()) == 0
    fresh_state = (
        torch.randn((h.layers, h.H, 128, 128), dtype=state_dtype, device=h.device) * 0.3
    )
    h.state_lazy[:, r_id].copy_(fresh_state)
    h.state_ref[:, r_id].copy_(fresh_state)

    # Step 3: replay graph with the brand-new request in slot_r and surviving requests
    # in the remaining slots; assert zero state bleed on slot_r and exact parity on all.
    q2, k2, v2, a2, b2 = _make_verify_inputs(B * h.T, h.H, h.device, seed=412)
    for dst, src in zip((q_buf, k_buf, v_buf, a_buf, b_buf), (q2, k2, v2, a2, b2)):
        dst.copy_(src)
    accepts2 = torch.randint(
        1, h.T + 1, (active_bs,), dtype=torch.int32, device=h.device
    )
    inter2 = torch.randn(
        (h.layers, B + 1, h.T, 3, D), dtype=torch.bfloat16, device=h.device
    )
    outs_ref2 = h.step_ref(
        q2,
        k2,
        v2,
        a2,
        b2,
        idx_buf,
        accepts2,
        monkeypatch,
        active_idx=idx_buf[:active_bs],
        last_step=accepts2 - 1,
        inter_data=inter2,
    )
    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
    if capture_lazy:
        kda_sd.wait_pending_kda_commit(
            h.device, flush_lazy=False, mark_ring_mutated=True
        )
    else:
        h.kda.clear_last_verify_lazy(h.device)
    graph.replay()
    kda_sd.commit_kda_replayssm_after_verify(
        spec_state=h.spec_lazy,
        state_batch_indices=idx_buf[:active_bs],
        accept_lens=accepts2,
        last_correct_step_indices=accepts2 - 1,
        verify_batch_size=B,
        draft_token_num=h.T,
    )
    kda_sd.wait_pending_kda_commit(h.device, flush_lazy=True)
    torch.cuda.synchronize()

    tol = 1e-3 if state_dtype == torch.float32 else 2e-2
    for l in range(h.layers):
        torch.testing.assert_close(
            graph_outs[l][:, : active_bs * h.T].float(),
            outs_ref2[l][:, : active_bs * h.T].float(),
            rtol=2e-2,
            atol=2e-2,
        )
    torch.testing.assert_close(
        h.state_lazy[:, r_id].float(), h.state_ref[:, r_id].float(), rtol=1e-2, atol=tol
    )
    torch.testing.assert_close(
        h.state_lazy[:, active_slots.long()].float(),
        h.state_ref[:, active_slots.long()].float(),
        rtol=1e-2,
        atol=tol,
    )
    assert torch.equal(h.conv_lazy, h.conv_ref)


@pytest.mark.parametrize("mode", ["async_overlap", "lazy_defer"])
def test_pla_compatible_raw_ring_with_ppu_commit_and_overlap(
    monkeypatch, request, mode
):
    """Even when TC-WY is OFF (e.g. PLA or Triton wrote the raw ring), PPU async
    raw-ring commit overlap and PPU lazy-commit deferral commit accurately."""
    from sglang.kernels.ops.attention.linear import kda_replayssm_spec_decode as kda_sd

    B, D = 24, 128
    h = _RawRingKdaHarness(
        layers=2,
        slots=32,
        H=12,
        T=6,
        L=16,
        D=D,
        conv_slots=33,
        state_dtype=torch.float32,
        seed=505,
    )
    request.addfinalizer(
        lambda: kda_sd.wait_pending_kda_commit(h.device, flush_lazy=True)
    )
    monkeypatch.setenv("SGLANG_SAIL_KDA_VERIFY_TC_WY", "0")
    monkeypatch.setenv("SGLANG_SAIL_PLA_CUDA", "0")
    monkeypatch.setenv(
        "SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1" if mode == "lazy_defer" else "0"
    )
    monkeypatch.setenv(
        "SGLANG_SAIL_KDA_COMMIT_OVERLAP", "1" if mode == "async_overlap" else "0"
    )

    idx = torch.arange(1, B + 1, dtype=torch.int32, device=h.device)
    acc = torch.randint(1, h.T + 1, (B,), dtype=torch.int32, device=h.device)
    q, k, v, a, b = _make_verify_inputs(B * h.T, h.H, h.device, seed=506)
    inter = torch.randn(
        (h.layers, 33, h.T, 3, D), dtype=torch.bfloat16, device=h.device
    )
    h.inter_lazy.copy_(inter)
    h.inter_ref.copy_(inter)

    # Populate raw ring via reference writer (same ABI as PLA & Triton verify).
    for l in range(h.layers):
        _ref_kda_verify_and_write_raw_ring(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=h.A_log[l],
            dt_bias=h.dt_bias[l],
            state=h.state_lazy[l],
            indices=idx,
            rawv=h.rawv_lazy[l],
            rawk=h.rawk_lazy[l],
            g_ring=h.g_lazy[l],
            beta_ring=h.beta_lazy[l],
            lower_bound=h.lb,
        )
    expected_state = _ref_raw_ring_commit(
        h.state_init, h.rawv_lazy, h.rawk_lazy, h.g_lazy, h.beta_lazy, idx, acc
    )
    kda_sd.commit_kda_replayssm_after_verify(
        spec_state=h.spec_lazy,
        state_batch_indices=idx,
        accept_lens=acc,
        last_correct_step_indices=acc - 1,
        verify_batch_size=B,
        draft_token_num=h.T,
    )
    if mode == "async_overlap":
        assert h.device.index in h.kda.get_kda_replayssm_state().pending_commit_events
        assert not h.kda.has_pending_lazy_commit(h.device)
    else:
        assert h.kda.has_pending_lazy_commit(h.device)

    kda_sd.wait_pending_kda_commit(h.device, flush_lazy=True)
    torch.cuda.synchronize()
    assert not h.kda.has_pending_lazy_commit(h.device)
    torch.testing.assert_close(
        h.state_lazy.float(), expected_state.float(), rtol=1e-4, atol=1e-4
    )


def test_unified_pool_enforces_eager_commit_without_frozen_error(monkeypatch, request):
    """UnifiedPool marks frozen MambaPool.SpeculativeState without FrozenInstanceError
    and forces eager commit even when lazy-commit + overlap flags are enabled."""
    from sglang.kernels.ops.attention.linear import kda_replayssm_spec_decode as kda_sd
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        _is_unified_mamba_pool_guard,
    )
    from sglang.srt.mem_cache.kv.alloc.band import Band
    from sglang.srt.mem_cache.kv.memory.arena import ArenaBand, KVArena
    from sglang.srt.mem_cache.memory_pool import MambaPool
    from sglang.srt.mem_cache.unified_memory_pool import _wire_mamba_slot_allocator

    B = 24
    h = _RawRingKdaHarness(
        layers=1,
        slots=B + 1,
        H=12,
        T=5,
        L=16,
        D=128,
        conv_slots=B + 1,
        state_dtype=torch.float32,
        seed=606,
    )
    row_bytes = h.state_lazy[0, 0].numel() * h.state_lazy.element_size()
    arena = KVArena(
        bands=[
            ArenaBand(
                name="mamba",
                entry_bytes=row_bytes,
                unit_entries=1,
                grow_direction="down",
                zero_on_handout=False,
            )
        ],
        total_bytes=h.slots * row_bytes,
        sink_bytes=row_bytes,
        device=str(h.device),
    )
    band = Band(
        arena=arena, sub_pool_name="mamba", device=str(h.device), is_id_owner=True
    )
    temporal = arena.entries("mamba").view(torch.float32).view_as(h.state_lazy)
    temporal.copy_(h.state_init)
    h.state_lazy = temporal
    spec_state = MambaPool.SpeculativeState(
        conv=[h.conv_lazy],
        temporal=temporal,
        intermediate_ssm=None,
        intermediate_conv_window=[h.inter_lazy],
        replayssm_rawv=h.rawv_lazy,
        replayssm_rawk=h.rawk_lazy,
        replayssm_g=h.g_lazy,
        replayssm_beta=h.beta_lazy,
    )
    pool = SimpleNamespace(mamba_cache=spec_state, size=B)
    state = SimpleNamespace(pool=pool)
    slots = _wire_mamba_slot_allocator(
        mamba_end=band,
        state=state,
        device=str(h.device),
        take=band.alloc,
        fits=lambda n: band.available_size() >= n,
        estimate=band.available_size,
    )
    assert state.slots is slots and pool.mamba_cache is spec_state
    layer_state = spec_state.at_layer_idx(0)
    assert layer_state._is_unified_mamba_pool
    assert _is_unified_mamba_pool_guard(pool, layer_state, None)

    virtual = slots.alloc(B)
    assert virtual is not None and slots.available_size() == 0
    physical = slots.translate(virtual).to(torch.int32)

    def cleanup():
        kda_sd.wait_pending_kda_commit(h.device, flush_lazy=True)
        h.kda.clear_last_verify_lazy(h.device)

    request.addfinalizer(cleanup)
    inputs = _make_verify_inputs(B * h.T, h.H, h.device, seed=607)
    accepts = torch.arange(B, dtype=torch.int32, device=h.device) % h.T + 1
    inter_data = torch.randn_like(h.inter_lazy)
    ref = h.step_ref(
        *inputs,
        physical,
        accepts,
        monkeypatch,
        last_step=accepts - 1,
        inter_data=inter_data,
    )
    monkeypatch.setenv("SGLANG_SAIL_KDA_VERIFY_TC_WY", "1")
    monkeypatch.setenv("SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT", "1")
    monkeypatch.setenv("SGLANG_SAIL_KDA_COMMIT_OVERLAP", "1")
    got = h.verify(*inputs, physical, lazy=True, allow_lazy=False)
    assert h.kda.get_last_verify_lazy(h.device) is False
    assert h.kda.get_lazy_verify_call_count(h.device) == 0

    kda_sd.commit_kda_replayssm_after_verify(
        spec_state=spec_state,
        state_batch_indices=physical,
        accept_lens=accepts,
        last_correct_step_indices=accepts - 1,
        verify_batch_size=B,
        draft_token_num=h.T,
    )
    assert not h.kda.has_pending_lazy_commit(h.device)
    assert h.device.index not in h.kda.get_kda_replayssm_state().pending_commit_events
    torch.cuda.synchronize()
    torch.testing.assert_close(got[0].float(), ref[0].float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(
        h.state_lazy.float(), h.state_ref.float(), rtol=1e-4, atol=1e-4
    )
    assert torch.equal(h.conv_lazy, h.conv_ref)
