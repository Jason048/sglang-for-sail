"""SAIL SM89 KDA ReplaySSM raw-ring verification and accepted-prefix state recovery."""

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.custom_op import register_custom_op
from sglang.srt.utils.device import is_sail

logger = logging.getLogger(__name__)

_KDA_FUSED_LAZY_COMMIT_MIN_BS = 24
_KDA_MAX_FOLD_STEPS = 8
_MAX_SELECTIVE_FLUSH_SLOTS = 256
_INT_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
_STATE_DTYPES = (torch.bfloat16, torch.float32)
_LOGGED_OPT_HITS: set[str] = set()


@dataclass
class _LazyCommitTable:
    pending_accept: torch.Tensor
    pending_track: torch.Tensor
    pending_track_step: torch.Tensor
    compact_slots: torch.Tensor
    compact_accepts: torch.Tensor
    compact_tracks: torch.Tensor
    compact_track_steps: torch.Tensor
    compact_count: torch.Tensor
    _pending_accept_buf: torch.Tensor
    _pending_track_buf: torch.Tensor
    _pending_track_step_buf: torch.Tensor
    temporal: Optional[torch.Tensor] = None
    rawv: Optional[torch.Tensor] = None
    rawk: Optional[torch.Tensor] = None
    g_ring: Optional[torch.Tensor] = None
    beta_ring: Optional[torch.Tensor] = None
    has_pending: bool = False
    ring_mutated_by_lazy_verify: bool = False


def _reset_table(tbl: _LazyCommitTable, *, zero_buffers: bool = False) -> None:
    if zero_buffers:
        tbl._pending_accept_buf.zero_()
        tbl._pending_track_buf.fill_(-1)
        tbl._pending_track_step_buf.fill_(-1)
    tbl.has_pending = False
    tbl.ring_mutated_by_lazy_verify = False
    tbl.temporal = tbl.rawv = tbl.rawk = tbl.g_ring = tbl.beta_ring = None


@dataclass
class _SailKdaReplaySsmState:
    """Runtime-owned KDA ReplaySSM lazy-commit scratch and async-commit registries."""

    lazy_commit_tables: dict[tuple[int, int, int], _LazyCommitTable] = field(
        default_factory=dict
    )
    has_pending_lazy_commit: dict[int, bool] = field(default_factory=dict)
    last_verify_lazy: dict[int, bool] = field(default_factory=dict)
    ring_mutated_by_lazy_verify: dict[int, bool] = field(default_factory=dict)
    lazy_verify_call_count: dict[int, int] = field(default_factory=dict)
    captured_graph_is_lazy: dict[tuple[int, int], bool] = field(default_factory=dict)
    commit_streams: dict[int, Any] = field(default_factory=dict)
    pending_commit_events: dict[int, Any] = field(default_factory=dict)

    def reset(self) -> None:
        """Drain pending async/lazy KDA commits and release all GPU tensor refs."""
        capturing = bool(
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        if not capturing:
            for dev_idx in list(self.pending_commit_events):
                ev = self.pending_commit_events.pop(dev_idx, None)
                if ev is not None and torch.cuda.is_available():
                    try:
                        torch.cuda.current_stream(dev_idx).wait_event(ev)
                    except RuntimeError as exc:
                        logger.debug(
                            "Ignoring KDA commit event wait error on reset: %s", exc
                        )
            for dev_idx, pending in list(self.has_pending_lazy_commit.items()):
                if pending and not self.ring_mutated_by_lazy_verify.get(dev_idx, False):
                    try:
                        flush_pending_kda_commit(dev_idx)
                    except RuntimeError as exc:
                        logger.debug(
                            "Ignoring KDA lazy-commit flush error on reset: %s", exc
                        )
        for tbl in self.lazy_commit_tables.values():
            _reset_table(tbl)
        for store in (
            self.lazy_commit_tables,
            self.has_pending_lazy_commit,
            self.last_verify_lazy,
            self.ring_mutated_by_lazy_verify,
            self.lazy_verify_call_count,
            self.captured_graph_is_lazy,
            self.pending_commit_events,
            self.commit_streams,
        ):
            store.clear()


def _peek_kda_state() -> Optional[_SailKdaReplaySsmState]:
    from sglang.srt.runtime_context import get_resources

    return get_resources().sail_kda_replayssm_state


def get_kda_replayssm_state() -> _SailKdaReplaySsmState:
    from sglang.srt.runtime_context import get_resources

    resources = get_resources()
    state = resources.sail_kda_replayssm_state
    if state is None:
        state = _SailKdaReplaySsmState()
        resources.sail_kda_replayssm_state = state
    return state


def has_any_pending_lazy_commit() -> bool:
    state = _peek_kda_state()
    return state is not None and bool(state.has_pending_lazy_commit)


def _is_pp_gt_1() -> bool:
    try:
        from sglang.srt.runtime_context import get_parallel

        return get_parallel().pp_size > 1
    except (RuntimeError, ValueError, AttributeError) as exc:
        logger.debug("PP size unavailable: %s", exc)
        return False


def kda_verify_tc_wy_enabled() -> bool:
    """Whether SAIL SM89 TC-WY KDA verify (mode 1) is enabled."""
    from sglang.srt.environ import envs

    return is_sail() and bool(envs.SGLANG_SAIL_KDA_VERIFY_TC_WY.get())


def kda_fused_lazy_commit_enabled() -> bool:
    """Whether SAIL KDA lazy-commit deferral/fusion is enabled."""
    from sglang.srt.environ import envs

    return (
        is_sail()
        and bool(envs.SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT.get())
        and not _is_pp_gt_1()
    )


def _resolve_cuda_dev_idx(
    device=None, temporal: Optional[torch.Tensor] = None
) -> Optional[int]:
    if device is None and temporal is not None:
        device = temporal.device
    if device is None:
        return torch.cuda.current_device() if torch.cuda.is_available() else None
    if isinstance(device, int):
        return device
    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    if dev.index is not None:
        return dev.index
    return torch.cuda.current_device() if torch.cuda.is_available() else None


def _iter_tables(
    state: _SailKdaReplaySsmState, dev_idx: int, temporal: Optional[torch.Tensor] = None
) -> list[_LazyCommitTable]:
    target_ptr = (
        int(temporal.untyped_storage().data_ptr()) if temporal is not None else None
    )
    return [
        tbl
        for (k_dev, k_ptr, _), tbl in list(state.lazy_commit_tables.items())
        if k_dev == dev_idx and (target_ptr is None or k_ptr == target_ptr)
    ]


def _refresh_device_flags(
    state: _SailKdaReplaySsmState, dev_idx: int, *, clear_last_verify: bool = False
) -> None:
    dev_tables = _iter_tables(state, dev_idx)
    if any(tbl.has_pending for tbl in dev_tables):
        state.has_pending_lazy_commit[dev_idx] = True
    else:
        state.has_pending_lazy_commit.pop(dev_idx, None)
    state.ring_mutated_by_lazy_verify[dev_idx] = any(
        tbl.has_pending and tbl.ring_mutated_by_lazy_verify for tbl in dev_tables
    )
    if clear_last_verify:
        state.last_verify_lazy.pop(dev_idx, None)


def set_last_verify_lazy(device, enabled: bool) -> None:
    dev_idx = _resolve_cuda_dev_idx(device)
    if dev_idx is not None:
        get_kda_replayssm_state().last_verify_lazy[dev_idx] = bool(enabled)


def clear_last_verify_lazy(device=None) -> None:
    state = _peek_kda_state()
    if state is None:
        return
    if device is None:
        state.last_verify_lazy.clear()
    elif (dev_idx := _resolve_cuda_dev_idx(device)) is not None:
        state.last_verify_lazy.pop(dev_idx, None)


def get_last_verify_lazy(device) -> Optional[bool]:
    state = _peek_kda_state()
    dev_idx = _resolve_cuda_dev_idx(device) if state is not None else None
    return state.last_verify_lazy.get(dev_idx) if dev_idx is not None else None


def set_ring_mutated_by_lazy_verify(
    device, mutated: bool, *, temporal: Optional[torch.Tensor] = None
) -> None:
    dev_idx = _resolve_cuda_dev_idx(device, temporal)
    if dev_idx is None:
        return
    flag = bool(mutated)
    state = _peek_kda_state()
    if state is None:
        if not flag:
            return
        state = get_kda_replayssm_state()
    for tbl in _iter_tables(state, dev_idx, temporal):
        tbl.ring_mutated_by_lazy_verify = flag
    state.ring_mutated_by_lazy_verify[dev_idx] = any(
        tbl.has_pending and tbl.ring_mutated_by_lazy_verify
        for tbl in _iter_tables(state, dev_idx)
    )


def is_lazy_verify_ring_mutated(
    device=None, *, temporal: Optional[torch.Tensor] = None
) -> bool:
    state = _peek_kda_state()
    dev_idx = _resolve_cuda_dev_idx(device, temporal) if state is not None else None
    if dev_idx is None:
        return False
    if temporal is not None:
        return any(
            tbl.ring_mutated_by_lazy_verify
            for tbl in _iter_tables(state, dev_idx, temporal)
        )
    return bool(state.ring_mutated_by_lazy_verify.get(dev_idx, False))


def get_lazy_verify_call_count(device=None) -> int:
    state = _peek_kda_state()
    dev_idx = _resolve_cuda_dev_idx(device) if state is not None else None
    return (
        int(state.lazy_verify_call_count.get(dev_idx, 0)) if dev_idx is not None else 0
    )


def reset_lazy_verify_call_count(device=None) -> None:
    state = _peek_kda_state()
    if state is None:
        return
    if device is None:
        state.lazy_verify_call_count.clear()
    elif (dev_idx := _resolve_cuda_dev_idx(device)) is not None:
        state.lazy_verify_call_count[dev_idx] = 0


def set_captured_graph_is_lazy(device, batch_size: int, is_lazy: bool) -> None:
    dev_idx = _resolve_cuda_dev_idx(device)
    if dev_idx is not None:
        get_kda_replayssm_state().captured_graph_is_lazy[(dev_idx, int(batch_size))] = (
            bool(is_lazy)
        )


def get_captured_graph_is_lazy(device, batch_size: int) -> Optional[bool]:
    state = _peek_kda_state()
    dev_idx = _resolve_cuda_dev_idx(device) if state is not None else None
    return (
        state.captured_graph_is_lazy.get((dev_idx, int(batch_size)))
        if dev_idx is not None
        else None
    )


def clear_captured_graph_lazy_state(device=None) -> None:
    state = _peek_kda_state()
    if state is None:
        return
    if device is None:
        state.captured_graph_is_lazy.clear()
    elif (dev_idx := _resolve_cuda_dev_idx(device)) is not None:
        for key in [k for k in state.captured_graph_is_lazy if k[0] == dev_idx]:
            state.captured_graph_is_lazy.pop(key, None)


def _check_raw_ring_layout(
    temporal: Optional[torch.Tensor],
    rawv: Optional[torch.Tensor],
    rawk: Optional[torch.Tensor],
    g_ring: Optional[torch.Tensor],
    beta_ring: Optional[torch.Tensor],
    *,
    multi_layer: bool,
    require_same_heads: bool = False,
    require_slot_indexed: bool = False,
) -> bool:
    if any(t is None for t in (temporal, rawv, rawk, g_ring, beta_ring)):
        return False
    expected_state_ndim = 5 if multi_layer else 4
    expected_beta_ndim = 4 if multi_layer else 3
    if (
        not temporal.is_cuda
        or temporal.dtype not in _STATE_DTYPES
        or temporal.ndim != expected_state_ndim
        or temporal.shape[-2:] != (128, 128)
        or temporal.stride()[-3:] != (128 * 128, 128, 1)
    ):
        return False
    st_bpe = temporal.element_size()
    if (temporal.data_ptr() % 16) != 0:
        return False
    if multi_layer:
        if (temporal.stride(0) * st_bpe) % 16 != 0 or (
            temporal.stride(1) * st_bpe
        ) % 16 != 0:
            return False
        layers, slots, hv = (
            int(temporal.shape[0]),
            int(temporal.shape[1]),
            int(temporal.shape[2]),
        )
    else:
        if (temporal.stride(0) * st_bpe) % 16 != 0:
            return False
        layers, slots, hv = 1, int(temporal.shape[0]), int(temporal.shape[1])

    if (
        rawv.ndim != expected_state_ndim
        or rawk.ndim != expected_state_ndim
        or g_ring.ndim != expected_state_ndim
        or beta_ring.ndim != expected_beta_ndim
    ):
        return False
    if (
        rawv.dtype != torch.bfloat16
        or rawk.dtype != torch.bfloat16
        or g_ring.dtype != torch.float32
        or beta_ring.dtype != torch.float32
    ):
        return False
    if any(t.device != temporal.device for t in (rawv, rawk, g_ring, beta_ring)):
        return False

    slot_dim = 1 if multi_layer else 0
    head_dim = 2 if multi_layer else 1
    ring_slots = int(rawv.shape[slot_dim])
    hk = int(rawk.shape[head_dim])
    ring_len = int(rawv.shape[-2])
    if hv <= 0 or hk <= 0 or (hv % hk) != 0 or not (1 <= ring_len <= 32):
        return False
    if require_same_heads and hk != hv:
        return False
    if require_slot_indexed and ring_slots != slots:
        return False

    lead = (layers, ring_slots) if multi_layer else (ring_slots,)
    if (
        tuple(rawv.shape) != (*lead, hv, ring_len, 128)
        or tuple(rawk.shape) != (*lead, hk, ring_len, 128)
        or tuple(g_ring.shape) != (*lead, hv, ring_len, 128)
        or tuple(beta_ring.shape) != (*lead, hv, ring_len)
    ):
        return False
    if (
        rawv.stride()[-3:] != (ring_len * 128, 128, 1)
        or rawk.stride()[-3:] != (ring_len * 128, 128, 1)
        or g_ring.stride()[-3:] != (ring_len * 128, 128, 1)
        or beta_ring.stride()[-2:] != (ring_len, 1)
    ):
        return False
    for t in (rawv, rawk, g_ring):
        bpe = t.element_size()
        if (t.data_ptr() % 16) != 0 or (t.stride(0) * bpe) % 16 != 0:
            return False
        if multi_layer and (t.stride(1) * bpe) % 16 != 0:
            return False
    return True


def can_use_raw_ring_ppu_commit(
    temporal: Optional[torch.Tensor],
    rawv: Optional[torch.Tensor],
    rawk: Optional[torch.Tensor],
    g_ring: Optional[torch.Tensor],
    beta_ring: Optional[torch.Tensor],
) -> bool:
    """Whether multi-layer raw-ring PPU C++ commit can run on these tensors."""
    if not is_sail():
        return False
    return _check_raw_ring_layout(
        temporal,
        rawv,
        rawk,
        g_ring,
        beta_ring,
        multi_layer=True,
        require_same_heads=False,
        require_slot_indexed=False,
    )


def can_use_sail_tc_wy_verify(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    rawv: Optional[torch.Tensor],
    rawk: Optional[torch.Tensor],
    g_ring: Optional[torch.Tensor],
    beta_ring: Optional[torch.Tensor],
    draft_token_num: Optional[int],
    lower_bound: Optional[float],
    retrieve_parent_token=None,
) -> bool:
    """Check whether per-layer raw-ring TC-WY verify (mode 1) can execute."""
    if (
        not kda_verify_tc_wy_enabled()
        or retrieve_parent_token is not None
        or lower_bound is None
        or draft_token_num is None
        or not (1 <= int(draft_token_num) <= _KDA_MAX_FOLD_STEPS)
    ):
        return False
    if (
        q.ndim != 4
        or q.shape[0] != 1
        or q.shape[3] != 128
        or k.shape != q.shape
        or v.shape != q.shape
        or q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
        or a.dtype != torch.bfloat16
        or b.dtype != torch.bfloat16
        or A_log.dtype != torch.float32
        or dt_bias.dtype != torch.float32
    ):
        return False
    if not _check_raw_ring_layout(
        ssm_states,
        rawv,
        rawk,
        g_ring,
        beta_ring,
        multi_layer=False,
        require_same_heads=True,
        require_slot_indexed=False,
    ):
        return False
    if int(rawv.shape[-2]) < int(draft_token_num):
        return False
    if int(q.shape[2]) != int(ssm_states.shape[1]):
        return False
    for t in (q, k, v):
        if (
            t.stride(2) != 128
            or t.stride(3) != 1
            or (t.data_ptr() % 8) != 0
            or (t.stride(1) % 4) != 0
        ):
            return False
    if (v.data_ptr() % 16) != 0 or (v.stride(1) % 8) != 0:
        return False
    return True


def is_kda_lazy_verify_eligible(
    *,
    batch_size: int,
    in_capture: bool = False,
    rewritten_idle: bool = False,
    topk: int = 0,
    is_target_verify: bool = True,
    ragged_verify_layout=None,
    retrieve_parent_token=None,
    ring_indices=None,
    ssm_states: Optional[torch.Tensor] = None,
    rawv: Optional[torch.Tensor] = None,
    rawk: Optional[torch.Tensor] = None,
    g_ring: Optional[torch.Tensor] = None,
    beta_ring: Optional[torch.Tensor] = None,
    require_raw_ring: bool = False,
    draft_token_num: Optional[int] = None,
    require_draft_token_num: bool = False,
    ring_len: Optional[int] = None,
    lower_bound: Optional[float] = None,
    check_lower_bound: bool = False,
    q: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    dt_f32: Optional[torch.Tensor] = None,
    device=None,
    check_captured_graph: bool = False,
    allow_lazy: bool = True,
) -> bool:
    """Single deterministic eligibility predicate for fused KDA lazy-verify.

    Only TC-WY verify (``SGLANG_SAIL_KDA_VERIFY_TC_WY=1``) fuses Phase-0 lazy
    commits inside verify. When TC-WY is off (e.g. PLA or Triton verify),
    this returns False so pending commits flush before the next verify runs.
    """
    if (
        not allow_lazy
        or in_capture
        or rewritten_idle
        or topk > 1
        or not is_target_verify
        or ragged_verify_layout is not None
        or retrieve_parent_token is not None
        or ring_indices is not None
        or not is_sail()
        or _is_pp_gt_1()
        or (require_raw_ring and rawv is None)
    ):
        return False
    if not kda_verify_tc_wy_enabled():
        return False
    if check_captured_graph:
        dev = (
            device
            if device is not None
            else (ssm_states.device if ssm_states is not None else None)
        )
        captured = get_captured_graph_is_lazy(dev, int(batch_size))
        if captured is not None:
            return captured
    if (
        not kda_fused_lazy_commit_enabled()
        or int(batch_size) < _KDA_FUSED_LAZY_COMMIT_MIN_BS
    ):
        return False
    if require_draft_token_num and draft_token_num is None:
        return False
    if draft_token_num is not None and not (
        1 <= int(draft_token_num) <= _KDA_MAX_FOLD_STEPS
    ):
        return False
    if rawv is not None:
        if ring_len is None:
            ring_len = int(rawv.shape[-2])
        if (rawv.data_ptr() % 16) != 0:
            return False
    if ring_len is not None:
        if not (1 <= int(ring_len) <= 32):
            return False
        if draft_token_num is not None and int(ring_len) < int(draft_token_num):
            return False
    if ssm_states is not None:
        multi = ssm_states.ndim == 5
        if (
            rawv is not None
            and rawk is not None
            and g_ring is not None
            and beta_ring is not None
        ):
            if not _check_raw_ring_layout(
                ssm_states,
                rawv,
                rawk,
                g_ring,
                beta_ring,
                multi_layer=multi,
                require_same_heads=True,
                require_slot_indexed=True,
            ):
                return False
        elif (
            not ssm_states.is_cuda
            or ssm_states.dtype not in _STATE_DTYPES
            or ssm_states.ndim not in (4, 5)
            or ssm_states.shape[-2:] != (128, 128)
            or (ssm_states.data_ptr() % 16) != 0
        ):
            return False
    if check_lower_bound and lower_bound is None:
        return False
    if q is not None and (q.ndim != 4 or q.shape[0] != 1 or q.shape[3] != 128):
        return False
    if (out is not None and (out.data_ptr() % 16) != 0) or (
        dt_f32 is not None and (dt_f32.data_ptr() % 16) != 0
    ):
        return False
    return True


def get_or_create_lazy_commit_table(
    temporal_tensor: torch.Tensor,
    num_slots: Optional[int] = None,
    *,
    reset: bool = False,
) -> Optional[_LazyCommitTable]:
    """Return static per-pool lazy-commit tables keyed by (dev, storage_ptr, slots)."""
    dev = temporal_tensor.device
    if dev.type != "cuda":
        return None
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    slots = (
        int(
            temporal_tensor.shape[1]
            if temporal_tensor.ndim == 5
            else temporal_tensor.shape[0]
        )
        if num_slots is None
        else int(num_slots)
    )
    key = (dev_idx, int(temporal_tensor.untyped_storage().data_ptr()), slots)
    state = get_kda_replayssm_state()
    tbl = state.lazy_commit_tables.get(key)
    if tbl is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        # Allocate 1 trailing sentinel element so sync-free slot clearing routes
        # pad/invalid indices to index `slots` without touching slot 0.
        pending_accept_buf = torch.zeros((slots + 1,), dtype=torch.int32, device=dev)
        pending_track_buf = torch.full((slots + 1,), -1, dtype=torch.int32, device=dev)
        pending_track_step_buf = torch.full(
            (slots + 1,), -1, dtype=torch.int32, device=dev
        )
        tbl = _LazyCommitTable(
            pending_accept=pending_accept_buf[:slots],
            pending_track=pending_track_buf[:slots],
            pending_track_step=pending_track_step_buf[:slots],
            compact_slots=torch.empty((slots,), dtype=torch.int32, device=dev),
            compact_accepts=torch.empty((slots,), dtype=torch.int32, device=dev),
            compact_tracks=torch.empty((slots,), dtype=torch.int32, device=dev),
            compact_track_steps=torch.empty((slots,), dtype=torch.int32, device=dev),
            compact_count=torch.zeros((1,), dtype=torch.int32, device=dev),
            _pending_accept_buf=pending_accept_buf,
            _pending_track_buf=pending_track_buf,
            _pending_track_step_buf=pending_track_step_buf,
        )
        state.lazy_commit_tables[key] = tbl
    elif reset and not torch.cuda.is_current_stream_capturing():
        _reset_table(tbl, zero_buffers=True)
        _refresh_device_flags(state, dev_idx, clear_last_verify=True)
    return tbl


def clear_pending_lazy_commit_slots(
    device=None,
    *,
    temporal: Optional[torch.Tensor] = None,
    slots: Optional[torch.Tensor] = None,
    reset_all: bool = False,
) -> None:
    """Clear pending lazy-commit entries for freed/reused slots or full pool reset."""
    state = _peek_kda_state()
    if state is None or not state.lazy_commit_tables:
        return
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return
    dev_idx = _resolve_cuda_dev_idx(device, temporal)
    if dev_idx is None:
        return
    matching = _iter_tables(state, dev_idx, temporal)
    if not matching:
        return
    if reset_all:
        for tbl in matching:
            _reset_table(tbl, zero_buffers=True)
        _refresh_device_flags(state, dev_idx, clear_last_verify=True)
        return
    if slots is None or slots.numel() == 0:
        return
    for tbl in matching:
        num_slots = int(tbl.pending_accept.shape[0])
        idx = slots.to(device=tbl.pending_accept.device, dtype=torch.int64).reshape(-1)
        safe_idx = torch.where((idx >= 0) & (idx < num_slots), idx, num_slots)
        tbl._pending_accept_buf.index_fill_(0, safe_idx, 0)
        tbl._pending_track_buf.index_fill_(0, safe_idx, -1)
        tbl._pending_track_step_buf.index_fill_(0, safe_idx, -1)


def can_use_fused_lazy_commit(
    temporal: torch.Tensor,
    rawv: Optional[torch.Tensor],
    rawk: Optional[torch.Tensor],
    g_ring: Optional[torch.Tensor],
    beta_ring: Optional[torch.Tensor],
    *,
    draft_token_num: Optional[int] = None,
) -> bool:
    if not kda_fused_lazy_commit_enabled():
        return False
    if temporal is None or rawv is None:
        return False
    multi = temporal.ndim == 5
    if not _check_raw_ring_layout(
        temporal,
        rawv,
        rawk,
        g_ring,
        beta_ring,
        multi_layer=multi,
        require_same_heads=True,
        require_slot_indexed=True,
    ):
        return False
    ring_len = int(rawv.shape[-2])
    if draft_token_num is not None and not (
        1 <= int(draft_token_num) <= min(_KDA_MAX_FOLD_STEPS, ring_len)
    ):
        return False
    return True


def has_pending_lazy_commit(device=None) -> bool:
    state = _peek_kda_state()
    if state is None or not state.has_pending_lazy_commit:
        return False
    dev_idx = _resolve_cuda_dev_idx(device)
    return (
        bool(state.has_pending_lazy_commit.get(dev_idx, False))
        if dev_idx is not None
        else False
    )


@cache_once
def _jit_module():
    if not is_sail() or torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("Native KDA ReplaySSM requires SAIL SM89")
    return load_jit(
        "kda_replayssm_ppu",
        cuda_files=["attention/kda_replayssm_ppu.cuh"],
        cuda_wrappers=[
            ("verify", "replay_verify"),
            ("commit", "replay_commit"),
            ("record_pending", "replay_record_pending"),
            ("flush_pending", "replay_flush_pending"),
        ],
        extra_cuda_cflags=["--use_fast_math", "--no-simt"],
    )


@register_custom_op(mutates_args=["rawv", "rawk", "g_ring", "beta_ring", "out"])
def _verify(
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
    out: torch.Tensor,
    lower_bound: float,
    draft_token_num: int,
    ring_indices: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
) -> None:
    _jit_module().verify(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        state,
        indices,
        rawv,
        rawk,
        g_ring,
        beta_ring,
        out,
        lower_bound,
        int(draft_token_num),
        ring_indices,
        query_start_loc,
        None,
        None,
        None,
    )


@register_custom_op(
    mutates_args=["state", "rawv", "rawk", "g_ring", "beta_ring", "out"]
)
def _verify_lazy(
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
    out: torch.Tensor,
    pending_accept: torch.Tensor,
    pending_track: torch.Tensor,
    pending_track_step: torch.Tensor,
    lower_bound: float,
    draft_token_num: int,
) -> None:
    _jit_module().verify(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        state,
        indices,
        rawv,
        rawk,
        g_ring,
        beta_ring,
        out,
        lower_bound,
        int(draft_token_num),
        None,
        None,
        pending_accept,
        pending_track,
        pending_track_step,
    )


@register_custom_op(
    mutates_args=["pending_accept", "pending_track", "pending_track_step"]
)
def _record_pending(
    pending_accept: torch.Tensor,
    pending_track: torch.Tensor,
    pending_track_step: torch.Tensor,
    indices: torch.Tensor,
    accepts: torch.Tensor,
    max_steps: int,
    tracks: Optional[torch.Tensor] = None,
    steps: Optional[torch.Tensor] = None,
) -> None:
    _jit_module().record_pending(
        pending_accept,
        pending_track,
        pending_track_step,
        indices,
        accepts,
        tracks,
        steps,
        int(max_steps),
    )


@register_custom_op(
    mutates_args=[
        "state",
        "pending_accept",
        "pending_track",
        "pending_track_step",
        "compact_slots",
        "compact_accepts",
        "compact_tracks",
        "compact_track_steps",
        "compact_count",
    ]
)
def _flush_pending(
    state: torch.Tensor,
    rawv: torch.Tensor,
    rawk: torch.Tensor,
    g_ring: torch.Tensor,
    beta_ring: torch.Tensor,
    pending_accept: torch.Tensor,
    pending_track: torch.Tensor,
    pending_track_step: torch.Tensor,
    compact_slots: torch.Tensor,
    compact_accepts: torch.Tensor,
    compact_tracks: torch.Tensor,
    compact_track_steps: torch.Tensor,
    compact_count: torch.Tensor,
    target_slots: Optional[torch.Tensor] = None,
) -> None:
    _jit_module().flush_pending(
        state,
        rawv,
        rawk,
        g_ring,
        beta_ring,
        pending_accept,
        pending_track,
        pending_track_step,
        target_slots,
        compact_slots,
        compact_accepts,
        compact_tracks,
        compact_track_steps,
        compact_count,
    )


def _as_i32_contig(t: torch.Tensor) -> torch.Tensor:
    return (
        t
        if t.dtype == torch.int32 and t.is_contiguous()
        else t.to(torch.int32).contiguous()
    )


def _normalize_a_view(a: torch.Tensor, q_shape: tuple[int, ...]) -> torch.Tensor:
    n_tok, h = q_shape[1], q_shape[2]
    if a.ndim == 4 and tuple(a.shape) == q_shape:
        a_view = a
    elif a.ndim == 3 and tuple(a.shape) == (1, n_tok, h * 128) and a.stride(2) == 1:
        a_view = a.view(q_shape)
    elif a.ndim == 3 and tuple(a.shape) == (n_tok, h, 128):
        a_view = a.unsqueeze(0)
    elif a.ndim == 2 and tuple(a.shape) == (n_tok, h * 128) and a.stride(1) == 1:
        a_view = a.view(q_shape)
    else:
        a_view = a.reshape(q_shape).contiguous()
    if (
        a_view.stride(2) != 128
        or a_view.stride(3) != 1
        or (a_view.data_ptr() % 8) != 0
        or (a_view.stride(1) % 4) != 0
    ):
        a_view = a_view.contiguous()
    return a_view


def _normalize_b_view(b: torch.Tensor, q_shape: tuple[int, ...]) -> torch.Tensor:
    n_tok, h = q_shape[1], q_shape[2]
    if b.ndim == 3 and tuple(b.shape) == (1, n_tok, h) and b.stride(2) == 1:
        return b
    if b.ndim == 2 and tuple(b.shape) == (n_tok, h) and b.stride(1) == 1:
        return b.unsqueeze(0)
    return b.reshape(1, n_tok, h).contiguous()


def record_pending_lazy_commit(
    *,
    temporal: torch.Tensor,
    rawv: torch.Tensor,
    rawk: torch.Tensor,
    g_ring: torch.Tensor,
    beta_ring: torch.Tensor,
    indices: torch.Tensor,
    accepts: torch.Tensor,
    tracks: Optional[torch.Tensor] = None,
    steps: Optional[torch.Tensor] = None,
    max_steps: Optional[int] = None,
) -> _LazyCommitTable:
    if (tracks is None) != (steps is None):
        raise ValueError("ReplaySSM track indices and steps must be paired")
    tbl = get_or_create_lazy_commit_table(temporal, num_slots=temporal.shape[1])
    if tbl is None:
        raise RuntimeError(
            "Lazy-commit table could not be allocated during CUDA Graph capture"
        )
    ring_len = int(rawv.shape[-2])
    eff_max = (
        min(int(max_steps), ring_len, _KDA_MAX_FOLD_STEPS)
        if max_steps is not None
        else min(ring_len, _KDA_MAX_FOLD_STEPS)
    )
    _record_pending(
        tbl.pending_accept,
        tbl.pending_track,
        tbl.pending_track_step,
        _as_i32_contig(indices),
        _as_i32_contig(accepts),
        eff_max,
        _as_i32_contig(tracks) if tracks is not None else None,
        _as_i32_contig(steps) if steps is not None else None,
    )
    tbl.temporal = temporal
    tbl.rawv = rawv
    tbl.rawk = rawk
    tbl.g_ring = g_ring
    tbl.beta_ring = beta_ring
    tbl.has_pending = True
    tbl.ring_mutated_by_lazy_verify = False
    if (dev_idx := _resolve_cuda_dev_idx(temporal.device)) is not None:
        _refresh_device_flags(get_kda_replayssm_state(), dev_idx)
    return tbl


def coerce_integer_slot_indices(slots) -> Optional[torch.Tensor]:
    """Return a 1D integer Tensor of slot IDs, or None for masks/slices/non-integers."""
    if slots is None or isinstance(slots, bool):
        return None
    if isinstance(slots, torch.Tensor):
        return slots.reshape(-1) if slots.dtype in _INT_DTYPES else None
    if isinstance(slots, int):
        return torch.tensor([slots], dtype=torch.int64)
    if isinstance(slots, (list, tuple)):
        flat: list[int] = []
        for elem in slots:
            if isinstance(elem, bool):
                return None
            if isinstance(elem, int):
                flat.append(elem)
            elif (
                isinstance(elem, torch.Tensor)
                and elem.dtype in _INT_DTYPES
                and elem.numel() == 1
            ):
                flat.append(int(elem.item()))
            else:
                return None
        return torch.tensor(flat, dtype=torch.int64)
    return None


def flush_pending_kda_commit(
    device=None,
    *,
    temporal: Optional[torch.Tensor] = None,
    slots: Optional[torch.Tensor] = None,
) -> None:
    """Commit pending lazy KDA updates on ``device`` (0-cost check when idle).

    Restricts flushing to ``temporal``'s pool when given, and to entries touching
    integer ``slots`` (<= 256) when selective flush is active; boolean masks or
    non-integer indexers fall back safely to full flush.
    """
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return
    dev_idx = _resolve_cuda_dev_idx(device, temporal)
    if dev_idx is None:
        return

    use_selective = False
    slot_vec: Optional[torch.Tensor] = None
    if slots is not None:
        from sglang.srt.environ import envs

        if envs.SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT.get():
            slot_vec = coerce_integer_slot_indices(slots)
            if slot_vec is not None:
                if slot_vec.numel() == 0:
                    return
                use_selective = slot_vec.numel() <= _MAX_SELECTIVE_FLUSH_SLOTS

    state = _peek_kda_state()
    if state is None:
        return

    tables = _iter_tables(state, dev_idx, temporal)
    pending_tables = (
        [tbl for tbl in tables if tbl.has_pending]
        if state.has_pending_lazy_commit.get(dev_idx, False)
        else []
    )
    if not pending_tables:
        if not use_selective:
            for tbl in tables:
                tbl.ring_mutated_by_lazy_verify = False
            _refresh_device_flags(state, dev_idx, clear_last_verify=(temporal is None))
        return

    if any(tbl.ring_mutated_by_lazy_verify for tbl in pending_tables):
        raise RuntimeError(
            "Cannot flush prior-generation pending KDA commits mid-verify: "
            "fused lazy-verify has already mutated the ReplaySSM ring buffer."
        )

    for tbl in pending_tables:
        if (
            tbl.temporal is not None
            and tbl.rawv is not None
            and tbl.rawk is not None
            and tbl.g_ring is not None
            and tbl.beta_ring is not None
        ):
            targets_i32 = (
                slot_vec.to(
                    device=tbl.pending_accept.device, dtype=torch.int32
                ).contiguous()
                if use_selective
                else None
            )
            _flush_pending(
                tbl.temporal,
                tbl.rawv,
                tbl.rawk,
                tbl.g_ring,
                tbl.beta_ring,
                tbl.pending_accept,
                tbl.pending_track,
                tbl.pending_track_step,
                tbl.compact_slots,
                tbl.compact_accepts,
                tbl.compact_tracks,
                tbl.compact_track_steps,
                tbl.compact_count,
                targets_i32,
            )
        if not use_selective:
            _reset_table(tbl)

    if not use_selective:
        _refresh_device_flags(state, dev_idx, clear_last_verify=True)


def target_verify(
    *,
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    rawv,
    rawk,
    g_ring,
    beta_ring,
    lower_bound,
    ring_indices: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    draft_token_num: Optional[int] = None,
    retrieve_parent_token=None,
    pending_accept: Optional[torch.Tensor] = None,
    pending_track: Optional[torch.Tensor] = None,
    pending_track_step: Optional[torch.Tensor] = None,
    allow_lazy: bool = True,
):
    """Run SAIL SM89 split-BF16 TC-WY verify writing v1.0.1's 4 raw-ring tensors."""
    if retrieve_parent_token is not None or lower_bound is None:
        raise ValueError("Native SAIL KDA ReplaySSM requires a linear safe-gate chain")
    is_ragged = query_start_loc is not None
    # Zero-initialize output on ragged layouts so uncovered tail rows stay finite.
    out = (
        torch.zeros(q.shape, dtype=torch.bfloat16, device=q.device)
        if is_ragged
        else torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    )
    batch_size = int(cache_indices.numel())
    if batch_size == 0:
        return out

    a_view = _normalize_a_view(a, tuple(q.shape))
    b_view = _normalize_b_view(b, tuple(q.shape))
    A_f32 = A_log.reshape(-1).float().contiguous()
    dt_f32 = dt_bias.reshape(q.shape[2], 128).float().contiguous()
    idx_contig = _as_i32_contig(cache_indices)
    ring_idx_contig = (
        _as_i32_contig(ring_indices[:batch_size]) if ring_indices is not None else None
    )
    qsl_contig = (
        _as_i32_contig(query_start_loc[: batch_size + 1]) if is_ragged else None
    )

    T = (
        int(draft_token_num)
        if draft_token_num is not None
        else (int(q.shape[1]) // batch_size)
    )
    L = int(rawv.shape[-2])
    capturing = torch.cuda.is_current_stream_capturing()

    if "SGLANG_SAIL_KDA_VERIFY_TC_WY" not in _LOGGED_OPT_HITS:
        _LOGGED_OPT_HITS.add("SGLANG_SAIL_KDA_VERIFY_TC_WY")
        logger.info(
            "[OPT_HIT] SGLANG_SAIL_KDA_VERIFY_TC_WY: SAIL KDA raw-ring TC-WY verify "
            "(H=%d, T=%d, L=%d, state=%s, ragged=%s)",
            int(q.shape[2]),
            T,
            L,
            ssm_states.dtype,
            is_ragged,
        )

    use_lazy_ptrs = None
    can_lazy = allow_lazy and not is_ragged and ring_idx_contig is None
    if can_lazy and pending_accept is not None:
        if pending_track is None or pending_track_step is None:
            raise ValueError("pending_accept/track/track_step must all be provided")
        use_lazy_ptrs = (pending_accept, pending_track, pending_track_step)
    elif can_lazy and is_kda_lazy_verify_eligible(
        batch_size=batch_size,
        retrieve_parent_token=retrieve_parent_token,
        ring_indices=ring_idx_contig,
        ssm_states=ssm_states,
        rawv=rawv,
        rawk=rawk,
        g_ring=g_ring,
        beta_ring=beta_ring,
        draft_token_num=T,
        ring_len=L,
        lower_bound=lower_bound,
        check_lower_bound=True,
        q=q,
        out=out,
        dt_f32=dt_f32,
        device=ssm_states.device,
        allow_lazy=allow_lazy,
    ):
        tbl = get_or_create_lazy_commit_table(ssm_states, num_slots=ssm_states.shape[0])
        if tbl is None:
            if capturing:
                raise RuntimeError(
                    "ReplaySSM lazy-commit table must be pre-allocated before CUDA Graph "
                    "capture (call get_or_create_lazy_commit_table during init_cuda_graph_state)."
                )
        else:
            use_lazy_ptrs = (
                tbl.pending_accept,
                tbl.pending_track,
                tbl.pending_track_step,
            )

    dev_idx = _resolve_cuda_dev_idx(ssm_states.device)
    if use_lazy_ptrs is not None:
        _verify_lazy(
            q,
            k,
            v,
            a_view,
            b_view,
            A_f32,
            dt_f32,
            ssm_states,
            idx_contig,
            rawv,
            rawk,
            g_ring,
            beta_ring,
            out,
            use_lazy_ptrs[0],
            use_lazy_ptrs[1],
            use_lazy_ptrs[2],
            float(lower_bound),
            T,
        )
        if capturing:
            set_captured_graph_is_lazy(ssm_states.device, batch_size, True)
        else:
            set_last_verify_lazy(ssm_states.device, True)
            set_ring_mutated_by_lazy_verify(
                ssm_states.device, True, temporal=ssm_states
            )
            if dev_idx is not None:
                state = get_kda_replayssm_state()
                state.lazy_verify_call_count[dev_idx] = (
                    state.lazy_verify_call_count.get(dev_idx, 0) + 1
                )
        return out

    if capturing:
        set_captured_graph_is_lazy(ssm_states.device, batch_size, False)
    else:
        flush_pending_kda_commit(ssm_states.device, temporal=ssm_states)
        set_ring_mutated_by_lazy_verify(ssm_states.device, False, temporal=ssm_states)
        set_last_verify_lazy(ssm_states.device, False)

    _verify(
        q,
        k,
        v,
        a_view,
        b_view,
        A_f32,
        dt_f32,
        ssm_states,
        idx_contig,
        rawv,
        rawk,
        g_ring,
        beta_ring,
        out,
        float(lower_bound),
        T,
        ring_idx_contig,
        qsl_contig,
    )
    return out


@register_custom_op(mutates_args=["state"])
def commit(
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
) -> None:
    if (tracks is None) != (steps is None):
        raise ValueError("ReplaySSM track indices and steps must be paired")
    _jit_module().commit(
        state,
        rawv,
        rawk,
        g_ring,
        beta_ring,
        indices,
        accepts,
        tracks,
        steps,
        ring_indices,
        int(null_block_id),
    )
