import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NUM_LAYERS = 2
NUM_SLOTS = 3


def _pool(temporal: torch.Tensor, num_conv: int = 2) -> MambaPool:
    """A MambaPool stub carrying only what the transfer accessors read."""
    pool = object.__new__(MambaPool)
    pool.num_mamba_layers = NUM_LAYERS
    pool.mamba_layer_ids = list(range(NUM_LAYERS))
    pool._slot_siblings = []
    pool.conv_slice_axis = 0
    pool.mamba_cache = MambaPool.State(
        conv=[torch.zeros(NUM_LAYERS, NUM_SLOTS, 4, 5) for _ in range(num_conv)],
        temporal=temporal,
    )
    return pool


class TestMambaStateTransferBuffers(unittest.TestCase):
    def test_unified_marker_survives_layer_view_but_is_not_a_buffer(self):
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            _is_unified_mamba_pool_guard,
        )
        from sglang.srt.mem_cache.unified_memory_pool import _wire_mamba_slot_allocator

        pool = _pool(torch.zeros(NUM_LAYERS, NUM_SLOTS, 6, 7, 8))
        pool.size = NUM_SLOTS
        cache = pool.mamba_cache
        original_bytes = cache.mem_usage_bytes()
        original_buffers = pool.get_contiguous_buf_infos()
        self.assertFalse(cache.at_layer_idx(0)._is_unified_mamba_pool)
        self.assertFalse(_is_unified_mamba_pool_guard(pool, cache, None))

        state = SimpleNamespace(pool=pool)
        allocator = _wire_mamba_slot_allocator(
            mamba_end=SimpleNamespace(entry_bytes=original_bytes // NUM_SLOTS),
            take=lambda _: None,
            state=state,
            device="cpu",
            fits=lambda _: True,
            estimate=lambda: NUM_SLOTS,
        )

        self.assertIs(state.slots, allocator)
        self.assertIs(pool.mamba_cache, cache)
        self.assertTrue(pool._is_unified_mamba_pool)
        self.assertTrue(cache._is_unified_mamba_pool)
        self.assertTrue(cache.at_layer_idx(0)._is_unified_mamba_pool)
        self.assertTrue(_is_unified_mamba_pool_guard(pool, cache.at_layer_idx(0), None))
        self.assertEqual(cache.mem_usage_bytes(), original_bytes)
        self.assertEqual(pool.get_contiguous_buf_infos(), original_buffers)

    def test_state_view_sets_unified_marker_on_frozen_mamba_cache(self):
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            _is_unified_mamba_pool_guard,
        )
        from sglang.srt.mem_cache.kv.layout.state import MambaSubPoolSpec, StateView
        from sglang.srt.mem_cache.kv.memory.arena import ArenaBand, KVArena

        spec = MambaSubPoolSpec(
            name="mamba",
            layer_num=NUM_LAYERS,
            grow_direction="down",
            conv_state_shapes=((4, 3),),
            conv_dtype=torch.bfloat16,
            temporal_state_shape=(2, 8, 8),
            temporal_dtype=torch.float32,
        )
        entry_bytes = spec.entry_bytes()
        arena = KVArena(
            bands=[
                ArenaBand(
                    name="mamba",
                    entry_bytes=entry_bytes,
                    unit_entries=1,
                    grow_direction="down",
                    zero_on_handout=False,
                )
            ],
            total_bytes=(NUM_SLOTS + 1) * entry_bytes,
            sink_bytes=entry_bytes,
            device="cpu",
        )
        view = StateView(
            arena=arena,
            spec=spec,
            mamba_layer_ids=list(range(NUM_LAYERS)),
        )
        self.assertTrue(view._is_unified_mamba_pool)
        self.assertTrue(view.mamba_cache._is_unified_mamba_pool)
        self.assertTrue(view.mamba2_layer_cache(0)._is_unified_mamba_pool)
        self.assertTrue(_is_unified_mamba_pool_guard(view, view.mamba_cache, None))
        self.assertGreater(view.mamba_cache.mem_usage_bytes(), 0)

    def test_replay_hooks_rejects_raw_ring_replayssm(self):
        from sglang.srt.model_executor.runner_backend_utils import replay_hooks

        cache = MambaPool.State(
            conv=[torch.zeros(NUM_LAYERS, NUM_SLOTS, 4, 5)],
            temporal=torch.zeros(NUM_LAYERS, NUM_SLOTS, 2, 4, 4),
            replayssm_rawv=torch.zeros(NUM_LAYERS, NUM_SLOTS, 2, 4, 4),
        )
        req_pool = SimpleNamespace(mamba_pool=SimpleNamespace(mamba_cache=cache))
        orig_hooks = list(replay_hooks._HOOKS)
        try:
            replay_hooks._HOOKS.append(lambda: False)
            with self.assertRaises(RuntimeError):
                replay_hooks.save_recurrent_state(req_pool, torch.tensor([0]))
        finally:
            replay_hooks._HOOKS[:] = orig_hooks

    def test_conv_only_state_advertises_no_empty_buffer(self):
        """A ShortConv layer declares a degenerate temporal shape, so the pool
        allocates an empty tensor for it. The RDMA engine rejects a zero-length
        region and fails the batch registration that carries the real buffers,
        so an empty buffer must never be advertised."""
        pool = _pool(torch.zeros(NUM_LAYERS, NUM_SLOTS, 0, 0, 0))

        _, lens, item_lens = pool.get_contiguous_buf_infos()

        self.assertNotIn(0, lens)
        self.assertNotIn(0, item_lens)
        self.assertEqual(len(lens), 2 * NUM_LAYERS)

    def test_dims_stay_aligned_with_buffers(self):
        """The per-tensor lists are parallel-indexed, so dropping a buffer has to
        drop its dim too."""
        pool = _pool(torch.zeros(NUM_LAYERS, NUM_SLOTS, 0, 0, 0))

        _, lens, _ = pool.get_contiguous_buf_infos()

        self.assertEqual(len(pool.get_state_dim_per_tensor()), len(lens))


if __name__ == "__main__":
    unittest.main()
