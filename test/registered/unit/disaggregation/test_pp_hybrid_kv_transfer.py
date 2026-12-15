"""Unit tests for full-attention KV transfer with prefill pp_size > 1 on
hybrid-linear models and NPU MLA pools."""

import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.prefill import _transfer_start_layer
from sglang.srt.disaggregation.utils import (
    build_kv_layer_ids,
    build_transfer_entry_pairs,
)
from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import attach_mooncake_transport, engine_writes
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _full_attention_ids(*, num_layers: int, interval: int) -> list:
    return [i for i in range(num_layers) if i % interval == interval - 1]


def _hybrid_pool(*, start_layer: int) -> HybridLinearKVPool:
    pool = HybridLinearKVPool.__new__(HybridLinearKVPool)
    pool.start_layer = start_layer
    # The inner full-attention view its router reports as the wrapped view.
    pool.full_kv_pool = object()
    pool.full_attention_layer_id_mapping = {}
    return pool


class TestTransferStartLayer(CustomTestCase):
    """Bug regression: with prefill pp_size=2 on a 60-layer hybrid-linear model
    (full_attention_interval=4), stage 1's pool.start_layer is 30 — a global
    layer index counting linear layers. The decode peer's KV pointer list is
    dense over the 15 full-attention layers only, so slicing dst[30:38] yielded
    [] and an IndexError in mooncake send_kvcache_slice. The transfer offset
    must be the count of full-attention layers before the stage boundary."""

    def test_hybrid_stage1_translates_to_full_attention_offset(self):
        cfg = SimpleNamespace(
            full_attention_layer_ids=_full_attention_ids(num_layers=60, interval=4)
        )
        self.assertEqual(
            _transfer_start_layer(
                pool=_hybrid_pool(start_layer=30), hf_text_config=cfg
            ),
            7,
        )


class _RecordingKVManager:
    get_mha_kv_ptrs_with_pp = CommonKVManager.get_mha_kv_ptrs_with_pp
    get_mla_kv_ptrs_with_pp = CommonKVManager.get_mla_kv_ptrs_with_pp
    _generic_entry_pairs = MooncakeKVManager._generic_entry_pairs
    _send_kvcache_generic = MooncakeKVManager._send_kvcache_generic
    _transfer_copies = MooncakeKVManager._transfer_copies
    _validate_envelope_kv_layout = MooncakeKVManager._validate_envelope_kv_layout

    def __init__(self, *, prefill_start_layer: int, pp_size: int):
        self.is_mla_backend = False
        self.is_hybrid_mla_backend = False
        self.enable_custom_mem_pool = False
        self.max_transfer_batch_indices = 0
        self.pp_size = pp_size
        self.kv_args = SimpleNamespace(prefill_start_layer=prefill_start_layer)
        self.blocks = []

    def attach(self, **buffers):
        """Real transport over an engine that records every block it is handed."""
        attach_mooncake_transport(self, engine_writes(self._record), **buffers)

    def _record(self, session, blocks):
        self.blocks.extend(blocks)
        return 0


class TestMambaSlotTransfer(CustomTestCase):
    def test_slot_size_mismatch_rejected_before_transfer(self):
        manager = _RecordingKVManager(prefill_start_layer=0, pp_size=1)
        manager.attach(state=[[1000]], peer_state=[[2000]])
        with self.assertRaisesRegex(RuntimeError, "Mamba slot size mismatch"):
            MooncakeKVManager._send_mamba_state(
                manager,
                req=SimpleNamespace(mooncake_session_id="session"),
                prefill_mamba_index=[1],
                src_state_item_lens=[16],
                dst_mamba_index=[1],
                dst_state_item_lens=[32],
                src_keys=manager._local_keys.state[0],
                dst_keys=manager._peers["session"].keys.state[0],
            )
        self.assertEqual(manager.blocks, [])


class TestGetMhaKvPtrsWithPp(CustomTestCase):
    """Derived property: the modulo heuristic in get_mha_kv_ptrs_with_pp exists
    for the decode-has-draft-KV layout [K_main, V_main, draft_K, draft_V]. Pin
    that geometry (15 main + 1 draft layer) so a future rewrite of the
    heuristic (e.g. to fix the plain-MHA pp>1 F-not-dividing-N case) keeps the
    draft case intact."""

    def test_draft_kv_geometry_selects_main_v_block(self):
        manager = SimpleNamespace(kv_args=SimpleNamespace(prefill_start_layer=0))
        src_kv_ptrs = list(range(30))
        dst_kv_ptrs = list(range(100, 132))
        src_k, src_v, dst_k, dst_v, num_layers = (
            CommonKVManager.get_mha_kv_ptrs_with_pp(manager, src_kv_ptrs, dst_kv_ptrs)
        )
        self.assertEqual(src_k, src_kv_ptrs[:15])
        self.assertEqual(src_v, src_kv_ptrs[15:])
        self.assertEqual(dst_k, dst_kv_ptrs[:15])
        self.assertEqual(dst_v, dst_kv_ptrs[15:30])
        self.assertEqual(num_layers, 15)


class TestBuildTransferEntryPairsDuplicateIds(CustomTestCase):
    """Derived property: layer ids repeat across the K and V tensor groups, so
    pairing must consume dst occurrences in order (K with K, V with V) rather
    than by plain id lookup."""

    def test_k_then_v_occurrence_ordering(self):
        pairs = build_transfer_entry_pairs(
            src_layer_ids=[3, 7, 3, 7],
            dst_layer_ids=[3, 7, 11, 3, 7, 11],
            n_src=4,
            n_dst=6,
            allow_positional_fallback=False,
        )
        self.assertEqual(pairs, [(0, 0), (1, 1), (2, 3), (3, 4)])


def _plain_pool(*, layer_num: int) -> SimpleNamespace:
    """A one-sub-pool pool that is its own view."""
    pool = SimpleNamespace(layer_num=layer_num, start_layer=0)
    pool.layer_router = PlainPoolRouter(pool, IdSpaceKind.FULL)
    return pool


def _hybrid_pool_with_ids(*, layer_ids: list) -> HybridLinearKVPool:
    pool = HybridLinearKVPool.__new__(HybridLinearKVPool)
    pool.full_kv_pool = object()
    pool.full_attention_layer_id_mapping = {
        layer_id: index for index, layer_id in enumerate(layer_ids)
    }
    pool.use_mla = False
    # No buffers: the layer ids are what these tests read.
    pool.get_contiguous_buf_infos = lambda: ([], [], [])
    return pool


def _static_storage(pool) -> StaticKVStorage:
    """The storage a static pool registers with PD peers through."""
    allocator = SimpleNamespace(storage=None, state=None, get_kvcache=lambda: pool)
    return StaticKVStorage(None, allocator)


def _npu_mla_pool(
    start_layer,
    layer_num,
    *,
    fp8=False,
    combined=False,
    indexer_layer_ids=(),
    indexer_scale=False,
):
    # CPU tensors exercise the real registration methods without NPU allocation.
    pool = NPUMLATokenToKVPool.__new__(NPUMLATokenToKVPool)
    pool.start_layer, pool.layer_num = start_layer, layer_num
    pool.use_combined_kv_buffer = combined
    pool.dsa_kv_cache_store_c8 = fp8
    pool.is_draft_worker, pool.dcp_size = False, 1
    pool.index_head_dim = 128 if indexer_layer_ids else None
    pool.indexer_layer_ids = tuple(indexer_layer_ids)

    def buffers(layer_ids, group):
        # Distinct contents expose pairing the right layer with the wrong group.
        return [torch.full((2, 2, 1, 4), group * 16 + lid) for lid in layer_ids]

    layers = range(start_layer, start_layer + layer_num)
    pool.k_buffer = buffers(layers, 0)
    pool.v_buffer = buffers(layers, 1)
    pool.kv_buffer = buffers(layers, 2)
    pool.index_k_buffer = buffers(indexer_layer_ids, 3)
    pool.index_k_scale_buffer = (
        buffers(indexer_layer_ids, 4) if fp8 or indexer_scale else None
    )
    return pool


class TestNpuMlaLayerMetadata(CustomTestCase):
    def _ids(self, pool, draft=None):
        return build_kv_layer_ids(
            token_to_kv_pool=pool,
            storage=_static_storage(pool),
            draft_token_to_kv_pool=draft,
            num_draft_entries=(
                len(draft.get_contiguous_buf_infos()[0]) if draft is not None else 0
            ),
            num_hidden_layers=8,
        )

    def test_owner_ids_follow_registered_groups(self):
        layers, index_layers = [4, 5, 6, 7], [4, 6]
        cases = [
            ({}, ("k_buffer", "v_buffer"), layers * 2),
            (
                {"indexer_layer_ids": index_layers},
                ("k_buffer", "v_buffer", "index_k_buffer"),
                layers * 2 + index_layers,
            ),
            (
                {"fp8": True, "indexer_layer_ids": index_layers},
                ("k_buffer", "index_k_buffer", "index_k_scale_buffer"),
                layers + index_layers * 2,
            ),
            ({"combined": True}, ("kv_buffer",), layers),
            (
                {"combined": True, "indexer_layer_ids": index_layers},
                ("kv_buffer",),
                layers,
            ),
            (
                {
                    "combined": True,
                    "indexer_layer_ids": index_layers,
                    "indexer_scale": True,
                },
                ("kv_buffer",),
                layers,
            ),
        ]
        for options, groups, expected_ids in cases:
            with self.subTest(options=options):
                pool = _npu_mla_pool(4, 4, **options)
                buffers = [
                    buffer for group in groups for buffer in getattr(pool, group)
                ]
                ptrs, lens, strides = pool.get_contiguous_buf_infos()
                self.assertEqual(ptrs, [buffer.data_ptr() for buffer in buffers])
                self.assertEqual(lens, [buffer.nbytes for buffer in buffers])
                self.assertEqual(strides, [buffer[0].nbytes for buffer in buffers])
                self.assertEqual(self._ids(pool), expected_ids)
                self.assertEqual(len(expected_ids), len(ptrs))

    def test_pipeline_pairing_preserves_layer_and_tensor_group(self):
        layouts = [
            ((0, 8), (0, 8)),
            ((0, 4), (0, 8)),
            ((4, 4), (0, 8)),
            ((4, 4), (4, 4)),
        ]
        for fp8 in (False, True):
            for source, destination in layouts:
                with self.subTest(fp8=fp8, source=source, destination=destination):
                    pools = [
                        _npu_mla_pool(
                            start,
                            count,
                            fp8=fp8,
                            indexer_layer_ids=[
                                lid
                                for lid in range(start, start + count)
                                if lid % 3 == 0
                            ],
                        )
                        for start, count in (source, destination)
                    ]
                    src, dst = pools
                    src_buffers = [b for b, _, _ in src._get_disagg_buffer_entries()]
                    dst_buffers = [b for b, _, _ in dst._get_disagg_buffer_entries()]
                    pairs = build_transfer_entry_pairs(
                        self._ids(src),
                        self._ids(dst),
                        len(src_buffers),
                        len(dst_buffers),
                    )
                    self.assertEqual(len(pairs), len(src_buffers))
                    for i, j in pairs:
                        self.assertTrue(torch.equal(src_buffers[i], dst_buffers[j]))


class TestBuildKvLayerIds(CustomTestCase):
    """Bug regression: enabling EAGLE appended draft KV buffers to kv_data_ptrs
    while kv_layer_ids described only the target's entries, so the ids were
    suppressed entirely and the transfer fell back to positional slicing. Under
    prefill pp_size > 1 that slices the wrong layers -- prefill pp=2 + EAGLE
    produced garbled decode output while pp=1 + EAGLE did not."""

    def _stage1_ids(self) -> list:
        full = _full_attention_ids(num_layers=60, interval=4)
        return [lid for lid in full if lid >= 30]

    def test_hybrid_draft_pool_is_remapped_out_of_the_target_range(self):
        """The EAGLE draft pool for a hybrid-linear model is itself a
        HybridLinearKVPool that numbers its single MTP layer from zero, so its
        raw ids collide with target layer 0 and must be remapped into the band."""
        target = _hybrid_pool_with_ids(layer_ids=self._stage1_ids())
        ids = build_kv_layer_ids(
            token_to_kv_pool=target,
            storage=_static_storage(target),
            draft_token_to_kv_pool=_hybrid_pool_with_ids(layer_ids=[0]),
            num_draft_entries=2,
            num_hidden_layers=60,
        )
        stage1 = self._stage1_ids()
        self.assertEqual(ids, stage1 + stage1 + [60, 60])

    def test_ragged_draft_registration_is_rejected(self):
        target = _hybrid_pool_with_ids(layer_ids=self._stage1_ids())
        with self.assertRaises(RuntimeError):
            build_kv_layer_ids(
                token_to_kv_pool=target,
                storage=_static_storage(target),
                draft_token_to_kv_pool=_plain_pool(layer_num=2),
                num_draft_entries=3,
                num_hidden_layers=60,
            )


class TestDraftBandPairsAcrossPipelineStages(CustomTestCase):
    """Derived property: a pp=2 prefill stage and a pp=1 decode peer, both with
    an EAGLE draft pool, must pair on layer id -- the stage's 8 full-attention
    layers land on the decode peer's matching K and V entries, and the draft
    band lands on the decode peer's draft entries rather than on layer 0."""

    def test_stage1_pairs_onto_the_decode_layout(self):
        full = _full_attention_ids(num_layers=60, interval=4)
        stage1 = [lid for lid in full if lid >= 30]
        target = _hybrid_pool_with_ids(layer_ids=stage1)
        src = build_kv_layer_ids(
            token_to_kv_pool=target,
            storage=_static_storage(target),
            draft_token_to_kv_pool=_hybrid_pool_with_ids(layer_ids=[0]),
            num_draft_entries=2,
            num_hidden_layers=60,
        )
        target = _hybrid_pool_with_ids(layer_ids=full)
        dst = build_kv_layer_ids(
            token_to_kv_pool=target,
            storage=_static_storage(target),
            draft_token_to_kv_pool=_hybrid_pool_with_ids(layer_ids=[0]),
            num_draft_entries=2,
            num_hidden_layers=60,
        )
        pairs = build_transfer_entry_pairs(
            src, dst, len(src), len(dst), allow_positional_fallback=False
        )
        k_offset = len(full) - len(stage1)
        self.assertEqual(
            pairs,
            # K block, then V block, then the two draft entries at the tail.
            [(i, k_offset + i) for i in range(len(stage1))]
            + [(len(stage1) + i, len(full) + k_offset + i) for i in range(len(stage1))]
            + [
                (2 * len(stage1), 2 * len(full)),
                (2 * len(stage1) + 1, 2 * len(full) + 1),
            ],
        )


# Muse Spark: 62 layers, a full-attention layer every 4th from layer 1; a PP4
# prefill splits them 15/17/16/14, so each stage holds 4 full-attention layers.
_MUSE_FULL = [i for i in range(62) if i % 4 == 1]
_MUSE_STAGE_STARTS = (0, 15, 32, 48)


def _swa_pool(*, start_layer: int) -> SWAKVPool:
    pool = SWAKVPool.__new__(SWAKVPool)
    pool.start_layer = start_layer
    # An SWA pool wraps no token KV view: its KV entries are its full sub-pool.
    pool.layer_router = SimpleNamespace(wrapped_view=lambda: None)
    return pool


def _muse_stage_offset(start_layer: int) -> int:
    return _transfer_start_layer(
        pool=_swa_pool(start_layer=start_layer),
        hf_text_config=SimpleNamespace(),
        full_attention_layer_ids=_MUSE_FULL,
    )


class TestSwaPipelineToAttentionDpDecode(CustomTestCase):
    """Bug regression (Muse Spark, PP4 prefill -> attention-DP decode, equal
    attention TP, so the same-TP MHA path): each side registers only its
    full-attention layers as [K..., V...] (P stage 8 entries, D 32), but the
    stage start was the global layer (15, 32, 48). Stage 1 paired D K15, V0..V2
    as its K slots and a 1-entry V slice (IndexError in the transfer worker);
    stages 2 and 3 got empty slices."""

    PAGE = 16

    def _manager(self, *, start, num_src_draft=0):
        manager = _RecordingKVManager(prefill_start_layer=start, pp_size=4)
        n = 8 + num_src_draft
        manager.kv_args.kv_item_lens = [self.PAGE] * n
        manager.kv_args.kv_layer_ids = []
        manager.kv_args.num_draft_entries = num_src_draft
        return manager

    def _send(self, manager, src, dst, *, src_pages, dst_pages, num_dst_draft=0):
        manager.attach(
            kv=[t.data_ptr() for t in src], peer_kv=[t.data_ptr() for t in dst]
        )
        with patch(
            "sglang.srt.disaggregation.mooncake.conn.get_memory",
            return_value=SimpleNamespace(enable_unified_memory=False),
        ):
            ret = MooncakeKVManager.send_kvcache(
                manager,
                "session",
                np.array(src_pages, dtype=np.int32),
                [t.data_ptr() for t in dst],
                np.array(dst_pages, dtype=np.int32),
                executor=None,
                dst_num_draft_entries=num_dst_draft,
            )
        for src_addr, dst_addr, length in manager.blocks:
            ctypes.memmove(dst_addr, src_addr, length)
        return ret

    @staticmethod
    def _buffers(count, pages, *, fill):
        return [
            torch.full((pages * TestSwaPipelineToAttentionDpDecode.PAGE,), fill(i),
                       dtype=torch.uint8)
            for i in range(count)
        ]

    def test_stage_start_is_the_full_attention_offset(self):
        self.assertEqual(
            [_muse_stage_offset(s) for s in _MUSE_STAGE_STARTS], [0, 4, 8, 12]
        )

    def test_global_stage_start_is_refused_not_sliced_short(self):
        for start in _MUSE_STAGE_STARTS[1:]:
            with self.subTest(start=start):
                manager = self._manager(start=start)
                src = self._buffers(8, 2, fill=lambda i: i + 1)
                dst = self._buffers(32, 2, fill=lambda i: 0)
                ret = self._send(manager, src, dst, src_pages=[0, 1], dst_pages=[0, 1])
                self.assertNotEqual(ret, 0)
                self.assertEqual(manager.blocks, [])

    def test_each_stage_lands_on_its_decode_layers(self):
        src_pages, dst_pages = [0, 1, 2], [3, 0, 2]
        dst = self._buffers(32, 4, fill=lambda i: 0)
        for stage, start in enumerate(_MUSE_STAGE_STARTS):
            manager = self._manager(start=_muse_stage_offset(start))
            src = self._buffers(8, 3, fill=lambda i, s=stage: 16 * s + i + 1)
            ret = self._send(
                manager, src, dst, src_pages=src_pages, dst_pages=dst_pages
            )
            self.assertEqual(ret, 0)
        page = lambda t, p: t[p * self.PAGE : (p + 1) * self.PAGE]
        for entry, buf in enumerate(dst):
            kind, layer = divmod(entry, 16)
            stage, i = divmod(layer, 4)
            marker = 16 * stage + 4 * kind + i + 1
            for dp in dst_pages:
                self.assertTrue(bool((page(buf, dp) == marker).all()), (entry, dp))
            self.assertTrue(bool((page(buf, 1) == 0).all()), entry)

    def test_draft_entries_pair_by_registered_count(self):
        # Last stage with 2 draft entries; the decode peer registers 2 too.
        manager = self._manager(start=_muse_stage_offset(48), num_src_draft=2)
        src = self._buffers(10, 1, fill=lambda i: i + 1)
        dst = self._buffers(34, 1, fill=lambda i: 0)
        ret = self._send(
            manager, src, dst, src_pages=[0], dst_pages=[0], num_dst_draft=2
        )
        self.assertEqual(ret, 0)
        got = {j: int(dst[j][0]) for j in range(34) if int(dst[j][0])}
        self.assertEqual(
            got,
            {12: 1, 13: 2, 14: 3, 15: 4, 28: 5, 29: 6, 30: 7, 31: 8, 32: 9, 33: 10},
        )
        # A peer registering no draft entries refuses this stage's draft.
        manager = self._manager(start=_muse_stage_offset(48), num_src_draft=2)
        ret = self._send(
            manager,
            src,
            self._buffers(32, 1, fill=lambda i: 0),
            src_pages=[0],
            dst_pages=[0],
            num_dst_draft=0,
        )
        self.assertNotEqual(ret, 0)
        self.assertEqual(manager.blocks, [])


if __name__ == "__main__":
    unittest.main()
