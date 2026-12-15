import unittest

import numpy as np

from sglang.srt.mem_cache import hicache_compress as hc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _fp8_like(rng, shape):
    """Peaked FP8-like bytes, so a code trained on them fits the slot."""
    x = np.clip(np.round(rng.laplace(0, 3, size=shape)), -127, 127)
    return x.astype(np.int8).view(np.uint8)


def _tables(kv, idx):
    """Tables from KV blocks [2 L][64][512] and indexer pages [L][2048] (the runtime-table build)."""
    layers, idx_layers = kv.shape[0] // 2, idx.shape[0]
    hk = hc._chan_hist(kv[0::2].transpose(1, 0, 2), layers * hc.KV_ROW)
    hv = hc._chan_hist(kv[1::2].transpose(1, 0, 2), layers * hc.KV_ROW)
    ich = idx.reshape(idx_layers, hc.IDX_ROWS, hc.IDX_D).transpose(1, 0, 2)
    hi = hc._chan_hist(ich, idx_layers * hc.IDX_D)
    return hc.tables_from_hist(hk, hv, hi, {"source": "test"}, idx_layers=idx_layers)


def _end_field(slot, blocks):
    word, shift = hc.end_offset_field(blocks)
    return (int(slot[: hc.HDR_BYTES].view("<u4")[word]) >> shift) & 0xFFFF


class TestHiCacheCompressLayers(CustomTestCase):
    """The compressed host tier takes its layer counts from the pool: agg packs 12 target layers plus
    the MTP draft layer (13 KV, 13 indexer); a PD prefill has 12. A 13-layer table file serves both."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        cls.kv = _fp8_like(rng, (2 * 13, hc.KV_PAGE, hc.KV_ROW))
        cls.idx = _fp8_like(rng, (13, hc.IDX_ITEM))
        cls.tables13 = _tables(cls.kv, cls.idx)

    def test_geometry_follows_layers(self):
        for layers in (1, 12, 13):
            with self.subTest(layers=layers):
                self.assertEqual(
                    hc.kv_geometry(layers=layers).raw, 2 * layers * hc.KV_BLOCK_BYTES
                )
                self.assertEqual(
                    hc.idx_geometry(hc.IDX_ITEM, layers).raw, layers * hc.IDX_ITEM
                )
        for layers in (0, 14):
            with self.subTest(layers=layers):
                with self.assertRaises(ValueError):
                    hc.kv_geometry(layers=layers)
                with self.assertRaises(ValueError):
                    hc.idx_geometry(hc.IDX_ITEM, layers)

    def test_kv_round_trip_on_sliced_tables(self):
        """A 12-layer page codes with the first 12 layers of the 13-layer tables, and is the prefix of the
        13-layer page (same block offsets and bytes up to the end of block 23)."""
        slots = {}
        for layers in (12, 13):
            with self.subTest(layers=layers):
                geom = hc.kv_geometry(layers=layers)
                page = self.kv[: 2 * layers]
                slot, tail = hc.ref_encode_kv_page(page, self.tables13, geom)
                self.assertIsNone(tail)
                np.testing.assert_array_equal(
                    hc.ref_decode_kv_page(slot, None, self.tables13, geom), page
                )
                off = hc.unpack_header(slot)["off"]
                self.assertEqual(_end_field(slot, 2 * layers), off[2 * layers])
                self.assertTrue((off[2 * layers + 1 :] == 0).all())
                slots[layers] = (slot, off)
        (s12, o12), (s13, o13) = slots[12], slots[13]
        np.testing.assert_array_equal(o12[:25], o13[:25])
        end = o12[24] * hc.ALIGN
        np.testing.assert_array_equal(s12[hc.HDR_BYTES : end], s13[hc.HDR_BYTES : end])

    def test_idx_round_trip_on_sliced_tables(self):
        for layers in (12, 13):
            with self.subTest(layers=layers):
                geom = hc.idx_geometry(hc.IDX_ITEM, layers)
                page = self.idx[:layers]
                slot, tail = hc.ref_encode_idx_page(page, self.tables13, geom)
                self.assertIsNone(tail)
                np.testing.assert_array_equal(
                    hc.ref_decode_idx_page(slot, None, self.tables13, geom), page
                )
                off = hc.unpack_header(slot)["off"]
                self.assertEqual(_end_field(slot, 1), off[1])
                self.assertTrue((off[2:] == 0).all())

    def test_runtime_tables_on_pool_layers(self):
        """Runtime tables are built on the pool's own 12 layers and refuse a wider pool."""
        tables12 = _tables(self.kv[:24], self.idx[:12])
        self.assertEqual((tables12.kv_layers, tables12.idx_layers), (12, 12))
        kv_geom = hc.kv_geometry(layers=12)
        slot, _ = hc.ref_encode_kv_page(self.kv[:24], tables12, kv_geom)
        np.testing.assert_array_equal(
            hc.ref_decode_kv_page(slot, None, tables12, kv_geom), self.kv[:24]
        )
        idx_geom = hc.idx_geometry(hc.IDX_ITEM, 12)
        slot, _ = hc.ref_encode_idx_page(self.idx[:12], tables12, idx_geom)
        np.testing.assert_array_equal(
            hc.ref_decode_idx_page(slot, None, tables12, idx_geom), self.idx[:12]
        )
        with self.assertRaises(ValueError):
            tables12.kv_grp_for(13)
        with self.assertRaises(ValueError):
            tables12.idx_grp_for(13)

    def test_spill_round_trip(self):
        """Bootstrap (flat 8-bit) tables spill every page: payload in the slot, the rest in its tail."""
        boot = hc.load_tables(hc.RUNTIME_TABLES, kv_layers=12, idx_layers=12)
        cases = (
            (hc.kv_geometry(layers=12), self.kv[:24], hc.ref_encode_kv_page, hc.ref_decode_kv_page),
            (hc.idx_geometry(hc.IDX_ITEM, 12), self.idx[:12], hc.ref_encode_idx_page, hc.ref_decode_idx_page),
        )
        for geom, page, encode, decode in cases:
            with self.subTest(raw=geom.raw):
                with self.assertRaises(ValueError):
                    encode(page, boot, geom)
                slot, tail = encode(page, boot, geom, tail_id=3)
                self.assertEqual(len(tail), geom.tail_len)
                h = hc.unpack_header(slot)
                self.assertTrue(h["spill"])
                self.assertEqual(h["tail_id"], 3)
                tails = np.zeros((4, geom.tail_stride), dtype=np.uint8)
                tails[3, : geom.tail_len] = tail
                np.testing.assert_array_equal(decode(slot, tails, boot, geom), page)

    def test_format_limits(self):
        with self.assertRaises(ValueError):
            hc.pack_header(list(range(hc.NUM_OFFSETS + 1)), spill=False)
        with self.assertRaises(ValueError):
            hc.bootstrap_tables(kv_layers=14)
        with self.assertRaises(ValueError):
            hc.bootstrap_tables(idx_layers=14)
        with self.assertRaises(ValueError):
            hc.ref_encode_kv_page(self.kv[:24], self.tables13, hc.kv_geometry(layers=13))


if __name__ == "__main__":
    unittest.main()
