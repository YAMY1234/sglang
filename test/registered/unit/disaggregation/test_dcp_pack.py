import unittest
from types import SimpleNamespace

import numpy as np
import torch

from sglang.srt.disaggregation.common.utils import (
    build_dcp_chunk_rows,
    paged_pack_rows,
    paged_transfer_blocks,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 64
KEY, SCALE = 128, 4
PAGE_BYTES = PAGE * (KEY + SCALE)
PIECES = [(0, KEY), (PAGE * KEY, SCALE)]
DCP = 4


def piece_at(row, offset, width):
    return row // PAGE * PAGE_BYTES + offset + row % PAGE * width


def chunk(dst_pages, *, src_page_offset=0, decode_prefix_len=0, num_kv_tokens):
    src_pages = np.random.default_rng(1).permutation(4 * len(dst_pages) + 8)
    return build_dcp_chunk_rows(
        src_pages,
        np.asarray(dst_pages),
        physical_page_size=PAGE,
        dcp_size=DCP,
        dcp_ranks=range(DCP),
        src_page_offset=src_page_offset,
        decode_prefix_len=decode_prefix_len,
        num_kv_tokens=num_kv_tokens,
    ), int(src_pages.max()) + 1


def pack_like_the_kernel(src, rows, out_rows, num_pages):
    # copy_paged_rows_into_pack on the host, one buffer.
    pack = np.zeros(num_pages * PAGE_BYTES, dtype=np.uint8)
    for s, o in zip(rows.tolist(), out_rows.tolist()):
        for offset, width in PIECES:
            at, to = piece_at(s, offset, width), piece_at(o, offset, width)
            pack[to : to + width] = src[at : at + width]
    return pack


class TestPagedIndexKPack(CustomTestCase):
    def check(self, dst_pages, **kwargs):
        (rows, dst_rows, spans), src_pages = chunk(dst_pages, **kwargs)
        out_rows, first_pages, num_pages = paged_pack_rows(dst_rows, spans, PAGE)
        src = np.random.default_rng(2).integers(
            0, 256, src_pages * PAGE_BYTES, dtype=np.uint8
        )
        pack = pack_like_the_kernel(src, rows, out_rows, num_pages)
        num_blocks = 0
        for rank, (start, end) in spans.items():
            sentinel = 0xA5
            dst = np.full((max(dst_pages) + 1) * PAGE_BYTES, sentinel, dtype=np.uint8)
            expected = dst.copy()
            for s, d in zip(rows[start:end].tolist(), dst_rows[start:end].tolist()):
                for offset, width in PIECES:
                    at, to = piece_at(s, offset, width), piece_at(d, offset, width)
                    expected[to : to + width] = src[at : at + width]
            (blocks,) = paged_transfer_blocks(
                dst_rows[start:end],
                first_pages[rank],
                [(0, 0)],
                page_rows=PAGE,
                page_nbytes=PAGE_BYTES,
                pieces=PIECES,
            )
            for packed_at, dst_at, length in blocks:
                dst[dst_at : dst_at + length] = pack[packed_at : packed_at + length]
            np.testing.assert_array_equal(dst, expected)
            num_blocks += len(blocks)
        return num_blocks

    def test_consecutive_pages_move_as_one_block_per_rank(self):
        # Four whole pages per rank, consecutive on decode.
        self.assertEqual(self.check([10, 11, 12, 13], num_kv_tokens=4 * 256), DCP)

    def test_gaps_and_partial_pages_match_row_by_row_copy(self):
        dst_pages = [3, 4, 9, 10, 11, 2, 7]
        # Runs [3, 4], [9, 10, 11], [2], [7 partial]: three whole runs and one
        # partial page (keys and scales) per rank.
        self.assertEqual(
            self.check(dst_pages, num_kv_tokens=6 * 256 + 100), DCP * (3 + 2)
        )

    def test_later_chunk_and_decode_prefix(self):
        self.check(
            [5, 6, 7, 20, 21],
            src_page_offset=3,
            decode_prefix_len=512,
            num_kv_tokens=3 * 256 + 37,
        )

    def test_rows_of_a_page_must_be_consecutive_slots(self):
        with self.assertRaises(ValueError):
            paged_transfer_blocks(
                np.array([0, 2]),
                0,
                [(0, 0)],
                page_rows=PAGE,
                page_nbytes=PAGE_BYTES,
                pieces=PIECES,
            )


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestPagedIndexKPackKernel(CustomTestCase):
    def test_pack_matches_the_host_layout(self):
        from sglang.srt.disaggregation.common.dcp_pack import (
            PagedSegment,
            pack_dcp_row_segments,
        )

        (rows, dst_rows, spans), src_pages = chunk(
            [3, 4, 9, 10, 11, 2, 7], src_page_offset=1, num_kv_tokens=5 * 256 + 100
        )
        out_rows, _, num_pages = paged_pack_rows(dst_rows, spans, PAGE)
        rng = np.random.default_rng(3)
        layers = [
            rng.integers(0, 256, src_pages * PAGE_BYTES, dtype=np.uint8)
            for _ in range(3)
        ]
        kv_width = 656
        kv = torch.randint(0, 256, (src_pages * PAGE * kv_width,), dtype=torch.uint8)
        device = torch.device("cuda")
        src = [torch.from_numpy(layer).to(device) for layer in layers]
        kv = kv.to(device)
        region = num_pages * PAGE_BYTES
        buffer = torch.zeros(rows.size * kv_width + 3 * region, dtype=torch.uint8)
        buffer = buffer.to(device)
        stream = torch.cuda.Stream()
        pack_buffer = SimpleNamespace(
            buffer=buffer,
            get_ptr=buffer.data_ptr,
            fits=lambda nbytes: nbytes <= buffer.numel(),
            get_gather_stream=lambda: stream,
            producer_stream=torch.cuda.current_stream,
        )
        bases = pack_dcp_row_segments(
            pack_buffer,
            [([kv.data_ptr()], rows, [kv_width])],
            PagedSegment(
                [t.data_ptr() for t in src],
                rows,
                out_rows,
                region,
                PAGE,
                PAGE_BYTES,
                PIECES,
            ),
        )
        packed = buffer.cpu().numpy()
        kv_rows = kv.cpu().numpy().reshape(-1, kv_width)[rows]
        np.testing.assert_array_equal(packed[: rows.size * kv_width], kv_rows.ravel())
        for layer, base in zip(layers, bases[1]):
            at = base - buffer.data_ptr()
            # Only slots that hold rows are defined; compare those.
            expected = pack_like_the_kernel(layer, rows, out_rows, num_pages)
            mask = pack_like_the_kernel(
                np.full_like(layer, 1), rows, out_rows, num_pages
            ).astype(bool)
            np.testing.assert_array_equal(packed[at : at + region][mask], expected[mask])


if __name__ == "__main__":
    unittest.main()
