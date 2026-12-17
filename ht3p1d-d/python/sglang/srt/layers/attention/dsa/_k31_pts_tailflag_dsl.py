# Copyright (c) 2026 by FlashInfer team. Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0. Unless required by
# applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations.
# Modified by NVIDIA (K3.1 campaign, wattn, 12-01): FLAG tail staging for the throughput_2cta sparse-MLA decode kernel at FlashInfer
# prims_ts 26bb6dc9 (the R6 tree's image); every change is marked FLAG.
"""CuTe DSL bodies for K31_PTS_TAILFLAG v2.0 (see k31_pts_tailflag.py).

Copies of FlashInfer prims_ts 26bb6dc9 (flashinfer-ai/flashinfer 26bb6dc93831c0192e524357dd25d7092917ae9b)
kernels/mla_decode/helpers/gather.py load_sparse_quad / decode_sparse_quad / gather4_uniform_quad_slices and
kernels/mla_decode/throughput_2cta/resources.py PageOffsetWindowResource.read_sparse_mask, changed only where marked FLAG.

Path covered (26bb6dc9, CR): native E4M3 KV, page size 1 -> cfg.use_fp8_split_mma_schedule and sparse_offsets_enabled. The offsets task
(PageOffsetWindowResource.load_sparse_offsets) stages each 128-key unit's rows in shared memory through load_sparse_quad; SmemKResource /
SmemVResource.tma_load_shared gather them through gather4_uniform_quad_slices -> decode_sparse_quad; softmax masks scores with the bitset
read_sparse_mask builds from the same staged rows (shared_mask_enabled: no dual softmax, no assume_valid_prefix).
Stock: every token past a row's live length (and every -1 hole) is staged as 0x7FFFFFFF | tag, which decode_sparse_quad keeps as an
out-of-bounds TMA row (zero fill) and read_sparse_mask tests. FLAG: such a token is staged as (the row's first index | bit 30 | tag)
when that first index is live (the row has keys and index 0 is not a hole); read_sparse_mask tests bit 30; the gather strips it, so TMA
loads a row this query row attends anyway (finite) and its score is masked to -inf (P = 0, PV adds exact zeros).
Scope: names are replaced in the throughput_2cta resources module only (_R.load_sparse_quad, _R.gather4_uniform_quad_slices,
PageOffsetWindowResource.read_sparse_mask). helpers/gather.py itself, SparseSourceTile, load_sparse_rows / gather4_cached (the register
page window, not on this path), NVFP4 loaders and the throughput_latency_1cta family are NOT touched. The raw-tensor branch of
load_sparse_quad (not SparseKVIndices) keeps the stock staging.
"""
import cutlass
import cutlass.cute as cute
from cutlass import Int32
from cutlass.experimental.task_scheduling.resources import consumer_work
from flashinfer.attention.prims_ts.kernels.mla_decode.helpers import gather as _G
from flashinfer.attention.prims_ts.kernels.mla_decode.helpers.constants import TMA_GATHER_ROWS
from flashinfer.attention.prims_ts.kernels.mla_decode.helpers.sparse_indices import SparseKVIndices
from flashinfer.attention.prims_ts.kernels.mla_decode.throughput_2cta import resources as _R

select_gather_map = _G.select_gather_map
_gather4_slices = _G._gather4_slices
_PO = _R.PageOffsetWindowResource


@cute.jit
def _anchor(source):
    # FLAG: the selected source's first index for this query row; -1 (keep the stock sentinel) when the row has no keys there.
    first = Int32(source.indices[0])
    return first if source.length > Int32(0) else Int32(-1)


@cute.jit
def _anchor_noguard(source):
    # FLAG mutant 'guard' (tests only): no live-length check on the anchor.
    return Int32(source.indices[0])


@cute.jit
def _flag(v, first):
    # FLAG: a masked staged row (low 31 bits all ones) becomes (first | bit 30), keeping the stock source-tag bit 31; a first < 0 (a
    # hole at index 0, or no keys) keeps the stock sentinel.
    keep = ((v & Int32(0x7FFFFFFF)) != Int32(0x7FFFFFFF)) | (first < Int32(0))
    return v if keep else ((first | Int32(0x40000000)) | (v & Int32(-2147483648)))


@cute.jit
def _flag_noguard(v, first):
    # FLAG mutant 'guard' (tests only): flags even when first < 0.
    keep = (v & Int32(0x7FFFFFFF)) != Int32(0x7FFFFFFF)
    return v if keep else ((first | Int32(0x40000000)) | (v & Int32(-2147483648)))


@cute.jit
def load_sparse_quad(routes, request, offset):
    """Keep one contiguous row quadruple in its issuing lane's registers."""
    if cutlass.const_expr(isinstance(routes, SparseKVIndices)):
        source = routes.select_source_tile(offset, request)
        quad = source.load_quad(offset)
        first = _anchor(source)  # FLAG
        rows = cutlass.Array(Int32, 4, space=cutlass.AddressSpace.rmem)  # FLAG
        for j in cutlass.range_constexpr(4):  # FLAG
            rows[j] = _flag(quad[j], first)  # FLAG
        return rows
    rows = cutlass.Array(Int32, 4, space=cutlass.AddressSpace.rmem)
    for j in cutlass.range_constexpr(4):
        rows[j] = Int32(0x7FFFFFFF)
    if offset + Int32(3) < routes.shape[0]:
        if cutlass.const_expr(routes.stride[0] == 1):
            values = cutlass.Pointer(routes.iterator + offset + request * routes.stride[1], dtype=Int32).load(count=4, alignment=4)
            for j in cutlass.range_constexpr(4):
                rows[j] = values[j]
        else:
            for j in cutlass.range_constexpr(4):
                rows[j] = Int32(routes[offset + j, request])
    else:
        for j in cutlass.range_constexpr(4):
            if offset + Int32(j) < routes.shape[0]:
                rows[j] = Int32(routes[offset + j, request])
    return rows


@cute.jit
def load_sparse_quad_noguard(routes, request, offset):
    """FLAG mutant 'guard' (tests only): load_sparse_quad without the anchor guards."""
    if cutlass.const_expr(isinstance(routes, SparseKVIndices)):
        source = routes.select_source_tile(offset, request)
        quad = source.load_quad(offset)
        first = _anchor_noguard(source)
        rows = cutlass.Array(Int32, 4, space=cutlass.AddressSpace.rmem)
        for j in cutlass.range_constexpr(4):
            rows[j] = _flag_noguard(quad[j], first)
        return rows
    rows = cutlass.Array(Int32, 4, space=cutlass.AddressSpace.rmem)
    for j in cutlass.range_constexpr(4):
        rows[j] = Int32(0x7FFFFFFF)
    if offset + Int32(3) < routes.shape[0]:
        if cutlass.const_expr(routes.stride[0] == 1):
            values = cutlass.Pointer(routes.iterator + offset + request * routes.stride[1], dtype=Int32).load(count=4, alignment=4)
            for j in cutlass.range_constexpr(4):
                rows[j] = values[j]
        else:
            for j in cutlass.range_constexpr(4):
                rows[j] = Int32(routes[offset + j, request])
    else:
        for j in cutlass.range_constexpr(4):
            if offset + Int32(j) < routes.shape[0]:
                rows[j] = Int32(routes[offset + j, request])
    return rows


@cute.jit
def _decode_sparse_quad(primary, extra, raw):
    """Select a source and map masked row sentinels to TMA zero-fill rows."""
    rows = cutlass.Array(Int32, TMA_GATHER_ROWS, space=cutlass.AddressSpace.rmem)
    for j in cutlass.range_constexpr(TMA_GATHER_ROWS):
        # FLAG strip (stock: & 0x7FFFFFFF). Stock rows are < 2**30 (k31_pts_tailflag.check_pool); the stock sentinel becomes 0x3FFFFFFF,
        # still out of bounds (zero fill).
        rows[j] = raw[j] & Int32(0x3FFFFFFF)
    return select_gather_map(primary, extra, raw[0] < 0), rows


@cute.jit
def gather4_uniform_quad_slices(dst, primary, extra, column, raw, barrier, *, num_slices: cutlass.Constexpr[int],
                                dst_stride: cutlass.Constexpr[int], col_stride: cutlass.Constexpr[int]):
    """Issue 2CTA feature slices from a warp-uniform cached row quadruple (FLAG: through the bit-30 strip)."""
    descriptor, rows = _decode_sparse_quad(primary, extra, raw)  # FLAG
    _gather4_slices(dst, descriptor, column, rows, barrier, num_slices=num_slices, dst_stride=dst_stride, col_stride=col_stride)


@consumer_work(returns=(_PO.cached_mask_low, _PO.cached_mask_high))
@cute.jit
def read_sparse_mask(self, stage_info):  # name must stay 'read_sparse_mask': the resource proxy registers work methods by __name__
    lane = cute.arch.thread_idx()[0] % 32
    half = (cute.arch.thread_idx()[0] % 128) // 64
    base = stage_info.stage_idx * 128 + half * 64
    tile = stage_info.work_tile.k_index_base + Int32(stage_info.loop_offset)
    token = tile * Int32(128) + half * Int32(64) + lane
    length = Int32(stage_info.work_tile.k_len)
    low = self.smem_sparse_offsets[base + lane]
    high = self.smem_sparse_offsets[base + lane + 32]
    # FLAG: masked = bit 30 (a FLAG row, or the stock sentinel, whose low 31 bits are all ones) or past k_len
    low_bits = Int32(cute.arch.vote_ballot_sync(((low & Int32(0x40000000)) != Int32(0)) | (token >= length)))
    high_bits = Int32(cute.arch.vote_ballot_sync(((high & Int32(0x40000000)) != Int32(0)) | (token + Int32(32) >= length)))
    return low_bits, high_bits


def install(mode="flag"):
    """mode: 'flag' (served), 'mask' (mutant: stock mask, must change tail outputs), 'guard' (mutant: no anchor guard)."""
    if mode not in ("flag", "mask", "guard"):
        raise ValueError(f"install mode {mode!r}")
    _R.load_sparse_quad = load_sparse_quad_noguard if mode == "guard" else load_sparse_quad
    _R.gather4_uniform_quad_slices = gather4_uniform_quad_slices
    done = ["2cta.load_sparse_quad" + ("(noguard)" if mode == "guard" else ""), "2cta.gather4_uniform_quad_slices"]
    if mode != "mask":
        _PO.read_sparse_mask = read_sparse_mask
        done.append("2cta.read_sparse_mask")
    return done
