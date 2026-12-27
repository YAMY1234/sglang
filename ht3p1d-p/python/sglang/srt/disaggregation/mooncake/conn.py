from __future__ import annotations

import concurrent.futures
import dataclasses
import logging
import os
import struct
import threading
import time
import traceback
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
import numpy.typing as npt
import torch
from prometheus_client import Counter

from sglang.srt.disaggregation.base.conn import KVArgs, KVPoll, StateType
from sglang.srt.disaggregation.common.conn import (
    ABORT_ACK_TAG,
    ABORT_TAG,
    STATE_DST_TAG,
    AbortNotification,
    CommonKVBootstrapServer,
    CommonKVManager,
    CommonKVReceiver,
    CommonKVSender,
)
from sglang.srt.disaggregation.common.staging_handler import (
    STAGING_WATERMARK_WAIT_S,
    DecodeStagingContext,
    PrefillStagingContext,
    StagingManagerMixin,
    StagingRegisterInfo,
    StagingTransferInfo,
    handle_staging_rsp,
    handle_watermark_msg,
)
from sglang.srt.disaggregation.common.utils import (
    AuxDataCodec,
    DCPTokenTransferPlan,
    FastQueue,
    TransferKVChunk,
    bind_thread_to_device,
    build_dcp_chunk_rows,
    build_dcp_token_transfer_plan,
    contiguous_runs,
    group_concurrent_contiguous,
    pack_int_lists,
    paged_pack_rows,
    paged_transfer_blocks,
    row_transfer_blocks,
    run_on_device,
    transfer_blocks_from_runs,
    unpack_int_lists,
    wait_cuda,
)
from sglang.srt.disaggregation.mooncake.utils import (
    _validate_efa_allocator_compatibility,
    check_mooncake_custom_mem_pool_enabled,
)
from sglang.srt.disaggregation.utils import (
    DisaggregationMode,
    build_dsa_tail_transfer_blocks,
    build_transfer_entry_pairs,
    compute_mamba_state_slice_byte_blocks,
    filter_kv_indices_for_shard_rank,
    is_elided_entry,
    resolve_dcp_dst_entry_indices,
    should_send_replicated_state,
    slice_dsa_tail_dst_ptrs_for_pp,
)
from sglang.srt.distributed.parallel_state import get_mooncake_transfer_engine
from sglang.srt.environ import envs
from sglang.srt.observability.mooncake_trace import (
    MooncakeRequestStage,
    mooncake_trace_func,
    mooncake_trace_slice,
)
from sglang.srt.observability.trace import (
    TraceNullContext,
    TraceReqContext,
    trace_set_thread_info,
)
from sglang.srt.runtime_context import (
    get_device,
    get_memory,
    get_observability,
    get_parallel,
    get_schedule,
    get_spec,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.network import NetworkAddress

logger = logging.getLogger(__name__)


# K31_PFUSE v1.0 (prefill-k PFKG414.1, 12-13 PST, Claude Code; VR200 internal; default off). The served form of PFUSE (PFAB
# hecate:1597648: UP +7.92 ms a forward on PP1-PP6, descriptors equal, engaged). SGLANG_K31_PFUSE=1: send_kvcache_dcp sends the packed
# DCP chunk from one vectorized pass per chunk for every decode DCP rank: the same pack rows, descriptors, SEND_CALLS split and engine
# calls as the served packed path (gates: lev/pfuse_srv/test_pfuse_srv.py, lev/skipkv/v06/test_pfuse_v06.py,
# kit/pfab/test/test_pfuse_served.py). A layout it does not cover (draft entries, no pack cache, SEND_CALLS <= 0, no custom pool, an
# odd index-K layout, a pack that does not fit) runs the served path (counted fb). Unset, or any value but 1: the served code.
# In-situ check: the first SGLANG_K31_PFUSE_CHECK_FIRST (8) rank sends of a process and every SGLANG_K31_PFUSE_CHECK_EVERY-th (61;
# 0 = none) are checked before PFUSE submits anything: the served packed path runs on the CPU (private cache, computed bases, a
# capture executor: no device op, no transfer); its pack segments (pointers, rows, widths) must equal the segments PFUSE packed for
# this chunk (kept in the real chunk cache, so a pack reused across ranks is checked too) and its engine-call lists must equal PFUSE's.
# A mismatch fails loudly: a 'K31_PFUSE v1.0 CHECK FAIL' line on stderr and logger.error, PFUSE off for the rest of the process, and
# this send goes through the served path, so no PFUSE bytes leave after a failed check (SGLANG_K31_PFUSE_ON_FAIL=raise raises).
# Proof lines on stderr: 'K31_PFUSE v1.0 engaged' at import; every 60 s of sends the counts and the check time ('on').
_K31_PFUSE = os.environ.get("SGLANG_K31_PFUSE", "0").strip() == "1"
_K31_PFUSE_CHECK_FIRST = int(os.environ.get("SGLANG_K31_PFUSE_CHECK_FIRST", "8"))
_K31_PFUSE_CHECK_EVERY = int(os.environ.get("SGLANG_K31_PFUSE_CHECK_EVERY", "61"))
_K31_PFUSE_ON_FAIL = os.environ.get("SGLANG_K31_PFUSE_ON_FAIL", "served").strip()
# sendpath-1226 (default off): SGLANG_K31_PFUSE_PAGED=1 packs the DSA index-K in decode's page layout, as the served path does, so a
# run of decode pages is one descriptor per buffer instead of two per page; the XT stats then count PFUSE's descriptors too.
_K31_PFUSE_PAGED = os.environ.get("SGLANG_K31_PFUSE_PAGED", "0").strip() == "1"
if _K31_PFUSE_CHECK_FIRST < 0 or _K31_PFUSE_CHECK_EVERY < 0 or _K31_PFUSE_ON_FAIL not in ("served", "raise"):
    raise ValueError(
        "K31_PFUSE v1.0: SGLANG_K31_PFUSE_CHECK_FIRST and _CHECK_EVERY must be >= 0, SGLANG_K31_PFUSE_ON_FAIL served or raise"
    )
_K31_PFUSE_LOCK = threading.Lock()
_K31_PFUSE_KEYS = ("sends", "fb", "redst", "chk_ok", "chk_fail", "chk_skip", "chk_err")
_k31_pf = {"n": dict.fromkeys(_K31_PFUSE_KEYS, 0), "seq": 0, "off": False, "chk_s": 0.0, "chk_max_s": 0.0, "t_log": 0.0}
_K31_Z1 = np.zeros(1, dtype=np.int64)
if _K31_PFUSE:
    os.write(2, ("K31_PFUSE v1.0 engaged pid=%d check_first=%d check_every=%d on_fail=%s\n" % (
        os.getpid(), _K31_PFUSE_CHECK_FIRST, _K31_PFUSE_CHECK_EVERY, _K31_PFUSE_ON_FAIL)).encode())


def _k31_pf_line(tag):
    st = _k31_pf
    n = st["n"]
    nchk = n["chk_ok"] + n["chk_fail"] + n["chk_skip"] + n["chk_err"]
    return "K31_PFUSE v1.0 %s pid=%d %s chk_ms_total=%.1f chk_ms_mean=%.3f chk_ms_max=%.3f off=%d\n" % (
        tag, os.getpid(), " ".join("%s=%d" % (k, n[k]) for k in _K31_PFUSE_KEYS), st["chk_s"] * 1e3,
        st["chk_s"] * 1e3 / nchk if nchk else 0.0, st["chk_max_s"] * 1e3, st["off"])


def _k31_pf_count(key, clock=time.monotonic):
    st = _k31_pf
    with _K31_PFUSE_LOCK:
        st["n"][key] += 1
        now = clock()
        if now - st["t_log"] >= 60.0:
            st["t_log"] = now
            os.write(2, _k31_pf_line("on").encode())


def _k31_plan_only_bases(pack_buffer, segments, paged=None):
    """pack_dcp_row_segments (common/dcp_pack.py fb66a5c5 l.103-165) without the device: the same plan loop, None cases, row
    concatenation and bases; no set_device, H2D row copy, gather launch or stream sync (modes planonly / hostonly)."""
    from sglang.srt.disaggregation.common.dcp_pack import (
        _GATHER_BLOCK_BYTES,
        _MAX_GATHER_GRID_Y,
    )

    plan = []
    offset = 0
    for ptrs, rows, widths in segments:
        n = int(np.asarray(rows).size)
        widths = [int(width) for width in widths]
        if len(ptrs) != len(widths):
            raise ValueError(
                f"PD DCP pack segment has {len(ptrs)} buffers but {len(widths)} widths"
            )
        if n == 0 or not ptrs:
            plan.append((rows, widths, offset, n))
            continue
        if -(-n * max(widths) // _GATHER_BLOCK_BYTES) > _MAX_GATHER_GRID_Y:
            return None
        plan.append((rows, widths, offset, n))
        offset += n * sum(widths)
    paged_offset = offset
    if paged is not None:
        if -(-int(paged.src_rows.size) * max(b for _, b in paged.pieces) // _GATHER_BLOCK_BYTES) > _MAX_GATHER_GRID_Y:
            return None
        offset += len(paged.src_ptrs) * paged.region_nbytes
    if not pack_buffer.fits(offset):
        return None
    all_rows = [np.asarray(rows, dtype=np.int64) for rows, _, _, n in plan if n]
    if paged is not None:
        all_rows += [paged.src_rows, paged.out_rows]
    if all_rows:
        np.concatenate(all_rows)  # the served host step before its H2D copy
    base_ptr = pack_buffer.get_ptr()
    bases = []
    for _, widths, seg_offset, n in plan:
        seg_bases = []
        entry_offset = seg_offset
        for width in widths:
            seg_bases.append(base_ptr + entry_offset)
            entry_offset += n * width
        bases.append(seg_bases)
    if paged is not None:
        bases.append([base_ptr + paged_offset + j * paged.region_nbytes for j in range(len(paged.src_ptrs))])
    return bases

def _k31_pfuse_runs(brk, n):
    """Run starts and lengths of n rows given brk[i] = 'a run ends after row i' (row_transfer_blocks' run_starts / run_lens)."""
    starts = np.flatnonzero(brk)
    starts += 1
    starts = np.concatenate((_K31_Z1, starts))
    lens = np.empty_like(starts)
    lens[:-1] = starts[1:] - starts[:-1]
    lens[-1] = n - starts[-1]
    return starts, lens

def _k31_pfuse_desc(chunk, dst_kv_indices, page_size):
    """The rank-independent part of every decode rank's descriptors for one destination page table: source addresses and lengths
    for the whole chunk in the served order (rank, then entry, then run), destination offsets without the rank's buffer bases,
    and each rank's run ranges and place in that order."""
    spans, local, bases, widths, pieces = chunk["spans"], chunk["local"], chunk["bases"], chunk["widths"], chunk["pieces"]
    dst_pages = np.asarray(dst_kv_indices, dtype=np.int64)
    lq, lr = np.divmod(local, page_size)
    pg = dst_pages[lq]
    rows = pg * page_size
    rows += lr
    n = int(rows.size)
    brk = (rows[1:] - rows[:-1]) != 1  # packed sources are consecutive, so a run breaks where the destination row does
    for start, _ in spans:  # runs never cross decode ranks (served: one row_transfer_blocks call per rank)
        if 0 < start < n:
            brk[start - 1] = True
    starts_m, lens_m = _k31_pfuse_runs(brk, n)
    bounds = [b for span in spans for b in span]
    mr = np.searchsorted(starts_m, bounds).tolist()
    w = np.asarray(widths, dtype=np.int64)[:, None]
    src_m = starts_m * w
    src_m += np.asarray(bases[0], dtype=np.int64)[:, None]
    dst_m = rows[starts_m] * w
    len_m = lens_m * w
    xr = None
    src_x, dst_x, len_x = [], [], []
    if pieces:
        # index-K units are consecutive only within one destination page (every piece has more units a page than tokens)
        brk_x = brk | (lr[1:] == 0)
        starts_x, lens_x = _k31_pfuse_runs(brk_x, n)
        xr = np.searchsorted(starts_x, bounds).tolist()
        pg_x = pg[starts_x]
        lr_x = lr[starts_x]
        for (width, unit_offset, units_per_page), piece_bases in zip(pieces, bases[1:]):
            units = pg_x * units_per_page
            units += lr_x
            if unit_offset:
                units += unit_offset
            sx = starts_x * width
            src_x.append(sx[None, :] + np.asarray(piece_bases, dtype=np.int64)[:, None])
            dst_x.append(units * width)
            len_x.append(lens_x * width)
    parts_s, parts_l, place = [], [], []
    pos = 0
    for r in range(len(spans)):
        a, b = mr[2 * r], mr[2 * r + 1]
        count = 0
        for e in range(src_m.shape[0]):
            parts_s.append(src_m[e, a:b])
            parts_l.append(len_m[e, a:b])
            count += b - a
        if xr is not None:
            c, d = xr[2 * r], xr[2 * r + 1]
            for k in range(len(src_x)):
                for j in range(src_x[k].shape[0]):
                    parts_s.append(src_x[k][j, c:d])
                    parts_l.append(len_x[k][c:d])
                    count += d - c
        place.append((pos, count))
        pos += count
    return {
        "src": np.concatenate(parts_s) if parts_s else _K31_Z1[:0],
        "len": np.concatenate(parts_l) if parts_l else _K31_Z1[:0],
        "dst_m": dst_m,
        "dst_x": dst_x,
        "mr": mr,
        "xr": xr,
        "place": place,
        "nbuf": [x.shape[0] for x in src_x],
    }

class _K31Capture:
    """K31_SKIPKV v0.6: an executor that runs nothing; it records each submitted send's three lists (from the (session, blocks) form of
    _transfer_data / _k31_transfer_surrogate or the (session, src, dst, lengths) form of the engine call) and returns a finished 0."""

    def __init__(self):
        self.calls = []

    def submit(self, fn, mooncake_session_id, *args):
        if len(args) == 1:
            blocks = args[0]
            lists = tuple(list(x) for x in zip(*blocks)) if blocks else ([], [], [])
        else:
            lists = tuple(list(x) for x in args)
        self.calls.append(lists)
        future = concurrent.futures.Future()
        future.set_result(0)
        return future


def _k31_segs_diff(got, ref):
    """None when PFUSE's pack segments equal the served path's (pointers, rows by value, widths), else where they first differ."""
    if ref is None:
        return "served path made no pack"
    if got is None or len(got) != len(ref):
        return "segment count %s vs served %d" % (None if got is None else len(got), len(ref))
    for i, ((pg, rg, wg), (pr, rr, wr)) in enumerate(zip(got, ref)):
        if [int(p) for p in pg] != [int(p) for p in pr]:
            return "segment %d pointers" % i
        if [int(w) for w in wg] != [int(w) for w in wr]:
            return "segment %d widths" % i
        rg, rr = np.asarray(rg), np.asarray(rr)
        if rg.shape != rr.shape:
            return "segment %d rows %s vs served %s" % (i, rg.shape, rr.shape)
        bad = np.flatnonzero(rg != rr)
        if bad.size:
            j = int(bad[0])
            return "segment %d row %d: %d vs served %d (%d rows differ)" % (i, j, int(rg[j]), int(rr[j]), bad.size)
    return None


def _k31_pfuse_check(mgr, mooncake_session_id, prefill_kv_indices, dst_kv_indices, kw, segs, calls):
    """K31_PFUSE v1.0 in-situ check of one rank send before it is submitted: the served packed path on the CPU (private cache,
    computed bases, capture executor; no device op, no transfer) against PFUSE's pack segments and engine-call lists. Returns None
    when they are equal, or when the check is skipped (a layout the served path does not pack) or errs (counted); else the first
    mismatch."""
    t0 = time.perf_counter()
    what = None
    try:
        cap = _K31Capture()
        ref_cache = {}
        plan = build_dcp_token_transfer_plan(
            prefill_kv_indices,
            dst_kv_indices,
            physical_page_size=mgr.kv_args.page_size,
            dcp_size=kw["dst_dcp_size"],
            dcp_rank=kw["dst_dcp_rank"],
            src_page_offset=kw["src_page_offset"],
            decode_prefix_len=kw["decode_prefix_len"],
            num_kv_tokens=kw["num_kv_tokens"],
            draft_rows_collapsed=kw["draft_rows_collapsed"],
        )
        if plan.empty():
            what = "calls: the served plan of this rank is empty, PFUSE has %d calls" % len(calls)
        else:
            ret = mgr._send_kvcache_dcp_chunk_packed(
                mooncake_session_id,
                prefill_kv_indices,
                plan,
                dst_kv_indices=dst_kv_indices,
                src_kv_ptrs=kw["src_kv_ptrs"],
                dst_kv_ptrs=kw["dst_kv_ptrs"],
                dst_kv_item_lens=kw["dst_kv_item_lens"],
                dcp_token_item_lens=kw["dcp_token_item_lens"],
                num_target=kw["num_target"],
                dst_dcp_size=kw["dst_dcp_size"],
                dst_dcp_rank=kw["dst_dcp_rank"],
                src_page_offset=kw["src_page_offset"],
                decode_prefix_len=kw["decode_prefix_len"],
                num_kv_tokens=kw["num_kv_tokens"],
                draft_rows_collapsed=kw["draft_rows_collapsed"],
                dsa_index_k=kw["dsa_index_k"],
                pack_buffer=kw["pack_buffer"],
                pack_cache=ref_cache,
                executor=cap,
                k31_ref=True,
            )
            if ret is None:
                _k31_pf_count("chk_skip")
                return None
            what = _k31_segs_diff(segs, ref_cache.get("k31_ref_segments"))
            if what is None:
                got = [tuple(c) for c in calls]
                if cap.calls != got:
                    i = next((i for i, (a, b) in enumerate(zip(cap.calls, got)) if a != b), min(len(cap.calls), len(got)))
                    what = "calls: first differing call %d of served %d / PFUSE %d (descriptors served %d / PFUSE %d)" % (
                        i, len(cap.calls), len(got), sum(len(c[0]) for c in cap.calls), sum(len(c[0]) for c in got))
    except Exception as e:  # a check that cannot run never breaks the send; it is counted and printed
        _k31_pf_count("chk_err")
        if _k31_pf["n"]["chk_err"] <= 3:
            os.write(2, ("K31_PFUSE v1.0 CHECK ERR pid=%d %s: %s\n" % (os.getpid(), type(e).__name__, str(e)[:300])).encode())
        return None
    finally:
        dt = time.perf_counter() - t0
        with _K31_PFUSE_LOCK:
            _k31_pf["chk_s"] += dt
            _k31_pf["chk_max_s"] = max(_k31_pf["chk_max_s"], dt)
    if what is None:
        _k31_pf_count("chk_ok")
    return what


def _k31_pfuse_fail(what, dst_dcp_rank, num_kv_tokens, seq):
    """A failed in-situ check: loud line, PFUSE off for the rest of the process; raise under SGLANG_K31_PFUSE_ON_FAIL=raise."""
    st = _k31_pf
    with _K31_PFUSE_LOCK:
        st["n"]["chk_fail"] += 1
        st["off"] = True
        nfail = st["n"]["chk_fail"]
    line = ("K31_PFUSE v1.0 CHECK FAIL pid=%d rank=%d tokens=%d seq=%d what=%s; PFUSE is off for the rest of this process and "
            "this send goes through the served path" % (os.getpid(), dst_dcp_rank, num_kv_tokens, seq, what))
    if nfail <= 20 or nfail % 100 == 0:
        os.write(2, (line + "\n").encode())
        os.write(2, _k31_pf_line("fail").encode())
        logger.error(line)
    if _K31_PFUSE_ON_FAIL == "raise":
        raise RuntimeError(line)


def _k31_pfuse_send(
    mgr,
    mooncake_session_id,
    prefill_kv_indices,
    dst_kv_indices,
    *,
    src_kv_ptrs,
    dst_kv_ptrs,
    dst_kv_item_lens,
    dcp_token_item_lens,
    num_target,
    num_draft,
    dst_dcp_size,
    dst_dcp_rank,
    src_page_offset,
    decode_prefix_len,
    num_kv_tokens,
    draft_rows_collapsed,
    dsa_index_k,
    pack_buffer,
    pack_cache,
    executor,
):
    """One decode DCP rank's share of a chunk, sent as the served packed path sends it, from one vectorized pass per chunk for
    every rank (K31_SKIPKV v0.6 mode pfuse, which PFAB measured; here always with the real pack). Returns None, having sent nothing,
    when the served path must run: a layout PFUSE does not cover (draft entries, no pack cache, SEND_CALLS <= 0, no custom pool,
    odd index-K layout), an input the served path rejects (it raises there), a pack that does not fit (the served path then falls
    back per rank), or a failed in-situ check."""
    t0 = time.perf_counter()
    page_size = mgr.kv_args.page_size
    dcp = dst_dcp_size
    served_calls = envs.SGLANG_DISAGG_DCP_SEND_CALLS.get()
    if (
        num_draft
        or num_target <= 0
        or pack_buffer is None
        or pack_cache is None
        or not mgr.enable_custom_mem_pool
        or not envs.SGLANG_DISAGG_DCP_CHUNK_PACK.get()
        or served_calls <= 0
        or not num_kv_tokens
        or num_kv_tokens < 0
        or dcp <= 0
        or not 0 <= dst_dcp_rank < dcp
        or len(dst_kv_ptrs) < num_target
        or decode_prefix_len % (page_size * dcp)
    ):
        return None
    pieces = ()
    ix_dst = ()
    if dsa_index_k is not None:
        ix_src, ix_dst, page_bytes = dsa_index_k
        value_bytes, scale_bytes = mgr.kv_args.dsa_index_k_token_bytes
        if (
            not ix_src
            or len(ix_dst) != len(ix_src)
            or page_bytes % value_bytes
            or (page_size * value_bytes) % scale_bytes
        ):
            return None
        pieces = tuple(
            (width, offset // width, page_bytes // width)
            for width, offset in ((value_bytes, 0), (scale_bytes, page_size * value_bytes))
        )
        if min(units_per_page for _, _, units_per_page in pieces) <= page_size:
            return None
    paged = _K31_PFUSE_PAGED and bool(pieces)
    if paged and page_bytes != page_size * (value_bytes + scale_bytes):
        return None
    widths = [dcp_token_item_lens[e] for e in range(num_target)]
    key = (
        "k31_pfuse",
        dcp,
        src_page_offset,
        decode_prefix_len,
        num_kv_tokens,
        tuple((src_kv_ptrs[e], widths[e]) for e in range(num_target)),
        None if dsa_index_k is None else (tuple(dsa_index_k[0]), dsa_index_k[2]),
    )
    chunk = pack_cache.get(key)
    if chunk is not None and paged and chunk["dst"] is not dst_kv_indices and not np.array_equal(chunk["dst"], dst_kv_indices):
        chunk = None  # a paged pack is laid out for the decode page table it was made for
    if chunk is None:
        from sglang.srt.disaggregation.common.dcp_pack import (
            PagedSegment,
            pack_dcp_row_segments,
        )

        # Rank r owns the chunk offsets t = first_r + k * dcp (build_dcp_token_transfer_plan); its local destination row is
        # (src_page_offset * page_size + t) // dcp = (src_page_offset * page_size + first_r) // dcp + k.
        chunk_start = decode_prefix_len + src_page_offset * page_size
        base_local = src_page_offset * page_size
        t_parts, l_parts, spans = [], [], []
        pos = 0
        for r in range(dcp):
            first = (r - chunk_start) % dcp
            t = np.arange(first, num_kv_tokens, dcp, dtype=np.int64)
            lo = (base_local + first) // dcp
            t_parts.append(t)
            l_parts.append(np.arange(lo, lo + t.size, dtype=np.int64))
            spans.append((pos, pos + int(t.size)))
            pos += int(t.size)
        offsets = np.concatenate(t_parts)
        local = np.concatenate(l_parts)
        q, rem = np.divmod(offsets, page_size)
        src_page = np.asarray(prefill_kv_indices, dtype=np.int64)[q]
        rows = src_page * page_size
        rows += rem
        segments = [([src_kv_ptrs[e] for e in range(num_target)], rows, list(widths))]
        paged_seg = paged_rows = None
        if paged:
            lq, lr = np.divmod(local, page_size)
            dst_rows = np.asarray(dst_kv_indices, dtype=np.int64)[lq] * page_size + lr
            out_rows, first_pages, num_pages = paged_pack_rows(dst_rows, dict(enumerate(spans)), page_size)
            paged_pieces = [(0, value_bytes), (page_size * value_bytes, scale_bytes)]
            paged_seg = PagedSegment(dsa_index_k[0], rows, out_rows, num_pages * page_bytes, page_size, page_bytes, paged_pieces)
            paged_rows = (dst_rows, first_pages, paged_pieces)
        for width, unit_offset, units_per_page in () if paged else pieces:
            units = src_page * units_per_page  # = rows // page_size * units_per_page + unit_offset + rows % page_size
            if unit_offset:
                units += unit_offset
            units += rem
            segments.append((dsa_index_k[0], units, [width] * len(dsa_index_k[0])))
        pack_cache.clear()
        bases = pack_dcp_row_segments(pack_buffer, segments, paged_seg)
        if bases is None:
            return None
        chunk = {"spans": spans, "local": local, "bases": bases, "widths": widths, "pieces": () if paged else pieces, "dst": None,
                 "desc": None, "segs": segments, "paged": paged_rows}
        pack_cache[key] = chunk
    if chunk["dst"] is None or (
        chunk["dst"] is not dst_kv_indices and not np.array_equal(chunk["dst"], dst_kv_indices)
    ):
        if chunk["dst"] is not None:
            _k31_pf_count("redst")
        chunk["desc"] = _k31_pfuse_desc(chunk, dst_kv_indices, page_size)
        chunk["dst"] = dst_kv_indices
    desc = chunk["desc"]
    pos, count = desc["place"][dst_dcp_rank]
    if count == 0:
        _k31_pf_count("sends")
        return mgr._await_transfer_futures([])
    a, b = desc["mr"][2 * dst_dcp_rank], desc["mr"][2 * dst_dcp_rank + 1]
    parts_d = [desc["dst_m"][e, a:b] + int(dst_kv_ptrs[e]) for e in range(num_target)]
    if desc["xr"] is not None:
        c, d = desc["xr"][2 * dst_dcp_rank], desc["xr"][2 * dst_dcp_rank + 1]
        for dst_x in desc["dst_x"]:
            parts_d.extend(dst_x[c:d] + int(ptr) for ptr in ix_dst)
    dst = np.concatenate(parts_d)
    src = desc["src"][pos : pos + count]
    lens = desc["len"][pos : pos + count]
    num_ix = 0
    if chunk["paged"] is not None:
        dst_rows, first_pages, paged_pieces = chunk["paged"]
        start, end = chunk["spans"][dst_dcp_rank]
        jobs = paged_transfer_blocks(dst_rows[start:end], first_pages[dst_dcp_rank], list(zip(chunk["bases"][1], ix_dst)),
                                     page_rows=page_size, page_nbytes=page_bytes, pieces=paged_pieces)
        ix = np.asarray([b for blocks in jobs for b in blocks], dtype=np.int64).reshape(-1, 3)
        num_ix = ix.shape[0]
        src, dst, lens = np.concatenate((src, ix[:, 0])), np.concatenate((dst, ix[:, 1])), np.concatenate((lens, ix[:, 2]))
        count += num_ix
    t1 = time.perf_counter()
    step = -(-count // served_calls)
    calls = [
        (src[i : i + step].tolist(), dst[i : i + step].tolist(), lens[i : i + step].tolist())
        for i in range(0, count, step)
    ]
    with _K31_PFUSE_LOCK:
        seq = _k31_pf["seq"]
        _k31_pf["seq"] = seq + 1
    if seq < _K31_PFUSE_CHECK_FIRST or (_K31_PFUSE_CHECK_EVERY and seq % _K31_PFUSE_CHECK_EVERY == 0):
        what = _k31_pfuse_check(
            mgr,
            mooncake_session_id,
            prefill_kv_indices,
            dst_kv_indices,
            dict(
                src_kv_ptrs=src_kv_ptrs,
                dst_kv_ptrs=dst_kv_ptrs,
                dst_kv_item_lens=dst_kv_item_lens,
                dcp_token_item_lens=dcp_token_item_lens,
                num_target=num_target,
                dst_dcp_size=dst_dcp_size,
                dst_dcp_rank=dst_dcp_rank,
                src_page_offset=src_page_offset,
                decode_prefix_len=decode_prefix_len,
                num_kv_tokens=num_kv_tokens,
                draft_rows_collapsed=draft_rows_collapsed,
                dsa_index_k=dsa_index_k,
                pack_buffer=pack_buffer,
            ),
            chunk["segs"],
            calls,
        )
        if what is not None:
            _k31_pfuse_fail(what, dst_dcp_rank, num_kv_tokens, seq)
            return None
    _k31_pf_count("sends")
    split = getattr(mgr._xt_split, "v", None) if _K31_PFUSE_PAGED and mgr._xt_interval > 0 else None
    t2 = time.perf_counter()
    futures = [
        executor.submit(mgr.engine.batch_transfer_sync, mooncake_session_id, s, d, n)
        for s, d, n in calls
    ]
    try:
        return mgr._await_transfer_futures(futures)
    finally:
        # No write may outlive this call: the next rank reuses the pack.
        concurrent.futures.wait(futures)
        if split is not None:
            split[0] += t1 - t0
            split[1] += t2 - t1
            split[2] += time.perf_counter() - t2
            split[3] += count
            split[4] += int(lens.sum())
            split[5] += num_ix


FAILED_SESSION_RECOVERIES = Counter(
    "sglang:failed_session_recoveries_total",
    "Number of mooncake_session_ids un-blacklisted via probe.",
)


@dataclasses.dataclass
class FailedSessionProbe:
    """Probe schedule of one blacklisted session, in time.monotonic()."""

    last_requested: float
    next_probe_at: float
    interval: float


class _RoomSends:
    """Prefill: one room's transfer jobs on this rank, as counts that only grow, each
    written by one thread: posted by the scheduler (add_transfer_request), state_posted
    under _state_last_lock (_handle_state_dst), done and state_done by the room's transfer
    worker when a job is sent or dropped. No lock is taken to read them."""

    __slots__ = ("posted", "done", "state_posted", "state_done")

    def __init__(self):
        self.posted = self.done = self.state_posted = self.state_done = 0


class _SendWait:
    """One room's send on this rank, for a free held behind it (forward_safe_free.SendHold). Only the host
    waits for it: the transfer worker that ends the send itself waits for GPU work (index copies, the DCP
    pack), so a GPU stream must never wait for the worker."""

    __slots__ = ("kv_mgr", "room")

    def __init__(self, kv_mgr, room: int):
        self.kv_mgr, self.room = kv_mgr, room

    def ended(self) -> bool:
        return self.kv_mgr.room_sends_ended(self.room)

    def wait_host(self) -> None:
        cv = self.kv_mgr._send_cv
        with cv:
            cv.wait_for(self.ended)


class _StateWait(_SendWait):
    """SGLANG_PP_PD_RELEASE_STATE_AT_SEND: a _SendWait that also waits for a parked state still to be released by
    STATE_DST (room_state_ended)."""

    __slots__ = ()

    def ended(self) -> bool:
        return self.kv_mgr.room_state_ended(self.room)


_UINT64_MASK = (1 << 64) - 1


def _mix_room_id(room: int) -> int:
    """Return the SplitMix64 hash of an integer room ID."""
    mixed = (room + 0x9E3779B97F4A7C15) & _UINT64_MASK
    mixed = ((mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9) & _UINT64_MASK
    mixed = ((mixed ^ (mixed >> 27)) * 0x94D049BB133111EB) & _UINT64_MASK
    return (mixed ^ (mixed >> 31)) & _UINT64_MASK


def _wait_cuda_bounded(kv_mgr, work, room: int, label: str) -> None:
    """wait_cuda, bounded by SGLANG_DISAGGREGATION_TRANSFER_TIMEOUT: past it the room
    is failed and the status check after the wait drops the chunk, so one stuck room
    no longer holds every room queued behind it on this transfer worker."""
    timeout = getattr(kv_mgr, "transfer_timeout", 0)
    if timeout <= 0:
        wait_cuda(work)
        return
    start = time.perf_counter()
    while not work.query():
        if room in kv_mgr.request_status and kv_mgr.check_status(room) == KVPoll.Failed:
            return
        waited = time.perf_counter() - start
        if waited >= timeout:
            kv_mgr.fail_room_on_timeout(room, f"transfer worker {label}", waited)
            return
        time.sleep(1e-4)


# decode
@dataclasses.dataclass
class TransferInfo:
    room: int
    endpoint: str
    dst_port: int
    mooncake_session_id: str
    dst_kv_indices: npt.NDArray[np.int32]
    dst_aux_index: int
    dst_state_indices: List[List[int]]  # parallel to receiver's state_types
    required_dst_info_num: int
    is_dummy: bool
    decode_prefix_len: Optional[int] = None
    dst_device_kv_indices: Optional[npt.NDArray[np.int32]] = None
    # SGLANG_PD_MAMBA_STATE_LAST: the MAMBA destination comes later, in STATE_DST.
    state_deferred: bool = False
    # Note: always put the optional staging field at the final (it will be set through 'STAGING_RSP' pkg when needed)
    staging: Optional[StagingTransferInfo] = None

    @classmethod
    def from_zmq(cls, msg: List[bytes]):
        if msg[4] == b"" and msg[5] == b"":
            is_dummy = True
            dst_kv_indices = np.array([], dtype=np.int32)
            dst_aux_index = None
            dst_state_indices = []
        else:
            dst_kv_indices = np.frombuffer(msg[4], dtype=np.int32)
            dst_aux_index = int(msg[5].decode("ascii"))
            dst_state_indices = unpack_int_lists(msg[6], "i")
            is_dummy = False
        return cls(
            room=int(msg[0].decode("ascii")),
            endpoint=msg[1].decode("ascii"),
            dst_port=int(msg[2].decode("ascii")),
            mooncake_session_id=msg[3].decode("ascii"),
            dst_kv_indices=dst_kv_indices,
            dst_aux_index=dst_aux_index,
            dst_state_indices=dst_state_indices,
            required_dst_info_num=int(msg[7].decode("ascii")),
            is_dummy=is_dummy,
            decode_prefix_len=(
                int(msg[8].decode("ascii")) if len(msg) > 8 and msg[8] != b"" else None
            ),
            dst_device_kv_indices=(
                np.frombuffer(msg[9], dtype=np.int32)
                if len(msg) > 9 and msg[9] != b""
                else None
            ),
            state_deferred=len(msg) > 10 and msg[10] == b"1",
        )


# decode
@dataclasses.dataclass
class KVArgsRegisterInfo:
    room: str
    endpoint: str
    dst_port: int
    mooncake_session_id: str
    dst_kv_ptrs: list[int]
    dst_aux_ptrs: list[int]
    dst_state_data_ptrs: List[List[int]]  # parallel to state_types (same below)
    dst_tp_rank: int
    dst_attn_tp_size: int
    dst_kv_item_len: int
    # for mamba state different tp slice transfer
    dst_state_item_lens: List[List[int]]
    dst_state_dim_per_tensor: List[List[int]]
    dst_kv_layer_ids: List[int]
    dst_state_layer_ids: List[List[int]]
    dst_dcp_size: int = 1
    dst_dcp_rank: int = 0
    requires_dcp_relayout: bool = False
    dcp_token_item_lens: Optional[List[int]] = None
    dst_draft_rows_dcp_collapsed: bool = False
    dst_kv_item_lens: List[int] = dataclasses.field(default_factory=list)
    staging_base_ptr: int = 0
    staging_total_size: int = 0
    staging: Optional[StagingRegisterInfo] = None

    @classmethod
    def from_zmq(cls, msg: List[bytes]):
        return cls(
            room=str(msg[0].decode("ascii")),
            endpoint=msg[1].decode("ascii"),
            dst_port=int(msg[2].decode("ascii")),
            mooncake_session_id=msg[3].decode("ascii"),
            dst_kv_ptrs=list(struct.unpack(f"{len(msg[4]) // 8}Q", msg[4])),
            dst_aux_ptrs=list(struct.unpack(f"{len(msg[5]) // 8}Q", msg[5])),
            dst_state_data_ptrs=unpack_int_lists(msg[6], "Q"),
            dst_tp_rank=int(msg[7].decode("ascii")),
            dst_attn_tp_size=int(msg[8].decode("ascii")),
            dst_kv_item_len=int(msg[9].decode("ascii")),
            dst_state_item_lens=(
                unpack_int_lists(msg[10], "I") if len(msg) > 10 else []
            ),
            dst_state_dim_per_tensor=(
                unpack_int_lists(msg[11], "I") if len(msg) > 11 else []
            ),
            dst_kv_layer_ids=(
                list(struct.unpack(f"{len(msg[12]) // 4}I", msg[12]))
                if len(msg) > 12 and msg[12] != b""
                else []
            ),
            dst_state_layer_ids=(
                unpack_int_lists(msg[13], "I")
                if len(msg) > 13 and msg[13] != b""
                else []
            ),
            staging_base_ptr=(
                struct.unpack("Q", msg[14])[0]
                if len(msg) > 14 and len(msg[14]) == 8
                else 0
            ),
            staging_total_size=(
                int(msg[15].decode("ascii")) if len(msg) > 15 and msg[15] != b"" else 0
            ),
            dst_dcp_size=(
                int(msg[16].decode("ascii")) if len(msg) > 16 and msg[16] != b"" else 1
            ),
            dst_dcp_rank=(
                int(msg[17].decode("ascii")) if len(msg) > 17 and msg[17] != b"" else 0
            ),
            dst_kv_item_lens=(
                list(struct.unpack(f"{len(msg[19]) // 8}Q", msg[19]))
                if len(msg) > 19 and msg[19]
                else []
            ),
            dst_draft_rows_dcp_collapsed=(len(msg) > 20 and msg[20] == b"1"),
            # Note: always put the staging field at the final
            staging=StagingRegisterInfo.from_zmq_fields(msg, 14, slot_ids_index=18),
        )


def _uses_flat_entry_layout(
    *,
    mla_backend: bool,
    force_flat: bool,
    has_layer_ids: bool,
    state_type: Optional[StateType],
    num_src_entries: int,
    num_dst_entries: int,
) -> bool:
    """One region per transfer entry, as opposed to plain MHA's K-then-V split.

    Shared by the transfer and the registration-time stride check so both
    judge the same entries. Unified SWA publishes one page-envelope region
    even on an MHA backend.
    """
    is_single_region_swa = (
        state_type == StateType.SWA and num_src_entries == 1 and num_dst_entries == 1
    )
    return mla_backend or force_flat or has_layer_ids or is_single_region_swa


class MooncakeKVManager(StagingManagerMixin, CommonKVManager):
    sender_trace_module = "mooncake"

    AUX_DATA_HEADER = b"AUX_DATA"
    # Implements teardown() below, so runtime PD role switching is supported.
    supports_role_switch = True
    # Bootstrap thread defers the ABORT ack until the transfer worker drains.
    supports_deferred_decode_kv_release = True
    # Prefill: notified when a room's job ends, for send_wait (SGLANG_PP_PD_RELEASE_OWN_SEND); None until the first.
    _send_cv: Optional[threading.Condition] = None
    # SGLANG_PD_DECODE_HEADROOM (set by the prefill loop): admitted room -> {decode rank
    # b"ip:port": sequence of its last headroom report received before its destinations}.
    # Decode reports after every destination on the same socket, so a report with a
    # higher sequence counts the room.
    decode_headroom_stamps: Optional[Dict[int, Dict[bytes, int]]] = None

    def __init__(
        self,
        args: KVArgs,
        disaggregation_mode: DisaggregationMode,
        server_args: ServerArgs,
        is_mla_backend: Optional[bool] = False,
    ):
        enable_custom_mem_pool, custom_mem_pool_type = (
            check_mooncake_custom_mem_pool_enabled()
        )
        _validate_efa_allocator_compatibility(
            enable_custom_mem_pool, custom_mem_pool_type
        )
        super().__init__(args, disaggregation_mode, server_args, is_mla_backend)
        self.init_engine()
        self.register_buffer_to_engine()
        self.enable_staging = envs.SGLANG_DISAGG_STAGING_BUFFER.get()
        self.max_transfer_batch_indices = (
            envs.SGLANG_MOONCAKE_MAX_TRANSFER_BATCH_INDICES.get()
        )
        self.enable_trace = get_observability().enable_trace
        # Set by teardown() to make worker threads exit (P<->D role switch).
        self._stopped = False
        self._worker_threads: List[threading.Thread] = []
        # The first P-side worker thread (transfer worker, bootstrap thread) that ended by an exception, with its
        # traceback: the scheduler raises it at its next pass (process_disagg_prefill_inflight_queue).
        self.worker_failure: Optional[str] = None
        self._dcp_send_stats_lock = threading.Lock()
        self._dcp_send_stats = self._new_dcp_send_stats()
        self._xt_interval = envs.SGLANG_DISAGG_TRANSFER_TIME_STATS_INTERVAL.get()
        self._xt_lock = threading.Lock()
        self._wire_lat: List[float] = []
        self._wire_since = time.time()
        self._xt_first: Dict[int, float] = {}
        # When decode's destinations of a room landed (bootstrap thread).
        self._xt_dst: Dict[int, float] = {}
        # Per worker thread: [pack s, descriptor build s, post -> done s, descriptors,
        # bytes] of the chunk being sent; summed per room until its last chunk.
        self._xt_split = threading.local()
        self._xt_req: Dict[int, List[float]] = {}
        self._xt_stats = self._new_transfer_time_stats()
        # Checked in every role, so a bad value fails startup rather than a
        # later decode -> prefill role switch.
        self.enable_failed_session_probe = envs.SGLANG_ENABLE_FAILED_SESSION_PROBE.get()
        if self.enable_failed_session_probe:
            self.failed_session_probe_interval = (
                envs.SGLANG_FAILED_SESSION_PROBE_INTERVAL_S.get()
            )
            self.failed_session_probe_max_interval = (
                envs.SGLANG_FAILED_SESSION_PROBE_MAX_INTERVAL_S.get()
            )
            self.failed_session_idle_timeout = (
                envs.SGLANG_FAILED_SESSION_IDLE_TIMEOUT_S.get()
            )
            if not (
                0
                < self.failed_session_probe_interval
                <= self.failed_session_probe_max_interval
            ):
                raise ValueError(
                    "Need 0 < SGLANG_FAILED_SESSION_PROBE_INTERVAL_S <= "
                    "SGLANG_FAILED_SESSION_PROBE_MAX_INTERVAL_S"
                )
            if self.failed_session_idle_timeout <= 0:
                raise ValueError(
                    "SGLANG_FAILED_SESSION_IDLE_TIMEOUT_S must be positive"
                )
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            self.session_failures = defaultdict(int)
            self.failed_sessions = set()
            # room -> its transfer jobs here (room_sends_ended).
            self._room_sends: Dict[int, _RoomSends] = {}
            # Only the probe loop fills this; empty when the probe is off.
            self.failed_session_probes: Dict[str, FailedSessionProbe] = {}
            # Separate from failed_sessions, which _run_one_probe_pass clears
            # on a successful probe: an incompatible decode is still reachable,
            # so only a re-registration may lift this.
            self.state_layout_rejections: Dict[str, str] = {}
            # Peers already cleared at registration; skip the per-transfer check.
            self.state_strides_validated: Set[str] = set()
            self.session_lock = threading.Lock()
            # The queues and the DCP pack buffers exist before the bootstrap thread
            # can see a decode registration, so its lazy pack init (allocation and
            # memory registration on that thread while P serves) finds them built.
            transfer_queue_size = envs.SGLANG_DISAGGREGATION_QUEUE_SIZE.get()
            self.transfer_queues: List[FastQueue] = [
                FastQueue() for _ in range(transfer_queue_size)
            ]
            self._k31_init_dcp_pack_eager()
            self._init_state_last()
            self.start_prefill_thread()
            # Determine the number of threads to use for kv sender
            cpu_count = os.cpu_count()
            transfer_thread_pool_size = (
                envs.SGLANG_DISAGGREGATION_THREAD_POOL_SIZE.get()
            )
            if transfer_thread_pool_size is None:
                transfer_thread_pool_size = min(max(4, int(0.5 * cpu_count) // 8), 12)
            assert transfer_thread_pool_size >= transfer_queue_size, (
                f"The environment variable SGLANG_DISAGGREGATION_THREAD_POOL_SIZE={transfer_thread_pool_size} must be "
                f"greater than or equal to SGLANG_DISAGGREGATION_QUEUE_SIZE={transfer_queue_size}."
            )
            self.executors = [
                concurrent.futures.ThreadPoolExecutor(
                    transfer_thread_pool_size // transfer_queue_size,
                    initializer=bind_thread_to_device,
                    initargs=(self.kv_args.gpu_id,),
                )
                for _ in range(transfer_queue_size)
            ]
            self.enable_custom_mem_pool, self.custom_mem_pool_type = (
                check_mooncake_custom_mem_pool_enabled()
            )
            self.settle_diag = {} if envs.SGLANG_DISAGG_SETTLE_DIAG.get() else None
            self._diag_worker_end = {}
            self._staging_ctx = PrefillStagingContext() if self.enable_staging else None
            if self.enable_staging:
                self._init_staging_buffers(len(self.transfer_queues))
            for i, (queue, executor) in enumerate(
                zip(self.transfer_queues, self.executors)
            ):
                # Track the thread so teardown() can join it: otherwise every
                # P->D->P flip that re-enters PREFILL leaks threads
                # (each parked forever in FastQueue.get()).
                # transfer_worker makes device calls (wait_event.synchronize());
                # a thread without a current device would run them on device 0
                # and open a second context on another rank's GPU.
                t = threading.Thread(
                    target=self._fatal_to_instance,
                    args=(
                        f"mooncake transfer worker {i}",
                        run_on_device,
                        self.kv_args.gpu_id,
                        self.transfer_worker,
                        queue,
                        executor,
                        (
                            self._staging_ctx.buffers[i]
                            if self.enable_staging and self._staging_ctx.buffers
                            else None
                        ),
                        i,
                    ),
                    daemon=True,
                )
                t.start()
                self._worker_threads.append(t)
            if self.enable_failed_session_probe:
                self._failed_session_probe_shutdown = threading.Event()
                t = threading.Thread(
                    target=self._failed_session_probe_loop,
                    name="MooncakeFailedSessionProbe",
                    daemon=True,
                )
                t.start()
                self._worker_threads.append(t)
        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            self._staging_ctx = DecodeStagingContext() if self.enable_staging else None
            if self.enable_staging:
                self._init_staging_allocator()
            self.start_decode_thread()

    def init_engine(self):
        self.engine = get_mooncake_transfer_engine()

    def _registerable_regions(self) -> List[Tuple[int, int]]:
        """(ptr, len) regions to (de)register, exact duplicates removed.

        Deduped because the unified memory pool reports one raw buffer as both
        its KV and its mamba state component, and double registration fails in
        the engine.
        """
        regions: List[Tuple[int, int]] = []
        seen: Set[Tuple[int, int]] = set()

        def add(ptrs: List[int], lens: List[int]) -> None:
            for ptr, length in zip(ptrs or [], lens or []):
                if length == 0:
                    # DSA index-K elision gives every shared-topk layer a 0-row
                    # buffer so the per-layer list stays layer-aligned. There is
                    # nothing to register, and Mooncake rejects it outright:
                    #   transfer_engine_impl.cpp: Transfer Engine does not
                    #   support zero length memory region
                    # kv_args keeps the entry, so peers still pair positionally.
                    continue
                if (ptr, length) not in seen:
                    seen.add((ptr, length))
                    regions.append((ptr, length))

        add(self.kv_args.kv_data_ptrs, self.kv_args.kv_data_lens)
        add(self.kv_args.aux_data_ptrs, self.kv_args.aux_data_lens)
        for ptrs, lens in zip(
            self.kv_args.state_data_ptrs, self.kv_args.state_data_lens
        ):
            add(ptrs, lens)
        return regions

    def _k31_init_dcp_pack_eager(self) -> None:
        """A DCP-1 MLA prefill relayouts for every decode with DCP > 1, and a
        configured SGLANG_DISAGG_DCP_PACK_MAX_TOKENS says such decodes come: build
        the pack buffers and their gather streams here, before READY. dcp_size 1
        gives the bytes the lazy init gives for any decode DCP dividing the page."""
        if not (
            self.dcp_size == 1
            and (self.is_mla_backend or self.is_hybrid_mla_backend)
            and envs.SGLANG_DISAGG_DCP_PACK_MAX_TOKENS.get() > 0
        ):
            return
        t0 = time.perf_counter()
        self._init_dcp_pack_buffers_once(1, include_draft=True)
        for buf in self._dcp_pack_buffers or []:
            buf.get_gather_stream()
        logger.info(
            "K31 P DCP pack buffers built before the bootstrap thread in %.2f s",
            time.perf_counter() - t0,
        )

    def register_buffer_to_engine(self):
        regions = self._registerable_regions()
        if regions:
            ptrs, lens = zip(*regions)
            self.engine.batch_register(list(ptrs), list(lens))

    def deregister_buffer_to_engine(self):
        regions = self._registerable_regions()
        if regions:
            ptrs, _ = zip(*regions)
            self.engine.batch_deregister(list(ptrs))

        if hasattr(self, "connection_pool"):
            with self.connection_lock:
                self.connection_pool.clear()

    def teardown(self) -> None:
        """Stop worker threads and release transport resources so this
        KVManager can be discarded during a P<->D role switch.

        The KV cache pool memory is owned by the scheduler and is NOT freed
        here; only mooncake-side registrations / sockets are released.
        """
        self._stopped = True

        # Stop the failed-session probe loop (PREFILL role) if running.
        probe_shutdown = getattr(self, "_failed_session_probe_shutdown", None)
        if probe_shutdown is not None:
            probe_shutdown.set()

        # Stop the heartbeat checker thread (DECODE role) if running.
        heartbeat_shutdown = getattr(self, "_heartbeat_shutdown", None)
        if heartbeat_shutdown is not None:
            heartbeat_shutdown.set()

        # Transfer workers (PREFILL role) park in FastQueue.get(), which has no
        # timeout; push a None sentinel per shard to wake and stop them so the
        # join below returns instead of leaking the thread.
        for queue in getattr(self, "transfer_queues", []):
            try:
                queue.put(None)
            except Exception:
                logger.exception(
                    "Failed to signal mooncake transfer worker on teardown"
                )

        # Shutdown thread pool executors (PREFILL role).
        for executor in getattr(self, "executors", []):
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                # Python < 3.9 does not support cancel_futures
                executor.shutdown(wait=False)
            except Exception:
                logger.exception("Failed to shutdown executor on teardown")
        self.executors = []

        # Join workers before touching their sockets: ZMQ sockets aren't
        # thread-safe, so don't close server_socket while a worker may poll it.
        for t in self._worker_threads:
            t.join(timeout=3.0)
        self._worker_threads = []

        # Drop the queues so their buffered tasks/senders are released too.
        self.transfer_queues = []

        # Close cached PUSH sockets (used by _connect for status sync).
        with self._socket_lock:
            for sock in self._socket_cache.values():
                try:
                    sock.close(linger=0)
                except Exception:
                    pass
            for monitor in self._monitor_cache.values():
                try:
                    monitor.close()
                except Exception:
                    pass
            self._socket_cache.clear()
            self._monitor_cache.clear()

        try:
            self.server_socket.close(linger=0)
        except Exception:
            logger.exception("Failed to close mooncake server_socket during teardown")

        # destroy() force-closes every socket in the context; plain term()
        # would block waiting on them.
        try:
            self._zmq_ctx.destroy(linger=0)
        except Exception:
            logger.exception("Failed to destroy mooncake zmq context during teardown")

        # Deregister memory from the transfer engine.
        try:
            self.deregister_buffer_to_engine()
        except Exception:
            logger.exception("Failed to deregister buffers during teardown")

        logger.info(
            "MooncakeKVManager torn down (was role=%s)",
            self.disaggregation_mode.value,
        )

    # ------------------------------------------------------------------
    # Staging buffer methods (all delegate to staging_handler.py)
    # ------------------------------------------------------------------

    def register_staging_room_bootstrap(self, room, bootstrap_infos, receiver):
        self._staging_ctx.room_bootstrap[room] = bootstrap_infos
        self._staging_ctx.room_receivers[room] = receiver

    def set_kv_buffer_tensors(
        self,
        k_buffers: list,
        v_buffers: list,
        page_size: int,
        slot_layer_ids: Optional[List[int]] = None,
    ):
        # slot_layer_ids follows the staging slot order (every k_buffer, then
        # every v_buffer), which is not kv_args.kv_layer_ids once a draft exists.
        self.kv_buffer_tensors = {
            "k_buffers": k_buffers,
            "v_buffers": v_buffers,
            "page_size": page_size,
            "slot_layer_ids": list(slot_layer_ids or []),
        }

    def _register_staging_memory(self, ptr: int, size: int) -> None:
        self.engine.batch_register([ptr], [size])

    def _init_staging_buffers(self, count: int):
        from sglang.srt.disaggregation.common.staging_handler import (
            init_staging_buffers,
        )

        self._staging_ctx.buffers = init_staging_buffers(
            self._register_staging_memory,
            self.kv_args,
            count,
            get_schedule().chunked_prefill_size,
            device_type=get_device().device,
        )
        self.kv_buffer_tensors = None

    def _init_staging_allocator(self):
        from sglang.srt.disaggregation.common.staging_handler import (
            init_staging_allocator,
        )

        self._staging_ctx.allocator = init_staging_allocator(
            self._register_staging_memory,
            self.kv_args,
            device_type=get_device().device,
        )
        self.kv_buffer_tensors = None

    def _try_create_staging_strategy(self, staging_buffer):
        if not self.enable_staging or self.kv_buffer_tensors is None:
            return None
        from sglang.srt.disaggregation.common.staging_handler import (
            PrefillStagingStrategy,
        )

        return PrefillStagingStrategy(self, staging_buffer)

    def _do_staging_transfer(
        self,
        staging_strategy,
        kv_chunk,
        req,
        target_info,
        chunked_dst_kv_indice,
        executor,
        queue,
    ):
        """Execute staging transfer for one chunk. Returns (ret, deferred).

        Handles readiness check, transfer, and CHUNK_READY notification; a chunk
        that cannot fit returns -1 (the caller fails only this room) instead of
        falling back to the slice path, which would leak the decode-side
        allocation. deferred=True means caller should re-enqueue and break.
        """
        ready, chunk_idx, c_offset, _, _ = staging_strategy.check_ready(
            req,
            kv_chunk.index_slice.start,
            len(kv_chunk.prefill_kv_indices),
        )
        if not ready:
            from sglang.srt.disaggregation.common.staging_buffer import StagingAllocator

            if c_offset == StagingAllocator.ALLOC_OVERSIZED:
                # Fail this room, not the worker thread: the same prefill still
                # serves other (same-TP, non-staging) decode instances.
                logger.warning_once(
                    "[Staging] a chunk exceeds the staging ring; failing affected "
                    "requests. Increase SGLANG_DISAGG_STAGING_POOL_SIZE_MB or "
                    "reduce chunked_prefill_size."
                )
                return (-1, False)
            # Not ready yet: wait (bounded) for a watermark advance, then
            # re-enqueue to retry. A plain block-until-ready would head-of-line
            # block other rooms on this single worker thread.
            with self._staging_ctx.watermark_cv:
                self._staging_ctx.watermark_cv.wait(STAGING_WATERMARK_WAIT_S)
            queue.put(kv_chunk)
            return (-1, True)

        ret = staging_strategy.transfer(
            req.mooncake_session_id,
            kv_chunk.prefill_kv_indices,
            target_info.staging_base_ptr + c_offset,
            target_info.staging_total_size - c_offset,
            target_info,
        )
        if ret == -1:
            # Doesn't fit the ring: fail this room (caller's ret != 0 path), do
            # not fall back to the slice path (leaks the decode-side allocation).
            logger.warning_once(
                "[Staging] a chunk does not fit the staging ring; failing affected "
                "requests. Increase SGLANG_DISAGG_STAGING_POOL_SIZE_MB or "
                "reduce chunked_prefill_size."
            )
            return (-1, False)
        if ret == 0:
            self.send_chunk_ready(
                room=req.room,
                chunk_idx=chunk_idx,
                page_start=kv_chunk.index_slice.start,
                num_pages=len(kv_chunk.prefill_kv_indices),
                writer_id=req.mooncake_session_id,
                targets=[(req.endpoint, req.dst_port)],
            )
        return (ret, False)

    def _prefetch_staging_reqs(self, room: int):
        if not self.enable_staging or self.kv_buffer_tensors is None:
            return

        room_infos = self.transfer_infos.get(room, {})
        needs_staging = any(
            not tinfo.is_dummy
            and self.decode_kv_args_table.get(tinfo.mooncake_session_id) is not None
            and self.decode_kv_args_table[tinfo.mooncake_session_id].dst_attn_tp_size
            != self.attn_tp_size
            for tinfo in room_infos.values()
        )
        if not needs_staging:
            return

        from sglang.srt.disaggregation.common.staging_handler import (
            prefetch_staging_reqs,
        )

        prefetch_staging_reqs(
            room,
            self.transfer_infos,
            self.kv_buffer_tensors,
            get_schedule().chunked_prefill_size,
            self._staging_ctx.prefetch_requested,
            self._staging_ctx.prefetch_sockets,
            requester_pp_rank=self.pp_rank,
        )

    def send_kvcache_staged(
        self,
        mooncake_session_id: str,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_staging_ptr: int,
        dst_staging_size: int,
        dst_tp_rank: int,
        dst_attn_tp_size: int,
        dst_kv_item_len: int,
        dst_layer_ids: List[int],
        staging_buffer=None,
        dst_slot_layer_ids: Optional[List[int]] = None,
    ) -> int:
        """Transfer KV cache via staging buffers (gather -> bulk RDMA -> scatter on decode)."""
        from sglang.srt.disaggregation.common.staging_buffer import (
            compute_head_slice_params,
            compute_staging_layout,
            resolve_total_kv_heads,
        )

        if self.kv_buffer_tensors is None or staging_buffer is None:
            return -1

        k_buffers = self.kv_buffer_tensors["k_buffers"]
        v_buffers = self.kv_buffer_tensors["v_buffers"]
        page_size = self.kv_buffer_tensors["page_size"]
        num_layers = len(k_buffers)
        head_dim = k_buffers[0].shape[-1]
        dtype_size = k_buffers[0].element_size()

        total_kv_heads = resolve_total_kv_heads(self.kv_args, self.attn_tp_size)

        local_tp_rank = self.kv_args.engine_rank % self.attn_tp_size
        src_head_start, num_heads_to_send, _, _ = compute_head_slice_params(
            self.attn_tp_size,
            dst_attn_tp_size,
            local_tp_rank,
            dst_tp_rank,
            total_kv_heads,
        )

        num_tokens = len(prefill_kv_indices) * page_size
        per_layer_bytes = num_tokens * num_heads_to_send * head_dim * dtype_size
        local_bytes = per_layer_bytes * num_layers * 2

        if self.pp_size > 1:
            # Pair staging slots in [all K, all V] order; draft buffers make
            # kv_data_ptrs diverge from this layout.
            src_slot_ids = (
                self.kv_buffer_tensors.get("slot_layer_ids")
                or self.kv_args.kv_layer_ids
            )
            dst_slot_ids = dst_slot_layer_ids or dst_layer_ids
            pairs = build_transfer_entry_pairs(
                src_slot_ids,
                dst_slot_ids,
                num_layers * 2,
                len(dst_slot_ids),
            )
            dst_num_layers = len(dst_slot_ids) // 2
        else:
            pairs = None
            dst_num_layers = num_layers

        num_writers, writer_rank_bytes, total_staging_needed = compute_staging_layout(
            self.attn_tp_size,
            dst_attn_tp_size,
            dst_tp_rank,
            total_kv_heads,
            num_tokens,
            head_dim * dtype_size,
            dst_num_layers,
        )
        writer_idx = local_tp_rank % num_writers if num_writers > 1 else 0
        rank_offset = sum(writer_rank_bytes[:writer_idx])

        if not staging_buffer.fits(local_bytes):
            logger.warning(
                f"Prefill staging too small for {local_bytes} bytes, falling back"
            )
            return -1
        if dst_staging_size < total_staging_needed:
            logger.warning(
                f"Decode staging too small: need {total_staging_needed} bytes "
                f"for {dst_num_layers} layers, have {dst_staging_size}, falling back"
            )
            return -1

        from sglang.srt.disaggregation.common.staging_buffer import (
            gather_all_layers_to_staging,
        )

        gather_all_layers_to_staging(
            k_buffers,
            v_buffers,
            prefill_kv_indices,
            staging_buffer,
            src_head_start,
            num_heads_to_send,
            page_size,
        )

        if pairs is None:
            transfer_blocks = [
                (
                    staging_buffer.get_ptr(),
                    dst_staging_ptr + rank_offset,
                    local_bytes,
                )
            ]
        else:
            transfer_blocks = [
                (
                    staging_buffer.get_ptr() + src_idx * per_layer_bytes,
                    dst_staging_ptr + rank_offset + dst_idx * per_layer_bytes,
                    per_layer_bytes,
                )
                for src_idx, dst_idx in pairs
            ]
        ret = self._transfer_data(mooncake_session_id, transfer_blocks)
        if ret != 0:
            raise RuntimeError(
                f"[Staging] Bulk RDMA transfer failed with ret={ret}. "
                f"src_ptr=0x{staging_buffer.get_ptr():x}, "
                f"dst_ptr=0x{dst_staging_ptr + rank_offset:x}, size={local_bytes}. "
                f"The decode staging buffer may not be properly registered."
            )
        return ret

    def _transfer_data(self, mooncake_session_id, transfer_blocks):
        if not transfer_blocks:
            return 0

        src_addrs, dst_addrs, lengths = zip(*transfer_blocks)
        return self.engine.batch_transfer_sync(
            mooncake_session_id, list(src_addrs), list(dst_addrs), list(lengths)
        )

    def _state_stride_mismatch(
        self,
        *,
        src_data_ptrs: list[int],
        dst_data_ptrs: list[int],
        item_lens: list[int],
        dst_item_lens: list[int],
        state_type: Optional[StateType] = None,
        force_flat: bool = False,
        src_layer_ids: Optional[List[int]] = None,
        dst_layer_ids: Optional[List[int]] = None,
    ) -> Optional[str]:
        """First entry whose decode stride differs from prefill's, else None.

        The destination is addressed as ``dst_ptr + dst_index * src_item_len``,
        so mapped entries must agree on the stride or the write lands in the
        wrong slot.
        """
        has_layer_ids = bool(src_layer_ids or dst_layer_ids)
        if not _uses_flat_entry_layout(
            mla_backend=self.is_mla_backend or self.is_hybrid_mla_backend,
            force_flat=force_flat,
            has_layer_ids=has_layer_ids,
            state_type=state_type,
            num_src_entries=len(src_data_ptrs),
            num_dst_entries=len(dst_data_ptrs),
        ):
            # The MHA branch splits the entries into K/V and is not covered.
            return None
        if has_layer_ids:
            pairs = build_transfer_entry_pairs(
                src_layer_ids or [],
                dst_layer_ids or [],
                len(src_data_ptrs),
                len(dst_data_ptrs),
                allow_positional_fallback=self.pp_size == 1,
            )
            for i, j in pairs:
                if j >= len(dst_item_lens):
                    return (
                        f"{state_type} decode published {len(dst_item_lens)} item "
                        f"lengths but paired entry dst[{j}] needs one"
                    )
                if is_elided_entry(
                    item_lens[i],
                    dst_item_lens,
                    j,
                    allow_dst_elision=state_type == StateType.DSA,
                ):
                    # One peer elided this shared-topk layer's index-K (e.g. a
                    # dense HiSparse decode); no bytes move, so no stride to match.
                    continue
                if item_lens[i] != dst_item_lens[j]:
                    return (
                        f"{state_type} item length mismatch for paired "
                        f"entries src[{i}]={item_lens[i]} "
                        f"dst[{j}]={dst_item_lens[j]}"
                    )
            return None
        _, _, layers_current_pp_stage = self.get_mla_kv_ptrs_with_pp(
            src_data_ptrs, dst_data_ptrs, state_type
        )
        # Lens are parallel to pointers, so the same slice gives each entry's
        # decode stride.
        _, mapped_dst_lens, _ = self.get_mla_kv_ptrs_with_pp(
            item_lens, dst_item_lens, state_type
        )
        if len(mapped_dst_lens) < layers_current_pp_stage:
            return (
                f"{state_type} decode published {len(mapped_dst_lens)} item "
                f"lengths for this stage's {layers_current_pp_stage} entries"
            )
        for layer_id in range(layers_current_pp_stage):
            if is_elided_entry(
                item_lens[layer_id],
                mapped_dst_lens,
                layer_id,
                allow_dst_elision=state_type == StateType.DSA,
            ):
                continue  # Elided by one peer; see the paired loop above.
            if item_lens[layer_id] != mapped_dst_lens[layer_id]:
                return (
                    f"{state_type} item length mismatch for positional "
                    f"entry {layer_id}: prefill={item_lens[layer_id]} "
                    f"decode={mapped_dst_lens[layer_id]}"
                )
        return None

    def _publish_peer_registration(
        self, mooncake_session_id: str, decode_kv_args: KVArgsRegisterInfo
    ) -> Optional[str]:
        """Record this peer's state-layout verdict, then publish its metadata.

        Publishing last stops a transfer from reading the new layout while the
        previous registration's verdict still stands. Returns the rejection
        reason, if any.
        """
        fully_checked, mismatch = self._validate_peer_state_layout(decode_kv_args)
        self.check_peer_aux_buffer_count(
            mooncake_session_id, len(decode_kv_args.dst_aux_ptrs)
        )
        with self.session_lock:
            self._unblacklist_session(mooncake_session_id)
            self.state_layout_rejections.pop(mooncake_session_id, None)
            self.state_strides_validated.discard(mooncake_session_id)
            if mismatch is not None:
                self.state_layout_rejections[mooncake_session_id] = mismatch
            elif fully_checked:
                self.state_strides_validated.add(mooncake_session_id)
            self.decode_kv_args_table[mooncake_session_id] = decode_kv_args
        return mismatch

    def _validate_peer_state_layout(
        self, registration_info: KVArgsRegisterInfo
    ) -> Tuple[bool, Optional[str]]:
        """Check every generic state component against one decode peer.

        Neither side changes its entry sizes after registering, so one verdict
        covers the whole session. Returns ``(fully_checked, mismatch_reason)``:
        a reason rejects the peer, ``fully_checked`` retires the per-transfer
        check.
        """
        if (
            get_spec().speculative_algorithm == "DFLASH"
            # Bootstrap runs concurrently with temporary draft TP scopes.
            # Use the manager's captured target layout, not scoped CP flags.
            and self.state_tp_size != self.attn_tp_size
            and registration_info.dst_attn_tp_size != self.state_tp_size
            # A DCP-collapsed MLA draft (Kimi-K3.1) is replicated like the
            # target and goes through the DCP send path.
            and not registration_info.dst_draft_rows_dcp_collapsed
            # No draft KV entries to reslice: a DFLASH draft KV ring sends its
            # replicated window rows as a DRAFT_RING state instead.
            and self.kv_args.num_draft_entries > 0
        ):
            # Appended draft MHA KV uses physical TP shards, while target MLA
            # KV is replicated. The draft transfer cannot reslice those shards.
            # MLA drafts instead register one complete KV row per layer. Allow
            # those only when both peers publish the same single-entry layout
            # and token widths; equal widths alone can also occur for MHA.
            num_draft = self.kv_args.num_draft_entries
            draft_ids = self.kv_args.kv_layer_ids[-num_draft:]
            src_lens = self.kv_args.kv_item_lens[-num_draft:]
            dst_ids = registration_info.dst_kv_layer_ids
            dst_lens = registration_info.dst_kv_item_lens[-num_draft:]
            dst_page_scale = (
                registration_info.dst_dcp_size
                if registration_info.requires_dcp_relayout
                else 1
            )
            replicated_draft = (
                num_draft > 0
                and len(draft_ids) == len(set(draft_ids)) == num_draft
                and dst_ids[-num_draft:] == draft_ids
                and not set(draft_ids).intersection(dst_ids[:-num_draft])
                and len(src_lens) == len(dst_lens) == num_draft
                and all(
                    src > 0 and dst == src * dst_page_scale
                    for src, dst in zip(src_lens, dst_lens)
                )
            )
            if not replicated_draft:
                return False, (
                    "CP/TP-sharing DFLASH PD requires the same physical TP size: "
                    f"prefill={self.state_tp_size}, "
                    f"decode={registration_info.dst_attn_tp_size}"
                )
        state_types = getattr(self.kv_args, "state_types", [])
        fully_checked = True
        for i, st in enumerate(state_types):
            if not self._is_generic_kvcache_state_type(st):
                # Mamba, DSA tail and MiniMax send paths check their own layout.
                continue
            dst_data_ptrs = (
                registration_info.dst_state_data_ptrs[i]
                if i < len(registration_info.dst_state_data_ptrs)
                else []
            )
            dst_item_lens = (
                registration_info.dst_state_item_lens[i]
                if i < len(registration_info.dst_state_item_lens)
                else []
            )
            if not dst_data_ptrs or not dst_item_lens:
                # Nothing published for this component; let the send path report it.
                fully_checked = False
                continue
            try:
                mismatch = self._state_stride_mismatch(
                    src_data_ptrs=self.kv_args.state_data_ptrs[i],
                    dst_data_ptrs=dst_data_ptrs,
                    item_lens=self.kv_args.state_item_lens[i],
                    dst_item_lens=dst_item_lens,
                    state_type=st,
                    force_flat=(
                        st in (StateType.QSA_PENDING, StateType.QSA_COMPRESSED)
                        or get_memory().enable_unified_memory
                    ),
                    src_layer_ids=(
                        self.kv_args.state_layer_ids[i]
                        if i < len(self.kv_args.state_layer_ids)
                        else []
                    ),
                    dst_layer_ids=(
                        registration_info.dst_state_layer_ids[i]
                        if i < len(registration_info.dst_state_layer_ids)
                        else []
                    ),
                )
            except Exception as e:
                # Pairing can reject a layout on its own; never let that kill
                # the bootstrap thread. Fall back to the send path's check.
                logger.warning(
                    "Could not pre-check %s layout for session %s: %s",
                    st,
                    registration_info.mooncake_session_id,
                    e,
                )
                fully_checked = False
                continue
            if mismatch is not None:
                return False, mismatch
        return fully_checked, None

    def _send_kvcache_generic(
        self,
        mooncake_session_id: str,
        src_data_ptrs: list[int],
        dst_data_ptrs: list[int],
        item_lens: list[int],
        prefill_data_indices: npt.NDArray[np.int32],
        dst_data_indices: npt.NDArray[np.int32],
        executor: concurrent.futures.ThreadPoolExecutor,
        state_type: Optional[StateType] = None,
        force_flat: bool = False,
        src_layer_ids: Optional[List[int]] = None,
        dst_layer_ids: Optional[List[int]] = None,
        dst_device_data_indices: Optional[npt.NDArray[np.int32]] = None,
        dst_device_data_ptrs: Optional[set[int]] = None,
        dst_item_lens: list[int] | None = None,
        bootstrap_room: Optional[int] = None,
    ) -> int:
        """
        Generic KV cache transfer supporting both MHA and MLA architectures.
        This method is used by both send_kvcache (full pool) and maybe_send_extra.

        ``force_flat`` uses the MLA-style flat (single-buffer-per-layer) layout
        even on a non-MLA backend, for K-only state buffers (e.g. MiniMax sparse
        index) whose per-layer list must not be half-split into K/V.
        """
        # Host and device buffers may use different destination page spaces.
        # Build both transfer plans once, then select per destination buffer.
        prefill_kv_blocks, dst_kv_blocks = group_concurrent_contiguous(
            prefill_data_indices, dst_data_indices
        )
        device_prefill_kv_blocks = device_dst_kv_blocks = None
        if dst_device_data_indices is not None:
            device_prefill_kv_blocks, device_dst_kv_blocks = (
                group_concurrent_contiguous(
                    prefill_data_indices, dst_device_data_indices
                )
            )

        layers_params = None

        # Skipped once registration has cleared this peer's layout.
        if (
            dst_item_lens is not None
            and mooncake_session_id not in self.state_strides_validated
        ):
            mismatch = self._state_stride_mismatch(
                src_data_ptrs=src_data_ptrs,
                dst_data_ptrs=dst_data_ptrs,
                item_lens=item_lens,
                dst_item_lens=dst_item_lens,
                state_type=state_type,
                force_flat=force_flat,
                src_layer_ids=src_layer_ids,
                dst_layer_ids=dst_layer_ids,
            )
            if mismatch is not None:
                assert bootstrap_room is not None
                logger.error(mismatch)
                self.conclude_failure(
                    bootstrap_room=bootstrap_room,
                    failure_reason=mismatch,
                )
                return -1

        # Decode pp size should be equal to prefill pp size or 1
        # Published layer IDs give exact pairing; plain-MHA peers publish none
        # and keep positional slicing.
        has_layer_ids = bool(src_layer_ids or dst_layer_ids)
        if _uses_flat_entry_layout(
            mla_backend=self.is_mla_backend or self.is_hybrid_mla_backend,
            force_flat=force_flat,
            has_layer_ids=has_layer_ids,
            state_type=state_type,
            num_src_entries=len(src_data_ptrs),
            num_dst_entries=len(dst_data_ptrs),
        ):
            # Layer IDs map PP-local buffers to global decode entries.
            # Registrations without them retain the existing PP mapping.
            if has_layer_ids:
                pairs = build_transfer_entry_pairs(
                    src_layer_ids,
                    dst_layer_ids,
                    len(src_data_ptrs),
                    len(dst_data_ptrs),
                    allow_positional_fallback=self.pp_size == 1,
                )
                # An entry elided on either side moves no bytes and has no
                # registered buffer to write into.
                layers_params = [
                    (src_data_ptrs[i], dst_data_ptrs[j], item_lens[i])
                    for i, j in pairs
                    if not is_elided_entry(
                        item_lens[i],
                        dst_item_lens,
                        j,
                        allow_dst_elision=state_type == StateType.DSA,
                    )
                ]
            else:
                src_kv_ptrs, dst_kv_ptrs, layers_current_pp_stage = (
                    self.get_mla_kv_ptrs_with_pp(
                        src_data_ptrs, dst_data_ptrs, state_type
                    )
                )
                mapped_dst_lens = None
                if dst_item_lens is not None:
                    _, mapped_dst_lens, _ = self.get_mla_kv_ptrs_with_pp(
                        item_lens, dst_item_lens, state_type
                    )
                layers_params = [
                    (
                        src_kv_ptrs[layer_id],
                        dst_kv_ptrs[layer_id],
                        item_lens[layer_id],
                    )
                    for layer_id in range(layers_current_pp_stage)
                    if not is_elided_entry(
                        item_lens[layer_id],
                        mapped_dst_lens,
                        layer_id,
                        allow_dst_elision=state_type == StateType.DSA,
                    )
                ]
        else:
            src_k_ptrs, src_v_ptrs, dst_k_ptrs, dst_v_ptrs, layers_current_pp_stage = (
                self.get_mha_kv_ptrs_with_pp(src_data_ptrs, dst_data_ptrs)
            )
            # item_lens structure: [k_layer0, k_layer1, ..., k_layerN, v_layer0, v_layer1, ..., v_layerN]
            # Use correct item lengths for K and V separately
            if layers_current_pp_stage > len(dst_k_ptrs):
                logger.error(
                    "Prefill transfer kvcache error, layers_current_pp_stage is out of range: "
                    f"layers_current_pp_stage={layers_current_pp_stage}, len(dst_k_ptrs)={len(dst_k_ptrs)}"
                )
                return -1
            layers_params = [
                (
                    src_k_ptrs[layer_id],
                    dst_k_ptrs[layer_id],
                    item_lens[layer_id],  # K item length
                )
                for layer_id in range(layers_current_pp_stage)
            ] + [
                (
                    src_v_ptrs[layer_id],
                    dst_v_ptrs[layer_id],
                    item_lens[layers_current_pp_stage + layer_id],  # V item length
                )
                for layer_id in range(layers_current_pp_stage)
            ]
        assert layers_params is not None

        def set_transfer_blocks(
            src_ptr: int, dst_ptr: int, item_len: int
        ) -> List[Tuple[int, int, int]]:
            transfer_blocks = []
            if dst_device_data_ptrs and int(dst_ptr) in dst_device_data_ptrs:
                assert (
                    device_prefill_kv_blocks is not None
                    and device_dst_kv_blocks is not None
                )
                src_blocks, dst_blocks = (
                    device_prefill_kv_blocks,
                    device_dst_kv_blocks,
                )
            else:
                src_blocks, dst_blocks = prefill_kv_blocks, dst_kv_blocks
            for prefill_index, decode_index in zip(src_blocks, dst_blocks):
                src_addr = src_ptr + int(prefill_index[0]) * item_len
                dst_addr = dst_ptr + int(decode_index[0]) * item_len
                length = item_len * len(prefill_index)
                transfer_blocks.append((src_addr, dst_addr, length))
            return transfer_blocks

        # Worker function for processing a single layer
        def process_layer(src_ptr: int, dst_ptr: int, item_len: int) -> int:
            transfer_blocks = set_transfer_blocks(src_ptr, dst_ptr, item_len)
            return self._transfer_data(mooncake_session_id, transfer_blocks)

        # Worker function for processing all layers in a batch
        def process_layers(layers_params: List[Tuple[int, int, int]]) -> int:
            transfer_blocks = []
            for src_ptr, dst_ptr, item_len in layers_params:
                transfer_blocks.extend(set_transfer_blocks(src_ptr, dst_ptr, item_len))
            return self._transfer_data(mooncake_session_id, transfer_blocks)

        if (
            self.enable_custom_mem_pool
            and self.custom_mem_pool_type != "INTRA_NODE_NVLINK"
        ):
            futures = [
                executor.submit(
                    process_layer,
                    src_ptr,
                    dst_ptr,
                    item_len,
                )
                for (src_ptr, dst_ptr, item_len) in layers_params
            ]
            return self._await_transfer_futures(futures)
        else:
            # Combining all layers' params in one batch transfer is more efficient
            # compared to using multiple threads. Preserve this legacy path unless
            # users explicitly opt in to bounded index batches.
            max_batch_indices = self.max_transfer_batch_indices
            if max_batch_indices <= 0 or prefill_data_indices.size <= max_batch_indices:
                return process_layers(layers_params)

            def process_index_batch(
                prefill_blocks,
                dst_blocks,
                device_prefill_blocks=None,
                device_dst_blocks=None,
            ) -> int:
                transfer_blocks = []
                for src_ptr, dst_ptr, item_len in layers_params:
                    if dst_device_data_ptrs and int(dst_ptr) in dst_device_data_ptrs:
                        assert (
                            device_prefill_blocks is not None
                            and device_dst_blocks is not None
                        )
                        src_blocks, target_blocks = (
                            device_prefill_blocks,
                            device_dst_blocks,
                        )
                    else:
                        src_blocks, target_blocks = prefill_blocks, dst_blocks
                    for prefill_index, decode_index in zip(src_blocks, target_blocks):
                        src_addr = src_ptr + int(prefill_index[0]) * item_len
                        dst_addr = dst_ptr + int(decode_index[0]) * item_len
                        length = item_len * len(prefill_index)
                        transfer_blocks.append((src_addr, dst_addr, length))
                return self._transfer_data(mooncake_session_id, transfer_blocks)

            for start in range(
                0,
                prefill_data_indices.size,
                max_batch_indices,
            ):
                batch_prefill_blocks, batch_dst_blocks = group_concurrent_contiguous(
                    prefill_data_indices[start : start + max_batch_indices],
                    dst_data_indices[start : start + max_batch_indices],
                )
                batch_device_prefill_blocks = batch_device_dst_blocks = None
                if dst_device_data_indices is not None:
                    batch_device_prefill_blocks, batch_device_dst_blocks = (
                        group_concurrent_contiguous(
                            prefill_data_indices[start : start + max_batch_indices],
                            dst_device_data_indices[start : start + max_batch_indices],
                        )
                    )
                ret = process_index_batch(
                    batch_prefill_blocks,
                    batch_dst_blocks,
                    batch_device_prefill_blocks,
                    batch_device_dst_blocks,
                )
                if ret != 0:
                    return ret
            return 0

    def _validate_envelope_kv_layout(
        self,
        dst_kv_ptrs: list[int],
        dst_kv_item_len: Optional[int],
        dst_attn_tp_size: Optional[int] = None,
    ) -> None:
        """Reject a peer whose KV registration shape differs from ours.

        The unified memory pool registers ONE whole-envelope region and
        addresses the destination as ``dst_ptr + page_id * item_len`` using OUR
        ``item_len``, so a peer on a different page size / spec, or without
        unified memory, would take envelope-sized blocks at the wrong offsets.
        Must run before the first RDMA write.

        Scoped to unified memory by config, not by region count: a non-unified
        PP stage owning a single full-attention layer also registers one region,
        and `_send_kvcache_generic` pairs that with the peer by layer id.
        """
        if not get_memory().enable_unified_memory:
            return
        if dst_attn_tp_size is not None and self.attn_tp_size != dst_attn_tp_size:
            # The unified mamba state ships as one whole-slot envelope with no
            # per-tensor dims, so `_send_mamba_state_slice` cannot reslice it and
            # silently falls back to an unsliced copy. Reject here, before any KV
            # is written, rather than in `maybe_send_extra` afterwards.
            raise RuntimeError(
                "--enable-unified-memory does not support different prefill / "
                f"decode attention TP sizes (prefill={self.attn_tp_size}, "
                f"decode={dst_attn_tp_size}): the whole-envelope state cannot "
                "be TP-resliced."
            )
        src_item_lens = self.kv_args.kv_item_lens
        if (
            len(src_item_lens) != 1
            or len(dst_kv_ptrs) != 1
            or dst_kv_item_len is None
            or src_item_lens[0] != dst_kv_item_len
        ):
            raise RuntimeError(
                "PD KV layout mismatch on the whole-envelope path: prefill has "
                f"{len(src_item_lens)} KV region(s) with item_lens="
                f"{src_item_lens}, decode has {len(dst_kv_ptrs)} with item_len="
                f"{dst_kv_item_len}. With --enable-unified-memory both sides "
                "must enable it and use the same page size and model spec."
            )

    def _validate_mla_kv_item_len(
        self,
        dst_kv_item_len: Optional[int],
        dst_device_kv_indices: Optional[npt.NDArray[np.int32]],
    ) -> None:
        """Reject an MLA peer whose per-page KV bytes differ from ours.

        MLA KV is replicated across attention TP, so both sides hold the same
        rows; a different item length means a different row layout (e.g. DSA
        flashmla_kv 656 B vs trtllm 576 B per token), which a raw copy would
        silently corrupt. HiSparse destinations (host-backed) and per-pool
        registrations (item length 0) are not checked.
        """
        if not (self.is_mla_backend or self.is_hybrid_mla_backend):
            return
        src_item_lens = self.kv_args.kv_item_lens
        if (
            not dst_kv_item_len
            or not src_item_lens
            or dst_device_kv_indices is not None
        ):
            return
        if src_item_lens[0] != dst_kv_item_len:
            raise RuntimeError(
                "PD MLA KV layout mismatch: prefill KV item_len="
                f"{src_item_lens[0]}, decode item_len={dst_kv_item_len}. Prefill "
                "and decode must use the same page size, KV cache dtype and DSA "
                "backends."
            )

    def _await_transfer_futures(self, futures) -> int:
        """Await a chunk's per-layer RDMA writes; return the first non-zero status.
        cancel() is a no-op for a running future, so with deferred release on we
        still drain the running ones before returning (no write may outlive this
        call, which the drain-ack relies on). Off: original early-return."""
        ret = 0
        for future in concurrent.futures.as_completed(futures):
            try:
                status = future.result()
            except concurrent.futures.CancelledError:
                continue
            if status != 0 and ret == 0:
                ret = status
                for f in futures:
                    f.cancel()
                if not self.enable_deferred_decode_kv_release:
                    return ret
        return ret

    def send_kvcache(
        self,
        mooncake_session_id: str,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_ptrs: list[int],
        dst_kv_indices: npt.NDArray[np.int32],
        executor: concurrent.futures.ThreadPoolExecutor,
        dst_layer_ids: Optional[List[int]] = None,
        dst_device_kv_indices: Optional[npt.NDArray[np.int32]] = None,
        dst_kv_item_len: Optional[int] = None,
        dst_attn_tp_size: Optional[int] = None,
    ):
        self._validate_envelope_kv_layout(
            dst_kv_ptrs, dst_kv_item_len, dst_attn_tp_size
        )
        self._validate_mla_kv_item_len(dst_kv_item_len, dst_device_kv_indices)
        dst_device_kv_ptrs = None
        if dst_device_kv_indices is not None:
            compression_ratios = self.kv_args.mla_compression_ratios
            if compression_ratios is not None:
                if len(dst_kv_ptrs) == len(self.kv_args.kv_data_ptrs):
                    start = self.kv_args.prefill_start_layer
                    end = self.kv_args.prefill_end_layer
                    assert end is not None
                    compression_ratios = compression_ratios[start:end]
                host_backed_kv_count = sum(ratio == 4 for ratio in compression_ratios)
            else:
                # The remote target prefix is host-backed, even across PP stages;
                # only the draft suffix uses logical device page IDs.
                num_draft_entries = self.kv_args.num_draft_entries
                if not 0 < num_draft_entries < len(dst_kv_ptrs):
                    raise ValueError(
                        "HiSparse spec PD transfer requires an appended device-only "
                        "draft KV buffer"
                    )
                host_backed_kv_count = len(dst_kv_ptrs) - num_draft_entries
            dst_device_kv_ptrs = set(dst_kv_ptrs[host_backed_kv_count:])
        return self._send_kvcache_generic(
            mooncake_session_id=mooncake_session_id,
            src_data_ptrs=self.kv_args.kv_data_ptrs,
            dst_data_ptrs=dst_kv_ptrs,
            item_lens=self.kv_args.kv_item_lens,
            prefill_data_indices=prefill_kv_indices,
            dst_data_indices=dst_kv_indices,
            executor=executor,
            force_flat=get_memory().enable_unified_memory,
            src_layer_ids=self.kv_args.kv_layer_ids,
            dst_layer_ids=dst_layer_ids,
            dst_device_data_indices=dst_device_kv_indices,
            dst_device_data_ptrs=dst_device_kv_ptrs,
        )

    def _dsa_index_k_dcp_params(
        self,
        dsa_index_k: Tuple[List[int], List[int], int],
        src_rows: npt.NDArray[np.int64],
        dst_rows: npt.NDArray[np.int64],
        pack_buffer,
        pack_offset_bytes: int,
        group=group_concurrent_contiguous,
    ) -> list:
        """Transfer params moving index-K rows ``src_rows`` to ``dst_rows``.

        An index-K page holds the fp8 keys of its tokens, then their scales, so
        a token's row is two pieces: each is addressed in units of its own
        width, which the page bytes are a multiple of. The source pieces are
        packed in destination order when the pack buffer has room."""
        src_ptrs, dst_ptrs, page_bytes = dsa_index_k
        page_size = self.kv_args.page_size
        value_bytes, scale_bytes = self.kv_args.dsa_index_k_token_bytes
        if page_bytes % value_bytes or (page_size * value_bytes) % scale_bytes:
            raise ValueError(
                f"DSA index-K page of {page_bytes} bytes does not split into "
                f"{value_bytes}-byte keys and {scale_bytes}-byte scales"
            )
        params = []
        for width, offset in ((value_bytes, 0), (scale_bytes, page_size * value_bytes)):
            pages_per_unit = page_bytes // width
            src_units = (
                src_rows // page_size * pages_per_unit
                + (offset // width)
                + src_rows % page_size
            )
            dst_units = (
                dst_rows // page_size * pages_per_unit
                + (offset // width)
                + dst_rows % page_size
            )
            layer_srcs = list(src_ptrs)
            if pack_buffer is not None:
                from sglang.srt.disaggregation.common.dcp_pack import try_pack_dcp_src

                packed = try_pack_dcp_src(
                    pack_buffer=pack_buffer,
                    kv_data_ptrs=layer_srcs,
                    src_token_indices=src_units,
                    token_item_lens=[width] * len(layer_srcs),
                    pack_offset_bytes=pack_offset_bytes,
                )
                if packed is not None:
                    layer_srcs, src_units = packed
                    pack_offset_bytes += src_rows.size * width * len(src_ptrs)
            groups = group(src_units, dst_units)
            params += [
                (src_ptr, dst_ptr, width, groups)
                for src_ptr, dst_ptr in zip(layer_srcs, dst_ptrs)
            ]
        return params

    def dsa_index_k_dcp_entries(
        self, registration_info: KVArgsRegisterInfo
    ) -> Optional[Tuple[List[int], List[int], int]]:
        """The DSA index-K a PD DCP relayout moves with the KV: (source,
        destination buffers, page bytes), or None when the pool has none."""
        state_types = getattr(self.kv_args, "state_types", [])
        if StateType.DSA not in state_types:
            return None
        if self.kv_args.dsa_index_k_token_bytes is None:
            raise RuntimeError("PD DCP needs a token-shardable DSA index-K (no kpool)")
        i = state_types.index(StateType.DSA)
        src_ptrs, dst_ptrs, _ = self.get_mla_kv_ptrs_with_pp(
            self.kv_args.state_data_ptrs[i],
            registration_info.dst_state_data_ptrs[i],
            StateType.DSA,
        )
        src_lens, dst_lens, _ = self.get_mla_kv_ptrs_with_pp(
            self.kv_args.state_item_lens[i],
            registration_info.dst_state_item_lens[i],
            StateType.DSA,
        )
        # Layers that reuse the previous top-k keep no index-K on either side.
        pairs = [
            (src, dst, src_len)
            for src, dst, src_len, dst_len in zip(
                src_ptrs, dst_ptrs, src_lens, dst_lens
            )
            if src_len and dst_len
        ]
        if not pairs:
            return None
        page_bytes = {src_len for _, _, src_len in pairs}
        dst_page_bytes = {
            dst_len
            for src_len, dst_len in zip(src_lens, dst_lens)
            if src_len and dst_len
        }
        if len(page_bytes) != 1 or page_bytes != dst_page_bytes:
            raise RuntimeError(
                "PD DCP needs one DSA index-K page geometry on both peers, got "
                f"src={sorted(page_bytes)}, dst={sorted(dst_page_bytes)}"
            )
        return (
            [src for src, _, _ in pairs],
            [dst for _, dst, _ in pairs],
            page_bytes.pop(),
        )

    @staticmethod
    def _new_dcp_send_stats() -> dict:
        return dict(
            sends=0,
            tokens=0,
            build_s=0.0,
            first=0,
            prefix_hits=0,
            prefix_tokens=0,
            packed=0,
            per_rank=0,
            since=time.monotonic(),
        )

    def _record_dcp_send(
        self,
        num_tokens: int,
        decode_prefix_len: int,
        first_chunk: bool,
        build_s: float,
    ) -> None:
        with self._dcp_send_stats_lock:
            st = self._dcp_send_stats
            st["sends"] += 1
            st["tokens"] += num_tokens
            st["build_s"] += build_s
            if first_chunk:
                st["first"] += 1
                st["prefix_hits"] += decode_prefix_len > 0
                st["prefix_tokens"] += decode_prefix_len
            elapsed = time.monotonic() - st["since"]
            if elapsed < envs.SGLANG_DISAGG_DCP_SEND_STATS_INTERVAL.get():
                return
            self._dcp_send_stats = self._new_dcp_send_stats()
        logger.info(
            "PD DCP send stats over %.0f s: %d sends, %d tokens, descriptor build "
            "%.3f ms/send (%.4f ms per 1k tokens), decode prefix on %d/%d first "
            "chunks (mean %.0f tokens), vectorized=%s, chunk_pack sends packed=%d per_rank=%d, "
            "shard_by_room=%s queue_puts=%s, gather_high_priority=%s",
            elapsed,
            st["sends"],
            st["tokens"],
            1e3 * st["build_s"] / st["sends"],
            1e6 * st["build_s"] / max(1, st["tokens"]),
            st["prefix_hits"],
            st["first"],
            st["prefix_tokens"] / max(1, st["first"]),
            envs.SGLANG_DISAGG_DCP_VECTORIZED_BLOCKS.get(),
            st["packed"],
            st["per_rank"],
            envs.SGLANG_DISAGG_TRANSFER_SHARD_BY_ROOM.get(),
            list(getattr(self, "_queue_puts", [])),
            envs.SGLANG_DISAGG_GATHER_STREAM_HIGH_PRIORITY.get(),
        )

    @staticmethod
    def _new_transfer_time_stats() -> dict:
        return dict(
            span=[], wait=[], send=[], event=[], workers=defaultdict(int),
            busy=defaultdict(float), ready_at_enqueue=0, since=time.perf_counter(),
            dst_enq=[], dst_sent=[], split=[],
        )

    def _record_transfer_time(
        self, kv_chunk: TransferKVChunk, deq_t: float, worker_index: int, event_t: float
    ) -> None:
        now = time.perf_counter()
        split = getattr(self._xt_split, "v", None)
        self._xt_split.v = None
        with self._xt_lock:
            st = self._xt_stats
            if split is not None:
                acc = self._xt_req.setdefault(kv_chunk.room, [0.0] * 7)
                for i, x in enumerate(split):
                    acc[i] += x
            st["wait"].append(deq_t - kv_chunk.enqueued_at)
            st["send"].append(now - deq_t)
            # Part of dequeue -> sent spent waiting for the chunk's forward / index events.
            st["event"].append(event_t - deq_t)
            st["workers"][worker_index] += 1
            st["busy"][worker_index] += now - deq_t
            st["ready_at_enqueue"] += kv_chunk.ready_at_enqueue
            if kv_chunk.is_last_chunk:
                first = self._xt_first.pop(kv_chunk.room, None)
                if first is not None:
                    st["span"].append(now - first)
                acc = self._xt_req.pop(kv_chunk.room, None)
                if acc is not None and acc[3]:
                    st["split"].append(acc)
                dst = self._xt_dst.pop(kv_chunk.room, None)
                if dst is not None and first is not None:
                    st["dst_enq"].append(first - dst)
                    st["dst_sent"].append(now - dst)
            elapsed = now - st["since"]
            if elapsed < self._xt_interval:
                return
            self._xt_stats = self._new_transfer_time_stats()
            # rooms whose last chunk never came (failed / aborted) age out
            self._xt_first = {r: t for r, t in self._xt_first.items() if now - t < 600}
            self._xt_dst = {r: t for r, t in self._xt_dst.items() if now - t < 600}
            self._xt_req = {r: v for r, v in self._xt_req.items() if r in self._xt_first}

        def q(v: List[float], p: float) -> float:
            return 1e3 * sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else float("nan")

        def mean(v: List[float]) -> float:
            return 1e3 * sum(v) / len(v) if v else float("nan")

        split = st["split"]
        cols = [[r[i] for r in split] for i in range(7)]

        logger.info(
            "PD transfer time over %.0f s: %d requests, first chunk enqueued -> last chunk sent ms "
            "p50 %.1f p90 %.1f max %.1f; %d chunks, queue wait ms p50 %.1f p90 %.1f, dequeue -> sent ms "
            "p50 %.1f p90 %.1f; chunks per worker %s; event wait ms p50 %.1f p90 %.1f, %d chunks "
            "ready at enqueue, worker busy %% %s; first chunk enqueued -> last chunk sent ms mean %.1f; "
            "%d requests, decode destinations landed -> first chunk enqueued ms p50 %.1f p90 %.1f "
            "mean %.1f, -> last chunk sent ms p50 %.1f p90 %.1f mean %.1f; "
            "%d requests sent by DCP chunk pack, per request: pack ms p50 %.1f mean %.1f "
            "(host rows p50 %.1f mean %.1f), "
            "descriptor build ms p50 %.1f mean %.1f, first post -> last done ms p50 %.1f "
            "mean %.1f, descriptors p50 %.0f mean %.0f (index-K p50 %.0f mean %.0f), MB mean %.1f, "
            "GB/s while posted %.2f",
            elapsed,
            len(st["span"]),
            q(st["span"], 0.5),
            q(st["span"], 0.9),
            1e3 * max(st["span"], default=float("nan")),
            len(st["send"]),
            q(st["wait"], 0.5),
            q(st["wait"], 0.9),
            q(st["send"], 0.5),
            q(st["send"], 0.9),
            dict(sorted(st["workers"].items())),
            q(st["event"], 0.5),
            q(st["event"], 0.9),
            st["ready_at_enqueue"],
            {w: round(100 * b / elapsed) for w, b in sorted(st["busy"].items())},
            mean(st["span"]),
            len(st["dst_sent"]),
            q(st["dst_enq"], 0.5),
            q(st["dst_enq"], 0.9),
            mean(st["dst_enq"]),
            q(st["dst_sent"], 0.5),
            q(st["dst_sent"], 0.9),
            mean(st["dst_sent"]),
            len(split),
            q(cols[0], 0.5),
            mean(cols[0]),
            q(cols[6], 0.5),
            mean(cols[6]),
            q(cols[1], 0.5),
            mean(cols[1]),
            q(cols[2], 0.5),
            mean(cols[2]),
            q(cols[3], 0.5) / 1e3,
            mean(cols[3]) / 1e3,
            q(cols[5], 0.5) / 1e3,
            mean(cols[5]) / 1e3,
            mean(cols[4]) / 1e9,
            sum(cols[4]) / max(sum(cols[2]), 1e-9) / 1e9,
        )

    def _send_kvcache_dcp_chunk_packed(
        self,
        mooncake_session_id: str,
        prefill_kv_indices: npt.NDArray[np.int32],
        plan: DCPTokenTransferPlan,
        *,
        dst_kv_indices: npt.NDArray[np.int32],
        src_kv_ptrs: List[int],
        dst_kv_ptrs: List[int],
        dst_kv_item_lens: Optional[List[int]],
        dcp_token_item_lens: List[int],
        num_target: int,
        dst_dcp_size: int,
        dst_dcp_rank: int,
        src_page_offset: int,
        decode_prefix_len: int,
        num_kv_tokens: int,
        draft_rows_collapsed: bool,
        dsa_index_k: Optional[Tuple[List[int], List[int], int]],
        pack_buffer,
        pack_cache: Optional[dict],
        executor: concurrent.futures.ThreadPoolExecutor,
        k31_ref: bool = False,  # K31_PFUSE v1.0: the in-situ check's reference call (no device op)
    ) -> Optional[int]:
        """Send one decode DCP rank's rows of a chunk from a shared pack.

        Every entry that moves the target's owner rows (the target KV, a
        DCP-collapsed draft, the DSA index-K keys and scales) is gathered once
        per chunk for all decode DCP ranks, so the chunk costs one gather and
        one wait, and each rank gets one block per destination page per entry
        rather than one per token. Returns None, having sent nothing, when the
        layout needs the per-rank path (head-sliced draft, pack too small).
        """
        from sglang.srt.disaggregation.common.dcp_pack import (
            PagedSegment,
            pack_dcp_row_segments,
        )

        split = getattr(self._xt_split, "v", None) if self._xt_interval > 0 else None
        t0 = time.perf_counter()
        page_size = self.kv_args.page_size
        # A collapsed draft takes the target's rows; a replicated draft goes to
        # every rank from the KV pool, a page run per block, as before.
        row_entries = list(range(num_target))
        replicated_draft = []
        for entry in range(num_target, len(src_kv_ptrs)):
            src_width = dcp_token_item_lens[entry]
            dst_width = src_width
            if dst_kv_item_lens:
                draft_page_scale = page_size * (
                    1 if draft_rows_collapsed else dst_dcp_size
                )
                dst_width, remainder = divmod(dst_kv_item_lens[entry], draft_page_scale)
                if remainder or dst_width <= 0:
                    raise ValueError("Invalid PD DCP draft destination token width")
            if src_width != dst_width:
                return None
            (row_entries if draft_rows_collapsed else replicated_draft).append(entry)

        # DSA index-K: a page holds its tokens' keys, then their scales. It is
        # packed in decode's page layout, so a run of decode pages is one block.
        index_k_pieces = []
        if dsa_index_k is not None:
            index_k_src_ptrs, index_k_dst_ptrs, page_bytes = dsa_index_k
            value_bytes, scale_bytes = self.kv_args.dsa_index_k_token_bytes
            if page_bytes != page_size * (value_bytes + scale_bytes):
                raise ValueError(
                    f"DSA index-K page of {page_bytes} bytes does not hold "
                    f"{page_size} {value_bytes}-byte keys and {scale_bytes}-byte scales"
                )
            index_k_pieces = [(0, value_bytes), (page_size * value_bytes, scale_bytes)]

        ranks = (
            tuple(range(dst_dcp_size)) if pack_cache is not None else (dst_dcp_rank,)
        )
        key = (
            dst_dcp_size,
            ranks,
            src_page_offset,
            decode_prefix_len,
            num_kv_tokens,
            tuple((src_kv_ptrs[e], dcp_token_item_lens[e]) for e in row_entries),
            None if dsa_index_k is None else (tuple(dsa_index_k[0]), dsa_index_k[2]),
        )
        chunk_pack = pack_cache.get(key) if pack_cache is not None else None
        if chunk_pack is None:
            rows, dst_rows, spans = build_dcp_chunk_rows(
                prefill_kv_indices,
                dst_kv_indices,
                physical_page_size=page_size,
                dcp_size=dst_dcp_size,
                dcp_ranks=ranks,
                src_page_offset=src_page_offset,
                decode_prefix_len=decode_prefix_len,
                num_kv_tokens=num_kv_tokens,
            )
            segments = [
                (
                    [src_kv_ptrs[e] for e in row_entries],
                    rows,
                    [dcp_token_item_lens[e] for e in row_entries],
                )
            ]
            paged = None
            first_pages = {}
            if index_k_pieces:
                out_rows, first_pages, num_pages = paged_pack_rows(
                    dst_rows, spans, page_size
                )
                paged = PagedSegment(
                    index_k_src_ptrs,
                    rows,
                    out_rows,
                    num_pages * page_bytes,
                    page_size,
                    page_bytes,
                    index_k_pieces,
                )
            if pack_cache is not None:
                pack_cache.clear()
            if split is not None:
                split[6] += time.perf_counter() - t0
            if k31_ref:  # K31_PFUSE v1.0 check: the served bases on the CPU, no H2D copy, gather or sync; segments kept
                bases = _k31_plan_only_bases(pack_buffer, segments, paged)
                pack_cache["k31_ref_segments"] = segments
            else:
                bases = pack_dcp_row_segments(pack_buffer, segments, paged)
            if bases is None:
                return None
            chunk_pack = (spans, bases, first_pages)
            if pack_cache is not None:
                pack_cache[key] = chunk_pack

        t1 = time.perf_counter()
        spans, bases, first_pages = chunk_pack
        start, end = spans[dst_dcp_rank]
        dst_rows = plan.target_dst_token_indices
        if end - start != dst_rows.size:
            raise RuntimeError(
                "PD DCP chunk pack disagrees with the rank plan: "
                f"{end - start} packed rows, {dst_rows.size} destination rows"
            )
        packed_rows = np.arange(start, end, dtype=np.int64)
        jobs = row_transfer_blocks(
            packed_rows,
            dst_rows,
            [
                (base, dst_kv_ptrs[e], dcp_token_item_lens[e])
                for base, e in zip(bases[0], row_entries)
            ],
        )
        num_kv_jobs = len(jobs)
        if index_k_pieces:
            jobs += paged_transfer_blocks(
                dst_rows,
                first_pages[dst_dcp_rank],
                list(zip(bases[1], index_k_dst_ptrs)),
                page_rows=page_size,
                page_nbytes=page_bytes,
                pieces=index_k_pieces,
            )
        num_index_k_blocks = (
            sum(len(b) for b in jobs[num_kv_jobs:]) if split is not None else 0
        )
        if replicated_draft:
            jobs += row_transfer_blocks(
                plan.draft_src_token_indices,
                plan.draft_dst_token_indices,
                [
                    (src_kv_ptrs[e], dst_kv_ptrs[e], dcp_token_item_lens[e])
                    for e in replicated_draft
                ],
            )
        jobs = [blocks for blocks in jobs if blocks]

        if self.enable_custom_mem_pool:
            num_calls = envs.SGLANG_DISAGG_DCP_SEND_CALLS.get()
            if num_calls > 0 and jobs:
                flat = [block for blocks in jobs for block in blocks]
                step = -(-len(flat) // num_calls)
                jobs = [flat[i : i + step] for i in range(0, len(flat), step)]
            t2 = time.perf_counter()
            futures = [
                executor.submit(self._transfer_data, mooncake_session_id, blocks)
                for blocks in jobs
            ]
            try:
                return self._await_transfer_futures(futures)
            finally:
                # No write may outlive this call: the next rank reuses the pack.
                concurrent.futures.wait(futures)
                if split is not None:
                    self._xt_add_split(split, t0, t1, t2, jobs, num_index_k_blocks)
        t2 = time.perf_counter()
        try:
            return self._transfer_data(
                mooncake_session_id, [block for blocks in jobs for block in blocks]
            )
        finally:
            if split is not None:
                self._xt_add_split(split, t0, t1, t2, jobs, num_index_k_blocks)

    @staticmethod
    def _xt_add_split(split, t0, t1, t2, jobs, num_index_k_blocks) -> None:
        t3 = time.perf_counter()
        split[0] += t1 - t0
        split[1] += t2 - t1
        split[2] += t3 - t2
        split[3] += sum(len(blocks) for blocks in jobs)
        split[4] += sum(b[2] for blocks in jobs for b in blocks)
        split[5] += num_index_k_blocks

    def send_kvcache_dcp(
        self,
        mooncake_session_id: str,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_ptrs: list[int],
        dst_kv_indices: npt.NDArray[np.int32],
        *,
        dcp_token_item_lens: List[int],
        dst_dcp_size: int,
        dst_dcp_rank: int,
        src_page_offset: int,
        decode_prefix_len: int,
        num_kv_tokens: int,
        executor: concurrent.futures.ThreadPoolExecutor,
        dst_layer_ids: List[int],
        pack_buffer=None,
        dst_kv_item_lens: Optional[List[int]] = None,
        dst_tp_rank: int = 0,
        dst_attn_tp_size: Optional[int] = None,
        draft_rows_collapsed: bool = False,
        dsa_index_k: Optional[Tuple[List[int], List[int], int]] = None,
        pack_cache: Optional[dict] = None,
    ) -> int:
        """``dsa_index_k``: (source, destination buffers, page bytes) of a DSA
        index-K the decode shards by token like its KV (Kimi-K3.1); its rows
        move with the target KV rows.

        ``pack_cache``: a dict the caller keeps for one transfer chunk while it
        sends that chunk to each decode DCP rank. With it, the first call packs
        the chunk's rows for every rank and later calls reuse that pack."""
        if num_kv_tokens is None:
            raise ValueError("PD DCP transfer requires num_kv_tokens")
        physical_page_size = self.kv_args.page_size

        if dst_kv_item_lens and len(dst_kv_item_lens) != len(dst_kv_ptrs):
            raise ValueError("PD DCP destination KV lengths must match its buffers")
        src_layer_ids = self.kv_args.kv_layer_ids
        if src_layer_ids or dst_layer_ids:
            dst_indices = resolve_dcp_dst_entry_indices(
                src_layer_ids,
                dst_layer_ids,
                len(self.kv_args.kv_data_ptrs),
                len(dst_kv_ptrs),
            )
            src_kv_ptrs = self.kv_args.kv_data_ptrs
            dst_kv_ptrs = [dst_kv_ptrs[j] for j in dst_indices]
            if dst_kv_item_lens:
                dst_kv_item_lens = [dst_kv_item_lens[j] for j in dst_indices]
        else:
            src_kv_ptrs, dst_kv_ptrs, _ = self.get_mla_kv_ptrs_with_pp(
                self.kv_args.kv_data_ptrs,
                dst_kv_ptrs,
            )
            if dst_kv_item_lens:
                _, dst_kv_item_lens, _ = self.get_mla_kv_ptrs_with_pp(
                    self.kv_args.kv_item_lens, dst_kv_item_lens
                )
        num_draft = self.kv_args.num_draft_entries
        num_target = len(src_kv_ptrs) - num_draft
        if _K31_PFUSE and not _k31_pf["off"]:  # K31_PFUSE v1.0 (default off): the packed send from one pass per chunk
            ret = _k31_pfuse_send(
                self,
                mooncake_session_id,
                prefill_kv_indices,
                dst_kv_indices,
                src_kv_ptrs=src_kv_ptrs,
                dst_kv_ptrs=dst_kv_ptrs,
                dst_kv_item_lens=dst_kv_item_lens,
                dcp_token_item_lens=dcp_token_item_lens,
                num_target=num_target,
                num_draft=num_draft,
                dst_dcp_size=dst_dcp_size,
                dst_dcp_rank=dst_dcp_rank,
                src_page_offset=src_page_offset,
                decode_prefix_len=decode_prefix_len,
                num_kv_tokens=num_kv_tokens,
                draft_rows_collapsed=draft_rows_collapsed,
                dsa_index_k=dsa_index_k,
                pack_buffer=pack_buffer,
                pack_cache=pack_cache,
                executor=executor,
            )
            if ret is not None:
                self._dcp_send_stats["packed"] += 1
                return ret
            _k31_pf_count("fb")
        vectorized = envs.SGLANG_DISAGG_DCP_VECTORIZED_BLOCKS.get()
        group = contiguous_runs if vectorized else group_concurrent_contiguous
        stats_on = envs.SGLANG_DISAGG_DCP_SEND_STATS_INTERVAL.get() > 0
        # Descriptor-building seconds of this send, appended from executor threads too.
        build_times: List[float] = []
        if stats_on:
            untimed_group = group

            def group(src, dst):
                start = time.perf_counter()
                runs = untimed_group(src, dst)
                build_times.append(time.perf_counter() - start)
                return runs

            plan_start = time.perf_counter()

        plan = build_dcp_token_transfer_plan(
            prefill_kv_indices,
            dst_kv_indices,
            physical_page_size=physical_page_size,
            dcp_size=dst_dcp_size,
            dcp_rank=dst_dcp_rank,
            src_page_offset=src_page_offset,
            decode_prefix_len=decode_prefix_len,
            num_kv_tokens=num_kv_tokens,
            draft_rows_collapsed=draft_rows_collapsed,
        )
        if stats_on:
            build_times.append(time.perf_counter() - plan_start)
        if plan.empty():
            return 0

        if pack_buffer is not None and envs.SGLANG_DISAGG_DCP_CHUNK_PACK.get():
            ret = self._send_kvcache_dcp_chunk_packed(
                mooncake_session_id,
                prefill_kv_indices,
                plan,
                dst_kv_indices=dst_kv_indices,
                src_kv_ptrs=src_kv_ptrs,
                dst_kv_ptrs=dst_kv_ptrs,
                dst_kv_item_lens=dst_kv_item_lens,
                dcp_token_item_lens=dcp_token_item_lens,
                num_target=num_target,
                dst_dcp_size=dst_dcp_size,
                dst_dcp_rank=dst_dcp_rank,
                src_page_offset=src_page_offset,
                decode_prefix_len=decode_prefix_len,
                num_kv_tokens=num_kv_tokens,
                draft_rows_collapsed=draft_rows_collapsed,
                dsa_index_k=dsa_index_k,
                pack_buffer=pack_buffer,
                pack_cache=pack_cache,
                executor=executor,
            )
            if ret is not None:
                self._dcp_send_stats["packed"] += 1
                return ret
            if pack_cache is not None:
                # The per-rank packs below overwrite the shared chunk pack.
                pack_cache.clear()

        self._dcp_send_stats["per_rank"] += 1
        target_src_kv_ptrs = src_kv_ptrs[:num_target]
        src_token_indices = plan.target_src_token_indices
        if pack_buffer is not None and src_token_indices.size:
            from sglang.srt.disaggregation.common.dcp_pack import try_pack_dcp_src

            packed = try_pack_dcp_src(
                pack_buffer=pack_buffer,
                kv_data_ptrs=target_src_kv_ptrs,
                src_token_indices=src_token_indices,
                token_item_lens=dcp_token_item_lens[:num_target],
            )
            if packed is not None:
                target_src_kv_ptrs, src_token_indices = packed

        layers_params = []
        if src_token_indices.size:
            target_groups = group(
                src_token_indices,
                plan.target_dst_token_indices,
            )
            layers_params += [
                (
                    target_src_kv_ptrs[entry],
                    dst_kv_ptrs[entry],
                    dcp_token_item_lens[entry],
                    target_groups,
                )
                for entry in range(num_target)
            ]
        if dsa_index_k is not None and plan.target_src_token_indices.size:
            layers_params += self._dsa_index_k_dcp_params(
                dsa_index_k,
                plan.target_src_token_indices,
                plan.target_dst_token_indices,
                pack_buffer,
                # after the target and draft KV rows packed for this transfer
                pack_offset_bytes=(
                    plan.target_src_token_indices.size
                    * sum(dcp_token_item_lens[:num_target])
                    + plan.draft_src_token_indices.size
                    * sum(dcp_token_item_lens[num_target:])
                ),
                group=group,
            )
        sliced_draft_params = []
        draft_to_pack = []
        if num_draft > 0 and plan.draft_src_token_indices.size:
            if not dst_kv_item_lens and dst_attn_tp_size not in (
                None,
                self.attn_tp_size,
            ):
                raise ValueError(
                    "PD DCP with different draft TP sizes requires destination KV lengths"
                )
            draft_groups = group(
                plan.draft_src_token_indices,
                plan.draft_dst_token_indices,
            )
            for entry in range(num_target, num_target + num_draft):
                src_width = dcp_token_item_lens[entry]
                dst_width = src_width
                if dst_kv_item_lens:
                    draft_page_scale = physical_page_size * (
                        1 if draft_rows_collapsed else dst_dcp_size
                    )
                    dst_width, remainder = divmod(
                        dst_kv_item_lens[entry], draft_page_scale
                    )
                    if remainder or dst_width <= 0:
                        raise ValueError("Invalid PD DCP draft destination token width")
                if src_width == dst_width:
                    layers_params.append(
                        (
                            src_kv_ptrs[entry],
                            dst_kv_ptrs[entry],
                            src_width,
                            draft_groups,
                        )
                    )
                    continue
                if self.is_mla_backend:
                    raise ValueError(
                        "PD DCP draft head slicing is unsupported for pure MLA: "
                        "dummy prefill senders may omit draft head shards"
                    )
                copy_width = min(src_width, dst_width)
                if max(src_width, dst_width) % copy_width:
                    raise ValueError("PD DCP draft KV head shards must divide evenly")
                if dst_attn_tp_size is None:
                    raise ValueError(
                        "PD DCP draft head slicing requires destination TP size"
                    )
                src_span = src_width * self.attn_tp_size
                dst_span = dst_width * dst_attn_tp_size
                src_rank = (self.kv_args.engine_rank % self.attn_tp_size) // max(
                    1, src_span // dst_span
                )
                dst_rank = dst_tp_rank // max(1, dst_span // src_span)
                src_offset = (dst_rank * dst_width) % src_width
                dst_offset = (src_rank * src_width) % dst_width
                params = (
                    src_kv_ptrs[entry] + src_offset,
                    dst_kv_ptrs[entry] + dst_offset,
                    src_width,
                    dst_width,
                    copy_width,
                )
                if pack_buffer is not None and src_width > dst_width:
                    draft_to_pack.append(params)
                else:
                    sliced_draft_params.append(params)

        if draft_to_pack:
            from sglang.srt.disaggregation.common.dcp_pack import try_pack_dcp_src

            draft_src_ptrs, draft_dst_ptrs, src_strides, _, copy_widths = zip(
                *draft_to_pack
            )
            target_pack_bytes = plan.target_src_token_indices.size * sum(
                dcp_token_item_lens[:num_target]
            )
            packed = try_pack_dcp_src(
                pack_buffer=pack_buffer,
                kv_data_ptrs=draft_src_ptrs,
                src_token_indices=plan.draft_src_token_indices,
                token_item_lens=copy_widths,
                src_token_item_lens=src_strides,
                pack_offset_bytes=target_pack_bytes,
            )
            if packed is None:
                sliced_draft_params.extend(draft_to_pack)
            else:
                packed_ptrs, packed_indices = packed
                packed_groups = group(packed_indices, plan.draft_dst_token_indices)
                layers_params.extend(
                    (src, dst, width, packed_groups)
                    for src, dst, width in zip(packed_ptrs, draft_dst_ptrs, copy_widths)
                )

        def process_sliced_draft(params) -> int:
            batch_size = self.max_transfer_batch_indices
            if batch_size <= 0:
                batch_size = 4096
            for start in range(0, plan.draft_src_token_indices.size, batch_size):
                src_indices = plan.draft_src_token_indices[start : start + batch_size]
                dst_indices = plan.draft_dst_token_indices[start : start + batch_size]
                blocks = []
                for src_ptr, dst_ptr, src_width, dst_width, copy_width in params:
                    src_addrs = src_ptr + src_indices * src_width
                    dst_addrs = dst_ptr + dst_indices * dst_width
                    blocks.extend(
                        (int(src), int(dst), copy_width)
                        for src, dst in zip(src_addrs, dst_addrs)
                    )
                ret = self._transfer_data(mooncake_session_id, blocks)
                if ret != 0:
                    return ret
            return 0

        def set_transfer_blocks(
            src_ptr: int, dst_ptr: int, token_item_len: int, groups
        ) -> List[Tuple[int, int, int]]:
            start = time.perf_counter() if stats_on else 0.0
            if vectorized:
                blocks = transfer_blocks_from_runs(
                    src_ptr, dst_ptr, token_item_len, groups
                )
            else:
                src_groups, dst_groups = groups
                blocks = [
                    (
                        src_ptr + int(src_group[0]) * token_item_len,
                        dst_ptr + int(dst_group[0]) * token_item_len,
                        len(src_group) * token_item_len,
                    )
                    for src_group, dst_group in zip(src_groups, dst_groups)
                ]
            if stats_on:
                build_times.append(time.perf_counter() - start)
            return blocks

        def record_stats() -> None:
            if stats_on:
                self._record_dcp_send(
                    num_kv_tokens,
                    decode_prefix_len,
                    src_page_offset == 0,
                    sum(build_times),
                )

        def process_layer(
            src_ptr: int, dst_ptr: int, token_item_len: int, groups
        ) -> int:
            return self._transfer_data(
                mooncake_session_id,
                set_transfer_blocks(src_ptr, dst_ptr, token_item_len, groups),
            )

        if self.enable_custom_mem_pool:
            futures = [
                executor.submit(process_layer, *layer_params)
                for layer_params in layers_params
            ]
            futures.extend(
                executor.submit(process_sliced_draft, [params])
                for params in sliced_draft_params
            )
            try:
                return self._await_transfer_futures(futures)
            finally:
                if pack_buffer is not None:
                    concurrent.futures.wait(futures)
                record_stats()

        transfer_blocks = []
        for layer_params in layers_params:
            transfer_blocks.extend(set_transfer_blocks(*layer_params))
        record_stats()
        ret = self._transfer_data(mooncake_session_id, transfer_blocks)
        if ret != 0 or not sliced_draft_params:
            return ret
        return process_sliced_draft(sliced_draft_params)

    def send_kvcache_slice(
        self,
        mooncake_session_id: str,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_ptrs: list[int],
        dst_kv_indices: npt.NDArray[np.int32],
        dst_tp_rank: int,
        dst_attn_tp_size: int,
        dst_kv_item_len: int,
        executor: concurrent.futures.ThreadPoolExecutor,
        dst_layer_ids: Optional[List[int]] = None,
    ):
        """
        Sends KV cache slices from this Prefill rank to a target Decode rank,
        supporting generic M-to-N TP size configurations.

        NOTE: This implementation calls the transfer engine for each token slot within
        each page to ensure correctness for any page_size and head-slicing configuration.
        This may introduce performance overhead (increased TTFT) for long sequences.
        """
        from sglang.srt.disaggregation.common.staging_buffer import (
            compute_head_slice_params,
        )

        # Extract configuration
        src_kv_item_len = self.kv_args.kv_item_lens[0]
        page_size = self.kv_args.page_size

        # Use total KV head count (not per-rank) for correct head distribution.
        # Per-rank kv_head_num is max(1, total//tp) which loses info when total < tp.
        total_kv_heads = getattr(self.kv_args, "total_kv_head_num", 0)
        if total_kv_heads <= 0:
            total_kv_heads = self.kv_args.kv_head_num * self.attn_tp_size

        dst_heads_per_rank = max(1, total_kv_heads // dst_attn_tp_size)
        bytes_per_head_slice_to_send = (
            dst_kv_item_len // page_size // dst_heads_per_rank
        )

        (
            src_head_start_offset,
            num_heads_to_send,
            dst_head_start_offset,
            _,
        ) = compute_head_slice_params(
            self.attn_tp_size,
            dst_attn_tp_size,
            self.kv_args.engine_rank,
            dst_tp_rank,
            total_kv_heads,
        )

        src_data_ptrs = self.kv_args.kv_data_ptrs
        src_layer_ids = self.kv_args.kv_layer_ids
        if src_layer_ids or dst_layer_ids:
            # Draft buffers break the flat [K block, V block] layout, so pair by
            # layer ID instead of the half-split used by get_mha_kv_ptrs_with_pp.
            if any(
                item_len != src_kv_item_len for item_len in self.kv_args.kv_item_lens
            ):
                logger.error(
                    f"[{mooncake_session_id}] head-sliced transfer assumes one item "
                    f"length for every KV entry, got {set(self.kv_args.kv_item_lens)}"
                )
                return -1
            layer_ptr_pairs = [
                (src_data_ptrs[i], dst_kv_ptrs[j])
                for i, j in build_transfer_entry_pairs(
                    src_layer_ids,
                    dst_layer_ids or [],
                    len(src_data_ptrs),
                    len(dst_kv_ptrs),
                    allow_positional_fallback=self.pp_size == 1,
                )
            ]
        else:
            src_k_ptrs, src_v_ptrs, dst_k_ptrs, dst_v_ptrs, layers_current_pp_stage = (
                self.get_mha_kv_ptrs_with_pp(src_data_ptrs, dst_kv_ptrs)
            )
            layer_ptr_pairs = [
                (src_k_ptrs[i], dst_k_ptrs[i]) for i in range(layers_current_pp_stage)
            ] + [(src_v_ptrs[i], dst_v_ptrs[i]) for i in range(layers_current_pp_stage)]

        # Calculate precise byte offset and length for the sub-slice within the token
        src_head_slice_offset = src_head_start_offset * bytes_per_head_slice_to_send
        dst_head_slice_offset = dst_head_start_offset * bytes_per_head_slice_to_send
        heads_bytes_per_token_to_send = num_heads_to_send * bytes_per_head_slice_to_send

        # Sanity check: The data sub-slice to be sent should fit into the dst buffer.
        # This means heads_bytes_per_token_to_send <= (dst_kv_item_len // page_size)
        if heads_bytes_per_token_to_send > (dst_kv_item_len // page_size):
            logger.error(
                f"[{mooncake_session_id}] slice size ({heads_bytes_per_token_to_send}) exceeds "
                f"target token slot size ({dst_kv_item_len // page_size})"
            )
            return -1

        prefill_page_indices = prefill_kv_indices.reshape(-1, 1).astype(np.int64)
        decode_page_indices = dst_kv_indices.reshape(-1, 1).astype(np.int64)
        tokens_per_page = np.arange(page_size, dtype=np.int64).reshape(1, -1)
        bytes_per_token_on_prefill = src_kv_item_len // page_size
        bytes_per_token_on_decode = dst_kv_item_len // page_size
        src_token_slot_offsets = (
            tokens_per_page * bytes_per_token_on_prefill + src_head_slice_offset
        )
        dst_token_slot_offsets = (
            tokens_per_page * bytes_per_token_on_decode + dst_head_slice_offset
        )

        def process_layer_tp_aware(src_layer_ptr, dst_layer_ptr):
            src_page_base_addrs = src_layer_ptr + prefill_page_indices * src_kv_item_len
            dst_page_base_addrs = dst_layer_ptr + decode_page_indices * dst_kv_item_len
            src_slice_addrs = src_page_base_addrs + src_token_slot_offsets
            dst_slice_addrs = dst_page_base_addrs + dst_token_slot_offsets

            src_addr_list = src_slice_addrs.reshape(-1).tolist()
            if not src_addr_list:
                # Nothing to transfer for this layer.
                return 0
            dst_addr_list = dst_slice_addrs.reshape(-1).tolist()
            total_slices = len(src_addr_list)
            length_list = [heads_bytes_per_token_to_send] * total_slices
            return self.engine.batch_transfer_sync(
                mooncake_session_id, src_addr_list, dst_addr_list, length_list
            )

        futures = [
            executor.submit(process_layer_tp_aware, src_layer_ptr, dst_layer_ptr)
            for src_layer_ptr, dst_layer_ptr in layer_ptr_pairs
        ]

        return self._await_transfer_futures(futures)

    def send_aux(
        self,
        req: TransferInfo,
        prefill_aux_index: int,
        dst_aux_ptrs: list[int],
    ):
        # TODO(shangming): Fix me when nvlink_transport of Mooncake is bug-free
        if (
            self.enable_custom_mem_pool and self.custom_mem_pool_type == "NVLINK"
        ) or envs.SGLANG_MOONCAKE_SEND_AUX_TCP.get():
            return self.send_aux_tcp(req, prefill_aux_index, dst_aux_ptrs)

        transfer_blocks = []
        prefill_aux_ptrs = self.kv_args.aux_data_ptrs
        prefill_aux_item_lens = self.kv_args.aux_item_lens

        # Stop at the shorter list; see check_peer_aux_buffer_count.
        for i in range(min(len(prefill_aux_ptrs), len(dst_aux_ptrs))):
            length = prefill_aux_item_lens[i]
            src_addr = prefill_aux_ptrs[i] + length * prefill_aux_index
            dst_addr = dst_aux_ptrs[i] + length * req.dst_aux_index
            transfer_blocks.append((src_addr, dst_addr, length))

        return self._transfer_data(req.mooncake_session_id, transfer_blocks)

    def send_aux_tcp(
        self,
        req: TransferInfo,
        prefill_aux_index: int,
        dst_aux_ptrs: list[int],
    ):
        prefill_aux_ptrs = self.kv_args.aux_data_ptrs
        prefill_aux_item_lens = self.kv_args.aux_item_lens

        for i in range(min(len(prefill_aux_ptrs), len(dst_aux_ptrs))):
            length = prefill_aux_item_lens[i]
            src_addr = prefill_aux_ptrs[i] + length * prefill_aux_index
            data = AuxDataCodec.serialize_data_from_buffer(src_addr, length)

            self.send_aux_data_to_endpoint(
                remote=req.endpoint,
                dst_port=req.dst_port,
                room=req.room,
                buffer_index=i,
                aux_index=req.dst_aux_index,
                data=data,
            )

        return 0

    def send_aux_data_to_endpoint(
        self,
        remote: str,
        dst_port: int,
        room: int,
        buffer_index: int,
        aux_index: int,
        data: bytes,
    ):
        na = NetworkAddress(remote, dst_port)
        self._send_multipart_locked(
            na.to_tcp(),
            [
                MooncakeKVManager.AUX_DATA_HEADER,
                str(room).encode("ascii"),
                str(buffer_index).encode("ascii"),
                str(aux_index).encode("ascii"),
                struct.pack(">I", len(data)),
                data,
            ],
            is_ipv6=na.is_ipv6,
        )

    def _handle_aux_data(self, msg: List[bytes]):
        """Handle AUX_DATA messages received by the decode thread."""
        room = int(msg[1].decode("ascii"))
        buffer_index = int(msg[2].decode("ascii"))
        aux_index = int(msg[3].decode("ascii"))
        data_length = struct.unpack(">I", msg[4])[0]
        data = msg[5]

        if len(data) != data_length:
            logger.error(f"AUX_DATA length mismatch for bootstrap_room {room}")
            return

        AuxDataCodec.deserialize_data_to_buffer(
            self.kv_args, buffer_index, aux_index, data
        )

        logger.debug(
            f"Received AUX_DATA for bootstrap_room {room} with length:{len(data)}"
        )

    def _get_dsa_cache_transfer_skip_flags(
        self, info: Optional[KVArgsRegisterInfo]
    ) -> Tuple[bool, bool]:
        skip_kv = False
        skip_state = False

        # Must be checked before the non-hybrid early return below, or every CP
        # rank re-sends the same state and we transfer it cp_size times over.
        # Prefill CP all-gathers before writing the pool, so every CP rank holds
        # the full state regardless of whether the pool is hybrid. We assume no
        # structure about the state rows, so we don't split them across CP ranks
        # -- just let rank 0 send the whole thing. Layer-split and page-sharded
        # DSA pools are exceptions: every owner must send its distinct state.
        if self._should_skip_cp_replicated_state_transfer():
            skip_state = True

        if not self.is_hybrid_mla_backend:
            return skip_kv, skip_state

        if info is not None and self.attn_tp_size > info.dst_attn_tp_size:
            sub_rank = (self.kv_args.engine_rank % self.attn_tp_size) % (
                self.attn_tp_size // info.dst_attn_tp_size
            )
            if sub_rank != 0:
                skip_kv = True
                # Hybrid-MLA KV is replicated across these source ranks, but
                # TP-sharded state needs every rank for the aggregation path.

        return skip_kv, skip_state

    def _is_generic_kvcache_state_type(self, st: StateType) -> bool:
        """State types sent via the page-indexed ``_send_kvcache_generic`` path
        (not the mamba-state path); subclasses extend for hardware components."""
        return st in (
            StateType.SWA,
            StateType.DSA,
            StateType.QSA_PENDING,
            StateType.QSA_COMPRESSED,
            StateType.SWA_RING,
            StateType.DRAFT_RING,
            StateType.DSV4_REQUEST_STATE,
            StateType.REQUEST_ROW,
            StateType.BLOCK_SCALE,
            StateType.BLOCK_SCALE_SWA,
        )

    def _requires_exact_state_index_match(self, st: StateType) -> bool:
        """State types whose page lists are positional and must not be truncated."""
        return st in (
            StateType.QSA_PENDING,
            StateType.QSA_COMPRESSED,
            StateType.SWA_RING,
            StateType.DRAFT_RING,
            StateType.DSV4_REQUEST_STATE,
            StateType.REQUEST_ROW,
        )

    def _prepare_sharded_dsa_indices(self, src_indices, dst_indices):
        """Pair target/draft indexer pages before narrowing to this owner."""
        if len(src_indices) != len(dst_indices):
            raise RuntimeError(
                "Sharded DSA state page count mismatch: "
                f"prefill={len(src_indices)}, dst={len(dst_indices)}"
            )
        local_indices, positions = filter_kv_indices_for_shard_rank(
            kv_indices=np.asarray(src_indices, dtype=np.int32),
            index_slice=slice(0, len(src_indices)),
            shard_rank=self.kv_shard_rank,
            shard_size=self.kv_shard_size,
        )
        return local_indices, np.asarray(dst_indices, dtype=np.int32)[positions]

    def maybe_send_extra(
        self,
        req: TransferInfo,
        prefill_state_indices: List,
        executor: concurrent.futures.ThreadPoolExecutor,
        target_rank_registration_info: Optional[KVArgsRegisterInfo] = None,
    ):
        rc = 0
        state_types = getattr(self.kv_args, "state_types", [])
        for i, st in enumerate(state_types):
            indices = (
                prefill_state_indices[i] if i < len(prefill_state_indices) else None
            )
            if indices is None:
                continue
            if (
                st == StateType.DSA
                and target_rank_registration_info is not None
                and target_rank_registration_info.requires_dcp_relayout
            ):
                # Moved row by row with the KV (send_kvcache_dcp).
                continue
            src_data_ptrs = self.kv_args.state_data_ptrs[i]
            src_item_lens = self.kv_args.state_item_lens[i]
            src_dim_per_tensor = (
                self.kv_args.state_dim_per_tensor[i]
                if i < len(self.kv_args.state_dim_per_tensor)
                else []
            )
            src_conv_shard_groups = getattr(self.kv_args, "state_conv_shard_groups", [])
            src_conv_shard_groups = (
                src_conv_shard_groups[i] if i < len(src_conv_shard_groups) else []
            )
            src_slice_outer_counts = getattr(
                self.kv_args, "state_slice_outer_counts", []
            )
            src_slice_outer_counts = (
                src_slice_outer_counts[i] if i < len(src_slice_outer_counts) else []
            )
            src_state_layer_ids = self.kv_args.state_layer_ids
            src_state_layer_ids = (
                src_state_layer_ids[i] if i < len(src_state_layer_ids) else []
            )
            if target_rank_registration_info is not None:
                dst_data_ptrs = (
                    target_rank_registration_info.dst_state_data_ptrs[i]
                    if i < len(target_rank_registration_info.dst_state_data_ptrs)
                    else []
                )
                dst_item_lens = (
                    target_rank_registration_info.dst_state_item_lens[i]
                    if i < len(target_rank_registration_info.dst_state_item_lens)
                    else []
                )
                dst_dim_per_tensor = (
                    target_rank_registration_info.dst_state_dim_per_tensor[i]
                    if i < len(target_rank_registration_info.dst_state_dim_per_tensor)
                    else []
                )
                dst_state_layer_ids = (
                    target_rank_registration_info.dst_state_layer_ids[i]
                    if i < len(target_rank_registration_info.dst_state_layer_ids)
                    else []
                )
            else:
                dst_data_ptrs, dst_item_lens, dst_dim_per_tensor = [], [], []
                dst_state_layer_ids = []
            dst_indices = (
                req.dst_state_indices[i] if i < len(req.dst_state_indices) else []
            )

            if st == StateType.MAMBA:
                if (not src_dim_per_tensor or not dst_dim_per_tensor) and list(
                    src_item_lens
                ) != list(dst_item_lens):
                    raise RuntimeError(
                        "Mamba state layouts differ between prefill and decode "
                        f"(src item_lens={src_item_lens}, dst item_lens="
                        f"{dst_item_lens}) and no per-tensor dim metadata is "
                        "available to reslice. With --enable-unified-memory, "
                        "prefill and decode must both enable it and use equal "
                        "attention TP sizes."
                    )
                if (
                    target_rank_registration_info is not None
                    and self.state_tp_size
                    != target_rank_registration_info.dst_attn_tp_size
                ):
                    rc = (
                        self._send_mamba_state_slice(
                            req,
                            indices,
                            src_data_ptrs,
                            src_item_lens,
                            src_dim_per_tensor,
                            dst_data_ptrs,
                            dst_indices,
                            dst_item_lens,
                            dst_dim_per_tensor,
                            target_rank_registration_info.dst_tp_rank,
                            target_rank_registration_info.dst_attn_tp_size,
                            src_conv_shard_groups,
                            src_slice_outer_counts,
                            src_state_layer_ids,
                            dst_state_layer_ids,
                        )
                        or rc
                    )
                else:
                    rc = (
                        self._send_mamba_state(
                            req,
                            indices,
                            src_data_ptrs,
                            src_item_lens,
                            dst_data_ptrs,
                            dst_indices,
                            src_state_layer_ids,
                            dst_state_layer_ids,
                            dst_item_lens,
                        )
                        or rc
                    )
            elif st == StateType.DSA_TAIL:
                rc = (
                    self._send_slot_state(
                        req,
                        src_data_ptrs,
                        src_item_lens,
                        dst_data_ptrs,
                        dst_item_lens,
                        list(indices),
                        list(dst_indices),
                        st.value,
                    )
                    or rc
                )
            elif self._is_generic_kvcache_state_type(st):
                if st in (StateType.DRAFT_RING, StateType.REQUEST_ROW) and not (
                    src_data_ptrs and dst_data_ptrs
                ):
                    # A side without the draft (a PP stage, or a peer whose
                    # draft KV ring resolved off) registered empty slots.
                    continue
                if st == StateType.DRAFT_RING and list(src_item_lens) != list(
                    dst_item_lens
                ):
                    # Ring rows are copied whole: a head-sharded decode lands them
                    # in a staging ring of the prefill's row width.
                    raise RuntimeError(
                        "PD draft KV ring rows differ between prefill and decode: "
                        f"{list(src_item_lens)} vs {list(dst_item_lens)}"
                    )
                is_qwen4_qsa_state = st in (
                    StateType.QSA_PENDING,
                    StateType.QSA_COMPRESSED,
                )
                has_heterogeneous_attn_tp = (
                    target_rank_registration_info is not None
                    and self.attn_tp_size
                    != target_rank_registration_info.dst_attn_tp_size
                )
                slice_kv_heads = (
                    has_heterogeneous_attn_tp
                    and not self.is_mla_backend
                    and not self.is_hybrid_mla_backend
                    and not is_qwen4_qsa_state
                )
                if slice_kv_heads and st != StateType.SWA:
                    raise RuntimeError(
                        f"PD Disaggregation does NOT support PD different TP sizes for non-MLA {st.upper()} hybrid models yet."
                    )
                if is_qwen4_qsa_state and target_rank_registration_info is not None:
                    # Reject QSA state layout mismatches up front.
                    if len(dst_item_lens) != len(dst_data_ptrs):
                        raise RuntimeError(
                            f"Replicated {st.upper()} destination pointer/item-length "
                            "metadata is inconsistent: "
                            f"dst ptrs={len(dst_data_ptrs)} lens={len(dst_item_lens)}"
                        )
                    qsa_entry_pairs = build_transfer_entry_pairs(
                        src_state_layer_ids,
                        dst_state_layer_ids,
                        len(src_data_ptrs),
                        len(dst_data_ptrs),
                        allow_positional_fallback=self.pp_size == 1,
                    )
                    layout_mismatches = [
                        (i, j, src_item_lens[i], dst_item_lens[j])
                        for i, j in qsa_entry_pairs
                        if src_item_lens[i] != dst_item_lens[j]
                    ]
                    if layout_mismatches:
                        raise RuntimeError(
                            f"Replicated {st.upper()} layout differs between mapped "
                            "prefill and decode entries: "
                            f"{layout_mismatches}"
                        )
                if has_heterogeneous_attn_tp and is_qwen4_qsa_state:
                    local_tp_rank_in_group = (
                        self.kv_args.engine_rank % self.attn_tp_size
                    )
                    if not should_send_replicated_state(
                        src_attn_tp_size=self.attn_tp_size,
                        dst_attn_tp_size=(
                            target_rank_registration_info.dst_attn_tp_size
                        ),
                        local_tp_rank_in_group=local_tp_rank_in_group,
                    ):
                        continue
                src_indices = list(indices)
                dst_indices_local = list(dst_indices)
                if st == StateType.DSA and get_parallel().enable_kv_cache_sharding:
                    src_indices, dst_indices_local = self._prepare_sharded_dsa_indices(
                        src_indices, dst_indices_local
                    )
                    if len(src_indices) == 0:
                        continue
                if (
                    st == StateType.DSV4_REQUEST_STATE
                    and len(src_indices) == 0
                    and len(dst_indices_local) == 0
                ):
                    continue
                if len(src_indices) != len(dst_indices_local):
                    # These components are position- or request-indexed:
                    # truncating silently misaligns rows and corrupts KV.
                    # Paged SWA/DSA tolerate a 1-page drift -> keep the
                    # lenient truncation below.
                    if self._requires_exact_state_index_match(st):
                        raise RuntimeError(
                            f"{st.upper()} state index length mismatch: "
                            f"prefill={len(src_indices)}, dst={len(dst_indices_local)}"
                        )
                    logger.warning(
                        f"len(prefill_state_indices) = {len(src_indices)}, len(dst_state_indices) = {len(dst_indices_local)}"
                    )
                    if len(src_indices) > len(dst_indices_local):
                        src_indices = src_indices[: len(dst_indices_local)]
                    else:
                        dst_indices_local = dst_indices_local[: len(src_indices)]
                if st == StateType.DRAFT_RING:
                    # Row 0 marks a position one side's DCP rank does not own.
                    pairs = [(a, b) for a, b in zip(src_indices, dst_indices_local) if a and b]
                    if not pairs:
                        continue
                    src_indices = [a for a, _ in pairs]
                    dst_indices_local = [b for _, b in pairs]
                if slice_kv_heads:
                    rc = (
                        self._send_swa_state_slice(
                            req=req,
                            prefill_swa_page_indices=src_indices,
                            src_state_data_ptrs=src_data_ptrs,
                            src_state_item_lens=src_item_lens,
                            dst_state_data_ptrs=dst_data_ptrs,
                            dst_swa_page_indices=dst_indices_local,
                            dst_state_item_lens=dst_item_lens,
                            dst_tp_rank=target_rank_registration_info.dst_tp_rank,
                            dst_attn_tp_size=(
                                target_rank_registration_info.dst_attn_tp_size
                            ),
                            executor=executor,
                        )
                        or rc
                    )
                    continue
                rc = (
                    self._send_kvcache_generic(
                        mooncake_session_id=req.mooncake_session_id,
                        src_data_ptrs=src_data_ptrs,
                        dst_data_ptrs=dst_data_ptrs,
                        item_lens=src_item_lens,
                        prefill_data_indices=np.array(src_indices, dtype=np.int32),
                        dst_data_indices=np.array(dst_indices_local, dtype=np.int32),
                        executor=executor,
                        state_type=st,
                        # Two independent reasons to keep the flat layout.
                        # QSA's per-layer list must not be half-split into K/V;
                        # neither must a unified sub-pool's single region, which
                        # holds every layer's K and V per slot envelope -- the
                        # MHA branch would compute zero layers and ship nothing
                        # (same reason as in `send_kvcache`).
                        force_flat=(
                            st in (StateType.QSA_PENDING, StateType.QSA_COMPRESSED)
                            or get_memory().enable_unified_memory
                        ),
                        src_layer_ids=src_state_layer_ids,
                        dst_layer_ids=dst_state_layer_ids,
                        dst_item_lens=dst_item_lens,
                        bootstrap_room=req.room,
                    )
                    or rc
                )
                if self.request_status.get(req.room, KVPoll.Failed) == KVPoll.Failed:
                    return rc
            elif st in (StateType.MINIMAX_INDEX_K, StateType.MINIMAX_DENSE_KV):
                # Compacted layer lists require equal TP and PP=1 on both peers.
                if self.pp_size is not None and self.pp_size > 1:
                    raise RuntimeError(
                        "PD disagg: PP>1 not supported for MiniMax state yet."
                    )
                if (
                    target_rank_registration_info is not None
                    and self.attn_tp_size
                    != target_rank_registration_info.dst_attn_tp_size
                ):
                    raise RuntimeError(
                        "PD disagg: heterogeneous TP not supported for MiniMax "
                        "state yet."
                    )
                src_indices = list(indices)
                dst_indices_local = list(dst_indices)
                if st == StateType.MINIMAX_DENSE_KV:
                    if len(src_indices) != len(dst_indices_local):
                        raise RuntimeError(
                            f"{st.value} state index length mismatch: "
                            f"prefill={len(src_indices)}, dst={len(dst_indices_local)}"
                        )
                elif len(src_indices) > len(dst_indices_local):
                    src_indices = src_indices[: len(dst_indices_local)]
                elif len(src_indices) < len(dst_indices_local):
                    dst_indices_local = dst_indices_local[: len(src_indices)]
                rc = (
                    self._send_kvcache_generic(
                        mooncake_session_id=req.mooncake_session_id,
                        src_data_ptrs=src_data_ptrs,
                        dst_data_ptrs=dst_data_ptrs,
                        item_lens=src_item_lens,
                        prefill_data_indices=np.array(src_indices, dtype=np.int32),
                        dst_data_indices=np.array(dst_indices_local, dtype=np.int32),
                        executor=executor,
                        force_flat=True,
                    )
                    or rc
                )
        return rc

    def _send_slot_state(
        self,
        req: TransferInfo,
        src_ptrs: list[int],
        src_item_lens: list[int],
        dst_ptrs: list[int],
        dst_item_lens: list[int],
        src_indices: list[int],
        dst_indices: list[int],
        label: str,
    ) -> int:
        try:
            dst_ptrs = slice_dsa_tail_dst_ptrs_for_pp(
                src_ptrs,
                dst_ptrs,
                self.kv_args.prefill_start_layer,
                self.kv_args.prefill_end_layer,
            )
            dst_item_lens = slice_dsa_tail_dst_ptrs_for_pp(
                src_ptrs,
                dst_item_lens,
                self.kv_args.prefill_start_layer,
                self.kv_args.prefill_end_layer,
            )
            transfer_blocks = build_dsa_tail_transfer_blocks(
                src_ptrs,
                src_item_lens,
                dst_ptrs,
                src_indices,
                dst_indices,
                dst_item_lens,
            )
        except ValueError as exc:
            logger.error("%s: %s", label, exc)
            return -1
        return self._transfer_data(req.mooncake_session_id, transfer_blocks)

    def _send_mamba_state(
        self,
        req: TransferInfo,
        prefill_mamba_index: list,
        src_state_data_ptrs: list[int],
        src_state_item_lens: list[int],
        dst_state_data_ptrs: list[int],
        dst_mamba_index: list,
        src_layer_ids: Optional[List[int]] = None,
        dst_layer_ids: Optional[List[int]] = None,
        dst_state_item_lens: Optional[list[int]] = None,
    ):
        assert len(prefill_mamba_index) == 1, "Mamba should have single state index"

        transfer_blocks = []
        pairs = build_transfer_entry_pairs(
            src_layer_ids or [],
            dst_layer_ids or [],
            len(src_state_data_ptrs),
            len(dst_state_data_ptrs),
            allow_positional_fallback=self.pp_size == 1,
        )
        for i, j in pairs:
            dst_state_ptr = dst_state_data_ptrs[j]
            length = src_state_item_lens[i]
            if dst_state_item_lens and length != dst_state_item_lens[j]:
                raise RuntimeError(
                    "Prefill/Decode Mamba slot size mismatch "
                    f"(src={length}, dst={dst_state_item_lens[j]}). "
                    "Configure matching persistent state layouts on both peers."
                )
            src_addr = src_state_data_ptrs[i] + length * int(prefill_mamba_index[0])
            dst_addr = dst_state_ptr + length * int(dst_mamba_index[0])
            transfer_blocks.append((src_addr, dst_addr, length))

        return self._transfer_data(req.mooncake_session_id, transfer_blocks)

    def _send_mamba_state_slice(
        self,
        req: TransferInfo,
        prefill_mamba_index: list,
        src_state_data_ptrs: list[int],
        src_state_item_lens: list[int],
        src_state_dim_per_tensor: list[int],
        dst_state_data_ptrs: list[int],
        dst_mamba_index: list,
        dst_state_item_lens: list[int],
        dst_state_dim_per_tensor: list[int],
        dst_tp_rank: int,
        dst_attn_tp_size: int,
        src_state_conv_shard_groups: list = None,
        src_state_slice_outer_counts: list[int] = None,
        src_layer_ids: Optional[List[int]] = None,
        dst_layer_ids: Optional[List[int]] = None,
    ):
        """Transfer Mamba states with TP slice support.

        Mamba state layout:
        - conv_state: [num_layers, size+1, conv_dim/tp, conv_kernel-1]
        - temporal_state: [num_layers, size+1, num_heads/tp, head_dim, state_size]

        The 3rd dimension is sliced by TP. When prefill and decode have different
        attn_tp_size, we slice the state accordingly. GDN conv_state is the
        concatenation [query | key | value] with each sub-block head-sharded
        independently, so on the scatter path it is sliced per sub-block via
        ``src_state_conv_shard_groups`` (see
        compute_mamba_state_slice_byte_blocks).
        """
        logger.warning_once(
            "Using Mamba state slice transfer for different runtime attention TP "
            f"sizes: prefill={self.state_tp_size}, decode={dst_attn_tp_size}. "
            "Performance may be affected."
        )
        assert len(prefill_mamba_index) == 1, "Mamba should have single state index"

        # If no dimension info available, fall back to regular transfer
        if not src_state_dim_per_tensor or not dst_state_dim_per_tensor:
            return self._send_mamba_state(
                req,
                prefill_mamba_index,
                src_state_data_ptrs,
                src_state_item_lens,
                dst_state_data_ptrs,
                dst_mamba_index,
                src_layer_ids,
                dst_layer_ids,
                dst_state_item_lens,
            )

        local_tp_rank_in_group = self.kv_args.engine_rank % self.state_tp_size
        dst_tp_rank_in_group = dst_tp_rank % dst_attn_tp_size

        transfer_blocks = []
        pairs = build_transfer_entry_pairs(
            src_layer_ids or [],
            dst_layer_ids or [],
            len(src_state_data_ptrs),
            len(dst_state_data_ptrs),
            allow_positional_fallback=self.pp_size == 1,
        )
        for i, j in pairs:
            dst_state_ptr = dst_state_data_ptrs[j]
            src_item_len = src_state_item_lens[i]
            dst_item_len = dst_state_item_lens[j]
            src_dim = src_state_dim_per_tensor[i]
            dst_dim = dst_state_dim_per_tensor[j]

            conv_shard_groups = (
                src_state_conv_shard_groups[i]
                if src_state_conv_shard_groups and i < len(src_state_conv_shard_groups)
                else None
            )
            outer_count = (
                src_state_slice_outer_counts[i]
                if src_state_slice_outer_counts
                and i < len(src_state_slice_outer_counts)
                else 1
            )
            for (
                src_offset,
                dst_offset,
                bytes_to_send,
            ) in compute_mamba_state_slice_byte_blocks(
                src_item_len=src_item_len,
                dst_item_len=dst_item_len,
                src_dim=src_dim,
                dst_dim=dst_dim,
                outer_count=outer_count,
                src_attn_tp_size=self.state_tp_size,
                dst_attn_tp_size=dst_attn_tp_size,
                dst_tp_rank_in_group=dst_tp_rank_in_group,
                local_tp_rank_in_group=local_tp_rank_in_group,
                conv_shard_groups=conv_shard_groups,
            ):
                src_addr = (
                    src_state_data_ptrs[i]
                    + src_item_len * int(prefill_mamba_index[0])
                    + src_offset
                )
                dst_addr = (
                    dst_state_ptr + dst_item_len * int(dst_mamba_index[0]) + dst_offset
                )
                transfer_blocks.append((src_addr, dst_addr, bytes_to_send))

        return self._transfer_data(req.mooncake_session_id, transfer_blocks)

    def _send_swa_state_slice(
        self,
        req: TransferInfo,
        prefill_swa_page_indices: List[int],
        src_state_data_ptrs: List[int],
        src_state_item_lens: List[int],
        dst_state_data_ptrs: List[int],
        dst_swa_page_indices: List[int],
        dst_state_item_lens: List[int],
        dst_tp_rank: int,
        dst_attn_tp_size: int,
        executor: concurrent.futures.ThreadPoolExecutor,
    ) -> int:
        blocks = self._get_mha_head_slice_blocks(
            src_ptrs=src_state_data_ptrs,
            src_item_lens=src_state_item_lens,
            dst_ptrs=dst_state_data_ptrs,
            dst_item_lens=dst_state_item_lens,
            src_page_indices=np.asarray(prefill_swa_page_indices),
            dst_page_indices=np.asarray(dst_swa_page_indices),
            dst_attn_tp_size=dst_attn_tp_size,
            dst_tp_rank=dst_tp_rank,
        )
        logger.warning_once(
            "Using SWA state head-slice transfer for different attention TP sizes: "
            f"prefill={self.attn_tp_size}, decode={dst_attn_tp_size}."
        )
        futures = [
            executor.submit(
                self._transfer_data,
                req.mooncake_session_id,
                list(
                    zip(
                        src_addrs.tolist(),
                        dst_addrs.tolist(),
                        [length] * src_addrs.size,
                    )
                ),
            )
            for src_addrs, dst_addrs, length in blocks
        ]
        return self._await_transfer_futures(futures)

    def _poison_unsettled_send(self, room: int) -> None:
        """Keep the drain ack from firing after a submitted transfer failed.

        batch_transfer_sync returns -1 on its wall-clock timeout with the batch
        still running (freeBatchID refuses a busy batch and the handle is
        dropped), so a failed send may still be writing decode's pages; decode
        falls back to its release timeout instead."""
        if self.enable_deferred_decode_kv_release:
            self.poison_deferred_ack_room(room)

    def transfer_worker(
        self,
        queue: FastQueue,
        executor: concurrent.futures.ThreadPoolExecutor,
        staging_buffer=None,
        worker_index=0,
    ):
        staging_strategy = None
        if self.enable_trace:
            trace_set_thread_info(
                f"mooncake transfer worker {worker_index}",
                tp_rank=self.attn_tp_rank,
                dp_rank=self.attn_dp_rank,
            )

        while True:
            kv_chunk: Optional[TransferKVChunk] = None
            try:
                kv_chunk = queue.get()
                # teardown() pushes a None sentinel to unblock get() and stop
                # the worker: FastQueue.get() blocks indefinitely, so checking
                # _stopped alone can never wake a parked worker during a role switch.
                if kv_chunk is None:
                    break
                deq_t = 0.0
                if kv_chunk.enqueued_at:
                    deq_t = time.perf_counter()
                    self._xt_split.v = [0.0, 0.0, 0.0, 0, 0, 0, 0.0]
                if self.enable_trace:
                    kv_chunk.trace_ctx.rebuild_thread_context()
                    kv_chunk.trace_ctx.trace_slice_start(
                        MooncakeRequestStage.MOONCAKE_WORKER_SEND.stage_name,
                        MooncakeRequestStage.MOONCAKE_WORKER_SEND.level,
                    )

                # Counted at dequeue, before the status check, so
                # `outstanding == 0` means nothing is dequeued or in flight --
                # the predicate the abort ack relies on. The flag survives
                # re-enqueue on defer.
                if not kv_chunk.staging_counted:
                    self._staging_outstanding[kv_chunk.room] += 1
                    kv_chunk.staging_counted = True
                if kv_chunk.is_last_chunk and self.settle_diag is not None:
                    infos = self.transfer_infos.get(kv_chunk.room, {})
                    self.settle_diag.setdefault(kv_chunk.room, {}).update(
                        deq=time.perf_counter(), worker=worker_index, n_info=len(infos),
                        prev_end=self._diag_worker_end.get(worker_index),
                        required=next((r.required_dst_info_num for r in infos.values()), None),
                    )

                # Under overlap scheduling an early cached-prefix send can
                # precede completion of the previous prefill forward. Wait on
                # the worker, not the scheduler, before reading source KV.
                # A room that already failed skips the wait; the status check
                # below then drops the chunk, including on an abort during it.
                if kv_chunk.wait_event is not None:
                    if (
                        kv_chunk.room in self.request_status
                        and self.check_status(kv_chunk.room) != KVPoll.Failed
                    ):
                        _wait_cuda_bounded(
                            self, kv_chunk.wait_event, kv_chunk.room, "wait_event"
                        )
                    kv_chunk.wait_event = None
                if kv_chunk.indices_event is not None:
                    _wait_cuda_bounded(
                        self, kv_chunk.indices_event, kv_chunk.room, "indices_event"
                    )
                    kv_chunk.indices_event = None
                event_t = time.perf_counter() if kv_chunk.enqueued_at else 0.0
                if isinstance(kv_chunk.prefill_kv_indices, torch.Tensor):
                    kv_chunk.prefill_kv_indices = kv_chunk.prefill_kv_indices.numpy()

                if (
                    kv_chunk.room not in self.request_status
                    or self.check_status(kv_chunk.room) == KVPoll.Failed
                ):
                    logger.debug(
                        f"Skipping chunk for room {kv_chunk.room} because it has already failed or been aborted"
                    )
                    if self.enable_trace:
                        kv_chunk.trace_ctx.trace_slice_end(
                            MooncakeRequestStage.MOONCAKE_WORKER_SEND.stage_name,
                            MooncakeRequestStage.MOONCAKE_WORKER_SEND.level,
                            thread_finish_flag=True,
                        )
                    self._staging_outstanding.pop(kv_chunk.room, None)
                    self._room_send_done(kv_chunk)
                    if self.enable_deferred_decode_kv_release:
                        # Skipped => nothing written for this aborted room; ack.
                        self._maybe_ack_drained_abort(kv_chunk.room)
                    continue

                if (
                    self.enable_staging
                    and staging_strategy is None
                    and staging_buffer is not None
                ):
                    staging_strategy = self._try_create_staging_strategy(staging_buffer)
                reqs_to_be_processed = (
                    self.transfer_infos[kv_chunk.room].values()
                    if kv_chunk.room in self.transfer_infos
                    else []
                )
                if kv_chunk.state_session is not None:
                    reqs_to_be_processed = [
                        r
                        for r in reqs_to_be_processed
                        if r.mooncake_session_id == kv_chunk.state_session
                    ]
                # Destinations whose mamba state this chunk parked (SGLANG_PD_MAMBA_STATE_LAST).
                parked = 0
                polls = []
                dst_ranks_infos = []
                # One DCP relayout pack per chunk, shared by its decode ranks.
                dcp_pack_cache: dict = {}
                # When staging transfer is not yet ready (watermark/allocation pending),
                # the chunk is re-enqueued and we break out of the req loop to retry later.
                staging_deferred = False
                for req in reqs_to_be_processed:
                    start_ts = time.perf_counter()
                    if not req.is_dummy:
                        # Early exit if the request has failed
                        with self.session_lock:
                            layout_rejection = self.state_layout_rejections.get(
                                req.mooncake_session_id
                            )
                            if (
                                layout_rejection is not None
                                or req.mooncake_session_id in self.failed_sessions
                            ):
                                probe = self.failed_session_probes.get(
                                    req.mooncake_session_id
                                )
                                if probe is not None:
                                    probe.last_requested = time.monotonic()
                                self.conclude_failure(
                                    bootstrap_room=kv_chunk.room,
                                    failure_reason=layout_rejection
                                    or (
                                        "Decode instance could be dead, remote "
                                        f"mooncake session {req.mooncake_session_id} "
                                        "is not alive"
                                    ),
                                )
                                break

                        target_rank_registration_info: KVArgsRegisterInfo = (
                            self.decode_kv_args_table[req.mooncake_session_id]
                        )
                        is_dcp_transfer = (
                            target_rank_registration_info.requires_dcp_relayout
                        )
                        chunked_dst_device_kv_indice = None
                        if is_dcp_transfer:
                            if req.dst_device_kv_indices is not None:
                                raise RuntimeError(
                                    "HiSparse destination device indices are not "
                                    "supported by PD DCP relayout"
                                )
                            chunked_dst_kv_indice = req.dst_kv_indices
                        else:
                            chunked_dst_kv_indice = req.dst_kv_indices[
                                kv_chunk.index_slice
                            ]
                            if req.dst_device_kv_indices is not None:
                                chunked_dst_device_kv_indice = (
                                    req.dst_device_kv_indices[kv_chunk.index_slice]
                                )

                            # NOTE: This is temporarily a workaround to deal with the case where the prefill_kv_indices
                            # is mismatched with the dst_kv_indices when page size > 1, this should never happen.
                            if len(chunked_dst_kv_indice) < len(
                                kv_chunk.prefill_kv_indices
                            ):
                                logger.warning(
                                    f"len(chunked_dst_kv_indice) = {len(chunked_dst_kv_indice)}, len(kv_chunk.prefill_kv_indices) = {len(kv_chunk.prefill_kv_indices)}"
                                )
                                kv_chunk.prefill_kv_indices = (
                                    kv_chunk.prefill_kv_indices[
                                        : len(chunked_dst_kv_indice)
                                    ]
                                )
                            if chunked_dst_device_kv_indice is not None:
                                chunked_dst_device_kv_indice = (
                                    chunked_dst_device_kv_indice[
                                        : len(kv_chunk.prefill_kv_indices)
                                    ]
                                )

                        skip_kv, skip_state = self._get_dsa_cache_transfer_skip_flags(
                            target_rank_registration_info
                        )
                        if (
                            len(kv_chunk.prefill_kv_indices) == 0
                            or not self.kv_args.kv_data_ptrs
                            or skip_kv
                        ):
                            ret = 0
                        elif is_dcp_transfer:
                            dcp_token_item_lens = (
                                target_rank_registration_info.dcp_token_item_lens
                            )
                            assert dcp_token_item_lens is not None
                            pack_buffer = (
                                self._dcp_pack_buffers[worker_index]
                                if self._dcp_pack_buffers
                                else None
                            )
                            ret = self.send_kvcache_dcp(
                                req.mooncake_session_id,
                                kv_chunk.prefill_kv_indices,
                                target_rank_registration_info.dst_kv_ptrs,
                                chunked_dst_kv_indice,
                                dcp_token_item_lens=dcp_token_item_lens,
                                dst_dcp_size=target_rank_registration_info.dst_dcp_size,
                                dst_dcp_rank=target_rank_registration_info.dst_dcp_rank,
                                src_page_offset=kv_chunk.index_slice.start or 0,
                                decode_prefix_len=req.decode_prefix_len or 0,
                                num_kv_tokens=kv_chunk.num_kv_tokens,
                                executor=executor,
                                dst_layer_ids=(
                                    target_rank_registration_info.dst_kv_layer_ids
                                ),
                                pack_buffer=pack_buffer,
                                dst_kv_item_lens=target_rank_registration_info.dst_kv_item_lens,
                                draft_rows_collapsed=target_rank_registration_info.dst_draft_rows_dcp_collapsed,
                                dst_tp_rank=target_rank_registration_info.dst_tp_rank,
                                dst_attn_tp_size=target_rank_registration_info.dst_attn_tp_size,
                                dsa_index_k=self.dsa_index_k_dcp_entries(
                                    target_rank_registration_info
                                ),
                                pack_cache=dcp_pack_cache,
                            )
                        elif (
                            self.is_mla_backend
                            or self.is_hybrid_mla_backend
                            or self.attn_tp_size
                            == target_rank_registration_info.dst_attn_tp_size
                        ):
                            ret = self.send_kvcache(
                                req.mooncake_session_id,
                                kv_chunk.prefill_kv_indices,
                                target_rank_registration_info.dst_kv_ptrs,
                                chunked_dst_kv_indice,
                                executor,
                                dst_layer_ids=target_rank_registration_info.dst_kv_layer_ids,
                                dst_device_kv_indices=chunked_dst_device_kv_indice,
                                dst_kv_item_len=target_rank_registration_info.dst_kv_item_len,
                                dst_attn_tp_size=target_rank_registration_info.dst_attn_tp_size,
                            )
                        elif (
                            self.enable_staging
                            and staging_strategy is not None
                            and (
                                target_rank_registration_info.staging_base_ptr != 0
                                or target_rank_registration_info.staging_total_size != 0
                            )
                        ):
                            ret, deferred = self._do_staging_transfer(
                                staging_strategy,
                                kv_chunk,
                                req,
                                target_rank_registration_info,
                                chunked_dst_kv_indice,
                                executor,
                                queue,
                            )
                            if deferred:
                                staging_deferred = True
                                # Chunk re-enqueued; stop processing remaining reqs for this chunk
                                break
                        else:
                            ret = self.send_kvcache_slice(
                                req.mooncake_session_id,
                                kv_chunk.prefill_kv_indices,
                                target_rank_registration_info.dst_kv_ptrs,
                                chunked_dst_kv_indice,
                                target_rank_registration_info.dst_tp_rank,
                                target_rank_registration_info.dst_attn_tp_size,
                                target_rank_registration_info.dst_kv_item_len,
                                executor,
                                target_rank_registration_info.dst_kv_layer_ids,
                            )
                        if ret != 0:
                            with self.session_lock:
                                self.session_failures[req.mooncake_session_id] += 1
                                # Failures should never happen if the session is not dead, if the session fails once, mark it as failed
                                if self.session_failures[req.mooncake_session_id] >= 1:
                                    self.failed_sessions.add(req.mooncake_session_id)
                                    logger.error(
                                        f"Session {req.mooncake_session_id} failed."
                                    )
                            self._poison_unsettled_send(kv_chunk.room)
                            self.conclude_failure(
                                bootstrap_room=kv_chunk.room,
                                failure_reason=(
                                    f"Failed to send kv chunk of {kv_chunk.room} to "
                                    f"{NetworkAddress(req.endpoint, req.dst_port).to_host_port_str()}"
                                ),
                            )
                            break

                        if kv_chunk.is_last_chunk:
                            state_indices = kv_chunk.state_indices
                            if req.state_deferred and not skip_state:
                                state_indices, did_park = self._park_mamba_state(
                                    kv_chunk, req, queue
                                )
                                parked += did_park
                            if state_indices and not skip_state:
                                state_rc = self.maybe_send_extra(
                                    req,
                                    state_indices,
                                    executor,
                                    target_rank_registration_info,
                                )
                                # Before the Failed check: an ABORT during the
                                # send also marks the room Failed.
                                if state_rc != 0:
                                    self._poison_unsettled_send(kv_chunk.room)
                                if (
                                    self.request_status.get(
                                        kv_chunk.room, KVPoll.Failed
                                    )
                                    == KVPoll.Failed
                                ):
                                    break
                                if state_rc != 0:
                                    with self.session_lock:
                                        self.session_failures[
                                            req.mooncake_session_id
                                        ] += 1
                                        self.failed_sessions.add(
                                            req.mooncake_session_id
                                        )
                                    self.conclude_failure(
                                        bootstrap_room=kv_chunk.room,
                                        failure_reason=(
                                            "Failed to send state components of "
                                            f"{kv_chunk.room} to "
                                            f"{NetworkAddress(req.endpoint, req.dst_port).to_host_port_str()}"
                                        ),
                                    )
                                    break

                            # Only the last chunk we need to send the aux data;
                            # no aux index: another PP stage sends it.
                            ret = (
                                0
                                if kv_chunk.prefill_aux_index is None
                                else self.send_aux(
                                    req,
                                    kv_chunk.prefill_aux_index,
                                    target_rank_registration_info.dst_aux_ptrs,
                                )
                            )
                            if ret != 0:
                                # The aux write targets decode's metadata
                                # slot, which the deferred release also frees.
                                self._poison_unsettled_send(req.room)
                            polls.append(True if ret == 0 else False)
                            dst_ranks_infos.append((req.endpoint, req.dst_port))

                            if kv_chunk.state_session is not None:
                                self._mamba_state_sent(req.room)
                            # Only sync status when all the dst ranks have received the kvcache
                            elif len(polls) == req.required_dst_info_num:
                                status = KVPoll.Success if all(polls) else KVPoll.Failed
                                if status == KVPoll.Success and parked:
                                    self._kv_landed(req.room, parked, dst_ranks_infos)
                                else:
                                    self.conclude_transfer(
                                        bootstrap_room=req.room,
                                        status=status,
                                        targets=dst_ranks_infos,
                                        failure_reason=(
                                            None
                                            if status == KVPoll.Success
                                            else f"Failed to send aux data of {req.room}"
                                        ),
                                    )
                    else:
                        # Dummy request means the decode instance is not used, so its status can be marked as success directly
                        # Dummy request does not need to sync status to decode endpoint
                        if kv_chunk.is_last_chunk and req.room in self.request_status:
                            self.update_status(req.room, KVPoll.Success)

                    if self.enable_trace:
                        mooncake_trace_slice(
                            kv_chunk.trace_ctx,
                            MooncakeRequestStage.MOONCAKE_WORKER_SEND_SESSION,
                            start_ts,
                        )

                if self.enable_trace:
                    kv_chunk.trace_ctx.trace_slice_end(
                        MooncakeRequestStage.MOONCAKE_WORKER_SEND.stage_name,
                        MooncakeRequestStage.MOONCAKE_WORKER_SEND.level,
                        thread_finish_flag=True,
                    )

                if kv_chunk.is_last_chunk and self.settle_diag is not None:
                    self.settle_diag.setdefault(kv_chunk.room, {}).update(
                        processed=time.perf_counter(), polls=len(polls),
                        n_info_end=len(self.transfer_infos.get(kv_chunk.room, {})),
                        deferred=staging_deferred,
                    )
                if self.settle_diag is not None:
                    self._diag_worker_end[worker_index] = time.perf_counter()
                if staging_deferred:
                    continue
                if kv_chunk.enqueued_at:
                    self._record_transfer_time(kv_chunk, deq_t, worker_index, event_t)

                self._room_send_done(kv_chunk)
                self._staging_outstanding[kv_chunk.room] -= 1
                if self.enable_deferred_decode_kv_release:
                    # In-flight write finished; if aborted and nothing outstanding,
                    # the pages are idle -> release the held ack.
                    self._maybe_ack_drained_abort(kv_chunk.room)
                # Tear down only when no chunk is still outstanding and the room
                # has concluded: already cleared, Success, or a Failed *last*
                # chunk. A non-last Failed chunk keeps the room (more chunks may
                # follow), not on the last chunk alone since an earlier deferred
                # chunk may still need to transfer.
                if self._staging_outstanding.get(kv_chunk.room, 0) <= 0 and (
                    kv_chunk.room not in self.request_status
                    or self.check_status(kv_chunk.room) == KVPoll.Success
                    or (
                        kv_chunk.is_last_chunk
                        and self.check_status(kv_chunk.room) == KVPoll.Failed
                    )
                ):
                    if kv_chunk.room in self.transfer_infos:
                        self.transfer_infos.pop(kv_chunk.room)
                    self.req_to_decode_prefix_len.pop(kv_chunk.room, None)
                    if self.enable_staging:
                        # Purge prefetch bookkeeping for the finished room.
                        # Snapshot first: the scheduler thread adds concurrently.
                        for key in list(self._staging_ctx.prefetch_requested):
                            if key[0] == kv_chunk.room:
                                self._staging_ctx.prefetch_requested.discard(key)
                        self._staging_ctx.prefetched_rooms.discard(kv_chunk.room)
                    # Publish worker cleanup last: deferred allocation must not
                    # acknowledge Success while this worker can still erase
                    # bookkeeping for a subsequent transfer using the same room.
                    self._staging_outstanding.pop(kv_chunk.room, None)

            except Exception as e:
                # NOTE(shangming): Remove this when we make sure the transfer thread is bug-free
                if kv_chunk is not None:
                    self.poison_deferred_ack_room(kv_chunk.room)
                raise RuntimeError(
                    f"Transfer thread failed because of {e}. Prefill instance with bootstrap_port={self.bootstrap_port} is dead."
                )

    def _handle_abort_notification(self, msg: List[bytes]) -> bool:
        if not msg or msg[0] != ABORT_TAG:
            return False

        notification = AbortNotification.from_zmq(msg)
        if notification is None:
            return True
        room = notification.room
        status = self.request_status.get(room)
        room_active = status is not None and status != KVPoll.Success

        if self.enable_deferred_decode_kv_release:
            self._handle_deferred_abort_notification(notification, room_active)
        else:
            self._handle_legacy_abort_notification(notification, room_active)
        return True

    def _handle_deferred_abort_notification(
        self, notification: AbortNotification, room_active: bool
    ) -> None:
        room = notification.room
        if room_active:
            self.update_status(room, KVPoll.Failed)

        ack_target = notification.deferred_ack_target()
        if ack_target is None:
            return
        self.register_deferred_ack_target(room, ack_target)
        self._maybe_ack_drained_abort(room)
        if room_active:
            logger.debug(
                "Received abort notification for room %s, marked as Failed; "
                "ACK deferred until transfer drains",
                room,
            )

    def _handle_legacy_abort_notification(
        self, notification: AbortNotification, room_active: bool
    ) -> None:
        room = notification.room
        if room_active:
            self.update_status(room, KVPoll.Failed)
            logger.debug(
                "Received abort notification for room %s, marked as Failed", room
            )
        else:
            logger.debug(
                "Received abort notification for room %s, ignoring "
                "(already completed or unknown)",
                room,
            )

        if notification.decode_ip is None or notification.decode_port is None:
            return
        try:
            na = NetworkAddress(notification.decode_ip, notification.decode_port)
            # Deferred ACKs carry a rank; the feature-off wire format does not.
            self._send_multipart_locked(
                na.to_tcp(),
                [ABORT_ACK_TAG, str(room).encode("ascii")],
                is_ipv6=na.is_ipv6,
            )
            logger.debug(
                "Sent ABORT_ACK for room %s to %s:%s",
                room,
                notification.decode_ip,
                notification.decode_port,
            )
        except Exception as exc:
            logger.debug("Failed to send ABORT_ACK for room %s: %s", room, exc)

    def _stamp_decode_headroom(self, room: int, info: TransferInfo) -> None:
        stamps = self.decode_headroom_stamps
        entry = stamps.get(room) if stamps is not None else None
        if entry is not None:
            key = f"{info.endpoint}:{info.dst_port}".encode("ascii")
            entry[key] = self.decode_headroom.get(key, (0, 0, 0))[0]

    def start_prefill_thread(self):
        recv = self._make_worker_recv(self.server_socket)

        def bootstrap_thread():
            """This thread recvs pre-alloc notification from the decode engine"""
            # KVPoll.Bootstrapping -> KVPoll.WaitingForInput
            while not self._stopped:
                waiting_req_bytes = recv()
                if waiting_req_bytes is None:
                    continue
                room = waiting_req_bytes[0].decode("ascii")
                # Staging: decode reports consumption watermark back to prefill
                if room == "WATERMARK":
                    handle_watermark_msg(self._staging_ctx, waiting_req_bytes)
                    continue
                # Staging: decode replies with allocated staging offset
                if room == "STAGING_RSP":
                    handle_staging_rsp(waiting_req_bytes, self.transfer_infos)
                    continue
                if self._handle_state_dst(waiting_req_bytes):
                    continue
                if self._handle_abort_notification(waiting_req_bytes):
                    continue
                mooncake_session_id = waiting_req_bytes[3].decode("ascii")
                if room == "None":
                    decode_kv_args = KVArgsRegisterInfo.from_zmq(waiting_req_bytes)
                    decode_kv_args.requires_dcp_relayout = self.requires_dcp_relayout(
                        decode_kv_args.dst_dcp_size,
                        decode_kv_args.dst_dcp_rank,
                    )
                    if decode_kv_args.requires_dcp_relayout:
                        num_entries = len(self.kv_args.kv_item_lens)
                        num_draft = self.kv_args.num_draft_entries
                        dst_item_lens: List[Optional[int]] = [
                            decode_kv_args.dst_kv_item_len
                        ] * (num_entries - num_draft) + [None] * num_draft
                        decode_kv_args.dcp_token_item_lens = self.prepare_dcp_token_item_lens(
                            dst_item_lens,
                            decode_kv_args.dst_dcp_size,
                            draft_rows_collapsed=decode_kv_args.dst_draft_rows_dcp_collapsed,
                        )
                        self._init_dcp_pack_buffers_once(
                            decode_kv_args.dst_dcp_size, include_draft=True
                        )
                    layout_mismatch = self._publish_peer_registration(
                        mooncake_session_id, decode_kv_args
                    )
                    if layout_mismatch is not None:
                        logger.error(
                            "Rejecting state transfers to decode session %s: %s",
                            mooncake_session_id,
                            layout_mismatch,
                        )
                    else:
                        logger.debug(
                            f"Register KVArgs from {mooncake_session_id} successfully"
                        )
                    continue
                else:
                    required_dst_info_num = int(waiting_req_bytes[7].decode("ascii"))
                    room = int(room)
                    if room not in self.transfer_infos:
                        self.transfer_infos[room] = {}

                    info = TransferInfo.from_zmq(waiting_req_bytes)
                    self.transfer_infos[room][mooncake_session_id] = info
                    if info.state_deferred and not self.mamba_state_last:
                        self.conclude_failure(
                            bootstrap_room=room,
                            failure_reason="Decode defers the mamba state "
                            "(SGLANG_PD_MAMBA_STATE_LAST); this prefill does not",
                        )
                    self._stamp_decode_headroom(room, info)
                    # NOTE: after bootstrapping we can mark the req as waiting for input
                    if len(self.transfer_infos[room]) == required_dst_info_num:
                        self.resolve_kv_replica_factor(self.transfer_infos[room])
                        self.req_to_decode_prefix_len[room] = next(
                            (
                                info.decode_prefix_len
                                for info in self.transfer_infos[room].values()
                                if info.decode_prefix_len is not None
                            ),
                            0,
                        )
                        if self._xt_interval > 0:
                            with self._xt_lock:
                                self._xt_dst[room] = time.perf_counter()
                            self._wire_note()
                        self.update_status(room, KVPoll.WaitingForInput)

        t = threading.Thread(
            target=self._fatal_to_instance,
            args=("mooncake prefill bootstrap thread", bootstrap_thread),
            daemon=True,
        )
        t.start()
        self._worker_threads.append(t)

    def _wire_note(self) -> None:
        """Bootstrap thread, at a room's last destinations: decode's send of them (one-frame
        messages carry it) to now; logged with the message counts every stats interval."""
        now = time.time()
        if self.wire_sent is not None:
            self._wire_lat.append(now - self.wire_sent)
        if now - self._wire_since < self._xt_interval:
            return
        lat = sorted(self._wire_lat)
        q = lambda p: 1e3 * lat[min(len(lat) - 1, int(p * len(lat)))] if lat else float("nan")
        logger.info(
            "PD bootstrap wire over %.0f s: %d multi-frame and %d one-frame decode messages "
            "(SGLANG_PD_BOOTSTRAP_ONE_FRAME on decode); %d rooms, decode send of the last "
            "destinations -> landed here ms p50 %.1f p90 %.1f max %.1f (one-frame only, wall clocks)",
            now - self._wire_since,
            *self.wire_msgs,
            len(lat),
            q(0.5),
            q(0.9),
            1e3 * lat[-1] if lat else float("nan"),
        )
        self.wire_msgs = [0, 0]
        self._wire_lat, self._wire_since = [], now

    def _fatal_to_instance(self, name: str, fn, *args) -> None:
        """A P-side worker that ends by an exception stops the prefill instance: its
        rooms' jobs would never be counted done (the requests that may have sent wait for
        a naming that never comes). Recorded here, raised by the scheduler at its next
        pass. No timer: a slow but live worker is never stopped."""
        try:
            fn(*args)
        except BaseException:
            if self.worker_failure is None:
                self.worker_failure = f"{name} ended by an exception:\n{traceback.format_exc()}"
            raise

    def start_decode_thread(self):
        recv = self._make_worker_recv(self.server_socket)

        def decode_thread():
            while not self._stopped:
                msg = recv()
                if msg is None:
                    continue
                if msg[0] == MooncakeKVManager.AUX_DATA_HEADER:
                    self._handle_aux_data(msg)
                    continue

                # Staging: prefill notifies a chunk written to staging buffer
                if self.handle_chunk_ready(msg):
                    continue

                # Staging: prefill pre-requests staging allocation before forward
                if msg[0] == b"STAGING_REQ":
                    self._handle_staging_req(msg)
                    continue

                if self.handle_room_closed(msg):
                    continue
                if self.handle_abort_ack_message(msg):
                    continue

                parsed = self.parse_kv_status_message(msg)
                if parsed is None:
                    continue
                room, status, prefill_rank, reason = parsed
                self.apply_prefill_status(
                    bootstrap_room=room,
                    status=status,
                    prefill_rank=prefill_rank,
                    failure_reason=reason,
                )

        t = threading.Thread(target=decode_thread, daemon=True)
        t.start()
        self._worker_threads.append(t)
        t = self._start_heartbeat_checker_thread()
        self._worker_threads.append(t)

    def _init_state_last(self) -> None:
        """SGLANG_PD_MAMBA_STATE_LAST on prefill: a stage keeps a destination's final
        mamba state in the request's own slot (no copy) until decode's STATE_DST."""
        self._state_last_lock = threading.Lock()
        # (room, session) -> (source MAMBA indices, the room's transfer queue).
        self._parked_states: Dict[Tuple[int, str], Tuple[List, FastQueue]] = {}
        # room -> its entries in _parked_states (room_state_ended: O(1) on the scheduler thread)
        self._parked_rooms: Dict[int, int] = {}
        state_types = self.kv_args.state_types
        self._mamba_state_pos = (
            state_types.index(StateType.MAMBA)
            if StateType.MAMBA in state_types
            else None
        )

    def _park_mamba_state(
        self, kv_chunk: TransferKVChunk, info: TransferInfo, queue: FastQueue
    ) -> Tuple[Optional[List], bool]:
        """The last chunk's states to send to info now, and whether its MAMBA state
        waits for STATE_DST (it already came if info is no longer deferred)."""
        pos = self._mamba_state_pos
        with self._state_last_lock:
            if not info.state_deferred:
                return kv_chunk.state_indices, False
            src = kv_chunk.state_indices
            # A room failed (aborted: abort() fails it before drop_state_last_room takes
            # this lock) parks nothing, so no state job can follow its drop.
            if self.request_status.get(kv_chunk.room, KVPoll.Failed) == KVPoll.Failed:
                return [None if i == pos else s for i, s in enumerate(src)], False
            key = (kv_chunk.room, info.mooncake_session_id)
            if key not in self._parked_states:
                self._parked_rooms[kv_chunk.room] = self._parked_rooms.get(kv_chunk.room, 0) + 1
            self._parked_states[key] = (src[pos], queue)
        return [None if i == pos else s for i, s in enumerate(src)], True

    def _kv_landed(self, room: int, parked: int, targets: List) -> None:
        """Every destination has this stage's KV; tell decode (Transferring) and wait
        for the parked states. The room's status stays as it was until they are sent."""
        self.state_waits[room] = [parked, targets]
        self.send_kv_status_message(
            targets=targets, bootstrap_room=room, status=KVPoll.Transferring
        )

    def _mamba_state_sent(self, room: int) -> None:
        wait = self.state_waits.get(room)
        if wait is None:
            return  # The room failed and was cleared while its state was sent.
        wait[0] -= 1
        if wait[0] == 0:
            self.conclude_transfer(
                bootstrap_room=room, status=KVPoll.Success, targets=wait[1]
            )
            self.state_waits.pop(room, None)

    def _handle_state_dst(self, msg: List[bytes]) -> bool:
        """Decode bound the mamba slot of (room, session). Before this stage's last
        chunk, that send carries the state; after it, the parked state goes out as its
        own job on the room's queue. A closed room drops the message."""
        if not msg or msg[0] != STATE_DST_TAG:
            return False
        if not self.mamba_state_last:
            return True
        room = int(msg[1].decode("ascii"))
        session = msg[2].decode("ascii")
        dst = unpack_int_lists(msg[3], "i")[self._mamba_state_pos]
        with self._state_last_lock:
            info = self.transfer_infos.get(room, {}).get(session)
            if info is None or not info.state_deferred:
                return True
            info.dst_state_indices[self._mamba_state_pos] = dst
            info.state_deferred = False
            parked = self._parked_states.pop((room, session), None)
            sends = self._room_sends.get(room) if parked is not None else None
            if sends is not None:
                # Under the lock: a drop after this sees the job counted.
                sends.state_posted += 1
            if parked is not None:
                # (after the job is counted: room_state_ended never reads a gap)
                self._unpark_room(room, 1)
        if parked is not None:
            src, queue = parked
            state_indices = [None] * len(self.kv_args.state_types)
            state_indices[self._mamba_state_pos] = src
            queue.put(
                TransferKVChunk(
                    room=room,
                    prefill_kv_indices=np.empty(0, dtype=np.int32),
                    index_slice=slice(0, 0),
                    is_last_chunk=True,
                    prefill_aux_index=None,
                    state_indices=state_indices,
                    state_session=session,
                )
            )
        return True

    def drop_state_last_room(self, room: int) -> None:
        with self._state_last_lock:
            keys = [k for k in self._parked_states if k[0] == room]
            for key in keys:
                del self._parked_states[key]
            self._unpark_room(room, len(keys))
        self.state_waits.pop(room, None)
        if keys:
            self._notify_send_waiters()

    def _unpark_room(self, room: int, n: int) -> None:
        left = self._parked_rooms.get(room, 0) - n
        if left > 0:
            self._parked_rooms[room] = left
        else:
            self._parked_rooms.pop(room, None)

    def room_state_ended(self, room: int) -> bool:
        """Prefill, scheduler thread (SGLANG_PP_PD_RELEASE_STATE_AT_SEND): room_sends_ended, and no state of the
        room is still parked for a STATE_DST, so nothing on this rank reads the room's state slot any more."""
        # A state is parked before its chunk counts as done and unparked after its job counts as posted, both on
        # other threads: the counts are read on both sides of the parked table.
        return (
            self.room_sends_ended(room)
            and not self._parked_rooms.get(room)
            and self.room_sends_ended(room)
        )

    def state_wait(self, room: int) -> Optional[_StateWait]:
        """Prefill, scheduler thread: what the host waits on until room_state_ended, or None if it is."""
        if self._send_cv is None:
            self._send_cv = threading.Condition()
        if self.room_state_ended(room):
            return None
        return _StateWait(self, room)

    def _room_send_done(self, kv_chunk: TransferKVChunk) -> None:
        """Transfer worker: one of the room's jobs was sent or dropped."""
        sends = self._room_sends.get(kv_chunk.room)
        if sends is None:
            return
        if kv_chunk.state_session is None:
            sends.done += 1
        else:
            sends.state_done += 1
        self._notify_send_waiters()

    def _notify_send_waiters(self) -> None:
        cv = self._send_cv
        if cv is not None:
            with cv:
                cv.notify_all()

    def room_sends_ended(self, room: int) -> bool:
        """Prefill, scheduler thread: every job this rank enqueued for the room, KV
        chunks and a parked state's job, was sent or dropped by its transfer worker,
        whatever the room's status. No job can start after it unless the scheduler
        posts one, or STATE_DST releases a parked state (until abort() drops it)."""
        sends = self._room_sends.get(room)
        return sends is None or (
            sends.done >= sends.posted and sends.state_done >= sends.state_posted
        )

    def forget_room_sends(self, room: int) -> None:
        self._room_sends.pop(room, None)
        self._notify_send_waiters()

    def send_wait(self, room: int) -> Optional[_SendWait]:
        """Prefill, scheduler thread: what the host waits on until this rank's jobs of the room ended, or None
        if they have."""
        if self._send_cv is None:
            self._send_cv = threading.Condition()
        if self.room_sends_ended(room):
            return None
        return _SendWait(self, room)

    def add_transfer_request(
        self,
        bootstrap_room: int,
        kv_indices: npt.NDArray[np.int32],
        index_slice: slice,
        is_last_chunk: bool,
        aux_index: Optional[int] = None,
        state_indices: Optional[List] = None,
        num_kv_tokens: Optional[int] = None,
        *,
        wait_event: Optional[object] = None,
        indices_event: Optional[object] = None,
        trace_ctx: Optional[Union[TraceReqContext, TraceNullContext]] = None,
        send_aux: bool = True,
    ):
        assert self.disaggregation_mode == DisaggregationMode.PREFILL
        assert not is_last_chunk or not send_aux or aux_index is not None
        if not send_aux:
            # Another PP stage writes this room's aux
            # (SGLANG_PP_PD_PREFILL_EARLY_SEND).
            aux_index = None

        if (
            bootstrap_room not in self.request_status
            or self.check_status(bootstrap_room) == KVPoll.Failed
        ):
            logger.debug(
                "Request with bootstrap_room=%s already failed", bootstrap_room
            )
            return

        if bootstrap_room not in self.transfer_infos:
            # This means that the current rank is a dummy rank for this request,
            # and it has already been marked as success, so there is no need to
            # add further chunks into the transfer queue.
            return

        # NOTE(shangming): sharding according to the dst_infos to make sure
        # requests with the same dst_sessions will be added into the same
        # queue, which enables early abort with failed sessions.
        if envs.SGLANG_DISAGG_TRANSFER_SHARD_BY_ROOM.get():
            # As upstream sgl-project#42163: a room's chunks stay ordered on one queue, and
            # room IDs can be congruent with their DP rank, so mix all bits first.
            shard_idx = _mix_room_id(bootstrap_room) % len(self.transfer_queues)
        elif envs.SGLANG_DISAGG_TRANSFER_SHARD_BY_DST_RR.get():
            # One queue per destination session set, assigned round-robin on first sight: a decode
            # instance's DP groups land on distinct queues (port sums can collide) and a set's
            # chunks stay on one queue, which keeps early abort with failed sessions.
            key = frozenset(self.transfer_infos[bootstrap_room].keys())
            dst_queue = getattr(self, "_dst_queue", None)
            if dst_queue is None:
                dst_queue = self._dst_queue = {}
            shard_idx = dst_queue.setdefault(key, len(dst_queue) % len(self.transfer_queues))
        else:
            dst_infos = self.transfer_infos[bootstrap_room].keys()
            session_port_sum = sum(
                int(session.rsplit(":", 1)[1]) for session in dst_infos
            )
            shard_idx = session_port_sum % len(self.transfer_queues)

        if trace_ctx is None:
            trace_ctx = TraceNullContext()

        if envs.SGLANG_DISAGG_DCP_SEND_STATS_INTERVAL.get() > 0:
            puts = getattr(self, "_queue_puts", None)
            if puts is None:
                puts = self._queue_puts = [0] * len(self.transfer_queues)
            puts[shard_idx] += 1
        enqueued_at = 0.0
        ready_at_enqueue = False
        if self._xt_interval > 0:
            enqueued_at = time.perf_counter()
            ready_at_enqueue = all(e is None or e.query() for e in (wait_event, indices_event))
            with self._xt_lock:
                self._xt_first.setdefault(bootstrap_room, enqueued_at)
        sends = self._room_sends.get(bootstrap_room)
        if sends is None:
            sends = self._room_sends[bootstrap_room] = _RoomSends()
        sends.posted += 1
        self.transfer_queues[shard_idx].put(
            TransferKVChunk(
                room=bootstrap_room,
                prefill_kv_indices=kv_indices,
                index_slice=index_slice,
                is_last_chunk=is_last_chunk,
                prefill_aux_index=aux_index,
                state_indices=state_indices,
                num_kv_tokens=num_kv_tokens,
                trace_ctx=trace_ctx,
                wait_event=wait_event,
                indices_event=indices_event,
                enqueued_at=enqueued_at,
                ready_at_enqueue=ready_at_enqueue,
            )
        )

    def get_session_id(self):
        return self.engine.get_session_id()

    def _unblacklist_session(self, session_id: str) -> None:
        """Caller holds session_lock."""
        self.failed_sessions.discard(session_id)
        self.session_failures.pop(session_id, None)
        self.failed_session_probes.pop(session_id, None)

    def _send_probe(self, session_id: str) -> int:
        try:
            return self.engine.send_probe(session_id)
        except Exception as e:
            logger.warning("send_probe(%s) raised: %s", session_id, e)
            return -1

    def _run_one_probe_pass(self) -> None:
        """Probe due sessions with per-session exponential backoff, and drop
        sessions no request has targeted within the idle timeout: a restarted
        decode comes back under a new session id, so its old one never
        re-registers."""
        now = time.monotonic()
        due = []
        with self.session_lock:
            for session_id in list(self.failed_session_probes):
                if session_id not in self.failed_sessions:
                    del self.failed_session_probes[session_id]
            for session_id in list(self.failed_sessions):
                probe = self.failed_session_probes.setdefault(
                    session_id,
                    FailedSessionProbe(
                        last_requested=now,
                        next_probe_at=now,
                        interval=self.failed_session_probe_interval,
                    ),
                )
                if now - probe.last_requested >= self.failed_session_idle_timeout:
                    self._unblacklist_session(session_id)
                    logger.info(
                        "Dropped blacklisted session %s: no request for %.0fs",
                        session_id,
                        now - probe.last_requested,
                    )
                elif now >= probe.next_probe_at:
                    due.append(session_id)
        for session_id in due:
            rc = self._send_probe(session_id)
            with self.session_lock:
                if rc == 0:
                    was_blacklisted = session_id in self.failed_sessions
                    self._unblacklist_session(session_id)
                else:
                    was_blacklisted = False
                    probe = self.failed_session_probes.get(session_id)
                    if probe is not None:
                        probe.interval = min(
                            2 * probe.interval, self.failed_session_probe_max_interval
                        )
                        probe.next_probe_at = time.monotonic() + probe.interval
            if was_blacklisted:
                logger.info(
                    "Session %s recovered via probe; un-blacklisted", session_id
                )
                FAILED_SESSION_RECOVERIES.inc()
            elif rc != 0:
                logger.debug("Probe still failing for %s (rc=%d)", session_id, rc)

    def _failed_session_probe_loop(self) -> None:
        logger.info(
            "Starting failed-session probe loop (interval=%.1fs)",
            self.failed_session_probe_interval,
        )
        while not self._failed_session_probe_shutdown.wait(
            self.failed_session_probe_interval
        ):
            self._run_one_probe_pass()

    def build_receiver_registration_message(self) -> List[bytes]:
        session_id = self.get_session_id()
        packed_kv_data_ptrs = b"".join(
            struct.pack("Q", ptr) for ptr in self.kv_args.kv_data_ptrs
        )
        packed_aux_data_ptrs = b"".join(
            struct.pack("Q", ptr) for ptr in self.kv_args.aux_data_ptrs
        )
        packed_state_data_ptrs = pack_int_lists(self.kv_args.state_data_ptrs, "Q")
        packed_state_item_lens = pack_int_lists(self.kv_args.state_item_lens, "I")
        packed_state_dim_per_tensor = pack_int_lists(
            getattr(self.kv_args, "state_dim_per_tensor", []) or [], "I"
        )
        packed_state_layer_ids = pack_int_lists(self.kv_args.state_layer_ids, "I")
        packed_kv_layer_ids = b"".join(
            struct.pack("I", layer_id) for layer_id in self.kv_args.kv_layer_ids
        )
        # Note(shangming): No need to add pp rank here since decode pp size should be equal to prefill pp size or 1
        tp_rank = self.kv_args.engine_rank
        # Some pools have no full-token contiguous KV (kv_item_lens empty)
        # and ship per-pool instead, so report 0.
        kv_item_len = self.kv_args.kv_item_lens[0] if self.kv_args.kv_item_lens else 0
        dst_tp_rank = str(tp_rank).encode("ascii")
        dst_attn_tp_size = str(self.attn_tp_size).encode("ascii")
        dst_kv_item_len = str(kv_item_len).encode("ascii")
        dst_dcp_size = str(self.dcp_size).encode("ascii")
        dst_dcp_rank = str(self.dcp_rank).encode("ascii")
        if self.enable_staging and self._staging_ctx.allocator is not None:
            _alloc = self._staging_ctx.allocator
            packed_staging_base_ptr = struct.pack("Q", _alloc.get_base_ptr())
            staging_total_size_str = str(_alloc.get_total_size()).encode("ascii")
        else:
            packed_staging_base_ptr = b""
            staging_total_size_str = b""
        staging_slots = getattr(self, "kv_buffer_tensors", None) or {}
        packed_staging_slot_layer_ids = b"".join(
            struct.pack("Q", layer_id)
            for layer_id in (staging_slots.get("slot_layer_ids") or [])
        )

        return [
            "None".encode("ascii"),
            self.local_ip.encode("ascii"),
            str(self.rank_port).encode("ascii"),
            session_id.encode("ascii"),
            packed_kv_data_ptrs,
            packed_aux_data_ptrs,
            packed_state_data_ptrs,
            dst_tp_rank,
            dst_attn_tp_size,
            dst_kv_item_len,
            packed_state_item_lens,
            packed_state_dim_per_tensor,
            packed_kv_layer_ids,
            packed_state_layer_ids,
            packed_staging_base_ptr,
            staging_total_size_str,
            dst_dcp_size,
            dst_dcp_rank,
            packed_staging_slot_layer_ids,
            struct.pack(
                f"{len(self.kv_args.kv_item_lens)}Q",
                *self.kv_args.kv_item_lens,
            ),
            b"1" if self.kv_args.draft_rows_dcp_collapsed else b"0",
        ]

    def build_receiver_metadata_message(
        self,
        *,
        bootstrap_room: int,
        required_dst_info_num: int,
        kv_indices: npt.NDArray[np.int32],
        aux_index: Optional[int],
        state_indices: Optional[List],
        decode_prefix_len: Optional[int],
        is_dummy: bool,
        device_kv_indices: Optional[npt.NDArray[np.int32]] = None,
        state_deferred: bool = False,
    ) -> List[bytes]:
        message = [
            str(bootstrap_room).encode("ascii"),
            self.local_ip.encode("ascii"),
            str(self.rank_port).encode("ascii"),
            self.get_session_id().encode("ascii"),
            kv_indices.tobytes() if not is_dummy else b"",
            str(aux_index).encode("ascii") if not is_dummy else b"",
            pack_int_lists(state_indices, "i")
            if not is_dummy and state_indices
            else b"",
            str(required_dst_info_num).encode("ascii"),
            str(decode_prefix_len or 0).encode("ascii"),
            np.asarray(device_kv_indices, dtype=np.int32).tobytes()
            if not is_dummy and device_kv_indices is not None
            else b"",
        ]
        if state_deferred and not is_dummy:
            # SGLANG_PD_MAMBA_STATE_LAST: the mamba slot follows in STATE_DST.
            message.append(b"1")
        return message


class MooncakeKVSender(CommonKVSender):
    supports_host_tensor_indices = True

    def clear(self) -> None:
        super().clear()
        if self.kv_mgr.mamba_state_last:
            self.kv_mgr.drop_state_last_room(self.bootstrap_room)
        self.forget_sends()

    def forget_sends(self) -> None:
        """The request left prefill: its room's job counts go (room_sends_ended)."""
        self.kv_mgr.forget_room_sends(self.bootstrap_room)

    def abort(self):
        super().abort()
        # An abort before the inflight queue never reaches clear().
        if self.kv_mgr.mamba_state_last and self._owns_bootstrap_room:
            self.kv_mgr.drop_state_last_room(self.bootstrap_room)

    @mooncake_trace_func(MooncakeRequestStage.MOONCAKE_SEND)
    def send(
        self,
        kv_indices: npt.NDArray[np.int32],
        state_indices: Optional[List] = None,
        num_kv_tokens: Optional[int] = None,
        indices_event: Optional[object] = None,
        send_aux: bool = True,
    ):
        super().send(
            kv_indices=kv_indices,
            state_indices=state_indices,
            num_kv_tokens=num_kv_tokens,
            indices_event=indices_event,
            send_aux=send_aux,
        )

    def _record_transfer_indices(
        self,
        kv_indices: npt.NDArray[np.int32],
        state_indices: Optional[List],
    ):
        metric_state_indices = state_indices
        if metric_state_indices and get_parallel().enable_kv_cache_sharding:
            # The queued state remains logical and is filtered by the worker.
            # Account only for this sender's pages, including all target/draft
            # indexer buffers represented by the DSA component's item lengths.
            metric_state_indices = list(state_indices)
            for i, (st, indices) in enumerate(
                zip(self.kv_mgr.kv_args.state_types, state_indices)
            ):
                if st == StateType.DSA and indices is not None:
                    pages = np.asarray(indices, dtype=np.int32)
                    metric_state_indices[i] = pages[
                        pages % self.kv_mgr.kv_shard_size == self.kv_mgr.kv_shard_rank
                    ]
        super()._record_transfer_indices(kv_indices, metric_state_indices)


class MooncakeKVReceiver(CommonKVReceiver):
    def kv_landed(self) -> bool:
        """SGLANG_PD_MAMBA_STATE_LAST: the trigger stages' KV landed on this rank."""
        return self.kv_mgr.state_last_rooms[self.bootstrap_room].triggered

    def send_state_destinations(self, state_indices: List) -> None:
        """SGLANG_PD_MAMBA_STATE_LAST: the mamba slot bound at the trigger, to every
        prefill rank that took this rank's destinations."""
        message = [
            STATE_DST_TAG,
            str(self.bootstrap_room).encode("ascii"),
            self.kv_mgr.get_session_id().encode("ascii"),
            pack_int_lists(state_indices, "i"),
        ]
        for bootstrap_info in self.bootstrap_infos:
            if bootstrap_info["is_dummy"]:
                continue
            if not self._send_bootstrap_message(
                bootstrap_info=bootstrap_info,
                message=message,
                operation="send_state_destinations",
            ):
                return


class MooncakeKVBootstrapServer(CommonKVBootstrapServer):
    pass
