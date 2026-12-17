"""Scheduler side of the DP landing move (D-B; see dp_land_move.py). Default off; every entry point returns at once
unless SGLANG_DP_LAND_MOVE is set. Supported decode forms (checked at the first step, else a clear error): no decode
radix cache, decode HiCache, HiSparse, host receive or separate draft KV pool; state components MAMBA and DSA (plus the
DFlash draft KV ring, moved from the ring itself after its unstage)."""

from __future__ import annotations

import copy
import logging
from typing import List, Optional

import torch
import torch.distributed as dist

from sglang.srt.disaggregation.dp_land_move import (
    NEW,
    PUBLISHED,
    apply_landed_delta,
    bytes_view,
    chunk_segments,
    dcp_owner_rows,
    get_dp_land_move,
    index_k_units,
    landed_delta,
    local_columns,
    move_eligible,
    parse_table,
    peer_rank,
    plan_moves,
    recv_items,
    recv_obj,
    send_items,
    send_obj,
    set_local_columns,
    staging_bytes,
    take_table,
    dcp_rows_per_page,
    wide_rows,
    Runs,
)

logger = logging.getLogger(__name__)


class _State:
    def __init__(self):
        self.ready = False
        self.views: List[torch.Tensor] = []
        self.wide: List[torch.Tensor] = []  # the same bytes as wide integer rows (copy engine)
        self.runs = None  # layers of one allocation, moved one kernel a chunk
        self.kinds: List[str] = []
        self.staging: Optional[torch.Tensor] = None
        self.published: list = []
        self.releases: list = []  # (event, req): source copies freed once their send has run
        self.capture: Optional[list] = None
        self.pending_recv = None
        self.stats = [0, 0, 0, 0, 0, 0]  # moves out, moves in, refused, bytes, verified, verify mismatches
        self.logged = 0
        self.dcp = (1, 0)  # (size, rank) of this rank's decode context parallel group
        self.ik = None  # (page bytes, key bytes, scale bytes) of a token-sharded index-K under DCP


def _st(sched) -> _State:
    st = getattr(sched, "_dpm", None)
    if st is None:
        st = sched._dpm = _State()
    return st


# ---------------------------------------------------------------- intake hooks (scheduler.py)


def stash_recv(sched, recv_req) -> None:
    """handle_generate_request, decode mode: keep the request input as received (before intake mutates it)."""
    if get_dp_land_move().enabled:
        _st(sched).pending_recv = copy.copy(recv_req)


def capture_or_tag(sched, req) -> bool:
    """_add_request_to_queue, decode mode: True = the request was rebuilt for a landing move (do not preallocate)."""
    if not get_dp_land_move().enabled:
        return False
    st = _st(sched)
    req._dpm_recv, st.pending_recv = st.pending_recv, None
    if st.capture is not None:
        st.capture.append(req)
        return True
    return False


# ---------------------------------------------------------------- landing and publish hooks (decode.py)


def mark_landed(sched, reqs) -> None:
    if not get_dp_land_move().enabled:
        return
    from sglang.srt.disaggregation.checksum import is_health_check_req

    for req in reqs:
        if not is_health_check_req(req) and move_eligible(req):
            req._dpm_state = NEW


def has_open_moves(sched) -> bool:
    """is_fully_idle (decode): True while this rank holds KV for an open landing move (pdep v5i, H-DB-IDLE-LEAK). Source:
    the request is out of the waiting queue until its release (engine h out_reqs, engine v0.5 releases). Destination: the
    request is preallocated until its admit (engine h in_reqs). The strict idle pool check must not run then."""
    if not get_dp_land_move().enabled:
        return False
    st = getattr(sched, "_dpm", None)
    if st is None:
        return False
    if st.releases:
        return True
    h = getattr(st, "h", None)
    return h is not None and bool(h.out_reqs or h.in_reqs)


def holds(req) -> bool:
    """A fresh landing waits one step as a candidate (decided on every rank of the group alike)."""
    return getattr(req, "_dpm_state", None) == NEW


def publish(sched, running_batch) -> None:
    """Before the MLP-sync gather: this rank's load, capacity and candidates (fresh landings still waiting)."""
    cfg = get_dp_land_move()
    if not cfg.enabled:
        return
    st = _st(sched)
    pq = sched.disagg_decode_prealloc_queue
    cands = []
    room = cfg.cands
    if cfg.engine == "h":
        from sglang.srt.disaggregation import dp_land_move_glue_h

        room = dp_land_move_glue_h.candidate_room(sched, cfg)
    tag = cfg.force_tag if cfg.force else ""  # DBREAL (test only): only tagged rids are candidates; the rest admit at once
    for req in sched.waiting_queue:
        if getattr(req, "_dpm_state", None) == NEW:
            if tag and tag not in str(req.rid):
                req._dpm_state = None
            elif len(cands) < room:
                req._dpm_state = PUBLISHED
                cands.append(req)
            else:
                req._dpm_state = None  # admitted on the next step where it is
    st.published = cands
    page = pq.token_to_kv_pool_allocator.page_size
    reserve = pq.num_reserved_decode_tokens

    def need(req):
        fill = pq._pre_alloc_fill_len(req)
        return -(-fill // page) * page + reserve

    load = (0 if running_batch is None or running_batch.is_empty() else running_batch.batch_size()) + len(sched.waiting_queue)
    if cfg.engine == "h":
        load += dp_land_move_glue_h.publish_h(sched)  # incoming moves not yet admitted count here; protocol columns set
    set_local_columns(
        local_columns(cfg, load, _free_rows(pq), pq._allocatable_token_budgets() - reserve, [need(r) for r in cands])
    )


def _free_rows(pq) -> int:
    pool = pq.req_to_token_pool
    n = pool.available_size()
    alloc = getattr(pool, "mamba_allocator", None)
    if alloc is not None and hasattr(alloc, "available_size"):
        n = min(n, alloc.available_size())
    return n


# ---------------------------------------------------------------- the move step


def ring_views(ring, dev) -> list:
    """[rows, row bytes] uint8 views (no copy) of the draft KV ring's own buffers, one item a ring row; never its PD
    staging ring (the move runs after the unstage). MHA pools: K then V of every layer (_pd_registerable_tensors, as
    before). Pools without that method (MLATokenToKVPool: the DFLASH draft ring under cutedsl_mla keeps one latent
    buffer a layer; dbrig hecate:1405112 crashed here on 12-01): the buffers the PD path registers for the ring
    (get_contiguous_buf_infos, the call ring_buf_infos makes), each page item split into its rows."""
    pool = ring.pool
    get = getattr(pool, "_pd_registerable_tensors", None)
    out = []
    if get is not None:
        for t in get():
            if not t.is_contiguous():  # a reshaped view of it would be a copy: the move would write the copy
                raise ValueError("SGLANG_DP_LAND_MOVE: a draft-ring tensor is not contiguous")
            out.append(t.view(torch.uint8).reshape(t.shape[0], -1) if t.element_size() == 1 else t.view(t.shape[0], -1).view(torch.uint8))
    else:
        page = int(pool.page_size)
        ptrs, lens, item_lens = pool.get_contiguous_buf_infos()
        for ptr, ln, il in zip(ptrs, lens, item_lens):
            if not ln or not il or il % page:
                raise ValueError(f"SGLANG_DP_LAND_MOVE: draft-ring page item of {il} bytes is not {page} rows ({type(pool).__name__})")
            out.append(bytes_view(ptr, ln, il // page, dev))
    if not out:
        raise ValueError(f"SGLANG_DP_LAND_MOVE: draft-ring pool {type(pool).__name__} has no buffers")
    need = int(ring.sink_rows) + int(ring.min_pos.numel()) * int(ring.rows_per_req)
    short = [int(v.shape[0]) for v in out if int(v.shape[0]) < need]
    if short:
        raise ValueError(f"SGLANG_DP_LAND_MOVE: draft-ring buffer of {short[0]} rows < the ring's {need} rows ({type(pool).__name__})")
    return out


def _setup(sched, st: _State) -> None:
    from sglang.srt.disaggregation.base.conn import StateType
    from sglang.srt.runtime_context import get_disagg
    from sglang.srt.speculative.dflash_draft_ring import get_draft_kv_ring

    pq = sched.disagg_decode_prealloc_queue
    disagg = get_disagg()
    unsupported = [
        name
        for name, on in (
            ("decode radix cache", disagg.disaggregation_decode_enable_radix_cache),
            ("decode HiCache", sched.enable_decode_hicache),
            ("HiSparse", sched.enable_hisparse),
            ("host receive", disagg.disaggregation_decode_host_receive_threshold < 1),
            ("separate draft KV pool", getattr(pq.kv_manager.kv_args, "num_draft_entries", 0) > 0),
        )
        if on
    ]
    if unsupported:
        raise ValueError(f"SGLANG_DP_LAND_MOVE does not support: {', '.join(unsupported)}")
    kv_args = pq.kv_manager.kv_args
    dev = torch.device(f"cuda:{torch.cuda.current_device()}")
    from sglang.srt.layers.dcp.layout import dsa_shards_index_k
    from sglang.srt.runtime_context import get_parallel

    par = get_parallel()
    dcp = int(getattr(par, "attn_dcp_size", 1) or 1)
    st.dcp = (dcp, int(getattr(par, "attn_dcp_rank", 0) or 0) if dcp > 1 else 0)
    pool = pq.token_to_kv_pool_allocator.get_kvcache()
    full = getattr(pool, "full_kv_pool", pool)
    collapsed = dcp > 1 and bool(getattr(full, "rows_are_dcp_collapsed", False))
    page = pq.token_to_kv_pool_allocator.page_size
    rows_pp = dcp_rows_per_page(page, dcp) if collapsed else page  # v4: a rank's rows per page (allocator page is widened)
    views, kinds = [], []
    for ptr, ln, il in zip(kv_args.kv_data_ptrs, kv_args.kv_data_lens, kv_args.kv_item_lens):
        if not ln or not il:
            continue
        if collapsed:  # owner rows: one item a physical row
            if il % rows_pp:
                raise ValueError(f"SGLANG_DP_LAND_MOVE: DCP KV item of {il} bytes is not {rows_pp} rows (allocator page {page}, dcp {dcp})")
            views.append(bytes_view(ptr, ln, il // rows_pp, dev))
            kinds.append("dcprow")
        else:
            views.append(bytes_view(ptr, ln, il, dev))
            kinds.append("page")
    ring = get_draft_kv_ring()
    for c, stype in enumerate(kv_args.state_types):
        if stype == StateType.MAMBA:
            kind = "mamba"
        elif stype == StateType.DSA:
            kind = "page"
        elif stype in (StateType.DRAFT_RING, StateType.REQUEST_ROW) and ring is not None:
            continue  # moved from the ring itself below
        else:
            raise ValueError(f"SGLANG_DP_LAND_MOVE does not support state component {stype}")
        for ptr, ln, il in zip(kv_args.state_data_ptrs[c], kv_args.state_data_lens[c], kv_args.state_item_lens[c]):
            if not ln or not il:
                continue  # a layer that reuses the previous top-k keeps no index-K
            if stype == StateType.DSA and dcp > 1 and dsa_shards_index_k():
                tb = getattr(kv_args, "dsa_index_k_token_bytes", None)
                if tb is None:
                    raise ValueError("SGLANG_DP_LAND_MOVE under DCP needs a token-shardable DSA index-K (no kpool)")
                vb, sb = int(tb[0]), int(tb[1])
                if il % vb or il % sb or il % (vb + sb) or il // (vb + sb) != dcp_rows_per_page(page, dcp) or (st.ik is not None and st.ik[0] != il):
                    raise ValueError(f"SGLANG_DP_LAND_MOVE: DSA index-K page of {il} bytes does not split into {vb} + {sb}")
                st.ik = (il, vb, sb)
                st.ik_rows = il // (vb + sb)  # v4: rows of one index-K page (the IDXK4 store's PAGE), not the widened allocator page
                views.append(bytes_view(ptr, ln, vb, dev))
                kinds.append("ikv")
                views.append(bytes_view(ptr, ln, sb, dev))
                kinds.append("iks")
            else:
                views.append(bytes_view(ptr, ln, il, dev))
                kinds.append(kind)
    if ring is not None:
        for v in ring_views(ring, dev):
            views.append(v)
            kinds.append("ring")
        views.append(ring.min_pos.view(torch.uint8).view(-1, ring.min_pos.element_size()))
        kinds.append("row")
    st.views, st.kinds = views, kinds
    st.wide = [wide_rows(v) for v in views]
    st.runs = Runs(st.wide)
    cfg = get_dp_land_move()
    if cfg.engine == "h":  # engine h stages in symmetric memory (dp_land_move_glue_h._setup_h, at the first gathered table)
        st.ready = True
        logger.info(
            "DP landing move on: %d buffers (%s), dcp %d rank %d, index-K %s, engine h runs %d (%d buffers)",
            len(views), ",".join(sorted(set(kinds))), st.dcp[0], st.dcp[1], st.ik, len(st.runs.view3d), sum(x is not None for x in st.runs.of),
        )
        return
    st.staging = torch.empty(staging_bytes([v.shape[1] for v in views], cfg.chunk_bytes, cfg.nbuf), dtype=torch.uint8, device=dev)
    st.ready = True
    logger.info(
        "DP landing move on: %d buffers (%s), staging %d bytes, dcp %d rank %d, index-K %s, engine v0.5 nbuf %d runs %d (%d buffers)",
        len(views), ",".join(sorted(set(kinds))), st.staging.numel(), st.dcp[0], st.dcp[1], st.ik, cfg.nbuf, len(st.runs.view3d), sum(x is not None for x in st.runs.of),
    )


def _indices(sched, req) -> dict:
    from sglang.srt.disaggregation.checksum import page_indices_for_request, state_indices_for_request
    from sglang.srt.speculative.dflash_draft_ring import get_draft_kv_ring

    st = _st(sched)
    fill = req.kv.kv_committed_len
    out = {"page": page_indices_for_request(sched, req, fill, start_idx=0)}
    if st.dcp[0] > 1:  # this rank's owner rows of the request's positions [0, fill)
        slots = sched.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :fill].to(torch.int64)
        out["dcprow"] = dcp_owner_rows(slots, st.dcp[0], st.dcp[1])
        if st.ik is not None:
            out["ikv"], out["iks"] = index_k_units(
                out["dcprow"], st.ik_rows, st.ik[0], st.ik[1], st.ik[2]
            )
    mamba = state_indices_for_request(sched, req, fill)
    out["mamba"] = mamba if mamba is not None else torch.empty(0, dtype=torch.int64, device=out["page"].device)
    ring = get_draft_kv_ring()
    if ring is not None:
        base = ring.sink_rows + int(req.kv.req_pool_idx) * ring.rows_per_req
        out["ring"] = torch.arange(base, base + ring.rows_per_req, dtype=torch.int64, device=out["page"].device)
        out["row"] = torch.tensor([int(req.kv.req_pool_idx)], dtype=torch.int64, device=out["page"].device)
    return out


def _digest(st, idx) -> int:
    """Adler-32 of every moved item with the PD KV-checksum kernel (independent of the copy engine); syncs."""
    from sglang.kernels.ops.memory.adler32 import adler32_strided_checksum

    sel = [idx[k].to(torch.int64).contiguous() for k in st.kinds]
    return int(adler32_strided_checksum([v.data_ptr() for v in st.views], [v.shape[1] for v in st.views], sel))


def _forward_stream(sched):
    return sched.forward_stream if getattr(sched, "enable_overlap", False) else torch.cuda.current_stream()


def land_moved_state(sched, idx) -> None:
    """KFW-A (SGLANG_K31_KDA_CONV_STD_WIRE; pdep PDEP200.1, 12-02): under KFW-A the PD path registers the standard conv
    landing buffer (kda_conv_wire), not the dim-first conv window, so a move carries the request's conv taps in that buffer.
    A moved request is a fresh landing that has not run a forward on its source (it waits as a candidate), so the buffer
    still holds the P's taps. Re-lay them into this rank's window, as pop_transferred does for a fresh landing
    (_land_kda_conv_wire), on the current stream after the move's bytes are in place and before the request's first
    forward here. No-op without KFW-A. Slot ids: the moved mamba items (state_indices_for_request), translated as
    pop_transferred translates them (identity for the static pool)."""
    r2t = sched.req_to_token_pool
    pool = getattr(r2t, "mamba_pool", None)
    if pool is None or getattr(pool, "kda_conv_wire", None) is None:
        return
    slots = idx.get("mamba")
    if slots is None or slots.numel() == 0:
        return
    pool.land_kda_conv_wire(r2t.translate_mamba_indices(slots).reshape(-1))
    fwd = _forward_stream(sched)
    if fwd is not torch.cuda.current_stream():
        fwd.wait_stream(torch.cuda.current_stream())  # the first forward here reads the landed window


def kfw_window_ok(sched, idx) -> Optional[bool]:
    """VERIFY of the KFW-A re-landing (SGLANG_DP_LAND_MOVE_VERIFY): every landed window column 0..kernel-2 of the moved
    slots equals this rank's moved landing buffer, transposed. With the moved buffer's digest equal to the source's (the
    move VERIFY) and the source's window landed from that same buffer, the destination window equals the source window
    in every column read before the first verify. None without KFW-A; syncs (current stream, after land_moved_state)."""
    r2t = sched.req_to_token_pool
    pool = getattr(r2t, "mamba_pool", None)
    if pool is None or getattr(pool, "kda_conv_wire", None) is None:
        return None
    slots = idx.get("mamba")
    if slots is None or slots.numel() == 0:
        return None
    s = r2t.translate_mamba_indices(slots).reshape(-1)
    for conv, wire in zip(pool.mamba_cache.conv, pool.kda_conv_wire):
        h = wire.shape[2]
        if not torch.equal(conv[:, s][..., :h], wire[:, s].transpose(-1, -2)):
            return False
    return True


def resolve_releases(sched) -> None:
    from sglang.srt.mem_cache.common import release_kv_cache

    st = _st(sched)
    while st.releases and st.releases[0][0].query():
        _, req = st.releases.pop(0)
        release_kv_cache(req, sched.tree_cache, checkpoint=False)


def step(sched) -> None:
    """Start of get_next_disagg_decode_batch_to_run: run the plan from the previous step's table."""
    cfg = get_dp_land_move()
    if not cfg.enabled:
        return
    st = _st(sched)
    if not st.ready:
        _setup(sched, st)
    if cfg.engine == "h":
        from sglang.srt.disaggregation import dp_land_move_glue_h

        return dp_land_move_glue_h.step(sched, st)
    resolve_releases(sched)
    published, st.published = st.published, []
    rows = take_table()
    moved = set()
    if rows is not None and len(rows) > 1:
        loads, cands, free_rows, free_tokens = parse_table(cfg, rows)
        plan = plan_moves(loads, cands, free_rows, free_tokens, cfg.gap, cfg.max_moves, cfg.force)
        if plan:
            from sglang.srt.distributed.parallel_state import get_tp_group

            tp = get_tp_group()
            per = tp.world_size // len(rows)
            me = tp.rank_in_group // per
            for s, j, d in plan:
                if s == me:
                    peer = tp.ranks[peer_rank(tp.rank_in_group, tp.world_size, len(rows), d)]
                    if _send(sched, st, published[j] if j < len(published) else None, peer, tp):
                        moved.add(j)
                elif d == me:
                    peer = tp.ranks[peer_rank(tp.rank_in_group, tp.world_size, len(rows), s)]
                    _recv(sched, st, peer, tp)
    if sum(st.stats[:3]) >= st.logged + 200:
        st.logged = sum(st.stats[:3])
        logger.info(
            "DP landing move: out %d in %d refused %d bytes %d verified %d mismatches %d",
            *st.stats,
        )
    if moved:
        gone = {id(published[j]) for j in moved}
        sched.waiting_queue = [r for r in sched.waiting_queue if id(r) not in gone]
    for j, req in enumerate(published):
        if j not in moved:
            req._dpm_state = None


def _send(sched, st, req, peer, tp) -> bool:
    cpu = tp.cpu_group
    alive = req is not None and not req.finished() and any(r is req for r in sched.waiting_queue)
    if not alive:
        send_obj({"alive": False}, lambda t: dist.send(t, peer, group=cpu))
        return False
    idx = _indices(sched, req)
    counts = {k: int(v.numel()) for k, v in idx.items()}
    send_obj(
        {"alive": True, "recv": req._dpm_recv, "delta": landed_delta(req), "counts": counts, "rid": req.rid},
        lambda t: dist.send(t, peer, group=cpu),
    )
    ack = torch.zeros(1, dtype=torch.int64)
    dist.recv(ack, peer, group=cpu)
    if int(ack.item()) != 1:
        st.stats[2] += 1
        return False
    from sglang.srt.speculative.dflash_draft_ring import get_draft_kv_ring

    stream = _forward_stream(sched)
    stream.wait_stream(torch.cuda.current_stream())  # indices were computed on the schedule stream
    with torch.cuda.stream(stream):
        ring = get_draft_kv_ring()
        if ring is not None:
            ring.flush_unstage()  # the request's draft rows into its ring block before they are read
        sel = [idx[k] for k in st.kinds]
        chunks = chunk_segments([len(i) for i in sel], [v.shape[1] for v in st.views], get_dp_land_move().chunk_bytes)
        digest = _digest(st, idx) if get_dp_land_move().verify else None
        dg = tp.device_group
        st.stats[3] += send_items(
            st.wide, sel, chunks, st.staging, lambda t: dist.send(t, peer, group=dg),
            isend=(lambda t: dist.isend(t, peer, group=dg)) if get_dp_land_move().nbuf == 2 else None, runs=st.runs,
        )
        done = torch.cuda.Event()
        done.record(stream)
    if digest is not None:
        dist.send(torch.tensor([digest], dtype=torch.int64), peer, group=cpu)
    # Freed only after the send has read the pages: a new preallocation may reuse them and receive remote writes.
    st.releases.append((done, req))
    req._dpm_recv = None
    st.stats[0] += 1
    return True


def _recv(sched, st, peer, tp) -> None:
    cpu = tp.cpu_group
    msg = recv_obj(lambda t: dist.recv(t, peer, group=cpu))
    if not msg.get("alive"):
        return
    pq = sched.disagg_decode_prealloc_queue
    st.capture = []
    try:
        sched.handle_generate_request(msg["recv"])
    finally:
        reqs, st.capture = st.capture, None
    req = reqs[0] if len(reqs) == 1 else None
    ok = req is not None
    if ok:
        fill = pq._pre_alloc_fill_len(req)  # output_ids still empty: the prompt length, as at a preallocation
        page = pq.token_to_kv_pool_allocator.page_size
        need = -(-fill // page) * page + pq.num_reserved_decode_tokens
        ok = _free_rows(pq) > 0 and pq._allocatable_token_budgets() >= need
    if ok:
        pq._pre_alloc(req)
        idx = _indices(sched, req)
        if {k: int(v.numel()) for k, v in idx.items()} != msg["counts"]:
            logger.error("DP landing move: index counts differ for %s: %s vs %s", req.rid, msg["counts"], {k: int(v.numel()) for k, v in idx.items()})
            from sglang.srt.mem_cache.common import release_kv_cache

            release_kv_cache(req, sched.tree_cache, checkpoint=False)
            ok = False
    dist.send(torch.tensor([1 if ok else 0], dtype=torch.int64), peer, group=cpu)
    if not ok:
        return
    stream = _forward_stream(sched)
    stream.wait_stream(torch.cuda.current_stream())  # rows and indices were written on the schedule stream
    with torch.cuda.stream(stream):
        sel = [idx[k] for k in st.kinds]
        chunks = chunk_segments([len(i) for i in sel], [v.shape[1] for v in st.views], get_dp_land_move().chunk_bytes)
        dg = tp.device_group
        recv_items(
            st.wide, sel, chunks, st.staging, lambda t: dist.recv(t, peer, group=dg),
            irecv=(lambda t: dist.irecv(t, peer, group=dg)) if get_dp_land_move().nbuf == 2 else None, runs=st.runs,
        )
        got = _digest(st, idx) if get_dp_land_move().verify else None
    if got is not None:
        want = torch.zeros(1, dtype=torch.int64)
        dist.recv(want, peer, group=cpu)
        st.stats[4] += 1
        if int(want.item()) != got:
            st.stats[5] += 1
            logger.error("DP landing move VERIFY MISMATCH rid=%s src=%#x dst=%#x", req.rid, int(want.item()), got)
    # Schedule-stream readers of the new KV (KV checksum verify, prebuilt setup) wait for the scatter.
    torch.cuda.current_stream().wait_stream(stream)
    land_moved_state(sched, idx)  # KFW-A: the moved conv taps into this rank's window
    if get_dp_land_move().verify and kfw_window_ok(sched, idx) is False:
        st.stats[5] += 1
        logger.error("DP landing move VERIFY MISMATCH rid=%s kfw window", req.rid)
    from sglang.srt.speculative.dflash_draft_ring import get_draft_kv_ring

    ring = get_draft_kv_ring()
    if ring is not None:
        ring._floor_host.pop(int(req.kv.req_pool_idx), None)
    apply_landed_delta(req, msg["delta"], torch.device(f"cuda:{torch.cuda.current_device()}"))
    sched.batch_result_processor._maybe_update_reasoning_tokens(req, req.output_ids[-1])
    req.time_stats.set_wait_queue_entry_time()
    req._dpm_state = None
    sched.waiting_queue.append(req)
    st.stats[1] += 1
