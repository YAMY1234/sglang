"""Scheduler side of the DP landing move, engine h (SGLANG_DP_LAND_MOVE_ENGINE=h; pdep PDEP180.8, 11-30 PST, Claude Code;
VR200 internal; design lanes/pdep/DESIGN_DB_V06H_1130.md). Planning, intake, eligibility and the per-pair request exchange are the
v0.5 glue's (dp_land_move_glue); only the bytes move differently: off the forward stream, through symmetric staging, with every
cross-GPU hand-off decided from the per-step gathered table (dp_land_move_h.Engine), so no GPU queue waits on another GPU.

Request life cycle (every rank of a DP group does the same thing on the same step, so their schedulers stay identical):
- plan (table of the previous step): the source group takes the candidate out of its waiting queue and holds it; the destination
  rank rebuilds it through normal intake and preallocates (v0.5 intake and capacity check), or refuses.
- commit (table: every destination rank consumed every chunk): the destination group admits the request (its streams order after
  the last scatter event, which has completed); the source group releases its copy.
- abort (table: any rank of either group published ABORT, e.g. a refusal or a 60 s timeout): the source group puts the request back
  in its waiting queue; the destination group frees its preallocation at the first table where every destination rank shows it has
  drained its own scatters.
"""

from __future__ import annotations

import logging
import os

import torch
import torch.distributed as dist

from sglang.srt.disaggregation import dp_land_move_glue as G
from sglang.srt.disaggregation import dp_land_move_h_transport as HT
from sglang.srt.disaggregation.dp_land_move import (
    apply_landed_delta,
    chunk_segments,
    get_dp_land_move,
    landed_delta,
    parse_table,
    peer_rank,
    plan_moves,
    recv_obj,
    send_obj,
    set_h_local_columns,
    take_h_table,
    take_table,
)
from sglang.srt.disaggregation.dp_land_move_h import Engine, MoveSpec, width

logger = logging.getLogger(__name__)


class _HState:
    def __init__(self, eng, tr, num_dp: int, per: int, me: int, idx: int, half: int, keep_alive):
        self.eng, self.tr = eng, tr
        self.D, self.per, self.me, self.i, self.half = num_dp, per, me, idx, half
        self.keep_alive = keep_alive  # the symmetric buffer and its handle (mapped by every peer)
        self.next_mid = 1  # move ids: every rank counts planned moves in plan order, so ids agree
        self.out_reqs = {}  # mid -> request held out of this source's waiting queue
        self.in_reqs = {}  # mid -> (request, message, indices) preallocated here, not yet admitted
        self.stats = {"out": 0, "in": 0, "kept": 0, "freed": 0, "bytes": 0, "verified": 0, "mismatches": 0}
        self.logged = 0


def _h(sched):
    return getattr(G._st(sched), "h", None)


def candidate_room(sched, cfg) -> int:
    """Candidates this DP rank may publish: none beyond SGLANG_DP_LAND_MOVE_MAX_OUT undecided outgoing moves."""
    h = _h(sched)
    if h is None:
        return cfg.cands
    return max(0, min(cfg.cands, cfg.max_out - len(h.out_reqs)))


def publish_h(sched) -> int:
    """Before the MLP-sync gather: this rank's protocol columns. Returns load to add (incoming moves not yet admitted)."""
    h = _h(sched)
    if h is None:
        set_h_local_columns(None)
        return 0
    h.eng.poll()
    set_h_local_columns(h.eng.columns())
    return len(h.in_reqs)


def _setup_h(sched, st, num_dp: int) -> None:
    from sglang.srt.distributed.parallel_state import get_tp_group

    cfg = get_dp_land_move()
    tp = get_tp_group()
    if tp.world_size % num_dp:
        raise ValueError(f"SGLANG_DP_LAND_MOVE engine h: TP world {tp.world_size} is not a multiple of {num_dp} DP groups")
    per = tp.world_size // num_dp
    me, idx = tp.rank_in_group // per, tp.rank_in_group % per
    dev = torch.device(f"cuda:{torch.cuda.current_device()}")
    half = torch.tensor([HT.half_bytes(cfg.stage_bytes, [v.shape[1] for v in st.views])], dtype=torch.int64)
    dist.all_reduce(half, op=dist.ReduceOp.MAX, group=tp.cpu_group)  # every rank must address the same halves
    half = int(half.item())
    buf, handle = HT.allocate_symmetric(2 * half, dev, tp.device_group)
    mine = HT.staging_halves(handle, tp.rank_in_group, half)
    peers = {s: HT.staging_halves(handle, s * per + idx, half) for s in range(num_dp) if s != me}
    pull = os.environ.get("SGLANG_DP_LAND_MOVE_H_PULL", "ce")  # transport v0.2 copy-engine pull + local scatter (h2t2 hecate:1394272); "sm" = v0.1 remote-read scatter
    tr = HT.Transport(st.wide, st.runs, mine, peers, lambda: (G._forward_stream(sched), torch.cuda.current_stream()), dev, pull=pull)
    eng = Engine(num_dp, per, me, idx, tr, timeout_s=cfg.timeout_s)
    st.h = _HState(eng, tr, num_dp, per, me, idx, half, (buf, handle))
    logger.info(
        "DP landing move engine h: dp %d x %d, group %d index %d, staging 2 x %d bytes symmetric, chunk %d bytes, pull %s, timeout %.0f s, max out %d, columns %d",
        num_dp, per, me, idx, half, cfg.stage_bytes, pull, cfg.timeout_s, cfg.max_out, width(num_dp),
    )


def _check_table(h, table) -> None:
    w = width(h.D)
    if len(table) != h.D or any(len(r) != h.per for r in table) or any(len(c) != w for r in table for c in r):
        raise ValueError(
            f"SGLANG_DP_LAND_MOVE engine h: gathered table is not {h.D} x {h.per} x {w}: "
            f"{len(table)} x {[len(r) for r in table]} x {sorted({len(c) for r in table for c in r})}"
        )


def step(sched, st) -> None:
    """Start of get_next_disagg_decode_batch_to_run (the v0.5 glue's step() dispatches here)."""
    cfg = get_dp_land_move()
    published, st.published = st.published, []
    rows, table = take_table(), take_h_table()
    if getattr(st, "h", None) is None and rows is not None and len(rows) > 1:
        _setup_h(sched, st, len(rows))  # collective over the TP group: every rank reaches its first table on the same step
    h = getattr(st, "h", None)
    moved = set()
    if h is not None and table is not None:
        _check_table(h, table)
        h.eng.apply(*h.eng.decide(table))
        _events(sched, st, h)
        if rows is not None and len(rows) > 1:
            loads, cands, free_rows, free_tokens = parse_table(cfg, rows)
            plan = plan_moves(loads, cands, free_rows, free_tokens, cfg.gap, cfg.max_moves, cfg.force_at(h.next_mid))
            if plan:
                from sglang.srt.distributed.parallel_state import get_tp_group

                tp = get_tp_group()
                for s, j, d in plan:
                    spec = MoveSpec(h.next_mid, s, d)
                    h.next_mid += 1
                    if s == h.me:
                        peer = tp.ranks[peer_rank(tp.rank_in_group, tp.world_size, len(rows), d)]
                        n, ok, held = _send(sched, st, h, spec.mid, published[j] if j < len(published) else None, peer, tp)
                        if held:
                            moved.add(j)
                        h.eng.add_move(spec, n, accepted=ok)
                    elif d == h.me:
                        peer = tp.ranks[peer_rank(tp.rank_in_group, tp.world_size, len(rows), s)]
                        n, ok = _recv(sched, st, h, spec.mid, peer, tp)
                        h.eng.add_move(spec, n, accepted=ok)
                    else:
                        h.eng.add_move(spec)
        h.eng.advance(table)
        _events(sched, st, h)
        done = sum(h.stats[k] for k in ("out", "in", "kept", "freed"))
        if done >= h.logged + 200:
            h.logged = done
            logger.info("DP landing move h: %s", " ".join(f"{k} {v}" for k, v in h.stats.items()))
    if moved:
        gone = {id(published[j]) for j in moved}
        sched.waiting_queue = [r for r in sched.waiting_queue if id(r) not in gone]
    for j, req in enumerate(published):
        if j not in moved:
            req._dpm_state = None


def _send(sched, st, h, mid, req, peer, tp):
    """Plan time, source rank: the v0.5 request exchange. Returns (chunks, accepted, held): held = taken out of the queue."""
    cfg = get_dp_land_move()
    cpu = tp.cpu_group
    alive = req is not None and not req.finished() and any(r is req for r in sched.waiting_queue)
    if not alive:
        send_obj({"alive": False}, lambda t: dist.send(t, peer, group=cpu))
        return 1, False, False
    from sglang.srt.speculative.dflash_draft_ring import get_draft_kv_ring

    idx = G._indices(sched, req)
    fwd = G._forward_stream(sched)
    fwd.wait_stream(torch.cuda.current_stream())  # indices were computed on the schedule stream
    digest = None
    with torch.cuda.stream(fwd):
        ring = get_draft_kv_ring()
        if ring is not None:
            ring.flush_unstage()  # the request's draft rows into its ring block before a gather reads them
        if cfg.verify_at(mid):
            digest = G._digest(st, idx)
    counts = {k: int(v.numel()) for k, v in idx.items()}
    send_obj(
        {"alive": True, "recv": req._dpm_recv, "delta": landed_delta(req), "counts": counts, "rid": req.rid, "digest": digest},
        lambda t: dist.send(t, peer, group=cpu),
    )
    ack = torch.zeros(1, dtype=torch.int64)
    dist.recv(ack, peer, group=cpu)
    h.out_reqs[mid] = req  # held (not decoded) until the table decides; every rank of this group holds it alike
    if int(ack.item()) != 1:
        return 1, False, True
    sel = [idx[k] for k in st.kinds]
    chunks = chunk_segments([len(i) for i in sel], [v.shape[1] for v in st.views], cfg.stage_bytes)
    h.tr.set_out(mid, sel, chunks)
    h.stats["bytes"] += sum(len(i) * v.shape[1] for i, v in zip(sel, st.views))
    return len(chunks), True, True


def _recv(sched, st, h, mid, peer, tp):
    """Plan time, destination rank: rebuild, check capacity, preallocate (v0.5 intake). Returns (chunks, accepted)."""
    cfg = get_dp_land_move()
    cpu = tp.cpu_group
    msg = recv_obj(lambda t: dist.recv(t, peer, group=cpu))
    if not msg.get("alive"):
        return 1, False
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
        ok = G._free_rows(pq) > 0 and pq._allocatable_token_budgets() >= need
    idx = None
    if ok:
        pq._pre_alloc(req)
        idx = G._indices(sched, req)
        got = {k: int(v.numel()) for k, v in idx.items()}
        if got != msg["counts"]:
            logger.error("DP landing move h: index counts differ for %s: %s vs %s", req.rid, msg["counts"], got)
            from sglang.srt.mem_cache.common import release_kv_cache

            release_kv_cache(req, sched.tree_cache, checkpoint=False)
            ok = False
    dist.send(torch.tensor([1 if ok else 0], dtype=torch.int64), peer, group=cpu)
    if not ok:
        return 1, False
    sel = [idx[k] for k in st.kinds]
    chunks = chunk_segments([len(i) for i in sel], [v.shape[1] for v in st.views], cfg.stage_bytes)
    h.tr.set_in(mid, sel, chunks)
    h.in_reqs[mid] = (req, msg, idx)
    return len(chunks), True


def _events(sched, st, h) -> None:
    from sglang.srt.mem_cache.common import release_kv_cache

    for kind, mid in h.eng.take_events():
        if kind == "release":  # committed: every destination rank holds every byte; our gathers completed before READY
            req = h.out_reqs.pop(mid, None)
            if req is None:
                raise RuntimeError(f"SGLANG_DP_LAND_MOVE engine h: release of move {mid} with no held request")
            release_kv_cache(req, sched.tree_cache, checkpoint=False)
            req._dpm_recv = None
            h.stats["out"] += 1
        elif kind == "keep":  # aborted: the request stays here
            req = h.out_reqs.pop(mid, None)
            if req is not None:
                req._dpm_state = None
                sched.waiting_queue.append(req)
                h.stats["kept"] += 1
        elif kind == "admit":
            _admit(sched, st, h, mid)
        elif kind == "free":  # aborted, and every destination rank's scatters for it have completed
            x = h.in_reqs.pop(mid, None)
            if x is not None:
                release_kv_cache(x[0], sched.tree_cache, checkpoint=False)
                h.stats["freed"] += 1
        h.tr.drop(mid)


def _admit(sched, st, h, mid) -> None:
    req, msg, idx = h.in_reqs.pop(mid)
    ev = h.tr.last_in.get(mid)
    if ev is not None:  # complete already (the host saw it); states the order to CUDA for the forward and schedule streams
        G._forward_stream(sched).wait_event(ev)
        torch.cuda.current_stream().wait_event(ev)
    G.land_moved_state(sched, idx)  # KFW-A: the moved conv taps into this rank's window (after the scatters, before admit)
    if get_dp_land_move().verify and G.kfw_window_ok(sched, idx) is False:
        h.stats["mismatches"] += 1
        logger.error("DP landing move h VERIFY MISMATCH rid=%s kfw window", req.rid)
    if get_dp_land_move().verify and msg.get("digest") is not None:
        got = G._digest(st, idx)
        h.stats["verified"] += 1
        if got != msg["digest"]:
            h.stats["mismatches"] += 1
            logger.error("DP landing move h VERIFY MISMATCH rid=%s src=%#x dst=%#x", req.rid, int(msg["digest"]), got)
    from sglang.srt.speculative.dflash_draft_ring import get_draft_kv_ring

    ring = get_draft_kv_ring()
    if ring is not None:
        ring._floor_host.pop(int(req.kv.req_pool_idx), None)
    apply_landed_delta(req, msg["delta"], torch.device(f"cuda:{torch.cuda.current_device()}"))
    sched.batch_result_processor._maybe_update_reasoning_tokens(req, req.output_ids[-1])
    req.time_stats.set_wait_queue_entry_time()
    req._dpm_state = None
    sched.waiting_queue.append(req)
    h.stats["in"] += 1
    if get_dp_land_move().force_tag:  # DBREAL (test only): which rids moved, for read_dbreal.py
        logger.info("DP landing move h: admitted mid=%d rid=%s", mid, req.rid)
