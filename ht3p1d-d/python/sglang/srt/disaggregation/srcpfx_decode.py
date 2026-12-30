"""SGLANG_PD_SRC_PREFIX=1 on a decode rank: the request's cached prefix is read here, just in time.

A readiness notice can carry a SRCPFX frame (K_read of the P's bound plan; where each block is, Atrium asks the
directory at the trigger). Every rank of the group agrees on one K_read per request at readiness (the MIN, folded
into the handshake's poll all-reduce: no collective of its own). Then:

- prealloc takes only the tail: [0, K_lend) mapped from Atrium's lent pages, [K_lend, K_read) left a gap (HiCache's
  ``total_prefix_len``), [K_read, L) allocated and sent by the P (``decode_prefix_len = K_read``);
- the trigger (the P's stages 0..n-2 landed: the mamba-state-last point) takes the prefix pages and the KDA state
  slot together or neither, starts Atrium's reads (``atrium.adapters.sglang.decode.srcpfx_start``) and sends the
  state destinations;
- the gate folds each rank's read verdict into the transfer poll before its all-reduce: a read in flight holds the
  request on every rank (SRCPFX_DRAIN), a failed read (once the P's tail has landed too) sends it to be computed
  again (SRCPFX_FAILED: rebootstrap, the P sends the whole prompt), so pages a read may write into go back only once
  every READ of it ended, on every rank at the same pass.

Prealloc admits a tail only if, once every running request ended, the free pages still hold the largest prefix of
any request in transfer (banker's rule: ``tail_fits``), and admits nothing while a triggered prefix waits for pages.
Everything here is off (``SrcPfx.make`` returns None) unless SGLANG_PD_SRC_PREFIX=1, SGLANG_PD_MAMBA_STATE_LAST=1,
no decode PP, and Atrium's reader is attached (ATRIUM_SGL_SRC_PREFIX=1)."""

import hashlib
import logging
import time
from array import array
from typing import List, Optional

logger = logging.getLogger(__name__)

SRCPFX_NONE, SRCPFX_TAIL, SRCPFX_WANT, SRCPFX_READ = 0, 1, 2, 3
# Wire order for the int32 MIN. DRAIN on the wire means the tail or metadata is missing.
_READ_PENDING, _TRANSFER_FAILED, SRCPFX_DRAIN, SRCPFX_FAILED = -4, -3, -2, -1
_FAILED, _SUCCESS = 0, 4  # KVPoll.Failed, KVPoll.Success
_TAU_EMA = 0.1


def tail_fits(
    pool_pages: int,
    held_pages: int,
    lent_pages: int,
    tail_pages: int,
    prefix_pages: int,
    max_prefix_pages: int,
) -> bool:
    """Banker's condition (Atrium ``srcpfx.tail_fits``): pages held by requests in transfer, the at-rest pages lent
    to them (each once), the new tail, and the largest prefix still to be taken fit in the pool."""
    return (
        held_pages + lent_pages + tail_pages + max(prefix_pages, max_prefix_pages)
        <= pool_pages
    )


def retry_room(room: int, rid: str) -> int:
    """The room of a request's recompute: the same on every rank of the group (a hash of the old room and the rid, no
    random draw), never the old room, in the 63 bits rooms use."""
    h = hashlib.blake2b(f"{int(room)}:{rid}:srcpfx".encode(), digest_size=8).digest()
    new = int.from_bytes(h, "little") & ((1 << 63) - 1)
    return new if new != int(room) else new ^ 1


def gate_value(state: int, verdict: Optional[str], poll: int) -> int:
    """Local vote after the metadata gate. Transfer failure needs the ACK path even if another tail never lands."""
    if state != SRCPFX_READ:
        return poll
    if verdict is None or verdict == "pending":
        return _READ_PENDING
    if poll == _FAILED:
        return _TRANSFER_FAILED
    if poll != _SUCCESS:
        return SRCPFX_DRAIN
    return poll if verdict == "ok" else SRCPFX_FAILED


class SrcPfx:
    @classmethod
    def make(cls, scheduler, mamba_state_last: bool, pp_size: int) -> "Optional[SrcPfx]":
        from sglang.srt.environ import envs

        if not envs.SGLANG_PD_SRC_PREFIX.get():
            return None
        if not mamba_state_last or pp_size > 1:
            logger.warning(
                "SGLANG_PD_SRC_PREFIX needs SGLANG_PD_MAMBA_STATE_LAST=1 and no decode PP: off"
            )
            return None
        return cls(scheduler)

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self._api = False  # resolved at first use: the keeper attaches after the queues exist
        self.tau_s = 0.0

    @property
    def api(self):
        if self._api is False:
            k = getattr(self.scheduler, "_atrium_keeper", None)
            if k is None:
                return None
            if getattr(k.rank, "srcpfx_reader", None) is None:
                self._api = None
                logger.warning("SGLANG_PD_SRC_PREFIX: no Atrium reader (ATRIUM_SGL_SRC_PREFIX): off")
            else:
                from atrium.adapters.sglang import decode as atrium_decode

                self._api = atrium_decode
        return self._api

    # -- readiness
    def handshake_polls(self, queue, group, kv_manager, page_size: int) -> List[int]:
        """``poll_and_all_reduce`` of the handshake, with each request's K_read candidate in the same all-reduce;
        K_read is fixed (``srcpfx_k``) on every rank at the pass the request turns ready."""
        from sglang.srt.disaggregation.utils import (
            _all_reduce_polls,
            _poll_with_failure_injection,
        )

        # (polled first: a frame is stored before its status, so a rank that saw it ready has its frame)
        polls = _poll_with_failure_injection([dr.kv_receiver for dr in queue])
        frames = kv_manager.srcpfx_frames
        api = self.api
        for dr in queue:
            if dr.srcpfx_frame is None and frames:
                f = frames.pop(dr.req.bootstrap_room, None)
                if f is not None:
                    dr.srcpfx_frame = f
                    dr.srcpfx_t_notice = time.monotonic()
                    if api is not None and not dr.is_rebootstrap:
                        dr.srcpfx_cand = api.srcpfx_candidate(f, page_size)
        n = len(queue)
        out = _all_reduce_polls(polls + [dr.srcpfx_cand for dr in queue], group)
        for dr, k in zip(queue, out[n:]):
            if not dr.waiting_for_input:
                dr.srcpfx_k = int(k)
                dr.req.srcpfx_k = int(k)
        return out[:n]

    # -- prealloc
    def plan(self, decode_req, k_lend: int, state_types) -> None:
        """At its prealloc: [K_lend, K_read) is read here when K_read > K_lend (else the P sends from K_lend)."""
        decode_req.srcpfx_k_lend = k_lend
        decode_req.srcpfx_k_read = 0
        if decode_req.is_rebootstrap or decode_req.srcpfx_k <= k_lend:
            return
        from sglang.srt.disaggregation.base.conn import StateType

        # (a state payload that names every page of the prompt would write the prefix's pages before they exist)
        if any(
            st in (StateType.QSA_COMPRESSED, StateType.MINIMAX_DENSE_KV, StateType.BLOCK_SCALE)
            for st in state_types
        ):
            return
        decode_req.srcpfx_k_read = decode_req.srcpfx_k

    @staticmethod
    def blocked(transfer_queue) -> bool:
        """A triggered prefix waits for pages: no prealloc takes any (it goes first)."""
        return any(dr.srcpfx_state == SRCPFX_WANT for dr in transfer_queue)

    def tail_fits(self, prealloc, decode_req, tail_tokens: int, preallocated) -> bool:
        """The new request's tail (its lent pages already taken) against every request in transfer, including the
        ones this pass preallocated. O(requests in transfer) per request that reads a prefix."""
        ps = prealloc.token_to_kv_pool_allocator.page_size
        # (less the decode reserve the trigger leaves free)
        reserve = prealloc._active_reserved_tokens(extra_reserved_reqs=1 + len(preallocated))
        pool = (prealloc.token_to_kv_pool_allocator.size - reserve) // ps
        held, max_prefix, lent = 0, 0, set()
        api = self.api
        for dr in [*prealloc.transfer_queue.queue, *preallocated]:
            kv = dr.req.kv
            if kv.req_pool_idx is None:
                continue
            held += -(-kv.kv_allocated_len // ps) - kv.cache_protected_len // ps
            if dr.srcpfx_state in (SRCPFX_TAIL, SRCPFX_WANT):
                max_prefix = max(
                    max_prefix, (dr.srcpfx_k_read - dr.srcpfx_k_lend) // ps
                )
            if dr.srcpfx_k_lend and api is not None:
                lent.update(api.srcpfx_lent_pages(dr.req))
        if decode_req.srcpfx_k_lend and api is not None:
            lent.update(api.srcpfx_lent_pages(decode_req.req))
        prefix = (decode_req.srcpfx_k_read - decode_req.srcpfx_k_lend) // ps
        return tail_fits(pool, held, len(lent), -(-tail_tokens // ps), prefix, max_prefix)

    def preallocated(self, decode_req) -> None:
        decode_req.srcpfx_state = SRCPFX_TAIL
        decode_req.srcpfx_t_alloc = time.monotonic()

    def note(self, transfer_queue) -> None:
        """Each prealloc pass: Atrium's promise of the prefixes still to be taken (the waiting ones in full)."""
        api = self.api
        if api is None:
            return
        untaken = want = 0
        for dr in transfer_queue:
            n = dr.srcpfx_k_read - dr.srcpfx_k_lend
            if dr.srcpfx_state == SRCPFX_TAIL:
                untaken += n
            elif dr.srcpfx_state == SRCPFX_WANT:
                want += n
        api.srcpfx_note(untaken, self.tau_s, want)

    # -- trigger
    def trigger(self, transfer, decode_req) -> None:
        """The P's stages 0..n-2 landed on every rank: the prefix pages and the KDA slot, both or neither. The budget
        is prealloc's own, so a prefix leaves free what a new request would: it never makes a running one retract."""
        import torch

        req = decode_req.req
        pool = transfer.scheduler.req_to_token_pool
        allocator = transfer.scheduler.token_to_kv_pool_allocator
        ps = allocator.page_size
        k_lend, k_read = decode_req.srcpfx_k_lend, decode_req.srcpfx_k_read
        need = k_read - k_lend
        budget = transfer.scheduler.disagg_decode_prealloc_queue._allocatable_token_budgets(
            retractable_tokens=sum(
                len(r.origin_input_ids) + len(r.output_ids)
                for r in transfer.scheduler.running_batch.reqs
            )
        )
        if pool.mamba_allocator.available_size() < 1 or budget < need:
            decode_req.srcpfx_state = SRCPFX_WANT
            return
        loc = allocator.alloc(need)
        if loc is None:
            decode_req.srcpfx_state = SRCPFX_WANT
            return
        pool.write((req.kv.req_pool_idx, slice(k_lend, k_read)), loc)
        req.kv.cache_protected_len = k_lend
        decode_req.srcpfx_state = SRCPFX_READ
        waited = None  # (readiness notice -> tail pages, tail pages -> these): the leg's check
        if decode_req.srcpfx_t_alloc:
            dt = time.monotonic() - decode_req.srcpfx_t_alloc
            self.tau_s += _TAU_EMA * (dt - self.tau_s) if self.tau_s else dt
            t_n = decode_req.srcpfx_t_notice
            waited = (decode_req.srcpfx_t_alloc - t_n if t_n else -1.0, dt)
        pages = (loc[::ps] // ps).to(dtype=torch.int64).cpu().numpy()
        self.api.srcpfx_start(req.rid, decode_req.srcpfx_frame, k_lend, k_read, pages, waited, req=req)
        transfer._send_state_destinations(decode_req)

    # -- gate
    def transfer_polls(self, queue, pollers, group, metadata_buffers) -> List[int]:
        from sglang.srt.disaggregation.utils import (
            _all_reduce_polls,
            _apply_metadata_gate,
            _poll_with_failure_injection,
        )

        api = self.api
        polls = _poll_with_failure_injection(pollers)
        # Time the read wait from the first raw Success, even if metadata is still missing.
        for dr, poll in zip(queue, polls):
            if poll == _SUCCESS and dr.srcpfx_state == SRCPFX_READ and dr.srcpfx_t_alloc:
                dr.srcpfx_t_alloc = 0.0
                api.srcpfx_ready(dr.req.rid)
        _apply_metadata_gate(polls, queue, metadata_buffers)
        for i, dr in enumerate(queue):
            if dr.srcpfx_state == SRCPFX_READ:
                verdict = api.srcpfx_verdict(dr.req.rid)
                polls[i] = gate_value(dr.srcpfx_state, verdict, polls[i])
            elif dr.mamba_state_pending and polls[i] != _FAILED and dr.kv_receiver.kv_landed():
                polls[i] = _SUCCESS

        out = _all_reduce_polls(polls, group)
        for i, vote in enumerate(out):
            if vote == _TRANSFER_FAILED:
                out[i] = _FAILED
            elif vote == _READ_PENDING or vote == SRCPFX_DRAIN:
                if polls[i] == SRCPFX_FAILED:
                    queue[i].srcpfx_waited_member = True
                out[i] = SRCPFX_DRAIN
        return out

    def done(self, decode_req, recompute: bool = False) -> None:
        """The request committed, failed, or goes to be computed again: its reads are over on this rank."""
        if decode_req.srcpfx_state == SRCPFX_READ:
            self.api.srcpfx_end(decode_req.req.rid, recompute)
        decode_req.srcpfx_state = SRCPFX_NONE

    def submit_recompute(self, kv_manager, decode_req) -> None:
        """The shard's first rank asks prefill to compute the request again. Only that rank has a compact prompt's ids
        (``_hold_prompt_ids``): it puts them back over the zeros. A new rid: prefill may still hold the first one."""
        if kv_manager.attn_tp_rank or kv_manager.attn_cp_rank or kv_manager.pp_rank:
            return
        req = decode_req.req
        if req.decode_compact_prompt:
            ids = array("i")
            ids.frombytes(req.decode_prompt_ids)
            assert len(ids) == len(req.origin_input_ids)
            req.origin_input_ids = array("q", ids)
            req.decode_compact_prompt = False
        payload = req.build_rebootstrap_payload()
        payload["rid"] = f"{req.rid}-r{req.bootstrap_room}"
        kv_manager.submit_prefill_recompute(decode_req.kv_receiver, payload)

    def recompute(self, transfer, decode_req) -> None:
        """Every rank: the read failed and nothing writes into its pages any more. Free them; compute it again under a
        new room (``retry_room``): a late message of the old room never reaches the retry, and the retry waits for no
        prefill rank to close the old one."""
        self.done(decode_req, recompute=True)
        req = decode_req.req
        transfer._release_request(decode_req)
        decode_req.kv_receiver.clear()
        decode_req.kv_receiver = None
        req.srcpfx_k = 0
        # Only the old room ends. Atrium deduplicates ends on the reused Req.
        api = self.api
        api.after_prepare_abort(None, req)
        req.bootstrap_room = retry_room(req.bootstrap_room, req.rid)
        setattr(req, api._ENDED, False)
        transfer.scheduler.disagg_decode_prealloc_queue.add(req, is_rebootstrap=True)
