"""Local prompt admission on the existing attention-TP bootstrap poll."""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass
from weakref import WeakSet

import msgpack
import zmq
from atrium.adapters.sglang.shortturn import candidates


class RankHints:
    """Controller-side hints never grant access to KV."""

    def __init__(self, socket):
        self.socket = socket
        self.tips = {}
        self.busy = set()

    def choose(self, ids, salt, active):
        while True:
            try:
                packet = self.socket.recv(zmq.NOBLOCK)
            except zmq.Again:
                break
            rank, action, number, key = msgpack.unpackb(packet, use_list=False)
            if action == "busy":
                if number:
                    self.busy.add(rank)
                else:
                    self.busy.discard(rank)
            elif action == "add":
                self.tips.setdefault(key, {})[rank] = number
            elif self.tips.get(key, {}).get(rank) == number:
                del self.tips[key][rank]
                if not self.tips[key]:
                    del self.tips[key]
        for key in candidates(ids, salt):
            owners = self.tips.get(key)
            if owners:
                if len(owners) == 1 and len(ids) - key[1] >= 512:
                    rank = next(iter(owners))
                    if rank in active and rank not in self.busy:
                        return rank
                break
        return None


class HintWriter:
    """The rank's pool thread owns this socket, including its creation."""

    def __init__(self, endpoint, rank):
        self.endpoint = endpoint
        self.rank = rank
        self.socket = None

    def __call__(self, action, number, key=None):
        if self.socket is None:
            self.socket = zmq.Context.instance().socket(zmq.PUSH)
            self.socket.setsockopt(zmq.IPV6, 1)
            self.socket.connect(self.endpoint)
        try:
            self.socket.send(
                msgpack.packb((self.rank, action, number, key)), zmq.NOBLOCK
            )
        except zmq.Again:
            pass


@dataclass(eq=False)
class Loan:
    req: object
    cached: int
    fa_pages: object
    window_pages: object
    slot: int
    generation: int
    window: int
    retired: int
    cancelled: bool = False


class Admission:
    def __init__(self, queue, keeper):
        from sglang.srt.managers.scheduler_components.request_list import (
            IndexedReqList,
            ListKind,
        )

        self.queue = queue
        self.keeper = keeper
        self.pending = IndexedReqList(ListKind.PD_LOCAL, abort=self.disconnect)
        self.checked = WeakSet()
        self.busy = None
        self.decision = None
        self.loan = None

    def disconnect(self, msg):
        if self.loan is not None and msg.matches(self.loan.req.rid):
            # GRAPH drains submitted rows before calling abort.
            self.loan.cancelled = True

    def has_room(self):
        q = self.queue
        rows = q.req_to_token_pool
        last = q.scheduler.last_batch
        prebuilt = len(last.reqs) if last and last.forward_mode.is_prebuilt() else 0
        return (
            q._active_req_count() + prebuilt
            < min(96, rows.size, q.scheduler.max_running_requests)
            and rows.available_size() > 0
            and rows.free_slots[0] < len(q.draft_kv_ring.min_pos)
        )

    def refresh_hint(self):
        busy = self.loan is not None or not self.has_room()
        if busy != self.busy:
            self.keeper.hint("busy", busy)
            self.busy = busy

    def candidate(self, dr):
        req = dr.req
        if (
            self.loan is not None
            or dr.waiting_for_input
            or dr.is_rebootstrap
            or req.is_retracted
            or req.to_finish is not None
            or req.finished()
            or req.bootstrap_host is None
            or req.bootstrap_room is None
            or req.return_logprob
            or req.return_sampling_mask
            or req.return_hidden_states
            or req.return_routed_experts
            or req.session is not None
            or req.lora_id is not None
            or req.input_embeds is not None
            or req.multimodal_inputs is not None
            or isinstance(req.grammar, Future)
            or (req.grammar_key is not None and req.grammar is None)
            or req.sampling_params.max_new_tokens < 1
        ):
            return None
        e = self.keeper.match(req)
        if e is None:
            return None
        q = self.queue
        rows = q.req_to_token_pool
        n = len(req.origin_input_ids)
        if n > rows.row_width or not self.has_room():
            return None
        cached = len(e.ids)
        padded = (n - cached + 63) // 64 * 64
        full, windows = q._window_aware_allocatable_token_budgets()
        required = q._required_admission_tokens(req, padded, cached, 0)
        if (
            full < required
            or windows[self.keeper.pool.window] < padded + q.num_reserved_decode_tokens
        ):
            return None
        return e

    def bind(self, req, e):
        q, k = self.queue, self.keeper
        pool = k.pool
        n, cached = len(req.origin_input_ids), len(e.ids)
        k.borrow(e)
        (row,) = q._storage().acquire([req])
        prefix = pool.prefix_indices(e.pages)
        pool.allocator.set_full_to_swa_mapping(
            prefix[-512:], pool.prefix_indices(e.window)
        )
        suffix = q._alloc_for_decode_prealloc(
            pool.allocator,
            req=req,
            fill_len=n,
            delta_len=n - cached,
            prefix_len=cached,
            total_prefix_len=cached,
            prefix_indices=prefix,
            uses_swa_tail=False,
            window_tails={},
        )
        assert suffix is not None
        rows = q.req_to_token_pool
        rows.write((row, slice(0, cached)), prefix)
        rows.write((row, slice(cached, n)), suffix)
        req.kv.protect_prefix(cached)
        req.kv.commit_prealloc(cached)
        req.kv.set_evicted_seqlen(pool.window, cached)
        req.prefix_len = cached
        req.full_untruncated_fill_ids = req.origin_input_ids
        req.extend_end = n
        k.begin(req, e)
        self.loan = Loan(
            req,
            cached,
            e.pages,
            e.window,
            row,
            int(rows.req_generation[row]),
            e.number,
            cached,
        )
        self.refresh_hint()
        return self.loan

    def current(self, loan):
        if self.loan is not loan:
            return False
        if (
            loan.req.kv.req_pool_idx != loan.slot
            or int(self.queue.req_to_token_pool.req_generation[loan.slot])
            != loan.generation
        ):
            raise RuntimeError("live short prompt lost its request row")
        return True

    def unbind(self, loan):
        if loan.retired < loan.cached + 512:
            pool = self.keeper.pool
            pool.detach_window(loan.slot, max(0, loan.cached - 512), loan.cached)
            self.keeper.return_window(loan.window)

    def finish(self):
        self.loan = None
        self.refresh_hint()


_admission: Admission | None = None


def install(scheduler, keeper):
    global _admission
    q = scheduler.disagg_decode_prealloc_queue
    _admission = Admission(q, keeper)
    q.local_prompts = _admission.pending


def enable_hints(scheduler):
    a = _admission
    if a is not None and a.keeper.leader:
        a.keeper.refresh_hint = a.refresh_hint
        a.keeper.rank.hints = HintWriter(*scheduler.short_turn_hints)


def active():
    return _admission.loan


def poll(queue, *, eligible=True):
    """Replace the receiver poll in _update_handshake_waiters, before the ready gate."""
    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.disaggregation.utils import (
        _all_reduce_polls,
        _is_fake_transfer,
        _poll_with_failure_injection,
    )
    from sglang.srt.managers.scheduler_components.request_list import move

    a = _admission
    items = list(queue.queue.items())
    polls = _poll_with_failure_injection([dr.kv_receiver for dr in items])
    choice = None
    if eligible and a is not None:
        for i, (dr, status) in enumerate(zip(items, polls)):
            if (
                dr.req not in a.checked
                and not dr.awaiting_prefill_dp_rank
                and status in (KVPoll.Bootstrapping, KVPoll.WaitingForInput)
                and not _is_fake_transfer(dr.req)
            ):
                a.checked.add(dr.req)
                if choice is None:
                    e = a.candidate(dr)
                    if e is not None:
                        choice = i, e

    # MIN(x) == -MIN(-x) proves agreement. Split the unsigned room for int32 Gloo.
    vote = (0,) * 8
    if choice is not None:
        i, e = choice
        req = items[i].req
        room = req.bootstrap_room
        vote = (
            i + 1,
            e.number,
            queue.req_to_token_pool.free_slots[0],
            len(e.ids),
            len(req.origin_input_ids),
            room >> 60,
            (room >> 30) & 0x3FFFFFFF,
            room & 0x3FFFFFFF,
        )
    result = _all_reduce_polls(
        polls + [v for x in vote for v in (x, -x)], queue.gloo_group
    )
    n = len(items)
    polls = result[:n]
    if result[n] and all(
        lo == -neg_hi for lo, neg_hi in zip(result[n::2], result[n + 1 :: 2])
    ):
        i, e = choice
        dr = items[i]
        a.decision = dr.req, e
        loan = offer(dr.req)
        move([dr.req], a.pending)
        dr.req.time_stats.set_bootstrap_done_time()
        if not dr.kv_receiver.send_local():
            loan.cancelled = True
        del polls[i]
    return polls


def offer(req) -> Loan | None:
    """Consume the unanimous decision once, on the scheduler thread."""
    a = _admission
    if a is None or a.decision is None or a.decision[0] is not req:
        return None
    _, endpoint = a.decision
    a.decision = None
    return a.bind(req, endpoint)


def rows_retired(loan, upto):
    a = _admission
    if not a.current(loan) or upto <= loan.retired:
        return
    assert upto <= len(loan.req.origin_input_ids)
    if upto >= loan.cached + 512:
        a.unbind(loan)
    loan.retired = upto
    loan.req.kv.commit_prealloc(upto)


def prompt_done(loan, first_token):
    """After the last write retires, commit token one and use the ordinary landing hooks."""
    a = _admission
    if not a.current(loan):
        return
    if loan.cancelled:
        abort(loan)
        return
    req = loan.req
    assert loan.retired == len(req.origin_input_ids)
    a.queue.scheduler.batch_result_processor.commit_handoff_token(req, first_token)
    req.cached_tokens = req.cached_tokens_device = loan.cached
    req.cached_tokens_host = req.cached_tokens_storage = 0
    req.already_computed = loan.retired
    a.keeper.publish(req)
    a.finish()


def abort(loan):
    """After the last in-flight reader, native abort frees just the private suffix."""
    a = _admission
    if not a.current(loan):
        return
    a.unbind(loan)
    a.keeper.cancel(loan.req)
    a.queue.scheduler.request_retirer.abort(loan.req)
    a.finish()
