"""Placement of decode requests over attention-DP ranks by the step work they add.

All DP ranks of a decode server step together, so the slowest rank sets the step. A rank's step work is, per running
or queued request, a read of its context's KV plus fixed per-request work (dense layers, window attention, norms).
A new request goes to the rank with the least ``context_tokens + req_cost_tokens * requests``, its own included,
among the ranks where it fits (KV pool and running cap); if it fits nowhere, to the cheapest rank.

The controller learns a rank's load from that rank's scheduler snapshots. Between snapshots each dispatch sits in an
in-flight ledger, so a burst spreads; an entry leaves the ledger once the rank reports a snapshot taken ``margin_s``
after the dispatch (by then the scheduler has received the request, so the snapshot counts it).

Enable with ``SGLANG_DP_DECODE_PLACEMENT=1`` on the decode server together with ``--load-balance-method total_tokens``.

Re-bind at landing (``SGLANG_DP_DECODE_REBIND=1`` on top, prefill_complete allocation only): a request's work starts
when its prefill completes, not when it arrives, so a rank that receives WaitingForInput while the last MLP-sync gather
shows a rank that would carry less with the request drops its receiver without an ABORT and hands the request to the
controller, which places it by those gathered loads; the new rank sends no BOOTSTRAP and sends the TransferInfo.
"""

import logging
import os
import time
from collections import deque

logger = logging.getLogger(__name__)

ENABLE_ENV = "SGLANG_DP_DECODE_PLACEMENT"
REQ_COST_ENV = "SGLANG_DP_DECODE_REQ_COST_TOKENS"
MARGIN_ENV = "SGLANG_DP_DECODE_INFLIGHT_MARGIN_S"
# Re-bind at landing: a decode rank hands a request whose KV is about to land to the DP controller when another rank
# carries less work (prefill_complete only: the KV has no rank until the decode allocates it).
REBIND_ENV = "SGLANG_DP_DECODE_REBIND"

# Fixed per-request work in context-token equivalents: 0.206 ms per request per step over a KV read of
# 0.176 ms per step per 140.5k tokens (Muse Spark DEP16 decode step model, an estimate).
DEFAULT_REQ_COST_TOKENS = 164_448
# Longer than a decode step plus the snapshot's trip, so a snapshot that drops an entry has seen its request.
DEFAULT_MARGIN_S = 0.25
# A re-bound request shows in its new rank's gathered load once its KV has landed and it runs: a few seconds at most.
DEFAULT_REBIND_HORIZON_S = 2.0


def placement_enabled() -> bool:
    return os.environ.get(ENABLE_ENV, "0") == "1"


def rebind_enabled() -> bool:
    return os.environ.get(REBIND_ENV, "0") == "1"


def gathered_loads(num_reqs, context_tokens, req_cost_tokens):
    """Each rank's step work in context tokens, from the last decode step's MLP-sync gather: its running requests
    times the fixed per-request work plus the KV its attention reads."""
    return [req_cost_tokens * n + c for n, c in zip(num_reqs, context_tokens)]


def rebind_endpoint(tokenizer_ipc_name: str) -> str:
    """The DP controller's re-bind input: DP-attention port_base + 2 (a slot native SGLang leaves unused) on the
    host of the tokenizer's port_base."""
    host, port = tokenizer_ipc_name.rsplit(":", 1)
    return f"{host}:{int(port) + 2}"


class DecodeRebind:
    """A decode rank's side of the re-bind. ``bounds`` reads the last MLP-sync gather once per preallocation pass;
    then a landing request of cost ``c`` leaves when ``floor + c <= own``, and one that stays adds ``c`` to ``own``."""

    def __init__(self, dp_rank, req_cost_tokens=DEFAULT_REQ_COST_TOKENS, send=None):
        self.dp_rank = dp_rank
        self.req_cost_tokens = req_cost_tokens
        # Sends a TokenizedGenerateReqInput to the controller; None on ranks that do not talk to it.
        self.send = send
        self.loads = None

    def bounds(self, load_rows):
        """(least gathered load, this rank's); None before the first all-decode gather."""
        if load_rows.num_reqs is None:
            return None
        self.loads = gathered_loads(load_rows.num_reqs, load_rows.context_tokens, self.req_cost_tokens)
        return min(self.loads), self.loads[self.dp_rank]

    def cost(self, req) -> int:
        return self.req_cost_tokens + len(req.origin_input_ids)

    def hand_off(self, recv_req, prefill_dp_rank):
        if self.send is None:
            return
        recv_req.disagg_rebound_from = self.dp_rank
        recv_req.disagg_rebound_loads = self.loads
        recv_req.disagg_prefill_dp_rank = prefill_dp_rank
        recv_req.wrap_pickle_fields()
        self.send(recv_req)


def connect_rebind_send(tokenizer_ipc_name: str):
    """A decode io rank's sender of hand-overs to the DP controller's re-bind input."""
    import zmq

    from sglang.srt.managers.io_struct import sock_send
    from sglang.srt.utils.network import get_zmq_socket

    socket = get_zmq_socket(zmq.Context.instance(), zmq.PUSH, rebind_endpoint(tokenizer_ipc_name), False)
    return lambda recv_req: sock_send(socket, recv_req)


def decode_rebind_from_env(dp_rank, allocation_policy, pp_size, send=None):
    """The decode rank's re-bind, or None when off."""
    if not rebind_enabled():
        return None
    if allocation_policy != "prefill_complete" or pp_size != 1 or not placement_enabled():
        # Only prefill_complete leaves the KV without a rank until it lands; only the placement controller listens;
        # decode PP stages would each decide without consensus.
        raise ValueError(f"{REBIND_ENV}=1 needs --disaggregation-decode-allocation-policy prefill_complete, decode PP1 "
                         f"and {ENABLE_ENV}=1 (got {allocation_policy}, pp {pp_size}, "
                         f"{ENABLE_ENV}={os.environ.get(ENABLE_ENV)})")
    return DecodeRebind(dp_rank, req_cost_tokens=int(_env_float(REQ_COST_ENV, DEFAULT_REQ_COST_TOKENS)), send=send)


def _env_float(name: str, default: float) -> float:
    value = float(os.environ.get(name, default))
    if not value >= 0:
        raise ValueError(f"{name}={value} must be a non-negative number")
    return value


def pick_rank(candidates, tokens, reqs, cap_tokens, cap_reqs, new_tokens, req_cost_tokens) -> int:
    """The candidate where the request fits with the least cost; ties to fewer requests, then the lower rank.

    A cap of 0 is unknown and never excludes a rank."""
    best, best_key = -1, None
    for r in candidates:
        fits = (cap_tokens[r] <= 0 or tokens[r] + new_tokens <= cap_tokens[r]) and (
            cap_reqs[r] <= 0 or reqs[r] < cap_reqs[r]
        )
        key = (not fits, tokens[r] + req_cost_tokens * reqs[r], reqs[r], r)
        if best_key is None or key < best_key:
            best, best_key = r, key
    return best


class DecodePlacementBudget:
    """Per-rank load from scheduler snapshots plus the in-flight ledger; O(ranks) per dispatch."""

    def __init__(self, num_dp_ranks, req_cost_tokens=DEFAULT_REQ_COST_TOKENS, margin_s=DEFAULT_MARGIN_S,
                 clock=time.time, rebind_horizon_s=DEFAULT_REBIND_HORIZON_S):
        n = num_dp_ranks
        self.req_cost_tokens = req_cost_tokens
        self.margin_s = margin_s
        # Wall clock: snapshot timestamps are the schedulers' time.time().
        self.clock = clock
        self.last_timestamp = [0.0] * n
        self.snap_tokens = [0] * n
        self.snap_reqs = [0] * n
        self.cap_tokens = [0] * n
        self.cap_reqs = [0] * n
        self.inflight = [deque() for _ in range(n)]
        self.inflight_tokens = [0] * n
        self.tokens = [0] * n
        self.reqs = [0] * n
        self._warned_no_context = False
        # Re-binds not yet visible in the gathered loads (the KV still moving): (time, rank, cost).
        self.rebind_horizon_s = rebind_horizon_s
        self.rebound = deque()
        self.rebound_cost = [0] * n

    def update_budget(self, loads):
        for load in loads:
            r = load.dp_rank
            if load.timestamp == self.last_timestamp[r]:
                continue
            self.last_timestamp[r] = load.timestamp
            context = getattr(load, "num_context_tokens", None)
            if context is None:
                # A scheduler without the matching load_inquirer: pool usage, which also counts held pages.
                if not self._warned_no_context:
                    self._warned_no_context = True
                    logger.warning("decode placement: rank %d reports no num_context_tokens; using num_total_tokens", r)
                context = load.num_total_tokens
            self.snap_tokens[r] = context
            self.snap_reqs[r] = load.num_running_reqs + load.num_waiting_reqs
            self.cap_tokens[r] = load.max_total_num_tokens
            self.cap_reqs[r] = load.max_running_requests
            ledger, horizon = self.inflight[r], load.timestamp - self.margin_s
            while ledger and ledger[0][0] <= horizon:
                self.inflight_tokens[r] -= ledger.popleft()[1]
            self.tokens[r] = context + self.inflight_tokens[r]
            self.reqs[r] = self.snap_reqs[r] + len(ledger)

    def record(self, rank, new_tokens):
        self.inflight[rank].append((self.clock(), new_tokens))
        self.inflight_tokens[rank] += new_tokens
        self.tokens[rank] += new_tokens
        self.reqs[rank] += 1

    def dispatch(self, candidates, new_tokens) -> int:
        rank = pick_rank(candidates, self.tokens, self.reqs, self.cap_tokens, self.cap_reqs, new_tokens,
                         self.req_cost_tokens)
        self.record(rank, new_tokens)
        return rank

    def place_rebound(self, candidates, loads, origin, new_tokens) -> int:
        """A request handed back by ``origin`` as its KV is about to land: the rank with the least gathered load
        (``loads``, from the origin's last MLP-sync gather) plus the re-binds sent to it within ``rebind_horizon_s``,
        among the ranks where it fits; the origin when no other rank would carry less after taking it."""
        now = self.clock()
        while self.rebound and self.rebound[0][0] < now - self.rebind_horizon_s:
            _, r, cost = self.rebound.popleft()
            self.rebound_cost[r] -= cost
        cost = self.req_cost_tokens + new_tokens
        best, best_key = origin, None
        for r in candidates:
            if r == origin:
                continue
            fits = self.cap_tokens[r] <= 0 or self.tokens[r] + new_tokens <= self.cap_tokens[r]
            key = (not fits, loads[r] + self.rebound_cost[r], r)
            if best_key is None or key < best_key:
                best, best_key = r, key
        if best_key is None or best_key[0] or best_key[1] + cost > loads[origin] + self.rebound_cost[origin]:
            best = origin
        self.rebound.append((now, best, cost))
        self.rebound_cost[best] += cost
        self.record(best, new_tokens)
        return best


def decode_placement_from_env(num_dp_ranks, load_balance_method, disaggregation_mode, clock=time.time):
    """The decode server's placement budget, or None when off or not a decode server."""
    if not placement_enabled() or disaggregation_mode != "decode":
        return None
    if load_balance_method != "total_tokens":
        # Only load-aware methods have the controller read snapshots (and own the multi-node snapshot collector).
        raise ValueError(f"{ENABLE_ENV}=1 needs --load-balance-method total_tokens (got {load_balance_method})")
    budget = DecodePlacementBudget(
        num_dp_ranks,
        req_cost_tokens=_env_float(REQ_COST_ENV, DEFAULT_REQ_COST_TOKENS),
        margin_s=_env_float(MARGIN_ENV, DEFAULT_MARGIN_S),
        clock=clock,
    )
    logger.info("decode placement over %d DP ranks: req_cost_tokens=%s margin_s=%s", num_dp_ranks,
                budget.req_cost_tokens, budget.margin_s)
    return budget
