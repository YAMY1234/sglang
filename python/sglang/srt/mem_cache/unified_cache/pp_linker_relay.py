"""PP agreement for the existing external linker; scheduler thread only.

Votes ride the PD transfer/release ring; ordered actions ride the request
relay. Neither path creates a message, a collective, or a scheduler wait.
Generic lookup/load/hold/re-query policy remains in UnifiedCacheLinkerWrapper.
"""
from dataclasses import dataclass


@dataclass
class PPLinkerActions:
    actions: list


class PPLinkerReport(dict):
    """Transfer outcomes retain their dict interface on the existing ring."""

    def __init__(self, outcomes, reports):
        super().__init__(outcomes)
        self.reports = reports


@dataclass
class _Request:
    req: object
    cycle: int
    phase: str = 'lookup'
    stopped: bool = False
    released: bool = False
    result: object = None
    tokens: int = 0


class PPLinkerRelay:
    def __init__(self, wrapper):
        self.w = wrapper
        self.rank, self.size = wrapper.cache.pp_rank, wrapper.cache.pp_size
        self.epoch = self.cycle = self.serial = 0
        self.entries, self.reports = {}, {}
        self.inbox, self.outbox = [], []
        self.offload_head, self.offload_results = 0, []
        self.polling = False

    def begin(self, req):
        handle = req.cache_request_handle
        entry = self.entries.get(handle)
        if entry is None or entry.phase == 'ready':
            self.cycle += 1
            self.entries[handle] = _Request(req, self.cycle)

    def release(self, handle):
        entry = self.entries.get(handle)
        if entry is not None:
            entry.released = True
            if entry.phase == 'ready':
                del self.entries[handle]

    def report(self):
        w = self.w
        # Harvest only; the tree locks are released by a shared commit action.
        self.offload_results.extend(w.take_completed_offloads(w.num_completed_offloads()))
        votes = {}
        for handle, entry in self.entries.items():
            lookup, state = w.lookups.get(handle), w.prefetches.get(handle)
            if entry.phase == 'lookup':
                done = lookup is None or lookup.future.done()
                if lookup is not None and done and entry.result is None:
                    try:
                        entry.result = lookup.future.result()
                    except Exception:
                        entry.result = []
                signature = (lookup.start, len(lookup.key), len(lookup.hashes), lookup.hashes[-1]) if lookup else None
                value = (done, signature, entry.result or [])
            elif entry.phase == 'load':
                done = state is None or state.future is None or state.future.done()
                landed = False
                try:
                    landed = bool(state and state.future and done and not state.future.cancelled()
                                  and state.future.result() is True and not state.discard)
                except Exception:
                    pass
                # A published prefix must be held on EVERY stage. Never expose
                # a partial-stage hit when one stage cannot retain its prefix.
                value = (done, landed and not entry.stopped)
            else:
                continue
            votes[handle] = (entry.cycle, entry.phase, value)
        return (self.epoch, votes, self.offload_head, list(self.offload_results),
                self.serial, max(0, w.hold_cap_tokens - w.held_tokens))

    def take_actions(self):
        actions, self.outbox = self.outbox, []
        return PPLinkerActions(actions)

    def receive_reports(self, reports):
        if self.rank == 0:
            self.reports = reports

    def _issue(self, handle, cycle, op, value):
        action = (self.epoch, self.serial + 1, handle, cycle, op, value)
        self._apply(action)

    def _apply(self, action):
        epoch, serial, handle, cycle, op, value = action
        if epoch < self.epoch:
            return
        assert epoch == self.epoch and serial == self.serial + 1, 'PP linker action order'
        self.serial = serial
        w = self.w
        if op == 'offload':
            head, successes = value
            assert head == self.offload_head
            assert len(successes) <= len(self.offload_results)
            w.commit_completed_offloads(successes)
            del self.offload_results[:len(successes)]
            self.offload_head += len(successes)
        else:
            entry = self.entries[handle]
            assert entry.cycle == cycle, 'stale PP linker request generation'
            if op == 'load':
                assert entry.phase == 'lookup'
                lookup = w.lookups.pop(handle, None)
                if value and lookup is not None:
                    w._draining_lookups = True
                    try:
                        w._start_prefetch_load(handle, lookup.key, lookup.hashes,
                            lookup.start, lookup.anchor_node_id, lookup.anchor_lock,
                            [value], lookup.timeout_s)
                    finally:
                        w._draining_lookups = False
                    entry.tokens = value * w.cache.page_size
                elif lookup is not None:
                    # Metadata-only RPCs never own private device writes.
                    lookup.future.cancel()
                    w.cache.dec_lock_ref(lookup.anchor_node_id, lookup.anchor_lock)
                entry.phase = 'load' if value else 'ready'
                if entry.phase == 'ready' and entry.released:
                    del self.entries[handle]
            elif op == 'finish':
                assert entry.phase == 'load'
                w._finish_prefetch(handle, publish=value)
                if value:
                    assert handle in w.holds, 'PP linker published without stage hold'
                entry.phase = 'ready'
                if entry.released:
                    del self.entries[handle]
            else:
                raise AssertionError(op)
        if self.rank + 1 < self.size:
            self.outbox.append(action)

    def poll(self):
        if self.polling:
            return
        self.polling = True
        try:
            if self.rank:
                actions, self.inbox = self.inbox, []
                for action in actions:
                    self._apply(action)
                return
            if len(self.reports) != self.size:
                return
            reports = dict(self.reports)
            reports[0] = self.report()
            # A vote predating an action cannot authorize another hold or
            # offload unlock. All stages acknowledge the command batch first.
            if any(r[0] != self.epoch or r[4] != self.serial for r in reports.values()):
                return
            hold_remaining = {rank: r[5] for rank, r in reports.items()}
            heads = [r[2] for r in reports.values()]
            if all(head == self.offload_head for head in heads):
                count = min(len(r[3]) for r in reports.values())
                if count:
                    successes = [all(r[3][i] for r in reports.values()) for i in range(count)]
                    self._issue(None, 0, 'offload', (self.offload_head, successes))
            for handle, entry in list(self.entries.items()):
                votes = [r[1].get(handle) for r in reports.values()]
                if any(v is None or v[:2] != (entry.cycle, entry.phase) for v in votes):
                    continue
                values = [v[2] for v in votes]
                if not all(v[0] for v in values):
                    continue
                if entry.phase == 'lookup':
                    signatures = [v[1] for v in values]
                    common = set(values[0][2])
                    for value in values[1:]:
                        common.intersection_update(value[2])
                    if all(signatures) and not entry.stopped:
                        assert all(s == signatures[0] for s in signatures), 'PP linker tree/key mismatch'
                        common = {n for n in common if 0 < n <= signatures[0][2]}
                    else:
                        common.clear()
                    self._issue(handle, entry.cycle, 'load', max(common, default=0))
                elif entry.phase == 'load':
                    publish = all(v[1] for v in values) and all(
                        room >= entry.tokens for room in hold_remaining.values())
                    if publish:
                        for rank in hold_remaining:
                            hold_remaining[rank] -= entry.tokens
                    self._issue(handle, entry.cycle, 'finish', publish)
        finally:
            self.polling = False

    def progress(self, handle, local_progress):
        entry = self.entries.get(handle)
        verdict = 2 if entry is None or entry.phase == 'ready' else 0
        if self.rank == 0 and verdict != 2 and local_progress(handle):
            verdict = 1  # PP0 alone runs the supplier's timeout/stop policy.
        verdict = self.w._pp_verdict(verdict)
        if verdict == 1:
            assert entry is not None
            entry.stopped = True
            self.w._cancel_prefetch(handle)
        return verdict != 0

    def requery(self, req, local_requery):
        decision = local_requery(req) if self.rank == 0 else False
        decision = self.w._pp_verdict(int(decision))
        if self.rank and decision:
            # Same device tree and target on every stage; fail closed on a
            # divergent tree instead of silently choosing a different batch.
            assert local_requery(req), 'PP linker re-query state mismatch'
        return bool(decision)

    def reset(self):
        # Backend reset/close must have quiesced writers before this call.
        self.epoch += 1
        self.entries.clear()
        self.reports.clear()
        self.inbox.clear()
        self.outbox.clear()
        self.offload_results.clear()
        self.offload_head = 0
