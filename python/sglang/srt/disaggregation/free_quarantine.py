"""SGLANG_Q38_FREE_QUARANTINE=1 (PD decode, overlap): a request row, KV page or Mamba state slot freed while a decode
forward is in flight goes back to its pool only when that forward is done, so nothing the forward still reads or writes
(draft extend, the side-stream Mamba commit) can be handed to a new request. The admission fence then has nothing left
to protect but the deferred relay flush, which runs on the forward stream instead."""

import logging
import os
from collections import deque

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_Q38_FREE_QUARANTINE") == "1"


class FreeQuarantine:
    """A free issued after launch L is held until the event recorded after launch L + 1 has completed: forward L + 1 is
    stream-ordered after every part of forward L, including side-stream work that joins the forward stream before the
    next forward. Host-only: drain() polls events (cudaEventQuery), never synchronizes."""

    def __init__(self, new_event, device_sync=None):
        self._new_event = new_event  # stream -> event with query()
        self._device_sync = device_sync
        self.launches = 0
        self.done = 0  # highest launch whose event has completed
        self.synced = -1  # launches at the last device sync
        self._events = deque()  # (launch, event)
        self._held = deque()  # (release once done >= this launch, fn, args)
        self.held_total = 0

    def on_launch(self, stream) -> None:
        self.launches += 1
        self._events.append((self.launches, self._new_event(stream)))

    def defer(self, fn, *args):
        if self.launches == 0:
            return fn(*args)
        self._held.append((self.launches + 1, fn, args))
        self.held_total += 1
        if self.held_total % 5000 == 0:
            logger.info("free quarantine: %d frees held so far, %d pending", self.held_total, len(self._held))

    def drain(self) -> int:
        while self._events and self._events[0][1].query():
            self.done = self._events.popleft()[0]
        if self._held and self._held[-1][0] > self.done == self.launches and self._device_sync is not None:
            # Every launched forward has ended on the forward stream, but frees after the last launch wait for a
            # launch that may not come (idle): one device sync covers its side-stream work. The GPU is idle here.
            if self._held[-1][0] - 1 > self.synced:
                self._device_sync()
                self.synced = self.launches
        n = 0
        while self._held and (self._held[0][0] <= self.done or self._held[0][0] - 1 <= self.synced):
            _, fn, args = self._held.popleft()
            fn(*args)
            n += 1
        return n

    def pending(self) -> int:
        return len(self._held)


def _cuda_event(stream):
    import torch

    ev = torch.cuda.Event()
    ev.record(stream)
    return ev


def _cuda_sync():
    import torch

    torch.cuda.synchronize()


def install(
    req_to_token_pool, token_to_kv_pool_allocator, new_event=_cuda_event, device_sync=_cuda_sync
) -> FreeQuarantine:
    """Route the three pools' frees through one quarantine (instance attributes; the classes are untouched)."""
    q = FreeQuarantine(new_event, device_sync)
    rp = req_to_token_pool
    if hasattr(rp, "free_rows"):
        orig_rows = rp.free_rows
        rp.free_rows = lambda rows: q.defer(orig_rows, list(rows))
    else:  # DecodeReqToTokenPool: free(req) appends to free_slots itself

        def free(req):
            assert req.kv.holds_kv, "request must have req_pool_idx"
            q.defer(lambda idx: rp.free_slots.append(idx), req.kv.req_pool_idx)
            req.kv.req_pool_idx = None

        rp.free = free
    hooked = ["rows"]
    for name, pool in (("kv", token_to_kv_pool_allocator), ("state", getattr(token_to_kv_pool_allocator, "state_slots", None))):
        if pool is not None and hasattr(pool, "free"):
            orig = pool.free
            pool.free = lambda idx, _orig=orig: q.defer(_orig, idx)
            hooked.append(name)
    logger.info("free quarantine on: %s frees held until their forward is done", "/".join(hooked))
    return q
