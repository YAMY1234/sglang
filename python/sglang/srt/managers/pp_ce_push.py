"""Copy-engine push for PP activations (SGLANG_PP_CE_PUSH).

Each stage after the first owns an input ring of `slots` fixed-size slots in CUDA VMM memory exported to the previous
stage (FABRIC handles, so it also maps across an NVLink domain). Micro-batch `seq` goes to slot `seq % slots`:

  producer, on its push stream: wait free[slot] >= seq - slots + 1 (its own flag, written by the consumer),
      cuMemcpyDtoDAsync each tensor into the consumer's slot (copy engine), then write full[slot] = seq + 1;
  consumer, on its forward stream: wait full[slot] >= seq + 1, run the forward on views of the slot, and once
      nothing reads the slot any more write free[slot] = seq + 1 into the producer's flag array.

No kernel stays resident while a side waits (a stream wait-value occupies no SM), so the forward's cooperative
kernels never queue behind the hand-off, and neither host waits. The tensors' shapes travel with the host metadata
the stages already exchange; a message larger than a slot falls back to NCCL.

Launch credit (SGLANG_PP_LAUNCH_CREDIT): the first stage also exports one 32-bit word to the last stage, which stores
its forward count there right after each forward, in stream order. The first stage reads it on the host before it
builds a micro-batch and waits while K or more of its micro-batches have not finished on the last stage. A credit
comes back only from the last stage's forward of a micro-batch the first stage already launched, so the wait never
depends on the first stage's own later work.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
from collections import deque, namedtuple
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Host-metadata stand-in for a tensor that travels through the ring: dtype, shape and byte offset in the slot.
CESlice = namedtuple("CESlice", ["dtype", "size", "offset"])
# Metadata key carrying (slot, seq) of a ring message.
CE_KEY = "__ce__"
# Receive-side stand-in for a recv event: the forward stream waits on the slot's full flag instead.
CEWait = namedtuple("CEWait", ["slot_seq"])
_ALIGN = 256


def pack_layout(
    tensors: Sequence[Tuple[str, torch.dtype, Tuple[int, ...], int]],
) -> Tuple[List[Tuple[str, CESlice]], int]:
    """(key, dtype, shape, nbytes) in order -> (key, CESlice) with 256-byte aligned offsets, and the bytes used."""
    out, off = [], 0
    for key, dtype, shape, nbytes in tensors:
        out.append((key, CESlice(dtype, tuple(shape), off)))
        off += (nbytes + _ALIGN - 1) // _ALIGN * _ALIGN
    return out, off


def slot_of(seq: int, slots: int) -> int:
    return seq % slots


def free_target(seq: int, slots: int) -> int:
    """The free-flag value the producer waits for before writing `seq`: the slot's previous user, seq - slots,
    must have been released (it writes its own seq + 1)."""
    return seq - slots + 1


class _Drv:
    """Thin wrapper over cuda.bindings.driver stream memory operations."""

    def __init__(self) -> None:
        import cuda.bindings.driver as drv

        self.drv = drv

    def _ok(self, res, label: str):
        err = res[0] if isinstance(res, tuple) else res
        if err != self.drv.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"{label}: {err}")

    def stream_create(self) -> int:
        """A non-blocking stream outside torch's pool, so it never aliases a stream that carries other work."""
        drv = self.drv
        res = drv.cuStreamCreate(drv.CUstream_flags.CU_STREAM_NON_BLOCKING)
        self._ok(res, "cuStreamCreate")
        return int(res[1])

    def read(self, stream: int, host: int, addr: int) -> None:
        """Copy one 32-bit word of device memory to pinned host memory and wait for it."""
        drv = self.drv
        self._ok(drv.cuMemcpyDtoHAsync(host, drv.CUdeviceptr(addr), 4, drv.CUstream(stream)), "cuMemcpyDtoHAsync")
        self._ok(drv.cuStreamSynchronize(drv.CUstream(stream)), "cuStreamSynchronize")

    def wait_geq(self, stream: torch.cuda.Stream, addr: int, value: int) -> None:
        drv = self.drv
        self._ok(
            drv.cuStreamWaitValue32(
                drv.CUstream(stream.cuda_stream),
                drv.CUdeviceptr(addr),
                value,
                drv.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ,
            ),
            "cuStreamWaitValue32",
        )

    def write(self, stream: torch.cuda.Stream, addr: int, value: int) -> None:
        # Default flags fence the stream's earlier writes (the slot copies) before the flag.
        drv = self.drv
        self._ok(
            drv.cuStreamWriteValue32(
                drv.CUstream(stream.cuda_stream), drv.CUdeviceptr(addr), value, 0
            ),
            "cuStreamWriteValue32",
        )

    def signal(self, stream: torch.cuda.Stream, remote: int, scratch: int, value: int) -> None:
        """Set a peer's flag: stream memory operations cannot target memory imported from another node
        (CUDA_ERROR_INVALID_VALUE across MNNVL), so write the value locally and copy it with the copy engine,
        ordered after the stream's earlier copies."""
        self.write(stream, scratch, value)
        self.copy(stream, remote, scratch, 4)

    def copy(self, stream: torch.cuda.Stream, dst: int, src: int, nbytes: int) -> None:
        drv = self.drv
        self._ok(
            drv.cuMemcpyDtoDAsync(
                drv.CUdeviceptr(dst),
                drv.CUdeviceptr(src),
                nbytes,
                drv.CUstream(stream.cuda_stream),
            ),
            "cuMemcpyDtoDAsync",
        )


class _EventWork:
    """P2PWork-shaped handle for a push. wait() orders the caller's current stream after the push, like an NCCL
    Work, and never blocks the host: a host wait here can close a cycle with the next stage, whose slot release
    this push waits on and which only runs after this stage's next relay. The sources' memory stays safe through
    record_stream on the push stream."""

    def __init__(self, event: torch.cuda.Event) -> None:
        self.event = event

    def wait(self) -> None:
        torch.cuda.current_stream().wait_event(self.event)


class _GatedLanding:
    """Event-like end of a gated push: query() / synchronize() cover the copies the gate thread enqueues once the
    slot is free, including the time before they exist."""

    def __init__(self) -> None:
        self.enqueued = threading.Event()
        self.done: Optional[torch.cuda.Event] = None

    def set(self, done: torch.cuda.Event) -> None:
        self.done = done
        self.enqueued.set()

    def query(self) -> bool:
        return self.enqueued.is_set() and self.done.query()

    def synchronize(self) -> None:
        self.enqueued.wait()
        self.done.synchronize()


class _GatedWork:
    """Window entry of a gated push. wait() first waits on the host until the gate thread enqueued the copies (the
    consumer has freed the slot of seq - slots by then), then orders the caller's stream after them. The window
    waits a push only rounds after it was made, so the consumer needs no later relay of this stage: no cycle."""

    def __init__(self, landing: _GatedLanding) -> None:
        self.event = landing

    def wait(self) -> None:
        self.event.enqueued.wait()
        torch.cuda.current_stream().wait_event(self.event.done)


class _GateWaitTrace:
    """Host phase boundaries, published by the existing landing Event.set().

    The gate can finish most of its wait before the scheduler visits this work.
    Only the intersection with the scheduler's Event.wait is blocking time.
    """

    def __init__(self) -> None:
        self.start = self.ready = self.slot = self.enqueued = 0

    def blocking_stats(self, begin: int, end: int) -> Dict[str, float]:
        def overlap(lo: int, hi: int) -> float:
            return max(0, min(end, hi) - max(begin, lo)) / 1e6

        return {
            "wait_n": 1,
            "wait_ms": (end - begin) / 1e6,
            "queue_ms": overlap(begin, self.start),
            "ready_ms": overlap(self.start, self.ready),
            "slot_ms": overlap(self.ready, self.slot),
            "enqueue_ms": overlap(self.slot, self.enqueued),
            "wake_ms": overlap(self.enqueued, end),
        }


class _DiagnosedGatedLanding(_GatedLanding):
    def __init__(self) -> None:
        super().__init__()
        self.trace = _GateWaitTrace()

    def set(self, done: torch.cuda.Event) -> None:
        self.trace.enqueued = time.perf_counter_ns()
        super().set(done)


class _DiagnosedGateReady:
    """Observe the gate's existing ready wait without adding a wait."""

    def __init__(self, ready: Optional[torch.cuda.Event], trace: _GateWaitTrace) -> None:
        self.ready, self.trace = ready, trace

    def synchronize(self) -> None:
        self.trace.start = time.perf_counter_ns()
        if self.ready is not None:
            self.ready.synchronize()
        self.trace.ready = time.perf_counter_ns()


class _DiagnosedGatedWork(_GatedWork):
    def __init__(self, landing: _DiagnosedGatedLanding, record: Callable) -> None:
        super().__init__(landing)
        self.record = record

    def wait(self) -> None:
        begin = time.perf_counter_ns()
        self.event.enqueued.wait()
        end = time.perf_counter_ns()
        torch.cuda.current_stream().wait_event(self.event.done)
        self.record(self.event.trace.blocking_stats(begin, end))


class PushWork:
    def __init__(self, work, sources: List[torch.Tensor]) -> None:
        self.work = work
        self.payload = sources


def _alloc_exported(device_id: int, nbytes: int):
    from sglang.srt.utils.cuda_vmm_utils import (
        align_up,
        check_drv,
        get_allocation_granularity,
        make_device_allocation_prop,
        make_rw_access_desc,
    )

    import cuda.bindings.driver as drv

    prop = make_device_allocation_prop(
        device_id,
        handle_types=int(drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC),
    )
    size = align_up(nbytes, get_allocation_granularity(prop))
    handle = check_drv(drv.cuMemCreate(size, prop, 0), "cuMemCreate")
    va = int(check_drv(drv.cuMemAddressReserve(size, 0, 0, 0), "cuMemAddressReserve"))
    check_drv(drv.cuMemMap(va, size, 0, handle, 0), "cuMemMap")
    check_drv(
        drv.cuMemSetAccess(va, size, [make_rw_access_desc(device_id)], 1),
        "cuMemSetAccess",
    )
    fabric = check_drv(
        drv.cuMemExportToShareableHandle(
            handle, drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC, 0
        ),
        "cuMemExportToShareableHandle(FABRIC)",
    )
    return va, size, bytes(fabric.data)


def _import(device_id: int, fabric: bytes, size: int, peer: int) -> int:
    from sglang.srt.utils.cuda_vmm_utils import import_and_map_alloc

    return import_and_map_alloc(
        fabric, None, size, device_id, use_fabric=True, peer_rank=peer
    )


class _CEChecksum:
    """Debug only (SGLANG_DEBUG_PP_CE_CHECKSUM=N): the int64 sum of the int32 view of every tensor of the first N messages
    a stage pushes (send) or reads from its ring (recv), kept on the GPU with no host sync and written once to
    SGLANG_DEBUG_PP_CE_CHECKSUM_DIR/ck-{send,recv}-pp<rank>.json. Sender PPk and receiver PPk+1 must match message by message."""

    def __init__(self, n: int, path: str, device: str) -> None:
        self.n, self.path, self.count = n, path, 0
        self.sums = torch.zeros(n, 8, dtype=torch.int64, device=device)
        self.keys: List[Optional[List[str]]] = [None] * n

    def add(self, items: Sequence[Tuple[str, torch.Tensor]]) -> None:
        i = self.count
        if i >= self.n:
            return
        for j, (_, t) in enumerate(items):
            flat = t.reshape(-1).view(torch.uint8)
            self.sums[i, j] = (flat.view(torch.int32) if flat.numel() % 4 == 0 else flat).sum(dtype=torch.int64)
        self.keys[i] = [k for k, _ in items]
        self.count += 1
        if self.count == self.n:
            with open(self.path, "w") as f:
                json.dump({"keys": self.keys, "sums": self.sums.tolist()}, f)
            logger.info("PP CE checksum: wrote %d messages to %s", self.n, self.path)


class PPCEPush:
    """One stage's side of the ring protocol: an input ring (stage > 0) and a push target (stage < last)."""

    def __init__(
        self,
        *,
        rank: int,
        device_id: int,
        slots: int,
        slot_bytes: int,
        peer_slot_bytes: int,
        has_prev: bool,
        has_next: bool,
        credit_k: int = 0,
    ) -> None:
        self.rank = rank
        self.device_id = device_id
        self.slots = slots
        # This stage's input ring slots, and the next stage's, which bound what a push carries.
        self.slot_bytes = slot_bytes
        self.peer_slot_bytes = peer_slot_bytes
        self.has_prev = has_prev
        self.has_next = has_next
        self.drv = _Drv()
        self.stream = torch.cuda.Stream(device=device_id) if has_next else None
        # Input ring + full flags (stage > 0); free flags for the ring I push into (stage < last).
        self.ring_va = self.full_va = self.free_va = None
        self.peer_ring_va = self.peer_full_va = self.peer_free_va = None
        self._exports: Dict[str, Tuple[bytes, int]] = {}
        self.send_seq = 0
        self.recv_seq = 0
        # Since the last take_stats(): messages that did not fit the next stage's slot (sent over
        # NCCL), and the largest message.
        self.fallbacks = 0
        self.max_bytes = 0
        # (copy start, done) timing events of recent pushes: how long the copy engine runs per message.
        self._timed: deque = deque(maxlen=64)
        # Since boot, for the SGLANG_PP_CE_PUSH_LOG_INTERVAL line: messages, fallbacks, largest bytes.
        self.log_interval = envs.SGLANG_PP_CE_PUSH_LOG_INTERVAL.get()
        self.totals = [0, 0, 0]
        self._next_log = time.monotonic() + self.log_interval
        # Extra fields for that line (the scheduler sets its free-memory stats).
        self.log_extra: Optional[Callable[[], dict]] = None
        self._ck_send: Optional[_CEChecksum] = None
        self._ck_recv: Optional[_CEChecksum] = None
        self._ck_views: Dict[int, List[Tuple[str, torch.Tensor]]] = {}
        self.ring_bytes = slots * slot_bytes
        # SGLANG_PP_CE_PUSH_GATED: the gate thread enqueues a push's copies only once its forward ended and the next
        # stage freed its slot, both seen from the host. Copies queued behind any unmet wait hold the GPU's peer copy
        # path, so every other peer copy from this GPU (PD KV transfers) would wait with them.
        # 0 off, 1 the first stage, 2 every stage (releases then become in-order flag stores, see release()).
        self.gated = envs.SGLANG_PP_CE_PUSH_GATED.get()
        self._poll_stream: Optional[int] = None
        self._poll_host: Optional[torch.Tensor] = None
        self._wake_stream: Optional[torch.cuda.ExternalStream] = None
        # Gate-every-stage: the input-slot tensors this stage's last push copied out must be copied before the
        # release (an in-place residual); and the stream the last release went on, to keep releases in order.
        self._release_after: Optional[torch.cuda.Event] = None
        self._release_stream: Optional[torch.cuda.Stream] = None
        self._peer_free_view: Optional[torch.Tensor] = None
        self._gate_q: "queue.SimpleQueue" = queue.SimpleQueue()
        self._gate_lock = threading.Lock()
        self._gate_pending = 0
        self._gate_thread: Optional[threading.Thread] = None
        # Opt-in scheduler diagnostic; the ordinary gate path has no extra clock
        # reads, synchronization or locks. Counters are owned by the scheduler.
        self._gate_wait_diag = False
        self._gate_wait_stats: Dict[str, float] = {}
        # Local staging words for signal(): [0] the push stream's full flags, [1] the release's free flags.
        self._scratch = torch.zeros(64, dtype=torch.int32, device=f"cuda:{device_id}")
        # Launch credit (0: off): the first stage's word with the last stage's forward count, the last stage's view
        # of it, and the count the first stage last read.
        self.credit_k = credit_k
        self.credit_va: Optional[int] = None
        self._credit_view: Optional[torch.Tensor] = None
        self.credit_seen = 0
        self._credit_stream: Optional[int] = None
        self._credit_host: Optional[torch.Tensor] = None

    def allocate(self) -> Dict[str, Tuple[bytes, int]]:
        """Allocate and export this stage's memory; returns {name: (fabric handle, size)} for the neighbours."""
        if self.has_prev:
            self.ring_va, size, fab = _alloc_exported(self.device_id, self.ring_bytes)
            self._exports["ring"] = (fab, size)
            self.full_va, size, fab = _alloc_exported(self.device_id, 4 * self.slots)
            self._exports["full"] = (fab, size)
        if self.has_next:
            self.free_va, size, fab = _alloc_exported(self.device_id, 4 * self.slots)
            self._exports["free"] = (fab, size)
        if self.credit_k and not self.has_prev:
            self.credit_va, size, fab = _alloc_exported(self.device_id, 4)
            self._exports["credit"] = (fab, size)
            self._zero(self.credit_va, 4)
        for va in (self.full_va, self.free_va):
            if va is not None:
                self._zero(va, 4 * self.slots)
        torch.cuda.synchronize(self.device_id)
        return dict(self._exports)

    def _zero(self, va: int, nbytes: int) -> None:
        from sglang.srt.utils.cuda_vmm_utils import tensor_from_pointer

        tensor_from_pointer(va, nbytes, dtype=torch.uint8, device_id=self.device_id).zero_()

    def attach(
        self,
        *,
        next_exports: Optional[Dict[str, Tuple[bytes, int]]],
        prev_exports: Optional[Dict[str, Tuple[bytes, int]]],
        next_rank: int,
        prev_rank: int,
    ) -> None:
        if self.has_next:
            fab, size = next_exports["ring"]
            self.peer_ring_va = _import(self.device_id, fab, size, next_rank)
            fab, size = next_exports["full"]
            self.peer_full_va = _import(self.device_id, fab, size, next_rank)
        if self.has_prev:
            fab, size = prev_exports["free"]
            self.peer_free_va = _import(self.device_id, fab, size, prev_rank)
            from sglang.srt.utils.cuda_vmm_utils import tensor_from_pointer

            self._peer_free_view = tensor_from_pointer(
                self.peer_free_va, 4 * self.slots, shape=(self.slots,), dtype=torch.int32, device_id=self.device_id
            )

    def attach_credit(self, first_exports: Dict[str, Tuple[bytes, int]], first_rank: int) -> None:
        """Last stage: map the first stage's credit word."""
        from sglang.srt.utils.cuda_vmm_utils import tensor_from_pointer

        fab, size = first_exports["credit"]
        va = _import(self.device_id, fab, size, first_rank)
        self._credit_view = tensor_from_pointer(va, 4, shape=(1,), dtype=torch.int32, device_id=self.device_id)

    def credit_return(self, stream: torch.cuda.Stream, count: int) -> None:
        """Last stage, after its forward number `count` (from 1) on `stream`: a one-thread store in stream order, as
        release() does; stream memory operations cannot target memory imported from another node."""
        with torch.cuda.stream(stream):
            self._credit_view.fill_(count)

    def _credit_read(self) -> int:
        if self._credit_stream is None:
            self._credit_stream = self.drv.stream_create()
            self._credit_host = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.drv.read(self._credit_stream, self._credit_host.data_ptr(), self.credit_va)
        return int(self._credit_host[0])

    def credit_wait(self, launched: int, k: int, between: Optional[Callable[[], None]] = None) -> bool:
        """First stage, before building a micro-batch: wait on the host while `launched` - (micro-batches done on the
        last stage) >= k, calling `between` between reads. Returns whether it waited."""
        if launched - self.credit_seen < k:
            return False
        waited = False
        while True:
            self.credit_seen = self._credit_read()
            if launched - self.credit_seen < k:
                return waited
            waited = True
            if between is not None:
                between()
            time.sleep(self._GATE_POLL_S)

    # ---- producer ----

    def fits(self, tensors: Dict[str, object]) -> bool:
        ts = {k: t for k, t in tensors.items() if isinstance(t, torch.Tensor)}
        _, used = pack_layout(
            [(k, t.dtype, tuple(t.shape), t.numel() * t.element_size()) for k, t in ts.items()]
        )
        self.max_bytes = max(self.max_bytes, used)
        ok = used <= self.peer_slot_bytes and all(t.is_contiguous() for t in ts.values())
        self.fallbacks += not ok
        if self.log_interval > 0:
            self._log_totals(used, ok)
        return ok

    def _log_totals(self, used: int, ok: bool) -> None:
        t = self.totals
        t[0], t[1], t[2] = t[0] + 1, t[1] + (not ok), max(t[2], used)
        now = time.monotonic()
        if now >= self._next_log:
            self._next_log = now + self.log_interval
            logger.info(
                "PP CE push on PP%d: %d messages, fallbacks=%d since boot, largest %d MiB (next stage's slot %d MiB) %s",
                self.rank,
                t[0],
                t[1],
                -(-t[2] >> 20),
                self.peer_slot_bytes >> 20,
                json.dumps(self.log_extra() if self.log_extra is not None else {}),
            )

    def take_stats(self) -> Dict[str, float]:
        ms = []
        while self._timed and self._timed[0][1].query():
            start, done = self._timed.popleft()
            ms.append(start.elapsed_time(done))
        stats = {"fallbacks": self.fallbacks, "max_mib": -(-self.max_bytes >> 20)}
        if ms:
            stats.update(push_n=len(ms), push_ms_mean=round(sum(ms) / len(ms), 2), push_ms_max=round(max(ms), 2))
        self.fallbacks = self.max_bytes = 0
        return stats

    def _record_gate_wait(self, stats: Dict[str, float]) -> None:
        for name, value in stats.items():
            self._gate_wait_stats[name] = self._gate_wait_stats.get(name, 0) + value

    def take_gate_wait_stats(self) -> Dict[str, float]:
        """Consume scheduler Event.wait attribution since the previous call.

        Call after proxy-send commit for per-launch fields. ready_ms / slot_ms
        are scheduler blocking overlap, not the gate worker's full elapsed time.
        queue_ms remains separate: it may include an older gate item's wait.
        """
        stats, self._gate_wait_stats = self._gate_wait_stats, {}
        return stats

    @property
    def gate_wait_diag(self) -> bool:
        return self._gate_wait_diag

    @gate_wait_diag.setter
    def gate_wait_diag(self, enabled: bool) -> None:
        if enabled != self._gate_wait_diag:
            self._gate_wait_diag = enabled
            # Select once, outside the hot path. In particular, disabled push()
            # and _GatedWork.wait() retain their original implementation.
            self.push = self._push_with_gate_diag if enabled else PPCEPush.push.__get__(self)

    def push(
        self, tensors: Dict[str, torch.Tensor], ready_event: Optional[torch.cuda.Event]
    ) -> Tuple[List[Tuple[str, object]], PushWork]:
        """Enqueue the copies of one message on the push stream (gated: once its slot is free); returns its metadata
        entries (CESlice per tensor, plus CE_KEY) and a window entry that keeps the sources alive until the push
        completed."""
        others = [(k, v) for k, v in tensors.items() if not isinstance(v, torch.Tensor)]
        tensors = {k: v for k, v in tensors.items() if isinstance(v, torch.Tensor)}
        seq = self.send_seq
        self.send_seq += 1
        slot = slot_of(seq, self.slots)
        layout, _ = pack_layout(
            [(k, t.dtype, tuple(t.shape), t.numel() * t.element_size()) for k, t in tensors.items()]
        )
        meta: List[Tuple[str, object]] = list(layout) + others
        meta.append((CE_KEY, (slot, seq)))
        if self._gating():
            if self.gated >= 2 and self.has_prev:
                tensors, ready_event = self._copy_out_of_input_slot(tensors, ready_event)
            landing = _GatedLanding()
            self._gate_submit(
                lambda: landing.set(self._enqueue_push(seq, slot, layout, tensors, ready_event)),
                (slot, free_target(seq, self.slots), self._wake_event(ready_event)),
            )
            return meta, PushWork(_GatedWork(landing), list(tensors.values()))
        sources = list(tensors.values())
        done = self._enqueue_push(seq, slot, layout, tensors, ready_event)
        return meta, PushWork(_EventWork(done), sources)

    def _push_with_gate_diag(
        self, tensors: Dict[str, torch.Tensor], ready_event: Optional[torch.cuda.Event]
    ) -> Tuple[List[Tuple[str, object]], PushWork]:
        if not self._gating():
            return PPCEPush.push(self, tensors, ready_event)
        # Keep the ordinary push above untouched: instrumentation is selected
        # once when enabled and costs no extra per-push branch when disabled.
        others = [(k, v) for k, v in tensors.items() if not isinstance(v, torch.Tensor)]
        tensors = {k: v for k, v in tensors.items() if isinstance(v, torch.Tensor)}
        seq = self.send_seq
        self.send_seq += 1
        slot = slot_of(seq, self.slots)
        layout, _ = pack_layout(
            [(k, t.dtype, tuple(t.shape), t.numel() * t.element_size()) for k, t in tensors.items()]
        )
        meta: List[Tuple[str, object]] = list(layout) + others
        meta.append((CE_KEY, (slot, seq)))
        if self.gated >= 2 and self.has_prev:
            tensors, ready_event = self._copy_out_of_input_slot(tensors, ready_event)
        landing = _DiagnosedGatedLanding()

        def enqueue() -> None:
            landing.trace.slot = time.perf_counter_ns()
            landing.set(self._enqueue_push(seq, slot, layout, tensors, ready_event))

        self._gate_submit(
            enqueue,
            (slot, free_target(seq, self.slots), _DiagnosedGateReady(self._wake_event(ready_event), landing.trace)),
        )
        return meta, PushWork(
            _DiagnosedGatedWork(landing, self._record_gate_wait), list(tensors.values())
        )

    def _enqueue_push(self, seq, slot, layout, tensors, ready_event) -> torch.cuda.Event:
        with torch.cuda.stream(self.stream):
            if ready_event is not None:
                self.stream.wait_event(ready_event)
            if self._ck_send is not None:
                self._ck_send.add(list(tensors.items()))
            target = free_target(seq, self.slots)
            if target > 0:
                self.drv.wait_geq(self.stream, self.free_va + 4 * slot, target)
            start = torch.cuda.Event(enable_timing=True)
            start.record(self.stream)
            base = self.peer_ring_va + slot * self.peer_slot_bytes
            for (key, ce), t in zip(layout, tensors.values()):
                self.drv.copy(self.stream, base + ce.offset, t.data_ptr(), t.numel() * t.element_size())
            self.drv.signal(self.stream, self.peer_full_va + 4 * slot, self._scratch.data_ptr(), seq + 1)
            done = torch.cuda.Event(enable_timing=True)
            done.record(self.stream)
            self._timed.append((start, done))
            for t in tensors.values():
                t.record_stream(self.stream)
        return done

    # ---- gate (SGLANG_PP_CE_PUSH_GATED) ----

    def _gating(self) -> bool:
        # 1: only the first stage. A stage with an input ring gates only under 2, which releases that ring in program
        # order (release()): a release left behind the gated push would make the previous stage wait on this gate.
        # Once anything waits at the gate, later push-stream work goes through it too, in order.
        return self.gated >= 2 or (self.gated == 1 and not self.has_prev) or self._gate_pending > 0

    _GATE_POLL_S = 5e-4

    def _copy_out_of_input_slot(self, tensors, ready_event):
        """Gate-every-stage: the release goes right after the forward, so a pushed tensor still in this stage's
        input slot (an in-place residual) is first copied out, after the forward, on the current stream."""
        lo, hi = self.ring_va, self.ring_va + self.ring_bytes
        inside = [k for k, t in tensors.items() if lo <= t.data_ptr() < hi]
        if not inside:
            self._release_after = None
            return tensors, ready_event
        stream = torch.cuda.current_stream()
        if ready_event is not None:
            stream.wait_event(ready_event)
        tensors = {k: (t.clone() if k in inside else t) for k, t in tensors.items()}
        done = torch.cuda.Event()
        done.record(stream)
        self._release_after = done
        return tensors, done

    def _wake_event(self, ready: Optional[torch.cuda.Event]) -> Optional[torch.cuda.Event]:
        """A blocking-sync event that completes with `ready`, so the gate thread sleeps instead of polling it. The
        helper stream only waits (no copies), which holds nothing."""
        if ready is None:
            return None
        if self._wake_stream is None:
            self._wake_stream = torch.cuda.ExternalStream(self.drv.stream_create(), device=f"cuda:{self.device_id}")
        self._wake_stream.wait_event(ready)
        wake = torch.cuda.Event(blocking=True)
        wake.record(self._wake_stream)
        return wake

    def _gate_wait(self, slot: int, target: int, ready: Optional[torch.cuda.Event]) -> None:
        """Wait on the host, never with a stream wait: a GPU wait for the next stage's release depends on that
        stage's later host work, and a device-wide sync on either side (a lazy module load, cudaFree) waits for
        every queued wait, which turns that into a deadlock."""
        if ready is not None:
            ready.synchronize()
        if target <= 0:
            return
        if self._poll_stream is None:
            self._poll_stream = self.drv.stream_create()
            self._poll_host = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        host, addr = self._poll_host.data_ptr(), self.free_va + 4 * slot
        while True:
            self.drv.read(self._poll_stream, host, addr)
            if int(self._poll_host[0]) >= target:
                return
            time.sleep(self._GATE_POLL_S)

    def _gate_submit(self, fn: Callable[[], None], wait: Optional[Tuple[int, int, Optional[torch.cuda.Event]]] = None) -> None:
        with self._gate_lock:
            self._gate_pending += 1
            if self._gate_thread is None:
                self._gate_thread = threading.Thread(
                    target=self._gate_loop, name=f"pp{self.rank}-ce-gate", daemon=True
                )
                self._gate_thread.start()
        self._gate_q.put((fn, wait))

    def _gate_loop(self) -> None:
        torch.cuda.set_device(self.device_id)
        while True:
            fn, wait = self._gate_q.get()
            try:
                if wait is not None:
                    self._gate_wait(*wait)
                fn()
            except Exception:
                # Everything behind this item would wait forever: fail the process instead of hanging it.
                logger.critical("PP CE push gate thread on PP%d failed", self.rank, exc_info=True)
                os._exit(1)
            with self._gate_lock:
                self._gate_pending -= 1

    # ---- consumer ----

    def views(self, meta: Dict[str, object]) -> Tuple[Dict[str, torch.Tensor], Tuple[int, int]]:
        """Slot views for one received message's metadata (CESlice values); returns them and (slot, seq)."""
        from sglang.srt.utils.cuda_vmm_utils import tensor_from_pointer

        slot, seq = meta[CE_KEY]
        assert seq == self.recv_seq, (seq, self.recv_seq)
        self.recv_seq += 1
        base = self.ring_va + slot * self.slot_bytes
        out = {}
        for key, value in meta.items():
            if isinstance(value, CESlice):
                nbytes = torch.Size(value.size).numel() * torch.empty((), dtype=value.dtype).element_size()
                out[key] = tensor_from_pointer(
                    base + value.offset,
                    nbytes,
                    shape=tuple(value.size),
                    dtype=value.dtype,
                    device_id=self.device_id,
                )
            elif key != CE_KEY:
                out[key] = value
        if self._ck_recv is not None:
            self._ck_views[seq] = [(k, v) for k, v in out.items() if isinstance(meta[k], CESlice)]
        return out, (slot, seq)

    def wait_full(self, stream: torch.cuda.Stream, slot_seq: Tuple[int, int]) -> None:
        slot, seq = slot_seq
        self.drv.wait_geq(stream, self.full_va + 4 * slot, seq + 1)
        if self._ck_recv is not None:
            with torch.cuda.stream(stream):
                self._ck_recv.add(self._ck_views.pop(seq))

    def enable_checksum(self, rank: int) -> None:
        n = envs.SGLANG_DEBUG_PP_CE_CHECKSUM.get()
        if n <= 0:
            return
        d = envs.SGLANG_DEBUG_PP_CE_CHECKSUM_DIR.get()
        os.makedirs(d, exist_ok=True)
        if self.has_next:
            self._ck_send = _CEChecksum(n, f"{d}/ck-send-pp{rank}.json", f"cuda:{self.device_id}")
        if self.has_prev:
            self._ck_recv = _CEChecksum(n, f"{d}/ck-recv-pp{rank}.json", f"cuda:{self.device_id}")
        logger.warning("PP CE checksum (debug) on PP%d: first %d messages per side -> %s", rank, n, d)

    def release(self, stream: torch.cuda.Stream, slot_seq: Tuple[int, int]) -> None:
        slot, seq = slot_seq
        if self._release_stream is not None and stream is not self._release_stream:
            # Releases of one slot must land in order: the flag only ever grows.
            stream.wait_stream(self._release_stream)
        self._release_stream = stream
        if self.gated >= 2:
            # In program order after the forward (and the copy out of the slot), as a one-thread store: a copy-engine
            # signal queued behind the forward would hold this GPU's peer copy path until the forward ends, and a
            # release left to the gate thread would make the previous stage's GPU wait on this stage's host.
            if self._release_after is not None:
                stream.wait_event(self._release_after)
                self._release_after = None
            with torch.cuda.stream(stream):
                self._peer_free_view[slot].fill_(seq + 1)
            return
        # Its own staging word: the release can run on a different stream from the pushes.
        self.drv.signal(stream, self.peer_free_va + 4 * slot, self._scratch.data_ptr() + 128, seq + 1)


def _exchange_credit(ce: PPCEPush, *, pp_group, tag: int, exports: Dict[str, Tuple[bytes, int]]) -> bool:
    from sglang.srt.utils.cuda_vmm_utils import all_ranks_ok

    rank, last = pp_group.rank_in_group, pp_group.world_size - 1
    ok = True
    if rank == 0:
        for w in pp_group.send_object({"credit": exports["credit"]}, dst=last, async_send=True, tag=tag):
            w.work.wait()
    elif rank == last:
        got = pp_group.recv_object(src=0, tag=tag)
        try:
            ce.attach_credit(got, first_rank=0)
        except Exception as exc:
            logger.warning("PP CE push: mapping the launch credit word failed on PP%d: %s", rank, exc)
            ok = False
    return all_ranks_ok(pp_group.cpu_group, ok)


def _warm_ring_p2p(pp_group, device_id: int) -> None:
    """Create the NCCL point-to-point communicator of every ring pair (rank, rank + 1 mod size) now.
    NCCL builds a pair's communicator on its first send and both ranks must join it; with activations
    on the copy-engine ring, that first send is an output message mid-run, whose receiver can be blocked
    behind the sender's own pushes (a hang). Even ranks send first, odd ranks receive first, so no
    rank waits on a pair its peer has not reached."""
    import torch.distributed as dist

    rank, size = pp_group.rank_in_group, pp_group.world_size
    buf = torch.zeros(1, device=f"cuda:{device_id}")
    nxt, prv = pp_group.ranks[(rank + 1) % size], pp_group.ranks[(rank - 1) % size]
    send = lambda: dist.send(buf, nxt, group=pp_group.device_group)  # noqa: E731
    recv = lambda: dist.recv(buf, prv, group=pp_group.device_group)  # noqa: E731
    for op in (send, recv) if rank % 2 == 0 else (recv, send):
        op()
    torch.cuda.synchronize(device_id)


def setup_ce_push(
    *, pp_group, device_id: int, slots: int, slot_mb: Sequence[int], credit_k: int = 0
) -> Optional[PPCEPush]:
    """Collective over the PP group (every stage calls it once, before any relay receive thread starts):
    allocate, exchange FABRIC handles with both neighbours (and the credit word, first to last stage), map.
    Returns None on every stage if any stage fails, so all stages keep NCCL. slot_mb: one slot size for every
    stage's input ring, or one per stage."""
    from sglang.srt.distributed.communication_tags import P2PTag
    from sglang.srt.utils.cuda_vmm_utils import all_ranks_ok

    rank, size = pp_group.rank_in_group, pp_group.world_size
    slot_mb = list(slot_mb) * size if len(slot_mb) == 1 else list(slot_mb)
    assert len(slot_mb) == size, (slot_mb, size)
    ce = PPCEPush(
        rank=rank,
        device_id=device_id,
        slots=slots,
        slot_bytes=slot_mb[rank] << 20,
        peer_slot_bytes=slot_mb[(rank + 1) % size] << 20,
        has_prev=rank > 0,
        has_next=rank + 1 < size,
        credit_k=credit_k,
    )
    exports: Dict[str, Tuple[bytes, int]] = {}
    try:
        exports = ce.allocate()
        ok = True
    except Exception as exc:  # FABRIC unsupported here: every stage falls back together.
        logger.warning("PP CE push: allocation failed on PP%d: %s", rank, exc)
        ok = False
    if not all_ranks_ok(pp_group.cpu_group, ok):
        return None
    tag = int(P2PTag.PP_CE_PUSH_SETUP)
    works = []
    for peer in (rank - 1, rank + 1):
        if 0 <= peer < size:
            works += pp_group.send_object(exports, dst=peer, async_send=True, tag=tag)
    got = {}
    for peer in (rank - 1, rank + 1):
        if 0 <= peer < size:
            got[peer] = pp_group.recv_object(src=peer, tag=tag)
    for w in works:
        w.work.wait()
    try:
        ce.attach(
            next_exports=got.get(rank + 1),
            prev_exports=got.get(rank - 1),
            next_rank=rank + 1,
            prev_rank=rank - 1,
        )
        ok = True
    except Exception as exc:
        logger.warning("PP CE push: mapping a neighbour failed on PP%d: %s", rank, exc)
        ok = False
    if not all_ranks_ok(pp_group.cpu_group, ok):
        return None
    if credit_k:
        if not _exchange_credit(ce, pp_group=pp_group, tag=tag, exports=exports):
            return None
    _warm_ring_p2p(pp_group, device_id)
    ce.enable_checksum(rank)
    logger.info(
        "PP CE push on PP%d: %d slots x %.0f MiB input ring, copy-engine pushes to PP%s (%s MiB slots), launch credit %d",
        rank,
        slots,
        ce.slot_bytes / (1 << 20),
        rank + 1 if rank + 1 < size else "-",
        slot_mb[rank + 1] if rank + 1 < size else "-",
        credit_k,
    )
    return ce
