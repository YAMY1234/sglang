"""Opt-in CPU diagnostic plugin; never enable for no-read TPOT timing arms.

Entry point: sglang.srt.plugins / dstore_mechanism_probe = dstore_probe:install.
Writes bounded, standard Chrome trace chunks off the scheduler thread. A clean
shutdown produces the final chunk receipt; partial streams fail the reader.
"""
import atexit
from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
import socket
import threading
import time


class Recorder:
    def __init__(self, directory, capacity=8192, interval_s=.25, start_ns=0, end_ns=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.capacity = capacity
        self.interval_s = interval_s
        self.events = deque()
        self.dropped = 0
        self.pid = os.getpid()
        self.host = socket.gethostname()
        self.stream_id = f"{self.host}.{self.pid}.{time.time_ns()}"
        self.sequence = 0
        self.stopping = False
        self.error = None
        self.start_ns, self.end_ns = start_ns, end_ns
        self.active_emit = False
        self.producer_tid = None
        self.thread = threading.Thread(target=self._write_loop, name="dstore-probe-writer", daemon=True)
        self.thread.start()

    def emit(self, name, ph, timestamp_ns, rank, args=None, duration_ns=None):
        # CPython deque append/popleft are atomic. One scheduler producer never
        # waits for the writer; a full bounded buffer records a failed capture.
        self.active_emit = True
        try:
            if self.stopping or timestamp_ns < self.start_ns or self.end_ns is not None and time.time_ns() >= self.end_ns:
                return
            if os.getpid() != self.pid:
                raise RuntimeError("probe recorder crossed a process fork; install plugin separately in scheduler worker")
            tid = threading.get_ident()
            if self.producer_tid is None:
                self.producer_tid = tid
            if self.producer_tid != tid:
                raise RuntimeError("diagnostic probe requires one scheduler producer per process")
            if len(self.events) >= self.capacity:
                self.dropped += 1
                return
            event = {"name": name, "ph": ph, "ts": timestamp_ns / 1000,
                     "pid": self.pid, "tid": tid, "args": {"rank": rank, **(args or {})}}
            if duration_ns is not None:
                event["dur"] = duration_ns / 1000
            self.events.append(event)
        finally:
            self.active_emit = False

    def _flush(self, final):
        events = []
        while True:
            try:
                events.append(self.events.popleft())
            except IndexError:
                break
        if not events and not final:
            return
        meta = {"host": self.host, "pid": self.pid, "stream_id": self.stream_id,
                "chunk_index": self.sequence, "complete": True, "final": final,
                "dropped": self.dropped, "diagnostic_only": True,
                "capture_start_ns": self.start_ns, "capture_end_ns": self.end_ns}
        target = self.directory / f"trace.{self.stream_id}.{self.sequence:06d}.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps({"traceEvents": events, "dstore_probe": meta}, allow_nan=False) + "\n")
        temporary.replace(target)
        self.sequence += 1

    def _write_loop(self):
        try:
            while not self.stopping:
                if self.end_ns is not None and time.time_ns() >= self.end_ns:
                    self.stopping = True
                    break
                self._flush(False)
                # Not the only policy; sleep is needed for this batched writer
                # without busy polling. No native speed claim; scheduler never waits.
                time.sleep(self.interval_s)
            # Not the only protocol; needed here to close after an entered emit.
            # Writer-only polling avoids a scheduler lock; no native speed claim.
            while self.active_emit:
                time.sleep(.001)
            self._flush(True)
        except Exception as exc:
            self.error = repr(exc)  # no final receipt -> reader refuses capture

    def close(self):
        self.stopping = True
        # Not the only shutdown policy; needed here to flush a final receipt.
        # Process exit only, no serving wait or claimed improvement over native.
        self.thread.join()
        if self.error:
            raise RuntimeError("diagnostic trace writer failed: " + self.error)


def native_identity(parallel):
    names = ("tp_rank", "pp_rank", "attn_dp_rank", "attn_tp_rank", "dcp_rank", "attn_dcp_rank")
    result = {name: getattr(parallel, name) for name in names}
    if any(not isinstance(v, int) or v < 0 for v in result.values()):
        raise ValueError("probe requires initialized native parallel ranks")
    result["dp_rank"] = parallel.dp_rank  # None explicitly means no DP controller.
    result["dcp_group_ranks"] = list(parallel.dcp_group.ranks)
    if not result["dcp_group_ranks"]:
        raise ValueError("probe requires an initialized DCP group membership")
    rank = "/".join(f"{k}={v}" for k, v in result.items() if k != "dcp_group_ranks")
    return rank, result


class Probe:
    def __init__(self, recorder, parallel_provider, sample_interval_s=.1, wall_ns=time.time_ns, monotonic_ns=time.perf_counter_ns):
        self.recorder = recorder
        self.parallel_provider = parallel_provider
        self.sample_interval_ns = int(sample_interval_s * 1e9)
        self.wall_ns = wall_ns
        self.monotonic_ns = monotonic_ns
        self.last_reserved = {}

    def around_round(self, original, keeper, *args, **kwargs):
        stamp, begin = self.wall_ns(), self.monotonic_ns()
        try:
            return original(keeper, *args, **kwargs)
        finally:
            duration = self.monotonic_ns() - begin
            keeper_rank = keeper.rank.cfg.name
            rank, parallel = native_identity(self.parallel_provider())
            counters = keeper.stats.as_dict()
            self.recorder.emit("atrium.keeper.round", "X", stamp, rank,
                               {"keeper": counters, "keeper_rank": keeper_rank, "parallel": parallel}, duration)

    def after_transferred(self, result, queue, *args, **kwargs):
        if not isinstance(result, list):
            raise TypeError("fixed-S pop_transferred must return a direct List[Req]")
        if result:
            rank, parallel = native_identity(self.parallel_provider())
            self.recorder.emit("sglang.decode.landed", "C", self.wall_ns(), rank,
                               {"requests": len(result), "rids": [str(req.rid) for req in result], "parallel": parallel})
        return None  # AFTER hook leaves the native return value unchanged

    def after_process(self, result, scheduler, *args, **kwargs):
        queue = getattr(scheduler, "disagg_decode_prealloc_queue", None)
        if queue is None:
            return None
        now = self.monotonic_ns()
        previous = self.last_reserved.get(id(queue))
        if previous is not None and now - previous < self.sample_interval_ns:
            return None
        self.last_reserved[id(queue)] = now
        # Native CPU metadata only. This O(transfer-queue length) diagnostic scan
        # is excluded from normal TPOT arms; no tensor reads or GPU API calls.
        full, swa = queue.pre_allocated_token_counts()
        width = queue.token_to_kv_pool_allocator.page_size
        rank, parallel = native_identity(self.parallel_provider())
        self.recorder.emit("sglang.decode.reserved", "C", self.wall_ns(), rank, {
            "full_private_tokens": int(full), "swa_private_tokens": int(swa),
            "allocator_page_tokens": int(width), "transfer_requests": len(queue.transfer_queue.queue),
            "pending_prealloc_requests": len(queue.queue),
            "waiting_for_input_requests": sum(bool(x.waiting_for_input) for x in queue.queue),
            "parallel": parallel,
        })
        return None


def install():
    directory = os.environ.get("DSTORE_MECHANISM_PROBE_DIR")
    if not directory:
        return  # ordinary arms: plugin omitted or zero registered hooks
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.runtime_context import get_parallel

    def timestamp(name):
        value = datetime.fromisoformat(os.environ[name].replace("Z", "+00:00"))
        if value.tzinfo is None:
            raise ValueError(name + " requires an explicit UTC offset")
        return int(value.timestamp() * 1e9)

    start_ns = timestamp("DSTORE_MECHANISM_PROBE_START")
    end_ns = timestamp("DSTORE_MECHANISM_PROBE_END")
    if end_ns <= start_ns or time.time_ns() >= end_ns:
        raise ValueError("diagnostic capture needs an ordered, not-yet-ended time window")
    recorder = Recorder(directory, start_ns=start_ns, end_ns=end_ns)
    probe = Probe(recorder, get_parallel)
    atexit.register(recorder.close)
    HookRegistry.register("sglang.srt.managers.scheduler.Scheduler.process_input_requests",
                          probe.after_process, HookType.AFTER)
    HookRegistry.register("sglang.srt.disaggregation.decode.DecodeTransferQueue.pop_transferred",
                          probe.after_transferred, HookType.AFTER)
    if os.environ.get("DSTORE_MECHANISM_PROBE_KEEPER") == "1":
        HookRegistry.register("atrium.adapters.sglang.keeper.Keeper.round", probe.around_round, HookType.AROUND)
