"""SGLANG_PP_F2_CTL_FILE: turn an external linker's load fence off and on in a running PP boot.

State A is the boot's: reads of a load wait for every forward launched before it
(Atrium's ATRIUM_SGL_LOAD_FENCE). State B posts them as soon as the page ids are
off the device; that is safe only while the allocators hold every freed id until
the forwards that may still touch it end (FreeHold). A -> B turns the hold on,
then the fence off once the last forward launched before the hold has ended.
B -> A turns the fence on, then the hold off once the last forward admitted
without the fence has ended. Log lines: fence2/notes/ACK-SPEC-v1.md.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import time
from collections import deque
from typing import Optional

import torch

from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

STAT_INTERVAL_S = 10.0


class F2Switch:
    def __init__(self, path: str, scheduler, check: bool = False):
        self.path = path.replace("{hostname}", socket.gethostname().split(".")[0])
        self.sched = scheduler
        self.check = check
        self.stage = get_parallel().pp_rank
        self.state = "A"
        self.want = "A"
        self.reason = "ctl"
        self.latched = False
        self.refused: Optional[str] = None
        self.bound = False
        self.core = self.fence = self.kv = self.slots = None
        self.fwd = 0
        self.passed = 0
        self.inflight = deque()  # (fwd, done event) of launches not known to have ended
        self.step = {}  # the open transition's fields
        self.t_step = 0.0
        self.tag = "-"
        self.ctl_mtime = self.req_utc = 0.0
        self.json_control = False
        self.m1 = None
        self.native_file = ""
        self._native_target = None
        self._text: Optional[str] = None
        self._refused_text: Optional[str] = None
        self._error: Optional[str] = None
        self._next_read = 0.0
        self._next_stat = 0.0
        # SGLANG_PP_F2_UAF_CHECK
        self.recs = deque()  # free and load records in call order, checked once copied
        self.last_free = ({}, {})  # page / slot id -> freed_fwd of its latest free
        self.frees = [0, 0]
        self.hz = self.loads = self.uaf = self.prot = self.dprot = self.exp = 0

    # ---- binding (the external linker is installed after the scheduler) ----
    def _bind(self) -> bool:
        if self.bound or self.refused is not None:
            return self.bound
        sched = self.sched
        linker = sched.tree_cache.linker
        if linker is None:
            return False
        kv = sched.token_to_kv_pool_allocator
        slots = sched.req_to_token_pool.mamba_allocator
        core = linker.cache_linker.core
        if type(kv) is not PagedTokenToKVPoolAllocator:
            self.refused = f"kv_allocator={type(kv).__name__}"
        elif type(slots) is not MambaSlotAllocator:
            self.refused = f"slot_allocator={type(slots).__name__}"
        elif core.fence is None:
            self.refused = "fence_at_boot=False"
        if self.refused is not None:
            self._line(f"REFUSED stage={self.stage} why={self.refused}", tail=True)
            return False
        self.kv, self.slots, self.core, self.fence = kv, slots, core, core.fence
        # The transport can consume this engine fact when deciding whether to
        # omit the load fence. It is false until the pre-hold forwards drain.
        linker.cache_linker.engine_load_fence_free_safe = False
        for h in (kv.hold, slots.hold):
            h.stream = sched.schedule_stream
            if self.check:
                h.set(watch=self._on_free)
        if self.check:
            linker.load_observer = self._on_load
        self.bound = True
        self._line(
            f"BOUND stage={self.stage} fence=on check={int(self.check)} ctl={self.path}"
        )
        return True

    def _holds(self):
        return (self.kv.hold, self.slots.hold)

    # ---- launch hooks (_pp_launch_batch); fwd = the forward's forward_ct ----
    def apply_m1(self, enabled: bool, arm: str, write_native, native_file: str) -> bool:
        """Two-admission handshake for Atrium's *next load batch* file switch.

        The first admission writes the file and keeps the complete old policy.
        Atrium's start() consumes that batch with the old poster, then flips its
        next-batch choice. Only the following admission may drain and commit the
        engine policy. No Atrium implementation method is called or replaced.
        """
        if not self._bind():
            raise RuntimeError(f"M1 cannot bind F2: {self.refused}")
        if enabled and self.latched:
            raise RuntimeError("M1 cannot enable a latched F2 switch")
        wrapper = self.sched.tree_cache.linker
        self.json_control = True
        self.native_file = native_file
        if self.m1 is None:
            # The engine initialized the file to 0 before constructing Atrium.
            if self.state != "A" or self.core.native_post:
                raise RuntimeError("M1 runtime switch must start fenced/native off")
            self.m1 = False
            wrapper._finish_at_result = False
            self.sched.req_to_token_pool._m1_cow_no_wait = False
        if enabled != bool(self.core.native_post):
            if self._native_target != enabled:
                write_native(enabled)
                self._native_target = enabled
                self._line(f"M1_PENDING stage={self.stage} m1={int(enabled)} arm={arm}")
            return False
        changed = enabled != self.m1
        if changed:
            self.fwd = self.sched.forward_ct
            self.want = "B" if enabled else "A"
            self.tag = arm
            self.ctl_mtime = self.req_utc = time.time()
            if enabled:
                for hold in self._holds():
                    hold.set(armed=True)
                self._begin("ARMING", 2, hold_on_fwd=self.fwd,
                            barrier_fwd=self.kv.hold.launch)
            # Transition-only host waits; steady-state admissions never wait.
            # Cache verdicts, leaving their rank reduction/result attribution to
            # each older batch's immutable finish-at-result snapshot.
            while self.inflight:
                fwd, event = self.inflight.popleft()
                event.synchronize()
                self.passed = fwd
            wrapper.quiesce_pending_loads()
            for hold in self._holds():
                hold.passed = max(hold.passed, self.passed)
            if not enabled:
                self._fence_on("ctl")
            self._advance()
            if self.state != self.want:
                raise RuntimeError("M1 transition did not reach its drained F2 state")
            wrapper._finish_at_result = enabled
            self.sched.req_to_token_pool._m1_cow_no_wait = enabled
            self.m1 = enabled
        self._native_target = enabled
        self.tag = arm
        self._next_stat = 0.0
        return True

    def begin_launch(self, fwd: int) -> None:
        self.fwd = fwd
        try:
            self.poll()
        except Exception as e:
            logger.exception("[k31-f2] switch failed")
            self._latch(f"error:{type(e).__name__}")
        if self.bound:
            for h in self._holds():
                h.begin_launch(fwd)

    def end_launch(self, event, fwd: int) -> None:
        if not self.bound:
            return
        for h in self._holds():
            h.end_launch(event, fwd)
        self.inflight.append((fwd, event))

    # ---- the poll ----
    def poll(self) -> None:
        if not self._bind():
            return
        now = time.monotonic()
        if self.m1 is None and now >= self._next_read:
            self._next_read = now + 1.0
            self._read()
        inflight = self.inflight
        while inflight and inflight[0][1].query():
            self.passed = inflight.popleft()[0]
        for h in self._holds():
            h.passed = max(h.passed, self.passed)
        if self.check:
            self._check()
        self._advance()
        if now >= self._next_stat:
            self._next_stat = now + STAT_INTERVAL_S
            self._stat()

    def _read(self) -> None:
        try:
            with open(self.path, errors="replace") as f:
                text = f.read().strip()
                mtime = os.fstat(f.fileno()).st_mtime
        except OSError as e:
            if str(e) != self._error:
                self._error = str(e)
                logger.warning("Ignoring %s: %s", self.path, e)
            return
        self._error = None
        if text == self._text:
            return
        self._text = text
        if text.startswith("{"):
            control = json.loads(text)
            if "SGLANG_K31_M1" in control:
                # Whole-M1 is owned by the pre-admission scheduler hook; a
                # launch-side read would split already queued load policies.
                return
            state = control.get("SGLANG_PP_F2_STATE", "A")
            tag = control.get("arm", "-")
            if state not in ("A", "B") or not isinstance(tag, str):
                raise ValueError("invalid r1210 F2 state or arm")
            self.json_control = True
            words = [state, tag]
        else:
            words = text.split()
        if not words or words[0] not in ("A", "B"):
            self._line(f"BADCTL stage={self.stage} text={text!r}", fwd=True)
            return
        self.want = words[0]
        self.tag = words[1] if len(words) > 1 else "-"
        self.ctl_mtime, self.req_utc = mtime, time.time()

    def _advance(self) -> None:
        if self.state == "ARMING" and self.passed >= self.step["barrier_fwd"]:
            self.sched.tree_cache.linker.cache_linker.engine_load_fence_free_safe = True
            self.core.fence = None
            self.state = "B"
            self.step["fence_off_fwd"] = self.fwd + 1
            self._ack()
        elif self.state == "DISARMING" and self.passed >= self.step["barrier_fwd"]:
            self._release()
            self.step["hold_off_fwd"] = self.fwd
            self._ack()
        if self.state == "A" and self.want == "B":
            if self.latched:
                if self._refused_text != self._text:
                    self._refused_text = self._text
                    self._line(f"REFUSED stage={self.stage} why=latched", tail=True)
                return
            for h in self._holds():
                h.set(armed=True)
            self.reason = "ctl"
            self._begin(
                "ARMING", 2, hold_on_fwd=self.fwd, barrier_fwd=self.kv.hold.launch
            )
            self._advance()
        elif self.state == "B" and self.want == "A":
            self._fence_on("ctl")

    def _begin(self, state: str, shown: int, **step) -> None:
        self.state = state
        self.step = step
        self.t_step = time.monotonic()
        fields = " ".join(f"{k}={v}" for k, v in list(step.items())[:shown])
        self._line(
            f"STEP S={state} stage={self.stage} {fields} ctl_mtime={self.ctl_mtime:.3f} "
            f"req_utc={self.req_utc:.3f}",
            fwd=True,
            reason=True,
        )

    def _fence_on(self, reason: str) -> None:
        self.core.fence = self.fence
        self.sched.tree_cache.linker.cache_linker.engine_load_fence_free_safe = False
        self.reason = reason
        # The forward about to launch is the last one admitted without the fence.
        self._begin("DISARMING", 1, fence_on_fwd=self.fwd + 1, barrier_fwd=self.fwd)

    def _release(self) -> None:
        kv, slots = self.kv, self.slots
        for h in self._holds():
            h.set(armed=False)
        for ids in kv.hold.drain():
            kv.staged_pages.append(ids)
            kv.num_staged_pages += ids.numel()
        taken = slots.hold.drain()
        if taken:
            slots.free_slots = torch.cat((slots.free_slots, *taken))
        self.state = "A"

    def _latch(self, reason: str) -> None:
        if not self.latched:
            self.latched = True
            self._line(f"LATCH stage={self.stage} reason={reason}", fwd=True)
        if not self.bound:
            return
        if self.state == "B":
            self._fence_on(reason)
        elif self.state == "ARMING":
            # The fence was not turned off yet: no forward was admitted without it.
            self.core.fence = self.fence
            self.sched.tree_cache.linker.cache_linker.engine_load_fence_free_safe = False
            self.reason = reason
            self._release()
            self.step = {"hold_off_fwd": self.fwd}
            self._ack()
        elif self.state == "DISARMING":
            self.reason = reason

    # ---- lines (fence2/notes/ACK-SPEC-v1.md: keep the forms and the field order) ----
    def _line(self, body: str, fwd: bool = True, tail: bool = False, reason=False):
        # One record per call: [k31-f2] <body> utc= [fwd=] [reason=] [tag=]
        text = f"[k31-f2] {body} utc={time.time():.3f}"
        if fwd:
            text += f" fwd={self.fwd}"
        if reason:
            text += f" reason={self.reason}"
        if tail or reason:
            text += f" tag={self.tag}"
        logger.info(text)

    def _counts(self) -> str:
        if not self.check:
            return "uaf=- prot=- dprot=- exp=-"
        return f"uaf={self.uaf} prot={self.prot} dprot={self.dprot} exp={self.exp}"

    def _ack(self) -> None:
        s = self.step
        barrier = s.get("barrier_fwd", "-")
        utc = time.time()
        logger.info(
            "[k31-f2] ACK S=%s stage=%d hold_on_fwd=%s fence_off_fwd=%s fence_on_fwd=%s "
            "hold_off_fwd=%s barrier_fwd=%s barrier_done=%d wait_ms=%.1f held=%d/%d %s "
            "ctl_mtime=%.3f req_utc=%.3f utc=%.3f lag_ms=%.1f fwd=%d reason=%s tag=%s",
            self.state,
            self.stage,
            s.get("hold_on_fwd", "-"),
            s.get("fence_off_fwd", "-"),
            s.get("fence_on_fwd", "-"),
            s.get("hold_off_fwd", "-"),
            barrier,
            barrier == "-" or self.passed >= barrier,
            (time.monotonic() - self.t_step) * 1e3,
            self.kv.hold.n,
            self.slots.hold.n,
            self._counts(),
            self.ctl_mtime,
            self.req_utc,
            utc,
            (utc - self.ctl_mtime) * 1e3,
            self.fwd,
            self.reason,
            self.tag,
        )

    def _stat(self) -> None:
        kv, sl = self.kv.hold, self.slots.hold
        chk = (
            f"frees={self.frees[0]}/{self.frees[1]} hz={self.hz} loads={self.loads} "
            f"{self._counts()} pend={len(self.recs)}"
            if self.check
            else "frees=- hz=- loads=- uaf=- prot=- dprot=- exp=- pend=-"
        )
        logger.info(
            "[k31-f2-stat] S=%s stage=%d utc=%.3f fwd=%d held=%d/%d rel=%d/%d "
            "urgent=%d/%d urgent_wait=%d/%d %s",
            self.state,
            self.stage,
            time.time(),
            self.fwd,
            kv.n,
            sl.n,
            kv.returned,
            sl.returned,
            kv.urgent,
            sl.urgent,
            kv.urgent_wait,
            sl.urgent_wait,
            chk,
        )

        if not self.json_control:
            return
        # Read cumulative adapter counters without changing Atrium or touching
        # the GPU. The reader joins these with r1210 ACKs by ctl/stage/pid.
        linker = self.sched.tree_cache.linker.cache_linker
        logger.info("[k31-m1] %s", json.dumps({
            "utc": time.time(), "pid": os.getpid(), "stage": self.stage,
            "ctl": self.path, "arm": self.tag, "state": self.state,
            "m1": self.m1, "finish_at_result": self.sched.tree_cache.linker._finish_at_result
            if self.m1 is not None else None,
            "cow_no_wait": self.sched.req_to_token_pool._m1_cow_no_wait
            if self.m1 is not None else None,
            "native_file": self.native_file,
            "transition": self.m1 is not None and (
                self._native_target != self.m1 or bool(self.core.native_post) != self.m1
            ),
            "failure": getattr(self.core, "failure", None),
            "safe": bool(linker.engine_load_fence_free_safe),
            "held": [kv.n, sl.n], "armed": [kv.armed, sl.armed],
            "latched": self.latched, "fwd": self.fwd,
            "native_requested": bool(getattr(self.core, "native_post", False)),
            "poster_ready": getattr(self.core, "poster", None) is not None,
            "stats": dict(self.core.stats),
            "load_stats": dict(self.core.lstats),
            "counter_stats": dict(self.core.counter.stats),
        }, separators=(",", ":")))

    # ---- the free / load check (SGLANG_PP_F2_UAF_CHECK) ----
    @staticmethod
    def _to_host(ids) -> list:
        out = []
        for t in ids:
            host = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
            host.copy_(t, non_blocking=True)
            out.append(host)
        return out

    def _copied(self):
        ev = torch.cuda.Event()
        ev.record()
        return ev

    def _on_free(self, hold, ids) -> None:
        try:
            k = 0 if hold is self.kv.hold else 1
            freed = hold.tag()
            self.frees[k] += 1
            if freed > max(hold.passed, self.passed):
                self.hz += 1
            # Held while the latest launched forward still runs (dprot, ACK-SPEC-v2).
            exposed = bool(hold.armed and freed and hold.event is not None and not hold.event.query())
            self.recs.append((k, (freed, exposed), self._to_host(ids), self._copied()))
        except Exception as e:
            logger.exception("[k31-f2] check failed")
            self._latch(f"error:{type(e).__name__}")

    def _on_load(self, transfers) -> None:
        """A load was queued: its destination ids and what had ended before it."""
        try:
            kv, sl = self.kv.hold, self.slots.hold
            ps = self.kv.page_size
            # The ids as Atrium's AtriumLinker.load reads them.
            ids = [transfers[0].device_indices[::ps] // ps]
            state = next((t for t in transfers[1:] if t.name == PoolName.MAMBA), None)
            if state is not None:
                ids.append(state.device_indices)
            free = self.core.fence is None
            passed = max(kv.passed, sl.passed, self.passed)
            waited = max(kv.waited, sl.waited)
            host = self._to_host(ids)
            self.recs.append((2, (free, passed, waited, self.fwd + 1), host, self._copied()))
            self.loads += 1
        except Exception as e:
            logger.exception("[k31-f2] check failed")
            self._latch(f"error:{type(e).__name__}")

    def _check(self) -> None:
        recs, last = self.recs, self.last_free
        while recs and recs[0][3].query():
            k, meta, host, _ = recs.popleft()
            if k < 2:
                table = last[k]
                for t in host:
                    for i in t.tolist():
                        table[i] = meta
                continue
            free, passed, waited, post = meta
            bad = []  # (kind, id, freed_fwd)
            near = delay = False
            for kind, t in zip((0, 1), host):
                table = last[kind]
                for i in t.tolist():
                    f, exposed = table.get(i, (0, False))
                    if f > passed:
                        if free and f > waited:
                            bad.append((kind, i, f))
                        else:
                            near = True
                    elif exposed:
                        delay = True
            if not free:
                self.exp += near
            elif bad:
                self.uaf += 1
                kind, i, f = bad[0]
                logger.error(
                    "[k31-f2] UNSAFE stage=%d S=B kind=%s id=%d n=%d freed_fwd=%d post_fwd=%d "
                    "passed_fwd=%d waited_fwd=%d utc=%.3f fwd=%d tag=%s",
                    self.stage,
                    ("page", "slot")[kind],
                    i,
                    len(bad),
                    f,
                    post,
                    passed,
                    waited,
                    time.time(),
                    self.fwd,
                    self.tag,
                )
                self._latch("uaf")
            elif near:
                self.prot += 1
            elif delay:
                self.dprot += 1
