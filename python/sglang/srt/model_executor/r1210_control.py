"""Forward-boundary controls for the K3.1 R1210 prefill crossover.

Like the PP F2 control, the scheduler remains the owner of forward boundaries.
Each worker stats its control once per ordinary model forward, reads only a
changed file, and freezes that setting across all layers of the forward. Write
controls with os.replace; one file is shared by the workers in a prefill group.
M1 is captured before load admission, with a transition-only drain owned by F2.
Steady-state forwards perform no GPU operation or per-layer filesystem read here.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import time
from collections import Counter
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)
H8 = "SGLANG_DSA_PREFILL_H8"
INDEXER = "SGLANG_K31_IDX_R1210"
M1 = "SGLANG_K31_M1"


@dataclass(frozen=True)
class R1210ForwardState:
    arm: str
    h8: bool
    indexer: str
    forward_id: int
    owner: R1210Control
    m1: Optional[bool] = None


def parse_control(text: str, boot_h8: bool, boot_indexer: str) -> tuple[str, bool, str]:
    """Validate one complete control; omissions restore the boot defaults."""
    obj = json.loads(text)
    if not isinstance(obj, dict) or set(obj) - {"arm", H8, INDEXER, M1, "SGLANG_PP_F2_STATE"}:
        raise ValueError("control must contain only arm and supported switch keys")
    if obj.get("SGLANG_PP_F2_STATE", "A") not in ("A", "B"):
        raise ValueError("SGLANG_PP_F2_STATE must be A or B")
    if M1 in obj and obj[M1] not in ("on", "off"):
        raise ValueError(f"{M1} must be on or off")
    arm = obj.get("arm")
    if not isinstance(arm, str) or not arm or len(arm) > 128:
        raise ValueError("arm must be a nonempty string of at most 128 characters")
    h8 = obj.get(H8, "1" if boot_h8 else "0")
    if h8 not in ("0", "1"):
        raise ValueError(f"{H8} must be the string 0 or 1")
    indexer = obj.get(INDEXER, boot_indexer)
    if not isinstance(indexer, str) or len(indexer) > 128:
        raise ValueError(f"{INDEXER} must be a string of at most 128 characters")
    return arm, h8 == "1", indexer


class R1210Control:
    def __init__(self, path: str, stage: int, boot_h8: bool, boot_indexer: str):
        self.path = path.replace("{hostname}", socket.gethostname().split(".")[0])
        self.stage = stage
        self.boot_h8, self.boot_indexer = boot_h8, boot_indexer
        self.arm, self.h8, self.indexer = "boot", boot_h8, boot_indexer
        # ModelRunner is constructed before the external linker. Resolve the
        # per-worker path now so Atrium sees the same file from its first probe.
        self.native_file = os.environ.get("ATRIUM_SGL_P_NATIVE_POST_FILE", "")
        if self.native_file:
            self.native_file = self.native_file.replace(
                "{hostname}", socket.gethostname().split(".")[0]
            ).replace("{pid}", str(os.getpid()))
            os.environ["ATRIUM_SGL_P_NATIVE_POST_FILE"] = self.native_file
            self.write_native(False)
        self.m1 = False if self.native_file else None
        self._pending = None
        self.forward_id = 0
        self.counts = Counter(forwards=0, new_tokens=0, cached_tokens=0,
                              h8_calls=0, trtllm_calls=0)
        self.indexer_calls = Counter()
        self._signature = None
        self._error = None
        self._next_stat = 0.0

    def snapshot(self, event: str, **extra) -> dict:
        return dict(event=event, utc=time.time(), arm=self.arm, h8=self.h8,
                    indexer=self.indexer, m1=self.m1, stage=self.stage, pid=os.getpid(),
                    ctl=self.path, forward_id=self.forward_id,
                    counts={**self.counts, "indexer_calls": dict(self.indexer_calls)},
                    **extra)

    def _emit(self, event: str, **extra) -> None:
        logger.info("[k31-r1210] %s", json.dumps(self.snapshot(event, **extra),
                                               separators=(",", ":")))

    def write_native(self, enabled: bool) -> None:
        if not self.native_file:
            raise RuntimeError("M1 runtime control requires ATRIUM_SGL_P_NATIVE_POST_FILE")
        tmp = f"{self.native_file}.tmp-{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as stream:
            stream.write("1\n" if enabled else "0\n")
        os.replace(tmp, self.native_file)

    def _poll(self, forward_id: int, switch=None) -> None:
        if self._pending is not None:
            arm, h8, indexer, m1, signature, mtime_ns = self._pending
            if not switch.apply_m1(m1, arm, self.write_native, self.native_file):
                return
            self._pending = None
            self._accept(arm, h8, indexer, m1, forward_id, signature, mtime_ns)
            return
        try:
            stat = os.stat(self.path)
            signature = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
            if signature == self._signature:
                return
            with open(self.path, encoding="utf-8") as stream:
                text = stream.read(16385)
            # Cache every successfully read document, including unchanged or
            # rejected settings. Pending transitions retry before this cache.
            self._signature = signature
            if len(text) > 16384:
                raise ValueError("control exceeds 16 KiB")
            arm, h8, indexer = parse_control(text, self.boot_h8, self.boot_indexer)
            obj = json.loads(text)
            m1 = obj[M1] == "on" if M1 in obj else None
            if self.m1 is not None and m1 is None:
                raise ValueError("a whole-M1 control must keep SGLANG_K31_M1 explicit")
        except (OSError, ValueError) as error:
            detail = f"{type(error).__name__}: {error}"
            if detail != self._error:
                self._emit("REJECTED", error=detail)
                self._error = detail
            return
        self._error = None
        unchanged = (arm, h8, indexer, m1) == (
            self.arm, self.h8, self.indexer, self.m1
        )
        if unchanged and (m1 is None or getattr(switch, "m1", None) is not None):
            return
        if m1 is not None:
            if switch is None:
                raise RuntimeError("M1 runtime control requires the PP F2 scheduler hook")
            if not switch.apply_m1(m1, arm, self.write_native, self.native_file):
                self._pending = (arm, h8, indexer, m1, signature, stat.st_mtime_ns)
                return
        self._accept(arm, h8, indexer, m1, forward_id, signature, stat.st_mtime_ns)

    def _accept(self, arm, h8, indexer, m1, forward_id, signature, mtime_ns):
        self._emit("END_ARM")
        self._signature = signature
        self.arm, self.h8, self.indexer, self.m1 = arm, h8, indexer, m1
        self.counts.clear()
        self.counts.update(forwards=0, new_tokens=0, cached_tokens=0,
                           h8_calls=0, trtllm_calls=0)
        self.indexer_calls.clear()
        self._next_stat = 0.0
        self.forward_id = forward_id
        self._emit("ACK", ctl_mtime_ns=mtime_ns)

    def prepare_batch(self, forward_id: int, switch) -> R1210ForwardState:
        """Freeze before prefix matching queues any load or COW for this batch."""
        self._poll(forward_id, switch)
        return R1210ForwardState(
            self.arm, self.h8, self.indexer, forward_id, self, self.m1
        )

    def begin_forward(self, batch, forward_id: int) -> R1210ForwardState:
        state = getattr(batch, "k31_r1210", None)
        if state is None:
            # ModelRunner warmup predates Scheduler/F2 and queues no external
            # loads. Keep its boot-off policy; only admission may start M1.
            if not self.native_file:
                self._poll(forward_id)
            state = R1210ForwardState(
                self.arm, self.h8, self.indexer, forward_id, self, self.m1
            )
        self.forward_id = forward_id
        batch.k31_r1210 = state
        self.counts["forwards"] += 1
        self.counts["new_tokens"] += int(batch.extend_num_tokens or 0)
        # Read only scheduler-owned CPU metadata; never synchronize a GPU tensor.
        self.counts["cached_tokens"] += sum(batch.extend_prefix_lens_cpu or ())
        return state

    def end_forward(self) -> None:
        now = time.monotonic()
        if now >= self._next_stat:
            self._next_stat = now + 10.0
            self._emit("STAT")


def r1210_h8_enabled(batch, boot_default: bool) -> bool:
    state: Optional[R1210ForwardState] = getattr(batch, "k31_r1210", None)
    return state.h8 if state is not None else boot_default


def r1210_indexer_mode(batch) -> str:
    """Future indexers use this snapshot, not a module-import-time env read."""
    state: Optional[R1210ForwardState] = getattr(batch, "k31_r1210", None)
    return state.indexer if state is not None else os.environ.get(INDEXER, "")


def record_r1210_attention(batch, h8: bool) -> None:
    state: Optional[R1210ForwardState] = getattr(batch, "k31_r1210", None)
    if state is not None:
        state.owner.counts["h8_calls" if h8 else "trtllm_calls"] += 1


def record_r1210_indexer(batch, implementation: str) -> None:
    """The indexer calls this after dispatch, naming the actual implementation."""
    state: Optional[R1210ForwardState] = getattr(batch, "k31_r1210", None)
    if state is not None:
        state.owner.indexer_calls[implementation] += 1
