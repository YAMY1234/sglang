"""Keep live sessions' resume states in the tree (SGLANG_K31_RESUME_STATE_KEEP, default off).

A resume state is the KDA / Mamba state a request-end insert stores at its tip: the next turn
of the session, whose KV reaches that tip, resumes from it instead of recomputing the prefix.
With --mamba-max-states-per-path (and SGLANG_MAMBA_PATH_CAP_COUNTS_HOST) and a full host state
pool, such a state can be freed while its KV stays in the tree; the next turn then matches the
KV but is served only up to an older state.

Two parts, each switchable for leave-one-out (SGLANG_K31_RESUME_STATE_KEEP_PARTS, default "A,B"):

A (path cap): around the per-path cap walk, lock the newest registered tip on the tail's root
  path below the tail (up to SGLANG_K31_RESUME_STATE_KEEP_TIPS_PER_PATH tips), so the walk skips
  it: a device lock when its state and every Full KV node from the root to it are on device,
  else a host lock when its state is on host only. Released right after the walk.
B (host pin): when a registered tip's state gets a host copy (a write-back backup commits a
  Mamba transfer for it), or a tip is registered with its state on host only, host-lock that
  copy, so host eviction and the cap's host frees take other host states first. One pin per
  root path: pinning a tip releases the pins on its ancestors. At most
  SGLANG_K31_RESUME_STATE_KEEP_PIN_FRAC of the host Mamba slots are pinned; past that the
  oldest pin is released.

Tips are the nodes where an insert with is_request_end and a Mamba value ended. The registry
keeps the newest SGLANG_K31_RESUME_STATE_KEEP_TIPS of them in insert order. Age is counted in
registered tips, not seconds: every rank of an attention group sees the same inserts in the
same order, so all ranks take the same locks; a wall clock would differ between ranks and split
their trees.

Only TreeCore interface calls are used (collect_path_info, get_component_device_value,
component_has_host_value_only, inc_lock_ref / dec_lock_ref, inc_host_lock_ref /
dec_host_lock_ref), so the Rust core is covered. An error is counted and the step goes on as
without the word. The recording rank (PP 0, attention TP 0, attention CP 0) logs one
'K31 resume keep:' line every SGLANG_K31_RESUME_STATE_KEEP_LOG_EVERY registered tips.
"""

import json
import logging
from collections import OrderedDict
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


def _nid(x: Any) -> Optional[int]:
    if x is None or isinstance(x, int):
        return x
    v = getattr(x, "id", None)
    return v if isinstance(v, int) else None


class ResumeStateKeep:
    def __init__(
        self,
        tree_core: Any,
        mamba_ct: Any,
        *,
        part_a: bool = True,
        part_b: bool = True,
        max_tips: int = 4096,
        tips_per_path: int = 1,
        pin_frac: float = 0.5,
        host_slots: Optional[Callable[[], Optional[int]]] = None,
        log_every: int = 0,
    ):
        self.core = tree_core
        self.ct = mamba_ct
        self.part_a = part_a
        self.part_b = part_b
        self.max_tips = max(1, int(max_tips))
        self.tips_per_path = max(1, int(tips_per_path))
        self.pin_frac = float(pin_frac)
        self._host_slots = host_slots
        self._max_pins: Optional[int] = None
        self.log_every = int(log_every)
        # node id -> registration sequence number (insert order).
        self.tips: "OrderedDict[int, int]" = OrderedDict()
        # node id -> host-lock receipt (DecLockRefParams), in pin order.
        self.pins: "OrderedDict[int, Any]" = OrderedDict()
        self.seq = 0
        self.tot = {
            "tips": 0,
            "tips_dropped": 0,
            "a_walks": 0,
            "a_dev_locks": 0,
            "a_host_locks": 0,
            "a_skip_no_state": 0,
            "a_skip_path_off_device": 0,
            "b_pins": 0,
            "b_unpin_ancestor": 0,
            "b_unpin_bound": 0,
            "b_unpin_gone": 0,
            "err": 0,
        }

    # ---- helpers ------------------------------------------------------------------------

    def _err(self, where: str) -> None:
        self.tot["err"] += 1
        if self.tot["err"] <= 5:
            logger.warning("K31 resume keep: error in %s", where, exc_info=True)

    def max_pins(self) -> int:
        if self._max_pins is None:
            slots = None
            try:
                slots = self._host_slots() if self._host_slots is not None else None
            except Exception:
                self._err("host_slots")
            if not slots:
                return 0  # no host Mamba pool known yet: pin nothing
            self._max_pins = max(0, int(slots * self.pin_frac))
        return self._max_pins

    def _state_where(self, nid: int) -> str:
        if self.core.get_component_device_value(nid, self.ct) is not None:
            return "dev"
        if self.core.component_has_host_value_only(nid, self.ct):
            return "host"
        return "none"

    def _unpin(self, nid: int, why: str) -> None:
        params = self.pins.pop(nid, None)
        if params is None:
            return
        try:
            self.core.dec_host_lock_ref(nid, params)
            self.tot[why] += 1
        except Exception:
            self.tot["b_unpin_gone"] += 1
            self._err("unpin")

    def _pin(self, nid: int) -> None:
        if nid in self.pins or self.max_pins() <= 0:
            return
        res = self.core.inc_host_lock_ref(nid)
        self.pins[nid] = res.to_dec_params()
        self.tot["b_pins"] += 1
        # One pin per root path: release the pins on this tip's ancestors.
        if len(self.pins) > 1:
            (path,) = self.core.collect_path_info([nid])
            for info in path[:-1]:
                if info.node_id in self.pins:
                    self._unpin(info.node_id, "b_unpin_ancestor")
        while len(self.pins) > self.max_pins():
            old = next(iter(self.pins))
            self._unpin(old, "b_unpin_bound")

    # ---- hooks --------------------------------------------------------------------------

    def on_insert(self, params: Any, result: Any) -> None:
        """A request-end insert that stored a Mamba value registers its tip."""
        try:
            if (
                not getattr(params, "is_request_end", None)
                or getattr(params, "mamba_value", None) is None
                or result is None
            ):
                return
            nid = _nid(getattr(result, "last_device_node", None))
            if nid is None:
                return
            self.seq += 1
            if nid in self.tips:
                self.tips.move_to_end(nid)
            else:
                self.tot["tips"] += 1
            self.tips[nid] = self.seq
            while len(self.tips) > self.max_tips:
                old, _ = self.tips.popitem(last=False)
                self.tot["tips_dropped"] += 1
                if old in self.pins:
                    self._unpin(old, "b_unpin_bound")
            if self.part_b and self._state_where(nid) == "host":
                self._pin(nid)
            if self.log_every > 0 and self.seq % self.log_every == 0:
                self.log()
        except Exception:
            self._err("insert")

    def on_host_copy(self, node_id: Any, comp_xfers: Any) -> None:
        """A write-back backup committed host slots for the node (Mamba among them)."""
        if not self.part_b:
            return
        try:
            nid = _nid(node_id)
            if nid is None or nid not in self.tips or not comp_xfers:
                return
            if not comp_xfers.get(self.ct):
                return
            self._pin(nid)
        except Exception:
            self._err("host_copy")

    def before_path_cap(self, tail_node_id: Any) -> Optional[list]:
        """Lock the newest registered tip(s) below the tail; returns the locks to release."""
        if not self.part_a or not self.tips:
            return None
        locks = []
        try:
            tail = _nid(tail_node_id)
            (path,) = self.core.collect_path_info([tail])
            self.tot["a_walks"] += 1
            # dev_ok[i]: every node from the root to path[i] holds its Full KV on device.
            dev_ok, ok = [], True
            for info in path:
                ok = ok and info.full_value_len is not None
                dev_ok.append(ok)
            found = 0
            for i in range(len(path) - 2, -1, -1):
                nid = path[i].node_id
                if nid not in self.tips:
                    continue
                where = self._state_where(nid)
                if where == "none":
                    self.tot["a_skip_no_state"] += 1
                    continue
                if where == "dev":
                    if not dev_ok[i]:
                        self.tot["a_skip_path_off_device"] += 1
                        continue
                    res = self.core.inc_lock_ref(nid)
                    locks.append(("dev", nid, res.to_dec_params()))
                    self.tot["a_dev_locks"] += 1
                else:
                    res = self.core.inc_host_lock_ref(nid)
                    locks.append(("host", nid, res.to_dec_params()))
                    self.tot["a_host_locks"] += 1
                found += 1
                if found >= self.tips_per_path:
                    break
        except Exception:
            self._err("before_cap")
        return locks or None

    def after_path_cap(self, locks: Optional[list]) -> None:
        for kind, nid, params in locks or ():
            try:
                if kind == "dev":
                    self.core.dec_lock_ref(nid, params)
                else:
                    self.core.dec_host_lock_ref(nid, params)
            except Exception:
                self._err("after_cap")

    def reset(self) -> None:
        """The tree was destroyed: its locks went with it."""
        self.tips.clear()
        self.pins.clear()

    def record(self) -> dict:
        out = dict(self.tot)
        out["tips_live"] = len(self.tips)
        out["pins_live"] = len(self.pins)
        out["max_pins"] = self._max_pins
        return out

    def log(self) -> None:
        logger.info("K31 resume keep: %s", json.dumps(self.record(), sort_keys=True))


def make_resume_state_keep(
    tree_core: Any,
    mamba_enabled: bool,
    mamba_ct: Any,
    host_slots: Optional[Callable[[], Optional[int]]] = None,
    recording_rank: bool = False,
) -> Optional[ResumeStateKeep]:
    """The keeper on every rank when SGLANG_K31_RESUME_STATE_KEEP=1 and the tree holds Mamba
    states (every rank of an attention group must take the same locks); else None."""
    from sglang.srt.environ import envs

    if not envs.SGLANG_K31_RESUME_STATE_KEEP.get() or not mamba_enabled:
        return None
    parts = {
        p.strip().upper()
        for p in (envs.SGLANG_K31_RESUME_STATE_KEEP_PARTS.get() or "").split(",")
        if p.strip()
    }
    keep = ResumeStateKeep(
        tree_core,
        mamba_ct,
        part_a="A" in parts,
        part_b="B" in parts,
        max_tips=envs.SGLANG_K31_RESUME_STATE_KEEP_TIPS.get(),
        tips_per_path=envs.SGLANG_K31_RESUME_STATE_KEEP_TIPS_PER_PATH.get(),
        pin_frac=envs.SGLANG_K31_RESUME_STATE_KEEP_PIN_FRAC.get(),
        host_slots=host_slots,
        log_every=envs.SGLANG_K31_RESUME_STATE_KEEP_LOG_EVERY.get() if recording_rank else 0,
    )
    if recording_rank:
        logger.info(
            "K31 resume keep: on parts=%s tips=%d tips_per_path=%d pin_frac=%g",
            ",".join(sorted(parts)),
            keep.max_tips,
            keep.tips_per_path,
            keep.pin_frac,
        )
    return keep
