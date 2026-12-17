"""Resume-state fate rider (diagnostics only, off by default).

SGLANG_K31_STATE_FATE_RIDER_S=<seconds> (0 = off) follows every KDA / Mamba state the
radix cache stores at the end of an insert (a "tip": the state the next turn of that
conversation resumes from) and, at each request's first match, says whether the request
could resume from the deepest tip on its KV path (the match walk's deepest visited node,
``last_visited_node_id``). A request whose KV in the tree (device
or host) reaches a tip deeper than its served prefix is a ``state_miss``: the KV was there
but the state was not. For each miss it names the path that freed the tip's last copy.

Backend neutral: it reads only NodeIds and the TreeCore query API
(collect_path_info, get_component_device_value, component_has_host_value_only), so it
runs on the Rust TreeCore. Frees are matched without reading device memory: a device
state by its index tensor's data_ptr() (tensor metadata), a host state by its host slot
numbers (CPU tensors only; a CUDA host tensor is skipped and counted).

Free paths: ``caph`` (the per-path state cap), ``evict_host:<caller>`` (an on-demand host
eviction, named by the function that asked for it), else the radix-cache function that
applied the tree step (``_evict_device_next_node``, ``_evict_device_leaf``,
``_drive_host_eviction``, ``_finish_mamba_tombstone``, ...). ``unseen`` = the state left
by a path the rider did not observe.

Output (recording rank only: PP 0, attention TP 0, attention CP 0):
* once: ``K31 state fate: on (SGLANG_K31_STATE_FATE_RIDER_S=<s>)``
* every window: ``K31 state fate window: {json}`` with admissions by class, misses and
  lost tokens by path | gap band (lt10, 10-60, 60-299, ge299 s since the tip's insert),
  frees of tracked tips by path and tier, and the rider's own counters;
* the first 5 misses of each window: ``K31 state fate miss: {json}`` (served, kv_end,
  tip depth, lost tokens, gap, path, where the state is now, last free tier and age,
  the tip's last 12 events).

Logging only: no device read, no sync, no collective, no change to scheduling or outputs.
Errors are counted (``err``), never raised. Off: the radix cache holds None and each hook
is one ``is not None`` check.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections import Counter, OrderedDict, deque
from typing import Any, Optional

logger = logging.getLogger(__name__)

GAP_BANDS = ((10.0, "lt10"), (60.0, "10-60"), (299.0, "60-299"))
PLUMBING = frozenset(
    (
        "_path_label",
        "on_free_action",
        "on_device_free",
        "on_host_free",
        "apply_component_action",
        "_apply_cache_action",
        "_apply_cache_actions",
        "_drain_device_frees",
        "_drain_host_frees",
        "free_host_values",
        "_free_values",
        "_apply_eviction_result",
        "_free_mamba_value",
    )
)
EVICT_HOST = frozenset(("evict_host", "_evict_host_timed", "_evict_host"))
MAX_MISS_LINES = 5
EVENTS_KEPT = 12


def gap_band(gap_s: float) -> str:
    for bound, name in GAP_BANDS:
        if gap_s < bound:
            return name
    return "ge299"


def node_id_of(x: Any) -> Optional[int]:
    """NodeId from a match / insert result field (an int on the Rust core, an int or
    a node object on the Python core)."""
    if x is None:
        return None
    if isinstance(x, int):
        return x
    nid = getattr(x, "id", None)
    return nid if isinstance(nid, int) else None


class _Tip:
    __slots__ = (
        "depth",
        "t_ins",
        "n_ins",
        "sid",
        "dev_ptr",
        "host_slots",
        "where",
        "free_path",
        "t_free",
        "last_tier",
        "ev",
    )

    def __init__(self, depth: int, now: float, sid: Optional[str]):
        self.depth = depth
        self.t_ins = now
        self.n_ins = 0
        self.sid = sid
        self.dev_ptr: Optional[int] = None
        self.host_slots: Optional[tuple] = None
        self.where = "none"
        self.free_path: Optional[str] = None
        self.t_free: Optional[float] = None
        self.last_tier: Optional[str] = None
        self.ev: deque = deque(maxlen=EVENTS_KEPT)


class StateFateRider:
    def __init__(
        self,
        window_s: float,
        tree_core: Any,
        mamba_ct: Any,
        now: Optional[float] = None,
        max_tips: int = 200000,
        clock=time.monotonic,
    ):
        self.window_s = float(window_s)
        self.core = tree_core
        self.ct = mamba_ct
        self.clock = clock
        self.t0 = clock() if now is None else now
        self.win_start = self.t0
        self.max_tips = max_tips
        self.tips: "OrderedDict[int, _Tip]" = OrderedDict()
        self.dev_ptr_map: dict[int, int] = {}
        self.host_slot_map: dict[int, int] = {}
        self.seen_rids: "OrderedDict[Any, None]" = OrderedDict()
        self.announced = False
        self.win = Counter()
        self.win_miss = Counter()
        self.win_miss_tok = Counter()
        self.win_free = Counter()
        self.win_lines: list[dict] = []
        self.tot = Counter()

    # ---- helpers -------------------------------------------------------------

    def _now(self) -> float:
        return self.clock()

    def _ev(self, tip: _Tip, now: float, what: str) -> None:
        tip.ev.append("%.1f %s" % (now - self.t0, what))

    def _err(self, where: str) -> None:
        self.tot["err"] += 1
        self.tot["err_" + where] += 1

    def _path_label(self) -> str:
        """Name the path freeing a tracked state from the call stack (hits only):
        ``caph`` inside the path-cap action, ``evict_host:<caller>`` inside an
        on-demand host eviction (the innermost one), else the first non-plumbing
        function (the radix-cache step that applied the tree's frees)."""
        f = sys._getframe(1)
        site = None
        in_host = False
        depth = 0
        while f is not None and depth < 32:
            name = f.f_code.co_name
            depth += 1
            if in_host and name not in EVICT_HOST:
                return "evict_host:" + name
            if name in EVICT_HOST:
                in_host = True
            elif name == "apply_component_action":
                action = f.f_locals.get("action")
                if type(action).__name__ == "MambaEvictExcessPathStates":
                    return "caph"
            elif site is None and name not in PLUMBING:
                site = name
            f = f.f_back
        if in_host:
            return "evict_host:unknown"
        return site or "unknown"

    def _probe(self, nid: int) -> tuple[str, Any]:
        """Where the node's state is now: ('dev', tensor) | ('host', None) |
        ('none', None) | ('gone', None) when the node no longer exists."""
        try:
            v = self.core.get_component_device_value(nid, self.ct)
            if v is not None:
                return "dev", v
            if self.core.component_has_host_value_only(nid, self.ct):
                return "host", None
            return "none", None
        except Exception:
            return "gone", None

    def _set_dev(self, nid: int, tip: _Tip, v: Any) -> None:
        ptr = v.data_ptr() if v is not None else None
        if tip.dev_ptr is not None and tip.dev_ptr != ptr:
            if self.dev_ptr_map.get(tip.dev_ptr) == nid:
                del self.dev_ptr_map[tip.dev_ptr]
        tip.dev_ptr = ptr
        if ptr is not None:
            self.dev_ptr_map[ptr] = nid

    def _set_host(self, nid: int, tip: _Tip, slots: Optional[tuple]) -> None:
        if tip.host_slots:
            for s in tip.host_slots:
                if self.host_slot_map.get(s) == nid:
                    del self.host_slot_map[s]
        tip.host_slots = slots
        if slots:
            for s in slots:
                self.host_slot_map[s] = nid

    def _drop_tip(self, nid: int) -> None:
        tip = self.tips.pop(nid, None)
        if tip is None:
            return
        self._set_dev(nid, tip, None)
        self._set_host(nid, tip, None)

    def _lost(self, tip: _Tip, now: float, path: str, tier: str) -> None:
        tip.where = "none"
        tip.free_path = path
        tip.t_free = now
        tip.last_tier = tier
        self.win_free["lost|%s|%s" % (tier, path)] += 1
        self.tot["lost"] += 1

    # ---- hooks ---------------------------------------------------------------

    def announce(self) -> None:
        if not self.announced:
            self.announced = True
            logger.info(
                "K31 state fate: on (SGLANG_K31_STATE_FATE_RIDER_S=%g)", self.window_s
            )

    def on_insert(self, params: Any, result: Any) -> None:
        try:
            if getattr(params, "mamba_value", None) is None or result is None:
                return
            nid = node_id_of(getattr(result, "last_device_node", None))
            if nid is None:
                return
            path = self.core.collect_path_info([nid])[0]
            if not path:
                return
            depth = int(path[-1].path_end)
            now = self._now()
            self.announce()
            tip = self.tips.get(nid)
            if tip is None:
                tip = _Tip(depth, now, getattr(params, "session_id", None))
                self.tips[nid] = tip
                self.tot["tips_new"] += 1
            else:
                self.tips.move_to_end(nid)
                tip.depth = depth
                tip.t_ins = now
            tip.n_ins += 1
            where, v = self._probe(nid)
            if where == "dev":
                self._set_dev(nid, tip, v)
            else:
                self._set_dev(nid, tip, None)
            tip.where = where
            if where in ("dev", "host"):
                tip.free_path = None
                tip.t_free = None
            self._ev(tip, now, "ins d=%d %s" % (depth, where))
            while len(self.tips) > self.max_tips:
                old, _ = next(iter(self.tips.items()))
                self._drop_tip(old)
                self.tot["tips_dropped"] += 1
            self.maybe_log(now)
        except Exception:
            self._err("insert")

    def on_host_copy(self, node_id: Any, comp_xfers: Any, how: str) -> None:
        """A backup / L3 restore committed host slots for the node's state."""
        try:
            nid = node_id_of(node_id)
            tip = self.tips.get(nid) if nid is not None else None
            if tip is None:
                return
            slots = None
            if isinstance(comp_xfers, dict):
                for x in comp_xfers.get(self.ct, ()) or ():
                    hi = getattr(x, "host_indices", None)
                    if hi is not None:
                        if getattr(hi, "is_cuda", False):
                            self.tot["host_on_cuda"] += 1
                            continue
                        slots = tuple(int(s) for s in hi.reshape(-1).tolist())
                        break
            elif comp_xfers is not None:  # a bare host index tensor
                if getattr(comp_xfers, "is_cuda", False):
                    self.tot["host_on_cuda"] += 1
                else:
                    slots = tuple(int(s) for s in comp_xfers.reshape(-1).tolist())
            if not slots:
                return
            now = self._now()
            self._set_host(nid, tip, slots)
            if tip.where in ("none", "gone"):
                tip.free_path = None
                tip.t_free = None
            tip.where = "dev" if tip.dev_ptr is not None else "host"
            self._ev(tip, now, "%s h=%d" % (how, len(slots)))
        except Exception:
            self._err("host_copy")

    def on_load_back(self, node_id: Any) -> None:
        """Host -> device load of the node's state: register the new device index."""
        try:
            nid = node_id_of(node_id)
            tip = self.tips.get(nid) if nid is not None else None
            if tip is None:
                return
            where, v = self._probe(nid)
            if where == "dev":
                self._set_dev(nid, tip, v)
                tip.where = "dev"
                self._ev(tip, self._now(), "lb")
        except Exception:
            self._err("load_back")

    def on_free_action(self, action: Any) -> None:
        """A FreeComponentDeviceSlot / FreeComponentHostSlot at the radix cache's
        dispatch (before a deferred-free sink), so the stack is the evicting one."""
        if getattr(action, "component_type", None) != self.ct:
            return
        if hasattr(action, "host_indices"):
            self.on_host_free(action.host_indices)
        else:
            self.on_device_free(getattr(action, "indices", None))

    def on_device_free(self, tensors: Any) -> None:
        try:
            if not self.dev_ptr_map:
                return
            for t in tensors or ():
                if t is None:
                    continue
                ptr = t.data_ptr()
                nid = self.dev_ptr_map.get(ptr)
                if nid is None:
                    continue
                tip = self.tips.get(nid)
                if tip is None:
                    del self.dev_ptr_map[ptr]
                    continue
                where, v = self._probe(nid)
                if where == "dev" and v is not None and v.data_ptr() == ptr:
                    # The tree still holds this index: an alias, not this state's free.
                    self.tot["dev_alias"] += 1
                    continue
                now = self._now()
                path = self._path_label()
                self._set_dev(nid, tip, None)
                self.win_free["dev|%s" % path] += 1
                self.tot["dev_frees"] += 1
                if where == "dev":
                    self._set_dev(nid, tip, v)
                    tip.where = "dev"
                elif where == "host":
                    tip.where = "host"
                    self._ev(tip, now, "dfree->host %s" % path)
                else:
                    self._ev(tip, now, "dfree %s %s" % (where, path))
                    self._lost(tip, now, path, "dev")
                    if where == "gone":
                        tip.where = "gone"
        except Exception:
            self._err("dev_free")

    def on_host_free(self, tensors: Any) -> None:
        try:
            if not self.host_slot_map:
                return
            for t in tensors or ():
                if t is None:
                    continue
                if getattr(t, "is_cuda", False):
                    self.tot["host_free_on_cuda"] += 1
                    continue
                hit = None
                for s in t.reshape(-1).tolist():
                    nid = self.host_slot_map.get(int(s))
                    if nid is not None:
                        hit = nid
                        break
                if hit is None:
                    continue
                tip = self.tips.get(hit)
                if tip is None:
                    continue
                now = self._now()
                path = self._path_label()
                self._set_host(hit, tip, None)
                self.win_free["host|%s" % path] += 1
                self.tot["host_frees"] += 1
                where, v = self._probe(hit)
                if where == "dev":
                    self._set_dev(hit, tip, v)
                    tip.where = "dev"
                    self._ev(tip, now, "hfree dev-kept %s" % path)
                else:
                    self._ev(tip, now, "hfree %s %s" % (where, path))
                    self._lost(tip, now, path, "host")
                    if where == "gone":
                        tip.where = "gone"
        except Exception:
            self._err("host_free")

    def on_match(self, params: Any, result: Any) -> None:
        """Class a request at its first match (its arrival)."""
        try:
            req = getattr(params, "req", None)
            if req is None or result is None:
                return
            rid = getattr(req, "rid", None)
            if rid is None or rid in self.seen_rids:
                return
            self.seen_rids[rid] = None
            if len(self.seen_rids) > 65536:
                self.seen_rids.popitem(last=False)
            # KV reach = the walk's deepest visited node (device or host-backed KV;
            # a dead node stops the walk). Not last_host_node: under HiCache the
            # tree core sets it to best_match_node (the served node).
            kvn = node_id_of(getattr(result, "last_visited_node_id", None))
            best = node_id_of(getattr(result, "best_match_node", None))
            now = self._now()
            self.win["adm"] += 1
            self.tot["adm"] += 1
            if kvn is None:
                self.win["no_kv_node"] += 1
                return
            ids = [kvn] if best is None or best == kvn else [kvn, best]
            paths = self.core.collect_path_info(ids)
            kv_path = paths[0]
            if best is None:
                served = 0
            elif best == kvn:
                served = int(kv_path[-1].path_end) if kv_path else 0
            else:
                served = int(paths[1][-1].path_end) if paths[1] else 0
            kv_end = int(kv_path[-1].path_end) if kv_path else 0
            miss = None
            resumed = False
            for info in kv_path:
                tip = self.tips.get(info.node_id)
                if tip is None:
                    continue
                if tip.depth != int(info.path_end):
                    self.tot["tip_moved"] += 1
                    continue
                if tip.depth > served:
                    if miss is None or tip.depth > miss[1].depth:
                        miss = (info.node_id, tip)
                elif tip.depth == served:
                    resumed = True
            if miss is None:
                cls = "resumed" if resumed else "other"
                self.win[cls] += 1
                self.tot[cls] += 1
                return
            nid, tip = miss
            where, _ = self._probe(nid)
            if tip.free_path is not None and where in ("none", "gone"):
                path = tip.free_path
            elif where in ("dev", "host"):
                path = "present_unserved"
            else:
                path = "unseen"
            gap = now - tip.t_ins
            lost = tip.depth - served
            key = "%s|%s" % (path, gap_band(gap))
            self.win["state_miss"] += 1
            self.tot["state_miss"] += 1
            self.win_miss[key] += 1
            self.win_miss_tok[key] += lost
            self.tot["miss_tok"] += lost
            if len(self.win_lines) < MAX_MISS_LINES:
                key_obj = getattr(params, "key", None)
                self.win_lines.append(
                    dict(
                        cls="state_miss",
                        rid=str(rid),
                        sid=tip.sid,
                        served=served,
                        kv_end=kv_end,
                        key_len=len(key_obj) if key_obj is not None else None,
                        tip_depth=tip.depth,
                        lost=lost,
                        gap_s=round(gap, 1),
                        path=path,
                        now=where,
                        last_tier=tip.last_tier,
                        free_age_s=(
                            None if tip.t_free is None else round(now - tip.t_free, 1)
                        ),
                        n_ins=tip.n_ins,
                        ev=list(tip.ev),
                    )
                )
            self.maybe_log(now)
        except Exception:
            self._err("match")

    # ---- output --------------------------------------------------------------

    def window_record(self, now: float) -> dict:
        return dict(
            t=round(now - self.t0, 1),
            win_s=round(now - self.win_start, 1),
            adm=dict(self.win),
            miss=dict(self.win_miss),
            miss_tok=dict(self.win_miss_tok),
            frees=dict(self.win_free),
            tips=len(self.tips),
            dev_tracked=len(self.dev_ptr_map),
            host_tracked=len(self.host_slot_map),
            tot=dict(self.tot),
        )

    def maybe_log(self, now: Optional[float] = None, force: bool = False) -> bool:
        now = self._now() if now is None else now
        if not force and now - self.win_start < self.window_s:
            return False
        try:
            for rec in self.win_lines:
                logger.info("K31 state fate miss: %s", json.dumps(rec, sort_keys=True))
            logger.info(
                "K31 state fate window: %s",
                json.dumps(self.window_record(now), sort_keys=True),
            )
        except Exception:
            self._err("log")
        self.win.clear()
        self.win_miss.clear()
        self.win_miss_tok.clear()
        self.win_free.clear()
        self.win_lines = []
        self.win_start = now
        return True


def make_state_fate_rider(
    tree_core: Any, mamba_enabled: bool, pp_rank: int, mamba_ct: Any
) -> Optional[StateFateRider]:
    """The rider on the recording rank (PP 0, attention TP 0, attention CP 0) when
    SGLANG_K31_STATE_FATE_RIDER_S > 0 and the tree holds Mamba states; else None."""
    from sglang.srt.environ import envs

    window_s = envs.SGLANG_K31_STATE_FATE_RIDER_S.get()
    if window_s <= 0 or not mamba_enabled or pp_rank != 0:
        return None
    try:
        from sglang.srt.runtime_context import get_parallel

        par = get_parallel()
        if (getattr(par, "attn_tp_rank", 0) or 0) != 0 or (
            getattr(par, "attn_cp_rank", 0) or 0
        ) != 0:
            return None
    except Exception:
        pass  # ranks not published (single process): record
    return StateFateRider(window_s, tree_core, mamba_ct)
