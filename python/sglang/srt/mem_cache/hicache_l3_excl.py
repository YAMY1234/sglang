"""wb1: HiCache L2 -> L3 write-back (default off; SGLANG_HICACHE_L3_WRITE_BACK=1).
Built on w19 excl v6 (overlay-excl6). Semantics in write-back terms:
  - host insert (write-through D->H ack) no longer puts to L3; the node is "dirty" (host-only)
    and held by a host lock so host eviction cannot drop it;
  - demote on evict: when host available < LOW, the LRU dirty nodes that are next in line for
    host eviction are put to L3 with every component the host still holds (write_backup_storage);
    that put holds its own host lock, so the host slots are freed only after the L3 ack, by the
    ordinary host eviction (deferred free). Every decision runs at the synced writing_check, so all
    PP ranks act identically;
  - never drop without a write (NO_DROP); a host shortfall makes evict_host return short and the
    caller skips that new node's host backup (counted as evict_blocked).
Counters (per rank): demote_put tok, deferred_free_wait ms (put -> L3 ack), evict_blocked,
drop_nonresident (must be 0), aux_missing (anchor put without an SWA / draft host value).
PIN_ALL defaults to 1 under WRITE_BACK (all components stay on host until the put).
Deferred free is rank-agreed: _drain_backup MIN-votes each ack's written tokens over the
attn/PP groups before _finish_backup_ack releases the backup host lock. A short ack (urc warns
"wrote X of Y tokens") leaves the tail un-backed; the rig gate counts those lines.
---- original excl notes ----
w19 excl: exclusive L2 (host) / L3 (Mooncake) for HiCache write_through (default off).

Why (w21/l3cap/notes.md, lever B): write_through puts every host page into L3 right after
the D->H copy, so the host's ~28M tok/rank are also resident in L3 (inclusive). L3 holds
~52M tok of which ~28M duplicate the host. TRT's tiers are exclusive (~71M tok/stage).

What: a write-through ack no longer writes the node to storage. Instead the node's Full
host value is pinned (Full-component host lock only; SWA/draft host values stay evictable
as before), so host eviction cannot drop it. When the host pool runs low, the oldest
pinned host-only leaves are spilled to L3 (the same write_backup_storage call
write_through uses, holding its own host lock until the put is acked), then unpinned.
After the ack they are ordinary host leaves and host eviction frees them. So:
  - a host page is written to L3 only when it is about to leave the host (L3 gets what
    the host evicts, plus a spill margin);
  - host eviction never drops an unwritten page while written ones are available; if the
    host is still short (spills lag), the oldest pinned leaves are dropped without a write
    and counted (drop_*), which is what plain LRU without L3 would do.
PP lockstep: every decision uses only state that is identical on all PP ranks (tree ops,
host pool available_size with synced capacity, the eviction priority order, and the
spill pass cadence = the synced writing_check calls). Each rank logs a running digest of
spilled/dropped node ids per pass number so the rig can compare ranks.

Env:
  SGLANG_HICACHE_L3_EXCL=1                 enable
  SGLANG_HICACHE_L3_EXCL_LOW=0.20          spill when host available < LOW * host size (v4: was 0.10)
  SGLANG_HICACHE_L3_EXCL_HIGH=0.35         spill until available + clean + in-flight >= HIGH * size (v4: was 0.20)
  SGLANG_HICACHE_L3_EXCL_NO_DROP=1         v4: never unpin an unwritten node without an L3 write. A dropped
                                           ancestor makes every L3-resident descendant unreachable (L3 matching
                                           is prefix-contiguous; rig 9016: 711K tok spilled, 0 hit). On a host
                                           shortfall evict_host returns short and the caller skips that new
                                           node's host backup instead (counted as nodrop_short).
  SGLANG_HICACHE_L3_EXCL_EVERY=2           spill pass every N synced writing_check calls
  SGLANG_HICACHE_L3_EXCL_MAX_NODES=4096    nodes per pass cap
  SGLANG_HICACHE_L3_EXCL_SPILL_DEVICE=1    when host-only leaves run out, also spill the oldest pinned
                                           nodes still on device or with children (v5: children allowed;
                                           rig 9018: host jammed by pins has_children 767 / on_device 240,
                                           avail 128 -> L3 hits could not be loaded). A spilled internal node
                                           is clean, so host eviction cascades up the chain in one drive.
  SGLANG_HICACHE_L3_EXCL_PIN_ALL=0         v5: pin every component's host value (inc_host_lock_ref, the same
                                           lock write_backup_storage takes), so the SWA endpoint is still on
                                           host at spill time (rig 9018: L3 hitq kv=512 swa=0 -> hit 0).
                                           v6: default 0 (rig 9020: pin_all 196608 vs Full-only 262144).
  v6: the spill budget also counts spilled nodes that are still host-resident (written to L3 but not
      yet host-evictable: internal or on device). Without it the budget never closed and v5 spilled
      every pin (rig 9020: pins=0 at the end, 3.9M tok written = inclusive again, no capacity gain).
  SGLANG_HICACHE_L3_EXCL_LOG_S=30          stats log interval
  SGLANG_HICACHE_L3_EXCL_DIGEST_EVERY=50   per-rank digest log every N passes that spilled/dropped
acc: KV bytes are unchanged; only when a page is written to L3 changes.
"""

from __future__ import annotations

import heapq
import logging
import os
import time
import zlib
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def enabled_by_env() -> bool:
    on = ("1", "true", "yes", "on")
    return (os.getenv("SGLANG_HICACHE_L3_WRITE_BACK", "0").strip().lower() in on
            or os.getenv("SGLANG_HICACHE_L3_EXCL", "0").strip().lower() in on)


class L3Exclusive:
    def __init__(self, cache: Any, base_ct: Any, inc_result_cls: Any):
        self.c = cache
        self.tc = cache.tree_core
        self.ct = base_ct
        self.comp = self.tc.components_by_type[base_ct]
        self.IncRes = inc_result_cls
        self.lo = float(os.getenv("SGLANG_HICACHE_L3_EXCL_LOW", "0.20"))
        self.hi = float(os.getenv("SGLANG_HICACHE_L3_EXCL_HIGH", "0.35"))
        self.no_drop = os.getenv("SGLANG_HICACHE_L3_EXCL_NO_DROP", "1") == "1"
        self.wb = os.getenv("SGLANG_HICACHE_L3_WRITE_BACK", "0").strip().lower() in ("1", "true", "yes", "on")
        # wb1: write-back puts ALL components (Full + SWA + draft) -> pin every host value by default
        self.pin_all = os.getenv("SGLANG_HICACHE_L3_EXCL_PIN_ALL", "1" if self.wb else "0") == "1"
        self.spilled: Dict[int, int] = {}  # v6: spilled node id -> tokens, while still host-resident
        self.every = max(1, int(os.getenv("SGLANG_HICACHE_L3_EXCL_EVERY", "2")))
        self.max_nodes = int(os.getenv("SGLANG_HICACHE_L3_EXCL_MAX_NODES", "4096"))
        self.log_s = float(os.getenv("SGLANG_HICACHE_L3_EXCL_LOG_S", "30"))
        self.dig_every = int(os.getenv("SGLANG_HICACHE_L3_EXCL_DIGEST_EVERY", "50"))
        self.pins: Dict[int, Any] = {}  # anchor node id -> DecLockRefParams (Full host pin)
        self.ready: set = set()  # pinned anchors that would be H-leaves without the pin
        self.inflight: Dict[int, int] = {}  # storage op id -> tokens
        self.op_t0: Dict[int, float] = {}  # storage op id -> put submit time (deferred_free_wait)
        self.inflight_tok = 0
        self.tick = 0
        self.npass = 0
        self.dig = 0
        self._last_rebuild = -100
        self._cool = 0
        self._last_drop_rebuild = -100
        self._last_dev = -100
        self.spill_device = os.getenv("SGLANG_HICACHE_L3_EXCL_SPILL_DEVICE", "1") == "1"
        self.st = dict(pin=0, pin_skip=0, pass_run=0, pass_trig=0, spill_nodes=0, spill_tok=0,
                       seg_nodes=0, ack=0, ack_tok=0, drop_nodes=0, drop_tok=0, drop_calls=0,
                       stale=0, ms_sum=0.0, ms_max=0.0, clean_ms_sum=0.0, err=0,
                       nodrop_calls=0, nodrop_tok=0, wait_ms_sum=0.0, wait_ms_max=0.0, aux_missing=0)
        self._t_log = time.monotonic()
        orig = self.tc._update_evictable_leaf_sets

        def _upd(node, _orig=orig, _self=self):
            _orig(node)
            if node.id in _self.pins:
                _self._reeval(node)

        self.tc._update_evictable_leaf_sets = _upd
        logger.info("[w19-excl] write-back wb1 (excl v6) on pp%s: low=%.2f high=%.2f every=%d max_nodes=%d no_drop=%d pin_all=%d",
                    cache.pp_rank, self.lo, self.hi, self.every, self.max_nodes, int(self.no_drop), int(self.pin_all))

    # ---- readiness -------------------------------------------------------------------
    def _reeval(self, node) -> None:
        if self._is_ready(node):
            self.ready.add(node.id)
        else:
            self.ready.discard(node.id)

    def _why(self, node, allow_device: bool = False, allow_children: bool = False) -> str:
        """'' if the pinned anchor can be spilled, else the first reason it cannot.
        Spilling only reads the host copy, so other locks do not block it (they only
        delay the later host eviction)."""
        if node is self.tc.root_node:
            return "root"
        if not node.evicted and not allow_device:
            return "on_device"
        if node.children and not allow_children:
            return "has_children"
        if node.write_through_pending_id is not None:
            return "wt_pending"
        base = node.component_data[self.ct]
        if base.host_value is None:
            return "no_host"
        if base.host_lock_ref < 1:
            return "unpinned"
        return ""

    def _is_ready(self, node) -> bool:
        return self._why(node) == ""

    # ---- pin on write-through ack ----------------------------------------------------
    def on_write_through_ack(self, node_id) -> None:
        try:
            if node_id in self.pins:
                self.st["pin_skip"] += 1
                return
            node = self.tc.node_by_id(node_id)
            if node.component_data[self.ct].host_value is None:
                self.st["pin_skip"] += 1
                return
            if self.pin_all:
                res = self.c.inc_host_lock_ref(node.id)
            else:
                res = self.comp.acquire_component_lock(node=node, result=self.IncRes(node_id=node.id), lock_host=True)
            self.pins[node_id] = res.to_dec_params()
            self.st["pin"] += 1
            self.tc._update_evictable_leaf_sets(node)
        except Exception as e:  # never break the ack path
            self._err("pin", e)

    def _unpin(self, node) -> None:
        params = self.pins.pop(node.id)
        self.ready.discard(node.id)
        if self.pin_all:
            self.c.dec_host_lock_ref(node.id, params)
        else:
            self.comp.release_component_lock(node, params, lock_host=True)
            self.tc._update_evictable_leaf_sets(node)

    def _segment(self, node, params) -> list:
        """Nodes covered by the pin (anchor up to the host-lock boundary), parent first."""
        boundary = params.get_lock_uuid(self.ct, lock_host=True)
        seg = [node]
        cur = node
        while cur.component_data[self.ct].metadata.get("host_uuid") != boundary:
            cur = cur.parent
            if cur is None or cur is self.tc.root_node:
                break
            seg.append(cur)
        seg.reverse()
        return seg

    def _order(self, rebuild: bool = False) -> list:
        """Ready anchors as (priority, id, node); re-verified, so stale entries drop out.
        rebuild=True rescans every pin (catches transitions that skipped the hook)."""
        prio = self.tc.eviction_strategy.get_priority
        out = []
        ids = list(self.pins) if rebuild else list(self.ready)
        why = {}
        if rebuild:
            self.st["rebuild"] = self.st.get("rebuild", 0) + 1
            for nid in ids:
                try:
                    k = self._why(self.tc.node_by_id(nid)) or "ready"
                except Exception:
                    k = "gone"
                why[k] = why.get(k, 0) + 1
            if self.st["rebuild"] <= 20 or self.st["rebuild"] % 50 == 0:
                logger.info("[w19-excl] rebuild pp%s #%d pins=%d why=%s", self.c.pp_rank,
                            self.st["rebuild"], len(ids), dict(sorted(why.items())))
        for nid in ids:
            try:
                n = self.tc.node_by_id(nid)
            except Exception:
                n = None
            if n is None or not self._is_ready(n):
                if nid in self.ready:
                    self.ready.discard(nid)
                    self.st["stale"] += 1
                if n is None and nid in self.pins:
                    self.pins.pop(nid, None)  # node gone: nothing left to release
                    self.st["gone"] = self.st.get("gone", 0) + 1
                continue
            self.ready.add(nid)
            out.append((prio(n), nid, n))
        return out

    # ---- spill pass (called once per synced writing_check) ---------------------------
    def maybe_spill(self) -> None:
        self.tick += 1
        if self.tick % self.every:
            self._maybe_log()
            return
        t0 = time.perf_counter()
        try:
            host = self.c.cache_controller.mem_pool_host
            size = int(host.size)
            avail = int(host.available_size())
            self.st["pass_run"] += 1
            if avail >= self.lo * size:
                self._cool = 0
                return
            self.st["pass_trig"] += 1
            if self._cool > 0:  # nothing spillable recently: back off (same count on every rank)
                self._cool -= 1
                return
            t1 = time.perf_counter()
            clean = 0
            for n in self.tc.evictable_host_leaves:
                clean += len(n.key)
            dup = self._spilled_resident()
            self.st["clean_ms_sum"] += (time.perf_counter() - t1) * 1e3
            budget = int(self.hi * size) - (avail + clean + dup + self.inflight_tok)
            self.st["dup_tok"] = dup
            if budget <= 0:
                return
            got = 0
            ids = []
            for rebuild in (False, True):
                if rebuild and (got >= budget or self.st["pass_trig"] - self._last_rebuild < 32):
                    break
                if rebuild:
                    self._last_rebuild = self.st["pass_trig"]
                cand = self._order(rebuild)
                picked = heapq.nsmallest(self.max_nodes, cand, key=lambda x: (x[0], x[1])) if cand else []
                for _, nid, node in picked:
                    if got >= budget:
                        break
                    if nid not in self.pins:
                        continue
                    got += self._spill(node)
                    ids.append(nid)
            if got < budget and self.spill_device and self.st["pass_trig"] - self._last_dev >= 8:
                # Tier 2: the host-only layer is spent; spill the oldest pinned nodes that
                # are still on device too, so they are clean (evictable) once demoted.
                self._last_dev = self.st["pass_trig"]
                prio = self.tc.eviction_strategy.get_priority
                dev = []
                for nid in list(self.pins):
                    try:
                        n = self.tc.node_by_id(nid)
                    except Exception:
                        continue
                    if (not n.evicted or n.children) and self._why(n, allow_device=True, allow_children=True) == "":
                        dev.append((prio(n), nid, n))
                for _, nid, node in heapq.nsmallest(self.max_nodes, dev, key=lambda x: (x[0], x[1])):
                    if got >= budget:
                        break
                    if nid not in self.pins:
                        continue
                    got += self._spill(node)
                    ids.append(nid)
                    self.st["spill_dev_nodes"] = self.st.get("spill_dev_nodes", 0) + 1
            self._digest(ids, "s", avail, budget, got)
            if not ids:
                self._cool = 16
        except Exception as e:
            self._err("spill", e)
        finally:
            ms = (time.perf_counter() - t0) * 1e3
            self.st["ms_sum"] += ms
            self.st["ms_max"] = max(self.st["ms_max"], ms)
            self._maybe_log()

    def _spill(self, node) -> int:
        params = self.pins[node.id]
        seg = self._segment(node, params)
        tok = 0
        try:
            for comp in self.tc.components:
                if comp.component_type == self.ct:
                    continue
                if node.component_data[comp.component_type].host_value is None:
                    self.st["aux_missing"] += 1
                    break
        except Exception:
            pass
        now = time.perf_counter()
        for n in seg:
            op = self.c.write_backup_storage(n.id)
            if op is not None:
                self.op_t0[op] = now
            k = len(n.key)
            tok += k
            self.spilled[n.id] = k
            if op is not None:
                self.inflight[op] = k
                self.inflight_tok += k
        self._unpin(node)
        self.st["spill_nodes"] += 1
        self.st["seg_nodes"] += len(seg)
        self.st["spill_tok"] += tok
        return tok

    def _spilled_resident(self) -> int:
        """Tokens already written to L3 that are still on host but not an evictable host leaf
        (those are counted as clean). Prunes nodes that left the host or the tree."""
        dup = 0
        for nid in list(self.spilled):
            try:
                n = self.tc.node_by_id(nid)
            except Exception:
                n = None
            if n is None or n.component_data[self.ct].host_value is None:
                del self.spilled[nid]
                continue
            if n.evicted and not n.children:
                continue  # an H-leaf: already in `clean`
            dup += self.spilled[nid]
        return dup

    def on_backup_ack(self, op_id) -> None:
        k = self.inflight.pop(op_id, None)
        t0 = self.op_t0.pop(op_id, None)
        if t0 is not None:
            w = (time.perf_counter() - t0) * 1e3
            self.st["wait_ms_sum"] += w
            self.st["wait_ms_max"] = max(self.st["wait_ms_max"], w)
        if k is not None:
            self.inflight_tok -= k
            self.st["ack"] += 1
            self.st["ack_tok"] += k

    # ---- forced drop when host eviction is still short --------------------------------
    def drop_for(self, need: int) -> int:
        """Unpin (without an L3 write) the oldest ready anchors worth >= need tokens.
        Returns tokens unpinned; the caller re-runs host eviction.
        v4 (NO_DROP=1): unpins nothing; the shortfall is counted and evict_host returns short."""
        if self.no_drop:
            self.st["nodrop_calls"] += 1
            self.st["nodrop_tok"] += int(need)
            return 0
        self.st["drop_calls"] += 1
        cand = self._order()
        if not cand and self.st["drop_calls"] - self._last_drop_rebuild >= 8:
            self._last_drop_rebuild = self.st["drop_calls"]
            cand = self._order(rebuild=True)
        if not cand:
            return 0
        got = 0
        ids = []
        for _, nid, node in heapq.nsmallest(self.max_nodes, cand, key=lambda x: (x[0], x[1])):
            if got >= need:
                break
            params = self.pins[nid]
            got += sum(len(n.key) for n in self._segment(node, params))
            self._unpin(node)
            ids.append(nid)
            self.st["drop_nodes"] += 1
        self.st["drop_tok"] += got
        self._digest(ids, "d", -1, need, got)
        return got

    # ---- logging ------------------------------------------------------------------------
    def _digest(self, ids, kind, avail, budget, got) -> None:
        if not ids:
            return
        self.npass += 1
        self.dig = zlib.crc32((kind + ",".join(map(str, ids))).encode(), self.dig)
        if self.dig_every > 0 and self.npass % self.dig_every == 1:
            logger.info("[w19-excl] digest pp%s n=%d kind=%s dig=%08x nodes=%d got=%d budget=%d avail=%d pins=%d",
                        self.c.pp_rank, self.npass, kind, self.dig, len(ids), got, budget, avail, len(self.pins))

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._t_log < self.log_s:
            return
        self._t_log = now
        st = self.st
        try:
            host = self.c.cache_controller.mem_pool_host
            avail, size = int(host.available_size()), int(host.size)
        except Exception:
            avail = size = -1
        logger.info(
            "[wb1] pp%s demote_put=%d tok deferred_free_wait_ms avg=%.1f max=%.1f evict_blocked=%d calls (%d tok) "
            "drop_nonresident=%d aux_missing=%d",
            self.c.pp_rank, st["spill_tok"], st["wait_ms_sum"] / max(1, st["ack"]), st["wait_ms_max"],
            st["nodrop_calls"], st["nodrop_tok"], st["drop_nodes"], st["aux_missing"])
        logger.info(
            "[w19-excl] pp%s pins=%d ready=%d inflight=%d/%dtok avail=%d/%d passes=%d trig=%d "
            "spill=%d nodes (seg %d, dev %d) %d tok ack=%d/%d tok drop_nonresident=%d nodes %d tok calls=%d stale=%d "
            "pass_ms avg=%.2f max=%.1f clean_ms=%.1f n=%d dig=%08x rebuild=%d gone=%d err=%d nodrop_short=%d tok calls=%d dup=%d spilled_res=%d",
            self.c.pp_rank, len(self.pins), len(self.ready), len(self.inflight), self.inflight_tok,
            avail, size, st["pass_run"], st["pass_trig"], st["spill_nodes"], st["seg_nodes"], st.get("spill_dev_nodes", 0),
            st["spill_tok"], st["ack"], st["ack_tok"], st["drop_nodes"], st["drop_tok"],
            st["drop_calls"], st["stale"], st["ms_sum"] / max(1, st["pass_run"]), st["ms_max"],
            st["clean_ms_sum"], self.npass, self.dig, st.get("rebuild", 0), st.get("gone", 0), st["err"],
            st["nodrop_tok"], st["nodrop_calls"], st.get("dup_tok", 0), len(self.spilled))

    def _err(self, where, e) -> None:
        self.st["err"] += 1
        if self.st["err"] <= 5:
            logger.warning("[w19-excl] %s error: %r", where, e, exc_info=True)
