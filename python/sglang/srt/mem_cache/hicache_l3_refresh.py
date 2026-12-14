"""w26 F1: dual write + demote refresh for the HiCache L3 (Mooncake) under write_through. Default off.

Why (notes/w26-hit-gap-9019.md): the Mooncake master evicts never-read objects first, in put order.
A hot chain is served from device/host, so its L3 copy is never read and the chain head (put first)
leaves L3 first. When the chain later falls out of the host (idle 60-300 s), the revisit's L3 lookup
stops at the missing head: the whole chain misses although its tail is still in L3 (9019 head_gone
0.478 pt). wb1 (put only on host evict) fixed the heads but lost tails to put-lag / short acks (9068).

What: write_through keeps its immediate put (tails and sidecars are written as before). When the host
pool runs low, the host-only nodes next in line for host eviction (host LRU order, oldest first) are
re-written to L3 before they leave the host, unless their last L3 put/refresh is younger than MIN_AGE:
  - the re-write is the ordinary write_backup_storage op (KV + sidecars; KV only for internal nodes when
    sct is on, so trimmed superseded windows are not re-created). It holds the node's host lock until the
    rank-agreed ack (deferred free), and is best-effort: no pin, no NO_DROP, no forced complete-before-free;
  - per rank, mooncake_store batch_set exists the keys first: missing keys are put again, present keys
    are refreshed with a desc touch (batch_get_replica_desc; exist only partly refreshes, w20 8969).
So L3 recency follows the chain's demotion from the host (last use) instead of its first write.
Optional (ablation): SGLANG_HICACHE_L3_TOUCH_ON_WRITE=1 makes the put itself an access (desc after
put), so L3 becomes an LRU over "last put / demote" instead of never-read-first.

PP lockstep: the pass runs once per `every` synced writing_check calls (same cadence as l3_excl). Each
pass MIN-votes (= PP0's value along PP, like every hicache sync) a 2-int tensor [clock_ms, target_tok],
so the trigger, the refresh budget and every age comparison use the same numbers on all ranks. The walk
order is the H-leaf set sorted by (eviction priority, node id) plus H-leaves in the order the tree adds them (tree state, identical on all ranks); put times are recorded in agreed-clock
units at the rank-agreed backup acks. Each rank logs a running crc of refreshed node ids per pass number
("[w26-dr] digest"), so the rig can compare ranks.

Env (all default off / design values):
  SGLANG_HICACHE_L3_DEMOTE_REFRESH=1        enable (ignored when SGLANG_HICACHE_L3_WRITE_BACK/EXCL is on)
  SGLANG_HICACHE_L3_DEMOTE_MIN_AGE_S=240    skip nodes whose last L3 put/refresh is younger
  SGLANG_HICACHE_L3_DEMOTE_QCAP_TOK=4194304 max tokens of refresh writes in flight per rank (over -> skip, count)
  SGLANG_HICACHE_L3_DEMOTE_LOW=0.20         trigger when host available < LOW * host size
  SGLANG_HICACHE_L3_DEMOTE_HIGH=0.35        refresh ahead until the walked host-only tokens cover HIGH*size - avail
  SGLANG_HICACHE_L3_DEMOTE_EVERY=4          pass every N synced writing_check calls
  SGLANG_HICACHE_L3_DEMOTE_MAX_SCAN=512     H-leaf candidates (each with its host-only ancestors) per pass
  SGLANG_HICACHE_L3_DEMOTE_REBUILD=64       re-take the 4*MAX_SCAN oldest H-leaves every N triggered passes (or after 8 once used up)
  SGLANG_HICACHE_L3_DEMOTE_KV_ONLY_INTERNAL=1  with sct on, re-write internal nodes KV-only
  SGLANG_HICACHE_L3_DEMOTE_LOG_S=30, SGLANG_HICACHE_L3_DEMOTE_DIGEST_EVERY=20
  SGLANG_HICACHE_L3_TOUCH_ON_WRITE=1        (mooncake_store) put counts as an access (desc after put)
acc: KV bytes are unchanged; only when / whether a page is (re)written to L3 changes. acc: not checked.
"""

from __future__ import annotations

import heapq
import logging
import os
import time
import zlib
from typing import Any, Dict, Optional

import torch

logger = logging.getLogger(__name__)

_ON = ("1", "true", "yes", "on")
_AGE_EDGES = (30, 60, 120, 240, 480, 900, 1800, float("inf"))  # seconds since last put/refresh
_MS_EDGES = (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, float("inf"))


def enabled_by_env() -> bool:
    return os.getenv("SGLANG_HICACHE_L3_DEMOTE_REFRESH", "0").strip().lower() in _ON


def _pct(hist, edges, q) -> float:
    n = sum(hist)
    if n == 0:
        return 0.0
    c = 0
    for e, v in zip(edges, hist):
        c += v
        if c >= q * n:
            return e
    return edges[-1]


class DemoteRefresh:
    def __init__(self, cache: Any, base_ct: Any):
        self.c = cache
        self.tc = cache.tree_core
        self.ct = base_ct
        self.prio = self.tc.eviction_strategy.get_priority
        self.min_age_ms = int(float(os.getenv("SGLANG_HICACHE_L3_DEMOTE_MIN_AGE_S", "240")) * 1000)
        self.qcap = int(os.getenv("SGLANG_HICACHE_L3_DEMOTE_QCAP_TOK", str(4 << 20)))
        self.lo = float(os.getenv("SGLANG_HICACHE_L3_DEMOTE_LOW", "0.20"))
        self.hi = float(os.getenv("SGLANG_HICACHE_L3_DEMOTE_HIGH", "0.35"))
        self.every = max(1, int(os.getenv("SGLANG_HICACHE_L3_DEMOTE_EVERY", "4")))
        self.max_scan = max(1, int(os.getenv("SGLANG_HICACHE_L3_DEMOTE_MAX_SCAN", "512")))
        self.kv_only_internal = bool(getattr(cache, "_sct_on", False)) and (
            os.getenv("SGLANG_HICACHE_L3_DEMOTE_KV_ONLY_INTERNAL", "1") == "1"
        )
        self.log_s = float(os.getenv("SGLANG_HICACHE_L3_DEMOTE_LOG_S", "30"))
        self.dig_every = int(os.getenv("SGLANG_HICACHE_L3_DEMOTE_DIGEST_EVERY", "20"))
        self.clock_ms = 0  # rank-agreed (PP0) monotonic ms, updated every pass
        self.tick = 0
        self.npass = 0
        self.dig = 0
        # Candidates (Full has no host LRU list; host eviction pops the H-leaf heap by eviction priority):
        # a sorted snapshot of evictable_host_leaves (rebuilt every REBUILD triggered passes or when used up)
        # plus every H-leaf added since the last pass (hook on _update_evictable_leaf_sets). Each candidate is
        # refreshed together with its host-only ancestors (they are the next victims once the leaf is gone).
        self.rebuild_every = max(1, int(os.getenv("SGLANG_HICACHE_L3_DEMOTE_REBUILD", "64")))
        self.cand: list = []
        self.ci = 0
        self.trig_since_rebuild = 0
        self.covered = 0  # host-only tokens visited since the last rebuild (minus host evictions)
        self.evicted_tok = 0  # host tokens evicted since the last pass (evict_host hook)
        self.new_leaves: Dict[int, Any] = {}
        self.new_cap = int(os.getenv("SGLANG_HICACHE_L3_DEMOTE_NEW_CAP", "65536"))
        hl = self.tc.evictable_host_leaves
        orig = self.tc._update_evictable_leaf_sets

        def _upd(node, _orig=orig, _self=self, _hl=hl):
            was = node in _hl
            _orig(node)
            if not was and node in _hl and len(_self.new_leaves) < _self.new_cap:
                _self.new_leaves[node.id] = node

        self.tc._update_evictable_leaf_sets = _upd
        self.inflight: Dict[int, int] = {}  # refresh op id -> tokens
        self.inflight_tok = 0
        self.age_hist = [0] * (len(_AGE_EDGES) + 1)  # last bucket: never put on record
        self.ms_hist = [0] * len(_MS_EDGES)
        self.st = dict(passes=0, trig=0, walked_nodes=0, walked_tok=0, dev_skip=0, fresh_nodes=0,
                       fresh_tok=0, ref_nodes=0, ref_tok=0, ref_kv_only=0, ref_none=0, skip_qcap_nodes=0,
                       skip_qcap_tok=0, ack=0, ack_tok=0, ack_short=0, put_rec=0, restarts=0,
                       new_leaf=0, anc=0, locked_skip=0, done_skip=0, ms_sum=0.0, ms_max=0.0, sync_ms_sum=0.0, sync_ms_max=0.0, err=0)
        self._t_log = time.monotonic()
        self.backend = getattr(cache.cache_controller, "storage_backend", None)
        if self.backend is not None:
            # mooncake_store attributes refresh ops (stats only) by their first KV page key.
            self.backend.__dict__.setdefault("_dr_refresh_keys", set())
        logger.info(
            "[w26-dr] demote refresh on pp%s: min_age=%.0fs qcap=%d low=%.2f high=%.2f every=%d max_scan=%d "
            "rebuild=%d kv_only_internal=%d touch_on_write=%s backend=%s",
            cache.pp_rank, self.min_age_ms / 1000, self.qcap, self.lo, self.hi, self.every, self.max_scan,
            self.rebuild_every, int(self.kv_only_internal), os.getenv("SGLANG_HICACHE_L3_TOUCH_ON_WRITE", "0"),
            type(self.backend).__name__)

    # ---- hooks from unified_radix_cache ----------------------------------------------------
    def note_host_evicted(self, tokens: int) -> None:
        self.evicted_tok += int(tokens)

    def on_backup_ack(self, op_id: int, node_id: Optional[int], short: bool) -> None:
        """Every storage write ack (write_through put and refresh). Rank-agreed order and verdict."""
        try:
            k = self.inflight.pop(op_id, None)
            if k is not None:
                self.inflight_tok -= k
                self.st["ack"] += 1
                self.st["ack_tok"] += k
                if short:
                    self.st["ack_short"] += 1
            if node_id is None:
                return
            try:
                node = self.tc.node_by_id(node_id)
            except Exception:
                return
            # A short write leaves the tail un-backed: forget the put time so the next pass re-writes it.
            node._dr_put = None if short else self.clock_ms
            if short:
                node._dr_epoch = None  # dr3: a short refresh may run again in this residency
            self.st["put_rec"] += 1
        except Exception as e:
            self._err("ack", e)

    # ---- the pass (once per synced writing_check) ------------------------------------------
    def maybe_refresh(self) -> None:
        self.tick += 1
        if self.tick % self.every:
            return
        t0 = time.perf_counter()
        try:
            self._pass()
        except Exception as e:
            self._err("pass", e)
        finally:
            ms = (time.perf_counter() - t0) * 1e3
            st = self.st
            st["passes"] += 1
            st["ms_sum"] += ms
            st["ms_max"] = max(st["ms_max"], ms)
            for i, e in enumerate(_MS_EDGES):
                if ms <= e:
                    self.ms_hist[i] += 1
                    break
            self._maybe_log()

    def _pass(self) -> None:
        cc = self.c.cache_controller
        host = cc.mem_pool_host
        size = int(host.size)
        avail = int(host.available_size())
        target = max(0, int(self.hi * size) - avail) if avail < self.lo * size else 0
        vote = torch.tensor([int(time.monotonic() * 1000), target], dtype=torch.int64)
        ts = time.perf_counter()
        self.c._all_reduce(vote, torch.distributed.ReduceOp.MIN)  # PP0's values on every rank
        sms = (time.perf_counter() - ts) * 1e3
        self.st["sync_ms_sum"] += sms
        self.st["sync_ms_max"] = max(self.st["sync_ms_max"], sms)
        now_ms, target = (int(x) for x in vote.tolist())
        self.clock_ms = now_ms
        evicted, self.evicted_tok = self.evicted_tok, 0
        if target <= 0:
            self.cand = []
            self.ci = 0
            self.covered = 0
            self.new_leaves.clear()
            return
        st = self.st
        st["trig"] += 1
        self.trig_since_rebuild += 1
        self.covered = max(0, self.covered - evicted)
        ids = []
        seen = set()
        hl = self.tc.evictable_host_leaves
        if self.new_leaves:  # new H-leaves first (demoted chains, parents of evicted leaves)
            fresh = [n for n in self.new_leaves.values() if n in hl]
            self.new_leaves.clear()
            fresh.sort(key=lambda n: (self.prio(n), n.id))
            for n in fresh:
                st["new_leaf"] += 1
                self._chain(n, now_ms, ids, seen)
        if self.covered < target:
            if (not self.cand) or self.trig_since_rebuild >= self.rebuild_every or (
                self.ci >= len(self.cand) and self.trig_since_rebuild >= 8
            ):
                st["restarts"] += 1
                self.cand = heapq.nsmallest(4 * self.max_scan, hl, key=lambda n: (self.prio(n), n.id))
                self.ci = 0
                self.covered = 0
                self.trig_since_rebuild = 0
            scanned = 0
            while self.ci < len(self.cand) and scanned < self.max_scan and self.covered < target:
                n = self.cand[self.ci]
                self.ci += 1
                scanned += 1
                if n in hl:
                    self._chain(n, now_ms, ids, seen)
        if ids:
            self.npass += 1
            self.dig = zlib.crc32(",".join(map(str, ids)).encode(), self.dig)
            if self.dig_every > 0 and self.npass % self.dig_every == 1:
                logger.info("[w26-dr] digest pp%s n=%d dig=%08x nodes=%d covered=%d target=%d",
                            self.c.pp_rank, self.npass, self.dig, len(ids), self.covered, target)

    def _chain(self, leaf, now_ms: int, ids: list, seen: set) -> None:
        """Visit an H-leaf and its host-only ancestors (leaf first, head last: the head is
        stamped last, so in an LRU L3 it outlives its tail)."""
        root = self.tc.root_node
        x = leaf
        first = True
        while x is not None and x is not root and x.evicted and x.backuped:
            if x.id in seen:
                break
            seen.add(x.id)
            if not first:
                self.st["anc"] += 1
            first = False
            if x.component_data[self.ct].host_lock_ref > 0:
                self.st["locked_skip"] += 1  # being written / loaded / pinned: not a victim now
            else:
                self._visit(x, now_ms, ids)
            x = x.parent

    def _visit(self, x, now_ms: int, ids: list) -> None:
        """A host-only node next in line for host eviction: refresh it unless fresh / over qcap."""
        st = self.st
        tok = len(x.key)
        self.covered += tok
        st["walked_nodes"] += 1
        st["walked_tok"] += tok
        # dr3 (after 9104): refresh once per host residency. A node already refreshed since its
        # last use (eviction priority = last_access_time counter unchanged) is skipped; 9104 (ma5)
        # re-touched every host-resident node every MIN_AGE while the host sat under LOW, which
        # spends L3 recency on pages that are not at risk (they are still on the host).
        pr = self.prio(x)
        if getattr(x, "_dr_epoch", None) == pr:
            st["done_skip"] += 1
            return
        put = getattr(x, "_dr_put", None)
        age = None if put is None else now_ms - put
        if age is not None and age < self.min_age_ms:
            st["fresh_nodes"] += 1
            st["fresh_tok"] += tok
            return
        if self.inflight_tok + tok > self.qcap:
            st["skip_qcap_nodes"] += 1
            st["skip_qcap_tok"] += tok
            return
        kv_only = self.kv_only_internal and len(x.children) > 0
        refset = None if self.backend is None else self.backend.__dict__.get("_dr_refresh_keys")
        if refset is not None and x.hash_value:
            if len(refset) > 100000:
                refset.clear()
            refset.add(x.hash_value[0])
        op = self.c._dr_write_backup(x.id, kv_only)
        x._dr_put = now_ms  # do not pick it again before its ack re-stamps it
        x._dr_epoch = pr
        if op is None:
            st["ref_none"] += 1
            return
        self.inflight[op] = tok
        self.inflight_tok += tok
        st["ref_nodes"] += 1
        st["ref_tok"] += tok
        st["ref_kv_only"] += int(kv_only)
        b = len(_AGE_EDGES)
        if age is not None:
            for i, e in enumerate(_AGE_EDGES):
                if age <= e * 1000:
                    b = i
                    break
        self.age_hist[b] += tok
        ids.append(x.id)

    # ---- logging ----------------------------------------------------------------------------
    def _maybe_log(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._t_log < self.log_s:
            return
        self._t_log = now
        st = self.st
        try:
            host = self.c.cache_controller.mem_pool_host
            avail, size = int(host.available_size()), int(host.size)
        except Exception:
            avail = size = -1
        bs = dict(getattr(self.backend, "_dr_st", None) or {})
        logger.info(
            "[w26-dr] pp%s passes=%d trig=%d pass_ms avg=%.3f p99<=%s max=%.1f sync_ms avg=%.3f max=%.1f | "
            "walked=%d nodes %d tok dev_skip=%d fresh=%d nodes %d tok | refresh=%d nodes %d tok kv_only=%d none=%d "
            "inflight=%d/%d tok ack=%d/%d tok short=%d | skipped_qcap=%d nodes %d tok | rebuilds=%d cand=%d "
            "put_rec=%d new_leaf=%d anc=%d locked_skip=%d done_skip=%d | put_age_tok(<=30,60,120,240,480,900,1800,inf,unk)=%s | avail=%d/%d n=%d dig=%08x err=%d | "
            "store set_ops=%s refresh_ops=%s refresh_exist=%s refresh_put=%s other_present=%s touch=%s keys %s ms %.0f "
            "tow=%s keys %s ms %.0f desc_api=%s touch_err=%s | v1 %s",
            self.c.pp_rank, st["passes"], st["trig"], st["ms_sum"] / max(1, st["passes"]),
            _pct(self.ms_hist, _MS_EDGES, 0.99), st["ms_max"], st["sync_ms_sum"] / max(1, st["passes"]),
            st["sync_ms_max"], st["walked_nodes"], st["walked_tok"], st["dev_skip"], st["fresh_nodes"],
            st["fresh_tok"], st["ref_nodes"], st["ref_tok"], st["ref_kv_only"], st["ref_none"],
            len(self.inflight), self.inflight_tok, st["ack"], st["ack_tok"], st["ack_short"],
            st["skip_qcap_nodes"], st["skip_qcap_tok"], st["restarts"], len(self.cand), st["put_rec"],
            st["new_leaf"], st["anc"], st["locked_skip"], st["done_skip"],
            ",".join(map(str, self.age_hist)), avail, size, self.npass, self.dig, st["err"],
            bs.get("set_ops"), bs.get("ref_ops"), bs.get("ref_present"), bs.get("ref_missing"),
            bs.get("other_present"), bs.get("touch_calls"), bs.get("touch_keys"), bs.get("touch_ms", 0.0),
            bs.get("tow_calls"), bs.get("tow_keys"), bs.get("tow_ms", 0.0), bs.get("desc_api"), bs.get("touch_err"),
            " ".join(f"{k[3:]}={v}" for k, v in sorted(bs.items()) if k.startswith("v1_")))

    def _err(self, where, e) -> None:
        self.st["err"] += 1
        if self.st["err"] <= 5:
            logger.warning("[w26-dr] %s error: %r", where, e, exc_info=True)
