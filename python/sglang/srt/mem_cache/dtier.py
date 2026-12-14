"""dtier P1: an evict-only prefill tier on the Mooncake L3 path.

TRTGAP serving/dtier DESIGN §1/§4 with BOE-SHORTFALL §3 fixes 1-5:
1. Copy every host victim in eviction order, cascaded parents included: the
   Rust ``host_eviction_candidates_cascade`` walk is ``drive_host_eviction``'s
   own order, run without freeing.
2. Every eviction writes. A victim whose pages the tier already holds only moves
   them to the tier's newest end; the rest is written. No write-once set.
3. Each written node carries its Mamba state (side states included). The Mamba
   host LRU's next victims are copied ahead too, with the KV a tier read needs to
   restore that state (the node and its stateless ancestors).
4. The tier is P's own index: page hash -> KV / state flags, LRU over a fixed
   byte slice. The storage hit query reads it (no ExistKey round trip) and the
   scheduler's is_backuped gate is off.
5. Never block eviction: the backup thread copies ahead from the host pool with
   no host lock. A copy whose host slots were freed before its ack is dropped;
   a victim evicted without a finished copy is counted lost (``dtier_lost``).

Everything runs on the scheduler thread except ``query`` (prefetch thread),
which only reads ``index``.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.mem_cache.unified_cache.components import (
    CacheTransferPhase,
    ComponentType,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)

DTIER_ON = os.environ.get("SGLANG_DTIER", "0") == "1"
KV, STATE = 1, 2
_MAX_NODES = 4096
_REMOVE_TRIES = 3


@dataclass
class _Op:
    kv_hashes: list
    kv_slots: Optional[torch.Tensor]
    kv_gen: Optional[torch.Tensor]
    state_hash: Optional[str]
    state_slots: Optional[torch.Tensor]
    state_gen: Optional[torch.Tensor]
    remove_keys: list
    t0: float


def _unit_bytes(pool, page_size: int) -> int:
    """Bytes one tier page (KV-indexed pools) or one state (Mamba) moves."""
    from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool

    if isinstance(pool, DeepSeekV4PagedHostPool):
        return pool.layer_num * pool.item_bytes
    if isinstance(pool, MambaPoolHost):
        return pool.size_per_token  # one state slot, side states included
    return pool.size_per_token * page_size


class DTier:
    def __init__(self, cache: UnifiedRadixCache):
        cc = cache.cache_controller
        group = cc.mem_pool_host
        self.cache, self.cc, self.tc = cache, cc, cache.tree_core
        self.ps = cache.page_size
        if cache.tp_world_size > 1:
            raise NotImplementedError("dtier P1 runs TP1 prefill workers only")
        self.cap = int(float(os.environ.get("SGLANG_DTIER_BYTES", "116.3e9")))
        self.ahead_tokens = int(os.environ.get("SGLANG_DTIER_AHEAD_TOKENS", "422000"))
        self.log_s = float(os.environ.get("SGLANG_DTIER_LOG_S", "30"))
        # Near full, the window is also re-walked at this period, so victims the
        # eviction-driven walks missed (bursts, cascades) get their copy ahead.
        self.walk_s = float(os.environ.get("SGLANG_DTIER_WALK_S", "1"))

        kv = group.entry_map[PoolName.KV].host_pool
        mamba_entry = group.entry_map.get(PoolName.MAMBA)
        self.mamba = mamba_entry.host_pool if mamba_entry is not None else None
        self.kv_pool = kv
        kv.dtier_gen = torch.zeros(kv.size + kv.page_size, dtype=torch.int32)
        if self.mamba is not None:
            self.mamba.dtier_gen = torch.zeros(
                self.mamba.size + self.mamba.page_size, dtype=torch.int32
            )
        specs = cache.sidecar_pool_specs
        self.kv_side = [s.pool_name for s in specs if s.indices_from_pool == PoolName.KV]
        self.state_side = [
            s.pool_name for s in specs if s.indices_from_pool == PoolName.MAMBA
        ]
        other = [s for s in specs if s.indices_from_pool not in (PoolName.KV, PoolName.MAMBA)]
        if other:
            raise NotImplementedError(f"dtier: sidecar pools {other}")
        self.kv_page_bytes = _unit_bytes(kv, self.ps) + sum(
            _unit_bytes(group.entry_map[n].host_pool, self.ps) for n in self.kv_side
        )
        self.state_bytes = (
            _unit_bytes(self.mamba, 1)
            + sum(_unit_bytes(group.entry_map[n].host_pool, 1) for n in self.state_side)
            if self.mamba is not None
            else 0
        )
        frac = float(os.environ.get("SGLANG_DTIER_STATE_AHEAD_FRAC", "0.04"))
        self.state_ahead = (
            max(1, math.ceil(frac * self.mamba.size)) if self.mamba is not None else 0
        )

        self.index: OrderedDict[str, int] = OrderedDict()
        self.used = 0
        self.inflight_kv: dict[str, int] = {}
        self.inflight_state: dict[str, int] = {}
        self.ops: dict[int, _Op] = {}
        self.removes: list[str] = []
        self.remove_tries: dict[str, int] = {}
        self.walked = False
        self.t_walk = 0.0
        self.since_full = 0
        self.since_state = 0
        # hash -> monotonic time a copy of it was found torn (slots freed mid-copy)
        self.dead_at: dict[str, float] = {}
        self.st: Counter = Counter()
        self.t_log = time.monotonic()
        cc.dtier_index = self
        self.tc.set_dtier_evict_log(True)
        logger.info(
            "DTIER_INIT cap=%.2fGB kv_page_bytes=%d state_bytes=%d ahead_tokens=%d "
            "state_ahead=%d (of %d host states) kv_side=%s state_side=%s",
            self.cap / 1e9,
            self.kv_page_bytes,
            self.state_bytes,
            self.ahead_tokens,
            self.state_ahead,
            self.mamba.size if self.mamba is not None else 0,
            [str(n) for n in self.kv_side],
            [str(n) for n in self.state_side],
        )

    # ---- prefetch thread ----

    def query(self, hashes, transfers) -> PoolTransferResult:
        """batch_exists_v2's answer from the index: KV pages are the leading run
        with a KV copy; a trailing-state pool restores at page p when p's hash
        has a state copy; KV-indexed pools are written with their KV page."""
        idx = self.index
        kv = 0
        for h in hashes:
            if idx.get(h, 0) & KV:
                kv += 1
            else:
                break
        hit_count = {PoolName.KV: kv} if kv else {}
        restorable = list(range(1, kv + 1))
        if not restorable:
            return PoolTransferResult(0, hit_count, [])
        for t in transfers or ():
            if t.indices_from_pool == PoolName.KV:
                hit_count[t.name] = kv
                continue
            if t.hit_policy != PoolHitPolicy.TRAILING_PAGES:
                raise NotImplementedError(f"dtier query: pool {t.name} {t.hit_policy}")
            ok = {p for p in restorable if idx.get(hashes[p - 1], 0) & STATE}
            if ok:
                hit_count[t.name] = max(ok)
            restorable = [p for p in restorable if p in ok]
        return PoolTransferResult(restorable[-1] if restorable else 0, hit_count, restorable)

    # ---- scheduler thread: eviction hooks ----

    def tick(self) -> None:
        """Every scheduler pass: re-walk near full, at most once per walk_s."""
        now = time.monotonic()
        if now - self.t_walk >= self.walk_s:
            self.t_walk = now
            if self.kv_pool.available_size() < self.ahead_tokens:
                self._walk_full()
            if self.state_ahead and self.mamba.available_size() < self.state_ahead:
                self._walk_state()
        if now - self.t_log >= self.log_s:
            self.log()

    def before_evict(self) -> None:
        if not self.walked:
            self.walked = True
            self._walk_full()
            self._walk_state()

    def after_evict(self) -> None:
        idx = self.index
        for _nid, tok, kind, hashes in self.tc.take_dtier_evict_log():
            if kind != 2:
                # Host leaf: its pages leave the host now. Saved = in the tier.
                self.st["victim_tok"] += tok
                self.since_full += tok
                held = 0
                for h in hashes:
                    if idx.get(h, 0) & KV:
                        idx.move_to_end(h)  # evicted again: newest in the tier
                        held += 1
                    elif h in self.inflight_kv:
                        self.st["lost_inflight_tok"] += self.ps
                saved = min(tok, held * self.ps)
                self.st["saved_tok"] += saved
                self.st["lost_tok"] += tok - saved
            if kind != 0 and hashes:
                self.since_state += 1
                self.st["victim_states"] += 1
                h = hashes[-1]
                if idx.get(h, 0) & STATE:
                    idx.move_to_end(h)
                    self.st["saved_states"] += 1
                else:
                    self.st["lost_states"] += 1
                    self.st["lost_inflight_states"] += int(h in self.inflight_state)
        if self.since_full >= self.ahead_tokens // 8:
            self._walk_full()
        if self.state_ahead and self.since_state >= max(1, self.state_ahead // 8):
            self._walk_state()

    # ---- copy-ahead ----

    def _covered(self, last: str, has_state: bool) -> bool:
        """The node's last page (and its state, if on host) is in the tier or
        on its way; earlier pages went with the same copy."""
        flags = self.index.get(last, 0)
        return (flags & KV or last in self.inflight_kv) and (
            not has_state
            or self.mamba is None
            or flags & STATE
            or last in self.inflight_state
        )

    def _walk_full(self) -> None:
        """Copy the next ahead_tokens of Full host victims, parents included."""
        t0 = time.perf_counter()
        for nid, _tok, has_state, last in self.tc.host_eviction_candidates_cascade(
            self.ahead_tokens, _MAX_NODES
        ):
            if last and not self._covered(last, has_state):
                self._copy(nid, with_state=True)
        self.since_full = 0
        self.t_walk = time.monotonic()
        self.st["walks_full"] += 1
        self.st["walk_us"] += int((time.perf_counter() - t0) * 1e6)

    def _walk_state(self) -> None:
        """Copy the Mamba host LRU's next victims with the KV that restores them."""
        if not self.state_ahead:
            return
        t0 = time.perf_counter()
        tc = self.tc
        for nid, _tok, _s, last in tc.mamba_host_eviction_candidates(self.state_ahead):
            if not last or self._covered(last, True):
                continue
            self._copy(nid, with_state=True)
            for anc in tc.dtier_state_kv_chain(nid, 64)[1:]:
                self._copy(anc, with_state=False)
        self.since_state = 0
        self.st["walks_state"] += 1
        self.st["walk_us"] += int((time.perf_counter() - t0) * 1e6)

    def _copy(self, nid, with_state: bool) -> None:
        spec = self.tc.build_storage_backup_spec(nid, False)
        if spec is None:
            return
        hashes = spec.hash_value or []
        host = spec.host_value
        ps = self.ps
        if not hashes or len(host) != len(hashes) * ps:
            self.st["skip_unaligned"] += 1
            return
        idx, infl = self.index, self.inflight_kv
        miss = [i for i, h in enumerate(hashes) if not (idx.get(h, 0) & KV) and h not in infl]
        mamba_xfer = None
        if with_state and self.mamba is not None:
            h = hashes[-1]
            if not (idx.get(h, 0) & STATE) and h not in self.inflight_state:
                for xfers in spec.comp_xfers.values():
                    for x in xfers:
                        if x.name == PoolName.MAMBA and x.host_indices is not None:
                            mamba_xfer = x
        if not miss and mamba_xfer is None:
            return
        kv_hashes = [hashes[i] for i in miss]
        if miss:
            pages = host.reshape(-1, ps)[torch.tensor(miss, dtype=torch.int64)]
            host_idx = pages.reshape(-1)
            kv_slots = pages[:, 0].clone()
            kv_gen = self.kv_pool.dtier_gen[kv_slots].clone()
        else:
            host_idx = torch.empty(0, dtype=torch.int64)
            kv_slots = kv_gen = None
        kv_xfer = PoolTransfer(name=PoolName.KV, host_indices=host_idx, keys=kv_hashes)
        comp = {} if mamba_xfer is None else {ComponentType.MAMBA: [mamba_xfer]}
        side = self.cache._build_sidecar_transfers(
            CacheTransferPhase.BACKUP_STORAGE, kv_xfer, comp
        )
        if not miss:
            side = [x for x in side if x.indices_from_pool != PoolName.KV]
        transfers = ([mamba_xfer] if mamba_xfer is not None else []) + side
        state_hash = state_slots = state_gen = None
        if mamba_xfer is not None:
            state_hash = hashes[-1]
            state_slots = mamba_xfer.host_indices.clone()
            state_gen = self.mamba.dtier_gen[state_slots].clone()
        removes, self.removes = self.removes, []
        op = self.cc.write_storage_dtier(host_idx, kv_hashes, transfers or None, removes)
        self.ops[op.id] = _Op(
            kv_hashes, kv_slots, kv_gen, state_hash, state_slots, state_gen, removes,
            time.perf_counter(),
        )
        for h in kv_hashes:
            infl[h] = op.id
        if state_hash is not None:
            self.inflight_state[state_hash] = op.id
        self.st["issued_ops"] += 1
        self.st["issued_pages"] += len(kv_hashes)
        self.st["issued_states"] += int(state_hash is not None)

    # ---- scheduler thread: backup acks ----

    def on_ack(self, operation) -> bool:
        """Consume a tier copy's ack; False if it is not a tier op."""
        op = self.ops.pop(operation.id, None)
        if op is None:
            return operation.dtier
        st, idx = self.st, self.index
        rcs = operation.dtier_remove_rc
        rcs = list(rcs) + [-1] * (len(op.remove_keys) - len(rcs))
        for key, rc in zip(op.remove_keys, rcs):
            if rc == 0:
                st["removed_objs"] += 1
                self.remove_tries.pop(key, None)
            else:
                n = self.remove_tries.get(key, 0) + 1
                if n < _REMOVE_TRIES:
                    self.remove_tries[key] = n
                    self.removes.append(key)
                else:
                    self.remove_tries.pop(key, None)
                    st["remove_failed_objs"] += 1
        if op.kv_hashes:
            gen_ok = (self.kv_pool.dtier_gen[op.kv_slots] == op.kv_gen).tolist()
            dead = []
            for h, put_ok, live in zip(op.kv_hashes, operation.dtier_kv_ok, gen_ok):
                if self.inflight_kv.get(h) == operation.id:
                    del self.inflight_kv[h]
                if put_ok and live:
                    flags = idx.get(h, 0)
                    if not flags & KV:
                        self.used += self.kv_page_bytes
                    idx[h] = flags | KV
                    idx.move_to_end(h)
                    st["written_pages"] += 1
                elif not live:
                    self.dead_at[h] = time.monotonic()
                    if put_ok:
                        dead.append(h)
                    st["dropped_pages"] += 1  # host slot freed while copying
                else:
                    st["failed_pages"] += 1
            if dead:
                self.removes += self._keys(dead, [])
        if op.state_hash is not None:
            h = op.state_hash
            if self.inflight_state.get(h) == operation.id:
                del self.inflight_state[h]
            live = bool((self.mamba.dtier_gen[op.state_slots] == op.state_gen).all())
            if operation.dtier_state_ok and live:
                flags = idx.get(h, 0)
                if not flags & STATE:
                    self.used += self.state_bytes
                idx[h] = flags | STATE
                idx.move_to_end(h)
                st["written_states"] += 1
            elif not live:
                self.dead_at[h] = time.monotonic()
                if operation.dtier_state_ok:
                    self.removes += self._keys([], [h])
                st["dropped_states"] += 1
            else:
                st["failed_states"] += 1
        st["io_us"] += int(operation.dtier_io_s * 1e6)
        st["acked_ops"] += 1
        self._fit()
        return True

    def read_suspect(self, operation) -> bool:
        """Post-read check: a page or state the read may have met while a copy
        of it was in flight, or torn since the prefetch began, voids the read
        (the request recomputes). Content-addressed keys make the rest exact."""
        t0 = operation.start_time
        dead, ikv, ist = self.dead_at, self.inflight_kv, self.inflight_state
        bad = any(h in ikv or h in ist or dead.get(h, 0.0) >= t0 for h in operation.hash_value)
        if bad:
            self.st["read_suspect"] += 1
        if len(dead) > 65536:
            horizon = time.monotonic() - 600
            self.dead_at = {h: t for h, t in dead.items() if t >= horizon}
        return bad

    def _fit(self) -> None:
        """Hold the slice: drop the oldest tier pages and remove their objects."""
        idx = self.index
        while self.used > self.cap and idx:
            h, flags = idx.popitem(last=False)
            if flags & KV:
                self.used -= self.kv_page_bytes
                self.st["tier_evicted_pages"] += 1
            if flags & STATE:
                self.used -= self.state_bytes
                self.st["tier_evicted_states"] += 1
            self.removes += self._keys([h] if flags & KV else [], [h] if flags & STATE else [])

    def _keys(self, kv_hashes, state_hashes) -> list:
        return self.cc.storage_backend.dtier_object_keys(
            kv_hashes, self.kv_side, state_hashes, [PoolName.MAMBA, *self.state_side]
        )

    def reset(self) -> None:
        """Flush: the host pool is cleared without frees and its copies dropped;
        the tier (index + store) stays, as an L3 does."""
        for op in self.ops.values():
            self.removes += self._keys(
                op.kv_hashes, [op.state_hash] if op.state_hash is not None else []
            )
        self.ops.clear()
        self.inflight_kv.clear()
        self.inflight_state.clear()
        self.walked = False
        self.since_full = self.since_state = 0
        self.tc.set_dtier_evict_log(True)

    def log(self) -> None:
        self.t_log = time.monotonic()
        st = self.st
        vt = st["victim_tok"]
        logger.info(
            "DTIER used=%.2fGB pages=%d inflight_ops=%d victim_tok=%d saved_tok=%d "
            "lost_tok=%d lost_inflight_tok=%d dtier_lost=%.4f victim_states=%d "
            "lost_states=%d issued_pages=%d written_pages=%d dropped_pages=%d "
            "failed_pages=%d issued_states=%d written_states=%d dropped_states=%d "
            "failed_states=%d tier_evicted_pages=%d tier_evicted_states=%d "
            "removed_objs=%d remove_failed_objs=%d pending_removes=%d walks_full=%d "
            "walks_state=%d walk_ms=%.1f io_s=%.1f acked_ops=%d skip_unaligned=%d "
            "saved_states=%d lost_inflight_states=%d read_suspect=%d",
            self.used / 1e9,
            len(self.index),
            len(self.ops),
            vt,
            st["saved_tok"],
            st["lost_tok"],
            st["lost_inflight_tok"],
            st["lost_tok"] / vt if vt else 0.0,
            st["victim_states"],
            st["lost_states"],
            st["issued_pages"],
            st["written_pages"],
            st["dropped_pages"],
            st["failed_pages"],
            st["issued_states"],
            st["written_states"],
            st["dropped_states"],
            st["failed_states"],
            st["tier_evicted_pages"],
            st["tier_evicted_states"],
            st["removed_objs"],
            st["remove_failed_objs"],
            len(self.removes),
            st["walks_full"],
            st["walks_state"],
            st["walk_us"] / 1e3,
            st["io_us"] / 1e6,
            st["acked_ops"],
            st["skip_unaligned"],
            st["saved_states"],
            st["lost_inflight_states"],
            st["read_suspect"],
        )
