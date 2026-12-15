"""Write a capped Mamba host state to L3 storage before the path cap frees it.

With SGLANG_MAMBA_PATH_CAP_COUNTS_HOST, the per-path cap
(--mamba-max-states-per-path) frees the host copy of an over-cap state
directly, so a later request that resumes from that state misses it in L3
unless the write-behind happened to write it first.

SGLANG_K31_L3_WB_STATE_PIN_SEL=N (0 = off) selects the states whose node spans
at least N tokens. Before the cap runs on a path, every selected state the cap
is predicted to free, and that storage does not hold yet, is written to
storage together with its node's KV; the backup op host-locks the node. While
such a write is in flight, the cap on any path through that node counts
device copies only, so it frees no other host copy in the locked node's
place. At the write's ACK, after the ACK has added the written keys to the
storage beliefs, the full cap runs again for those paths and frees the state,
which storage now holds. Which states the cap frees does not change; a
selected state is freed after its write instead of before.

Every input is rank-replicated (the tree, the storage beliefs, and ACKs that
all ranks drain at the same step), as for the write-behind.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from typing import TYPE_CHECKING, Optional

from sglang.srt.environ import envs
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.unified_cache.components.base import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
    BaseEvictionResult,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)

MAMBA = ComponentType.MAMBA
STAT_KEYS = (
    "ops",  # storage writes issued for a selected state
    "tokens",  # node tokens of those writes
    "covered",  # selected, but storage already held the node (no write)
    "short",  # predicted free on a node shorter than the selector
    "no_host_state",  # predicted free with no host state to write
    "inflight_full",  # selected, but the in-flight limit was reached
    "inflight_other",  # selected, but another storage write of the node is in flight
    "not_issued",  # the write call issued nothing
    "caps_device_only",  # cap calls that counted device copies only
    "acks",  # ACKs of pin writes
    "acks_state_failed",  # of those, ACKs without the state written in full
    "reruns",  # full caps run again at an ACK
    "tail_gone",  # a waiting path's tail no longer existed at the ACK
    "us",  # scheduler time in the cap hook and the ACK hook, microseconds
)


class L3StatePinSel:
    def __init__(self, cache: "UnifiedRadixCache", min_tokens: int, max_inflight: int):
        self.cache = cache
        self.min_tokens = min_tokens
        self.max_inflight = max(1, max_inflight)
        self.op_node: dict[int, int] = {}
        self.node_op: dict[int, int] = {}
        self.waiters: dict[int, set[int]] = {}
        self.counts: Counter = Counter()

    @classmethod
    def create(cls, cache: "UnifiedRadixCache") -> Optional["L3StatePinSel"]:
        min_tokens = envs.SGLANG_K31_L3_WB_STATE_PIN_SEL.get()
        if min_tokens <= 0:
            return None
        if not (
            getattr(cache, "_mamba_path_cap_counts_host", False)
            and cache.cache_controller is not None
            and cache.cache_controller.enable_storage
            and cache.host_memory_mode == "cache"
        ):
            logger.info(
                "SGLANG_K31_L3_WB_STATE_PIN_SEL ignored: it needs "
                "SGLANG_MAMBA_PATH_CAP_COUNTS_HOST in effect, a HiCache host tier "
                "in cache mode and a storage backend"
            )
            return None
        max_inflight = envs.SGLANG_K31_L3_WB_STATE_PIN_SEL_MAX_INFLIGHT.get()
        pin = cls(cache, min_tokens, max_inflight)
        logger.info(
            "HiCache L3 state pin sel: on, min node tokens %d, max in flight %d",
            pin.min_tokens,
            pin.max_inflight,
        )
        return pin

    # ---- the path-cap action ----

    def on_path_cap(self, tail_id: int) -> None:
        """Replaces the cap call of MambaEvictExcessPathStates(tail_id)."""
        t0 = time.perf_counter()
        try:
            self._on_path_cap(tail_id)
        finally:
            self.counts["us"] += int((time.perf_counter() - t0) * 1e6)

    def _on_path_cap(self, tail_id: int) -> None:
        path = self._path(tail_id)
        if path is None:
            self.counts["tail_gone"] += 1
            return
        self._pin_predicted_frees(path)
        blocking = sorted(
            {self.node_op[p.node_id] for p in path if p.node_id in self.node_op}
        )
        if blocking:
            for op_id in blocking:
                self.waiters[op_id].add(tail_id)
            self.counts["caps_device_only"] += 1
            self._run_cap(tail_id, count_host=False)
        else:
            self._run_cap(tail_id, count_host=True)

    def on_backup_ack(self, operation) -> None:
        """Called for every drained storage-backup ACK, after its host lock is
        released and its keys are added to the storage beliefs."""
        node_id = self.op_node.pop(operation.id, None)
        if node_id is None:
            return
        t0 = time.perf_counter()
        try:
            self._on_ack(operation, node_id)
        finally:
            self.counts["us"] += int((time.perf_counter() - t0) * 1e6)

    def _on_ack(self, operation, node_id: int) -> None:
        del self.node_op[node_id]
        self.counts["acks"] += 1
        if not self._state_written(operation):
            self.counts["acks_state_failed"] += 1
        for tail_id in sorted(self.waiters.pop(operation.id, ())):
            self.counts["reruns"] += 1
            self._on_path_cap(tail_id)

    def stats(self) -> dict:
        out = {f"pin_sel_{k}": self.counts[k] for k in STAT_KEYS}
        out["pin_sel_inflight"] = len(self.op_node)
        return out

    # ---- internals ----

    def _path(self, tail_id: int):
        try:
            (path,) = self.cache.tree_core.collect_path_info([tail_id])
        except KeyError:
            return None
        if not path or path[-1].node_id != tail_id:
            return None
        return path

    def _has_state(self, node_id: int) -> bool:
        tc = self.cache.tree_core
        return tc.get_component_device_value(
            node_id, MAMBA
        ) is not None or tc.component_has_host_value_only(node_id, MAMBA)

    def _pin_predicted_frees(self, path) -> None:
        """Write the selected states the served cap walk would free: walking from
        the root, the first `excess` holders other than the tail that are not
        forks. Device and host locks are not visible here; a node the walk then
        skips was written early, and a node it frees instead goes as served.
        A node that another storage write (write-behind, tombstone) already has
        in flight is host-locked by it: the walk keeps its host copy and counts
        the node only if it frees a device copy there. It is not written twice;
        a later cap writes or frees it after that write's ACK."""
        cap = self.cache.components[MAMBA].mamba_max_states_per_path
        if cap < 0:
            return
        holders = [p for p in path if self._has_state(p.node_id)]
        excess = len(holders) - cap
        tail_id = path[-1].node_id
        tc = self.cache.tree_core
        busy = {node_id for node_id, _ in self.cache.ongoing_backup.values()}
        for p in holders:
            if excess <= 0 or p.node_id == tail_id:
                break
            if p.num_children != 1:
                continue
            if p.node_id in busy and p.node_id not in self.node_op:
                self.counts["inflight_other"] += 1
                if tc.get_component_device_value(p.node_id, MAMBA) is not None:
                    excess -= 1
                continue
            excess -= 1
            if p.path_end - p.path_start < self.min_tokens:
                self.counts["short"] += 1
                continue
            if p.node_id in self.node_op:
                continue
            if len(self.op_node) >= self.max_inflight:
                self.counts["inflight_full"] += 1
                continue
            self._pin(p)

    def _pin(self, p) -> None:
        cache = self.cache
        spec = cache.tree_core.build_storage_backup_spec(
            p.node_id, cache.hicache_storage_pass_prefix_keys
        )
        if spec is None or not any(
            x.name == PoolName.MAMBA for xs in spec.comp_xfers.values() for x in xs
        ):
            self.counts["no_host_state"] += 1
            return
        if cache._storage_backup_is_covered(spec):
            self.counts["covered"] += 1
            return
        op_id = cache._write_backup_storage(p.node_id, ledger_reason="state_pin_sel")
        if op_id is None:
            self.counts["not_issued"] += 1
            return
        self.op_node[op_id] = p.node_id
        self.node_op[p.node_id] = op_id
        self.waiters[op_id] = set()
        self.counts["ops"] += 1
        self.counts["tokens"] += p.path_end - p.path_start

    def _run_cap(self, tail_id: int, *, count_host: bool) -> None:
        """The served MambaEvictExcessPathStates body; count_host=False runs the
        walk with host copies left out of the count (and kept)."""
        cache = self.cache
        tc = cache.tree_core
        result = BaseEvictionResult()
        if not count_host:
            tc.set_mamba_path_cap_counts_host(False)
        try:
            tc.evict_excess_path_states(
                tail_id, result.device_frees, result.host_frees, result.cache_actions
            )
            cache.mamba_retention_counts["path_cap_host_frees"] += len(
                result.host_frees.get(MAMBA, ())
            )
        finally:
            if not count_host:
                tc.set_mamba_path_cap_counts_host(True)
            cache._apply_eviction_result(result)

    @staticmethod
    def _state_written(operation) -> bool:
        result = getattr(operation, "pool_storage_result", None)
        hit_pages = getattr(result, "extra_pool_hit_pages", None) or {}
        for transfer in getattr(operation, "pool_transfers", None) or ():
            if transfer.name == PoolName.MAMBA:
                expected = len(transfer.keys or ())
                return expected > 0 and hit_pages.get(transfer.name, 0) >= expected
        return False
