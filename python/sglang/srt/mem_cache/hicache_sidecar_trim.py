"""w21 sctrim: drop superseded SWA-window / draft sidecar objects from L3 (Mooncake).

Why (w21/l3cap/notes.md): with SGLANG_HICACHE_SWA_BACKUP_ENDPOINTS_ONLY every request
endpoint writes its SWA window (and the DFlash draft window on the last PP stage) to L3.
A multi-turn chain keeps all of those windows although a lookup only needs the window
that ends at the restore point it uses (TRAILING_PAGES). Per stored KV token the stack
writes 32,768 B of KV plus 0.21 x (94,208 + 10,240) B of sidecars; the sidecars are ~40%
of the L3 write bytes and ~25% of the resident bytes.

What: after a storage write whose sidecars (SWA, draft_swa) all landed, the radix cache
walks the node's path toward the root and removes this rank's sidecar objects of the
older windows on that path (A1). It never touches:
  - the window that ends at the acked node (last W pages, W = full_window_pages + margin);
  - anything at or above a node with more than one child (branch points and every
    window they need stay);
  - pages this rank did not itself write (only recorded writes are candidates);
  - a "ladder" of older restore points: a superseded endpoint is kept when its successor
    lies in the next KEEP_TOKENS bucket, so each chain keeps one restore point per
    KEEP_TOKENS tokens for partial loads (hcap) and head-intact/tail-lost chains.
Restores stay correct by construction: the lookup checks every page of the window it
restores (batch_exists_v2), so a removed window only moves the restore point earlier.

Removal runs on its own daemon thread (no collective, no scheduler-thread IO).

Env (default off):
  SGLANG_HICACHE_L3_SIDECAR_TRIM=1                enable
  SGLANG_HICACHE_L3_SIDECAR_TRIM_KEEP_TOKENS      ladder bucket in tokens (default 131072; 0 = keep none)
  SGLANG_HICACHE_L3_SIDECAR_TRIM_MARGIN_PAGES     extra protected pages beyond the window (default 1)
  SGLANG_HICACHE_L3_SIDECAR_TRIM_MAX_REC          per-rank record of written sidecar pages (default 2000000)
  SGLANG_HICACHE_L3_SIDECAR_TRIM_MAX_SCAN_PAGES   walk cap per trigger (default 16384)
  SGLANG_HICACHE_L3_SIDECAR_TRIM_LOG_S            stats log interval (default 60)
acc: not affected (KV bytes unchanged; only sidecar objects that no restore uses are removed).
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from collections import Counter, OrderedDict
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

logger = logging.getLogger(__name__)


def enabled_by_env() -> bool:
    return os.getenv("SGLANG_HICACHE_L3_SIDECAR_TRIM", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


class _T:  # _get_hybrid_page_component_keys only reads .name
    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name


def _is_kv(name) -> bool:
    return str(getattr(name, "value", name)).lower() in ("kv", "poolname.kv")


class SidecarTrimmer:
    def __init__(self, backend: Any, page_size: int, window_pages: int, tag: str = ""):
        self.backend = backend
        self.tag = tag
        self.page_size = int(page_size)
        self.margin = int(os.getenv("SGLANG_HICACHE_L3_SIDECAR_TRIM_MARGIN_PAGES", "1"))
        self.window_pages = int(window_pages) + self.margin
        keep = int(os.getenv("SGLANG_HICACHE_L3_SIDECAR_TRIM_KEEP_TOKENS", "131072"))
        self.keep_pages = max(0, keep // self.page_size)
        self.max_rec = int(os.getenv("SGLANG_HICACHE_L3_SIDECAR_TRIM_MAX_REC", "2000000"))
        self.max_scan = int(os.getenv("SGLANG_HICACHE_L3_SIDECAR_TRIM_MAX_SCAN_PAGES", "16384"))
        self.log_s = float(os.getenv("SGLANG_HICACHE_L3_SIDECAR_TRIM_LOG_S", "60"))
        # page hash -> pools this rank wrote for it (sidecars only)
        self.rec: "OrderedDict[str, FrozenSet[Any]]" = OrderedDict()
        self._q: "queue.Queue[Tuple[float, Dict[FrozenSet[Any], List[str]]]]" = queue.Queue(maxsize=4096)
        store = getattr(backend, "store", None)
        self._batch_remove = getattr(store, "batch_remove", None)
        self._remove = getattr(store, "remove", None)
        self.st = Counter()
        self.codes: Counter = Counter()
        self._t_log = time.monotonic()
        threading.Thread(target=self._run, name="hicache-l3-sctrim", daemon=True).start()
        logger.info(
            "[sct] L3 sidecar trim on%s: window_pages=%d (margin %d) keep_tokens=%d max_rec=%d "
            "batch_remove=%s remove=%s",
            tag, self.window_pages, self.margin, self.keep_pages * self.page_size,
            self.max_rec, self._batch_remove is not None, self._remove is not None,
        )

    # ---------------- scheduler thread ----------------
    def record_and_trim(self, node: Any, operation: Any) -> None:
        """Called at the ack of a fully written storage backup of `node`."""
        st = self.st
        pts = getattr(operation, "pool_transfers", None) or ()
        side = [t for t in pts if not _is_kv(t.name) and t.keys]
        if not side:
            return
        res = getattr(getattr(operation, "pool_storage_result", None), "extra_pool_hit_pages", None) or {}
        for t in side:
            if int(res.get(t.name, 0) or 0) < len(t.keys):
                st["ack_side_short"] += 1
                return
        st["ack_side"] += 1
        rec = self.rec
        for t in side:
            for k in t.keys:
                if not isinstance(k, str) or k.startswith("__"):
                    continue
                old = rec.get(k)
                if old is None:
                    rec[k] = frozenset((t.name,))
                    st["rec_pages"] += 1
                elif t.name not in old:
                    rec[k] = old | {t.name}
        while len(rec) > self.max_rec:
            rec.popitem(last=False)
            st["rec_overflow"] += 1
        self._trim_from(node)

    def _trim_from(self, node: Any) -> None:
        """Walk pages from the acked node's end toward the root. A restore point is the
        end of a run of recorded sidecar pages (not a node end: an L3-restored span is
        re-inserted as one node that hides older endpoints)."""
        st = self.st
        rec = self.rec
        path = []
        cur = node
        while cur is not None and cur.parent is not None and cur.hash_value is not None:
            path.append(cur)
            cur = cur.parent
        if not path:
            return
        end = sum(len(n.hash_value) for n in path)
        W = self.window_pages
        protect_lo = end - W
        e_succ = end
        kp = self.keep_pages
        pos = end
        scanned = 0
        nxt_rec = False  # whether page q+1 is recorded
        out: Dict[FrozenSet[Any], List[str]] = {}
        n_del = 0
        for i, n in enumerate(path):
            hv = n.hash_value
            n_start = pos - len(hv)
            if i > 0 and len(n.children) > 1:
                st["stop_branch"] += 1
                break
            for j in range(len(hv) - 1, -1, -1):
                q = n_start + j
                k = hv[j]
                pools = rec.get(k)
                is_rec = pools is not None
                if is_rec and not nxt_rec:
                    e = q + 1  # a recorded run (a window) ends here
                    if e < e_succ:
                        if kp and (e // kp) != (e_succ // kp) and e - W < protect_lo:
                            protect_lo = e - W
                            st["ladder_keep"] += 1
                        e_succ = e
                nxt_rec = is_rec
                if i == 0 or not is_rec or q >= protect_lo:
                    continue
                del rec[k]
                out.setdefault(pools, []).append(k)
                n_del += 1
            pos = n_start
            scanned += len(hv)
            if scanned >= self.max_scan:
                st["stop_scan_cap"] += 1
                break
        st["triggers"] += 1
        if n_del:
            st["trim_pages"] += n_del
            try:
                self._q.put_nowait((0.0, out))
            except queue.Full:
                st["q_drop"] += 1
        self._maybe_log()

    # ---------------- remover thread ----------------
    def _keys_of(self, pools: FrozenSet[Any], pages: List[str]) -> List[str]:
        keys: List[str] = []
        for name in pools:
            ck, _ = self.backend._get_hybrid_page_component_keys(pages, _T(name))
            keys.extend(self.backend._tag_keys(ck))
        return keys

    def _remove_keys(self, keys: List[str]) -> List[int]:
        codes: List[int] = []
        if self._batch_remove is not None:
            for i in range(0, len(keys), 4096):
                r = self._batch_remove(keys[i : i + 4096], False)
                codes.extend(int(x) for x in r)
        else:
            for k in keys:
                codes.append(int(self._remove(k)))
        return codes

    def _run(self) -> None:
        retry: List[Tuple[float, List[str]]] = []
        while True:
            try:
                item = self._q.get(timeout=1.0)
            except queue.Empty:
                item = None
            try:
                now = time.monotonic()
                batches: List[Tuple[List[str], bool]] = []
                if item is not None:
                    _, out = item
                    for pools, pages in out.items():
                        batches.append((self._keys_of(pools, pages), True))
                due = [k for t, k in retry if t <= now]
                retry = [(t, k) for t, k in retry if t > now]
                for keys in due:
                    batches.append((keys, False))
                for keys, first in batches:
                    if not keys:
                        continue
                    t0 = time.perf_counter()
                    codes = self._remove_keys(keys)
                    self.st["rm_ms"] += int((time.perf_counter() - t0) * 1e3)
                    self.st["rm_calls"] += 1
                    again = []
                    for k, c in zip(keys, codes):
                        self.codes[c] += 1
                        if c == 0:
                            self.st["rm_ok"] += 1
                        elif c == -704:  # OBJECT_NOT_FOUND (already evicted)
                            self.st["rm_gone"] += 1
                        else:
                            again.append(k)
                    if again:
                        if first:
                            retry.append((now + 15.0, again))
                            self.st["rm_retry"] += len(again)
                        else:
                            self.st["rm_fail"] += len(again)
            except Exception as e:  # never kill the thread
                self.st["err"] += 1
                if self.st["err"] <= 5:
                    logger.warning("[sct] L3 sidecar trim error%s: %r", self.tag, e)

    def _maybe_log(self) -> None:
        if time.monotonic() - self._t_log < self.log_s:
            return
        self._t_log = time.monotonic()
        s = self.st
        logger.info(
            "[sct] trim%s triggers=%d ack_side=%d short=%d rec=%d rec_pages=%d trim_pages=%d "
            "ladder_keep=%d stop_branch=%d scan_cap=%d rm_ok=%d rm_gone=%d rm_retry=%d rm_fail=%d "
            "rm_calls=%d rm_ms=%d q_drop=%d err=%d codes=%s",
            self.tag, s["triggers"], s["ack_side"], s["ack_side_short"], len(self.rec),
            s["rec_pages"], s["trim_pages"], s["ladder_keep"], s["stop_branch"],
            s["stop_scan_cap"], s["rm_ok"], s["rm_gone"], s["rm_retry"], s["rm_fail"],
            s["rm_calls"], s["rm_ms"], s["q_drop"], s["err"], dict(self.codes.most_common(4)),
        )
