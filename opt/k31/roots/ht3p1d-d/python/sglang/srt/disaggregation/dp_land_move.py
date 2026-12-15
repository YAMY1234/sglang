"""DP landing move for PD decode under DP attention (D-B; default off; pdep PDEP179.1).

With PD disaggregation the decode DP rank is chosen when a request arrives, about one TTFT before its KV lands, so the
running rows at landing are left to chance (rhea:185603: owned k 1.02-1.03, running k 1.10-1.11; a CPU replay that binds
at landing gives 1.02). D-B places each landed request on the least-loaded DP rank of the worker:

1. A landed request (fresh, eligible) waits one decode step as a published candidate. Every DP rank publishes
   (load, free rows, free KV tokens, its candidates' KV tokens) with the MLP-sync gather of that step.
2. On the next step every rank computes the same move plan from the gathered table (``plan_moves``). For a move
   src -> dst, attention-TP rank i of the source group sends to rank i of the destination group: the request
   (its TokenizedGenerateReqInput plus the fields set at landing) over the CPU group, then its KV pages, DSA index
   pages, linear-attention state slots and draft-ring rows (NCCL P2P on the forward stream, through one staging
   buffer). The destination rebuilds the request through its normal intake, allocates like a preallocation and
   admits it; the source drops it from its queue and releases its copy once the send has run.

Decisions use only the gathered table, so every rank of every DP group computes the same plan.
Switches (unset = off): SGLANG_DP_LAND_MOVE=1; SGLANG_DP_LAND_MOVE_GAP (default 2: move while src load - dst load >=
GAP); SGLANG_DP_LAND_MOVE_MAX (moves a step over the worker, default 8); SGLANG_DP_LAND_MOVE_CANDS (candidates published
per rank a step, default 8); SGLANG_DP_LAND_MOVE_CHUNK_MB (staging buffer, default 64); SGLANG_DP_LAND_MOVE_FORCE=1
(test only: every candidate moves to the next DP rank, for the forced-move correctness gate);
v5 (pdep PDEP200.6, engine h only): SGLANG_DP_LAND_MOVE_FORCE_MOVES=N forces a plan only while the global move id < N, and
SGLANG_DP_LAND_MOVE_VERIFY_MOVES=N digests only moves with id < N (unset / 0 = no bound), so a dry gates its first N moves and
then runs as the window form on the same boot; move ids are numbered alike on every rank;
SGLANG_DP_LAND_MOVE_VERIFY=1 (both sides digest every moved byte with the PD KV-checksum kernel and compare);
SGLANG_DP_LAND_MOVE_NBUF (default 2: double-buffered staging, 2 x CHUNK_MB; 1 = one buffer, serial).
v0.5 engine (pdep PDEP180.2): items move as wide integer rows (wide_rows), segments sit at 16-byte staging offsets, and the
staging is double-buffered (isend / irecv) so a chunk's gather or scatter overlaps the neighbouring chunk's transfer;
layers of one allocation (Runs) gather / scatter in one kernel per chunk instead of one per layer.
SGLANG_DP_LAND_MOVE_ENGINE=h (pdep PDEP180.8; default v05 = the v0.5 path above, unchanged): the move runs off the forward stream
(dp_land_move_h.Engine + dp_land_move_h_transport, glue dp_land_move_glue_h; design lanes/pdep/DESIGN_DB_V06H_1130.md). Its
switches: SGLANG_DP_LAND_MOVE_STAGE_MB (one staging half, default 384; two halves of symmetric memory a rank),
SGLANG_DP_LAND_MOVE_TIMEOUT_S (no progress for this long aborts a move, default 60), SGLANG_DP_LAND_MOVE_MAX_OUT (a DP rank
publishes no candidates while this many of its moves are undecided, default 2).
"""

from __future__ import annotations

import os
import pickle
from array import array
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

NEW, PUBLISHED = 1, 2  # req._dpm_state


@dataclass
class DPLandMoveConfig:
    enabled: bool = False
    gap: int = 2
    max_moves: int = 8
    cands: int = 8
    chunk_bytes: int = 64 << 20
    force: bool = False
    verify: bool = False
    force_moves: int = 0
    verify_moves: int = 0
    nbuf: int = 2
    engine: str = "v05"
    stage_bytes: int = 384 << 20
    timeout_s: float = 60.0
    max_out: int = 2
    force_tag: str = ""  # test only (pdep PDEP200.3, DBREAL): with force, only requests whose rid contains this move

    @classmethod
    def from_env(cls) -> "DPLandMoveConfig":
        on = os.environ.get("SGLANG_DP_LAND_MOVE", "").strip() not in ("", "0", "false", "False")
        return cls(
            enabled=on,
            gap=max(1, int(os.environ.get("SGLANG_DP_LAND_MOVE_GAP", "2"))),
            max_moves=max(0, int(os.environ.get("SGLANG_DP_LAND_MOVE_MAX", "8"))),
            cands=max(1, int(os.environ.get("SGLANG_DP_LAND_MOVE_CANDS", "8"))),
            chunk_bytes=max(1, int(float(os.environ.get("SGLANG_DP_LAND_MOVE_CHUNK_MB", "64")) * (1 << 20))),
            force=os.environ.get("SGLANG_DP_LAND_MOVE_FORCE", "").strip() not in ("", "0"),
            verify=os.environ.get("SGLANG_DP_LAND_MOVE_VERIFY", "").strip() not in ("", "0"),
            force_moves=max(0, int(os.environ.get("SGLANG_DP_LAND_MOVE_FORCE_MOVES", "0") or "0")),
            verify_moves=max(0, int(os.environ.get("SGLANG_DP_LAND_MOVE_VERIFY_MOVES", "0") or "0")),
            nbuf=1 if os.environ.get("SGLANG_DP_LAND_MOVE_NBUF", "2").strip() == "1" else 2,
            engine=_engine_from_env(),
            stage_bytes=max(1 << 20, int(float(os.environ.get("SGLANG_DP_LAND_MOVE_STAGE_MB", "384")) * (1 << 20))),
            timeout_s=max(1.0, float(os.environ.get("SGLANG_DP_LAND_MOVE_TIMEOUT_S", "60"))),
            max_out=max(1, int(os.environ.get("SGLANG_DP_LAND_MOVE_MAX_OUT", "2"))),
            force_tag=os.environ.get("SGLANG_DP_LAND_MOVE_FORCE_TAG", "").strip(),
        )

    def force_at(self, next_mid: int) -> bool:
        """v5: FORCE for a plan that starts at global move id next_mid."""
        return self.force and (self.force_moves <= 0 or next_mid < self.force_moves)

    def verify_at(self, mid: int) -> bool:
        """v5: VERIFY (source digest) for move id mid."""
        return self.verify and (self.verify_moves <= 0 or mid < self.verify_moves)

    @property
    def width(self) -> int:
        """Gathered columns per DP rank: load, free rows, free tokens, candidate count, then cands token slots."""
        return 4 + self.cands


def _engine_from_env() -> str:
    e = os.environ.get("SGLANG_DP_LAND_MOVE_ENGINE", "v05").strip().lower() or "v05"
    if e not in ("v05", "h"):
        raise ValueError(f"SGLANG_DP_LAND_MOVE_ENGINE must be v05 or h, not {e!r}")
    return e


_CFG: Optional[DPLandMoveConfig] = None


def get_dp_land_move() -> DPLandMoveConfig:
    global _CFG
    if _CFG is None:
        _CFG = DPLandMoveConfig.from_env()
    return _CFG


# ---------------------------------------------------------------- plan (pure)


def plan_moves(
    loads: Sequence[int],
    cand_tokens: Sequence[Sequence[int]],
    free_rows: Sequence[int],
    free_tokens: Sequence[int],
    gap: int = 2,
    max_moves: int = 8,
    force: bool = False,
) -> List[Tuple[int, int, int]]:
    """Moves (src rank, candidate index on src, dst rank) in execution order.

    loads[r]: running + landed-waiting rows of DP rank r, its candidates included. cand_tokens[r]: KV tokens of rank r's
    published candidates in publish order. free_rows / free_tokens: what rank r can take in. Greedy: the busiest rank
    with a candidate left gives its next candidate to the least-loaded rank that can hold it, while the load gap is at
    least ``gap``; a source that cannot improve gives up its remaining candidates. Ties go to the lower rank id.
    ``force`` (test only) sends every candidate to the next rank, capacity permitting.
    """
    n = len(loads)
    moves: List[Tuple[int, int, int]] = []
    if n < 2 or max_moves <= 0:
        return moves
    L = [int(x) for x in loads]
    rows = [int(x) for x in free_rows]
    toks = [int(x) for x in free_tokens]
    if force:
        for s in range(n):
            d = (s + 1) % n
            for j, t in enumerate(cand_tokens[s]):
                if len(moves) >= max_moves:
                    return moves
                if rows[d] > 0 and toks[d] >= t:
                    moves.append((s, j, d))
                    rows[d] -= 1
                    toks[d] -= int(t)
        return moves
    nxt = [0] * n
    while len(moves) < max_moves:
        srcs = [r for r in range(n) if nxt[r] < len(cand_tokens[r])]
        if not srcs:
            break
        s = max(srcs, key=lambda r: (L[r], -r))
        j = nxt[s]
        t = int(cand_tokens[s][j])
        nxt[s] += 1
        dsts = [r for r in range(n) if r != s and rows[r] > 0 and toks[r] >= t]
        if not dsts:
            continue
        d = min(dsts, key=lambda r: (L[r], r))
        if L[s] - L[d] < gap:
            nxt[s] = len(cand_tokens[s])
            continue
        moves.append((s, j, d))
        L[s] -= 1
        L[d] += 1
        rows[d] -= 1
        toks[d] -= t
    return moves


def local_columns(cfg: DPLandMoveConfig, load: int, free_rows: int, free_tokens: int, cand_tokens: Sequence[int]) -> List[int]:
    toks = [int(t) for t in cand_tokens[: cfg.cands]]
    return [int(load), max(0, int(free_rows)), max(0, int(free_tokens)), len(toks)] + toks + [0] * (cfg.cands - len(toks))


def parse_table(cfg: DPLandMoveConfig, rows: Sequence[Sequence[int]]):
    """Gathered rows (one per DP rank, ``local_columns`` layout) -> loads, cand_tokens, free_rows, free_tokens."""
    loads = [int(r[0]) for r in rows]
    free_rows = [int(r[1]) for r in rows]
    free_tokens = [int(r[2]) for r in rows]
    cand_tokens = [[int(x) for x in r[4 : 4 + min(int(r[3]), cfg.cands)]] for r in rows]
    return loads, cand_tokens, free_rows, free_tokens


_TABLE: Optional[list] = None
_LOCAL: Optional[list] = None


def set_local_columns(cols: Optional[list]) -> None:
    global _LOCAL
    _LOCAL = cols


def local_cols_or_empty() -> list:
    cfg = get_dp_land_move()
    return _LOCAL if _LOCAL is not None else [0] * cfg.width


def record_table(rows: Optional[list]) -> None:
    global _TABLE
    _TABLE = rows


def take_table() -> Optional[list]:
    """The table gathered on the previous step; consumed once (a step with no gather plans nothing)."""
    global _TABLE
    rows, _TABLE = _TABLE, None
    return rows


# Engine h: every rank's protocol columns (dp_land_move_h layout), gathered with the same MLP sync; all ranks' rows are read.
_HTABLE: Optional[list] = None
_HLOCAL: Optional[list] = None


def h_width(num_dp: int) -> int:
    from sglang.srt.disaggregation.dp_land_move_h import width

    return width(num_dp)


def set_h_local_columns(cols: Optional[list]) -> None:
    global _HLOCAL
    _HLOCAL = cols


def h_cols_or_empty(num_dp: int) -> list:
    w = h_width(num_dp)
    if _HLOCAL is None:
        return [0] * w
    if len(_HLOCAL) != w:
        raise ValueError(f"SGLANG_DP_LAND_MOVE engine h: {len(_HLOCAL)} local columns, the gather expects {w}")
    return _HLOCAL


def record_h_table(rows: Optional[list]) -> None:
    """rows[g][i]: the columns of attention-TP rank i of DP group g."""
    global _HTABLE
    _HTABLE = rows


def take_h_table() -> Optional[list]:
    global _HTABLE
    rows, _HTABLE = _HTABLE, None
    return rows


# ---------------------------------------------------------------- DCP addressing (pure)


def dcp_owner_rows(slots: torch.Tensor, dcp: int, rank: int) -> torch.Tensor:
    """A request's widened slots in position order (a page-aligned run) -> this DCP rank's physical rows: the owner rule
    slot % dcp == rank, row = slot // dcp (as layers.dcp.layout.maybe_dcp_kernel_indices)."""
    if dcp == 1:
        return slots
    return slots[rank::dcp] // dcp


def dcp_rows_per_page(alloc_page: int, dcp: int) -> int:
    """Physical rows a rank holds per allocator page. Under DCP the allocator page is WIDENED (page_size * dcp slots:
    kv_cache_builder 'kv_pool_allocator.page_size is page_size * dcp_size'); a rank's KV and index-K pages hold page_size
    rows (MLA kv_item_lens = row bytes x pool.page_size; the IDXK4 store's PAGE = pool.index_page_size). D-B v4 fix: v3
    used the widened allocator page as rows (ikv units collided, dcprow items were a quarter row)."""
    if dcp <= 1:
        return int(alloc_page)
    if alloc_page % dcp:
        raise ValueError(f"SGLANG_DP_LAND_MOVE: allocator page {alloc_page} is not a multiple of dcp {dcp}")
    return int(alloc_page) // dcp


def index_k_units(rows: torch.Tensor, page_size: int, page_bytes: int, value_bytes: int, scale_bytes: int):
    """Index-K rows in pages of ``page_size`` rows (the rows' keys, then their scales) -> (key units of ``value_bytes``,
    scale units of ``scale_bytes``), as the PD DCP relayout addresses them (mooncake conn _dsa_index_k_dcp_params)."""
    page, off = rows // page_size, rows % page_size
    keys = page * (page_bytes // value_bytes) + off
    scales = page * (page_bytes // scale_bytes) + (page_size * value_bytes) // scale_bytes + off
    return keys, scales


# ---------------------------------------------------------------- byte copy engine


class _CudaArray:
    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (int(ptr), False),
            "version": 3,
            "strides": None,
        }


def bytes_view(ptr: int, nbytes: int, item_bytes: int, device: torch.device) -> torch.Tensor:
    """[items, item_bytes] uint8 view of registered memory (no copy)."""
    if device.type == "cuda":
        flat = torch.as_tensor(_CudaArray(ptr, nbytes), device=device)
    else:
        import ctypes

        import numpy as np

        flat = torch.from_numpy(np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(int(ptr))))
    n = nbytes // item_bytes
    return flat[: n * item_bytes].view(n, item_bytes)


ALIGN = 16  # staging offset of every segment: wide element views (int64) and 16-byte vector copies stay aligned


def _align(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def wide_rows(v: torch.Tensor) -> torch.Tensor:
    """The same bytes as rows of the widest integer type the item size and address allow (no copy). index_select /
    index_copy_ move one element a thread, so uint8 rows gather far below memory speed (v0.4 mvb1: about 270 GB/s, M)."""
    if v.dtype != torch.uint8 or v.dim() != 2 or v.stride(1) != 1:
        return v
    ib = v.shape[1]
    for dt, w in ((torch.int64, 8), (torch.int32, 4), (torch.int16, 2)):
        if ib % w == 0 and v.data_ptr() % w == 0 and v.stride(0) % w == 0:
            return v.view(dt)
    return v


def _item_bytes(v: torch.Tensor) -> int:
    return v.shape[1] * v.element_size()


def chunk_segments(counts: Sequence[int], item_bytes: Sequence[int], chunk_bytes: int) -> List[List[Tuple[int, int, int]]]:
    """Split every buffer's items into chunks of at most ``chunk_bytes`` (an item larger than that is a chunk alone).
    Every segment starts at an ALIGN-byte staging offset (``chunk_layout``). Returns [[(buffer, first item, item count),
    ...], ...]; both sides compute it from the same counts."""
    chunks: List[List[Tuple[int, int, int]]] = []
    cur: List[Tuple[int, int, int]] = []
    used = 0
    for b, (n, ib) in enumerate(zip(counts, item_bytes)):
        start = 0
        while start < n:
            room = (chunk_bytes - used) // ib
            if room <= 0:
                if cur:
                    chunks.append(cur)
                    cur, used = [], 0
                    continue
                room = 1
            take = min(room, n - start)
            cur.append((b, start, take))
            used = _align(used + take * ib)
            start += take
            if used >= chunk_bytes:
                chunks.append(cur)
                cur, used = [], 0
    if cur:
        chunks.append(cur)
    return chunks


def chunk_layout(chunk, item_bytes: Sequence[int]) -> Tuple[List[int], int]:
    """Staging offset of each segment of ``chunk`` and the chunk's wire size (end of its last segment)."""
    offs, off = [], 0
    for b, _, cnt in chunk:
        off = _align(off)
        offs.append(off)
        off += cnt * item_bytes[b]
    return offs, off


def staging_bytes(item_bytes: Sequence[int], chunk_bytes: int, nbuf: int = 1) -> int:
    """Staging for ``nbuf`` chunk buffers (2 = double-buffered: one chunk on the wire while the next is gathered)."""
    return nbuf * _align(max([chunk_bytes] + [int(b) for b in item_bytes]))


def _halves(staging: torch.Tensor, nbuf: int) -> List[torch.Tensor]:
    h = staging.numel() // nbuf // ALIGN * ALIGN
    return [staging[i * h : (i + 1) * h] for i in range(nbuf)]


class Runs:
    """Buffers that are layers of one allocation: consecutive buffers of one dtype and row shape whose data pointers advance
    by one constant stride (e.g. the KDA state [layers, slots, ...]). ``of[b]`` = (run id, layer position) or None;
    ``view3d[r]`` = [layers, items, row] strided view over the run (no copy). Found on each side independently: the wire
    layout stays per buffer (chunk_layout), so the two sides need not find the same runs."""

    def __init__(self, views):
        self.of: List[Optional[Tuple[int, int]]] = [None] * len(views)
        self.view3d: List[torch.Tensor] = []
        b = 0
        while b < len(views):
            k = 1
            v = views[b]
            if v.dim() == 2 and v.stride(1) == 1 and v.stride(0) == v.shape[1] and b + 1 < len(views):
                esz, rb = v.element_size(), v.shape[1] * v.element_size()
                stride = views[b + 1].data_ptr() - v.data_ptr()
                while (
                    b + k < len(views)
                    and stride >= v.shape[0] * rb
                    and stride % esz == 0
                    and views[b + k].dtype == v.dtype
                    and views[b + k].shape == v.shape
                    and views[b + k].stride() == v.stride()
                    and views[b + k].device == v.device
                    and views[b + k].data_ptr() - v.data_ptr() == k * stride
                ):
                    k += 1
            if k >= 2:
                span = (k - 1) * stride + v.shape[0] * rb
                flat = bytes_view(v.data_ptr(), span, span, v.device).view(-1).view(v.dtype)
                self.view3d.append(flat.as_strided((k, v.shape[0], v.shape[1]), (stride // esz, v.shape[1], 1)))
                for i in range(k):
                    self.of[b + i] = (len(self.view3d) - 1, i)
            b += k


def _groups(views, idx, chunk, ibs, runs):
    """Chunk segments -> (first segment, segment count): consecutive segments of one run (next layer, same items, same
    index tensor) whose byte size keeps the next segment's offset contiguous go as one group (one kernel)."""
    out, i = [], 0
    while i < len(chunk):
        b, start, cnt = chunk[i]
        j = i + 1
        if runs is not None and runs.of[b] is not None and (cnt * ibs[b]) % ALIGN == 0:
            rid, pos = runs.of[b]
            while j < len(chunk):
                b2, s2, c2 = chunk[j]
                if runs.of[b2] != (rid, pos + j - i) or s2 != start or c2 != cnt or idx[b2] is not idx[b]:
                    break
                j += 1
        out.append((i, j - i))
        i = j
    return out


def _payload(views, chunk) -> int:
    return sum(cnt * _item_bytes(views[b]) for b, _, cnt in chunk)


def _gather(views, idx, chunk, buf: torch.Tensor, runs: Optional[Runs] = None) -> int:
    """Gather one chunk into buf; returns its wire size (payload plus alignment gaps)."""
    ibs = {b: _item_bytes(views[b]) for b, _, _ in chunk}
    offs, size = chunk_layout(chunk, ibs)
    for i, k in _groups(views, idx, chunk, ibs, runs):
        b, start, cnt = chunk[i]
        v, off = views[b], offs[i]
        if k > 1:
            rid, pos = runs.of[b]
            v3 = runs.view3d[rid][pos : pos + k]
            out = buf[off : off + k * cnt * ibs[b]].view(v.dtype).view(k, cnt, v.shape[1])
            torch.index_select(v3, 1, idx[b][start : start + cnt], out=out)
        else:
            out = buf[off : off + cnt * ibs[b]].view(v.dtype).view(cnt, v.shape[1])
            torch.index_select(v, 0, idx[b][start : start + cnt], out=out)
    return size


def _scatter(views, idx, chunk, buf: torch.Tensor, runs: Optional[Runs] = None) -> None:
    ibs = {b: _item_bytes(views[b]) for b, _, _ in chunk}
    offs, _ = chunk_layout(chunk, ibs)
    for i, k in _groups(views, idx, chunk, ibs, runs):
        b, start, cnt = chunk[i]
        v, off = views[b], offs[i]
        if k > 1:
            rid, pos = runs.of[b]
            src = buf[off : off + k * cnt * ibs[b]].view(v.dtype).view(k, cnt, v.shape[1])
            runs.view3d[rid][pos : pos + k].index_copy_(1, idx[b][start : start + cnt], src)
        else:
            v.index_copy_(0, idx[b][start : start + cnt], buf[off : off + cnt * ibs[b]].view(v.dtype).view(cnt, v.shape[1]))


def _chunk_size(views, chunk) -> int:
    return chunk_layout(chunk, {b: _item_bytes(views[b]) for b, _, _ in chunk})[1]


def send_items(views, idx, chunks, staging: torch.Tensor, send: Callable[[torch.Tensor], None], isend=None, runs: Optional[Runs] = None) -> int:
    """Gather items idx[b] of every views[b] chunk by chunk into ``staging`` and send each chunk. Returns payload bytes sent.
    views may be ``wide_rows`` views (item bytes = row elements x element size). With ``isend`` (returns a work whose
    wait() orders the current stream after the send), staging holds two chunk buffers: chunk i+1 is gathered while
    chunk i is on the wire, and a buffer is reused only after the send that read it (wait before the gather)."""
    total = 0
    if isend is None:
        for chunk in chunks:
            n = _gather(views, idx, chunk, staging, runs)
            send(staging[:n])
            total += _payload(views, chunk)
        return total
    bufs = _halves(staging, 2)
    works = [None, None]
    for i, chunk in enumerate(chunks):
        h = i % 2
        if works[h] is not None:
            works[h].wait()
            works[h] = None
        n = _gather(views, idx, chunk, bufs[h], runs)
        works[h] = isend(bufs[h][:n])
        total += _payload(views, chunk)
    for w in works:
        if w is not None:
            w.wait()
    return total


def recv_items(views, idx, chunks, staging: torch.Tensor, recv: Callable[[torch.Tensor], None], irecv=None, runs: Optional[Runs] = None) -> int:
    """Receive chunk by chunk into ``staging`` and scatter each into items idx[b] of views[b]. Returns payload bytes received.
    With ``irecv`` (double-buffered, as send_items): the next chunk's receive is on the wire while this one scatters;
    a buffer's next receive is posted only after the scatter that reads it was issued (an irecv orders after the
    current stream's work at post time)."""
    total = 0
    if irecv is None:
        for chunk in chunks:
            size = _chunk_size(views, chunk)
            recv(staging[:size])
            _scatter(views, idx, chunk, staging, runs)
            total += _payload(views, chunk)
        return total
    bufs = _halves(staging, 2)
    sizes = [_chunk_size(views, c) for c in chunks]
    works = [None, None]
    for i in range(min(2, len(chunks))):
        works[i] = irecv(bufs[i][: sizes[i]])
    for i, chunk in enumerate(chunks):
        h = i % 2
        works[h].wait()
        _scatter(views, idx, chunk, bufs[h], runs)
        total += _payload(views, chunk)
        works[h] = irecv(bufs[h][: sizes[i + 2]]) if i + 2 < len(chunks) else None
    return total


# ---------------------------------------------------------------- request payload


def send_obj(obj, send: Callable[[torch.Tensor], None]) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    send(torch.tensor([len(data)], dtype=torch.int64))
    send(torch.frombuffer(bytearray(data), dtype=torch.uint8))


def recv_obj(recv: Callable[[torch.Tensor], None]):
    n = torch.zeros(1, dtype=torch.int64)
    recv(n)
    buf = torch.empty(int(n.item()), dtype=torch.uint8)
    recv(buf)
    return pickle.loads(buf.numpy().tobytes())


# Fields _commit_transfer_to_req sets on a landed request (decode.py), carried to the destination.
LANDED_FIELDS = (
    "cached_tokens",
    "already_computed",
    "cached_tokens_device",
    "cached_tokens_host",
    "cached_tokens_storage",
    "mm_image_tokens",
    "mm_audio_tokens",
    "mm_video_tokens",
    "mm_token_counts_ready",
    "expected_kv_checksum",
    "disagg_prefill_dp_rank",
)
LANDED_TENSORS = ("output_topk_p", "output_topk_index", "hidden_states_tensor", "output_dsa_topk_indices")


def landed_delta(req) -> dict:
    out = {"output_ids": list(req.output_ids)}  # plain list on the wire; apply_landed_delta restores the container
    for f in LANDED_FIELDS:
        if hasattr(req, f):
            out[f] = getattr(req, f)
    for f in LANDED_TENSORS:
        v = getattr(req, f, None)
        if isinstance(v, torch.Tensor):
            out[f] = (v.detach().to("cpu"), v.device.type)
        elif v is not None:
            out[f] = (v, None)
    return out


def _like(template, ids):
    """ids in the container type of template: array('q') in trees whose Req keeps output_ids as an array (origin +
    output concatenations need both sides of one type), else a list."""
    if isinstance(template, array):
        return array(template.typecode, ids)
    return list(ids)


def apply_landed_delta(req, delta: dict, device: Optional[torch.device] = None) -> None:
    # The landed request was rebuilt by handle_generate_request, so its fresh output_ids has the tree's type.
    req.output_ids = _like(getattr(req, "output_ids", None), delta["output_ids"])
    for f in LANDED_FIELDS:
        if f in delta:
            setattr(req, f, delta[f])
    for f in LANDED_TENSORS:
        if f in delta:
            v, kind = delta[f]
            if kind == "cuda":
                v = v.to(device if device is not None else torch.device("cuda"), non_blocking=False)
            setattr(req, f, v)


def move_eligible(req) -> bool:
    """A landed request D-B may move: fresh (not retracted / rebootstrapped), no tree-held prefix, no logprobs,
    sampling masks, grammar or session, and its original input kept at intake."""
    return (
        getattr(req, "_dpm_recv", None) is not None
        and not getattr(req, "is_retracted", False)
        and not getattr(req, "pd_rebootstrap_in_progress", False)
        and getattr(req, "pd_rebootstrap_forced_output_id", None) is None
        and not getattr(req, "return_logprob", False)
        and not getattr(req, "return_sampling_mask", False)
        and getattr(req, "grammar", None) is None
        and getattr(getattr(req, "kv", None), "cache_protected_len", 0) == 0
        and getattr(req, "session_id", None) is None
    )


def peer_rank(tp_rank: int, tp_size: int, dp_size: int, dst_dp: int) -> int:
    """TP-group rank of the destination group's member with this rank's position (DP groups are contiguous)."""
    per = tp_size // dp_size
    return dst_dp * per + tp_rank % per
