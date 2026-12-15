# wexp RRP v0.1: rig-only route replay for the K3.1 GenPhase MoE (wexp WEXPR236.4, 12-04 PST, Claude Code; VR200 internal; RIG ONLY,
# never served or booked: rule 35 / MUSTREAD E-31 let rigs replay recorded routing to measure; plain ASCII). Design:
# lanes/wexp/DESIGN_RRP_1204.md. kimi_k3.py imports this module only when SGLANG_K31_WEXP_RRP is set and not 0 (apply_rrp.py).
"""Replay recorded expert ids into the ids the GenPhase MegaMoE launch reads, inside CUDA graphs.

Words (environment, read once at import):
  SGLANG_K31_WEXP_RRP        self  = control: the same table read and the same loads / stores, into scratch buffers (ids untouched);
                             table = replay: the table's ids overwrite the layer's top-k ids (and the STAGE_FOLD staged ids).
                             Any other value raises at import.
  SGLANG_K31_WEXP_RRP_TABLE  npz. Kind srv: a recorded route tap (keys ids int16 [C, L, R0, 16], rows [C, L], layers [L]); each EP rank
                             composes its own table from it (compose_srv). Kind plant: keys plant int32 [16] (one row of distinct ids,
                             every row of every layer and step) and layers [L].
  SGLANG_K31_WEXP_RRP_S      steps in a composed srv table (default 64; plant tables have 1).
  SGLANG_K31_WEXP_RRP_RMAX   rows a rank in the table (default 128, a multiple of 8); a call with more rows is not replayed (logged).
Mechanics: one device step counter (int64 [1]) advances once a forward, at the table's first layer, before that layer's copy (every
EP rank calls every MoE layer in lock step, idle ranks with zero rows included, so the counters stay equal). Per layer one Triton
launch reads the table rows of step (counter mod S) and writes, for rows [0, n) and only where the destination holds an id >= 0
(padded / dead rows keep -1), the replayed id into the top-k ids (and the staged ids under STAGE_FOLD). No host sync, no data-dependent
Python branch: graph safe. The gate's own top-k weights stay (timing only; outputs are not a result). The table is built and moved to
the GPU at the first call, which must be eager (the server warms up before it captures graphs); a first call inside a capture raises.
Refusals raise (a rig arm must not time the wrong thing): physical-order id map set, table ids >= the EP group's experts, or a layer
id not in the table.
Composition (srv; also used by the CPU tests and readers): request blocks of 8 rows (DFlash verify: 8 tokens a request; the tap's
R0 = 64 rows are 8 slots = 8 requests, I). Block b of step s on rank r takes call c = (((s * world + r) * NB + b) * STRIDE) mod C
(STRIDE coprime to C) and slot q = (r + b) mod (R0 / 8), rows [8 q, 8 q + 8) of call c, the same (call, slot) on every layer (each
token keeps its routing across layers). The slot term makes every launch draw all 8 slots evenly (16 ranks); v0.1 draft drew the
slot from the same walk as the call and collapsed a MID launch to 3 slots (CPU test served_A caught it: A 46.4 vs 48.0).
Log lines (logger 'sglang...wexp_rrp', printed by every rank): 'K31 WEXP_RRP INIT ...' once (mode, spec md5, kind, S, L, RMAX, rank,
world, experts, composed-table md5); 'K31 WEXP_RRP ENGAGED ...' once per (mode, graph capture state); 'K31 WEXP_RRP SKIP <reason> ...'
once per reason."""
import hashlib
import logging
import math
import os

import numpy as np
import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

VERSION = "0.1"
TOPK = 16
BLOCK_ROWS = 8
STRIDE = 97
MODE = os.environ.get("SGLANG_K31_WEXP_RRP", "0").strip()
if MODE not in ("self", "table"):
    raise RuntimeError(f"SGLANG_K31_WEXP_RRP={MODE!r}: use self or table (unset / 0 = off)")
TABLE_PATH = os.environ.get("SGLANG_K31_WEXP_RRP_TABLE", "")
S_WANT = int(os.environ.get("SGLANG_K31_WEXP_RRP_S", "64"))
RMAX = int(os.environ.get("SGLANG_K31_WEXP_RRP_RMAX", "128"))
STATS = {"calls": 0, "applied": 0, "n0": 0, "skip": 0}
_LOGGED: set = set()
_ST = None


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_spec(path):
    """-> (kind, arrays dict). kind srv: tap ids int16 [C, L, R0, 16] + layers; kind plant: plant int32 [16] + layers."""
    with np.load(path) as z:
        keys = set(z.files)
        if "plant" in keys:
            plant = np.asarray(z["plant"], np.int64).ravel()
            if plant.size != TOPK or len(set(plant.tolist())) != TOPK or plant.min() < 0:
                raise RuntimeError(f"K31 WEXP_RRP plant row must hold {TOPK} distinct ids >= 0: {plant.tolist()}")
            return "plant", dict(plant=plant, layers=np.asarray(z["layers"], np.int64).ravel())
        if "ids" in keys:
            ids = np.asarray(z["ids"])
            rows = np.asarray(z["rows"]) if "rows" in keys else None
            layers = np.asarray(z["layers"], np.int64).ravel()
            if ids.ndim != 4 or ids.shape[3] != TOPK or ids.shape[1] != layers.size or ids.shape[2] % BLOCK_ROWS:
                raise RuntimeError(f"K31 WEXP_RRP tap ids shape {ids.shape} / layers {layers.size}")
            if rows is not None and not (rows == ids.shape[2]).all():
                raise RuntimeError("K31 WEXP_RRP tap holds partial calls (rows != R0): not supported")
            return "srv", dict(ids=ids, layers=layers)
    raise RuntimeError(f"K31 WEXP_RRP table {path}: neither a plant nor a tap npz")


def compose_srv(ids, rank, world, steps, rmax):
    """Rank `rank`'s table, int16 [L, steps, rmax, 16], from tap ids [C, L, R0, 16] (module docstring)."""
    c_n, l_n, r0, _ = ids.shape
    nslot = r0 // BLOCK_ROWS
    if math.gcd(STRIDE, c_n) != 1:
        raise RuntimeError(f"K31 WEXP_RRP STRIDE {STRIDE} not coprime to {c_n} calls")
    nb = rmax // BLOCK_ROWS
    out = np.empty((l_n, steps, rmax, TOPK), np.int16)
    for s in range(steps):
        for b in range(nb):
            c = (((s * world + rank) * nb + b) * STRIDE) % c_n
            q = (rank + b) % nslot
            out[:, s, b * BLOCK_ROWS:(b + 1) * BLOCK_ROWS, :] = ids[c, :, q * BLOCK_ROWS:(q + 1) * BLOCK_ROWS, :]
    return out


def compose_plant(plant, l_n, rmax):
    return np.broadcast_to(np.asarray(plant, np.int16)[None, None, None, :], (l_n, 1, rmax, TOPK)).copy()


def build(path, rank, world, steps=S_WANT, rmax=RMAX):
    """CPU table for one rank: (kind, layers, table int16 [L, S, RMAX, 16])."""
    if rmax % BLOCK_ROWS or rmax <= 0:
        raise RuntimeError(f"K31 WEXP_RRP RMAX {rmax} must be a positive multiple of {BLOCK_ROWS}")
    kind, a = load_spec(path)
    if kind == "plant":
        return kind, a["layers"], compose_plant(a["plant"], a["layers"].size, rmax)
    return kind, a["layers"], compose_srv(a["ids"], rank, world, steps, rmax)


@triton.jit
def _rrp_kernel(tab_ptr, idx_ptr, s1_ptr, d1_ptr, s2_ptr, d2_ptr, n_elem, n_steps, ROW_ELEMS: tl.constexpr,
                HAS2: tl.constexpr, BLK: tl.constexpr):
    offs = tl.program_id(0) * BLK + tl.arange(0, BLK)
    m = offs < n_elem
    s = tl.load(idx_ptr) % n_steps
    t = tl.load(tab_ptr + s * ROW_ELEMS + offs, mask=m, other=0).to(tl.int32)
    c1 = tl.load(s1_ptr + offs, mask=m, other=-1)
    tl.store(d1_ptr + offs, tl.where(c1 >= 0, t, c1), mask=m)
    if HAS2:
        c2 = tl.load(s2_ptr + offs, mask=m, other=-1)
        tl.store(d2_ptr + offs, tl.where(c2 >= 0, t, c2), mask=m)


class _State:
    def __init__(self, gp, device, id_map):
        if id_map is not None:
            raise RuntimeError("K31 WEXP_RRP: SGLANG_K3_ROUTER_PHYSICAL_ORDER id map is set; the replay writes kernel ids directly")
        if not TABLE_PATH:
            raise RuntimeError("K31 WEXP_RRP: SGLANG_K31_WEXP_RRP_TABLE is not set")
        self.rank, self.world = int(gp.rt.rank), int(gp.rt.world)
        self.experts = int(gp.problem.num_experts)
        self.spec_md5 = file_md5(TABLE_PATH)
        self.kind, layers, tab = build(TABLE_PATH, self.rank, self.world)
        if int(tab.max()) >= self.experts or int(tab.min()) < 0:
            raise RuntimeError(f"K31 WEXP_RRP table ids [{int(tab.min())}, {int(tab.max())}] outside [0, {self.experts})")
        self.tab_md5 = hashlib.md5(np.ascontiguousarray(tab).tobytes()).hexdigest()
        self.layers = [int(x) for x in layers]
        self.lmap = {l: i for i, l in enumerate(self.layers)}
        self.first = min(self.layers)
        self.steps, self.rmax = int(tab.shape[1]), int(tab.shape[2])
        self.tab = torch.from_numpy(tab).to(device)
        self.idx = torch.full((1,), -1, dtype=torch.int64, device=device)  # the first forward's advance makes it 0
        self.scr1 = torch.full((self.rmax, TOPK), -1, dtype=torch.int32, device=device)
        self.scr2 = torch.full((self.rmax, TOPK), -1, dtype=torch.int32, device=device)
        torch.cuda.current_stream().synchronize()
        logger.info(
            "K31 WEXP_RRP INIT v%s mode=%s spec=%s kind=%s S=%d L=%d RMAX=%d rank=%d world=%d experts=%d first_layer=%d table_md5=%s",
            VERSION, MODE, self.spec_md5, self.kind, self.steps, len(self.layers), self.rmax, self.rank, self.world,
            self.experts, self.first, self.tab_md5)


def _note(key, msg, *args):
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(msg, *args)


def apply(layer, n, ids, stage_ids, gp, id_map):
    """Called by KimiK3 _forward_k31_genphase right before gp.forward. ids: the layer's top-k ids [n, 16] int32 (what gp.forward
    receives); stage_ids: the STAGE_FOLD session ids [capacity, 16] int32 when prestaged, else None."""
    global _ST
    capturing = torch.cuda.is_current_stream_capturing()
    if _ST is None:
        if capturing:
            raise RuntimeError("K31 WEXP_RRP: first call inside a CUDA graph capture (the table must be built eagerly)")
        _ST = _State(gp, ids.device, id_map)
    st = _ST
    STATS["calls"] += 1
    pos = st.lmap.get(int(layer))
    if pos is None:
        raise RuntimeError(f"K31 WEXP_RRP: layer {layer} is not in the table (layers {st.layers[0]}..{st.layers[-1]})")
    if int(layer) == st.first:
        st.idx.add_(1)
    if n == 0:
        STATS["n0"] += 1
        return
    reason = None
    if n > st.rmax:
        reason = f"rows_over_rmax n={n} rmax={st.rmax}"
    elif ids.dtype != torch.int32 or not ids.is_contiguous() or tuple(ids.shape) != (n, TOPK):
        reason = f"ids_layout dtype={ids.dtype} contig={ids.is_contiguous()} shape={tuple(ids.shape)}"
    elif stage_ids is not None and (stage_ids.dtype != torch.int32 or not stage_ids.is_contiguous()
                                    or stage_ids.dim() != 2 or stage_ids.shape[1] != TOPK or stage_ids.shape[0] < n):
        reason = f"stage_layout dtype={stage_ids.dtype} shape={tuple(stage_ids.shape)}"
    if reason is not None:
        STATS["skip"] += 1
        _note(("skip", reason.split(" ")[0], capturing), "K31 WEXP_RRP SKIP %s (layer %d, capture=%d, rank %d)", reason,
              int(layer), int(capturing), st.rank)
        return
    s2 = stage_ids[:n] if stage_ids is not None else ids
    if MODE == "table":
        d1, d2 = ids, s2
    else:
        d1, d2 = st.scr1[:n], st.scr2[:n]
    n_elem = n * TOPK
    blk = 1024
    _rrp_kernel[(triton.cdiv(n_elem, blk),)](
        st.tab[pos], st.idx, ids, d1, s2, d2, n_elem, st.steps, ROW_ELEMS=st.rmax * TOPK,
        HAS2=stage_ids is not None, BLK=blk)
    STATS["applied"] += 1
    _note(("engaged", capturing), "K31 WEXP_RRP ENGAGED mode=%s capture=%d layer=%d rows=%d stage=%d rank=%d/%d spec=%s table_md5=%s",
          MODE, int(capturing), int(layer), n, int(stage_ids is not None), st.rank, st.world, st.spec_md5, st.tab_md5)
