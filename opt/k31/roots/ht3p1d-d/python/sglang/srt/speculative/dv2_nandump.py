# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""SGLANG_DV2_NANDUMP v0.3 (dv2 DV2R337.3, 12-06 PST, Claude Code; v0.2 DV2R337.2; VR200 internal; DIAGNOSTIC; plain ASCII; default 0 = stock).

Why: W1R3 hecate:1466004 logged a DV2_NONFINITE burst (about 11 requests of one D DP rank, non-finite drafter inputs from slot 0,
until each request left). The rollout guard (d1b / d1m / d1t) only says that a row went bad. This word says which stored state
carries the non-finite values, once, when the guard count rises.

Cost while nothing fires: one host-atomic read per loaded d1x library every EVERY verify calls (ctypes; no CUDA call, no GPU work).
The libraries' existing 200 ms poller thread stores its count in a host atomic (apply_nandump.py adds dv2_nf_host_count(); host
code only, the device code is unchanged).

On a rise (at most MAX dumps, GAP_MS apart), at the next verify call after the target forward, for every request of the batch:
  aux   this step's target hidden rows (the drafter's input) that are non-finite;
  kda   per mamba-cache field (conv, temporal, replayssm_*, ...), the number of layers whose slot holds a non-finite value;
  ring  the drafter KV ring rows of the last window (window_left + 1 positions before the pre-verify seq_len) that the drafter
        reads (pos >= the ring's min_pos): non-finite rows at prompt positions (pos < len(origin_input_ids), sent by the P) and at
        decode positions (written by this D), first / last bad read position relative to the prompt end; non-finite rows below
        min_pos are counted apart (M, INFO: the drafter does not read them; nandsmk v0.1 M: a NaN planted there never fired);
  corr  the corrector ring rows of its window: non-finite rows at valid positions (>= its min_pos) and at masked positions (INFO);
  tkv   (INFO, best effort) the target MLA KV rows of the last 1024 positions through req_to_token (fp8 NaN codes), prompt and
        decode positions apart; rows outside the buffer are counted as oob, not read. Not a flag: the row layout under DCP is not
        verified (nandsmk v0.1: 0 bad rows on a request whose KDA state was NaN, 9 on an unplanted fake-prefill request).
  ringB (v0.3, INFO, not a flag) over the ring rows the drafter reads, summed over draft layers, for fp8 byte stores: the
        NaN-code bytes in the latent part (bytes [0, kv_lora_rank): Bn) and in the rope part ([kv_lora_rank, +qk_rope_head_dim): Br),
        and the +-max-finite codes (e4m3 0x7E / 0xFE) in each part (Sn / Sr). Why: a NaN value at the write fills whole rows (the
        latent part is RMS-normed and the rope part is a projection of the same hidden row), so Bn = 8 x Br per row; bytes never
        written, or taken from another row, show as scattered NaN codes in both parts (2 of 256 byte values); +-448 codes mark
        inf or huge values at the write. M (dv2 f8cast, 12-06): on the served image every ring-write cast (the D's Triton
        K31HT_DRAFT_CTXKV_FUSE epilogue and the P's torch .to) saturates, so a finite value never becomes a NaN code.
It prints the flagged requests (up to 24) plus one unflagged control row, and a SUMMARY line. Only local reads: no collective.
Only the ranks whose rollout rows saw the non-finite scores fire (rollout rows are split across TP ranks); KDA state is head-sharded,
so a rank sees its own heads only.
Reading one event: kda / tkv / aux bad -> the target carries it (M1); ring bad only at prompt positions with aux finite -> P-sent
rows (M2); ring bad at decode positions with aux finite now -> a write-path transient (M3; not an fp8 cast overflow: f8cast M).

Smoke-only plants (never in a timed or served run): SGLANG_DV2_NANDUMP_PLANT=kind@N[,kind@N..], kind in ring | aux | kda, N = the
verify call (counted from the first call after SGLANG_DV2_NANDUMP_PLANT_GO exists, or from the first call when unset). Each plant
picks the youngest request not planted before (same choice on every TP rank) and writes NaN into: ring = its drafter ring rows of
position len(origin_input_ids) - 1 (every draft layer); ringd = its drafter ring rows of position seq_len - 2 (a read decode
position); ringr (v0.3) = as ringd, but the NaN code only in the rope bytes of each layer's row (a partial-row plant for the byte split);
aux = this step's hidden rows; kda = its temporal state, KDA layer 0.
"""
import ctypes
import dataclasses
import logging
import os
import sys
import time

import torch

logger = logging.getLogger(__name__)
VERSION = "0.3"


def _flag(name):
    v = os.environ.get(name, "0")
    if v not in ("0", "1"):
        raise RuntimeError("dv2 NANDUMP: %s must be 0 or 1, got %r" % (name, v))
    return v == "1"


def _pos_int(name, default):
    v = os.environ.get(name, str(default))
    if not v.isdigit() or int(v) < 1:
        raise RuntimeError("dv2 NANDUMP: %s must be a positive integer, got %r" % (name, v))
    return int(v)


def _parse_plants(v):
    out = []
    for item in [x for x in v.split(",") if x]:
        kind, _, at = item.partition("@")
        if kind not in ("ring", "ringd", "ringr", "aux", "kda") or not at.isdigit() or int(at) < 1:
            raise RuntimeError("dv2 NANDUMP: bad plant %r (kind@N, kind ring|ringd|ringr|aux|kda)" % item)
        out.append([kind, int(at), False])
    return out


ENABLED = _flag("SGLANG_DV2_NANDUMP")
EVERY = _pos_int("SGLANG_DV2_NANDUMP_EVERY", 8)
MAX_DUMPS = _pos_int("SGLANG_DV2_NANDUMP_MAX", 4)
GAP_S = _pos_int("SGLANG_DV2_NANDUMP_GAP_MS", 1000) / 1000.0
PLANTS = _parse_plants(os.environ.get("SGLANG_DV2_NANDUMP_PLANT", ""))
PLANT_GO = os.environ.get("SGLANG_DV2_NANDUMP_PLANT_GO", "")
if PLANTS and not ENABLED:
    raise RuntimeError("dv2 NANDUMP: SGLANG_DV2_NANDUMP_PLANT needs SGLANG_DV2_NANDUMP=1")
PRINT_ROWS = 24
TKV_POS = 1024
_LIB_MODS = (
    "sglang.kernels.ops.speculative.d1t_rollout",
    "sglang.kernels.ops.speculative.d1m_rollout",
    "sglang.kernels.ops.speculative.d1b_rollout",
)
_S = {"calls": 0, "seen": 0, "pending": False, "dumps": 0, "last": -1e9, "armed": False, "libs": None, "err": False,
      "go": False, "pcalls": 0, "planted": set()}


def _rank():
    try:
        import torch.distributed as dist

        return dist.get_rank() if dist.is_initialized() else 0
    except Exception:
        return -1


def _libs():
    found = []
    for m in _LIB_MODS:
        mod = sys.modules.get(m)
        lib = getattr(mod, "_LIB", None) if mod is not None else None
        if lib is None:
            continue
        try:
            fn = lib.dv2_nf_host_count
        except AttributeError:
            continue
        fn.restype = ctypes.c_ulonglong
        fn.argtypes = []
        found.append((m.rsplit(".", 1)[1].split("_")[0], fn))
    return found


def _poll():
    st = _S
    if st["libs"] is None or (len(st["libs"]) < len(_LIB_MODS) and st["calls"] % 64 == 0):
        st["libs"] = _libs()
    tot = 0
    for _, fn in st["libs"]:
        tot += int(fn())
    if tot > st["seen"]:
        logger.info("DV2_NANDUMP FIRE rank %d call %d nf_host %d -> %d libs %s", _rank(), st["calls"], st["seen"], tot,
                    "/".join(n for n, _ in st["libs"]))
        st["seen"] = tot
        st["pending"] = True


def _rpi(r):
    kv = getattr(r, "kv", None)
    v = getattr(kv, "req_pool_idx", None) if kv is not None else None
    return int(v if v is not None else r.req_pool_idx)


def _bad_float(x):
    """Rows of x (dim 0) holding a non-finite value."""
    x = x.reshape(x.shape[0], -1)
    if x.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        x = x.float()
    if not x.is_floating_point():
        return torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
    return ~torch.isfinite(x).all(dim=1)


def _fp8_kind(pool):
    d = getattr(pool, "dtype", None)
    if d == torch.float8_e4m3fn:
        return "e4m3"
    if d == torch.float8_e5m2:
        return "e5m2"
    return None


def _bad_kv(rows, kind, nbytes=None):
    """KV rows (dim 0) with a non-finite value: fp8 codes when the store is uint8 (only the first nbytes when given)."""
    if rows.dtype == torch.uint8 and kind is not None:
        b = rows.reshape(rows.shape[0], -1)
        if nbytes is not None:
            b = b[:, :nbytes]
        m = 0x7F if kind == "e4m3" else 0x7C
        return ((b & m) == m).any(dim=1)
    return _bad_float(rows)


def _mslots(rtp, rpi):
    """Physical mamba slots of req pool rows rpi (on rpi's device)."""
    m = rtp.req_index_to_mamba_index_mapping
    virt = m[rpi.to(m.device)].to(torch.int64)
    v2p = getattr(rtp, "mamba_v2p_table", None)
    phys = v2p[virt.to(v2p.device)].to(torch.int64) if v2p is not None else virt
    return phys.to(rpi.device)


def _ring_plant_locs(ring, rpi, pos, dev):
    return ring.locs(torch.tensor([rpi], dtype=torch.int64, device=dev), torch.tensor([pos], dtype=torch.int64, device=dev))


def _maybe_plant(w, batch, reqs, hidden, bs):
    st = _S
    if not st["go"]:
        if PLANT_GO and not os.path.exists(PLANT_GO):
            return
        st["go"] = True
        logger.info("DV2_NANDUMP PLANT_GO rank %d call %d", _rank(), st["calls"])
    st["pcalls"] += 1
    for p in PLANTS:
        kind, at, done = p
        if done or st["pcalls"] != at:
            continue
        p[2] = True
        cand = [i for i, r in enumerate(reqs) if r.rid not in st["planted"]]
        if not cand:
            logger.info("DV2_NANDUMP PLANT %s rank %d pcall %d SKIPPED (no unplanted request)", kind, _rank(), at)
            continue
        i = min(cand, key=lambda j: (len(reqs[j].output_ids), j))
        r = reqs[i]
        st["planted"].add(r.rid)
        rpi = _rpi(r)
        dev = hidden.device
        what = ""
        if kind == "aux":
            block = int(w.block_size)
            hidden.reshape(bs, block, -1)[i].fill_(float("nan"))
            what = "hidden rows %d..%d" % (i * block, (i + 1) * block - 1)
        elif kind == "kda":
            rtp = w.model_runner.req_to_token_pool
            phys = _mslots(rtp, torch.tensor([rpi], dtype=torch.int64, device=dev))
            temporal = rtp.mamba_pool.mamba_cache.temporal
            temporal[0].index_fill_(0, phys.to(temporal.device), float("nan"))
            what = "temporal layer 0 slot %d" % int(phys.item())
        elif kind in ("ring", "ringd", "ringr"):
            ring = w.draft_kv_ring
            pos = len(r.origin_input_ids) - 1 if kind == "ring" else int(batch.seq_lens[i].item()) - 2
            loc = _ring_plant_locs(ring, rpi, pos, dev)
            pool = w.draft_model_runner.token_to_kv_pool
            klr, rope_d = int(pool.kv_lora_rank), int(pool.qk_rope_head_dim)
            for buf in pool.kv_buffer:
                if kind == "ringr":  # rope bytes only (row viewed flat: [latent | rope])
                    row = buf.view(buf.shape[0], -1)[loc.to(torch.int64)]
                    if buf.dtype == torch.uint8:
                        row[:, klr:klr + rope_d] = 0x7F
                    else:
                        row[:, klr:klr + rope_d] = float("nan")
                    buf.view(buf.shape[0], -1)[loc.to(torch.int64)] = row
                elif buf.dtype == torch.uint8:
                    buf.index_fill_(0, loc, 0x7F)  # a NaN code in e4m3fn and e5m2
                else:
                    buf.index_fill_(0, loc, float("nan"))
            what = "draft ring pos %d loc %d (%d layers%s)" % (pos, int(loc.item()), len(pool.kv_buffer),
                                                            ", rope bytes %d..%d" % (klr, klr + rope_d - 1) if kind == "ringr" else "")
        logger.info("DV2_NANDUMP PLANT %s rank %d pcall %d call %d row %d rid %s rpi %d age %d L0 %d %s", kind, _rank(), at,
                    st["calls"], i, r.rid, rpi, len(r.output_ids), len(r.origin_input_ids), what)


def _dump(w, batch, reqs, hidden, bs, k):
    t0 = time.monotonic()
    rank = _rank()
    dev = hidden.device
    n = len(reqs)
    rpi_l = [_rpi(r) for r in reqs]
    rpi = torch.tensor(rpi_l, dtype=torch.int64, device=dev)
    seq_l = [int(x) for x in batch.seq_lens[:n].tolist()]
    seq = torch.tensor(seq_l, dtype=torch.int64, device=dev)
    l0_l = [len(r.origin_input_ids) for r in reqs]
    l0 = torch.tensor(l0_l, dtype=torch.int64, device=dev)
    cols = {}
    notes = []

    # aux: this step's hidden rows
    block = int(w.block_size)
    cols["aux"] = _bad_float(hidden.reshape(bs * block, -1)[: n * block]).view(n, block).sum(1)
    cols["blk"] = torch.full((n,), block, dtype=torch.int64, device=dev)

    # kda: every mamba-cache field indexed by slot on dim 1
    rtp = w.model_runner.req_to_token_pool
    kda_names = []
    mslot = None
    sinks = {}
    try:
        mp = getattr(rtp, "mamba_pool", None)
        if mp is not None:
            phys = _mslots(rtp, rpi)
            mslot = phys
            mc = mp.mamba_cache
            nslot = int(mc.temporal.shape[1])
            ok = (phys >= 0) & (phys < nslot)
            physc = torch.where(ok, phys, torch.zeros_like(phys))
            for f in dataclasses.fields(mc):
                val = getattr(mc, f.name)
                ts = list(val) if isinstance(val, (list, tuple)) else [val]
                for j, t in enumerate(ts):
                    if not torch.is_tensor(t) or t.dim() < 2 or int(t.shape[1]) != nslot:
                        continue
                    name = f.name if len(ts) == 1 else "%s%d" % (f.name, j)
                    pc = physc.to(t.device)
                    cnt = torch.zeros(n, dtype=torch.int64, device=t.device)
                    for layer in range(int(t.shape[0])):
                        cnt += _bad_float(t[layer].index_select(0, pc)).to(torch.int64)
                    cnt = cnt.to(dev)
                    cols["kda_" + name] = torch.where(ok, cnt, torch.full_like(cnt, -1))
                    kda_names.append(name)
        else:
            notes.append("no mamba_pool")
    except Exception as e:  # each section fails on its own
        notes.append("kda error %r" % (e,))

    # ring: the drafter KV ring rows of the last window
    try:
        ring = getattr(w, "draft_kv_ring", None)
        if ring is not None:
            dpool = w.draft_model_runner.token_to_kv_pool
            bufs = list(getattr(dpool, "kv_buffer", []) or [])
            fk = _fp8_kind(dpool)
            wl = int(ring.window_left)
            pos = seq[:, None] + torch.arange(-(wl + 1), 0, device=dev)[None, :]
            valid = pos >= 0
            posc = pos.clamp(min=0)
            locs = ring.locs(rpi[:, None].expand_as(posc), posc).to(torch.int64)
            if bufs:
                nrow = int(bufs[0].shape[0])
                inr = (locs >= 0) & (locs < nrow)
                locc = torch.where(inr, locs, torch.zeros_like(locs)).reshape(-1)
                bad = torch.zeros(locc.numel(), dtype=torch.bool, device=dev)
                klr = getattr(dpool, "kv_lora_rank", None)
                rope_d = getattr(dpool, "qk_rope_head_dim", None)
                split = fk is not None and bufs[0].dtype == torch.uint8 and klr is not None and rope_d is not None
                if split:  # v0.3 ringB: per-row byte counts, latent / rope parts, summed over layers
                    klr, rope_d = int(klr), int(rope_d)
                    nm = 0x7F if fk == "e4m3" else 0x7C
                    sm = 0x7E if fk == "e4m3" else 0x7B
                    bcnt = {c: torch.zeros(locc.numel(), dtype=torch.int64, device=dev) for c in ("Bn", "Br", "Sn", "Sr")}
                for buf in bufs:
                    rows_ = buf.index_select(0, locc)
                    bad |= _bad_kv(rows_, fk)
                    if split:
                        b = rows_.reshape(rows_.shape[0], -1)
                        if b.shape[1] >= klr + rope_d:
                            bl, br_ = b[:, :klr], b[:, klr:klr + rope_d]
                            bcnt["Bn"] += ((bl & nm) == nm).sum(1)
                            bcnt["Br"] += ((br_ & nm) == nm).sum(1)
                            bcnt["Sn"] += ((bl & 0x7F) == sm).sum(1)
                            bcnt["Sr"] += ((br_ & 0x7F) == sm).sum(1)
                        else:
                            split = False
                            notes.append("ringB: row %d B < %d+%d, not split" % (b.shape[1], klr, rope_d))
                bad = bad.view(n, wl + 1) & valid & inr
                rd = valid & (pos >= ring.min_pos[rpi].to(torch.int64)[:, None])  # the rows the drafter reads
                if split:
                    rdi = (rd & inr).to(torch.int64)
                    for c, v in bcnt.items():
                        cols["ring" + c] = (v.view(n, wl + 1) * rdi).sum(1)
                isp = pos < l0[:, None]
                cols["ringP"] = (bad & rd & isp).sum(1)
                cols["ringPn"] = (rd & isp).sum(1)
                cols["ringD"] = (bad & rd & ~isp).sum(1)
                cols["ringDn"] = (rd & ~isp).sum(1)
                cols["ringM"] = (bad & ~rd).sum(1)
                cols["ringOOB"] = (valid & ~inr).sum(1)
                rel = pos - l0[:, None]
                big = 1 << 40
                br = bad & rd
                cols["ringFirst"] = torch.where(br, rel, torch.full_like(rel, big)).min(1).values
                cols["ringLast"] = torch.where(br, rel, torch.full_like(rel, -big)).max(1).values
                sr = int(getattr(ring, "sink_rows", 1))
                sb = torch.zeros(sr, dtype=torch.bool, device=dev)
                for buf in bufs:
                    sb |= _bad_kv(buf[:sr], fk)
                sinks["draft_sink"] = sb.any()
            cols["ringMin"] = ring.min_pos[rpi].to(torch.int64)
            slot_of = getattr(ring, "_slot_of", {}) or {}
            cols["staged"] = torch.tensor([int(x in slot_of) for x in rpi_l], dtype=torch.int64, device=dev)
        else:
            notes.append("no draft_kv_ring")
    except Exception as e:  # each section fails on its own
        notes.append("ring error %r" % (e,))

    # corr: the corrector ring of its window
    try:
        cc = getattr(w, "corrector_context", None)
        if cc is not None:
            cr = cc.ring
            wc = int(cr.rows_per_req)
            pos = seq[:, None] + torch.arange(-wc, 0, device=dev)[None, :]
            valid = pos >= 0
            posc = pos.clamp(min=0)
            locs = cr.locs(rpi[:, None].expand_as(posc), posc).to(torch.int64)
            inr = (locs >= 0) & (locs < int(cc.kv.shape[0]))
            locc = torch.where(inr, locs, torch.zeros_like(locs)).reshape(-1)
            bad = _bad_float(cc.kv.index_select(0, locc)).view(n, wc) & valid & inr
            cmin = cr.min_pos[rpi].to(torch.int64)
            vm = pos >= cmin[:, None]
            cols["corrV"] = (bad & vm).sum(1)
            cols["corrM"] = (bad & ~vm).sum(1)
            cols["corrMin"] = cmin
            sinks["corr_sink"] = _bad_float(cc.kv[: int(getattr(cr, "sink_rows", 1))]).any()
        else:
            notes.append("no corrector_context")
    except Exception as e:  # each section fails on its own
        notes.append("corr error %r" % (e,))

    # tkv (best effort): target MLA KV rows of the last TKV_POS positions
    try:
        tpool = w.model_runner.token_to_kv_pool
        fpool = getattr(tpool, "full_kv_pool", tpool)
        tbufs = list(getattr(fpool, "kv_buffer", []) or [])
        if tbufs:
            r2t = rtp.req_to_token
            pos = seq[:, None] + torch.arange(-TKV_POS, 0, device=dev)[None, :]
            valid = (pos >= 0) & (pos < int(r2t.shape[1]))
            posc = pos.clamp(min=0, max=int(r2t.shape[1]) - 1)
            locs = r2t.index_select(0, rpi).gather(1, posc).to(torch.int64)
            nrow = int(tbufs[0].shape[0])
            inr = (locs >= 0) & (locs < nrow)
            locc = torch.where(inr & valid, locs, torch.zeros_like(locs)).reshape(-1)
            fk = _fp8_kind(fpool)
            klr = getattr(fpool, "kv_lora_rank", None)
            rope = getattr(fpool, "qk_rope_head_dim", None)
            width = int(tbufs[0].reshape(nrow, -1).shape[1])
            nb = None
            if tbufs[0].dtype == torch.uint8 and klr is not None and rope is not None and width != int(klr) + int(rope):
                nb = int(klr)
                notes.append("tkv row %d B != %d+%d: first %d B checked as fp8" % (width, int(klr), int(rope), nb))
            bad = torch.zeros(locc.numel(), dtype=torch.bool, device=dev)
            for buf in tbufs:
                bad |= _bad_kv(buf.index_select(0, locc), fk, nb)
            bad = bad.view(n, TKV_POS) & valid & inr
            isp = pos < l0[:, None]
            cols["tkvP"] = (bad & isp).sum(1)
            cols["tkvD"] = (bad & ~isp).sum(1)
            cols["tkvOOB"] = (valid & ~inr).sum(1)
        else:
            notes.append("no target kv_buffer")
    except Exception as e:  # best effort only
        notes.append("tkv error %r" % (e,))

    if mslot is not None:
        cols["mslot"] = mslot
    names = list(cols)
    host = dict(zip(names, torch.stack([cols[c].to(torch.int64).reshape(n) for c in names]).tolist()))
    hs = {k2: bool(v.item()) for k2, v in sinks.items()}
    flag_keys = ["aux", "ringP", "ringD", "corrV"] + ["kda_" + x for x in kda_names]
    info_keys = ["ringM", "corrM", "tkvP", "tkvD", "ringBr", "ringSr"]
    flagged = [i for i in range(n) if any(host.get(c, [0] * n)[i] > 0 for c in flag_keys)]
    ctl = next((i for i in range(n) if i not in flagged), None)
    ms = (time.monotonic() - t0) * 1e3
    logger.info("DV2_NANDUMP DUMP rank %d dump %d call %d nf_host %d bs %d flagged %d control %s kda_fields %s sinks %s notes %s "
                "ms %.1f", rank, k, _S["calls"], _S["seen"], n, len(flagged), ctl, ",".join(kda_names) or "-",
                ",".join("%s=%d" % (a, b) for a, b in hs.items()) or "-", "; ".join(notes) or "-", ms)
    for i in flagged[:PRINT_ROWS] + ([ctl] if ctl is not None else []):
        r = reqs[i]
        g = lambda c, d="-": host[c][i] if c in host else d  # noqa: E731
        kda_s = " ".join("%s=%s" % (x, g("kda_" + x)) for x in kda_names) or "-"
        logger.info(
            "DV2_NANDUMP ROW rank %d dump %d %s row %d rid %s rpi %d mslot %s L %d L0 %d age %d P %s:%s | aux %s/%s | kda %s | "
            "ring P %s/%s D %s/%s first %s last %s M %s min %s staged %s oob %s | ringB Bn %s Br %s Sn %s Sr %s | corr V %s M %s min %s | "
            "tkv P %s D %s oob %s",
            rank, k, "CONTROL" if i == ctl else "BAD", i, r.rid, rpi_l[i], g("mslot"), seq_l[i], l0_l[i], len(r.output_ids),
            getattr(r, "bootstrap_host", None), getattr(r, "bootstrap_room", None), g("aux"), g("blk"), kda_s, g("ringP"),
            g("ringPn"), g("ringD"), g("ringDn"), g("ringFirst"), g("ringLast"), g("ringM"), g("ringMin"), g("staged"), g("ringOOB"),
            g("ringBn"), g("ringBr"), g("ringSn"), g("ringSr"), g("corrV"), g("corrM"), g("corrMin"), g("tkvP"), g("tkvD"), g("tkvOOB"))
    tot = {c: sum(1 for i in range(n) if host.get(c, [0] * n)[i] > 0) for c in flag_keys + info_keys}
    logger.info("DV2_NANDUMP SUMMARY rank %d dump %d requests_with %s (INFO, not flags: %s)", rank, k,
                " ".join("%s=%d" % (c, v) for c, v in tot.items()), ",".join(info_keys))


def on_hidden(w, batch, hidden, bs):
    """At the verify step, right after the target forward: plants (smoke only), the guard poll, a pending dump."""
    st = _S
    if st["err"]:
        return
    try:
        reqs = getattr(batch, "reqs", None)
        if not reqs or hidden is None or bs <= 0 or len(reqs) > bs:
            return
        st["calls"] += 1
        if not st["armed"]:
            st["armed"] = True
            logger.info("DV2_NANDUMP ARMED v%s rank %d every %d max %d gap_ms %d plants %s go %s", VERSION, _rank(), EVERY,
                        MAX_DUMPS, int(GAP_S * 1000), ",".join("%s@%d" % (p[0], p[1]) for p in PLANTS) or "-", PLANT_GO or "-")
        if PLANTS:
            _maybe_plant(w, batch, reqs, hidden, bs)
        if st["calls"] % EVERY == 0 or st["pending"]:
            _poll()
        now = time.monotonic()
        if st["pending"] and st["dumps"] < MAX_DUMPS and now - st["last"] >= GAP_S:
            st["pending"] = False
            st["dumps"] += 1
            st["last"] = now
            _dump(w, batch, reqs, hidden, bs, st["dumps"])
    except Exception as e:
        st["err"] = True
        logger.warning("DV2_NANDUMP ERROR rank %d %r: NANDUMP stops for this process", _rank(), e)
