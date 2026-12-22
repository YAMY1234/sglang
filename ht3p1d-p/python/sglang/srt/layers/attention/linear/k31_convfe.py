# k31_convfe.py v0.6 (12-18 PST, Claude Code, Kimi K3.1 Atrium pff): fork windows. An Atrium fork state (fork_conv: conv_len raw
# input rows ending at the fork position -> its own conv slot) takes its rows from the side buffer, registered by the same track
# kernel as the track snapshot rows; the served path took them from the pre-conv mixed_qkv, which an engaged pass never has.
# FORKS = True tells kda_backend this module writes fork windows. Kernels, plan, GEMM fork and CHECK are v0.5 bytes otherwise.
# k31_convfe.py v0.5 (prefill-k PFKG372.5, 12-09 PST, Claude Code; v0.5 is LOG ONLY: K31PF_CONVFE_LOG_MIN (default 64, the v0.4 value)
# sets the first call count at which the counter line prints (then every power of two), so a short K-BOOT with fewer than 64 calls a
# process still shows its stats counter (K-3). Every kernel, the plan builder, the GEMM fork, take / finish and CHECK are v0.4 bytes.)
# k31_convfe.py v0.4 (prefill-k PFKG372.4, 12-09 PST, Claude Code; v0.4: every plan region in the packed device buffer starts on a
# 16-byte boundary and the varying int args (t_out, track n / base) are not specialized, so the Triton fix / state / track kernels
# compile one variant each instead of one per (npc % 4, S % 4, rows % 16) class (I: cve4c's 8.2 ms finish median was compiles);
# the plan's H2D goes through a persistent 2-slot pinned ring (event-guarded) instead of a pinned alloc a pass; host ms per hook
# summed in STATS (plan / inproj / finish) and printed in the counter line. v0.3: declines non-FP32 conv weights (served qkv_conv1d is
# params_dtype float32, kimi_k3 f42566fc l.3157-3163; cve4b: BF16 weights not bitwise vs the served conv, FP32 bitwise); v0.2: t21 cache key from the call's own new key (v0.1 scan missed it, cve4 9e3a); plain ASCII; K3.1 campaign, VR200 internal; RIG ONLY).
# CONVF-E served host path (DESIGN_CONVF_1209 s16 / s17). The KDA in-projection (kda_in, K31PF_DENSE_MXFP4 fp4 mode, N 49,152)
# runs as 3 conv-plane launches of the flashinfer 0.7.2 sm107 FP4 GEMM (tactic t21 = T256 swap_ab; a forked module whose epilogue
# runs the width-4 causal conv + SiLU on its register window and saves the plan's pre-conv rows to a side buffer) plus 1 g-plane
# launch (stock epilogue, tactic T128). The KDA backend's forward_extend then takes the track snapshot from the side rows and runs the
# Triton fix-up (tile-first / sequence-first tokens) and the conv-state write-back instead of the served causal conv. This is cve2's
# oA form (UNIT PASS bitwise on B1 / B2 / B3; NET -150..-193 us a call at X32, cve2 / cve3c), wrapped for the served tree.
# Words: K31PF_CONVFE=1 (on); K31PF_CONVFE_CHECK=N (the first N engaged calls a process also run the served pair and compare
#   bitwise: q / k / v planes, the conv pool, g; one CHECK line each); K31PF_CONVFE_MIN_ROWS (default 2048); K31PF_CONVFE_LOG_MIN (v0.5, default 64).
# Engages only on eager extend passes without speculation, CP interleave, TBO or a prefill graph; FlashInfer KDA prefill with the
# Q/K/V planes word; the served conv form K31PO_CONVW=128x512x4x4xTxf; an fp4 kda_in; no conv bias; rows >= MIN_ROWS. Else: served.
# Hooks (apply_convfe.py): kimi_k3.py KDA forward -> note_fb(forward_batch); forward_qkvbfg_fused's last else -> inproj();
#   kda_backend.py init_forward_metadata (end) -> plan_pass(); forward_extend (snapshot + conv) -> take() / finish().
import hashlib
import importlib
import importlib.util
import logging
import os
import re
import sys
import time
import types
import weakref

import numpy as np
import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)
VERSION = "0.6"
FORKS = True  # v0.6: fork windows come from the side rows (kda_backend checks this before an engaged fork pass)
try:
    FILE_MD5 = hashlib.md5(open(__file__, "rb").read()).hexdigest()[:8]
except Exception:  # noqa: BLE001
    FILE_MD5 = "nofile"
ON = os.environ.get("K31PF_CONVFE", "0") == "1"
CHECK_N = int(os.environ.get("K31PF_CONVFE_CHECK", "0") or 0)
MIN_ROWS = int(os.environ.get("K31PF_CONVFE_MIN_ROWS", "2048") or 2048)
LOG_MIN = max(1, int(os.environ.get("K31PF_CONVFE_LOG_MIN", "64") or 64))  # v0.5, log only
CONVW_FORM = "128x512x4x4xTxf"
NCONV, PLANE, NQKVG = 36864, 12288, 49152
ROWB = NCONV * 2  # side row bytes (BF16, all q / k / v channels of one token)
TILE, SR = 256, 3
T128 = ((256, 256), (2, 1), False, False, "sm107", (128, 256, 128, 256, 0))
T21 = ((256, 256), (2, 1), True, False, "sm107", (256, 256, 128, 256, 0))
S7N = "flashinfer.gemm.kernels.dense_blockscaled_gemm_sm107"
# ASM form A (cve2: B1 interior bitwise 1.000000; the served CONVW conv's PTX order): FMA taps (tap 0 against +0), ex2.approx of
# acc * -log2e, add 1, div.full.
ASM_A = ("{ .reg .f32 cvA, cvT, cvE, cvD;\n"
         "fma.rn.f32 cvA, $1, $5, 0f00000000;\nfma.rn.f32 cvA, $2, $6, cvA;\nfma.rn.f32 cvA, $3, $7, cvA;\n"
         "fma.rn.f32 cvA, $4, $8, cvA;\n"
         "mul.rn.f32 cvT, cvA, 0fBFB8AA3B;\nex2.approx.f32 cvE, cvT;\nadd.rn.f32 cvD, cvE, 0f3F800000;\n"
         "div.full.f32 $0, cvA, cvD; }")

STATS = {"plans": 0, "calls": 0, "finish": 0, "checks": 0, "check_pass": 0, "check_fail": 0, "grow": 0, "declines": {},
         "plan_ms": 0.0, "plan_ms_max": 0.0, "inproj_ms": 0.0, "inproj_ms_max": 0.0, "finish_ms": 0.0, "finish_ms_max": 0.0}
_G = types.SimpleNamespace(gemm=None, gemm_err=None, epoch=0, pk=None, pk_cap=0, pk_extra=0, side=None, side_rows=0,
                           fb=None, noted=set(), hb=None, hev=None, hi=0)


def _a4(n):
    """int32 count rounded up to a 16-byte multiple (v0.4)."""
    return -(-int(n) // 4) * 4


def _host_ms(key, t0):
    dt = (time.perf_counter() - t0) * 1e3
    STATS[key] += dt
    if dt > STATS[key + "_max"]:
        STATS[key + "_max"] = dt
    return dt
CURRENT = None
_PENDING = {}
# Unit-test injection points (empty when served): act_quant(x2) -> (xq, xs); planes_ok(backend) -> bool; is_interleave(fb) -> bool;
# mx4_type -> the Mxfp4SwizzledInput class or None. TEST-ONLY plants: SKIP_FIX, SKIP_TRACK, MUT (fix kernel carries).
HOOKS = {}
SKIP_FIX = False
SKIP_TRACK = False
MUT = 0


def _note_once(key, msg, warn=False):
    if key in _G.noted:
        return
    _G.noted.add(key)
    (logger.warning if warn else logger.info)(msg)


def _decline(reason):
    d = STATS["declines"]
    d[reason] = d.get(reason, 0) + 1
    _note_once("decline:" + reason, "K31PF_CONVFE DECLINE reason=%s (first; served path)" % reason)
    return None


def _counter_log():
    c = STATS["calls"]
    if c >= LOG_MIN and not c & (c - 1):
        logger.info("K31PF_CONVFE v%s calls=%d plans=%d finish=%d checks=%d check_pass=%d check_fail=%d grow=%d side_rows=%d "
                    "declines=%s host_ms_avg plan=%.3f inproj=%.3f finish=%.3f host_ms_max plan=%.2f inproj=%.2f finish=%.2f",
                    VERSION, c, STATS["plans"], STATS["finish"], STATS["checks"], STATS["check_pass"],
                    STATS["check_fail"], STATS["grow"], _G.side_rows, STATS["declines"],
                    STATS["plan_ms"] / max(STATS["plans"], 1), STATS["inproj_ms"] / max(c, 1),
                    STATS["finish_ms"] / max(STATS["finish"], 1), STATS["plan_ms_max"], STATS["inproj_ms_max"],
                    STATS["finish_ms_max"])


def _wref(o):
    try:
        return weakref.ref(o)
    except TypeError:
        return lambda o=o: o


def note_fb(fb):
    """KDA layer forward: the forward batch of the pass now running (the plan is valid only for it)."""
    _G.fb = _wref(fb) if fb is not None else None


# ---------------------------------------------------------------------------------------------------------------- plan (host)
def build_plan_fast(seq_lens, t_phys, tile=TILE, piece=4):
    """cvf_plan.build_plan_fast without the device-side terms (init flags, cache slots, track rows come from the backend).
    Fix tokens: the first 3 tokens of every tile and of every sequence. Saved rows: each fix token's window inside its sequence and
    each sequence's last min(3, L) rows. slot[t] = side row of token t; mask = one bit a saved token (32 a word, t_phys / 32 words)."""
    lens = np.asarray(seq_lens, dtype=np.int64)
    S = int(lens.shape[0])
    assert S >= 1 and int(lens.min()) >= 1
    starts = np.zeros(S + 1, dtype=np.int64)
    starts[1:] = np.cumsum(lens)
    T = int(starts[-1])
    assert t_phys >= T and t_phys % 32 == 0
    sr = SR
    b = np.arange(tile, T, tile, dtype=np.int64)
    cand = np.concatenate([(b[:, None] + np.arange(sr)[None, :]).ravel(),
                           (starts[:-1, None] + np.arange(sr)[None, :]).ravel()])
    seqc = np.searchsorted(starts, cand, side="right") - 1
    keep = (cand < T) & (cand < starts[np.minimum(seqc + 1, S)])
    fix = np.unique(cand[keep])
    fseq = np.searchsorted(starts, fix, side="right") - 1
    fs = starts[fseq]
    win = fix[:, None] - np.arange(sr, -1, -1)[None, :]
    wok = win >= fs[:, None]
    e = starts[1:]
    tail = e[:, None] - np.arange(sr, 0, -1)[None, :]
    tok = tail >= starts[:-1, None]
    need = np.unique(np.concatenate([win[wok], tail[tok]]))
    slot = np.full((t_phys,), -1, dtype=np.int32)
    slot[need] = np.arange(need.shape[0], dtype=np.int32)
    nw = t_phys // 32
    bits = np.zeros((nw * 32,), dtype=np.uint64)
    bits[need] = 1
    mask = (bits.reshape(nw, 32) << np.arange(32, dtype=np.uint64)[None, :]).sum(axis=1).astype(np.uint32)
    if fix.shape[0]:
        brk = np.ones(fix.shape[0], dtype=bool)
        brk[1:] = (fix[1:] != fix[:-1] + 1) | (fseq[1:] != fseq[:-1])
        run_id = np.cumsum(brk) - 1
        run_start = np.flatnonzero(brk)
        pos = np.arange(fix.shape[0]) - run_start[run_id]
        pidx = np.flatnonzero(brk | (pos % piece == 0))
        pn = np.diff(np.append(pidx, fix.shape[0]))
        pc = np.stack([fix[pidx], pn, fseq[pidx]], axis=1).astype(np.int32)
    else:
        pc = np.zeros((0, 3), dtype=np.int32)
    return {"T": T, "t_phys": t_phys, "S": S, "nslots": int(need.shape[0]), "slot": slot, "mask": mask,
            "piece_tok": pc[:, 0].copy(), "piece_n": pc[:, 1].copy(), "piece_seq": pc[:, 2].copy(),
            "seq_start": starts[:-1].astype(np.int32), "seq_len": lens.astype(np.int32)}


# ---------------------------------------------------------------------------------------------------------------- Triton kernels
@triton.jit(do_not_specialize=["n", "base"])
def _cvfe_track_kernel(idx_ptr, slot_ptr, mask_ptr, n, base, BLOCK: tl.constexpr):
    """Track-snapshot rows: a fresh side slot each (slot[t] = base + i) and the token's mask bit (consistent under duplicates:
    the epilogue, the snapshot and the fix-up all read slot[t] after this kernel)."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    t = tl.load(idx_ptr + i, mask=m, other=0).to(tl.int32)
    tl.store(slot_ptr + t, base + i, mask=m)
    bit = tl.full([BLOCK], 1, tl.int32) << (t & 31)
    tl.atomic_or(mask_ptr + (t >> 5), bit, mask=m)


@triton.jit(do_not_specialize=["t_out"])
def _cvfe_fix_kernel(side_ptr, slot_ptr, pool_ptr, w_ptr, out_ptr,
                     piece_tok_ptr, piece_n_ptr, piece_seq_ptr, seq_start_ptr, seq_init_ptr, seq_cidx_ptr,
                     t_out, stride_pool_seq, stride_pool_tok, stride_pool_dim,
                     D: tl.constexpr, PLANE_: tl.constexpr, BLOCK: tl.constexpr, PIECE: tl.constexpr, MUT_: tl.constexpr):
    # cvf_fix.py v0.1 _cvf_fix_kernel (cve2 / cve3 UNIT PASS), unchanged
    pid = tl.program_id(0)
    cb = tl.program_id(1)
    cols = cb * BLOCK + tl.arange(0, BLOCK)
    f0 = tl.load(piece_tok_ptr + pid)
    n = tl.load(piece_n_ptr + pid)
    q = tl.load(piece_seq_ptr + pid)
    s = tl.load(seq_start_ptr + q)
    hi = tl.load(seq_init_ptr + q)
    if MUT_ == 2:
        hi = hi * 0
    ci = tl.load(seq_cidx_ptr + q).to(tl.int64)
    w_col0 = tl.load(w_ptr + cols * 4 + 0)
    w_col1 = tl.load(w_ptr + cols * 4 + 1)
    w_col2 = tl.load(w_ptr + cols * 4 + 2)
    w_col3 = tl.load(w_ptr + cols * 4 + 3)
    pool_cols = pool_ptr + ci * stride_pool_seq + cols * stride_pool_dim
    u = f0 - 3
    ins = u >= s
    sl = tl.load(slot_ptr + u, mask=ins, other=0).to(tl.int64)
    xs = tl.load(side_ptr + sl * D + cols, mask=ins, other=0.0).to(tl.float32)
    ust = (u < s) & (hi != 0)
    xo = tl.load(pool_cols + (3 - (s - u)) * stride_pool_tok, mask=ust, other=0.0).to(tl.float32)
    c0 = tl.where(ins, xs, xo)
    u = f0 - 2
    ins = u >= s
    sl = tl.load(slot_ptr + u, mask=ins, other=0).to(tl.int64)
    xs = tl.load(side_ptr + sl * D + cols, mask=ins, other=0.0).to(tl.float32)
    ust = (u < s) & (hi != 0)
    xo = tl.load(pool_cols + (3 - (s - u)) * stride_pool_tok, mask=ust, other=0.0).to(tl.float32)
    c1 = tl.where(ins, xs, xo)
    u = f0 - 1
    ins = u >= s
    sl = tl.load(slot_ptr + u, mask=ins, other=0).to(tl.int64)
    xs = tl.load(side_ptr + sl * D + cols, mask=ins, other=0.0).to(tl.float32)
    ust = (u < s) & (hi != 0)
    xo = tl.load(pool_cols + (3 - (s - u)) * stride_pool_tok, mask=ust, other=0.0).to(tl.float32)
    c2 = tl.where(ins, xs, xo)
    acc_preload = tl.zeros((BLOCK,), dtype=tl.float32)
    p = (cb * BLOCK) // PLANE_
    pc = cols - p * PLANE_
    out_base = out_ptr + p.to(tl.int64) * t_out * PLANE_ + pc
    for k in tl.static_range(PIECE):
        t = f0 + k
        valid = k < n
        slk = tl.load(slot_ptr + t, mask=valid, other=0).to(tl.int64)
        x0 = tl.load(side_ptr + slk * D + cols, mask=valid, other=0.0).to(tl.float32)
        acc = acc_preload
        acc += c0 * w_col0
        acc += c1 * w_col1
        acc += c2 * w_col2
        acc += x0 * w_col3
        acc = acc / (1 + tl.exp(-acc))
        tl.store(out_base + t.to(tl.int64) * PLANE_, acc, mask=valid)
        c0 = c1
        c1 = c2
        c2 = x0


@triton.jit
def _cvfe_state_kernel(side_ptr, slot_ptr, pool_ptr, seq_start_ptr, seq_len_ptr, seq_init_ptr, seq_cidx_ptr,
                       stride_pool_seq, stride_pool_tok, stride_pool_dim, D: tl.constexpr, BLOCK: tl.constexpr):
    # cvf_fix.py v0.1 _cvf_state_kernel (MUT 0), unchanged
    q = tl.program_id(0)
    cb = tl.program_id(1)
    cols = cb * BLOCK + tl.arange(0, BLOCK)
    ci0 = tl.load(seq_cidx_ptr + q).to(tl.int64)
    live = ci0 >= 0
    ci = tl.where(live, ci0, 0)
    s = tl.load(seq_start_ptr + q)
    L = tl.load(seq_len_ptr + q)
    hi = tl.load(seq_init_ptr + q)
    e = s + L
    pool_cols = pool_ptr + ci * stride_pool_seq + cols * stride_pool_dim
    u = e - 3
    ins = u >= s
    sl = tl.load(slot_ptr + u, mask=ins, other=0).to(tl.int64)
    xs = tl.load(side_ptr + sl * D + cols, mask=ins, other=0.0)
    xo = tl.load(pool_cols + (0 + L) * stride_pool_tok, mask=(~ins) & (hi != 0), other=0.0)
    n0 = tl.where(ins, xs, xo)
    u = e - 2
    ins = u >= s
    sl = tl.load(slot_ptr + u, mask=ins, other=0).to(tl.int64)
    xs = tl.load(side_ptr + sl * D + cols, mask=ins, other=0.0)
    xo = tl.load(pool_cols + (1 + L) * stride_pool_tok, mask=(~ins) & (hi != 0), other=0.0)
    n1 = tl.where(ins, xs, xo)
    u = e - 1
    ins = u >= s
    sl = tl.load(slot_ptr + u, mask=ins, other=0).to(tl.int64)
    xs = tl.load(side_ptr + sl * D + cols, mask=ins, other=0.0)
    xo = tl.load(pool_cols + (2 + L) * stride_pool_tok, mask=(~ins) & (hi != 0), other=0.0)
    n2 = tl.where(ins, xs, xo)
    tl.debug_barrier()
    tl.store(pool_cols + 0 * stride_pool_tok, n0, mask=live)
    tl.store(pool_cols + 1 * stride_pool_tok, n1, mask=live)
    tl.store(pool_cols + 2 * stride_pool_tok, n2, mask=live)


def nvariants():
    """v0.4 INFO: compiled variants a Triton kernel holds (Triton 3.x device_caches[dev][0]; -1 unknown layout, -2 error)."""
    out = {}
    for nm, fn in (("track", _cvfe_track_kernel), ("fix", _cvfe_fix_kernel), ("state", _cvfe_state_kernel)):
        n = -1
        try:
            dc = getattr(fn, "device_caches", None)
            if dc:
                n = sum(len(v[0]) for v in dc.values())
            elif getattr(fn, "cache", None):
                n = sum(len(v) for v in fn.cache.values())
        except Exception:  # noqa: BLE001
            n = -2
        out[nm] = n
    return out


# ---------------------------------------------------------------------------------------------------------------- served-tree glue
def _act_quant(x2):
    f = HOOKS.get("act_quant")
    if f is None:
        from sglang.srt.models.kimi_k3_basisb import _k31pf_dmx4_act_quant as f
    return f(x2)


def _mx4_type():
    if "mx4_type" in HOOKS:
        return HOOKS["mx4_type"]
    try:
        from sglang.srt.models.kimi_k3_basisb import Mxfp4SwizzledInput
        return Mxfp4SwizzledInput
    except Exception:  # noqa: BLE001
        return None


def _planes_ok(backend):
    f = HOOKS.get("planes_ok")
    if f is not None:
        return bool(f(backend))
    from sglang.srt.environ import envs
    return bool(envs.SGLANG_KDA_PREFILL_CONV_QKV_PLANES.get()) and backend.kernel_dispatcher.prefill_backend.is_flashinfer()


def _is_interleave(fb):
    f = HOOKS.get("is_interleave")
    if f is not None:
        return bool(f(fb))
    from sglang.srt.layers.cp.interleave import is_interleave_extend
    return bool(is_interleave_extend(fb))


def _ensure(dev, t_phys, extra, side_rows):
    grow = []
    if _G.pk is None or t_phys > _G.pk_cap or extra > _G.pk_extra:
        cap = max(t_phys, _G.pk_cap)
        cap = -(-cap // 8192) * 8192
        ex = max(extra, _G.pk_extra, 4096)
        _G.pk = torch.zeros(cap + cap // 32 + ex, dtype=torch.int32, device=dev)
        _G.pk_cap, _G.pk_extra = cap, ex
        # v0.4: persistent pinned ring (2 slots, an event each) for the plan's one H2D copy a pass
        _G.hb = [torch.zeros(_G.pk.numel(), dtype=torch.int32, pin_memory=True) for _ in range(2)]
        _G.hev = [None, None]
        _G.hi = 0
        grow.append("pk cap=%d extra=%d" % (cap, ex))
    if _G.side is None or side_rows > _G.side_rows:
        rows = max(side_rows, int(_G.side_rows * 1.25), 1024)
        _G.side = None
        _G.side = torch.empty((rows, NCONV), dtype=torch.bfloat16, device=dev)
        _G.side_rows = rows
        grow.append("side rows=%d (%.1f MB)" % (rows, rows * ROWB / 1e6))
    if grow:
        _G.epoch += 1
        STATS["grow"] += 1
        logger.info("K31PF_CONVFE GROW epoch=%d %s", _G.epoch, "; ".join(grow))


def plan_pass(backend, fb):
    """kda_backend.init_forward_metadata (end): build this pass's plan (one for all KDA layers) or none."""
    global CURRENT
    CURRENT = None
    _PENDING.clear()
    if not ON:
        return None
    try:
        CURRENT = _plan_pass(backend, fb)
    except Exception as exc:  # noqa: BLE001
        _note_once("plan_exc", "K31PF_CONVFE PLAN ERROR %s: %s" % (type(exc).__name__, str(exc)[:300]), warn=True)
        CURRENT = _decline("plan_error")
    return CURRENT


def _plan_pass(backend, fb):
    fm = fb.forward_mode
    if not fm.is_extend_without_speculative():
        return None
    lens = fb.extend_seq_lens_cpu
    if lens is None or len(lens) != fb.batch_size or getattr(fb, "tbo_parent_token_range", None) is not None:
        return _decline("lens")
    T = int(sum(int(v) for v in lens))
    if T < MIN_ROWS:
        return None
    if getattr(backend, "prefill_graph_metadata", None) is not None:
        return _decline("prefill_graph")
    if os.environ.get("K31PO_CONVW", "") != CONVW_FORM:
        return _decline("convw")
    if not _planes_ok(backend):
        return _decline("planes")
    if _is_interleave(fb):
        return _decline("cp_interleave")
    meta = backend.forward_metadata
    cidx = meta.mamba_cache_indices
    epl = fb.extend_prefix_lens
    S = len(lens)
    if cidx is None or epl is None or cidx.numel() < S or epl.numel() < S:
        return _decline("cache_meta")
    lnt = getattr(meta, "logical_num_tokens", None)
    if lnt is not None and int(lnt) != T:
        return _decline("logical")
    rows_phys = T
    ids = getattr(fb, "input_ids", None)
    if ids is not None:
        rows_phys = max(T, int(ids.shape[0]))
    t_phys = -(-rows_phys // TILE) * TILE
    th = time.perf_counter()
    p = build_plan_fast(lens, t_phys)
    tci = csi = None
    ntr = 0
    if getattr(meta, "has_mamba_track_mask", False):
        tci, csi = meta.track_conv_indices, meta.conv_states_mask_indices
        if tci is None or csi is None:
            return _decline("track_meta")
        ntr = int(tci.numel())
    fk = getattr(meta, "fork_conv", None)  # v0.6: (rows [n, conv_len], slots [n]) of Atrium fork states
    nfk = 0 if fk is None else int(fk[0].numel())
    npc = int(p["piece_tok"].shape[0])
    dev = cidx.device
    a, b = _a4(npc), _a4(S)  # v0.4: each region starts on a 16-byte boundary (cap is a multiple of 8,192, cap // 32 of 256)
    _ensure(dev, t_phys, 3 * a + 2 * b, p["nslots"] + ntr + nfk)
    cap = _G.pk_cap
    o = cap + cap // 32
    tot = o + 3 * a + 2 * b
    hi = _G.hi
    _G.hi ^= 1
    if _G.hev[hi] is not None:
        _G.hev[hi].synchronize()  # the copy from this slot two passes ago (long done)
    host = _G.hb[hi]
    h = host.numpy()
    h[:tot] = 0
    h[:t_phys] = p["slot"]
    h[cap:cap + t_phys // 32] = p["mask"].view(np.int32)
    h[o:o + npc] = p["piece_tok"]
    h[o + a:o + a + npc] = p["piece_n"]
    h[o + 2 * a:o + 2 * a + npc] = p["piece_seq"]
    h[o + 3 * a:o + 3 * a + S] = p["seq_start"]
    h[o + 3 * a + b:o + 3 * a + b + S] = p["seq_len"]
    pk = _G.pk
    pk[:tot].copy_(host[:tot], non_blocking=True)
    ev = torch.cuda.Event()
    ev.record()
    _G.hev[hi] = ev
    slot, mask = pk[:cap], pk[cap:o]
    if ntr and not SKIP_TRACK:
        idx = tci.reshape(-1)
        if idx.data_ptr() % 16:
            idx = idx.clone()
        _cvfe_track_kernel[(triton.cdiv(ntr, 256),)](idx, slot, mask, ntr, p["nslots"], BLOCK=256)
    if nfk:
        fidx = fk[0].reshape(-1)
        if fidx.data_ptr() % 16:
            fidx = fidx.clone()
        _cvfe_track_kernel[(triton.cdiv(nfk, 256),)](fidx, slot, mask, nfk, p["nslots"] + ntr, BLOCK=256)
    sc = cidx[:S]
    if not sc.is_contiguous() or sc.data_ptr() % 16:
        sc = sc.clone()
    pl = types.SimpleNamespace(
        fb=_wref(fb), T=T, t_phys=t_phys, S=S, npc=npc, nslots=p["nslots"] + ntr + nfk, ntr=ntr, tci=tci, csi=csi,
        fk=fk if nfk else None,
        slot=slot, mask=mask, piece_tok=pk[o:o + npc], piece_n=pk[o + a:o + a + npc], piece_seq=pk[o + 2 * a:o + 2 * a + npc],
        seq_start=pk[o + 3 * a:o + 3 * a + S], seq_len=pk[o + 3 * a + b:o + 3 * a + b + S],
        seq_init=(epl[:S] > 0).to(torch.int32), seq_cidx=sc, epoch=_G.epoch, side=_G.side,
        host_ms=_host_ms("plan_ms", th))
    STATS["plans"] += 1
    _note_once("plan1", "K31PF_CONVFE PLAN first T=%d rows=%d S=%d nslots=%d pieces=%d track_rows=%d host_ms=%.2f" %
               (T, rows_phys, S, pl.nslots, npc, ntr, pl.host_ms))
    return pl


def _layer_state(kl):
    st = getattr(kl, "_k31_convfe_st", None)
    if st is not None:
        return st
    st = types.SimpleNamespace(ok=False, why="")
    try:
        lin = kl.fused_qkvg_proj
        attn = kl.attn
        qm = getattr(lin, "quant_method", None)
        w = lin.weight
        ws = getattr(lin, "k31pf_dmx4_weight_scale", None)
        cw = attn.conv_weights
        if getattr(qm, "k31pf_dmx4_mode", None) != "fp4" or ws is None:
            st.why = "not_fp4"
        elif w.dtype != torch.uint8 or w.dim() != 2 or int(w.shape[0]) != NQKVG:
            st.why = "weight_shape"
        elif getattr(attn, "bias", None) is not None:
            st.why = "conv_bias"
        elif cw.dtype != torch.float32:
            st.why = "conv_dtype"
        elif tuple(cw.shape) != (NCONV, 4):
            st.why = "conv_shape"
        elif list(getattr(kl, "split_sizes", [])) != [NCONV, PLANE]:
            st.why = "split_sizes"
        else:
            wt, wsl = [], []
            for p in range(4):
                wt.append(w[p * PLANE:(p + 1) * PLANE].t())
                if ws.dim() == 2:
                    wsl.append(ws[p * PLANE:(p + 1) * PLANE].t())
                else:
                    nb = ws.numel() // NQKVG
                    wsl.append(ws[p * PLANE * nb:(p + 1) * PLANE * nb])
            st.wt, st.ws = wt, wsl
            st.w32 = cw.detach().to(torch.float32).contiguous()
            st.pb = torch.zeros(3, 8, dtype=torch.int64, device=w.device)
            st.alpha = [st.pb[p].view(torch.float32)[0:1] for p in range(3)]
            st.K = int(w.shape[1]) * 2
            st.layer_id = attn.layer_id
            st.epoch = -1
            st.ok = True
    except Exception as exc:  # noqa: BLE001
        st.why = "state_error:" + type(exc).__name__
    kl._k31_convfe_st = st
    return st


def _pb_refresh(st):
    """Param block a (layer, plane): [0] alpha 1.0f, [1] FP32 conv weights of the plane, [2] slot map, [3] mask, [4] side + plane."""
    pk, cap = _G.pk, _G.pk_cap
    for p in range(3):
        st.pb[p, 0] = 0
        st.alpha[p][0] = 1.0
        st.pb[p, 1] = int(st.w32.data_ptr()) + p * PLANE * 16
        st.pb[p, 2] = int(pk.data_ptr())
        st.pb[p, 3] = int(pk.data_ptr()) + cap * 4
        st.pb[p, 4] = int(_G.side.data_ptr()) + p * PLANE * 2
    st.epoch = _G.epoch


def _build_gemm(dev, st):
    """Fork of the sm107 module whose epilogue gets the alpha TENSOR (2 substitutions, counted); its conv epilogue compiled once
    under the stock t21 cache key (swapped in around the 3 conv-plane launches only). Port of cve2.py v0.1 (form oA)."""
    from flashinfer import fp4_quantize
    from flashinfer.gemm import gemm_base as gb
    from flashinfer.gemm import gemm_mm_fp4_cute_dsl as gmc
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    from cutlass.cute.nvgpu import cpasync
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op
    import cutlass.utils.gemm.sm100 as sm100g
    import cutlass.utils as cutils
    import cutlass.utils.blackwell_helpers as bwh

    t0 = time.time()
    S7 = importlib.import_module(S7N)
    src = open(S7.__file__).read()
    fsrc, nsub = re.subn(r"(epilogue_op,\s*\n\s*)alpha_value(,\s*\n\s*mma_tile_coord_mnl)", r"\1alpha\2", src)
    if nsub != 2:
        raise RuntimeError("fork substitutions %d != 2 (%s)" % (nsub, S7.__file__))
    fdir = os.path.join(os.environ.get("TMPDIR", "/tmp"), "k31_convfe_fork_%d" % os.getpid())
    os.makedirs(fdir, exist_ok=True)
    fpath = os.path.join(fdir, "dense_blockscaled_gemm_sm107_cvfe.py")
    with open(fpath, "w") as f:
        f.write(fsrc)
    spec = importlib.util.spec_from_file_location(S7N + "_cvfe", fpath)
    FK = importlib.util.module_from_spec(spec)
    sys.modules[S7N + "_cvfe"] = FK
    spec.loader.exec_module(FK)

    transform = sm100g.transform_partitioned_tensor_layout
    t2r_part = sm100g.epilogue_tmem_copy_and_partition
    r2s_part = sm100g.epilogue_smem_copy_and_partition

    def _aa(v, loc, ip):
        return v.ir_value(loc=loc, ip=ip)

    @dsl_user_op
    def ptr_i64(p, *, loc=None, ip=None):
        try:
            return cutlass.Int64(p.toint(loc=loc, ip=ip))
        except Exception:  # noqa: BLE001
            from cutlass._mlir import ir
            return cutlass.Int64(llvm.ptrtoint(ir.IntegerType.get_signless(64), p.llvm_ptr, loc=loc, ip=ip))

    def _ld(ty, cons, ins_):
        return llvm.inline_asm(ty.mlir_type, ins_, cons[0], cons[1], has_side_effects=False, is_align_stack=False,
                               asm_dialect=llvm.AsmDialect.AD_ATT)

    @dsl_user_op
    def ld_u64(addr, *, loc=None, ip=None):
        return cutlass.Int64(_ld(cutlass.Int64, ("ld.global.nc.u64 $0, [$1];", "=l,l"), [_aa(cutlass.Int64(addr), loc, ip)]))

    @dsl_user_op
    def ld_s32(addr, *, loc=None, ip=None):
        return cutlass.Int32(_ld(cutlass.Int32, ("ld.global.nc.s32 $0, [$1];", "=r,l"), [_aa(cutlass.Int64(addr), loc, ip)]))

    @dsl_user_op
    def ld_u32(addr, *, loc=None, ip=None):
        return cutlass.Uint32(_ld(cutlass.Uint32, ("ld.global.nc.u32 $0, [$1];", "=r,l"), [_aa(cutlass.Int64(addr), loc, ip)]))

    @dsl_user_op
    def ldw(addr, *, loc=None, ip=None):
        return cutlass.Float32(_ld(cutlass.Float32, ("ld.global.nc.f32 $0, [$1];", "=f,l"), [_aa(cutlass.Int64(addr), loc, ip)]))

    @dsl_user_op
    def st_bf16(addr, v, *, loc=None, ip=None):
        ops = [_aa(cutlass.Int64(addr), loc, ip), _aa(cutlass.Float32(v), loc, ip)]
        try:
            llvm.inline_asm(None, ops, "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.b16 [$0], h; }", "l,f",
                            has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)
        except Exception:  # noqa: BLE001
            llvm.inline_asm(cutlass.Int32.mlir_type, ops,
                            "{ .reg .b16 h; cvt.rn.bf16.f32 h, $2; st.global.b16 [$1], h; mov.u32 $0, 0; }", "=r,l,f",
                            has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)

    @dsl_user_op
    def conv1(c0, c1, c2, x0, w0, w1, w2, w3, *, loc=None, ip=None):
        ins_ = [cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (c0, c1, c2, x0, w0, w1, w2, w3)]
        return cutlass.Float32(llvm.inline_asm(cutlass.Float32.mlir_type, ins_, ASM_A, "=f,f,f,f,f,f,f,f,f",
                                               has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))

    @cute.jit
    def epi_cvf(gemm_kernel, epi_tidx, warp_idx, tma_atom_c, tCtAcc_base, sC, tCgC_base, epi_tile, num_tiles_executed,
                epilogue_op, alpha, mma_tile_coord_mnl, acc_consumer_state, acc_pipeline, c_pipeline):
        alpha_value = alpha[0].to(gemm_kernel.c_dtype)
        pbase = ptr_i64(alpha.iterator)
        wptr = ld_u64(pbase + 8)
        slotp = ld_u64(pbase + 16)
        maskp = ld_u64(pbase + 24)
        sidep = ld_u64(pbase + 32)
        tCgC = transform(tCgC_base)
        tCtAcc = transform(tCtAcc_base)
        tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = t2r_part(gemm_kernel, epi_tidx, tCtAcc, tCgC, epi_tile,
                                                           gemm_kernel.use_2cta_instrs)
        tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, gemm_kernel.c_dtype)
        tiled_copy_r2s, tRS_rC, tRS_sC = r2s_part(gemm_kernel, tiled_copy_t2r, tTR_rC, epi_tidx, sC)
        tCgC_epi = cute.flat_divide(tCgC, epi_tile)
        bSG_sC, bSG_gC_partitioned = cpasync.tma_partition(tma_atom_c, 0, cute.make_layout(1), cute.group_modes(sC, 0, 2),
                                                           cute.group_modes(tCgC_epi, 0, 2))
        epilog_sync_barrier = pipeline.NamedBarrier(barrier_id=gemm_kernel.epilog_sync_bar_id,
                                                    num_threads=32 * len(gemm_kernel.epilogue_warp_id))
        bSG_gC = bSG_gC_partitioned[(None, None, None, *mma_tile_coord_mnl)]
        tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)]
        acc_pipeline.consumer_wait(acc_consumer_state)
        tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
        bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
        subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
        num_prev_subtiles = num_tiles_executed * subtile_cnt
        frag = cute.size(tTR_rAcc.shape)
        # cve1b mapping (32x32b T2R): epilogue thread = TMEM lane = channel; register j of subtile s = token s * frag + j of the tile
        ch = mma_tile_coord_mnl[0] * 256 + (cute.arch.block_idx()[0] % 2) * 128 + epi_tidx
        tok0 = mma_tile_coord_mnl[1] * 256
        xf = cute.make_rmem_tensor(tTR_rAcc.shape, cutlass.Float32)
        yf = cute.make_rmem_tensor(tTR_rAcc.shape, cutlass.Float32)
        carry = cute.make_rmem_tensor((3,), cutlass.Float32)
        for i in cutlass.range_constexpr(3):
            carry[i] = cutlass.Float32(0.0)
        wbase = wptr + cutlass.Int64(ch) * 16
        w0 = ldw(wbase)
        w1 = ldw(wbase + 4)
        w2 = ldw(wbase + 8)
        w3 = ldw(wbase + 12)
        side_ch = sidep + cutlass.Int64(ch) * 2
        nw = frag // 32 if frag >= 32 else 1
        for subtile_idx in range(subtile_cnt):
            tTR_tAcc_mn = tTR_tAcc[(None, None, None, subtile_idx)]
            cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)
            xb = (tTR_rAcc.load() * alpha_value).to(gemm_kernel.c_dtype)
            xf.store(xb.to(cutlass.Float32))
            for j in cutlass.range_constexpr(frag):
                c0 = carry[j] if j < 3 else xf[j - 3]
                c1 = carry[j + 1] if j < 2 else xf[j - 2]
                c2 = carry[j + 2] if j < 1 else xf[j - 1]
                yf[j] = conv1(c0, c1, c2, xf[j], w0, w1, w2, w3)
            carry[0] = xf[frag - 3]
            carry[1] = xf[frag - 2]
            carry[2] = xf[frag - 1]
            t_sub = tok0 + subtile_idx * frag
            mw0 = ld_u32(maskp + cutlass.Int64(t_sub >> 5) * 4)
            anyw = mw0
            mws = [mw0]
            for wi in cutlass.range_constexpr(1, nw):
                mwi = ld_u32(maskp + cutlass.Int64((t_sub >> 5) + wi) * 4)
                mws.append(mwi)
                anyw = anyw | mwi
            if cutlass.const_expr(frag < 32):
                anyw = (anyw >> cutlass.Uint32(t_sub & 31)) & cutlass.Uint32((1 << frag) - 1)
            if anyw != cutlass.Uint32(0):
                for j in cutlass.range_constexpr(frag):
                    if cutlass.const_expr(frag >= 32):
                        bit = (mws[j // 32] >> cutlass.Uint32(j % 32)) & cutlass.Uint32(1)
                    else:
                        bit = (mws[0] >> cutlass.Uint32((t_sub & 31) + j)) & cutlass.Uint32(1)
                    if bit != cutlass.Uint32(0):
                        sl = ld_s32(slotp + cutlass.Int64(t_sub + j) * 4)
                        st_bf16(side_ch + cutlass.Int64(sl) * ROWB, xf[j])
            tTR_rC.store(yf.load().to(gemm_kernel.c_dtype))
            c_buffer = (num_prev_subtiles + subtile_idx) % gemm_kernel.num_c_stage
            cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
            cute.arch.fence_proxy("async.shared", space="cta")
            epilog_sync_barrier.arrive_and_wait()
            if warp_idx == gemm_kernel.epilogue_warp_id[0]:
                cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)])
                c_pipeline.producer_commit()
                c_pipeline.producer_acquire()
            epilog_sync_barrier.arrive_and_wait()
        epilog_sync_barrier.arrive_and_wait()
        with cute.arch.elect_one():
            acc_pipeline.consumer_release(acc_consumer_state)
        acc_consumer_state.advance()
        return acc_consumer_state

    FK.epilogue_tma_store_with_alpha = epi_cvf
    major, minor = gb.get_compute_capability(dev)
    runner = gb._cute_dsl_gemm_fp4_runner(major, minor, True, torch.bfloat16, False)
    saved_mod = sys.modules[S7N]
    sys.modules[S7N] = FK
    try:
        runner_f = gb._cute_dsl_gemm_fp4_runner(major, minor, True, torch.bfloat16, False)
    finally:
        sys.modules[S7N] = saved_mod
    cache = gb._CUTE_DSL_MM_FP4_KERNEL_CACHE
    wsb = gb._get_cache_buf("mm_fp4_workspace", gb.DEFAULT_WORKSPACE_SIZE, dev)
    one = torch.ones(1, dtype=torch.float32, device=dev)
    xd = torch.randn(256, st.K, device=dev, dtype=torch.float32).to(torch.bfloat16)
    xq, xs = fp4_quantize(xd, one, sf_vec_size=32, sf_use_ue8m0=True, is_sf_swizzled_layout=True)
    if xs.dim() == 1:
        xs = xs.view((xq.shape[0] + 127) // 128 * 128, xq.shape[1] // 16)
    od = torch.empty((256, PLANE), dtype=torch.bfloat16, device=dev)
    before = set(cache.keys())
    runner.forward([xq, st.wt[0], xs, st.ws[0], None, torch.bfloat16, od, 32, False, wsb], tactic=T21)
    torch.cuda.synchronize(dev)
    # v0.2: the key the t21 call itself added (cve2's way); else the one cache key whose tactic part is t21
    new = [k for k in cache.keys() if k not in before]
    cand = [k for k in cache.keys() if isinstance(k, tuple) and len(k) >= 7 and tuple(k[1:7]) == T21]
    if len(new) == 1:
        key = new[0]
    elif len(cand) == 1:
        key = cand[0]
    else:
        raise RuntimeError("t21 cache key: %d new %r, %d tactic matches %r" % (len(new), new[:2], len(cand), cand[:2]))
    runner.forward([xq, st.wt[3], xs, st.ws[3], None, torch.bfloat16, od, 32, False, wsb], tactic=T128)
    torch.cuda.synchronize(dev)
    stock = cache[key]
    orig_dn = gmc._blockscaled_kernel_disk_name
    orig_gtl = {m: getattr(m, "get_tmem_load_op", None) for m in (bwh, sm100g)}

    def gtl_rm(orig):
        def f(cta_tile_shape_mnk, c_layout, *a, **k):
            return orig(cta_tile_shape_mnk, cutils.LayoutEnum.ROW_MAJOR, *a, **k)
        return f

    cache.pop(key, None)
    for m, o in orig_gtl.items():
        if o is not None:
            setattr(m, "get_tmem_load_op", gtl_rm(o))
    sfx = "_k31cvfe%s_oA" % FILE_MD5
    gmc._blockscaled_kernel_disk_name = lambda *a, **k: orig_dn(*a, **k) + sfx
    try:
        _pb_refresh(st)
        runner_f.forward([xq, st.wt[0], xs, st.ws[0], st.alpha[0], torch.bfloat16, od, 32, False, wsb], tactic=T21)
        torch.cuda.synchronize(dev)
        conv = cache[key]
    finally:
        for m, o in orig_gtl.items():
            if o is not None:
                setattr(m, "get_tmem_load_op", o)
        gmc._blockscaled_kernel_disk_name = orig_dn
        cache[key] = stock
    logger.info("K31PF_CONVFE INIT v%s md5=%s fork_subs=%d key_new=%d key=%r compile_s=%.1f fork=%s", VERSION, FILE_MD5, nsub,
                len(set(cache.keys()) - before), key, time.time() - t0, fpath)
    return types.SimpleNamespace(runner=runner, cache=cache, key=key, stock=stock, conv=conv, wsb=wsb)


def _gemm(dev, st):
    if _G.gemm is None and _G.gemm_err is None:
        try:
            _G.gemm = _build_gemm(dev, st)
        except Exception as exc:  # noqa: BLE001
            _G.gemm_err = "%s: %s" % (type(exc).__name__, str(exc).replace("\n", " ")[:600])
            logger.warning("K31PF_CONVFE INIT FAIL %s (every call declines)", _G.gemm_err)
    return _G.gemm


def inproj(kl, hs):
    """forward_qkvbfg_fused's last else: (qkv, g) with qkv = the conv'd planes as a [rows, 3, 12288] view, or None (served)."""
    if not ON:
        return None
    pl = CURRENT
    if pl is None:
        return None
    try:
        return _inproj(kl, hs, pl)
    except Exception as exc:  # noqa: BLE001  (nothing is registered before the end: the served path recomputes)
        _note_once("inproj_exc", "K31PF_CONVFE INPROJ ERROR %s: %s" % (type(exc).__name__, str(exc)[:400]), warn=True)
        return _decline("inproj_error")


def _inproj(kl, hs, pl):
    t0 = time.perf_counter()
    fbn = _G.fb() if _G.fb is not None else None
    if fbn is None or pl.fb() is not fbn:
        return _decline("other_batch")
    if torch.cuda.is_current_stream_capturing():
        return _decline("capture")
    mx4 = _mx4_type()
    pre = None
    if mx4 is not None and isinstance(hs, mx4):
        pre = (hs.data, hs.scales)
        rows = int(hs.data.shape[0])
    elif type(hs) is torch.Tensor and hs.dtype == torch.bfloat16 and hs.dim() == 2:
        rows = int(hs.shape[0])
    else:
        return _decline("input_type")
    if rows < pl.T or rows > pl.t_phys:
        return _decline("rows")
    st = _layer_state(kl)
    if not st.ok:
        return _decline(st.why)
    dev = st.pb.device
    g = _gemm(dev, st)
    if g is None:
        return _decline("init")
    if pl.epoch != _G.epoch or pl.side is not _G.side:
        return _decline("stale_plan")
    if st.epoch != _G.epoch:
        _pb_refresh(st)
    if pre is None:
        xq, xs = _act_quant(hs if hs.is_contiguous() else hs.contiguous())
    else:
        xq, xs = pre
    if xs.dim() == 1:
        xs = xs.view((xq.shape[0] + 127) // 128 * 128, xq.shape[1] // 16)
    planes = torch.empty((3, rows, PLANE), dtype=torch.bfloat16, device=dev)
    gout = torch.empty((rows, PLANE), dtype=torch.bfloat16, device=dev)
    g.cache[g.key] = g.conv
    try:
        for p in range(3):
            g.runner.forward([xq, st.wt[p], xs, st.ws[p], st.alpha[p], torch.bfloat16, planes[p], 32, False, g.wsb], tactic=T21)
    finally:
        g.cache[g.key] = g.stock
    g.runner.forward([xq, st.wt[3], xs, st.ws[3], None, torch.bfloat16, gout, 32, False, g.wsb], tactic=T128)
    ref = None
    if STATS["checks"] + sum(1 for e in _PENDING.values() if e.ref is not None) < CHECK_N:
        ref = kl.fused_qkvg_proj(hs)[0]
    view = planes.permute(1, 0, 2)
    _PENDING[st.layer_id] = types.SimpleNamespace(planes=planes, view=view, g=gout, pl=pl, st=st, ref=ref, rows=rows, side=_G.side)
    STATS["calls"] += 1
    if ref is None:
        _host_ms("inproj_ms", t0)  # v0.4: CHECK calls (served pair inside) are not timed
    _note_once("engaged", "K31PF_CONVFE ENGAGED v%s md5=%s layer=%s rows=%d T=%d S=%d nslots=%d pieces=%d track_rows=%d pid=%d" %
               (VERSION, FILE_MD5, st.layer_id, rows, pl.T, pl.S, pl.nslots, pl.npc, pl.ntr, os.getpid()))
    _counter_log()
    return view, gout


def take(layer, mixed_qkv):
    """forward_extend: the pending CONVF-E planes of this layer (mixed_qkv must be inproj's view, sliced from the front), or None."""
    e = _PENDING.pop(layer.layer_id, None)
    if e is None:
        return None
    if not (isinstance(mixed_qkv, torch.Tensor) and mixed_qkv.dim() == 3 and mixed_qkv.data_ptr() == e.view.data_ptr()
            and tuple(mixed_qkv.shape[1:]) == tuple(e.view.shape[1:])):
        raise RuntimeError("K31PF_CONVFE: layer %s pending planes do not match mixed_qkv %s" %
                           (layer.layer_id, tuple(getattr(mixed_qkv, "shape", ()))))
    return e


def _bits_ne(a, b):
    return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum().item())


def finish(e, backend, layer, fb, conv_pool, n):
    """forward_extend, in place of the track snapshot + _convolve_prefill: returns (q, k, v) [n, 12288] planes."""
    t0 = time.perf_counter()
    pl = e.pl
    if pl.fb() is not fb or int(n) != pl.T:
        raise RuntimeError("K31PF_CONVFE: plan of another batch (T %d, logical %d)" % (pl.T, int(n)))
    side = e.side
    chk = None
    if e.ref is not None:
        ref_mixed = e.ref[:n].split([NCONV, PLANE], dim=-1)[0]
        pool_ref = conv_pool.clone()
        if pl.fk is not None:
            pool_ref[pl.fk[1]] = ref_mixed[pl.fk[0]]
        if pl.ntr:
            pool_ref[pl.csi] = ref_mixed[pl.tci]
        qr, kr, vr = backend._convolve_prefill(layer, fb, ref_mixed, pool_ref.transpose(-1, -2),
                                               backend.forward_metadata.mamba_cache_indices)
        chk = (qr, kr, vr, pool_ref)
    if pl.fk is not None:  # v0.6: same order as the served path (fork windows, then the track snapshot)
        conv_pool[pl.fk[1]] = side[pl.slot[pl.fk[0]].long()]
    if pl.ntr:
        conv_pool[pl.csi] = side[pl.slot[pl.tci].long()]
    if not SKIP_FIX and pl.npc:
        _cvfe_fix_kernel[(pl.npc, NCONV // 512)](
            side, pl.slot, conv_pool, e.st.w32, e.planes, pl.piece_tok, pl.piece_n, pl.piece_seq, pl.seq_start, pl.seq_init,
            pl.seq_cidx, e.planes.shape[1], conv_pool.stride(0), conv_pool.stride(1), conv_pool.stride(2),
            D=NCONV, PLANE_=PLANE, BLOCK=512, PIECE=4, MUT_=MUT, num_warps=4)
    _cvfe_state_kernel[(pl.S, NCONV // 512)](
        side, pl.slot, conv_pool, pl.seq_start, pl.seq_len, pl.seq_init, pl.seq_cidx,
        conv_pool.stride(0), conv_pool.stride(1), conv_pool.stride(2), D=NCONV, BLOCK=512, num_warps=4)
    q, k, v = e.planes[0][:n], e.planes[1][:n], e.planes[2][:n]
    STATS["finish"] += 1
    if chk is None:
        _host_ms("finish_ms", t0)  # v0.4: CHECK calls (served conv + compares inside) are not timed
    if chk is not None:
        qr, kr, vr, pool_ref = chk
        mq, mk, mv = _bits_ne(q, qr), _bits_ne(k, kr), _bits_ne(v, vr)
        mp = _bits_ne(conv_pool, pool_ref)
        mg = _bits_ne(e.g[:n], e.ref[:n, NCONV:])
        ok = (mq + mk + mv + mp + mg) == 0
        STATS["checks"] += 1
        STATS["check_pass" if ok else "check_fail"] += 1
        (logger.info if ok else logger.warning)(
            "K31PF_CONVFE CHECK n=%d layer=%s T=%d S=%d track_rows=%d q_mismatch=%d k_mismatch=%d v_mismatch=%d "
            "pool_mismatch=%d g_mismatch=%d %s", STATS["checks"], layer.layer_id, pl.T, pl.S, pl.ntr, mq, mk, mv, mp, mg,
            "PASS" if ok else "FAIL")
        e.ref = None
    return q, k, v
