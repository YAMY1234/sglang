# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""KDA ReplaySSM commit fold, F6 form (K31HT_KDA_FOLD=f6 | f6w2 | f6w8 | f6p4 | f6w8b | f6p4b | f6x8; default off; wkda).

f6w8 (8 warps a block, one 8 KB V-tile a warp) and f6p4 (two (request, layer-head) items a 256-thread block, 4 warps an item) are the
same per-column body with coarser blocks: on the HT side stream they cost the higher-priority drafter less (wkda fcp10-12, RESULT_WKDA
s840-s842) and run slower alone (+20 % / +40 %). Every form is bit-identical to the stock fold.
wkda f6x (11-23): f6w8b / f6p4b = f6w8 / f6p4 compiled with __launch_bounds__(256, 2) (<= 128 registers: 2 blocks a SM); f6x8 = two
items a 256-thread block where every warp folds one V-tile of EACH item (item B's tile load in flight while item A's computes: W4's
in-warp prefetch at W8's block footprint). kernel_info() reports registers / local bytes / resident blocks a SM per kernel.

Bit-identical to the stock kda_replayssm_exact_fold_kernel (kda_fold_f6.cu header). It reads every byte the stock fold reads once
per (request, layer-head) instead of once per V-tile for the per-token records, and keeps a state-tile load in flight while the
previous tile computes, so the fold runs closer to the state copy rate. It is meant for forms where the fold is exposed on the
decode step (PD decode: the late join is refused there); in forms where the fold overlaps the draft graph its longer blocks may
starve the draft's GEMM CTAs, so it is a PD-decode word.

Ring length (max_cache_len): 8 or 16. The kernel uses it only to address the per-slot ring and holds at most 8 committed tokens (a longer
accepted window traps), so a caller engages it where the ring or the draft length bounds the window to 8 (wkda port (A), 11-30: ring 8
on Yangmin's K24 decode tree, K31HT_KDA_FOLD=f6).

try_fold_f6() returns True when it launched the fold on the current stream; on any unsupported case it returns False (the caller
runs the stock fold) and logs the reason once per process. The CUDA source compiles once per process and device (cupy, NVRTC, then
the nvcc backend if NVRTC refuses); the first call must not be under CUDA graph capture (it declines there).
"""

import logging
import os

import torch

logger = logging.getLogger(__name__)

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "k31ht_kda_fold_f6.cu")
_K = 128
_REC_BYTES = 2 * 8 * _K * 4 + 8 * _K * 2 + 8 * 4  # kn, ex (fp32), v (bf16), beta for <= 8 committed tokens
_STAGE_BYTES = 16 * _K * 4  # one 8 KB V-tile a warp
_MODS = {}  # device index -> (cupy RawModule, backend)
_LOGGED = set()
STATS = {"engaged": 0, "declined": 0, "backend": None}
LAST = {}  # wkda f6x: the last launch (kernel, grid blocks, dynamic shared bytes, threads); probes / units read it
# knob -> (kernel stem, warps an item, items a block, threads a block); f6x8 runs 8 warps over 2 items (every warp on both items)
_FORMS = {"f6": ("w4", 4, 1, 128), "f6w2": ("w2", 2, 1, 64), "f6w8": ("w8", 8, 1, 256), "f6p4": ("p4", 4, 2, 256),
          "f6w8b": ("w8b", 8, 1, 256), "f6p4b": ("p4b", 4, 2, 256), "f6x8": ("x8", 8, 2, 256)}


def _smem(stem):
    """Dynamic shared bytes a block: records a block-item (x forms: one records set an item) + one 8 KB stage a warp."""
    if stem.startswith("x"):
        return 2 * _REC_BYTES + 8 * _STAGE_BYTES
    if stem.startswith("p"):
        return 2 * (_REC_BYTES + 4 * _STAGE_BYTES)
    return _REC_BYTES + int(stem[1]) * _STAGE_BYTES


def _once(key, msg, *args):
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(msg, *args)


def _module(dev):
    hit = _MODS.get(dev)
    if hit is not None:
        return hit
    import cupy as cp

    code = open(_SRC).read()
    stems = ("w2", "w4", "w8", "p4", "w8b", "p4b", "x8", "x8m")
    names = [f"kda_fold_f6_{st}_t{t}{suffix}" for st in stems for t in (0, 1)
             for suffix in ("", "_dst", "_map")]
    with cp.cuda.Device(dev):
        try:
            mod, backend = cp.RawModule(code=code, options=("-std=c++17",)), "nvrtc"
            for n in names:
                mod.get_function(n)
        except Exception as e:  # noqa: BLE001  (NVRTC refused: compile with the image's nvcc instead)
            _once(("nvrtc", dev), "KDA fold F6: NVRTC compile failed (%s: %s); using the nvcc backend", type(e).__name__, str(e)[:200])
            mod, backend = cp.RawModule(code=code, options=("-std=c++17", "-arch=sm_107a"), backend="nvcc"), "nvcc"
            for n in names:
                mod.get_function(n)
        for st in stems:
            for t in (0, 1):
                for suffix in ("", "_dst", "_map"):
                    fn = mod.get_function(f"kda_fold_f6_{st}_t{t}{suffix}")
                    fn.max_dynamic_shared_size_bytes = _smem(st)
    _MODS[dev] = (mod, backend)
    STATS["backend"] = backend
    return _MODS[dev]


def _int_vec(t):
    return t is not None and t.dim() == 1 and t.dtype in (torch.int32, torch.int64) and (t.numel() <= 1 or t.stride(0) == 1)


def _check(st, rv, rk, gk, be, idx, acc, L, H, tidx, tstep, l2norm, ring, bv, dst=None, dst_map=None):
    if not l2norm:
        return "use_qk_l2norm_in_kernel is False"
    if bv != 16:
        return f"BV {bv} (F6 is BV 16)"
    if st.dtype != torch.float32 or gk.dtype != torch.float32 or be.dtype != torch.float32:
        return "state / g / beta not fp32"
    if rv.dtype != torch.bfloat16 or rk.dtype != torch.bfloat16:
        return "raw k / v not bf16"
    if st.dim() != 5 or rv.dim() != 5 or rk.dim() != 5 or gk.dim() != 5 or be.dim() != 4:
        return "tensor ranks"
    nl, _, hv, v, k = st.shape
    if v != _K or k != _K:
        return f"V {v} / K {k} (F6 is 128 / 128)"
    if L not in (8, 16) or rv.shape[3] != L or rk.shape[3] != L or gk.shape[3] != L or be.shape[3] != L:
        return f"max_cache_len {L} (F6 runs ring 8 or 16: <= 8 committed tokens)"
    if rk.shape[2] != H or H <= 0 or hv % H != 0 or rv.shape[2] != hv or gk.shape[2] != hv or be.shape[2] != hv:
        return "head counts"
    if rv.shape[4] != v or rk.shape[4] != k or gk.shape[4] != k:
        return "inner sizes"
    if not (st.stride(4) == 1 and st.stride(3) == k and st.stride(2) == v * k):
        return "state inner layout not contiguous [HV, V, K]"
    if not (rv.stride(4) == 1 and rv.stride(3) == v and rv.stride(2) == L * v):
        return "raw v inner layout"
    if not (rk.stride(4) == 1 and rk.stride(3) == k and rk.stride(2) == L * k):
        return "raw k inner layout"
    if not (gk.stride(4) == 1 and gk.stride(3) == k and gk.stride(2) == L * k):
        return "g inner layout"
    if not (be.stride(3) == 1 and be.stride(2) == L):
        return "beta inner layout"
    for name, t in (("state", st), ("g", gk)):
        if t.data_ptr() % 16 or t.stride(0) % 4 or t.stride(1) % 4:
            return f"{name} not 16-B aligned"
    for name, t in (("raw v", rv), ("raw k", rk)):
        if t.data_ptr() % 8 or t.stride(0) % 4 or t.stride(1) % 4:
            return f"{name} not 8-B aligned"
    if not (_int_vec(idx) and _int_vec(acc)) or acc.numel() != idx.numel():
        return "state indices / accept lens not contiguous int32 / int64 vectors of one length"
    if ring is not None and (not _int_vec(ring) or ring.numel() != idx.numel()):
        return "ring indices"
    if dst is not None and (not _int_vec(dst) or dst.numel() != idx.numel()):
        return "destination state indices"
    if dst_map is not None and not _int_vec(dst_map):
        return "destination state map"
    if tidx is not None and (not _int_vec(tidx) or not _int_vec(tstep) or tidx.numel() != idx.numel() or tstep.numel() != idx.numel()):
        return "track indices / steps"
    devs = {t.device for t in (st, rv, rk, gk, be, idx, acc) if t is not None}
    devs |= {t.device for t in (ring, tidx, tstep, dst, dst_map) if t is not None}
    if len(devs) != 1 or st.device.type != "cuda":
        return "tensors not on one CUDA device"
    if nl * hv > 65535:
        return "layers x heads > 65535"
    return None


def try_fold_f6(knob, checkpoint_state, rawv_cache, rawk_cache, gk_cache, beta_cache, ssm_state_indices, accept_lens, max_cache_len,
                num_k_heads, mamba_track_indices, mamba_steps_to_track, use_qk_l2norm_in_kernel, null_block_id, ring_indices, block_v,
                dst_state_indices=None, dst_state_map=None):
    stem, w, ni, nthr = _FORMS[knob]
    mut = knob == "f6x8" and os.environ.get("K31HT_KDA_FOLD_F6X_TEST_MUT", "0").strip() == "1"  # unit / probe must-fail mutant
    tidx = mamba_track_indices if (mamba_track_indices is not None and mamba_steps_to_track is not None) else None
    tstep = mamba_steps_to_track if tidx is not None else None
    reason = _check(checkpoint_state, rawv_cache, rawk_cache, gk_cache, beta_cache, ssm_state_indices, accept_lens, max_cache_len,
                    num_k_heads, tidx, tstep, use_qk_l2norm_in_kernel, ring_indices, block_v, dst_state_indices, dst_state_map)
    dev = checkpoint_state.device.index
    if reason is None and dev not in _MODS and torch.cuda.is_current_stream_capturing():
        reason = "first call under CUDA graph capture (module not built)"
    if reason is not None:
        STATS["declined"] += 1
        _once(("decline", reason), "KDA fold F6 declined (stock fold runs): %s", reason)
        return False
    b = ssm_state_indices.numel()
    if b == 0:
        return True
    import cupy as cp
    import numpy as np

    mod, backend = _module(dev)
    kname = f"kda_fold_f6_{stem}{'m' if mut else ''}_t{int(tidx is not None)}"
    if dst_state_map is not None:
        kname += "_map"
    elif dst_state_indices is not None:
        kname += "_dst"
    fn = mod.get_function(kname)
    st, rv, rk, gk, be = checkpoint_state, rawv_cache, rawk_cache, gk_cache, beta_cache
    flags = (int(ssm_state_indices.dtype == torch.int64) | (int(accept_lens.dtype == torch.int64) << 1))
    ring = ssm_state_indices
    if ring_indices is not None:
        flags |= 4 | (int(ring_indices.dtype == torch.int64) << 3)
        ring = ring_indices
    dst = ssm_state_indices
    if dst_state_map is not None:
        flags |= int(dst_state_map.dtype == torch.int64) << 7
        dst = dst_state_map
    elif dst_state_indices is not None:
        flags |= int(dst_state_indices.dtype == torch.int64) << 7
        dst = dst_state_indices
    t_i = tidx if tidx is not None else ssm_state_indices
    t_s = tstep if tstep is not None else accept_lens
    if tidx is not None:
        flags |= (int(tidx.dtype == torch.int32) << 4) | (int(tstep.dtype == torch.int32) << 5)
    u, i = np.uint64, np.int64
    args = (u(st.data_ptr()), u(rv.data_ptr()), u(rk.data_ptr()), u(gk.data_ptr()), u(be.data_ptr()), u(ssm_state_indices.data_ptr()),
            u(accept_lens.data_ptr()), u(t_i.data_ptr()), u(t_s.data_ptr()), u(ring.data_ptr()), u(dst.data_ptr()),
            i(st.stride(1)), i(rv.stride(1)), i(rk.stride(1)), i(gk.stride(1)), i(be.stride(1)),
            i(st.stride(0)), i(rv.stride(0)), i(rk.stride(0)), i(gk.stride(0)), i(be.stride(0)),
            i(st.shape[2]), i(num_k_heads), i(max_cache_len), i(null_block_id), i(flags))
    nl, hv = st.shape[0], st.shape[2]
    with cp.cuda.Device(dev):
        with cp.cuda.ExternalStream(torch.cuda.current_stream(st.device).cuda_stream, dev):
            if ni == 2:
                fn(((b + 1) // 2, hv * nl), (nthr,), args + (i(b),), shared_mem=_smem(stem))
            else:
                fn((b, hv * nl), (nthr,), args, shared_mem=_smem(stem))
    LAST.update(kernel=kname, grid=((b + 1) // 2 if ni == 2 else b) * hv * nl, smem=_smem(stem), threads=nthr)
    STATS["engaged"] += 1
    _once(("engaged", w, dev), "KDA fold F6 engaged: W %d, layers %d, heads %d, backend %s, device %d", w, nl, hv, backend, dev)
    if knob not in ("f6", "f6w2"):
        desc = {"f6w8": "8 warps a block, one V-tile a warp", "f6p4": "two items a 256-thread block, 4 warps an item",
                "f6w8b": "8 warps a block, one V-tile a warp, launch bounds (256, 2)",
                "f6p4b": "two items a 256-thread block, 4 warps an item, launch bounds (256, 2)",
                "f6x8": "two items a 256-thread block, every warp one V-tile of each item, launch bounds (256, 2)"}[knob]
        _once(("form", knob, dev), "KDA fold F6 form engaged: %s (%s), layers %d, heads %d, device %d%s", knob, desc, nl, hv, dev,
              " MUTANT (test only)" if mut else "")
    return True


def kernel_info(dev=None):
    """wkda f6x: {kernel: {num_regs, local_bytes, smem, threads, blocks_per_sm}} for every t0 kernel at its launch shape (probes / units)."""
    import cupy as cp

    dev = torch.cuda.current_device() if dev is None else dev
    mod, _ = _module(dev)
    out = {}
    for knob, (stem, _w, _ni, nthr) in _FORMS.items():
        for st in ((stem, stem + "m") if stem == "x8" else (stem,)):
            name = f"kda_fold_f6_{st}_t0"
            fn = mod.get_function(name)
            rec = {"knob": knob, "threads": nthr, "smem": _smem(st)}
            try:
                a = fn.attributes
                rec.update(num_regs=int(a.get("num_regs", -1)), local_bytes=int(a.get("local_size_bytes", -1)))
            except Exception as e:  # noqa: BLE001  (attribute read is diagnostics only)
                rec["attr_err"] = f"{type(e).__name__}: {e}"[:120]
            try:
                with cp.cuda.Device(dev):
                    rec["blocks_per_sm"] = int(cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(fn.kernel.ptr, nthr, _smem(st)))
            except Exception as e:  # noqa: BLE001
                rec["occ_err"] = f"{type(e).__name__}: {e}"[:120]
            out[name] = rec
    return out
