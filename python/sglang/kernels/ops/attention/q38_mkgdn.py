# SPDX-License-Identifier: Apache-2.0
"""FN TP1/TP4 ReplaySSM core. Numeric MMA port of Q35 @5474b2cdbc61.

Prototype: raw BF16 recurrence output retains the native norm/output boundary.
No compile is allowed during graph capture; prewarm each dtype/head specialization.
"""
from __future__ import annotations
import ctypes
from functools import cache
from pathlib import Path
import torch
import os
SOURCE = Path(__file__).parents[2] / "jit/csrc/attention/q38_mkgdn_core.cu"

_BS1_VARIANT = os.environ.get("SGLANG_Q38C_GDN_FLAT_STORES", "0") == "1"

class Params(ctypes.Structure):
    """Params of src/core.cu."""

    _fields_ = [
        ("x", ctypes.c_void_p),
        ("x_stride", ctypes.c_int64),
        ("z", ctypes.c_void_p),
        ("z_stride", ctypes.c_int64),
        ("a", ctypes.c_void_p),
        ("b", ctypes.c_void_p),
        ("ab_stride", ctypes.c_int64),
        ("A_log", ctypes.c_void_p),
        ("dt_bias", ctypes.c_void_p),
        ("state", ctypes.c_void_p),
        ("state_slot", ctypes.c_int64),
        ("ring_d", ctypes.c_void_p),
        ("d_slot", ctypes.c_int64),
        ("ring_k", ctypes.c_void_p),
        ("k_slot", ctypes.c_int64),
        ("ring_g", ctypes.c_void_p),
        ("g_slot", ctypes.c_int64),
        ("ring_dlo", ctypes.c_void_p),
        ("dlo_slot", ctypes.c_int64),
        ("ring_klo", ctypes.c_void_p),
        ("klo_slot", ctypes.c_int64),
        ("state_indices", ctypes.c_void_p),
        ("replay_indices", ctypes.c_void_p),
        ("state_index64", ctypes.c_int),
        ("replay_index64", ctypes.c_int),
        ("write_pos", ctypes.c_void_p),
        ("cache_base", ctypes.c_void_p),
        ("is_flush", ctypes.c_void_p),
        ("norm_w", ctypes.c_void_p),
        ("scale", ctypes.c_void_p),
        ("eps", ctypes.c_float),
        ("qscale", ctypes.c_float),
        ("y", ctypes.c_void_p),
        ("y_stride", ctypes.c_int64),
        ("o_out", ctypes.c_void_p),
        ("prof", ctypes.c_void_p),
        ("wout", ctypes.c_void_p),
        ("wout_stride", ctypes.c_int64),
        ("yo", ctypes.c_void_p),
        ("yo_stride", ctypes.c_int64),
        ("pub0", ctypes.c_void_p),
        ("pub1", ctypes.c_void_p),
        ("pub2", ctypes.c_void_p),
    ]



def _check(result, what):
    if int(result[0]):
        raise RuntimeError(f"q38_mkgdn: {what}: {result[0]}")
    return result[1] if len(result) == 2 else result[1:]

@cache
def _kernel(device, hk, hv, dt_bf16, fused_norm, norm_f32, vrows, variant=0, early_hist=0, store_o=1,
            fo_g=0, pub=0, fo_nrm=0, fo_il=0, prof=0, fo_tma=0, tt=4):
    from cuda.bindings import driver as cu, nvrtc
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("prewarm MK_GDN before graph capture")
    defs = dict(TT=tt, HK=hk, HV=hv, DT_BF16=int(dt_bf16),
                FUSED_NORM=int(fused_norm), NORM_F32=int(norm_f32),
                VROWS=vrows, STORE_O=store_o, TRIGGER=2, PROF=0, NW=4, MINB=1, EARLY_HIST=early_hist)
    if fo_g:
        defs.update(FUSE_OUT=1, FO_G=fo_g, PUB=pub, FO_NRM=fo_nrm, FO_IL=fo_il, FO_TMA=int(fo_tma == 1),
                    FO_L2=int(fo_tma == 2))
    if prof:
        # %globaltimer stamps [cta][warp][PROF_N + 1] (checks only)
        defs.update(PROF=1, PROF_N=16, **({"PROF_MIX": 1} if prof == 2 else {"PROF_GT": 1}))
    if variant:
        defs["FLAT_STORES"] = 1
        import logging
        logging.getLogger(__name__).info("STACK8_FLAT_STORES_ACTIVE hk=%d hv=%d fused=%s arch=%s", hk, hv, fused_norm, torch.cuda.get_device_capability(device))
    src = "".join(f"#define {k} {v}\n" for k,v in defs.items()) + SOURCE.read_text()
    prog = _check(nvrtc.nvrtcCreateProgram(src.encode(), b"q38_mkgdn_core.cu", 0, [], []), "create")
    major, minor = torch.cuda.get_device_capability(device)
    opts = [f"--gpu-architecture=sm_{major}{minor}a".encode(), b"-std=c++17", b"-default-device"]
    try:
        status = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]
        if int(status):
            size = _check(nvrtc.nvrtcGetProgramLogSize(prog), "log size")
            log = b" " * size
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(log.decode(errors="replace"))
        cubin = b" " * _check(nvrtc.nvrtcGetCUBINSize(prog), "cubin size")
        _check(nvrtc.nvrtcGetCUBIN(prog, cubin), "cubin")
    finally:
        nvrtc.nvrtcDestroyProgram(prog)
    module = _check(cu.cuModuleLoadData(cubin), "module")
    fn = _check(cu.cuModuleGetFunction(module, b"q38_mkgdn_core"), "function")
    if fo_g:
        _check(cu.cuFuncSetAttribute(
            fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, _fo_smem(hv, fo_g, fo_tma, tt=tt)),
            "smem")
        _check(cu.cuFuncSetAttribute(
            fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1), "cluster")
    return module, fn


def _fo_smem(hv, g, tma=0, out_n=2560, tt=4):
    """FUSE_OUT dynamic smem: W slice + normalized rows + the owner's partials + two mbarriers (+ 1 KB to align the
    FO_TMA swizzled boxes). tma: 0 cp.async W slice, 1 FO_TMA, 2 FO_L2 (no W slice in smem)."""
    nsl = out_n // g
    own = -(-(nsl // 16) // hv)
    return ((0 if tma == 2 else nsl * 128 * 2) + 8 * 136 * 2 + own * hv * 16 * (8 if tt > 4 else 4) * 4 + 16
            + (1024 if tma == 1 else 0))


_WMAPS = {}


def _wmap(w, g):
    """FO_TMA: the 2D tensor map of W_out [2560, HV*128] BF16 (boxes 64 columns x FO_BR rows, 128B swizzle)."""
    key = (w.data_ptr(), tuple(w.shape), w.stride(0), g)
    m = _WMAPS.get(key)
    if m is None:
        from cuda.bindings import driver as cu
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prewarm MK_GDN before graph capture")
        nsl = w.shape[0] // g
        u64, u32 = cu.cuuint64_t, cu.cuuint32_t
        m = _check(cu.cuTensorMapEncodeTiled(
            cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, w.data_ptr(),
            [u64(w.shape[1]), u64(w.shape[0])], [u64(w.stride(0) * 2)],
            [u32(64), u32(nsl // 2 if nsl > 256 else nsl)], [u32(1), u32(1)],
            cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
            cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE), "tensor map")
        _WMAPS[key] = m
    return m


def fuse_out_groups():
    """SGLANG_Q38_MK_GDN_FUSE_OUT (GDN2 R1, read per call): 0 = off, else the channel groups G
    (SGLANG_Q38_MK_GDN_FUSE_OUT_G, default 8). SGLANG_Q38_MK_GDN_FO_IL=1 interleaves the warp's m-tiles."""
    v = int(os.environ.get("SGLANG_Q38_MK_GDN_FUSE_OUT", "0") or 0)
    if not v:
        return 0
    g = int(os.environ.get("SGLANG_Q38_MK_GDN_FUSE_OUT_G", "8") or 8)
    if g not in (4, 5, 8, 10, 16, 20):
        raise ValueError(f"SGLANG_Q38_MK_GDN_FUSE_OUT_G={g}: 4, 5, 8, 10, 16 or 20")
    return g


def core(qkv, a, b, A_log, dt_bias, checkpoint, ring_d, ring_k, ring_g,
         ring_dlo, ring_klo, state_indices, replay_indices, write_pos,
         cache_base, is_flush, out, *, z=None, norm_weight=None,
         normalized=None, eps=1e-6, vrows=128, out_weight=None, y_out=None, pub=None, fo_g=0, prof=None, tt=4):
    """Write raw BF16 O; optionally write BF16 RMSNorm*sigmoid(z).

    qkv is convolved [M,(2*HK+HV)*128], a/b are packed-row-strided.
    Cursors/checkpoint belong to completed prior steps; caller must join commit.
    """
    from cuda.bindings import driver as cu
    hk, hv = ring_k.shape[1], checkpoint.shape[1]
    rows = qkv.shape[0]
    # tt: rows a request (verify k + 1). Served: 4. GDN2 rig: 5-8 (k4-k7), up to three requests, fused norm only
    if tt != 4 and not (5 <= tt <= 8 and rows in (tt, 2 * tt, 3 * tt) and normalized is not None):
        raise ValueError("MK_GDN tt 5-8 needs rows tt/2tt/3tt and the fused norm")
    if tt == 4 and ((hk,hv) not in ((4,12),(16,48)) or (
            rows not in (4,8,12) and not (
                rows == 16 and (hk,hv) == (4,12)
                and os.environ.get("SGLANG_Q38C_MK_GDN_WIDE", "0") == "1") and not (
                rows == 32 and (hk,hv) == (4,12)
                and normalized is not None and norm_weight is not None
                and os.environ.get("SGLANG_Q38C_MK_GDN_M32_NORM", "0") == "1") and not (
                rows in (20, 24, 28, 32) and (hk,hv) == (4,12)
                and normalized is not None and norm_weight is not None
                and os.environ.get("SGLANG_Q38_MK_GDN_ROWS32", "0") == "1"))):
        raise ValueError("MK_GDN supports M4/M8/M12; TP4 M16 needs MK_GDN_WIDE, M20-M32 MK_GDN_ROWS32")
    if qkv.dtype != torch.bfloat16 or checkpoint.dtype != torch.bfloat16:
        raise ValueError("MK_GDN requires BF16 activations/checkpoint")
    if qkv.stride(1) != 1 or qkv.stride(0) % 8 or qkv.data_ptr() % 16:
        raise ValueError("MK_GDN requires 16-byte aligned contiguous qkv rows")
    if a.stride(0) != b.stride(0) or a.stride(1) != 1 or b.stride(1) != 1:
        raise ValueError("MK_GDN requires matching a/b row strides")
    if out.shape != (rows,hv,128) or not out.is_contiguous():
        raise ValueError("MK_GDN raw output must be contiguous [M,HV,128]")
    if vrows not in (64, 128):
        raise ValueError("V slice must be 64 or 128")
    fused = normalized is not None
    if fused and vrows != 128:
        raise ValueError("fused RMS requires a full-head owner")
    if fused and (z is None or norm_weight is None):
        raise ValueError("fused norm needs z and norm_weight")
    if out_weight is not None:
        # GDN2 R1: out_proj in this launch; returns y_out [rows, OUT_N] instead of the normalized rows
        if not fused or rows != tt * (rows // tt) or y_out is None or fo_g not in (4, 5, 8, 10, 16, 20):
            raise ValueError("MK_GDN FUSE_OUT needs the fused norm, y_out and G in 4/5/8/10/16/20")
        if (out_weight.dtype != torch.bfloat16 or out_weight.shape != (2560, hv * 128) or out_weight.stride(1) != 1
                or y_out.shape != (rows, 2560) or y_out.stride(1) != 1 or y_out.dtype != torch.bfloat16):
            raise ValueError("MK_GDN FUSE_OUT: BF16 W_out [2560, HV*128] and y_out [rows, 2560]")
        if pub is not None and (len(pub) != 3 or any(v.shape != y_out.shape or v.stride() != y_out.stride()
                                                     or v.dtype != y_out.dtype for v in pub)):
            raise ValueError("MK_GDN FUSE_OUT PUB: three peer views laid out as y_out")
    ptr = lambda t: 0 if t is None else t.data_ptr()
    stride = lambda t: 0 if t is None else t.stride(0)
    y = out if not fused else normalized
    p = Params(x=ptr(qkv), x_stride=stride(qkv), z=ptr(z), z_stride=stride(z),
        a=ptr(a), b=ptr(b), ab_stride=stride(a), A_log=ptr(A_log), dt_bias=ptr(dt_bias),
        state=ptr(checkpoint), state_slot=stride(checkpoint),
        ring_d=ptr(ring_d), d_slot=stride(ring_d), ring_k=ptr(ring_k), k_slot=stride(ring_k),
        ring_g=ptr(ring_g), g_slot=stride(ring_g), ring_dlo=ptr(ring_dlo), dlo_slot=stride(ring_dlo),
        ring_klo=ptr(ring_klo), klo_slot=stride(ring_klo), state_indices=ptr(state_indices),
        replay_indices=ptr(replay_indices), state_index64=int(state_indices.dtype==torch.int64),
        replay_index64=int(replay_indices.dtype==torch.int64), write_pos=ptr(write_pos),
        cache_base=ptr(cache_base), is_flush=ptr(is_flush), norm_w=ptr(norm_weight),
        scale=0, eps=eps, qscale=128**-0.5, y=ptr(y), y_stride=y.stride(0),
        o_out=ptr(out), prof=ptr(prof))
    fo_nrm = 0
    if out_weight is not None:
        fo_nrm = int(normalized is not None and os.environ.get("SGLANG_Q38_MK_GDN_FO_NRM", "0") == "1")
        p.wout, p.wout_stride, p.yo, p.yo_stride = out_weight.data_ptr(), out_weight.stride(0), y_out.data_ptr(), y_out.stride(0)
        if pub is not None:
            p.pub0, p.pub1, p.pub2 = (v.data_ptr() for v in pub)
    # GDN1 (read per call, in the compile key; same bits): EARLY_HIST loads the committed ring history before the PDL
    # wait; NO_O drops the raw o_out store, which nothing reads when the norm is fused.
    early_hist = int(os.environ.get("SGLANG_Q38_MK_GDN_EARLY_HIST", "0") == "1")
    store_o = int(not (fused and os.environ.get("SGLANG_Q38_MK_GDN_NO_O", "0") == "1"))
    kargs = (qkv.device.index, hk, hv, dt_bias.dtype==torch.bfloat16,
             fused, norm_weight is not None and norm_weight.dtype==torch.float32, vrows,
             int(_BS1_VARIANT and tt == 4 and rows == 4 and hk == 4 and hv == 12 and fused and out_weight is None),
             early_hist, store_o, fo_g if out_weight is not None else 0)
    ktail = (fo_nrm, int(out_weight is not None and os.environ.get("SGLANG_Q38_MK_GDN_FO_IL", "0") == "1"),
             0 if prof is None else 2 if os.environ.get("SGLANG_Q38_MK_GDN_PROF_CLK", "0") == "1" else 1,
             0 if out_weight is None else 2 if os.environ.get("SGLANG_Q38_MK_GDN_FO_L2", "0") == "1"
             else int(os.environ.get("SGLANG_Q38_MK_GDN_FO_TMA", "0") == "1"))
    if (out_weight is not None and pub is None and os.environ.get("SGLANG_Q38_TEP_PUB", "0") in ("1", "2")
            and not torch.cuda.is_current_stream_capturing()):
        _kernel(*kargs, 1, *ktail, tt=tt)  # the AR1 SR (publishing) build, loaded outside capture
    _, fn = _kernel(*kargs, int(pub is not None), *ktail, tt=tt)
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = rows//tt*hv*(128//vrows), 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 128, 1, 1
    cfg.sharedMemBytes = 0
    if out_weight is not None:
        cfg.gridDimX = rows // tt * hv * fo_g
        cfg.sharedMemBytes = _fo_smem(hv, fo_g, ktail[3], tt=tt)
    cfg.hStream = cu.CUstream(torch.cuda.current_stream(qkv.device).cuda_stream)
    attr = cu.CUlaunchAttribute()
    attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    attr.value.programmaticStreamSerializationAllowed = 1
    cfg.attrs, cfg.numAttrs = [attr], 1
    if out_weight is not None:
        cl = cu.CUlaunchAttribute()
        cl.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        cl.value.clusterDim.x, cl.value.clusterDim.y, cl.value.clusterDim.z = hv, 1, 1
        cfg.attrs, cfg.numAttrs = [attr, cl], 2
    if out_weight is not None and ktail[3] == 1:
        args = (ctypes.c_void_p*2)(ctypes.addressof(p), _wmap(out_weight, fo_g).getPtr())
    else:
        args = (ctypes.c_void_p*1)(ctypes.addressof(p))
    _check(cu.cuLaunchKernelEx(cfg, fn, ctypes.addressof(args), 0), "launch")
    if out_weight is not None:
        return y_out
    return out if not fused else normalized


def max_active_clusters(device, hk, hv, fo_g):
    """Clusters of the FUSE_OUT build that fit at once on an idle GPU (cuOccupancyMaxActiveClusters)."""
    from cuda.bindings import driver as cu
    torch.zeros(1, device=f"cuda:{device}")  # the primary context, current (preflight hooks run before any CUDA use)
    _, fn = _kernel(device, hk, hv, True, True, False, 128, 0, 1, 0, fo_g, 0, 0)
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = hv * fo_g, 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 128, 1, 1
    cfg.sharedMemBytes = _fo_smem(hv, fo_g)
    cl = cu.CUlaunchAttribute()
    cl.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    cl.value.clusterDim.x, cl.value.clusterDim.y, cl.value.clusterDim.z = hv, 1, 1
    cfg.attrs, cfg.numAttrs = [cl], 1
    return _check(cu.cuOccupancyMaxActiveClusters(fn, cfg), "occupancy")
