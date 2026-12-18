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


def _rubin_tep() -> bool:
    from sglang.srt.layers.dp_attention import is_sm107_tep

    return is_sm107_tep()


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
        ("lmp_cnt", ctypes.c_void_p),  # GDN6 LMP_D only (other builds end at prof and never read it)
        ("px", ctypes.c_void_p),  # GDN8 LMP_R only: the previous GDN layer's slots
        ("pz", ctypes.c_void_p),
        ("pa", ctypes.c_void_p),
        ("pb", ctypes.c_void_p),
    ]



def _check(result, what):
    if int(result[0]):
        raise RuntimeError(f"q38_mkgdn: {what}: {result[0]}")
    return result[1] if len(result) == 2 else result[1:]

@cache
def _kernel(device, hk, hv, dt_bf16, fused_norm, norm_f32, vrows, variant=0, early_hist=0, store_o=1, gdly=(0, 0), lmp=0, pro2=0, lmp1w=0):
    from cuda.bindings import driver as cu, nvrtc
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("prewarm MK_GDN before graph capture")
    defs = dict(TT=4, HK=hk, HV=hv, DT_BF16=int(dt_bf16),
                FUSED_NORM=int(fused_norm), NORM_F32=int(norm_f32),
                VROWS=vrows, STORE_O=store_o, TRIGGER=2, PROF=0, NW=4, MINB=1, EARLY_HIST=early_hist)
    # CPATH1 probe (default off): profiler-off stamps into cpath_stamp's ring (measurement only)
    from sglang.srt.model_executor.runner_backend import cpath_stamp
    defs.update(cpath_stamp.cuda_defs("q38_mkgdn_core.cu", "hk=%d hv=%d vrows=%d fused=%d gdly=%d,%d" % (
        hk, hv, vrows, int(fused_norm), gdly[0], gdly[1]) + (" lmp=%d" % lmp if lmp else "") + (" pro2" if pro2 else "") + (" lmp1w=%d" % lmp1w if lmp1w else "")))
    if gdly != (0, 0):
        defs["CPATH1_GDLY_PRE"], defs["CPATH1_GDLY_POST"] = gdly
        import logging
        logging.getLogger(__name__).info("SGLANG_CPATH1_GDLY ENGAGED pre=%d post=%d hk=%d hv=%d", gdly[0], gdly[1], hk, hv)
    if lmp:
        defs["LMP"] = 1
    if lmp == 2:
        defs["LMP_D"] = 1  # GDN6: no cluster; per-key-head ticket for the q / k reset
    if lmp == 5:
        defs["LMP_R"] = 1  # GDN8: no cluster, ticket or tail reset; the next GDN layer's core resets the slots
    if lmp1w:
        # CEN1 design #4 arm: one polling warp (v4 volatile loads, nanosleep lmp1w-1 ns between passes) stages the inputs
        defs["LMP_1W"], defs["LMP_1W_NS"] = 1, lmp1w - 1
        import logging
        logging.getLogger(__name__).info("CEN1_LMP1W_ENGAGED hk=%d hv=%d ns=%d", hk, hv, lmp1w - 1)
    if pro2:
        defs["PRO2"] = 1  # GDN8: two dependent prologue loads; the same bits
        import logging
        logging.getLogger(__name__).info("GDN8_PRO_ENGAGED hk=%d hv=%d lmp=%d", hk, hv, lmp)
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
    return module, fn


def core(qkv, a, b, A_log, dt_bias, checkpoint, ring_d, ring_k, ring_g,
         ring_dlo, ring_klo, state_indices, replay_indices, write_pos,
         cache_base, is_flush, out, *, z=None, norm_weight=None,
         normalized=None, eps=1e-6, vrows=128, lmp=False, lmp_cnt=None, lmp_prev=None):
    """Write raw BF16 O; optionally write BF16 RMSNorm*sigmoid(z).

    qkv is convolved [M,(2*HK+HV)*128], a/b are packed-row-strided.
    Cursors/checkpoint belong to completed prior steps; caller must join commit.
    lmp (GDN5): qkv / z / a / b are the front's Lamport slots (BF16 0xFFFF = not yet written); the core polls them
    instead of waiting on the front's grid and puts them back to 0xFFFF when it ends. Rows 4, fused norm only.
    lmp=2 (GDN6 LMP_D): the same without the cluster; lmp_cnt is an int32 [hk] counter, zero between launches.
    lmp=5 (GDN8 LMP_R): no cluster and no reset at the end; lmp_prev = the previous GDN layer's (qkv, z, a, b) slots
    (same strides), which this launch puts back to 0xFFFF at entry. Needs PDLR1 TAW on the out_proj in between.
    """
    from cuda.bindings import driver as cu
    hk, hv = ring_k.shape[1], checkpoint.shape[1]
    rows = qkv.shape[0]
    if ((hk,hv) not in ((4,12),(16,48)) or (
            rows not in (4,8,12) and not (
                rows == 16 and (hk,hv) == (4,12)
                and os.environ.get("SGLANG_Q38C_MK_GDN_WIDE", "0") == "1") and not (
                rows == 32 and (hk,hv) == (4,12)
                and normalized is not None and norm_weight is not None
                and os.environ.get("SGLANG_Q38C_MK_GDN_M32_NORM", "0") == "1") and not (
                rows in (20, 24, 28, 32) and (hk,hv) == (4,12)
                and normalized is not None and norm_weight is not None
                and _rubin_tep()))):
        raise ValueError("MK_GDN supports M4/M8/M12; TP4 M16 needs MK_GDN_WIDE, M20-M32 Rubin TEP4")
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
    if lmp and (not fused or rows != 4 or vrows != 128):
        raise ValueError("GDN5 LMP needs rows 4 and the fused norm")
    if (lmp == 2) != (lmp_cnt is not None) or (lmp_cnt is not None and lmp_cnt.numel() < hk):
        raise ValueError("GDN6 LMP_D (lmp=2) needs an [hk] ticket counter, other modes none")
    if (lmp == 5) != (lmp_prev is not None) or (lmp_prev is not None and (
            tuple(t.stride(0) for t in lmp_prev) != (qkv.stride(0), z.stride(0), a.stride(0), b.stride(0))
            or lmp_prev[0].data_ptr() == qkv.data_ptr())):
        raise ValueError("GDN8 LMP_R (lmp=5) needs another layer's slots with these strides, other modes none")
    if lmp == 5 and os.environ.get("SGLANG_PDLR1_TAW", "0") != "1":
        raise ValueError("GDN8 LMP_R needs SGLANG_PDLR1_TAW=1 (the next core may start only after this one completed)")
    px, pz, pa, pb = lmp_prev if lmp_prev is not None else (None,) * 4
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
        o_out=ptr(out), prof=0, lmp_cnt=ptr(lmp_cnt),
        px=ptr(px), pz=ptr(pz), pa=ptr(pa), pb=ptr(pb))
    # Rubin TEP (in the compile key; same bits): early_hist loads the committed ring history before the PDL wait;
    # the raw o_out store is dropped when the norm is fused (nothing reads it).
    rubin = _rubin_tep()
    early_hist = int(rubin)
    store_o = int(not (fused and rubin))
    gdly = (int(os.environ.get("SGLANG_CPATH1_GDLY_PRE", "0")), int(os.environ.get("SGLANG_CPATH1_GDLY_POST", "0")))
    # GDN8 PRO2 (read per call, q38_ab key; same bits): the EARLY_HIST prologue in two dependent loads
    pro2 = int(early_hist and vrows == 128 and os.environ.get("SGLANG_GDN8_PRO", "0") == "1")
    # CEN1 (read per call, q38_ab key): SGLANG_CEN1_LMP1W=<ns + 1> turns LMP_R's poll into the one-warp form; it stages
    # 16 B volatile loads, so it needs 16 B aligned rows (else LMP_R as is, logged)
    lmp1w = int(os.environ.get("SGLANG_CEN1_LMP1W", "0") or 0) if lmp == 5 else 0
    if lmp1w and any(v % 16 for v in (qkv.data_ptr(), 2 * qkv.stride(0), z.data_ptr(), 2 * z.stride(0))):
        import logging
        logging.getLogger(__name__).warning("CEN1_LMP1W_FALLBACK unaligned rows: x 0x%x/%d z 0x%x/%d", qkv.data_ptr(),
                                            qkv.stride(0), z.data_ptr(), z.stride(0))
        lmp1w = 0
    _, fn = _kernel(qkv.device.index, hk, hv, dt_bias.dtype==torch.bfloat16,
                    fused, norm_weight is not None and norm_weight.dtype==torch.float32, vrows,
                    int(_BS1_VARIANT and rows == 4 and hk == 4 and hv == 12 and fused), early_hist, store_o, gdly,
                    int(lmp), pro2, lmp1w)
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = rows//4*hv*(128//vrows), 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 128, 1, 1
    cfg.sharedMemBytes = 0
    cfg.hStream = cu.CUstream(torch.cuda.current_stream(qkv.device).cuda_stream)
    attr = cu.CUlaunchAttribute()
    attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    attr.value.programmaticStreamSerializationAllowed = 1
    attrs = [attr]
    if lmp == 1:  # GDN5: one cluster per key head's value-head group (the q / k reset waits for the whole group)
        cl = cu.CUlaunchAttribute()
        cl.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        cl.value.clusterDim.x, cl.value.clusterDim.y, cl.value.clusterDim.z = hv // hk, 1, 1
        attrs.append(cl)
    cfg.attrs, cfg.numAttrs = attrs, len(attrs)
    args = (ctypes.c_void_p*1)(ctypes.addressof(p))
    _check(cu.cuLaunchKernelEx(cfg, fn, ctypes.addressof(args), 0), "launch")
    return out if not fused else normalized
