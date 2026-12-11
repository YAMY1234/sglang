# K31HT_CONV_C4 v1.1 (plain ASCII). The KDA conv accept-rollback (fused_conv_window_scatter_with_mask: one Triton launch over (requests,
# layers, blocks of 1,024 elements)) as ONE CUDA copy kernel (k31ht_conv_c4.cu: a CTA a (request, layer), 16 B vectors). Default OFF
# (K31HT_CONV_C4 unset). The call site wraps the original with wrap(fused_conv_window_scatter_with_mask); every call the CUDA path cannot take
# bit for bit runs the original function unchanged (fail-closed). Engages only on cc 10.7 with: same dtype, 2-byte elements, dst [L, slots, a, b]
# / src [L, rows, D, a, b] with a * b * 2 equal to an entry size the kernel has (55,296 B: CONV 9216, 24 heads a rank; 27,648 B: CONV 4608,
# 12 heads a rank), both entries (a, b) contiguous, 16 B aligned bases and strides, 1-D index tensors of equal length, grid in range, and the
# cubin loaded eagerly (a first call inside CUDA-graph capture declines). Index handling = the original's (int32 casts; src rows default
# arange). Logs: 'K31HT_CONV_C4 loaded', one ENGAGED line a (mode, N, entry), one DECLINED line a (reason, mode, N), 'K31HT_CONV_C4 COUNT' at
# the first call of each (mode, N) and every K31HT_CONV_C4_STATS_EVERY (default 2000) counted calls. c4_counts() returns the tallies.
# v1.1: + the 12-head entry c4_192 (the kernel entry is picked by the entry size); v1.0 behaviour at 55,296 B unchanged.
import ctypes
import hashlib
import logging
import os

import torch

logger = logging.getLogger(__name__)
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "k31ht_conv_c4.cu")
_ENTRIES = {55296: ("c4_384", 384), 27648: ("c4_192", 192)}  # entry bytes -> (kernel, threads); each kernel moves 9 x 16 B a thread
_NAMES = ("c4_384", "c4_384_mut", "c4_192", "c4_192_mut", "c4_384_map", "c4_192_map", "c4_384_publish", "c4_192_publish")
_ST = {"fns": None, "failed": None, "said": set(), "wrapped": {}}
_CNT = {"eng": 0, "dec": 0, "cap_eng": 0, "cap_dec": 0, "by_reason": {}, "n": 0, "keys": set()}
_EVERY = int(os.environ.get("K31HT_CONV_C4_STATS_EVERY", "2000") or 2000)


def enabled():
    return os.environ.get("K31HT_CONV_C4", "0") == "1"


def c4_counts():
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in _CNT.items() if k != "keys"}


def _say(key, msg, *args, level=logging.INFO):
    if key not in _ST["said"]:
        _ST["said"].add(key)
        logger.log(level, msg, *args)


def _count(eng, mode, n, nl, reason=None):
    _CNT["n"] += 1
    if eng:
        _CNT["eng"] += 1
        _CNT["cap_eng"] += mode == "cap"
    else:
        _CNT["dec"] += 1
        _CNT["cap_dec"] += mode == "cap"
        _CNT["by_reason"][reason] = _CNT["by_reason"].get(reason, 0) + 1
    k = (mode, n)
    if k not in _CNT["keys"] or _CNT["n"] % _EVERY == 0:
        _CNT["keys"].add(k)
        logger.info("K31HT_CONV_C4 COUNT pid=%d engaged=%d declined=%d cap_engaged=%d cap_declined=%d mode=%s N=%d L=%d", os.getpid(), _CNT["eng"],
                    _CNT["dec"], _CNT["cap_eng"], _CNT["cap_dec"], mode, n, nl)


def _decline(reason, mode, n, nl):
    _count(False, mode, n, nl, reason)
    _say(("decline", reason, mode, n), "K31HT_CONV_C4 DECLINED pid=%d reason=%s mode=%s N=%d", os.getpid(), reason, mode, n)
    return False


def _chk(r):
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc as nv
    err = r[0] if isinstance(r, tuple) else r
    if err not in (cu.CUresult.CUDA_SUCCESS, nv.nvrtcResult.NVRTC_SUCCESS):
        raise RuntimeError("cuda / nvrtc error " + str(err))
    return r[1] if isinstance(r, tuple) and len(r) > 1 else None


def _load():
    if _ST["fns"] is not None or _ST["failed"] is not None:
        return _ST["fns"]
    try:
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc as nv
        src = open(_SRC).read()
        key = hashlib.md5(src.encode()).hexdigest()
        cdir = os.environ.get("K31HT_CONV_C4_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "k31_conv_c4")
        os.makedirs(cdir, exist_ok=True)
        cpath = os.path.join(cdir, "conv_c4_%s_sm107a.cubin" % key)
        if not os.path.exists(cpath):
            prog = _chk(nv.nvrtcCreateProgram(src.encode(), b"k31ht_conv_c4", 0, [], []))
            opts = [b"--gpu-architecture=sm_107a", b"-std=c++17"]
            (err,) = nv.nvrtcCompileProgram(prog, len(opts), opts)
            if err != nv.nvrtcResult.NVRTC_SUCCESS:
                n = _chk(nv.nvrtcGetProgramLogSize(prog))
                lg = b" " * n
                nv.nvrtcGetProgramLog(prog, lg)
                raise RuntimeError("nvrtc: " + lg.decode(errors="replace")[:800])
            n = _chk(nv.nvrtcGetCUBINSize(prog))
            cub = b" " * n
            nv.nvrtcGetCUBIN(prog, cub)
            tmp = "%s.%d.tmp" % (cpath, os.getpid())
            with open(tmp, "wb") as f:
                f.write(cub)
            os.replace(tmp, cpath)
        mod = _chk(cu.cuModuleLoadData(open(cpath, "rb").read()))
        fns = {nm: _chk(cu.cuModuleGetFunction(mod, nm.encode())) for nm in _NAMES}
        _ST["mod"], _ST["fns"] = mod, fns
        logger.info("K31HT_CONV_C4 loaded pid=%d src md5 %s cubin %s", os.getpid(), key, cpath)
    except Exception as ex:  # any failure: decline for the life of the process, the original runs
        _ST["failed"] = repr(ex)[:300]
        _say(("load",), "K31HT_CONV_C4 DECLINED pid=%d reason=load %s", os.getpid(), _ST["failed"], level=logging.WARNING)
    return _ST["fns"]


def _rows(src_idx, steps):  # = mamba_state_scatter_triton._prepare_src_rows (its error case declines here, so the original raises it)
    if src_idx is None:
        return torch.arange(steps.shape[0], dtype=torch.int32, device=steps.device)
    return src_idx.to(torch.int32).contiguous()


def c4_try(dst, src, dst_indices_raw, step_indices_raw, src_indices_raw=None, *, dst_state_map=None, commit_read_map=None, logical_state_indices=None):
    """True when the CUDA copy ran (dst written as the original would); False -> the caller runs the original."""
    n = int(step_indices_raw.shape[0]) if step_indices_raw.ndim >= 1 else -1
    nl = int(dst.shape[0]) if dst.ndim >= 1 else -1
    mode = "cap" if torch.cuda.is_current_stream_capturing() else "eager"
    if not (dst.is_cuda and src.is_cuda and dst.device == src.device):
        return _decline("device", mode, n, nl)
    cc = torch.cuda.get_device_capability(dst.device)
    if cc != (10, 7):
        return _decline("cc", mode, n, nl)
    if dst.dtype != src.dtype or dst.element_size() != 2:
        return _decline("dtype", mode, n, nl)
    if dst.ndim != 4 or src.ndim != 5 or dst.shape[0] != src.shape[0] or tuple(dst.shape[2:]) != tuple(src.shape[3:]):
        return _decline("shape", mode, n, nl)
    entry = dst.shape[2] * dst.shape[3] * 2
    if entry not in _ENTRIES:
        return _decline("entry", mode, n, nl)
    if not (dst.stride(3) == 1 and dst.stride(2) == dst.shape[3] and src.stride(4) == 1 and src.stride(3) == src.shape[4]):
        return _decline("layout", mode, n, nl)
    if (dst.data_ptr() % 16 or src.data_ptr() % 16 or any(dst.stride(i) % 8 for i in (0, 1)) or any(src.stride(i) % 8 for i in (0, 1, 2))
            or min(dst.stride(0), dst.stride(1), src.stride(0), src.stride(1), src.stride(2)) < 0):
        return _decline("align", mode, n, nl)
    if (dst_indices_raw.ndim != 1 or step_indices_raw.ndim != 1 or dst_indices_raw.shape[0] != n
            or (src_indices_raw is not None and (src_indices_raw.ndim != 1 or src_indices_raw.shape[0] != n))
            or dst_indices_raw.device != dst.device or step_indices_raw.device != dst.device
            or (src_indices_raw is not None and src_indices_raw.device != dst.device)):
        return _decline("index", mode, n, nl)
    if not (0 < n < 2 ** 31 and 0 < nl < 65536):
        return _decline("grid", mode, n, nl)
    if any(t is not None and (t.dtype != torch.int64 or t.ndim != 1 or not t.is_contiguous() or t.device != dst.device)
           for t in (dst_state_map, commit_read_map)):
        return _decline("state_map", mode, n, nl)
    if _ST["fns"] is None and _ST["failed"] is None and mode == "cap":
        return _decline("capture_first", mode, n, nl)  # the cubin loads on an eager call only
    fns = _load()
    if fns is None:
        return _decline("load", mode, n, nl)
    name, nt = _ENTRIES[entry]
    if dst_state_map is not None:
        name += "_map"
    elif logical_state_indices is not None and commit_read_map is not None:
        name += "_publish"
    from cuda.bindings import driver as cu
    di = dst_indices_raw.to(torch.int32).contiguous()
    st = step_indices_raw.to(torch.int32).contiguous()
    si = _rows(src_indices_raw, st)
    li = None if logical_state_indices is None else logical_state_indices.to(torch.int32).contiguous()
    v = 8  # BF16 per 16 B
    args = [ctypes.c_void_p(src.data_ptr()), ctypes.c_void_p(dst.data_ptr()), ctypes.c_void_p(di.data_ptr()), ctypes.c_void_p(st.data_ptr()),
            ctypes.c_void_p(si.data_ptr()), ctypes.c_longlong(src.stride(0) // v), ctypes.c_longlong(src.stride(1) // v),
            ctypes.c_longlong(src.stride(2) // v), ctypes.c_longlong(dst.stride(0) // v), ctypes.c_longlong(dst.stride(1) // v),
            ctypes.c_int(src.shape[1]), ctypes.c_int(src.shape[2]), ctypes.c_int(dst.shape[1]),
            ctypes.c_void_p(dst_state_map.data_ptr() if dst_state_map is not None else 0),
            ctypes.c_void_p(commit_read_map.data_ptr() if commit_read_map is not None else 0),
            ctypes.c_void_p(li.data_ptr() if li is not None else 0)]
    pp = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    _chk(cu.cuLaunchKernel(fns[name], n, nl, 1, nt, 1, 1, 0, torch.cuda.current_stream(dst.device).cuda_stream, ctypes.addressof(pp), 0))  # params copied at launch
    _count(True, mode, n, nl)
    _say(("engaged", mode, n, entry), "K31HT_CONV_C4 ENGAGED pid=%d dev=%s cc=%d.%d N=%d L=%d entry=%d kernel=%s capturing=%s calls=%d", os.getpid(),
         torch.cuda.get_device_name(dst.device), cc[0], cc[1], n, nl, entry, name, mode == "cap", _CNT["eng"])
    return True


def wrap(orig):
    """The call-site form: a drop-in for fused_conv_window_scatter_with_mask. Word off at call time, an empty batch, or any decline -> orig."""
    w = _ST["wrapped"].get(id(orig))
    if w is not None:
        return w

    def k31ht_conv_c4_commit(dst, src, dst_indices_raw, step_indices_raw, src_indices_raw=None, *, dst_state_map=None, commit_read_map=None, logical_state_indices=None):
        if enabled() and step_indices_raw.shape[0] != 0 and dst.numel() != 0:
            if c4_try(dst, src, dst_indices_raw, step_indices_raw, src_indices_raw,
                      dst_state_map=dst_state_map, commit_read_map=commit_read_map,
                      logical_state_indices=logical_state_indices):
                return None
        return orig(dst, src, dst_indices_raw, step_indices_raw, src_indices_raw,
                    dst_state_map=dst_state_map, commit_read_map=commit_read_map,
                    logical_state_indices=logical_state_indices)

    _ST["wrapped"][id(orig)] = k31ht_conv_c4_commit
    return k31ht_conv_c4_commit
