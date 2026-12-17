# wkda WKDAR149.1 v1.7.4 (11-30 PST, Claude Code; VR200 internal; RIG ONLY until handed): v1.7.3 + NB. Word K31HT_KDA_FVR_MXO_NOBF16=1
# (default off; needs K31HT_KDA_FVR_MXO=1): the mx twins are the NB entries (no BF16 o store); an engaged call sets mxo_out['nobf16'] = True
# and returns the unwritten BF16 buffer (the layer must consume q / sf; its glue raises otherwise). _MXO_NB_OVERRIDE: unit-only plant hook.
# wkda WKDAR148.1 v1.7.0 (11-30 PST, Claude Code; VR200 internal; RIG ONLY until handed): v1.6.13 + MXO-F (DESIGN_MXOF.md). Word K31HT_KDA_FVR_MXO=1
# (default off): fvr_try(mxo_out=<dict>) launches the mx twin of the chosen entry (word 9 / 10 / 11's) and puts q ([T_tot, H*128] E4M3) and sf
# (UE8M0, FlashInfer 128x4 swizzled, 1-D pad128(T_tot) x pad4(H*4)) in the dict; mxo_out None, the word off, or no twin: unchanged launch.
# One 'K31HT_KDA_FVR MXO ENGAGED pid= H= N= entry=' line a (H, N). _MXO_OVERRIDE is a unit-only hook (plant entry; None in serving).
# wkda WKDAR147.1 v1.6.13 (11-30 PST, Claude Code; VR200 internal; RIG ONLY until handed): v1.6.12 with the row-gate floor table {12: 46, 24: 20}
# (LEAD 11-30 13:35:43: floor N 20 at H 24 a rank, measured by U-FVH24; H 12 keeps 46). Kernel and host logic unchanged.
# wkda WKDAR146.2 v1.6.12 (11-30 PST, Claude Code; VR200 internal; RIG ONLY until handed): binding only, kernel v1.6.10 unchanged. Review nits
# (LEAD 11-30 12:57:41): N1 _load() writes _ST only after every lookup succeeded (word 11: word 9's entry first, a failure declines; a failed
# word-10 entry keeps word 9's entry for every call); N4 the row-gate floor is per KDA heads a rank, {12: 46} (measured at H 12); a call whose
# H has no measured floor takes word 9's entry. The ROWGATE line ends with ' H=<H>'. Words 0..10 unchanged (9 = the off value for A/B).
# wkda WKDAR145.1 v1.6.11 (11-30 PST, Claude Code; VR200 internal; RIG ONLY until handed): binding only, kernel v1.6.10 unchanged. K31HT_KDA_FVR_LAT 11 =
# the row gate (LEAD 11-30 12:18:35): fvr_t6_s2_bstt51n1su (word 10) for a call with N >= 46 sequences, fvr_t6_s2_bstt51n1 (word 9) below; the
# choice is made per call on the host (a captured graph bakes the entry of its batch size). One 'K31HT_KDA_FVR ROWGATE pid= N= entry=' line per N.
# Words 0..10 unchanged (9 = the off value for A/B).
# wkda WKDAR144.2 v1.6.10 (11-30 PST, Claude Code; VR200 internal; RIG ONLY until handed): kernel v1.6.10. K31HT_KDA_FVR_LAT 10 = fvr_t6_s2_bstt51n1su
# (word 9 + SU: every setup global load before any shared store, mbarrier inits on tid 32). Words 0..9 unchanged.
# wkda WKDAR141.1 v1.6.7 (11-30 PST, Claude Code; VR200 internal; RIG ONLY until handed): kernel v1.6.7. K31HT_KDA_FVR_LAT 9 = fvr_t6_s2_bstt51n1
# (word 8 with NS 1 page slot; same maps and parameters); 0..8 and the decline rule as in v1.6.6.
# wkda WKDAR137.1 v1.6.6 (11-30 PST, Claude Code; VR200 internal; RIG ONLY until handed): kernel v1.6.6-BSTT. K31HT_KDA_FVR_LAT 5 = fvr_t6_s2_bstt
# (lsf + tensor-map staging, lanes of warp 0 issue 7 copies), 6 = fvr_t6_s2_bstt1 (one thread issues), 7 = fvr_t6_s2_bstt5 (5 copies); the maps are
# encoded on the host per (pointer, extent, stride) key (_btmaps) and passed as the entry's second parameter; 0..4 and the decline rule as in v1.6.5.
# wkda WKDAR136.1 v1.6.5 (11-30 PST, Claude Code; VR200 internal; RIG ONLY until handed): kernel v1.6.5-BST. K31HT_KDA_FVR_LAT 3 = fvr_t6_s2_bst
# (lsf + bulk staging, warp 0 of a prep group issues), 4 = fvr_t6_s2_bst1 (one thread issues); 0 / 1 / 2 and the decline rule as in v1.6.4.
# wkda WKDAR134.2 v1.6.4 (11-30 PST, Claude Code; VR200 internal; RIG ONLY until handed): kernel v1.6.4-LAT (default-off entries). New word
# K31HT_KDA_FVR_LAT selects the entry at load: unset / 0 = fvr_t6_s2 (the served entry, unchanged code); 1 = fvr_t6_s2_lat; 2 = fvr_t6_s2_lsf; any
# other value declines for the life of the process (his kernel runs). One 'K31HT_KDA_FVR LAT pid= entry= word=' line at load. _ENTRY_OVERRIDE and
# _SRC_PREFIX are unit-only hooks (None / '' in serving); _STAMP is the rig stamp buffer (None in serving). ENGAGED / DECLINED / COUNT lines unchanged.
# wkda WKDAR129.3 (11-30 PST, Claude Code; VR200 internal; RIG ONLY): T 6 binding for the K24 decode tree (num_spec 5) = v1.6.2 binding with
# kda_fvr_t6.cu (mk_fvr6.py), _T 6, _SMEM 230528 (VR200 opt-in limit 232448), entry fvr_t6_s2, and his K24 kwarg fold_opt (declined unless 0).
# wkda WKDAR1.34.20 v1.6.2 (11-24 PST): host-only per-call counters (kernel bytes unchanged). Every fvr_try call with the word on counts as ENGAGED or
# DECLINED (by reason), split eager / under CUDA-graph capture, and by N; fvr_counts() returns the tallies. New 'K31HT_KDA_FVR COUNT' lines (at the stats
# cadence of all counted calls, and at the first call of every new (mode, N)); DECLINED lines are now said once a (reason, mode, N), not once a reason, so a
# decline at any captured batch shows. The ENGAGED / stats / DECLINED line formats are unchanged. (ARIA item 7, LEAD 03:51 A5: per-call engaged counter.)
# wkda WKDAR1.34.16 v1.6.1 (11-24 PST): REVIEW_KDAFVR16 F1: two fail-closed icw layout checks (T extent >= 5; the 5 boxes of an item disjoint), kernel
# header reworded (C3, comment only).
# wkda WKDAR1.34.16 v1.6 (11-24 PST): kernel v1.6 = v1.5 + PEF + TL + IT (icw by TMA tensor stores) + .sys map fences. Binding: + the icw tensor map
# (5D BF16 (qdim, 3 vec, 3 tap, T, rows), cached by pointer / shape / strides like the state map; DECLINED when first met inside graph capture) and its
# layout checks (16 B aligned base and strides).
# wkda WKDAR1.34.14 v1.5 (11-23 PST): kernel v1.5 = v1.4.1 + EARLY first fetch. Binding unchanged.
# wkda WKDAR1.34.14 v1.4.1 (11-23 PST): kernel v1.4.1 = v1.4 without the unwaited LOEMPTY commit / drain (synccheck). Binding unchanged.
# wkda WKDAR1.34.14 v1.4 (11-23 PST): kernel v1.4 = v1.3 + PT (page -> TMEM) + rb (35-value butterfly); binding, word, SMEM and decline unchanged.
# wkda WKDAR1.34.13 v1.3 (11-23 PST): kernel v1.3 (E5 fence, E16 drain, E12 setup fence) + a fail-closed decline when ceil(N*H / grid) > MAXLOC (32)
# (REVIEW_KDAFVR cond. 6: the kernel returned silently there and left 'out' unwritten). v1.0 header follows.
# wkda WKDAR1.34.8 (11-23 PST, Claude Code; VR200 internal; plain ASCII). K31HT_KDA_FVR: a read-only tensor-core KDA MTP verify (kda_fvr_t5.cu = kit fvr4
# fvr4_t5.cu, RESULT_WKDA s890 / s892) as a drop-in for fused_kda_decode_mtp_dspark in its no-fold CACHE_RING + APPLY_ONORM mode (Yangmin's 1255214 stack, the K
# arm's verify). Same outputs: o (gated RMS norm, BF16 [1, T_tot, H, 128]), the replay rings rawk / rawv (BF16) / g / beta (FP32) rows 0..T-1 and the
# intermediate conv windows; the recurrent state is read only. Default OFF (K31HT_KDA_FVR unset). Every other case returns None and the caller runs his kernel:
# pending fold, no rings, no fused o-norm, num_spec != 4, H > 32, a layout this binding does not handle, a device other than cc 10.7, a load failure, or a
# state pool met first inside CUDA-graph capture (its tensor map is built on the first eager call). One ENGAGED / DECLINED line a (reason, shape) and a process.
import ctypes
import hashlib
import logging
import os

import numpy as np
import torch

logger = logging.getLogger(__name__)
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "kda_fvr_t6.cu")
_SMEM = 230528
_NT = 544
_MAXLOC = 32  # = MAXLOC in kda_fvr_t6.cu
_T = 6
_ST = {"fn": None, "failed": None, "said": set(), "calls": 0}
_CNT = {"eng": {}, "dec": {}, "n": 0, "keys": set()}  # v1.6.2: eng[(mode, N)], dec[(mode, N, reason)]; n = counted calls
_TMAPS = {}
_ICWMAPS = {}
_ENTRY_OVERRIDE = None  # v1.6.4: unit / rig only (bytes entry name); serving leaves it None
_SRC_PREFIX = ""  # v1.6.4: unit only ('#define FVR_RIG_ENTRIES 1' adds the attribution entries and plants); serving leaves it empty
_STAMP = {"ptr": None}  # v1.6.4: rig stamp buffer; None in serving (the kernel writes no stamps)
_LAT_ENTRIES = {"0": b"fvr_t6_s2", "1": b"fvr_t6_s2_lat", "2": b"fvr_t6_s2_lsf", "3": b"fvr_t6_s2_bst", "4": b"fvr_t6_s2_bst1",
                "5": b"fvr_t6_s2_bstt", "6": b"fvr_t6_s2_bstt1", "7": b"fvr_t6_s2_bstt5", "8": b"fvr_t6_s2_bstt51", "9": b"fvr_t6_s2_bstt51n1", "10": b"fvr_t6_s2_bstt51n1su",
                "11": b"fvr_t6_s2_bstt51n1su"}  # v1.6.5: 3 / 4 BST; v1.6.6: 5..8 BST-T
_ROWGATE = {"11": ({12: 46, 24: 20}, b"fvr_t6_s2_bstt51n1")}  # v1.6.13 (v1.6.12 had {12: 46}): word -> ({H a rank: min N for the word's entry}, entry below it / for an unlisted H)
_MXO_ENTRIES = {b"fvr_t6_s2_bstt51n1": b"fvr_t6_s2_bstt51n1mx", b"fvr_t6_s2_bstt51n1su": b"fvr_t6_s2_bstt51n1sumx"}  # v1.7.0 MXO-F twins
_MXO_OVERRIDE = None  # v1.7.0: unit only (a plant entry name for every twin); serving leaves it None
_MXO_NB_ENTRIES = {b"fvr_t6_s2_bstt51n1": b"fvr_t6_s2_bstt51n1mxnb", b"fvr_t6_s2_bstt51n1su": b"fvr_t6_s2_bstt51n1sumxnb"}  # v1.7.4 NB twins
_MXO_NB_OVERRIDE = None  # v1.7.4: unit only (a plant entry name for every NB twin); serving leaves it None
_BTMAPS = {}  # v1.6.6 BST-T: (pointers, extents, strides) -> 512 B host buffer of 4 encoded maps (the kernel parameter); cleared at 512 entries


def _entry():
    if _ENTRY_OVERRIDE is not None:
        return _ENTRY_OVERRIDE, "override"
    w = os.environ.get("K31HT_KDA_FVR_LAT", "0") or "0"
    if w not in _LAT_ENTRIES:
        raise RuntimeError("K31HT_KDA_FVR_LAT=%r is not one of %s" % (w, sorted(_LAT_ENTRIES)))
    return _LAT_ENTRIES[w], w


def mxo_enabled():  # v1.7.0
    return os.environ.get("K31HT_KDA_FVR_MXO", "0") == "1"


def mxo_nb_enabled():  # v1.7.4
    return os.environ.get("K31HT_KDA_FVR_MXO_NOBF16", "0") == "1"


def enabled():
    return os.environ.get("K31HT_KDA_FVR", "0") == "1"


def _say(key, msg, *args, level=logging.INFO):
    if key in _ST["said"]:
        return
    _ST["said"].add(key)
    logger.log(level, msg, *args)


def fvr_counts():
    """v1.6.2: tallies of counted fvr_try calls (word on): engaged / declined, eager / capture, by reason."""
    eng, dec = _CNT["eng"], _CNT["dec"]
    r = {"engaged": sum(eng.values()), "declined": sum(dec.values()),
         "cap_engaged": sum(v for k, v in eng.items() if k[0] == "cap"), "cap_declined": sum(v for k, v in dec.items() if k[0] == "cap"),
         "eager_engaged": sum(v for k, v in eng.items() if k[0] == "eager"), "eager_declined": sum(v for k, v in dec.items() if k[0] == "eager"),
         "by_reason": {}, "cap_N": sorted({k[1] for k in eng if k[0] == "cap"})}
    for k, v in dec.items():
        r["by_reason"][k[2]] = r["by_reason"].get(k[2], 0) + v
    return r


def _count(kind, mode, n, reason=None):
    key = (mode, n) if kind == "eng" else (mode, n, reason)
    d = _CNT[kind]
    d[key] = d.get(key, 0) + 1
    _CNT["n"] += 1
    c, mk = _CNT["n"], (mode, n)
    new = mk not in _CNT["keys"]
    _CNT["keys"].add(mk)
    if new or c in (1, 10, 100, 1000) or c % 10000 == 0:
        r = fvr_counts()
        logger.info("K31HT_KDA_FVR COUNT pid=%d engaged=%d declined=%d cap_engaged=%d cap_declined=%d eager_engaged=%d eager_declined=%d mode=%s N=%d",
                    os.getpid(), r["engaged"], r["declined"], r["cap_engaged"], r["cap_declined"], r["eager_engaged"], r["eager_declined"], mode, n)


def _decline(reason, mode="eager", n=-1):
    _count("dec", mode, n, reason)
    _say(("decline", reason, mode, n), "K31HT_KDA_FVR DECLINED pid=%d reason=%s", os.getpid(), reason)
    return None


def _chk(r):
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc as nv
    err = r[0] if isinstance(r, tuple) else r
    if err not in (cu.CUresult.CUDA_SUCCESS, nv.nvrtcResult.NVRTC_SUCCESS):
        raise RuntimeError("cuda / nvrtc error " + str(err))
    return r[1] if isinstance(r, tuple) and len(r) > 1 else None


def _rowgate_low(N, H):  # v1.6.12 N4: True = word 9's entry (N below this H's floor, or no floor measured at this H)
    floor = _ST["gate_nh"].get(H)
    return floor is None or N < floor


def _load():
    if _ST["fn"] is not None or _ST["failed"] is not None:
        return _ST["fn"]
    try:
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc as nv
        src = _SRC_PREFIX + open(_SRC).read()
        key = hashlib.md5(src.encode()).hexdigest()
        cdir = os.environ.get("K31HT_KDA_FVR_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "k31_kda_fvr")
        os.makedirs(cdir, exist_ok=True)
        cpath = os.path.join(cdir, "fvr_t6_%s_sm107a.cubin" % key)
        if not os.path.exists(cpath):
            prog = _chk(nv.nvrtcCreateProgram(src.encode(), b"kda_fvr_t6", 0, [], []))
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
        cub = open(cpath, "rb").read()
        mod = _chk(cu.cuModuleLoadData(cub))
        ent, word = _entry()
        _att = cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        gate = None
        if word in _ROWGATE:  # v1.6.12 N1: word 9's entry first (a failure declines, as word 9 would); _ST is written below, after every lookup
            floors, ent_lo = _ROWGATE[word]
            lo = _chk(cu.cuModuleGetFunction(mod, ent_lo))
            _chk(cu.cuFuncSetAttribute(lo, _att, _SMEM))
            try:
                fn = _chk(cu.cuModuleGetFunction(mod, ent))
                _chk(cu.cuFuncSetAttribute(fn, _att, _SMEM))
                gate = (lo, dict(floors), ent_lo)
            except Exception as ex:  # the gated entry failed: word 9's entry for every call, no gate
                _say(("rowgate_degraded",), "K31HT_KDA_FVR ROWGATE DEGRADED pid=%d word=%s entry=%s for every N: %s", os.getpid(), word,
                     ent_lo.decode(), repr(ex)[:200], level=logging.WARNING)
                fn, ent = lo, ent_lo
        else:
            fn = _chk(cu.cuModuleGetFunction(mod, ent))
            _chk(cu.cuFuncSetAttribute(fn, _att, _SMEM))
        if gate is not None:
            _ST["fn_lo"], _ST["gate_nh"], _ST["entry_lo"] = gate
        _ST["mod"], _ST["fn"], _ST["entry"] = mod, fn, ent
        _ST["mx"] = None
        _ST["mx_nb"] = False  # v1.7.4
        if mxo_enabled():  # v1.7.0: the mx twins; a failure leaves FVR as it is and MXO off for the process
            try:
                mx = {}
                for e in [ent] + ([_ST["entry_lo"]] if gate is not None else []):
                    nb = mxo_nb_enabled()  # v1.7.4 NB twins replace the mx twins
                    me = (_MXO_NB_OVERRIDE or _MXO_NB_ENTRIES[e]) if nb else (_MXO_OVERRIDE or _MXO_ENTRIES[e])
                    f = _chk(cu.cuModuleGetFunction(mod, me))
                    _chk(cu.cuFuncSetAttribute(f, _att, _SMEM))
                    mx[e] = (f, me)
                _ST["mx"] = mx
                _ST["mx_nb"] = mxo_nb_enabled()  # v1.7.4
                logger.info("K31HT_KDA_FVR MXO pid=%d twins=%s", os.getpid(), " ".join("%s->%s" % (k.decode(), v[1].decode()) for k, v in mx.items()))
            except Exception as ex:  # noqa: BLE001
                _say(("mxo_load",), "K31HT_KDA_FVR MXO DECLINED pid=%d reason=load %s", os.getpid(), repr(ex)[:200], level=logging.WARNING)
        logger.info("K31HT_KDA_FVR LAT pid=%d entry=%s word=%s%s", os.getpid(), ent.decode(), word,
                    (" rowgate %s else %s" % (" ".join("H%d:N>=%d" % hv for hv in sorted(gate[1].items())), gate[2].decode())) if gate else "")
        logger.info("K31HT_KDA_FVR loaded pid=%d src md5 %s cubin %s", os.getpid(), key, cpath)
    except Exception as ex:  # any failure: decline for the life of the process, his kernel runs
        _ST["failed"] = repr(ex)[:300]
        _say(("load",), "K31HT_KDA_FVR DECLINED pid=%d reason=load %s", os.getpid(), _ST["failed"], level=logging.WARNING)
    return _ST["fn"]


_vp, _i64, _i32, _f32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_float


class _FvrArgs(ctypes.Structure):  # = struct FvrArgs in kda_fvr_t6.cu (field order and types)
    _fields_ = [("tmap", _vp), ("npage_rows", _i64), ("slots", _vp), ("scratch", _vp), ("cu", _vp), ("mqkv", _vp), ("mqkv_ld", _i64), ("ga", _vp),
                ("ga_ld", _i64), ("bb", _vp), ("bb_ld", _i64), ("og", _vp), ("og_ld", _i64), ("conv", _vp), ("conv_slot", _i64), ("conv_tap", _i64),
                ("convw", _vp), ("alog", _vp), ("dtb", _vp), ("onw", _vp), ("icw", _vp), ("icw_row", _i64), ("icw_t", _i64), ("icw_tap", _i64),
                ("rawv", _vp), ("rawk", _vp), ("rg", _vp), ("rbeta", _vp), ("ring_slot", _i64), ("beta_slot", _i64), ("L", _i32), ("out", _vp),
                ("qdim", _i32), ("H", _i32), ("N", _i32), ("scale", _f32), ("lb", _f32), ("eps", _f32), ("stamp", _vp), ("icwmap", _vp),
                ("mxq", _vp), ("mxsf", _vp), ("mxq_ld", _i64), ("mxkt", _i32)]  # v1.7.0


def _tmap(state):
    key = (state.data_ptr(), state.numel(), state.device.index)
    t = _TMAPS.get(key)
    if t is not None:
        return t
    if torch.cuda.is_current_stream_capturing():
        return None
    from cuda.bindings import driver as cu
    rows = state.numel() // 128
    rest = (cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
            cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B, cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    tm = _chk(cu.cuTensorMapEncodeTiled(cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, state.data_ptr(),
                                        [cu.cuuint64_t(128), cu.cuuint64_t(rows)], [cu.cuuint64_t(512)], [cu.cuuint32_t(32), cu.cuuint32_t(128)],
                                        [cu.cuuint32_t(1), cu.cuuint32_t(1)], *rest))
    raw = np.array([int(x) for x in tm.opaque], dtype=np.uint64).tobytes()
    dt = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(state.device)
    _TMAPS[key] = (dt, rows)
    return _TMAPS[key]


def _icwmap(ic_q, qd):  # v1.6: icw as 5D (qdim, 3 vec at +qdim, 3 taps, T, rows) BF16; box (128, 3, 3, 1, 1); no swizzle
    key = (ic_q.data_ptr(), tuple(ic_q.shape), tuple(ic_q.stride()), ic_q.device.index)
    t = _ICWMAPS.get(key)
    if t is not None:
        return t
    if torch.cuda.is_current_stream_capturing():
        return None
    from cuda.bindings import driver as cu
    rows, tt = ic_q.shape[0], ic_q.shape[1]
    rest = (cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
            cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE, cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    tm = _chk(cu.cuTensorMapEncodeTiled(cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 5, ic_q.data_ptr(),
                                        [cu.cuuint64_t(qd), cu.cuuint64_t(3), cu.cuuint64_t(3), cu.cuuint64_t(tt), cu.cuuint64_t(rows)],
                                        [cu.cuuint64_t(qd * 2), cu.cuuint64_t(ic_q.stride(3) * 2), cu.cuuint64_t(ic_q.stride(1) * 2), cu.cuuint64_t(ic_q.stride(0) * 2)],
                                        [cu.cuuint32_t(128), cu.cuuint32_t(3), cu.cuuint32_t(3), cu.cuuint32_t(1), cu.cuuint32_t(1)], [cu.cuuint32_t(1)] * 5, *rest))
    raw = np.array([int(x) for x in tm.opaque], dtype=np.uint64).tobytes()
    _ICWMAPS[key] = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(ic_q.device)
    return _ICWMAPS[key]


def _btmaps(x_q, g, cs_q, w_q, dt_bias, qd):
    """v1.6.6 BST-T: the 4 maps of the BST-T entries' second parameter (const __grid_constant__ BtMaps), as one 512 B host buffer.
    Host-only encode (no device copy), so it is safe inside graph capture; the launch copies the bytes into the kernel parameter. None = not mappable."""
    key = (x_q.data_ptr(), x_q.shape[1], x_q.stride(1), g.data_ptr(), g.shape[1], g.stride(1), cs_q.data_ptr(), cs_q.shape[0], cs_q.stride(0),
           cs_q.stride(2), w_q.data_ptr(), dt_bias.data_ptr(), qd)
    t = _BTMAPS.get(key)
    if t is not None:
        return t
    ok = [x_q.data_ptr() % 16 == 0, x_q.stride(1) % 8 == 0, g.data_ptr() % 16 == 0, g.stride(1) % 8 == 0, cs_q.data_ptr() % 16 == 0,
          cs_q.stride(0) % 8 == 0, cs_q.stride(2) % 8 == 0, w_q.data_ptr() % 16 == 0, dt_bias.data_ptr() % 16 == 0, qd % 128 == 0]
    if not all(ok):
        _say(("btmaps", ok.index(False)), "K31HT_KDA_FVR BSTT map layout check %d failed pid=%d", ok.index(False), os.getpid())
        return None
    try:
        from cuda.bindings import driver as cu
        rest = (cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
                cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE, cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
        bf, f32 = cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32

        def enc(dt, ptr, dims, strides, box):
            return _chk(cu.cuTensorMapEncodeTiled(dt, len(dims), ptr, [cu.cuuint64_t(int(v)) for v in dims], [cu.cuuint64_t(int(v)) for v in strides],
                                                  [cu.cuuint32_t(int(v)) for v in box], [cu.cuuint32_t(1)] * len(dims), *rest))

        maps = (enc(bf, x_q.data_ptr(), (qd, 3, x_q.shape[1]), (qd * 2, x_q.stride(1) * 2), (128, 3, _T)),  # mqkv tokens -> [pos 3..8][vec][128]
                enc(bf, cs_q.data_ptr(), (qd, 3, 3, cs_q.shape[0]), (qd * 2, cs_q.stride(2) * 2, cs_q.stride(0) * 2), (128, 3, 3, 1)),  # conv taps
                enc(bf, g.data_ptr(), (qd, g.shape[1]), (g.stride(1) * 2,), (128, _T)),  # ga rows -> [t][128]
                enc(f32, w_q.data_ptr(), (256, qd // 64, 3), (1024, qd * 16), (256, 2, 3)))  # conv weights (VC5) -> [vec][128 ch x 4 taps]
    except Exception as ex:  # noqa: BLE001
        _say(("btmaps", "enc"), "K31HT_KDA_FVR BSTT map encode failed pid=%d %s", os.getpid(), repr(ex)[:200])
        return None
    buf = (ctypes.c_uint64 * 64)()
    for i, tm in enumerate(maps):
        for k, v in enumerate(tm.opaque):
            buf[16 * i + k] = int(v)
    if len(_BTMAPS) >= 512:
        _BTMAPS.clear()
    _BTMAPS[key] = buf
    return buf


def fvr_try(*, x_q, x_k, x_v, w_q, w_k, w_v, cs_q, cs_k, cs_v, g, beta, A_log, dt_bias, recurrent_state, intermediate_ssm, intermediate_state_indices,
            intermediate_conv_q, intermediate_conv_k, intermediate_conv_v, ssm_state_indices, cu_seqlens, lower_bound, scale=None,
            replayssm_rawv=None, replayssm_rawk=None, replayssm_g=None, replayssm_beta=None, onorm_gate=None, onorm_weight=None, onorm_eps=None,
            replayssm_pending=None, fold_opt=0, mxo_out=None):
    """Same keyword contract as fused_kda_decode_mtp_dspark. Returns o [1, T_tot, H, 128] BF16, or None (decline: the caller runs his kernel)."""
    if not enabled():
        return None
    dev = x_q.device
    _md = "cap" if torch.cuda.is_current_stream_capturing() else "eager"  # v1.6.2 counters
    N = cu_seqlens.numel() - 1
    cc = torch.cuda.get_device_capability(dev)
    if cc != (10, 7):
        return _decline("cc %d.%d" % cc, _md, N)
    if replayssm_pending is not None:
        return _decline("pending fold", _md, N)
    if fold_opt:  # K24 kwarg (his fold options): only with a pending fold
        return _decline("fold_opt", _md, N)
    if any(r is None for r in (replayssm_rawv, replayssm_rawk, replayssm_g, replayssm_beta)):
        return _decline("no rings", _md, N)
    if onorm_gate is None or onorm_weight is None or onorm_eps is None:
        return _decline("no fused onorm", _md, N)
    TT, H = x_q.shape[1], x_q.shape[2]
    if N <= 0 or TT != N * _T or H > 32 or x_q.shape[3] != 128:
        return _decline("shape T_tot=%d N=%d H=%d" % (TT, N, H), _md, N)
    qd = H * 128
    e2 = 2  # BF16 bytes
    lay = [
        x_q.dtype == torch.bfloat16 and x_q.stride(3) == 1 and x_q.stride(2) == 128,
        x_k.data_ptr() - x_q.data_ptr() == qd * e2 and x_v.data_ptr() - x_q.data_ptr() == 2 * qd * e2,
        x_k.stride(1) == x_q.stride(1) and x_v.stride(1) == x_q.stride(1),
        g.dtype == torch.bfloat16 and g.stride(3) == 1 and g.stride(2) == 128,
        beta.dtype == torch.bfloat16 and beta.stride(2) == 1,
        onorm_gate.dtype == torch.bfloat16 and onorm_gate.stride(3) == 1 and onorm_gate.stride(2) == 128,
        onorm_weight.dtype == torch.float32 and onorm_weight.is_contiguous() and onorm_weight.numel() == 128,
        cs_q.dtype == torch.bfloat16 and cs_q.stride(1) == 1 and cs_q.shape[2] == 3,
        cs_k.data_ptr() - cs_q.data_ptr() == qd * e2 and cs_v.data_ptr() - cs_q.data_ptr() == 2 * qd * e2,
        intermediate_conv_q.dtype == torch.bfloat16 and intermediate_conv_q.stride(2) == 1 and intermediate_conv_q.shape[3] == 3,
        intermediate_conv_k.data_ptr() - intermediate_conv_q.data_ptr() == qd * e2,
        intermediate_conv_v.data_ptr() - intermediate_conv_q.data_ptr() == 2 * qd * e2,
        w_q.dtype == torch.float32 and w_q.is_contiguous() and w_q.shape[1] == 4,
        w_k.data_ptr() - w_q.data_ptr() == qd * 4 * 4 and w_v.data_ptr() - w_q.data_ptr() == 2 * qd * 4 * 4,
        A_log.dtype == torch.float32 and A_log.is_contiguous() and A_log.numel() == H,
        dt_bias.dtype == torch.float32 and dt_bias.is_contiguous() and dt_bias.numel() == qd,
        recurrent_state.dtype == torch.float32 and recurrent_state.is_contiguous() and tuple(recurrent_state.shape[1:]) == (H, 128, 128),
        replayssm_rawv.dtype == torch.bfloat16 and replayssm_rawk.dtype == torch.bfloat16 and replayssm_g.dtype == torch.float32,
        replayssm_beta.dtype == torch.float32,
        tuple(replayssm_rawv.stride()[1:]) == (replayssm_rawv.shape[2] * 128, 128, 1) and replayssm_rawk.stride() == replayssm_rawv.stride(),
        replayssm_g.stride() == replayssm_rawv.stride() and tuple(replayssm_beta.stride()[1:]) == (replayssm_beta.shape[2], 1),
        replayssm_rawv.shape[2] >= _T,
        ssm_state_indices.dtype == torch.int32 and cu_seqlens.dtype == torch.int32,
        intermediate_conv_q.data_ptr() % 16 == 0 and all(s_ % 8 == 0 for s_ in (intermediate_conv_q.stride(0), intermediate_conv_q.stride(1), intermediate_conv_q.stride(3))),
        intermediate_conv_q.stride(3) >= 3 * qd,  # v1.6: the 3 vectors of a tap stay inside its row (the map's vec dim steps by qdim)
        intermediate_conv_q.shape[1] >= _T,  # v1.6.1 F1(a): the map's T extent covers every store (else the TMA clips them silently)
        intermediate_conv_q.stride(1) >= 3 * intermediate_conv_q.stride(3)
        and intermediate_conv_q.stride(0) >= intermediate_conv_q.shape[1] * intermediate_conv_q.stride(1),  # v1.6.1 F1(b): disjoint boxes (no WAW)
    ]
    if not all(lay):
        return _decline("layout check %d" % lay.index(False), _md, N)
    _g = min(N * H, torch.cuda.get_device_properties(dev).multi_processor_count)
    if -(-(N * H) // _g) > _MAXLOC:  # v1.3: fail closed (the kernel would return without writing o)
        return _decline("items a CTA %d > %d" % (-(-(N * H) // _g), _MAXLOC), _md, N)
    fn = _load()
    if fn is None:
        return _decline("load", _md, N)  # v1.6.2: counted (the WARNING line from _load names the cause once)
    if _ST.get("fn_lo") is not None:  # v1.6.12 row gate (word 11): word 9's entry below the floor of this H, and at every N for an unlisted H
        lo = _rowgate_low(N, H)
        if lo:
            fn = _ST["fn_lo"]
        _say(("rowgate", H, N), "K31HT_KDA_FVR ROWGATE pid=%d N=%d entry=%s H=%d", os.getpid(), N, (_ST["entry_lo"] if lo else _ST["entry"]).decode(), H)
    cur = _ST["entry_lo"] if (_ST.get("fn_lo") is not None and fn is _ST["fn_lo"]) else _ST["entry"]  # v1.7.0: the entry this call runs
    mxe = None
    if mxo_out is not None and _ST.get("mx"):
        mxe = _ST["mx"].get(cur)
        if mxe is None:
            _say(("mxo_entry", cur), "K31HT_KDA_FVR MXO DECLINED pid=%d reason=no twin for %s", os.getpid(), cur.decode())
        else:
            fn = mxe[0]
    tm = _tmap(recurrent_state)
    if tm is None:
        return _decline("state pool first seen inside graph capture", _md, N)
    im = _icwmap(intermediate_conv_q, qd)
    if im is None:
        return _decline("icw first seen inside graph capture", _md, N)
    mb = None
    if (_ST.get("entry") or b"").startswith(b"fvr_t6_s2_bstt"):  # v1.6.6 BST-T: the maps are the entry's second parameter
        mb = _btmaps(x_q, g, cs_q, w_q, dt_bias, qd)
        if mb is None:
            return _decline("bstt map layout", _md, N)
    from cuda.bindings import driver as cu
    scratch = intermediate_state_indices if intermediate_state_indices.dtype == torch.int32 else intermediate_state_indices.to(torch.int32)
    out = torch.empty((1, TT, H, 128), device=dev, dtype=torch.bfloat16)
    a = _FvrArgs()
    a.tmap, a.npage_rows = tm[0].data_ptr(), tm[1]
    a.slots, a.scratch, a.cu = ssm_state_indices.data_ptr(), scratch.data_ptr(), cu_seqlens.data_ptr()
    a.mqkv, a.mqkv_ld = x_q.data_ptr(), x_q.stride(1)
    a.ga, a.ga_ld = g.data_ptr(), g.stride(1)
    a.bb, a.bb_ld = beta.data_ptr(), beta.stride(1)
    a.og, a.og_ld = onorm_gate.data_ptr(), onorm_gate.stride(1)
    a.conv, a.conv_slot, a.conv_tap = cs_q.data_ptr(), cs_q.stride(0), cs_q.stride(2)
    a.convw, a.alog, a.dtb, a.onw = w_q.data_ptr(), A_log.data_ptr(), dt_bias.data_ptr(), onorm_weight.data_ptr()
    a.icw, a.icw_row, a.icw_t, a.icw_tap = intermediate_conv_q.data_ptr(), intermediate_conv_q.stride(0), intermediate_conv_q.stride(1), intermediate_conv_q.stride(3)
    a.rawv, a.rawk, a.rg, a.rbeta = replayssm_rawv.data_ptr(), replayssm_rawk.data_ptr(), replayssm_g.data_ptr(), replayssm_beta.data_ptr()
    a.ring_slot, a.beta_slot, a.L = replayssm_rawv.stride(0), replayssm_beta.stride(0), replayssm_rawv.shape[2]
    a.out = out.data_ptr()
    a.qdim, a.H, a.N = qd, H, N
    a.scale = float(scale if scale is not None else 128 ** -0.5)
    a.lb, a.eps = float(lower_bound), float(onorm_eps)
    a.stamp = _STAMP["ptr"]
    a.icwmap = im.data_ptr()
    mq = msf = None
    if mxe is not None:  # v1.7.0: q [T_tot, H*128] E4M3 and sf 1-D pad128(T_tot) x pad4(H*4) (128x4 swizzled, as flashinfer_mxfp8_quantize)
        kt = (qd // 32 + 3) // 4
        mq = torch.empty((TT, qd), device=dev, dtype=torch.float8_e4m3fn)
        msf = torch.empty((((TT + 127) // 128) * 128 * kt * 4,), device=dev, dtype=torch.uint8)
        a.mxq, a.mxsf, a.mxq_ld, a.mxkt = mq.data_ptr(), msf.data_ptr(), qd, kt
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = min(N * H, sms), 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = _NT, 1, 1
    cfg.sharedMemBytes = _SMEM
    cfg.hStream = cu.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    cfg.numAttrs = 0
    pp = (ctypes.c_void_p * 1)(ctypes.addressof(a)) if mb is None else (ctypes.c_void_p * 2)(ctypes.addressof(a), ctypes.addressof(mb))  # v1.6.6
    _chk(cu.cuLaunchKernelEx(cfg, fn, ctypes.addressof(pp), 0))  # kernel params are copied at launch (and at graph capture)
    _ST["calls"] += 1
    _count("eng", _md, N)
    if mxe is not None:
        mxo_out["q"], mxo_out["sf"] = mq, msf
        if _ST.get("mx_nb"):  # v1.7.4: the BF16 o is not written; the caller must consume q / sf
            mxo_out["nobf16"] = True
        _say(("mxo_eng", H, N), "K31HT_KDA_FVR MXO ENGAGED pid=%d H=%d N=%d entry=%s", os.getpid(), H, N, mxe[1].decode())
    _say(("engaged", H, N), "K31HT_KDA_FVR ENGAGED pid=%d dev=%s cc=%d.%d H=%d N=%d T=%d capturing=%s calls=%d", os.getpid(), torch.cuda.get_device_name(dev),
         cc[0], cc[1], H, N, _T, torch.cuda.is_current_stream_capturing(), _ST["calls"])
    c = _ST["calls"]
    if c in (1, 10, 100, 1000) or c % 10000 == 0:
        logger.info("K31HT_KDA_FVR stats pid=%d calls=%d", os.getpid(), c)
    return out
