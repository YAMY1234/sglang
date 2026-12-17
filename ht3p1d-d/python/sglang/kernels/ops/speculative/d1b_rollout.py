"""dv2 d1b: the v2 Domino corrector rollout as ONE persistent cluster kernel (d1b_rollout.cu), for the CorrectorDraftSampler.

Drop-in for ``TransformerCorrector.propose`` on the served shapes (2 blocks, width 256, 4 heads x 64, window 256, candidate pool 2048,
up to 8 slots, no uncorrected prefix slots, pooled candidates). Anything else is declined at construction (``D1bDecline``), from
process-uniform inputs only (config + shapes), so every rank takes the same path. The kernel source is built once per source md5 with
nvcc into ``SGLANG_DV2_D1B_CACHE`` (each rank builds its own temporary and renames it into place) and loaded with ctypes; the launch is
CUDA-graph capturable (all buffers are owned here or are the sampler's graph-static inputs).

Sync (REVIEW_D1B.md, REVIEW_SPARSE.md): the source's default build is the SPARSE form (one split hardware cluster barrier every 4
exchanges, every destination reused >= 7 exchanges later; its schedule check -DD1B_SCHEDCHK reads 0 on these bytes and flags the
period-5 / dropped-pair twins); the module refuses any build that does not report a compliant X-WAR form. Its mbarrier waits trap after
20 s (C5); the hardware cluster-barrier waits have no deadline (REVIEW_SPARSE S5: rig use only until the mbarrier release form). 'static bool init' in d1b_launch is per process: one device per process (C7 note).
Numerics (campaign rule 7): BF16 products with FP32 accumulation (tensor-core MMA for qkv / gate-up, FMA elsewhere), FP32 norm
statistics, FP32 head and draw, the same rounding points as the reference rollout; sums are reordered (reorder class): gated by the d1b
PREREG (E1 FP64 reference, mutants) on the rig. Sampling: one exponential race a slot, as ``_draw`` (fresh Exp(1) noise a slot).
Lane dv2, 11-22; VR200 internal.
"""

import ctypes
import hashlib
import weakref
import logging
import os
import shutil
import subprocess
import tempfile

import torch

logger = logging.getLogger(__name__)

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "d1b_rollout.cu")
WIDTH, HEADS, HEAD_DIM, WINDOW, POOL, MAX_SLOTS, NBLK = 256, 4, 64, 256, 2048, 8, 2
# dv2 ANCSTRIDE v0.1 (DV2R335.6, 12-06, Claude Code; default off; RIG ONLY until its unit and in-situ smoke pass). SGLANG_DV2_ANCSTRIDE=1:
# the served d1b library (_lib(); not S0X or other libraries) is built with -DD1B_ANC_STRIDE=8 and reads each row's anchor id in place
# from the block-major input-ids view (input_ids.view(bs, 8)[:, 0], stride 8), so propose() drops the one-CTA anchors.contiguous()
# copy; anchors in any other layout are first written into the module's stride-8 buffer (one copy, as before). Same values read.
_ANCSTRIDE = os.environ.get("SGLANG_DV2_ANCSTRIDE", "0") == "1"
ANC_STRIDE = 8
ANCSTRIDE_STATS = {"direct": 0, "copied": 0}


def dv2_build_words() -> list:
    """V2PORT v0.27c (RIG ONLY): compile-time forms chosen by process env (the same launch env on every rank, so rank-uniform):
    SGLANG_DV2_D1B_MB=1 -> -DD1B_SPARSE_MB -DD1B_MB_PRE -DD1B_MB_SR (REVIEW_SPARSE S5 form; its 12b: REVIEW_BRIEF_S5.md), SGLANG_DV2_D1B_PDL=1 -> -DD1B_PDL
    (programmatic dependent launch of the rollout). Shared by d1b and d1m."""
    flags = []
    if os.environ.get("SGLANG_DV2_D1B_MB", "0") == "1":  # v0.27f: PRE placement + PTX's restricted release (fence.release.sync_restrict::
        flags += ["-DD1B_SPARSE_MB", "-DD1B_MB_PRE", "-DD1B_MB_SR"]  # shared::cta.cluster + relaxed arrive): -7.1..-7.4 us a K7 B1 call vs SPARSE (DV2-1123-d1s5c)
    if os.environ.get("SGLANG_DV2_D1B_PDL", "0") == "1":
        flags.append("-DD1B_PDL")
    if os.environ.get("SGLANG_DV2_D1B_PCOUNT", "0") == "1":  # v0.34 (RIG ONLY, DESIGN_D1 s42): count slots whose pick equals the pick over
        flags.append("-DD1B_PCOUNT")  # the uncorrected scores (the Jacobi rollout's predictor) into prof[b, 1, 0..3]; d1b only (d1m ignores it)
        if os.environ.get("SGLANG_TEST_DV2_PCOUNT_MUT", "0") == "1":  # TEST ONLY: the planted counting mutant (its unit must FAIL on it)
            flags.append("-DMUT_PCOUNT")
    _we = os.environ.get("SGLANG_DV2_WE", "0")  # v0.52 (RIG ONLY, DESIGN_D1 s65): weight slices issued before the preceding exchange
    if _we != "0":
        if not _we.isdigit() or not 0 < int(_we) < 16:
            raise ValueError(f"SGLANG_DV2_WE={_we!r}: a mask 1-15 (1 self_out, 2 cross_q, 4 cross_out, 8 down)")
        flags.append(f"-DD1B_WE={int(_we)}")
        if os.environ.get("SGLANG_TEST_DV2_WE_MUT", "0") == "1":  # TEST ONLY: early loads read the next warp's columns (unit must FAIL)
            flags.append("-DMUT_WE")
    if os.environ.get("SGLANG_DV2_KC", "0") == "1":  # v0.51 (RIG ONLY, DESIGN_D1 s62): history attention over the live key rows only
        flags.append("-DD1B_KC")  # (d1b, and d1j's J2b IL path)
        if os.environ.get("SGLANG_TEST_DV2_KC_MUT", "0") == "1":  # TEST ONLY: N one size too small (its unit must FAIL on it)
            flags.append("-DMUT_KC")
    _osm = os.environ.get("SGLANG_TEST_DV2_D1B_OSM", "0")  # v0.46 / v0.47 TEST ONLY (DESIGN_D1 s55 / s56, probes osm1 / osm2): 1 = oversized
    if _osm in ("1", "2"):  # SMEM mode + an unused pad; 2 = the pad alone in the normal mode (moves the SMEM / L1 carveout)
        flags += (["-DD1B_OSM"] if _osm == "1" else []) + ["-DD1B_OSM_PAD=%d" % int(os.environ.get("SGLANG_TEST_DV2_D1B_OSM_PAD", "0"))]
    if os.environ.get("SGLANG_DV2_TOGGLE", "0") == "1":  # v0.53 (RIG ONLY, DESIGN_D1 s66 / s67): the in-run toggle gate (d1b + d1j;
        flags.append("-DD1B_GATE")  # d1m / d1o / d1h carry no gate code and ignore the word)
        if os.environ.get("SGLANG_TEST_DV2_GATE_MUT", "0") == "1":  # TEST ONLY: the ticker takes the next round's form (unit must FAIL)
            flags.append("-DMUT_GATE")
    if os.environ.get("SGLANG_TEST_DV2_STAMPS", "0") == "1":  # v0.49 TEST ONLY (DESIGN_D1 s59, kit j2ph): phase stamps (clock64 a
        flags.append("-DDV2_STAMPS")  # phase category on thread 0 of CTAs 0 / 12 of request 0, into prof past B * 24; d1b and d1j)
    return flags


def dv2_nt_words() -> list:
    """dv2 DV2R313.3 NOTRAIL (RIG ONLY until the LEAD's reviewer + skeptic review; DESIGN_ROLLX_1205 s13): SGLANG_DV2_D1B_NOTRAIL=1 ->
    -DD1B_NOTRAIL, the d1b library only (not part of dv2_build_words, so no other tier's library sees it); it needs the served MB form.
    Word unset: no flag (the kernel is D1BLV's, SASS-equal)."""
    # dv2 DV2R313.3 X3G: SGLANG_DV2_D1B_X3G=1 -> -DD1B_X3G (cross_q pushed to the head group only; DESIGN_ROLLX_1205 s14), same rules.
    out = []
    for word, flag in (("SGLANG_DV2_D1B_NOTRAIL", "-DD1B_NOTRAIL"), ("SGLANG_DV2_D1B_X3G", "-DD1B_X3G")):
        if os.environ.get(word, "0") == "1":
            if os.environ.get("SGLANG_DV2_D1B_MB", "0") != "1":
                raise D1bDecline(f"{word}=1 needs SGLANG_DV2_D1B_MB=1 (the D1BLV SPARSE_MB form)")
            out.append(flag)
    # dv2 DV2R313.5 WE, d1b only: SGLANG_DV2_D1B_WE=<mask 1-15> -> -DD1B_WE=<mask> (V2PORT v0.52 weights early: 1 self_out, 2 cross_q,
    # 4 cross_out, 8 down weight slices issued before the exchange in front of them; kits ntxph / wex). The rig word SGLANG_DV2_WE puts
    # the same define into dv2_build_words(), which the d1t and s0x libraries also read; this word reaches the d1b library only.
    _we = os.environ.get("SGLANG_DV2_D1B_WE", "0")
    if _we != "0":
        if not _we.isdigit() or not 0 < int(_we) < 16:
            raise ValueError(f"SGLANG_DV2_D1B_WE={_we!r}: a mask 1-15 (1 self_out, 2 cross_q, 4 cross_out, 8 down)")
        if os.environ.get("SGLANG_DV2_WE", "0") != "0":
            raise ValueError("SGLANG_DV2_D1B_WE and the rig word SGLANG_DV2_WE are both set; use one")
        if os.environ.get("SGLANG_DV2_D1B_MB", "0") != "1":
            raise D1bDecline("SGLANG_DV2_D1B_WE needs SGLANG_DV2_D1B_MB=1 (the D1BLV SPARSE_MB form)")
        out.append(f"-DD1B_WE={int(_we)}")
        if os.environ.get("SGLANG_TEST_DV2_WE_MUT", "0") == "1":  # TEST ONLY: the MUT_WE plant (early loads read the next warp's
            out.append("-DMUT_WE")  # columns; its unit must FAIL); the loader refuses a dv2_we() >= 16 build without this env
    # dv2 DV2R313.5 MWE, d1b only: SGLANG_DV2_D1B_MWE=<mask 1-7> -> -DD1B_MWE=<mask> (MMA weight tiles issued before the norm in front
    # of them: 1 qkv, 2 gate_up before the MLP norm, 4 gate_up before the cross_out exchange; make_mwe.py).
    _mwe = os.environ.get("SGLANG_DV2_D1B_MWE", "0")
    if _mwe != "0":
        if not _mwe.isdigit() or not 0 < int(_mwe) < 8:
            raise ValueError(f"SGLANG_DV2_D1B_MWE={_mwe!r}: a mask 1-7 (1 qkv, 2 gate_up before its norm, 4 gate_up before its exchange)")
        if os.environ.get("SGLANG_DV2_D1B_MB", "0") != "1":
            raise D1bDecline("SGLANG_DV2_D1B_MWE needs SGLANG_DV2_D1B_MB=1 (the D1BLV SPARSE_MB form)")
        out.append(f"-DD1B_MWE={int(_mwe)}")
        if os.environ.get("SGLANG_TEST_DV2_MWE_MUT", "0") == "1":  # TEST ONLY: the MUT_MWE plant (its unit must FAIL)
            out.append("-DMUT_MWE")
    # dv2 DV2R313.7 HPV, d1b only: SGLANG_DV2_D1B_HPV=<1|2> -> -DD1B_HPV=<form> (history keys / values as bf16x2 pairs: 1 lane-private
    # words a warp, no own-slot select, +16 KB SMEM; 2 the stream-0 copy as pairs; make_hpv.py).
    _hpv = os.environ.get("SGLANG_DV2_D1B_HPV", "0")
    if _hpv != "0":
        if _hpv not in ("1", "2"):
            raise ValueError(f"SGLANG_DV2_D1B_HPV={_hpv!r}: 1 (PRIV) or 2 (PAIR)")
        if os.environ.get("SGLANG_DV2_D1B_MB", "0") != "1":
            raise D1bDecline("SGLANG_DV2_D1B_HPV needs SGLANG_DV2_D1B_MB=1 (the D1BLV SPARSE_MB form)")
        if os.environ.get("SGLANG_DV2_KC", "0") == "1":
            raise ValueError("SGLANG_DV2_D1B_HPV and the rig word SGLANG_DV2_KC are both set; HPV is the SMAX form")
        out.append(f"-DD1B_HPV={int(_hpv)}")
        if os.environ.get("SGLANG_TEST_DV2_HPV_MUT", "0") == "1":  # TEST ONLY: the MUT_HPV plant (its unit must FAIL)
            out.append("-DMUT_HPV")
    return out


def dv2_lib_line(name: str, lib, flags: list) -> None:
    """The build's path-proof line (one a process and library): flags, X-WAR form, PDL."""
    pdl = int(lib.d1b_pdl()) if hasattr(lib, "d1b_pdl") else -1
    rank = torch.distributed.get_rank() if torch.distributed.is_available() and torch.distributed.is_initialized() else -1
    logger.info("DV2 ROLLOUT LIB rank=%d %s flags=[%s] xwar_form=%d pdl=%d", rank, name, " ".join(flags), int(lib.d1b_xwar_form()), pdl)


_GATE_OWNER = {}  # V2PORT v0.56 (REVIEW_GATE D2): dlopen handle of a bound gate library -> weakref of the instance that bound it


class D1bDecline(RuntimeError):
    """The served corrector does not match the kernel's shapes (or the device / toolchain cannot build it)."""


_P = ctypes.c_void_p


class _Params(ctypes.Structure):  # layout of struct Params in d1b_rollout.cu
    _fields_ = [("tok_table", _P), ("anchors", _P), ("pre", _P), ("unary", _P), ("cand", _P), ("ep2", _P), ("ctx", _P),
                ("valid", _P), ("ccos", _P), ("csin", _P),
                ("norm_self", _P * 2), ("norm_cross", _P * 2), ("norm_mlp", _P * 2), ("qkv_t", _P * 2), ("self_out_t", _P * 2),
                ("cross_q_t", _P * 2), ("cross_out_t", _P * 2), ("gate_up_t", _P * 2), ("down_t", _P * 2),
                ("norm_out", _P), ("state_t", _P), ("eps_blk", ctypes.c_float), ("eps_out", ctypes.c_float),
                ("temps", _P), ("greedy", _P), ("noise", _P), ("S", ctypes.c_int), ("abl", ctypes.c_int), ("mut", ctypes.c_int),
                ("picks", _P), ("q", _P), ("head_in", _P), ("prof", _P)]


_LIB = None


def _lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        raise D1bDecline(f"d1b needs compute capability 10.7, got {torch.cuda.get_device_capability() if torch.cuda.is_available() else None}")
    src = open(_SRC, "rb").read()
    flags = dv2_build_words() + dv2_nt_words() + (["-DD1B_ANC_STRIDE=%d" % ANC_STRIDE] if _ANCSTRIDE else [])  # ANCSTRIDE v0.1; v0.27c: empty -> the v0.26 tag and build; dv2 DV2R313.3: + the NOTRAIL word
    tag = hashlib.md5(src + " ".join(flags).encode()).hexdigest()[:12]
    cache = os.environ.get("SGLANG_DV2_D1B_CACHE", os.path.join(tempfile.gettempdir(), "sglang_dv2_d1b"))
    os.makedirs(cache, exist_ok=True)
    so = os.path.join(cache, f"libd1b_{tag}_sm107a.so")
    if not os.path.exists(so):
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=cache)
        os.close(fd)
        cmd = [nvcc, "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", "-gencode", "arch=compute_107a,code=sm_107a", *flags, "-o", tmp, _SRC]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise D1bDecline("d1b build failed: " + r.stderr[-2000:])
        os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    lib.d1b_launch.argtypes = [ctypes.POINTER(_Params), ctypes.c_int, ctypes.c_void_p]
    lib.d1b_launch.restype = ctypes.c_int
    if int(lib.d1b_layout()) != 5:
        raise D1bDecline(f"d1b layout {int(lib.d1b_layout())} != 5 (MMA build expected)")
    # REVIEW_D1B C4: only a build whose cross-CTA exchange reuse is ordered by the PTX letter may serve (1 WARCB, 2 FOLD, 3 SPARSE,
    # 4 SPARSE_MB; >= 16 = an UNSOUND control, a planted mutant or a test-only build (REVIEW_D1M N2); 0 = no ordering of its own).
    lib.d1b_xwar_form.restype = ctypes.c_int
    form = int(lib.d1b_xwar_form()) if hasattr(lib, "d1b_xwar_form") else -1
    want = (5,) if os.environ.get("SGLANG_DV2_D1B_MB", "0") == "1" else (1, 2, 3)  # v0.27g: REVIEW_S5 / S5SR C1
    if form not in want:
        raise D1bDecline(f"d1b build X-WAR form {form} not in {want} (REVIEW_D1B C4; REVIEW_S5SR C1)")
    for _probe in ("d1b_schedchk", "d1b_jitter"):  # REVIEW_D1M N2: test-only builds never serve
        if hasattr(lib, _probe):
            getattr(lib, _probe).restype = ctypes.c_int
            if int(getattr(lib, _probe)()) != 0:
                raise D1bDecline(f"{_probe}() != 0: a test-only build (REVIEW_D1M N2)")
    if hasattr(lib, "d1b_osm"):  # v0.46: an oversized-mode / padded build is TEST ONLY (probe osm1); it never loads without its test env
        lib.d1b_osm.restype = ctypes.c_int
        if (int(lib.d1b_osm()) != 0 or int(lib.d1b_dyn_smem_bytes()) != int(lib.d1b_smem_bytes())) and \
                os.environ.get("SGLANG_TEST_DV2_D1B_OSM", "0") not in ("1", "2"):
            raise D1bDecline("an oversized-mode or padded d1b build without SGLANG_TEST_DV2_D1B_OSM: a test-only build")
    if hasattr(lib, "dv2_stamps"):  # v0.49: a stamped build is TEST ONLY (kit j2ph); it never loads without its test env
        lib.dv2_stamps.restype = ctypes.c_int
        if int(lib.dv2_stamps()) != 0 and os.environ.get("SGLANG_TEST_DV2_STAMPS", "0") != "1":
            raise D1bDecline("a stamped d1b build without SGLANG_TEST_DV2_STAMPS: a test-only build")
    if hasattr(lib, "dv2_nt"):  # dv2 DV2R313.3: the build must match the NOTRAIL word; TEST ONLY bits (>= 2) never load without their env
        lib.dv2_nt.restype = ctypes.c_int
        _nt = int(lib.dv2_nt())
        if (_nt & 1) != (1 if "-DD1B_NOTRAIL" in flags else 0) or ((_nt >> 5) & 1) != (1 if "-DD1B_X3G" in flags else 0):
            raise D1bDecline(f"d1b dv2_nt() {_nt} does not match the NOTRAIL / X3G words (flags {flags})")
        if (_nt & ~33) != 0 and os.environ.get("SGLANG_TEST_DV2_NT_MUT", "0") != "1":
            raise D1bDecline("a NOTRAIL test build (jitter / plant) without SGLANG_TEST_DV2_NT_MUT: a test-only build")
    if hasattr(lib, "dv2_kc"):  # v0.51: 2 = the TEST ONLY MUT_KC plant; it never loads without its test env
        lib.dv2_kc.restype = ctypes.c_int
        if int(lib.dv2_kc()) == 2 and os.environ.get("SGLANG_TEST_DV2_KC_MUT", "0") != "1":
            raise D1bDecline("a MUT_KC d1b build without SGLANG_TEST_DV2_KC_MUT: a test-only build")
    if hasattr(lib, "dv2_we"):  # v0.52: >= 16 = the TEST ONLY MUT_WE plant; it never loads without its test env
        lib.dv2_we.restype = ctypes.c_int
        if int(lib.dv2_we()) >= 16 and os.environ.get("SGLANG_TEST_DV2_WE_MUT", "0") != "1":
            raise D1bDecline("a MUT_WE d1b build without SGLANG_TEST_DV2_WE_MUT: a test-only build")
        _wem = [int(f.split("=")[1]) for f in flags if f.startswith("-DD1B_WE=")]  # dv2 DV2R313.5: the build matches its WE define
        if (int(lib.dv2_we()) & 15) != (_wem[-1] if _wem else 0):
            raise D1bDecline(f"d1b dv2_we() {int(lib.dv2_we())} does not match the WE define (flags {flags})")
    if hasattr(lib, "dv2_mwe"):  # dv2 DV2R313.5: the build matches its MWE define; >= 16 = the TEST ONLY MUT_MWE plant
        lib.dv2_mwe.restype = ctypes.c_int
        if int(lib.dv2_mwe()) >= 16 and os.environ.get("SGLANG_TEST_DV2_MWE_MUT", "0") != "1":
            raise D1bDecline("a MUT_MWE d1b build without SGLANG_TEST_DV2_MWE_MUT: a test-only build")
        _mm = [int(f.split("=")[1]) for f in flags if f.startswith("-DD1B_MWE=")]
        if (int(lib.dv2_mwe()) & 15) != (_mm[-1] if _mm else 0):
            raise D1bDecline(f"d1b dv2_mwe() {int(lib.dv2_mwe())} does not match the MWE define (flags {flags})")
    if hasattr(lib, "dv2_hpv"):  # dv2 DV2R313.7: the build matches its HPV define; >= 16 = the TEST ONLY MUT_HPV plant
        lib.dv2_hpv.restype = ctypes.c_int
        if int(lib.dv2_hpv()) >= 16 and os.environ.get("SGLANG_TEST_DV2_HPV_MUT", "0") != "1":
            raise D1bDecline("a MUT_HPV d1b build without SGLANG_TEST_DV2_HPV_MUT: a test-only build")
        _hp = [int(f.split("=")[1]) for f in flags if f.startswith("-DD1B_HPV=")]
        if (int(lib.dv2_hpv()) & 15) != (_hp[-1] if _hp else 0):
            raise D1bDecline(f"d1b dv2_hpv() {int(lib.dv2_hpv())} does not match the HPV define (flags {flags})")
    if hasattr(lib, "d1b_gate"):  # v0.53: 3 = the TEST ONLY MUT_GATE plant; it never loads without its test env
        lib.d1b_gate.restype = ctypes.c_int
        lib.d1b_gate_set.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.d1b_gate_set.restype = ctypes.c_int
        if int(lib.d1b_gate()) == 3 and os.environ.get("SGLANG_TEST_DV2_GATE_MUT", "0") != "1":
            raise D1bDecline("a MUT_GATE d1b build without SGLANG_TEST_DV2_GATE_MUT: a test-only build")
    if hasattr(lib, "d1b_max_active_clusters"):  # REVIEW_D1B C7 (v11+ builds): the device must hold at least one 16-CTA cluster
        lib.d1b_max_active_clusters.restype = ctypes.c_int
        n = int(lib.d1b_max_active_clusters())
        if n <= 0 and not (hasattr(lib, "d1b_osm") and int(lib.d1b_osm()) != 0):  # v0.46: the osm1 probe records n and times the launch instead
            raise D1bDecline(f"d1b cluster occupancy {n} (cudaOccupancyMaxActiveClusters) <= 0 (REVIEW_D1B C7)")
    lib.dv2_anc_stride = ANC_STRIDE if _ANCSTRIDE else 1  # dv2 ANCSTRIDE v0.1: the stride this build reads anchors at
    dv2_lib_line("d1b", lib, flags)
    _LIB = lib
    return lib


def _mma_perm(w: torch.Tensor) -> torch.Tensor:
    """[..., N, K] K-contiguous -> mma.sync m16n8k16 B-fragment order (per 8-column tile, per pair of k-steps, per lane)."""
    *lead, n, k = w.shape
    nl = len(lead)
    x = w.reshape(*lead, n // 8, 8, k // 32, 2, 2, 4, 2)  # (tile, g, kpair, kstep, half, t, pair)
    x = x.permute(*range(nl), nl + 0, nl + 2, nl + 1, nl + 5, nl + 3, nl + 4, nl + 6)
    return x.contiguous().reshape(*lead, n, k)


class D1bRollout:
    """The kernel's plan (weights re-laid once) and buffers for one slot count; ``propose`` matches TransformerCorrector.propose.
    V2PORT v0.10: subclasses swap the kernel library (_lib_fn) and the plan layout (PERM_ALL: every block weight in MMA fragment order,
    the d1o kernel's layout 6); d1b itself is unchanged (layout 5: qkv / gate-up in fragment order, the rest K-contiguous)."""

    PERM_ALL = False
    NAME = "d1b"

    @staticmethod
    def _lib_fn():
        return _lib()

    def __init__(self, corrector, embed_proj, *, num_slots: int, num_unary_slots: int, candidate_pool_size: int, max_bs: int):
        blocks = corrector.blocks
        width = int(corrector.input_token.weight.shape[0])
        shape = dict(width=width, heads=int(blocks[0].heads), head_dim=int(corrector.head_dim), window=int(corrector.context_window),
                     blocks=len(blocks), slots=int(num_slots), unary=int(num_unary_slots), pool=int(candidate_pool_size),
                     emb=int(embed_proj[2].weight.shape[1]))
        want = dict(width=WIDTH, heads=HEADS, head_dim=HEAD_DIM, window=WINDOW, blocks=NBLK, unary=0, pool=POOL, emb=WIDTH)
        bad = [f"{k}={shape[k]}!={v}" for k, v in want.items() if shape[k] != v]
        if not 1 <= shape["slots"] <= MAX_SLOTS:
            bad.append(f"slots={shape['slots']}")
        if bad:
            raise D1bDecline(f"{self.NAME} shape decline: " + ", ".join(bad))
        self.lib = self._lib_fn()
        dev = corrector.input_token.weight.device
        self.S, self.max_bs, self.H = int(num_slots), int(max_bs), int(corrector.input_hidden.weight.shape[1])
        self.anc_stride = int(getattr(self.lib, "dv2_anc_stride", 1))  # dv2 ANCSTRIDE v0.1 (1: contiguous anchors, as before)
        self.anc_buf = (torch.zeros(self.max_bs * self.anc_stride, dtype=torch.int64, device=dev) if self.anc_stride != 1 else None)
        plan = corrector._rollout_plan(self.S)
        self._keep = []

        def kc(t):  # input-major plan tensor -> K-contiguous [.., cols, K]
            x = t.transpose(-1, -2).contiguous()
            self._keep.append(x)
            return x

        p = _Params()
        for j, (bp, blk) in enumerate(zip(plan.blocks, blocks)):
            for name, t in (("norm_self", blk.self_norm.weight), ("norm_cross", blk.cross_norm.weight), ("norm_mlp", blk.mlp_norm.weight)):
                self._keep.append(t)
                getattr(p, name)[j] = t.data_ptr()
            qkv = _mma_perm(kc(bp.query_key_value_t)); self._keep.append(qkv); p.qkv_t[j] = qkv.data_ptr()
            gu = _mma_perm(kc(bp.gate_up_t)); self._keep.append(gu); p.gate_up_t[j] = gu.data_ptr()
            for name, t in (("self_out_t", bp.self_out_t), ("cross_q_t", bp.cross_query_t), ("cross_out_t", bp.cross_out_t), ("down_t", bp.down_t)):
                w = kc(t)
                if self.PERM_ALL:
                    w = _mma_perm(w); self._keep.append(w)
                getattr(p, name)[j] = w.data_ptr()
        w0 = embed_proj[0].weight
        self.state_k = w0[:, self.H:].float().contiguous()                       # [256 out, 256 in] FP32
        self.wcat = torch.cat((corrector.input_hidden.weight, w0[:, : self.H]), 0).contiguous()  # [512, H] BF16
        self.ep2 = embed_proj[2].weight
        self.ccos, self.csin = plan.context_cos, plan.context_sin
        self._keep += [self.state_k, self.wcat, self.ep2, self.ccos, self.csin, corrector.output_norm.weight]
        p.norm_out = corrector.output_norm.weight.data_ptr(); p.state_t = self.state_k.data_ptr()
        p.ccos = self.ccos.data_ptr(); p.csin = self.csin.data_ptr(); p.ep2 = self.ep2.data_ptr()
        p.eps_blk = float(blocks[0].self_norm.eps); p.eps_out = float(corrector.output_norm.eps)
        p.S = self.S; p.abl = 0; p.mut = 0
        b, S = self.max_bs, self.S
        self.pre = torch.empty(b * S, 2 * WIDTH, dtype=torch.float32, device=dev)
        self.noise = torch.empty(b, S, POOL, dtype=torch.float32, device=dev)
        self.temps = torch.ones(b, dtype=torch.float32, device=dev)
        self.greedy = torch.ones(b, dtype=torch.uint8, device=dev)
        self.greedy_ones = torch.ones(b, dtype=torch.uint8, device=dev)  # v0.9: the all-greedy rows (never written after construction)
        self.valid = torch.zeros(b, WINDOW, dtype=torch.uint8, device=dev)
        self.picks = torch.empty(b, S, dtype=torch.int64, device=dev)
        self.q = torch.empty(b, S, POOL, dtype=torch.float32, device=dev)
        self.head_in = torch.empty(b, S, WIDTH, dtype=torch.float32, device=dev)
        self.prof = torch.zeros(b, 2, 12, dtype=torch.int64, device=dev)
        p.pre = self.pre.data_ptr(); p.noise = self.noise.data_ptr(); p.temps = self.temps.data_ptr(); p.greedy = self.greedy.data_ptr()
        p.valid = self.valid.data_ptr(); p.picks = self.picks.data_ptr(); p.q = self.q.data_ptr(); p.head_in = self.head_in.data_ptr()
        p.prof = self.prof.data_ptr()
        self.p = p
        self.calls = 0
        self.prepares = 0  # v0.28

    def set_gate(self, gw: torch.Tensor, form: int, tick: int) -> None:
        """dv2 V2PORT v0.53 (SGLANG_DV2_TOGGLE=1 builds; RIG ONLY, DESIGN_D1 s67): bind the shared gate words gw (int64 [8 + 4096], [2] =
        the period, the rest zero; kept alive here), this module's form (0 / 1) and tick (1 = launched second each round, advances the
        round). Call before any capture. A gate build that is never bound runs every round (g_gw == nullptr)."""
        if not hasattr(self.lib, "d1b_gate") or int(self.lib.d1b_gate()) == 0:
            raise D1bDecline(f"{self.NAME} set_gate on a build without the gate (SGLANG_DV2_TOGGLE=1)")
        if gw.dtype != torch.int64 or not gw.is_cuda or not gw.is_contiguous() or gw.numel() < 8 + 4096 or form not in (0, 1) or tick not in (0, 1):
            raise D1bDecline(f"{self.NAME} set_gate: gw int64 cuda contiguous >= 4104 words, form / tick in (0, 1)")
        rc = int(self.lib.d1b_gate_set(ctypes.c_void_p(gw.data_ptr()), int(form), int(tick)))
        if rc != 0:
            raise D1bDecline(f"{self.NAME} d1b_gate_set rc={rc}")
        self._gw, self.gate_form, self.gate_tick = gw, int(form), int(tick)
        _GATE_OWNER[self.lib._handle] = weakref.ref(self)  # v0.56 D2: g_gw is per library handle; propose() refuses other instances

    def pcount(self) -> list:
        """dv2 v0.34 (SGLANG_DV2_D1B_PCOUNT=1 builds; RIG ONLY): [slots whose pick == the uncorrected pick, slots, the same two over the
        predicted slots i < S - 1], summed over requests since construction (device counters, accumulated across graph replays). Host-syncs:
        call it only where the caller logs. [-1, -1, -1, -1] when the build does not count."""
        if not (hasattr(self.lib, "d1b_pcount") and int(self.lib.d1b_pcount()) in (1, 2)):
            return [-1, -1, -1, -1]
        return [int(x) for x in self.prof[:, 1, 0:4].sum(0).tolist()]

    @torch.no_grad()
    def prepare(self, hidden, sampling) -> None:
        """dv2 V2PORT v0.28 (SGLANG_DV2_PRE_FORK=1; RIG ONLY): propose()'s pre-rollout GEMM and Exp(1) noise draw, issued EARLY on the
        caller's current stream (the sampler runs this on a side branch beside the candidate pool, which these two do not read, and joins
        it before propose(prepared=True), which then skips them). The same kernels on the same inputs: bitwise. With CUDA-graph RNG the
        draw keeps its offset as long as no other draw of the graph moves between the two call sites (none does: the pool draws nothing)."""
        bs, S, H = hidden.shape
        if S != self.S or bs > self.max_bs:
            raise D1bDecline(f"{self.NAME} prepare outside its plan: S={S} bs={bs}")
        torch.mm(hidden.reshape(bs * S, H), self.wcat.T, out_dtype=torch.float32, out=self.pre[: bs * S])
        if sampling is not None:
            self.noise[:bs].exponential_()
        self.prepares += 1

    @torch.no_grad()
    def propose(self, *, hidden, anchors, context_kv, context_mask, token_inputs, embed_proj, unary_picks, unary_scores,
                candidate_ids=None, sampling=None, out_picks=None, out_q=None, prepared=False, row_lo=0, nrows=None, out_row_lo=None,
                ctx_local=False, pool_local=False):
        """row_lo / nrows (dv2 DV2R2.1 RSR, RIG ONLY): roll out only rows [row_lo, row_lo + nrows) of the batch (prepared=True required:
        the caller ran prepare() over ALL rows), reading every per-request input and writing picks / q / head_in at that row offset
        through offset base pointers (no copies). Returns the full-batch views; only the rows of this call were written.
        ctx_local (dv2 V2PORT v0.38 RSRW, RIG ONLY): context_kv / context_mask hold ONLY rows [row_lo, row_lo + nrows) (the RSR rank
        gathered just its chunk's windows), so their pointers start at row 0 of those tensors.
        Gate builds (SGLANG_DV2_TOGGLE=1, v0.56): Precondition (REVIEW_GATE D1, edges G1 / V2): a normally launched kernel or graph launch on this stream between round r's ticker and round r + 1's first module, and between the ctx producer and the rollout; an event join alone does not give it. A gate library bound by another instance
        raises D1bDecline (REVIEW_GATE D2: this instance would follow the other one's gate words)."""
        own = _GATE_OWNER.get(self.lib._handle)
        if own is not None and own() is not self:
            raise D1bDecline(f"{self.NAME} propose on a gate library bound by another instance (TOGGLE process)")
        del embed_proj  # bound at construction
        bs, S, H = hidden.shape
        if nrows is None:
            row_lo, nrows = 0, bs
        packed = out_row_lo is not None  # DV2R2.1 RSR v1: outputs at out_row_lo of a caller buffer sized for this window only (the packed
        if not packed:                   # send buffer); else at row_lo of full-batch outputs. v0.31f: decided by the argument, not by
            out_row_lo = row_lo          # out_row_lo != row_lo (rank 0 has row_lo 0 = out_row_lo and wrote the module's own buffers)
        if row_lo < 0 or nrows < 1 or row_lo + nrows > bs or ((row_lo or nrows != bs) and not prepared):
            raise D1bDecline(f"{self.NAME} row window [{row_lo}, {row_lo + nrows}) outside the batch {bs} or not prepared")
        if ctx_local and (int(context_kv.shape[0]) != nrows or int(context_mask.shape[0]) != nrows):
            raise D1bDecline(f"{self.NAME} ctx_local wants {nrows} context rows, got {tuple(context_kv.shape)} / {tuple(context_mask.shape)}")
        crow, crows = (0, nrows) if ctx_local else (row_lo, bs)  # v0.38: the context's first row and row count
        if pool_local and (int(unary_scores.shape[0]) != nrows or int(candidate_ids.shape[0]) != nrows):  # v0.40 D2RS
            raise D1bDecline(f"{self.NAME} pool_local wants {nrows} pool rows, got {tuple(unary_scores.shape)} / {tuple(candidate_ids.shape)}")
        prow = 0 if pool_local else row_lo  # v0.40 D2RS: unary scores / candidate ids hold only rows [row_lo, row_lo + nrows)
        if S != self.S or bs > self.max_bs or unary_picks.shape[1] != 0 or candidate_ids is None:
            # process-uniform at construction; a runtime miss here is a bug, never a silent fallback
            raise D1bDecline(f"d1b call outside its plan: S={S} bs={bs} unary={unary_picks.shape[1]} pooled={candidate_ids is not None}")
        if not prepared:  # v0.28: prepared=True means prepare() already ran for this call and the caller joined its stream
            torch.mm(hidden.reshape(bs * S, H), self.wcat.T, out_dtype=torch.float32, out=self.pre[: bs * S])
        p = self.p
        # dv2 V2PORT v0.9 (D3a, LEDGER DV2-1123-d1bmt: these copies cost ~4.4 us a c1 call): the kernel reads the caller's mask, temperatures
        # and greedy mask in place when their layout is the kernel's (bool = uint8 bytes, FP32, contiguous rows), else the module copies them
        # as before. The same bytes either way (bitwise); the decision depends only on dtypes / layouts, which every rank shares. Inside a
        # captured graph these tensors are the graph's own (context_mask from the window gather) or the sampler's staged static buffers.
        direct = []
        if context_mask.dtype == torch.bool and context_mask.is_contiguous() and tuple(context_mask.shape) == (crows, WINDOW):
            p.valid = context_mask.data_ptr() + crow * WINDOW; direct.append(context_mask)
        else:
            self.valid[:crows].copy_(context_mask); p.valid = self.valid.data_ptr() + crow * WINDOW
        if sampling is not None:
            t, g = sampling.temperatures, sampling.greedy_mask
            if t.dtype == torch.float32 and t.is_contiguous() and t.numel() >= bs:
                p.temps = t.data_ptr() + row_lo * 4; direct.append(t)
            else:
                self.temps[:bs].copy_(t); p.temps = self.temps.data_ptr() + row_lo * 4
            if g.dtype == torch.bool and g.is_contiguous() and g.numel() >= bs:
                p.greedy = g.data_ptr() + row_lo; direct.append(g)
            else:
                self.greedy[:bs].copy_(g); p.greedy = self.greedy.data_ptr() + row_lo
            if not prepared:
                self.noise[:bs].exponential_()
        else:
            p.temps = self.temps.data_ptr() + row_lo * 4; p.greedy = self.greedy_ones.data_ptr() + row_lo  # all-greedy rows: a constant buffer
        if self.anc_stride != 1:  # dv2 ANCSTRIDE v0.1: the library reads anchors[b * anc_stride]
            if anchors.dim() == 1 and anchors.dtype == torch.int64 and anchors.stride(0) == self.anc_stride and anchors.numel() >= bs:
                ANCSTRIDE_STATS["direct"] += 1; a_kind = "direct"
            else:
                a_buf = self.anc_buf.view(-1, self.anc_stride)[:bs, 0]
                a_buf.copy_(anchors[:bs]); anchors = a_buf
                ANCSTRIDE_STATS["copied"] += 1; a_kind = "copied"
            if ANCSTRIDE_STATS[a_kind] == 1:
                print("DV2_ANCSTRIDE ENGAGED v0.1 d1b stride %d first %s bs %d" % (self.anc_stride, a_kind, bs), flush=True)
        else:
            anchors = anchors.contiguous()
        cand = candidate_ids.contiguous()
        unary = unary_scores.to(torch.bfloat16).contiguous()
        ctx = context_kv.contiguous()
        self._call_keep = (anchors, cand, unary, ctx, *direct)  # alive until the next call (and inside a captured graph's pool)
        p.tok_table = token_inputs.data_ptr(); p.anchors = anchors.data_ptr() + row_lo * self.anc_stride * 8
        p.unary = unary.data_ptr() + prow * S * POOL * 2; p.cand = cand.data_ptr() + prow * POOL * 8
        p.ctx = ctx.data_ptr() + crow * ctx[0].numel() * ctx.element_size()
        p.pre = self.pre.data_ptr() + row_lo * S * 2 * WIDTH * 4; p.noise = self.noise.data_ptr() + row_lo * S * POOL * 4
        p.head_in = self.head_in.data_ptr() + row_lo * S * WIDTH * 4
        # dv2 D3e (tail): the kernel writes picks / q straight into the caller's output buffers when their layout is the kernel's
        # ([B, S] int64 / [B, S, POOL] FP32 rows, contiguous): the same values at another address (the kernel only writes them), so the
        # sampler's two copies after the rollout go away. Else the module's own buffers, as before.
        picks_t, q_t = self.picks, self.q
        ob = out_row_lo + nrows if packed else bs  # rows the caller's outputs must hold (RSR v1: the packed send buffer)
        if out_picks is not None and out_picks.dtype == torch.int64 and out_picks.is_contiguous() and out_picks.numel() >= ob * S:
            picks_t = out_picks.view(-1)[: ob * S].view(ob, S)
        if (out_q is not None and sampling is not None and out_q.dtype == torch.float32 and out_q.is_contiguous()
                and out_q.numel() >= ob * S * POOL):  # fmt: skip
            q_t = out_q.view(-1)[: ob * S * POOL].view(ob, S, POOL)
        if packed and (picks_t is self.picks or (sampling is not None and q_t is self.q)):
            raise D1bDecline(f"{self.NAME} out_row_lo needs caller-owned out_picks / out_q")
        p.picks = picks_t.data_ptr() + out_row_lo * S * 8; p.q = q_t.data_ptr() + out_row_lo * S * POOL * 4
        rc = self.lib.d1b_launch(ctypes.byref(p), nrows, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        if rc != 0:
            raise RuntimeError(f"{self.NAME} d1b_launch rc={rc}")
        self.calls += 1
        return picks_t[:bs], (q_t[:bs] if sampling is not None else None)


def dv2_share_plan(first, second) -> None:
    """dv2 V2PORT v0.54 (RIG ONLY): point the second rollout module's plan (weights, rotary tables, norms, eps, S) at the first's, so both
    modules read one copy (one L2 footprint; the worker's L2 prefetch of the first's plan serves both) and the second's own copies are released.
    Both must come from the same constructor arguments (plan layout 5: d1b / d1j). Pre-rollout, noise and output buffers are NOT shared here
    (dv2_toggle_bind adds that for the toggle)."""
    if first.S != second.S or first.max_bs != second.max_bs or first.pre.device != second.pre.device:
        raise D1bDecline(f"shared plan: plans differ: S {first.S} / {second.S}, max_bs {first.max_bs} / {second.max_bs}")
    for f in ("ep2", "ccos", "csin", "norm_self", "norm_cross", "norm_mlp", "qkv_t", "self_out_t", "cross_q_t", "cross_out_t", "gate_up_t",
              "down_t", "norm_out", "state_t", "eps_blk", "eps_out", "S"):
        setattr(second.p, f, getattr(first.p, f))
    second._keep, second.state_k, second.wcat, second.ep2, second.ccos, second.csin = (
        first._keep, first.state_k, first.wcat, first.ep2, first.ccos, first.csin)


def dv2_toggle_idle_tick(gw: torch.Tensor) -> None:
    """dv2 V2PORT v0.54 (toggle under RSR; RIG ONLY, DESIGN_D1 s69): the round advance of a rank that launches neither rollout this round
    (an RSR rank with no rows: bs <= (tp - 1) x chunk), so R stays equal on every TP rank. The ticker's counter words: the round's form counted
    in gw[4 + form], then R + 1; no ring stamp and no live counts (rank 0 always has rows under RSR, and only rank 0 dumps the ring). Stream-
    ordered torch ops (graph-capturable); the next gate read of this rank comes after a full-dependency launch, as on the plain path."""
    form = torch.div(gw[0:1], gw[2:3].clamp(min=1), rounding_mode="floor").remainder(2) + 4
    gw.index_add_(0, form, torch.ones_like(form))
    gw[0:1].add_(1)


def dv2_toggle_bind(first, second, period: int) -> torch.Tensor:
    """dv2 V2PORT v0.53 (SGLANG_DV2_TOGGLE=1 builds; RIG ONLY, DESIGN_D1 s66 form C / s67): bind two gate-built rollout modules of one plan
    (first = d1b: form 0, launched first each round; second = d1j: form 1, launched second, advances the round) to fresh shared gate words
    with the given period (rounds a block; a prime, MUSTREAD l.294), and alias the second's pre-rollout, noise and output buffers to the
    first's, so the second reads the first's prepare() / Exp(1) draw and writes where the first would (one result whichever form runs; no
    second draw, so the RNG stream is the untoggled one). Every round the caller runs first.propose(...) and then second.propose(...,
    prepared=True) with the same arguments. Returns the gate words (int64 [8 + 4096] on the device; dv2_toggle_counts reads them).
    v0.56: Precondition (REVIEW_GATE D1, edges G1 / V2): a normally launched kernel or graph launch on this stream between round r's ticker and round r + 1's first module, and between the ctx producer and the rollout; an event join alone does not give it."""
    if first.S != second.S or first.max_bs != second.max_bs or first.pre.device != second.pre.device:
        raise D1bDecline(f"toggle pair plans differ: S {first.S} / {second.S}, max_bs {first.max_bs} / {second.max_bs}")
    if int(period) < 1:
        raise D1bDecline(f"toggle period {period} < 1")
    gw = torch.zeros(8 + 4096, dtype=torch.int64, device=first.pre.device)
    gw[2] = int(period)
    second.pre, second.noise, second.picks, second.q, second.head_in = first.pre, first.noise, first.picks, first.q, first.head_in
    # one plan for both: the d1j plan is d1b's (the same constructor, layout 5), so the second module reads the first's weight tensors (the
    # worker's L2 prefetch of the first's plan then serves both forms alike; the second's own copies are released)
    dv2_share_plan(first, second)  # v0.54: the weight aliasing below moved into dv2_share_plan (same fields, same order)
    first.set_gate(gw, 0, 0)
    second.set_gate(gw, 1, 1)
    return gw


def dv2_toggle_counts(gw: torch.Tensor) -> list:
    """[round R, ticker arrivals (0 between rounds), period, 0, rounds of form 0, rounds of form 1, live calls of the form-0 module, live
    calls of the form-1 module]. Host-syncs: call it only where the caller logs."""
    return [int(x) for x in gw[:8].tolist()]


def dv2_rsr_stride(chunk: int, slots: int, pool: int, ids: bool = False) -> int:
    """dv2 V2PORT v0.37: bytes a rank in RSR's fused gather for a chunk of `chunk` requests: picks [chunk, slots] int64 + q [chunk, slots,
    pool] FP32, rounded UP to 16 bytes. The multimem all-gather moves BF16 rows in 8-element (16-byte) units (all_gather_inner asserts it):
    41,000 bytes a request at K 5 / pool 2048 is 8-aligned only for even chunks (m2d rsrmm smoke: chunk 5 -> 102,500 halves, assert).
    The pad bytes are sent and never read. ids (dv2 V2PORT v0.40 D2RS): the slot also carries the chunk's pool ids [chunk, pool] int64 after q
    (the request-sharded pool leaves each rank with its own rows' ids only; the accept needs every row's)."""
    return -(-(chunk * slots * (8 + 4 * pool) + (chunk * pool * 8 if ids else 0)) // 16) * 16


def dv2_rsr_rollout(*, mods: dict, tier_of, gather, tp: int, rank: int, bs: int, kw: dict, sampling, picks_buf, q_buf,
                    row_shift: int = 0, send_buf=None, recv_buf=None, fused_mut: int = 0, ctx_local: bool = False, prepared: bool = False,
                    pool_local: bool = False, outs=None, glue_mut: int = 0, toggle=None, tick_mut: int = 0):
    """dv2 V2PORT v0.31 (SGLANG_DV2_RSR=1; RIG ONLY; DESIGN_D1 s38): the request-sharded rollout. Rank `rank` rolls out only its
    contiguous chunk of ceil(bs / tp) requests with the CHUNK's tier, then ONE all-gather (gather(out, inp) = all_gather_into_tensor)
    of picks [chunk, S] and q [chunk, S, K] puts every rank's rows in rank-major = row order. Bitwise to the same-tier rollout of the
    whole batch: prepare() (the pre-rollout GEMM over ALL rows, the same M, and the Exp(1) draw over ALL rows, the same RNG numel) runs
    on every rank, and the kernel reads / writes its rows through offset base pointers. Every input of the decision (bs, tp, the engaged
    modules) is rank-uniform, and every rank issues the same gathers (a rank with no rows still contributes its padded slot).
    row_shift != 0 is a TEST-ONLY mutant (the rank reads the wrong rows). Returns (picks [bs, S], q [bs, S, K] or None, tier).
    v0.44 RSR_GLUE (outs = (out_picks flat int64, out_q [R, S, K] FP32, out_cand [R, S, K] int64 or None), R >= tp x chunk rows; fused path
    only): the gathered slots are copied ONCE straight into the caller's static outputs (all tp x chunk rows, pad rows included) instead of
    a reshape copy here plus the sampler hook's copy; with pool_local the ids are written expanded over the S slots (the hook's candidate
    layout) and the return gains (ids view [bs, K], candidates [bs, S, K]). Same bytes (bitwise class). glue_mut: TEST ONLY (ranks rolled).
    toggle (v0.54) / v0.56: Precondition (REVIEW_GATE D1, edges G1 / V2): a normally launched kernel or graph launch on this stream between round r's ticker and round r + 1's first module, and between the ctx producer and the rollout; an event join alone does not give it.
    v0.54 toggle (SGLANG_DV2_TOGGLE=1 with RSR; RIG ONLY, DESIGN_D1 s69): the J2c module bound to mods['d1b'] by dv2_toggle_bind; on a d1b-tier
    chunk the rank launches d1b then J2c with the same arguments (the gate lets one run), and a rank with no rows advances the round
    (dv2_toggle_idle_tick), so every rank keeps the same round and a later bs runs one form on all ranks. tick_mut: TEST ONLY (no idle tick)."""
    chunk = -(-bs // tp)
    lo = rank * chunk
    n = max(0, min(chunk, bs - lo))
    tier = tier_of(chunk)
    mod = mods[tier]
    pair = toggle if (toggle is not None and tier == "d1b") else None  # v0.54: the toggle pairs only the d1b tier (as on the plain path)
    if not prepared:  # v0.39 (SGLANG_DV2_RSR_PREFORK): prepared=True means the caller ran mod.prepare() on a side stream and joined it
        mod.prepare(kw["hidden"], sampling)
    if send_buf is not None and sampling is not None and row_shift == 0:
        # v0.31c FUSED gather (one collective): this rank's picks [chunk, S] int64 then q [chunk, S, K] FP32 packed in send_buf (the kernel
        # writes its rows there: out_row_lo 0), ONE all-gather into recv_buf [tp, SB] bytes, then rank-major reshapes (rows r chunk .. of
        # rank r = global row order; one copy each). Same bytes as the two-gather form.
        S = kw["hidden"].shape[1]
        K = q_buf.shape[-1]
        pb, qb = chunk * S * 8, chunk * S * K * 4
        st = dv2_rsr_stride(chunk, S, K, ids=pool_local)  # v0.37: a rank's slot, 16-byte aligned (pb + qb (+ ib) rounded up)
        ib = chunk * K * 8 if pool_local else 0  # v0.40 D2RS: the chunk's pool ids [chunk, K] int64 after q (global_c wrote them there)
        sb = send_buf[:st]
        sp = sb[:pb].view(torch.int64).view(chunk, S)
        sq = sb[pb:pb + qb].view(torch.float32).view(chunk, S, K)  # v0.37b: the slot carries pad bytes after q
        if n > 0:
            a_ = dict(sampling=sampling, out_picks=sp, out_q=sq, prepared=True, row_lo=lo, nrows=n, out_row_lo=0, ctx_local=ctx_local,
                      pool_local=pool_local)  # v0.38: kw's context holds only this rank's rows when ctx_local
            mod.propose(**kw, **a_)
            if pair is not None:  # v0.54: J2c right behind d1b, same arguments (bind aliased its pre / noise / outputs to d1b's)
                pair.propose(**kw, **a_)
        elif getattr(mod, "S0X", False):  # dv2 v0.85 S0X (SGLANG_DV2_S0X=1 only): no rows here, the gated round still advances (rank-uniform R)
            mod.s0x_idle_tick()
        elif pair is not None and not tick_mut:  # v0.54: no rows here, but the round still advances (ranks stay in lockstep)
            dv2_toggle_idle_tick(pair._gw)
        rb = recv_buf[: tp * st]
        if getattr(gather, "dv2_lam", False):  # v0.61 (SGLANG_DV2_RSR_UNSOUND_LAMPORT): the Lamport writer stores (its readers poll) only the data bytes
            res = gather(rb, sb, data_bytes=pb + qb + ib)
        else:
            res = gather(rb, sb)
        if res is not None and getattr(res, "dv2_mmx", False):  # v0.57 (SGLANG_DV2_RSR_MMX): the one-hop gather's slot; the half it wrote is
            # chosen on the device, so it is read only by its own kernels: the glue straight into the static outputs, else a copy into rb
            if outs is not None and not fused_mut and not glue_mut:
                R = tp * chunk
                op, oq, oc = outs
                if op.numel() < R * S or oq.shape[0] < R or tuple(oq.shape[1:]) != (S, K) or not oq.is_contiguous() or \
                        (pool_local and (oc is None or oc.shape[0] < R or tuple(oc.shape[1:]) != (S, K) or not oc.is_contiguous())):
                    raise RuntimeError(f"dv2 RSR_GLUE: static outputs too small for {tp} x {chunk} rows (S {S} K {K})")  # sized at init
                res.glue(op=op, oq=oq, oc=oc if pool_local else None, chunk=chunk, S=S, K=K, pb=pb, qb=qb)
                picks, q = op[: bs * S].view(bs, S), oq[:bs]
                if pool_local:
                    return picks, q, tier, oc[:bs, 0], oc[:bs]
                return picks, q, tier
            res.copy_to(rb)
        elif res is not None:  # v0.33 (SGLANG_DV2_RSR_MM): the multimem gather returns its symmetric view, rank-major = the NCCL layout;
            rb = res.reshape(-1)[: tp * st]  # read below (the picks / q reshapes copy it) before the next call on this stream
        rv = rb.view(tp, st)
        if fused_mut:  # TEST-ONLY mutant: read the ranks' slots in reverse order
            rv = rv.flip(0)
        elif outs is not None:  # v0.44 RSR_GLUE: one copy of every gathered row into the caller's static outputs
            R = tp * chunk
            op, oq, oc = outs
            if op.numel() < R * S or oq.shape[0] < R or tuple(oq.shape[1:]) != (S, K) or not oq.is_contiguous() or \
                    (pool_local and (oc is None or oc.shape[0] < R or tuple(oc.shape[1:]) != (S, K) or not oc.is_contiguous())):
                raise RuntimeError(f"dv2 RSR_GLUE: static outputs too small for {tp} x {chunk} rows (S {S} K {K})")  # sized at init
            if glue_mut:  # TEST ONLY: every rank's slot read from the next rank
                rv = rv.roll(1, 0)
            op[: R * S].view(tp, chunk, S).copy_(rv[:, :pb].view(torch.int64).view(tp, chunk, S))
            oq[:R].view(tp, chunk, S, K).copy_(rv[:, pb:pb + qb].view(torch.float32).view(tp, chunk, S, K))
            picks, q = op[: bs * S].view(bs, S), oq[:bs]
            if pool_local:
                oc[:R].view(tp, chunk, S, K).copy_(rv[:, pb + qb:pb + qb + ib].view(torch.int64).view(tp, chunk, 1, K).expand(tp, chunk, S, K))
                return picks, q, tier, oc[:bs, 0], oc[:bs]
            return picks, q, tier
        picks = rv[:, :pb].view(torch.int64).reshape(tp * chunk, S)[:bs]  # rank-strided -> contiguous (a small copy)
        q = rv[:, pb:pb + qb].view(torch.float32).reshape(tp * chunk, S, K)[:bs]  # one copy of the gathered q (the hook copies it again)
        if pool_local:  # v0.40 D2RS: every row's pool ids, gathered with picks / q (one copy)
            ids = rv[:, pb + qb:pb + qb + ib].view(torch.int64).reshape(tp * chunk, K)[:bs]
            return picks, q, tier, ids
        return picks, q, tier
    if ctx_local or pool_local:
        raise D1bDecline("RSRW (ctx_local) / D2RS (pool_local) need the fused gather path")  # v0.38: the two-gather / mutant path reads full contexts
    if n > 0:
        lo_r = min(max(lo + row_shift, 0), bs - n)
        mod.propose(**kw, sampling=sampling, out_picks=picks_buf, out_q=q_buf, prepared=True, row_lo=lo_r, nrows=n)
        if pair is not None:  # v0.54
            pair.propose(**kw, sampling=sampling, out_picks=picks_buf, out_q=q_buf, prepared=True, row_lo=lo_r, nrows=n)
        if lo_r != lo:  # TEST-ONLY mutant: move the shifted rows to this rank's slot so the gather carries them
            picks_buf[lo:lo + n].copy_(picks_buf[lo_r:lo_r + n].clone())
            if sampling is not None:
                q_buf[lo:lo + n].copy_(q_buf[lo_r:lo_r + n].clone())
    elif pair is not None and not tick_mut:  # v0.54
        dv2_toggle_idle_tick(pair._gw)
    S = kw["hidden"].shape[1]
    gather(picks_buf.view(-1)[: tp * chunk * S], picks_buf.view(-1)[lo * S:(lo + chunk) * S])
    if sampling is not None:
        K = q_buf.shape[-1]
        gather(q_buf.view(-1)[: tp * chunk * S * K], q_buf.view(-1)[lo * S * K:(lo + chunk) * S * K])
    return picks_buf[:bs], (q_buf[:bs] if sampling is not None else None), tier


# ---- dv2 V2PORT v0.85 S0X-S (SGLANG_DV2_S0X=1; DV2R86.1, RIG ONLY until midship's unit / smoke gates): slot 0's two corrector blocks
# (PRE, which reads no pool byte) run on the RSR_PREFORK side branch beside the pool exchange; after the join MAIN restores PRE's hand-off and
# runs slot 0's head and slots 1..S-1 (lanes/dv2/S0X0_1129.md s4, S0XM_1129.md s3 S6 fix). The source is d1b_s0x.cu (mk_s0xs.py on the
# served c244df3b); with the word unset nothing below is used and _lib() loads the served library (same source, flags and tag).
# Per-round device gate (midship S0X_RIDER_GO s4): PRE (phase 3) and MAIN (phase 4) read the round state from the gate words after their
# griddepcontrol.wait; a full round runs PRE as a uniform early return and MAIN as the full rollout (phase 0 code of this library), so the
# graph is captured once and the state flips per round with no re-capture. Gated MAIN advances the round (ticker); an RSR rank with no rows
# advances it with s0x_idle_tick, so R is equal on every TP rank (C-15: rank-uniform inputs only: the RSR decision, bs, tp).
_SRC_S0X = os.path.join(os.path.dirname(os.path.abspath(__file__)), "d1b_s0x.cu")
S0X_HO, S0X_GWORDS, S0X_RING = 768, 16 + 4096, 4096
# ---- dv2 V2PORT v0.99 S0XM (SGLANG_DV2_S0X_M=1 beside SGLANG_DV2_S0X=1; DV2R95.3, RIG ONLY until its unit U-S0XMS and smoke S0XMSM pass):
# the S0X library is built from d1b_s0xm.cu = mk_s0xsm.py on Grace's G-645 source e0365848 (midship's M form: MB + PDL + HOIST + LEAN RELX,
# lanes/dv2/S0XM_1129.md) instead of d1b_s0x.cu: the same Params tail, gate words, hand-off, probes and call sites (D1bS0xRollout below is
# unchanged). The plan stays the served d1b's (same layout 5; M's port module 70b59e11 builds the same plan). Plain rounds and the other
# tiers keep the served library. Word unset or 0: the v2.0 S0X library from the same source, flags and tag as before (A/B off value).
_SRC_S0XM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "d1b_s0xm.cu")
S0XM_WORDS = ("-DD1B_HOIST", "-DD1B_LEAN", "-DD1B_LEAN_RELX")
_S0XM_UNSUPPORTED = ("-DD1B_WE", "-DMUT_WE", "-DD1B_KC", "-DMUT_KC", "-DD1B_OSM", "-DD1B_OSM_PAD", "-DD1B_GATE", "-DMUT_GATE",
                     "-DDV2_STAMPS", "-DD1B_PCOUNT", "-DMUT_PCOUNT")  # c244df3b-only words (70b59e11 _PORT_UNSUPPORTED)


def dv2_s0x_m() -> bool:
    """SGLANG_DV2_S0X_M: 1 = the S0X library on the M source (d1b_s0xm.cu); 0 or unset = the v2.0 S0X library (d1b_s0x.cu)."""
    raw = os.environ.get("SGLANG_DV2_S0X_M", "0")
    if raw not in ("0", "1"):
        raise D1bDecline(f"SGLANG_DV2_S0X_M={raw!r}: 0 or 1")
    return raw == "1"


def dv2_s0x_words() -> list:
    """S0X build words: the TEST ONLY plants (SGLANG_TEST_DV2_S0X_MUT=stale|nowait). The loader refuses a plant without that env."""
    mut = os.environ.get("SGLANG_TEST_DV2_S0X_MUT", "")
    if mut == "stale":
        return ["-DMUT_S0X_STALE"]
    if mut == "nowait":
        return ["-DMUT_S0X_NOWAIT"]
    if mut:
        raise ValueError(f"SGLANG_TEST_DV2_S0X_MUT={mut!r}: stale | nowait")
    return []


_LIB_S0X = None


def _lib_s0x():
    """The S0X library: d1b_s0x.cu with the served words (dv2_build_words) + dv2_s0x_words, built once per source md5 + flags into
    SGLANG_DV2_D1B_CACHE as libd1bs0x_<tag>_sm107a.so with _lib()'s nvcc line; the same probes as _lib() plus d1b_s0x()."""
    global _LIB_S0X
    if _LIB_S0X is not None:
        return _LIB_S0X
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        raise D1bDecline("d1b_s0x needs compute capability 10.7")
    s0xm = dv2_s0x_m()  # v0.99 S0XM: the M source + its words; else the v2.0 S0X library (unchanged flags, tag and file name)
    flags = dv2_build_words() + (list(S0XM_WORDS) if s0xm else []) + dv2_s0x_words()
    if "-DD1B_PDL" not in flags:
        raise D1bDecline("d1b_s0x needs SGLANG_DV2_D1B_PDL=1 (the gate is read after griddepcontrol.wait)")
    if "-DD1B_GATE" in flags:
        raise D1bDecline("d1b_s0x declines SGLANG_DV2_TOGGLE (the v0.53 gate pairs d1b with J2c; S0X has its own gate)")
    if s0xm:
        bad = [f for f in flags if f.split("=")[0] in _S0XM_UNSUPPORTED]
        if bad:
            raise D1bDecline(f"d1b_s0xm: the G-645 M source does not carry {bad} (c244df3b-only words)")
        if "-DD1B_SPARSE_MB" not in flags:
            raise D1bDecline("d1b_s0xm needs SGLANG_DV2_D1B_MB=1 (LEAN is a SPARSE_MB form)")
    srcp = _SRC_S0XM if s0xm else _SRC_S0X
    src = open(srcp, "rb").read()
    tag = hashlib.md5(src + " ".join(flags).encode()).hexdigest()[:12]
    cache = os.environ.get("SGLANG_DV2_D1B_CACHE", os.path.join(tempfile.gettempdir(), "sglang_dv2_d1b"))
    os.makedirs(cache, exist_ok=True)
    so = os.path.join(cache, f"libd1bs0x{'m' if s0xm else ''}_{tag}_sm107a.so")
    if not os.path.exists(so):
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=cache)
        os.close(fd)
        cmd = [nvcc, "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", "-gencode", "arch=compute_107a,code=sm_107a", *flags, "-o", tmp, srcp]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise D1bDecline("d1b_s0x build failed: " + r.stderr[-2000:])
        os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    lib.d1b_launch.argtypes = [ctypes.POINTER(_ParamsS0X), ctypes.c_int, ctypes.c_void_p]
    lib.d1b_launch.restype = ctypes.c_int
    lib.s0x_idle_tick.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.s0x_idle_tick.restype = ctypes.c_int
    lib.s0x_delay.argtypes = [ctypes.c_longlong, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.s0x_delay.restype = ctypes.c_int
    for fn in ("d1b_layout", "d1b_xwar_form", "d1b_s0x", "d1b_s0x_ho", "d1b_s0x_gwords"):
        getattr(lib, fn).restype = ctypes.c_int
    if int(lib.d1b_layout()) != 5:
        raise D1bDecline(f"d1b_s0x layout {int(lib.d1b_layout())} != 5")
    form = int(lib.d1b_xwar_form())
    want = (9,) if s0xm else ((5,) if os.environ.get("SGLANG_DV2_D1B_MB", "0") == "1" else (1, 2, 3))  # 9 = LEAN + RELX (e0365848)
    if form not in want:
        raise D1bDecline(f"d1b_s0x X-WAR form {form} not in {want}")
    if s0xm:  # v0.99: the M build's identity probes (70b59e11's checks) and the variant probe
        for _fn, _want in (("d1b_s0x_m", 1), ("d1b_hoist", 1), ("d1b_lean", 4), ("d1b_l2last", 0), ("d1b_ablx", 0), ("d1b_jkpt3", 0),
                           ("d1b_jkp", 0)):
            if not hasattr(lib, _fn):
                raise D1bDecline(f"d1b_s0xm has no {_fn}(): not the S0XM source")
            getattr(lib, _fn).restype = ctypes.c_int
            if int(getattr(lib, _fn)()) != _want:
                raise D1bDecline(f"d1b_s0xm {_fn}() = {int(getattr(lib, _fn)())} != {_want}")
    elif hasattr(lib, "d1b_s0x_m"):
        raise D1bDecline("d1b_s0x carries d1b_s0x_m(): the M source under the v2.0 S0X name")
    for _probe in ("d1b_schedchk", "d1b_jitter"):
        if hasattr(lib, _probe):
            getattr(lib, _probe).restype = ctypes.c_int
            if int(getattr(lib, _probe)()) != 0:
                raise D1bDecline(f"d1b_s0x {_probe}() != 0: a test-only build")
    if hasattr(lib, "dv2_stamps"):
        lib.dv2_stamps.restype = ctypes.c_int
        if int(lib.dv2_stamps()) != 0 and os.environ.get("SGLANG_TEST_DV2_STAMPS", "0") != "1":
            raise D1bDecline("a stamped d1b_s0x build without SGLANG_TEST_DV2_STAMPS: a test-only build")
    probe = int(lib.d1b_s0x())
    if probe != 1 and not os.environ.get("SGLANG_TEST_DV2_S0X_MUT"):
        raise D1bDecline(f"d1b_s0x() = {probe}: a TEST ONLY plant without SGLANG_TEST_DV2_S0X_MUT")
    if int(lib.d1b_s0x_ho()) != S0X_HO or int(lib.d1b_s0x_gwords()) != S0X_GWORDS:
        raise D1bDecline(f"d1b_s0x hand-off / gate sizes {int(lib.d1b_s0x_ho())} / {int(lib.d1b_s0x_gwords())} != {S0X_HO} / {S0X_GWORDS}")
    if hasattr(lib, "d1b_max_active_clusters"):
        lib.d1b_max_active_clusters.restype = ctypes.c_int
        if int(lib.d1b_max_active_clusters()) <= 0:
            raise D1bDecline("d1b_s0x cluster occupancy <= 0")
    dv2_lib_line("d1b_s0xm" if s0xm else "d1b_s0x", lib, flags)
    if s0xm:
        logger.info("DV2 S0XM engaged: S0X library on the G-645 M source (MB + PDL + HOIST + LEAN RELX), lib %s tag %s",
                    os.path.basename(so), tag)
    lib.dv2_tag = tag
    _LIB_S0X = lib
    return lib


class _ParamsS0X(ctypes.Structure):  # struct Params of d1b_s0x.cu: the served layout + phase, ho, gw
    _fields_ = list(_Params._fields_) + [("phase", ctypes.c_int), ("ho", _P), ("gw", _P)]


def dv2_s0x_gate_words(period: int, nul_period: int, seed: int, device) -> torch.Tensor:
    """The S0X gate words (int64 [16 + 4096], layout in mk_s0xs.py): period P (0 = every round split; else state(r) = ((r + O) / P) & 1),
    NUL period PN (0 = none; nul(r) = ((r + ON) / PN) & 1, inert: an A/A control state that changes no launch), offsets from one per-boot
    seed: O = seed mod 2P, ON = (seed div 2P) mod 2PN. R starts at 0. The caller passes a rank-uniform seed (voted)."""
    if period < 0 or nul_period < 0:
        raise D1bDecline(f"S0X periods {period} / {nul_period} < 0")
    gw = torch.zeros(S0X_GWORDS, dtype=torch.int64, device=device)
    o = seed % (2 * period) if period > 0 else 0
    on = (seed // max(1, 2 * period)) % (2 * nul_period) if nul_period > 0 else 0
    gw[2], gw[3], gw[4], gw[5], gw[15] = int(period), int(o), int(nul_period), int(on), int(seed) & 0xFFFF
    return gw


class D1bS0xRollout(D1bRollout):
    """dv2 v0.85 S0X-S: D1bRollout on the S0X library. propose_pre() launches PRE (gated phase 3) on the caller's stream (the RSR_PREFORK side
    branch, after prepare() and the chunk window gather); propose() launches MAIN (gated phase 4) when PRE was launched for this call, else
    phase 5 (full + tick). Bound to gate words by s0x_bind() before any capture. The plan is the served d1b's (dv2_share_plan by the caller)."""

    NAME = "d1b_s0x"
    S0X = True

    @staticmethod
    def _lib_fn():
        return _lib_s0x()

    def __init__(self, corrector, embed_proj, *, num_slots: int, num_unary_slots: int, candidate_pool_size: int, max_bs: int):
        super().__init__(corrector, embed_proj, num_slots=num_slots, num_unary_slots=num_unary_slots, candidate_pool_size=candidate_pool_size,
                         max_bs=max_bs)
        px = _ParamsS0X()
        for fn, _ in _Params._fields_:
            setattr(px, fn, getattr(self.p, fn))
        self.ho = torch.zeros(self.max_bs, S0X_HO, dtype=torch.float32, device=self.pre.device)
        px.phase, px.ho, px.gw = 0, self.ho.data_ptr(), None
        self.p = px
        self.gw = None
        self.pre_armed = False
        self.pre_calls = self.main_calls = self.main_nopre_calls = self.idle_calls = 0  # host counts: captures + eager calls

    def s0x_bind(self, gw: torch.Tensor) -> None:
        if gw.dtype != torch.int64 or not gw.is_cuda or not gw.is_contiguous() or gw.numel() < S0X_GWORDS:
            raise D1bDecline(f"{self.NAME} s0x_bind: gw int64 cuda contiguous >= {S0X_GWORDS} words")
        self.gw = gw
        self.p.gw = gw.data_ptr()

    @torch.no_grad()
    def propose_pre(self, *, hidden, anchors, context_kv, context_mask, token_inputs, sampling, row_lo: int, nrows: int, ctx_local: bool,
                    phase: int = 3):
        """PRE of rows [row_lo, row_lo + nrows) on the current stream; prepare() must have run on this stream for this call. Sets only the
        pointers PRE reads (anchors, pre, noise, ctx, valid, temps, greedy, tok_table; ho / gw bound); the pool pointers keep their last
        values and PRE never dereferences them (phase 1 reads no pool byte). phase 1 (ungated) is for units only."""
        if self.gw is None and phase >= 3:
            raise D1bDecline(f"{self.NAME} propose_pre before s0x_bind")
        bs, S, H = hidden.shape
        if S != self.S or bs > self.max_bs or row_lo < 0 or nrows < 1 or row_lo + nrows > bs:
            raise D1bDecline(f"{self.NAME} propose_pre outside its plan: S={S} bs={bs} rows [{row_lo}, {row_lo + nrows})")
        crow, crows = (0, nrows) if ctx_local else (row_lo, bs)
        p = self.p
        direct = []
        if context_mask.dtype == torch.bool and context_mask.is_contiguous() and tuple(context_mask.shape) == (crows, WINDOW):
            p.valid = context_mask.data_ptr() + crow * WINDOW; direct.append(context_mask)
        else:
            self.valid[:crows].copy_(context_mask); p.valid = self.valid.data_ptr() + crow * WINDOW
        if sampling is not None:
            t, g = sampling.temperatures, sampling.greedy_mask
            if t.dtype == torch.float32 and t.is_contiguous() and t.numel() >= bs:
                p.temps = t.data_ptr() + row_lo * 4; direct.append(t)
            else:
                self.temps[:bs].copy_(t); p.temps = self.temps.data_ptr() + row_lo * 4
            if g.dtype == torch.bool and g.is_contiguous() and g.numel() >= bs:
                p.greedy = g.data_ptr() + row_lo; direct.append(g)
            else:
                self.greedy[:bs].copy_(g); p.greedy = self.greedy.data_ptr() + row_lo
        else:
            p.temps = self.temps.data_ptr() + row_lo * 4; p.greedy = self.greedy_ones.data_ptr() + row_lo
        anc = anchors.contiguous()
        ctx = context_kv.contiguous()
        self._pre_keep = (anc, ctx, *direct)
        p.tok_table = token_inputs.data_ptr(); p.anchors = anc.data_ptr() + row_lo * 8
        p.ctx = ctx.data_ptr() + crow * ctx[0].numel() * ctx.element_size()
        p.pre = self.pre.data_ptr() + row_lo * S * 2 * WIDTH * 4; p.noise = self.noise.data_ptr() + row_lo * S * POOL * 4
        p.phase = int(phase)
        try:
            rc = self.lib.d1b_launch(ctypes.byref(p), nrows, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        finally:
            p.phase = 0
        if rc != 0:
            raise RuntimeError(f"{self.NAME} PRE d1b_launch rc={rc}")
        self.pre_armed = True
        self.pre_calls += 1
        return self._pre_keep

    @torch.no_grad()
    def propose(self, *args, s0x_phase=None, **kw):
        """MAIN: gated phase 4 when PRE was launched for this call (propose_pre since the last propose), else phase 5 (full + tick).
        s0x_phase overrides (units: 0 full, 2 ungated MAIN)."""
        ph = s0x_phase if s0x_phase is not None else (4 if self.pre_armed else 5)
        if ph >= 3 and self.gw is None:
            raise D1bDecline(f"{self.NAME} propose before s0x_bind")
        self.p.phase = int(ph)
        try:
            out = super().propose(*args, **kw)
        finally:
            self.p.phase = 0
            self.pre_armed = False
        if ph == 5:
            self.main_nopre_calls += 1
        else:
            self.main_calls += 1
        return out

    def s0x_idle_tick(self) -> None:
        """The round advance of an RSR rank with no rows (one 1-thread kernel on the current stream)."""
        if self.gw is None:
            raise D1bDecline(f"{self.NAME} s0x_idle_tick before s0x_bind")
        rc = int(self.lib.s0x_idle_tick(ctypes.c_void_p(self.gw.data_ptr()), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)))
        if rc != 0:
            raise RuntimeError(f"{self.NAME} s0x_idle_tick rc={rc}")
        self.pre_armed = False
        self.idle_calls += 1


def dv2_s0x_counts(gw: torch.Tensor) -> list:
    """The 16 gate words (see mk_s0xs.py). Host-syncs: log rounds or units only."""
    return [int(x) for x in gw[:16].tolist()]
