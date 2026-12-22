"""DGPIN v1: pinned cuBLASLt algorithms for the DFlash drafter's BF16 GEMMs at the served row counts (default off).

Word SGLANG_DV2_DGPIN=1 turns it on (dv2, K3.1 E16 decode, 11-30). At some drafter row counts cuBLAS's heuristic picks a
slow nvjet tile: on one VR200 GPU with cold weights, the TP4 gate_up (7168 x 7168) at 288 rows takes 27.5 us against 16.8
for the best searched pick, and the LM-head shard (40960 x 7168) at 192 rows takes 84.6 against 60.3 (kit lanes/dv2/kit/dgpin2).
A pin replays one searched ``cublasLtMatmulAlgo_t`` with the descriptors F.linear uses for BF16 (FP32 compute and scale,
column-major D(N x M) = W^T X); every pin in the table is a no-split-K nvjet algorithm.

Nothing is trusted blindly. At install, a pin serves a (weight, rows) cell only when cublasLtMatmulAlgoCheck accepts it AND
its output bits equal the served expression (F.linear, or the candidate head's torch.matmul) on two probe inputs, AND a
must-differ plant (the same product summed over two K halves, each rounded to BF16) differs from the served bits on those
probes (else the probe is blind and the cell is refused). Every other call keeps its original path. One 'DGPIN ENGAGED v1'
line per process names what is engaged; 'DGPIN OFF v1 <why>' when nothing is.

Pins are specific to the cuBLASLt release they were searched on (``PINS`` is keyed by cublasLtGetVersion()); another
release gets no pins. The cuBLASLt library is the one torch loaded (found in /proc/self/maps), called through ctypes: no
compile step at boot. The call layout follows vLLM's lt_pin.py (Apache-2.0,
vllm/models/kimi_k3/nvidia/specialized_decode/lt_pin.py), and so does the pin hex format (8 uint64 words, each as 16 hex
digits, most significant first).

The dispatch composes with other words that wrap the same linears (c1lat's DGSKW, dflash_dgskw.py): each wrapper serves
its own rows and falls through to the apply it found, so the install order does not matter.

ARDROP (dv2 DV2R134.3, 12-02, default off): word SGLANG_DV2_DGPIN_ARDROP=1 (with SGLANG_DV2_DGPIN=1) drops the layer pins whose
GEMM wins alone but loses once the TP all-reduce after it is timed with it (ARDROP_CELLS: o_proj (7168, 3072) at 416 / 448 / 480
rows, the MLP down (7168, 3584) at 384 / 416 / 448 / 480). Those cells keep F.linear, which every pin already equals bit for bit.
One 'DGPIN ARDROP v1 dropped <n> cells ... kept ...' line per install names the cells it removed and the rows left for both weights.

DGPIN_FC (dv2 DV2R354.3, 12-07, default off): word SGLANG_DV2_DGPIN_FC=1 (with SGLANG_DV2_DGPIN=1) lets the drafter's top-level
context fc (module name exactly 'fc', weight [7168, 43008] on K3.1) take the table's rows for its weight shape. Why (dv2 dgap /
dauxtl on W1R5DL PROF100): at the E16 HT rows the fc runs the cuBLAS heuristic pick (nvjet 224x128 TNN, 261 us at 600 rows, about
1.4 PFLOP/s) at the head of the AUXEARLY aux chain, which the next draft joins on. The fc passes the same install checks as every
pin (AlgoCheck, bits equal to F.linear on the probes, plant differs) or stays on F.linear; FCHALF (dv2_fchalf.py) still serves its
own rows first and falls through here for the rest. Any other module named fc (for example inside the corrector) stays excluded.

ARDROP v2 (dv2 DV2R134.6, 12-02, default off): SGLANG_DV2_DGPIN_ARDROP=2 drops the same cells except the ones ARDROP2_REPIN lists
for the loaded cuBLASLt release (o_proj and the MLP down at 416 rows), which keep their rows with the listed pin instead: nvjet
algo 0x1d, which still wins with the all-reduce timed (dv2 arl9). A re-pinned cell passes the same install checks as every pin
(AlgoCheck, bits equal to F.linear on the probes, plant differs) or stays on F.linear. One 'DGPIN ARDROP v2 dropped <n> cells ...
repinned <m> cells ... kept ...' line per install. Any value other than 1 or 2 is off.
"""

import ctypes
import json
import logging
import os
import re
import sys

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

WORD = "SGLANG_DV2_DGPIN"
FC_WORD = "SGLANG_DV2_DGPIN_FC"  # 1: the top-level context fc takes the table rows of its weight shape (default 0: excluded)
TABLE_WORD = "SGLANG_DV2_DGPIN_TABLE"  # optional JSON file that replaces PINS (tests, a re-search)
SKIP_WORD = "SGLANG_DV2_DGPIN_SKIP"  # optional regex of module names to leave alone
LOG_CALLS_WORD = "SGLANG_DV2_DGPIN_LOG_CALLS"  # 1: print the first served call per (module, rows) (path proof in rigs)
ARDROP_WORD = "SGLANG_DV2_DGPIN_ARDROP"  # 1: leave ARDROP_CELLS on F.linear; 2: the same, but ARDROP2_REPIN's cells take its
# pins instead (default 0 = every pin in the table)
# (N, K) -> rows dropped under ARDROP_WORD. dv2 arl4 / arl5 (gpool rhea, 12-02; 4 ranks of one VR200 node, one CUDA graph of 10
# sites, each a GEMM then the TP4 all-reduce): pin minus F.linear a pinned site, ranks 0-3: down at 384 rows +1.18..+2.23 us;
# o_proj and down at 416 +0.62..+1.35, 448 +0.15..+0.47, 480 +0.42..+0.81 us, while the GEMM alone still wins at those rows.
ARDROP_CELLS = {(7168, 3072): (416, 448, 480), (7168, 3584): (384, 416, 448, 480)}
# ARDROP v2 (word 2): cuBLASLt version -> (N, K) -> rows -> descriptor hex that replaces the table's pin at that cell, which is then
# not dropped. dv2 arl9 (gpool rhea 20261202-072717-dv2-arl9-06bc; 4 ranks of one VR200 node, one CUDA graph of 10 sites, each a
# GEMM then the TP4 all-reduce, aligned timing): at 416 rows this pin on both shapes reads -0.70 us a graph site against F.linear
# (the table pins +0.41), 0 differing words against F.linear on the arl9 probes (dgpin4 candidate o1d_w1_s4 = d1d_w1_s4).
ARDROP2_HEX = ("0000001d000000420000000100000023000000000000000000040000000000010001fef1"
               "000000010000000e0000000e00000044000e000e0000000000000000")
ARDROP2_REPIN = {"130801": {(7168, 3072): {416: ARDROP2_HEX}, (7168, 3584): {416: ARDROP2_HEX}}}
BF16 = torch.bfloat16
# Not the drafter's decode GEMMs, or another lane's: the context projection fc (CTXSHARD), the corrector, embeddings.
EXCLUDE = re.compile(r"(^|\.)(lm_head|embed_tokens|corrector|prefix_gru|embed_proj|candidate_selector|fc)(\.|$)")

# cuBLASLt version -> "N,K" -> rows -> descriptor hex. Filled from the dgpin3 search (kit lanes/dv2/kit/dgpin3; each entry
# is the fastest pick that was bitwise equal to F.linear there and faster than it by more than the noise floor).
PINS = {
    "130801": {  # v1: dgpin3 gpool rhea 20261130-192948-dv2-dgpin3-c20a; v2 adds K7 buckets 40-60 from dgpin4 (same rule); v2.1 adds head rows 364 / 392 / 420 from dgpin5 (two-regime rule)
        "1792,7168": {
            "144": "0000000f000000420000000100000023000000000000000000030000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "192": "0000000f000000420000000100000023000000000000000000030000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "320": "0000000f000000420000000100000023000000000000000000070000000000020001fef1084800010000000e0000000e00000044000e000e0000000000000000",
            "352": "0000000f000000420000000100000023000000000000000000070000000000020001fef1084800010000000e0000000e00000044000e000e0000000000000000",
            "384": "0000000f000000420000000100000023000000000000000000070000000000020001fef1084800010000000e0000000e00000044000e000e0000000000000000",
            "416": "0000000f000000420000000100000023000000000000000000030000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "448": "0000000f000000420000000100000023000000000000000000030000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "480": "0000001b000000420000000100000023000000000000000000070000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
        },
        "2112,7168": {
            "128": "0000001b000000420000000400000023000000000000000200060000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "192": "0000000f000000420000000100000023000000000000000000030000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "352": "00000086000000420000000100000023000000000000000000070000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "384": "00000086000000420000000100000023000000000000000000070000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "416": "0000001b0000004200000001000000230000000000000000000c0000000000000001fef1084800010000000e0000000e00000044000e000e0000000000000000",
            "448": "0000001b0000004200000001000000230000000000000000000c0000000000000001fef1084800010000000e0000000e00000044000e000e0000000000000000",
            "480": "0000001b0000004200000001000000230000000000000000000c0000000000000001fef1084800010000000e0000000e00000044000e000e0000000000000000",
        },
        "4608,1536": {
            "192": "0000001b000000420000000100000023000000000000000000050000000000020001fef1084800010000000e0000000e00000044000e000e0000000000000000",
            "216": "0000001b000000420000000100000023000000000000000000050000000000020001fef1084800010000000e0000000e00000044000e000e0000000000000000",
            "288": "00000144000000420000000100000023000000000000000000060000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "320": "00000012000000420000000100000023000000000000000000040000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "352": "000000b7000000420000000100000023000000000000000000050000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "416": "00000021000000420000000100000023000000000000000000040000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "448": "0000001c000000420000000100000023000000000000000000050000000000020001fef1084800010000000e0000000e00000044000e000e0000000000000000",
        },
        "7168,3072": {
            "96": "00000086000000420000000100000023000000000000000000060000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "128": "00000086000000420000000100000023000000000000000000060000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "144": "000000b7000000420000000100000023000000000000000000050000000000000001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "256": "000000210000004200000001000000230000000000000000000b0000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "288": "00000021000000420000000100000023000000000000000000040000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "320": "00000014000000420000000100000023000000000000000000040000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "416": "000000b8000000420000000100000023000000000000000000050000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "448": "000000b8000000420000000100000023000000000000000000050000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "480": "000000b8000000420000000100000023000000000000000000050000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
        },
        "7168,3584": {
            "96": "00000086000000420000000100000023000000000000000000060000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "144": "000000b7000000420000000100000023000000000000000000050000000000000001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "256": "000000c1000000420000000100000023000000000000000000060000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "288": "00000021000000420000000100000023000000000000000000040000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "320": "00000014000000420000000100000023000000000000000000040000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "384": "000000d6000000420000000100000023000000000000000000050000000000000001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "416": "000000b8000000420000000100000023000000000000000000050000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "448": "000000b8000000420000000100000023000000000000000000050000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "480": "000000b8000000420000000100000023000000000000000000050000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
        },
        "7168,7168": {
            "96": "00000086000000420000000100000023000000000000000000060000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "128": "00000086000000420000000100000023000000000000000000060000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "144": "00000144000000420000000100000023000000000000000000040000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "192": "000000c1000000420000000100000023000000000000000000080000000000020001fef1086b00010000000e0000000e00000044000e000e0000000000000000",
            "288": "00000021000000420000000100000023000000000000000000040000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "320": "000000e2000000420000000100000023000000000000000000060000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "352": "00000015000000420000000100000023000000000000000000070000000000000001fef1084c00010000000e0000000e00000044000e000e0000000000000000",
            "384": "000000d6000000420000000100000023000000000000000000050000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
        },
        "40960,7168": {
            "80": "000000d4000000420000000100000023000000000000000000020000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "96": "000000dd000000420000000100000023000000000000000000040000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "144": "00000196000000420000000100000023000000000000000000040000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "160": "0000001d000000420000000100000023000000000000000000040000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "168": "00000199000000420000000100000023000000000000000000040000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "192": "00000020000000420000000100000023000000000000000000040000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "280": "000001a4000000420000000100000023000000000000000000040000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "288": "0000023c000000420000000100000023000000000000000000060000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "308": "000000d8000000420000000100000023000000000000000000070000000000000001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "320": "000000d8000000420000000100000023000000000000000000050000000000000001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "336": "000000d8000000420000000100000023000000000000000000050000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "352": "000000d8000000420000000100000023000000000000000000050000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "364": "000000d8000000420000000100000023000000000000000000070000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "392": "0000014b000000420000000100000023000000000000000000060000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "420": "0000014d000000420000000100000023000000000000000000030000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
        },
    },
}

_COMPUTE_32F, _R_32F, _R_16BF = 68, 0, 14
_DESC_TRANSA, _DESC_TRANSB, _OP_N, _OP_T = 3, 4, 0, 1


def enabled():
    return os.environ.get(WORD, "0") == "1"


def fc_enabled():
    return os.environ.get(FC_WORD, "0") == "1"


def ardrop_mode():
    """0 (off), 1 (ARDROP v1) or 2 (ARDROP v2) from SGLANG_DV2_DGPIN_ARDROP; any other value is off."""
    v = os.environ.get(ARDROP_WORD, "0")
    return int(v) if v in ("1", "2") else 0


def ardrop_enabled():
    return ardrop_mode() != 0


def _repin(version):
    """ARDROP v2's {(N, K): {rows: hex}} for this cuBLASLt version; {} under word 1 or for a release it has no pins for."""
    if ardrop_mode() != 2:
        return {}
    return ARDROP2_REPIN.get(str(version), {})


def ardrop(tab, version=None):
    """dv2 ARDROP: ``tab`` ({(N, K): {rows: hex}}) as a new dict (``tab`` itself is not changed) and the dropped cells as a sorted
    list of (N, K, rows); (tab, None) when the word is off. Word 1 removes ARDROP_CELLS. Word 2 removes them too, except the cells
    ARDROP2_REPIN lists for ``version`` (the cuBLASLt version): such a cell keeps its rows with the listed hex when the table has
    it, and is not added when the table lacks it."""
    if not ardrop_enabled():
        return tab, None
    repin = _repin(version)
    out, dropped = {}, []
    for nk, rows in tab.items():
        drop, rp = ARDROP_CELLS.get(nk, ()), repin.get(nk, {})
        out[nk] = {r: rp.get(r, h) for r, h in rows.items() if r not in drop or r in rp}
        dropped += [(nk[0], nk[1], r) for r in rows if r in drop and r not in rp]
    return out, sorted(dropped)


def _ardrop_line(tab, dropped, version=None):
    kept = " ".join("%d,%d@%s" % (nk[0], nk[1], ",".join(str(r) for r in sorted(tab.get(nk, {}))) or "-")
                    for nk in sorted(ARDROP_CELLS))
    if ardrop_mode() != 2:
        print("DGPIN ARDROP v1 dropped %d cells %s kept %s pid=%d"
              % (len(dropped), " ".join("%d,%d@%d" % c for c in dropped) or "-", kept, os.getpid()), file=sys.stderr,
              flush=True)
        return
    repin = _repin(version)
    rep = sorted((nk[0], nk[1], r) for nk, rows in repin.items() for r in rows if r in tab.get(nk, {}))
    ids = sorted(set("0x%x" % int(repin[(n, k)][r][:8], 16) for n, k, r in rep))
    print("DGPIN ARDROP v2 dropped %d cells %s repinned %d cells %s id %s kept %s cublasLt %s pid=%d"
          % (len(dropped), " ".join("%d,%d@%d" % c for c in dropped) or "-", len(rep), " ".join("%d,%d@%d" % c for c in rep) or "-",
             ",".join(ids) or "-", kept, version, os.getpid()), file=sys.stderr, flush=True)


class _Algo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _Heur(ctypes.Structure):
    _fields_ = [("algo", _Algo), ("workspaceSize", ctypes.c_size_t), ("state", ctypes.c_int), ("wavesCount", ctypes.c_float),
                ("reserved", ctypes.c_int * 4)]


def algo_from_hex(hexstr):
    if len(hexstr) != 128:
        raise ValueError("cuBLASLt algorithm descriptor of %d hex digits" % len(hexstr))
    a = _Algo()
    for i in range(8):
        a.data[i] = int(hexstr[16 * i: 16 * i + 16], 16)
    return a


def algo_to_hex(a):
    return "".join("%016x" % a.data[i] for i in range(8))


class _Lt:
    """The process's cuBLASLt (the copy torch loaded), one handle."""

    _inst = None

    @classmethod
    def get(cls):
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def __init__(self):
        torch.cuda.current_blas_handle()  # makes torch load cuBLAS / cuBLASLt now
        path = None
        try:
            with open("/proc/self/maps") as f:
                for line in f:
                    if "libcublasLt.so" in line:
                        path = line.split()[-1]
                        break
        except OSError:
            path = None
        self.path = path or "libcublasLt.so"
        lib = ctypes.CDLL(self.path)
        vp, u64, i64, i32 = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int64, ctypes.c_int
        lib.cublasLtGetVersion.restype = ctypes.c_size_t
        lib.cublasLtCreate.argtypes = [ctypes.POINTER(vp)]
        lib.cublasLtMatmulDescCreate.argtypes = [ctypes.POINTER(vp), i32, i32]
        lib.cublasLtMatmulDescSetAttribute.argtypes = [vp, i32, vp, ctypes.c_size_t]
        lib.cublasLtMatrixLayoutCreate.argtypes = [ctypes.POINTER(vp), i32, u64, u64, i64]
        lib.cublasLtMatmulAlgoCheck.argtypes = [vp, vp, vp, vp, vp, vp, ctypes.POINTER(_Algo), ctypes.POINTER(_Heur)]
        lib.cublasLtMatmul.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ctypes.POINTER(_Algo), vp,
                                       ctypes.c_size_t, vp]
        for fn in ("cublasLtCreate", "cublasLtMatmulDescCreate", "cublasLtMatmulDescSetAttribute", "cublasLtMatrixLayoutCreate",
                   "cublasLtMatmulAlgoCheck", "cublasLtMatmul"):
            getattr(lib, fn).restype = i32
        self.lib = lib
        self.version = int(lib.cublasLtGetVersion())
        h = vp()
        self._ok(lib.cublasLtCreate(ctypes.byref(h)), "cublasLtCreate")
        self.handle = h
        self._alpha = ctypes.c_float(1.0)
        self._beta = ctypes.c_float(0.0)

    @staticmethod
    def _ok(st, what):
        if st != 0:
            raise RuntimeError("%s failed: cublasStatus %d" % (what, st))

    def plan(self, m, n, k):
        """Descriptors for out[m, n] = x[m, k] @ w[n, k]^T, all row-major contiguous (kept alive by the caller)."""
        lib, vp = self.lib, ctypes.c_void_p
        op, a, b, c = vp(), vp(), vp(), vp()
        self._ok(lib.cublasLtMatmulDescCreate(ctypes.byref(op), _COMPUTE_32F, _R_32F), "MatmulDescCreate")
        ta, tb = ctypes.c_int(_OP_T), ctypes.c_int(_OP_N)
        self._ok(lib.cublasLtMatmulDescSetAttribute(op, _DESC_TRANSA, ctypes.byref(ta), 4), "DescSetAttribute TRANSA")
        self._ok(lib.cublasLtMatmulDescSetAttribute(op, _DESC_TRANSB, ctypes.byref(tb), 4), "DescSetAttribute TRANSB")
        self._ok(lib.cublasLtMatrixLayoutCreate(ctypes.byref(a), _R_16BF, k, n, k), "LayoutCreate A")
        self._ok(lib.cublasLtMatrixLayoutCreate(ctypes.byref(b), _R_16BF, k, m, k), "LayoutCreate B")
        self._ok(lib.cublasLtMatrixLayoutCreate(ctypes.byref(c), _R_16BF, n, m, n), "LayoutCreate C")
        return (op, a, b, c)

    def check(self, plan, algo):
        """Workspace bytes the algorithm needs for this plan, or -1 when cuBLASLt refuses it."""
        op, a, b, c = plan
        r = _Heur()
        st = self.lib.cublasLtMatmulAlgoCheck(self.handle, op, a, b, c, c, ctypes.byref(algo), ctypes.byref(r))
        if st != 0 or r.state != 0:
            return -1
        return int(r.workspaceSize)

    def gemm(self, plan, algo, out, x, w, ws, ws_bytes):
        op, a, b, c = plan
        st = self.lib.cublasLtMatmul(self.handle, op, ctypes.byref(self._alpha), ctypes.c_void_p(w.data_ptr()), a,
                                     ctypes.c_void_p(x.data_ptr()), b, ctypes.byref(self._beta), ctypes.c_void_p(out.data_ptr()),
                                     c, ctypes.c_void_p(out.data_ptr()), c, ctypes.byref(algo),
                                     ctypes.c_void_p(ws.data_ptr() if ws_bytes else 0), ws_bytes,
                                     ctypes.c_void_p(torch.cuda.current_stream(out.device).cuda_stream))
        self._ok(st, "cublasLtMatmul")


def ndiff(a, b):
    return int((a.view(torch.int16) != b.view(torch.int16)).sum().item())


def probes(rows, k, device, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return [torch.randn(rows, k, generator=g).to(device=device, dtype=BF16)]


def served_linear(x, w):
    return torch.nn.functional.linear(x, w)


def served_matmul(x, w):
    return torch.matmul(x, w.T)


def plant(x, w):
    """Must differ from the served bits: the product over two K halves, each rounded to BF16, then summed."""
    h = x.shape[1] // 2
    return (torch.nn.functional.linear(x[:, :h], w[:, :h]).float() + torch.nn.functional.linear(x[:, h:], w[:, h:]).float()).to(BF16)


class Pinned:
    """Pins of one weight [N, K] (BF16, contiguous) for the rows that passed the checks; try_run(x) or None."""

    def __init__(self, lt, w, name):
        self.lt, self.w, self.name = lt, w, name
        self.n, self.k = int(w.shape[0]), int(w.shape[1])
        self.plans, self.algos, self.ws_need = {}, {}, {}
        self.ws = None
        self.logged = set()
        self.log_calls = os.environ.get(LOG_CALLS_WORD, "0") == "1"

    def add(self, rows, hexstr, served, seeds=(11, 12)):
        """Engage ``rows`` when the pin passes AlgoCheck, bits vs ``served`` on every probe, and the plant differs."""
        algo = algo_from_hex(hexstr)
        plan = self.lt.plan(rows, self.n, self.k)
        need = self.lt.check(plan, algo)
        if need < 0:
            return "algo_check_refused"
        ws = torch.empty(max(need, 1), dtype=torch.uint8, device=self.w.device)
        bad, seen = 0, 0
        for s in seeds:
            for x in probes(rows, self.k, self.w.device, s):
                ref = served(x, self.w)
                out = torch.empty(rows, self.n, dtype=BF16, device=self.w.device)
                self.lt.gemm(plan, algo, out, x, self.w, ws, need)
                bad += ndiff(out, ref)
                seen += ndiff(plant(x, self.w), ref)
        if seen == 0:
            return "probe_blind"
        if bad:
            return "bits_differ %d" % bad
        self.plans[rows], self.algos[rows], self.ws_need[rows] = plan, algo, need
        if self.ws is None or self.ws.numel() < max(need, 1):
            self.ws = torch.empty(max(need, 1), dtype=torch.uint8, device=self.w.device)
        return None

    def try_run(self, x, bias=None, out=None):
        if (bias is not None or x.dim() != 2 or x.dtype is not BF16 or not x.is_contiguous() or x.shape[1] != self.k
                or x.data_ptr() % 16):
            return None
        rows = int(x.shape[0])
        plan = self.plans.get(rows)
        if plan is None or x.device != self.w.device:
            return None
        if out is None:  # else a [rows, N] BF16 contiguous view (SGLANG_K31_GRAPH_SHARED_OUT)
            out = torch.empty(rows, self.n, dtype=BF16, device=x.device)
        self.lt.gemm(plan, self.algos[rows], out, x, self.w, self.ws, self.ws_need[rows])
        if self.log_calls and rows not in self.logged:
            self.logged.add(rows)
            print("DGPIN CALL %s rows=%d N=%d K=%d pid=%d" % (self.name, rows, self.n, self.k, os.getpid()), file=sys.stderr,
                  flush=True)
        return out


def _table(lt):
    path = os.environ.get(TABLE_WORD, "")
    src = PINS
    if path:
        with open(path) as f:
            src = json.load(f)
    tab = src.get(str(lt.version)) or src.get(lt.version) or {}
    return {tuple(int(v) for v in nk.split(",")): {int(r): h for r, h in rows.items()} for nk, rows in tab.items()}


def _linear_weight(mod):
    qm = getattr(mod, "quant_method", None)
    w = getattr(mod, "weight", None)
    if qm is not None and type(qm).__name__ == "UnquantizedLinearMethod" and isinstance(w, torch.Tensor):
        return "qm", w
    if type(mod) is nn.Linear and mod.bias is None:
        return "lin", mod.weight
    return None, None


def _eligible(w):
    return w.dim() == 2 and w.dtype is BF16 and w.is_cuda and w.is_contiguous() and w.data_ptr() % 16 == 0


def _attach(mod, kind, pinned):
    if kind == "qm":
        qm = mod.quant_method
        orig = qm.apply

        def apply(layer, x, bias=None, *args, **kwargs):
            if layer is mod and not args and not kwargs:
                out = pinned.try_run(x, bias)
                if out is not None:
                    return out
            return orig(layer, x, bias, *args, **kwargs)

        qm.__dict__.setdefault("_dgpin_orig_apply", qm.__dict__.get("apply"))
        qm.apply = apply
    else:
        orig = mod.forward

        def forward(x):
            out = pinned.try_run(x)
            return out if out is not None else orig(x)

        mod.__dict__.setdefault("_dgpin_orig_forward", mod.__dict__.get("forward"))
        mod.forward = forward
    mod._dgpin = pinned


def uninstall(model):
    """Restore every linear install() changed and drop the head pins (A/B in one process)."""
    for _, mod in model.named_modules():
        if getattr(mod, "_dgpin", None) is None:
            continue
        qm = getattr(mod, "quant_method", None)
        if qm is not None and "_dgpin_orig_apply" in qm.__dict__:
            prev = qm.__dict__.pop("_dgpin_orig_apply")
            if prev is None:
                del qm.apply
            else:
                qm.apply = prev
        if "_dgpin_orig_forward" in mod.__dict__:
            prev = mod.__dict__.pop("_dgpin_orig_forward")
            if prev is None:
                del mod.forward
            else:
                mod.forward = prev
        del mod._dgpin
    head = getattr(model, "lm_head", None)
    if head is not None and getattr(head, "_dgpin_head", None) is not None:
        del head._dgpin_head


def _report(model, key, engaged, refused):
    rep = getattr(model, "_dgpin_report", None) or {"engaged": {}, "refused": {}}
    rep["engaged"].update(engaged)
    rep["refused"].update(refused)
    model._dgpin_report = rep
    cells = sorted({r for v in rep["engaged"].values() for r in v})
    print("DGPIN ENGAGED v1 %s %d weights rows %s refused %d cublasLt %d pid=%d"
          % (key, len(engaged), ",".join(str(r) for r in cells), len(refused), _Lt.get().version, os.getpid()),
          file=sys.stderr, flush=True)
    logger.info("DGPIN %s engaged %s refused %s", key, engaged, refused)


def _start(force):
    if not (force or enabled()):
        return None, None
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        print("DGPIN OFF v1 install_during_capture pid=%d" % os.getpid(), file=sys.stderr, flush=True)
        return None, None
    try:
        lt = _Lt.get()
        tab = _table(lt)
    except Exception as exc:  # noqa: BLE001
        print("DGPIN OFF v1 cublaslt_unavailable %r pid=%d" % (exc, os.getpid()), file=sys.stderr, flush=True)
        return None, None
    if not tab:
        print("DGPIN OFF v1 no_pins_for_cublaslt %d pid=%d" % (lt.version, os.getpid()), file=sys.stderr, flush=True)
        return None, None
    return lt, tab


@torch.no_grad()
def install(model, *, force=False):
    """Check and attach the layer pins of a loaded DFlash draft model; returns {module: [rows]} engaged, or None."""
    lt, tab = _start(force)
    if lt is None:
        return None
    tab, dropped = ardrop(tab, lt.version)
    if dropped is not None:
        _ardrop_line(tab, dropped, lt.version)
    skip = os.environ.get(SKIP_WORD, "")
    fc_on = fc_enabled()
    engaged, refused = {}, {}
    for name, mod in model.named_modules():
        if ((EXCLUDE.search(name) and not (fc_on and name == "fc")) or (skip and re.search(skip, name))
                or getattr(mod, "_dgpin", None) is not None):
            continue
        kind, w = _linear_weight(mod)
        if kind is None or not _eligible(w):
            continue
        rows_pins = tab.get((int(w.shape[0]), int(w.shape[1])))
        if not rows_pins:
            continue
        p = Pinned(lt, w, name)
        for r, hx in sorted(rows_pins.items()):
            why = p.add(r, hx, served_linear)
            if why is not None:
                refused["%s@%d" % (name, r)] = why
        if p.plans:
            _attach(mod, kind, p)
            engaged[name] = sorted(p.plans)
    _report(model, "layers", engaged, refused)
    return engaged


@torch.no_grad()
def attach_head(model, lm_head, num_org, *, force=False, served=None, key="head"):
    """Pins for the draft candidate head (torch.matmul(hidden, lm_head.weight[:num_org].T)); outside graph capture.
    dv2 DGPIN-CORR (DV2R132.38): ``served`` is the product the pins must match bit for bit (default the selector's matmul;
    the corrector passes served_linear, its F.linear), ``key`` names the ENGAGED line."""
    if getattr(lm_head, "_dgpin_head", None) is not None:
        return lm_head._dgpin_head
    lt, tab = _start(force)
    if lt is None:
        return None
    w = getattr(lm_head, "weight", None)
    if not isinstance(w, torch.Tensor) or not _eligible(w):
        print("DGPIN OFF v1 head_not_eligible pid=%d" % os.getpid(), file=sys.stderr, flush=True)
        return None
    w = w[:num_org]
    rows_pins = tab.get((int(w.shape[0]), int(w.shape[1]))) or {}
    p = Pinned(lt, w, "candidate_head")
    refused = {}
    for r, hx in sorted(rows_pins.items()):
        why = p.add(r, hx, served or served_matmul)
        if why is not None:
            refused["candidate_head@%d" % r] = why
    engaged = {"candidate_head": sorted(p.plans)} if p.plans else {}
    if p.plans:
        lm_head._dgpin_head = p
    _report(model, key, engaged, refused)
    return p if p.plans else None


def head_logits(lm_head, hidden, num_org):
    """The pinned candidate-head product, or None (the caller keeps its torch.matmul)."""
    p = getattr(lm_head, "_dgpin_head", None)
    if p is None or p.n != num_org:
        return None
    return p.try_run(hidden)
