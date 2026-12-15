"""dv2 FCHALF v0.1: the DFlash drafter's replicated context fc as two column halves, each with the full fc's served cuBLASLt
algorithm pinned (default off).

Word SGLANG_DV2_FCHALF=1 (dv2 DV2R233.6, 12-04, Claude Code; kit lanes/dv2/kit/fchalfw). Why (M, dv2 svgate / dgfc / fchalf): at the
MID rows 80-96 the served fc (out [rows, 7168] = x [rows, 43008] @ W^T) is nvjet 192x160 split-K 8, 304 CTAs on 212 SMs at one CTA an
SM. It runs on the aux stream beside the target's verify-sampling chain, which waits for its first wave (about 30 us a MID step). Each
half here runs the same kernel with the same split-K partition of K, so every output element keeps its summation order and the bits
stay those of F.linear, while a half launches 152 CTAs and leaves SMs free for the main stream.

Nothing is trusted blindly. At install a row count serves only when cublasLtMatmulAlgoCheck accepts its descriptor for the half shape
(N 3584, output leading dimension 7168) AND the two halves' bits equal F.linear(x, fc.weight) on two probe inputs AND DGPIN's
must-differ plant differs from F.linear on those probes (else the probe is blind and the row is refused). Every other row count, and
any input that is not a contiguous 2-D BF16 tensor, keeps F.linear. One 'DV2 FCHALF ENGAGED v0.1 ...' line per process names the rows
it serves and the rows it refused; 'DV2 FCHALF OFF v0.1 <why>' when nothing is engaged. SGLANG_DV2_FCHALF_LOG_CALLS=1 prints the first
served call per row count ('DV2 FCHALF CALL rows=<r>'), the path proof in rigs. SGLANG_DV2_FCHALF_TABLE=<json file> replaces PINS
({"<cuBLASLt version>": {"<rows>": "<descriptor hex>"}}).

The halves use their own workspace buffer (split-K needs one), allocated at install, so no other pinned GEMM can race on it. The
cuBLASLt caller, the descriptor hex format, the probes and the plant are DGPIN's (dflash_dgpin.py; layout after vLLM lt_pin.py,
Apache-2.0).
"""

import ctypes
import json
import os
import sys

import torch
import torch.nn as nn

from sglang.srt.models import dflash_dgpin as dg

WORD = "SGLANG_DV2_FCHALF"
TABLE_WORD = "SGLANG_DV2_FCHALF_TABLE"
LOG_CALLS_WORD = "SGLANG_DV2_FCHALF_LOG_CALLS"
VERSION = "v0.1"

# cuBLASLt version -> rows -> the full fc's heuristic descriptor at those rows (what F.linear runs). Filled from dv2 fchalf
# (gpool rhea 20261204-035845-dv2-fchalf-8115): rows where the served pick launches more CTAs than the GPU has SMs and the pinned
# halves were bitwise equal to F.linear on 6 probes.
PINS = {
    "130801": {  # fchalf: served pick grid 304-320 (two waves) -> halves 160 CTAs each, bitwise on 6 probes; 8-32 / 104-128 left out
        "40": "000001cc000000420000000800000023000000000000000200040000000000010001fef1083e00010000000e0000000e00000044000e000e0000000000000000",
        "48": "000001cc000000420000000800000023000000000000000200040000000000010001fef1083e00010000000e0000000e00000044000e000e0000000000000000",
        "56": "000001cc000000420000000800000023000000000000000200040000000000010001fef1083e00010000000e0000000e00000044000e000e0000000000000000",
        "64": "000001cc000000420000000800000023000000000000000200040000000000010001fef1083e00010000000e0000000e00000044000e000e0000000000000000",
        "72": "000001d1000000420000000800000023000000000000000200030000000000030001fef1083e00010000000e0000000e00000044000e000e0000000000000000",
        "80": "000001d1000000420000000800000023000000000000000200030000000000030001fef1083e00010000000e0000000e00000044000e000e0000000000000000",
        "88": "000001d1000000420000000800000023000000000000000200030000000000030001fef1083e00010000000e0000000e00000044000e000e0000000000000000",
        "96": "000001d1000000420000000800000023000000000000000200030000000000030001fef1083e00010000000e0000000e00000044000e000e0000000000000000",
    },
}


def enabled():
    return os.environ.get(WORD, "0") == "1"


def _say(msg):
    print(msg + " pid=%d" % os.getpid(), file=sys.stderr, flush=True)


def _plan(lt, m, n, k, ldd):
    """Descriptors for out[m, n] (row stride ldd) = x[m, k] @ w[n, k]^T (kept alive by the caller)."""
    lib, vp = lt.lib, ctypes.c_void_p
    op, a, b, c = vp(), vp(), vp(), vp()
    lt._ok(lib.cublasLtMatmulDescCreate(ctypes.byref(op), dg._COMPUTE_32F, dg._R_32F), "MatmulDescCreate")
    ta, tb = ctypes.c_int(dg._OP_T), ctypes.c_int(dg._OP_N)
    lt._ok(lib.cublasLtMatmulDescSetAttribute(op, dg._DESC_TRANSA, ctypes.byref(ta), 4), "DescSetAttribute TRANSA")
    lt._ok(lib.cublasLtMatmulDescSetAttribute(op, dg._DESC_TRANSB, ctypes.byref(tb), 4), "DescSetAttribute TRANSB")
    lt._ok(lib.cublasLtMatrixLayoutCreate(ctypes.byref(a), dg._R_16BF, k, n, k), "LayoutCreate A")
    lt._ok(lib.cublasLtMatrixLayoutCreate(ctypes.byref(b), dg._R_16BF, k, m, k), "LayoutCreate B")
    lt._ok(lib.cublasLtMatrixLayoutCreate(ctypes.byref(c), dg._R_16BF, n, m, ldd), "LayoutCreate C")
    return (op, a, b, c)


class FcHalf:
    """The fc weight [N, K] (BF16, contiguous, N even) run as rows 0..N/2-1 and N/2..N-1 into the output's column halves."""

    def __init__(self, lt, w):
        self.lt, self.w = lt, w
        self.n, self.k = int(w.shape[0]), int(w.shape[1])
        self.nh = self.n // 2
        self.w0, self.w1 = w[: self.nh], w[self.nh:]
        self.plans, self.algos, self.need = {}, {}, {}
        self.ws = None
        self.logged = set()
        self.log_calls = os.environ.get(LOG_CALLS_WORD, "0") == "1"

    def _halves(self, out, x, plan, algo, ws, need):
        self.lt.gemm(plan, algo, out[:, : self.nh], x, self.w0, ws, need)
        self.lt.gemm(plan, algo, out[:, self.nh:], x, self.w1, ws, need)

    def add(self, rows, hexstr, seeds=(11, 12)):
        """Engage ``rows`` when the descriptor passes AlgoCheck, the halves' bits equal F.linear, and the plant differs."""
        algo = dg.algo_from_hex(hexstr)
        plan = _plan(self.lt, rows, self.nh, self.k, self.n)
        need = self.lt.check(plan, algo)
        if need < 0:
            return "algo_check_refused"
        ws = torch.empty(max(need, 1), dtype=torch.uint8, device=self.w.device)
        bad, seen = 0, 0
        for s in seeds:
            for x in dg.probes(rows, self.k, self.w.device, s):
                ref = dg.served_linear(x, self.w)
                out = torch.empty(rows, self.n, dtype=dg.BF16, device=self.w.device)
                self._halves(out, x, plan, algo, ws, need)
                bad += dg.ndiff(out, ref)
                seen += dg.ndiff(dg.plant(x, self.w), ref)
        if seen == 0:
            return "probe_blind"
        if bad:
            return "bits_differ %d" % bad
        self.plans[rows], self.algos[rows], self.need[rows] = plan, algo, need
        if self.ws is None or self.ws.numel() < max(need, 1):
            self.ws = torch.empty(max(need, 1), dtype=torch.uint8, device=self.w.device)
        return None

    def run(self, x):
        """The fc output for an engaged row count, or None (the caller then runs F.linear)."""
        if x.dim() != 2 or x.dtype is not dg.BF16 or not x.is_contiguous() or int(x.shape[1]) != self.k or x.data_ptr() % 16:
            return None
        rows = int(x.shape[0])
        plan = self.plans.get(rows)
        if plan is None or x.device != self.w.device:
            return None
        out = torch.empty(rows, self.n, dtype=dg.BF16, device=x.device)
        self._halves(out, x, plan, self.algos[rows], self.ws, self.need[rows])
        if self.log_calls and rows not in self.logged:
            self.logged.add(rows)
            _say("DV2 FCHALF CALL rows=%d N=%d K=%d" % (rows, self.n, self.k))
        return out


def _table(lt):
    path = os.environ.get(TABLE_WORD, "")
    tab = PINS
    if path:
        with open(path) as f:
            tab = json.load(f)
    return {int(r): h for r, h in (tab.get(str(lt.version)) or {}).items()}


def install(model):
    """Attach model._dv2_fchalf (an FcHalf) when the word is on and at least one row count passes its checks; else None."""
    if not enabled():
        return None
    try:
        fc = getattr(model, "fc", None)
        why = None
        if getattr(model, "quantizable", False):
            why = "quantizable fc"
        elif getattr(model, "fc_tp_columns", None) is not None:
            why = "TP-split fc"
        elif not isinstance(fc, nn.Linear) or fc.bias is not None:
            why = "fc is not a bias-free nn.Linear"
        else:
            w = fc.weight
            if w.dtype is not dg.BF16 or not w.is_cuda or w.dim() != 2 or not w.is_contiguous() or int(w.shape[0]) % 2:
                why = "fc weight is not a contiguous BF16 CUDA matrix with an even row count"
        if why is not None:
            _say("DV2 FCHALF OFF %s %s" % (VERSION, why))
            return None
        lt = dg._Lt.get()
        tab = _table(lt)
        if not tab:
            _say("DV2 FCHALF OFF %s no rows for cuBLASLt %d" % (VERSION, lt.version))
            return None
        fh = FcHalf(lt, fc.weight.detach())
        engaged, refused = [], []
        for rows in sorted(tab):
            r = fh.add(rows, tab[rows])
            if r is None:
                engaged.append(rows)
            else:
                refused.append("%d:%s" % (rows, r.replace(" ", "_")))
        if not engaged:
            _say("DV2 FCHALF OFF %s every row refused %s cuBLASLt %d" % (VERSION, " ".join(refused), lt.version))
            return None
        model._dv2_fchalf = fh
        _say("DV2 FCHALF ENGAGED %s rows=%s refused=%s N=%d K=%d ws=%d cuBLASLt %d"
             % (VERSION, ",".join(str(r) for r in engaged), " ".join(refused) or "-", fh.n, fh.k, fh.ws.numel(), lt.version))
        return fh
    except Exception as e:  # noqa: BLE001 - never break model load; the fc keeps F.linear
        _say("DV2 FCHALF OFF %s install error %r" % (VERSION, e))
        return None
