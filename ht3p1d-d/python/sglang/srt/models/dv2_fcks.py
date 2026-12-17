"""dv2 FCKS v0.1: the DFlash drafter's replicated context fc as a K-split TGV GEMM into FP32 slabs plus one slab-sum kernel
(default off).

Word SGLANG_DV2_FCKS=1 (dv2 DV2R334.8, 12-06, Claude Code; kit lanes/dv2/kit/fcksu). Why (M, dv2 auxgemm / tgvfc 12-06): at the MID
rows the fc (out [rows, 7168] = x [rows, 43008] @ W^T) runs on the aux stream as FCHALF v0.2's two column halves, each the full fc's
cuBLASLt pick (nvjet split-K S, 84-96 CTAs) plus a cublasLt splitKreduce launch; the halves take about 102 us at 192 rows (M). The
drafter's ACC phase waits on this chain (R41 C43: s27 idles 26.4-27.1 us a window, M). tgvfc showed that FlashInfer's TGV GEMM (the
KSFOLD form, dflash_ksfold.split_gemm) at the served split S, with the S FP32 slabs summed in slab order ((p0 + p1) + p2 ...) and
rounded once to BF16, gives F.linear's bits at rows 64 / 192 / 224 / 256 (0 differing elements, full fc and half), and that the
(128, 192) S3 half runs 45.1 us on 84 CTAs at 192 rows against about 48 us + reduce for the served half.

Here, for a table row count, each of H column blocks of W (H = 2: FCHALF's halves, 84 / 112 CTAs each; H = 1: the whole fc in one
launch) runs as one TGV launch into its slabs of one FP32 buffer [H, S, rows, N / H], then ONE Triton kernel sums the S slabs of every
element in slab order in FP32 and rounds once to BF16 into [rows, N]: the two splitKreduce launches become one. hidden_norm then runs
unchanged on the result, so the drafter sees F.linear's bits.

Nothing is trusted blindly. At install a row serves only when its TGV tile compiles, K % S == 0 and N % H == 0, AND its output equals
F.linear(x, fc.weight) bit for bit on two probe inputs, AND two must-differ plants differ from F.linear on those probes (the slabs
summed in reverse order, which tests that the probe sees summation order; DGPIN's K-halves plant), else the row is refused. Every
other row count, and any input that is not a contiguous, 32-byte aligned 2-D BF16 CUDA tensor with K columns, returns None and the
caller keeps its path (FCHALF if engaged for that row, else F.linear). One 'DV2 FCKS ENGAGED v0.1 ...' line per process names the
rows it serves, their forms and the rows it refused; 'DV2 FCKS OFF v0.1 <why>' when nothing is engaged.
SGLANG_DV2_FCKS_LOG_CALLS=1 prints the first served call per row count ('DV2 FCKS CALL rows=<r> ...'), the path proof in rigs.
SGLANG_DV2_FCKS_TABLE=<json file> replaces TABLE ({"<rows>": [cta_m, cta_n, stages, S, H], ...}).

Sync: none new. Plain launches in stream order on the caller's stream (TGV launched without PDL, as KSFOLD does; the sum kernel is a
plain Triton launch that reads the slabs after both GEMM grids). The slab buffer and the output are allocated per call on the
caller's stream (torch caching allocator; a CUDA graph capture takes them from its pool), so no buffer is shared between calls.
"""

import json
import os
import sys

import torch
import torch.nn as nn
import triton
import triton.language as tl

from sglang.srt.models import dflash_dgpin as dg
from sglang.srt.models import dflash_ksfold as ksf

WORD = "SGLANG_DV2_FCKS"
TABLE_WORD = "SGLANG_DV2_FCKS_TABLE"
LOG_CALLS_WORD = "SGLANG_DV2_FCKS_LOG_CALLS"
VERSION = "v0.1"

# rows -> (cta_m, cta_n, stages, S, H). dv2 tgvfc 12-06 (M, hecate0327): the fastest bitwise TGV half at the served split with at most
# the served half's CTA count. 192: (128,192) S3 84 CTAs 45.1 us (served half about 48 + reduce); 256: (128,256) S4 112 CTAs 50.1 us
# (FCHALF v0.2 at 256: 109.0 us for both halves with reduces, auxgemm). 224 / 240 are left out: no TGV half there beat the served
# half at 84 CTAs ((128,256) S3 62.3 us; (128,128) S3 41.8 us needs 168 CTAs).
TABLE = {
    192: (128, 192, 4, 3, 2),
    256: (128, 256, 3, 4, 2),
}

_BLOCK = 1024


@triton.jit
def _fcks_sum_kernel(P, OUT, R, NH, N, S: tl.constexpr, BLOCK: tl.constexpr, REVERSE: tl.constexpr):
    """OUT[r, c] (BF16, [R, N] contiguous) = BF16(((P[h, 0, r, j] + P[h, 1, r, j]) + ...) + P[h, S-1, r, j]) in FP32, with
    h = c // NH, j = c % NH and P FP32 [H, S, R, NH] contiguous. REVERSE (unit plant only) sums the slabs in reverse order."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < R * N
    r = offs // N
    c = offs % N
    h = c // NH
    j = c % NH
    base = (h * S * R + r) * NH + j
    step = R * NH
    if REVERSE:
        acc = tl.load(P + base + (S - 1) * step, mask=mask, other=0.0)
        for i in tl.static_range(1, S):
            acc = acc + tl.load(P + base + (S - 1 - i) * step, mask=mask, other=0.0)
    else:
        acc = tl.load(P + base, mask=mask, other=0.0)
        for s in tl.static_range(1, S):
            acc = acc + tl.load(P + base + s * step, mask=mask, other=0.0)
    tl.store(OUT + offs, acc.to(tl.bfloat16), mask=mask)


def enabled():
    return os.environ.get(WORD, "0") == "1"


def _say(msg):
    print(msg + " pid=%d" % os.getpid(), file=sys.stderr, flush=True)


class FcKs:
    """The fc weight [N, K] (BF16, contiguous) as H column blocks, each a K-split TGV GEMM into FP32 slabs, plus one slab sum."""

    def __init__(self, w, arch):
        self.w, self.arch = w, arch
        self.n, self.k = int(w.shape[0]), int(w.shape[1])
        self.forms = {}  # rows -> (f, S, H, (cta_m, cta_n, stages))
        self.logged = set()
        self.log_calls = os.environ.get(LOG_CALLS_WORD, "0") == "1"

    def _slabs(self, x, f, S, H):
        R = int(x.shape[0])
        nh = self.n // H
        P = torch.empty(H * S * R * nh, dtype=torch.float32, device=x.device)
        for h in range(H):
            ksf.split_gemm(f, x, self.w[h * nh:(h + 1) * nh], P[h * S * R * nh:(h + 1) * S * R * nh], S)
        return P

    def _sum(self, P, R, S, H, reverse=False):
        out = torch.empty(R, self.n, dtype=dg.BF16, device=P.device)
        grid = (triton.cdiv(R * self.n, _BLOCK),)
        _fcks_sum_kernel[grid](P, out, R, self.n // H, self.n, S=S, BLOCK=_BLOCK, REVERSE=bool(reverse))
        return out

    def add(self, rows, ent, seeds=(11, 12)):
        """Engage ``rows`` with form ``ent`` when the tile compiles, the output's bits equal F.linear and both plants differ."""
        cta_m, cta_n, st, S, H = (int(v) for v in ent)
        if S < 1 or H not in (1, 2) or self.k % S or self.n % H:
            return "bad_form"
        try:
            f = ksf.compiled_for((cta_m, cta_n, st), self.arch, self.w.device)
        except Exception as e:  # noqa: BLE001 - a tile that does not compile keeps the caller's path
            return "compile_%s" % type(e).__name__
        bad, seen_rev, seen_kh = 0, 0, 0
        for s in seeds:
            for x in dg.probes(rows, self.k, self.w.device, s):
                ref = dg.served_linear(x, self.w)
                P = self._slabs(x, f, S, H)
                bad += dg.ndiff(self._sum(P, rows, S, H), ref)
                seen_rev += dg.ndiff(self._sum(P, rows, S, H, reverse=True), ref) if S > 1 else 0
                seen_kh += dg.ndiff(dg.plant(x, self.w), ref)
        if (S > 1 and seen_rev == 0) or seen_kh == 0:
            return "probe_blind"
        if bad:
            return "bits_differ %d" % bad
        self.forms[rows] = (f, S, H, (cta_m, cta_n, st))
        return None

    def run(self, x):
        """The fc output for an engaged row count, or None (the caller then keeps its path)."""
        if (not x.is_cuda or x.dim() != 2 or x.dtype is not dg.BF16 or not x.is_contiguous() or int(x.shape[1]) != self.k
                or x.data_ptr() % 32 or x.device != self.w.device):
            return None
        rows = int(x.shape[0])
        form = self.forms.get(rows)
        if form is None:
            return None
        f, S, H, tile = form
        out = self._sum(self._slabs(x, f, S, H), rows, S, H)
        if self.log_calls and rows not in self.logged:
            self.logged.add(rows)
            _say("DV2 FCKS CALL rows=%d S=%d H=%d tile=%s N=%d K=%d" % (rows, S, H, "x".join(str(t) for t in tile), self.n, self.k))
        return out


def _table():
    path = os.environ.get(TABLE_WORD, "")
    if not path:
        return dict(TABLE)
    with open(path) as fh:
        tab = json.load(fh)
    return {int(r): tuple(int(v) for v in e) for r, e in tab.items()}


def install(model):
    """Attach model._dv2_fcks (an FcKs) when the word is on and at least one row count passes its checks; else None."""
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
            if w.dtype is not dg.BF16 or not w.is_cuda or w.dim() != 2 or not w.is_contiguous() or w.data_ptr() % 32:
                why = "fc weight is not a contiguous, 32-byte aligned BF16 CUDA matrix"
        if why is None and ksf._tgv() is None:
            why = "TGV unavailable: %s" % ksf._TGV.get("why")
        if why is not None:
            _say("DV2 FCKS OFF %s %s" % (VERSION, why))
            return None
        tab = _table()
        w = fc.weight.detach()
        arch = "sm_%d%d" % torch.cuda.get_device_capability(w.device)
        fk = FcKs(w, arch)
        engaged, refused = [], []
        for rows in sorted(tab):
            r = fk.add(rows, tab[rows])
            if r is None:
                engaged.append(rows)
            else:
                refused.append("%d:%s" % (rows, r.replace(" ", "_")))
        if not engaged:
            _say("DV2 FCKS OFF %s every row refused %s" % (VERSION, " ".join(refused)))
            return None
        model._dv2_fcks = fk
        forms = ",".join("%d:%s/S%d/H%d" % (r, "x".join(str(t) for t in fk.forms[r][3]), fk.forms[r][1], fk.forms[r][2])
                         for r in engaged)
        clamp = ";".join("%s->%s" % ("x".join(str(t) for t in k[0]), v[1]) for k, v in sorted(ksf._CLAMP.items()))
        _say("DV2 FCKS ENGAGED %s rows=%s forms=%s refused=%s N=%d K=%d arch=%s stages=%s"
             % (VERSION, ",".join(str(r) for r in engaged), forms, " ".join(refused) or "-", fk.n, fk.k, arch, clamp or "-"))
        return fk
    except Exception as e:  # noqa: BLE001 - never break model load; the fc keeps its path
        _say("DV2 FCKS OFF %s install error %r" % (VERSION, e))
        return None
