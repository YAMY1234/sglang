"""DGSKW v1: bitwise split-matched SplitKGemm for the DFlash drafter's BF16 linears (default off).

Word SGLANG_C1_DGSKW=1 turns it on (c1lat, K3.1 c=1 latency work, 11-30). At drafter widths of a few rows, cuBLAS
serves these linears with a split-K kernel plus a separate reduce kernel. Its output bits equal FP32 partials over
contiguous 64-wide ceil K chunks, summed in forward order, then cast to BF16. SplitKGemm (sgl_nvidia_mega
kimi_k3 projection.py) at the same split, with 128-aligned equal chunks, reproduces those bits in one launch.

Nothing here is trusted blindly. At load, per eligible linear and per row count in SGLANG_C1_DGSKW_ROWS (default
"6,12"):
  1. find cuBLAS's split S by emulation on two seeded probes: exactly one S in 2..16 must match the served bits on
     both probes, and the full-K (split 1) emulation must differ from the served bits on at least one probe (a probe
     that cannot tell reduction orders apart is refused);
  2. keep S only when SplitKGemm can run it (K % (128 * S) == 0, S <= 8, at least 3 K tiles per split);
  3. run SplitKGemm on the real weight with both probes: 0 differing bits against F.linear, else the cell is dropped.
Dispatch then happens only for a 2-D, contiguous, 16 B aligned BF16 input with no bias whose row count was kept;
every other call goes to the original path. One 'DGSKW ENGAGED v1' line per process names what is engaged.
v1 does not cover qkv_a (cuBLAS split 6, uneven chunks) or lm_head (split 13): that needs an uneven-chunk variant.
"""

from __future__ import annotations

import logging
import os
import re
import sys

import torch
import torch.nn.functional as F
from torch import nn

logger = logging.getLogger(__name__)

WORD = "SGLANG_C1_DGSKW"
ROWS_WORD = "SGLANG_C1_DGSKW_ROWS"
SKIP_WORD = "SGLANG_C1_DGSKW_SKIP"
GRAN = 64  # cuBLAS split-K chunk granularity (measured, dgsk1)
SPLIT_MAX = 16
PAD_ROWS = 256  # partials are computed at 256 rows so the FP32 GEMM itself is not split-K
EXCLUDE = re.compile(r"(^|\.)(lm_head|embed_tokens|corrector|prefix_gru|embed_proj|candidate_selector)(\.|$)")
BF16 = torch.bfloat16
REQUIRE_CUDA = True  # the CPU unit turns this off; serving never does


def enabled():
    return os.environ.get(WORD, "0") == "1"


def rows_from_env():
    text = os.environ.get(ROWS_WORD, "6,12")
    return tuple(sorted({int(t) for t in text.split(",") if t.strip()}))


def ndiff(a, b):
    """Number of differing BF16 words."""
    return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum().item())


def ceil_bounds(k, split, gran=GRAN):
    """cuBLAS's K chunk bounds: contiguous ceil(K / gran / split)-tile chunks; None when a chunk would be empty."""
    if k % gran:
        return None
    tiles = k // gran
    if split > tiles:
        return None
    per = -(-tiles // split)
    b = [min(i * per, tiles) for i in range(split + 1)]
    if any(b[i] >= b[i + 1] for i in range(split)):
        return None
    return [v * gran for v in b]


def mm32(x, w):
    """FP32-output GEMM of BF16 operands (one cuBLAS call)."""
    return torch.mm(x, w.t(), out_dtype=torch.float32)


def emulate(x, w, split, mm=mm32):
    """FP32 partials over cuBLAS's chunks, summed in forward order, cast to BF16; None when the split has no chunks."""
    rows, k = x.shape
    b = ceil_bounds(k, split)
    if b is None:
        return None
    xp = torch.zeros(max(PAD_ROWS, rows), k, dtype=x.dtype, device=x.device)
    xp[:rows] = x
    acc = mm(xp[:, b[0] : b[1]], w[:, b[0] : b[1]])[:rows].clone()
    for s in range(1, split):
        acc += mm(xp[:, b[s] : b[s + 1]], w[:, b[s] : b[s + 1]])[:rows]
    return acc.to(BF16)


def probes(rows, k, device, seed=0):
    """Two seeded probe inputs: plain normal, and normal with a wide magnitude spread (more reduction-order power)."""
    g = torch.Generator(device=device).manual_seed(7919 * rows + k + seed)
    a = torch.randn(rows, k, device=device, generator=g)
    b = torch.randn(rows, k, device=device, generator=g) * torch.exp(torch.randn(rows, k, device=device, generator=g))
    return [a.to(BF16), b.to(BF16)]


def served_linear(x, w):
    return F.linear(x, w)


def find_split(w, rows, *, served=served_linear, emu=emulate, make_probes=probes):
    """cuBLAS's split for (w, rows) or None, with the reason."""
    n, k = w.shape
    common, must_differ = None, 0
    for x in make_probes(rows, k, w.device):
        ref = served(x, w)
        if ndiff(ref, served(x, w)):
            return None, "served_not_repeatable"
        must_differ = max(must_differ, ndiff(emu(x, w, 1), ref))
        hits = set()
        for split in range(2, SPLIT_MAX + 1):
            e = emu(x, w, split)
            if e is not None and ndiff(e, ref) == 0:
                hits.add(split)
        common = hits if common is None else common & hits
    if must_differ == 0:
        return None, "blind_probe"
    if not common:
        return None, "no_split_match"
    if len(common) > 1:
        return None, "ambiguous_split %s" % sorted(common)
    return common.pop(), "ok"


def tactic_for(rows, k, split):
    """SplitKGemm 4-field tactic (m, n, split, stages) or None with the reason."""
    if split > 8 or k % (128 * split):
        return None, "split_needs_uneven_chunks"
    tiles = k // 128 // split
    if tiles < 3:
        return None, "too_few_tiles"
    return (128, 8 * -(-rows // 8), split, min(4, tiles - 1)), "ok"


def default_make_proj(w, policies):
    from sgl_nvidia_mega.kimi_k3.cutedsl.gemm.projection import PreparedProjection

    return PreparedProjection(w, policies).prepare()


def _compiling():
    try:
        return torch.compiler.is_compiling()
    except Exception:  # noqa: BLE001
        return False


class _Dispatch:
    def __init__(self, proj, rows, n, k, name):
        self.proj, self.rows, self.n, self.k, self.name = proj, frozenset(rows), n, k, name
        self.called = set()

    def try_run(self, x, bias=None):
        if (
            bias is not None
            or x.dim() != 2
            or x.dtype is not BF16
            or (REQUIRE_CUDA and not x.is_cuda)
            or x.shape[0] not in self.rows
            or x.shape[1] != self.k
            or x.stride(1) != 1
            or x.stride(0) != self.k
            or x.data_ptr() % 16
            or _compiling()
        ):
            return None
        out = torch.empty(x.shape[0], self.n, dtype=BF16, device=x.device)
        self.proj.run(x, out)
        if x.shape[0] not in self.called:  # path proof: one line per linear and row count
            self.called.add(x.shape[0])
            print("DGSKW CALL %s rows=%d N=%d K=%d pid=%d" % (self.name, x.shape[0], self.n, self.k, os.getpid()),
                  file=sys.stderr, flush=True)
        return out


def _linear_weight(mod):
    """('qm' | 'lin', weight) for an unquantized linear this word may take, else (None, None)."""
    qm = getattr(mod, "quant_method", None)
    w = getattr(mod, "weight", None)
    if qm is not None and type(qm).__name__ == "UnquantizedLinearMethod" and isinstance(w, torch.Tensor):
        return "qm", w
    if type(mod) is nn.Linear and mod.bias is None:
        return "lin", mod.weight
    return None, None


def _eligible(w):
    return (
        w.dim() == 2
        and w.dtype is BF16
        and (w.is_cuda or not REQUIRE_CUDA)
        and w.stride(1) == 1
        and (w.stride(0) * 2) % 16 == 0
        and w.data_ptr() % 16 == 0
        and w.shape[1] % 128 == 0
    )


def _attach(mod, kind, disp):
    if kind == "qm":
        qm = mod.quant_method
        orig = qm.apply

        def apply(layer, x, bias=None, *args, **kwargs):
            if layer is mod and not args and not kwargs:
                out = disp.try_run(x, bias)
                if out is not None:
                    return out
            return orig(layer, x, bias, *args, **kwargs)

        qm.__dict__.setdefault("_dgskw_orig_apply", qm.__dict__.get("apply"))
        qm.apply = apply
    else:
        orig = mod.forward

        def forward(x):
            out = disp.try_run(x)
            return out if out is not None else orig(x)

        mod.__dict__.setdefault("_dgskw_orig_forward", mod.__dict__.get("forward"))
        mod.forward = forward
    mod._dgskw = disp


def uninstall(model):
    """Restore every linear install() changed (A/B in one process)."""
    for _, mod in model.named_modules():
        if getattr(mod, "_dgskw", None) is None:
            continue
        qm = getattr(mod, "quant_method", None)
        if qm is not None and "_dgskw_orig_apply" in qm.__dict__:
            prev = qm.__dict__.pop("_dgskw_orig_apply")
            if prev is None:
                del qm.apply
            else:
                qm.apply = prev
        if "_dgskw_orig_forward" in mod.__dict__:
            prev = mod.__dict__.pop("_dgskw_orig_forward")
            if prev is None:
                del mod.forward
            else:
                mod.forward = prev
        del mod._dgskw


@torch.no_grad()
def install(model, *, rows=None, make_proj=None, served=served_linear, emu=emulate, make_probes=probes, force=False):
    """Calibrate and attach; returns {name: {rows: split}} engaged, or None when the word is off or the plug is missing."""
    if not (force or enabled()):
        return None
    rows = tuple(rows) if rows is not None else rows_from_env()
    if make_proj is None:
        try:
            from sgl_nvidia_mega.kimi_k3.cutedsl.gemm import projection  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            print("DGSKW OFF v1 import_failed %r" % (exc,), file=sys.stderr, flush=True)
            return None
        make_proj = default_make_proj
    skip = os.environ.get(SKIP_WORD, "")
    split_cache, engaged, refused = {}, {}, {}
    for name, mod in model.named_modules():
        if EXCLUDE.search(name) or (skip and re.search(skip, name)):
            continue
        kind, w = _linear_weight(mod)
        if kind is None or not _eligible(w):
            continue
        n, k = w.shape
        keep = {}
        for r in rows:
            key = (n, k, r, w.stride(0))
            if key not in split_cache:
                split, why = find_split(w, r, served=served, emu=emu, make_probes=make_probes)
                tac = None
                if split is not None:
                    tac, why = tactic_for(r, k, split)
                split_cache[key] = (tac, why)
            tac, why = split_cache[key]
            if tac is None:
                refused["%s@%d" % (name, r)] = why
                continue
            keep[r] = tac
        if not keep:
            continue
        try:
            proj = make_proj(w, keep)
        except Exception as exc:  # noqa: BLE001
            refused[name] = "prepare_failed %r" % (exc,)
            continue
        ok = {}
        for r, tac in keep.items():
            bad = 0
            for x in make_probes(r, k, w.device, seed=1):
                out = torch.empty(r, n, dtype=BF16, device=w.device)
                try:
                    proj.run(x, out)
                except Exception as exc:  # noqa: BLE001
                    bad = -1
                    refused["%s@%d" % (name, r)] = "run_failed %r" % (exc,)
                    break
                bad += ndiff(out, served(x, w))
            if bad == 0:
                ok[r] = tac[2]
            elif bad > 0:
                refused["%s@%d" % (name, r)] = "kernel_bits_differ %d" % bad
        if ok:
            _attach(mod, kind, _Dispatch(proj, ok, n, k, name))
            engaged[name] = ok
    summary = sorted({(r, s) for v in engaged.values() for r, s in v.items()})
    print("DGSKW ENGAGED v1 %d weights rows:splits %s refused %d pid=%d"
          % (len(engaged), " ".join("%d:%d" % rs for rs in summary), len(refused), os.getpid()), file=sys.stderr, flush=True)
    logger.info("DGSKW engaged %s refused %s", engaged, refused)
    model._dgskw_report = {"engaged": engaged, "refused": refused}
    return engaged
