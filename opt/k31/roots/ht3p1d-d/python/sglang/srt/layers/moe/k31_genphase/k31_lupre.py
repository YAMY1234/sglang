# K3.1 LUPRE v0.2 (wcore WCORER218.9, 12-03 PST, Claude Code; VR200 internal; NVIDIA-private, rule 25). Modified by NVIDIA.
"""K3.1 LUPRE: the GenPhase MXUP latent up (K3GenPhaseMoE.mx_up) on k31_pre's 'pre' MXFP8 GEMM.

SGLANG_K31_LUPRE=1 (default 0; acts only under SGLANG_K31_GENPHASE_MXUP=1): mx_up's [n, N] BF16 = q [n, K] @ w_q.T runs on
Mxfp8PreGemm (k31_pre: the vendored FlashInfer sm_107 CuTe DSL MXFP8 GEMM, PDL launch) with the 2-CTA swap tactic
((256, 64), cluster (2, 1), swap_ab, inst_m 256) and a weight prologue: the TMA warp issues the first
min(smem stages, K / 128) weight k-blocks before griddepcontrol.wait, so the weight stream starts while the GenPhase
reduce that writes q / sf drains. Rows SGLANG_K31_LUPRE_MIN_ROWS <= n <= SGLANG_K31_LUPRE_MAX_ROWS (defaults 17 and 64;
1..512); any other n, a non-contiguous q or a K that is not a multiple of 128 keeps torch._scaled_mm. At n >= 17 every
output element sums K in the same k-block order as the served cuBLAS kernel: bitwise (wcore lupre1 / lupre2 / lupre3,
n 17-128). At n <= 16 cuBLAS switches to a split-K kernel + splitKreduce (lupre4, M: cuBLAS(n) != cuBLAS(32)[:n] there,
pre(n) = pre(32)[:n], both within the same fp64 error), so the default lower gate 17 keeps every engaged row bitwise with
the served path; MIN_ROWS below 17 is an opt-in (correct to the fp64 gate, not bitwise with cuBLAS).

SGLANG_K31_LUPRE_CHECK=1 (smoke only, default 0; needs MIN_ROWS >= 17): every LUPRE call also runs torch._scaled_mm into a
shadow and compares the BF16 bits (graph capture: torch._assert_async, a mismatch is a device assert; eager:
'K31_LUPRE_CHECK ... mismatched <count>' and a RuntimeError on any mismatch).

warm() compiles before CUDA-graph capture. The compiled kernel's shapes are symbolic, so one compile per prologue length
covers every N, K and n; a per-n wrapper built later (also under capture) is Python only. A (N, K) whose prologue length
was not warmed is never compiled under capture: that call falls back to torch._scaled_mm and logs once.

Sync (kernel-sync-audit, no new protocol): the kernel, its PDL wait / trigger sites and its TMA loads are k31_pre's as
served by SGLANG_K31_KDA_KPK and by vLLM's mxfp8.py PRE_TACTICS; only the call site is new. Pre-wait reads are the weight
and its scales, written once at load and never by a grid in flight; q / sf (the predecessor's output) are read by TMA
after griddepcontrol.wait; the output is stored by the epilogue after the MMA that consumes those loads; the
launch_dependents trigger comes after the last TMA issue, and a PDL successor reads the output only after its own
griddepcontrol.wait (which waits for this grid to complete)."""

import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

TACTIC = ((256, 64), (2, 1), True, 256)
TILE_K = 128
MAX_ROWS_CAP = 512
BITWISE_MIN_ROWS = 17  # lupre4 (M): cuBLAS runs split-K at n <= 16 for [7168 x 3584]
STATS = {"pre": 0, "fallback": 0, "checks": 0, "eager_mismatch": 0}
_LOGGED: set = set()


def _word01(name: str) -> bool:
    w = os.environ.get(name, "0")
    if w not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1, got {w!r}")
    return w == "1"


def enabled() -> bool:
    return _word01("SGLANG_K31_LUPRE")


def _rank() -> int:
    try:
        import torch.distributed as dist

        return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    except Exception:  # noqa: BLE001
        return 0


def _once(key, msg: str, *args, warn: bool = False) -> None:
    if key in _LOGGED:
        return
    _LOGGED.add(key)
    (logger.warning if warn else logger.info)(msg, *args)


def shadow_mm(q, sf, w_q, w_sf):
    """The served form (K3GenPhaseMoE.mx_up without LUPRE)."""
    return torch._scaled_mm(q, w_q.t(), scale_a=sf, scale_b=w_sf, out_dtype=torch.bfloat16)


class LupreUp:
    def __init__(self, device=None, max_rows: Optional[int] = None, check: Optional[bool] = None,
                 min_rows: Optional[int] = None):
        device = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        if max_rows is None:
            max_rows = int(os.environ.get("SGLANG_K31_LUPRE_MAX_ROWS", "64"))
        if not 1 <= int(max_rows) <= MAX_ROWS_CAP:
            raise ValueError(f"SGLANG_K31_LUPRE_MAX_ROWS {max_rows} outside 1..{MAX_ROWS_CAP}")
        self.max_rows = int(max_rows)
        if min_rows is None:
            min_rows = int(os.environ.get("SGLANG_K31_LUPRE_MIN_ROWS", str(BITWISE_MIN_ROWS)))
        if not 1 <= int(min_rows) <= self.max_rows:
            raise ValueError(f"SGLANG_K31_LUPRE_MIN_ROWS {min_rows} outside 1..{self.max_rows}")
        self.min_rows = int(min_rows)
        self.check = _word01("SGLANG_K31_LUPRE_CHECK") if check is None else bool(check)
        if self.check and self.min_rows < BITWISE_MIN_ROWS:
            raise ValueError(f"SGLANG_K31_LUPRE_CHECK compares bits with cuBLAS, which runs split-K below {BITWISE_MIN_ROWS} rows: "
                             f"MIN_ROWS {self.min_rows} needs CHECK off")
        self.stages = None
        self.warm_prewait: set = set()
        self.by_key: dict = {}

    def prewait(self, k: int) -> int:
        return min(int(self.stages), k // TILE_K)

    def warm(self, n_out: int, k: int) -> int:
        """Compile eagerly (before capture): a prologue-0 probe reads the kernel's smem stage count, then the served form."""
        from sglang.kernels.ops.gemm.k31_pre.cutedsl.gemm.sm107.prewait import Mxfp8PreGemm

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("K3.1 LUPRE: warm() under CUDA-graph capture")
        if k % TILE_K:
            raise ValueError(f"K3.1 LUPRE: K {k} is not a multiple of {TILE_K}")
        if self.stages is None:
            probe = Mxfp8PreGemm(n_out, k, self.max_rows, TACTIC, use_pdl=True, prewait=0, device=self.device)
            if not probe.stages:
                raise RuntimeError(f"K3.1 LUPRE: kernel stage count unknown ({probe.stages!r})")
            self.stages = int(probe.stages)
        pw = self.prewait(k)
        self._get(n_out, k, self.max_rows, allow_compile=True)
        logger.info(
            "K3.1 LUPRE WARM rank %d (SGLANG_K31_LUPRE; tactic %s; [%d, %d] rows %d..%d; prologue %d of %d smem stages; check %d)",
            _rank(), TACTIC, n_out, k, self.min_rows, self.max_rows, pw, self.stages, int(self.check),
        )
        return pw

    def _get(self, n_out: int, k: int, rows: int, allow_compile: bool):
        key = (n_out, k, rows)
        g = self.by_key.get(key)
        if g is not None:
            return g
        if self.stages is None:
            return None
        pw = self.prewait(k)
        if pw not in self.warm_prewait and not allow_compile:
            return None
        from sglang.kernels.ops.gemm.k31_pre.cutedsl.gemm.sm107.prewait import Mxfp8PreGemm

        g = Mxfp8PreGemm(n_out, k, rows, TACTIC, use_pdl=True, prewait=pw, device=self.device)
        self.warm_prewait.add(pw)
        self.by_key[key] = g
        return g

    def __call__(self, q: torch.Tensor, sf: torch.Tensor, w_q: torch.Tensor, w_sf: torch.Tensor) -> Optional[torch.Tensor]:
        """[n, N] BF16 on 'pre', or None (the caller runs torch._scaled_mm)."""
        n = int(q.shape[0])
        n_out, k = int(w_q.shape[0]), int(w_q.shape[1])
        if not self.min_rows <= n <= self.max_rows:
            STATS["fallback"] += 1
            return None
        capturing = torch.cuda.is_current_stream_capturing()
        if k % TILE_K or int(q.shape[1]) != k or not q.is_contiguous() or not w_q.is_contiguous():
            STATS["fallback"] += 1
            _once(("shape", n_out, k), "K3.1 LUPRE FALLBACK rank %d (shape: q %s contiguous %d, w_q %s)", _rank(),
                  tuple(q.shape), int(q.is_contiguous()), tuple(w_q.shape), warn=True)
            return None
        g = self._get(n_out, k, n, allow_compile=not capturing)
        if g is None:
            STATS["fallback"] += 1
            _once(("cold", n_out, k), "K3.1 LUPRE FALLBACK rank %d (not warm for [%d, %d] under capture)", _rank(), n_out, k,
                  warn=True)
            return None
        out = torch.empty((n, n_out), dtype=torch.bfloat16, device=q.device)
        g(q, sf, w_q, w_sf, out)
        STATS["pre"] += 1
        _once(("engaged", capturing, n), "K3.1 LUPRE ENGAGED rank %d graph %d rows %d (SGLANG_K31_LUPRE; [%d, %d]; prologue %d)",
              _rank(), int(capturing), n, n_out, k, self.prewait(k))
        if self.check:
            self._check(out, q, sf, w_q, w_sf, capturing)
        return out

    def _check(self, out, q, sf, w_q, w_sf, capturing: bool) -> None:
        ref = shadow_mm(q, sf, w_q, w_sf)
        bad = (out.view(torch.int16) != ref.view(torch.int16)).sum()
        STATS["checks"] += 1
        if capturing:
            torch._assert_async(bad == 0)
            return
        nb = int(bad.item())
        if nb:
            STATS["eager_mismatch"] += 1
        c = STATS["checks"]
        if nb or c <= 3 or c % 500 == 0:
            logger.warning("K31_LUPRE_CHECK rank %d eager_call %d rows %d elems %d mismatched %d",
                           _rank(), c, int(q.shape[0]), out.numel(), nb)
        if nb:
            raise RuntimeError(f"K31_LUPRE_CHECK mismatched {nb} of {out.numel()} (rows {int(q.shape[0])})")
