# K3.1 MXUP4 v0.2 (wexp WEXPR345.6 / v0.2 WEXPR345.7 CHECK, 12-06 PST, Claude Code; VR200 internal; NVIDIA-private, rule 25). Ours.
"""K3.1 MXUP4: the GenPhase MXUP latent up (K3GenPhaseMoE.mx_up) in MXFP4 W4A4.

SGLANG_K31_WEXP_MXUP4 (default 0; acts only under SGLANG_K31_GENPHASE_MXUP=1): 1 / 2 = the fused-RMSNorm reduce's MXUP tail
writes MXFP4 (packed E2M1 [rows, hidden / 2] + the same F8_128x4 UE8M0 plane; topk_reduce.py, word 1 hardware cvt, word 2
compare form, the same bytes) and mx_up runs [n, N] BF16 = x4 @ w4.T on k31_pre's 'pre' W4 GEMM (wcore w4.Mxfp4PreGemm, PDL,
weight prologue before griddepcontrol.wait) with the swap 2-CTA tactic for every n (the tail no longer writes MXFP8, so there is
no MXFP8 fallback under the word). Rule 7 'Allowed outright': MXFP4 W4A4 on dense layers; the kernel-correctness gate is
kitmxup4's unit (tail bytes = fp4g q4ref, FP64) plus the consumer kit's per-call real-tensor line.

Weight: quantize_up_weight_mxfp4 casts the BF16 latent up_proj at load by the OCP 'floor' rule (= w4.mxfp4_cast = fp4g q4
'floor'), in torch, because w4.mxfp4_cast's Triton kernel takes K % 1024 == 0 only and K = 3,584 here.

warm() compiles (one compile per prologue length covers every n: symbolic shapes) and builds every per-n wrapper for
1..max_rows before CUDA-graph capture, so nothing is allocated or compiled under capture (each wrapper owns a 1-element alpha).

SGLANG_K31_WEXP_MXUP4_CHECK=1 (smoke only, default 0; timings under it are not valid): every mx_up call also checks, on the
real tensors of that call (C-3 (a)), (1) the tail's codes and scale bytes against ref_cast64 of the BF16 normed rows the same
reduce wrote (an FP64 form written apart from the kernel and from quantize_up_weight_mxfp4; +0 vs -0 code pairs count as
equal, pm0, INFO) and (2) the W4 output against the FP64 product of the dequantized operands the GEMM read (w4.elem_bad's
rel 2^-8 / abs 2^-12 of the row max, PREREG_MXUP4W W2). Eager: one 'K31_WEXP_MXUP4_CHECK ... eager_call' line a call (all of
the first 200, then every 500th and every failing call; each line carries the running totals) and a RuntimeError on any bad
code, scale or element. Under CUDA-graph capture the same checks are captured, so every replay re-checks its own tensors:
they add into device counters (printed on the next eager line and by report()) and torch._assert_async stops the process on
any mismatch.

Sync: no new protocol. The GEMM, its PDL wait / trigger sites and TMA loads are k31_pre's as served by SGLANG_K31_KDA_KPK W4;
pre-wait reads are the weight and its scales (written once at load); q / sf are read after griddepcontrol.wait.
"""

import logging
import os

import torch

logger = logging.getLogger(__name__)

TACTIC = ((256, 64), (2, 1), True, 256)  # swap 2-CTA (lupw4 B4s, M 16-64 rows)
PRICED_ROWS = (16, 64)
_Q4T = ((0.25, True, 0), (0.75, False, 1), (1.25, True, 2), (1.75, False, 3), (2.5, True, 4), (3.5, False, 5), (5.0, True, 6))
_LOGGED: set = set()
CHECK_ENV = "SGLANG_K31_WEXP_MXUP4_CHECK"
CHECK_LOG_FIRST, CHECK_LOG_EVERY = 200, 500
GEMM_REL, GEMM_ABS = 2.0 ** -8, 2.0 ** -12  # w4.elem_bad (PREREG_MXUP4W W2)
_TH = ((0.25, False), (0.75, True), (1.25, False), (1.75, True), (2.5, False), (3.5, True), (5.0, False))  # count y > t / y >= t
_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
CK_FIELDS = ("checks", "elems", "code_bad", "pm0", "scale_neq", "gemm_bad")


def word() -> int:
    w = os.environ.get("SGLANG_K31_WEXP_MXUP4", "0")
    if w not in ("0", "1", "2"):
        raise ValueError(f"SGLANG_K31_WEXP_MXUP4 must be 0, 1 or 2, got {w!r}")
    return int(w)


def check_word() -> bool:
    w = os.environ.get(CHECK_ENV, "0")
    if w not in ("0", "1"):
        raise ValueError(f"{CHECK_ENV} must be 0 or 1, got {w!r}")
    return w == "1"


def ref_cast64(x: torch.Tensor):
    """FP64 reference of the tail's MXFP4 cast: BF16 [n, K] -> (codes uint8 [n, K], one 4-bit code an element; scale bytes
    uint8 [n, K / 32]). Scale e = floor(log2 amax) - 2 per 32-block (amax below 2^-126 counts as 2^-126; frexp, exact), clamped
    to -127..127, byte e + 127; magnitude code = the number of thresholds y = |x| 2^-e passes (y > 0.25, y >= 0.75, y > 1.25,
    y >= 1.75, y > 2.5, y >= 3.5, y > 5.0: ties to the even code, saturating at 6); sign 8 when x < 0 (-0.0 gives +0)."""
    n, k = x.shape
    xb = x.double().view(n, k // 32, 32)
    _, ex = torch.frexp(xb.abs().amax(-1).clamp_min(2.0 ** -126))
    e = (ex.double() - 3).clamp(-127, 127)
    y = xb.abs() * torch.exp2(-e).unsqueeze(-1)
    mag = torch.zeros(y.shape, dtype=torch.uint8, device=x.device)
    for t, ge in _TH:
        mag += ((y >= t) if ge else (y > t)).to(torch.uint8)
    return (mag | ((xb < 0).to(torch.uint8) << 3)).view(n, k), (e + 127).to(torch.uint8)


def _rank() -> int:
    try:
        import torch.distributed as dist

        return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    except Exception:  # noqa: BLE001
        return 0


def quantize_up_weight_mxfp4(w: torch.Tensor):
    """BF16 [N, K] -> (packed E2M1 uint8 [N, K / 2], even element in the low nibble; 128x4-swizzled UE8M0 uint8 flat) by the
    OCP 'floor' rule: per 32-block e = floor(log2 amax) - 2 (zero / subnormal amax as 2^-126), clamped to -127..127; codes by
    RNE on the E2M1 grid (ties to the even code, saturating at 6); sign bit when x < 0."""
    from sglang.kernels.ops.gemm.k31_pre import w4

    if w.dtype != torch.bfloat16 or w.dim() != 2 or not w.is_contiguous() or w.shape[0] % 128 or w.shape[1] % 128:
        raise ValueError(f"K3.1 MXUP4: weight must be a contiguous BF16 [N, K], N and K multiples of 128, got {w.dtype} "
                         f"{tuple(w.shape)}.")
    r, k = w.shape
    q = torch.empty((r, k // 2), dtype=torch.uint8, device=w.device)
    s_lin = torch.empty((r, k // 32), dtype=torch.uint8, device=w.device)
    for i in range(0, r, 1024):  # row chunks bound the FP32 temporaries
        xb = w[i:i + 1024].float().view(-1, k // 32, 32)
        _, ex = torch.frexp(xb.abs().amax(-1).clamp_min(2.0 ** -126))
        e = (ex - 3).clamp(-127, 127)
        y = xb.abs() * torch.exp2(-e.float()).unsqueeze(-1)
        mag = torch.full(y.shape, 7, dtype=torch.uint8, device=w.device)
        for t, incl, c in reversed(_Q4T):
            mag = torch.where((y <= t) if incl else (y < t), torch.full_like(mag, c), mag)
        code = (mag | ((xb < 0).to(torch.uint8) << 3)).view(-1, k)
        q[i:i + 1024] = code[:, 0::2] | (code[:, 1::2] << 4)
        s_lin[i:i + 1024] = (e + 127).to(torch.uint8)
    return q, w4.swizzle_scales(s_lin)


class MxUp4:
    def __init__(self, device=None):
        device = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self.word = word()
        self.stages = None
        self.prewait = None
        self.max_rows = 0
        self.by_key: dict = {}
        self.check_on = check_word()
        self._ck = None  # device counters CK_FIELDS of captured checks (graph replays)
        self._g64 = None
        self.eager = dict.fromkeys(CK_FIELDS, 0)
        self.eager_bad_calls = 0

    def warm(self, n_out: int, k: int, max_rows: int) -> None:
        from sglang.kernels.ops.gemm.k31_pre import w4

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("K3.1 MXUP4: warm() under CUDA-graph capture")
        if k % w4.W4_TILE_K:
            raise ValueError(f"K3.1 MXUP4: K {k} is not a multiple of {w4.W4_TILE_K}")
        probe = w4.Mxfp4PreGemm(n_out, k, 64, TACTIC, 0, 0, self.device)
        st = getattr(probe.gemm, "num_ab_stage", None)
        if not st:
            raise RuntimeError(f"K3.1 MXUP4: W4 stage count unknown ({st!r})")
        self.stages = int(st)
        self.prewait = min(self.stages, k // w4.W4_TILE_K)
        self.max_rows = int(max_rows)
        for n in range(1, self.max_rows + 1):
            self.by_key[(n_out, k, n)] = w4.Mxfp4PreGemm(n_out, k, n, TACTIC, self.prewait, 0, self.device)
        logger.info("K3.1 MXUP4 WARM rank %d (SGLANG_K31_WEXP_MXUP4=%d; tactic %s; [%d, %d] rows 1..%d; prologue %d of %d stages)",
                    _rank(), self.word, TACTIC, n_out, k, self.max_rows, self.prewait, self.stages)
        if self.check_on:
            self._ck = torch.zeros(len(CK_FIELDS), dtype=torch.int64, device=self.device)
            g = torch.tensor(_GRID, dtype=torch.float64)
            self._g64 = torch.cat([g, -g]).to(self.device)
            logger.warning("K3.1 MXUP4 CHECK ARMED rank %d (%s=1: smoke only, timings not valid; tail bytes vs ref_cast64 of the "
                           "normed rows, W4 output vs FP64 of the dequantized operands, rel %g abs %g)", _rank(), CHECK_ENV,
                           GEMM_REL, GEMM_ABS)
        if self.max_rows > PRICED_ROWS[1]:
            logger.warning("K3.1 MXUP4: rows above %d are not priced for tactic %s (correct, maybe slower)", PRICED_ROWS[1], TACTIC)

    def boot_line(self, layers: int) -> str:
        return (f"K3.1 MXUP4 ENGAGED (SGLANG_K31_WEXP_MXUP4={self.word}; reduce tail MXFP4 "
                f"{'hardware cvt' if self.word == 1 else 'compare form'}): {layers} latent up_proj cast to MXFP4 (OCP floor), "
                f"latent up W4A4 'pre' tactic {TACTIC} prologue {self.prewait} of {self.stages} stages, rows 1..{self.max_rows}"
                f"{'; CHECK on (' + CHECK_ENV + '=1, smoke only)' if self.check_on else ''}")

    def __call__(self, q: torch.Tensor, sf: torch.Tensor, w_q: torch.Tensor, w_sf: torch.Tensor) -> torch.Tensor:
        n = int(q.shape[0])
        n_out, k = int(w_q.shape[0]), 2 * int(w_q.shape[1])
        if q.dtype != torch.uint8 or w_q.dtype != torch.uint8 or 2 * int(q.shape[1]) != k:
            raise ValueError(f"K3.1 MXUP4: packed MXFP4 operands expected, got q {q.dtype} {tuple(q.shape)}, "
                             f"w {w_q.dtype} {tuple(w_q.shape)}")
        out = torch.empty((n, n_out), dtype=torch.bfloat16, device=q.device)
        if n == 0:
            return out
        g = self.by_key.get((n_out, k, n))
        if g is None:
            raise RuntimeError(f"K3.1 MXUP4: no warm W4 wrapper for [{n_out}, {k}] rows {n} (warm rows 1..{self.max_rows})")
        g(q, sf, w_q, w_sf, out)
        key = (torch.cuda.is_current_stream_capturing(), n)
        if key not in _LOGGED:
            _LOGGED.add(key)
            logger.info("K3.1 MXUP4 ENGAGED rank %d graph %d rows %d ([%d, %d]; prologue %d)", _rank(), int(key[0]), n, n_out, k,
                        self.prewait)
        return out

    # -- CHECK (SGLANG_K31_WEXP_MXUP4_CHECK) ------------------------------------------------------------------------------

    def _deq64(self, p: torch.Tensor, s_lin: torch.Tensor) -> torch.Tensor:
        r = p.shape[0]
        c = torch.empty((r, p.shape[1] * 2), dtype=torch.long, device=p.device)
        c[:, 0::2], c[:, 1::2] = (p & 15).long(), (p >> 4).long()
        return (self._g64[c].view(r, -1, 32) * torch.exp2(s_lin.double() - 127.0).unsqueeze(-1)).view(r, -1)

    def check(self, x: torch.Tensor, q: torch.Tensor, sf: torch.Tensor, w_q: torch.Tensor, w_sf: torch.Tensor,
              out: torch.Tensor, hard: bool = True) -> None:
        """x: the BF16 normed rows [n, K] the reduce wrote in the launch whose MXFP4 tail is (q [>= n, K / 2], sf swizzled flat);
        out: this call's W4 output [n, N] for the weight (w_q, w_sf). hard=False (unit tests only) skips the RuntimeError /
        device assert; the counters still record."""
        from sglang.kernels.ops.gemm.k31_pre import w4

        if self._ck is None:
            raise RuntimeError("K3.1 MXUP4 CHECK: check() before warm() with the CHECK word on")
        n, k, n_out = int(x.shape[0]), int(x.shape[1]), int(w_q.shape[0])
        if 2 * int(q.shape[1]) != k or int(q.shape[0]) < n or tuple(out.shape) != (n, n_out) or 2 * int(w_q.shape[1]) != k:
            raise ValueError(f"K3.1 MXUP4 CHECK: shapes x {tuple(x.shape)} q {tuple(q.shape)} w {tuple(w_q.shape)} "
                             f"out {tuple(out.shape)}")
        if n == 0:
            return
        capturing = torch.cuda.is_current_stream_capturing()
        dev = q.device
        rc, rs = ref_cast64(x)
        kc = torch.empty((n, k), dtype=torch.uint8, device=dev)
        kc[:, 0::2], kc[:, 1::2] = q[:n] & 15, q[:n] >> 4
        ks = w4.unswizzle_scales(sf, n, k // 32)
        diff = kc != rc
        pm0 = diff & ((kc & 7) == 0) & ((rc & 7) == 0)
        xd = self._deq64(q[:n], ks)  # the bytes the GEMM read
        ws = w4.unswizzle_scales(w_sf, n_out, k // 32)
        ref = torch.empty((n, n_out), dtype=torch.float64, device=dev)
        for i in range(0, n_out, 1024):  # weight chunks bound the FP64 temporaries
            ref[:, i:i + 1024] = xd @ self._deq64(w_q[i:i + 1024], ws[i:i + 1024]).t()
        od = out.double()
        lim = GEMM_REL * ref.abs() + GEMM_ABS * ref.abs().amax(1, keepdim=True)
        gbad = ((od - ref).abs() > lim).sum() + (~torch.isfinite(od)).sum()
        vec = torch.stack([torch.ones((), dtype=torch.int64, device=dev), torch.full((), n * k, dtype=torch.int64, device=dev),
                           (diff & ~pm0).sum(), pm0.sum(), (ks != rs).sum(), gbad])
        if capturing:
            self._ck.add_(vec)
            if hard:
                torch._assert_async((vec[2] + vec[4] + vec[5]) == 0)
            key = ("check_graph", n)
            if key not in _LOGGED:
                _LOGGED.add(key)
                logger.warning("K31_WEXP_MXUP4_CHECK rank %d graph armed rows %d (every replay re-checks; device counters)",
                               _rank(), n)
            return
        v = dict(zip(CK_FIELDS, vec.tolist()))
        dmax = float((od - ref).abs().max()) if n else 0.0
        for f in CK_FIELDS:
            self.eager[f] += v[f]
        bad = v["code_bad"] + v["scale_neq"] + v["gemm_bad"]
        self.eager_bad_calls += int(bad > 0)
        c = self.eager["checks"]
        if bad or c <= CHECK_LOG_FIRST or c % CHECK_LOG_EVERY == 0:
            g = dict(zip(CK_FIELDS, self._ck.tolist()))
            logger.warning("K31_WEXP_MXUP4_CHECK rank %d eager_call %d rows %d elems %d code_bad %d pm0 %d scale_neq %d "
                           "gemm_elem_bad %d gemm_max_abs_diff %.3e | eager_bad_calls %d graph_checks %d graph_bad %d",
                           _rank(), c, n, v["elems"], v["code_bad"], v["pm0"], v["scale_neq"], v["gemm_bad"], dmax,
                           self.eager_bad_calls, g["checks"], g["code_bad"] + g["scale_neq"] + g["gemm_bad"])
        if bad and hard:
            raise RuntimeError(f"K31_WEXP_MXUP4_CHECK mismatch rows {n}: code_bad {v['code_bad']} scale_neq {v['scale_neq']} "
                               f"gemm_elem_bad {v['gemm_bad']}")

    def report(self) -> dict:
        """Eager and captured-replay totals (reads the device counters: call outside capture)."""
        g = dict(zip(CK_FIELDS, self._ck.tolist())) if self._ck is not None else {}
        return {"eager": dict(self.eager), "eager_bad_calls": self.eager_bad_calls, "graph": g}
