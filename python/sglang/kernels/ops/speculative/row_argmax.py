"""Row-wise argmax for the tall-and-thin speculative verify logits.

``torch.argmax`` reduces each row in a single block, which leaves most of the
machine idle for a handful of very wide rows; a flat two-stage split over the
vocabulary saturates it instead.

Ties resolve to the lowest index, matching ``ArgMaxOps``' strict ``>``.
"""

import logging
import os
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_npu

_is_npu = is_npu()
logger = logging.getLogger(__name__)


@triton.jit
def _argmax_pair(av, ai, bv, bi):
    # Torch gives NaNs priority and picks the first index for all ties.
    an, bn = av != av, bv != bv
    take_a = (an & ~bn) | ((an == bn) & ((av > bv) | (((av == bv) | an) & (ai < bi))))
    return tl.where(take_a, av, bv), tl.where(take_a, ai, bi)


@triton.jit
def _medium_argmax_partial_kernel(
    X,
    PV,
    PI,
    N: tl.constexpr,
    SX: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
    DIVISOR=None,
    SD: tl.constexpr = 0,
    DIVISOR_MIN: tl.constexpr = None,
    IGNORE_NAN: tl.constexpr = False,
):
    row, part = tl.program_id(0), tl.program_id(1)
    ix = part * BLOCK + tl.arange(0, BLOCK)
    valid = ix < N
    v = tl.load(X + row * SX + ix, valid, float("-inf"))
    if DIVISOR is not None:
        divisor = tl.load(DIVISOR + row * SD + ix, valid, 1.0)
        if DIVISOR_MIN is not None:
            # clamp_min keeps a NaN divisor; tl.maximum would replace it.
            divisor = tl.where(
                divisor != divisor, divisor, tl.maximum(divisor, DIVISOR_MIN)
            )
        v = tl.div_rn(v, divisor)
    if IGNORE_NAN:
        v = tl.where(v == v, v, float("-inf"))
    i = tl.where(valid, ix, N)
    best_v, best_i = tl.reduce((v, i), 0, _argmax_pair)
    tl.store(PV + row * SPLITS + part, best_v)
    tl.store(PI + row * SPLITS + part, best_i)


@triton.jit
def _medium_argmax_final_kernel(PV, PI, OUT, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    part = tl.arange(0, BLOCK)
    v = tl.load(PV + row * SPLITS + part, part < SPLITS, float("-inf"))
    i = tl.load(PI + row * SPLITS + part, part < SPLITS, 0x7FFFFFFF)
    _, index = tl.reduce((v, i), 0, _argmax_pair)
    tl.store(OUT + row, index.to(tl.int64))


def div_argmax(
    x: torch.Tensor,
    divisor: torch.Tensor,
    *,
    divisor_min: Optional[float] = None,
    ignore_nan: bool = False,
) -> torch.Tensor:
    """FP32 row-wise ``(x / divisor).argmax(-1)`` with unit column strides.

    ``divisor_min`` first applies ``divisor.clamp_min(divisor_min)``. A NaN quotient
    wins as in ``torch.argmax`` unless ``ignore_nan``; then it never wins, the rule
    of the CUDA ``sampling.argmax`` kernel (a row with nothing above -inf gives 0).
    """
    assert x.ndim == 2 and x.dtype == torch.float32 and x.stride(1) == 1
    assert (
        divisor.shape == x.shape
        and divisor.dtype == x.dtype
        and divisor.device == x.device
        and divisor.stride(1) == 1
    )
    if _is_npu:
        from sgl_kernel_npu.operators.sample import div_argmax as npu_div_argmax

        return npu_div_argmax(
            x, divisor, divisor_min=divisor_min, ignore_nan=ignore_nan
        )
    return _medium_row_argmax(
        x, divisor, divisor_min=divisor_min, ignore_nan=ignore_nan
    )


def _medium_row_argmax(x, divisor=None, divisor_min=None, ignore_nan=False):
    rows, n = x.shape
    block = 4096 if rows <= 256 else 8192
    splits = triton.cdiv(n, block)
    values = torch.empty((rows, splits), dtype=torch.float32, device=x.device)
    indices = torch.empty((rows, splits), dtype=torch.int32, device=x.device)
    out = torch.empty(rows, dtype=torch.int64, device=x.device)
    _medium_argmax_partial_kernel[(rows, splits)](
        x,
        values,
        indices,
        n,
        x.stride(0),
        splits,
        block,
        DIVISOR=divisor,
        SD=divisor.stride(0) if divisor is not None else 0,
        DIVISOR_MIN=divisor_min,
        IGNORE_NAN=ignore_nan,
        num_warps=4,
    )
    _medium_argmax_final_kernel[(rows,)](
        values, indices, out, splits, triton.next_power_of_2(splits), num_warps=1
    )
    return out


# SGLANG_SPEC_ROW_ARGMAX (default off, read once; ported from qwen38-fn-rubin e1fdb1a776):
# the EAGLE/NEXTN draft extend's top-1 (eagle_worker_v2, topk 1) on the medium split above
# instead of torch.argmax, whose reduce runs one CTA per output row over the whole vocab.
# The verify's target argmax already runs main's CUDA JIT sampling.argmax.
SPEC_ROW_ARGMAX_ENV = "SGLANG_SPEC_ROW_ARGMAX"
SPEC_ROW_ARGMAX = os.environ.get(SPEC_ROW_ARGMAX_ENV, "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
# "small_block,small_warps,large_block,large_warps" (small: rows <= 64). The source's
# defaults (2048,4,8192,8) were measured on VR200 at a 248,320 vocab; H100 has 132 SMs
# instead of ~160+ and a lower HBM bandwidth, so the split is left tunable for an H100 sweep.
SPEC_ROW_ARGMAX_CONFIG_ENV = "SGLANG_SPEC_ROW_ARGMAX_CONFIG"
_INT32_MAX = 2**31 - 1
_noted = set()


def _parse_config(raw: Optional[str]):
    default = ((2048, 4), (8192, 8))
    if not raw:
        return default
    try:
        sb, sw, lb, lw = (int(t) for t in raw.split(","))
    except ValueError:
        logger.warning("%s=%r ignored (want 4 ints)", SPEC_ROW_ARGMAX_CONFIG_ENV, raw)
        return default
    for b in (sb, lb):
        if b < 128 or b & (b - 1):
            logger.warning("%s=%r ignored (blocks: powers of two >= 128)", SPEC_ROW_ARGMAX_CONFIG_ENV, raw)
            return default
    return (sb, sw), (lb, lw)


_SPEC_ROW_ARGMAX_CONFIG = _parse_config(os.environ.get(SPEC_ROW_ARGMAX_CONFIG_ENV))


def argmax_like_torch(x: torch.Tensor) -> Optional[torch.Tensor]:
    """``torch.argmax(x, dim=-1)`` bit for bit on the medium split, or None where it does not apply.

    ``_argmax_pair`` orders candidates as ATen's ``ArgMaxOps``: a NaN beats any number and the
    first NaN wins; otherwise the larger value, and a value tie goes to the lower index. That is
    a total order on (value, index), so the per-split reduction and the final merge pick the
    index torch picks, whatever the split. FP32, 2-D, unit column stride, CUDA, int32 offsets.
    """
    if not (
        x.is_cuda and x.dim() == 2 and x.dtype == torch.float32 and x.stride(1) == 1
    ):
        return None
    rows, n = x.shape
    if rows == 0 or n == 0 or (rows - 1) * x.stride(0) + n >= _INT32_MAX:
        return None
    (sb, sw), (lb, lw) = _SPEC_ROW_ARGMAX_CONFIG
    block, warps = (sb, sw) if rows <= 64 else (lb, lw)
    splits = triton.cdiv(n, block)
    values = torch.empty((rows, splits), dtype=torch.float32, device=x.device)
    indices = torch.empty((rows, splits), dtype=torch.int32, device=x.device)
    out = torch.empty(rows, dtype=torch.int64, device=x.device)
    _medium_argmax_partial_kernel[(rows, splits)](
        x, values, indices, n, x.stride(0), splits, block, num_warps=warps
    )
    _medium_argmax_final_kernel[(rows,)](
        values, indices, out, splits, triton.next_power_of_2(splits), num_warps=1
    )
    return out


def spec_row_argmax(x: torch.Tensor, site: str) -> torch.Tensor:
    """``torch.argmax(x, dim=-1)`` under SGLANG_SPEC_ROW_ARGMAX: the medium split where
    ``argmax_like_torch`` applies, torch.argmax otherwise. One INFO line per site and outcome."""
    out = argmax_like_torch(x)
    key = (site, out is not None)
    if key not in _noted:
        _noted.add(key)
        logger.info(
            "%s: %s argmax %s: rows=%d vocab=%d dtype=%s stride=%s",
            SPEC_ROW_ARGMAX_ENV,
            site,
            "on the row_argmax medium split" if out is not None else "kept torch.argmax",
            x.shape[0] if x.dim() else 0,
            x.shape[-1] if x.dim() else 0,
            x.dtype,
            tuple(x.stride()),
        )
    if out is None:
        return torch.argmax(x, dim=-1)
    return out
