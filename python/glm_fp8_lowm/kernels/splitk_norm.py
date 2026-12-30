"""Fused split-K sum, BF16 residual update and post-attention RMSNorm."""

import torch
import triton
import triton.language as tl


@triton.jit
def _add_norm(P, R, W, Y, R_OUT, EPS, M: tl.constexpr, N: tl.constexpr,
              SPLIT: tl.constexpr, BLOCK: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    offsets = tl.program_id(0) * N + cols
    valid = cols < N
    acc = tl.load(P + offsets, valid, 0.).to(tl.float32)
    for s in tl.static_range(1, SPLIT):
        acc += tl.load(P + offsets + s * M * N, valid, 0.).to(tl.float32)
    # Preserve both BF16 roundings in TGV's sum followed by FUSED_ADD RMSNorm.
    proj = acc.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    res = tl.load(R + offsets, valid, 0.).to(tl.float32)
    updated = (proj + res).to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(R_OUT + offsets, updated, valid)
    x = updated.to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / N + EPS)
    w = tl.load(W + cols, valid, 0.).to(tl.float32)
    y = (x * w * inv).to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(Y + offsets, y, valid)


def add_norm(proj, residual, weight, eps, *, inplace=False):
    # Separate residual output keeps every graph replay on the same input.
    m, n = residual.shape
    split = proj.shape[0] if proj.ndim == 3 else 1
    y = torch.empty_like(residual)
    r = residual if inplace else torch.empty_like(residual)
    _add_norm[(m,)](proj, residual, weight, y, r, eps, m, n, split,
                    triton.next_power_of_2(n), num_warps=8)
    return y, r
