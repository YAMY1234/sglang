"""DRAFTK2 (SGLANG_DK2_QSA): verify_score_rows4 for W = 5..8 verify rows a request (MTP k4..k7, GB300/VR200 TEP).
One request's W rows x index heads 0-3 in a single 128x32x128 dot per 128-key tile (rows >= W are zero and never
stored). The per-row arithmetic is rows4's: the same dot over D, relu, ((h0+h1)+(h2+h3)), / scale. The fold can
write compressed slots >= len(row 0) - 2 this step (at most two groups close in 7 tokens), so those keys are
re-read after griddepcontrol.wait as in rows4."""
import torch
import triton
import triton.language as tl

_C, _PDL = 256, True
_H, _D, _PAGE, _BN = 4, 128, 16, 128


@triton.jit
def _verify_score_rows_kernel(Q, K, PT, LEN, OUT, scale, q_sr, q_sh, k_sp, k_st, pt_sr, o_sr, max_pages,
                              min_scored_len, W: tl.constexpr, C: tl.constexpr, BN: tl.constexpr,
                              PAGE: tl.constexpr, D: tl.constexpr, PDL: tl.constexpr):
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    g = tl.program_id(0)
    cta = tl.program_id(1)
    base = g * W
    last = base + W - 1
    glen = tl.load(LEN + last)
    if glen <= min_scored_len:
        return
    if cta * BN >= glen:
        return
    l0 = tl.load(LEN + base)
    fresh_from = l0 - 2
    d = tl.arange(0, D)
    cols = cta * BN + tl.arange(0, BN)
    valid = cols < glen
    pidx = tl.load(PT + last * pt_sr + tl.minimum(cols // PAGE, max_pages - 1), mask=valid, other=0).to(tl.int64)
    kptr = K + pidx[:, None] * k_sp + (cols % PAGE)[:, None] * k_st + d[None, :]
    keys = tl.load(kptr, mask=valid[:, None], other=0.0)
    if PDL:
        tl.extra.cuda.gdc_wait()
    if cta * BN + BN > fresh_from:
        keys = tl.load(kptr, mask=valid[:, None], other=0.0)
    n = tl.arange(0, 32)
    qrow = n // 4
    qv = tl.load(Q + (base + qrow)[None, :] * q_sr + (n % 4)[None, :] * q_sh + d[:, None],
                 mask=(qrow < W)[None, :], other=0.0)
    r = tl.arange(0, 8)
    rok = r < W
    lens = tl.load(LEN + base + r, mask=rok, other=0)
    tile = cta
    while tile * BN < glen:
        if tile != cta:
            cols = tile * BN + tl.arange(0, BN)
            valid = cols < glen
            pidx = tl.load(PT + last * pt_sr + tl.minimum(cols // PAGE, max_pages - 1), mask=valid,
                           other=0).to(tl.int64)
            keys = tl.load(K + pidx[:, None] * k_sp + (cols % PAGE)[:, None] * k_st + d[None, :],
                           mask=valid[:, None], other=0.0)
        s = tl.dot(keys, qv, out_dtype=tl.float32)
        s = tl.maximum(s, 0.0)
        s = tl.sum(tl.reshape(s, (BN, 8, 2, 2)), axis=3)
        s = tl.sum(s, axis=2)
        tl.store(OUT + (base + r)[None, :] * o_sr + cols[:, None], s / scale,
                 mask=(cols[:, None] < lens[None, :]) & rok[None, :])
        tile += C


def applies(q: torch.Tensor, k_cache: torch.Tensor, rows_per_group: int, page_size: int, query_heads: int) -> bool:
    return (
        5 <= rows_per_group <= 8
        and q.shape[0] % rows_per_group == 0
        and q.shape[0] // rows_per_group <= 16
        and q.dtype == torch.float8_e4m3fn
        and k_cache.dtype == torch.float8_e4m3fn
        and page_size == _PAGE
        and query_heads == _H
        and q.dim() == 3
        and q.shape[1] >= _H
        and q.shape[2] == _D
        and q.stride(2) == 1
        and k_cache.is_contiguous()
    )


def score(q, k_cache, page_table, context_lens, logits, scale, min_scored_len, rows_per_group, pdl=None):
    rows = q.shape[0]
    pt = page_table.to(torch.int32)
    pt = pt if pt.stride(1) == 1 else pt.contiguous()
    cl = context_lens.to(torch.int32).contiguous()
    _verify_score_rows_kernel[(rows // rows_per_group, _C)](
        q, k_cache, pt, cl, logits, float(scale), q.stride(0), q.stride(1), k_cache.stride(0),
        k_cache.stride(1), pt.stride(0), logits.stride(0), pt.shape[1], int(min_scored_len),
        W=rows_per_group, C=_C, BN=_BN, PAGE=_PAGE, D=_D, PDL=_PDL if pdl is None else pdl,
        num_warps=4, num_stages=1, launch_pdl=_PDL if pdl is None else pdl,
    )
    return logits
