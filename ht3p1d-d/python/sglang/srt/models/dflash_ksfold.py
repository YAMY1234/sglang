"""dv2 KSFOLD v1.4 (v1.4 = opt-in site conv2d: the served grouped conv as a 2D [groups x columns] program, bitwise equal, DV2R332.4; v1.3 = the convp fold as a 2D [groups x columns] program, bitwise equal to v1.2, DV2R332.3 CVI2; default off; v1.1 = TGV without an arch argument, DV2R137.13; v1.2 = stages clamped to the launch SMEM, DV2R137.14; word SGLANG_DV2_KSFOLD=1; K3.1 E16 drafter; dv2 DV2R137.12, 12-02 PST, Claude Code).

The drafter's two K 7168 projections run as a K-split TGV GEMM (S FP32 partial slabs from FlashInfer's TgvGemmCuteExtKernel on a
batch view, as dv2's DKS16 probes) and the sum of the partials is folded into the op that reads them, so no reduce launch is added:

  convp (DFlashGroupedConv.kernel_projection, N = 2 sides x taps x groups): one Triton kernel sums the S partials of each element in
    rank order (FP32), rounds once to BF16, and runs the served side-0 grouped conv on them (the arithmetic of
    kernels/ops/speculative/dflash.py _dflash_grouped_conv_kernel); the same program writes the side-1 coefficients (same sum, BF16)
    into a [rows, 2, taps, groups] buffer whose side-1 view prepare() returns, with the strides the served prepare() returns, so
    finish() and the K31HT site epilogue / ARNORM kernel read what they read today.
  qkv_a (DFlashMLAAttention.fused_qkv_a_proj_with_mqa, N = q_lora + kv_lora + rope): one Triton kernel sums the partials, writes the
    reduced BF16 [rows, N] that prepare_qkv_latent returns (so any reader of the raw latent sees split + reduce), and both RMSNorms
    (q_a_layernorm on the q part, kv_a_layernorm on the k_nope part) into their own buffers. For exactly those two views the norm
    modules return the buffers, once (consume-once); any other input runs the served norm, so outputs never depend on the shortcut.

Bits: convp outputs equal split + reduce + the served conv; the raw latent and k_pe equal split + reduce; the two norms equal the
served norm on split + reduce up to reduction order (MUSTREAD D-3). Rows not in the table, or a check failing at install, keep the
served path. No new sync edge: plain launches in stream order (the fold reads the partials after the GEMM grid in the same stream).

Words: SGLANG_DV2_KSFOLD=1 on. SGLANG_DV2_KSFOLD_SITES=convp,qkv_a (default both). SGLANG_DV2_KSFOLD_TABLE=<json file> replaces
TABLE ({"convp": {"<rows>": [cta_m, cta_n, stages, S], ...}, "qkv_a": {...}}). SGLANG_DV2_KSFOLD_LOG_CALLS=1 logs the first served
call per (site, rows) (path proof in rigs).

conv2d (v1.4, opt-in: only when SGLANG_DV2_KSFOLD_SITES lists it; never in the default list): each DFlashGroupedConv._convolve
call at a row count in TABLE["conv2d"] ({"<rows>": [num_warps]}) runs _c2d_kernel instead of the served _dflash_grouped_conv_kernel:
the same FP32 expression in the same order, so the outputs are bitwise equal; each program covers 1024 // group_size groups x
group_size columns and loads each group coefficient once instead of once per column. It covers side 0 at rows the convp fold does
not take, and side 1 wherever finish() runs it (the K31HT site epilogue convolves side 1 itself). Each row is checked bitwise against
the served conv on both sides at install; a failing row keeps the served path. It needs no TGV.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import os
from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

WORD = "SGLANG_DV2_KSFOLD"
SITES_WORD = "SGLANG_DV2_KSFOLD_SITES"
TABLE_WORD = "SGLANG_DV2_KSFOLD_TABLE"
LOG_CALLS_WORD = "SGLANG_DV2_KSFOLD_LOG_CALLS"
VERSION = "ksfold-v1.4"

# (cta_m, cta_n, stages) of the TGV 2-CTA tile; S = K slabs. Per drafter row count, the best split + fold tile measured in served
# order by dv2's DKS16g / h / j / k / s / t probes (12-02, M). Rows marked E were not measured: they take a measured neighbour's form.
_P1, _P2, _P3 = (64, 128, 10), (64, 192, 8), (64, 256, 6)
TABLE: Dict[str, Dict[int, Tuple[int, int, int, int]]] = {
    "convp": {
        32: _P1 + (7,), 48: _P1 + (4,),  # 48 E
        64: _P1 + (4,), 80: _P1 + (4,), 96: _P1 + (4,), 112: _P1 + (4,), 128: _P1 + (4,),  # 80 / 112 E
        144: _P1 + (2,), 160: _P1 + (2,), 176: _P1 + (2,), 192: _P1 + (2,), 208: _P1 + (2,), 224: _P1 + (2,),  # 176 E
        240: _P1 + (2,), 256: _P1 + (2,), 272: _P2 + (2,), 288: _P1 + (2,), 304: _P2 + (2,), 320: _P1 + (2,),
        336: _P2 + (2,), 352: _P1 + (2,), 368: _P2 + (2,), 384: _P1 + (2,),
    },  # 400 and above: served (DKS16t 400: -0.20 us in S, marginal)
    "qkv_a": {
        32: _P1 + (4,), 48: _P1 + (4,), 64: _P1 + (4,), 80: _P1 + (4,), 96: _P1 + (4,), 112: _P1 + (4,),  # 48 / 80 / 112 E
        128: _P1 + (4,), 144: _P1 + (2,), 160: _P1 + (2,), 176: _P1 + (2,), 192: _P1 + (2,),  # 176 E
        208: _P3 + (4,), 224: _P3 + (4,), 240: _P1 + (2,), 256: _P1 + (2,), 272: _P1 + (2,), 288: _P1 + (2,),
        304: _P2 + (2,), 320: _P1 + (2,), 336: _P1 + (2,), 352: _P1 + (2,), 368: _P1 + (2,), 384: _P1 + (2,),
        400: _P2 + (2,),
    },
    "conv2d": {r: (4 if r < 256 else 2,) for r in range(8, 520, 8)},  # E (served num_warps rule); the C2D sweep sets the rows
}

_TGV: dict = {}
_COMPILED: dict = {}
_CLAMP: dict = {}  # (tile, arch) -> (stages asked, stages used, SMEM bytes needed, launch capacity)
_LOGGED: set = set()
_STATE = {"engaged": {}, "declined": {}}


def enabled() -> bool:
    return os.environ.get(WORD, "0") == "1"


def _md5(path: str) -> str:
    try:
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()[:8]
    except Exception:  # noqa
        return "?"


def _tgv():
    """FlashInfer's TGV CuTe GEMM module and the CuTe DSL entry points, or None (reason in _TGV['why'])."""
    if "mod" in _TGV:
        return _TGV["mod"]
    try:
        import cuda.bindings.driver as cuda_drv
        import cutlass
        from cutlass.cute import experimental as cute_ext
        from cutlass.cute.runtime import from_dlpack, make_fake_stream

        import flashinfer.gemm.kernels.tgv_gemm_cute_ext as m

        _TGV.update(mod=m, cutlass=cutlass, cute_ext=cute_ext, from_dlpack=from_dlpack, make_fake_stream=make_fake_stream,
                    cuda=cuda_drv, path=getattr(m, "__file__", "?"), md5=_md5(getattr(m, "__file__", "")))
    except Exception as e:  # noqa
        _TGV.update(mod=None, why="%s: %s" % (type(e).__name__, str(e)[:200]))
    return _TGV["mod"]


def _layout_tensor(shape, dtype, leading_dim, device):
    perm = [i for i in range(len(shape)) if i != leading_dim] + [leading_dim]
    t = torch.empty(tuple(shape[p] for p in perm), dtype=dtype, device=device)
    return t.permute([perm.index(i) for i in range(len(shape))])


def _smem_need(cta_m: int, cta_n: int, cta_k: int, st: int) -> int:
    """Bytes of A + B stages of one CTA of the 2-CTA TGV tile (BF16; B split across the pair) plus a 1 KB bound for the
    mbarriers / TMEM pointer (KSFOLDU2: (64,128,10) used 327868 = 10 x 32768 + 188)."""
    return st * (cta_m + cta_n // 2) * cta_k * 2 + 1024


def _smem_cap(takes_arch: bool, arch: str) -> Optional[int]:
    """The dynamic SMEM the TGV launch sets: sm_100's capacity for a TGV without an 'arch' argument (CR 9c8e0000 l.261);
    for an arch-taking TGV, the capacity CuTe reports for that arch, or None (no clamp, as measured on rel13) if it cannot say."""
    try:
        import cutlass.utils as cu
        return int(cu.get_smem_capacity_in_bytes(arch if takes_arch else "sm_100"))
    except Exception:  # noqa
        return None if takes_arch else 232448


def compiled_for(tile: Tuple[int, int, int], arch: str, device):
    """The compiled 2-CTA TGV GEMM (FP32 out, no bias, no PDL) for this tile; shapes are dynamic (one compile a tile)."""
    key = (tile, arch)
    if key in _COMPILED:
        return _COMPILED[key]
    m = _tgv()
    if m is None:
        raise RuntimeError("TGV unavailable: %s" % _TGV.get("why"))
    cutlass, cute_ext, from_dlpack = _TGV["cutlass"], _TGV["cute_ext"], _TGV["from_dlpack"]
    cta_m, cta_n, st_asked = tile
    cta_k = getattr(m, "_TGV_CUTE_EXT_CTA_K", 128)
    takes_arch = "arch" in inspect.signature(m.TgvGemmCuteExtKernel.__init__).parameters
    # v1.2: the served image's TGV (md5 9c8e0000) launches with the sm_100 SMEM capacity (CR l.261:
    # smem=utils.get_smem_capacity_in_bytes("sm_100") = 232448 B), while the table's stage counts were measured on rel13's TGV
    # (8bc423d5, arch=sm_107; the 10-stage tiles ran there, KSFOLDU / KSFT3). KSFOLDU2 12-02 (served image): tile (64,128,10) "Allocated: 232448
    # bytes. Used: 327868 bytes", then an illegal memory access. So: clamp the stages to what the launch capacity holds (the
    # module's own 2-CTA tactic list obeys the same bound: (64,128,7), (64,64,9), (128,128,4)), and decline if even 2 do not fit.
    cap = _smem_cap(takes_arch, arch)
    st = st_asked
    if cap is not None:
        while st > 2 and _smem_need(cta_m, cta_n, cta_k, st) > cap:
            st -= 1
        if _smem_need(cta_m, cta_n, cta_k, st) > cap:
            raise RuntimeError("TGV tile %s needs %d B SMEM at %d stages > capacity %d" % (tile, _smem_need(cta_m, cta_n, cta_k, st),
                                                                                         st, cap))
    _CLAMP[key] = (st_asked, st, _smem_need(cta_m, cta_n, cta_k, st), cap)
    kw = dict(acc_dtype=cutlass.Float32, cta_m=cta_m, cta_n=cta_n, cta_k=cta_k, num_ab_stage=st,
              use_2cta=True, use_pdl=False, has_bias=False)
    # v1.1: the served image's TGV (md5 9c8e0000) takes no 'arch' argument (rel13's 8bc423d5 does); BSMKF 12-02 saw every tile fail
    # to compile there with "unexpected keyword argument 'arch'" (fail-closed, served path everywhere).
    if takes_arch:
        kw["arch"] = arch
    gemm = m.TgvGemmCuteExtKernel(**kw)
    got = (getattr(gemm, "cta_m", None), getattr(gemm, "cta_n", None), getattr(gemm, "num_ab_stage", None),
           getattr(gemm, "use_2cta", None), getattr(gemm, "arch", None) if "arch" in kw else arch)
    if got != (cta_m, cta_n, st, True, arch):
        raise RuntimeError("TGV kernel config mismatch: asked %s got %s" % ((cta_m, cta_n, st, True, arch), got))
    M, N, K, L = 64, 8, 128, 1
    a = from_dlpack(_layout_tensor((L, N, K), torch.bfloat16, 2, device), assumed_align=32).mark_layout_dynamic(leading_dim=2)
    b = from_dlpack(_layout_tensor((L, K, M), torch.bfloat16, 1, device), assumed_align=32).mark_layout_dynamic(leading_dim=1)
    c = from_dlpack(_layout_tensor((L, N, M), torch.float32, 1, device), assumed_align=32).mark_layout_dynamic(leading_dim=1)
    f = cute_ext.compile(m._bmm_no_bias, gemm, a, b, c, _TGV["make_fake_stream"]())
    _COMPILED[key] = f
    return f


def split_gemm(f, x: torch.Tensor, w: torch.Tensor, P: torch.Tensor, S: int) -> None:
    """P[s] (rows x N, FP32) = X[:, s*Ks:(s+1)*Ks] @ W[:, s*Ks:(s+1)*Ks].T for s < S, one launch (batch view; weights are the
    kernel's M operand after the module's A<->B swap), on the current stream. DLPack refuses tensors that require grad (the drafter's
    nn.Linear weights are Parameters), so both operands go in detached (a view, no copy)."""
    x, w = x.detach(), w.detach()
    R, K = x.shape
    N = w.shape[0]
    Ks = K // S
    from_dlpack = _TGV["from_dlpack"]
    a_pt = x.view(R, S, Ks).permute(1, 0, 2)
    b_pt = w.view(N, S, Ks).permute(1, 2, 0)
    out_pt = P[: S * R * N].view(S, R, N)
    a = from_dlpack(b_pt.transpose(-2, -1), assumed_align=32).mark_layout_dynamic(leading_dim=2)
    b = from_dlpack(a_pt.transpose(-2, -1), assumed_align=32).mark_layout_dynamic(leading_dim=1)
    c = from_dlpack(out_pt.transpose(-2, -1), assumed_align=32).mark_layout_dynamic(leading_dim=1)
    f(a, b, c, _TGV["cuda"].CUstream(torch.cuda.current_stream(x.device).cuda_stream))


# convp fold: the served _dflash_grouped_conv_kernel (side 0) with each delta load replaced by the rank-order FP32 sum of the NS
# partials of that element, rounded to BF16 and widened back (bits = reduce + served conv); then this program's groups of the side-1
# coefficients (same sum, BF16) into c1 (the side-1 view of a [rows, 2, taps, groups] buffer).
@triton.jit
def _ksfold_conv_kernel(
    hidden_ptr,
    p_ptr,
    base_ptr,
    out_ptr,
    c1_ptr,
    hidden_size,
    num_groups,
    hidden_row_stride,
    p_row_stride,
    p_side_stride,
    p_tap_stride,
    base_tap_stride,
    out_row_stride,
    c1_row_stride,
    c1_tap_stride,
    block_size,
    pstride,
    NS: tl.constexpr,
    TAPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # v1.3 (dv2 DV2R332.3, CVI2): a 2D program of [BLOCK // GROUP_SIZE groups, GROUP_SIZE columns]; each partial element is loaded once
    # a group and broadcast to its columns (v1.2 gathered it once a column). Same columns a program, same FP32 expression and order.
    row = tl.program_id(0).to(tl.int64)
    cb = tl.program_id(1)
    g = cb * (BLOCK // GROUP_SIZE) + tl.arange(0, BLOCK // GROUP_SIZE)
    jj = tl.arange(0, GROUP_SIZE)
    cols = g[:, None] * GROUP_SIZE + jj[None, :]
    mask = cols < hidden_size
    gm = g < num_groups
    position = row % block_size
    delta_row = p_ptr + row * p_row_stride + g

    x = tl.load(hidden_ptr + row * hidden_row_stride + cols, mask=mask)
    d = tl.load(delta_row, mask=gm, other=0.0)
    for s in tl.static_range(1, NS):
        d += tl.load(delta_row + s * pstride, mask=gm, other=0.0)
    d = tl.broadcast_to(d[:, None], (BLOCK // GROUP_SIZE, GROUP_SIZE))
    coef = tl.load(base_ptr + cols, mask=mask).to(tl.float32) + d.to(tl.bfloat16).to(tl.float32)  # KSF-ROUND-0
    out = coef * x.to(tl.float32)
    for tap in tl.static_range(1, TAPS):
        d = tl.load(delta_row + tap * p_tap_stride, mask=gm, other=0.0)
        for s in tl.static_range(1, NS):
            d += tl.load(delta_row + tap * p_tap_stride + s * pstride, mask=gm, other=0.0)
        d = tl.broadcast_to(d[:, None], (BLOCK // GROUP_SIZE, GROUP_SIZE))
        coef = tl.load(base_ptr + tap * base_tap_stride + cols, mask=mask).to(tl.float32) + d.to(tl.bfloat16).to(tl.float32)
        shifted = tl.load(
            hidden_ptr + (row - tap) * hidden_row_stride + cols,
            mask=mask & (position >= tap),
            other=0.0,
        )
        out = out + coef * shifted.to(tl.float32)
    tl.store(out_ptr + row * out_row_stride + cols, out, mask=mask)

    for tap in tl.static_range(0, TAPS):
        src = p_ptr + row * p_row_stride + p_side_stride + tap * p_tap_stride + g
        c = tl.load(src, mask=gm, other=0.0)
        for s in tl.static_range(1, NS):
            c += tl.load(src + s * pstride, mask=gm, other=0.0)
        tl.store(c1_ptr + row * c1_row_stride + tap * c1_tap_stride + g, c.to(tl.bfloat16), mask=gm)


# qkv_a fold: rank-order FP32 sum of the NS partials, the reduced BF16 latent row into Y (all N columns), and the q / kv RMSNorms of the
# BF16-rounded parts into OQ / OK (one program a row; the norm of DKS16h-j's two-norm kernel).
@triton.jit
def _ksfold_qkv_kernel(P, Y, GQ, GK, OQ, OK, N, pstride, eps_q, eps_k, NS: tl.constexpr, QL: tl.constexpr, KVL: tl.constexpr,
                       PE: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cq = tl.arange(0, BQ)
    mq = cq < QL
    ck = tl.arange(0, BK)
    mk_ = ck < KVL
    cp = tl.arange(0, PE)
    q = tl.load(P + row * N + cq, mask=mq, other=0.0)
    k = tl.load(P + row * N + QL + ck, mask=mk_, other=0.0)
    pe = tl.load(P + row * N + QL + KVL + cp)
    for s in tl.static_range(1, NS):
        q += tl.load(P + s * pstride + row * N + cq, mask=mq, other=0.0)
        k += tl.load(P + s * pstride + row * N + QL + ck, mask=mk_, other=0.0)
        pe += tl.load(P + s * pstride + row * N + QL + KVL + cp)
    qb = q.to(tl.bfloat16)
    kb = k.to(tl.bfloat16)
    tl.store(Y + row * N + cq, qb, mask=mq)
    tl.store(Y + row * N + QL + ck, kb, mask=mk_)
    tl.store(Y + row * N + QL + KVL + cp, pe.to(tl.bfloat16))
    q = qb.to(tl.float32)
    k = kb.to(tl.float32)
    rq = 1.0 / tl.sqrt(tl.sum(q * q, axis=0) / QL + eps_q)
    rk = 1.0 / tl.sqrt(tl.sum(k * k, axis=0) / KVL + eps_k)
    gq = tl.load(GQ + cq, mask=mq, other=0.0).to(tl.float32)
    gk = tl.load(GK + ck, mask=mk_, other=0.0).to(tl.float32)
    tl.store(OQ + row * QL + cq, (q * rq * gq).to(tl.bfloat16), mask=mq)
    tl.store(OK + row * KVL + ck, (k * rk * gk).to(tl.bfloat16), mask=mk_)


def _aligned(*ts) -> bool:
    return all(t.data_ptr() % 32 == 0 for t in ts)


def _log_call(site: str, rows: int, what: str) -> None:
    if os.environ.get(LOG_CALLS_WORD, "0") == "1" and (site, rows, what) not in _LOGGED:
        _LOGGED.add((site, rows, what))
        logger.info("DV2 KSFOLD CALL site %s rows %d %s", site, rows, what)


def conv_fold(conv, f, S: int, x: torch.Tensor):
    """KSFOLD prepare() of one DFlashGroupedConv at x.shape[0] rows: (side-0 conv output, side-1 coefficient view)."""
    R, H = x.shape
    w = conv.kernel_projection.weight
    N = w.shape[0]
    taps, ng, gs = conv.taps, conv.num_groups, conv.group_size
    P = torch.empty(S * R * N, dtype=torch.float32, device=x.device)
    split_gemm(f, x, w, P, S)
    out = torch.empty_like(x)
    cbuf = torch.empty(R, 2, taps, ng, dtype=x.dtype, device=x.device)
    c1 = cbuf[:, 1]
    b0 = conv.base_kernel[0]
    _ksfold_conv_kernel[(R, triton.cdiv(H, 1024))](
        x, P, b0, out, c1, H, ng, x.stride(0), N, taps * ng, ng, b0.stride(0), out.stride(0), c1.stride(0), c1.stride(1),
        conv.block_size, R * N, NS=S, TAPS=taps, GROUP_SIZE=gs, BLOCK=1024, num_warps=4 if R < 256 else 2)  # KSF-CONV-LAUNCH
    return out, c1


def qkv_fold(dims, w, gq, gk, eps_q, eps_k, f, S: int, x: torch.Tensor):
    """KSFOLD qkv_a: (Y = reduced BF16 latent [rows, N], OQ = q_a_layernorm(Y[:, :QL]), OK = kv_a_layernorm(Y[:, QL:QL+KVL]))."""
    QL, KVL, PE = dims
    R = x.shape[0]
    N = QL + KVL + PE
    P = torch.empty(S * R * N, dtype=torch.float32, device=x.device)
    split_gemm(f, x, w, P, S)
    Y = torch.empty(R, N, dtype=x.dtype, device=x.device)
    OQ = torch.empty(R, QL, dtype=x.dtype, device=x.device)
    OK = torch.empty(R, KVL, dtype=x.dtype, device=x.device)
    _ksfold_qkv_kernel[(R,)](P, Y, gq, gk, OQ, OK, N, R * N, float(eps_q), float(eps_k), NS=S, QL=QL, KVL=KVL, PE=PE,
                             BQ=triton.next_power_of_2(QL), BK=triton.next_power_of_2(KVL), num_warps=8)  # KSF-QKV-LAUNCH
    return Y, OQ, OK


def _x_ok(x: torch.Tensor, K: int) -> bool:
    return (x.is_cuda and x.dim() == 2 and x.dtype == torch.bfloat16 and x.shape[1] == K and x.stride(1) == 1
            and x.stride(0) == K and _aligned(x))


def _ulp_close(a: torch.Tensor, b: torch.Tensor) -> Tuple[int, int]:
    """(elements that differ, elements more than one BF16 ulp apart or of opposite sign)."""
    ai, bi = a.view(torch.int16).int(), b.view(torch.int16).int()
    diff = ai != bi
    far = diff & (((ai - bi).abs() > 1) | ((ai < 0) != (bi < 0)))
    return int(diff.sum()), int(far.sum())


def _probe_x(rows: int, K: int, device, seed: int) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    v = torch.randn(rows, K, device=device, dtype=torch.float32, generator=g)
    cols = torch.randperm(K, device=device, generator=g)[: max(1, K // 128)]
    v[:, cols] *= 8.0
    return v.to(torch.bfloat16).contiguous()


def _rank_reduce(P: torch.Tensor, S: int, R: int, N: int) -> torch.Tensor:
    Pv = P[: S * R * N].view(S, R, N)
    acc = Pv[0].clone()
    for s in range(1, S):
        acc += Pv[s]
    return acc.to(torch.bfloat16)


def _gemm_rel_err(y: torch.Tensor, x: torch.Tensor, w: torch.Tensor) -> float:
    ref = x.float() @ w.float().t()
    return float((y.float() - ref).norm() / ref.norm().clamp_min(1e-30))


def attach_conv(conv, name: str, table: Dict[int, tuple], fns: dict, check: bool = True):
    """Wrap conv.prepare for the rows in ``table`` that pass the install check; returns (engaged rows, {rows: reason})."""
    declined = {}
    w = getattr(getattr(conv, "kernel_projection", None), "weight", None)
    if w is None or w.dtype != torch.bfloat16 or not w.is_contiguous() or not w.is_cuda:
        return [], {"all": "kernel_projection weight not a contiguous CUDA bf16 tensor"}
    if conv.base_kernel.dtype != torch.bfloat16 or conv.base_kernel.stride(-1) != 1:
        return [], {"all": "base_kernel %s" % conv.base_kernel.dtype}
    N, K = w.shape
    if N != 2 * conv.taps * conv.num_groups or conv.num_groups * conv.group_size != K or 1024 % conv.group_size:
        return [], {"all": "shape N %d K %d taps %d groups %d" % (N, K, conv.taps, conv.num_groups)}
    rows_map = {}
    for rows, (cm, cn, st, S) in sorted(table.items()):
        f = fns.get((cm, cn, st))
        if f is None:
            declined[rows] = "tile %s not compiled" % ((cm, cn, st),)
            continue
        if K % (S * 128):
            declined[rows] = "K %d not a multiple of S %d x 128" % (K, S)
            continue
        if check:
            why = _check_conv(conv, f, S, rows)
            if why:
                declined[rows] = why
                continue
        rows_map[rows] = (f, S)
    if rows_map:
        orig = conv.prepare

        def prepare(hidden_states, _orig=orig, _rows=rows_map, _K=K, _conv=conv, _name=name):
            ent = _rows.get(hidden_states.shape[0]) if hidden_states.dim() == 2 else None
            if ent is None or not _x_ok(hidden_states, _K):
                return _orig(hidden_states)
            _log_call("convp", hidden_states.shape[0], _name)
            return conv_fold(_conv, ent[0], ent[1], hidden_states)

        conv._ksfold_orig_prepare = orig
        conv.prepare = prepare
    return sorted(rows_map), declined


def _check_conv(conv, f, S: int, rows: int) -> Optional[str]:
    """Install check on the loaded weights: fold outputs bitwise = split + reduce + the served conv (both sides); the split GEMM
    within 2e-2 of an FP32 matmul (catches a wrong slab layout)."""
    w = conv.kernel_projection.weight
    N, K = w.shape
    x = _probe_x(rows, K, w.device, 1000 + rows)
    out, c1 = conv_fold(conv, f, S, x)
    P = torch.empty(S * rows * N, dtype=torch.float32, device=w.device)
    split_gemm(f, x, w, P, S)
    coef = _rank_reduce(P, S, rows, N)
    e = _gemm_rel_err(coef, x, w)
    if not (e < 2e-2):
        return "split GEMM error %.3g" % e
    cv = coef.view(rows, 2, conv.taps, conv.num_groups)
    ref0 = conv._convolve(x, cv[:, 0], side=0)
    torch.cuda.synchronize()
    if not torch.equal(out.view(torch.int16), ref0.view(torch.int16)):
        return "side-0 conv bits differ from split + reduce + served conv"
    if not torch.equal(c1.view(torch.int16), cv[:, 1].view(torch.int16)) or c1.stride() != cv[:, 1].stride():
        return "side-1 coefficients differ from split + reduce (bits or strides)"
    return None


def attach_mla(attn, name: str, table: Dict[int, tuple], fns: dict, check: bool = True):
    """Wrap attn.prepare_qkv_latent and its two norms for the rows in ``table`` that pass the install check."""
    if getattr(attn, "q_lora_rank", None) is None or getattr(attn, "use_dsa", False):
        return [], {"all": "no q_lora or DSA attention"}
    lin = getattr(attn, "fused_qkv_a_proj_with_mqa", None)
    w = getattr(lin, "weight", None)
    if w is None or not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16 or not w.is_contiguous() or not w.is_cuda:
        return [], {"all": "fused_qkv_a weight not a contiguous CUDA bf16 tensor"}
    if getattr(lin, "bias", None) is not None:
        return [], {"all": "fused_qkv_a has a bias"}
    QL, KVL, PE = int(attn.q_lora_rank), int(attn.kv_lora_rank), int(attn.qk_rope_head_dim)
    N, K = w.shape
    if N != QL + KVL + PE or PE & (PE - 1):
        return [], {"all": "fused_qkv_a N %d vs %d + %d + %d" % (N, QL, KVL, PE)}
    qn, kn = attn.q_a_layernorm, attn.kv_a_layernorm
    for nm, n, width in (("q_a_layernorm", qn, QL), ("kv_a_layernorm", kn, KVL)):
        wt = getattr(n, "weight", None)
        if (wt is None or wt.dtype != torch.bfloat16 or wt.numel() != width or getattr(n, "cast_x_before_out_mul", False)
                or getattr(n, "variance_size_override", None) is not None or not hasattr(n, "variance_epsilon")):
            return [], {"all": "%s is not a plain bf16 RMSNorm of width %d" % (nm, width)}
    dims = (QL, KVL, PE)
    st = {"q": None, "kv": None}
    rows_map, declined = {}, {}
    for rows, (cm, cn, stg, S) in sorted(table.items()):
        f = fns.get((cm, cn, stg))
        if f is None:
            declined[rows] = "tile %s not compiled" % ((cm, cn, stg),)
            continue
        if K % (S * 128):
            declined[rows] = "K %d not a multiple of S %d x 128" % (K, S)
            continue
        if check:
            why = _check_mla(attn, dims, w, f, S, rows)
            if why:
                declined[rows] = why
                continue
        rows_map[rows] = (f, S)
    if not rows_map:
        return [], declined
    orig_prep = attn.prepare_qkv_latent

    def prepare_qkv_latent(hidden_states, *args, _orig=orig_prep, _rows=rows_map, _K=K, _st=st, _name=name, **kwargs):
        _st["q"] = _st["kv"] = None
        ent = _rows.get(hidden_states.shape[0]) if hidden_states.dim() == 2 else None
        if ent is None or not _x_ok(hidden_states, _K):
            return _orig(hidden_states, *args, **kwargs)
        Y, OQ, OK = qkv_fold(dims, w, qn.weight, kn.weight, qn.variance_epsilon, kn.variance_epsilon, ent[0], ent[1],
                             hidden_states)
        R = hidden_states.shape[0]
        _st["q"] = (Y.data_ptr(), R, OQ)
        _st["kv"] = (Y.data_ptr() + QL * Y.element_size(), R, OK)
        _log_call("qkv_a", R, _name)
        return Y

    def wrap_norm(n, key, width):
        orig = n.forward

        def forward(x, *args, _orig=orig, _key=key, _w=width, _st=st, **kwargs):
            s = _st[_key]
            if (s is not None and not args and not kwargs and isinstance(x, torch.Tensor) and x.dim() == 2
                    and x.data_ptr() == s[0] and x.shape[0] == s[1] and x.shape[1] == _w and x.stride() == (N, 1)
                    and x.dtype == torch.bfloat16):
                _st[_key] = None  # KSF-CONSUME-ONCE
                return s[2]  # KSF-NORM-RETURN
            return _orig(x, *args, **kwargs)

        n._ksfold_orig_forward = orig
        n.forward = forward

    wrap_norm(qn, "q", QL)
    wrap_norm(kn, "kv", KVL)
    attn._ksfold_orig_prepare_qkv_latent = orig_prep
    attn.prepare_qkv_latent = prepare_qkv_latent
    return sorted(rows_map), declined


def _check_mla(attn, dims, w, f, S: int, rows: int) -> Optional[str]:
    """Install check: Y bitwise = split + reduce; the two norms within one BF16 ulp of the served norms on split + reduce (order
    only), at most 1e-3 of the elements differing; the split GEMM within 2e-2 of an FP32 matmul."""
    QL, KVL, PE = dims
    N, K = w.shape
    qn, kn = attn.q_a_layernorm, attn.kv_a_layernorm
    x = _probe_x(rows, K, w.device, 2000 + rows)
    Y, OQ, OK = qkv_fold(dims, w, qn.weight, kn.weight, qn.variance_epsilon, kn.variance_epsilon, f, S, x)
    P = torch.empty(S * rows * N, dtype=torch.float32, device=w.device)
    split_gemm(f, x, w, P, S)
    Yr = _rank_reduce(P, S, rows, N)
    e = _gemm_rel_err(Yr, x, w)
    if not (e < 2e-2):
        return "split GEMM error %.3g" % e
    rq = qn(Yr[:, :QL])
    rk = kn(Yr[:, QL: QL + KVL])
    torch.cuda.synchronize()
    if not torch.equal(Y.view(torch.int16), Yr.view(torch.int16)):
        return "latent bits differ from split + reduce"
    for nm, a, b in (("q", OQ, rq), ("kv", OK, rk)):
        nd, nfar = _ulp_close(a, b)
        if nfar or nd > max(1, a.numel() // 1000):
            return "%s norm vs served: %d differ, %d beyond one ulp" % (nm, nd, nfar)
    return None


# conv2d (v1.4): the served _dflash_grouped_conv_kernel (kernels/ops/speculative/dflash.py) run as a [BG groups x GROUP_SIZE columns]
# program: each group's delta is loaded once and broadcast over its columns; the FP32 expression and its order are the served ones,
# so the output bits are the served bits (checked per row at install and by the C2DU unit).
@triton.jit
def _c2d_kernel(hidden_ptr, delta_ptr, base_ptr, out_ptr, hidden_size, num_groups, hidden_row_stride, delta_row_stride,
                delta_tap_stride, base_tap_stride, out_row_stride, block_size,
                TAPS: tl.constexpr, GROUP_SIZE: tl.constexpr, BG: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1) * BG + tl.arange(0, BG)
    j = tl.arange(0, GROUP_SIZE)
    cols = g[:, None] * GROUP_SIZE + j[None, :]
    mask = cols < hidden_size
    gm = g < num_groups
    position = row % block_size
    drow = delta_ptr + row * delta_row_stride + g
    x = tl.load(hidden_ptr + row * hidden_row_stride + cols, mask=mask)
    dg = tl.load(drow, mask=gm)
    coef = tl.load(base_ptr + cols, mask=mask).to(tl.float32) + dg.to(tl.float32)[:, None]
    out = coef * x.to(tl.float32)
    for tap in tl.static_range(1, TAPS):
        dg = tl.load(drow + tap * delta_tap_stride, mask=gm)  # C2D-DTAP
        coef = tl.load(base_ptr + tap * base_tap_stride + cols, mask=mask).to(tl.float32) + dg.to(tl.float32)[:, None]
        shifted = tl.load(hidden_ptr + (row - tap) * hidden_row_stride + cols, mask=mask & (position >= tap), other=0.0)  # C2D-SHIFT
        out = out + coef * shifted.to(tl.float32)
    tl.store(out_ptr + row * out_row_stride + cols, out, mask=mask)  # C2D-STORE


def conv2d(hidden_states: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, block_size: int, group_size: int, taps: int,
           num_warps: int) -> torch.Tensor:
    """_c2d_kernel with the served launcher's contract (dflash_grouped_conv): hidden [tokens, hidden] (unit column stride), delta
    [tokens, taps, groups] (unit group stride), base [taps, hidden]; one program per (row, 1024 // group_size groups)."""
    num_tokens, hidden_size = hidden_states.shape
    out = torch.empty_like(hidden_states)
    if num_tokens == 0:
        return out
    ng = hidden_size // group_size
    BG = 1024 // group_size
    _c2d_kernel[(num_tokens, triton.cdiv(ng, BG))](  # C2D-GRID
        hidden_states, delta, base, out, hidden_size, ng, hidden_states.stride(0), delta.stride(0), delta.stride(1), base.stride(0),
        out.stride(0), block_size, TAPS=taps, GROUP_SIZE=group_size, BG=BG, num_warps=num_warps)
    return out


def _c2d_ok(conv, h: torch.Tensor, d: torch.Tensor) -> bool:
    return (h.dtype == torch.bfloat16 and d.dtype == torch.bfloat16 and h.stride(1) == 1 and d.dim() == 3 and d.stride(2) == 1
            and tuple(d.shape) == (h.shape[0], conv.taps, conv.num_groups) and h.shape[1] == conv.num_groups * conv.group_size)


def _check_c2d(conv, orig, rows: int, nw: int) -> Optional[str]:
    """Install check: conv2d bitwise = the served _convolve on both sides, on probe inputs at this row count, through the strided
    coefficient view prepare() passes ([rows, 2, taps, groups][:, side])."""
    K = conv.num_groups * conv.group_size
    dev = conv.base_kernel.device
    x = _probe_x(rows, K, dev, 2000 + rows)
    g = torch.Generator(device=dev).manual_seed(3000 + rows)
    coef = (0.05 * torch.randn(rows, 2 * conv.taps * conv.num_groups, device=dev, generator=g)).to(torch.bfloat16)
    cv = coef.view(rows, 2, conv.taps, conv.num_groups)
    for side in (0, 1):
        ref = orig(x, cv[:, side], side)
        out = conv2d(x, cv[:, side], conv.base_kernel[side], conv.block_size, conv.group_size, conv.taps, nw)
        torch.cuda.synchronize()
        if not torch.equal(out.view(torch.int16), ref.view(torch.int16)):  # C2D-CHECK
            return "side-%d conv2d bits differ from the served conv" % side
    return None


def attach_conv2d(conv, name: str, table: Dict[int, tuple], check: bool = True):
    """Route conv._convolve through conv2d at the rows in ``table`` that pass the install check; other rows, other layouts and
    non-CUDA / non-2D inputs keep the served _convolve. Returns (engaged rows, {rows: reason})."""
    declined = {}
    base = getattr(conv, "base_kernel", None)
    if base is None or base.dtype != torch.bfloat16 or base.stride(-1) != 1 or not base.is_cuda:
        return [], {"all": "base_kernel not a CUDA bf16 tensor with unit stride"}
    gs = int(getattr(conv, "group_size", 0) or 0)
    if gs <= 0 or 1024 % gs or base.shape[-1] != conv.num_groups * gs:
        return [], {"all": "group_size %s hidden %d" % (gs, base.shape[-1])}
    orig = getattr(conv, "_ksfold_orig_convolve", None) or conv._convolve
    rows_map = {}
    for rows, ent in sorted(table.items()):
        nw = int(ent[0])
        if nw not in (1, 2, 4, 8):
            declined[rows] = "num_warps %d" % nw
            continue
        if check:
            why = _check_c2d(conv, orig, rows, nw)
            if why:
                declined[rows] = why
                continue
        rows_map[rows] = nw
    if rows_map:
        def _convolve(hidden_states, delta, side: int, _orig=orig, _rows=rows_map, _conv=conv, _name=name):
            if hidden_states.is_cuda and hidden_states.dim() == 2:
                nw = _rows.get(hidden_states.shape[0])
                if nw is not None and _c2d_ok(_conv, hidden_states, delta):
                    _log_call("conv2d", hidden_states.shape[0], _name)
                    return conv2d(hidden_states, delta, _conv.base_kernel[side], _conv.block_size, _conv.group_size, _conv.taps, nw)  # C2D-SIDE
            return _orig(hidden_states, delta, side)

        conv._ksfold_orig_convolve = orig
        conv._convolve = _convolve
    return sorted(rows_map), declined


def _load_table() -> Dict[str, Dict[int, tuple]]:
    path = os.environ.get(TABLE_WORD, "")
    if not path:
        return TABLE
    with open(path) as fh:
        raw = json.load(fh)
    return {site: {int(r): tuple(int(v) for v in ent) for r, ent in rows.items()} for site, rows in raw.items()}


def install(model, *, force: bool = False):
    """Attach KSFOLD to every DFlash decoder layer's convs and MLA attention (word SGLANG_DV2_KSFOLD=1). Fails closed per row."""
    if not (force or enabled()):
        return None
    sites = [s.strip() for s in os.environ.get(SITES_WORD, "convp,qkv_a").split(",") if s.strip()]
    layers = getattr(model, "layers", None)
    if layers is None:
        logger.info("DV2 KSFOLD DECLINED: model has no layers")
        return None
    if _tgv() is None:
        if "conv2d" not in sites:
            logger.info("DV2 KSFOLD DECLINED: %s", _TGV.get("why"))
            return None
        logger.info("DV2 KSFOLD DECLINED sites convp,qkv_a (conv2d goes on): %s", _TGV.get("why"))
        sites = ["conv2d"]
    try:
        table = _load_table()
    except Exception as e:  # noqa
        logger.info("DV2 KSFOLD DECLINED: table %s: %s", os.environ.get(TABLE_WORD), e)
        return None
    dev = next(model.parameters()).device
    cap = torch.cuda.get_device_capability(dev)
    arch = "sm_%d%d" % cap
    fns, bad = {}, {}
    for site in sites:
        if site == "conv2d":
            continue
        for ent in table.get(site, {}).values():
            tile = tuple(ent[:3])
            if tile in fns or tile in bad:
                continue
            try:
                fns[tile] = compiled_for(tile, arch, dev)
            except Exception as e:  # noqa
                bad[tile] = "%s: %s" % (type(e).__name__, str(e)[:160])
    report = {"convp": {}, "qkv_a": {}, "conv2d": {}}
    for i, layer in enumerate(layers):
        if "convp" in sites:
            for nm in ("attention_conv", "mlp_conv"):
                conv = getattr(layer, nm, None)
                if conv is not None:
                    report["convp"]["%d.%s" % (i, nm)] = attach_conv(conv, "%d.%s" % (i, nm), table.get("convp", {}), fns)
        if "conv2d" in sites:
            for nm in ("attention_conv", "mlp_conv"):
                conv = getattr(layer, nm, None)
                if conv is not None:
                    report["conv2d"]["%d.%s" % (i, nm)] = attach_conv2d(conv, "%d.%s" % (i, nm),
                                                                         table.get("conv2d", {}))
        if "qkv_a" in sites:
            attn = getattr(layer, "self_attn", None)
            if attn is not None and hasattr(attn, "fused_qkv_a_proj_with_mqa"):
                report["qkv_a"]["%d.self_attn" % i] = attach_mla(attn, "%d.self_attn" % i, table.get("qkv_a", {}), fns)
    torch.cuda.synchronize()
    for site, mods in report.items():
        for mod, (rows, declined) in mods.items():
            _STATE["engaged"][(site, mod)] = rows
            _STATE["declined"][(site, mod)] = declined
            logger.info("DV2 KSFOLD %s site %s module %s rows %s%s", "ENGAGED" if rows else "DECLINED", site, mod,
                        ",".join(str(r) for r in rows) or "-",
                        "" if not declined else " declined %s" % json.dumps({str(k): v for k, v in declined.items()})[:600])
    logger.info("DV2 KSFOLD %s installed: sites %s, tgv %s md5 %s, arch %s, tiles %s, stages used %s, compile failures %s", VERSION,
                sites, _TGV.get("path"), _TGV.get("md5"), arch, sorted(fns),
                {"%d,%d,%d" % k[0]: v for k, v in _CLAMP.items()}, bad or "none")
    return report


def uninstall(model) -> None:
    for layer in getattr(model, "layers", []):
        for nm in ("attention_conv", "mlp_conv"):
            conv = getattr(layer, nm, None)
            if conv is not None and hasattr(conv, "_ksfold_orig_prepare"):
                del conv.prepare
                del conv._ksfold_orig_prepare
            if conv is not None and hasattr(conv, "_ksfold_orig_convolve"):
                del conv._convolve
                del conv._ksfold_orig_convolve
        attn = getattr(layer, "self_attn", None)
        if attn is not None and hasattr(attn, "_ksfold_orig_prepare_qkv_latent"):
            del attn.prepare_qkv_latent
            del attn._ksfold_orig_prepare_qkv_latent
            for n in (attn.q_a_layernorm, attn.kv_a_layernorm):
                if hasattr(n, "_ksfold_orig_forward"):
                    del n.forward
                    del n._ksfold_orig_forward
