# K31 KPK W4 v0.1 (wcore WCORER327.1, 12-05 PST, Claude Code; internal only, rule 25; RIG ONLY until its KVV). Modified by NVIDIA.
"""MXFP4 W4A4 for the KDA packed in-projection (SGLANG_K31_KDA_KPK_W4=2, with SGLANG_K31_KDA_KPK; default off).

Cast (weights at load, tokens per call): BF16 -> MXFP4 = E2M1 codes, 32-element blocks, E8M0 scale byte e + 127 with the OCP
rule e = floor(log2(amax)) - 2 (amax 0 / subnormal -> e = -127; values above 6 x 2^e saturate to 6), round to nearest on the
E2M1 grid with ties to the even code, sign bit = x < 0, packed two codes a byte with the even element in the low nibble.
This is fp4g.py's q4(x, 'floor') (lanes/wcore/kit/fp4g, byte-equal to its FP64 reference q4ref on real weights and
adversarial rows; fp4g PASS 12-05 08:32). Scale layout: linear [R, K/32] or the 128x4 swizzle the kernel reads.

GEMM: the vendored sm_107 persistent block-scaled kernel ('pre', dense_blockscaled_gemm_sm107) with both operands Uint8 =
packed E2M1 (its own FP4 path, kind mxf4: MMA K 128, tile K 256), the served 'pre' tactics per row band, prewait in k-blocks of
256, the served swap band's stage cap: exactly fp4g's BANDS (gate PASS at R 1..512 on every band)."""

import logging
from functools import cache

import torch

logger = logging.getLogger(__name__)

SF_VEC = 32
W4_INST_K = 128
W4_TILE_K = 256
W4_MAX_ROWS = 512
# (first R, last R, (tile_mn, cluster_mn, swap_ab, inst_m), prewait k-blocks of 256, smem stage cap) = fp4g.py BANDS
W4_TACTICS: dict = {
    (12544, 7168): (
        (1, 128, ((128, 64), (1, 1), False, 128), 2, 0),
        (129, 256, ((256, 128), (2, 1), False, 256), 2, 0),
        (257, 384, ((256, 192), (2, 1), True, 256), 4, 6),
        (385, 512, ((256, 256), (2, 1), False, 256), 2, 0),
    ),
}


def w4_tactic(n: int, k: int, rows: int):
    for lo, hi, tactic, prewait, cap in W4_TACTICS.get((n, k), ()):
        if lo <= rows <= hi:
            return tactic, prewait, cap
    return None


# ---------------------------------------------------------------- cast (Triton) ----------------------------------------------
_KERNEL = None
GROUPS = 32  # 32-element blocks a program (K / 32 must be a multiple)


def _kernel():
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _mxfp4_cast(x_ptr, q_ptr, s_ptr, R, stride_x, K: tl.constexpr, G: tl.constexpr, SWZ: tl.constexpr):
        row = tl.program_id(0)
        gb = tl.program_id(1)
        g = gb * G + tl.arange(0, G)  # block indices [G]
        j = tl.arange(0, 16)  # element pair in a block
        valid = row < R
        off = g[:, None] * 32 + 2 * j[None, :]  # even element of each pair [G, 16]
        xe = tl.load(x_ptr + row * stride_x + off, mask=valid & (off >= 0), other=0.0).to(tl.float32)
        xo = tl.load(x_ptr + row * stride_x + off + 1, mask=valid & (off >= 0), other=0.0).to(tl.float32)
        ae = tl.abs(xe)
        ao = tl.abs(xo)
        amax = tl.maximum(tl.max(ae, axis=1), tl.max(ao, axis=1))  # [G]
        ef = (amax.to(tl.int32, bitcast=True) >> 23) & 0xFF  # biased exponent; 0 = zero / subnormal
        e = tl.where(ef == 0, -126, ef - 127) - 2  # floor(log2(max(amax, 2^-126))) - 2
        e = tl.minimum(tl.maximum(e, -127), 127)
        inv = ((127 - e) << 23).to(tl.float32, bitcast=True)  # 2^-e, exact (e in [-127, 125] for finite BF16)
        ye = ae * inv[:, None]
        yo = ao * inv[:, None]
        # E2M1 magnitude code, ties to the even code: thresholds 0.25 0.75 1.25 1.75 2.5 3.5 5 (<= or < per tie side)
        ce = ((ye > 0.25).to(tl.int32) + (ye >= 0.75).to(tl.int32) + (ye > 1.25).to(tl.int32) + (ye >= 1.75).to(tl.int32)
              + (ye > 2.5).to(tl.int32) + (ye >= 3.5).to(tl.int32) + (ye > 5.0).to(tl.int32))
        co = ((yo > 0.25).to(tl.int32) + (yo >= 0.75).to(tl.int32) + (yo > 1.25).to(tl.int32) + (yo >= 1.75).to(tl.int32)
              + (yo > 2.5).to(tl.int32) + (yo >= 3.5).to(tl.int32) + (yo > 5.0).to(tl.int32))
        ce = ce | ((xe < 0).to(tl.int32) << 3)
        co = co | ((xo < 0).to(tl.int32) << 3)
        byte = (ce | (co << 4)).to(tl.uint8)
        tl.store(q_ptr + row * (K // 2) + g[:, None] * 16 + j[None, :], byte, mask=valid & (off >= 0))
        sb = tl.where(valid, e + 127, 127).to(tl.uint8)  # padded rows of the swizzled layout: 127 (= 1.0)
        if SWZ:
            soff = (((row // 128) * (K // 128) + g // 4) * 32 + (row % 32)) * 16 + ((row % 128) // 32) * 4 + (g % 4)
        else:
            soff = row * (K // 32) + g
        tl.store(s_ptr + soff, sb)

    _KERNEL = _mxfp4_cast
    return _KERNEL


def mxfp4_cast(x: torch.Tensor, swizzle: bool):
    """BF16 [R, K] (row stride K or more, unit column stride) -> (packed uint8 [R, K/2], scales uint8: swizzled flat
    [ceil(R / 128) * 128 * K / 32] when ``swizzle`` (padded rows 127), else linear [R, K / 32])."""
    if x.dim() != 2 or x.dtype != torch.bfloat16 or x.stride(1) != 1:
        raise RuntimeError(f"K31_KDA_KPK_W4 cast: input {tuple(x.shape)} {x.dtype} stride {x.stride()}")
    r, k = x.shape
    if k % (32 * GROUPS) or (swizzle and k % 128):
        raise RuntimeError(f"K31_KDA_KPK_W4 cast: K {k}")
    q = torch.empty((r, k // 2), dtype=torch.uint8, device=x.device)
    rp = -(-r // 128) * 128 if swizzle else r
    s = torch.empty((rp * (k // 32),) if swizzle else (r, k // 32), dtype=torch.uint8, device=x.device)
    if rp:
        _kernel()[(rp, k // 32 // GROUPS)](x, q, s, r, x.stride(0), K=k, G=GROUPS, SWZ=bool(swizzle), num_warps=4)
    return q, s


def swizzle_scales(s_lin: torch.Tensor) -> torch.Tensor:
    """Linear uint8 [R, K/32] (R a multiple of 128, K/32 of 4) -> the 128x4 swizzled flat layout (fp4g.py swz)."""
    r, kb = s_lin.shape
    if r % 128 or kb % 4:
        raise RuntimeError(f"K31_KDA_KPK_W4 swizzle: [{r}, {kb}]")
    return s_lin.view(r // 128, 4, 32, kb // 4, 4).permute(0, 3, 2, 1, 4).contiguous().view(-1)


# ---------------------------------------------------------------- GEMM ('pre', kind mxf4) ------------------------------------
@cache
def _compile_w4(tactic, prewait, cap, device_index):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_ptr

    from .cutedsl.gemm.sm107.prewait import _arch, _max_active_clusters
    from .cutedsl.gemm.sm107.dense_blockscaled_gemm_sm107 import Sm107BlockScaledPersistentDenseGemmKernel

    tile, cluster, swap_ab, inst_m = tactic
    gemm = Sm107BlockScaledPersistentDenseGemmKernel(
        SF_VEC, (inst_m, tile[1], W4_INST_K), (tile[0], tile[1], W4_TILE_K), cluster, prefetch_dist=0, use_pdl=True,
        prewait_stages=prewait, weight_is_a=swap_ab, quiet_wait=False, producers=1, die_claim=False, push=False,
        raster_order="m",
    )
    gemm.dbg_skip_mma = False
    gemm.max_ab_stages = cap
    sm_, sn_, ska, skb = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()
    a = cute.runtime.make_fake_compact_tensor(cutlass.Uint8, (sm_, ska), stride_order=(1, 0), assumed_align=16)
    b = cute.runtime.make_fake_compact_tensor(cutlass.Uint8, (sn_, skb), stride_order=(1, 0), assumed_align=16)
    if swap_ab:
        c = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (sn_, sm_), stride_order=(0, 1), assumed_align=16)
    else:
        c = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (sm_, sn_), stride_order=(1, 0), assumed_align=16)
    sfa = make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, 16)
    sfb = make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, 16)
    alpha = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (1,), assumed_align=8)
    mac = _max_active_clusters(cluster[0] * cluster[1])
    with torch.accelerator.device_index(device_index):
        compiled = cute.compile(
            gemm.wrapper, a, b, c, cutlass.Int64(1), cutlass.Int64(1), cutlass.Int64(1), 1, sfa, sfb, alpha, mac,
            make_fake_stream(use_tvm_ffi_env_stream=True), swap_ab,
            options=f"--opt-level 2 --gpu-arch={_arch(device_index)} --enable-tvm-ffi",
        )  # fmt: skip
    return compiled, gemm


class Mxfp4PreGemm:
    """out[R, N] BF16 = x4 @ w4^T, both packed E2M1 uint8 [*, K/2] with 128x4-swizzled E8M0 scales, FP32 accumulation."""

    def __init__(self, n, k, rows, tactic, prewait, cap, device):
        self.n, self.k, self.rows = n, k, rows
        self.swap_ab = bool(tactic[2])
        tactic = (tuple(tactic[0]), tuple(tactic[1]), self.swap_ab, int(tactic[3]))
        if prewait > k // W4_TILE_K:
            raise ValueError(f"W4 prewait {prewait} > {k // W4_TILE_K} k-blocks")
        self.compiled, self.gemm = _compile_w4(tactic, int(prewait), int(cap), device.index or 0)
        stages = getattr(self.gemm, "num_ab_stage", None)
        if prewait and stages is not None and prewait > stages:
            raise ValueError(f"W4 prewait {prewait} > {stages} smem stages")
        from .cutedsl.gemm.sm107.prewait import _alpha_one

        self.alpha = _alpha_one(device)
        km, kn = (n, rows) if self.swap_ab else (rows, n)
        self.sf = ((km + 127) // 128, (kn + 127) // 128, (k // SF_VEC + 3) // 4)

    def __call__(self, x4, xs, w4, ws, out):
        if self.swap_ab:
            a, b, asf, bsf, c = w4, x4, ws, xs, out.as_strided(out.shape, (1, out.shape[0]))
        else:
            a, b, asf, bsf, c = x4, w4, xs, ws, out
        self.compiled(a, b, c, *self.sf, asf.data_ptr(), bsf.data_ptr(), self.alpha)
        return out


class PreGemmW4:
    """get(R): the W4A4 'pre' GEMM of an R-row call of weight [n, k] (a W4_TACTICS row), else None. warm() compiles every band."""

    def __init__(self, n: int, k: int, device):
        self.n, self.k = n, k
        self.device = torch.device(device)
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.by_rows: dict = {}

    def warm(self) -> int:
        bands = W4_TACTICS.get((self.n, self.k), ())
        for lo, *_ in bands:
            if self.get(lo) is None:
                raise RuntimeError(f"W4 band at R {lo} did not build")
        return len(bands)

    def get(self, rows: int):
        if rows in self.by_rows:
            return self.by_rows[rows]
        found = w4_tactic(self.n, self.k, rows) if 0 < rows <= W4_MAX_ROWS else None
        gemm = None if found is None else Mxfp4PreGemm(self.n, self.k, rows, found[0], found[1], found[2], self.device)
        self.by_rows[rows] = gemm
        return gemm


# ---------------------------------------------------------------- references (selfcheck / unit) ------------------------------
_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def dequant(packed: torch.Tensor, s_lin: torch.Tensor) -> torch.Tensor:
    """packed uint8 [R, K/2] + linear scales [R, K/32] -> FP32 [R, K] (exact)."""
    g = torch.tensor(_GRID + tuple(-v for v in _GRID), dtype=torch.float32, device=packed.device)
    r = packed.shape[0]
    v = torch.empty(r, packed.shape[1] * 2, dtype=torch.float32, device=packed.device)
    v[:, 0::2] = g[(packed & 15).long()]
    v[:, 1::2] = g[(packed >> 4).long()]
    sc = torch.exp2(s_lin.float() - 127.0)
    return (v.view(r, -1, 32) * sc.unsqueeze(-1)).view(r, -1)


def unswizzle_scales(flat: torch.Tensor, r: int, kb: int) -> torch.Tensor:
    rp, kp = -(-r // 128) * 128, -(-kb // 4) * 4
    return flat.view(torch.uint8)[: rp * kp].view(rp // 128, kp // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(rp, kp)[:r, :kb]


def elem_bad(out: torch.Tensor, ref32: torch.Tensor, rel: float = 2.0 ** -8, absf: float = 2.0 ** -12) -> int:
    """fp4g.py's ELEM term taken per row: |out - ref| > rel |ref| + absf max_row|ref|, or a non-finite output."""
    of = out.float()
    lim = rel * ref32.abs() + absf * ref32.abs().amax(dim=1, keepdim=True)
    return int(((of - ref32).abs() > lim).sum()) + int((~torch.isfinite(of)).sum())
