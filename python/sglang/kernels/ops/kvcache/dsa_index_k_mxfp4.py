# MXFP4 index-K cache store and gather for the Kimi-K3.1 DSA indexer (SGLANG_K31_IDX_MXFP4=1).
# Page layout (64 tokens a page; the layout DeepGEMM fp8_fp4_paged_mqa_logits reads):
#   [PAGE x 64 B packed E2M1, element 2i in the low nibble][PAGE x 4 B UE8M0, block b (elements 32b..32b+31) in byte b] = PAGE x 68 B.
# Quantizer = DeepGEMM per_token_cast_to_fp4(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True) on BF16 rows: amax.clamp_min(1e-4) / 6
#   (IEEE), ceil to UE8M0, x * (1 / sf), round-to-nearest-even E2M1 (DeepGEMM's edges).
# DCP (K3.1 shards index-K by token): with dcp_size > 1, loc holds widened slots; a rank stores only slots with slot % dcp_size == dcp_rank,
#   at row slot // dcp_size (the same mapping as the fused FP8 store, fused_store_index_cache.cuh). loc < 0 = padding, skipped.
# `mutant` selects test-only faults for unit tests (sfp1: exponent + 1, nibswap: nibble order, inter: interleaved 68 B rows, nodcp: no DCP
#   slot filter); the default "" runs none.
import torch

try:
    import triton
    import triton.language as tl
except Exception:  # noqa: BLE001
    triton = None

IDXK4_ROW_BYTES = 68
_MUT = {"": 0, "sfp1": 1, "nibswap": 2, "inter": 3, "nodcp": 4}

if triton is not None:

    @triton.jit(do_not_specialize=["n", "dcp_size", "dcp_rank"])
    def _k31_idxk4_store_kernel(
        x_ptr,
        loc_ptr,
        c8_ptr,
        c32_ptr,
        n,
        dcp_size,
        dcp_rank,
        PAGE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        MUT: tl.constexpr,
    ):
        r = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        rm = r < n
        r64 = r.to(tl.int64)
        x = tl.load(
            x_ptr + r64[:, None] * 128 + tl.arange(0, 128)[None, :],
            mask=rm[:, None],
            other=0.0,
        ).to(tl.float32)
        xb = tl.reshape(x, (BLOCK_M, 4, 32))
        am = tl.maximum(tl.max(tl.abs(xb), axis=2), 1e-4)  # clamp_min(1e-4)
        sf = tl.math.div_rn(am, tl.full(am.shape, 6.0, tl.float32))  # IEEE x / 6.0
        bits = sf.to(tl.int32, bitcast=True)
        e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(
            tl.int32
        )  # ceil_to_ue8m0
        e = tl.minimum(tl.maximum(e, 1), 254)
        if MUT == 1:
            e = e + 1
        sfv = (e << 23).to(tl.float32, bitcast=True)
        inv = tl.math.div_rn(
            tl.full(sfv.shape, 1.0, tl.float32), sfv
        )  # a power of two: exact
        xs = xb * inv[:, :, None]
        ax = tl.abs(xs)
        code = (
            (ax > 0.25).to(tl.int32)
            + (ax >= 0.75).to(tl.int32)
            + (ax > 1.25).to(tl.int32)
            + (ax >= 1.75).to(tl.int32)
            + (ax > 2.5).to(tl.int32)
            + (ax >= 3.5).to(tl.int32)
            + (ax > 5.0).to(tl.int32)
        )  # RTNE (DeepGEMM's edges)
        code = code | (((xs < 0.0) & (code != 0)).to(tl.int32) << 3)
        lo, hi = tl.split(tl.reshape(code, (BLOCK_M, 64, 2)))
        if MUT == 2:
            pk = (hi & 0xF) | ((lo & 0xF) << 4)
        else:
            pk = (lo & 0xF) | ((hi & 0xF) << 4)
        sh = tl.arange(0, 4) * 8
        sw = tl.sum(e << sh[None, :], axis=1)
        loc = tl.load(loc_ptr + r64, mask=rm, other=-1).to(tl.int64)
        if MUT == 4:
            own = rm & (loc >= 0)
        else:
            own = rm & (loc >= 0) & ((loc % dcp_size) == dcp_rank)
        row = tl.where(own, loc // dcp_size, 0)
        page = row // PAGE
        off = row - page * PAGE
        if MUT == 3:
            pbase = page * (PAGE * 68) + off * 68
            wsf = page * (PAGE * 17) + off * 17 + 16
        else:
            pbase = page * (PAGE * 68) + off * 64
            wsf = page * (PAGE * 17) + PAGE * 16 + off
        tl.store(
            c8_ptr + pbase[:, None] + tl.arange(0, 64)[None, :],
            pk.to(tl.int8),
            mask=own[:, None],
        )
        tl.store(c32_ptr + wsf, sw, mask=own)

    @triton.jit(do_not_specialize=["n"])
    def _k31_idxk4_gather_kernel(
        c32_ptr, slot_ptr, pay_ptr, sf_ptr, n, PAGE: tl.constexpr, BLOCK_M: tl.constexpr
    ):
        r = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        rm = r < n
        r64 = r.to(tl.int64)
        s = tl.load(slot_ptr + r64, mask=rm, other=0).to(tl.int64)
        page = s // PAGE
        off = s - page * PAGE
        wbase = page * (PAGE * 17)
        w = tl.arange(0, 16)
        pw = tl.load(
            c32_ptr + (wbase + off * 16)[:, None] + w[None, :],
            mask=rm[:, None],
            other=0,
        )
        tl.store(pay_ptr + r64[:, None] * 16 + w[None, :], pw, mask=rm[:, None])
        tl.store(
            sf_ptr + r64,
            tl.load(c32_ptr + wbase + PAGE * 16 + off, mask=rm, other=0),
            mask=rm,
        )


def _check_cache(cache, page_size):
    if (
        cache.dtype != torch.uint8
        or cache.dim() != 2
        or cache.shape[1] != page_size * IDXK4_ROW_BYTES
        or not cache.is_contiguous()
    ):
        raise ValueError(
            f"IDXK4 cache must be contiguous uint8 [pages, {page_size * IDXK4_ROW_BYTES}] (got {cache.dtype} {tuple(cache.shape)})"
        )
    if cache.data_ptr() % 16 != 0:
        raise ValueError("IDXK4 cache base must be 16-byte aligned")


def idxk4_store(key, cache, loc, page_size=64, dcp_size=1, dcp_rank=0, mutant=""):
    """BF16 index keys [n, 128] (or [..., 128]) -> MXFP4 rows of `cache` ([pages, page_size * 68] uint8) at `loc` (int64 [n])."""
    if triton is None:
        raise RuntimeError("IDXK4 needs triton")
    if key.dim() != 2:
        key = key.reshape(-1, key.shape[-1])
    if key.dtype != torch.bfloat16 or key.shape[1] != 128:
        raise ValueError(
            f"IDXK4 store needs BF16 [n, 128] keys (got {key.dtype} {tuple(key.shape)})"
        )
    if loc.dtype != torch.int64 or loc.numel() != key.shape[0]:
        raise ValueError(
            f"IDXK4 store needs int64 loc of {key.shape[0]} entries (got {loc.dtype} {loc.numel()})"
        )
    if not (dcp_size >= 1 and 0 <= dcp_rank < dcp_size):
        raise ValueError(f"invalid dcp_size / dcp_rank {dcp_size} / {dcp_rank}")
    _check_cache(cache, page_size)
    key = key.contiguous()
    loc = loc.contiguous()
    n = int(key.shape[0])
    if n == 0:
        return
    _k31_idxk4_store_kernel[(triton.cdiv(n, 32),)](
        key,
        loc,
        cache.view(torch.int8),
        cache.view(torch.int32),
        n,
        int(dcp_size),
        int(dcp_rank),
        PAGE=page_size,
        BLOCK_M=32,
        MUT=_MUT[mutant],
        num_warps=4,
    )


def idxk4_gather(cache, slots, page_size=64):
    """Rows at `slots` (row index into the cache, int32 / int64 [n]) -> (packed int8 [n, 64], UE8M0 scale words int32 [n]): the operands
    DeepGEMM's FP4 mqa logits takes for K (kPackedFP4 = int8 view)."""
    if triton is None:
        raise RuntimeError("IDXK4 needs triton")
    _check_cache(cache, page_size)
    slots = slots.contiguous()
    n = int(slots.numel())
    pay = torch.empty((n, 16), dtype=torch.int32, device=cache.device)
    sf = torch.empty((n,), dtype=torch.int32, device=cache.device)
    if n:
        _k31_idxk4_gather_kernel[(triton.cdiv(n, 64),)](
            cache.view(torch.int32),
            slots,
            pay,
            sf,
            n,
            PAGE=page_size,
            BLOCK_M=64,
            num_warps=4,
        )
    return pay.view(torch.int8), sf


def idxk4_paged_view(cache, page_size=64):
    """[pages, page_size, 1, 68] uint8 view for deep_gemm fp8_fp4_paged_mqa_logits (fused_kv_cache: stride(1) == 68, stride(3) == 1)."""
    _check_cache(cache, page_size)
    return torch.as_strided(
        cache,
        size=(cache.shape[0], page_size, 1, IDXK4_ROW_BYTES),
        stride=(cache.stride(0), IDXK4_ROW_BYTES, IDXK4_ROW_BYTES, 1),
    )
