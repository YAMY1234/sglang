"""K31PF_F3HO: the A4W4 prefill MoE call as a 2-CTA / 1-CTA hybrid on Rubin (SM107), for full prefill chunks.

moe_sort runs at tile 128. Per expert, pairs of full 128-row tiles form the B group (FC1 and FC2 at tile 256, MMA
256x256, cluster (2, 1)) and an expert's last partial tile forms the S group (tile 128, 1-CTA). The tokens are scattered
once into that order, so FC1 loads A as plain TMA tile boxes and skips boxes without a real row ("tileskip"). The S
group runs on a side stream on the SMs the B group's persistent grid leaves free. FC2's fused finalize adds both groups
into one BF16 output with atomics: the FC1 output equals the served path's bit for bit, the final output up to the
order of the atomic adds.

The FC1 / FC2 host wrappers and the Rubin FC1 kernel are vendored FlashInfer 0.7.2 files (fi072_*.py) with their own
compile caches; the installed flashinfer package is imported, never patched.
"""

from __future__ import annotations

import hashlib
import logging
import os

import msgspec
import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

FLASHINFER_VERSION = "0.7.2"
# The installed files the vendored copies were made from (sha256, as in the 0.7.2 wheel RECORD).
_STOCK_SHA256 = {
    "blockscaled_contiguous_gather_grouped_gemm_act_fusion.py": "c37d340ec26a4b7b5a35ef016f5e740b85bbdd09db70031889337f0f2ca33609",
    "rubin/blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion.py": "2bc636f899c447927d6cf0b9fcce4d87d7d1c4ac46933fbc12a5d3327136aa51",
    "blockscaled_contiguous_grouped_gemm_finalize_fusion.py": "0c27cab0a4cdd36a2b3ddcfeef940986e9dce593f5602efba7b19114ec612c50",
}
_TILE = 128  # moe_sort tile; a B-group tile is two of them
_SF_VEC = 16
# Largest T measured on real weights (M3); the buffers scale with it.
MAX_ROWS = 16384
# SMs of the B group's persistent grid in FC1 and FC2; the S group gets the rest. The best split follows the routing
# (more 1-CTA tiles want fewer B SMs). Measured at T 16,384 on 212 SMs: 150 and 164 tie on captured layers 1/46/92,
# 150 wins on the median real count profile (-13 % vs -3 % of the call) and loses less under uniform routing.
_B_SMS = 150
# Screen word K31PF_F3HO_BSMS=<b>[,<b2>]: the B group's SMs; with two values each layer alternates them on successive
# calls, so one profiled boot compares both splits per layer under the same clocks.
_BSMS_ENV = "K31PF_F3HO_BSMS"
# (mma_tiler, mma_inst_shape, cluster_shape_mn) per group, as measured in M3 (F3ho_150_150S).
_B_GEMM = ((256, 256, 256), (256, 256, 128), (2, 1))
_S_GEMM = ((128, 256, 256), (128, 256, 128), (1, 1))


@triton.jit
def _max_combine(a, b):
    return tl.maximum(a, b)


@triton.jit
def _min_combine(a, b):
    return tl.minimum(a, b)


@triton.jit
def _hyb_plan(
    tile_e,
    tile_l,
    ntiles_ptr,
    oldtile,
    bE,
    bL,
    sE,
    sL,
    counts,
    newtile,
    BLOCK: tl.constexpr,
):
    # One program over the tile-128 moe_sort tiles. An expert's first 2*(c//256) tiles (+2 if c%256 > 128) form 2-CTA
    # pairs (B group, compact), a last tile with <= 128 rows goes to the S group. counts = [B pairs, S tiles, B tiles].
    t = tl.arange(0, BLOCK)
    nt = tl.load(ntiles_ptr)
    ok = t < nt
    e = tl.load(tile_e + t, mask=ok, other=-1)
    ep = tl.load(tile_e + t - 1, mask=ok & (t > 0), other=-2)
    en = tl.load(tile_e + t + 1, mask=ok & (t + 1 < nt), other=-3)
    lim = tl.load(
        tile_l + t, mask=ok, other=0
    )  # moe_sort: min(tile end, expert start + count)
    first = ok & (e != ep)
    last = ok & (e != en)
    st = tl.associative_scan(tl.where(first, t, 0), 0, _max_combine)
    end = tl.associative_scan(
        tl.where(last, lim, 2147483647), 0, _min_combine, reverse=True
    )
    q = t - st
    c = end - st * 128
    nbt = 2 * (c // 256) + tl.where((c % 256) > 128, 2, 0)
    isB = ok & (q < nbt)
    isS = ok & (q >= nbt)
    iB = isB.to(tl.int32)
    iS = isS.to(tl.int32)
    newB = tl.cumsum(iB, 0) - iB
    newS = tl.cumsum(iS, 0) - iS
    NB = tl.sum(iB, 0)
    NS = tl.sum(iS, 0)
    newt = tl.where(isB, newB, NB + newS)
    tl.store(oldtile + newt, t, mask=ok)
    tl.store(newtile + t, newt, mask=ok)
    head = isB & ((q % 2) == 0)
    tl.store(bE + newB // 2, e, mask=head)
    tl.store(
        bL + newB // 2,
        tl.minimum((newB // 2 + 1) * 256, (newB - q) * 128 + tl.minimum(c, nbt * 128)),
        mask=head,
    )
    tl.store(sE + newS, e, mask=isS)
    tl.store(sL + newS, newS * 128 + (c - nbt * 128), mask=isS)
    tl.store(counts + 0, NB // 2)
    tl.store(counts + 1, NS)
    tl.store(counts + 2, NB)


@triton.jit
def _hyb_scatter(
    src_a,
    src_s,
    dst_a,
    dst_s,
    e2p,
    p2e_h,
    newtile,
    counts,
    off_s,
    TOPK: tl.constexpr,
    WA: tl.constexpr,
    WS: tl.constexpr,
    BA: tl.constexpr,
    BS: tl.constexpr,
):
    # One program per token: its NVFP4 row and scales go to the hybrid row of each of its routes.
    t = tl.program_id(0)
    ca = tl.arange(0, BA)
    cs = tl.arange(0, BS)
    va = tl.load(src_a + t.to(tl.int64) * WA + ca, mask=ca < WA)
    vs = tl.load(src_s + t.to(tl.int64) * WS + cs, mask=cs < WS)
    NB = tl.load(counts + 2)
    for k in tl.static_range(TOPK):
        old = tl.load(e2p + t * TOPK + k)
        if old >= 0:
            nt = tl.load(newtile + old // 128)
            phys = tl.where(nt < NB, nt * 128, off_s + (nt - NB) * 128) + old % 128
            r64 = phys.to(tl.int64)
            tl.store(dst_a + r64 * WA + ca, va, mask=ca < WA)
            tl.store(dst_s + r64 * WS + cs, vs, mask=cs < WS)
            tl.store(p2e_h + phys, t * TOPK + k)


@triton.jit
def _hyb_pad(
    dst_a,
    dst_s,
    p2e,
    p2e_h,
    oldtile,
    tile_l,
    ntiles_ptr,
    counts,
    off_s,
    WA: tl.constexpr,
    WS: tl.constexpr,
    BA: tl.constexpr,
    BS: tl.constexpr,
    ROWS: tl.constexpr,
):
    # Padding rows of the hybrid layout: moe_sort's padding marker into p2e_h, and zeros in the A / SFA rows that share a
    # 32-row TMA box with a real row (tileskip loads those boxes).
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    inr = rows < tl.load(ntiles_ptr) * 128
    tn = rows // 128
    to = tl.load(oldtile + tn, mask=inr, other=0)
    ro = to * 128 + rows % 128
    lim = tl.load(tile_l + to, mask=inr, other=0)
    NB = tl.load(counts + 2)
    phys = tl.where(tn < NB, rows, off_s + rows - NB * 128)
    pad = inr & (ro >= lim)
    tl.store(p2e_h + phys, tl.load(p2e + ro, mask=pad, other=0), mask=pad)
    z = pad & ((ro // 32) * 32 < lim)
    r64 = phys.to(tl.int64)
    ca = tl.arange(0, BA)
    tl.store(
        dst_a + r64[:, None] * WA + ca[None, :],
        tl.zeros((ROWS, BA), dtype=tl.int64),
        mask=z[:, None] & (ca[None, :] < WA),
    )
    cs = tl.arange(0, BS)
    tl.store(
        dst_s + r64[:, None] * WS + cs[None, :],
        tl.zeros((ROWS, BS), dtype=tl.int64),
        mask=z[:, None] & (cs[None, :] < WS),
    )


class _Buffers(msgspec.Struct, frozen=True, kw_only=True):
    # tile-128 moe_sort outputs, sized for max_rows tokens
    tile_expert: torch.Tensor
    tile_limit: torch.Tensor
    expanded_to_permuted: torch.Tensor
    permuted_to_expanded: torch.Tensor
    total_padded: torch.Tensor
    non_exiting_tiles: torch.Tensor
    # hybrid plan: old tile per new tile and back, each group's tile -> expert / mn_limit, [B pairs, S tiles, B tiles]
    old_tile: torch.Tensor
    new_tile: torch.Tensor
    b_expert: torch.Tensor
    b_limit: torch.Tensor
    s_expert: torch.Tensor
    s_limit: torch.Tensor
    counts: torch.Tensor
    # Hybrid rows: [0, s_offset) the B group, [s_offset, rows) the S group.
    a: torch.Tensor  # [rows, H/2] NVFP4 tokens
    a_sf: torch.Tensor  # [rows, H/16] E4M3 scales, row-major
    permuted_to_expanded_h: torch.Tensor  # [rows]
    b_token_ids: (
        torch.Tensor
    )  # FC1 token map of the B rows: row * top_k (a is already permuted)
    s_token_ids: torch.Tensor
    fc1: torch.Tensor  # flat; [rows, I/2] NVFP4 FC1 output
    fc1_sf: torch.Tensor  # flat; its MMA-layout scales, fc1_sf_cols bytes per row
    s_offset: int
    rows: int
    nbytes_own: (
        int  # bytes allocated here (the FC1 output may live in the served workspace)
    )


class F3hoRunner(msgspec.Struct, frozen=True, kw_only=True):
    min_rows: int
    max_rows: int
    top_k: int
    num_experts: int
    hidden: int
    inter: int
    fc1_sf_cols: int
    b_clusters: int  # persistent grid of the B group (2-CTA clusters)
    s_clusters: int
    alt_b_clusters: int = 0  # K31PF_F3HO_BSMS second split; 0 = none
    alt_s_clusters: int = 0
    alt_calls: dict[int, int] = {}  # calls per weights object while alternating
    bufs: _Buffers
    side: torch.cuda.Stream
    fork: torch.cuda.Event
    join: torch.cuda.Event

    def accepts(self, weights, num_tokens: int, top_k: int) -> bool:
        return (
            self.min_rows <= num_tokens <= self.max_rows
            and top_k == self.top_k
            and (weights.num_experts, weights.hidden, weights.inter)
            == (self.num_experts, self.hidden, self.inter)
            and not torch.cuda.is_current_stream_capturing()
        )

    def close(self) -> None:
        from cuda.bindings import runtime as cudart

        self.side.synchronize()
        cudart.cudaStreamDestroy(self.side.cuda_stream)

    def run(self, weights, x_fp4, x_sf, topk_ids, topk_weights, output):
        """weights: CuteDslA4W4Weights; x_fp4 / x_sf: _quantize_tokens(x); output: [T, H] BF16, zeroed here."""
        from flashinfer.fused_moe.cute_dsl.moe_utils import (
            moe_output_memset_inplace,
            moe_sort,
        )

        b = self.bufs
        num_tokens, top_k = topk_ids.shape
        sort = moe_sort(
            token_selected_experts=topk_ids.to(torch.int32),
            token_final_scales=topk_weights,
            num_experts=self.num_experts,
            top_k=top_k,
            local_expert_offset=0,
            num_local_experts=self.num_experts,
            tile_tokens_dim=_TILE,
            enable_pdl=True,
            out_tile_idx_to_expert_idx=b.tile_expert,
            out_tile_idx_to_mn_limit=b.tile_limit,
            out_expanded_idx_to_permuted_idx=b.expanded_to_permuted[
                : num_tokens * top_k
            ].view(num_tokens, top_k),
            out_permuted_idx_to_expanded_idx=b.permuted_to_expanded,
            out_total_num_padded_tokens=b.total_padded,
            out_num_non_exiting_tiles=b.non_exiting_tiles,
        )
        grids = self._grids(weights)
        self._plan_and_scatter(x_fp4, x_sf, sort)
        self._two_groups(lambda g: self._fc1(weights, g, grids))
        moe_output_memset_inplace(output)
        self._two_groups(lambda g: self._fc2(weights, g, topk_weights, output, grids))
        return output

    def _grids(self, weights) -> tuple[int, int]:
        if not self.alt_b_clusters:
            return self.b_clusters, self.s_clusters
        n = self.alt_calls.get(id(weights), 0)
        self.alt_calls[id(weights)] = n + 1
        if n % 2:
            return self.alt_b_clusters, self.alt_s_clusters
        return self.b_clusters, self.s_clusters

    def _plan_and_scatter(self, x_fp4, x_sf, sort):
        b = self.bufs
        tile_expert, tile_limit, e2p, p2e, _, non_exiting = sort
        nt_max = b.tile_expert.shape[0]
        _hyb_plan[(1,)](
            tile_expert,
            tile_limit,
            non_exiting,
            b.old_tile,
            b.b_expert,
            b.b_limit,
            b.s_expert,
            b.s_limit,
            b.counts,
            b.new_tile,
            BLOCK=triton.next_power_of_2(nt_max),
            num_warps=8,
        )
        wa = x_fp4.shape[1] * x_fp4.element_size() // 8
        ws = x_sf.shape[1] * x_sf.element_size() // 8
        a, a_sf = b.a.view(torch.int64), b.a_sf.view(torch.int64)
        blocks = dict(
            WA=wa, WS=ws, BA=triton.next_power_of_2(wa), BS=triton.next_power_of_2(ws)
        )
        _hyb_scatter[(x_fp4.shape[0],)](
            x_fp4.view(torch.int64),
            x_sf.view(torch.int64),
            a,
            a_sf,
            e2p,
            b.permuted_to_expanded_h,
            b.new_tile,
            b.counts,
            b.s_offset,
            TOPK=self.top_k,
            num_warps=2,
            **blocks,
        )
        _hyb_pad[(triton.cdiv(nt_max * _TILE, 64),)](
            a,
            a_sf,
            p2e,
            b.permuted_to_expanded_h,
            b.old_tile,
            tile_limit,
            non_exiting,
            b.counts,
            b.s_offset,
            ROWS=64,
            num_warps=4,
            **blocks,
        )

    def _group(self, g, grids):
        b = self.bufs
        if g == "B":
            return (
                0,
                b.s_offset,
                b.b_expert,
                b.b_limit,
                b.counts[0:1],
                _B_GEMM,
                grids[0],
            )
        return (
            b.s_offset,
            b.rows,
            b.s_expert,
            b.s_limit,
            b.counts[1:2],
            _S_GEMM,
            grids[1],
        )

    def _sf_view(self, r0, r1):
        cols = self.fc1_sf_cols
        return self.bufs.fc1_sf[r0 * cols : r1 * cols].view(
            32, 4, (r1 - r0) // 128, 4, cols // 4, 1
        )

    def _fc1_out(self, r0, r1):
        half = self.inter // 2
        return self.bufs.fc1[r0 * half : r1 * half].view(r1 - r0, half)

    def _fc1(self, weights, g, grids):
        from flashinfer.fused_moe.cute_dsl.moe_utils import (
            normalize_cute_dsl_moe_activation_type,
        )
        from flashinfer.tllm_enums import ActivationType

        from sglang.srt.layers.moe.k31_vendor.fi072_gather_act_fusion import (
            blockscaled_contiguous_gather_grouped_gemm_act_fusion as fc1,
        )

        r0, r1, tile_e, tile_l, n_tiles, (tiler, inst, cluster), grid = self._group(
            g, grids
        )
        act, gated = normalize_cute_dsl_moe_activation_type(ActivationType.Swiglu.value)
        b = self.bufs
        fc1(
            a=b.a[r0:r1],
            b=weights.w13,
            a_scale=b.a_sf[r0:r1],
            b_scale=weights.w13_sf,
            alpha=weights.w1_alpha,
            tile_idx_to_expert_idx=tile_e,
            tile_idx_to_mn_limit=tile_l,
            token_id_mapping=b.b_token_ids if g == "B" else b.s_token_ids,
            num_non_exiting_tiles=n_tiles,
            out=self._fc1_out(r0, r1),
            out_scale=self._sf_view(r0, r1),
            global_scale=weights.unit_scale,
            a_per_token_scale=None,
            c_dtype="float4_e2m1fn",
            a_dtype="float4_e2m1fn",
            b_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn",
            sf_vec_size=_SF_VEC,
            quantize_output=True,
            topk=self.top_k,
            mma_tiler_mn=tiler[:2],
            cluster_shape_mn=cluster,
            mma_tiler=tiler,
            mma_inst_shape=inst,
            enable_pdl=True,
            activation_type=act.value,
            situ_beta=weights.beta,
            situ_linear_beta=weights.lbeta,
            gated=gated,
            a_path="tileskip",
            max_active_clusters=grid,
        )

    def _fc2(self, weights, g, topk_weights, output, grids):
        from sglang.srt.layers.moe.k31_vendor.fi072_finalize_fusion import (
            blockscaled_contiguous_grouped_gemm_finalize_fusion as fc2,
        )

        r0, r1, tile_e, tile_l, n_tiles, (tiler, inst, cluster), grid = self._group(
            g, grids
        )
        fc2(
            a=self._fc1_out(r0, r1),
            b=weights.w2,
            a_scale=self._sf_view(r0, r1),
            b_scale=weights.w2_sf,
            alpha=weights.w2_alpha,
            tile_idx_to_expert_idx=tile_e,
            num_non_exiting_tiles=n_tiles,
            tile_idx_to_mn_limit=tile_l,
            permuted_idx_to_expanded_idx=self.bufs.permuted_to_expanded_h[r0:r1],
            token_final_scales=topk_weights,
            out=output,
            a_per_token_scale=None,
            a_dtype="float4_e2m1fn",
            b_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn",
            sf_vec_size=_SF_VEC,
            out_dtype="bfloat16",
            mma_tiler_mn=tiler[:2],
            mma_tiler=tiler,
            mma_inst_shape=inst,
            cluster_shape_mn=cluster,
            enable_pdl=True,
            use_fused_finalize=True,
            max_active_clusters=grid,
        )

    def _two_groups(self, launch):
        # Fork / join by events only: the S group's inputs and the output are ordered on the main stream before the fork,
        # and the main stream waits for the join before anything reuses them.
        main = torch.cuda.current_stream()
        self.fork.record(main)
        self.side.wait_event(self.fork)
        launch("B")
        with torch.cuda.stream(self.side):
            launch("S")
        self.join.record(self.side)
        main.wait_event(self.join)


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    """A stream of its own: torch's pooled streams are handed out round-robin and can alias a busy stream."""
    from cuda.bindings import runtime as cudart

    with torch.cuda.device(device):
        err, stream = cudart.cudaStreamCreateWithFlags(cudart.cudaStreamNonBlocking)
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaStreamCreateWithFlags: {err}")
    return torch.cuda.ExternalStream(int(stream), device=device)


def _buffers(
    *,
    num_experts,
    hidden,
    inter,
    top_k,
    max_rows,
    fc1_sf_cols,
    device,
    served_fc1,
    served_fc1_sf,
):
    from flashinfer.fused_moe.cute_dsl.moe_utils import (
        get_max_num_permuted_tokens,
        get_max_num_tiles,
    )

    nt_max = get_max_num_tiles(max_rows, top_k, num_experts, _TILE)
    permuted = get_max_num_permuted_tokens(max_rows, top_k, num_experts, _TILE)
    s_offset = (permuted + 255) // 256 * 256
    rows = s_offset + num_experts * _TILE
    own = []

    def new(n, dtype=torch.int32, fill=None):
        t = (
            torch.empty(n, dtype=dtype, device=device)
            if fill is None
            else torch.full(
                (n,) if isinstance(n, int) else n, fill, dtype=dtype, device=device
            )
        )
        own.append(t)
        return t

    # The served path and this one never run at the same time, so the served FC1 output buffers host this one's if
    # they are large enough.
    fc1 = (
        served_fc1
        if served_fc1.numel() >= rows * inter // 2
        else new(rows * inter // 2, torch.uint8)
    )
    fc1_sf = (
        served_fc1_sf
        if served_fc1_sf.numel() >= rows * fc1_sf_cols
        else new(rows * fc1_sf_cols, torch.uint8)
    )
    bufs = _Buffers(
        tile_expert=new(nt_max),
        tile_limit=new(nt_max),
        expanded_to_permuted=new(max_rows * top_k),
        permuted_to_expanded=new(permuted),
        total_padded=new(1),
        non_exiting_tiles=new(1),
        old_tile=new(nt_max + 1),
        new_tile=new(nt_max + 1),
        b_expert=new(nt_max + 1),
        b_limit=new(nt_max + 1),
        s_expert=new(num_experts + 1),
        s_limit=new(num_experts + 1),
        counts=new(4, fill=0),
        a=new((rows, hidden // 2), torch.uint8, fill=0),
        a_sf=new((rows, hidden // _SF_VEC), torch.uint8, fill=0),
        permuted_to_expanded_h=new(rows, fill=-1),
        b_token_ids=torch.arange(s_offset, device=device, dtype=torch.int32) * top_k,
        s_token_ids=torch.arange(num_experts * _TILE, device=device, dtype=torch.int32)
        * top_k,
        fc1=fc1,
        fc1_sf=fc1_sf,
        s_offset=s_offset,
        rows=rows,
        nbytes_own=0,
    )
    nbytes = (
        sum(t.nbytes for t in own) + bufs.b_token_ids.nbytes + bufs.s_token_ids.nbytes
    )
    return msgspec.structs.replace(bufs, nbytes_own=nbytes)


def unsupported_reason(device: torch.device) -> str | None:
    import flashinfer

    if flashinfer.__version__ != FLASHINFER_VERSION:
        return f"flashinfer {flashinfer.__version__} installed, the vendored files are {FLASHINFER_VERSION}"
    root = os.path.join(os.path.dirname(flashinfer.__file__), "fused_moe", "cute_dsl")
    for rel, want in _STOCK_SHA256.items():
        with open(os.path.join(root, rel), "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != want:
                return (
                    f"installed {rel} is not the 0.7.2 file the vendored copy came from"
                )
    if torch.cuda.get_device_capability(device) != (10, 7):
        return f"needs SM107 (Rubin), device is SM{''.join(map(str, torch.cuda.get_device_capability(device)))}"
    return None


def build(
    *,
    num_experts: int,
    hidden: int,
    inter: int,
    top_k: int,
    min_rows: int,
    max_rows: int,
    fc1_sf_cols: int,
    device: torch.device,
    served_fc1: torch.Tensor,
    served_fc1_sf: torch.Tensor,
) -> F3hoRunner:
    nsm = torch.cuda.get_device_properties(device).multi_processor_count
    word = os.environ.get(_BSMS_ENV, "").strip()
    b_sms = tuple(int(v) for v in word.split(",")) if word else (_B_SMS,)
    if len(b_sms) > 2 or any(b <= 0 or b % 2 or nsm - b < 8 for b in b_sms):
        raise RuntimeError(
            f"{_BSMS_ENV}={word!r}: one or two even B-group SM counts, each leaving >= 8 of {nsm} SMs"
        )
    alt = b_sms[1] if len(b_sms) == 2 else 0
    return F3hoRunner(
        min_rows=min_rows,
        max_rows=max_rows,
        top_k=top_k,
        num_experts=num_experts,
        hidden=hidden,
        inter=inter,
        fc1_sf_cols=fc1_sf_cols,
        b_clusters=b_sms[0] // 2,
        s_clusters=nsm - b_sms[0],
        alt_b_clusters=alt // 2,
        alt_s_clusters=nsm - alt if alt else 0,
        bufs=_buffers(
            num_experts=num_experts,
            hidden=hidden,
            inter=inter,
            top_k=top_k,
            max_rows=max_rows,
            fc1_sf_cols=fc1_sf_cols,
            device=device,
            served_fc1=served_fc1,
            served_fc1_sf=served_fc1_sf,
        ),
        side=_side_stream(device),
        fork=torch.cuda.Event(),
        join=torch.cuda.Event(),
    )
