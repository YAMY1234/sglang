# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ported from wzhao18/vllm eafa84b50 vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/gemm/sm107/push_epilogue.py (wcore WCORER153.3 Tier 0 vendoring)
# wcore opsp1 (WCORER161.17, rig only): + the swap_ab path (_push_swap); the non-swap path is unchanged.
# wcore opsp2 (WCORER161.18, rig only): + swap form C (push 4 / 5: one TMA tensor store per owner segment, swap_tmap_table).
# wcore prr1 (WCORER161.22, rig only): + push 6 = form C pipelined per 32-token round (swap_tmap_table_rounds).
"""Reduce-scatter push epilogue for the vendored sm_107 MXFP8 GEMM (``prewait`` kind
"pre", ``Sm107BlockScaledPersistentDenseGemmKernel(push=True)``): the SP
o-projection's partial rows go straight into their owners' Lamport receive slots
(``common.sp_comm.SpComm`` recv ring) instead of a local output tile, so the owner
kernel ``attn_res.sp_fused.SpReduceAttnRes`` runs with ``push=False`` (as after
``oproj.sp.SpOprojWarp``).

Per tile (one tile per CTA: ``prewait.Mxfp8PreGemm`` checks it): TMEM -> FP32 -> BF16
(RN, as the TMA-store epilogue; alpha is 1) packed into the rows of a token-major tile
in the drained operand ring, then each row leaves to its owner's slot ``peers[o] +
(rank cap + row - o n, feature)`` (store mode 3: one cp.async.bulk per row, words
sanitized by ``positive_zero32`` as ``SpReduceAttnRes(push=True)`` pushes them; modes 1 /
2: 16-byte relaxed.sys / weak stores, kept for the bench). The owner receives bit for
bit the words of the GEMM + push pair this replaces.

The push arguments ride in the GEMM's alpha buffer (float32 [ARGS]): [0] alpha 1.0;
int32 [1] rank, [2] n (rows per owner), [3] cap (rows per sender slot), [4] R (valid
rows); int64 [4 + o] owner o's receive base (``SpComm.views(parity)`` peers)."""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass import Float32, Int32, Int64, Uint32

from ...common.primitives import asm, bf16x2, load_words, store_relaxed, store_words
from ...common.sp_comm import positive_zero32
# FLATW4 piece 2 (push 7): the served stage unit math, imported so the bytes stay those of splitk_cg2_stage.stage_units
from ...common.mx_rows import fmax_f32, max_abs
from ...common.primitives import pack_pair, unpack_bf16
from ...common.primitives import pack_e2m1
from ..splitk_cg2_stage import _ld_shared_f32x4, _mul_rn, _st_shared_f32, _st_u8, _stfold_byte, _stfold_exp_inv

ARGS = 16  # float32 words of the alpha / push-argument buffer
WIDTH = 7168  # output features (the hidden size): the receive slot's row pitch
ROWS = 128  # tile rows per CTA (the pre tactics: M128, or M256 over a CTA pair)
PAD = 16  # staging row padding (bytes)
# wcore FLATW4 piece 2 v0.1 (WCORER330.10, rig only): push mode 7 'stage'. The W4A4 pre kernel's FP32 tile goes to a token-major
# FP32 staging tile in the drained A ring (token row pitch SROW_STAGE: 128 features x 4 B + 16 B), then the served MoE front latent
# stage (splitk_cg2_stage.stage_units math: BF16 routed row, MXFP4 x nibbles, one scale byte a block of 32) is written from it.
STAGE = 7
SROW_STAGE = 528


SROW_SWAP = 320  # swap_ab staging: token-row pitch (256 B of a CTA's 128 features + 64 B; 80 words = 16 mod 32 banks)


def staging_bytes(tile_n: int, swap: bool = False, push: int = 0) -> int:
    if push == STAGE:  # FLATW4 piece 2: counted in A-ring elements of the 4-bit weights (2 a byte)
        return 2 * tile_n * SROW_STAGE
    return tile_n * SROW_SWAP if swap else ROWS * (2 * tile_n + PAD)


TMAP_SLOTS = 20  # swap form C: tensor maps for (token tile j < 5) x (owner o < 4), 128 B each
TMAP_SLOTS_R = 72  # push 6: tensor maps for (32-token round g < 18) x (owner o < 4), 128 B each
_CU = []


def _encode_tmap(addr, dims, strides, box, swizzle):
    """cuTensorMapEncodeTiled: UINT16 elements, no interleave, L2 128B promotion, no OOB fill."""
    import ctypes

    if not _CU:
        lib = ctypes.CDLL("libcuda.so.1")
        lib.cuTensorMapEncodeTiled.restype = ctypes.c_int
        _CU.append(lib)
    r = len(dims)
    raw = ctypes.create_string_buffer(256)
    p = ctypes.addressof(raw)
    p += (-p) % 64  # CUtensorMap is 64-byte aligned
    u64, u32 = ctypes.c_uint64, ctypes.c_uint32
    rc = _CU[0].cuTensorMapEncodeTiled(
        ctypes.c_void_p(p), ctypes.c_int(1), u32(r), ctypes.c_void_p(addr),
        (u64 * r)(*dims), (u64 * (r - 1))(*strides), (u32 * r)(*box), (u32 * r)(*([1] * r)),
        ctypes.c_int(0), ctypes.c_int(swizzle), ctypes.c_int(2), ctypes.c_int(0),
    )
    if rc != 0:
        raise RuntimeError(f"cuTensorMapEncodeTiled rc {rc} dims {dims} strides {strides} box {box}")
    return ctypes.string_at(p, 128)


def swap_segments(n, rows, tile_n, tp):
    """(j, o, lo, hi): token tile j's tokens [lo, hi) that owner o receives."""
    out = []
    for j in range(-(-rows // tile_n)):
        for o in range(tp):
            lo, hi = max(j * tile_n, o * n), min((j + 1) * tile_n, (o + 1) * n, rows)
            if hi > lo:
                out.append((j, o, lo, hi))
    return out


def swap_tmap_table(peers, rank, n, cap, rows, tile_n, push, device):
    """wcore opsp2 (rig only): form C's map table (uint8 [TMAP_SLOTS * 128], device) for owner
    receive bases ``peers`` (ints): slot j * 4 + o maps owner o's rows (rank cap + lo - o n) ..
    for the segment [lo, hi) of ``swap_segments``. push 4: 3D (64, WIDTH / 64, hi - lo), strides
    (128, 2 WIDTH) B, box (64, 2, tile_n), 128B swizzle; push 5: 2D (WIDTH, hi - lo), stride
    2 WIDTH B, box (128, tile_n), no swizzle."""
    import torch

    if -(-rows // tile_n) * 4 > TMAP_SLOTS or len(peers) > 4:
        raise ValueError(f"swap_tmap_table: rows {rows} tile {tile_n} TP {len(peers)}")
    out = bytearray(TMAP_SLOTS * 128)
    for j, o, lo, hi in swap_segments(n, rows, tile_n, len(peers)):
        addr = int(peers[o]) + (rank * cap + lo - o * n) * WIDTH * 2
        if push == 4:
            m = _encode_tmap(addr, (64, WIDTH // 64, hi - lo), (128, WIDTH * 2), (64, 2, tile_n), 3)
        elif push == 5:
            m = _encode_tmap(addr, (WIDTH, hi - lo), (WIDTH * 2,), (128, tile_n), 0)
        else:
            raise ValueError(f"swap_tmap_table: push {push}")
        out[(j * 4 + o) * 128:(j * 4 + o + 1) * 128] = m
    return torch.frombuffer(out, dtype=torch.uint8).to(device)


def swap_tmap_table_rounds(peers, rank, n, cap, rows, device):
    """wcore prr1 (rig only): push 6's map table (uint8 [TMAP_SLOTS_R * 128], device). Slot g * 4 + o maps owner o's
    rows of round g: tokens [lo, hi) = [max(32 g, o n), min(32 g + 32, (o + 1) n, rows)) at owner rows
    (rank cap + lo - o n) ..; 3D (64, WIDTH / 64, hi - lo), strides (128, 2 WIDTH) B, box (64, 2, 32), 128B swizzle.
    The box starts at the map's row 0 and clips at hi, so its in-bound rows are exactly the round's segment."""
    import torch

    tp = len(peers)
    if -(-rows // 32) * 4 > TMAP_SLOTS_R or tp > 4:
        raise ValueError(f"swap_tmap_table_rounds: rows {rows} TP {tp}")
    out = bytearray(TMAP_SLOTS_R * 128)
    for g in range(-(-rows // 32)):
        for o in range(tp):
            lo, hi = max(32 * g, o * n), min(32 * g + 32, (o + 1) * n, rows)
            if hi > lo:
                addr = int(peers[o]) + (rank * cap + lo - o * n) * WIDTH * 2
                m = _encode_tmap(addr, (64, WIDTH // 64, hi - lo), (128, WIDTH * 2), (64, 2, 32), 3)
                out[(g * 4 + o) * 128:(g * 4 + o + 1) * 128] = m
    return torch.frombuffer(out, dtype=torch.uint8).to(device)


@asm(Uint32)
def swap_pair_word(a, b, sel):
    """swap_ab: this lane holds feature f at tokens (t0, t1) = (a, b). BF16x2 (a | b), exchanged
    with lane ^ 1 (feature f ^ 1), prmt into the feature-pair word (f even | f odd) of token t0
    (even lane, sel 0x5410) or t1 (odd lane, sel 0x3276); the Lamport sentinel word 0x80000000
    becomes 0 (positive_zero32)."""
    code = (
        "{ .reg .b32 w,r; .reg .pred z; cvt.rn.bf16x2.f32 w,$2,$1; "
        "shfl.sync.bfly.b32 r,w,1,0x1f,0xffffffff; prmt.b32 $0,w,r,$3; "
        "setp.eq.u32 z,$0,0x80000000; @z mov.b32 $0,0; }"
    )
    return code, "=r,f,f,r", (Float32(a), Float32(b), Uint32(sel))


@asm()
def tmem_ld16(taddr):
    """tcgen05.ld 32x32b.x16: 16 columns of this warp's 32 TMEM lanes."""
    regs = ",".join(f"${i}" for i in range(16))
    code = "tcgen05.ld.sync.aligned.32x32b.x16.b32 {" + regs + "}, [$16];"
    return code, ",".join(["=f"] * 16) + ",r,~{memory}", (Int32(taddr),), (Float32,) * 16


@asm()
def tmem_wait_n(*vals):
    n = len(vals)
    cons = ",".join(["=f"] * n) + "," + ",".join(str(i) for i in range(n))
    return "tcgen05.wait::ld.sync.aligned;", cons, tuple(vals), (Float32,) * n


@asm()
def bulk_s2g(dst, src, size):
    code = "cp.async.bulk.global.shared::cta.bulk_group [$0], [$1], $2;"
    return code, "l,r,r,~{memory}", (Int64(dst), Int32(src), Int32(size))


@asm()
def bulk_commit_wait_read():
    code = "cp.async.bulk.commit_group; cp.async.bulk.wait_group.read 0;"
    return code, "~{memory}", ()


@asm()
def fence_proxy_async_smem():
    return "fence.proxy.async.shared::cta;", "~{memory}", ()


@asm()
def tmap_acquire(tmap):
    """A host-written tensor map in global memory: acquire it in the tensormap proxy (.sys: written by
    cudaMemcpy, CUDA Programming Guide 4.12), then prefetch it."""
    code = "fence.proxy.tensormap::generic.acquire.sys [$0], 128; prefetch.tensormap [$0];"
    return code, "l,~{memory}", (Int64(tmap),)


@asm()
def tma_store_3d(tmap, c0, c1, c2, src):
    code = "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [$0, {$1, $2, $3}], [$4];"
    return code, "l,r,r,r,r,~{memory}", (Int64(tmap), Int32(c0), Int32(c1), Int32(c2), Int32(src))


@asm()
def tma_store_2d(tmap, c0, c1, src):
    code = "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [$0, {$1, $2}], [$3];"
    return code, "l,r,r,r,~{memory}", (Int64(tmap), Int32(c0), Int32(c1), Int32(src))


@cute.jit
def epilogue_push(gemm_kernel, epi_tidx: Int32, acc_tmem_ptr, mma_tile_coord_mnl,
                  cta_v: Int32, acc_consumer_state: pipeline.PipelineState,
                  acc_pipeline: pipeline.PipelineAsync, aux: cute.Tensor,
                  stage: Int32) -> pipeline.PipelineState:  # fmt: skip
    """One tile's push (module docstring). Thread (warp w, lane l) = TMEM lane 32 w + l
    = tile row 32 w + l of this CTA (M128 per CTA, as every pre tactic); its 16-column
    TMEM loads are BF16-packed into its row of the token-major staging tile, then the
    sanitized 16-byte chunks leave along rows (``acc_tmem_ptr``: the accumulator stage
    0 column; stage s is ``tile_n`` columns further, as the kernel allocates them)."""
    if cutlass.const_expr(gemm_kernel.push == STAGE):  # FLATW4 piece 2 (rig only)
        return _stage_swap(gemm_kernel, epi_tidx, acc_tmem_ptr, mma_tile_coord_mnl, cta_v,
                           acc_consumer_state, acc_pipeline, aux, stage)
    if cutlass.const_expr(gemm_kernel.weight_is_a):
        return _push_swap(gemm_kernel, epi_tidx, acc_tmem_ptr, mma_tile_coord_mnl, cta_v,
                          acc_consumer_state, acc_pipeline, aux, stage)
    tile_n = cutlass.const_expr(gemm_kernel.mma_tiler[1])
    stride = cutlass.const_expr(2 * tile_n + PAD)
    words = cute.make_tensor(cute.recast_ptr(aux.iterator, dtype=Int32), cute.make_layout(ARGS))
    bases = cute.make_tensor(
        cute.recast_ptr(aux.iterator, dtype=Int64), cute.make_layout(ARGS // 2)
    )
    warp = epi_tidx // 32
    taddr = (
        Int32(acc_tmem_ptr.toint()) + acc_consumer_state.index * tile_n + ((32 * warp) << 16)
    )
    acc_pipeline.consumer_wait(acc_consumer_state)
    row_smem = stage + epi_tidx * stride
    for c0 in cutlass.range_constexpr(0, tile_n, 16):
        vals = tmem_wait_n(*tmem_ld16(taddr + c0))
        packed = tuple(bf16x2(vals[2 * j], vals[2 * j + 1]) for j in range(8))
        if cutlass.const_expr(gemm_kernel.push == 3):  # the bulk copies send smem as is
            packed = tuple(positive_zero32(w) for w in packed)
        store_words(row_smem + c0 * 2, packed[0:4], shared=True)
        store_words(row_smem + c0 * 2 + 16, packed[4:8], shared=True)
    with cute.arch.elect_one():
        acc_pipeline.consumer_release(acc_consumer_state)
    acc_consumer_state.advance()
    if cutlass.const_expr(gemm_kernel.push == 3):
        fence_proxy_async_smem()
    threads = cutlass.const_expr(32 * len(gemm_kernel.epilogue_warp_id))
    pipeline.NamedBarrier(
        barrier_id=gemm_kernel.epilog_sync_bar_id, num_threads=threads
    ).arrive_and_wait()

    rank, n, cap, rows = words[1], words[2], words[3], words[4]
    row0 = mma_tile_coord_mnl[0] * gemm_kernel.mma_tiler[0] + cta_v * ROWS
    col0 = mma_tile_coord_mnl[1] * tile_n
    chunks = cutlass.const_expr(tile_n // 8)  # 16-byte chunks per staged row
    if cutlass.const_expr(gemm_kernel.push == 3):
        # one bulk copy of this thread's staged row (2 tile_n bytes) to its owner slot
        row = row0 + epi_tidx
        if row < rows:
            owner = row // n
            offset = Int64((rank * cap + row - owner * n) * WIDTH + col0) * 2
            bulk_s2g(bases[4 + owner] + offset, stage + epi_tidx * stride, 2 * tile_n)
        bulk_commit_wait_read()
    for k in cutlass.range_constexpr(chunks * ROWS // threads if gemm_kernel.push < 3 else 0):
        index = k * threads + epi_tidx
        lr, c = index // chunks, index % chunks
        row = row0 + lr
        if row < rows:
            owner = row // n
            offset = Int64((rank * cap + row - owner * n) * WIDTH + col0 + c * 8) * 2
            data = load_words(stage + lr * stride + c * 16, count=4, shared=True)
            clean = tuple(positive_zero32(w) for w in data)
            if cutlass.const_expr(gemm_kernel.push == 2):
                store_words(bases[4 + owner] + offset, clean)  # weak: self-validating words
            else:
                store_relaxed(bases[4 + owner] + offset, clean)
    return acc_consumer_state



@cute.jit
def _push_swap(gemm_kernel, epi_tidx: Int32, acc_tmem_ptr, mma_tile_coord_mnl,
               cta_v: Int32, acc_consumer_state: pipeline.PipelineState,
               acc_pipeline: pipeline.PipelineAsync, aux: cute.Tensor,
               stage: Int32) -> pipeline.PipelineState:  # fmt: skip
    """wcore opsp1 (rig only). swap_ab tile: TMEM lane 32 w + l = feature feat0 + 32 w + l of
    this CTA's 128 (M128 a CTA), TMEM column j = token tok0 + j. A token's 128 features of
    this CTA are one 256-byte segment of its owner row, written as 64 feature-pair words.
    push 3 (form B): words -> token-major smem rows -> fence.proxy.async -> one named barrier ->
    thread j bulk-copies token row j (one cp.async.bulk of 256 B, as the served mode 3).
    push 1 / 2 (form A): words stored straight to the owner rows (st.relaxed.sys / weak st.global
    of 4 B; the reader polls 16-byte chunks word by word, so every word is self-validating)."""
    tile_n = cutlass.const_expr(gemm_kernel.mma_tiler[1])
    words = cute.make_tensor(cute.recast_ptr(aux.iterator, dtype=Int32), cute.make_layout(ARGS))
    bases = cute.make_tensor(
        cute.recast_ptr(aux.iterator, dtype=Int64), cute.make_layout(ARGS // 2)
    )
    warp = epi_tidx // 32
    lane = epi_tidx % 32
    odd = lane % 2
    sel = Int32(0x5410) - odd * Int32(0x5410 - 0x3276)
    fpair = 32 * warp + lane - odd  # this lane pair's first feature within the CTA's 128
    taddr = (
        Int32(acc_tmem_ptr.toint()) + acc_consumer_state.index * tile_n + ((32 * warp) << 16)
    )
    rank, n, cap, rows = words[1], words[2], words[3], words[4]
    feat0 = mma_tile_coord_mnl[0] * gemm_kernel.mma_tiler[0] + cta_v * ROWS
    tok0 = mma_tile_coord_mnl[1] * tile_n
    if cutlass.const_expr(gemm_kernel.push == 4 or gemm_kernel.push == 5):
        # form C: thread e < 4 stores owner tok0 // n + e's segment (if it has one in this tile)
        o_c = tok0 // n + epi_tidx
        slot = bases[3] + Int64((mma_tile_coord_mnl[1] * 4 + o_c) * 128)
        if epi_tidx < 4 and o_c * n < rows and o_c * n < tok0 + tile_n:
            tmap_acquire(slot)
    if cutlass.const_expr(gemm_kernel.push == 6):
        # push 6: thread e < 4 acquires round g's map of owner b // n + e (b = tok0 + c0), every round of the tile
        for c0 in cutlass.range_constexpr(0, tile_n, 32):
            b6 = tok0 + c0
            o6 = b6 // n + epi_tidx
            if epi_tidx < 4 and b6 < rows and o6 * n < rows and o6 * n < b6 + 32:
                tmap_acquire(bases[3] + Int64(((b6 // 32) * 4 + o6) * 128))
    acc_pipeline.consumer_wait(acc_consumer_state)
    if cutlass.const_expr(gemm_kernel.push == 3):
        srow = stage + odd * SROW_SWAP + fpair * 2
        for c0 in cutlass.range_constexpr(0, tile_n, 32):
            vals = tmem_wait_n(*tmem_ld16(taddr + c0), *tmem_ld16(taddr + c0 + 16))
            for p in cutlass.range_constexpr(16):
                w = swap_pair_word(vals[2 * p], vals[2 * p + 1], sel)
                store_words(srow + (c0 + 2 * p) * SROW_SWAP, (w,), shared=True)
        with cute.arch.elect_one():
            acc_pipeline.consumer_release(acc_consumer_state)
        acc_consumer_state.advance()
        fence_proxy_async_smem()
        threads = cutlass.const_expr(32 * len(gemm_kernel.epilogue_warp_id))
        pipeline.NamedBarrier(
            barrier_id=gemm_kernel.epilog_sync_bar_id, num_threads=threads
        ).arrive_and_wait()
        if epi_tidx < tile_n:
            tok = tok0 + epi_tidx
            if tok < rows:
                owner = tok // n
                offset = Int64((rank * cap + tok - owner * n) * WIDTH + feat0) * 2
                bulk_s2g(bases[4 + owner] + offset, stage + epi_tidx * SROW_SWAP, 2 * ROWS)
        bulk_commit_wait_read()
    elif cutlass.const_expr(gemm_kernel.push == 6):
        # push 6 (wcore prr1, rig only): form C pipelined per 32-token round. Round c0: TMEM loads + word build +
        # swizzled staging (push 4's layout: token t = 128-B rows 2 t + hh, chunk c at c ^ (r % 8)), writer-side
        # fence.proxy.async.shared::cta, named barrier (all epilogue threads staged the round), then thread e < 4 stores
        # owner o = b // n + e's rows of the round through slot (b // 32, o) of swap_tmap_table_rounds; the source is the
        # owner's first staged row in the round (e > 0: o n - b rows in). Rounds use disjoint stage rows (no reuse in a
        # tile); one commit + wait_group.read 0 before the CTA's smem can be reused, as push 4.
        hh = warp // 2
        fin = fpair % 64
        cx0 = (fin // 8) ^ (4 * odd + hh)
        rowb = stage + hh * 128 + 512 * odd + (fin % 8) * 2
        aq = (rowb + cx0 * 16, rowb + (cx0 ^ 2) * 16)
        threads = cutlass.const_expr(32 * len(gemm_kernel.epilogue_warp_id))
        kmul = cutlass.const_expr(1 - gemm_kernel.dbg_pr)
        for c0 in cutlass.range_constexpr(0, tile_n, 32):
            vals = tmem_wait_n(*tmem_ld16(taddr + c0), *tmem_ld16(taddr + c0 + 16))
            for q in cutlass.range_constexpr(16):
                ta = 4 * (q // 2) + q % 2
                w = swap_pair_word(vals[ta], vals[ta + 2], sel)
                store_words(aq[q % 2] + 256 * (c0 + ta), (w,), shared=True)
            fence_proxy_async_smem()
            pipeline.NamedBarrier(
                barrier_id=gemm_kernel.epilog_sync_bar_id, num_threads=threads
            ).arrive_and_wait()
            b6 = tok0 + c0
            o6 = b6 // n + epi_tidx
            if epi_tidx < 4 and b6 < rows and o6 * n < rows and o6 * n < b6 + 32:
                k6 = (o6 * n - b6) * ((epi_tidx + 3) // 4) * kmul
                tma_store_3d(bases[3] + Int64(((b6 // 32) * 4 + o6) * 128), 0, feat0 // 64, 0,
                             stage + (c0 + k6) * 256)
        with cute.arch.elect_one():
            acc_pipeline.consumer_release(acc_consumer_state)
        acc_consumer_state.advance()
        bulk_commit_wait_read()
    elif cutlass.const_expr(gemm_kernel.push >= 4):
        # form C (wcore opsp2, rig only): stage the tile token-major (256 B a token, the TMA box),
        # then one TMA tensor store per owner segment through slot (token tile, owner) of the
        # swap_tmap_table map table: the box's row 0 is the segment's first token; both ends clip.
        if cutlass.const_expr(gemm_kernel.push == 4):
            # 128B swizzle: token t = rows 2 t + hh of 128 B (feature half hh = warp // 2); 16-B chunk
            # c of row r sits at c ^ (r % 8) (the stage is 1024-B aligned). Lane pairs take tokens
            # (t, t + 2): even and odd lanes' rows differ in bit 2 of r % 8 -> disjoint chunk groups.
            hh = warp // 2
            fin = fpair % 64
            cx0 = (fin // 8) ^ (4 * odd + hh)
            rowb = stage + hh * 128 + 512 * odd + (fin % 8) * 2
            aq = (rowb + cx0 * 16, rowb + (cx0 ^ 2) * 16)
            if cutlass.const_expr(gemm_kernel.dbg_pc != 3):  # wcore pfr1 (rig only): dbg_pc 3 skips the front
                for c0 in cutlass.range_constexpr(0, tile_n, 32):
                    vals = tmem_wait_n(*tmem_ld16(taddr + c0), *tmem_ld16(taddr + c0 + 16))
                    for q in cutlass.range_constexpr(16):
                        ta = 4 * (q // 2) + q % 2
                        w = swap_pair_word(vals[ta], vals[ta + 2], sel)
                        store_words(aq[q % 2] + 256 * (c0 + ta), (w,), shared=True)
        else:
            # push 5: no swizzle, pitch 256 B, lane pairs on tokens (t, t + 1) (2-way bank conflict)
            srow = stage + odd * 256 + fpair * 2
            for c0 in cutlass.range_constexpr(0, tile_n, 32):
                vals = tmem_wait_n(*tmem_ld16(taddr + c0), *tmem_ld16(taddr + c0 + 16))
                for p in cutlass.range_constexpr(16):
                    w = swap_pair_word(vals[2 * p], vals[2 * p + 1], sel)
                    store_words(srow + (c0 + 2 * p) * 256, (w,), shared=True)
        with cute.arch.elect_one():
            acc_pipeline.consumer_release(acc_consumer_state)
        acc_consumer_state.advance()
        fence_proxy_async_smem()
        threads = cutlass.const_expr(32 * len(gemm_kernel.epilogue_warp_id))
        pipeline.NamedBarrier(
            barrier_id=gemm_kernel.epilog_sync_bar_id, num_threads=threads
        ).arrive_and_wait()
        if epi_tidx < 4 and o_c * n < rows and o_c * n < tok0 + tile_n:
            koff = (o_c * n - tok0) * ((epi_tidx + 3) // 4)  # thread 0's owner starts at or before tok0
            if cutlass.const_expr(gemm_kernel.push == 4):
                tma_store_3d(slot, 0, feat0 // 64, 0, stage + koff * 256)
            else:
                tma_store_2d(slot, feat0, 0, stage + koff * 256)
        bulk_commit_wait_read()
    else:
        for c0 in cutlass.range_constexpr(0, tile_n, 16):
            vals = tmem_wait_n(*tmem_ld16(taddr + c0))
            wds = tuple(swap_pair_word(vals[2 * p], vals[2 * p + 1], sel) for p in range(8))
            first = tok0 + c0
            o_first = first // n
            if o_first == (first + 15) // n and first + 15 < rows:  # warp-uniform
                base = bases[4 + o_first] + Int64(
                    (rank * cap + first + odd - o_first * n) * WIDTH + feat0 + fpair
                ) * 2
                for p in cutlass.range_constexpr(8):
                    if cutlass.const_expr(gemm_kernel.push == 2):
                        store_words(base + 4 * p * WIDTH, (wds[p],))
                    else:
                        store_relaxed(base + 4 * p * WIDTH, (wds[p],))
            else:
                for p in cutlass.range_constexpr(8):
                    tok = first + 2 * p + odd
                    if tok < rows:
                        owner = tok // n
                        ptr = bases[4 + owner] + Int64(
                            (rank * cap + tok - owner * n) * WIDTH + feat0 + fpair
                        ) * 2
                        if cutlass.const_expr(gemm_kernel.push == 2):
                            store_words(ptr, (wds[p],))
                        else:
                            store_relaxed(ptr, (wds[p],))
        with cute.arch.elect_one():
            acc_pipeline.consumer_release(acc_consumer_state)
        acc_consumer_state.advance()
    return acc_consumer_state


@cute.jit
def _stage_swap(gemm_kernel, epi_tidx: Int32, acc_tmem_ptr, mma_tile_coord_mnl,
                cta_v: Int32, acc_consumer_state: pipeline.PipelineState,
                acc_pipeline: pipeline.PipelineAsync, aux: cute.Tensor,
                stage: Int32) -> pipeline.PipelineState:  # fmt: skip
    """FLATW4 piece 2 v0.1 (wcore WCORER330.10, rig only): push mode 7 'stage' on a swap_ab tile (TMEM lane 32 w + l = feature
    feat0 + 32 w + l of this CTA's 128, TMEM column j = token tok0 + j; one tile per CTA, as every push mode).
    1. Each epilogue thread loads its feature's tile_n FP32 columns and stores them into the token-major FP32 staging tile in the
       drained A ring (token t row at stage + t SROW_STAGE, feature f at + 4 f).
       Ring reuse (WAR vs the MMAs' async-proxy operand reads): the accumulator-full wait follows the commit of the tile's last MMA,
       and one tile per CTA means no later TMA load into the ring: the same argument push 3 / 6 staging relies on (CR).
    2. Named barrier over the epilogue warps (RAW: generic st.shared -> bar.sync -> generic ld.shared, CTA scope).
    3. Units u = epi_tidx + 128 i: (token t = u >> 4, 8 features 8 (u & 15) ..+7), the served stage_latent unit math copied from
       splitk_cg2_stage.stage_units (v0.2: nib 'cvt' by default, 'cmp' when gemm_kernel.stage_nib == 'cmp'); the block-32 amax over
       4 adjacent lanes stays inside one token and one block.
       Stores are predicated on token < M; rows >= M and the scale pad columns are left to the select stage (as the served form).
    Arguments in the alpha buffer (stage_args): int32 [1] M, [2] x row pitch (bytes), [3] x_sf row pitch (bytes), [4] routed row
    pitch (BF16 elements); int64 [4] x, [5] x_sf, [6] routed device addresses."""
    tile_n = cutlass.const_expr(gemm_kernel.mma_tiler[1])
    threads = cutlass.const_expr(32 * len(gemm_kernel.epilogue_warp_id))
    words = cute.make_tensor(cute.recast_ptr(aux.iterator, dtype=Int32), cute.make_layout(ARGS))
    bases = cute.make_tensor(
        cute.recast_ptr(aux.iterator, dtype=Int64), cute.make_layout(ARGS // 2)
    )
    warp = epi_tidx // 32
    taddr = (
        Int32(acc_tmem_ptr.toint()) + acc_consumer_state.index * tile_n + ((32 * warp) << 16)
    )
    m_tok, x_ld, sf_ld, r_ld = words[1], words[2], words[3], words[4]
    x_ptr, sf_ptr, r_ptr = bases[4], bases[5], bases[6]
    feat0 = mma_tile_coord_mnl[0] * gemm_kernel.mma_tiler[0] + cta_v * ROWS
    tok0 = mma_tile_coord_mnl[1] * tile_n
    acc_pipeline.consumer_wait(acc_consumer_state)
    fcol = stage + epi_tidx * 4
    for c0 in cutlass.range_constexpr(0, tile_n, 16):
        vals = tmem_wait_n(*tmem_ld16(taddr + c0))
        for j in cutlass.range_constexpr(16):
            _st_shared_f32(fcol + (c0 + j) * SROW_STAGE, vals[j])
    with cute.arch.elect_one():
        acc_pipeline.consumer_release(acc_consumer_state)
    acc_consumer_state.advance()
    pipeline.NamedBarrier(
        barrier_id=gemm_kernel.epilog_sync_bar_id, num_threads=threads
    ).arrive_and_wait()
    for i in cutlass.range_constexpr(tile_n * 16 // threads):
        u = epi_tidx + threads * i
        k = u & 15
        t = u >> 4
        row0 = k * 8
        tg = tok0 + t
        p0 = stage + t * SROW_STAGE + row0 * 4
        v0, v1, v2, v3 = _ld_shared_f32x4(p0)
        v4, v5, v6, v7 = _ld_shared_f32x4(p0 + 16)
        w0 = pack_pair(v0, v1, policy=None)  # served cast<bf16_t> (RN), element 0 in the low half
        w1 = pack_pair(v2, v3, policy=None)
        w2 = pack_pair(v4, v5, policy=None)
        w3 = pack_pair(v6, v7, policy=None)
        f0, f1 = unpack_bf16(w0)
        f2, f3 = unpack_bf16(w1)
        f4, f5 = unpack_bf16(w2)
        f6, f7 = unpack_bf16(w3)
        m01 = max_abs(max_abs(Float32(0), f0), f1)
        m23 = max_abs(max_abs(m01, f2), f3)
        m45 = max_abs(max_abs(m23, f4), f5)
        amax = max_abs(max_abs(m45, f6), f7)
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, 1))
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, 2))
        e, inv = _stfold_exp_inv(amax)
        if cutlass.const_expr(getattr(gemm_kernel, "stage_nib", "cvt") == "cmp"):  # v0.1 form (A/B only)
            word = _stfold_byte(f0, f1, inv) | (_stfold_byte(f2, f3, inv) << 8)
            word = word | (_stfold_byte(f4, f5, inv) << 16) | (_stfold_byte(f6, f7, inv) << 24)
        else:  # v0.2 default = the served FRONT_GRAPH v0.5 nibble (splitk_cg2_stage nib 'cvt'; equal bytes for finite inputs)
            ys = (_mul_rn(f0, inv), _mul_rn(f1, inv), _mul_rn(f2, inv), _mul_rn(f3, inv),
                  _mul_rn(f4, inv), _mul_rn(f5, inv), _mul_rn(f6, inv), _mul_rn(f7, inv))
            raw = pack_e2m1(ys)
            mag = raw & Uint32(0x77777777)
            nz = (mag + Uint32(0x77777777)) & Uint32(0x88888888)  # bit 3 of a nibble: its magnitude is nonzero
            word = mag | (raw & nz)  # -0 nibbles -> +0 (the served c | (c != 0 ? s : 0))
        if tg < m_tok:
            col = feat0 + row0
            store_words(r_ptr + (Int64(tg) * Int64(r_ld) + Int64(col)) * 2, (w0, w1, w2, w3))
            store_words(x_ptr + Int64(tg) * Int64(x_ld) + Int64(col >> 1), (word,))
            if (k & 3) == 0:
                _st_u8(sf_ptr + Int64(tg) * Int64(sf_ld) + Int64(col >> 5), Uint32(e + 127))
    return acc_consumer_state
