# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""QSA6 IAF: the TEP verify block top-k (qsa_topk_expand_cluster's select, unchanged) and the sparse attention over
the selected blocks (pool_decode_e4m3's split-K tile body + its merge with the output gate) in one cluster launch.

A row's cluster of 8 CTAs selects as the served kernel does. Each selected block goes to the CTA that owns its
position in the row's block list (CTA r: positions [P r, P r + P), P = block_topk / 8) over DSMEM. Each CTA then runs
4 tiles of 64 token columns (tile t = columns [64 t, 64 t + 64), the served split-K's tile with one tile a split),
one group of 8 warps a tile; the last CTA also runs the tiles past 4 x 8 (the uncompressed tail). Each tile's
normalized partial and log2-sum-exp go to the CTAs that merge them (CTA r: elements [E r, E r + E) of the row's
heads x 256), which weigh the tiles exactly as _MergeKernel does (5 tiles a warp, warps in order) and apply the gate.
Same partials and the same merge arithmetic as split-K + merge: the output is bitwise the served path's.

q, the gate and the new K/V come from the rope on the other stream: with `sig` the kernel acquires a flag the rope
releases (the rope ends long before the select does), with no graph edge to the rope.
"""

from __future__ import annotations

import math

import cutlass
import cutlass.cute as cute
import torch
from cutlass import const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from sglang.kernels.ops.trtllm_cute import qsa_topk_expand_cluster as TK
from sglang.kernels.ops.trtllm_cute.utils import make_ptr
from sglang.srt.layers.attention.qsa import pool_decode_e4m3 as PD

KPT = TK.KPT
CAP = PD.CAP
M = PD.M
PAD = PD.PAD
HEAD_DIM = PD.HEAD_DIM
RAW_PITCH = PD.RAW_PITCH
SLOT = PD.SLOT
LOG2E = PD.LOG2E
GW = 8  # warps a tile group (the split-K CTA's eight warps)
GT = GW * 32
#: Cluster of the rows served (TK.cluster_size up to 12 rows).
CLUSTER = 8
MAX_ROWS = 12


def _r128(n):
    return -(-n // 128) * 128


@dsl_user_op
def e4m3x4_bf16_alu(word, *, loc=None, ip=None):
    """PD._e4m3x4_bf16 on the integer and FMA pipes: each byte's sign and 7 magnitude bits placed in a bf16
    (exponent field e -> e, mantissa m -> m << 4) is the value x 2^-120 for normals and subnormals alike; one
    exact multiply by 2^120 restores it. Same bits as the cvt path except the NaN codes (they become +-480)."""
    res = PD._asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [PD._ir(word, cutlass.Int32, loc, ip)],
        "{ .reg .b32 t0, t1, s0, s1, m0, m1, r0, r1, k; "
        "mov.b32 k, 0x7B807B80; "
        "prmt.b32 t0, $2, 0, 0x1404; prmt.b32 t1, $2, 0, 0x3424; "
        "shr.u32 s0, t0, 4; shr.u32 s1, t1, 4; "
        "and.b32 m0, s0, 0x07F007F0; and.b32 m1, s1, 0x07F007F0; "
        "lop3.b32 r0, t0, 0x80008000, m0, 0xEA; lop3.b32 r1, t1, 0x80008000, m1, 0xEA; "
        "mul.rn.bf16x2 $0, r0, k; mul.rn.bf16x2 $1, r1, k; }",
        "=r,=r,r",
        loc,
        ip,
    )
    return PD._unpack_i32(res, 2, loc, ip)


@dsl_user_op
def _st_cluster_v4f(addr, a, b, c, d, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)]
        + [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
        "st.shared::cluster.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_cluster_f(addr, a, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
        "st.shared::cluster.f32 [$0], $1;",
        "r,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_acquire_gpu(gaddr, *, loc=None, ip=None):
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Int64(gaddr).ir_value(loc=loc, ip=ip)],
        "ld.acquire.gpu.global.b32 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _nanosleep(ns, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Int32(ns).ir_value(loc=loc, ip=ip)],
        "nanosleep.u32 $0;",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _trap(*, loc=None, ip=None):
    llvm.inline_asm(
        None, [], "trap;", "", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _clock64(*, loc=None, ip=None):
    res = llvm.inline_asm(
        T.i64(), [], "mov.u64 $0, %clock64;", "=l", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )
    return cutlass.Int64(res)


@dsl_user_op
def _gtimer(*, loc=None, ip=None):
    res = llvm.inline_asm(
        T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )
    return cutlass.Int64(res)


class _IafKernel(TK._TopkExpandClusterKernel):
    def __init__(self, *, width, key_stride, block_topk, compress, cls, lim, heads, q_strides, gate_stride,
                 scale, map_shape, num_slots, k_strides, v_strides, sig, stamp, push=True):
        super().__init__(width=width, key_stride=key_stride, block_topk=block_topk, compress=compress,
                         token_topk=block_topk * compress, pdl=True, cluster=CLUSTER, cls=cls, lim=lim)
        assert self.threads % GT == 0
        self.NG = self.threads // GT  # tile groups a CTA
        self.heads = heads  # q heads of the (one) KV head
        assert heads <= PD.MAX_GROUP
        self.q_strides = q_strides  # (row, head) in elements; dim stride 1
        self.gate_stride = gate_stride  # row stride of the [rows, heads * 256] gate, or None
        self.scale = scale * LOG2E
        self.map_shape = map_shape
        self.num_slots = num_slots
        self.k_strides, self.v_strides = k_strides, v_strides
        self.sig, self.stamp, self.push = int(sig), bool(stamp), bool(push)
        self.ld = HEAD_DIM + PAD
        ib, cr, C = block_topk, compress, CLUSTER
        self.twidth = ib * cr + cr - 1  # token columns of a row
        self.S = -(-self.twidth // CAP)  # tiles = the served split-K's splits (tps 1)
        bpt = CAP // cr  # block positions a tile
        self.P = ib // C  # block positions a CTA owns
        assert self.P * C == ib and self.P == self.NG * bpt, (ib, self.NG)
        self.X = self.S - self.NG * C  # tiles past NG x C: the last CTA's groups 0 .. X - 1 take them
        assert 0 <= self.X <= self.NG
        self.spw = -(-self.S // 8)  # _MergeKernel: min(8, splits) = 8 warps, spw splits a warp
        assert self.S > 8 and self.S <= 64
        self.E = heads * HEAD_DIM // C  # merged elements a CTA
        assert self.E * C == heads * HEAD_DIM and self.E % 4 == 0 and 8 * (self.E // 4) <= self.threads
        self.SP = 8  # lse row pitch (heads <= 8)

    # shared memory: the top-k's buffers, then the attention's; the merge region overlays the top-k's histograms
    def _sizes(self):
        G = self.groups
        topk = [_HIST * 4 for _HIST in (TK._HIST,)] + [(1 << b) * 4 for _, b in TK._PASSES] + [128, 128, 128 * G, 64]
        nt = self.NG + self.X
        att = [self.P * 4, M * self.ld * 2, self.NG * M * self.ld * 2, self.NG * M * (CAP + PAD) * 2,
               self.NG * M * 4 * 4, nt * CAP * 4, nt * SLOT]
        return topk, att

    def smem_bytes(self) -> int:
        topk, att = self._sizes()
        return sum(_r128(x) for x in topk + att) + 1024

    def _merge_fits(self):
        hist = sum(_r128(x) for x in self._sizes()[0][:4])
        need = _r128(self.S * self.E * 4) + _r128(self.S * self.SP * 4) + _r128(8 * self.E * 4) + _r128(
            self.heads * 40 * 4) + 128
        return need <= hist

    @cute.jit
    def __call__(self, keys_t: cute.Tensor, end_ptr: cute.Pointer, topk_ptr: cute.Pointer, q_ptr: cute.Pointer,
                 k_ptr: cute.Pointer, v_ptr: cute.Pointer, map_ptr: cute.Pointer, req_ptr: cute.Pointer,
                 len_ptr: cute.Pointer, qpos_ptr: cute.Pointer, loc_ptr: cute.Pointer, gate_ptr: cute.Pointer,
                 out_ptr: cute.Pointer, sig_ptr: cute.Pointer, stamp_ptr: cute.Pointer, sig_expect: cutlass.Int32,
                 rows: cutlass.Int32, stream):
        mKeys = cute.make_tensor(keys_t.iterator, cute.make_layout((rows, self.width), stride=(self.key_stride, 1)))
        per_row = cute.make_layout((rows,), stride=(1,))
        mEnd = cute.make_tensor(end_ptr, per_row)
        mTopk = cute.make_tensor(topk_ptr, cute.make_layout((rows, self.k), stride=(self.k, 1)))
        mQ = cute.make_tensor(q_ptr, cute.make_layout((rows, self.heads, HEAD_DIM),
                                                       stride=(self.q_strides[0], self.q_strides[1], 1)))
        mMap = cute.make_tensor(map_ptr, cute.make_layout(self.map_shape, stride=(self.map_shape[1], 1)))
        mReq = cute.make_tensor(req_ptr, per_row)
        mLen = cute.make_tensor(len_ptr, per_row)
        mQpos = cute.make_tensor(qpos_ptr, per_row)
        mLoc = cute.make_tensor(loc_ptr, per_row)
        gs = self.gate_stride if self.gate_stride is not None else self.heads * HEAD_DIM
        mGate = cute.make_tensor(gate_ptr, cute.make_layout((rows, self.heads * HEAD_DIM), stride=(gs, 1)))
        mOut = cute.make_tensor(out_ptr, cute.make_layout((rows, self.heads, HEAD_DIM),
                                                           stride=(self.heads * HEAD_DIM, HEAD_DIM, 1)))
        mSig = cute.make_tensor(sig_ptr, cute.make_layout((4,), stride=(1,)))
        mStamp = cute.make_tensor(stamp_ptr, cute.make_layout((rows * CLUSTER, 16), stride=(16, 1)))
        ld_keys = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), cutlass.Int32, num_bits_per_copy=32 * KPT)
        g2s = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), cutlass.BFloat16, num_bits_per_copy=128)
        self.kernel(mKeys, mEnd, mTopk, mQ, k_ptr, v_ptr, mMap, mReq, mLen, mQpos, mLoc, mGate, mOut, mSig, mStamp,
                    sig_expect, ld_keys, g2s).launch(
            grid=[rows * CLUSTER, 1, 1],
            block=[self.threads, 1, 1],
            cluster=[CLUSTER, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, mKeys, mEnd, mTopk, mQ, pK, pV, mMap, mReq, mLen, mQpos, mLoc, mGate, mOut, mSig, mStamp,
               sig_expect, ld_keys: cute.CopyAtom, g2s: cute.CopyAtom):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        rank = cute.arch.block_idx_in_cluster()
        G: cutlass.Constexpr = self.groups
        smem = cutlass.utils.SmemAllocator()
        local = smem.allocate_tensor(cutlass.Int32, cute.make_layout((TK._HIST,), stride=(1,)), byte_alignment=128)
        merged0 = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((1 << TK._PASSES[0][1],), stride=(1,)), byte_alignment=128)
        merged1 = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((1 << TK._PASSES[1][1],), stride=(1,)), byte_alignment=128)
        merged2 = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((1 << TK._PASSES[2][1],), stride=(1,)), byte_alignment=128)
        ex = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,), stride=(1,)), byte_alignment=128)
        wsum = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,), stride=(1,)), byte_alignment=128)
        wtot = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32 * G,), stride=(1,)), byte_alignment=128)
        state = smem.allocate_tensor(cutlass.Int32, cute.make_layout((16,), stride=(1,)), byte_alignment=128)
        # attention buffers
        NG: cutlass.Constexpr = self.NG
        NT: cutlass.Constexpr = self.NG + self.X
        ld: cutlass.Constexpr = self.ld
        blist = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.P,), stride=(1,)), byte_alignment=128)
        sQ = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout((M, HEAD_DIM), stride=(ld, 1)),
                                  byte_alignment=128)
        sKa = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout((NG * M * ld,), stride=(1,)),
                                   byte_alignment=128)
        sPa = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout((NG * M * (CAP + PAD),), stride=(1,)),
                                   byte_alignment=128)
        sSta = smem.allocate_tensor(cutlass.Float32, cute.make_layout((NG * M * 4,), stride=(1,)),
                                    byte_alignment=128)
        sToka = smem.allocate_tensor(cutlass.Int32, cute.make_layout((NT * CAP,), stride=(1,)), byte_alignment=128)
        sRaw = smem.allocate_tensor(cutlass.Int8, cute.make_layout((NT * SLOT,), stride=(1,)), byte_alignment=128)
        # merge region over the top-k histograms (free once the select is done; peers write it only after B5)
        S: cutlass.Constexpr = self.S
        E: cutlass.Constexpr = self.E
        SP: cutlass.Constexpr = self.SP
        hb = local.iterator
        o_lse: cutlass.Constexpr = _r128(S * E * 4) // 4
        o_red: cutlass.Constexpr = o_lse + _r128(S * SP * 4) // 4
        o_wts: cutlass.Constexpr = o_red + _r128(8 * E * 4) // 4
        o_den: cutlass.Constexpr = o_wts + _r128(self.heads * 40 * 4) // 4
        fb = cute.recast_ptr(hb, dtype=cutlass.Float32)
        pIn = cute.make_tensor(fb, cute.make_layout((S, E), stride=(E, 1)))
        lseIn = cute.make_tensor(fb + o_lse, cute.make_layout((S, SP), stride=(SP, 1)))
        red = cute.make_tensor(fb + o_red, cute.make_layout((8, E), stride=(E, 1)))
        wts = cute.make_tensor(fb + o_wts, cute.make_layout((self.heads, 40), stride=(40, 1)))
        dens = cute.make_tensor(fb + o_den, cute.make_layout((8,), stride=(1,)))

        row = bidx // CLUSTER
        n_row = mEnd[row]
        go = cutlass.Int32(1)
        if const_expr(self.cls == 1):
            go = cutlass.Int32(cutlass.select_(n_row <= self.lim, 1, 0))
        if const_expr(self.cls == 2):
            go = cutlass.Int32(cutlass.select_(n_row > self.lim, 1, 0))
        if go == 1:
            bufs = (local, merged0, merged1, merged2, ex, wsum, wtot, state)
            self._select_push(mKeys, mEnd, mTopk, ld_keys, bufs, blist, mStamp, tidx, warp, lane, rank, row, bidx)
            self._attend(mQ, pK, pV, mMap, mReq, mLen, mQpos, mLoc, mGate, mOut, mSig, mStamp, sig_expect, g2s,
                         blist, sQ, sKa, sPa, sSta, sToka, sRaw, pIn, lseIn, red, wts, dens,
                         tidx, warp, lane, rank, row, bidx)

    @cute.jit
    def _select_push(self, mKeys, mEnd, mTopk, ld_keys, bufs, blist, mStamp, tidx, warp, lane, rank, row, bidx):
        """qsa_topk_expand_cluster's `_select_row` (cluster path) steps 0-4 verbatim; step 5 stores the block list
        and pushes each selected block into the owner CTA's `blist`; step 6 pads the block list. Then cluster
        barrier B5: every CTA holds the blocks at its positions (-1 past the row's count)."""
        local, merged0, merged1, merged2, ex, wsum, wtot, state = bufs
        C: cutlass.Constexpr = self.C
        nt: cutlass.Constexpr = self.threads
        nw: cutlass.Constexpr = self.warps
        G: cutlass.Constexpr = self.groups
        k: cutlass.Constexpr = self.k
        P: cutlass.Constexpr = self.P
        _HIST: cutlass.Constexpr = TK._HIST
        _PASSES = TK._PASSES
        for b in cutlass.range_constexpr(-(-_HIST // nt)):
            if tidx + b * nt < _HIST:
                local[tidx + b * nt] = cutlass.Int32(0)
                merged0[tidx + b * nt] = cutlass.Int32(0)
        for b in cutlass.range_constexpr(-(-(1 << _PASSES[1][1]) // nt)):
            if tidx + b * nt < (1 << _PASSES[1][1]):
                merged1[tidx + b * nt] = cutlass.Int32(0)
        for b in cutlass.range_constexpr(-(-(1 << _PASSES[2][1]) // nt)):
            if tidx + b * nt < (1 << _PASSES[2][1]):
                merged2[tidx + b * nt] = cutlass.Int32(0)
        if tidx < P:
            blist[tidx] = cutlass.Int32(-1)
        n = mEnd[row]
        if tidx == 0:
            state[0] = cutlass.Int32(0)
            state[1] = cutlass.Int32(0)
            state[2] = cutlass.min(n, cutlass.Int32(k))
            state[3] = n
            state[4] = cutlass.Int32(cutlass.select_(n <= k, 1, 0))
        cute.arch.cluster_arrive()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if const_expr(self.stamp):
            if tidx == 0:
                mStamp[bidx, 0] = _gtimer()
                mStamp[bidx, 1] = _clock64()

        n4 = (n + (KPT - 1)) // KPT
        q4 = (n4 + (C - 1)) // C
        g_lo = rank * q4
        g_hi = cutlass.min(g_lo + q4, n4)
        gK = cute.logical_divide(mKeys, (None, KPT))
        keys = cute.make_rmem_tensor(cute.make_layout((KPT, G), stride=(1, KPT)), cutlass.Int32)
        keys.fill(-1)
        for j in cutlass.range_constexpr(G):
            gl = g_lo + j * nt + tidx
            if gl < g_hi:
                cute.copy(ld_keys, gK[row, (None, gl)], keys[None, j])
            for c in cutlass.range_constexpr(KPT):
                v = cutlass.max(keys[c, j], cutlass.Int32(0))
                if (gl >= g_hi) | (gl * KPT + c >= n):
                    v = cutlass.Int32(-1)
                keys[c, j] = v
        cute.arch.cluster_wait()

        self._pass(keys, tidx, warp, lane, local, merged0, wsum, state, _PASSES[0][0], _PASSES[0][1], q4, False)
        self._pass(keys, tidx, warp, lane, local, merged1, wsum, state, _PASSES[1][0], _PASSES[1][1], q4, False)
        self._pass(keys, tidx, warp, lane, local, merged2, wsum, state, _PASSES[2][0], _PASSES[2][1], q4, False)
        prefix = state[0]
        mask = state[1]
        need = state[2]

        pre = cute.make_rmem_tensor(cute.make_layout((G,), stride=(1,)), cutlass.Int32)
        pre.fill(0)
        for j in cutlass.range_constexpr(G):
            if j * nt < q4:
                a = cutlass.Int32(0)
                for c in cutlass.range_constexpr(KPT):
                    kv = keys[c, j]
                    if kv >= 0:
                        mk = kv & mask
                        if mk > prefix:
                            a = a + 1
                        if mk == prefix:
                            a = a + (1 << 16)
                incl = a
                for off in (1, 2, 4, 8, 16):
                    up = cute.arch.shuffle_sync_up(incl, offset=off)
                    if lane >= off:
                        incl = incl + up
                if lane == 31:
                    wtot[j * 32 + warp] = incl
                pre[j] = incl - a
        cute.arch.sync_threads()
        run = cutlass.Int32(0)
        for j in cutlass.range_constexpr(G):
            if j * nt < q4:
                v = cutlass.Int32(0)
                if lane < nw:
                    v = wtot[j * 32 + lane]
                above = cutlass.Int32(0)
                if lane < warp:
                    above = v
                pre[j] = pre[j] + run + cute.arch.warp_reduction_sum(above)
                run = run + cute.arch.warp_reduction_sum(v)

        base = cutlass.Int32(0)
        skip = cutlass.Int32(0)
        if tidx < C:
            TK._st_cluster(TK._dsmem(ex.iterator + rank, tidx), run)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        later = cutlass.Int32(0)
        for rr in cutlass.range_constexpr(C):
            r = C - 1 - rr
            tot = ex[r]
            e_r = (tot >> 16) & 0xFFFF
            take = cutlass.max(cutlass.min(need - later, e_r), cutlass.Int32(0))
            later = later + e_r
            if r < rank:
                base = base + (tot & 0xFFFF) + take
            if r == rank:
                skip = e_r - take
        if const_expr(self.stamp):
            if tidx == 0:
                mStamp[bidx, 2] = _clock64()

        # 5. Each selected block at its position: the block list, and the owner CTA's `blist`.
        for j in cutlass.range_constexpr(G):
            gl = g_lo + j * nt + tidx
            ab = pre[j] & 0xFFFF
            cb = (pre[j] >> 16) & 0xFFFF
            for c in cutlass.range_constexpr(KPT):
                kv = keys[c, j]
                if kv >= 0:
                    mk = kv & mask
                    sel = cutlass.Int32(0)
                    pos = cutlass.Int32(0)
                    if mk > prefix:
                        sel = cutlass.Int32(1)
                        pos = base + ab + cutlass.max(cb - skip, cutlass.Int32(0))
                        ab = ab + 1
                    if mk == prefix:
                        if cb >= skip:
                            sel = cutlass.Int32(1)
                            pos = base + ab + cb - skip
                        cb = cb + 1
                    if sel == 1:
                        col = gl * KPT + c
                        mTopk[row, pos] = col
                        owner = pos // P
                        TK._st_cluster(TK._dsmem(blist.iterator + (pos - owner * P), owner), col)
        # 6. The block list's -1 padding (no token selection).
        total = cutlass.min(n, cutlass.Int32(k))
        for b in cutlass.range_constexpr(-(-k // (C * nt))):
            slot = (b * C + rank) * nt + tidx
            if slot < k:
                if slot >= total:
                    mTopk[row, slot] = cutlass.Int32(-1)
        cute.arch.cluster_arrive()  # B5
        cute.arch.cluster_wait()
        if const_expr(self.stamp):
            if tidx == 0:
                mStamp[bidx, 3] = _clock64()

    @cute.jit
    def _resolve(self, mMap, mReq, mLen, mQpos, mLoc, blist, sTok, gt, row, rank, t):
        """pool_decode_e4m3 `_resolve_blocks` for tile t (tps 1), the block at position p read from the owner's
        `blist` (this CTA owns every position the tile reads, the clamp at ib - 1 included)."""
        ib: cutlass.Constexpr = self.k
        ratio: cutlass.Constexpr = self.cr
        P: cutlass.Constexpr = self.P
        req = mReq[row]
        safe_req = cutlass.min(cutlass.max(req, 0), self.map_shape[0] - 1)
        length = mLen[row]
        qpos = mQpos[row]
        active = mLoc[row] != 0
        n_blk = cutlass.min(length // ratio, ib) * ratio
        tail_start = (qpos + 1) // ratio * ratio
        tail_cnt = cutlass.max(cutlass.min(qpos + 1, length) - tail_start, 0)
        count = n_blk + tail_cnt
        if gt < CAP:
            cl = gt
            col = t * CAP + cl
            blk = blist[cutlass.min(col // ratio, ib - 1) - rank * P]
            toff = col - n_blk
            tail = tail_start + toff
            pos = cutlass.Int32(cutlass.select_(
                (col < n_blk) & (blk >= 0),
                blk * ratio + col % ratio,
                cutlass.Int32(cutlass.select_(
                    (col >= n_blk) & (toff < ratio - 1) & (tail < qpos + 1), tail, cutlass.Int32(-1)
                )),
            ))
            ok = active & (pos >= 0) & (pos < length) & (pos < self.map_shape[1]) & (col < count)
            slot = mMap[safe_req, cutlass.min(cutlass.max(pos, 0), self.map_shape[1] - 1)]
            ok = ok & (slot >= 0) & (slot < self.num_slots)
            ent = cutlass.Int32(cutlass.select_(
                ok, slot, cutlass.Int32(cutlass.select_(col < count, cutlass.Int32(-2), cutlass.Int32(-1)))
            ))
            sTok[cl] = ent

    @cute.jit
    def _issue(self, wi, lane, sTok, slot, k_base, v_base):
        """pool_decode_e4m3 `_issue` (kvh 0) into raw slot address `slot`, one commit group."""
        ks0, ks1 = self.k_strides
        vs0, vs1 = self.v_strides
        tpw: cutlass.Constexpr = CAP // GW
        ch = lane % 16
        for i in cutlass.range_constexpr(tpw // 2):
            t = wi * tpw + 2 * i + lane // 16
            ent = sTok[t]
            n = cutlass.Int32(cutlass.select_(ent >= 0, cutlass.Int32(16), cutlass.Int32(0)))
            e = cutlass.Int64(cutlass.max(ent, 0))
            ko = e * ks0 + cutlass.Int64(16 * ch)
            vo = e * vs0 + cutlass.Int64(16 * ch)
            PD._cp16z(slot + t * RAW_PITCH + 16 * ch, k_base + ko, n)
            PD._cp16z(slot + CAP * RAW_PITCH + t * RAW_PITCH + 16 * ch, v_base + vo, n)
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _tile(self, sQ, sK, sP, sStat, sTok, raw, gbar, wi, lane, gt, t, rank, pIn_c, lse_c, mStamp, bidx, tidx):
        """pool_decode_e4m3 SplitK steps 3-6 for one tile (tps 1, kvh 0), its raw rows already in `raw`; the
        normalized partial and the lse go to the merging CTAs (`pIn_c`, `lse_c`: shared::cluster bases)."""
        group: cutlass.Constexpr = self.heads
        ld: cutlass.Constexpr = self.ld
        tpw: cutlass.Constexpr = CAP // GW
        E: cutlass.Constexpr = self.E
        SP: cutlass.Constexpr = self.SP
        C: cutlass.Constexpr = self.C
        neg_inf = cutlass.Float32(-math.inf)
        sS = cute.make_tensor(cute.recast_ptr(sK.iterator, dtype=cutlass.Float32),
                              cute.make_layout((M, CAP), stride=(CAP + 4, 1)))
        sp_addr = cutlass.Int32(sP.iterator.toint())
        sq_addr = cutlass.Int32(sQ.iterator.toint())
        accd = cute.make_rmem_tensor(cute.make_layout((16,), stride=(1,)), cutlass.Float32)
        accd.fill(0.0)
        tq = lane % 4
        h0 = lane // 4
        run = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), cutlass.Float32)
        run[0] = neg_inf
        run[1] = cutlass.Float32(0.0)
        sc = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
        qb = sq_addr + (h0 * ld + 2 * tq) * 2
        zero = cutlass.Int32(0)
        # 3. Scores (q's A fragments read from shared per k-block: the same MMA operands as the served
        # kernel's registers).
        sc.fill(0.0)
        kr = raw + (wi * tpw + h0) * RAW_PITCH + 2 * tq
        for kb in cutlass.range_constexpr(HEAD_DIM // 16):
            kw = PD._lds16x2(kr + 16 * kb, kr + 16 * kb + 8)
            bb = PD._e4m3x4_bf16(kw)
            a0 = PD._lds1(qb + 32 * kb)
            a2 = PD._lds1(qb + 32 * kb + 16)
            d4 = PD._mma16816(a0, zero, a2, zero, bb[0], bb[1], sc[0], sc[1], sc[2], sc[3])
            sc[0] = d4[0]
            sc[1] = d4[1]
            sc[2] = d4[2]
            sc[3] = d4[3]
        for cc in cutlass.range_constexpr(2):
            stk = wi * tpw + 2 * tq + cc
            tent = sTok[stk]
            sS[h0, stk] = cutlass.Float32(cutlass.select_(tent != -1, sc[cc] * self.scale, neg_inf))
        cute.arch.barrier(barrier_id=gbar, number_of_threads=GT)  # [C]
        # 4. The softmax (one tile: the state starts at (-inf, 0)).
        wh = wi
        sa = sS[wh, lane]
        sb = sS[wh, lane + 32]
        tmx = cute.arch.warp_reduction_max(cute.arch.fmax(sa, sb))
        nm = cute.arch.fmax(run[0], tmx)
        safe_mx = cutlass.Float32(cutlass.select_(nm == neg_inf, cutlass.Float32(0.0), nm))
        keep = wh < group
        pa = cutlass.Float32(cutlass.select_(keep, cute.math.exp2(sa - safe_mx), cutlass.Float32(0.0)))
        pb = cutlass.Float32(cutlass.select_(keep, cute.math.exp2(sb - safe_mx), cutlass.Float32(0.0)))
        tden = cute.arch.warp_reduction_sum(pa + pb)
        sP[wh, lane] = pa.to(cutlass.BFloat16)
        sP[wh, lane + 32] = pb.to(cutlass.BFloat16)
        if lane == 0:
            sStat[wh, 0] = nm
            sStat[wh, 1] = tden
        cute.arch.barrier(barrier_id=gbar, number_of_threads=GT)  # [D]
        # 5. P V.
        pbase = sp_addr + (h0 * (CAP + PAD) + 2 * tq) * 2
        vb = raw + CAP * RAW_PITCH + (2 * tq) * RAW_PITCH + 32 * wi + 4 * h0
        for kb in cutlass.range_constexpr(CAP // 16):
            p_lo = PD._lds1(pbase + 32 * kb)
            p_hi = PD._lds1(pbase + 32 * kb + 16)
            w0 = PD._lds1(vb + (16 * kb) * RAW_PITCH)
            w1 = PD._lds1(vb + (16 * kb + 1) * RAW_PITCH)
            w2 = PD._lds1(vb + (16 * kb + 8) * RAW_PITCH)
            w3 = PD._lds1(vb + (16 * kb + 9) * RAW_PITCH)
            for jn in cutlass.range_constexpr(4):
                y01 = PD._prmt(w0, w1, jn | ((jn + 4) << 4))
                y23 = PD._prmt(w2, w3, jn | ((jn + 4) << 4))
                bb = PD._e4m3x4_bf16(PD._prmt(y01, y23, 0x5410))
                d4 = PD._mma16816(
                    p_lo, zero, p_hi, zero, bb[0], bb[1],
                    accd[4 * jn], accd[4 * jn + 1], accd[4 * jn + 2], accd[4 * jn + 3],
                )  # fmt: skip
                accd[4 * jn] = d4[0]
                accd[4 * jn + 1] = d4[1]
                accd[4 * jn + 2] = d4[2]
                accd[4 * jn + 3] = d4[3]
        if const_expr(self.stamp):
            if tidx == 0:
                mStamp[bidx, 7] = _clock64()
        # 6. The normalized partial staged over the K scratch, then pushed (16 bytes a piece) to the CTA merging
        # those elements; the lse to every CTA.
        sOut = cute.make_tensor(cute.recast_ptr(sK.iterator, dtype=cutlass.Float32),
                                cute.make_layout((group, HEAD_DIM), stride=(HEAD_DIM, 1)))
        d0 = sStat[h0, 1]
        r0 = cutlass.Float32(0.0)
        if d0 > 0.0:
            r0 = 1.0 / d0
        if h0 < group:
            for jn in cutlass.range_constexpr(4):
                for cc in cutlass.range_constexpr(2):
                    sOut[h0, 32 * wi + 4 * (2 * tq + cc) + jn] = accd[4 * jn + cc] * r0
        cute.arch.barrier(barrier_id=gbar, number_of_threads=GT)
        so_vec = cute.make_tensor(sOut.iterator, cute.make_layout((group * HEAD_DIM // 4, 4), stride=(4, 1)))
        for oi in cutlass.range_constexpr(-(-(group * HEAD_DIM // 4) // GT)):
            oc = gt + oi * GT
            if oc < group * HEAD_DIM // 4 and const_expr(self.push):
                e = oc * 4
                owner = e // E
                le = e - owner * E
                dst = pIn_c + ((t * E + le) * 4)
                _st_cluster_v4f(_mapa(dst, owner), so_vec[oc, 0], so_vec[oc, 1], so_vec[oc, 2], so_vec[oc, 3])
        if gt < group:
            fmx = sStat[gt, 0]
            fden = sStat[gt, 1]
            lse = neg_inf
            if fden > 0.0:
                lse = fmx + cute.math.log2(fden)
            for r in cutlass.range_constexpr(C):
                _st_cluster_f(_mapa(lse_c + (t * SP + gt) * 4, r), lse)
        cute.arch.barrier(barrier_id=gbar, number_of_threads=GT)  # the scratch is free for a next tile
        if const_expr(self.stamp):
            if tidx == 0:
                mStamp[bidx, 8] = _clock64()

    @cute.jit
    def _attend(self, mQ, pK, pV, mMap, mReq, mLen, mQpos, mLoc, mGate, mOut, mSig, mStamp, sig_expect, g2s,
                blist, sQ, sKa, sPa, sSta, sToka, sRaw, pIn, lseIn, red, wts, dens,
                tidx, warp, lane, rank, row, bidx):
        C: cutlass.Constexpr = self.C
        NG: cutlass.Constexpr = self.NG
        ld: cutlass.Constexpr = self.ld
        E: cutlass.Constexpr = self.E
        S: cutlass.Constexpr = self.S
        group: cutlass.Constexpr = self.heads
        g = warp // GW  # tile group
        wi = warp - g * GW
        gt = tidx - g * GT
        gbar = g + 1
        t0 = rank * NG + g
        has_x = (rank == C - 1) & (g < self.X)
        tx = NG * C + g
        # The rope's q, gate and new K/V: acquire its flag (it ends >= ~4 us before the select does).
        if const_expr(self.sig > 0):
            if tidx == 0:
                fa = mSig.iterator.toint()
                v = _ld_acquire_gpu(fa)
                it = cutlass.Int32(0)
                while v < sig_expect:
                    _nanosleep(cutlass.Int32(100))
                    it = it + 1
                    if it > (1 << 22):
                        _trap()
                    v = _ld_acquire_gpu(fa)
            cute.arch.sync_threads()
        # q into shared (heads x 256 bf16; rows heads .. 15 zero), one commit group.
        cpr: cutlass.Constexpr = HEAD_DIM // 8
        q_vec = cute.logical_divide(mQ, (None, None, 8))
        sq_vec = cute.logical_divide(sQ, (None, 8))
        if tidx < group * cpr:
            qh = tidx // cpr
            chq = tidx - qh * cpr
            cute.copy(g2s, q_vec[row, qh, (None, chq)], sq_vec[qh, (None, chq)])
        cute.arch.cp_async_commit_group()
        for zi in cutlass.range_constexpr(-(-((M - group) * HEAD_DIM) // self.threads)):
            ze = tidx + zi * self.threads
            if ze < (M - group) * HEAD_DIM:
                sQ[group + ze // HEAD_DIM, ze % HEAD_DIM] = cutlass.BFloat16(0.0)
        # The gate of this CTA's merged elements (read now, used at the end).
        gv = cutlass.Float32(0.0)
        if const_expr(self.gate_stride is not None):
            if tidx < E:
                gv = mGate[row, rank * E + tidx].to(cutlass.Float32)
        # Token tables and the K/V gathers of the group's tile(s).
        sTok = cute.make_tensor(sToka.iterator + g * CAP, cute.make_layout((CAP,), stride=(1,)))
        sTokx = cute.make_tensor(sToka.iterator + (NG + g) * CAP, cute.make_layout((CAP,), stride=(1,)))
        raw0 = cutlass.Int32(sRaw.iterator.toint()) + g * SLOT
        rawx = cutlass.Int32(sRaw.iterator.toint()) + (NG + g) * SLOT
        self._resolve(mMap, mReq, mLen, mQpos, mLoc, blist, sTok, gt, row, rank, t0)
        if has_x:
            self._resolve(mMap, mReq, mLen, mQpos, mLoc, blist, sTokx, gt, row, rank, tx)
        cute.arch.barrier(barrier_id=gbar, number_of_threads=GT)
        if const_expr(self.stamp):
            if tidx == 0:
                mStamp[bidx, 4] = _clock64()
        k_base = pK.toint()
        v_base = pV.toint()
        self._issue(wi, lane, sTok, raw0, k_base, v_base)
        if has_x:
            self._issue(wi, lane, sTokx, rawx, k_base, v_base)
            cute.arch.cp_async_wait_group(1)
        else:
            cute.arch.cp_async_wait_group(0)
        if const_expr(self.stamp):
            if tidx == 0:
                mStamp[bidx, 5] = _clock64()
        cute.arch.sync_threads()  # q and tile t0's raw rows landed (every group)
        if const_expr(self.stamp):
            if tidx == 0:
                mStamp[bidx, 6] = _clock64()
        sK = cute.make_tensor(sKa.iterator + g * (M * ld), cute.make_layout((M, HEAD_DIM), stride=(ld, 1)))
        sP = cute.make_tensor(sPa.iterator + g * (M * (CAP + PAD)), cute.make_layout((M, CAP), stride=(CAP + PAD, 1)))
        sStat = cute.make_tensor(sSta.iterator + g * (M * 4), cute.make_layout((M, 4), stride=(4, 1)))
        pIn_c = cutlass.Int32(pIn.iterator.toint())
        lse_c = cutlass.Int32(lseIn.iterator.toint())
        self._tile(sQ, sK, sP, sStat, sTok, raw0, gbar, wi, lane, gt, t0, rank, pIn_c, lse_c, mStamp, bidx, tidx)
        if has_x:
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier(barrier_id=gbar, number_of_threads=GT)
            self._tile(sQ, sK, sP, sStat, sTokx, rawx, gbar, wi, lane, gt, tx, rank, pIn_c, lse_c, mStamp, bidx, tidx + 1024)
        if const_expr(self.stamp):
            if tidx == 0:
                mStamp[bidx, 9] = _clock64()
        cute.arch.cluster_arrive()  # B6: every tile's partial and lse in its merging CTA
        cute.arch.cluster_wait()
        if const_expr(self.stamp):
            if tidx == 0:
                mStamp[bidx, 10] = _clock64()
        # Merge (_MergeKernel's arithmetic). (a) Per head: the split weights and their sum, as every merge warp
        # computes them (lane l: splits l and l + 32).
        neg_inf = cutlass.Float32(-math.inf)
        if warp < group:
            h = warp
            l0 = neg_inf
            l1 = neg_inf
            if lane < S:
                l0 = lseIn[lane, h]
            if lane + 32 < S:
                l1 = lseIn[lane + 32, h]
            mx = cute.arch.warp_reduction_max(cute.arch.fmax(l0, l1))
            w0 = cutlass.Float32(0.0)
            w1 = cutlass.Float32(0.0)
            if mx > neg_inf:
                w0 = cute.math.exp2(l0 - mx)
                w1 = cute.math.exp2(l1 - mx)
            den = cute.arch.warp_reduction_sum(w0 + w1)
            wts[h, lane] = w0
            if lane < 8:
                wts[h, lane + 32] = w1
            if lane == 0:
                dens[h] = den
        cute.arch.sync_threads()
        if const_expr(self.stamp):
            if tidx == 0:
                mStamp[bidx, 11] = _clock64()
        # (b) Warp-chunk wc: splits wc * spw .. + spw - 1, four elements a thread.
        spw: cutlass.Constexpr = self.spw
        nq: cutlass.Constexpr = E // 4
        if tidx < 8 * nq:
            wc = tidx // nq
            lq = tidx - wc * nq
            e0 = 4 * lq
            hh = (rank * E + e0) // HEAD_DIM
            acc = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
            acc.fill(0.0)
            p = cute.make_rmem_tensor(cute.make_layout((spw, 4), stride=(4, 1)), cutlass.Float32)
            for j in cutlass.range_constexpr(spw):
                sidx = cutlass.min(wc * spw + j, S - 1)
                for e in cutlass.range_constexpr(4):
                    p[j, e] = pIn[sidx, e0 + e]
            for j in cutlass.range_constexpr(spw):
                s_ = wc * spw + j
                w = cutlass.Float32(0.0)
                if s_ < S:
                    w = wts[hh, s_]
                for e in cutlass.range_constexpr(4):
                    acc[e] = w * p[j, e] + acc[e]
            for e in cutlass.range_constexpr(4):
                red[wc, e0 + e] = acc[e]
        cute.arch.sync_threads()
        # (c) The warps' shares summed in warp order, the gate on the rounded value, the store.
        if tidx < E:
            el = rank * E + tidx
            hh = el // HEAD_DIM
            dd = el - hh * HEAD_DIM
            tot = cutlass.Float32(0.0)
            for w_ in cutlass.range_constexpr(8):
                tot = tot + red[w_, tidx]
            den = dens[hh]
            merged = cutlass.Float32(0.0)
            if den > 0.0:
                merged = tot / den
            if const_expr(self.gate_stride is not None):
                att = merged.to(cutlass.BFloat16).to(cutlass.Float32)
                merged = att * (1.0 / (1.0 + cute.math.exp(-gv)))
            mOut[row, hh, dd] = merged.to(mOut.element_type)
        if const_expr(self.stamp):
            cute.arch.sync_threads()
            if tidx == 0:
                mStamp[bidx, 12] = _clock64()
                mStamp[bidx, 13] = _gtimer()


@dsl_user_op
def _mapa(addr, rank, *, loc=None, ip=None):
    """mapa.shared::cluster: this CTA's shared address `addr` in CTA `rank` of the cluster."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(rank).ir_value(loc=loc, ip=ip)],
        "mapa.shared::cluster.u32 $0, $1, $2;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


_COMPILED: dict = {}
_SPLIT_WIDTH = 32768


def supports(scores, q3, k_cache, rows, ratio, ib) -> bool:
    return (
        0 < rows <= MAX_ROWS
        and TK.supports(scores, TK.PAIR_MAX_ROWS)
        and scores.dtype == torch.float32 and scores.stride(1) == 1
        and k_cache.dtype == torch.float8_e4m3fn and k_cache.dim() == 3 and k_cache.shape[1] == 1
        and k_cache.shape[2] == HEAD_DIM and k_cache.is_contiguous()
        and q3.dtype == torch.bfloat16 and q3.shape[-1] == HEAD_DIM and q3.stride(-1) == 1
        and q3.shape[1] <= PD.MAX_GROUP and ib % (CLUSTER * CAP // ratio) == 0
    )


def _launch_one(keys, width, n, topk, q3, kc, vc, r2t, req, lens, qpos, loc, gate2d, out, sig, sig_expect, stamp,
                scale, ratio, cls, lim, push=True):
    rows = keys.shape[0]
    ib = topk.shape[1]
    heads = q3.shape[1]
    key = (width, keys.stride(0), ib, ratio, cls, lim, heads, tuple(q3.stride()[:2]),
           None if gate2d is None else gate2d.stride(0), float(scale), tuple(r2t.shape), kc.shape[0],
           tuple(kc.stride()[:2]), tuple(vc.stride()[:2]), 0 if sig is None else 1, stamp is not None,
           loc.dtype, qpos.dtype, req.dtype, bool(push))
    gm = cute.AddressSpace.gmem
    dummy_sig = sig if sig is not None else n
    dummy_stamp = stamp if stamp is not None else n
    gate_t = gate2d if gate2d is not None else q3
    ptrs = (n.data_ptr(), topk.data_ptr(), q3.data_ptr(), kc.data_ptr(), vc.data_ptr(), r2t.data_ptr(),
            req.data_ptr(), lens.data_ptr(), qpos.data_ptr(), loc.data_ptr(), gate_t.data_ptr(), out.data_ptr(),
            dummy_sig.data_ptr(), dummy_stamp.data_ptr())
    fn = _COMPILED.get(key)
    if fn is None:
        kern = _IafKernel(width=width, key_stride=keys.stride(0), block_topk=ib, compress=ratio, cls=cls, lim=lim,
                          heads=heads, q_strides=tuple(q3.stride()[:2]),
                          gate_stride=None if gate2d is None else gate2d.stride(0), scale=float(scale),
                          map_shape=tuple(r2t.shape), num_slots=kc.shape[0], k_strides=tuple(kc.stride()[:2]),
                          v_strides=tuple(vc.stride()[:2]), sig=0 if sig is None else 1, stamp=stamp is not None,
                          push=push)
        assert kern._merge_fits(), "merge buffers exceed the top-k histograms"
        I = {torch.int32: cutlass.Int32, torch.int64: cutlass.Int64}
        args = [
            cute.runtime.from_dlpack(keys, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            make_ptr(cutlass.Int32, ptrs[0], gm, assumed_align=4),
            make_ptr(cutlass.Int32, ptrs[1], gm, assumed_align=4),
            make_ptr(cutlass.BFloat16, ptrs[2], gm, assumed_align=16),
            make_ptr(cutlass.Uint8, ptrs[3], gm, assumed_align=16),
            make_ptr(cutlass.Uint8, ptrs[4], gm, assumed_align=16),
            make_ptr(cutlass.Int32, ptrs[5], gm, assumed_align=4),
            make_ptr(I[req.dtype], ptrs[6], gm, assumed_align=req.element_size()),
            make_ptr(I[lens.dtype], ptrs[7], gm, assumed_align=lens.element_size()),
            make_ptr(I[qpos.dtype], ptrs[8], gm, assumed_align=qpos.element_size()),
            make_ptr(I[loc.dtype], ptrs[9], gm, assumed_align=loc.element_size()),
            make_ptr(cutlass.BFloat16, ptrs[10], gm, assumed_align=2),
            make_ptr(cutlass.BFloat16, ptrs[11], gm, assumed_align=16),
            make_ptr(cutlass.Int32, ptrs[12], gm, assumed_align=4),
            make_ptr(cutlass.Int64, ptrs[13], gm, assumed_align=8),
            cutlass.Int32(0),
            cutlass.Int32(rows),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        ]
        fn = _COMPILED[key] = cute.compile(kern, *args, options="--enable-tvm-ffi")
    fn(keys, *ptrs, int(sig_expect), rows)


def launch(scores, lens_blocks, topk, q3, kc, vc, req_to_token, row_requests, seq_lens, query_positions, loc, scale,
           gate=None, out=None, ratio=4, sig=None, sig_expect=0, stamp=None, push=True):
    """The served `cluster_topk.block_topk` (into `topk` [rows, ib] int32) and `sparse_decode_e4m3`'s gated
    attention (into `out` [rows, heads, 256] q's dtype) in one cluster launch (two at a width past 32768, rows split
    by length as served). Returns out."""
    rows = scores.shape[0]
    heads = q3.shape[1]
    if out is None:
        out = torch.empty((rows, heads, HEAD_DIM), dtype=q3.dtype, device=q3.device)
    n = lens_blocks if lens_blocks.dtype == torch.int32 else lens_blocks.to(torch.int32)
    gate2d = None if gate is None else gate.reshape(rows, heads * HEAD_DIM)
    keys = scores.view(torch.int32)
    common = (topk, q3, kc, vc, req_to_token, row_requests, seq_lens, query_positions, loc, gate2d, out, sig,
              sig_expect, stamp, scale, ratio)
    if scores.shape[1] > _SPLIT_WIDTH:
        _launch_one(keys[:, :_SPLIT_WIDTH], _SPLIT_WIDTH, n, *common, cls=1, lim=_SPLIT_WIDTH, push=push)
        _launch_one(keys, scores.shape[1], n, *common, cls=2, lim=_SPLIT_WIDTH, push=push)
    else:
        _launch_one(keys, scores.shape[1], n, *common, cls=0, lim=0, push=push)
    return out
