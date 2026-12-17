# SPDX-License-Identifier: Apache-2.0
# D2B1 (D2b rung 1): FP8 FC1-only job for the Qwen3.8-Flash-Next MTP draft island's routed MoE on VR200 (sm_107a).
# Stands in for the trtllm-gen DeepSeek FP8 DA body's FC1 cubin (bmm_E4m3_E4m3E4m3_Fp32_t128x8x128...) on the DA
# front's tables: writes the FFI[0] (E4M3 [padded, 1280]) and FFI[1] (fp32 [10, npd]) that activationDeepSeek reads.
"""Job pair jp < 10 nct (tile y = jp // 10, 128-row W13 block rb = jp % 10) -> cluster jp % NCL (CL CTAs, 2 or 4).
CTA rank h: W13 rows [128 rb + RPC h, +RPC) (RPC = 128 / CL) x K 2560 in 8 TMA stages of RPC x 320 B (SW64), all
issued at once. kind::f8f6f4 UMMAs M 128 (rows >= RPC unused) x N 16 (the tile's x rows) x K 32; K block kb (4 UMMAs)
into TMEM columns 16 kb (all 20 block partials resident). Epilogue (lane = W13 row, warps < RPC / 32), per token t:
  acc = sum_kb p[kb, t] * sx[kb, t] * sw[rb, kb]           (promotion form pv, kb in order)
  amax over the block's 128 rows (warp redux, warps via smem, cluster peers via tagged DSMEM words)
  s = max(amax / 448, FLT_MIN); FFI0[p, n] = e4m3(acc / s); FFI1[rb npd + p] = s   (division forms qv)
pv / qv are runtime selectors so one compile fits the served rounding (rig d8e check); 0 / 0 = the DeepGEMM-style
fma(p, sx sw, acc) and div.rn. Roles: warps 0..RPC/32-1 epilogue, 4 UMMA (+ TMEM), 5 x staging, 7 TMA producer.
Spins are bounded (trap)."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from .q38fce_island import SPIN_NS, bar_sync, f32_bits, fma_f32, ld_global_v4, redux_max_u32, st_global_u8
from .q38fce_tcg_moe import (SW_64B, SW_NONE, _asm, _f, _fence_after, _fence_before, _gtimer, _i32, _i64, _ldg, _smem,
                             abs_f32, add_f32, as_f32, cvt_e4m3_byte, desc_bits, div_approx, div_rn, gptr, max_f32,
                             mul_f32, rcp_approx, rcp_rn, sptr, tensor_map, tma_3d)

H, N1 = 2560, 1280
KB = H // 128                 # K blocks (weight / activation scale granularity)
RB = N1 // 128                # 128-row W13 blocks per expert (= FFI[1] column blocks)
NST = 8                       # TMA stages per job (K 320 each)
CH = 5                        # 64 B K chunks per stage
NK = H // 32                  # UMMA K steps
NCOL = 16                     # UMMA N (kind::f8f6f4 at M 128 takes N % 16 == 0)
B_BYTES = (H // 16) * NCOL * 16
WARPS = 8
THREADS = WARPS * 32
MMA_WARP, STG_WARP, PROD_WARP = 4, 5, 7
TMEM_COLS = 512
NTMAX = 4                     # tile tokens the epilogue loads (rows <= 4)
XS_WORDS = 2 * 4 * NTMAX * 2  # amax exchange [parity][rank][t] x (value, tag)
BF0, BX, BAC, BTF = 0, NST, NST + 1, NST + 2
NBAR = NST + 3
_M_TMEM = 0
_EPI_BAR = 1
EVICT_FIRST = 0x12F0000000000000
E4M3_MAX = 448.0
FLT_MIN = 1.1754943508222875e-38
TS = 16                       # stamp slots per CTA
NPV, NQV = 4, 12


def instr_desc_f8(n: int) -> int:
    """kind::f8f6f4: E4M3 A and B (K-major), f32 D, M = 128."""
    return (1 << 4) | ((n >> 3) << 17) | (8 << 24)


def _stage_ptx(q: int, chunk: int) -> str:
    """Stage q's 10 UMMAs (K steps 10 q ..): A chunk kk // 2 (+ 32 B for odd kk) of the stage, B K columns 2k, 2k + 1,
    D = TMEM columns 16 (k // 4) (fresh at k % 4 == 0); commit to $4 if nonzero. One elected thread. Operands: stage
    A smem, B smem, TMEM base, instruction descriptor, commit mbarrier. MOEC19 fix (d2b1-dbg1): the descriptor start
    address is the 14-bit field (addr >> 4) & 0x3FFF; in a cluster the CTA's shared address carries its rank above bit
    18 (rank 1: bit 24), which unmasked spilled into the LBO field (B's 256 B K stride read as 512 on rank 1)."""
    ab = desc_bits(16, 512, SW_64B)
    bb = desc_bits(16 * NCOL, 128, SW_NONE)
    t = ["{ .reg .pred e, z, o, r; .reg .b32 l, ta; .reg .b64 dA, dB, da, db;",
         "elect.sync l|e, 0xffffffff; setp.ne.b32 z, $3, $3; setp.eq.b32 o, $3, $3; setp.ne.and.b32 r, $4, 0, e;",
         "cvt.u64.u32 dA, $0; shr.u64 dA, dA, 4; and.b64 dA, dA, 16383;"
         " cvt.u64.u32 dB, $1; shr.u64 dB, dB, 4; and.b64 dB, dB, 16383;"]
    mi = "tcgen05.mma.cta_group::1.kind::f8f6f4"
    for kk in range(2 * CH):
        k = 10 * q + kk
        t.append(f"add.s64 da, dA, {ab + ((kk // 2) * chunk + (kk % 2) * 32) // 16};"
                 f" add.s64 db, dB, {bb + (k * 512) // 16}; add.u32 ta, $2, {16 * (k // 4)};"
                 f" @e {mi} [ta], da, db, $3, {'o' if k % 4 else 'z'};")
    t.append("@r tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$4]; }")
    return " ".join(t)


@dsl_user_op
def _issue(a, b, tm, idesc, cbar, *, text: str, loc=None, ip=None):
    _asm(None, [_i32(v, loc, ip) for v in (a, b, tm, idesc, cbar)], text, "r,r,r,r,r,~{memory}", loc, ip)


@dsl_user_op
def ld_parts(taddr, nt: int, *, loc=None, ip=None):
    """Warp: columns [16 kb, +nt) of its 32 TMEM lanes for kb < 20 (as i32 bits, kb-major), one wait."""
    n = KB * nt
    t = ["{ .reg .b32 a;"]
    for kb in range(KB):
        r = ", ".join(f"${kb * nt + i}" for i in range(nt))
        t.append(f"add.u32 a, ${n}, {16 * kb}; tcgen05.ld.sync.aligned.32x32b.x{nt}.b32 {{{r}}}, [a];")
    t.append("tcgen05.wait::ld.sync.aligned; }")
    res = _asm(llvm.StructType.get_literal([T.i32()] * n), [_i32(taddr, loc, ip)], " ".join(t),
               ",".join(["=r"] * n + ["r", "~{memory}"]), loc, ip)
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(n)]


@dsl_user_op
def _cta_rank(*, loc=None, ip=None):
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %cluster_ctarank;", "=r", loc, ip))


@dsl_user_op
def _cluster_id(*, loc=None, ip=None):
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %clusterid.x;", "=r", loc, ip))


@dsl_user_op
def st_peer(addr, rank, v, tag, *, loc=None, ip=None):
    """(v, tag) as one 8-byte relaxed store to shared address `addr` of cluster CTA `rank`."""
    _asm(None, [_i32(x, loc, ip) for x in (addr, rank, v, tag)],
         "{ .reg .b32 ra; .reg .b64 d; mapa.shared::cluster.u32 ra, $0, $1; mov.b64 d, {$2, $3};"
         " st.relaxed.cluster.shared::cluster.b64 [ra], d; }", "r,r,r,r,~{memory}", loc, ip)


@dsl_user_op
def ld_tagged(addr, *, loc=None, ip=None):
    """(value, tag) of the 8-byte word at own shared `addr` (one relaxed cluster-scope load)."""
    res = _asm(llvm.StructType.get_literal([T.i32()] * 2), [_i32(addr, loc, ip)],
               "{ .reg .b64 d; ld.relaxed.cluster.shared.b64 d, [$2]; mov.b64 {$0, $1}, d; }", "=r,=r,r,~{memory}",
               loc, ip)
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(2)]


@dsl_user_op
def max_u32(a, b, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_i32(a, loc, ip), _i32(b, loc, ip)], "max.u32 $0, $1, $2;", "=r,r,r", loc, ip,
                      side=False))


@dsl_user_op
def div_full(a, b, *, loc=None, ip=None):
    return _f("div.full.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def st_shared_v4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(None, [_i32(v, loc, ip) for v in (addr, a, b, c, d)], "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
         "r,r,r,r,r,~{memory}", loc, ip)


@dsl_user_op
def prefetch_tmap(tmap, *, loc=None, ip=None):
    _asm(None, [_i64(tmap, loc, ip)], "prefetch.tensormap [$0];", "l,~{memory}", loc, ip)


@dsl_user_op
def _trap(*, loc=None, ip=None):
    _asm(None, [], "trap;", "~{memory}", loc, ip)


def _promote(parts, sx, sw, t, nt, v):
    """Token t's fp32 accumulator over the 20 K block partials, promotion form v (trace-time Python):
    0 fma(p, sx sw, acc); 1 acc + p (sx sw); 2 fma(p sx, sw, acc); 3 fma(p sw, sx, acc)."""
    acc = Float32(0.0)
    for kb in range(KB):
        p = as_f32(parts[kb * nt + t])
        a = sx[kb * nt + t]
        b = sw[kb]
        if v == 0:
            acc = fma_f32(p, mul_f32(a, b), acc)
        elif v == 1:
            acc = add_f32(acc, mul_f32(p, mul_f32(a, b)))
        elif v == 2:
            acc = fma_f32(mul_f32(p, a), b, acc)
        else:
            acc = fma_f32(mul_f32(p, b), a, acc)
    return acc


def _apply(x, s, am, v):
    """x / s in division form v: 0 div.rn; 1 x rcp.rn(s); 2 x rcp.approx.ftz(s); 3 div.approx.ftz; 4 div.full;
    5 x div.rn(448, amax)."""
    if v == 0:
        return div_rn(x, s)
    if v == 1:
        return mul_f32(x, rcp_rn(s))
    if v == 2:
        return mul_f32(x, rcp_approx(s))
    if v == 3:
        return div_approx(x, s)
    if v == 4:
        return div_full(x, s)
    return mul_f32(x, div_rn(Float32(E4M3_MAX), am))


class _Layout:
    def __init__(self, rpc: int):
        self.chunk = rpc * 64
        self.stage = CH * self.chunk
        o = 0
        self.b1 = o
        o += B_BYTES
        self.a1 = o
        o += NST * self.stage
        o += 8192 - self.chunk            # the last chunk's M 128 over-read (UMMA rows >= RPC, unused lanes)
        assert o <= 256 * 1024, o         # UMMA descriptor start addresses
        self.xs = o
        o += XS_WORDS * 4
        self.wa = o
        o += 2 * 4 * NTMAX * 4            # per-warp amax [parity][warp][t]
        self.bar = o
        o += NBAR * 8
        self.misc = o
        o += 16
        self.smem = o


class Fp8Fc1:
    """FC1 of the MTP draft island's DeepSeek FP8 DA body as cluster-pair (CL CTAs) 128-row jobs; `nt` (1, 2, 4):
    tile tokens the epilogue reads (>= rows); `ts`: per-CTA globaltimer stamps into tsb (int32 [G, 16]):
      0 entry, 1 griddepcontrol.wait done, 2 last weight TMA issued, 3 x staged, 4 UMMAs done (epi), 5 partials
      in registers, 6 amax exchange done, 7 stores done."""

    def __init__(self, grid: int, cl: int = 2, nt: int = NTMAX, ts: bool = False, evict_first: bool = True):
        assert cl in (2, 4) and nt in (1, 2, 4)
        self.CL = cl
        self.RPC = 128 // cl
        self.EPW = self.RPC // 32
        self.G = grid - grid % cl
        self.NCL = self.G // cl
        self.nt = nt
        self.ts = ts
        self.ef = evict_first
        self.L = _Layout(self.RPC)
        self.texts = [_stage_ptx(q, self.L.chunk) for q in range(NST)]

    @cute.jit
    def __call__(self, tmap: Int64, s13: Int64, xq: Int64, xsf: Int64, sxs: Int32, p2t: Int64, cte: Int64,
                 ctl: Int64, nct: Int64, npd: Int64, tile: Int32, ffi0: Int64, ffi1: Int64, pv: Int32, qv: Int32,
                 dbg: Int64, tsb: Int64, stream: cuda.CUstream):
        self.kernel(tmap, s13, xq, xsf, sxs, p2t, cte, ctl, nct, npd, tile, ffi0, ffi1, pv, qv, dbg, tsb).launch(
            grid=[self.G, 1, 1], block=[THREADS, 1, 1], cluster=[self.CL, 1, 1], smem=self.L.smem, stream=stream,
            use_pdl=True)

    @cute.jit
    def _bar(self, base, i):
        return sptr(base + self.L.bar + i * 8, Int64, 8)

    @cute.jit
    def _wait(self, bar, parity):
        t0 = _gtimer()
        while Int32(cute.arch.mbarrier_try_wait(bar, parity)) == 0:
            if _gtimer() - t0 > Int32(SPIN_NS):
                _trap()

    @cute.jit
    def _ts(self, tsb, slot):
        b = cute.arch.block_idx()[0]
        cute.arch.store(gptr(tsb + Int64(b * TS + slot) * 4), _gtimer())

    @cute.kernel
    def kernel(self, tmap: Int64, s13: Int64, xq: Int64, xsf: Int64, sxs: Int32, p2t: Int64, cte: Int64, ctl: Int64,
               nct: Int64, npd: Int64, tile: Int32, ffi0: Int64, ffi1: Int64, pv: Int32, qv: Int32, dbg: Int64,
               tsb: Int64):
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 0)
        alloc = cutlass.utils.SmemAllocator()
        smem = alloc.allocate_array(Int32, L.smem // 4, byte_alignment=1024)
        base = smem.toint()
        misc = _smem(base + L.misc, 4)
        rank = _cta_rank()
        cid = _cluster_id()
        if tidx == 0:
            for i in cutlass.range_constexpr(NST):
                cute.arch.mbarrier_init(self._bar(base, BF0 + i), 1)
            cute.arch.mbarrier_init(self._bar(base, BX), 1)
            cute.arch.mbarrier_init(self._bar(base, BAC), 1)
            cute.arch.mbarrier_init(self._bar(base, BTF), self.EPW)
            cute.arch.mbarrier_init_fence()
        xsw = _smem(base + L.xs, XS_WORDS)
        if tidx < XS_WORDS:
            xsw[tidx] = Int32(0)
        if warp == MMA_WARP:
            cute.arch.alloc_tmem(TMEM_COLS, misc.iterator + _M_TMEM)
            cute.arch.relinquish_tmem_alloc_permit()
        if warp == PROD_WARP:
            if cute.arch.lane_idx() == 0:
                prefetch_tmap(tmap)
        _fence_before()
        cute.arch.barrier()
        _fence_after()
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 1)
        nj = _ldg(nct) * RB
        if warp < self.EPW:
            self._epilogue(s13, xsf, sxs, p2t, cte, ctl, npd, tile, ffi0, ffi1, pv, qv, dbg, tsb, base, nj, cid,
                           rank)
        if warp == MMA_WARP:
            self._mma(base, nj, cid)
        if warp == STG_WARP:
            self._stage_x(xq, p2t, ctl, tile, base, nj, cid, tsb)
        if warp == PROD_WARP:
            self._produce(tmap, cte, base, nj, cid, rank, tsb)
        _fence_before()
        cute.arch.barrier()
        if warp == MMA_WARP:
            _fence_after()
            cute.arch.dealloc_tmem(cute.arch.retrieve_tmem_ptr(Float32, 16, misc.iterator + _M_TMEM), TMEM_COLS)

    @cute.jit
    def _produce(self, tmap, cte, base, nj, cid, rank, tsb):
        """Producer warp: per round, once the previous round's UMMAs are done, the job's 8 weight stages."""
        L = self.L
        jp = cid
        r = Int32(0)
        while jp < nj:
            if r > 0:
                self._wait(self._bar(base, BAC), (r - 1) & 1)
            y = jp // RB
            rb = jp - y * RB
            e = _ldg(cte + Int64(y) * 4)
            row0 = e * N1 + rb * 128 + rank * self.RPC
            if cute.arch.lane_idx() == 0:
                for q in cutlass.range_constexpr(NST):
                    full = self._bar(base, BF0 + q)
                    cute.arch.mbarrier_arrive_and_expect_tx(full, L.stage)
                    tma_3d(base + L.a1 + q * L.stage, tmap, Int32(0), row0, Int32(q * CH), full.toint(), self.ef)
                if cutlass.const_expr(self.ts):
                    self._ts(tsb, 2)
            cute.arch.sync_warp()
            if r == 0:
                cute.arch.griddepcontrol_launch_dependents()
            jp += self.NCL
            r += 1

    @cute.jit
    def _stage_x(self, xq, p2t, ctl, tile, base, nj, cid, tsb):
        """Staging warp: the tile's x rows (t < nt; slots past the tile's count repeat its last row) -> B operand
        [160 K columns][16 rows][16 B]."""
        L = self.L
        lane = cute.arch.lane_idx()
        jp = cid
        r = Int32(0)
        while jp < nj:
            if r > 0:
                self._wait(self._bar(base, BAC), (r - 1) & 1)
            y = jp // RB
            cnt = _ldg(ctl + Int64(y) * 4) - y * tile
            vs = []
            for k in cutlass.range_constexpr(self.nt):
                tok = Int64(_ldg(p2t + Int64(y * tile + cutlass.min(Int32(k), cnt - 1)) * 4))
                for j in cutlass.range_constexpr(CH):
                    vs.append(ld_global_v4(xq + tok * H + (lane + 32 * j) * 16))
            for k in cutlass.range_constexpr(self.nt):
                for j in cutlass.range_constexpr(CH):
                    v = vs[k * CH + j]
                    st_shared_v4(base + L.b1 + (lane + 32 * j) * (NCOL * 16) + k * 16, v[0], v[1], v[2], v[3])
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(self._bar(base, BX))
                if cutlass.const_expr(self.ts):
                    self._ts(tsb, 3)
            jp += self.NCL
            r += 1

    @cute.jit
    def _mma(self, base, nj, cid):
        """MMA warp: per round, the 80 UMMAs (stage by stage as the weights land); the last stage commits BAC."""
        L = self.L
        taddr = _smem(base + L.misc, 4)[_M_TMEM]
        idesc = Int32(instr_desc_f8(NCOL))
        bac = self._bar(base, BAC).toint()
        jp = cid
        r = Int32(0)
        while jp < nj:
            if r > 0:
                self._wait(self._bar(base, BTF), (r - 1) & 1)
            self._wait(self._bar(base, BX), r & 1)
            for q in cutlass.range_constexpr(NST):
                self._wait(self._bar(base, BF0 + q), r & 1)
                _fence_after()
                _issue(base + L.a1 + q * L.stage, base + L.b1, taddr, idesc, bac if q == NST - 1 else Int32(0),
                       text=self.texts[q])
            jp += self.NCL
            r += 1

    @cute.jit
    def _epilogue(self, s13, xsf, sxs, p2t, cte, ctl, npd, tile, ffi0, ffi1, pv, qv, dbg, tsb, base, nj, cid, rank):
        L = self.L
        nt = self.nt
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = cute.arch.lane_idx()
        tm = _smem(base + L.misc, 4)[_M_TMEM] + ((warp * 32) << 16)
        wa = _smem(base + L.wa, 2 * 4 * NTMAX)
        nd = _ldg(npd)
        sf = qv & 1
        af = qv >> 1
        jp = cid
        r = Int32(0)
        while jp < nj:
            par = r & 1
            y = jp // RB
            rb = jp - y * RB
            e = _ldg(cte + Int64(y) * 4)
            cnt = _ldg(ctl + Int64(y) * 4) - y * tile
            sw = []
            for kb in cutlass.range_constexpr(KB):
                sw.append(_ldg(s13 + (Int64(e * RB + rb) * KB + kb) * 4, Float32))
            toks = []
            for t in cutlass.range_constexpr(nt):
                toks.append(_ldg(p2t + Int64(y * tile + cutlass.min(Int32(t), cnt - 1)) * 4))
            sx = []
            for kb in cutlass.range_constexpr(KB):
                for t in cutlass.range_constexpr(nt):
                    sx.append(_ldg(xsf + Int64(kb * sxs + toks[t]) * 4, Float32))
            self._wait(self._bar(base, BAC), par)
            _fence_after()
            if cutlass.const_expr(self.ts):
                if tidx == 0:
                    self._ts(tsb, 4)
            parts = ld_parts(tm, nt)
            _fence_before()
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(self._bar(base, BTF))
            if cutlass.const_expr(self.ts):
                if tidx == 0:
                    self._ts(tsb, 5)
            rowb = rank * self.RPC + warp * 32 + lane          # row within the 128-row block
            if dbg != Int64(0):
                d0 = dbg + (Int64(jp) * 128 + rowb) * (KB * NTMAX) * 4
                for i in cutlass.range_constexpr(KB * nt):
                    cute.arch.store(gptr(d0 + ((i // nt) * NTMAX + i % nt) * 4), parts[i])
            accs = []
            for t in cutlass.range_constexpr(nt):
                a = Float32(0.0)
                if pv == 0:
                    a = _promote(parts, sx, sw, t, nt, 0)
                elif pv == 1:
                    a = _promote(parts, sx, sw, t, nt, 1)
                elif pv == 2:
                    a = _promote(parts, sx, sw, t, nt, 2)
                else:
                    a = _promote(parts, sx, sw, t, nt, 3)
                accs.append(a)
            # amax: warp, then the CTA's epilogue warps, then the cluster peers
            am = []
            for t in cutlass.range_constexpr(nt):
                am.append(redux_max_u32(f32_bits(abs_f32(accs[t]))))
            if cutlass.const_expr(self.EPW > 1):
                if lane == 0:
                    for t in cutlass.range_constexpr(nt):
                        wa[(par * 4 + warp) * NTMAX + t] = am[t]
                bar_sync(_EPI_BAR, self.EPW * 32)
                for t in cutlass.range_constexpr(nt):
                    m = wa[(par * 4) * NTMAX + t]
                    for w in cutlass.range_constexpr(1, self.EPW):
                        m = max_u32(m, wa[(par * 4 + w) * NTMAX + t])
                    am[t] = m
            tag = r + 1
            if warp == 0:
                if lane < (self.CL - 1) * nt:
                    d = lane // nt + 1
                    tl = lane - (d - 1) * nt
                    mv = am[0]
                    for t in cutlass.range_constexpr(1, nt):
                        if tl == t:
                            mv = am[t]
                    st_peer(base + L.xs + ((par * 4 + rank) * NTMAX + tl) * 8, (rank + d) % self.CL, mv, tag)
            for d in cutlass.range_constexpr(1, self.CL):
                q = (rank + d) % self.CL
                for t in cutlass.range_constexpr(nt):
                    ad = base + L.xs + ((par * 4 + q) * NTMAX + t) * 8
                    v, g = ld_tagged(ad)
                    t0 = _gtimer()
                    while g != tag:
                        v, g = ld_tagged(ad)
                        if _gtimer() - t0 > Int32(SPIN_NS):
                            _trap()
                    am[t] = max_u32(am[t], v)
            if cutlass.const_expr(self.ts):
                if tidx == 0:
                    self._ts(tsb, 6)
            n = rb * 128 + rowb
            for t in cutlass.range_constexpr(nt):
                amf = as_f32(am[t])
                s = Float32(0.0)
                if sf == 0:
                    s = max_f32(div_rn(amf, Float32(E4M3_MAX)), Float32(FLT_MIN))
                else:
                    s = max_f32(mul_f32(amf, Float32(1.0 / E4M3_MAX)), Float32(FLT_MIN))
                x = Float32(0.0)
                if af == 0:
                    x = _apply(accs[t], s, amf, 0)
                elif af == 1:
                    x = _apply(accs[t], s, amf, 1)
                elif af == 2:
                    x = _apply(accs[t], s, amf, 2)
                elif af == 3:
                    x = _apply(accs[t], s, amf, 3)
                elif af == 4:
                    x = _apply(accs[t], s, amf, 4)
                else:
                    x = _apply(accs[t], s, amf, 5)
                if t < cnt:
                    p = y * tile + t
                    st_global_u8(ffi0 + Int64(p) * N1 + n, cvt_e4m3_byte(x))
                    if rowb == 0:
                        cute.arch.store(gptr(ffi1 + (Int64(rb) * nd + p) * 4, Float32), s)
            if cutlass.const_expr(self.ts):
                if tidx == 0:
                    self._ts(tsb, 7)
            jp += self.NCL
            r += 1


class Fp8Fc1Runner:
    """Compiled Fp8Fc1 for one device. Call with the DA front's routing metadata `md` (TrtllmMoERoutingMetadataSlot
    or anything with its tensor names), the DA tile, FP8 x ([R, 2560] E4M3) and its scales xs ([20, R] view, any
    row stride), and the DA workspace's FFI[0] / FFI[1]."""

    def __init__(self, dev, rows: int, cl: int = 2, grid: int = 0, ts: bool = False, evict_first: bool = True,
                 l2p: int = 256):
        assert 1 <= rows <= NTMAX
        props = torch.cuda.get_device_properties(dev)
        nt = 1 if rows == 1 else (2 if rows == 2 else 4)
        self.k = Fp8Fc1(grid or props.multi_processor_count, cl, nt, ts, evict_first)
        self.l2p = l2p
        self.tsb = torch.zeros(self.k.G * TS, dtype=torch.int32, device=dev)
        self.tmaps = {}
        self.compiled = None

    def info(self):
        k = self.k
        return {"grid": k.G, "cl": k.CL, "rpc": k.RPC, "nt": k.nt, "smem": k.L.smem, "ts": k.ts, "ef": k.ef,
                "l2p": self.l2p}

    def dbg_buffer(self, n_jobs: int, dev):
        return torch.zeros(n_jobs * 128 * KB * NTMAX, dtype=torch.float32, device=dev)

    def __call__(self, w13, s13, xq, xs, md, tile, ffi0, ffi1, pv=0, qv=0, dbg=None):
        key = w13.data_ptr()
        if key not in self.tmaps:
            self.tmaps[key] = tensor_map(w13.view(torch.uint8).reshape(-1, H), self.k.RPC, CH, self.l2p)
        assert ffi0.shape[-1] == N1 and ffi0.stride(-2) == N1 and xs.stride(1) == 1 and xq.stride(0) == H
        P = lambda t: Int64(t.data_ptr())  # noqa: E731
        args = [P(self.tmaps[key]), P(s13), P(xq), P(xs), Int32(xs.stride(0)), P(md.permuted_idx_to_token_idx),
                P(md.cta_idx_xy_to_batch_idx), P(md.cta_idx_xy_to_mn_limit), P(md.num_non_exiting_ctas),
                P(md.total_num_padded_tokens), Int32(tile), P(ffi0), P(ffi1), Int32(pv), Int32(qv),
                Int64(0 if dbg is None else dbg.data_ptr()), P(self.tsb)]
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        if self.compiled is None:
            self.compiled = cute.compile(self.k, *args, stream)
        self.compiled(*args, stream)
