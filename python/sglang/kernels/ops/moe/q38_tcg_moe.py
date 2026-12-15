# SPDX-License-Identifier: Apache-2.0
# Qwen3.8-Flash-Next decode MoE (H 2560, I 640, 512 experts, top-10, NVFP4) on VR200 (SM107): FC1 + FC2 in one
# persistent launch. Port of vLLM PR #72606's TcGemm (vllm/models/qwen4_exp/nvidia/cutedsl_mega_moe/tc_gemm.py,
# Apache-2.0, copyright contributors to the vLLM project); the stage PTX, ring, job claiming, B staging and FC1 -> FC2
# flags are TcGemm's. New here: die-local job queues (smid -> locality domain, steal at the tail), tables from the
# trtllm-gen style routing metadata (tile 32 = one virtual expert), trtllm-gen (K39-placed) weights, the K45 A1
# epilogues (bitwise trtllm-gen FC1 SwiGLU + NVFP4, bf16 FC2 rows for the production finalize), self-resetting
# counters, no atomics on the output.
"""Per CTA (one per SM, 256 threads): warps 0-3 epilogues (TMEM lane quarters), 4 issues the UMMAs, 5 and 6 stage the B
operands of alternate stages, 7 claims jobs and issues the weight copies.

Jobs of a die (virtual experts v of the die's routing tiles, experts 0-255 on die 0, 256-511 on die 1):
  FC1 job (v, jb < 10): w13 rows [128 jb, +128) of expert e over K 2560 in 4 stages of 640 -> SwiGLU -> NVFP4 into
                        H[pos, 64 jb .. +64) and its scales; then flag[v, jb] = tag
  FC2 job (v, p < 10):  waits flag[v, 0..9] == tag; w2 rows [256 p, +256) (two 128-row stages, one B operand) ->
                        bf16(alpha2 * acc) into G2[pos, 256 p .. +256)
Weights stream through a smem ring of 128 x 640 stages (L2 evict-first); swapped operands: weight rows are M, the
virtual expert's tokens (<= 32, rounded up to 8) are N. A CTA claims from its die's counter, then (steal) from the
other die's; the last CTA to leave resets the counters and publishes the launch tag.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int16, Int32, Int64, Uint8
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cutlass_dsl import T, dsl_user_op

H, I, E, TOPK = 2560, 640, 512, 10
HALF = E // 2
TT = 32                       # routing tile tokens (one tile = one virtual expert)
ROWS = 128
KC = 640
CHUNKS = KC // 64
A_BYTES = ROWS * KC // 2
SF_ATOM = 512
SFA_BYTES = CHUNKS * SF_ATOM
B_OFF = A_BYTES + SFA_BYTES
STAGE_TX = A_BYTES + SFA_BYTES
FC1_N = 2 * I
FC1_JOBS = FC1_N // ROWS
FC1_STAGES = H // KC
FP = 2
FC2_JOBS = H // ROWS // FP
JOBS = FC1_JOBS + FC2_JOBS
NACC = 4
WARPS = 8
THREADS = WARPS * 32
EPI_WARPS = 4
MMA_WARP = 4
STG_WARP = 5
PROD_WARP = 7
SF_COLS = 2 * 4 * CHUNKS
X_BYTES = H // 2
XS_BYTES = H // 16
I_ROW = I // 2
IS_ROW = I // 16
SLICE = KC // 2
SLICE_SF = KC // 16
NB = 32
NVMAX = 704                   # >= routing tiles at 512 rows (512 + 4608 / 32 = 656)
QUEUE = 32
DONE = 0x7FFFFFFF
DIE_SHIFT = 24
C_TAG, C_CLAIM, C_EXIT = 0, 32, 96     # ctrl words; die d's claim counter at C_CLAIM + 32 d
C_WORDS = 128
_M_TMEM, _M_TAG, _M_NV, _M_NU0, _M_QLEN, _M_DIE = range(6)
MISC_WORDS = 8
_EPI_BAR = 2
TMEM_COLS = 512
TB_WARP = 32 * 33 * 4
EVICT_FIRST = 0x12F0000000000000
LOG2E = 1.4426950408889634
RCP6 = 1.0 / 6.0
FLT_MAX = 3.40282346638528859812e38


def _round_up(x, m):
    return (x + m - 1) // m * m


# ------------------------------------------------------------------------------------------------- inline PTX
def _i32(x, loc, ip):
    return Int32(x).ir_value(loc=loc, ip=ip)


def _i64(x, loc, ip):
    return Int64(x).ir_value(loc=loc, ip=ip)


def _f32(x, loc, ip):
    return Float32(x).ir_value(loc=loc, ip=ip)


def _asm(ret, args, text, cons, loc, ip, side=True):
    return llvm.inline_asm(ret, args, text, cons, has_side_effects=side, asm_dialect=0, loc=loc, ip=ip)


def gptr(addr, dtype=Int32, align=4):
    return cute.make_ptr(dtype, addr, cute.AddressSpace.gmem, assumed_align=align)


def sptr(addr, dtype=Int32, align=4):
    return cute.make_ptr(dtype, addr, cute.AddressSpace.smem, assumed_align=align)


def _smem(addr, n, dtype=Int32, align=4):
    return cute.make_tensor(sptr(addr, dtype, align), cute.make_layout(n))


def _gmem(addr, shape, dtype=Int32, align=4):
    return cute.make_tensor(gptr(addr, dtype, align), cute.make_layout(shape))


def _ldg(addr, dtype=Int32, **kw):
    return cute.arch.load(gptr(addr, dtype), dtype, **kw)


def desc_bits(lbo: int, sbo: int, layout: int) -> int:
    """UMMA smem matrix descriptor (sm100 version 1) without the start address, as a signed 64-bit constant."""
    v = ((lbo >> 4) << 16) | ((sbo >> 4) << 32) | (1 << 46) | (layout << 61)
    return v - (1 << 64) if v >= 1 << 63 else v


SW_NONE, SW_64B = 0, 4


def instr_desc_nvf4(n: int) -> int:
    """kind::mxf4nvf4 block16: E2M1 A and B, UE4M3 scales, M = 128."""
    return (1 << 7) | (1 << 10) | ((n >> 3) << 17) | (8 << 24)


@dsl_user_op
def _smid(*, loc=None, ip=None):
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %smid;", "=r", loc, ip))


@dsl_user_op
def ld_acc(taddr, n: int, *, loc=None, ip=None):
    """Warp: `n` f32 columns of its 32 TMEM lanes (as i32 bits)."""
    regs = ", ".join(f"${i}" for i in range(n))
    res = _asm(llvm.StructType.get_literal([T.i32()] * n), [_i32(taddr, loc, ip)],
               f"tcgen05.ld.sync.aligned.32x32b.x{n}.b32 {{{regs}}}, [${n}]; tcgen05.wait::ld.sync.aligned;",
               ",".join(["=r"] * n + ["r", "~{memory}"]), loc, ip)
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(n)]


@dsl_user_op
def tma_3d(dst, tmap, x, y, z, mbar, evict_first: bool, *, loc=None, ip=None):
    args = [_i32(dst, loc, ip), _i64(tmap, loc, ip)] + [_i32(v, loc, ip) for v in (x, y, z, mbar)]
    hint, cons = "", "r,l,r,r,r,r"
    if evict_first:
        args.append(_i64(EVICT_FIRST, loc, ip))
        hint, cons = ".L2::cache_hint", cons + ",l"
    _asm(None, args, "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
         f"{hint} [$0], [$1, {{$2, $3, $4}}], [$5]{', $6' if evict_first else ''};", cons + ",~{memory}", loc, ip)


@dsl_user_op
def bulk_g2s(dst_smem, src, nbytes, mbar, evict_first: bool = False, *, loc=None, ip=None):
    args = [_i32(dst_smem, loc, ip), _i64(src, loc, ip), _i32(nbytes, loc, ip), _i32(mbar, loc, ip)]
    hint, cons = "", "r,l,r,r"
    if evict_first:
        args.append(_i64(EVICT_FIRST, loc, ip))
        hint, cons = ".L2::cache_hint", cons + ",l"
    _asm(None, args, "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
         f"{hint} [$0], [$1], $2, [$3]{', $4' if evict_first else ''};", cons + ",~{memory}", loc, ip)


def _stage_ptx(nb: int, sfb_off: int, sfb_pitch: int) -> str:
    """One stage's tcgen05 issue (TcGemm's): 10 SFA and 10 SFB scale copies, 10 UMMAs, the commits, one elected
    thread. Operands: stage smem address, accumulator, SFA and SFB TMEM addresses, first-UMMA accumulate flag,
    instruction descriptor, slot-free mbarrier, accumulator-full mbarrier (committed if nonzero)."""
    cpb = desc_bits(0, 128, SW_NONE)
    ab = desc_bits(16, 512, SW_64B)
    bb = desc_bits(16 * nb, 128, SW_NONE)
    t = ["{ .reg .pred e, p, q, r; .reg .b32 l, ta, tb; .reg .b64 ds, da, db;",
         "elect.sync l|e, 0xffffffff; setp.ne.b32 p, $4, 0; setp.eq.b32 q, $4, $4;",
         "setp.ne.and.b32 r, $7, 0, e; cvt.u64.u32 ds, $0; shr.u64 ds, ds, 4;"]
    cp = "tcgen05.cp.cta_group::1.32x128b.warpx4"
    for c in range(CHUNKS):
        t.append(f"add.s64 da, ds, {cpb + (A_BYTES + c * SF_ATOM) // 16}; add.u32 ta, $2, {4 * c}; @e {cp} [ta], da;"
                 f" add.s64 db, ds, {cpb + (sfb_off + c * sfb_pitch) // 16}; add.u32 tb, $3, {4 * c};"
                 f" @e {cp} [tb], db;")
    mma = "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16"
    for kk in range(CHUNKS):
        t.append(f"add.s64 da, ds, {ab + ((kk // 2) * 8192 + (kk % 2) * 32) // 16};"
                 f" add.s64 db, ds, {bb + (B_OFF + kk * 32 * nb) // 16};"
                 f" add.u32 ta, $2, {4 * kk}; add.u32 tb, $3, {4 * kk};"
                 f" @e {mma} [$1], da, db, $5, [ta], [tb], {'p' if kk == 0 else 'q'};")
    commit = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
    t.append(f"@e {commit} [$6]; @r {commit} [$7]; }}")
    return " ".join(t)


@dsl_user_op
def _issue_stage(st, acc, sfa, sfb, acc0, idesc, bar, accbar, *, text: str, loc=None, ip=None):
    _asm(None, [_i32(v, loc, ip) for v in (st, acc, sfa, sfb, acc0, idesc, bar, accbar)], text,
         "r,r,r,r,r,r,r,r,~{memory}", loc, ip)


@dsl_user_op
def _fence_before(*, loc=None, ip=None):
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC, loc=loc, ip=ip)


@dsl_user_op
def _fence_after(*, loc=None, ip=None):
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC, loc=loc, ip=ip)


# exact f32 ops of the K45 A1 epilogue (bitwise vs trtllm-gen): no contraction across them
def _f(text, *xs, loc, ip):
    return Float32(_asm(T.f32(), [_f32(x, loc, ip) for x in xs], text, "=f" + ",f" * len(xs), loc, ip, side=False))


@dsl_user_op
def mul_f32(a, b, *, loc=None, ip=None):
    return _f("mul.rn.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def add_f32(a, b, *, loc=None, ip=None):
    return _f("add.rn.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def max_f32(a, b, *, loc=None, ip=None):
    return _f("max.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def abs_f32(a, *, loc=None, ip=None):
    return _f("abs.f32 $0, $1;", a, loc=loc, ip=ip)


@dsl_user_op
def fmin_nan(a, b, *, loc=None, ip=None):
    return _f("min.NaN.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def cvt_e4m3_byte(x, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_f32(x, loc, ip)], "{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, $1, $1; "
                      "cvt.u32.u16 $0, t; and.b32 $0, $0, 255; }", "=r,f", loc, ip, side=False))


@dsl_user_op
def e4m3_byte_to_f32(b, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [_i32(b, loc, ip)], "{ .reg .b16 t; .reg .b32 h2; .reg .f16 lo, hi; "
                        "cvt.u16.u32 t, $1; cvt.rn.f16x2.e4m3x2 h2, t; mov.b32 {lo, hi}, h2; cvt.f32.f16 $0, lo; }",
                        "=f,r", loc, ip, side=False))


@dsl_user_op
def cvt_e2m1x2(hi_v, lo_v, *, loc=None, ip=None):
    """(hi, lo) f32 -> one byte, lo in the low nibble (rn, satfinite)."""
    return Int32(_asm(T.i32(), [_f32(hi_v, loc, ip), _f32(lo_v, loc, ip)],
                      "{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, $1, $2; cvt.u32.u8 $0, t; }", "=r,f,f", loc, ip,
                      side=False))


@dsl_user_op
def bf16_bits_from_f32(x, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_f32(x, loc, ip)], "{ .reg .b16 t; cvt.rn.bf16.f32 t, $1; cvt.u32.u16 $0, t; }",
                      "=r,f", loc, ip, side=False))


@dsl_user_op
def as_f32(x, *, loc=None, ip=None):
    return Float32(llvm.bitcast(T.f32(), Int32(x).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


# ------------------------------------------------------------------------------------------------- kernel
class _Layout:
    """Smem byte offsets: the weight ring (as many 128 x 640 stages as smem and TMEM hold), the FC1 epilogue's
    transpose buffers, the virtual experts, the job queue, mbarriers, misc words."""

    def __init__(self, nb: int, smem_cap: int):
        self.sfb_off = B_OFF + nb * SLICE
        self.sfb_pitch = 16 * nb
        self.stage = _round_up(self.sfb_off + (CHUNKS - 1) * self.sfb_pitch + SF_ATOM, 1024)
        self.acc_col = 0
        self.sfa_col = NACC * nb
        n = 2
        while self.sfa_col + (n + 1) * SF_COLS <= TMEM_COLS and self._place(n + 1) <= smem_cap:
            n += 1
        self.nstages = n
        assert self._place(n) <= smem_cap, (self.smem, smem_cap)

    def _place(self, ns: int) -> int:
        self.tbuf = ns * self.stage
        self.vinfo = self.tbuf + EPI_WARPS * TB_WARP
        self.queue = self.vinfo + NVMAX * 4
        self.bar = _round_up(self.queue + QUEUE * 4, 8)
        self.nbar = 2 * ns + 2 * NACC
        self.misc = self.bar + self.nbar * 8
        self.smem = self.misc + MISC_WORDS * 4
        return self.smem


class TcgMoE:
    """FC1 + FC2 of one decode MoE layer in one persistent launch; `epi` 0 = full, 1 = bound (no epilogue math or
    stores; the FC1 -> FC2 flags stay)."""

    def __init__(self, grid: int, smem_cap: int, epi: int = 0, steal: bool = True, evict_first: bool = True):
        self.G = grid
        self.epi = epi
        self.steal = steal
        self.ef = evict_first
        self.nb = NB
        self.L = _Layout(NB, smem_cap)
        self.text = _stage_ptx(NB, self.L.sfb_off, self.L.sfb_pitch)

    @cute.jit
    def __call__(self, tmap13: Int64, w13_sf: Int64, tmap2: Int64, w2_sf: Int64, a1: Int64, a2: Int64, norm: Int64,
                 x: Int64, xsf: Int64, p2t: Int64, t_e: Int64, t_lim: Int64, ntiles: Int64, hq: Int64, hs: Int64,
                 g2: Int64, wfl: Int64, ctrl: Int64, sm_die: Int64, stream: cuda.CUstream):
        self.kernel(tmap13, w13_sf, tmap2, w2_sf, a1, a2, norm, x, xsf, p2t, t_e, t_lim, ntiles, hq, hs, g2, wfl,
                    ctrl, sm_die).launch(grid=[self.G, 1, 1], block=[THREADS, 1, 1], smem=self.L.smem, stream=stream,
                                         use_pdl=True)

    def _misc(self, base):
        return _smem(base + self.L.misc, MISC_WORDS)

    @cute.jit
    def _bar(self, base, i):
        return sptr(base + self.L.bar + i * 8, Int64, 8)

    @cute.jit
    def _info(self, base, v):
        """(expert, first permuted row, tokens) of virtual expert `v`."""
        x = _smem(base + self.L.vinfo, NVMAX)[v]
        return x & 511, (x >> 9) & 65535, x >> 25

    @cute.jit
    def _job(self, base, k):
        """This CTA's `k`-th job word (posted by the producer warp)."""
        qlen = self._misc(base).iterator + _M_QLEN
        while cute.arch.load(qlen, Int32, sem="acquire", scope="cta") <= k:
            pass
        return _smem(base + self.L.queue, QUEUE)[k % QUEUE]

    @cute.jit
    def _wait(self, bar, parity):
        while Int32(cute.arch.mbarrier_try_wait(bar, parity)) == 0:
            pass

    @cute.kernel
    def kernel(self, tmap13: Int64, w13_sf: Int64, tmap2: Int64, w2_sf: Int64, a1: Int64, a2: Int64, norm: Int64,
               x: Int64, xsf: Int64, p2t: Int64, t_e: Int64, t_lim: Int64, ntiles: Int64, hq: Int64, hs: Int64,
               g2: Int64, wfl: Int64, ctrl: Int64, sm_die: Int64):
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        alloc = cutlass.utils.SmemAllocator()
        smem = alloc.allocate_array(Int32, L.smem // 4, byte_alignment=1024)
        base = smem.toint()
        misc = self._misc(base)
        ns = L.nstages
        if tidx == 0:
            for i in cutlass.range_constexpr(ns):
                cute.arch.mbarrier_init(self._bar(base, i), 2)
                cute.arch.mbarrier_init(self._bar(base, ns + i), 1)
            for a in cutlass.range_constexpr(NACC):
                cute.arch.mbarrier_init(self._bar(base, 2 * ns + a), 1)
                cute.arch.mbarrier_init(self._bar(base, 2 * ns + NACC + a), EPI_WARPS)
            misc[_M_QLEN] = Int32(0)
            misc[_M_NU0] = Int32(0)
            d = _ldg(sm_die + Int64(_smid()) * 4)
            if d < 0:
                d = bidx % 2
            misc[_M_DIE] = d
            cute.arch.mbarrier_init_fence()
        if warp == MMA_WARP:
            cute.arch.alloc_tmem(TMEM_COLS, misc.iterator + _M_TMEM)
            cute.arch.relinquish_tmem_alloc_permit()
        _fence_before()
        cute.arch.barrier()
        _fence_after()
        cute.arch.griddepcontrol_wait()
        if tidx == 0:
            misc[_M_TAG] = _ldg(ctrl + C_TAG * 4, sem="relaxed", scope="gpu") + 1
        self._tables(t_e, t_lim, ntiles, base)
        nu = misc[_M_NV]
        nu0 = misc[_M_NU0]
        if warp < EPI_WARPS:
            self._epilogue(a1, a2, norm, hq, hs, g2, wfl, base, nu, nu0)
        if warp == MMA_WARP:
            self._mma(base, nu, nu0)
        if warp == STG_WARP or warp == STG_WARP + 1:
            self._stage(x, xsf, p2t, hq, hs, wfl, base, nu, nu0)
        if warp == PROD_WARP:
            self._produce(tmap13, w13_sf, tmap2, w2_sf, ctrl, base, nu, nu0)
        _fence_before()
        cute.arch.barrier()
        if warp == MMA_WARP:
            _fence_after()
            cute.arch.dealloc_tmem(cute.arch.retrieve_tmem_ptr(Float32, 16, misc.iterator + _M_TMEM), TMEM_COLS)

    @cute.jit
    def _tables(self, t_e, t_lim, ntiles, base):
        """All threads: virtual expert t = routing tile t (expert, first permuted row, tokens); the die-0 count is
        the index past the last tile of an expert < 256 (tiles are expert-sorted: checked on the host)."""
        tidx, _, _ = cute.arch.thread_idx()
        misc = self._misc(base)
        vinfo = _smem(base + self.L.vinfo, NVMAX)
        nt = _ldg(ntiles)
        t = tidx
        while t < nt:
            e = _ldg(t_e + Int64(t) * 4)
            c = cutlass.min(_ldg(t_lim + Int64(t) * 4) - t * TT, TT)
            vinfo[t] = e | ((t * TT) << 9) | (c << 25)
            if e < HALF:
                en = Int32(E)
                if t + 1 < nt:
                    en = _ldg(t_e + Int64(t + 1) * 4)
                if en >= HALF:
                    misc[_M_NU0] = t + 1
            t += THREADS
        if tidx == 0:
            misc[_M_NV] = nt
        cute.arch.barrier()

    @cute.jit
    def _claim(self, ctrl, d):
        """Lane 0: the next job number of die `d`'s queue; other lanes 0."""
        v = Int32(0)
        if cute.arch.lane_idx() == 0:
            v = cute.arch.atomic_add(gptr(ctrl + (C_CLAIM + 32 * d) * 4), Int32(1), sem="relaxed", scope="gpu")
        return v

    @cute.jit
    def _post(self, base, k, word):
        queue = _smem(base + self.L.queue, QUEUE)
        qlen = self._misc(base).iterator + _M_QLEN
        if cute.arch.lane_idx() == 0:
            queue[k % QUEUE] = word
            cute.arch.store(qlen, k + 1, sem="release", scope="cta")

    @cute.jit
    def _exit(self, ctrl, tag):
        """Lane 0: the last CTA to leave resets the claim counters and publishes the launch tag."""
        if cute.arch.lane_idx() == 0:
            old = cute.arch.atomic_add(gptr(ctrl + C_EXIT * 4), Int32(1), sem="acq_rel", scope="gpu")
            if old == Int32(self.G - 1):
                cute.arch.store(gptr(ctrl + C_CLAIM * 4), Int32(0), sem="relaxed", scope="gpu")
                cute.arch.store(gptr(ctrl + (C_CLAIM + 32) * 4), Int32(0), sem="relaxed", scope="gpu")
                cute.arch.store(gptr(ctrl + C_EXIT * 4), Int32(0), sem="relaxed", scope="gpu")
                cute.arch.store(gptr(ctrl + C_TAG * 4), tag, sem="release", scope="gpu")
        cute.arch.sync_warp()

    @cute.jit
    def _issue(self, s, tmap, row0, z, sfsrc, base):
        """Producer warp: weights of stage `s` into ring slot `s % nstages`: 128 rows from `row0`, 64 B K chunks
        `z..` of `tmap`, then the stage's 10 scale atoms from `sfsrc`."""
        ns = self.L.nstages
        slot = s % ns
        if s >= ns:
            self._wait(self._bar(base, ns + slot), ((s // ns) + 1) & 1)
        if cute.arch.lane_idx() == 0:
            full = self._bar(base, slot)
            dst = base + slot * self.L.stage
            cute.arch.mbarrier_arrive_and_expect_tx(full, STAGE_TX)
            fb = full.toint()
            tma_3d(dst, tmap, Int32(0), row0, Int32(z), fb, self.ef)
            bulk_g2s(dst + A_BYTES, sfsrc, SFA_BYTES, fb, self.ef)
        cute.arch.sync_warp()

    @cute.jit
    def _produce(self, tmap13, w13_sf, tmap2, w2_sf, ctrl, base, nu, nu0):
        """Producer warp: claims jobs from its die's queue (then the other die's), posts them and issues their weight
        stages; the next job is claimed once the current one's stages are issued."""
        misc = self._misc(base)
        home = misc[_M_DIE]
        tag = misc[_M_TAG]
        d = home
        ph = Int32(0)
        s = Int32(0)
        k = Int32(0)
        done = Int32(0)
        nxt = self._claim(ctrl, d)
        while done == Int32(0):
            c = cute.arch.shuffle_sync(nxt, 0)
            nud = nu0 + d * (nu - 2 * nu0)
            voff = d * nu0
            if c >= nud * JOBS:
                sw = Int32(0)
                if cutlass.const_expr(self.steal):
                    sw = Int32(ph == 0)
                if sw != 0:
                    ph = Int32(1)
                    d = 1 - d
                    nxt = self._claim(ctrl, d)
                else:
                    self._post(base, k, Int32(DONE))
                    k += 1
                    done = Int32(1)
                    cute.arch.griddepcontrol_launch_dependents()
                    self._exit(ctrl, tag)
            else:
                self._post(base, k, (d << DIE_SHIFT) | c)
                k += 1
                if c < nud * FC1_JOBS:
                    e, _, _ = self._info(base, voff + c // FC1_JOBS)
                    row0 = e * FC1_N + (c % FC1_JOBS) * ROWS
                    for q in cutlass.range_constexpr(FC1_STAGES):
                        self._issue(s, tmap13, row0, q * (KC // 128),
                                    w13_sf + Int64(row0) * (H // 16) + q * SFA_BYTES, base)
                        s += 1
                else:
                    g = c - nud * FC1_JOBS
                    e, _, _ = self._info(base, voff + g // FC2_JOBS)
                    for h in cutlass.range_constexpr(FP):
                        row0 = e * H + ((g % FC2_JOBS) * FP + h) * ROWS
                        self._issue(s, tmap2, row0, 0, w2_sf + Int64(row0) * (I // 16), base)
                        s += 1
                nxt = self._claim(ctrl, d)

    @cute.jit
    def _mma_stage(self, s, a, acc0, last, idesc, taddr, base):
        ns = self.L.nstages
        slot = s % ns
        self._wait(self._bar(base, slot), (s // ns) & 1)
        _fence_after()
        sfa = taddr + self.L.sfa_col + slot * SF_COLS
        _issue_stage(base + slot * self.L.stage, taddr + self.L.acc_col + a * self.nb, sfa, sfa + 4 * CHUNKS, acc0,
                     idesc, self._bar(base, ns + slot).toint(), self._bar(base, 2 * ns + a).toint() * last,
                     text=self.text)

    @cute.jit
    def _mma(self, base, nu, nu0):
        """MMA warp: an FC1 job accumulates its 4 stages into one accumulator, an FC2 job each stage into its own."""
        taddr = self._misc(base)[_M_TMEM]
        ns = self.L.nstages
        idesc0 = Int32(instr_desc_nvf4(8) & ~(63 << 17))
        s = Int32(0)
        k = Int32(0)
        ka = Int32(0)
        done = Int32(0)
        while done == Int32(0):
            xj = self._job(base, k)
            if xj == Int32(DONE):
                done = Int32(1)
            else:
                d = xj >> DIE_SHIFT
                c = xj & ((1 << DIE_SHIFT) - 1)
                nud = nu0 + d * (nu - 2 * nu0)
                voff = d * nu0
                if c < nud * FC1_JOBS:
                    _, _, cnt = self._info(base, voff + c // FC1_JOBS)
                    idesc = idesc0 | (((cnt + 7) >> 3) << 17)
                    a = ka % NACC
                    if ka >= NACC:
                        self._wait(self._bar(base, 2 * ns + NACC + a), ((ka // NACC) + 1) & 1)
                    q = Int32(0)
                    while q < FC1_STAGES:
                        self._mma_stage(s, a, Int32(q > 0), Int32(q == FC1_STAGES - 1), idesc, taddr, base)
                        s += 1
                        q += 1
                    ka += 1
                else:
                    _, _, cnt = self._info(base, voff + (c - nud * FC1_JOBS) // FC2_JOBS)
                    idesc = idesc0 | (((cnt + 7) >> 3) << 17)
                    for _h in cutlass.range_constexpr(FP):
                        a = ka % NACC
                        if ka >= NACC:
                            self._wait(self._bar(base, 2 * ns + NACC + a), ((ka // NACC) + 1) & 1)
                        self._mma_stage(s, a, Int32(0), Int32(1), idesc, taddr, base)
                        s += 1
                        ka += 1
            k += 1

    @cute.jit
    def _publish(self, s, base):
        """Staging warp: stage `s`'s B operand is in place."""
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        if cute.arch.lane_idx() == 0:
            cute.arch.mbarrier_arrive(self._bar(base, s % self.L.nstages))

    @cute.jit
    def _load_b(self, src, ssrc):
        """This lane's token's K slice (320 B at `src`) and its scales (40 B at `ssrc`)."""
        d = cute.make_rmem_tensor((4, SLICE // 16), Int32)
        cute.autovec_copy(_gmem(src, (4, SLICE // 16), align=16), d)
        sf = cute.make_rmem_tensor(SLICE_SF // 4, Int32)
        cute.autovec_copy(_gmem(ssrc, SLICE_SF // 4, align=8), sf)
        return d, sf

    @cute.jit
    def _store_b(self, b, c, cnt, st):
        """Column `c` (if below `cnt`) of stage `st`'s B operand and its scale rows: 16 B K columns `nb` columns
        apart, the scale rows `sfb_pitch` apart."""
        d, sf = b
        if c < cnt:
            dst = cute.make_tensor(sptr(st + B_OFF + c * 16, align=16),
                                   cute.make_layout((4, SLICE // 16), stride=(1, 4 * self.nb)))
            cute.autovec_copy(d, dst)
            sfd = cute.make_tensor(sptr(st + self.L.sfb_off + c * 16),
                                   cute.make_layout(SLICE_SF // 4, stride=self.L.sfb_pitch // 4))
            cute.autovec_copy(sf, sfd)

    @cute.jit
    def _stage(self, x, xsf, p2t, hq, hs, wfl, base, nu, nu0):
        """Staging warp `kw`: FC1 stages `kw, kw + 2` of each FC1 job (the K slices of the tile's token rows), and
        every other FC2 job's intermediates (once its 10 FC1 flags carry this launch's tag)."""
        warp = cute.arch.thread_idx()[0] // 32
        lane = cute.arch.lane_idx()
        kw = warp - STG_WARP
        ns = self.L.nstages
        tag = self._misc(base)[_M_TAG]
        s = Int32(0)
        k = Int32(0)
        done = Int32(0)
        while done == Int32(0):
            xj = self._job(base, k)
            if xj == Int32(DONE):
                done = Int32(1)
            else:
                d = xj >> DIE_SHIFT
                c = xj & ((1 << DIE_SHIFT) - 1)
                nud = nu0 + d * (nu - 2 * nu0)
                voff = d * nu0
                if c < nud * FC1_JOBS:
                    _, start, cnt = self._info(base, voff + c // FC1_JOBS)
                    row = Int64(_ldg(p2t + Int64(start + cutlass.min(lane, cnt - 1)) * 4))
                    q = kw
                    while q < FC1_STAGES:
                        sq = s + q
                        b = self._load_b(x + row * X_BYTES + q * SLICE, xsf + row * XS_BYTES + q * SLICE_SF)
                        if sq >= ns:
                            self._wait(self._bar(base, ns + sq % ns), ((sq // ns) + 1) & 1)
                        self._store_b(b, lane, cnt, base + (sq % ns) * self.L.stage)
                        self._publish(sq, base)
                        q += 2
                    s += FC1_STAGES
                else:
                    if (s // FP) % 2 == kw:
                        self._stage_fc2(voff + (c - nud * FC1_JOBS) // FC2_JOBS, s, hq, hs, wfl, tag, base)
                    s += FP
            k += 1

    @cute.jit
    def _stage_fc2(self, v, s, hq, hs, wfl, tag, base):
        lane = cute.arch.lane_idx()
        ns = self.L.nstages
        _, start, cnt = self._info(base, v)
        fl = gptr(wfl + (v * FC1_JOBS + lane % FC1_JOBS) * 4)
        ok = Int32(0)
        while ok == Int32(0):
            got = cute.arch.load(fl, Int32, sem="acquire", scope="gpu")
            ok = Int32(cute.arch.vote_all_sync(got == tag))
        cute.arch.sync_warp()
        pos = Int64(start + cutlass.min(lane, cnt - 1))
        b = self._load_b(hq + pos * I_ROW, hs + pos * IS_ROW)
        for h in cutlass.range_constexpr(FP):
            sh = s + h
            if sh >= ns:
                self._wait(self._bar(base, ns + sh % ns), ((sh // ns) + 1) & 1)
        for h in cutlass.range_constexpr(FP):
            self._store_b(b, lane, cnt, base + ((s + h) % ns) * self.L.stage)
        for h in cutlass.range_constexpr(FP):
            self._publish(s + h, base)

    @cute.jit
    def _acc_wait(self, base, tl, ka):
        a = ka % NACC
        self._wait(self._bar(base, 2 * self.L.nstages + a), (ka // NACC) & 1)
        _fence_after()
        return tl + a * self.nb

    @cute.jit
    def _acc_free(self, base, ka):
        _fence_before()
        cute.arch.sync_warp()
        if cute.arch.lane_idx() == 0:
            cute.arch.mbarrier_arrive(self._bar(base, 2 * self.L.nstages + NACC + ka % NACC))

    @cute.jit
    def _epilogue(self, a1, a2, norm, hq, hs, g2, wfl, base, nu, nu0):
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        misc = self._misc(base)
        tag = misc[_M_TAG]
        nc = _ldg(norm, Float32)
        tl = misc[_M_TMEM] + ((warp * 32) << 16) + L.acc_col
        tb = base + L.tbuf + warp * TB_WARP
        k = Int32(0)
        ka = Int32(0)
        done = Int32(0)
        while done == Int32(0):
            xj = self._job(base, k)
            if xj == Int32(DONE):
                done = Int32(1)
            else:
                d = xj >> DIE_SHIFT
                c = xj & ((1 << DIE_SHIFT) - 1)
                nud = nu0 + d * (nu - 2 * nu0)
                voff = d * nu0
                if c < nud * FC1_JOBS:
                    v = voff + c // FC1_JOBS
                    jb = c % FC1_JOBS
                    e, start, cnt = self._info(base, v)
                    ta = self._acc_wait(base, tl, ka)
                    if cutlass.const_expr(self.epi == 0):
                        al = _ldg(a1 + Int64(e) * 4, Float32)
                        self._fc1_out(ta, cnt, start, jb * 4 + warp, al, nc, hq, hs, tb)
                    self._acc_free(base, ka)
                    cute.arch.barrier(barrier_id=_EPI_BAR, number_of_threads=EPI_WARPS * 32)
                    if tidx == 0:
                        cute.arch.store(gptr(wfl + (v * FC1_JOBS + jb) * 4), tag, sem="release", scope="gpu")
                    ka += 1
                else:
                    g = c - nud * FC1_JOBS
                    e, start, cnt = self._info(base, voff + g // FC2_JOBS)
                    al = Float32(0.0)
                    if cutlass.const_expr(self.epi == 0):
                        al = _ldg(a2 + Int64(e) * 4, Float32)
                    for h in cutlass.range_constexpr(FP):
                        ta = self._acc_wait(base, tl, ka)
                        if cutlass.const_expr(self.epi == 0):
                            self._fc2_out(ta, cnt, start, (g % FC2_JOBS) * FP + h, al, g2)
                        self._acc_free(base, ka)
                        ka += 1
            k += 1

    @cute.jit
    def _fc1_out(self, ta, cnt, start, blk, al, nc, hq, hs, tb):
        """Warp: its 32 W13 rows (block `blk` of the expert, trtllm-gen order: rows m / 8 + m of half hf are up /
        gate of output 2m + hf) x the tile's tokens through smem, then lane = token: SwiGLU, NVFP4 (the K45 A1
        recipe) into H[start + lane, 16 blk ..]."""
        lane = cute.arch.lane_idx()
        tbw = _smem(tb, 32 * 33, Float32)
        g = Int32(0)
        while 8 * g < cnt:
            v = ld_acc(ta + 8 * g, 8)
            for i in cutlass.range_constexpr(8):
                tbw[lane * 33 + 8 * g + i] = as_f32(v[i])
            g += 1
        cute.arch.sync_warp()
        if lane < cnt:
            hv = []
            am = Float32(0.0)
            for m in cutlass.range_constexpr(8):
                for hf in cutlass.range_constexpr(2):
                    u = tbw[(16 * hf + m) * 33 + lane]
                    gq = tbw[(16 * hf + 8 + m) * 33 + lane]
                    ua = mul_f32(u, al)
                    ga = mul_f32(gq, al)
                    tl_ = mul_f32(ga, Float32(-LOG2E))
                    ed = add_f32(cute.math.exp2(tl_, fastmath=True), Float32(1.0))
                    hv.append(mul_f32(mul_f32(cute.arch.rcp_approx(ed), ga), ua))
            # hv is ordered (m, hf): output 2m + hf is hv[2m + hf]
            for i in cutlass.range_constexpr(16):
                am = max_f32(am, abs_f32(hv[i]))
            sfv = mul_f32(mul_f32(am, Float32(RCP6)), nc)
            sf8 = cvt_e4m3_byte(sfv)
            sc = fmin_nan(mul_f32(cute.arch.rcp_approx(e4m3_byte_to_f32(sf8)), nc), Float32(FLT_MAX))
            wlo = Int32(0)
            whi = Int32(0)
            for m in cutlass.range_constexpr(4):
                wlo = wlo | (cvt_e2m1x2(mul_f32(hv[2 * m + 1], sc), mul_f32(hv[2 * m], sc)) << (8 * m))
                whi = whi | (cvt_e2m1x2(mul_f32(hv[2 * m + 9], sc), mul_f32(hv[2 * m + 8], sc)) << (8 * m))
            pos = Int64(start + lane)
            q = cute.make_rmem_tensor(2, Int32)
            q[0] = wlo
            q[1] = whi
            cute.autovec_copy(q, _gmem(hq + pos * I_ROW + blk * 8, 2, align=8))
            cute.arch.store(gptr(hs + pos * IS_ROW + blk, Uint8, 1), Uint8(sf8))
        cute.arch.sync_warp()

    @cute.jit
    def _fc2_out(self, ta, cnt, start, jo, al, g2):
        """Warp: bf16(alpha2 * acc) of its 32 W2 rows (block 4 jo + warp; lane l is hidden column 4 (l % 8) + l / 8
        of the block, trtllm-gen order) for the tile's tokens into G2[start + c, ...]."""
        lane = cute.arch.lane_idx()
        warp = cute.arch.thread_idx()[0] // 32
        hh = (4 * jo + warp) * 32 + 4 * (lane % 8) + lane // 8
        g = Int32(0)
        while 8 * g < cnt:
            v = ld_acc(ta + 8 * g, 8)
            for i in cutlass.range_constexpr(8):
                c = 8 * g + i
                if c < cnt:
                    cute.arch.store(gptr(g2 + (Int64(start + c) * H + hh) * 2, Int16, 2),
                                    Int16(bf16_bits_from_f32(mul_f32(al, as_f32(v[i])))))
            g += 1


# ------------------------------------------------------------------------------------------------- host
def tensor_map(w: torch.Tensor, rows_box: int, chunks_box: int) -> torch.Tensor:
    """Device copy of a 3D TMA descriptor of K-major NVFP4 rows (`[rows, K / 2]` bytes): boxes of `chunks_box` 64 B
    K chunks x `rows_box` rows, chunk-major with the 64 B swizzle (UMMA SW64 K-major)."""
    kb = w.shape[-1]
    rows = w.numel() // kb
    err, tmap = cuda.cuTensorMapEncodeTiled(
        cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, w.data_ptr(),
        [cuda.cuuint64_t(64), cuda.cuuint64_t(rows), cuda.cuuint64_t(kb // 64)],
        [cuda.cuuint64_t(kb), cuda.cuuint64_t(64)],
        [cuda.cuuint32_t(64), cuda.cuuint32_t(rows_box), cuda.cuuint32_t(chunks_box)],
        [cuda.cuuint32_t(1)] * 3, cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B,
        cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed: {err}")
    words = [int(v) for v in tmap.opaque]
    return torch.tensor([v - (1 << 64) if v >= 1 << 63 else v for v in words], dtype=torch.int64, device=w.device)


class TcgRunner:
    """Buffers, descriptors and the compiled kernel for one device; `smid_die`: int32[>= 256] smid -> die (-1 = by
    CTA parity). `a1` / `a2`: per-expert FC1 / FC2 alphas, `norm`: 1 / FC2 input global scale (fp32 [1])."""

    def __init__(self, dev, smid_die, a1, a2, norm, epi=0, steal=True, evict_first=True, grid=0):
        props = torch.cuda.get_device_properties(dev)
        self.k = TcgMoE(grid or props.multi_processor_count, props.shared_memory_per_block_optin, epi, steal,
                        evict_first)
        self.smid_die = smid_die.to(dev, torch.int32).contiguous()
        self.a1, self.a2, self.norm = (t.to(dev, torch.float32).contiguous() for t in (a1, a2, norm))
        self.ctrl = torch.zeros(C_WORDS, dtype=torch.int32, device=dev)
        self.wfl = torch.zeros(NVMAX * FC1_JOBS, dtype=torch.int32, device=dev)
        self.hq = torch.zeros(NVMAX * TT, I // 2, dtype=torch.uint8, device=dev)
        self.hs = torch.zeros(NVMAX * TT, I // 16, dtype=torch.uint8, device=dev)
        self.g2 = torch.zeros(NVMAX * TT, H, dtype=torch.bfloat16, device=dev)
        self.tmaps = {}
        self.compiled = None

    def info(self):
        L = self.k.L
        return {"grid": self.k.G, "nstages": L.nstages, "stage_bytes": L.stage, "smem": L.smem, "epi": self.k.epi,
                "steal": self.k.steal}

    def __call__(self, w1, s1, w2, s2, x_fp4, x_sf, md):
        """w1 [512, 1280, 1280 B], w2 [512, 2560, 320 B] (trtllm-gen layout), their block scales s1 / s2; x_fp4 /
        x_sf: the layer input rows (NVFP4, linear scales); md: the tile-32 routing metadata. Writes self.g2 rows at
        the permuted positions."""
        key = w1.data_ptr()
        if key not in self.tmaps:
            self.tmaps[key] = (tensor_map(w1.view(torch.uint8).reshape(-1, H // 2), ROWS, KC // 128),
                               tensor_map(w2.view(torch.uint8).reshape(-1, I // 2), ROWS, I // 128))
        t13, t2 = self.tmaps[key]
        P = lambda t: Int64(t.data_ptr())  # noqa: E731
        args = [P(t13), P(s1), P(t2), P(s2), P(self.a1), P(self.a2), P(self.norm), P(x_fp4), P(x_sf),
                P(md.permuted_idx_to_token_idx), P(md.cta_idx_xy_to_batch_idx), P(md.cta_idx_xy_to_mn_limit),
                P(md.num_non_exiting_ctas), P(self.hq), P(self.hs), P(self.g2), P(self.wfl), P(self.ctrl),
                P(self.smid_die)]
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        if self.compiled is None:
            self.compiled = cute.compile(self.k, *args, stream)
        self.compiled(*args, stream)
        return self.g2
