# SPDX-License-Identifier: Apache-2.0
# DMOE1: FP8 (E4M3, 128 x 128 fp32 block scales) port of D3 (q38_tcg_moe.py) for the Qwen3.8-Flash-Next MTP draft's
# routed MoE (H 2560, I 640, top-10, DeepSeekFp8 checkpoint format) on VR200: FC1 + SwiGLU + FP8 quant + FC2 in one
# persistent launch. D3's job claiming, die-local queues, tables, staging, ring and FC1 -> FC2 flags are kept; the
# weight / B stage bytes are D3's (128 rows x 320 B, B 32 x 320 B), so its TMA box, smem layout and descriptors carry over.
"""Per CTA (one per SM, 256 threads): warps 0-3 epilogue (TMEM lane quarters), 4 issues the UMMAs, 5 and 6 stage the B
operands and the scale records of alternate stages, 7 claims jobs and issues the weight copies.

FP8 block scales cannot ride the MMA (no fp32-scale block-scaled kind), so each stage (K 320) is issued as 5 partial
products of K 64 into 5 TMEM partial slots of a partial group (3 groups ping-pong); the epilogue warps load the partials
and promote them in fp32: acc[row, t] += p[row, t] * sa[t, kb] * sw[rowblock, kb] (acc in smem, one row per lane).

Jobs of a die (virtual experts v = routing tiles of 32 tokens, local experts [0, n_exp / 2) on die 0):
  FC1 job (v, jb < 10): w13 rows x1 [64 jb, +64) and x2 [640 + 64 jb, +64) (one 4D TMA box per stage, x1 in TMEM lanes
                        0-63, x2 in 64-127) over K 2560 in 8 stages -> h = x1 * silu(x2) for outputs [64 jb, +64) ->
                        FP8 E4M3 with one fp32 scale per (token, 64 outputs) into H[pos, 64 jb ..], HS[pos, jb]; flag
  FC2 job (v, p < 10):  waits flag[v, 0..9] == tag; w2 rows [256 p, +256) as two 128-row units, 2 stages each ->
                        bf16(acc) into G2[pos, 256 p .. +256)
`silu_half` 1 (default): rows [640, 1280) go through silu and rows [0, 640) multiply (trtllm-gen activationDeepSeek's
order as read in the vendored source); 0: the other way. The GPU exactness run picks the one the served op matches.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from sglang.kernels.ops.moe.q38_tcg_moe import (EVICT_FIRST, SW_64B, SW_NONE, _asm, _clock, _f, _f32, _fence_after, _fence_before, _gmem,
                         _gtimer, _i32, _i64, _ldg, _smem, _smid, abs_f32, as_f32, bf16_bits_from_f32, desc_bits,
                         div_rn, ex2_approx, gptr, max_f32, mul_f32, sptr)

H, I, TOPK, TT = 2560, 640, 10, 32
ROWS = 128
KC = 320                      # K (= bytes) of one stage
CHUNKS = KC // 64
A_BYTES = ROWS * KC
B_OFF = A_BYTES
STAGE_TX = A_BYTES
SUB = 64                      # promotion sub-block (K)
NP = KC // SUB                # partial products per stage
HALF = 64                     # FC1 tile: 64 x1 rows + 64 x2 rows
FC1_JOBS = I // HALF
FC1_STAGES = H // KC
FP = 2
FC2_UNITS = H // ROWS
FC2_JOBS = FC2_UNITS // FP
FC2_STAGES = I // KC          # per 128-row unit
JOBS = FC1_JOBS + FC2_JOBS
HG = I // SUB                 # FP8 groups of a token's intermediate (one per FC1 job)
XG = H // 128                 # FP8 groups of a token's input (served per_token_group_quant_fp8, 128)
WARPS = 8
THREADS = WARPS * 32
EPI_WARPS = 4
MMA_WARP = 4
STG_WARP = 5
PROD_WARP = 7
NB = 32
NVMAX = 704
QUEUE = 32
DONE = 0x7FFFFFFF
DIE_SHIFT = 24
C_TAG, C_CLAIM, C_EXIT = 0, 32, 96
C_WORDS = 128
_M_TMEM, _M_TAG, _M_NV, _M_NU0, _M_QLEN, _M_DIE, _M_ERR = range(7)  # _M_ERR: 2 words
MISC_WORDS = 8
_EPI_BAR, _X1_BAR = 2, 3
TMEM_COLS = 512
NPG = 3                       # TMEM partial groups
PCOLS = NP * NB               # TMEM columns of a partial group
NSR = 8                       # scale ring records
SR_FLOATS = 176               # record: sa[j][t] (NP x 32), then sw[half][j] (2 x NP); 704 B
ACC_LD = 33
ACC_W = 32 * ACC_LD * 4
E4M3_MAX = 448.0
FLT_MIN = 1.1754943508222875e-38
LOG2E = 1.4426950408889634
TS_SLOTS = 16
SPIN = 1 << 22               # bounded spins: tries before the launch records a code and traps


def _round_up(x, m):
    return (x + m - 1) // m * m


def instr_desc_f8(n: int) -> int:
    """kind::f8f6f4: E4M3 A and B (K-major), f32 accumulate, M = 128."""
    return (1 << 4) | ((n >> 3) << 17) | (8 << 24)


def _stage_ptx(nb: int) -> str:
    """One stage's 10 UMMAs (K 32 each) into the 5 partial slots of a group (2 per slot), then the commits; one
    elected thread. Operands: stage smem address, partial group TMEM address, instruction descriptor, slot-free
    mbarrier, partial-group-full mbarrier."""
    ab = desc_bits(16, 512, SW_64B)
    bb = desc_bits(16 * nb, 128, SW_NONE)
    t = ["{ .reg .pred e, q, z; .reg .b32 l, ta; .reg .b64 ds, da, db;",
         "elect.sync l|e, 0xffffffff; setp.eq.b32 q, $2, $2; setp.ne.b32 z, $2, $2;",
         "cvt.u64.u32 ds, $0; shr.u64 ds, ds, 4;"]
    mma = "tcgen05.mma.cta_group::1.kind::f8f6f4"
    for kk in range(2 * NP):
        t.append(f"add.s64 da, ds, {ab + ((kk // 2) * 8192 + (kk % 2) * 32) // 16};"
                 f" add.s64 db, ds, {bb + (B_OFF + kk * 32 * nb) // 16};"
                 f" add.u32 ta, $1, {NB * (kk // 2)}; @e {mma} [ta], da, db, $2, {'q' if kk % 2 else 'z'};")
    commit = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
    t.append(f"@e {commit} [$3]; @e {commit} [$4]; }}")
    return " ".join(t)


@dsl_user_op
def _issue_stage(st, acc, idesc, bar, pbar, *, text: str, loc=None, ip=None):
    _asm(None, [_i32(v, loc, ip) for v in (st, acc, idesc, bar, pbar)], text, "r,r,r,r,r,~{memory}", loc, ip)


@dsl_user_op
def ld_parts(taddr, *, loc=None, ip=None):
    """Warp: 8 f32 columns of its 32 TMEM lanes from each of the NP partial slots (NB columns apart), one wait."""
    n = 8 * NP
    regs = ", ".join(f"${i}" for i in range(n))
    t = ["{ .reg .b32 a;"]
    for p in range(NP):
        r = ", ".join(f"${8 * p + i}" for i in range(8))
        t.append(f"add.u32 a, ${n}, {NB * p}; tcgen05.ld.sync.aligned.32x32b.x8.b32 {{{r}}}, [a];")
    t.append("tcgen05.wait::ld.sync.aligned; }")
    del regs
    res = _asm(llvm.StructType.get_literal([T.i32()] * n), [_i32(taddr, loc, ip)], " ".join(t),
               ",".join(["=r"] * n + ["r", "~{memory}"]), loc, ip)
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(n)]


@dsl_user_op
def tma_4d(dst, tmap, x, y, z, w, mbar, evict_first: bool, *, loc=None, ip=None):
    args = [_i32(dst, loc, ip), _i64(tmap, loc, ip)] + [_i32(v, loc, ip) for v in (x, y, z, w, mbar)]
    hint, cons = "", "r,l,r,r,r,r,r"
    if evict_first:
        args.append(_i64(EVICT_FIRST, loc, ip))
        hint, cons = ".L2::cache_hint", cons + ",l"
    _asm(None, args, "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes"
         f"{hint} [$0], [$1, {{$2, $3, $4, $5}}], [$6]{', $7' if evict_first else ''};", cons + ",~{memory}", loc, ip)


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
def fma_f32(a, b, c, *, loc=None, ip=None):
    return _f("fma.rn.f32 $0, $1, $2, $3;", a, b, c, loc=loc, ip=ip)


@dsl_user_op
def redux_max_u32(x, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_i32(x, loc, ip)], "redux.sync.max.u32 $0, $1, 0xffffffff;", "=r,r", loc, ip))


@dsl_user_op
def f32_bits(x, *, loc=None, ip=None):
    return Int32(llvm.bitcast(T.i32(), Float32(x).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


@dsl_user_op
def cvt_e4m3(x, *, loc=None, ip=None):
    """f32 -> E4M3 byte (rn, satfinite: cutlass float_e4m3_t's conversion)."""
    return Int32(_asm(T.i32(), [_f32(x, loc, ip)], "{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, $1, $1; "
                      "cvt.u32.u16 $0, t; and.b32 $0, $0, 255; }", "=r,f", loc, ip, side=False))


@dsl_user_op
def silu_f32(x, *, loc=None, ip=None):
    """x / (1 + exp(-x)) (activationDeepSeek's silu; exp as ex2.approx of -x log2 e)."""
    return div_rn(x, _f("add.rn.f32 $0, $1, 0f3F800000;", ex2_approx(mul_f32(x, Float32(-LOG2E))), loc=loc, ip=ip),
                  loc=loc, ip=ip)


@dsl_user_op
def _arrive(bar_addr, *, loc=None, ip=None):
    _asm(None, [_i32(bar_addr, loc, ip)], "mbarrier.arrive.shared::cta.b64 _, [$0];", "r,~{memory}", loc, ip)


@dsl_user_op
def _trap_err(addr, code, *, loc=None, ip=None):
    """Spin bound hit: `code` to the host-mapped word at `addr` (readable after the trap), then abort the launch."""
    _asm(None, [_i64(addr, loc, ip), _i32(code, loc, ip)], "st.relaxed.sys.global.b32 [$0], $1; fence.sc.sys; trap;",
         "l,r,~{memory}", loc, ip)


class _Layout:
    """Smem byte offsets: the weight ring (as many 128 x 320 B stages as `smem_cap` holds, or `ring`), the epilogue's
    accumulators (a 32 x 33 f32 block per warp), the token amax exchange, virtual experts, the job queue, the scale ring,
    mbarriers, misc words."""

    def __init__(self, nb: int, smem_cap: int, ring: int = 0):
        self.stage = _round_up(B_OFF + nb * KC, 1024)
        n = 2
        while (ring == 0 or n < ring) and self._place(n + 1) <= smem_cap:
            n += 1
        self.nstages = n
        assert self._place(n) <= smem_cap, (self.smem, smem_cap)

    def _place(self, ns: int) -> int:
        self.acc = ns * self.stage
        self.amx = self.acc + EPI_WARPS * ACC_W
        self.vinfo = self.amx + 2 * TT * 4
        self.queue = self.vinfo + NVMAX * 4
        self.sring = _round_up(self.queue + QUEUE * 4, 16)
        self.bar = _round_up(self.sring + NSR * SR_FLOATS * 4, 8)
        self.nbar = 2 * ns + 2 * NPG + 2 * NSR
        self.misc = self.bar + self.nbar * 8
        self.smem = self.misc + MISC_WORDS * 4
        return self.smem


class Fp8Moe:
    """FC1 + act + FC2 of the draft's routed MoE in one persistent launch. `fc1only`: no FC2 jobs (kill test 1).
    `epi` 0 = full, 2 = full + each FC1 job's promoted fp32 rows to `dbg` ([rows, 1280], natural w13 row order).
    `ts`: per-CTA stamps into `tsb` (int32 [grid, 32]): 0 entry, 1 griddepcontrol.wait done, 2 tables, 3 first claim,
    4 first weight TMA, 5 first stage in smem (MMA warp), 6 first partial group promoted, 7 last FC1 flag, 8 first FC2
    unit stored, 11 producer out of jobs, 12 epilogue done, 13 exit, 14 / 15 FC1 / FC2 jobs this CTA ran."""

    NARGS = 20

    def __init__(self, grid: int, smem_cap: int, epi: int = 0, steal: bool = True, evict_first: bool = True,
                 ts: bool = False, n_exp: int = 128, ring: int = 0, fc1only: bool = False, silu_half: int = 1,
                 spin: int = SPIN):
        self.spin = spin  # 0: unbounded spins
        assert 2 <= n_exp <= 512 and n_exp % 2 == 0 and silu_half in (0, 1)
        self.silu_half = silu_half  # 1: activationDeepSeek (silu of rows [640, 1280)); 0: silu of rows [0, 640)
        self.G = grid
        self.ne = n_exp
        self.half = n_exp // 2
        self.epi = epi
        self.steal = steal
        self.ef = evict_first
        self.ts = ts
        self.fc1only = fc1only
        self.nb = NB
        self.L = _Layout(NB, smem_cap, ring)
        self.text = _stage_ptx(NB)

    @cute.jit
    def __call__(self, tmap13: Int64, s13: Int64, tmap2: Int64, s2: Int64, x: Int64, xs: Int64, nx: Int64, p2t: Int64,
                 t_e: Int64, t_lim: Int64, ntiles: Int64, hq: Int64, hs: Int64, g2: Int64, wfl: Int64, ctrl: Int64,
                 sm_die: Int64, dbg: Int64, tsb: Int64, err: Int64, stream: cuda.CUstream):
        self.kernel(tmap13, s13, tmap2, s2, x, xs, nx, p2t, t_e, t_lim, ntiles, hq, hs, g2, wfl, ctrl, sm_die, dbg,
                    tsb, err).launch(grid=[self.G, 1, 1], block=[THREADS, 1, 1], smem=self.L.smem, stream=stream,
                                use_pdl=True)

    def _misc(self, base):
        return _smem(base + self.L.misc, MISC_WORDS)

    @cute.jit
    def _bar(self, base, i):
        return sptr(base + self.L.bar + i * 8, Int64, 8)

    def _b_full(self, i):
        return i

    def _b_empty(self, i):
        return self.L.nstages + i

    def _b_pfull(self, g):
        return 2 * self.L.nstages + g

    def _b_pempty(self, g):
        return 2 * self.L.nstages + NPG + g

    def _b_sfull(self, e):
        return 2 * self.L.nstages + 2 * NPG + e

    def _b_sempty(self, e):
        return 2 * self.L.nstages + 2 * NPG + NSR + e

    @cute.jit
    def _info(self, base, v):
        """(expert, first permuted row, tokens) of virtual expert `v`."""
        x = _smem(base + self.L.vinfo, NVMAX)[v]
        return x & 511, (x >> 9) & 65535, x >> 25

    @cute.jit
    def _job(self, base, k):
        qlen = self._misc(base).iterator + _M_QLEN
        n = Int32(0)
        while cute.arch.load(qlen, Int32, sem="acquire", scope="cta") <= k:
            if cutlass.const_expr(self.spin > 0):
                n += 1
                if n > self.spin:
                    self._fail(base, 7)
        return _smem(base + self.L.queue, QUEUE)[k % QUEUE]

    @cute.jit
    def _wait(self, base, bar, parity, code: int):
        n = Int32(0)
        while Int32(cute.arch.mbarrier_try_wait(bar, parity)) == 0:
            if cutlass.const_expr(self.spin > 0):
                n += 1
                if n > self.spin:
                    self._fail(base, code)

    @cute.jit
    def _fail(self, base, code: int):
        """Codes: 1 ring full, 2 ring slot free, 3 partials full, 4 partials free, 5 scales full, 6 scales free, 7 job
        queue, 8 FC1 flags; | CTA << 8."""
        misc = self._misc(base)
        p = (Int64(misc[_M_ERR + 1]) << 32) | (Int64(misc[_M_ERR]) & Int64(0xFFFFFFFF))
        _trap_err(p, Int32(code) | (cute.arch.block_idx()[0] << 8))

    @cute.jit
    def _ts(self, tsb, slot):
        b = cute.arch.block_idx()[0]
        cute.arch.store(gptr(tsb + Int64(b * 2 * TS_SLOTS + slot) * 4), _gtimer())
        cute.arch.store(gptr(tsb + Int64(b * 2 * TS_SLOTS + TS_SLOTS + slot) * 4), _clock())

    @cute.jit
    def _tsv(self, tsb, slot, v):
        b = cute.arch.block_idx()[0]
        cute.arch.store(gptr(tsb + Int64(b * 2 * TS_SLOTS + slot) * 4), Int32(v))

    @cute.kernel
    def kernel(self, tmap13: Int64, s13: Int64, tmap2: Int64, s2: Int64, x: Int64, xs: Int64, nx: Int64, p2t: Int64,
               t_e: Int64, t_lim: Int64, ntiles: Int64, hq: Int64, hs: Int64, g2: Int64, wfl: Int64, ctrl: Int64,
               sm_die: Int64, dbg: Int64, tsb: Int64, err: Int64):
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 0)
                self._tsv(tsb, TS_SLOTS + 14, _smid())
        alloc = cutlass.utils.SmemAllocator()
        smem = alloc.allocate_array(Int32, L.smem // 4, byte_alignment=1024)
        base = smem.toint()
        misc = self._misc(base)
        ns = L.nstages
        if tidx == 0:
            for i in cutlass.range_constexpr(ns):
                cute.arch.mbarrier_init(self._bar(base, self._b_full(i)), 2)
                cute.arch.mbarrier_init(self._bar(base, self._b_empty(i)), 1)
            for g in cutlass.range_constexpr(NPG):
                cute.arch.mbarrier_init(self._bar(base, self._b_pfull(g)), 1)
                cute.arch.mbarrier_init(self._bar(base, self._b_pempty(g)), EPI_WARPS)
            for e in cutlass.range_constexpr(NSR):
                cute.arch.mbarrier_init(self._bar(base, self._b_sfull(e)), 1)
                cute.arch.mbarrier_init(self._bar(base, self._b_sempty(e)), EPI_WARPS)
            misc[_M_QLEN] = Int32(0)
            misc[_M_NU0] = Int32(0)
            d = _ldg(sm_die + Int64(_smid()) * 4)
            if d < 0:
                d = bidx % 2
            misc[_M_DIE] = d
            misc[_M_ERR] = Int32(err & Int64(0xFFFFFFFF))
            misc[_M_ERR + 1] = Int32(err >> 32)
            cute.arch.mbarrier_init_fence()
        if warp == MMA_WARP:
            cute.arch.alloc_tmem(TMEM_COLS, misc.iterator + _M_TMEM)
            cute.arch.relinquish_tmem_alloc_permit()
        _fence_before()
        cute.arch.barrier()
        _fence_after()
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 1)
        if tidx == 0:
            misc[_M_TAG] = _ldg(ctrl + C_TAG * 4, sem="relaxed", scope="gpu") + 1
        self._tables(t_e, t_lim, ntiles, base)
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 2)
        nu = misc[_M_NV]
        nu0 = misc[_M_NU0]
        if warp < EPI_WARPS:
            self._epilogue(hq, hs, g2, wfl, base, nu, nu0, dbg, tsb)
        if warp == MMA_WARP:
            self._mma(base, nu, nu0, tsb)
        if warp == STG_WARP or warp == STG_WARP + 1:
            self._stage(x, xs, nx, p2t, s13, s2, hq, hs, wfl, base, nu, nu0)
        if warp == PROD_WARP:
            self._produce(tmap13, tmap2, ctrl, base, nu, nu0, tsb)
        _fence_before()
        cute.arch.barrier()
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 13)
        if warp == MMA_WARP:
            _fence_after()
            cute.arch.dealloc_tmem(cute.arch.retrieve_tmem_ptr(Float32, 16, misc.iterator + _M_TMEM), TMEM_COLS)

    @cute.jit
    def _tables(self, t_e, t_lim, ntiles, base):
        """All threads: virtual expert t = routing tile t (expert, first permuted row, tokens); the die-0 count is the
        index past the last tile of an expert < n_exp / 2 (tiles are expert-sorted: checked on the host)."""
        tidx, _, _ = cute.arch.thread_idx()
        misc = self._misc(base)
        vinfo = _smem(base + self.L.vinfo, NVMAX)
        nt = _ldg(ntiles)
        t = tidx
        while t < nt:
            e = _ldg(t_e + Int64(t) * 4)
            c = cutlass.min(_ldg(t_lim + Int64(t) * 4) - t * TT, TT)
            vinfo[t] = e | ((t * TT) << 9) | (c << 25)
            if e < self.half:
                en = Int32(self.ne)
                if t + 1 < nt:
                    en = _ldg(t_e + Int64(t + 1) * 4)
                if en >= self.half:
                    misc[_M_NU0] = t + 1
            t += THREADS
        if tidx == 0:
            misc[_M_NV] = nt
        cute.arch.barrier()

    @cute.jit
    def _njobs(self, nud):
        n = nud * JOBS
        if cutlass.const_expr(self.fc1only):
            n = nud * FC1_JOBS
        return n

    @cute.jit
    def _claim(self, ctrl, d):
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
        if cute.arch.lane_idx() == 0:
            old = cute.arch.atomic_add(gptr(ctrl + C_EXIT * 4), Int32(1), sem="acq_rel", scope="gpu")
            if old == Int32(self.G - 1):
                cute.arch.store(gptr(ctrl + C_CLAIM * 4), Int32(0), sem="relaxed", scope="gpu")
                cute.arch.store(gptr(ctrl + (C_CLAIM + 32) * 4), Int32(0), sem="relaxed", scope="gpu")
                cute.arch.store(gptr(ctrl + C_EXIT * 4), Int32(0), sem="relaxed", scope="gpu")
                cute.arch.store(gptr(ctrl + C_TAG * 4), tag, sem="release", scope="gpu")
        cute.arch.sync_warp()

    @cute.jit
    def _slot_wait(self, s, base):
        """Producer / staging: ring slot of stage `s` is free (its stage s - nstages was consumed by the MMA)."""
        ns = self.L.nstages
        if s >= ns:
            self._wait(base, self._bar(base, self._b_empty(s % ns)), ((s // ns) + 1) & 1, 2)

    @cute.jit
    def _produce(self, tmap13, tmap2, ctrl, base, nu, nu0, tsb):
        """Producer warp: claims jobs from its die's queue (then the other die's), posts them and issues their weight
        stages; the next job is claimed once the current one's stages are issued."""
        misc = self._misc(base)
        ns = self.L.nstages
        d = misc[_M_DIE]
        tag = misc[_M_TAG]
        ph = Int32(0)
        s = Int32(0)
        k = Int32(0)
        done = Int32(0)
        n1 = Int32(0)
        n2 = Int32(0)
        nxt = self._claim(ctrl, d)
        while done == Int32(0):
            c = cute.arch.shuffle_sync(nxt, 0)
            if cutlass.const_expr(self.ts):
                if k == 0 and cute.arch.lane_idx() == 0:
                    self._ts(tsb, 3)
            nud = nu0 + d * (nu - 2 * nu0)
            voff = d * nu0
            if c >= self._njobs(nud):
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
                    if cutlass.const_expr(self.ts):
                        if cute.arch.lane_idx() == 0:
                            self._ts(tsb, 11)
                            self._tsv(tsb, 14, n1)
                            self._tsv(tsb, 15, n2)
                    cute.arch.griddepcontrol_launch_dependents()
                    self._exit(ctrl, tag)
            else:
                self._post(base, k, (d << DIE_SHIFT) | c)
                k += 1
                if c < nud * FC1_JOBS:
                    v = voff + c // FC1_JOBS
                    jb = c % FC1_JOBS
                    e, _, _ = self._info(base, v)
                    for q in cutlass.range_constexpr(FC1_STAGES):
                        self._slot_wait(s, base)
                        if cute.arch.lane_idx() == 0:
                            full = self._bar(base, self._b_full(s % ns))
                            cute.arch.mbarrier_arrive_and_expect_tx(full, STAGE_TX)
                            tma_4d(base + (s % ns) * self.L.stage, tmap13, Int32(0), jb * HALF, 2 * e,
                                   Int32(q * CHUNKS), full.toint(), self.ef)
                            if cutlass.const_expr(self.ts):
                                if s == 0:
                                    self._ts(tsb, 4)
                        cute.arch.sync_warp()
                        s += 1
                    n1 += 1
                else:
                    u0 = FP * (c - nud * FC1_JOBS)
                    for h in cutlass.range_constexpr(FP):
                        u = u0 + h
                        v = voff + u // FC2_UNITS
                        e, _, _ = self._info(base, v)
                        row0 = e * H + (u % FC2_UNITS) * ROWS
                        for q in cutlass.range_constexpr(FC2_STAGES):
                            self._slot_wait(s, base)
                            if cute.arch.lane_idx() == 0:
                                full = self._bar(base, self._b_full(s % ns))
                                cute.arch.mbarrier_arrive_and_expect_tx(full, STAGE_TX)
                                tma_3d(base + (s % ns) * self.L.stage, tmap2, Int32(0), row0, Int32(q * CHUNKS),
                                       full.toint(), self.ef)
                                if cutlass.const_expr(self.ts):
                                    if s == 0:
                                        self._ts(tsb, 4)
                            cute.arch.sync_warp()
                            s += 1
                    n2 += 1
                nxt = self._claim(ctrl, d)

    @cute.jit
    def _mma_stage(self, s, idesc, taddr, base, tsb):
        ns = self.L.nstages
        g = s % NPG
        if s >= NPG:
            self._wait(base, self._bar(base, self._b_pempty(g)), ((s // NPG) + 1) & 1, 4)
        slot = s % ns
        self._wait(base, self._bar(base, self._b_full(slot)), (s // ns) & 1, 1)
        if cutlass.const_expr(self.ts):
            if s == 0 and cute.arch.lane_idx() == 0:
                self._ts(tsb, 5)
        _fence_after()
        _issue_stage(base + slot * self.L.stage, taddr + g * PCOLS, idesc,
                     self._bar(base, self._b_empty(slot)).toint(), self._bar(base, self._b_pfull(g)).toint(),
                     text=self.text)

    @cute.jit
    def _mma(self, base, nu, nu0, tsb):
        """MMA warp: every stage (8 per FC1 job, 4 per FC2 job) into the next partial group."""
        taddr = self._misc(base)[_M_TMEM]
        idesc0 = Int32(instr_desc_f8(8) & ~(63 << 17))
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
                nst = Int32(FP * FC2_STAGES)
                v = voff + (c - nud * FC1_JOBS) * FP // FC2_UNITS
                if c < nud * FC1_JOBS:
                    nst = Int32(FC1_STAGES)
                    v = voff + c // FC1_JOBS
                _, _, cnt = self._info(base, v)
                # kind::f8f6f4 with M 128 (cta_group::1) takes N in 16..256 step 16 (block-scaled kinds allow step 8)
                idesc = idesc0 | (((cnt + 15) >> 4) << 18)
                q = Int32(0)
                while q < nst:
                    self._mma_stage(s, idesc, taddr, base, tsb)
                    s += 1
                    q += 1
            k += 1

    @cute.jit
    def _load_b(self, src):
        """This lane's token's K slice (320 B at `src`)."""
        d = cute.make_rmem_tensor((4, KC // 16), Int32)
        cute.autovec_copy(_gmem(src, (4, KC // 16), align=16), d)
        return d

    @cute.jit
    def _store_b(self, d, c, cnt, st):
        """Column `c` (if below `cnt`) of stage `st`'s B operand: 16 B K columns `nb` columns apart."""
        if c < cnt:
            dst = cute.make_tensor(sptr(st + B_OFF + c * 16, align=16),
                                   cute.make_layout((4, KC // 16), stride=(1, 4 * self.nb)))
            cute.autovec_copy(d, dst)

    @cute.jit
    def _publish(self, s, base):
        """Staging warp: stage `s`'s B operand is in place."""
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        if cute.arch.lane_idx() == 0:
            cute.arch.mbarrier_arrive(self._bar(base, self._b_full(s % self.L.nstages)))

    @cute.jit
    def _put_scales(self, s, sa, sw, base):
        """Staging warp: stage `s`'s scale record (lane t: sa[j][t]; lanes < 10: sw[lane // 5][lane % 5])."""
        lane = cute.arch.lane_idx()
        e = s % NSR
        if s >= NSR:
            self._wait(base, self._bar(base, self._b_sempty(e)), ((s // NSR) + 1) & 1, 6)
        rec = _smem(base + self.L.sring + e * (SR_FLOATS * 4), SR_FLOATS, Float32)
        for j in cutlass.range_constexpr(NP):
            rec[j * TT + lane] = sa[j]
        if lane < 2 * NP:
            rec[NP * TT + lane] = sw
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(self._bar(base, self._b_sfull(e)))

    @cute.jit
    def _stage(self, x, xs, nx, p2t, s13, s2, hq, hs, wfl, base, nu, nu0):
        """Staging warp `kw`: FC1 stages `kw, kw + 2, ..` of each FC1 job (the K slices of the tile's token rows and
        their scales), and every other FC2 job (once its 10 FC1 flags carry this launch's tag)."""
        warp = cute.arch.thread_idx()[0] // 32
        lane = cute.arch.lane_idx()
        kw = warp - STG_WARP
        tag = self._misc(base)[_M_TAG]
        s = Int32(0)
        k = Int32(0)
        f2 = Int32(0)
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
                    row = Int64(_ldg(p2t + Int64(start + cutlass.min(lane, cnt - 1)) * 4))
                    # weight scale row of this lane's (half, j) record word: x1 block jb / 2, x2 block 5 + jb / 2
                    swrow = Int64(e * (2 * I // 128) + (lane // NP) * (I // 128) + jb // 2) * XG
                    q = kw
                    while q < FC1_STAGES:
                        sq = s + q
                        b = self._load_b(x + row * H + q * KC)
                        sa = []
                        for j in cutlass.range_constexpr(NP):
                            kb = (q * KC + j * SUB) >> 7
                            sa.append(_ldg(xs + (Int64(kb) * nx + row) * 4, Float32))
                        sw = Float32(0.0)
                        if lane < 2 * NP:
                            sw = _ldg(s13 + (swrow + ((q * KC + (lane % NP) * SUB) >> 7)) * 4, Float32)
                        self._slot_wait(sq, base)
                        self._store_b(b, lane, cnt, base + (sq % self.L.nstages) * self.L.stage)
                        self._publish(sq, base)
                        self._put_scales(sq, sa, sw, base)
                        q += 2
                    s += FC1_STAGES
                else:
                    if f2 % 2 == kw:  # the two staging warps take FC2 jobs in turn
                        self._stage_fc2(voff, c - nud * FC1_JOBS, s, s2, hq, hs, wfl, tag, base)
                    s += FP * FC2_STAGES
                    f2 += 1
            k += 1

    @cute.jit
    def _stage_fc2(self, voff, g, s, s2, hq, hs, wfl, tag, base):
        """Staging warp: FC2 job `g` (units 2g, 2g + 1 of one virtual expert; stages (u0, k0), (u0, k1), (u1, k0),
        (u1, k1)): waits for the tile's 10 FC1 flags, then each K slice of the tile's intermediates is loaded once and
        stored for both units, with the units' scale records."""
        lane = cute.arch.lane_idx()
        u0 = FP * g
        v = voff + u0 // FC2_UNITS
        blk0 = u0 % FC2_UNITS
        e, start, cnt = self._info(base, v)
        fl = gptr(wfl + (v * FC1_JOBS + lane % FC1_JOBS) * 4)
        ok = Int32(0)
        n = Int32(0)
        while ok == Int32(0):
            got = cute.arch.load(fl, Int32, sem="acquire", scope="gpu")
            ok = Int32(cute.arch.vote_all_sync(got == tag))
            if cutlass.const_expr(self.spin > 0):
                n += 1
                if n > self.spin:
                    self._fail(base, 8)
        cute.arch.sync_warp()
        pos = Int64(start + cutlass.min(lane, cnt - 1))
        for q in cutlass.range_constexpr(FC2_STAGES):
            b = self._load_b(hq + pos * I + q * KC)
            sa = []
            for j in cutlass.range_constexpr(NP):
                sa.append(_ldg(hs + (pos * HG + q * NP + j) * 4, Float32))
            for h in cutlass.range_constexpr(FP):
                sh = s + h * FC2_STAGES + q
                sw = Float32(0.0)
                if lane < 2 * NP:
                    sw = _ldg(s2 + (Int64(e * FC2_UNITS + blk0 + h) * (I // 128)
                                    + ((q * KC + (lane % NP) * SUB) >> 7)) * 4, Float32)
                self._slot_wait(sh, base)
                self._store_b(b, lane, cnt, base + (sh % self.L.nstages) * self.L.stage)
                self._publish(sh, base)
                self._put_scales(sh, sa, sw, base)

    @cute.jit
    def _promote(self, s, tl, accb, cnt, half, base):
        """Epilogue warp: stage `s`'s 5 partials (K 64 each) into the warp's accumulator rows:
        acc[lane][t] += p_j[lane][t] * sa[j][t] * sw[half][j]."""
        lane = cute.arch.lane_idx()
        g = s % NPG
        e = s % NSR
        self._wait(base, self._bar(base, self._b_pfull(g)), (s // NPG) & 1, 3)
        self._wait(base, self._bar(base, self._b_sfull(e)), (s // NSR) & 1, 5)
        _fence_after()
        rec = _smem(base + self.L.sring + e * (SR_FLOATS * 4), SR_FLOATS, Float32)
        sw = []
        for j in cutlass.range_constexpr(NP):
            sw.append(rec[NP * TT + half * NP + j])
        acc = _smem(accb, 32 * ACC_LD, Float32)
        c8 = Int32(0)
        while 8 * c8 < cnt:
            p = ld_parts(tl + g * PCOLS + 8 * c8)
            for i in cutlass.range_constexpr(8):
                t = 8 * c8 + i
                a = acc[lane * ACC_LD + t]
                for j in cutlass.range_constexpr(NP):
                    a = fma_f32(as_f32(p[8 * j + i]), mul_f32(rec[j * TT + t], sw[j]), a)
                acc[lane * ACC_LD + t] = a
            c8 += 1
        _fence_before()
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(self._bar(base, self._b_pempty(g)))
            cute.arch.mbarrier_arrive(self._bar(base, self._b_sempty(e)))

    @cute.jit
    def _acc_zero(self, accb, cnt):
        lane = cute.arch.lane_idx()
        acc = _smem(accb, 32 * ACC_LD, Float32)
        t = Int32(0)
        while t < ((cnt + 7) >> 3) * 8:
            acc[lane * ACC_LD + t] = Float32(0.0)
            t += 1

    @cute.jit
    def _epilogue(self, hq, hs, g2, wfl, base, nu, nu0, dbg, tsb):
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = cute.arch.lane_idx()
        misc = self._misc(base)
        tag = misc[_M_TAG]
        tl = misc[_M_TMEM] + ((warp * 32) << 16)
        accb = base + L.acc + warp * ACC_W
        half = warp // 2
        s = Int32(0)
        k = Int32(0)
        f2 = Int32(1)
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
                    _, start, cnt = self._info(base, v)
                    self._acc_zero(accb, cnt)
                    q = Int32(0)
                    while q < FC1_STAGES:
                        self._promote(s, tl, accb, cnt, half, base)
                        if cutlass.const_expr(self.ts):
                            if s == 0 and tidx == 0:
                                self._ts(tsb, 6)
                        s += 1
                        q += 1
                    self._fc1_out(v, jb, start, cnt, accb, base, hq, hs, wfl, tag, dbg)
                    if cutlass.const_expr(self.ts):
                        if tidx == 0:
                            self._ts(tsb, 7)
                else:
                    u0 = FP * (c - nud * FC1_JOBS)
                    v = voff + u0 // FC2_UNITS
                    _, start, cnt = self._info(base, v)
                    for h in cutlass.range_constexpr(FP):
                        self._acc_zero(accb, cnt)
                        q = Int32(0)
                        while q < FC2_STAGES:
                            self._promote(s, tl, accb, cnt, 0, base)
                            s += 1
                            q += 1
                        # unit u0 + h: hidden columns 128 blk + 32 warp + lane
                        col = ((u0 + h) % FC2_UNITS) * ROWS + warp * 32 + lane
                        acc = _smem(accb, 32 * ACC_LD, Float32)
                        t = Int32(0)
                        while t < cnt:
                            cute.arch.store(gptr(g2 + (Int64(start + t) * H + col) * 2, cutlass.Int16, 2),
                                            cutlass.Int16(bf16_bits_from_f32(acc[lane * ACC_LD + t])))
                            t += 1
                        if cutlass.const_expr(self.ts):
                            if f2 == 1 and tidx == 0:
                                self._ts(tsb, 8)
                            f2 = Int32(0)
            k += 1
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 12)

    @cute.jit
    def _fc1_out(self, v, jb, start, cnt, accb, base, hq, hs, wfl, tag, dbg):
        """Epilogue warps after FC1 job (v, jb): warps 0-1 hold w13 rows [64 jb, +64) (first half), warps 2-3 rows
        [640 + 64 jb, +64), both for outputs 64 jb + 32 (warp % 2) + lane. The half `silu_half` goes through silu, the
        other half's warps form h = other * silu(partner); per token one fp32 scale max(amax / 448, FLT_MIN) over the
        job's 64 outputs; E4M3(h / scale) into H[start + t, 64 jb ..], the scale into HS[start + t, jb]; then the flag."""
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = cute.arch.lane_idx()
        acc = _smem(accb, 32 * ACC_LD, Float32)
        wh = warp % 2
        if cutlass.const_expr(self.epi == 2):
            col = (warp // 2) * I + jb * HALF + wh * 32 + lane
            td = Int32(0)
            while td < cnt:
                cute.arch.store(gptr(dbg + (Int64(start + td) * (2 * I) + col) * 4, Float32), acc[lane * ACC_LD + td])
                td += 1
        if warp // 2 == self.silu_half:
            ts_ = Int32(0)
            while ts_ < cnt:
                acc[lane * ACC_LD + ts_] = silu_f32(acc[lane * ACC_LD + ts_])
                ts_ += 1
        cute.arch.barrier(barrier_id=_EPI_BAR, number_of_threads=EPI_WARPS * 32)
        if warp // 2 != self.silu_half:
            sx = _smem(base + self.L.acc + ((warp + 2) % 4) * ACC_W, 32 * ACC_LD, Float32)
            amx = _smem(base + self.L.amx, 2 * TT, Float32)
            th = Int32(0)
            while th < cnt:
                hv = mul_f32(acc[lane * ACC_LD + th], sx[lane * ACC_LD + th])
                acc[lane * ACC_LD + th] = hv
                m = redux_max_u32(f32_bits(abs_f32(hv)))
                if lane == 0:
                    amx[wh * TT + th] = as_f32(m)
                th += 1
            cute.arch.barrier(barrier_id=_X1_BAR, number_of_threads=64)
            tq = Int32(0)
            while tq < cnt:
                sc = max_f32(div_rn(max_f32(amx[tq], amx[TT + tq]), Float32(E4M3_MAX)), Float32(FLT_MIN))
                qv = cvt_e4m3(div_rn(acc[lane * ACC_LD + tq], sc))
                pos = Int64(start + tq)
                cute.arch.store(gptr(hq + pos * I + jb * HALF + wh * 32 + lane, Uint8, 1), Uint8(qv))
                if wh == 0 and lane == 0:
                    cute.arch.store(gptr(hs + (pos * HG + jb) * 4, Float32), sc)
                tq += 1
        cute.arch.barrier(barrier_id=_EPI_BAR, number_of_threads=EPI_WARPS * 32)
        if tidx == 0:
            cute.arch.store(gptr(wfl + (v * FC1_JOBS + jb) * 4), tag, sem="release", scope="gpu")


# ------------------------------------------------------------------------------------------------- host
def tensor_map_w13(w13: torch.Tensor) -> torch.Tensor:
    """4D TMA descriptor over w13 [ne, 1280, 2560] E4M3 (bytes): (64 B K chunk, row in half [0, 640), half 2e + h,
    K chunk); box (64, 64, 2, 5) = x1 rows [r, r + 64) then x2 rows [640 + r, ..) for 5 chunks, 64 B swizzle, so the
    smem tile is chunk-major 128 x 64 B blocks with x1 in rows 0-63 (D3's A layout)."""
    ne = w13.shape[0]
    err, tmap = cuda.cuTensorMapEncodeTiled(
        cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8, 4, w13.data_ptr(),
        [cuda.cuuint64_t(64), cuda.cuuint64_t(I), cuda.cuuint64_t(2 * ne), cuda.cuuint64_t(H // 64)],
        [cuda.cuuint64_t(H), cuda.cuuint64_t(I * H), cuda.cuuint64_t(64)],
        [cuda.cuuint32_t(64), cuda.cuuint32_t(HALF), cuda.cuuint32_t(2), cuda.cuuint32_t(CHUNKS)],
        [cuda.cuuint32_t(1)] * 4, cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B,
        cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled (w13) failed: {err}")
    words = [int(v) for v in tmap.opaque]
    return torch.tensor([v - (1 << 64) if v >= 1 << 63 else v for v in words], dtype=torch.int64, device=w13.device)


def tensor_map_w2(w2: torch.Tensor) -> torch.Tensor:
    """3D TMA descriptor over w2 [ne, 2560, 640] E4M3: (64 B chunk, row, chunk), box (64, 128, 5), 64 B swizzle."""
    rows = w2.shape[0] * w2.shape[1]
    err, tmap = cuda.cuTensorMapEncodeTiled(
        cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, w2.data_ptr(),
        [cuda.cuuint64_t(64), cuda.cuuint64_t(rows), cuda.cuuint64_t(I // 64)],
        [cuda.cuuint64_t(I), cuda.cuuint64_t(64)],
        [cuda.cuuint32_t(64), cuda.cuuint32_t(ROWS), cuda.cuuint32_t(CHUNKS)],
        [cuda.cuuint32_t(1)] * 3, cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B,
        cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled (w2) failed: {err}")
    words = [int(v) for v in tmap.opaque]
    return torch.tensor([v - (1 << 64) if v >= 1 << 63 else v for v in words], dtype=torch.int64, device=w2.device)


class Fp8Runner:
    """Buffers, descriptors and the compiled kernel for one device. `smid_die`: int32[>= 256] smid -> die (-1 = by
    CTA parity). Weights: w13 [ne, 1280, 2560] / w2 [ne, 2560, 640] E4M3 (natural K-major, the served
    trtllm_fp8_block_scale_moe layout with use_shuffled_weight=False), s13 [ne, 10, 20] / s2 [ne, 20, 5] fp32."""

    def __init__(self, dev, smid_die, n_exp=128, epi=0, steal=True, evict_first=True, grid=0, ts=False, smem_cap=0,
                 ring=0, fc1only=False, silu_half=1, spin=SPIN):
        props = torch.cuda.get_device_properties(dev)
        self.k = Fp8Moe(grid or props.multi_processor_count, smem_cap or props.shared_memory_per_block_optin, epi,
                        steal, evict_first, ts, n_exp=n_exp, ring=ring, fc1only=fc1only, silu_half=silu_half, spin=spin)
        # spin-bound code word in pinned host memory (readable after a trap kills the context)
        self.err = torch.zeros(4, dtype=torch.int32, pin_memory=True)
        e, dp = cuda.cuMemHostGetDevicePointer(self.err.data_ptr(), 0)
        self.err_dptr = int(dp) if e == cuda.CUresult.CUDA_SUCCESS else self.err.data_ptr()
        self.tsb = torch.zeros(self.k.G * 2 * TS_SLOTS, dtype=torch.int32, device=dev)
        self.dbg = torch.zeros((NVMAX * TT, 2 * I) if epi == 2 else (1,), dtype=torch.float32, device=dev)
        self.smid_die = smid_die.to(dev, torch.int32).contiguous()
        self.ctrl = torch.zeros(C_WORDS, dtype=torch.int32, device=dev)
        self.wfl = torch.zeros(NVMAX * FC1_JOBS, dtype=torch.int32, device=dev)
        self.hq = torch.zeros(NVMAX * TT, I, dtype=torch.uint8, device=dev)
        self.hs = torch.zeros(NVMAX * TT, HG, dtype=torch.float32, device=dev)
        self.g2 = torch.zeros(NVMAX * TT, H, dtype=torch.bfloat16, device=dev)
        self.tmaps = {}
        self.compiled = None

    def info(self):
        L = self.k.L
        return {"grid": self.k.G, "nstages": L.nstages, "stage_bytes": L.stage, "smem": L.smem, "epi": self.k.epi,
                "steal": self.k.steal, "ts": self.k.ts, "n_exp": self.k.ne, "fc1only": self.k.fc1only,
                "npg": NPG, "nsr": NSR, "silu_half": self.k.silu_half, "spin": self.k.spin}

    def __call__(self, w13, s13, w2, s2, x, xs, md):
        """x: E4M3 rows [T, 2560]; xs: their scales, fp32 [20, >= T] with unit column stride (the served column-major
        scales, transposed; the row stride is read from the tensor); md: tile-32 routing metadata (permuted_idx_to_token_idx, cta_idx_xy_to_batch_idx,
        cta_idx_xy_to_mn_limit, num_non_exiting_ctas). Writes self.g2 rows at the permuted positions."""
        key = (w13.data_ptr(), w2.data_ptr())
        if key not in self.tmaps:
            self.tmaps[key] = (tensor_map_w13(w13.view(torch.uint8)), tensor_map_w2(w2.view(torch.uint8)))
        t13, t2 = self.tmaps[key]
        assert xs.shape[0] == XG and xs.stride(1) == 1 and x.is_contiguous() and s13.is_contiguous() and s2.is_contiguous()
        P = lambda t: Int64(t.data_ptr())  # noqa: E731
        args = [P(t13), P(s13), P(t2), P(s2), P(x), P(xs), Int64(xs.stride(0)),
                P(md.permuted_idx_to_token_idx), P(md.cta_idx_xy_to_batch_idx), P(md.cta_idx_xy_to_mn_limit),
                P(md.num_non_exiting_ctas), P(self.hq), P(self.hs), P(self.g2), P(self.wfl), P(self.ctrl),
                P(self.smid_die), P(self.dbg), P(self.tsb), Int64(self.err_dptr)]
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        if self.compiled is None:
            self.compiled = cute.compile(self.k, *args, stream)
        self.compiled(*args, stream)
        return self.g2
