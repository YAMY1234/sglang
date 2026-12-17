# SPDX-License-Identifier: Apache-2.0
"""QSA17 FAN: STRAT5 S4 / MKB17 u_qsamk rung 2, the id fan-out from the select cluster to the attention CTAs (mock,
rig only, not served).

Per round: `bump` (epoch + 1, no PDL) -> producer grid (P CTAs as one cluster, so in one GPC, as the select cluster;
it triggers its dependents at entry, spins `spin_ns` so the consumers are resident, then publishes) -> consumer grid
(132 CTAs = 4 rows x 33 splits, PDL; consumer c's payload comes from producer c % P).
  LAM=1  Lamport: each payload word carries the round's epoch tag; consumers poll their words (no griddepcontrol.wait;
         bounded spin, trap after 4M polls). Words: PACK=1 32-bit (16-bit id | 16-bit tag), PACK=0 64-bit (32-bit
         payload | 32-bit tag).
  LAM=0  PDL baseline: plain stores; consumers take the payload after griddepcontrol.wait (the served hand-off).
NW words per consumer (16 packed = 64 B of block ids; 64 x 64-bit = 256 B payload, 512 B on the wire).
Stamps (%globaltimer, int64 a round): [0, 32) producer publish (after its CTA barrier, before its stores), [32, 164)
consumer ready (all its words checked, after its CTA barrier), [168, 300) consumer smid, [304, 436) consumer entry,
[440, 472) producer smid, [480] bad-word count of the round."""
from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

from sglang.srt.layers.attention.qsa.fold_score import I32, I64, _x, b2i, bar, gtime, ld32, smid, st32, st64

NCON = 132
TS_PUB, TS_RDY, TS_CSM, TS_CEN, TS_PSM, TS_BAD, TS_W = 0, 32, 168, 304, 440, 480, 512
NTP = 512  # producer threads
NTC = 128  # consumer threads


def spin_until(t0, ns):
    """Spin on %globaltimer until t0 + ns (iteration cap, no trap)."""
    _x("{ .reg .pred P; .reg .b64 t, d; .reg .b32 n; mov.b32 n, 0; LAB_S: mov.u64 t, %globaltimer; "
       "sub.s64 d, t, $0; setp.lt.s64 P, d, $1; @!P bra LAB_E; add.s32 n, n, 1; setp.lt.s32 P, n, 20000000; "
       "@P bra LAB_S; LAB_E: }", "l,l", [I64(t0), I64(ns)])


def ld_rel32(a):
    return _x("ld.relaxed.gpu.global.b32 $0, [$1];", "=r,l", [I64(a)], ("i32",), True)


def st_rel32(a, v, p):
    _x("{ .reg .pred q; setp.ne.b32 q, $2, 0; @q st.relaxed.gpu.global.b32 [$0], $1; }", "l,r,r",
       [I64(a), I32(v), b2i(p)])


def st_rel64(a, lo, hi, p):
    _x("{ .reg .pred q; .reg .b64 w; setp.ne.b32 q, $3, 0; mov.b64 w, {$1, $2}; "
       "@q st.relaxed.gpu.global.b64 [$0], w; }", "l,r,r,r", [I64(a), I32(lo), I32(hi), b2i(p)])


def poll32(a, p, tag):
    """Spin until the 32-bit word's top 16 bits are `tag` (bounded: trap); returns the word (0 if not polled)."""
    return _x("{ .reg .pred q, P; .reg .b32 n, w, t; setp.ne.b32 q, $2, 0; mov.b32 n, 0; mov.b32 w, 0; "
              "@!q bra LAB_D; LAB_P: ld.relaxed.gpu.global.b32 w, [$1]; shr.u32 t, w, 16; setp.eq.u32 P, t, $3; "
              "@P bra LAB_D; add.s32 n, n, 1; setp.lt.s32 P, n, 4000000; @P bra LAB_P; trap; LAB_D: mov.b32 $0, w; }",
              "=r,l,r,r", [I64(a), b2i(p), I32(tag)], ("i32",), True)


def poll64(a, p, tag):
    """Spin until the 64-bit word's high half is `tag` (bounded: trap); returns the low half (0 if not polled)."""
    return _x("{ .reg .pred q, P; .reg .b32 n, lo, hi; .reg .b64 w; setp.ne.b32 q, $2, 0; mov.b32 n, 0; "
              "mov.b32 lo, 0; @!q bra LAB_D; LAB_P: ld.relaxed.gpu.global.b64 w, [$1]; mov.b64 {lo, hi}, w; "
              "setp.eq.u32 P, hi, $3; @P bra LAB_D; add.s32 n, n, 1; setp.lt.s32 P, n, 4000000; @P bra LAB_P; trap; "
              "LAB_D: mov.b32 $0, lo; }", "=r,l,r,r", [I64(a), b2i(p), I32(tag)], ("i32",), True)


def expect(c, i):
    """Payload word i of consumer c (both sides compute it; the consumer counts mismatches)."""
    return (c * 64 + i) & 0x7FFF


@cute.kernel
def _prod_kernel(buf: cutlass.Int64, ep: cutlass.Int64, ts: cutlass.Int64, spin_ns: cutlass.Int64,
                 P: cutlass.Constexpr[int], NW: cutlass.Constexpr[int], PACK: cutlass.Constexpr[bool],
                 LAM: cutlass.Constexpr[bool]):
    tidx, _, _ = cute.arch.thread_idx()
    p, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()  # the consumers become resident while this grid runs
    t0 = gtime()
    tag = ld_rel32(ep)
    st64(ts + I64(TS_PSM + p) * 8, I64(smid()), tidx == 0)
    if tidx == 0:
        spin_until(t0, spin_ns)
    bar()
    st64(ts + I64(TS_PUB + p) * 8, gtime(), tidx == 0)
    ncp = -(-NCON // P)  # consumers of this producer: c = p + P * m
    for it in cutlass.range_constexpr(-(-(ncp * NW) // NTP)):
        w = tidx + it * NTP
        m = w // NW
        i = w - m * NW
        c = p + P * m
        on = (w < ncp * NW) & (c < NCON)
        val = expect(c, i)
        if cutlass.const_expr(PACK):
            a = buf + (I64(c) * NW + I64(i)) * 4
            if cutlass.const_expr(LAM):
                st_rel32(a, ((tag & 0xFFFF) << 16) | val, on)
            else:
                st32(a, val, on)
        else:
            a = buf + (I64(c) * NW + I64(i)) * 8
            if cutlass.const_expr(LAM):
                st_rel64(a, val, tag, on)
            else:
                st_rel64(a, val, I32(0), on)


@cute.kernel
def _cons_kernel(buf: cutlass.Int64, ep: cutlass.Int64, ts: cutlass.Int64, NW: cutlass.Constexpr[int],
                 PACK: cutlass.Constexpr[bool], LAM: cutlass.Constexpr[bool]):
    tidx, _, _ = cute.arch.thread_idx()
    c, _, _ = cute.arch.block_idx()
    st64(ts + I64(TS_CEN + c) * 8, gtime(), tidx == 0)
    cute.arch.griddepcontrol_launch_dependents()
    tag = ld_rel32(ep)
    on = tidx < NW
    x = I32(0)
    if cutlass.const_expr(LAM):
        if cutlass.const_expr(PACK):
            x = poll32(buf + (I64(c) * NW + I64(tidx)) * 4, on, tag & 0xFFFF) & 0xFFFF
        else:
            x = poll64(buf + (I64(c) * NW + I64(tidx)) * 8, on, tag)
    else:
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(PACK):
            x = ld32(buf + (I64(c) * NW + I64(tidx)) * 4, on)
        else:
            x = ld32(buf + (I64(c) * NW + I64(tidx)) * 8, on)
    bad = on & (x != expect(c, tidx))
    bar()
    st64(ts + I64(TS_RDY + c) * 8, gtime(), tidx == 0)
    st64(ts + I64(TS_CSM + c) * 8, I64(smid()), tidx == 0)
    if bad:
        _x("red.global.add.u64 [$0], 1;", "l", [I64(ts + TS_BAD * 8)])
    if cutlass.const_expr(LAM):
        cute.arch.griddepcontrol_wait()  # completion order only (the next round's bump follows this grid)


@cute.kernel
def _bump_kernel(ep: cutlass.Int64):
    _x("{ .reg .b32 t; atom.global.add.u32 t, [$0], 1; membar.gl; }", "l", [I64(ep)])


@cute.jit
def _round(buf: cutlass.Int64, ep: cutlass.Int64, ts: cutlass.Int64, spin_ns: cutlass.Int64, stream: cuda.CUstream,
           P: cutlass.Constexpr[int], NW: cutlass.Constexpr[int], PACK: cutlass.Constexpr[bool],
           LAM: cutlass.Constexpr[bool]):
    _bump_kernel(ep).launch(grid=(1, 1, 1), block=(1, 1, 1), smem=0, stream=stream)
    _prod_kernel(buf, ep, ts, spin_ns, P, NW, PACK, LAM).launch(grid=(P, 1, 1), block=(NTP, 1, 1),
                                                                cluster=(P, 1, 1), smem=0, stream=stream)
    _cons_kernel(buf, ep, ts, NW, PACK, LAM).launch(grid=(NCON, 1, 1), block=(NTC, 1, 1), smem=0, stream=stream,
                                                    use_pdl=True)


@functools.lru_cache(maxsize=None)
def _compiled(device_index: int, p: int, nw: int, pack: bool, lam: bool):
    cutlass.cuda.initialize_cuda_context(device_index)
    q = I64(1 << 20)
    return cute.compile(_round, q, q, q, I64(1), make_fake_stream(), p, nw, pack, lam, options="--enable-tvm-ffi")


def round_(buf, ep, ts, spin_ns, p, nw, pack, lam):
    """One round (bump, producers, consumers) on the current stream; ts int64 [TS_W] of this round."""
    _compiled(buf.device.index, int(p), int(nw), bool(pack), bool(lam))(
        buf.data_ptr(), ep.data_ptr(), ts.data_ptr(), int(spin_ns), torch.cuda.current_stream(buf.device).cuda_stream)


def cc(f):
    """Desktop compile hook for cc_fsel.py: f = [P, NW, PACK, LAM]."""
    p, nw, pack, lam = int(f[0]), int(f[1]), f[2] == "1", f[3] == "1"
    _compiled.__wrapped__(0, p, nw, pack, lam)
    return f"P={p} NW={nw} pack={pack} lam={lam}"
