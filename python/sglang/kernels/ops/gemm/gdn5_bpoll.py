# SPDX-License-Identifier: Apache-2.0
"""GDN5 LMP2: the B (activation) operand of the rows-4 GDN out_proj publish GEMM by Lamport polls instead of
griddepcontrol.wait + one TMA per k-tile stage.

The producer (q38_mkgdn core, LMP2 build) resets its slice of the per-layer `normalized` slot to BF16 0xFFFF at entry,
fences, and only then releases this grid; it later stores the values with cvt.rn (never 0xFFFF). One warp here loads
every valid row of every stage with ld.volatile, repeats until no 16-bit lane holds 0xFFFF, and writes the bytes where
the served K-major SW128 TMA would (GDN3 gdn3_bload.fill_b map: chunk c of row r at ((c ^ r) << 4) in a 1024 B box of
8 rows x 128 B, two boxes a 2048 B stage; rows >= rows_valid zero, as TMA's OOB fill). Same smem bytes, so bitwise."""

from __future__ import annotations

import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass.cutlass_dsl import T, dsl_user_op

from sglang.kernels.ops.trtllm_cute.tep_allreduce import _asm, _struct, _unpack, _v

_ROWS = 8  # mma_n


@dsl_user_op
def _poll_rows(gaddrs, rows_valid: Int32, ok: Int32, *, loc=None, ip=None):
    """8 rows' 16-byte chunks (row r loaded iff r < rows_valid and ok): ld.volatile until no lane is 0xFFFF; 32 words.
    Bounded: traps after 2^26 rounds (a producer that never stores is a bug, not a wait)."""
    n = _ROWS
    loads = "".join(
        f"setp.gt.s32 q, ${4 * n + n}, {r};\nsetp.ne.and.u32 q, ${4 * n + n + 1}, 0, q;\n"
        f"@q ld.volatile.global.v4.b32 {{${4 * r}, ${4 * r + 1}, ${4 * r + 2}, ${4 * r + 3}}}, [${4 * n + r}];\n"
        + "".join(f"@!q mov.b32 ${4 * r + i}, 0;\n" for i in range(4))
        for r in range(n)
    )
    checks = "".join(
        f"and.b32 t, ${w}, 0xFFFF;\nsetp.eq.u32 p, t, 0xFFFF;\nselp.b32 t, 1, 0, p;\nor.b32 d, d, t;\n"
        f"shr.u32 t, ${w}, 16;\nsetp.eq.u32 p, t, 0xFFFF;\nselp.b32 t, 1, 0, p;\nor.b32 d, d, t;\n"
        for w in range(4 * n)
    )
    text = (
        "{\n.reg .pred p, q;\n.reg .b32 t, d, k;\nmov.b32 k, 0;\n"
        "GDN5_BPOLL:\nmov.b32 d, 0;\n" + loads + checks +
        "add.u32 k, k, 1;\nsetp.gt.u32 p, k, 67108864;\n@p trap;\n"
        "setp.ne.u32 p, d, 0;\n@p bra GDN5_BPOLL;\n}\n"
    )
    res = _asm(
        _struct(4 * n, T.i32()),
        [_v(a, loc, ip) for a in gaddrs] + [_v(rows_valid, loc, ip), _v(ok, loc, ip)],
        text,
        ",".join(["=r"] * (4 * n) + ["l"] * n + ["r", "r"]),
        loc,
        ip,
    )
    return _unpack(res, 4 * n, Int32, T.i32(), loc, ip)


@dsl_user_op
def _poll_hint(gaddr: Int64, ok: Int32, *, loc=None, ip=None) -> None:
    """LMP2 light mode: one 16-byte chunk polled with a 64 ns backoff until no lane is 0xFFFF (if ok > 0). Bounded."""
    _asm(
        None,
        [_v(gaddr, loc, ip), _v(ok, loc, ip)],
        "{\n.reg .pred p;\n.reg .b32 ha, hb, hc, he, t, d, k;\nsetp.le.s32 p, $1, 0;\n@p bra GDN5_HDONE;\nmov.b32 k, 0;\n"
        "GDN5_HPOLL:\nld.volatile.global.v4.b32 {ha, hb, hc, he}, [$0];\nmov.b32 d, 0;\n"
        + "".join(f"and.b32 t, {w}, 0xFFFF;\nsetp.eq.u32 p, t, 0xFFFF;\nselp.b32 t, 1, 0, p;\nor.b32 d, d, t;\n"
                  f"shr.u32 t, {w}, 16;\nsetp.eq.u32 p, t, 0xFFFF;\nselp.b32 t, 1, 0, p;\nor.b32 d, d, t;\n"
                  for w in ("ha", "hb", "hc", "he"))
        + "setp.eq.u32 p, d, 0;\n@p bra GDN5_HDONE;\nnanosleep.u32 64;\nadd.u32 k, k, 1;\n"
        "setp.gt.u32 p, k, 67108864;\n@p trap;\nbra GDN5_HPOLL;\nGDN5_HDONE:\n}\n",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def _st_shared_v4_if(saddr: Int32, ok: Int32, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(saddr, loc, ip), _v(ok, loc, ip)] + [_v(x, loc, ip) for x in (a, b, c, d)],
        "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\n@p st.shared.v4.b32 [$0], {$2, $3, $4, $5};\n}\n",
        "r,r,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _fence_async_smem(*, loc=None, ip=None) -> None:
    """This thread's st.shared visible to the async proxy (tcgen05.mma operand reads)."""
    _asm(None, [], "fence.proxy.async.shared::cta;", "", loc, ip)


def fill_b_poll(s_base, g_base, row_stride_bytes, rows_valid, lane, stages: int, hint: bool = False):
    """Warp-level (all 32 lanes): fill `stages` (8, 128) bf16 SW128 stages at smem address s_base from the global
    rows of g_base (k-tile 0 of this CTA's slice; row stride row_stride_bytes), polling each valid row until written.
    Lanes 0-15 serve even stages, 16-31 odd ones (an odd stage count leaves lanes 16-31 idle on the last pair).
    hint (light mode): lane s < stages first polls one chunk of stage s (last valid row) with a backoff, so the bulk
    poll below normally passes on its first round (32x less polling traffic on lines the producer is writing).
    Returns after this lane's stores were fenced; the caller syncs the warp and arrives."""
    if hint:
        _poll_hint(Int64(g_base) + Int64(row_stride_bytes) * (Int64(rows_valid) - 1) + Int64(lane) * 256,
                   Int32(stages) - lane)
        cute.arch.sync_warp()
    ch = lane & 7
    half = lane >> 4
    loff = half * 2048 + ((lane >> 3) & 1) * 1024
    gl = Int64(g_base) + Int64(lane) * 16
    for j in range((stages + 1) // 2):  # plain Python: unrolled at trace time
        ok = Int32(1)
        if 2 * j + 1 >= stages:
            ok = Int32(1) - half
        words = _poll_rows([gl + Int64(row_stride_bytes) * r + j * 512 for r in range(_ROWS)], Int32(rows_valid), ok)
        for r in range(_ROWS):
            _st_shared_v4_if(s_base + loff + (j * 4096 + r * 128) + ((ch ^ r) << 4), ok,
                             *words[4 * r:4 * r + 4])
    _fence_async_smem()
