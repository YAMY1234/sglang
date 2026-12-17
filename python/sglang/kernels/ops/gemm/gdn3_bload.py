# SPDX-License-Identifier: Apache-2.0
"""GDN3 R4/R2: the B (activation) operand of a low-M split-K tcgen05 GEMM filled by one warp with cp.async instead
of one TMA per k-tile stage.

Layout written = what the served TMA writes for a K-major 128B-swizzled (8, 128) bf16 stage: two 64-column boxes of
8 rows x 128 B (1024 B each), 16-byte chunk c of row r at ((c ^ r) << 4); stages 2048 B apart. Rows past the
operand's valid rows are zero-filled (cp.async src-size 0, as TMA's OOB fill). Same bytes in the same places, so
the MMA (and every output bit) is unchanged. All loads are issued before any wait: one L2 round trip instead of a
per-stage TMA issue loop."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op


def _asm(operands, text, constraints, loc, ip):
    llvm.inline_asm(None, operands, text, constraints, has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _cp16(saddr: Int32, gaddr: Int64, g0: Int64, r: Int32, rows: Int32, *, loc=None, ip=None) -> None:
    """16-byte cp.async of row r if r < rows, else zero fill (src-size 0, address of row 0)."""
    _asm([saddr.ir_value(loc=loc, ip=ip), gaddr.ir_value(loc=loc, ip=ip), g0.ir_value(loc=loc, ip=ip),
          r.ir_value(loc=loc, ip=ip), rows.ir_value(loc=loc, ip=ip)],
         "{\n.reg .pred g3b;\n.reg .u32 g3n;\n.reg .u64 g3a;\nsetp.lt.s32 g3b, $3, $4;\n"
         "selp.u32 g3n, 16, 0, g3b;\nselp.b64 g3a, $1, $2, g3b;\n"
         "cp.async.cg.shared.global [$0], [g3a], 16, g3n;\n}", "r,l,l,r,r", loc, ip)


@dsl_user_op
def _cp_wait_fence(*, loc=None, ip=None) -> None:
    """This thread's cp.async writes complete, then visible to the async proxy (tcgen05.mma operand reads)."""
    _asm([], "cp.async.wait_all;\nfence.proxy.async.shared::cta;", "", loc, ip)


def fill_b(s_base, g_base, row_stride_bytes, rows_valid, lane, stages: int, cta_n: int = 8):
    """Warp-level (all 32 lanes): fill `stages` (cta_n, 128) bf16 SW128 stages at smem address s_base from global
    rows of g_base (k-tile 0 of this CTA's slice; row stride row_stride_bytes); rows >= rows_valid are zeros.
    Returns after this lane's copies landed and were fenced; the caller syncs the warp and arrives."""
    assert stages % 2 == 0 and cta_n == 8
    ch = lane & 7
    loff = (lane >> 4) * 2048 + ((lane >> 3) & 1) * 1024
    s0 = s_base + loff
    gl = Int64(g_base) + Int64(lane) * 16
    for j in cutlass.range_constexpr(stages // 2):
        for r in cutlass.range_constexpr(cta_n):
            _cp16(s0 + (j * 4096 + r * 128) + ((ch ^ r) << 4), gl + Int64(row_stride_bytes) * r + j * 512,
                  gl + j * 512, Int32(r), rows_valid)
    _cp_wait_fence()
