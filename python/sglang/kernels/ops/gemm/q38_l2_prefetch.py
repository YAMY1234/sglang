"""LMH9: per-line L2 prefetch of one contiguous byte range (prefetch.global.L2, one op per 32 B sector).

Used by the lm_head JIT prefetch (q38_lmhead_wsk.prefetch, SGLANG_Q38_LMHEAD_XPF_MB): the first bytes of each
die-local weight half are pulled into L2 on a side stream while the terminal mix runs, so the head's first tiles hit L2.
Non-binding hints only: no data moves to registers or shared memory and nothing is written (Q1 for the consumer).
The per-line form is the lmh8-xpf1 x64sl arm; bulk prefetches slowed the concurrent passes there.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

THREADS = 256
LINE = 32


@dsl_user_op
def _prefetch_l2(addr: Int64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "prefetch.global.L2 [$0];",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class L2PrefetchKernel:
    """``ctas`` CTAs of 256 threads; thread t of CTA b prefetches lines b*256+t, +ctas*256, ... below nlines."""

    def __init__(self, ctas: int) -> None:
        self.ctas = ctas

    @cute.jit
    def __call__(self, base: Int64, nlines: Int32, stream) -> None:
        self.kernel(base, nlines).launch(grid=[self.ctas, 1, 1], block=[THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, base: Int64, nlines: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        for i in cutlass.range(bidx * THREADS + tidx, nlines, self.ctas * THREADS, unroll=1):
            _prefetch_l2(base + Int64(i) * Int64(LINE))


def compile_prefetch(ctas: int, stream):
    """The compiled launcher: fn(Int64(base), Int32(nlines), stream)."""
    return cute.compile(L2PrefetchKernel(ctas), Int64(0), Int32(0), stream)


def q38_preflight():
    """ovlpre hook (GPU 0, before the 4-GPU boot): compile and run the kernel once over a 1 MB buffer."""
    import cuda.bindings.driver as _cuda
    import torch

    s = _cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    buf = torch.zeros(1 << 20, dtype=torch.uint8, device="cuda")
    compile_prefetch(128, s)(Int64(buf.data_ptr()), Int32(buf.numel() // LINE), s)
    torch.cuda.synchronize()
