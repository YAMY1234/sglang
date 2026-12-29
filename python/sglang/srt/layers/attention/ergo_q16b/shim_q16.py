"""Paged Ergo prefill. Call initialize() once on the serving device before requests."""
from functools import partial
import math

import torch

from sglang.srt.environ import envs

from .tiles import D, N, PAGE

SO = "startup JIT (Q16)"
ENABLED = False
_fn = None
_LOG2E = math.log2(math.e)
_FP8 = torch.float8_e4m3fn
_BF = torch.bfloat16
DTYPES = {
    "a": (_FP8, _FP8, _FP8),
    "b": (_BF, _BF, _FP8),
    "c": (_BF, _FP8, _FP8),
    "d": (_BF, _BF, _BF),
}


def scales(bmm1_scale, bmm2_scale):
    # BMM1 already includes K descale and layer scaling. The P prescale
    # cancels inside online softmax normalization.
    return bmm1_scale * _LOG2E, bmm1_scale, bmm2_scale


def _args(letter, q, k_pages, v_pages, page_table, cu_seqlens_q, cu_seqlens_k,
          max_seqlen_q, bmm1_scale, bmm2_scale, out):
    from cuda.bindings.driver import CUstream
    import cutlass
    from cutlass.cute.runtime import from_dlpack
    from cutlass.cute.typing import Float32, Int32

    def view(t, align=16):
        fp8 = t.dtype == _FP8
        x = from_dlpack(t.view(torch.int8) if fp8 else t, assumed_align=align)
        x = x.mark_layout_dynamic(leading_dim=t.dim() - 1)
        if fp8:
            x.element_type = cutlass.Float8E4M3FN
        return x

    if (q.dtype, k_pages.dtype, v_pages.dtype) != DTYPES[letter] or out.dtype != _BF:
        raise TypeError(f"{letter} requires {DTYPES[letter]} and BF16 output")
    t, hq, d = q.shape
    hk = k_pages.shape[2]
    if (d != D or hq % hk or k_pages.shape[1:] != (PAGE, hk, D)
            or v_pages.shape != k_pages.shape or out.shape != q.shape
            or not all(x.is_contiguous() for x in (q, k_pages, v_pages, out))):
        raise ValueError("expected packed Q/O and separate contiguous NHD page-64 pools")
    bs = cu_seqlens_q.shape[0] - 1
    shape = (1, t, hk, hq // hk, d)
    problem = (bs, max_seqlen_q, t, 1, hq, hk, d, d)
    return (
        view(q.view(shape)), view(k_pages.unsqueeze(3)), view(v_pages.unsqueeze(3)),
        view(out.view(shape), 32), tuple(map(Int32, problem)),
        view(cu_seqlens_q, 4), view(cu_seqlens_k, 4), None, None,
        *map(Float32, scales(bmm1_scale, bmm2_scale)), None, None, Int32(0), None, None,
        CUstream(torch.cuda.current_stream(q.device).cuda_stream), False, view(page_table, 4),
        None, None, None, None,
    )


class _Compiled:
    def __init__(self, letter, kernel):
        self.letter = letter
        self.kernel = kernel

    def __call__(self, *args):
        self.kernel(*_args(self.letter, *args))
        return args[-1]

    def bind(self, *args):
        """Benchmark only. Keep all tensors and the current stream fixed."""
        return partial(self.kernel, *_args(self.letter, *args))


def compile_variant(letter, *args):
    import cutlass
    import cutlass.cute as cute
    from . import fmha49_q16 as fmha

    print(f"CuTe={cutlass.__file__} kernel={fmha.__file__} "
          f"helpers={fmha.fmha_utils.__file__}", flush=True)
    op = fmha.BlackwellFusedMultiHeadAttentionForward(
        cutlass.Float32, cutlass.Float32, (128, N), D, False,
        fmha.fmha_utils.MaskEnum.WINDOW_MASK_INFERENCE, False, True,
        rescale_threshold=2.0 ** -8, use_tma_store=False, page_size=PAGE,
        merge_softmax_warp_groups=False,
    )
    if letter == "b" and envs.SGLANG_ERGO_P_FMHA_SKIP_PADDING.get():
        op.skip_empty_half = op.skip_padded_warps = op.share_rescale = True
        print("SGLANG_ERGO_P_FMHA_SKIP_PADDING: on", flush=True)
    kernel = cute.compile(op, *_args(letter, *args), options="--opt-level 2")
    return _Compiled(letter, kernel)


def initialize():
    """Compile and launch c before enabling the backend in this GPU worker."""
    global _fn, ENABLED
    if _fn is None:
        q = torch.zeros((257, 16, D), dtype=_BF, device="cuda")
        kv = torch.zeros((2, 6, PAGE, 2, D), dtype=torch.int8, device="cuda").view(_FP8)
        table = torch.arange(6, dtype=torch.int32, device="cuda").view(1, 6)
        cuq = torch.tensor([0, 257], dtype=torch.int32, device="cuda")
        cuk = torch.tensor([0, 321], dtype=torch.int32, device="cuda")
        args = (q, kv[0], kv[1], table, cuq, cuk, 257, 1 / math.sqrt(D),
                1.0, torch.empty_like(q))
        fn = compile_variant("c", *args)
        fn(*args)
        torch.cuda.synchronize()
        _fn = fn
        ENABLED = True
    return _fn


def run(q, k_pages, v_pages, page_table, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
        bmm1_scale, bmm2_scale, out):
    if _fn is None:
        raise RuntimeError("call shim_q16.initialize() before serving")
    return _fn(q, k_pages, v_pages, page_table, cu_seqlens_q, cu_seqlens_k,
               max_seqlen_q, bmm1_scale, bmm2_scale, out)
