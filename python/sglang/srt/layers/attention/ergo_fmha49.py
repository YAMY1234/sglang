"""FP8 paged prefill attention for Ergo global layers: CUTLASS v4.9.0 fmha (page 64, causal, BF16 O, FP8 P with
2^8 prescale), AOT-exported TVM-FFI .so loaded by the image's CuTe DSL runtime.
Switch: SGLANG_ERGO_FMHA49_SO=<.so path> (unset = off); SGLANG_ERGO_FMHA49_FN = exported function name."""
import math
import os

import torch

SO = os.environ.get("SGLANG_ERGO_FMHA49_SO", "")
ENABLED = bool(SO)
PAGE = 64
_LOG2E = math.log2(math.e)
_fn = None


def _kernel():
    global _fn
    if _fn is None:
        import cutlass.cute as cute

        mod = cute.runtime.load_module(SO, enable_tvm_ffi=True)
        _fn = getattr(mod, os.environ.get("SGLANG_ERGO_FMHA49_FN", "ergo_fmha49_p64"))
    return _fn


def run(q, k_pages, v_pages, page_table, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, bmm1_scale, bmm2_scale, out):
    """q [T, Hq, D] FP8; k/v_pages [pages, 64, Hk, D] FP8 (NHD pool, paged_kv_view); page_table [bs, pages] int32
    page ids; cu_seqlens_* int32 [bs+1] (K = cached + new); out [T, Hq, D] BF16, written in place."""
    from cutlass.cute.typing import Float32, Int32

    t, hq, d = q.shape
    hk = k_pages.shape[2]
    k5 = k_pages.unsqueeze(3)
    v5 = v_pages.unsqueeze(3)
    bs = cu_seqlens_q.shape[0] - 1
    _kernel()(
        q.view(1, t, hk, hq // hk, d), k5, v5, out.view(1, t, hk, hq // hk, d),
        (bs, max_seqlen_q, t, 1, hq, hk, d, d), cu_seqlens_q, cu_seqlens_k, None, None,
        Float32(bmm1_scale * _LOG2E), Float32(bmm1_scale), Float32(bmm2_scale), None, None, Int32(0),
        None, None, False, page_table, None, None, None, None,
    )
    return out
