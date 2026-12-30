"""Ergo global prefill with BF16 Q, widened K and the original FP8 V pool."""

import torch

from . import kwiden
from .shim_q16 import compile_variant
from .tiles import D, PAGE

_scratch = None
_fmha = None


def initialize(pool_pages, device):
    """Allocate one NHD scratch and warm both kernels on the worker's stream."""
    global _scratch, _fmha
    if _fmha is not None:
        return
    with torch.cuda.device(device):
        _scratch = torch.empty(
            (pool_pages, PAGE, kwiden.KV_HEADS, D), device=device, dtype=torch.bfloat16
        )
        keys = _scratch[:6]
        n = len(keys) * PAGE
        q = torch.zeros((n, 16, D), device=device, dtype=torch.bfloat16)
        fp8 = torch.zeros_like(keys, dtype=torch.int8).view(torch.float8_e4m3fn)
        table = torch.arange(len(keys), device=device, dtype=torch.int32).view(1, -1)
        cu = torch.arange(2, device=device, dtype=torch.int32) * n
        kwiden.widen(fp8, keys, kwiden.page_ids(table, cu[1:], len(keys)))
        args = (q, keys, fp8, table, cu, cu, n, D**-0.5, 1.0, torch.empty_like(q))
        _fmha = compile_variant("b", *args)
        _fmha(*args)


def run(q, k, v, page_table, cu_q, cu_k, max_q, bmm1_scale, bmm2_scale, out, ids):
    kwiden.widen(k, _scratch, ids)
    return _fmha(q, _scratch, v, page_table, cu_q, cu_k, max_q, bmm1_scale, bmm2_scale, out)
