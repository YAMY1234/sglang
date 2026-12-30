"""GLM decode-only projection setup and shape dispatch."""

from collections import Counter

import torch

from .kernels.tactics import MAX_M, SHAPES
from .weights import prepare_weight


def projections(value):
    names = tuple(dict.fromkeys(s.strip() for s in value.split(",") if s.strip()))
    unknown = set(names).difference(SHAPES)
    if unknown:
        raise ValueError(f"Unknown SGLANG_GLM_FP8_ATTN_PROJ entries: {sorted(unknown)}")
    return names


def project(layer, x, *, partials=False, out=None):
    """Split large decode-worker extends along M. No BF16 weight is needed."""
    from .kernels.fp8_low_m_gemm import run_low_m_gemm

    w, scale = layer.weight, layer.glm_fp8_scale
    n = w.shape[0]
    rows = x.reshape(-1, x.shape[-1])
    m = rows.shape[0]
    if partials:
        if x.dtype != torch.bfloat16 or not 1 <= m <= MAX_M:
            return None
        return run_low_m_gemm(rows.contiguous(), w, scale, partials=True)

    result = out if out is not None else x.new_empty((*x.shape[:-1], n))
    if m == 0:
        return result
    rows = rows.to(torch.bfloat16).contiguous()
    dst = result.view(m, n) if result.is_contiguous() and result.dtype == torch.bfloat16 else None
    for start in range(0, m, MAX_M):
        tile = slice(start, start + MAX_M)
        y = run_low_m_gemm(rows[tile], w, scale, out=None if dst is None else dst[tile])
        if dst is None:
            result.view(m, n)[tile].copy_(y)
    return result


_counts = Counter()
_before = _after = 0
_loaded = set()


def install(model, value, *, draft, with_draft, logger):
    """Called after the GLM loader has joined its weight-loading futures."""
    from sglang.srt.layers.quantization.unquant import (
        GlmFp8ProjectionMethod,
        UnquantizedLinearMethod,
    )

    from .kernels.fp8_low_m_gemm import cutover, precompile

    global _before, _after
    names = projections(value)
    if not names:
        return
    for name in names:
        precompile(*SHAPES[name], partials=name == "o_proj")
    layers = [model.decoder] if draft else model.layers[model.start_layer : model.end_layer]
    for block in layers:
        for name in names:
            layer = block.self_attn.get_submodule(name)
            if isinstance(layer.quant_method, GlmFp8ProjectionMethod):
                continue
            if (type(layer.quant_method) is not UnquantizedLinearMethod
                    or layer.bias is not None or tuple(layer.weight.shape) != SHAPES[name]):
                raise ValueError(f"GLM FP8 requires bias-free attention TP1 {name} {SHAPES[name]}")
            before = layer.weight.nbytes
            prepare_weight(layer)
            layer.quant_method = GlmFp8ProjectionMethod(name)
            _counts[name] += 1
            _before += before
            _after += layer.weight.nbytes + layer.glm_fp8_scale.nbytes

    if draft in _loaded:
        return
    _loaded.add(draft)
    if False not in _loaded or (with_draft and True not in _loaded):
        return
    ranges = []
    for name in names:
        limit = cutover(*SHAPES[name])
        ranges.append(f"{name} x{_counts[name]} low=1..{limit} mid={limit+1}..{MAX_M}")
    logger.info(
        "GLM FP8 decode rank=%d %s modules=%d bytes=%d->%d M>%d=chunked MXFP8",
        torch.distributed.get_rank(), ", ".join(ranges), sum(_counts.values()),
        _before, _after, MAX_M,
    )
