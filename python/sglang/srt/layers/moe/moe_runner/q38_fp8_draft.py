"""DMOE1: FP8 D3 for the MTP draft's routed MoE (SGLANG_Q38_DRAFT_FP8_D3=1, default off).

The draft's DeepSeek-FP8 block-scale routed MoE (flashinfer trtllm_fp8_block_scale_routed_moe, deferred finalize) runs
FC1 + activation + FC2 in one persistent CuTe DSL kernel (kernels/ops/moe/q38_fp8_moe.py, a port of D3 to
tcgen05 kind::f8f6f4 with fp32 promotion of the 128 x 128 block scales). Tile-32 routing tables come from the L44
route-only front over the routed ids (packed int32: `packed32`; (ids, fp32 weights): `ids32`). The kernel writes bf16
FC2 rows at the front's permuted positions, so the deferred finalize is unchanged. Numerics are Q2 (draft only, same
FP8 operands; the intermediate is E4M3 with one scale per (token, 64) instead of per (token, 128)).
SGLANG_Q38_DRAFT_FP8_D3_ROWS=lo-hi bounds the rows; SGLANG_Q38_DRAFT_FP8_D3_OPTS: silu=0|1 (which half takes silu),
place=1 (die-place the layer's weights on the first eager call, K39 VMM), spin=N (bounded-spin tries, 0 = unbounded).
q38_ab key: "SGLANG_Q38_DRAFT_FP8_D3": [("sglang.srt.layers.moe.moe_runner.q38_fp8_draft", "ENABLED", _b())].
"""

from __future__ import annotations

import functools
import logging
import os
from types import SimpleNamespace
from typing import Optional

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_Q38_DRAFT_FP8_D3", "0") == "1"
_lo, _hi = os.environ.get("SGLANG_Q38_DRAFT_FP8_D3_ROWS", "1-512").split("-")
MIN_ROWS, MAX_ROWS = int(_lo), int(_hi)
_OPTS = dict(kv.split("=") for kv in os.environ.get("SGLANG_Q38_DRAFT_FP8_D3_OPTS", "").split(",") if kv)
SILU_HALF = int(_OPTS.get("silu", "1"))
PLACE = _OPTS.get("place", "0") == "1"

_S: dict = {}  # ("ok", w13 ptr) -> bool; ("front", rows, nl, mode) -> fn; ("tab", rows, nl, mode) -> buffers
_runner = None


@functools.lru_cache(maxsize=None)
def _log_once(message: str) -> None:
    logger.info(message)


def _check(qi, runner_config, rows: int, top_k: int, x, xs) -> Optional[str]:
    nl = qi.local_num_experts
    if qi.use_mxfp8 or not qi.block_quant or qi.weight_block_k != 128:
        return "not DeepSeek-FP8 128 x 128 block scales"
    if qi.global_num_experts != 512 or top_k != 10 or nl != 128 or qi.local_expert_offset % nl:
        return f"experts {qi.global_num_experts} / top_k {top_k} / local {nl} at {qi.local_expert_offset}"
    if qi.intermediate_size != 640 or runner_config.activation != "silu":
        return f"intermediate {qi.intermediate_size} / activation {runner_config.activation}"
    if any(t is not None for t in (qi.gemm1_alpha, qi.gemm1_beta, qi.gemm1_clamp_limit)):
        return "gemm1 alpha / beta / clamp set"
    if runner_config.routed_scaling_factor not in (None, 1.0):
        return f"routed_scaling_factor {runner_config.routed_scaling_factor}"
    w13, w2 = qi.w13_weight, qi.w2_weight
    if tuple(w13.shape) != (nl, 1280, 2560) or tuple(w2.shape) != (nl, 2560, 640) or w13.dtype != torch.float8_e4m3fn:
        return f"weights {tuple(w13.shape)} / {tuple(w2.shape)} {w13.dtype}"
    s13, s2 = qi.w13_weight_scale_inv, qi.w2_weight_scale_inv
    if tuple(s13.shape) != (nl, 10, 20) or tuple(s2.shape) != (nl, 20, 5) or s13.dtype != torch.float32:
        return f"weight scales {tuple(s13.shape)} / {tuple(s2.shape)} {s13.dtype}"
    if not all(t.is_contiguous() for t in (w13, w2, s13, s2, x)) or tuple(x.shape) != (rows, 2560):
        return "layout"
    if xs.dtype != torch.float32 or xs.shape[0] != 20 or xs.stride(1) != 1:
        return f"activation scales {tuple(xs.shape)} stride {xs.stride()}"
    return None


def _place(qi) -> None:
    """Die-place the local experts' weights and scales in place (experts [0, n/2) on LD 0, the rest on LD 1)."""
    from sglang.srt.layers.moe.moe_runner import k39_die_local as dl

    mod = dl._module()
    for p in (qi.w13_weight, qi.w13_weight_scale_inv, qi.w2_weight, qi.w2_weight_scale_inv):
        t = p.data
        nbytes = t.numel() * t.element_size()
        base, c0, c1, o0, o1, _ = mod.ld_alloc2(nbytes)
        if (o0, o1) != (0, 1):
            raise RuntimeError(f"draft FP8 D3: LD ordinals {o0}/{o1}")
        dst = mod.from_ptr(base, nbytes)
        dst.copy_(t.view(torch.uint8).reshape(-1))
        dl._keep.append((base, dst))
        p.data = dst.view(t.dtype).view(t.shape)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    logger.info("draft FP8 D3: weights die-placed")


def _get_runner(dev):
    global _runner
    if _runner is None:
        from sglang.kernels.ops.moe import q38_fp8_moe as fk

        try:
            from sglang.srt.layers.moe.moe_runner.q38_d3_moe import _die_table

            die = _die_table(dev)
        except Exception as e:  # by CTA parity
            logger.warning("draft FP8 D3: no die table (%s), dies by CTA parity", e)
            die = torch.full((512,), -1, dtype=torch.int32)
        kw = dict(silu_half=SILU_HALF)
        if "spin" in _OPTS:
            kw["spin"] = int(_OPTS["spin"])
        _runner = fk.Fp8Runner(dev, die, n_exp=128, **kw)
        logger.info("draft FP8 D3: runner %s rows %d-%d", _runner.info(), MIN_ROWS, MAX_ROWS)
    return _runner


def _front(rows: int, nl: int, mode: str):
    key = ("front", rows, nl, mode)
    if key in _S:
        return _S[key]
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from sglang.kernels.ops.trtllm_cute.moe_route_front import ROUTE_CLUSTER_WIDE, ROUTE_THREADS, MoeRouteFrontKernel

    fast2 = 1 if rows >= 513 else 0
    cfg = dict(num_rows=rows, k_extent=2560, num_experts=512, top_k=10, num_local=nl, tile=32, a_stride=2560,
               cluster=ROUTE_CLUSTER_WIDE, quant_clusters=3, threads=ROUTE_THREADS, lean=False)
    fn = None
    if MoeRouteFrontKernel.supports(ids_in=True, fast2=fast2, **cfg):
        kern = MoeRouteFrontKernel(use_pdl=True, fast2=fast2, route_only=True, ids_in=True, early=True,
                                   lean_wait=False, **{mode: True}, **cfg)
        z = cutlass.Int64(0)
        fn = cute.compile(kern, z, z, z, z, z, z, z, z, cutlass.Int32(0),
                          cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    else:
        _log_once(f"draft FP8 D3: route front does not take rows={rows} local={nl}")
    _S[key] = fn
    return fn


def _tables(rows: int, nl: int, mode: str, dev):
    key = ("tab", rows, nl, mode)
    if key not in _S:
        rem = rows * 10
        ctas = min(nl, rem) + (rem - min(nl, rem)) // 32
        sizes = [rows * 10, (ctas + 1) * 32, ctas, ctas, 1, 1]
        tab = torch.zeros(sum(sizes) + 64, dtype=torch.int32, device=dev)
        e2p, p2t, cte, ctl, nct, _ = torch.split(tab[: sum(sizes)], sizes)
        md = SimpleNamespace(permuted_idx_to_token_idx=p2t, cta_idx_xy_to_batch_idx=cte, cta_idx_xy_to_mn_limit=ctl,
                             num_non_exiting_ctas=nct)
        tids = torch.zeros((rows, 10), dtype=torch.int32, device=dev)
        tw = torch.zeros((rows, 10), dtype=torch.bfloat16, device=dev)
        _S[key] = (tab, md, e2p, tids, tw, ctas)
    return _S[key]


def maybe_run(routing, a_q, a_sf_t, qi, runner_config, top_k: int):
    """FC1 + act + FC2 for this call, or None (the caller runs FlashInfer). Returns the deferred-finalize triple
    (bf16 FC2 rows at the permuted positions, expert weights, e2p int32 [rows * 10], -1 = not local)."""
    if not ENABLED:
        return None
    rows = a_q.shape[0]
    if not (MIN_ROWS <= rows <= MAX_ROWS):
        return None
    packed = isinstance(routing, torch.Tensor)
    mode = "packed32" if packed else "ids32"
    ids = routing if packed else routing[0]
    if ids.dtype != torch.int32 or tuple(ids.shape) != (rows, 10) or not ids.is_contiguous():
        _log_once(f"draft FP8 D3 not taken: routing ids {ids.dtype} {tuple(ids.shape)}")
        return None
    if not packed and (routing[1].dtype != torch.float32 or not routing[1].is_contiguous()):
        _log_once(f"draft FP8 D3 not taken: routing weights {routing[1].dtype}")
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    wkey = ("ok", qi.w13_weight.data_ptr())
    if wkey not in _S:
        if capturing:
            _log_once("draft FP8 D3 not taken: first call under graph capture")
            return None
        why = _check(qi, runner_config, rows, top_k, a_q, a_sf_t)
        if why is None and PLACE:
            _place(qi)
            wkey = ("ok", qi.w13_weight.data_ptr())
        if why is not None:
            _log_once(f"draft FP8 D3 not taken: {why}")
        _S[wkey] = why is None
    if not _S[wkey]:
        return None
    nl, off = qi.local_num_experts, qi.local_expert_offset
    from sglang.kernels.ops.moe import q38_fp8_moe as fk

    if capturing and (("front", rows, nl, mode) not in _S or ("tab", rows, nl, mode) not in _S or _runner is None
                      or _runner.compiled is None
                      or (qi.w13_weight.data_ptr(), qi.w2_weight.data_ptr()) not in _runner.tmaps):
        _log_once(f"draft FP8 D3 not taken: rows={rows} not built before graph capture")
        return None
    fn = _front(rows, nl, mode)
    if fn is None:
        return None
    tab, md, e2p, tids, tw, ctas = _tables(rows, nl, mode, a_q.device)
    if ctas > fk.NVMAX:
        _log_once(f"draft FP8 D3 not taken: {ctas} tiles > {fk.NVMAX}")
        return None
    import cuda.bindings.driver as cuda
    import cutlass

    z = cutlass.Int64(0)
    # packed32: ids out to tids, bf16 weights to tw; ids32: the caller's fp32 weights in (ids_ptr), bf16 copy to tw
    wi = tids if packed else routing[1]
    fn(cutlass.Int64(ids.data_ptr()), z, z, z, z, cutlass.Int64(wi.data_ptr()), cutlass.Int64(tw.data_ptr()),
       cutlass.Int64(tab.data_ptr()), cutlass.Int32(off), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    r = _get_runner(a_q.device)
    g2 = r(qi.w13_weight, qi.w13_weight_scale_inv, qi.w2_weight, qi.w2_weight_scale_inv, a_q, a_sf_t, md)
    _log_once(f"draft FP8 D3 engaged: rows={rows} local={nl} routing={mode} silu_half={SILU_HALF} place={PLACE}")
    # finalize weights: FlashInfer returns bf16 for packed routing and the caller's weights for (ids, weights)
    return g2, (tw if packed else routing[1]), e2p
