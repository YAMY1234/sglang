"""C3: TRT-LLM 12-11's cross-layer L2 weight prefetch (XLAYER_PF, `dep_evl:up_inproj@16:64,cap=18`) at attention-DP decode.

The trunk MoE block ends in the `fin` reduce-scatter (`lamport_rs_inject.RsInject.run_fin`), which forms the next
attention site's norm. While that launch polls its peers, it prefetches into L2 (evict-last) the first 18 MiB of the
next layer's input projection (GDN fused in_proj, or the attention qkv_proj) and the next site's HC up weight: the
two weights the site's up kernel and the input projection stream right after. The key of a layer is its attention
site's HC norm weight, which `run_fin` receives as `norm_weight`. SGLANG_Q38_XLAYER_PF=1; unset, nothing changes.
"""
import logging
import os

logger = logging.getLogger(__name__)
ENABLED = os.environ.get("SGLANG_Q38_XLAYER_PF", "0") == "1"
LO, HI = 16, 64  # verify rows a rank (TRT's auto gate at dp_size > 1)
CAP = 18 << 20  # input projection bytes prefetched a layer (TRT cap=18 MiB)
_SPANS: dict = {}  # attention-site HC norm weight data_ptr -> ((in_proj ptr, bytes), (HC up ptr, bytes))
_logged: set = set()


def _span(t, cap=None):
    """(ptr, bytes) of the contiguous storage of `t` (or `t.t()`), 16-byte aligned, a multiple of 16 bytes."""
    if t is None:
        return None
    v = t if t.is_contiguous() else t.t()
    if not v.is_contiguous() or v.data_ptr() % 16:
        return None
    nb = v.numel() * v.element_size()
    nb = (min(nb, cap) if cap else nb) // 16 * 16
    return (v.data_ptr(), nb) if nb > 0 else None


def register(model) -> None:
    """Resolve every decoder layer's spans once after weight load (host only; no allocation, no launch)."""
    for m in model.modules():
        hc = getattr(m, "attn_hyper_connection", None)
        if hc is None or getattr(hc, "hc_norm", None) is None or not hasattr(hc, "input_mix_weight_up"):
            continue
        la = getattr(m, "linear_attn", None)
        w_in = getattr(la, "_fused_in_proj_weight", None) if la is not None else getattr(getattr(m, "qkv_proj", None), "weight", None)
        sp = (_span(w_in, CAP), _span(hc.input_mix_weight_up.weight))
        if sp[0] is not None and sp[1] is not None:
            _SPANS[hc.hc_norm.weight.data_ptr()] = sp
    mb = sum(a[1] + b[1] for a, b in _SPANS.values()) / max(1, len(_SPANS)) / 1e6
    logger.warning(f"C3_XLPF_REGISTERED layers={len(_SPANS)} avg_mb={mb:.1f} rows={LO}..{HI} cap_mib={CAP >> 20}")


def spans(norm_weight, rows: int):
    """The two prefetch spans for the `fin` launch that forms the site normed by `norm_weight`, or None."""
    if not ENABLED or not LO <= rows <= HI:
        return None
    sp = _SPANS.get(norm_weight.data_ptr())
    if sp is not None and rows not in _logged:
        _logged.add(rows)
        logger.warning(f"C3_XLPF_ENGAGED rows={rows} in_mb={sp[0][1] / 1e6:.1f} up_mb={sp[1][1] / 1e6:.1f}")
    return sp
