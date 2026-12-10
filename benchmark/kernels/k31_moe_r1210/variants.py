"""Bench-only scheduler arms for the installed FlashInfer W4A4 MoE core.

Call ``set_variant`` outside compilation, warmup and timing windows. This module
patches two Python globals in one process; concurrent MoE calls are unsupported.
It does not edit FlashInfer, SGLang runtime code, tactic tables, or quantization.
The stock wrappers specialize their compile caches on ``raster_along_m``.
"""

from functools import partial
from importlib import import_module

VARIANTS = ("served", "fc1_m_fast", "both_m_fast")

_originals = None


def set_variant(name: str) -> None:
    """Select one serial benchmark arm, restoring both stock callables first.

    ``fc1_m_fast`` changes only FC1's persistent tile traversal. The original
    unpermuted NVFP4 input is small enough to make L2 reuse plausible at the
    requested shapes. ``both_m_fast`` is a diagnostic: FC2 reads an expanded
    intermediate, so sweeping all M tiles per N tile may increase its traffic.
    ``served`` reinstates the exact callable objects saved on the first call.
    """
    if name not in VARIANTS:
        raise ValueError(f"Unknown MoE variant {name!r}; choose from {VARIANTS}")

    global _originals
    core = import_module("flashinfer.fused_moe.cute_dsl.fused_moe")
    if _originals is None:
        _originals = (
            core.blockscaled_contiguous_gather_grouped_gemm_act_fusion,
            core.blockscaled_contiguous_grouped_gemm_finalize_fusion,
        )

    fc1, fc2 = _originals
    core.blockscaled_contiguous_gather_grouped_gemm_act_fusion = fc1
    core.blockscaled_contiguous_grouped_gemm_finalize_fusion = fc2
    if name in ("fc1_m_fast", "both_m_fast"):
        core.blockscaled_contiguous_gather_grouped_gemm_act_fusion = partial(
            fc1, raster_along_m=True
        )
    if name == "both_m_fast":
        core.blockscaled_contiguous_grouped_gemm_finalize_fusion = partial(
            fc2, raster_along_m=True
        )
