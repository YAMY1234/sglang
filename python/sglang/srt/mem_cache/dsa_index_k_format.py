"""Row format of the DSA indexer key cache.

FP8 (default): per token, ``index_head_dim`` e4m3 bytes, then one FP32 scale per
``quant_block_size`` elements (128 + 4 = 132 bytes for index_head_dim 128).
MXFP4 (SGLANG_K31_IDX_MXFP4=1): per token, ``index_head_dim // 2`` bytes of packed
e2m1 codes, then one ue8m0 scale byte per 32 elements (64 + 4 = 68 bytes).

Every site that sizes, views or moves index-K rows reads the two byte counts from
here (through the pool attributes ``index_k_value_bytes`` / ``index_k_scale_bytes``),
so the default stays byte-for-byte the FP8 layout.
"""

import logging
from typing import List, Tuple

logger = logging.getLogger(__name__)

FP8 = "fp8"
MXFP4 = "mxfp4"
MXFP4_BLOCK = 32


def index_k_format() -> str:
    from sglang.srt.environ import envs

    return MXFP4 if envs.SGLANG_K31_IDX_MXFP4.get() else FP8


def index_k_token_bytes(
    index_head_dim: int, quant_block_size: int, fmt: str = FP8
) -> Tuple[int, int]:
    """(value bytes, scale bytes) of one token's index-K row."""
    if fmt == FP8:
        return index_head_dim, index_head_dim // quant_block_size * 4
    if fmt == MXFP4:
        if index_head_dim % (2 * MXFP4_BLOCK) != 0:
            raise ValueError(
                f"MXFP4 index keys need index_head_dim % {2 * MXFP4_BLOCK} == 0, "
                f"got {index_head_dim}"
            )
        return index_head_dim // 2, index_head_dim // MXFP4_BLOCK
    raise ValueError(f"unknown index-K format {fmt!r}")


# Startup decline matrix for SGLANG_K31_IDX_MXFP4=1. Every row names a path that has no
# MXFP4 form; the pool build and the indexer layers call require_mxfp4() so a server that
# would reach one of them fails at startup, not mid-serve. The run-time refusals in the
# store / gather / logits paths stay as backstops.
MXFP4_CAPABILITY = (10, 7)  # validated on sm_107a only; others decline
MXFP4_DEEP_GEMM_FNS = ("fp8_fp4_mqa_logits", "fp8_fp4_paged_mqa_logits")
_MXFP4_ENGAGED_LOGGED = set()


def mxfp4_declines(**facts) -> List[str]:
    """Reasons the MXFP4 index-K format cannot serve, for the facts given (a fact
    that is not passed is not checked)."""
    r = []
    f = facts.get
    if "platform" in facts and f("platform") != "cuda":
        r.append(f"needs CUDA (platform {f('platform')})")
    if "capability" in facts and tuple(f("capability")) != MXFP4_CAPABILITY:
        cap = ".".join(str(x) for x in f("capability"))
        r.append(f"verified on compute capability 10.7 only (device {cap})")
    if "triton" in facts and not f("triton"):
        r.append("needs triton (the MXFP4 store / gather kernels)")
    if f("deep_gemm_missing"):
        r.append("DeepGEMM lacks " + ", ".join(f("deep_gemm_missing")))
    if "index_head_dim" in facts and f("index_head_dim") != 128:
        r.append(f"needs index_head_dim 128 (got {f('index_head_dim')})")
    if "index_kpool" in facts and f("index_kpool") != 1:
        r.append(f"needs index kpool 1 (got {f('index_kpool')})")
    if f("index_kpool_compress"):
        r.append("no compressed index-K layout for MXFP4")
    if f("dcp_sharded_prefill"):
        r.append(
            "DCP-sharded index-K on a server that runs prefill (no MXFP4 DCP gather; "
            "PD decode servers only)"
        )
    if "skip_rope" in facts and not f("skip_rope"):
        r.append("needs the no-RoPE indexer (index_rope_dim 0)")
    if "bf16_head_gate" in facts and not f("bf16_head_gate"):
        r.append("needs the BF16 head-gate indexer (index_apply_hadamard False)")
    if "n_heads" in facts and f("n_heads") != 32:
        r.append(f"needs 32 index heads (got {f('n_heads')})")
    if f("aiter_paged"):
        r.append("no aiter paged MXFP4 scorer")
    if f("cutedsl_paged"):
        r.append("no CuTe DSL paged MXFP4 scorer (dsa_paged_mqa_logits_backend)")
    if f("oneblock_paged"):
        r.append("no 1-block paged MXFP4 scorer (SGLANG_K31_DSA_PAGED_MQA_ONEBLOCK)")
    return r


def mxfp4_platform_facts(device=None) -> dict:
    """Platform facts for mxfp4_declines(), read from this process."""
    from sglang.srt.utils import is_cuda, is_hip, is_npu, is_xpu

    if is_cuda():
        plat = "cuda"
    elif is_hip():
        plat = "hip"
    elif is_xpu():
        plat = "xpu"
    elif is_npu():
        plat = "npu"
    else:
        plat = "other"
    facts = {"platform": plat}
    if plat == "cuda":
        import torch

        facts["capability"] = tuple(torch.cuda.get_device_capability(device))
    try:
        import triton  # noqa: F401

        facts["triton"] = True
    except Exception:
        facts["triton"] = False
    try:
        import deep_gemm

        facts["deep_gemm_missing"] = [
            n for n in MXFP4_DEEP_GEMM_FNS if not hasattr(deep_gemm, n)
        ]
    except Exception:
        facts["deep_gemm_missing"] = list(MXFP4_DEEP_GEMM_FNS)
    return facts


def require_mxfp4(site: str, **facts) -> None:
    """Raise ValueError naming every decline reason; else log one ENGAGED line per site."""
    reasons = mxfp4_declines(**facts)
    if reasons:
        raise ValueError(
            f"SGLANG_K31_IDX_MXFP4=1 DECLINED at {site}: " + "; ".join(reasons)
        )
    if site not in _MXFP4_ENGAGED_LOGGED:
        _MXFP4_ENGAGED_LOGGED.add(site)
        cap = facts.get("capability")
        logger.info(
            "K31 IDX_MXFP4 ENGAGED site=%s cc=%s",
            site,
            ".".join(str(x) for x in cap) if cap else "-",
        )
