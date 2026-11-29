"""Row format of the DSA indexer key cache.

FP8 (default): per token, ``index_head_dim`` e4m3 bytes, then one FP32 scale per
``quant_block_size`` elements (128 + 4 = 132 bytes for index_head_dim 128).
MXFP4 (SGLANG_K31_IDX_MXFP4=1): per token, ``index_head_dim // 2`` bytes of packed
e2m1 codes, then one ue8m0 scale byte per 32 elements (64 + 4 = 68 bytes).

Every site that sizes, views or moves index-K rows reads the two byte counts from
here (through the pool attributes ``index_k_value_bytes`` / ``index_k_scale_bytes``),
so the default stays byte-for-byte the FP8 layout.
"""

from typing import Tuple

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
