# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""K31_IDXK4 (sglang/kernels/ops/kvcache/k31_idxk4_fmt.py): the MXFP4 index-K cache format word (set the same value on the prefill and the decode servers). Process config, read once at import:
unset / '0' = the FP8 index-K pages (64 x 132 B), '1' = MXFP4 pages (64 x 68 B). Anything else raises. Light module (no triton import):
the pool, host-pool and index_key_cache hunks read it."""
import os

_V = os.environ.get("K31_IDXK4", "0").strip()
if _V not in ("", "0", "1"):
    raise ValueError(f"K31_IDXK4 must be unset, 0 or 1, got {_V!r}")
ENABLED = _V == "1"
KEY_BYTES = 64 if ENABLED else 128  # index-K value bytes a token (128 dims)
ROW_BYTES = 68 if ENABLED else 132  # value + scale bytes a token


def index_row_elems(index_head_dim: int, quant_block_size: int) -> int:
    """uint8 elements of one token's index-K row: MXFP4 = 64 packed e2m1 + 4 ue8m0 (one per 32 dims); FP8 = 128 + 4 B FP32 a block."""
    if ENABLED:
        if index_head_dim != 128:
            raise ValueError(f"K31_IDXK4=1 needs index_head_dim 128, got {index_head_dim}")
        return index_head_dim // 2 + index_head_dim // 32
    return index_head_dim + index_head_dim // quant_block_size * 4


def index_value_bytes(index_head_dim: int) -> int:
    """Key bytes of one token's index-K row (the part before the scales): MXFP4 = 64 packed e2m1; FP8 = index_head_dim."""
    if ENABLED:
        if index_head_dim != 128:
            raise ValueError(f"K31_IDXK4=1 needs index_head_dim 128, got {index_head_dim}")
        return index_head_dim // 2
    return index_head_dim
