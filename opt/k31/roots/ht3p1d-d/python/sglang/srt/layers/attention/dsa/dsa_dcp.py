from __future__ import annotations

from typing import Optional

import os
import sys

import msgspec
import torch

from sglang.kernels.ops.attention.dsa.transform_index import (
    transform_index_page_table_dcp,
)
from sglang.kernels.ops.attention.fixup_zero_kv import fixup_zero_kv_rows
from sglang.srt.environ import envs

TRTLLM_MAX_BATCH_ROWS = 65535
# FlashInfer carves heads * rows * 256 float2 softmax slots out of the workspace per call;
# the rest is kernel scratch.
_SOFTMAX_BYTES_PER_ROW_HEAD = 256 * 8
_SCRATCH_RESERVE_BYTES = 128 << 20


def trtllm_rows_per_call(*, workspace_bytes: int, heads: int) -> int:
    rows = (workspace_bytes - _SCRATCH_RESERVE_BYTES) // (
        heads * _SOFTMAX_BYTES_PER_ROW_HEAD
    )
    return max(1, min(TRTLLM_MAX_BATCH_ROWS, rows))


class DcpPageTableCache(msgspec.Struct):
    """NOTE(vincentzed): GLM-5.2/5.3 reuse the previous layer's top-k tensor in
    57 of 78 layers; remapping once per fresh top-k cuts 78 launches/step to 21.
    """

    metadata: object = None
    layer_id: int = -1
    topk_indices: Optional[torch.Tensor] = None
    page_table: Optional[torch.Tensor] = None
    counts: Optional[torch.Tensor] = None


def localize_dcp_page_table(
    cache: DcpPageTableCache,
    *,
    metadata: object,
    layer_id: int,
    topk_indices: Optional[torch.Tensor],
    page_table: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    reuse = (
        topk_indices is not None
        and cache.metadata is metadata
        and cache.layer_id == layer_id - 1
        and cache.topk_indices is topk_indices
    )
    if not reuse:
        cache.metadata = metadata
        cache.topk_indices = topk_indices
        cache.page_table, cache.counts = transform_index_page_table_dcp(
            page_table, dcp_size, dcp_rank
        )
    cache.layer_id = layer_id
    return cache.page_table, cache.counts


# SGLANG_K31_DCP_ZERO_IN_COMBINE (wattn P7a, 11-30; the word is read once at import by kernels/ops/attention/dcp_push_combine.py;
# default 0 = off = served). forward_mla arms a deferral right before its DCP decode attention; the DSA backend's DCP branch claims
# it, skips fixup_zero_kv_rows and leaves (counts, cu_seqlens_q) here; forward_mla takes them right after the attention and either
# hands the counts to the count-aware push-combine (v3 / v3g built with K31_ZCOMB) or runs the same fixup on its latent before
# anything reads it (zero_fix_latent). Unarmed (word off, any other caller or backend) the fixup runs below as served.
_ZERO_DEFER = {"armed": False, "pending": None, "fallback_logged": False}


def zero_in_combine_word() -> bool:
    from sglang.kernels.ops.attention import dcp_push_combine as pc

    return pc.ZERO_IN_COMBINE


def zero_defer_arm() -> None:
    if not zero_in_combine_word():
        return
    if _ZERO_DEFER["pending"] is not None:
        raise RuntimeError(
            "SGLANG_K31_DCP_ZERO_IN_COMBINE: a deferred zero-KV-row fixup was never resolved"
        )
    _ZERO_DEFER["armed"] = True


def zero_defer_claim(
    seq_lens: torch.Tensor, rows: int, cu_seqlens_q: torch.Tensor
) -> bool:
    if not _ZERO_DEFER["armed"]:
        return False
    _ZERO_DEFER["armed"] = False
    _ZERO_DEFER["pending"] = (seq_lens[:rows], cu_seqlens_q[: rows + 1])
    return True


def zero_defer_take() -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    pending = _ZERO_DEFER["pending"]
    _ZERO_DEFER["armed"] = False
    _ZERO_DEFER["pending"] = None
    return pending


def zero_fix_latent(
    out: torch.Tensor, lse: torch.Tensor, pending: tuple[torch.Tensor, torch.Tensor]
) -> None:
    """The served fixup (out 0, lse -inf for rows with no local key) on forward_mla's latent [rows (+ DP padding), H, kv_lora]
    and lse, for every path that does not take the counts."""
    counts, cu_seqlens_q = pending
    if not _ZERO_DEFER["fallback_logged"]:
        _ZERO_DEFER["fallback_logged"] = True
        print(
            f"SGLANG_K31_DCP_ZERO_IN_COMBINE FALLBACK fixup before W_UV rows={int(counts.shape[0])} pid={os.getpid()}",
            file=sys.stderr,
            flush=True,
        )
    n = counts.shape[0]
    if n == 0:
        return
    if out.is_contiguous() and lse.is_contiguous():
        fixup_zero_kv_rows(out, lse, counts, cu_seqlens_q, 1)
        return
    # v2 (wattn 12-01): K3.1's sharded DCP (dsa_backend dcp_partial) hands forward_mla views of the kernel's padded heads
    # ([:, :heads], no copy), which the kernel cannot address. The same rule in torch, without a host sync:
    # fixup_zero_kv_rows(..., max_seq_len=1) clears token cu[i] of every sequence i with count <= 0 and cu[i + 1] > cu[i].
    if out.dim() != 3 or lse.dim() != 2 or tuple(out.shape[:2]) != tuple(lse.shape) or out.shape[0] == 0:
        raise RuntimeError(
            "SGLANG_K31_DCP_ZERO_IN_COMBINE: the deferred fixup needs out [rows, heads, dim] and lse [rows, heads]"
        )
    hit = ((counts <= 0) & (cu_seqlens_q[1 : n + 1] > cu_seqlens_q[:n])).to(torch.int32)
    first = cu_seqlens_q[:n].long().clamp(max=out.shape[0] - 1)
    rows = torch.zeros(out.shape[0], dtype=torch.int32, device=out.device)
    rows = rows.scatter_reduce_(0, first, hit, "amax").bool()
    out.masked_fill_(rows[:, None, None], 0)
    lse.masked_fill_(rows[:, None], float("-inf"))


def dcp_trtllm_sparse_attention(
    *,
    query: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    # False also skips the zero-KV-row fixup: every row must own a key.
    need_lse: bool = True,
    # True (SGLANG_K31_DCP_ZERO_IN_COMBINE, armed by forward_mla): skip the zero-KV-row fixup; forward_mla applies the rule later.
    defer_zero_fix: bool = False,
    **attention_kwargs,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    import flashinfer.decode

    rows, _, heads, _ = query.shape
    out_dtype = torch.bfloat16
    if rows == 0:
        return (
            torch.empty(
                (0, 1, heads, attention_kwargs["kv_lora_rank"]),
                dtype=out_dtype,
                device=query.device,
            ),
            torch.empty((0, heads), dtype=torch.float32, device=query.device),
        )
    lse = (
        torch.empty((rows, heads), dtype=torch.float32, device=query.device)
        if need_lse
        else None
    )
    workspace = attention_kwargs["workspace_buffer"]
    step = trtllm_rows_per_call(
        workspace_bytes=workspace.numel() * workspace.element_size(), heads=heads
    )
    if rows > step:
        attention_kwargs["enable_pdl"] = False
    top_k_lens = attention_kwargs.pop("sparse_mla_top_k_lens", None)
    # several calls write their rows of one output instead of being concatenated
    out = (
        torch.empty(
            (rows, 1, heads, attention_kwargs["kv_lora_rank"]),
            dtype=out_dtype,
            device=query.device,
        )
        if rows > step and envs.SGLANG_DSA_DCP_ATTN_INPLACE_OUT.get()
        else None
    )
    outputs = []
    for start in range(0, rows, step):
        end = min(start + step, rows)
        result = flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
            query=query[start:end],
            block_tables=block_tables[start:end],
            seq_lens=seq_lens[start:end],
            return_lse=need_lse,
            lse=lse[start:end] if need_lse else None,
            sparse_mla_top_k_lens=(
                None if top_k_lens is None else top_k_lens[start:end]
            ),
            out=None if out is None else out[start:end],
            **attention_kwargs,
        )
        output = result[0] if need_lse else result
        output = output.view(end - start, heads, -1)
        if need_lse and not defer_zero_fix:
            fixup_zero_kv_rows(
                output,
                lse[start:end],
                seq_lens[start:end],
                cu_seqlens_q[: end - start + 1],
                1,
            )
        outputs.append(output)
    if out is not None:
        return out, lse
    output = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
    return output.view(rows, 1, heads, -1), lse
