# Generated from served63be424223 causal_conv1d_triton.py; only token-load batch unroll differs.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2024, Tri Dao.
# Adapted from https://github.com/Dao-AILab/causal-conv1d/blob/main/causal_conv1d/causal_conv1d_interface.py
# and https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/mamba/ops/causal_conv1d.py

from typing import List, Optional, Union

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.srt.environ import envs

PAD_SLOT_ID = -1


@triton.jit
def _silu_ex2ftz(acc):
    # x / (1 + exp(-x)) with ex2.approx.ftz: drops the subnormal fix-up of ex2.approx,
    # bit-identical for every fp32 x (2^32 sweep); the -log2e multiply and div.full stay.
    e = tl.inline_asm_elementwise(
        "ex2.approx.ftz.f32 $0, $1;",
        "=f,f",
        [acc * -1.4426950408889634],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    return acc / (1 + e)


# Tokens per program of _causal_conv1d_fwd_kernel; a block_table enumerates
# (sequence, chunk) pairs in these units.
CAUSAL_CONV1D_FWD_BLOCK_M = 8


@triton.jit()
def conv_roll8(  # continuous batching
    # Pointers to matrices
    x_ptr,  # (dim, cu_seqlen) holding `batch` of actual sequences + padded sequences
    w_ptr,  # (dim, width)
    bias_ptr,
    initial_states_ptr,  # conv_states_ptr
    cache_indices_ptr,  # conv_state_indices_ptr
    has_initial_states_ptr,
    query_start_loc_ptr,
    o_ptr,  # (dim, seqlen) - actually pointing to x_ptr
    block_table_ptr,  # (num_blocks, 2) int32 (seq, chunk) rows; USE_BLOCK_TABLE only
    # Matrix dimensions
    dim: tl.constexpr,
    total_tokens: tl.int32,  # cu_seqlen
    num_cache_lines: tl.constexpr,  # added to support vLLM larger cache lines
    # Strides
    stride_x_seq: tl.constexpr,  # stride to get to next sequence,
    stride_x_dim: tl.constexpr,  # stride to get to next feature-value,
    stride_x_token: tl.constexpr,  # stride to get to next token (same feature-index, same sequence-index)
    stride_w_dim: tl.constexpr,  # stride to get to next dim-axis value
    stride_w_width: tl.constexpr,  # stride to get to next width-axis value
    stride_istate_seq: tl.constexpr,
    stride_istate_dim: tl.constexpr,
    stride_istate_token: tl.constexpr,
    stride_o_seq: tl.constexpr,
    stride_o_dim: tl.constexpr,
    stride_o_token: tl.constexpr,
    # others
    pad_slot_id: tl.constexpr,
    # Meta-parameters
    HAS_BIAS: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    HAS_INITIAL_STATES: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    USE_PAD_SLOT: tl.constexpr,
    NP2_STATELEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_BLOCK_TABLE: tl.constexpr = False,
    OUTPUT_SPLIT_SIZE: tl.constexpr = 0,
    UNROLL4: tl.constexpr = False,
):
    conv_states_ptr = initial_states_ptr
    conv_state_indices_ptr = cache_indices_ptr
    stride_conv_state_seq = stride_istate_seq
    stride_conv_state_dim = stride_istate_dim
    stride_conv_state_tok = stride_istate_token
    state_len = (
        KERNEL_WIDTH - 1
    )  # can be passed via argument if it's not the same as this value

    # one program handles one chunk in a single sequence
    # rather than mixing sequences - to make updating initial_states across sequences efficiently

    if USE_BLOCK_TABLE:
        # CUDA-graph safe launch: the grid is a fixed upper bound on the
        # (sequence, BLOCK_M-chunk) pairs of a token bucket and each program
        # reads its pair from the table; padded rows carry pad_slot_id.
        idx_block = tl.program_id(0)
        idx_seq = tl.load(block_table_ptr + idx_block * 2)
        chunk_offset = tl.load(block_table_ptr + idx_block * 2 + 1)
    else:
        # single-sequence id
        idx_seq = tl.program_id(0)
        chunk_offset = tl.program_id(1)

    # BLOCK_N elements along the feature-dimension (channel)
    idx_feats = tl.program_id(2) * BLOCK_N + tl.arange(0, BLOCK_N)

    if idx_seq == pad_slot_id:
        return

    sequence_start_index = tl.load(query_start_loc_ptr + idx_seq)
    sequence_end_index = tl.load(query_start_loc_ptr + idx_seq + 1)
    # find the actual sequence length
    seqlen = sequence_end_index - sequence_start_index

    token_offset = BLOCK_M * chunk_offset
    segment_len = min(BLOCK_M, seqlen - token_offset)

    if segment_len <= 0:
        return

    # base of the sequence
    x_base = (
        x_ptr
        + sequence_start_index.to(tl.int64) * stride_x_token
        + idx_feats * stride_x_dim
    )  # [BLOCK_N,]

    if IS_CONTINUOUS_BATCHING:
        # cache_idx
        conv_state_batch_coord = tl.load(conv_state_indices_ptr + idx_seq).to(tl.int64)
    else:
        # cache_idx
        conv_state_batch_coord = idx_seq
    if USE_PAD_SLOT:  # noqa
        if conv_state_batch_coord == pad_slot_id:
            # not processing as this is not the actual sequence
            return
    conv_states_base = (
        conv_states_ptr
        + (conv_state_batch_coord * stride_conv_state_seq)
        + (idx_feats * stride_conv_state_dim)
    )  # [BLOCK_N,]

    w_base = w_ptr + (idx_feats * stride_w_dim)  # [BLOCK_N,]

    # Does 2 things:
    # 1. READ prior-block init-state data - [done by every Triton programs]
    # 2. update conv_state with new data [only by the Triton program handles chunk_offset=0]
    if chunk_offset == 0:
        # read from conv_states
        load_init_state = False
        if HAS_INITIAL_STATES:  # the new HAS_INITIAL_STATES
            load_init_state = tl.load(has_initial_states_ptr + idx_seq).to(tl.int1)
        if load_init_state:
            # load from conv_states. Cast to x's dtype so col* keep a single
            # dtype across the whole kernel: when x is fp16 but the conv-state
            # cache is bf16 (e.g. MiniCPM-V GDN prefill), the chunk_offset==0
            # branch would otherwise produce bf16 cols while the chunk_offset>0
            # else branch (and the sliding-window reassignment) produce fp16,
            # which trips Triton's if/else phi type check on col0.
            x_elem_ty = x_ptr.dtype.element_ty
            prior_tokens = conv_states_base + (state_len - 1) * stride_conv_state_tok
            mask_w = idx_feats < dim
            if KERNEL_WIDTH == 2:
                conv_states_ptrs = prior_tokens  # [BLOCK_N]
                col0 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
            if KERNEL_WIDTH == 3:
                conv_states_ptrs = prior_tokens  # [BLOCK_N]
                col1 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 1 * stride_conv_state_tok  # [BLOCK_N]
                col0 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
            if KERNEL_WIDTH == 4:
                conv_states_ptrs = prior_tokens  # [BLOCK_N]
                col2 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 1 * stride_conv_state_tok  # [BLOCK_N]
                col1 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 2 * stride_conv_state_tok  # [BLOCK_N]
                col0 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
            if KERNEL_WIDTH == 5:
                conv_states_ptrs = prior_tokens  # [BLOCK_N]
                col3 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 1 * stride_conv_state_tok  # [BLOCK_N]
                col2 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 2 * stride_conv_state_tok  # [BLOCK_N]
                col1 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 3 * stride_conv_state_tok  # [BLOCK_N]
                col0 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
        else:
            # prior-tokens are zeros (same x dtype as every other col* source)
            if KERNEL_WIDTH >= 2:  # STRATEGY1
                # first chunk and does not have prior-token, so just set to 0
                col0 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
            if KERNEL_WIDTH >= 3:  # STRATEGY1
                col1 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
            if KERNEL_WIDTH >= 4:  # STRATEGY1
                col2 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
            if KERNEL_WIDTH >= 5:  # STRATEGY1
                col3 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)

        # STEP 2:
        # here prepare data for updating conv_state
        if (
            state_len <= seqlen
        ):  # SMALL_CACHE=True (only move part of 'x' into conv_state cache)
            # just read from 'x'
            # copy 'x' data to conv_state
            # load only 'x' data (and set 0 before 'x' if seqlen < state_len)
            idx_tokens_last = (seqlen - state_len) + tl.arange(
                0, NP2_STATELEN
            )  # [BLOCK_M]
            x_ptrs = (
                x_ptr
                + (
                    (sequence_start_index + idx_tokens_last).to(tl.int64)
                    * stride_x_token
                )[:, None]
                + (idx_feats * stride_x_dim)[None, :]
            )  # [BLOCK_M,BLOCK_N,]
            mask_x = (
                (idx_tokens_last >= 0)[:, None]
                & (idx_tokens_last < seqlen)[:, None]
                & (idx_feats < dim)[None, :]
            )  # token-index  # token-index  # feature-index
            loaded_x = tl.load(x_ptrs, mask_x, 0.0)
            new_conv_state = tl.load(x_ptrs, mask_x, 0.0)
            idx_tokens_conv = tl.arange(0, NP2_STATELEN)  # [BLOCK_M]
            conv_states_ptrs_target = (
                conv_states_base[None, :]
                + (idx_tokens_conv * stride_conv_state_tok)[:, None]
            )

            mask = (idx_tokens_conv < state_len)[:, None] & (idx_feats < dim)[None, :]
            tl.debug_barrier()  #  NOTE: use this due to bug in Triton compiler
            tl.store(conv_states_ptrs_target, new_conv_state, mask)

        else:
            if load_init_state:
                # update conv_state by shifting left, i.e. take last few cols from conv_state + cols from 'x'
                idx_tokens_conv = tl.arange(0, NP2_STATELEN)  # [BLOCK_M]

                conv_states_ptrs_source = (
                    conv_states_ptr
                    + (conv_state_batch_coord * stride_conv_state_seq)
                    + (idx_feats * stride_conv_state_dim)[None, :]
                    + ((idx_tokens_conv + seqlen) * stride_conv_state_tok)[:, None]
                )  # [BLOCK_M, BLOCK_N]
                mask = (
                    (conv_state_batch_coord < num_cache_lines)
                    & ((idx_tokens_conv + seqlen) < state_len)[:, None]
                    & (idx_feats < dim)[None, :]
                )
                conv_state = tl.load(conv_states_ptrs_source, mask, other=0.0)

                VAL = state_len - seqlen

                x_ptrs = (
                    x_base[None, :]
                    + ((idx_tokens_conv - VAL) * stride_x_token)[:, None]
                )  # [BLOCK_M, BLOCK_N]

                mask_x = (
                    (idx_tokens_conv - VAL >= 0)[:, None]
                    & (idx_tokens_conv - VAL < seqlen)[:, None]
                    & (idx_feats < dim)[None, :]
                )  # token-index  # token-index  # feature-index
                loaded_x = tl.load(x_ptrs, mask_x, 0.0)

                tl.debug_barrier()  # need this due to the bug in tl.where not enforcing this when data is the result of another tl.load
                new_conv_state = tl.where(
                    mask, conv_state, loaded_x
                )  # BUG in 'tl.where'  which requires a barrier before this
                conv_states_ptrs_target = (
                    conv_states_base
                    + (idx_tokens_conv * stride_conv_state_tok)[:, None]
                )  # [BLOCK_M, BLOCK_N]
                mask = (idx_tokens_conv < state_len)[:, None] & (idx_feats < dim)[
                    None, :
                ]
                tl.store(conv_states_ptrs_target, new_conv_state, mask)
            else:  # load_init_state == False
                # update conv_state by shifting left, BUT
                # set cols prior to 'x' as zeros + cols from 'x'
                idx_tokens_conv = tl.arange(0, NP2_STATELEN)  # [BLOCK_M]

                VAL = state_len - seqlen

                x_ptrs = (
                    x_base[None, :]
                    + ((idx_tokens_conv - VAL) * stride_x_token)[:, None]
                )  # [BLOCK_M, BLOCK_N]

                mask_x = (
                    (idx_tokens_conv - VAL >= 0)[:, None]
                    & (idx_tokens_conv - VAL < seqlen)[:, None]
                    & (idx_feats < dim)[None, :]
                )  # token-index  # token-index  # feature-index
                new_conv_state = tl.load(x_ptrs, mask_x, 0.0)

                conv_states_ptrs_target = (
                    conv_states_base
                    + (idx_tokens_conv * stride_conv_state_tok)[:, None]
                )  # [BLOCK_M, BLOCK_N]
                mask = (idx_tokens_conv < state_len)[:, None] & (idx_feats < dim)[
                    None, :
                ]
                tl.store(conv_states_ptrs_target, new_conv_state, mask)

    else:  # chunk_offset > 0
        # read prior-token data from `x`
        load_init_state = True
        prior_tokens = x_base + (token_offset - 1).to(tl.int64) * stride_x_token
        mask_w = idx_feats < dim
        if KERNEL_WIDTH == 2:
            conv_states_ptrs = prior_tokens  # [BLOCK_N]
            col0 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
        if KERNEL_WIDTH == 3:
            conv_states_ptrs = prior_tokens  # [BLOCK_N]
            col1 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 1 * stride_x_token  # [BLOCK_N]
            col0 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
        if KERNEL_WIDTH == 4:
            conv_states_ptrs = prior_tokens  # [BLOCK_N]
            col2 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 1 * stride_x_token  # [BLOCK_N]
            col1 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 2 * stride_x_token  # [BLOCK_N]
            col0 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
        if KERNEL_WIDTH == 5:
            # ruff: noqa: F841
            conv_states_ptrs = prior_tokens  # [BLOCK_N]
            col3 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 1 * stride_x_token  # [BLOCK_N]
            col2 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 2 * stride_x_token  # [BLOCK_N]
            col1 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 3 * stride_x_token  # [BLOCK_N]
            col0 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")

    if HAS_BIAS:
        bias = bias_ptr + idx_feats
        mask_bias = idx_feats < dim
        acc_preload = tl.load(bias, mask=mask_bias, other=0.0).to(
            tl.float32
        )  # [BLOCK_N]
    else:
        acc_preload = tl.zeros((BLOCK_N,), dtype=tl.float32)

    x_base_1d = x_base + token_offset.to(tl.int64) * stride_x_token  # starting of chunk

    # PRE-LOAD WEIGHTS
    mask_w = idx_feats < dim
    if KERNEL_WIDTH >= 2:
        w_ptrs = w_base + (0 * stride_w_width)  # [BLOCK_N] tensor
        w_col0 = tl.load(w_ptrs, mask_w, other=0.0)
        w_ptrs = w_base + (1 * stride_w_width)  # [BLOCK_N] tensor
        w_col1 = tl.load(w_ptrs, mask_w, other=0.0)
    if KERNEL_WIDTH >= 3:
        w_ptrs = w_base + (2 * stride_w_width)  # [BLOCK_N] tensor
        w_col2 = tl.load(w_ptrs, mask_w, other=0.0)
    if KERNEL_WIDTH >= 4:
        w_ptrs = w_base + (3 * stride_w_width)  # [BLOCK_N] tensor
        w_col3 = tl.load(w_ptrs, mask_w, other=0.0)
    mask_x_1d = idx_feats < dim
    if UNROLL4 and KERNEL_WIDTH == 4:
        # Four tokens per iteration with their loads issued together; each output
        # still adds the same four bf16 products in tap order (bitwise equal).
        if OUTPUT_SPLIT_SIZE:
            o_base = (
                o_ptr
                + (idx_feats // OUTPUT_SPLIT_SIZE).to(tl.int64)
                * total_tokens
                * OUTPUT_SPLIT_SIZE
                + idx_feats % OUTPUT_SPLIT_SIZE
            )
            stride_o_tok_eff = OUTPUT_SPLIT_SIZE
        else:
            o_base = o_ptr + idx_feats * stride_o_dim
            stride_o_tok_eff = stride_o_token
        out_start = (sequence_start_index + token_offset).to(tl.int64)

        for idx_token in range(0, segment_len, 8):
            m0 = mask_x_1d & (idx_token + 0 < segment_len)
            x0 = tl.load(x_base_1d + (idx_token + 0) * stride_x_token, mask=m0, other=0.0)
            m1 = mask_x_1d & (idx_token + 1 < segment_len)
            x1 = tl.load(x_base_1d + (idx_token + 1) * stride_x_token, mask=m1, other=0.0)
            m2 = mask_x_1d & (idx_token + 2 < segment_len)
            x2 = tl.load(x_base_1d + (idx_token + 2) * stride_x_token, mask=m2, other=0.0)
            m3 = mask_x_1d & (idx_token + 3 < segment_len)
            x3 = tl.load(x_base_1d + (idx_token + 3) * stride_x_token, mask=m3, other=0.0)
            m4 = mask_x_1d & (idx_token + 4 < segment_len)
            x4 = tl.load(x_base_1d + (idx_token + 4) * stride_x_token, mask=m4, other=0.0)
            m5 = mask_x_1d & (idx_token + 5 < segment_len)
            x5 = tl.load(x_base_1d + (idx_token + 5) * stride_x_token, mask=m5, other=0.0)
            m6 = mask_x_1d & (idx_token + 6 < segment_len)
            x6 = tl.load(x_base_1d + (idx_token + 6) * stride_x_token, mask=m6, other=0.0)
            m7 = mask_x_1d & (idx_token + 7 < segment_len)
            x7 = tl.load(x_base_1d + (idx_token + 7) * stride_x_token, mask=m7, other=0.0)
            o_ptrs_1d = o_base + (out_start + idx_token) * stride_o_tok_eff
            acc = acc_preload
            acc += col0 * w_col0
            acc += col1 * w_col1
            acc += col2 * w_col2
            acc += x0 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 0 * stride_o_tok_eff, acc, mask=m0)
            acc = acc_preload
            acc += col1 * w_col0
            acc += col2 * w_col1
            acc += x0 * w_col2
            acc += x1 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 1 * stride_o_tok_eff, acc, mask=m1)
            acc = acc_preload
            acc += col2 * w_col0
            acc += x0 * w_col1
            acc += x1 * w_col2
            acc += x2 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 2 * stride_o_tok_eff, acc, mask=m2)
            acc = acc_preload
            acc += x0 * w_col0
            acc += x1 * w_col1
            acc += x2 * w_col2
            acc += x3 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 3 * stride_o_tok_eff, acc, mask=m3)
            acc = acc_preload
            acc += x1 * w_col0
            acc += x2 * w_col1
            acc += x3 * w_col2
            acc += x4 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 4 * stride_o_tok_eff, acc, mask=m4)
            acc = acc_preload
            acc += x2 * w_col0
            acc += x3 * w_col1
            acc += x4 * w_col2
            acc += x5 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 5 * stride_o_tok_eff, acc, mask=m5)
            acc = acc_preload
            acc += x3 * w_col0
            acc += x4 * w_col1
            acc += x5 * w_col2
            acc += x6 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 6 * stride_o_tok_eff, acc, mask=m6)
            acc = acc_preload
            acc += x4 * w_col0
            acc += x5 * w_col1
            acc += x6 * w_col2
            acc += x7 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 7 * stride_o_tok_eff, acc, mask=m7)
            col0 = x5
            col1 = x6
            col2 = x7
        return
    for idx_token in range(segment_len):
        acc = acc_preload

        matrix_w = w_col0
        matrix_x = col0
        for j in tl.static_range(KERNEL_WIDTH):
            if KERNEL_WIDTH == 2:
                if j == 1:  # KERNEL_WIDTH-1:
                    matrix_w = w_col1
                    x_ptrs_1d = x_base_1d + idx_token * stride_x_token  # [BLOCK_N]
                    matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)
            elif KERNEL_WIDTH == 3:
                if j == 1:
                    matrix_w = w_col1
                    matrix_x = col1
                elif j == 2:
                    matrix_w = w_col2
                    x_ptrs_1d = x_base_1d + idx_token * stride_x_token  # [BLOCK_N]
                    matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)
            elif KERNEL_WIDTH == 4:
                if j == 1:
                    matrix_w = w_col1
                    matrix_x = col1
                elif j == 2:
                    matrix_w = w_col2
                    matrix_x = col2
                elif j == 3:
                    matrix_w = w_col3
                    x_ptrs_1d = x_base_1d + idx_token * stride_x_token  # [BLOCK_N]
                    matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)

            acc += matrix_x * matrix_w  # [BLOCK_N]

        if KERNEL_WIDTH == 2:
            col0 = matrix_x
        elif KERNEL_WIDTH == 3:
            col0 = col1
            col1 = matrix_x
        elif KERNEL_WIDTH == 4:
            col0 = col1
            col1 = col2
            col2 = matrix_x

        if SILU_ACTIVATION:
            acc = _silu_ex2ftz(acc)
        mask_1d = (idx_token < segment_len) & (
            idx_feats < dim
        )  # token-index  # feature-index
        output_token = (sequence_start_index + token_offset + idx_token).to(tl.int64)
        if OUTPUT_SPLIT_SIZE:
            # Store each channel group as a contiguous [tokens, channels] plane.
            # KDA can consume Q/K/V directly without three materialization copies.
            o_ptrs = (
                o_ptr
                + (idx_feats // OUTPUT_SPLIT_SIZE).to(tl.int64)
                * total_tokens
                * OUTPUT_SPLIT_SIZE
                + output_token * OUTPUT_SPLIT_SIZE
                + idx_feats % OUTPUT_SPLIT_SIZE
            )
        else:
            o_ptrs = o_ptr + output_token * stride_o_token + idx_feats * stride_o_dim

        tl.store(o_ptrs, acc, mask=mask_1d)



@triton.jit()
def conv_roll16(  # continuous batching
    # Pointers to matrices
    x_ptr,  # (dim, cu_seqlen) holding `batch` of actual sequences + padded sequences
    w_ptr,  # (dim, width)
    bias_ptr,
    initial_states_ptr,  # conv_states_ptr
    cache_indices_ptr,  # conv_state_indices_ptr
    has_initial_states_ptr,
    query_start_loc_ptr,
    o_ptr,  # (dim, seqlen) - actually pointing to x_ptr
    block_table_ptr,  # (num_blocks, 2) int32 (seq, chunk) rows; USE_BLOCK_TABLE only
    # Matrix dimensions
    dim: tl.constexpr,
    total_tokens: tl.int32,  # cu_seqlen
    num_cache_lines: tl.constexpr,  # added to support vLLM larger cache lines
    # Strides
    stride_x_seq: tl.constexpr,  # stride to get to next sequence,
    stride_x_dim: tl.constexpr,  # stride to get to next feature-value,
    stride_x_token: tl.constexpr,  # stride to get to next token (same feature-index, same sequence-index)
    stride_w_dim: tl.constexpr,  # stride to get to next dim-axis value
    stride_w_width: tl.constexpr,  # stride to get to next width-axis value
    stride_istate_seq: tl.constexpr,
    stride_istate_dim: tl.constexpr,
    stride_istate_token: tl.constexpr,
    stride_o_seq: tl.constexpr,
    stride_o_dim: tl.constexpr,
    stride_o_token: tl.constexpr,
    # others
    pad_slot_id: tl.constexpr,
    # Meta-parameters
    HAS_BIAS: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    HAS_INITIAL_STATES: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    USE_PAD_SLOT: tl.constexpr,
    NP2_STATELEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_BLOCK_TABLE: tl.constexpr = False,
    OUTPUT_SPLIT_SIZE: tl.constexpr = 0,
    UNROLL4: tl.constexpr = False,
):
    conv_states_ptr = initial_states_ptr
    conv_state_indices_ptr = cache_indices_ptr
    stride_conv_state_seq = stride_istate_seq
    stride_conv_state_dim = stride_istate_dim
    stride_conv_state_tok = stride_istate_token
    state_len = (
        KERNEL_WIDTH - 1
    )  # can be passed via argument if it's not the same as this value

    # one program handles one chunk in a single sequence
    # rather than mixing sequences - to make updating initial_states across sequences efficiently

    if USE_BLOCK_TABLE:
        # CUDA-graph safe launch: the grid is a fixed upper bound on the
        # (sequence, BLOCK_M-chunk) pairs of a token bucket and each program
        # reads its pair from the table; padded rows carry pad_slot_id.
        idx_block = tl.program_id(0)
        idx_seq = tl.load(block_table_ptr + idx_block * 2)
        chunk_offset = tl.load(block_table_ptr + idx_block * 2 + 1)
    else:
        # single-sequence id
        idx_seq = tl.program_id(0)
        chunk_offset = tl.program_id(1)

    # BLOCK_N elements along the feature-dimension (channel)
    idx_feats = tl.program_id(2) * BLOCK_N + tl.arange(0, BLOCK_N)

    if idx_seq == pad_slot_id:
        return

    sequence_start_index = tl.load(query_start_loc_ptr + idx_seq)
    sequence_end_index = tl.load(query_start_loc_ptr + idx_seq + 1)
    # find the actual sequence length
    seqlen = sequence_end_index - sequence_start_index

    token_offset = BLOCK_M * chunk_offset
    segment_len = min(BLOCK_M, seqlen - token_offset)

    if segment_len <= 0:
        return

    # base of the sequence
    x_base = (
        x_ptr
        + sequence_start_index.to(tl.int64) * stride_x_token
        + idx_feats * stride_x_dim
    )  # [BLOCK_N,]

    if IS_CONTINUOUS_BATCHING:
        # cache_idx
        conv_state_batch_coord = tl.load(conv_state_indices_ptr + idx_seq).to(tl.int64)
    else:
        # cache_idx
        conv_state_batch_coord = idx_seq
    if USE_PAD_SLOT:  # noqa
        if conv_state_batch_coord == pad_slot_id:
            # not processing as this is not the actual sequence
            return
    conv_states_base = (
        conv_states_ptr
        + (conv_state_batch_coord * stride_conv_state_seq)
        + (idx_feats * stride_conv_state_dim)
    )  # [BLOCK_N,]

    w_base = w_ptr + (idx_feats * stride_w_dim)  # [BLOCK_N,]

    # Does 2 things:
    # 1. READ prior-block init-state data - [done by every Triton programs]
    # 2. update conv_state with new data [only by the Triton program handles chunk_offset=0]
    if chunk_offset == 0:
        # read from conv_states
        load_init_state = False
        if HAS_INITIAL_STATES:  # the new HAS_INITIAL_STATES
            load_init_state = tl.load(has_initial_states_ptr + idx_seq).to(tl.int1)
        if load_init_state:
            # load from conv_states. Cast to x's dtype so col* keep a single
            # dtype across the whole kernel: when x is fp16 but the conv-state
            # cache is bf16 (e.g. MiniCPM-V GDN prefill), the chunk_offset==0
            # branch would otherwise produce bf16 cols while the chunk_offset>0
            # else branch (and the sliding-window reassignment) produce fp16,
            # which trips Triton's if/else phi type check on col0.
            x_elem_ty = x_ptr.dtype.element_ty
            prior_tokens = conv_states_base + (state_len - 1) * stride_conv_state_tok
            mask_w = idx_feats < dim
            if KERNEL_WIDTH == 2:
                conv_states_ptrs = prior_tokens  # [BLOCK_N]
                col0 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
            if KERNEL_WIDTH == 3:
                conv_states_ptrs = prior_tokens  # [BLOCK_N]
                col1 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 1 * stride_conv_state_tok  # [BLOCK_N]
                col0 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
            if KERNEL_WIDTH == 4:
                conv_states_ptrs = prior_tokens  # [BLOCK_N]
                col2 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 1 * stride_conv_state_tok  # [BLOCK_N]
                col1 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 2 * stride_conv_state_tok  # [BLOCK_N]
                col0 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
            if KERNEL_WIDTH == 5:
                conv_states_ptrs = prior_tokens  # [BLOCK_N]
                col3 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 1 * stride_conv_state_tok  # [BLOCK_N]
                col2 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 2 * stride_conv_state_tok  # [BLOCK_N]
                col1 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 3 * stride_conv_state_tok  # [BLOCK_N]
                col0 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
        else:
            # prior-tokens are zeros (same x dtype as every other col* source)
            if KERNEL_WIDTH >= 2:  # STRATEGY1
                # first chunk and does not have prior-token, so just set to 0
                col0 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
            if KERNEL_WIDTH >= 3:  # STRATEGY1
                col1 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
            if KERNEL_WIDTH >= 4:  # STRATEGY1
                col2 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
            if KERNEL_WIDTH >= 5:  # STRATEGY1
                col3 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)

        # STEP 2:
        # here prepare data for updating conv_state
        if (
            state_len <= seqlen
        ):  # SMALL_CACHE=True (only move part of 'x' into conv_state cache)
            # just read from 'x'
            # copy 'x' data to conv_state
            # load only 'x' data (and set 0 before 'x' if seqlen < state_len)
            idx_tokens_last = (seqlen - state_len) + tl.arange(
                0, NP2_STATELEN
            )  # [BLOCK_M]
            x_ptrs = (
                x_ptr
                + (
                    (sequence_start_index + idx_tokens_last).to(tl.int64)
                    * stride_x_token
                )[:, None]
                + (idx_feats * stride_x_dim)[None, :]
            )  # [BLOCK_M,BLOCK_N,]
            mask_x = (
                (idx_tokens_last >= 0)[:, None]
                & (idx_tokens_last < seqlen)[:, None]
                & (idx_feats < dim)[None, :]
            )  # token-index  # token-index  # feature-index
            loaded_x = tl.load(x_ptrs, mask_x, 0.0)
            new_conv_state = tl.load(x_ptrs, mask_x, 0.0)
            idx_tokens_conv = tl.arange(0, NP2_STATELEN)  # [BLOCK_M]
            conv_states_ptrs_target = (
                conv_states_base[None, :]
                + (idx_tokens_conv * stride_conv_state_tok)[:, None]
            )

            mask = (idx_tokens_conv < state_len)[:, None] & (idx_feats < dim)[None, :]
            tl.debug_barrier()  #  NOTE: use this due to bug in Triton compiler
            tl.store(conv_states_ptrs_target, new_conv_state, mask)

        else:
            if load_init_state:
                # update conv_state by shifting left, i.e. take last few cols from conv_state + cols from 'x'
                idx_tokens_conv = tl.arange(0, NP2_STATELEN)  # [BLOCK_M]

                conv_states_ptrs_source = (
                    conv_states_ptr
                    + (conv_state_batch_coord * stride_conv_state_seq)
                    + (idx_feats * stride_conv_state_dim)[None, :]
                    + ((idx_tokens_conv + seqlen) * stride_conv_state_tok)[:, None]
                )  # [BLOCK_M, BLOCK_N]
                mask = (
                    (conv_state_batch_coord < num_cache_lines)
                    & ((idx_tokens_conv + seqlen) < state_len)[:, None]
                    & (idx_feats < dim)[None, :]
                )
                conv_state = tl.load(conv_states_ptrs_source, mask, other=0.0)

                VAL = state_len - seqlen

                x_ptrs = (
                    x_base[None, :]
                    + ((idx_tokens_conv - VAL) * stride_x_token)[:, None]
                )  # [BLOCK_M, BLOCK_N]

                mask_x = (
                    (idx_tokens_conv - VAL >= 0)[:, None]
                    & (idx_tokens_conv - VAL < seqlen)[:, None]
                    & (idx_feats < dim)[None, :]
                )  # token-index  # token-index  # feature-index
                loaded_x = tl.load(x_ptrs, mask_x, 0.0)

                tl.debug_barrier()  # need this due to the bug in tl.where not enforcing this when data is the result of another tl.load
                new_conv_state = tl.where(
                    mask, conv_state, loaded_x
                )  # BUG in 'tl.where'  which requires a barrier before this
                conv_states_ptrs_target = (
                    conv_states_base
                    + (idx_tokens_conv * stride_conv_state_tok)[:, None]
                )  # [BLOCK_M, BLOCK_N]
                mask = (idx_tokens_conv < state_len)[:, None] & (idx_feats < dim)[
                    None, :
                ]
                tl.store(conv_states_ptrs_target, new_conv_state, mask)
            else:  # load_init_state == False
                # update conv_state by shifting left, BUT
                # set cols prior to 'x' as zeros + cols from 'x'
                idx_tokens_conv = tl.arange(0, NP2_STATELEN)  # [BLOCK_M]

                VAL = state_len - seqlen

                x_ptrs = (
                    x_base[None, :]
                    + ((idx_tokens_conv - VAL) * stride_x_token)[:, None]
                )  # [BLOCK_M, BLOCK_N]

                mask_x = (
                    (idx_tokens_conv - VAL >= 0)[:, None]
                    & (idx_tokens_conv - VAL < seqlen)[:, None]
                    & (idx_feats < dim)[None, :]
                )  # token-index  # token-index  # feature-index
                new_conv_state = tl.load(x_ptrs, mask_x, 0.0)

                conv_states_ptrs_target = (
                    conv_states_base
                    + (idx_tokens_conv * stride_conv_state_tok)[:, None]
                )  # [BLOCK_M, BLOCK_N]
                mask = (idx_tokens_conv < state_len)[:, None] & (idx_feats < dim)[
                    None, :
                ]
                tl.store(conv_states_ptrs_target, new_conv_state, mask)

    else:  # chunk_offset > 0
        # read prior-token data from `x`
        load_init_state = True
        prior_tokens = x_base + (token_offset - 1).to(tl.int64) * stride_x_token
        mask_w = idx_feats < dim
        if KERNEL_WIDTH == 2:
            conv_states_ptrs = prior_tokens  # [BLOCK_N]
            col0 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
        if KERNEL_WIDTH == 3:
            conv_states_ptrs = prior_tokens  # [BLOCK_N]
            col1 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 1 * stride_x_token  # [BLOCK_N]
            col0 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
        if KERNEL_WIDTH == 4:
            conv_states_ptrs = prior_tokens  # [BLOCK_N]
            col2 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 1 * stride_x_token  # [BLOCK_N]
            col1 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 2 * stride_x_token  # [BLOCK_N]
            col0 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
        if KERNEL_WIDTH == 5:
            # ruff: noqa: F841
            conv_states_ptrs = prior_tokens  # [BLOCK_N]
            col3 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 1 * stride_x_token  # [BLOCK_N]
            col2 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 2 * stride_x_token  # [BLOCK_N]
            col1 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 3 * stride_x_token  # [BLOCK_N]
            col0 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")

    if HAS_BIAS:
        bias = bias_ptr + idx_feats
        mask_bias = idx_feats < dim
        acc_preload = tl.load(bias, mask=mask_bias, other=0.0).to(
            tl.float32
        )  # [BLOCK_N]
    else:
        acc_preload = tl.zeros((BLOCK_N,), dtype=tl.float32)

    x_base_1d = x_base + token_offset.to(tl.int64) * stride_x_token  # starting of chunk

    # PRE-LOAD WEIGHTS
    mask_w = idx_feats < dim
    if KERNEL_WIDTH >= 2:
        w_ptrs = w_base + (0 * stride_w_width)  # [BLOCK_N] tensor
        w_col0 = tl.load(w_ptrs, mask_w, other=0.0)
        w_ptrs = w_base + (1 * stride_w_width)  # [BLOCK_N] tensor
        w_col1 = tl.load(w_ptrs, mask_w, other=0.0)
    if KERNEL_WIDTH >= 3:
        w_ptrs = w_base + (2 * stride_w_width)  # [BLOCK_N] tensor
        w_col2 = tl.load(w_ptrs, mask_w, other=0.0)
    if KERNEL_WIDTH >= 4:
        w_ptrs = w_base + (3 * stride_w_width)  # [BLOCK_N] tensor
        w_col3 = tl.load(w_ptrs, mask_w, other=0.0)
    mask_x_1d = idx_feats < dim
    if UNROLL4 and KERNEL_WIDTH == 4:
        # Four tokens per iteration with their loads issued together; each output
        # still adds the same four bf16 products in tap order (bitwise equal).
        if OUTPUT_SPLIT_SIZE:
            o_base = (
                o_ptr
                + (idx_feats // OUTPUT_SPLIT_SIZE).to(tl.int64)
                * total_tokens
                * OUTPUT_SPLIT_SIZE
                + idx_feats % OUTPUT_SPLIT_SIZE
            )
            stride_o_tok_eff = OUTPUT_SPLIT_SIZE
        else:
            o_base = o_ptr + idx_feats * stride_o_dim
            stride_o_tok_eff = stride_o_token
        out_start = (sequence_start_index + token_offset).to(tl.int64)

        for idx_token in range(0, segment_len, 16):
            m0 = mask_x_1d & (idx_token + 0 < segment_len)
            x0 = tl.load(x_base_1d + (idx_token + 0) * stride_x_token, mask=m0, other=0.0)
            m1 = mask_x_1d & (idx_token + 1 < segment_len)
            x1 = tl.load(x_base_1d + (idx_token + 1) * stride_x_token, mask=m1, other=0.0)
            m2 = mask_x_1d & (idx_token + 2 < segment_len)
            x2 = tl.load(x_base_1d + (idx_token + 2) * stride_x_token, mask=m2, other=0.0)
            m3 = mask_x_1d & (idx_token + 3 < segment_len)
            x3 = tl.load(x_base_1d + (idx_token + 3) * stride_x_token, mask=m3, other=0.0)
            m4 = mask_x_1d & (idx_token + 4 < segment_len)
            x4 = tl.load(x_base_1d + (idx_token + 4) * stride_x_token, mask=m4, other=0.0)
            m5 = mask_x_1d & (idx_token + 5 < segment_len)
            x5 = tl.load(x_base_1d + (idx_token + 5) * stride_x_token, mask=m5, other=0.0)
            m6 = mask_x_1d & (idx_token + 6 < segment_len)
            x6 = tl.load(x_base_1d + (idx_token + 6) * stride_x_token, mask=m6, other=0.0)
            m7 = mask_x_1d & (idx_token + 7 < segment_len)
            x7 = tl.load(x_base_1d + (idx_token + 7) * stride_x_token, mask=m7, other=0.0)
            m8 = mask_x_1d & (idx_token + 8 < segment_len)
            x8 = tl.load(x_base_1d + (idx_token + 8) * stride_x_token, mask=m8, other=0.0)
            m9 = mask_x_1d & (idx_token + 9 < segment_len)
            x9 = tl.load(x_base_1d + (idx_token + 9) * stride_x_token, mask=m9, other=0.0)
            m10 = mask_x_1d & (idx_token + 10 < segment_len)
            x10 = tl.load(x_base_1d + (idx_token + 10) * stride_x_token, mask=m10, other=0.0)
            m11 = mask_x_1d & (idx_token + 11 < segment_len)
            x11 = tl.load(x_base_1d + (idx_token + 11) * stride_x_token, mask=m11, other=0.0)
            m12 = mask_x_1d & (idx_token + 12 < segment_len)
            x12 = tl.load(x_base_1d + (idx_token + 12) * stride_x_token, mask=m12, other=0.0)
            m13 = mask_x_1d & (idx_token + 13 < segment_len)
            x13 = tl.load(x_base_1d + (idx_token + 13) * stride_x_token, mask=m13, other=0.0)
            m14 = mask_x_1d & (idx_token + 14 < segment_len)
            x14 = tl.load(x_base_1d + (idx_token + 14) * stride_x_token, mask=m14, other=0.0)
            m15 = mask_x_1d & (idx_token + 15 < segment_len)
            x15 = tl.load(x_base_1d + (idx_token + 15) * stride_x_token, mask=m15, other=0.0)
            o_ptrs_1d = o_base + (out_start + idx_token) * stride_o_tok_eff
            acc = acc_preload
            acc += col0 * w_col0
            acc += col1 * w_col1
            acc += col2 * w_col2
            acc += x0 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 0 * stride_o_tok_eff, acc, mask=m0)
            acc = acc_preload
            acc += col1 * w_col0
            acc += col2 * w_col1
            acc += x0 * w_col2
            acc += x1 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 1 * stride_o_tok_eff, acc, mask=m1)
            acc = acc_preload
            acc += col2 * w_col0
            acc += x0 * w_col1
            acc += x1 * w_col2
            acc += x2 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 2 * stride_o_tok_eff, acc, mask=m2)
            acc = acc_preload
            acc += x0 * w_col0
            acc += x1 * w_col1
            acc += x2 * w_col2
            acc += x3 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 3 * stride_o_tok_eff, acc, mask=m3)
            acc = acc_preload
            acc += x1 * w_col0
            acc += x2 * w_col1
            acc += x3 * w_col2
            acc += x4 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 4 * stride_o_tok_eff, acc, mask=m4)
            acc = acc_preload
            acc += x2 * w_col0
            acc += x3 * w_col1
            acc += x4 * w_col2
            acc += x5 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 5 * stride_o_tok_eff, acc, mask=m5)
            acc = acc_preload
            acc += x3 * w_col0
            acc += x4 * w_col1
            acc += x5 * w_col2
            acc += x6 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 6 * stride_o_tok_eff, acc, mask=m6)
            acc = acc_preload
            acc += x4 * w_col0
            acc += x5 * w_col1
            acc += x6 * w_col2
            acc += x7 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 7 * stride_o_tok_eff, acc, mask=m7)
            acc = acc_preload
            acc += x5 * w_col0
            acc += x6 * w_col1
            acc += x7 * w_col2
            acc += x8 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 8 * stride_o_tok_eff, acc, mask=m8)
            acc = acc_preload
            acc += x6 * w_col0
            acc += x7 * w_col1
            acc += x8 * w_col2
            acc += x9 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 9 * stride_o_tok_eff, acc, mask=m9)
            acc = acc_preload
            acc += x7 * w_col0
            acc += x8 * w_col1
            acc += x9 * w_col2
            acc += x10 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 10 * stride_o_tok_eff, acc, mask=m10)
            acc = acc_preload
            acc += x8 * w_col0
            acc += x9 * w_col1
            acc += x10 * w_col2
            acc += x11 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 11 * stride_o_tok_eff, acc, mask=m11)
            acc = acc_preload
            acc += x9 * w_col0
            acc += x10 * w_col1
            acc += x11 * w_col2
            acc += x12 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 12 * stride_o_tok_eff, acc, mask=m12)
            acc = acc_preload
            acc += x10 * w_col0
            acc += x11 * w_col1
            acc += x12 * w_col2
            acc += x13 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 13 * stride_o_tok_eff, acc, mask=m13)
            acc = acc_preload
            acc += x11 * w_col0
            acc += x12 * w_col1
            acc += x13 * w_col2
            acc += x14 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 14 * stride_o_tok_eff, acc, mask=m14)
            acc = acc_preload
            acc += x12 * w_col0
            acc += x13 * w_col1
            acc += x14 * w_col2
            acc += x15 * w_col3
            if SILU_ACTIVATION:
                acc = _silu_ex2ftz(acc)
            tl.store(o_ptrs_1d + 15 * stride_o_tok_eff, acc, mask=m15)
            col0 = x13
            col1 = x14
            col2 = x15
        return
    for idx_token in range(segment_len):
        acc = acc_preload

        matrix_w = w_col0
        matrix_x = col0
        for j in tl.static_range(KERNEL_WIDTH):
            if KERNEL_WIDTH == 2:
                if j == 1:  # KERNEL_WIDTH-1:
                    matrix_w = w_col1
                    x_ptrs_1d = x_base_1d + idx_token * stride_x_token  # [BLOCK_N]
                    matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)
            elif KERNEL_WIDTH == 3:
                if j == 1:
                    matrix_w = w_col1
                    matrix_x = col1
                elif j == 2:
                    matrix_w = w_col2
                    x_ptrs_1d = x_base_1d + idx_token * stride_x_token  # [BLOCK_N]
                    matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)
            elif KERNEL_WIDTH == 4:
                if j == 1:
                    matrix_w = w_col1
                    matrix_x = col1
                elif j == 2:
                    matrix_w = w_col2
                    matrix_x = col2
                elif j == 3:
                    matrix_w = w_col3
                    x_ptrs_1d = x_base_1d + idx_token * stride_x_token  # [BLOCK_N]
                    matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)

            acc += matrix_x * matrix_w  # [BLOCK_N]

        if KERNEL_WIDTH == 2:
            col0 = matrix_x
        elif KERNEL_WIDTH == 3:
            col0 = col1
            col1 = matrix_x
        elif KERNEL_WIDTH == 4:
            col0 = col1
            col1 = col2
            col2 = matrix_x

        if SILU_ACTIVATION:
            acc = _silu_ex2ftz(acc)
        mask_1d = (idx_token < segment_len) & (
            idx_feats < dim
        )  # token-index  # feature-index
        output_token = (sequence_start_index + token_offset + idx_token).to(tl.int64)
        if OUTPUT_SPLIT_SIZE:
            # Store each channel group as a contiguous [tokens, channels] plane.
            # KDA can consume Q/K/V directly without three materialization copies.
            o_ptrs = (
                o_ptr
                + (idx_feats // OUTPUT_SPLIT_SIZE).to(tl.int64)
                * total_tokens
                * OUTPUT_SPLIT_SIZE
                + output_token * OUTPUT_SPLIT_SIZE
                + idx_feats % OUTPUT_SPLIT_SIZE
            )
        else:
            o_ptrs = o_ptr + output_token * stride_o_token + idx_feats * stride_o_dim

        tl.store(o_ptrs, acc, mask=mask_1d)
