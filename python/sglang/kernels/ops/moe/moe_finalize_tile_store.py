"""MoE finalize + gated shared-expert add reading GEMM2's tile-major output (tile_store_ops).

Same arithmetic as elementwise._fused_finalize_gate_sigmoid_mul_add_kernel (slot-order FP32 FMA chain with
flush-to-zero, one BF16 rounding, then gate * shared + routed with the same gate reduction); only the address of
each slot row changes: permuted row p lives at tile p // 128, row p % 128 of
[permuted_m / 128][n / TILE_N][128][TILE_N + 8].
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _finalize_tile_store_gate_kernel(
    hidden_states_ptr,  # [num_tokens, hidden_dim]
    gate_weight_ptr,  # [hidden_dim]
    shared_output_ptr,  # [num_tokens, hidden_dim]
    output_ptr,  # [num_tokens, hidden_dim]
    tiles_ptr,  # [m_tiles][N_TILES][TILE_M][ROW] BF16
    permuted_idx_ptr,  # [num_tokens * TOP_K] int32 expanded -> permuted, -1 = not local
    expert_weights_ptr,  # [num_tokens, TOP_K]
    hidden_dim: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    ROW: tl.constexpr,
    N_TILES: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    pid = tl.program_id(axis=0).to(tl.int64)
    row_offset = pid * hidden_dim

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_dim
    col_off = (offsets // TILE_N) * (TILE_M * ROW) + (offsets % TILE_N)

    w = tl.load(gate_weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    h = tl.load(hidden_states_ptr + row_offset + offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    s = tl.load(shared_output_ptr + row_offset + offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        p = tl.load(permuted_idx_ptr + pid * TOP_K + k)
        scale = tl.load(expert_weights_ptr + pid * TOP_K + k).to(tl.float32)
        valid = p >= 0
        pp = tl.maximum(p, 0).to(tl.int64)
        base = (pp // TILE_M) * (N_TILES * TILE_M * ROW) + (pp % TILE_M) * ROW
        x = tl.load(
            tiles_ptr + base + col_off,
            mask=mask & valid,
            other=0.0,
        ).to(tl.float32)
        fma = tl.inline_asm_elementwise(
            "fma.rn.ftz.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            [scale + tl.zeros_like(x), x, acc],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        acc = tl.where(valid, fma, acc)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    f = acc.to(tl.bfloat16).to(tl.float32)
    gate_val = tl.sigmoid(tl.sum(h * w, axis=0))
    result = gate_val * s
    result += f
    tl.store(output_ptr + row_offset + offsets, result, mask=mask)


def moe_finalize_tile_store(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    shared_output: torch.Tensor,
    tiles: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    expert_weights: torch.Tensor,
    tile_n: int = 256,
    max_registers: int = 0,
    use_pdl: bool = False,
) -> torch.Tensor:
    """fused_moe_finalize_gate_sigmoid_mul_add (extend path, same launch configuration) on tile-major rows."""
    num_tokens, hidden_dim = hidden_states.shape
    top_k = expert_weights.shape[1]
    assert tiles.dtype == torch.bfloat16 and hidden_dim % tile_n == 0
    assert expanded_idx_to_permuted_idx.dtype == torch.int32
    assert expanded_idx_to_permuted_idx.numel() == num_tokens * top_k
    output = torch.empty_like(shared_output)
    num_warps = max(min(triton.next_power_of_2(triton.cdiv(hidden_dim, 256)), 32), 4)
    if num_tokens >= 1024:
        num_warps = min(num_warps, 8)
    _finalize_tile_store_gate_kernel[(num_tokens,)](
        hidden_states,
        gate_weight,
        shared_output,
        output,
        tiles,
        expanded_idx_to_permuted_idx,
        expert_weights,
        hidden_dim=hidden_dim,
        TOP_K=top_k,
        BLOCK_SIZE=triton.next_power_of_2(hidden_dim),
        TILE_M=128,
        TILE_N=tile_n,
        ROW=tile_n + 8,
        N_TILES=hidden_dim // tile_n,
        USE_PDL=use_pdl,
        num_warps=num_warps,
        **({"launch_pdl": True} if use_pdl else {}),
        **({"maxnreg": int(max_registers)} if max_registers > 0 else {}),
    )
    return output
