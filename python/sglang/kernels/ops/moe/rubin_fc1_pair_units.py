"""Qwen3.8 prefill MoE: 2-CTA FC1 on the 128-row tile layout ("pair units"), so FC1 and FC2 keep one moe_sort (tile 128).

FlashInfer's Rubin FC1 (Sm107BlockScaledContiguousGatherGroupedGemmSwigluFusionKernel) runs 2-CTA only with
256-row tiles, which needs moe_sort(tile_tokens_dim=256): more padding, and FC2 then has to run 2-CTA as well
(K5b / K57: FC2 +14..+20 us). Here the 2-CTA kernel reads the 128-row layout as is. A *unit* is one global pair of
128-row tiles (2p, 2p+1), run as one M=256 cta_group::2 MMA tile:
  - both tiles of the same expert: one unit, both CTAs active;
  - the pair straddles two experts: two units, one per expert, each with only its own CTA active;
  - last tile alone: one unit, CTA 0 active.
An inactive CTA gets mn_limit 0: its A / SFA gathers predicate off (as for padding rows) and its epilogue skips the
C and SFC stores. Row addresses stay 128-tile aligned (CTA tile = 2p + rank), so C, SFC and the token map are
indexed exactly as in the 1-CTA kernel and the output is the same [permuted_m, I/2] FP4 + SF layout.

Unit encoding (int32, passed in place of tile_idx_to_expert_idx): expert | active_mask << 10 | p << 12;
tile_idx_to_mn_limit is replaced by the unit's mn_limit (for its active CTA(s)); num_non_exiting_tiles by the
unit count. The scheduler's M range is doubled (units <= tiles).

Arithmetic: the MMA, the K order and the epilogue are the stock 2-CTA kernel's (K5b: 2-CTA FC1 output equals the
1-CTA output bit for bit), so the result must equal the stock 1-CTA FC1 on every valid row; checked by the bench.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import os
import sys
import tempfile

import torch
import triton
import triton.language as tl

FI_MOD = "flashinfer.fused_moe.cute_dsl.rubin.blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion"

_SCHED_OLD = """                        expert_idx = tile_idx_to_expert_idx[mma_tile_coord_m]
                        mn_limit = tile_idx_to_mn_limit[mma_tile_coord_m]
                        with cute.arch.elect_one():
                            sInfo[(0, tile_info_producer_state.index)] = cur_tile_coord[0]"""
_SCHED_NEW = """                        unit_packed = tile_idx_to_expert_idx[mma_tile_coord_m]
                        expert_idx = unit_packed & 1023
                        unit_rank = cur_tile_coord[0] - mma_tile_coord_m * 2
                        unit_cta_tile = (unit_packed >> 12) * 2 + unit_rank
                        mn_limit = tile_idx_to_mn_limit[mma_tile_coord_m] * (
                            ((unit_packed >> 10) >> unit_rank) & 1
                        )
                        with cute.arch.elect_one():
                            sInfo[(0, tile_info_producer_state.index)] = unit_cta_tile"""
_GRID_OLD = """        self.tile_sched_params, grid = self._compute_grid(
            c,
"""
_GRID_NEW = """        self.tile_sched_params, grid = self._compute_grid(
            cute.make_tensor(c.iterator, cute.make_layout((c.shape[0] * 2, c.shape[1], c.shape[2]))),
"""
_EPI_ANCHOR = "            c_pipeline = pipeline.PipelineTmaStore.create("
_SFC_OLD = """                            cute.autovec_copy(tCrSFC, tCgSFC)
"""
_SFC_NEW = """                            if tile_info[0] * self.cta_tile_shape_mnk[0] < tile_info[4]:
                                cute.autovec_copy(tCrSFC, tCgSFC)
"""
_STORE_OLD = """                        if warp_idx == self.epilog_warp_id[0]:
                            cute.copy(
                                tma_atom_c,
                                bSG_sC[(None, c_buffer)],
                                bSG_gC[(None, epi_m_idx, real_out_n_idx)],
                            )
"""
_STORE_NEW = """                        if warp_idx == self.epilog_warp_id[0]:
                            if tile_info[0] * self.cta_tile_shape_mnk[0] < tile_info[4]:
                                cute.copy(
                                    tma_atom_c,
                                    bSG_sC[(None, c_buffer)],
                                    bSG_gC[(None, epi_m_idx, real_out_n_idx)],
                                )
"""


def _patch(src: str) -> str:
    assert src.count(_SCHED_OLD) == 2, "scheduler anchor"
    src = src.replace(_SCHED_OLD, _SCHED_NEW)
    assert src.count(_GRID_OLD) == 1, "grid anchor"
    src = src.replace(_GRID_OLD, _GRID_NEW)
    i = src.index(_EPI_ANCHOR)
    head, epi = src[:i], src[i:]
    # The epilogue reads tile_info[0..3]; it also needs mn_limit (slot 4) for the store predicate.
    assert epi.count("tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)") == 1, "epi tile_info"
    epi = epi.replace("tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)",
                      "tile_info = cute.make_rmem_tensor((5,), cutlass.Int32)")
    assert epi.count("for idx in cutlass.range(4, unroll_full=True):") == 2, "epi tile_info loads"
    epi = epi.replace("for idx in cutlass.range(4, unroll_full=True):",
                      "for idx in cutlass.range(5, unroll_full=True):")
    assert epi.count(_SFC_OLD) == 1 and epi.count(_STORE_OLD) == 1, "epi store anchors"
    epi = epi.replace(_SFC_OLD, _SFC_NEW).replace(_STORE_OLD, _STORE_NEW)
    return head + epi


@functools.cache
def kernel_module():
    # The CuTe DSL preprocessor re-reads each jit function's source from its file, so the patched source must be
    # a real file (named by its hash), not text exec'd under the original file name.
    spec = importlib.util.find_spec(FI_MOD)
    src = _patch(open(spec.origin).read())
    name = "sglang_rubin_fc1_pair_units_kernel"
    path = os.path.join(tempfile.gettempdir(), f"{name}_{hashlib.sha256(src.encode()).hexdigest()[:12]}.py")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(src)
        os.replace(tmp, path)
    mod = importlib.util.module_from_spec(importlib.util.spec_from_file_location(name, path))
    mod.__package__ = FI_MOD.rsplit(".", 1)[0]
    sys.modules[name] = mod
    mod.__spec__.loader.exec_module(mod)
    return mod


@functools.cache
def kernel_cls():
    import cutlass
    import cutlass.cute as cute

    m = kernel_module()
    Base, silu_f32 = m.Sm107BlockScaledContiguousGatherGroupedGemmSwigluFusionKernel, m.silu_f32

    def up_gate(acc_lo, acc_hi, j):  # = nvfp4_cute_prefill_trtllm (trtllm-gen W13 row order)
        acc = acc_lo if j < 32 else acc_hi
        c = 32 * ((j % 32) // 16) + 16 * (j % 2) + (j % 16) // 2
        return acc[c], acc[c + 8]

    class Fc1UnitsOnTrtllmLayout(Base):
        """Pair-unit 2-CTA GEMM1 + SwiGLU + NVFP4 quant on trtllm-gen's W13 rows (epilogue math = the runner's)."""

        @cute.jit
        def _apply_swiglu_epilogue(self, acc_lo, acc_hi, alpha_val, tCompute):
            assert self.epi_tile_n == 64 and cute.size(acc_lo.shape) == 64
            assert not self.has_swiglu_limit
            if cutlass.const_expr(self.vectorized_f32):
                LOG2_E = cutlass.Float32(1.4426950408889634)
                for i in cutlass.range_constexpr(0, 64, 2):
                    u0, g0 = up_gate(acc_lo, acc_hi, i)
                    u1, g1 = up_gate(acc_lo, acc_hi, i + 1)
                    up_alpha = cute.arch.mul_packed_f32x2(
                        (u0, u1), (cutlass.Float32(alpha_val), cutlass.Float32(alpha_val))
                    )
                    gate_alpha = cute.arch.mul_packed_f32x2(
                        (g0, g1), (cutlass.Float32(alpha_val), cutlass.Float32(alpha_val))
                    )
                    t_log2e = cute.arch.mul_packed_f32x2((gate_alpha[0], gate_alpha[1]), (-LOG2_E, -LOG2_E))
                    tCompute[i], tCompute[i + 1] = cute.arch.add_packed_f32x2(
                        (cute.math.exp2(t_log2e[0], fastmath=True), cute.math.exp2(t_log2e[1], fastmath=True)),
                        (1.0, 1.0),
                    )
                    tCompute[i] = cute.arch.rcp_approx(tCompute[i])
                    tCompute[i + 1] = cute.arch.rcp_approx(tCompute[i + 1])
                    tCompute[i], tCompute[i + 1] = cute.arch.mul_packed_f32x2(
                        (tCompute[i], tCompute[i + 1]), (gate_alpha[0], gate_alpha[1])
                    )
                    tCompute[i], tCompute[i + 1] = cute.arch.mul_packed_f32x2(
                        (tCompute[i], tCompute[i + 1]), (up_alpha[0], up_alpha[1])
                    )
            else:
                for i in cutlass.range_constexpr(64):
                    u, g = up_gate(acc_lo, acc_hi, i)
                    tCompute[i] = (u * cutlass.Float32(alpha_val)) * silu_f32(
                        g * cutlass.Float32(alpha_val), fastmath=True
                    )

    return Fc1UnitsOnTrtllmLayout


@triton.jit
def _pair_units_kernel(t2e, t2l, ntiles_ptr, unit_packed, unit_limit, nunits_ptr, BLOCK: tl.constexpr):
    n = tl.load(ntiles_ptr)
    p = tl.arange(0, BLOCK)
    t0 = 2 * p
    t1 = t0 + 1
    v0 = t0 < n
    v1 = t1 < n
    e0 = tl.load(t2e + t0, mask=v0, other=-1)
    e1 = tl.load(t2e + t1, mask=v1, other=-2)
    l0 = tl.load(t2l + t0, mask=v0, other=0)
    l1 = tl.load(t2l + t1, mask=v1, other=0)
    same = v1 & (e0 == e1)
    split = v1 & (e0 != e1)
    cnt = tl.where(v0, tl.where(split, 2, 1), 0)
    off = tl.cumsum(cnt, 0) - cnt
    mask_a = tl.where(same, 3, 1)
    tl.store(unit_packed + off, e0 | (mask_a << 10) | (p << 12), mask=v0)
    tl.store(unit_limit + off, tl.where(same, l1, l0), mask=v0)
    tl.store(unit_packed + off + 1, e1 | (2 << 10) | (p << 12), mask=split)
    tl.store(unit_limit + off + 1, l1, mask=split)
    tl.store(nunits_ptr, tl.sum(cnt, 0))


def build_units(tile_idx_to_expert_idx, tile_idx_to_mn_limit, num_non_exiting_tiles, max_tiles: int):
    """(unit_packed, unit_mn_limit, num_units) from the tile-128 moe_sort metadata; one tiny single-CTA kernel."""
    dev = tile_idx_to_expert_idx.device
    packed = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    limit = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    nunits = torch.empty(1, dtype=torch.int32, device=dev)
    block = max(32, triton.next_power_of_2((max_tiles + 1) // 2))
    _pair_units_kernel[(1,)](tile_idx_to_expert_idx, tile_idx_to_mn_limit, num_non_exiting_tiles, packed, limit,
                             nunits, BLOCK=block, num_warps=4)
    return packed, limit, nunits


_KERNELS: dict = {}
TACTIC2 = dict(mma_tiler=(256, 256, 256), mma_inst=(256, 256, 128), cluster=(2, 1))


def fc1_units(*, a, a_scale, weights, tile_idx_to_expert_idx, tile_idx_to_mn_limit, permuted_idx_to_expanded_idx,
              num_non_exiting_tiles, top_k: int, enable_pdl: bool, max_active_clusters=None, units=None):
    """Pair-unit 2-CTA FC1 on the tile-128 sort; returns (FP4 rows [permuted_m, I/2], SF), as the runner's fc1."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from flashinfer.cute_dsl.utils import get_cutlass_dtype, get_max_active_clusters, make_ptr
    from flashinfer.tllm_enums import ActivationType

    orig_m = a.shape[0]
    permuted_m = permuted_idx_to_expanded_idx.shape[0]
    num_experts, n, k_half = weights.w13.shape
    k = k_half * 2
    inter = n // 2
    sf_vec = 16
    if units is None:
        units = build_units(tile_idx_to_expert_idx, tile_idx_to_mn_limit, num_non_exiting_tiles, permuted_m // 128)
    unit_packed, unit_limit, nunits = units
    out = torch.empty((permuted_m, inter // 2), dtype=torch.uint8, device=a.device)
    out_scale = torch.empty(
        (32, 4, permuted_m // 128, 4, -(-inter // (sf_vec * 4)), 1), dtype=torch.uint8, device=a.device
    )
    fp4 = get_cutlass_dtype("float4_e2m1fn")
    sf = get_cutlass_dtype("float8_e4m3fn")
    gmem = cute.AddressSpace.gmem
    ptrs = (
        make_ptr(fp4, a.data_ptr(), gmem, assumed_align=32),
        make_ptr(fp4, weights.w13.data_ptr(), gmem, assumed_align=32),
        make_ptr(sf, a_scale.data_ptr(), gmem, assumed_align=16),
        make_ptr(sf, weights.w13_sf.data_ptr(), gmem, assumed_align=16),
        make_ptr(fp4, out.data_ptr(), gmem, assumed_align=32),
        make_ptr(sf, out_scale.data_ptr(), gmem, assumed_align=16),
        make_ptr(cutlass.Float32, weights.w1_alpha.data_ptr(), gmem),
        make_ptr(cutlass.Int32, unit_packed.data_ptr(), gmem),
        make_ptr(cutlass.Int32, unit_limit.data_ptr(), gmem),
        make_ptr(cutlass.Int32, permuted_idx_to_expanded_idx.data_ptr(), gmem),
        make_ptr(cutlass.Int32, nunits.data_ptr(), gmem),
        make_ptr(cutlass.Float32, weights.fc2_input_scale.data_ptr(), gmem),
    )
    sizes = (orig_m, permuted_m, n, k, num_experts)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    from sglang.srt.layers.moe.moe_runner.nvfp4_cute_prefill_trtllm import FC1_ACC2, acc2_kernel_cls

    key = (top_k, enable_pdl, max_active_clusters, FC1_ACC2)
    compiled = _KERNELS.get(key)
    if compiled is None:
        cls = acc2_kernel_cls(kernel_cls()) if FC1_ACC2 else kernel_cls()
        t = TACTIC2
        if (n // 2) % 64 or not cls.can_implement(
            a_dtype=fp4, b_dtype=fp4, sf_dtype=sf, sf_vec_size=sf_vec, c_dtype=fp4,
            mma_inst_shape=t["mma_inst"], mma_tiler=t["mma_tiler"], cluster_shape_mn=t["cluster"],
            m=permuted_m, n=n, k=k, l=num_experts, a_major="k", b_major="k", c_major="n",
        ):
            raise RuntimeError(f"MOEP fc1_units cannot run n={n} k={k}")
        kernel = cls(sf_vec_size=sf_vec, mma_inst_shape=t["mma_inst"], mma_tiler=t["mma_tiler"],
                     cluster_shape_mn=t["cluster"], vectorized_f32=True, topk=top_k, raster_along_m=False,
                     enable_pdl=enable_pdl, activation_type=ActivationType.Swiglu.value)
        compiled = cute.compile(kernel.wrapper, *ptrs, *sizes, tile_size=128, scaling_vector_size=sf_vec,
                                max_active_clusters=max_active_clusters or get_max_active_clusters(2),
                                stream=stream)
        _KERNELS[key] = compiled
    compiled(*ptrs, *sizes, stream=stream)
    return out, out_scale
