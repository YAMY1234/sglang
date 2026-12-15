# K31 OPW4 v0.1 (wcore WCORER330.5, 12-07 PST, Claude Code; K3.1 campaign, internal only, rule 25; RIG ONLY). Modified by NVIDIA.
"""o_proj push GEMMs with MXFP4 weights on the vendored sm_107 kernel (k3_vllm_boundary OPW4 v0.1, SGLANG_K31_OPROJ_W4).

W4PreGemm(act="mxfp8"): out[R, N] = x8 @ w4^T with MXFP8 tokens (E4M3 [R, K] + F8_128x4 swizzled E8M0) and MXFP4 weights (packed
E2M1 uint8 [N, K/2], even element in the low nibble, + E8M0 scales in the same 128x4 layout), kind f8f6f4. The kernel's dtype table
lists FP4 x FP8; its tensor wrapper refuses mixed operands, so _Mixed.wrapper recasts only the FP4 operand. MMA K 64, tile K 256.
W4PreGemm(act="mxfp4"): MXFP4 tokens x MXFP4 weights (both packed E2M1), the kernel's own FP4 path (kind mxf4), MMA K 128, tile K 256.
Swap tactics only: the weights are the MMA A operand (128 features a CTA), the tokens sit on N. The push takes Mxfp8PreGemm's push
arguments (push 4 / 6 = push_epilogue form C) unchanged.
Rigs (wcore, Hecate, 4 ranks, the served PREPUSH swap tactics + push 6, M): opw4b (W4A4), opw4c (W4A8 tile K 128), opw4d (W4A8 tile
K 256): owner words bitwise to the kernel's own output, 0 FP64 misses, mutants caught; W4A8 tile K 256 - served MXFP8
-0.77..-1.45 us a call at R 64-192 (opw4d)."""

from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream, make_ptr

from . import prewait as _pw
from .dense_blockscaled_gemm_sm107 import Sm107BlockScaledPersistentDenseGemmKernel

W4_TILE_K = 256
W4_PREWAIT = 2  # k-blocks of 256 before griddepcontrol.wait = the served MXFP8 prewait 4 x 128 (the same weight bytes)
ACTS = ("mxfp8", "mxfp4")


class _Mixed(Sm107BlockScaledPersistentDenseGemmKernel):
    """wrapper with mA = packed E2M1 (Uint8 [M, K/2]) and mB = E4M3 [N, K]: only A is recast (the parent's wrapper refuses mixed)."""

    @cute.jit
    def wrapper(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        sf_m: cutlass.Int64,
        sf_n: cutlass.Int64,
        sf_k: cutlass.Int64,
        l: cutlass.Constexpr,  # noqa: E741
        a_sf_ptr: cute.Pointer,
        b_sf_ptr: cute.Pointer,
        alpha_tensor: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        current_stream,
        swap_ab: cutlass.Constexpr = False,
        epilogue_op: cutlass.Constexpr = lambda x: x,
    ):
        m = cute.size(mA, mode=[0])
        n = cute.size(mB, mode=[0])
        k = cute.size(mB, mode=[1])
        a_ptr = cute.recast_ptr(mA.iterator, dtype=cutlass.Float4E2M1FN)
        self.wrapper_ptrs(m, n, k, sf_m, sf_n, sf_k, l, a_ptr, mB.iterator, a_sf_ptr, b_sf_ptr, mC.iterator, alpha_tensor,
                          cutlass.Int64(0), max_active_clusters, current_stream, swap_ab, epilogue_op)


@cache
def _compile(act, tactic, prewait, push, device_index, dbg=0):
    tile, cluster, _, inst_m = tactic
    common = dict(prefetch_dist=0, use_pdl=True, prewait_stages=prewait, weight_is_a=True, quiet_wait=False, producers=1,
                  die_claim=False, push=push)
    if act == "mxfp8":
        g = _Mixed(_pw.SF_VEC, (inst_m, tile[1], _pw.INST_K), (tile[0], tile[1], W4_TILE_K), cluster, **common)
    else:
        g = Sm107BlockScaledPersistentDenseGemmKernel(_pw.SF_VEC, (inst_m, tile[1], 128), (tile[0], tile[1], W4_TILE_K), cluster,
                                                      **common)
    g.dbg_skip_mma = False
    g.dbg_pc = 0
    g.dbg_pr = (int(dbg) >> 4) & 1  # push 6 unit mutant (k6 = 0), as Mxfp8PreGemm's dbg 16
    g.stage_nib = "cmp" if (int(dbg) >> 5) & 1 else "cvt"  # FLATW4 piece 2 v0.2: push 7 nibble form (dbg 32 = v0.1 cmp, A/B)
    g.max_ab_stages = 0
    sm_, sn_, ska, skb = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()
    a = cute.runtime.make_fake_compact_tensor(cutlass.Uint8, (sm_, ska), stride_order=(1, 0), assumed_align=16)
    bdt = cutlass.Float8E4M3FN if act == "mxfp8" else cutlass.Uint8
    b = cute.runtime.make_fake_compact_tensor(bdt, (sn_, skb if act == "mxfp8" else ska), stride_order=(1, 0), assumed_align=16)
    c = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (sn_, sm_), stride_order=(0, 1), assumed_align=16)
    sfa = make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, 16)
    sfb = make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, 16)
    alpha = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (cute.sym_int() if push else 1,), assumed_align=8)
    mac = _pw._max_active_clusters(cluster[0] * cluster[1])
    with torch.accelerator.device_index(device_index):
        compiled = cute.compile(
            g.wrapper, a, b, c, cutlass.Int64(1), cutlass.Int64(1), cutlass.Int64(1), 1, sfa, sfb, alpha, mac,
            make_fake_stream(use_tvm_ffi_env_stream=True), True,
            options=f"--opt-level 2 --gpu-arch={_pw._arch(device_index)} --enable-tvm-ffi",
        )  # fmt: skip
    return compiled, g


class W4PreGemm:
    """One (N, K, R) push-capable GEMM with MXFP4 weights on a swap tactic ``(tile_mn, cluster_mn, True, inst_m)``.
    ``act``: "mxfp8" (W4A8) or "mxfp4" (W4A4). ``out`` [R, N] BF16 row-major (only its pointer is used under push)."""

    def __init__(self, n, k, rows, tactic, *, act, prewait=W4_PREWAIT, push=0, device=None, dbg=0):
        if act not in ACTS:
            raise ValueError(f"W4PreGemm: act {act!r}")
        tile, cluster, swap_ab, inst_m = tuple(tactic[0]), tuple(tactic[1]), bool(tactic[2]), int(tactic[3])
        if not swap_ab or tile[1] % 64:
            raise ValueError(f"W4PreGemm: swap tactics with a token tile multiple of 64 only ({tactic})")
        if k % W4_TILE_K or (prewait and prewait > k // W4_TILE_K):
            raise ValueError(f"W4PreGemm: K {k} / prewait {prewait}")
        if push == 7:  # FLATW4 piece 2 v0.1 (wcore WCORER330.10, rig only): the MoE front latent stage epilogue
            if n % tile[0] or tile[1] != 64 or tile[0] != 128 * cluster[0] or cluster[1] != 1 or rows > 64:
                raise ValueError(f"W4PreGemm stage: N {n} / tactic {tactic} / R {rows} (128 rows a CTA, token tile 64, R <= 64)")
            if -(-n // tile[0]) > _pw._max_active_clusters(cluster[0] * cluster[1]):
                raise ValueError(f"W4PreGemm stage: more tiles than CTAs (N {n})")
        elif push:
            from .push_epilogue import WIDTH

            if n != WIDTH or n % tile[0] or tile[1] not in (64, 128):
                raise ValueError(f"W4PreGemm push: N {n} must be {WIDTH}, a multiple of tile M {tile[0]}, token tile 64 / 128")
            if -(-n // tile[0]) * -(-rows // tile[1]) > _pw._max_active_clusters(cluster[0] * cluster[1]):
                raise ValueError(f"W4PreGemm push: more tiles than CTAs (R {rows})")
            if tile[0] != 128 * cluster[0] or cluster[1] != 1:
                raise ValueError(f"W4PreGemm push: tactic {tactic} (128 rows per CTA)")
        device = torch.device("cuda") if device is None else device
        self.n, self.k, self.rows, self.act, self.push = n, k, rows, act, int(push)
        self.compiled, self.gemm = _compile(act, (tile, cluster, True, inst_m), int(prewait), self.push, device.index or 0, int(dbg))
        self.stages = getattr(self.gemm, "num_ab_stage", None)
        if prewait and self.stages is not None and prewait > self.stages:
            raise ValueError(f"W4PreGemm: prewait {prewait} > {self.stages} smem stages")
        self.alpha = _pw._alpha_one(device)
        self.sf = ((n + 127) // 128, (rows + 127) // 128, (k // _pw.SF_VEC + 3) // 4)

    def __call__(self, xq, xs, w4q, w4s, out, push_args=None):
        if bool(self.push) != (push_args is not None):
            raise ValueError(f"W4PreGemm(push={self.push}) push_args {push_args!r}")
        c = out.as_strided(out.shape, (1, out.shape[0]))
        self.compiled(w4q, xq, c, *self.sf, w4s.data_ptr(), xs.data_ptr(), self.alpha if push_args is None else push_args)
        return out


def stage_args(m, x, x_sf, routed):
    """FLATW4 piece 2: the float32 [push_epilogue.ARGS] alpha / argument buffer of W4PreGemm(push=7): [0] alpha 1.0; int32 [1] M,
    [2] x row pitch (bytes), [3] x_sf row pitch (bytes), [4] routed row pitch (BF16 elements); int64 [4] x, [5] x_sf, [6] routed."""
    from .push_epilogue import ARGS

    a = torch.zeros(ARGS, dtype=torch.float32)
    a[0] = 1.0
    i32, i64 = a.view(torch.int32), a.view(torch.int64)
    i32[1], i32[2], i32[3], i32[4] = int(m), int(x.stride(0)), int(x_sf.stride(0)), int(routed.stride(0))
    i64[4], i64[5], i64[6] = int(x.data_ptr()), int(x_sf.data_ptr()), int(routed.data_ptr())
    return a.to(x.device)
