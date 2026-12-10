"""Standalone GEMM alternatives for the r1210 PP1 census.

Builders allocate outputs and transform scale *layouts* before timing. They never
requantize an activation or weight. All weight arguments have logical [N, K]
shape, matching SGLang's Linear modules. A returned callable writes its own
reusable output; call/warm it before CUDA graph capture.

FlashInfer private runner interfaces vary by image. Missing interfaces raise
instead of silently substituting another backend or tactic.
"""

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass
class GemmCall:
    name: str
    run: Callable
    output: torch.Tensor
    metadata: dict

    def __call__(self):
        self.run()
        return self.output


def linear_scale_bytes(scale, rows, k, layout="swizzled_128x4"):
    """Recover [rows, K/32] E8M0 bytes, without converting their values.

    Inverse of the offset documented in served
    sglang/kernels/ops/quantization/mxfp8_swizzled_triton.py:1-8.
    """
    if k % 32:
        raise ValueError("MXFP8 requires K divisible by 32")
    scale = scale.view(torch.uint8)
    cols = k // 32
    if layout == "linear":
        if scale.numel() != rows * cols:
            raise ValueError("Linear scale size differs from rows * K/32")
        return scale.reshape(rows, cols).contiguous()
    if layout != "swizzled_128x4":
        raise ValueError(f"Unknown scale layout: {layout}")
    rb, cb = (rows + 127) // 128, (cols + 3) // 4
    if scale.numel() != rb * cb * 512:
        raise ValueError("128x4 scale size differs from its padded dimensions")
    return (
        scale.contiguous()
        .view(rb, cb, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(rb * 128, cb * 4)[:rows, :cols]
        .contiguous()
    )


def _swizzled_scale_bytes(scale, rows, k, layout):
    if layout == "swizzled_128x4":
        return scale.contiguous().view(torch.uint8).reshape(-1)
    from flashinfer import block_scale_interleave

    return block_scale_interleave(
        linear_scale_bytes(scale, rows, k, layout)
    ).contiguous().view(torch.uint8).reshape(-1)


def make_deepgemm_mxfp8(
    q_input, q_weight, input_scale, weight_scale, *, scale_layout="swizzled_128x4"
):
    """Same E4M3/E8M0 operands, DeepGEMM MXFP8 GEMM, BF16 output.

    Uses exactly the scale packer and fp8_fp4_gemm_nt recipes in served
    fp8_utils.py:1092 and deep_gemm_wrapper/entrypoint.py:246. Scale repacking
    happens once here; only the GEMM is in the returned callable.
    """
    import deep_gemm

    from sglang.srt.layers.quantization.fp8_utils import (
        pack_mxfp8_weight_scale_for_deepgemm,
    )

    m, k = q_input.shape
    n, wk = q_weight.shape
    if wk != k or n % 64 or k % 128:
        raise ValueError("DeepGEMM MXFP8 requires matching K, N%64=0, K%128=0")
    if q_input.dtype != torch.float8_e4m3fn or q_weight.dtype != torch.float8_e4m3fn:
        raise ValueError("MXFP8 operand payloads must be E4M3")
    a = q_input.contiguous()
    b = q_weight.contiguous()
    sa = pack_mxfp8_weight_scale_for_deepgemm(
        linear_scale_bytes(input_scale, m, k, scale_layout), m, k
    )
    sb = pack_mxfp8_weight_scale_for_deepgemm(
        linear_scale_bytes(weight_scale, n, k, scale_layout), n, k
    )
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)

    def run():
        deep_gemm.fp8_fp4_gemm_nt(
            (a, sa),
            (b, sb),
            out,
            recipe_a=(1, 32),
            recipe_b=(1, 32),
            disable_ue8m0_cast=True,
        )

    return GemmCall(
        "deepgemm_mxfp8",
        run,
        out,
        {"recipe_a": (1, 32), "recipe_b": (1, 32), "scale_repack_timed": False},
    )


def make_deepgemm_bf16(input, weight, *, out_dtype=torch.bfloat16):
    """BF16 inputs with requested BF16 or FP32 output (router contract)."""
    import deep_gemm

    if input.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("DeepGEMM BF16 operands must be BF16")
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("Expected BF16 or FP32 output")
    a, b = input.contiguous(), weight.contiguous()
    out = torch.empty((a.shape[0], b.shape[0]), dtype=out_dtype, device=a.device)
    return GemmCall(
        "deepgemm_bf16",
        lambda: deep_gemm.bf16_gemm_nt(a, b, out),
        out,
        {"out_dtype": str(out_dtype)},
    )


def get_flashinfer_tactic_candidates(
    q_input,
    q_weight,
    input_scale,
    weight_scale,
    *,
    backend="cute-dsl",
    scale_layout="swizzled_128x4",
    out_dtype=torch.bfloat16,
):
    """Return explicit runner/tactic callables for the installed FlashInfer.

    Uses the seven-element inputs ABI of gemm_base.mm_mxfp8. Enumerating does
    not JIT-compile every candidate; each callable's first invocation may JIT.
    No SGLang K31PO_MX107 dispatch is involved. Candidates share an output,
    so clone any reference result before invoking another candidate.

    Native SM107 tuples are (tile_mn, cluster_mn, swap_ab, mma_inst_m).
    SM100-family tuples expose tile, cluster, swap, prefetch and (in newer
    images) split-K. The runner determines feasibility for the exact shape.
    """
    from flashinfer.gemm import gemm_base as gb

    m, k = q_input.shape
    n, wk = q_weight.shape
    if wk != k:
        raise ValueError("A and B K dimensions differ")
    a, b = q_input.contiguous(), q_weight.contiguous().t()
    sa = _swizzled_scale_bytes(input_scale, m, k, scale_layout)
    sb = _swizzled_scale_bytes(weight_scale, n, k, scale_layout)
    out = torch.empty((m, n), dtype=out_dtype, device=a.device)
    workspace = gb._get_cache_buf(
        "mm_mxfp8_workspace", gb.DEFAULT_WORKSPACE_SIZE, a.device
    )
    major, minor = torch.cuda.get_device_capability(a.device)
    if backend == "cute-dsl":
        native = getattr(gb, "_use_sm107_mxfp8_cute_dsl", None)
        if native is not None and native(major, minor, a, b, out):
            runner = gb._cute_dsl_gemm_mxfp8_sm107_runner(out_dtype)
        else:
            runner = gb._cute_dsl_gemm_mxfp8_runner(major, minor, True, out_dtype)
    elif backend == "cutlass":
        runner = gb.get_cutlass_mxfp8_gemm_module(major).cutlass_mxfp8_gemm_runner()
    elif backend == "cudnn":
        runner = gb._cudnn_mm_mxfp8_runner()
    else:
        raise ValueError(f"Explicit tactic adapter does not support {backend}")
    inputs = [a, b, sa, sb, out_dtype, out, workspace]
    tactics = runner.get_valid_tactics(inputs, None)
    calls = []
    for index, tactic in enumerate(tactics):
        def run(tactic=tactic):
            runner(inputs=inputs, tactic=tactic)

        calls.append(
            GemmCall(
                f"flashinfer_{backend}_tactic{index}",
                run,
                out,
                {"backend": backend, "runner": type(runner).__name__, "tactic": tactic},
            )
        )
    return calls
