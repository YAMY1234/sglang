"""GLM-5.2 TP1 prefill. FlashInfer 0.7.3 mm_mxfp8 CuTe runners, bypassing autotune."""

from functools import cache

import torch

# Fastest tile of a sweep at M=16384 on GB300 (o_proj 1090 us, FlashInfer's untuned default 1800, BF16 1843).
# SM107: fastest of the same sweep on VR200 (o_proj 365 us, FlashInfer's selector 387, BF16 983).
_SM103_WIDE = ((256, 256), (2, 1), True, False, 1)
_SM103 = {
    (2624, 6144): ((128, 256), (1, 2), True, False, 1),
    (6144, 2048): ((256, 192), (2, 1), True, False, 1),
    (24576, 6144): ((256, 256), (2, 2), False, False, 1),
}
_SM107 = {
    (2624, 6144): ((512, 256), (4, 1), False, 256),
    (16384, 2048): ((256, 256), (2, 1), True, 256),
    (6144, 16384): ((512, 256), (4, 1), False, 256),
    (4096, 6144): ((512, 256), (2, 1), True, 256),
    (6144, 2048): ((256, 256), (2, 1), True, 256),
    (24576, 6144): ((512, 256), (4, 1), False, 256),
    (6144, 12288): ((256, 256), (1, 4), False, 128),
}


@cache
def _quant_module():
    from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args
    from sglang.kernels.ops.layernorm.norm import _schedule_rmsnorm

    small, large, _ = _schedule_rmsnorm(6144, 2, True)
    plain = _schedule_rmsnorm(6144, 2, False)[0]
    pdl = is_arch_support_pdl()
    wrappers = [("quant", "glm_fp8_quant")]
    for name, mode, schedule in (
        ("norm", "PLAIN", plain),
        ("add_small", "FUSED_ADD", small),
        ("add_large", "FUSED_ADD", large),
    ):
        args = make_cpp_args(mode, schedule.threads_per_row, pdl)
        wrappers.append((name, f"glm_fp8_norm<{args}>"))

    return load_jit(
        "glm_fp8_dense",
        str(pdl),
        cuda_files=["elementwise/rmsnorm.cuh", "gemm/glm_fp8_dense.cuh"],
        cuda_wrappers=wrappers,
    )


def empty_input(x):
    m, k = x.shape
    return (
        x.new_empty((m, k), dtype=torch.float8_e4m3fn),
        x.new_empty(((m + 127) // 128 * k,), dtype=torch.int32),
    )


def quantize(x):
    if x.stride(1) != 1 or x.stride(0) % 16 or x.storage_offset() % 16:
        x = x.clone(memory_format=torch.contiguous_format)
    q, scale = empty_input(x)
    _quant_module().quant(x, q, scale)
    return q, scale


def norm_quant(x, weight, eps, residual):
    from sglang.kernels.ops.layernorm.norm import _schedule_rmsnorm

    mod = _quant_module()
    if residual is None:
        out = torch.empty_like(x)
        run = mod.norm
    else:
        out = x
        threshold = _schedule_rmsnorm(6144, 2, True)[2]
        run = mod.add_small if x.size(0) <= threshold else mod.add_large
    # Indexer and router still read BF16. Keep the operand on this activation only.
    q, scale = empty_input(x)
    run(x, weight, out, residual, q, scale, eps)
    out._glm_fp8_operand = (q, scale)
    return out if residual is None else (out, residual)


class GlmFp8Linear:
    def __init__(self, layer):
        from flashinfer.gemm import gemm_base

        weight = layer.weight
        sm = torch.cuda.get_device_capability(weight.device)
        if sm == (10, 7):
            self.runner = gemm_base._cute_dsl_gemm_mxfp8_sm107_runner(torch.bfloat16)
            self.tactic = _SM107[tuple(weight.shape)]
        else:
            self.runner = gemm_base._cute_dsl_gemm_mxfp8_runner(
                *sm, True, torch.bfloat16
            )
            self.tactic = _SM103.get(tuple(weight.shape), _SM103_WIDE)
        # Both runners compile with symbolic M, N and K. Also prime the device alpha.
        self.apply(layer, weight.new_zeros((128, weight.size(1)), dtype=torch.bfloat16))

    def apply(self, layer, x, bias=None):
        out = x.new_empty((x.size(0), layer.weight.size(0)), dtype=torch.bfloat16)
        return self.apply_into(layer, x, out)

    def apply_into(self, layer, x, out, bias=None):
        if x.size(0) == 0:
            return out
        if hasattr(x, "_glm_fp8_operand"):
            a, sa = x._glm_fp8_operand
            del x._glm_fp8_operand
        else:
            a, sa = quantize(x)
        self.runner.forward(
            [a, layer.weight.T, sa, layer.glm_fp8_scale, torch.bfloat16, out, None],
            tactic=self.tactic,
        )
        return out
