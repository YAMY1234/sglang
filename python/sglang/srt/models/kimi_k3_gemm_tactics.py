# Copyright 2023-2024 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""Default-off Kimi dense tactics measured on Rubin for M=16384.

Set K31PF_R1210_GEMM=1 before constructing the model. The Basis-B config then
installs this subclass; with the variable off it returns its original method.
The smoke test can toggle _ENABLED on the already constructed model to compare
both paths using identical weights and inputs. No precision or quantizer changes.
"""

import os

import torch

from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
from sglang.srt.models.kimi_k3_basisb import _BasisBMxfp8LinearMethod

_ENABLED = os.environ.get("K31PF_R1210_GEMM", "0") == "1"

# suffix: (N, K, cuBLASLt 13.8 descriptor). These are measured pins, not tuning
# hints. Add only descriptors validated by paired timing and output comparison.
PINS = {
    ".self_attn.f_a_proj": (
        128,
        7168,
        "00000014000000420000000100000024000000000000000000100000000000000001"
        "fef1000000010000001c0000001c00000044000e000e0000000000000000",
    ),
    ".self_attn.b_proj": (
        128,
        7168,
        "00000014000000420000000100000024000000000000000000100000000000000001"
        "fef1000000010000001c0000001c00000044000e000e0000000000000000",
    ),
}

PINS_BF16 = {
    ".self_attn.g_proj": (
        12288,
        7168,
        "000000e800000042000000010000002300000000000000000005000000000002"
        "0001fef1000000010000000e0000000e00000044000e000e0000000000000000",
    ),
    ".self_attn.o_proj": (
        7168,
        12288,
        "0000020100000042000000010000002300000000000000000005000000000002"
        "0001fef1000000010000000e0000000e00000044000e000e0000000000000000",
    ),
    ".mlp.routed_expert_down_proj": (
        3584,
        7168,
        "0000023a000000420000000100000023000000000000000000050000000000020001"
        "fef1000000010000000e0000000e00000044000e000e0000000000000000",
    ),
    ".self_attn.f_b_proj": (
        12288,
        128,
        "00000017000000420000000100000023000000000000000000060000000000030001"
        "fef1000000010000000e0000000e00000044000e000e0000000000000000",
    ),
    ".self_attn.fused_qkv_a_proj_with_mqa": (
        2112,
        7168,
        "000001e3000000420000000100000023000000000000000000050000000000020001"
        "fef1000000010000000e0000000e00000044000e000e0000000000000000",
    ),
}

# Eager/capture engagement counters; CUDA graph replays do not run Python.
CALLS = {}
PREFIX_CALLS = {}


def install_bf16_tactics(root, prefix=""):
    """Install only measured BF16 projections after weights load, once each.

    ``prefix`` names a standalone smoke's root module, e.g.
    ``model.layers.15.self_attn``. A full model passes the default empty prefix.
    Existing Linear.forward/reduction wrappers remain in place, as do
    original apply_into and apply_with_addend paths.
    """
    if os.environ.get("K31PF_R1210_GEMM", "0") != "1":
        return []
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    installed = []
    for relative, linear in root.named_modules():
        name = ".".join(part for part in (prefix, relative) if part)
        suffix = next((key for key in PINS_BF16 if name.endswith(key)), None)
        if suffix is None:
            continue
        method = getattr(linear, "quant_method", None)
        weight = getattr(linear, "weight", None)
        if (
            type(method) is not UnquantizedLinearMethod
            or getattr(method, "_r1210_bf16_installed", False)
            or weight is None
            or weight.dtype != torch.bfloat16
            or tuple(weight.shape) != PINS_BF16[suffix][:2]
            or getattr(linear, "bias", None) is not None
        ):
            continue
        original = method.apply

        def apply(layer, x, bias=None, *, original=original, name=name, suffix=suffix):
            output = _try_bf16(layer, x, bias, name, suffix) if _ENABLED else None
            return original(layer, x, bias=bias) if output is None else output

        method.apply = apply
        method._r1210_bf16_installed = True
        installed.append(name)
    if os.environ.get("K31PF_R1210_QABS", "0") == "1":
        from sglang.srt.models.kimi_k3_qabs_tactic import install_qabs_tactics

        installed.extend(install_qabs_tactics(root, prefix))
    return installed


def _try_bf16(layer, x, bias, prefix, suffix):
    n, k, descriptor = PINS_BF16[suffix]
    if (
        bias is not None
        or not isinstance(x, torch.Tensor)
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or not x.is_contiguous()
        or x.shape[-1] != k
        or x.numel() // k != 16384
        or layer.weight.dtype != torch.bfloat16
        or tuple(layer.weight.shape) != (n, k)
        or not layer.weight.is_contiguous()
        or torch.cuda.get_device_capability(x.device) != (10, 7)
    ):
        return None
    from sglang.kernels.ops.gemm.kimi_r1210_lt import bf16_mm, module

    if module().lt_version() // 100 != 1308:
        return None
    output = bf16_mm(x.view(-1, k), layer.weight, descriptor)
    CALLS[suffix] = CALLS.get(suffix, 0) + 1
    PREFIX_CALLS[prefix] = PREFIX_CALLS.get(prefix, 0) + 1
    return output.view(*x.shape[:-1], n)


class R1210BasisBMxfp8LinearMethod(_BasisBMxfp8LinearMethod):
    def __init__(self, quant_config, prefix):
        super().__init__(quant_config)
        self.r1210_prefix = prefix

    def apply(self, layer, x, bias=None):
        output = _try_apply(self, layer, x, bias) if _ENABLED else None
        if output is None:
            return super().apply(layer, x, bias=bias)
        n = layer.output_size_per_partition
        return output if output.shape[-1] == n else output[..., :n]


def _try_apply(method, layer, x, bias):
    suffix = next((key for key in PINS if method.r1210_prefix.endswith(key)), None)
    if suffix is None or bias is not None:
        return None
    n, k, descriptor = PINS[suffix]
    if (
        method.use_marlin
        or not method.use_mxfp8
        or method.mxfp8_dense_backend is None
        or not method.mxfp8_dense_backend.is_flashinfer_cutedsl()
        or method.mxfp8_prefill_autotune_min_tokens is not None
        or tuple(layer.weight.shape) != (n, k)
        or layer.weight.dtype != torch.float8_e4m3fn
    ):
        return None
    prepared = isinstance(x, Mxfp8SwizzledInput)
    if prepared:
        data, scale = x
    elif isinstance(x, torch.Tensor) and x.dtype == torch.bfloat16:
        data, scale = x, None
    else:
        # A plain tuple may contain a different scale layout; retain its
        # existing parent dispatch rather than reinterpret its bytes.
        return None
    if (
        not data.is_cuda
        or data.shape[-1] != k
        or data.numel() // k != 16384
        or not data.is_contiguous()
        or torch.cuda.get_device_capability(data.device) != (10, 7)
    ):
        return None
    from sglang.srt.layers.quantization import fp8_utils

    if fp8_utils._K31PO_MX107 != ("cublas", 0):
        return None
    from sglang.kernels.ops.gemm.kimi_r1210_lt import module, mxfp8_mm

    if module().lt_version() // 100 != 1308:
        return None
    if scale is None:
        data, scale = fp8_utils.flashinfer_mxfp8_quantize(
            data.view(-1, k), is_sf_swizzled_layout=True, alignment=32
        )
    else:
        data = data.view(-1, k)
    weight_scale = layer.weight_scale_inv_swizzled
    scale_dtypes = (torch.uint8, torch.float8_e8m0fnu)
    if (
        data.dtype != torch.float8_e4m3fn
        or scale.dtype not in scale_dtypes
        or weight_scale.dtype not in scale_dtypes
    ):
        return None
    output = mxfp8_mm(data, layer.weight, scale, weight_scale, descriptor)
    CALLS[suffix] = CALLS.get(suffix, 0) + 1
    PREFIX_CALLS[method.r1210_prefix] = PREFIX_CALLS.get(method.r1210_prefix, 0) + 1
    shape = x.data.shape if prepared else x.shape
    return output.view(*shape[:-1], n)
