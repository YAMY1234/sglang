# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Kimi-K3.1 load-time MXFP8 for the shared experts and the KDA projections.

Under ``SGLANG_K31_BASISB_MXFP8`` those linears load the BF16 checkpoint and
cast it to MXFP8 after loading, with ModelOpt MXFP8QTensor numerics, so the
served weights equal the TRT-LLM mixed checkpoint byte for byte.
"""

import logging
import os
from functools import lru_cache
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import (
    mxfp8_quantize_modelopt,
    resolve_mxfp8_dense_gemm_backend,
)
from sglang.srt.utils.common import log_info_on_rank0

logger = logging.getLogger(__name__)


# FlashInfer's MXFP8 GEMM rejects n < 128 (KDA b_proj: 96 rows, 24 per rank at TP4);
# such weights get zero rows (scale byte 0) and the output is sliced back.
_MIN_N = 128


class _BasisBMxfp8LinearMethod(Fp8LinearMethod):
    def _mxfp8_weight_cast(self, weight: torch.Tensor):
        qweight, scale = mxfp8_quantize_modelopt(weight)
        n = qweight.shape[0]
        if n >= _MIN_N:
            return qweight, scale
        q_pad = qweight.new_zeros((_MIN_N, qweight.shape[1]), dtype=torch.uint8)
        q_pad[:n] = qweight.view(torch.uint8)
        s_pad = scale.new_zeros((_MIN_N, scale.shape[1]))
        s_pad[:n] = scale
        return q_pad.view(torch.float8_e4m3fn), s_pad

    def apply(self, layer, x, bias=None):
        out = super().apply(layer, x, bias=bias)
        n = layer.output_size_per_partition
        return out if out.shape[-1] == n else out[..., :n]

    def apply_into(self, layer, x, output, bias=None):
        # SP o_proj writes into K3's symmetric buffer; FlashInfer's MXFP8 GEMM
        # has no out= here, so this costs one [rows, hidden] copy.
        output.copy_(self.apply(layer, x, bias=bias))
        return output


class _BasisBMxfp8Config(Fp8Config):
    def __init__(self) -> None:
        super().__init__(is_checkpoint_fp8_serialized=False, use_mxfp8=True)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase

        assert isinstance(layer, LinearBase), prefix
        if os.environ.get("K31PF_R1210_GEMM", "0") == "1":
            from sglang.srt.models.kimi_k3_gemm_tactics import (
                PINS,
                R1210BasisBMxfp8LinearMethod,
            )

            if any(prefix.endswith(suffix) for suffix in PINS):
                return R1210BasisBMxfp8LinearMethod(self, prefix)
        return _BasisBMxfp8LinearMethod(self)


def k31_basisb_linear_config(
    quant_config: Optional[QuantizationConfig],
) -> Optional[QuantizationConfig]:
    """The config for a linear in the basis-B set: online MXFP8 when the switch is on."""
    if not envs.SGLANG_K31_BASISB_MXFP8.get():
        return quant_config
    _log_engaged()
    return _BasisBMxfp8Config()


@lru_cache(maxsize=1)
def _log_engaged() -> None:
    kda = "q/k/v/g (b/f_a/o BF16)" if k31_basisb_kda_qkvg_only() else "q/k/v/g/b/f_a/o"
    log_info_on_rank0(
        logger,
        f"K3.1 basis B ENGAGED: shared experts and KDA {kda} load BF16 and "
        "cast to MXFP8 (ModelOpt MXFP8QTensor numerics), dense backend "
        f"{resolve_mxfp8_dense_gemm_backend().name}",
    )


def k31_basisb_enabled() -> bool:
    return envs.SGLANG_K31_BASISB_MXFP8.get()


def k31_basisb_kda_qkvg_only() -> bool:
    return k31_basisb_enabled() and envs.SGLANG_K31_BASISB_KDA_QKVG_ONLY.get()


# K31PO_BBX (default off): the basis-B cast above, applied to dense linears that
# basis B leaves BF16. Tokens: qkva (MLA fused q_a + kv_a), qb (MLA q_b), g (MLA
# output gate), o (MLA o_proj), lat (latent MoE down / up), l1 (dense FFN
# layers); mla = qkva,qb,g,o. '<token>:w' (not l1) keeps the linear BF16 and loads
# the dequantized MXFP8 cast: the same weight values with the BF16 kernels. Both
# roles must load the same values, e.g. prefill mla,lat and decode mla:w,lat:w.
_K31PO_BBX_TOKENS = frozenset({"qkva", "qb", "g", "o", "lat", "l1"})
_K31PO_BBX_W_TOKENS = frozenset({"qkva", "qb", "g", "o", "lat"})
_K31PO_BBX_ALIASES = {"mla": ("qkva", "qb", "g", "o")}
# Calls per token in this process (eager and capture calls; graph replays do not count).
K31PO_BBX_CALLS = {}
# Linears given the ':w' values in this process, per token.
K31PO_BBX_W_CAST = {}
_K31PO_BBX_NOTED = set()


def k31po_bbx_parts(value: Optional[str] = None) -> frozenset:
    """The tokens of K31PO_BBX ('qb', 'qb:w', ...); an unknown token raises."""
    if value is None:
        import os

        value = os.environ.get("K31PO_BBX", "")
    parts = set()
    for tok in value.split(","):
        tok = tok.strip()
        if tok in ("", "0"):
            continue
        base, form = (tok[:-2], ":w") if tok.endswith(":w") else (tok, "")
        names = _K31PO_BBX_ALIASES.get(base, (base,))
        known = _K31PO_BBX_W_TOKENS if form else _K31PO_BBX_TOKENS
        if not all(n in known for n in names):
            raise ValueError(f"K31PO_BBX: unknown token {tok!r} in {value!r}")
        parts.update(n + form for n in names)
    both = sorted(p for p in parts if p + ":w" in parts)
    if both:
        raise ValueError(f"K31PO_BBX: {both} given both plain and ':w' in {value!r}")
    return frozenset(parts)


def k31po_bbx_has(names: str) -> bool:
    """Whether K31PO_BBX holds any of the comma-separated tokens in names."""
    return bool(k31po_bbx_parts() & k31po_bbx_parts(names))


def k31po_bbx_note(key: str, msg: str) -> None:
    """Log msg once per key in this process (every rank)."""
    if key not in _K31PO_BBX_NOTED:
        _K31PO_BBX_NOTED.add(key)
        logger.info(msg)


def k31po_bbx_mla_guard(parallel, parts: Optional[frozenset] = None) -> None:
    """Refuse MXFP8 qb / o where a decode path would mishandle them (the ':w'
    forms stay BF16 and are fine there)."""
    parts = k31po_bbx_parts() if parts is None else parts
    mx = sorted(parts & {"qb", "o"})
    if mx and parallel.enable_cp_decode_attn_tp and parallel.attn_cp_size > 1:
        raise ValueError(
            f"K31PO_BBX {mx} with CP decode attention TP: its decode slicing leaves "
            "weight_scale_inv_swizzled unsliced (wrong output); use the ':w' form"
        )
    if "qb" in parts and parallel.dcp_replicate_q_proj:
        raise ValueError(
            "K31PO_BBX qb with --dcp-replicate-q-proj: the replicated-Q gather "
            "skips an MXFP8 q_b; use qb:w"
        )


def k31po_bbx_w_cast(weight: torch.Tensor) -> torch.Tensor:
    """BF16 values of the basis-B MXFP8 cast: e4m3 x 2^(E8M0 - 127) per 32 along K."""
    qweight, scale_u8 = mxfp8_quantize_modelopt(weight)
    n, k = qweight.shape
    descale = torch.exp2(scale_u8.float() - 127.0).unsqueeze(-1)
    deq = qweight.float().view(n, k // 32, 32) * descale
    return deq.view(n, k).to(torch.bfloat16)


def k31po_bbx_w_tag(module: torch.nn.Module, part: str, prefix: str) -> None:
    """Mark a BF16 linear for the ':w' values (k31po_bbx_w_apply at post-load)."""
    assert part.endswith(":w") and part in k31po_bbx_parts(), part
    module.k31po_bbx_w = part
    module.k31po_bbx_prefix = prefix
    k31po_bbx_note(
        "engaged " + part,
        f"K31PO_BBX ENGAGED part={part}: loads BF16, then the dequantized MXFP8 "
        "cast at post-load (BF16 kernels)",
    )


def k31po_bbx_w_apply(model: torch.nn.Module) -> dict:
    """Write the ':w' values into every tagged linear in place, so the views and
    merged buffers taken after this see them."""
    counts = {}
    for name, module in model.named_modules():
        part = getattr(module, "k31po_bbx_w", None)
        if part is None:
            continue
        weight = module.weight
        if weight.dtype != torch.bfloat16 or weight.dim() != 2:
            raise ValueError(
                f"K31PO_BBX {part}: {name} weight is {weight.dtype} "
                f"{tuple(weight.shape)}, not 2-D BF16"
            )
        weight.data.copy_(k31po_bbx_w_cast(weight.data))
        counts[part] = counts.get(part, 0) + 1
        K31PO_BBX_W_CAST[part] = K31PO_BBX_W_CAST.get(part, 0) + 1
    for part, n in sorted(counts.items()):
        logger.info(f"K31PO_BBX cast part={part} modules={n}")
    return counts


class _K31PoBbxMxfp8LinearMethod(_BasisBMxfp8LinearMethod):
    def __init__(self, quant_config, part: str, prefix: str):
        super().__init__(quant_config)
        self.k31po_part = part
        self.k31po_prefix = prefix

    def process_weights_after_loading(self, layer) -> None:
        super().process_weights_after_loading(layer)
        k31po_bbx_note(
            "cast " + self.k31po_part,
            f"K31PO_BBX cast part={self.k31po_part} prefix={self.k31po_prefix} "
            f"weight={tuple(layer.weight.shape)} {layer.weight.dtype}",
        )

    def apply(self, layer, x, bias=None):
        n = K31PO_BBX_CALLS.get(self.k31po_part, 0) + 1
        K31PO_BBX_CALLS[self.k31po_part] = n
        if n == 1:
            rows = x.shape[0] if isinstance(x, torch.Tensor) else "?"
            k31po_bbx_note(
                "run " + self.k31po_part,
                f"K31PO_BBX run part={self.k31po_part} prefix={self.k31po_prefix} "
                f"rows={rows}",
            )
        return super().apply(layer, x, bias=bias)


class _K31PoBbxMxfp8Config(_BasisBMxfp8Config):
    def __init__(self, part: str) -> None:
        super().__init__()
        self.k31po_part = part

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase

        assert isinstance(layer, LinearBase), prefix
        return _K31PoBbxMxfp8LinearMethod(self, self.k31po_part, prefix)


def k31po_bbx_mx_config(part: str) -> QuantizationConfig:
    """The basis-B MXFP8 config for one K31PO_BBX token."""
    assert part in _K31PO_BBX_TOKENS, part
    k31po_bbx_note(
        "engaged " + part,
        f"K31PO_BBX ENGAGED part={part}: loads BF16 and casts to MXFP8 "
        "(basis-B ModelOpt MXFP8QTensor numerics)",
    )
    return _K31PoBbxMxfp8Config(part)
