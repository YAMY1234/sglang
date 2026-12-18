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
        # KDAMX (SGLANG_K31_KDAMX): the raw GEMM writes into output instead.
        if bias is None and k31_kdamx_enabled() and _kdamx_mm_into(self, layer, x, output):
            return output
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
        if k31pf_dmx4_enabled():
            method = _K31PfDmx4LinearMethod(self)
            method.k31pf_prefix = prefix
            return method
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


# --- KDAMX v0.2 (default off: SGLANG_K31_KDAMX). Modified by NVIDIA. -----------------------------
# Per-process counters of the KDAMX paths (path proof); read by units and smoke readers. The in-proj
# counters count Python calls (eager calls and CUDA-graph captures, not replays).
KDAMX_STATS = {
    "inproj_merged_layers": 0,
    "inproj_first_call_captured": 0,
    "inproj_side_calls": 0,
    "inproj_serial_calls": 0,
    "o_out_calls": 0,
    "o_out_declined": 0,
    "side_pinned_calls": 0,
}
_KDAMX_SEEN: set = set()


def _kdamx_log_once(tag: str, msg: str) -> None:
    if tag in _KDAMX_SEEN:
        return
    _KDAMX_SEEN.add(tag)
    logger.info("K31_KDAMX v0.2r3k24 %s: %s", tag, msg)


@lru_cache(maxsize=1)
def k31_kdamx_enabled() -> bool:
    """The word, on basis B with q/k/v/g, b, f_a and o in MXFP8, on a cc 10.7 GPU."""
    if not envs.SGLANG_K31_KDAMX.get():
        return False
    ok_dev = torch.cuda.is_available()
    cc = torch.cuda.get_device_capability() if ok_dev else None
    name = torch.cuda.get_device_name() if ok_dev else "none"
    if not k31_basisb_enabled() or k31_basisb_kda_qkvg_only() or cc != (10, 7):
        _kdamx_log_once(
            "DECLINED",
            "needs SGLANG_K31_BASISB_MXFP8=1 without SGLANG_K31_BASISB_KDA_QKVG_ONLY "
            f"on cc 10.7 (device {name}, cc {cc})",
        )
        return False
    _kdamx_log_once("ENGAGED", f"device {name}, cc {cc}")
    return True


def _kdamx_decline(tag: str, msg: str):
    _kdamx_log_once("DECLINE " + tag, msg)
    return None


def k31_kdamx_sp_off() -> bool:
    """False under Megatron LayerNorm SP (layernorm_sp: prefill only, allowlisted architectures; KimiK3 is not one),
    where ColumnParallelLinear.forward would all-gather its input: KDAMX calls the methods directly, so it declines there."""
    from sglang.srt.runtime_context import get_forward

    return not get_forward().sp_active


_KDAMX_GEMM_OP = "mxfp8_gemm"  # FlashInfer's custom_op name of the MXFP8 GEMM (its tuner prints 'Tuning mxfp8_gemm')


def k31_kdamx_side_apply(method, layer, x_q):
    """KDAMX r3: the merged [f_a | b_pad] GEMM on FlashInfer's fallback (heuristic) tactic, unless SGLANG_K31_KDAMX_PIN=0.
    The autotuner times this N 256 GEMM alone, where its tactics tie, and can pick one that slows the q/k/v/g GEMM running
    beside it on the main stream (wcore kqf1c, M). skip_ops covers only this call; nested inside a startup autotune(True)
    the tuning mode stays on for every other GEMM (reference-counted). Same bytes in, same bits out."""
    if not envs.SGLANG_K31_KDAMX_PIN.get():
        return method.apply(layer, x_q, None)
    from flashinfer.autotuner import autotune

    with autotune(False, skip_ops={_KDAMX_GEMM_OP}):
        out = method.apply(layer, x_q, None)
    KDAMX_STATS["side_pinned_calls"] += 1
    _kdamx_log_once("PATH side_pinned", f"merged side GEMM on the fallback tactic (rows {out.shape[0]})")
    return out


def k31_kdamx_quantize(x: torch.Tensor):
    """The (q, swizzled scales) pair FlashInfer's MXFP8 linear builds itself for a BF16 input."""
    from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

    return flashinfer_mxfp8_quantize(x, is_sf_swizzled_layout=True, alignment=32)


def k31_kdamx_merge_bfa(attn):
    """One MXFP8 buffer for KDA's [f_a | b_pad] in-proj (KDAMX v0.2).

    Runs on a layer's first eager call, after the load-time cast. Both parts
    have 128 rows (b is already zero-padded to 128), so the swizzled scales of
    the merged buffer are the parts' swizzled scales back to back (checked,
    fail closed); f_a / b weights and scales become views of the merged
    tensors. A first call under CUDA-graph capture or torch.compile declines
    for good: re-pointing the weights after a capture would leave that graph
    reading freed memory. Returns (stand-in layer, f_a rows) or None (logged)."""
    from types import SimpleNamespace

    if torch.cuda.is_current_stream_capturing() or torch.compiler.is_compiling():
        KDAMX_STATS["inproj_first_call_captured"] += 1
        return _kdamx_decline(
            "capture",
            "first in-proj call under CUDA-graph capture / torch.compile: the layer stays unmerged "
            "(run an eager forward, e.g. the startup autotune pass, before capture)",
        )
    q = attn.fused_qkvg_proj
    mods = [attn.f_a_proj, attn.b_proj]
    if not all(isinstance(m.quant_method, _BasisBMxfp8LinearMethod) for m in (q, *mods)):
        return _kdamx_decline("method", "a KDA in-proj linear is not the basis-B MXFP8 method")
    if any(getattr(m, "bias", None) is not None or getattr(m, "gather_output", False) for m in (q, *mods)):
        # the forward calls the methods directly: no bias add, no output all-gather
        return _kdamx_decline("module", "a KDA in-proj linear has a bias or gathers its output")
    for m in (q, *mods):
        backend = m.quant_method.mxfp8_dense_backend
        if backend is None or not backend.is_flashinfer_cutedsl():
            return _kdamx_decline("backend", f"MXFP8 dense backend {getattr(backend, 'name', None)} is not CuTe-DSL")
    ws = [m.weight.data for m in mods]
    ss = [m.weight_scale_inv.data for m in mods]
    zs = [getattr(m, "weight_scale_inv_swizzled", None) for m in mods]
    rows = [w.shape[0] for w in ws]
    if (
        any(w.dtype != torch.float8_e4m3fn or w.dim() != 2 or not w.is_contiguous() for w in ws)
        or len({w.shape[1] for w in ws} | {q.weight.shape[1]}) != 1
        or any(r % 128 for r in rows)
        or any(s.dtype != torch.uint8 or tuple(s.shape) != (r, ws[0].shape[1] // 32) for s, r in zip(ss, rows))
        or any(z is None or not z.is_contiguous() for z in zs)
    ):
        return _kdamx_decline("shape", f"[f_a | b] rows {rows} / dtypes / scale shapes not mergeable")
    from flashinfer import block_scale_interleave

    merged_w = torch.cat([w.view(torch.uint8) for w in ws], dim=0).view(torch.float8_e4m3fn)
    merged_s = torch.cat(ss, dim=0).contiguous()
    merged_z = block_scale_interleave(merged_s).contiguous()
    zoff, zviews = 0, []
    for z in zs:
        n = z.numel()
        zv = merged_z.view(-1)[zoff : zoff + n].view(z.shape)
        if not torch.equal(zv.view(torch.uint8), z.view(torch.uint8)):
            # fail closed: the merged swizzle is not the parts back to back
            return _kdamx_decline("swizzle", f"merged swizzled scales differ from the parts (rows {rows})")
        zviews.append(zv)
        zoff += n
    if zoff != merged_z.numel():
        return _kdamx_decline("swizzle", f"merged swizzled size {merged_z.numel()} != parts {zoff}")
    off = 0
    for m, r, zv in zip(mods, rows, zviews):
        m.weight.data = merged_w[off : off + r]
        m.weight_scale_inv.data = merged_s[off : off + r]
        if isinstance(m.weight_scale_inv_swizzled, torch.nn.Parameter):
            m.weight_scale_inv_swizzled.data = zv
        else:
            m.weight_scale_inv_swizzled = zv
        off += r
    layer = SimpleNamespace(
        weight=merged_w,
        weight_scale_inv=merged_s,
        weight_scale_inv_swizzled=merged_z,
        output_size_per_partition=off,
    )
    KDAMX_STATS["inproj_merged_layers"] += 1
    _kdamx_log_once("MERGED", f"KDA [f_a | b_pad] rows {rows} -> one N {off} GEMM; q/k/v/g shares the quantize")
    return layer, rows[0]


def _kdamx_mm_into(method, layer, x, output) -> bool:
    """MXFP8 GEMM written straight into output; False (logged) leaves the copy path."""
    backend = method.mxfp8_dense_backend
    n = layer.weight.shape[0]
    why = None
    if backend is None or not backend.is_flashinfer_cutedsl():
        why = "backend"
    elif method.mxfp8_prefill_autotune_min_tokens is not None:
        why = "prefill_autotune_pin"
    elif torch.compiler.is_compiling():
        why = "compiling"
    elif type(x) is not torch.Tensor or x.dtype != torch.bfloat16 or x.dim() < 2:
        why = "input"
    elif getattr(layer, "output_size_per_partition", n) != n:
        why = "padded_n"
    elif (
        output.dtype != torch.bfloat16
        or not output.is_contiguous()
        or output.numel() != (x.numel() // x.shape[-1]) * n
    ):
        why = "output"
    if why is not None:
        KDAMX_STATS["o_out_declined"] += 1
        _kdamx_log_once("DECLINE o_out " + why, f"apply_into keeps the copy ({why})")
        return False
    from flashinfer import mm_mxfp8

    x2 = x.view(-1, x.shape[-1])
    q, sf = k31_kdamx_quantize(x2)
    z = layer.weight_scale_inv_swizzled
    mm_mxfp8(
        q,
        layer.weight.t(),
        sf,
        z.t() if z.ndim == 2 else z,
        out=output.view(x2.shape[0], n),
        out_dtype=torch.bfloat16,
        use_8x4_sf_layout=False,
        backend="cute-dsl",
    )
    KDAMX_STATS["o_out_calls"] += 1
    _kdamx_log_once("PATH o_out", f"first apply_into with out= (rows {x2.shape[0]}, n {n})")
    return True


# K31PO_BBX (default off): the basis-B cast above, applied to dense linears that
# basis B leaves BF16. Tokens: qkva (MLA fused q_a + kv_a), qb (MLA q_b), g (MLA
# output gate), o (MLA o_proj), lat (latent MoE down / up), l1 (dense FFN
# layers); mla = qkva,qb,g,o. '<token>:w' keeps the linear BF16 and loads
# the dequantized MXFP8 cast: the same weight values with the BF16 kernels. Both
# roles must load the same values, e.g. prefill mla,lat and decode mla:w,lat:w.
_K31PO_BBX_TOKENS = frozenset({"qkva", "qb", "g", "o", "lat", "l1"})
_K31PO_BBX_W_TOKENS = frozenset({"qkva", "qb", "g", "o", "lat", "l1"})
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
        if k31pf_dmx4_enabled():
            return _K31PfDmx4BbxLinearMethod(self, self.k31po_part, prefix)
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


# --- K31PF_DENSE_MXFP4 v0.4 (default off; P only; prefill-k PFKG284.34). Modified by NVIDIA. ----------------------------
# Under K31PF_DENSE_MXFP4=1 a basis-B or K31PO_BBX linear whose (N, K) passes k31pf_dmx4_pick loads BF16, casts the
# weight to MXFP4 after loading (E2M1 values, one UE8M0 scale per 32 along K: flashinfer fp4_quantize, sf_use_ue8m0,
# global scale 1), casts each BF16 input the same way (or takes a prequantized Mxfp4SwizzledInput) and runs flashinfer
# mm_fp4 on the CuTe-DSL backend. The other linears (KDA b 96 rows and f_a 128 rows, where FP4 measured 3.7-4.1x slower
# than MXFP8, dmx4c) run BF16, the checkpoint's own precision (K31PF_DMX4_SMALL=bf16, the default), or today's MXFP8
# method (=mx8). An MXFP4 or BF16 linear reports no MXFP8 backend, so the MXFP8 input producers (K31PO_MXQ1, F2', KONF-P,
# FVR_MXO, KDAMX), which all test accepts_mxfp8_swizzled_input or the backend, decline for it and hand it BF16; a
# prequantized MXFP8 input raises. K31PF_DMX4_WARM: '' = warm each MXFP4 (N, K) once a process at load over the default
# row list, '0' = off, or a comma list of row counts.
# Precision: MXFP4 W4A4 on dense linears is beyond rule 7's default (LEAD 12-02 21:42:24): RIG ONLY until its own KVV.
from typing import NamedTuple

_K31PF_DMX4_MIN_N = 512  # served N: 96 and 128 stay off FP4; every other served linear has N >= 2112
_K31PF_DMX4_K_ALIGN = 128
_K31PF_DMX4_WARM_DEFAULT = (
    1, 2, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129, 256, 257, 512, 513, 1024, 1025, 2048, 2049, 4096, 4097, 8192,
)
_K31PF_DMX4_SLOW_S = 0.05  # a warm call over 50 ms counts as a compile
# Below this many rows the input cast stays fp4_quantize: in eager its host cost is lower than mx4_quantize's Triton launch, and the
# eager stage-step with the lean GEMM measured fp4_quantize 0.42 / 0.22 ms faster at 129 / 1,000 rows, mx4_quantize 0.35 / 1.20 ms
# faster at 4,096 / 16,384 rows (dmx4lc1a, 12-02); the cut between 1,000 and 4,096 is an estimate.
_K31PF_DMX4_MX4_MIN_ROWS = 2048
# Per-process counters (path proof for units and smoke readers; eager and capture calls, not graph replays).
K31PF_DMX4_STATS = {
    "fp4_layers": 0, "bf16_layers": 0, "mx8_layers": 0, "fp4_casts": 0,
    "fp4_calls": 0, "fp4_prequant_calls": 0, "bf16_calls": 0, "mx4_casts": 0, "fi_casts": 0,
    "fp4_into_direct": 0, "fp4_into_copy": 0, "bf16_into_direct": 0, "bf16_into_copy": 0,
    "warm_shapes": 0, "warm_calls": 0, "warm_slow_calls": 0, "warm_ms": 0.0,
}
_K31PF_DMX4_NOTED = set()
_K31PF_DMX4_WARMED = set()


def _k31pf_dmx4_parse():
    import os

    value = os.environ.get("K31PF_DENSE_MXFP4", "").strip()
    if value not in ("", "0", "1"):
        raise ValueError(f"K31PF_DENSE_MXFP4: {value!r} is not 0 or 1")
    small = os.environ.get("K31PF_DMX4_SMALL", "").strip()
    if small not in ("", "bf16", "mx8"):
        raise ValueError(f"K31PF_DMX4_SMALL: {small!r} is not bf16 or mx8")
    warm = os.environ.get("K31PF_DMX4_WARM", "").strip()
    if warm == "":
        rows = _K31PF_DMX4_WARM_DEFAULT
    elif warm == "0":
        rows = ()
    else:
        try:
            rows = tuple(int(r) for r in warm.split(","))
        except ValueError:
            raise ValueError(f"K31PF_DMX4_WARM: {warm!r} is not '', 0 or a comma list of row counts") from None
        if not rows or any(r <= 0 for r in rows):
            raise ValueError(f"K31PF_DMX4_WARM: {warm!r} has a row count <= 0")
    quant = os.environ.get("K31PF_DMX4_QUANT", "").strip()
    if quant not in ("", "mx4", "fi"):
        raise ValueError(f"K31PF_DMX4_QUANT: {quant!r} is not mx4 or fi")
    lean = os.environ.get("K31PF_DMX4_LEAN", "").strip()
    if lean not in ("", "0", "1"):
        raise ValueError(f"K31PF_DMX4_LEAN: {lean!r} is not 0 or 1")
    parts_s = os.environ.get("K31PF_DMX4_PARTS", "").strip()
    if parts_s in ("", "all"):
        parts = None
    else:
        toks = [t.strip() for t in parts_s.split(",")]
        bad = [t for t in toks if t not in _K31PF_DMX4_CLASSES]
        if bad or not toks or len(set(toks)) != len(toks):
            raise ValueError(
                f"K31PF_DMX4_PARTS: {parts_s!r} is not '', 'all' or a comma list of distinct classes from {_K31PF_DMX4_CLASSES}"
            )
        parts = frozenset(toks)
    return value == "1", small or "bf16", rows, quant or "mx4", lean != "0", parts


# v0.4: linear classes by the tail of the role (the prefix with layer numbers replaced by N); first match wins, and the
# tails are disjoint (shared_experts.* never ends in '.mlp.gate_up_proj').
_K31PF_DMX4_CLASS_TAILS = (
    ("kda_in", (".self_attn.fused_qkvg_proj", ".self_attn.b_proj", ".self_attn.f_a_proj")),
    ("mla_in", (".self_attn.fused_qkv_a_proj_with_mqa", ".self_attn.q_b_proj", ".self_attn.g_proj")),
    ("attn_o", (".self_attn.o_proj",)),
    ("sh", (".mlp.shared_experts.gate_up_proj", ".mlp.shared_experts.down_proj")),
    ("lat", (".mlp.routed_expert_down_proj", ".mlp.routed_expert_up_proj")),
    ("dense", (".mlp.gate_up_proj", ".mlp.down_proj")),
)
_K31PF_DMX4_CLASSES = tuple(c for c, _ in _K31PF_DMX4_CLASS_TAILS)


def k31pf_dmx4_class(role: str):
    """The v0.4 linear class of a role string, or None when no tail matches."""
    for cls, tails in _K31PF_DMX4_CLASS_TAILS:
        if any(str(role).endswith(t) for t in tails):
            return cls
    return None


_K31PF_DMX4, _K31PF_DMX4_SMALL, _K31PF_DMX4_WARM_ROWS, _K31PF_DMX4_QUANT, _K31PF_DMX4_LEAN, _K31PF_DMX4_PARTS = (
    _k31pf_dmx4_parse()
)
if _K31PF_DMX4:
    # FlashInfer's mm_fp4 autotune precompiles tactics in a spawn Pool unless this is <= 1 (the image's fi 0.7.2
    # gemm_mm_fp4_cute_dsl.py l.412 / l.440, fisrc1); in the server's process tree its workers die on a circular sglang import
    # and the boot hangs (dmx4ks1, 12-02).
    # With 1, tactics compile in-process on first use. An explicit value set by the launcher wins.
    import os as _k31pf_os

    _k31pf_os.environ.setdefault("FLASHINFER_MM_FP4_CUTE_DSL_COMPILE_WORKERS", "1")


def k31pf_dmx4_enabled() -> bool:
    return _K31PF_DMX4


def k31pf_dmx4_pick(n: int, k: int) -> bool:
    """Whether a linear with N output rows (this partition) and K inputs runs MXFP4."""
    return n >= _K31PF_DMX4_MIN_N and k % _K31PF_DMX4_K_ALIGN == 0


def _k31pf_dmx4_note(key: str, msg: str) -> None:
    if key not in _K31PF_DMX4_NOTED:
        _K31PF_DMX4_NOTED.add(key)
        logger.info("K31PF_DENSE_MXFP4 v0.4 %s", msg)


@lru_cache(maxsize=1)
def _k31pf_dmx4_one(device_index: int) -> torch.Tensor:
    return torch.ones(1, dtype=torch.float32, device=torch.device("cuda", device_index))


@lru_cache(maxsize=1)
def _k31pf_dmx4_has_out() -> bool:
    import inspect

    from flashinfer import mm_fp4

    try:
        return "out" in inspect.signature(mm_fp4).parameters
    except (TypeError, ValueError):
        return False


def k31pf_dmx4_quantize(x: torch.Tensor):
    """(E2M1 bytes [rows, K/2], UE8M0 scales in FlashInfer's 128x4 swizzled layout) of a 2-D BF16 tensor."""
    from flashinfer import fp4_quantize

    return fp4_quantize(
        x,
        _k31pf_dmx4_one(x.device.index),
        sf_vec_size=32,
        sf_use_ue8m0=True,
        is_sf_swizzled_layout=True,
    )


@lru_cache(maxsize=1)
def _k31pf_dmx4_mx4():
    """wkda's mx4_quantize (None under K31PF_DMX4_QUANT=fi or when k31_konfp4 is not in the tree)."""
    if _K31PF_DMX4_QUANT != "mx4":
        return None
    try:
        import hashlib

        from sglang.srt.layers.attention.linear import k31_konfp4 as _kp

        digest = hashlib.md5(open(_kp.__file__, "rb").read()).hexdigest()[:8]
    except Exception as exc:  # noqa: BLE001 -- the fallback is the validated fp4_quantize cast
        _k31pf_dmx4_note("quant", f"QUANT fp4_quantize (k31_konfp4 not importable: {type(exc).__name__})")
        return None
    _k31pf_dmx4_note("quant", f"QUANT mx4_quantize k31_konfp4.py md5 {digest}")
    return _kp.mx4_quantize


def _k31pf_dmx4_act_quant(x2: torch.Tensor):
    """The input cast: mx4_quantize (same bytes as k31pf_dmx4_quantize, U-KONFP4U U5) when available and x2 is contiguous,
    else k31pf_dmx4_quantize. Tiles: wkda KONF4X4 (bt 128 / 8 warps at >= 16,384 rows for 3072 <= K <= 7168, else bt 64 / 4)."""
    mx4 = _k31pf_dmx4_mx4()
    if mx4 is None or not x2.is_contiguous() or x2.shape[0] < _K31PF_DMX4_MX4_MIN_ROWS:
        K31PF_DMX4_STATS["fi_casts"] += 1
        return k31pf_dmx4_quantize(x2)
    K31PF_DMX4_STATS["mx4_casts"] += 1
    rows, k = x2.shape
    bt, nw = (128, 8) if rows >= 16384 and 3072 <= k <= 7168 else (64, 4)
    return mx4(x2, bt=bt, num_warps=nw)


# k31pf_dmx4_lean.py v0.1 (prefill-k PFKG284.21, 12-02 PST, Claude Code; plain ASCII; K3.1 campaign, VR200 internal; RIG ONLY).
# The lean mm_fp4 call for K31PF_DENSE_MXFP4 v0.3 (DESIGN_DMX4_1202.md Addendum 6). apply_dmx4.py v0.3 embeds this code verbatim.
# Why: dmx4h1 (M) timed flashinfer mm_fp4 (cute-dsl) at 55-58 us of host time a call against 14-15 us for the served MXFP8 GEMM;
# cProfile split it into the API decorators (about 20 us), AutoTuner.choose_one (about 38 us under the profiler), the runner build
# (13 us) and the runner's forward (16 us). This call keeps the runner and the tactic choose_one gave, per (device, N, K, tuning
# bucket of M, output contiguity, scale rank), and calls the runner's forward directly; the first call of a key, and every call while the autotuner is in tuning
# mode (which also empties the cache), go through mm_fp4 itself, so the checks, the tuning and the tactic stay FlashInfer's.

_K31PF_LEAN = {"mods": None, "cache": {}, "hit": 0, "miss": 0, "tuning": 0, "full": 0}


def _k31pf_lean_mods():
    from flashinfer.autotuner import AutoTuner
    from flashinfer.gemm import gemm_base as gb

    need = ("_cute_dsl_gemm_fp4_runner", "_get_cache_buf", "DEFAULT_WORKSPACE_SIZE", "get_compute_capability",
            "_MM_FP4_TUNING_CONFIG_128x4")
    missing = [n for n in need if not hasattr(gb, n)]
    if not hasattr(AutoTuner.get(), "is_tuning_mode"):
        missing.append("AutoTuner.is_tuning_mode")
    if missing:
        raise ImportError("K31PF_DENSE_MXFP4 lean mm_fp4: flashinfer lacks " + ", ".join(missing))
    cfg = gb._MM_FP4_TUNING_CONFIG_128x4
    fn = getattr(cfg.dynamic_tensor_specs[0], "map_to_tuning_buckets", None)
    return AutoTuner, gb, cfg, fn


def _k31pf_full_mm(xq, wt, xs, wst, out):
    from flashinfer import mm_fp4

    return mm_fp4(xq, wt, xs, wst, None, torch.bfloat16, out=out, block_size=32, use_8x4_sf_layout=False,
                  backend="cute-dsl", use_nvfp4=False)


def k31pf_lean_mm(xq, wt, xs, wst, out=None):
    """The result of mm_fp4(xq, wt, xs, wst, None, bf16, out=out, block_size=32, backend='cute-dsl', use_nvfp4=False)."""
    L = _K31PF_LEAN
    if out is None:
        out = torch.empty((xq.shape[0], wt.shape[1]), dtype=torch.bfloat16, device=xq.device)
    mods = L["mods"]
    if mods is None:
        try:
            mods = _k31pf_lean_mods()
        except Exception:
            mods = False
        L["mods"] = mods
    if mods is False:
        L["full"] += 1
        return _k31pf_full_mm(xq, wt, xs, wst, out)
    AutoTuner, gb, cfg, fn = mods
    tuner = AutoTuner.get()
    if tuner.is_tuning_mode:
        L["cache"].clear()
        L["tuning"] += 1
        return _k31pf_full_mm(xq, wt, xs, wst, out)
    m = xq.shape[0]
    key = (xq.device.index, wt.shape[1], xq.shape[1], fn(m) if fn is not None else m, out.is_contiguous(), xs.dim())
    hit = L["cache"].get(key)
    if hit is None:
        _k31pf_full_mm(xq, wt, xs, wst, out)
        major, minor = gb.get_compute_capability(xq.device)
        runner = gb._cute_dsl_gemm_fp4_runner(major, minor, True, torch.bfloat16, False)
        ws = gb._get_cache_buf("mm_fp4_workspace", gb.DEFAULT_WORKSPACE_SIZE, xq.device)
        r, tac = tuner.choose_one("fp4_gemm", [runner], cfg, [xq, wt, xs, wst, None, torch.bfloat16, out, 32, False, ws])
        L["cache"][key] = (r, tac, ws)
        L["miss"] += 1
        return out
    r, tac, ws = hit
    L["hit"] += 1
    r.forward([xq, wt, xs, wst, None, torch.bfloat16, out, 32, False, ws], tactic=tac)
    return out


def _k31pf_dmx4_lean_log(calls: int) -> None:
    """One line at fp4 calls 256, 512, 1024, ... a process: path proof for smoke readers."""
    lean = _K31PF_LEAN
    logger.info(
        "K31PF_DENSE_MXFP4 v0.4 LEAN fp4_calls=%d hit=%d miss=%d tuning=%d full=%d keys=%d mx4_casts=%d fi_casts=%d "
        "lean=%d quant=%s",
        calls, lean["hit"], lean["miss"], lean["tuning"], lean["full"], len(lean["cache"]),
        K31PF_DMX4_STATS["mx4_casts"], K31PF_DMX4_STATS["fi_casts"], int(_K31PF_DMX4_LEAN), _K31PF_DMX4_QUANT,
    )


class Mxfp4SwizzledInput(NamedTuple):
    """A prequantized MXFP4 activation, as k31pf_dmx4_quantize returns it: E2M1 pairs uint8 [rows, K/2] (low nibble =
    even element) and UE8M0 scales (one byte per 32 along K) in FlashInfer's 128x4 swizzled layout (rows padded to 128,
    scale columns to 4), global scale 1."""

    data: torch.Tensor
    scales: torch.Tensor


def accepts_mxfp4_swizzled_input(linear) -> bool:
    """Whether a linear takes an Mxfp4SwizzledInput (an MXFP4 linear of K31PF_DENSE_MXFP4)."""
    return getattr(getattr(linear, "quant_method", None), "k31pf_dmx4_mode", None) == "fp4"


def _k31pf_dmx4_check_pre(x: "Mxfp4SwizzledInput", k: int):
    q, s = x.data, x.scales
    if q.dtype != torch.uint8 or q.dim() != 2 or q.shape[1] * 2 != k or not q.is_contiguous():
        raise ValueError(
            f"K31PF_DENSE_MXFP4: Mxfp4SwizzledInput data {q.dtype} {tuple(q.shape)} is not contiguous uint8 [rows, {k // 2}]"
        )
    want = (q.shape[0] + 127) // 128 * 128 * ((k // 32 + 3) // 4 * 4)
    if s.element_size() != 1 or s.numel() != want or not s.is_contiguous():
        raise ValueError(
            f"K31PF_DENSE_MXFP4: Mxfp4SwizzledInput scales {s.dtype} {tuple(s.shape)} are not {want} contiguous bytes "
            f"(128x4 swizzled, rows {q.shape[0]}, K {k})"
        )
    return q, s


def _k31pf_dmx4_mm(layer, x2, pre=None, out=None, keep=None):
    """mm_fp4 of one MXFP4 linear on a 2-D BF16 input (or a checked (data, scales) pair); out= when given. keep (TEST-ONLY,
    K31PF_DMX4_CHECK): a dict that receives the as-run cast bytes and which cast ran."""
    from flashinfer import mm_fp4

    if keep is not None and pre is None:
        m0 = K31PF_DMX4_STATS["mx4_casts"]
        xq, xs = _k31pf_dmx4_act_quant(x2)
        keep["xq"], keep["xs"] = xq, xs
        keep["kind"] = "mx4" if K31PF_DMX4_STATS["mx4_casts"] != m0 else "fi"
    else:
        xq, xs = _k31pf_dmx4_act_quant(x2) if pre is None else pre
    if xs.dim() == 1:  # mx4_quantize / KONF-P4 return 1-D scales: view them as fp4_quantize's [pad128(rows), K / 32]
        xs = xs.view((xq.shape[0] + 127) // 128 * 128, xq.shape[1] // 16)
    ws = layer.k31pf_dmx4_weight_scale
    wst = ws.t() if ws.dim() == 2 else ws
    if _K31PF_DMX4_LEAN:
        return k31pf_lean_mm(xq, layer.weight.t(), xs, wst, out)
    kw = {} if out is None else {"out": out}
    return mm_fp4(
        xq,
        layer.weight.t(),
        xs,
        wst,
        None,
        torch.bfloat16,
        block_size=32,
        use_8x4_sf_layout=False,
        backend="cute-dsl",
        use_nvfp4=False,
        **kw,
    )


def _k31pf_dmx4_warm(layer) -> None:
    """Runs one MXFP4 linear once at each row count of K31PF_DMX4_WARM (once per (N, K) a process), so the CuTe-DSL
    compiles (0.57-0.81 s at a new row bucket, dmx4u2 C8) happen at load, not in served passes; frees the cache after."""
    import time

    n, k = int(layer.weight.shape[0]), int(layer.weight.shape[1]) * 2
    if (n, k) in _K31PF_DMX4_WARMED or not _K31PF_DMX4_WARM_ROWS:
        return
    if torch.cuda.is_current_stream_capturing():
        return
    _K31PF_DMX4_WARMED.add((n, k))
    dev = layer.weight.device
    x = torch.zeros((max(_K31PF_DMX4_WARM_ROWS), k), dtype=torch.bfloat16, device=dev)
    slow, t_all = 0, time.time()
    for rows in _K31PF_DMX4_WARM_ROWS:
        torch.cuda.synchronize(dev)
        t0 = time.time()
        _k31pf_dmx4_mm(layer, x[:rows])
        torch.cuda.synchronize(dev)
        slow += (time.time() - t0) > _K31PF_DMX4_SLOW_S
    del x
    if 3072 <= k <= 7168 and max(_K31PF_DMX4_WARM_ROWS) < 16384 and _k31pf_dmx4_mx4() is not None:
        # mx4_quantize's bt 128 / 8-warp tile (>= 16,384 rows) is a separate Triton compile, once for a row count divisible
        # by 16 and once for one that is not; cast zeros at both here (the GEMM there runs the tactic warmed above).
        xb = torch.zeros((16385, k), dtype=torch.bfloat16, device=dev)
        for rows in (16384, 16385):
            torch.cuda.synchronize(dev)
            t0 = time.time()
            _k31pf_dmx4_act_quant(xb[:rows])
            torch.cuda.synchronize(dev)
            slow += (time.time() - t0) > _K31PF_DMX4_SLOW_S
        del xb
    torch.cuda.empty_cache()
    ms = (time.time() - t_all) * 1e3
    K31PF_DMX4_STATS["warm_shapes"] += 1
    K31PF_DMX4_STATS["warm_calls"] += len(_K31PF_DMX4_WARM_ROWS)
    K31PF_DMX4_STATS["warm_slow_calls"] += slow
    K31PF_DMX4_STATS["warm_ms"] += ms
    logger.info(
        "K31PF_DENSE_MXFP4 v0.3 WARM n=%d k=%d calls=%d slow=%d (> %d ms) total_ms=%.0f",
        n, k, len(_K31PF_DMX4_WARM_ROWS), slow, int(_K31PF_DMX4_SLOW_S * 1e3), ms,
    )


# --- K31PF_DMX4_CHECK hooks v0.1 (TEST-ONLY; prefill-k PFKG350.2). K31PF_DMX4_CHECK=N checks the first N fp4 calls of each
# (linear role, cast kind) a process (kind mx4 = mx4_quantize at >= 2048 rows, fi = fp4_quantize below), eager calls with a BF16
# input only; K31PF_DMX4_CHECK_ROWS rows sampled for the GEMM term (default 64); K31PF_DMX4_CHECK_W MXFP4 layers a process whose
# weight cast is checked too (default 1). Never in a timed arm (MUSTREAD C-6). Check code: sglang/srt/layers/k31pf_dmx4_check.py.
def _k31pf_dmx4_check_parse():
    import os

    def _int(name, default, lo):
        s = os.environ.get(name, "").strip()
        if s == "":
            return default
        try:
            v = int(s)
        except ValueError:
            raise ValueError(f"{name}: {s!r} is not an integer") from None
        if v < lo:
            raise ValueError(f"{name}: {v} is below {lo}")
        return v

    return _int("K31PF_DMX4_CHECK", 0, 0), _int("K31PF_DMX4_CHECK_ROWS", 64, 1), _int("K31PF_DMX4_CHECK_W", 1, 0)


_K31PF_DMX4_CHECK_N, _K31PF_DMX4_CHECK_ROWS, _K31PF_DMX4_CHECK_W = _k31pf_dmx4_check_parse()
if not _K31PF_DMX4:
    _K31PF_DMX4_CHECK_N = 0
_K31PF_DMX4_CHECK_DONE = {}
_K31PF_DMX4_CHECK_WLEFT = [_K31PF_DMX4_CHECK_W]


def _k31pf_dmx4_check_mod():
    from sglang.srt.layers import k31pf_dmx4_check as _chk

    return _chk


if _K31PF_DMX4_CHECK_N:
    _k31pf_dmx4_check_mod().installed(_K31PF_DMX4_CHECK_N, _K31PF_DMX4_CHECK_ROWS, _K31PF_DMX4_CHECK_W)


def _k31pf_dmx4_check_wkeep(method, weight) -> None:
    if _K31PF_DMX4_CHECK_WLEFT[0] > 0:
        _K31PF_DMX4_CHECK_WLEFT[0] -= 1
        method._k31pf_check_w16 = weight


def _k31pf_dmx4_check_keep(method, rows, pre):
    if pre is not None or rows <= 0 or torch.cuda.is_current_stream_capturing():
        return None
    role = getattr(method, "k31po_prefix", None) or method.k31pf_prefix
    kind = "mx4" if (_k31pf_dmx4_mx4() is not None and rows >= _K31PF_DMX4_MX4_MIN_ROWS) else "fi"
    key = (method._k31pf_role(), kind)
    if _K31PF_DMX4_CHECK_DONE.get(key, 0) >= _K31PF_DMX4_CHECK_N and getattr(method, "_k31pf_check_w16", None) is None:
        return None
    return {"role": role, "key": key}


def _k31pf_dmx4_check_run(method, layer, x2, y, keep) -> None:
    chk = _k31pf_dmx4_check_mod()
    w16 = getattr(method, "_k31pf_check_w16", None)
    if w16 is not None:
        method._k31pf_check_w16 = None
        chk.check_weight(layer, keep["role"], method.k31pf_dmx4_class, w16)
        del w16
    key = (keep["key"][0], keep.get("kind", keep["key"][1]))
    done = _K31PF_DMX4_CHECK_DONE.get(key, 0)
    if done >= _K31PF_DMX4_CHECK_N:
        return
    _K31PF_DMX4_CHECK_DONE[key] = done + 1
    chk.check_call(layer, keep["role"], method.k31pf_dmx4_class, key[1], done + 1, x2, y, keep["xq"], keep["xs"],
                   _K31PF_DMX4_CHECK_ROWS)


class _K31PfDmx4Mixin:
    """MXFP4 W4A4 for the linears k31pf_dmx4_pick takes; BF16 (or the MXFP8 parent method) for the rest."""

    k31pf_dmx4 = False
    k31pf_dmx4_mode = "mx8"  # 'fp4' | 'bf16' | 'mx8'
    k31pf_prefix = "?"

    def _k31pf_role(self) -> str:
        import re

        prefix = getattr(self, "k31po_prefix", None) or self.k31pf_prefix
        return re.sub(r"\.\d+\.", ".N.", str(prefix))

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ):
        if getattr(self, "_k31pf_dmx4_bound", False):
            raise RuntimeError("K31PF_DENSE_MXFP4: one method instance serves one linear")
        self._k31pf_dmx4_bound = True
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )
        n = sum(output_partition_sizes)
        role = self._k31pf_role()
        cls = k31pf_dmx4_class(role)
        if _K31PF_DMX4_PARTS is not None and cls is None:
            raise ValueError(f"K31PF_DMX4_PARTS: linear {role!r} has no class (classes {_K31PF_DMX4_CLASSES})")
        if _K31PF_DMX4_PARTS is not None and cls not in _K31PF_DMX4_PARTS:
            mode = "mx8"  # not selected: today's MXFP8 parent method, as with the word off
        else:
            mode = "fp4" if k31pf_dmx4_pick(n, input_size_per_partition) else _K31PF_DMX4_SMALL
        self.k31pf_dmx4_class = cls
        self.k31pf_dmx4_mode = mode
        self.k31pf_dmx4 = mode == "fp4"
        layer.k31pf_dmx4 = self.k31pf_dmx4
        layer.k31pf_dmx4_mode = mode
        if mode != "mx8":
            # No MXFP8 backend: accepts_mxfp8_swizzled_input and the KDAMX checks decline for this linear.
            self.mxfp8_dense_backend = None
        K31PF_DMX4_STATS[mode + "_layers"] += 1
        _k31pf_dmx4_note(
            "engaged",
            f"ENGAGED: basis-B / K31PO_BBX linears with N >= {_K31PF_DMX4_MIN_N} and K % {_K31PF_DMX4_K_ALIGN} == 0 "
            f"cast BF16 to MXFP4 (fp4_quantize ue8m0, sf 32) and run mm_fp4 cute-dsl; the rest run {_K31PF_DMX4_SMALL}; "
            f"warm rows {len(_K31PF_DMX4_WARM_ROWS)} (max {max(_K31PF_DMX4_WARM_ROWS, default=0)}); "
            f"FLASHINFER_MM_FP4_CUTE_DSL_COMPILE_WORKERS={__import__('os').environ.get('FLASHINFER_MM_FP4_CUTE_DSL_COMPILE_WORKERS')}; "
            f"quant={_K31PF_DMX4_QUANT} lean={int(_K31PF_DMX4_LEAN)} "
            f"parts={'all' if _K31PF_DMX4_PARTS is None else ','.join(sorted(_K31PF_DMX4_PARTS))}",
        )
        _k31pf_dmx4_note(
            f"class {cls} {mode}",
            f"CLASS class={cls} mode={mode} role={role} n={n} k={input_size_per_partition}",
        )

    def process_weights_after_loading(self, layer) -> None:
        mode = self.k31pf_dmx4_mode
        if mode == "mx8":
            return super().process_weights_after_loading(layer)
        weight = layer.weight.data
        if weight.dtype != torch.bfloat16 or weight.dim() != 2:
            raise ValueError(
                f"K31PF_DENSE_MXFP4: weight is {weight.dtype} {tuple(weight.shape)}, not 2-D BF16"
            )
        if mode == "bf16":
            layer.weight = torch.nn.Parameter(weight.contiguous(), requires_grad=False)
            _k31pf_dmx4_note("keep bf16", f"keeps BF16 weight {tuple(weight.shape)} (N < {_K31PF_DMX4_MIN_N})")
            return
        qweight, scale = k31pf_dmx4_quantize(weight.contiguous())
        if _K31PF_DMX4_CHECK_N:
            _k31pf_dmx4_check_wkeep(self, weight)
        layer.weight = torch.nn.Parameter(qweight, requires_grad=False)
        layer.k31pf_dmx4_weight_scale = scale
        K31PF_DMX4_STATS["fp4_casts"] += 1
        _k31pf_dmx4_note(
            "cast",
            f"cast weight {tuple(weight.shape)} -> {tuple(qweight.shape)} {qweight.dtype}, scales {tuple(scale.shape)}",
        )
        _k31pf_dmx4_warm(layer)

    def _k31pf_run(self, layer, x, output=None):
        """x W^T on the FP4 or BF16 path; writes into output (a contiguous 2-D BF16 [rows, N] buffer) when given."""
        mode = self.k31pf_dmx4_mode
        n = layer.output_size_per_partition
        pre = None
        if isinstance(x, Mxfp4SwizzledInput):
            if mode != "fp4":
                raise TypeError(f"K31PF_DENSE_MXFP4: a {mode} linear does not take an Mxfp4SwizzledInput")
            k = int(layer.weight.shape[1]) * 2
            pre = _k31pf_dmx4_check_pre(x, k)
            lead, x2, rows = (pre[0].shape[0],), None, pre[0].shape[0]
        elif type(x) is torch.Tensor and x.dtype == torch.bfloat16:
            lead, x2 = tuple(x.shape[:-1]), x.reshape(-1, x.shape[-1])
            rows, k = x2.shape
        else:
            raise TypeError(
                f"K31PF_DENSE_MXFP4: a {mode} linear takes a BF16 tensor"
                + (" or an Mxfp4SwizzledInput" if mode == "fp4" else "")
                + f", got {type(x).__name__} {getattr(x, 'dtype', None)}"
            )
        if output is not None and tuple(output.shape) != (rows, n):
            raise ValueError(f"K31PF_DENSE_MXFP4: output {tuple(output.shape)} is not [{rows}, {n}]")
        if not getattr(self, "_k31pf_noted_run", False):
            self._k31pf_noted_run = True
            key = f"run {self._k31pf_role()} {mode}"
            _k31pf_dmx4_note(
                key,
                f"RUN role={self._k31pf_role()} class={self.k31pf_dmx4_class} mode={mode} rows={rows} n={n} k={k} "
                f"pre={int(pre is not None)} "
                f"into={int(output is not None)}",
            )
        if mode == "bf16":
            K31PF_DMX4_STATS["bf16_calls"] += 1
            if output is not None:
                y = torch.mm(x2, layer.weight.t(), out=output)
            else:
                y = torch.mm(x2, layer.weight.t())
        else:
            K31PF_DMX4_STATS["fp4_calls"] += 1
            K31PF_DMX4_STATS["fp4_prequant_calls"] += pre is not None
            if rows == 0:
                y = output if output is not None else torch.empty((0, n), dtype=torch.bfloat16, device=layer.weight.device)
            else:
                keep = _k31pf_dmx4_check_keep(self, rows, pre) if _K31PF_DMX4_CHECK_N else None
                y = _k31pf_dmx4_mm(layer, x2, pre=pre, out=output, keep=keep)
                if output is None and y.shape[-1] != n:
                    y = y[..., :n]
                if keep is not None:
                    _k31pf_dmx4_check_run(self, layer, x2, y, keep)
            calls = K31PF_DMX4_STATS["fp4_calls"]
            if calls >= 256 and not calls & (calls - 1):
                _k31pf_dmx4_lean_log(calls)
        return y.reshape(*lead, n)

    def apply(self, layer, x, bias=None):
        if self.k31pf_dmx4_mode == "mx8":
            return super().apply(layer, x, bias=bias)
        out = self._k31pf_run(layer, x)
        if bias is not None:
            out = out + bias
        return out

    def apply_into(self, layer, x, output, bias=None):
        mode = self.k31pf_dmx4_mode
        if mode == "mx8":
            return super().apply_into(layer, x, output, bias=bias)
        n = layer.output_size_per_partition
        direct = (
            bias is None
            and output.dtype == torch.bfloat16
            and output.is_contiguous()
            and output.dim() >= 1
            and output.shape[-1] == n
            and (mode == "bf16" or (_k31pf_dmx4_has_out() and int(layer.weight.shape[0]) == n))
        )
        if direct:
            self._k31pf_run(layer, x, output.view(-1, n))
            K31PF_DMX4_STATS[mode + "_into_direct"] += 1
        else:
            output.copy_(self.apply(layer, x, bias=bias))
            K31PF_DMX4_STATS[mode + "_into_copy"] += 1
        return output


class _K31PfDmx4LinearMethod(_K31PfDmx4Mixin, _BasisBMxfp8LinearMethod):
    pass


class _K31PfDmx4BbxLinearMethod(_K31PfDmx4Mixin, _K31PoBbxMxfp8LinearMethod):
    def apply(self, layer, x, bias=None):
        if self.k31pf_dmx4_mode != "mx8":  # MXFP8 calls count in _K31PoBbxMxfp8LinearMethod.apply
            K31PO_BBX_CALLS[self.k31po_part] = K31PO_BBX_CALLS.get(self.k31po_part, 0) + 1
        return super().apply(layer, x, bias=bias)
