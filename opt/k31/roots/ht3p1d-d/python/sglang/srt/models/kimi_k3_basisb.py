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

    def process_weights_after_loading(self, layer) -> None:
        if getattr(layer, "_k31_kpk_w4_part", False):  # KPK W4 v0.1 (RIG ONLY): MXFP4 copy of the BF16 weight first
            k31_kpk_w4_cast_part(layer)
        if getattr(layer, "_k31_genphase_raw", False):
            if __import__("os").environ.get("SGLANG_K31_WEXP_S4A4", "0") == "1":  # wexp S4A4: MXFP4 W4A4 fused shared expert
                from sglang.srt.layers.moe.k31_genphase.k3_genphase import shared_mxfp4_cast_

                shared_mxfp4_cast_(layer)
                return
            self._quantize_mxfp8_weights(layer)  # ModelOpt cast only (no shuffle, no DeepGEMM input prep)
            return
        super().process_weights_after_loading(layer)

    def _process_mxfp8_linear_weight_scale(self, layer, scale_u8=None):
        # SGLANG_K31_RUBIN_GENPHASE_MOE: the shared experts keep the ModelOpt row-major
        # (FP8 E4M3 [N, K], UE8M0 [N, K/32]) weights for the fused GenPhase shared expert;
        # the dense backend's shuffle is skipped and apply() refuses (fail closed).
        if getattr(layer, "_k31_genphase_raw", False):
            return
        super()._process_mxfp8_linear_weight_scale(layer, scale_u8=scale_u8)

    def apply(self, layer, x, bias=None):
        if getattr(layer, "_k31_genphase_raw", False):
            raise RuntimeError(
                "SGLANG_K31_RUBIN_GENPHASE_MOE: this shared-expert linear holds GenPhase-layout "
                "weights; the fused MoE computes it."
            )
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


# --- KPK v0.1 (default off: SGLANG_K31_KDA_KPK). Modified by NVIDIA (wkda WKDAR154.4, 11-30). -----------------------------
# The KDA in-projection as one MXFP8 GEMM over [q,k,v,g | f_a | b_pad] on vLLM's 'pre' kernel (sglang.kernels.ops.gemm.k31_pre,
# PDL with a pre-wait weight prologue). The parts' weights become views of the packed buffer (no added weight memory); the
# outputs are column views of one [R, 12544] BF16 tensor, bitwise the served KDAMX pair (q/k/v/g + pinned [f_a | b_pad]).
# Per-process counters (eager calls and CUDA-graph captures, not replays).
KPK_STATS = {"merged_layers": 0, "first_call_captured": 0, "pre_calls": 0, "fi_calls": 0, "mx_input_calls": 0}
_KPK_SEEN: set = set()


def _kpk_log_once(tag: str, msg: str) -> None:
    if tag in _KPK_SEEN:
        return
    _KPK_SEEN.add(tag)
    logger.info("K31_KDA_KPK v0.1 %s: %s", tag, msg)


def _kpk_decline(tag: str, msg: str):
    _kpk_log_once("DECLINE " + tag, msg)
    return None


@lru_cache(maxsize=1)
def k31_kpk_enabled() -> bool:
    """The word, on basis B with q/k/v/g, b and f_a in MXFP8, on a cc 10.7 GPU (the 'pre' kernel is sm_107 only)."""
    if not envs.SGLANG_K31_KDA_KPK.get():
        return False
    ok_dev = torch.cuda.is_available()
    cc = torch.cuda.get_device_capability() if ok_dev else None
    name = torch.cuda.get_device_name() if ok_dev else "none"
    if not k31_basisb_enabled() or k31_basisb_kda_qkvg_only() or cc != (10, 7):
        _kpk_log_once(
            "DECLINED",
            "needs SGLANG_K31_BASISB_MXFP8=1 without SGLANG_K31_BASISB_KDA_QKVG_ONLY "
            f"on cc 10.7 (device {name}, cc {cc})",
        )
        return False
    _kpk_log_once("ENGAGED", f"device {name}, cc {cc}")
    return True


def k31_kpk_merge(attn):
    """One MXFP8 buffer [q,k,v,g | f_a | b_pad] for a KDA layer's in-projection (KPK v0.1).

    Runs on the layer's first eager call, after the load-time MXFP8 cast (as KDAMX). Every part has a whole number of
    128-row scale tiles (b is zero-padded to 128 by basis B), so the merged swizzled scales are the parts' swizzled
    scales back to back (checked, fail closed) and every part's weight / scales become views of the merged tensors.
    A first call under CUDA-graph capture or torch.compile declines for good. Returns the state (SimpleNamespace) or
    None (logged)."""
    from types import SimpleNamespace

    from sglang.srt.layers.quantization.mxfp8_input import accepts_mxfp8_swizzled_input

    if torch.cuda.is_current_stream_capturing() or torch.compiler.is_compiling():
        KPK_STATS["first_call_captured"] += 1
        return _kpk_decline(
            "capture",
            "first in-proj call under CUDA-graph capture / torch.compile: the layer stays unpacked "
            "(run an eager forward, e.g. the startup autotune pass, before capture)",
        )
    mods = [attn.fused_qkvg_proj, attn.f_a_proj, attn.b_proj]
    for m in mods:
        backend = getattr(m.quant_method, "mxfp8_dense_backend", None)
        if not accepts_mxfp8_swizzled_input(m) or backend is None or not backend.is_flashinfer_cutedsl():
            return _kpk_decline("method", "a KDA in-proj linear is not an MXFP8 linear on FlashInfer CuTe-DSL")
        if getattr(m, "bias", None) is not None or getattr(m, "gather_output", False):
            return _kpk_decline("module", "a KDA in-proj linear has a bias or gathers its output")
    ws = [m.weight.data for m in mods]
    ss = [m.weight_scale_inv.data for m in mods]
    zs = [getattr(m, "weight_scale_inv_swizzled", None) for m in mods]
    rows = [w.shape[0] for w in ws]
    k = ws[0].shape[1]
    n_qkvg = attn.fused_qkvg_proj.output_size_per_partition
    n_fa = attn.f_a_proj.output_size_per_partition
    n_b = attn.b_proj.output_size_per_partition
    if (
        any(w.dtype != torch.float8_e4m3fn or w.dim() != 2 or not w.is_contiguous() or w.shape[1] != k for w in ws)
        or k % 128
        or any(r % 128 for r in rows)
        or any(s.dtype != torch.uint8 or tuple(s.shape) != (r, k // 32) for s, r in zip(ss, rows))
        or any(z is None or not z.is_contiguous() for z in zs)
        or n_qkvg != rows[0]
        or sum(attn.split_sizes) != n_qkvg
        or n_fa > rows[1]
        or n_b > rows[2]
    ):
        return _kpk_decline(
            "shape",
            f"[q,k,v,g | f_a | b] rows {rows} K {k} / outputs {(n_qkvg, n_fa, n_b)} / dtypes / scale shapes not packable",
        )
    from flashinfer import block_scale_interleave

    from sglang.kernels.ops.gemm.k31_pre import PreGemm

    merged_w = torch.cat([w.view(torch.uint8) for w in ws], dim=0).view(torch.float8_e4m3fn)
    merged_s = torch.cat(ss, dim=0).contiguous()
    merged_z = block_scale_interleave(merged_s).contiguous()
    zoff, zviews = 0, []
    for z in zs:
        n = z.numel()
        zv = merged_z.view(-1)[zoff : zoff + n].view(z.shape)
        if not torch.equal(zv.view(torch.uint8), z.view(torch.uint8)):
            return _kpk_decline("swizzle", f"packed swizzled scales differ from the parts (rows {rows})")
        zviews.append(zv)
        zoff += n
    if zoff != merged_z.numel():
        return _kpk_decline("swizzle", f"packed swizzled size {merged_z.numel()} != parts {zoff}")
    n_all = merged_w.shape[0]
    pre = PreGemm(n_all, k, merged_w.device)
    try:
        bands = pre.warm()
    except Exception as e:  # noqa: BLE001  (compile failure: the layer stays on the served path)
        return _kpk_decline("compile", f"'pre' [{n_all}, {k}]: {type(e).__name__}: {str(e)[:300]}")
    off = 0
    for m, r, zv in zip(mods, rows, zviews):
        m.weight.data = merged_w[off : off + r]
        m.weight_scale_inv.data = merged_s[off : off + r]
        if isinstance(m.weight_scale_inv_swizzled, torch.nn.Parameter):
            m.weight_scale_inv_swizzled.data = zv
        else:
            m.weight_scale_inv_swizzled = zv
        off += r
    KPK_STATS["merged_layers"] += 1
    _kpk_log_once(
        "MERGED",
        f"KDA [q,k,v,g | f_a | b_pad] rows {rows} -> one N {n_all} K {k} GEMM ('pre' bands {bands}, "
        f"rows > 512 on FlashInfer CuTe-DSL)",
    )
    return SimpleNamespace(
        weight=merged_w,
        weight_scale_inv=merged_s,
        weight_scale_inv_swizzled=merged_z,
        n=n_all,
        k=k,
        cols=(n_qkvg, rows[0], n_fa, rows[0] + rows[1], n_b),
        pre=pre,
        w4=_kpk_w4_merge(mods, rows, k, merged_w.device) if k31_kpk_w4_mode() else None,  # KPK W4 v0.1 (RIG ONLY)
    )


def k31_kpk_gemm(st, xq: torch.Tensor, xs: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """[R, N] BF16 = (xq, xs) @ packed^T: 'pre' where PRE_TACTICS has a row for R, else FlashInfer's CuTe-DSL MXFP8 GEMM
    (the served kernel family; same bits, U-KPK0). xq FP8 [R, K] row-major, xs its 128x4-swizzled E8M0 scales."""
    rows = xq.shape[0]
    if xq.dim() != 2 or xq.shape[1] != st.k or xq.stride() != (st.k, 1):
        raise RuntimeError(f"K31_KDA_KPK: input {tuple(xq.shape)} stride {xq.stride()} is not a packed [R, {st.k}]")
    if out is None:
        out = torch.empty((rows, st.n), dtype=torch.bfloat16, device=xq.device)
    gemm = st.pre.get(rows)
    if gemm is not None:
        gemm(xq, xs, st.weight, st.weight_scale_inv_swizzled, out)
        KPK_STATS["pre_calls"] += 1
        _kpk_log_once(f"PATH pre {rows}", f"'pre' GEMM rows {rows} N {st.n}")
    else:
        from flashinfer import mm_mxfp8

        z = st.weight_scale_inv_swizzled
        mm_mxfp8(
            xq,
            st.weight.t(),
            xs,
            z.t() if z.ndim == 2 else z,
            out=out,
            out_dtype=torch.bfloat16,
            use_8x4_sf_layout=False,
            backend="cute-dsl",
        )
        KPK_STATS["fi_calls"] += 1
        _kpk_log_once(f"PATH fi {rows}", f"FlashInfer CuTe-DSL GEMM rows {rows} N {st.n} (no 'pre' row)")
    return out


# --- KPK W4 v0.1 (default off: SGLANG_K31_KDA_KPK_W4=2 with SGLANG_K31_KDA_KPK). Modified by NVIDIA (wcore WCORER327.1, 12-05). -------
# RIG ONLY: precision beyond the rule 7 default until its own KVV. The KDA in-proj as MXFP4 W4A4 on the 'pre' kernel's FP4 path
# (sglang.kernels.ops.gemm.k31_pre.w4, fp4g gate PASS 12-05): the three parts' BF16 weights are cast to MXFP4 (OCP floor) at load,
# before the MXFP8 cast, and packed in the KPK merge beside the MXFP8 buffer (same row offsets); each call casts its BF16 tokens to
# MXFP4 (the KDA layers' F2' MXFP8 gather is off under the word). Rows without a W4 band (> 512) run the MXFP8 KPK path.
W4_STATS = {"parts_cast": 0, "merged_layers": 0, "calls": 0, "fallback_calls": 0, "selfcheck_bad": -1}
_W4_SEEN: set = set()


def _w4_log_once(tag: str, msg: str) -> None:
    if tag in _W4_SEEN:
        return
    _W4_SEEN.add(tag)
    logger.info("K31_KDA_KPK_W4 v0.1 %s: %s", tag, msg)


def _w4_decline(tag: str, msg: str):
    _w4_log_once("DECLINE " + tag, msg)
    return None


@lru_cache(maxsize=1)
def k31_kpk_w4_mode() -> int:
    """2 when SGLANG_K31_KDA_KPK_W4=2 with SGLANG_K31_KDA_KPK (env only: also read at construction); else 0."""
    v = int(envs.SGLANG_K31_KDA_KPK_W4.get() or 0)
    if v == 0:
        return 0
    if v != 2 or not envs.SGLANG_K31_KDA_KPK.get():
        _w4_log_once("DECLINED", f"SGLANG_K31_KDA_KPK_W4={v} needs the value 2 with SGLANG_K31_KDA_KPK=1 (1 = W4A8 is not built)")
        return 0
    _w4_log_once("WORD", "W4A4 KDA in-proj (RIG ONLY); the KDA layers' F2' MXFP8 gather is off (tokens arrive BF16)")
    return 2


def k31_kpk_w4_tag(*mods) -> None:
    """Mark a KDA layer's in-proj linears (q/k/v/g, f_a, b) for the load-time MXFP4 cast; a no-op when the word is off."""
    if k31_kpk_w4_mode():
        for m in mods:
            m._k31_kpk_w4_part = True


def k31_kpk_w4_cast_part(layer) -> None:
    """Load time, before the MXFP8 cast: layer._k31_w4 = (packed uint8 [N', K/2], linear E8M0 bytes [N', K/32]) of the BF16 weight;
    N' = the MXFP8 cast's rows (n < 128 zero-padded to 128 as _BasisBMxfp8LinearMethod._mxfp8_weight_cast). Fails closed (logged)."""
    try:
        from sglang.kernels.ops.gemm.k31_pre.w4 import mxfp4_cast

        w = layer.weight.data
        if w.dtype != torch.bfloat16 or w.dim() != 2 or not w.is_cuda:
            _w4_decline("load", f"weight {tuple(w.shape)} {w.dtype} {w.device} is not a BF16 CUDA matrix")
            return
        n = w.shape[0]
        if n < _MIN_N:
            wp = w.new_zeros((_MIN_N, w.shape[1]))
            wp[:n] = w
            w = wp
        q, s = mxfp4_cast(w.contiguous(), swizzle=False)
        layer._k31_w4 = (q, s)
        W4_STATS["parts_cast"] += 1
        _w4_log_once("WEIGHTS", f"BF16 -> MXFP4 (OCP floor) at load, before the MXFP8 cast: rows {n} -> {q.shape[0]} K {w.shape[1]}")
    except Exception as e:  # noqa: BLE001
        _w4_decline("load", f"{type(e).__name__}: {str(e)[:300]}")


def _w4_selfcheck(st, s_lin) -> int:
    """One per process, at the first W4 merge (eager): random BF16 tokens at one row count a band, cast + W4 GEMM vs the FP32
    product of the dequantized operands (exact products), fp4g's ELEM tolerance. Returns the count of bad elements."""
    from sglang.kernels.ops.gemm.k31_pre.w4 import dequant, elem_bad, mxfp4_cast, unswizzle_scales

    dev = st.weight.device
    g = torch.Generator(device=dev).manual_seed(20261205)
    wref = dequant(st.weight, s_lin)
    total, parts = 0, []
    for r in (64, 200, 352, 448):
        x = (torch.randn(r, st.k, generator=g, device=dev) * torch.exp(torch.randn(r, 1, generator=g, device=dev))).to(torch.bfloat16)
        x4, xs = mxfp4_cast(x, swizzle=True)
        out = torch.empty((r, st.n), dtype=torch.bfloat16, device=dev)
        st.pre.get(r)(x4, xs, st.weight, st.scale_swz, out)
        ref = dequant(x4, unswizzle_scales(xs, r, st.k // 32)) @ wref.t()
        bad = elem_bad(out, ref)
        total += bad
        parts.append(f"R {r} bad {bad}")
    del wref
    _w4_log_once("SELFCHECK", ("ok" if total == 0 else "FAIL") + f" ({', '.join(parts)}; ELEM 2^-8 rel + 2^-12 max)")
    return total


def _kpk_w4_merge(mods, rows, k, device):
    """W4 state at the KPK merge: packed [N, K/2] + swizzled scales of [q,k,v,g | f_a | b_pad] (the MXFP8 buffer's row offsets),
    the W4 bands compiled, the selfcheck once a process. None (logged) keeps the layer on the MXFP8 KPK path."""
    from types import SimpleNamespace

    from sglang.kernels.ops.gemm.k31_pre.w4 import PreGemmW4, swizzle_scales

    parts = [getattr(m, "_k31_w4", None) for m in mods]
    for m in mods:
        if hasattr(m, "_k31_w4"):
            del m._k31_w4
    if any(p is None for p in parts):
        return _w4_decline("parts", "a part has no load-time MXFP4 copy (cast declined or part untagged)")
    if W4_STATS["selfcheck_bad"] > 0:
        return _w4_decline("selfcheck", f"the first layer's selfcheck failed ({W4_STATS['selfcheck_bad']} bad)")
    w_rows = [p[0].shape[0] for p in parts]
    if w_rows != list(rows) or any(p[0].shape[1] * 2 != k or tuple(p[1].shape) != (p[0].shape[0], k // 32) for p in parts):
        return _w4_decline("shape", f"MXFP4 part rows {w_rows} != MXFP8 rows {list(rows)} (K {k})")
    w4 = torch.cat([p[0] for p in parts], dim=0).contiguous()
    s_lin = torch.cat([p[1] for p in parts], dim=0).contiguous()
    del parts
    n_all = w4.shape[0]
    try:
        st = SimpleNamespace(weight=w4, scale_swz=swizzle_scales(s_lin), pre=PreGemmW4(n_all, k, device), n=n_all, k=k)
        bands = st.pre.warm()
        if W4_STATS["selfcheck_bad"] < 0:
            W4_STATS["selfcheck_bad"] = _w4_selfcheck(st, s_lin)
    except Exception as e:  # noqa: BLE001  (compile / selfcheck error: the layer stays on the MXFP8 KPK path)
        return _w4_decline("compile", f"W4 'pre' [{n_all}, {k}]: {type(e).__name__}: {str(e)[:300]}")
    if W4_STATS["selfcheck_bad"] > 0:
        return _w4_decline("selfcheck", f"{W4_STATS['selfcheck_bad']} bad elements")
    W4_STATS["merged_layers"] += 1
    _w4_log_once("MERGED", f"KDA [q,k,v,g | f_a | b_pad] rows {list(rows)} -> one MXFP4 N {n_all} K {k} W4A4 GEMM ('pre' kind mxf4 "
                 f"bands {bands}, rows > 512 on the MXFP8 KPK path)")
    return st


def k31_kpk_gemm_w4_pre(st, x4: torch.Tensor, xs: torch.Tensor) -> Optional[torch.Tensor]:
    """F2'-W4 v0.1 (wcore WCORER329.2; SGLANG_K31_KDA_F2W4; RIG ONLY): [R, N] BF16 = x4 @ w4^T on the W4 'pre' band of R, the
    tokens already MXFP4 (packed uint8 [R, K/2] + 128x4-swizzled E8M0 scales, flat, whole 128-row tiles: the vLLM SP gather's
    mode-4 rows, byte-equal to mxfp4_cast(x, swizzle=True) of its BF16 rows). None when the layer has no W4 state or R no
    band (the caller raises: MXFP4 rows have no other reader)."""
    w4 = getattr(st, "w4", None)
    if w4 is None:
        return None
    rows = x4.shape[0]
    ok = x4.dim() == 2 and x4.dtype == torch.uint8 and x4.shape[1] * 2 == st.k and xs.dtype == torch.uint8
    gemm = w4.pre.get(rows) if ok else None
    if gemm is None:
        return None
    g128 = _w4pad128_gemm(w4, rows) if rows < 128 else None
    if g128 is not None:  # W4PAD128 v0.1: the 128-row call on a 128-row view of the box; rows R..127 dropped
        xp = _w4pad128_view(x4, xs, st.k, rows)
        if xp is not None:
            out = torch.empty((128, st.n), dtype=torch.bfloat16, device=x4.device)
            g128(xp, xs, w4.weight, w4.scale_swz, out)
            W4_STATS["precast_calls"] = W4_STATS.get("precast_calls", 0) + 1
            W4_STATS["pad128_calls"] = W4_STATS.get("pad128_calls", 0) + 1
            _w4_log_once(f"PATH w4 pre-cast pad128 {rows}", f"{_W4PAD_TAG}: W4A4 'pre' GEMM as the 128-row call on a 128-row view of the "
                         f"gather box, N {st.n}; out[:{rows}] kept (rows {rows}..127: box sentinel bytes, dropped)")
            return out[:rows]
    out = torch.empty((rows, st.n), dtype=torch.bfloat16, device=x4.device)
    gemm(x4, xs, w4.weight, w4.scale_swz, out)
    W4_STATS["precast_calls"] = W4_STATS.get("precast_calls", 0) + 1
    _w4_log_once(f"PATH w4 pre-cast {rows}", f"W4A4 'pre' GEMM rows {rows} N {st.n} on the gather's MXFP4 rows (no cast)")
    return out


_W4PAD_TAG = "W4PAD128 v0.1"
_W4PAD: dict = {}  # (n, k, rows) -> True when R and 128 share a W4 tactic row and the word is on (read once a key)


def _w4pad128_gemm(w4, rows: int):
    """W4PAD128 v0.1 (wcore WCORER330.2; SGLANG_K31_W4PAD128; RIG ONLY): the layer's 128-row W4 'pre' GEMM when the word is on
    and R (< 128) has the same W4 tactic row as 128 (band 1), else None."""
    key = (w4.pre.n, w4.pre.k, rows)
    ok = _W4PAD.get(key)
    if ok is None:
        ok = False
        if 0 < rows < 128 and envs.SGLANG_K31_W4PAD128.get():
            from sglang.kernels.ops.gemm.k31_pre.w4 import w4_tactic

            t = w4_tactic(w4.pre.n, w4.pre.k, rows)
            ok = t is not None and t == w4_tactic(w4.pre.n, w4.pre.k, 128)
            _w4_log_once(f"PAD128 WORD {rows}", f"{_W4PAD_TAG}: rows {rows} {'pad to 128' if ok else 'R-row call (other band)'}")
        _W4PAD[key] = ok
    return w4.pre.get(128) if ok else None


def _w4pad128_view(x4: torch.Tensor, xs: torch.Tensor, k: int, rows: int):
    """The 128-row view of x4's storage (same row stride), or None (logged) when it would leave the storage or the swizzled
    scales hold less than one 128-row tile."""
    kp = -(-(k // 32) // 4) * 4
    need = x4.storage_offset() + 127 * x4.stride(0) + x4.shape[1]
    if x4.stride(1) != 1 or x4.untyped_storage().nbytes() < need * x4.element_size() or xs.numel() < 128 * kp:
        _w4_log_once(f"PAD128 DECLINE {rows}", f"{_W4PAD_TAG}: no 128-row view (stride {tuple(x4.stride())}, storage "
                     f"{x4.untyped_storage().nbytes()} B < {need * x4.element_size()} B, or scales {xs.numel()} < {128 * kp}); R-row call")
        return None
    return x4.as_strided((128, x4.shape[1]), (x4.stride(0), 1))


def k31_kpk_gemm_w4(st, x: torch.Tensor) -> Optional[torch.Tensor]:
    """[R, N] BF16 = mxfp4(x) @ w4^T on the W4 'pre' band of R; None (the caller's MXFP8 KPK path) when the layer has no W4 state
    or R has no W4 band. x BF16 [R, K] with unit column stride."""
    w4 = getattr(st, "w4", None)
    if w4 is None:
        return None
    rows = x.shape[0]
    gemm = w4.pre.get(rows) if x.dim() == 2 and x.shape[1] == st.k and x.dtype == torch.bfloat16 else None
    if gemm is None:
        W4_STATS["fallback_calls"] += 1
        _w4_log_once(f"FALLBACK {rows}", f"rows {rows}: no W4 band, MXFP8 KPK path")
        return None
    from sglang.kernels.ops.gemm.k31_pre.w4 import mxfp4_cast

    x4, xs = mxfp4_cast(x, swizzle=True)
    out = torch.empty((rows, st.n), dtype=torch.bfloat16, device=x.device)
    gemm(x4, xs, w4.weight, w4.scale_swz, out)
    W4_STATS["calls"] += 1
    _w4_log_once(f"PATH w4 {rows}", f"W4A4 'pre' GEMM rows {rows} N {st.n} (token cast BF16 -> MXFP4, kind mxf4)")
    return out
