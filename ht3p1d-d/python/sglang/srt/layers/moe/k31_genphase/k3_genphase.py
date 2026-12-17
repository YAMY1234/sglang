# SPDX-License-Identifier: Apache-2.0
# wexp WEXPR161.8 (Claude Code). Ours, except the two constants marked 'Ported from' (rule 15). Internal only (rule 25).
"""K3.1 decode MoE on vLLM's Rubin GenPhase MegaMoE (vk/, ported from wzhao18/vllm eafa84b50).

One K3GenPhaseMoE per process serves every MoE layer: one vk RubinMegaMoE on the EP group with ONE bucket, the
GenPhase decode kernel at FUSED_BUCKET_TOKENS rows a rank, pure MXFP4 (W4A4) routed experts, the MXFP8 E4M3 shared
expert fused in (its FC1 tiles run under the dispatch) and the latent RMSNorm folded into the top-k reduce, die-local
on a GPU with a trusted SM -> die map. Per layer it holds the kernel-layout weights; forward() returns
``(rms_norm(sum_k w_k * expert_k(latent)), shared_expert(x))``.

Lock step (vk runtime.py module docstring): every EP rank calls every layer, in the same order, with the same
``ep_tokens`` (an EP-uniform per-rank row count, e.g. the captured graph's padded rows); ranks with no rows still call.

Inputs in OUR storage (what SGLang holds before the DeepGEMM MegaMoE transform):
- routed: w13 (E, 2I, H/2) packed E2M1 bytes, gate rows first; w2 (E, H, I/2); their block-32 scales as fp32 exact powers
  of two (or UE8M0 bytes), (E, 2I, H/32) and (E, H, I/32). Converted exactly (ue8m0_bytes); anything else raises.
- shared: basis-B MXFP8 (ModelOpt cast, mxfp8_quantize_modelopt): row-major FP8 E4M3 gate_up (2I_s, H_s) and down
  (H_s, I_s) with [N, K/32] UE8M0 bytes (or an F8_128x4 plane). Re-swizzled, no requantization.
- shared input: MXFP8 E4M3 rows + F8_128x4 E8M0 scales in this object's capacity buffers (shared_input_buffers()).
"""

from __future__ import annotations

import dataclasses
import logging
import os
from typing import NamedTuple, Optional, Sequence

import torch

logger = logging.getLogger(__name__)

# wexp GPMASK (SGLANG_K31_GENPHASE_MASK_ONCE=1): Python-call counters of K3GenPhaseMoE._padding_mask under the word
# (CUDA graph replays do not count).
MASK_STATS = {"builds": 0, "reuses": 0}
_MASK_LOGGED: set = set()

# Ported from wzhao18/vllm eafa84b50 vllm/models/kimi_k3/nvidia/megamoe_rubin/experts.py:130 (RUBIN_WIDE_EP_DECODE_TOKENS).
FUSED_BUCKET_TOKENS = 128


def decode_knobs(max_tokens: int = FUSED_BUCKET_TOKENS):
    """Ported from wzhao18/vllm eafa84b50 vllm/models/kimi_k3/nvidia/megamoe_rubin/experts.py:174-197
    (RUBIN_GENPHASE_DECODE_KNOBS = RUBIN_GENPHASE_FUSED_SHARED_KNOBS): the values, copied. experts.py itself is not
    vendored (it imports the vLLM runtime). wexp: a bucket of more than one 128-token shared block drops
    shared_fc2_no_park, which the kernel admits for one shared token block only (vk fc12_scheduler.py l.197-198)."""
    from .vk.nvidia.megamoe_rubin.config import RubinKnobs

    one_block = -(-int(max_tokens) // 128) == 1
    # wexp NP2 v0.3: SGLANG_K31_WEXP_NP2=1 keeps the no-park shared FC2 claim above one shared token block (fc12_scheduler admits it).
    nopark = one_block or os.environ.get("SGLANG_K31_WEXP_NP2", "0") == "1"
    decode_impl = (("claim_exhausted_skip", True),) + ((("shared_fc2_no_park", True),) if nopark else ())
    return RubinKnobs(
        mma_tiler_mnk=(256, 128, 256),
        cluster_shape_mn=(2, 1),
        fallback_cluster_shape_mn=None,
        schedule_policy=("decode", None),
        work_id_mode="atomic_counter",
        fc2_use_bulk=True,
        fc2_tma_stages=2,
        epi_flag_batches=(1, 4),
        token_in_flag_batch=1,
        token_back_mode="epi_warps",
        reduce_topk_in_kernel=False,
        decode_impl=decode_impl,
    )


def ue8m0_bytes(scale: torch.Tensor) -> torch.Tensor:
    """MX block scales as UE8M0 bytes. uint8 / float8_e8m0fnu: as they are. float32: every value must be an exact
    power of two 2^e with e in [-127, 127] (byte e + 127: the fp32 exponent field, same bias; 2^-127 is the fp32
    subnormal 0x00400000 -> byte 0). Anything else raises; nothing is rounded."""
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if scale.dtype == torch.uint8:
        return scale.contiguous()
    if e8m0 is not None and scale.dtype == e8m0:
        return scale.contiguous().view(torch.uint8)
    if scale.dtype != torch.float32:
        raise TypeError(f"MX scales must be uint8, float8_e8m0fnu or float32, got {scale.dtype}.")
    bits = scale.contiguous().view(torch.int32)
    exp = (bits >> 23) & 0xFF
    normal = ((bits & 0x7FFFFF) == 0) & (exp >= 1) & (exp <= 254) & (bits >= 0)
    sub127 = bits == 0x00400000
    if not bool((normal | sub127).all()):
        raise ValueError("MX scales are not exact powers of two in the E8M0 range.")
    return torch.where(sub127, torch.zeros_like(exp), exp).to(torch.uint8)


def _f8_128x4(scale: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """[rows, cols] UE8M0 bytes -> the F8_128x4 swizzled plane; a plane already (1-D or numel != rows * cols) passes."""
    from .vk.nvidia.megamoe_rubin.weights import to_blocked

    s = ue8m0_bytes(scale)
    if s.dim() == 2 and tuple(s.shape) == (rows, cols):
        return to_blocked(s)
    return s.reshape(-1)


def die_local_available() -> bool:
    """Whether this GPU has a trusted SM -> die map (vk die_local); the kernel layout is placed per die when it has."""
    from .vk.nvidia.megamoe_rubin import die_local as dl

    return dl.current_die_sm_mask32() is not None


def _wexp_nsplit_on() -> bool:
    """wexp NSPLIT word SGLANG_K31_WEXP_NSPLIT (rig only, default off)."""
    return os.environ.get("SGLANG_K31_WEXP_NSPLIT", "0") == "1"



def _wexp_s4a4_on() -> bool:
    """wexp S4A4 word SGLANG_K31_WEXP_S4A4 (apply_s4a4.py v0.2; default off): the fused shared expert in MXFP4 W4A4."""
    return os.environ.get("SGLANG_K31_WEXP_S4A4", "0") == "1"


def shared_mxfp4_cast_(layer, rows_per_chunk: int = 1024) -> None:
    """wexp S4A4: load-time cast of a GenPhase shared-expert linear's BF16 weight [N, K] to MXFP4 (vk quantize_mxfp4_block32, row
    chunks to bound its temporaries; per-row blocks, so the bytes equal one unchunked call): weight <- E2M1 codes [N, K/2] uint8,
    weight_scale_inv <- UE8M0 [N, K/32] uint8 (in place of the ModelOpt MXFP8 cast; the BF16 checkpoint is quantized once)."""
    from torch.nn import Parameter

    from .vk.nvidia.megamoe_rubin import weights as W

    w = layer.weight.data
    if w.dtype != torch.bfloat16 or w.dim() != 2 or w.shape[1] % 32:
        raise ValueError(f"SGLANG_K31_WEXP_S4A4: shared-expert weight must be BF16 [N, K % 32 == 0], got {tuple(w.shape)} {w.dtype}.")
    n, k = w.shape
    q = torch.empty((n, k // 2), dtype=torch.uint8, device=w.device)
    sc = torch.empty((n, k // 32), dtype=torch.uint8, device=w.device)
    for r0 in range(0, n, rows_per_chunk):
        q[r0 : r0 + rows_per_chunk], sc[r0 : r0 + rows_per_chunk] = W.quantize_mxfp4_block32(w[r0 : r0 + rows_per_chunk])
    layer.weight.data = q
    layer.weight.requires_grad_(False)
    if getattr(layer, "weight_scale_inv", None) is not None:
        layer.weight_scale_inv.data = sc
        layer.weight_scale_inv.requires_grad_(False)
    else:
        layer.register_parameter("weight_scale_inv", Parameter(sc, requires_grad=False))
    layer.weight_scale_inv.format_ue8m0 = True
    layer.input_scale = None
    layer._k31_s4a4 = True


def _prepare_shared_weights_mxfp4(gate_up, gate_up_scale, down, down_scale, *, die_local: bool):
    """wexp S4A4: MXFP4 shared expert (E2M1 codes gate_up [2I_s, H_s/2], down [H_s, I_s/2]; UE8M0 [N, K/32]) -> (fc1, fc2) of vk
    prepare_mxfp4_mxfp8_weights(quant_kind 'mxfp4') as one expert; FC1's feature halves homed per die on a uint8 view."""
    from .vk.nvidia.megamoe_rubin import die_local as dl
    from .vk.nvidia.megamoe_rubin import weights as W

    gu, dn = W._u8(gate_up), W._u8(down)
    hs, is_ = 2 * gu.shape[1], gu.shape[0] // 2
    if tuple(dn.shape) != (hs, is_ // 2):
        raise ValueError(f"SGLANG_K31_WEXP_S4A4: shared down {tuple(dn.shape)} != ({hs}, {is_ // 2}) for gate_up {tuple(gu.shape)}.")
    kw = W.prepare_mxfp4_mxfp8_weights(
        gu[None], ue8m0_bytes(gate_up_scale)[None], dn[None], ue8m0_bytes(down_scale)[None],
        hidden=hs, intermediate=is_, quant_kind="mxfp4",
    )
    fc1, fc2 = kw.fc1, kw.fc2
    if die_local:
        v = fc1[0].permute(0, 2, 1)
        fc1 = (dl.place_halves(v.view(torch.uint8)).view(v.dtype).permute(0, 2, 1), fc1[1])
    return fc1, fc2


def nsplit_die_major(kw):
    """wexp NSPLIT (rig only): the expert-major GenPhase layout (vk RubinMoeWeights, MXFP4) -> MegaMoE n_split's die-major layout
    (die_aware "on"): entry h * E + e holds weight rows [h N/2, (h + 1) N/2) of expert e, in the kernel's row order (FC1: the
    16-row gate/up interleave, so a half keeps whole gate/up pairs: features [h I/2, (h + 1) I/2)). Codes: physical K-major
    (E, N, K/2) -> (2E, N/2, K/2). SF: each expert's 32x4x4-swizzled plane is row-block outer (weights.to_blocked), so with
    N/2 % 128 == 0 its row half h is the contiguous byte half h -> (2E, SF/2). Byte moves only (uint8 views)."""
    import torch

    if kw.quant_kind not in ("mxfp4", "mxfp4_mxfp8") or kw.fc1_alpha is not None:
        raise ValueError(f"nsplit_die_major: MXFP4 weights only, got {kw.quant_kind!r}.")

    def codes(t):
        p = t.permute(0, 2, 1)
        if not p.is_contiguous():
            raise ValueError(f"nsplit_die_major: codes not K-major {tuple(t.shape)} {tuple(t.stride())}.")
        e, n, kb = p.shape
        if n % 256:
            raise ValueError(f"nsplit_die_major: {n} weight rows: each die half must be whole 128-row SF blocks.")
        u = p.view(torch.uint8).view(e, 2, n // 2, kb).transpose(0, 1).contiguous().view(2 * e, n // 2, kb)
        return u.view(t.dtype).permute(0, 2, 1), n

    def scales(s, n):
        if not s.is_contiguous() or s.dim() != 2 or s.shape[1] % 2:
            raise ValueError(f"nsplit_die_major: scales {tuple(s.shape)}.")
        e, cols = s.shape
        u = s.view(torch.uint8).view(e, 2, cols // 2).transpose(0, 1).contiguous().view(2 * e, cols // 2)
        return u.view(s.dtype)

    c1, n1 = codes(kw.fc1[0])
    c2, n2 = codes(kw.fc2[0])
    return kw._replace(fc1=(c1, scales(kw.fc1[1], n1)), fc2=(c2, scales(kw.fc2[1], n2)))


def prepare_routed_weights(w13, w13_scale, w2, w2_scale, *, die_local: Optional[bool] = None):
    """Static (no runtime, no collective): our MXFP4 storage -> the GenPhase kernel layout (a vk RubinMoeWeights).
    w13 (E, 2I, H/2) packed E2M1 bytes, gate rows first; w2 (E, H, I/2); scales as UE8M0 bytes or exact fp32 powers of two
    (ue8m0_bytes). die_local None = this GPU's die map when it has one."""
    from .vk.nvidia.megamoe_rubin import die_local as dl
    from .vk.nvidia.megamoe_rubin import weights as W

    if die_local is None:
        die_local = die_local_available()
    kw = W.prepare_weights(
        "mxfp4",
        w13.contiguous().view(torch.uint8),
        ue8m0_bytes(w13_scale),
        w2.contiguous().view(torch.uint8),
        ue8m0_bytes(w2_scale),
        hidden=w13.shape[2] * 2,
        intermediate=w13.shape[1] // 2,
    )
    if die_local and _wexp_nsplit_on():
        kw = nsplit_die_major(kw)  # wexp NSPLIT: die-major; place_experts homes entries [0, E) on die 0, [E, 2E) on die 1
    return dl.place_experts(kw) if die_local else kw


def prepare_shared_weights(gate_up, gate_up_scale, down, down_scale, *, die_local: Optional[bool] = None):
    """Static: the basis-B MXFP8 shared expert (ModelOpt row-major FP8 E4M3 gate_up (2I_s, H_s) and down (H_s, I_s), [N, K/32]
    UE8M0 bytes or F8_128x4 planes) -> (fc1, fc2) of vk prepare_mxfp8_shared_weights; FC1's feature halves homed per die
    as vLLM's warmup_fused_shared does when die_local."""
    from .vk.nvidia.megamoe_rubin import die_local as dl
    from .vk.nvidia.megamoe_rubin import weights as W

    if die_local is None:
        die_local = die_local_available()
    if _wexp_s4a4_on():  # wexp S4A4: MXFP4 codes + UE8M0 from shared_mxfp4_cast_
        return _prepare_shared_weights_mxfp4(gate_up, gate_up_scale, down, down_scale, die_local=die_local)
    hs, is_ = gate_up.shape[1], gate_up.shape[0] // 2
    fc1, fc2 = W.prepare_mxfp8_shared_weights(
        gate_up.contiguous(),
        _f8_128x4(gate_up_scale, 2 * is_, hs // 32),
        down.contiguous(),
        _f8_128x4(down_scale, hs, is_ // 32),
        hidden=hs,
        intermediate=is_,
    )
    if die_local:
        fc1 = (dl.place_halves(fc1[0].permute(0, 2, 1)).permute(0, 2, 1), fc1[1])
    return fc1, fc2


class _Layer(NamedTuple):
    weights: object  # vk RubinMoeWeights
    fc1: tuple
    fc2: tuple
    norm_weight: torch.Tensor
    norm_eps: float


class K3GenPhaseMoE:
    def __init__(
        self,
        group,
        *,
        num_experts: int,
        top_k: int,
        hidden: int,
        intermediate: int,
        shared_hidden: int,
        shared_intermediate: int,
        situ_beta: float,
        situ_linear_beta: float,
        die_local: bool = True,
        max_tokens: int = FUSED_BUCKET_TOKENS,
        bucket_tokens: Optional[Sequence[int]] = None,
    ):
        from .vk.nvidia.megamoe_rubin import die_local as dl
        from .vk.nvidia.megamoe_rubin.config import RubinBucket, RubinMoeProblem
        from .vk.nvidia.megamoe_rubin.runtime import RubinMegaMoE

        self.problem = RubinMoeProblem(
            num_experts=num_experts,
            top_k=top_k,
            hidden=hidden,
            intermediate=intermediate,
            situ_beta=float(situ_beta),
            situ_linear_beta=float(situ_linear_beta),
            quant_kind="mxfp4",
        )
        mask = dl.current_die_sm_mask32() if die_local else None
        if die_local and mask is None:
            raise RuntimeError("K3GenPhaseMoE: die_local asked but this GPU has no trusted SM -> die map.")
        self.die_local = mask is not None
        caps = sorted({int(t) for t in bucket_tokens}) if bucket_tokens else [int(max_tokens)]
        if caps[0] < 1:
            raise ValueError(f"K3GenPhaseMoE: bucket capacities {caps} must be >= 1.")
        # wexp H-2BUCKET: one vk session per capacity; self.bucket is the largest (capacity check, eager calls),
        # forward(bucket_rows=r) picks the smallest bucket holding r (r EP-uniform: vk lock step).
        self.buckets = [
            RubinBucket(
                variant="genphase",
                max_tokens=t,
                knobs=decode_knobs(t),
                max_sm_count=None,
                die_sm_mask32=mask,
                shared=(int(shared_hidden), int(shared_intermediate)),
            )
            for t in caps
        ]
        self.bucket = self.buckets[-1]
        self.rt = RubinMegaMoE(self.problem, group, self.buckets)
        self.shared_hidden, self.shared_intermediate = int(shared_hidden), int(shared_intermediate)
        dev = torch.device("cuda", torch.cuda.current_device())
        rows = -(-self.bucket.max_tokens // 128) * 128
        if _wexp_s4a4_on():  # wexp S4A4: FP4 shared input [rows, H_s / 2]; the scale plane is the same size (block 32)
            if _wexp_nsplit_on() and os.environ.get("SGLANG_K31_WEXP_S4NS", "0") != "1":  # wexp S4NS v0.1
                raise ValueError("SGLANG_K31_WEXP_S4A4 needs SGLANG_K31_WEXP_NSPLIT off (the homogeneous shared path has "
                                 "no n_split).")
            if _wexp_nsplit_on():  # wexp S4NS v0.1
                logger.info("K3.1 wexp S4NS active: S4A4 shared expert under n_split (SGLANG_K31_WEXP_S4NS=1)")  # wexp S4NS v0.1
            from .vk.nvidia.megamoe_rubin.weights import fp4_storage_dtype as _wexp_fp4

            self._sx = torch.zeros((rows, self.shared_hidden // 2), dtype=_wexp_fp4(), device=dev)
            logger.info("K3.1 wexp S4A4 active: fused shared expert MXFP4 W4A4 (shared input %s %s, shared_hidden %d)",
                        tuple(self._sx.shape), self._sx.dtype, self.shared_hidden)
        else:
            self._sx = torch.zeros((rows, self.shared_hidden), dtype=torch.float8_e4m3fn, device=dev)
        sf_cols = -(-(self.shared_hidden // 32) // 4) * 4
        self._sx_sf = torch.zeros((rows * sf_cols,), dtype=torch.uint8, device=dev)
        self.layers: dict = {}
        self._warm = False
        # wexp GPMASK: SGLANG_K31_GENPHASE_MASK_ONCE=1 builds the padding mask once a forward (_padding_mask);
        # unset / 0 keeps the per-layer form.
        self._mask_once = os.environ.get("SGLANG_K31_GENPHASE_MASK_ONCE", "0") == "1"
        # K3.1 MXUP (wcore WCORER161.39, Claude Code): SGLANG_K31_GENPHASE_MXUP=1 makes the fused-RMSNorm reduce also
        # write the MXFP8 copy (E4M3 + F8_128x4 UE8M0, FlashInfer mxfp8_quantize recipe) of its output, and mx_up()
        # runs the latent up_proj on it (torch._scaled_mm). Unset / 0 = the served code path.
        self._mxup = os.environ.get("SGLANG_K31_GENPHASE_MXUP", "0") == "1"
        self._mx_last = None
        # wcore LUPRE (SGLANG_K31_LUPRE, default off; k31_lupre.py): mx_up's latent up on k31_pre's 'pre' GEMM
        # (2-CTA swap tactic, weight prologue before griddepcontrol.wait) for 1..SGLANG_K31_LUPRE_MAX_ROWS rows.
        self._lupre = None
        if self._mxup:
            from . import k31_lupre

            if k31_lupre.enabled():
                self._lupre = k31_lupre.LupreUp(device=dev)
        # wexp MXUP4 (SGLANG_K31_WEXP_MXUP4 1 / 2, default 0; wexp_mxup4.py): the reduce tail writes MXFP4 and mx_up runs the
        # latent up W4A4 on k31_pre's 'pre' W4 GEMM for every n (LUPRE / torch._scaled_mm are then not used).
        self._mx4 = None
        if self._mxup:
            from . import wexp_mxup4

            if wexp_mxup4.word():
                self._mx4 = wexp_mxup4.MxUp4(device=dev)
        self._first_layer = None
        self._pad = None
        self._pad_key = None
        self._pad_last = None

    # -- weights -----------------------------------------------------------------------------------------------------

    def check_routed_shapes(self, w13: torch.Tensor, w2: torch.Tensor) -> None:
        p = self.problem
        epr = p.num_experts // self.rt.world
        want13, want2 = (epr, 2 * p.intermediate, p.hidden // 2), (epr, p.hidden, p.intermediate // 2)
        if tuple(w13.shape) != want13 or tuple(w2.shape) != want2:
            raise ValueError(f"K3GenPhaseMoE: routed weights {tuple(w13.shape)} / {tuple(w2.shape)}, want {want13} / {want2} "
                             "(local experts, packed E2M1).")

    def register_layer(self, layer_id, kw, fc1: tuple, fc2: tuple, norm_weight: torch.Tensor, norm_eps: float) -> None:
        """Weights already in the kernel layout (prepare_routed_weights / prepare_shared_weights, placed as this GPU's
        die map says) for one MoE layer. The caller checks the routed shapes against the problem (check_routed_shapes)."""
        nw = norm_weight.detach().to(torch.bfloat16).contiguous()
        self.layers[layer_id] = _Layer(kw, fc1, fc2, nw, float(norm_eps))
        try:
            self._first_layer = min(self.layers)
        except TypeError:
            self._first_layer = next(iter(self.layers))

    def add_layer(
        self,
        layer_id,
        w13: torch.Tensor,
        w13_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        shared_gate_up: torch.Tensor,
        shared_gate_up_scale: torch.Tensor,
        shared_down: torch.Tensor,
        shared_down_scale: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> None:
        """prepare_routed_weights + prepare_shared_weights + register_layer (tests; the model calls the three)."""
        if tuple(shared_gate_up.shape) != (2 * self.shared_intermediate, self.shared_hidden):
            raise ValueError(f"K3GenPhaseMoE: shared gate_up {tuple(shared_gate_up.shape)} != "
                             f"({2 * self.shared_intermediate}, {self.shared_hidden}).")
        self.check_routed_shapes(w13, w2)
        kw = prepare_routed_weights(w13, w13_scale, w2, w2_scale, die_local=self.die_local)
        fc1, fc2 = prepare_shared_weights(shared_gate_up, shared_gate_up_scale, shared_down, shared_down_scale,
                                          die_local=self.die_local)
        self.register_layer(layer_id, kw, fc1, fc2, norm_weight, norm_eps)

    def shared_input_buffers(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(x [cap, H_s] FP8 E4M3, x_sf F8_128x4 E8M0 bytes): the caller quantizes the shared input into these."""
        return self._sx, self._sx_sf

    def _fused(self, layer: _Layer):
        from .vk.nvidia.megamoe_rubin.session import FusedSharedArgs

        return FusedSharedArgs(self._sx, self._sx_sf.view(torch.float8_e8m0fnu), layer.fc1, layer.fc2)

    # -- boot (collective; before CUDA graph capture) -----------------------------------------------------------------

    def warmup(self) -> None:
        first = next(iter(self.layers.values()))
        self.rt.warmup(first.weights, shared=self._fused(first))
        for layer in self.layers.values():
            self.rt.prepare_rmsnorm(layer.weights, layer.norm_weight, layer.norm_eps, mx=self._mxup)
        if self._lupre is not None:
            # wcore LUPRE (SGLANG_K31_LUPRE): compile now, before any CUDA-graph capture (symbolic shapes: one compile
            # covers every N and n; K = the latent width).
            self._lupre.warm(self.shared_hidden, self.problem.hidden)
        if self._mx4 is not None:
            # wexp MXUP4: compile and build every per-n wrapper now, before any CUDA-graph capture.
            self._mx4.warm(self.shared_hidden, self.problem.hidden, self.bucket.max_tokens)
        self._warm = True

    # -- call ---------------------------------------------------------------------------------------------------------

    def _padding_mask(self, layer_id, n: int, valid_rows, device) -> torch.Tensor:
        """is_padding = arange(n) >= valid_rows (bool (n,)), per layer unless SGLANG_K31_GENPHASE_MASK_ONCE=1.

        Under the word the mask is built at the first registered MoE layer of each forward, and again whenever the
        layer order restarts (layer_id not above the last one seen) or the rows, the bound tensor or the capture
        state change; the later layers of the same forward reuse it. valid_rows is the forward's one bound tensor
        (forward_batch.moe_num_token_non_padded()): a static buffer keeps its pointer while its VALUE changes between
        steps, so the pointer alone never carries a mask into the next forward. Under CUDA graphs every graph
        captures its own first-layer build, which replays every step; its later layers read that graph's mask."""
        if not self._mask_once:
            return torch.arange(n, device=device) >= valid_rows
        capturing = torch.cuda.is_current_stream_capturing()
        if isinstance(valid_rows, torch.Tensor):
            bound = (valid_rows.data_ptr(), tuple(valid_rows.shape), valid_rows.dtype, str(valid_rows.device))
        else:
            bound = ("value", valid_rows)
        key = (int(n), bound, str(device), capturing)
        last = self._pad_last
        self._pad_last = layer_id
        try:
            restart = layer_id == self._first_layer or last is None or not (layer_id > last)
        except TypeError:
            restart = True
        if restart or self._pad is None or key != self._pad_key:
            self._pad = torch.arange(n, device=device) >= valid_rows
            self._pad_key = key
            MASK_STATS["builds"] += 1
            return self._pad
        MASK_STATS["reuses"] += 1
        if capturing not in _MASK_LOGGED:
            _MASK_LOGGED.add(capturing)
            logger.info(
                "K3.1 GenPhase MASK_ONCE ENGAGED (%s; mask reused at layer %s, built at layer %s, %d rows)",
                "graph capture" if capturing else "eager",
                layer_id,
                self._first_layer,
                n,
            )
        return self._pad

    def padding_mask(self, layer_id, n: int, valid_rows, device) -> torch.Tensor:
        """K3.1 STFOLD (wexp WEXPR164.7, Claude Code): the padding mask forward() builds for this layer (same
        SGLANG_K31_GENPHASE_MASK_ONCE rules), for a caller that stages the inputs itself; hand it back as
        forward(is_padding=...) so the layer builds it once."""
        return self._padding_mask(layer_id, n, valid_rows, device)

    def stage_session(self, bucket_rows: Optional[int] = None):
        """K3.1 STFOLD: (bucket, vk session) that forward(bucket_rows=...) launches; the session's x / x_sf /
        topk_idx / topk_weights are the staged kernel inputs (and rt.route_error the stager's error flag)."""
        bucket = self.bucket if bucket_rows is None else self.rt.select_bucket(int(bucket_rows))
        return bucket, self.rt.sessions[bucket]

    def forward(
        self,
        layer_id,
        latent: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        ep_tokens: Optional[int],
        valid_rows: Optional[torch.Tensor] = None,
        owner: Optional[str] = None,
        bucket_rows: Optional[int] = None,
        prestaged: bool = False,  # K3.1 STFOLD: the inputs are already staged (rt.forward skips its stager)
        is_padding: Optional[torch.Tensor] = None,  # K3.1 STFOLD: a mask built by padding_mask() for this layer
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._warm:
            raise RuntimeError("K3GenPhaseMoE.forward before warmup().")
        layer = self.layers[layer_id]
        n = latent.shape[0]
        if is_padding is None and valid_rows is not None and not prestaged:
            is_padding = self._padding_mask(layer_id, n, valid_rows, latent.device)
        bucket = self.bucket if bucket_rows is None else self.rt.select_bucket(int(bucket_rows))
        if self._mxup:
            self._mx_last = (bucket, n)
        return self.rt.forward(
            latent,
            topk_ids,
            topk_weights,
            layer.weights,
            bucket=bucket,
            is_padding=is_padding,
            owner=owner,
            ep_tokens=ep_tokens,
            rmsnorm=(layer.norm_weight, layer.norm_eps),
            shared=self._fused(layer),
            prestaged=prestaged,
            mx=self._mxup,
        )

    def mx_up(self, n: int, w_q: torch.Tensor, w_sf: torch.Tensor) -> torch.Tensor:
        """K3.1 MXUP: [n, N] BF16 = the MXFP8 copy of the last forward's n normed rows @ w_q.T (quantize_up_weight)."""
        last = self._mx_last
        if last is None or last[1] != n:
            raise RuntimeError(f"K3.1 MXUP: mx_up({n}) does not follow an MXUP forward of {n} rows (last {last}).")
        q, sf = self.rt.mx_rows(last[0], n)
        if self._mx4 is not None:
            return self._mx4(q, sf, w_q, w_sf)  # wexp MXUP4: W4A4 on the MXFP4 tail (never MXFP8 under the word)
        if self._lupre is not None:
            # wcore LUPRE (SGLANG_K31_LUPRE): None = rows outside its gate (torch._scaled_mm below).
            out = self._lupre(q, sf, w_q, w_sf)
            if out is not None:
                return out
        return torch._scaled_mm(q, w_q.t(), scale_a=sf, scale_b=w_sf, out_dtype=torch.bfloat16)

    def wexp_mx4_check(self, normed: torch.Tensor, n: int, w_q: torch.Tensor, w_sf: torch.Tensor, out: torch.Tensor) -> None:
        """wexp MXUP4 CHECK (SGLANG_K31_WEXP_MXUP4_CHECK=1, smoke only): this launch's MXFP4 tail bytes vs the FP64 rule
        cast of the BF16 normed rows the same reduce wrote, and the W4 output vs FP64 (wexp_mxup4.MxUp4.check)."""
        last = self._mx_last
        if self._mx4 is None or last is None or last[1] != n:
            raise RuntimeError(f"K3.1 MXUP4 CHECK: no MXUP4 launch of {n} rows to check (last {last}).")
        q, sf = self.rt.mx_rows(last[0], n)
        self._mx4.check(normed[:n], q, sf, w_q, w_sf, out)


def mx_sf_index(rows: int, k: int, device) -> torch.Tensor:
    """K3.1 MXUP: flat F8_128x4 positions [rows, k // 32] of a 1x32-block scale plane (FlashInfer layout_128x4)."""
    r = torch.arange(rows, device=device).view(-1, 1)
    c = torch.arange(k // 32, device=device).view(1, -1)
    return ((r // 128) * (-(-(k // 32) // 4)) + c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + c % 4


def quantize_up_weight(w: torch.Tensor):
    """K3.1 MXUP: (w_q [N, K] float8_e4m3fn, w_sf float8_e8m0fnu F8_128x4, n_inexact) of a BF16 [N, K] weight by
    FlashInfer mxfp8_quantize (cute-dsl, 1x32 blocks along K); n_inexact counts elements whose dequantized value
    differs from w (0 when w already holds MXFP8 values of this recipe)."""
    from flashinfer import SfLayout, mxfp8_quantize

    if w.dtype != torch.bfloat16 or w.dim() != 2 or not w.is_contiguous() or w.shape[1] % 128:
        raise ValueError(f"K3.1 MXUP: weight must be a contiguous BF16 [N, K] with K % 128 == 0, got {w.dtype} "
                         f"{tuple(w.shape)}.")
    n_, k = w.shape
    q, s = mxfp8_quantize(w, is_sf_swizzled_layout=True, alignment=32, backend="cute-dsl",
                          sf_swizzle_layout=SfLayout.layout_128x4)
    q = q.view(torch.float8_e4m3fn).view(n_, k)
    sb = s.view(torch.uint8).reshape(-1)[mx_sf_index(n_, k, w.device)].to(torch.int32)  # [N, K // 32] exponents
    deq = q.float().view(n_, k // 32, 32) * torch.exp2((sb - 127).float()).unsqueeze(-1)
    n_inexact = int((deq.view(n_, k) != w.float()).sum().item())
    return q, s.view(torch.float8_e8m0fnu), n_inexact


def same_bucket_as_vk(problem, bucket) -> dict:
    """For checks: the fields a vk-side construction must share with this adapter (dataclasses.asdict of both)."""
    return {"problem": dataclasses.asdict(problem), "bucket": dataclasses.asdict(bucket)}
