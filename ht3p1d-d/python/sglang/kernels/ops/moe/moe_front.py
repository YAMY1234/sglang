"""K3 MoE front: merged gate + routed_expert_down_proj GEMM, and the fp32 router.

The unfused MoE front -- the path every EP-a2a / WideEP deployment takes -- runs
three ops over the same `hidden_states [T, 7168]`:

    router_logits = gate(hidden_states)                     # [896, 7168]  12.85 MB
    topk_output   = topk(hidden_states, router_logits)
    routed_input  = routed_expert_down_proj(hidden_states)   # [3584, 7168] 51.4 MB

Plain [M, 896] fp32 logits go to route_radix. This module covers what that
cannot: the merged front.

**fused_front** -- the two GEMMs share their input, so their weights are merged
and one cuBLAS GEMM emits `[T, 896 + 3584]` fp32; a single epilogue kernel then
runs the top-k on the gate slice and casts the latent slice to bf16.  Routing
stays bit-identical to the fp32 path and routed_input comes out dense.

**overlap** -- the original fp32 gate + top-k run on the model's side stream
while the latent down-projection runs on the main stream. The streams join
before expert dispatch, and the side stream is then reused by the existing
shared-expert overlap.

Measured in-graph on a GB300, us per MoE layer:

    T            512    768   1024   1280   2048   2560   4096   8192  16384
    baseline    31.1   37.6   50.9   54.3   91.5   99.3  152.7  304.7  629.3
    merged      26.1   37.3   46.7      -      -      -      -      -      -
    overlap     29.0   33.7   46.5   52.4   90.5   96.4  151.2  307.1  637.8

The fastest strategy is non-monotonic because cuBLAS changes GEMM algorithms at
specific row counts. A GB300 JSON table therefore opts exact, repeatedly
measured token counts into overlap; unmeasured shapes keep the conservative
defaults (merged through 1024, unfused above it). This captures the clear 768
and 2560 wins without regressing 512, 8192, or 16384.

A bf16-output merged GEMM was measured too (fastest at T=1, 11.8 us).  It is not
used: bf16 rounds the router logits and moves the selected expert set on 2-25% of
rows depending on T, for ~1.2 us -- and from T>=8 it loses to the fp32 variant
anyway, because its routed_input is a strided slice a dense-input runner must copy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

import json
import os

NUM_EXPERTS = 896
TOPK = 16

# Above this token count the merged GEMM stops paying by default; see the table
# above. A device strategy table may override individual, measured token counts
# with the dual-stream overlap.
MERGED_FRONT_MAX_TOKENS = 1024

_CONFIG_DIR = os.path.join(os.path.dirname(__file__), "configs", "moe_front")

# Kernel tunables, per token bucket, from the JSON table.
#   block_size  threads per CTA; sets experts-per-thread in the radix select
#               (896 / block_size). 224 -> 4, 448 -> 2.
#   cast_vec    fp32 elements each thread converts per step in the latent cast.
#   cast_first  issue the cast before the select (loads in flight during the
#               radix rounds) or after it.
# Fallbacks when no tuned table matches the device. Both were the sweep's most
# common winners: cast_vec 8 is 32 B/thread, the Blackwell vector-load limit, and
# it won at every one of the 28 token counts measured; issuing the cast after the
# select beat issuing it before almost everywhere.
DEFAULT_EPILOGUE_CONFIG = {"block_size": 224, "cast_vec": 8, "cast_first": False}

# Tables kept in Python because source overlays ship .py files only; same format as
# the JSON files, which take precedence. VR: in-block sweep, every config bit-identical.
_BUILTIN_TABLES = {
    ("epilogue", "NVIDIA_VR_NVL72"): {
        **{
            m: {"block_size": 448, "cast_vec": 8, "cast_first": False}
            for m in (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 66, 70, 72, 80, 88)
            + (94, 96, 104, 112, 120, 128, 140, 160, 192, 224, 256, 320, 384)
        },
        **{
            m: {"block_size": 224, "cast_vec": 8, "cast_first": False}
            for m in (448, 512, 640, 768, 896)
        },
        1024: {"block_size": 224, "cast_vec": 8, "cast_first": True},
    },
}

_tables = {}


def _table(kind: str, device_name: str):
    path = os.path.join(
        _CONFIG_DIR,
        f"{kind},E={NUM_EXPERTS},topk={TOPK},device_name={device_name}.json",
    )
    if path not in _tables:
        table = _BUILTIN_TABLES.get((kind, device_name))
        if os.path.exists(path):
            with open(path) as f:
                table = {int(k): v for k, v in json.load(f)["configs"].items()}
        _tables[path] = table
    return _tables[path]


def _device_name(device) -> str:
    return torch.cuda.get_device_name(device).replace(" ", "_").replace("/", "_")


def get_config(kind: str, num_tokens: int, device, default: dict) -> dict:
    """Tuned config for the nearest token bucket at or below `num_tokens`."""
    table = _table(kind, _device_name(device))
    if not table:
        return dict(default)
    pick = min(table)
    for k in sorted(table):
        if k <= num_tokens:
            pick = k
        else:
            break
    return dict(table[pick])


def get_front_strategy(num_tokens: int, device) -> str:
    """Return the measured front strategy for this exact workload.

    GEMM algorithm changes make the merged/overlap crossover non-monotonic in
    M. Therefore strategy tables are exact-match only. Unmeasured shapes keep
    the robust defaults: merged fp32 through 1024 tokens, then unfused.
    """
    table = _table("strategy", _device_name(device))
    if table is not None and num_tokens in table:
        return str(table[num_tokens])
    return "merged_fp32" if num_tokens <= MERGED_FRONT_MAX_TOKENS else "unfused"


def _front_cflags():
    from sglang.srt.environ import envs

    if envs.SGLANG_K31_ONLINE_EPLB.get():
        return ["-O3", "-DSGLANG_K31_ONLINE_EPLB"]
    return ["-O3"]


@cache_once
def _jit_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "moe_front",
        *args,
        cuda_files=["moe/route_radix.cuh"],
        cuda_wrappers=[
            ("front_epilogue", f"FusedFrontEpilogueKernel<{args}>::run"),
            ("front_epilogue_mapped", f"FusedFrontEpilogueKernel<{args}>::run_mapped"),
        ],
        # No fast-math: scoring and expert-id selection must stay comparable to
        # route_radix / the Triton router under ties and NaN.
        extra_cuda_cflags=_front_cflags(),
    )


@cache_once
def _jit_module_trig() -> Module:
    # K3.1 EPITRIG (wexp WEXPR164.4, 12-01, Claude Code; word SGLANG_K31_GENPHASE_EPI_TRIGGER): the same epilogue kernels
    # with kEarlyTrigger = true, in their own module so the default module and its build stay as they were.
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "moe_front_trig",
        *args,
        cuda_files=["moe/route_radix.cuh"],
        cuda_wrappers=[
            ("front_epilogue", f"FusedFrontEpilogueKernel<{args}, true>::run"),
            ("front_epilogue_mapped", f"FusedFrontEpilogueKernel<{args}, true>::run_mapped"),
        ],
        extra_cuda_cflags=_front_cflags(),
    )


_EPI_TRIGGER_LOGGED = set()

# K3.1 SPLITCAST (wcore WCORER161.33, 12-02 PST, Claude Code; word SGLANG_K31_FRONT_SPLITCAST, default off): the same
# epilogue with kSplitCast = true (grid 2M: blocks [0, M) run the top-k select, blocks [M, 2M) cast one latent row each),
# plain and early-trigger, in its own module so the default module and its build stay as they were. Rows 1-96 only
# (the measured range, wcore w8p5); above that the served epilogue runs. Under STAGE_FOLD the fold epilogue splits the
# same way (_jit_module_fold_split, wcore WCORER161.34).
_FRONT_SPLITCAST_MAX_ROWS = 96
_SPLITCAST_LOGGED = set()


def _front_splitcast_on() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_K31_FRONT_SPLITCAST.get()


@cache_once
def _jit_module_split() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "moe_front_split",
        *args,
        cuda_files=["moe/route_radix.cuh"],
        cuda_wrappers=[
            ("front_epilogue", f"FusedFrontEpilogueKernel<{args}, false, true>::run"),
            ("front_epilogue_mapped", f"FusedFrontEpilogueKernel<{args}, false, true>::run_mapped"),
            ("front_epilogue_trig", f"FusedFrontEpilogueKernel<{args}, true, true>::run"),
            ("front_epilogue_trig_mapped", f"FusedFrontEpilogueKernel<{args}, true, true>::run_mapped"),
        ],
        extra_cuda_cflags=_front_cflags(),
    )


class FrontStage(NamedTuple):
    """K3.1 STFOLD (wexp WEXPR164.7, 12-01, Claude Code; word SGLANG_K31_GENPHASE_STAGE_FOLD): a GenPhase session's
    staged-input buffers. fused_front(stage=...) writes them as the vk stager (megamoe_rubin/staging.py, MXFP4, no
    EPLB) would from the epilogue's own outputs: x / x_sf (pad columns zeroed), topk_idx (-1 for padded rows,
    invalid ids and the dead rows [M, capacity)), topk_weights (0 where masked), route_error [1, id]."""

    x: torch.Tensor  # [C, row bytes] uint8 view of the session's packed E2M1 rows
    x_sf: torch.Tensor  # [C, sf_cols] uint8 view of its UE8M0 scales
    topk_idx: torch.Tensor  # [C, topk] int32
    topk_weights: torch.Tensor  # [C, topk] fp32
    route_error: torch.Tensor  # [2] int64 sticky flag
    pad: Optional[torch.Tensor]  # [M] uint8 view of the bool padding mask, or None
    num_experts: int  # physical expert count of the EP group


@cache_once
def _jit_module_fold() -> Module:
    # K3.1 STFOLD: the staging epilogue (FusedFrontStageKernel, route_radix.cuh) in its own module, so the default
    # module and its build stay as they were; *_trig = with the EPITRIG early trigger.
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "moe_front_fold",
        *args,
        cuda_files=["moe/route_radix.cuh"],
        cuda_wrappers=[
            ("front_stage", f"FusedFrontStageKernel<{args}, false>::run"),
            ("front_stage_mapped", f"FusedFrontStageKernel<{args}, false>::run_mapped"),
            ("front_stage_trig", f"FusedFrontStageKernel<{args}, true>::run"),
            ("front_stage_trig_mapped", f"FusedFrontStageKernel<{args}, true>::run_mapped"),
            ("front_stage_mapped_counted", f"FusedFrontStageKernel<{args}, false>::run_mapped_counted"),  # wexp ECOUNT v0.1
            ("front_stage_trig_mapped_counted", f"FusedFrontStageKernel<{args}, true>::run_mapped_counted"),
        ],
        extra_cuda_cflags=_front_cflags(),
    )


# K3.1 SPLITCAST under STFOLD (wcore WCORER161.34, 12-02 PST, Claude Code; word SGLANG_K31_FRONT_SPLITCAST, default off):
# the staging epilogue with kSplitCast = true (grid 2M + dead-row blocks: blocks [0, M) the top-k select + staged ids /
# weights, blocks [M, 2M) the bf16 cast + MXFP4 staging of one latent row each), in its own module so the fold module
# and its build stay as they were. Rows 1-96 only (_FRONT_SPLITCAST_MAX_ROWS); above that the fold module runs.
@cache_once
def _jit_module_fold_split() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "moe_front_fold_split",
        *args,
        cuda_files=["moe/route_radix.cuh"],
        cuda_wrappers=[
            ("front_stage", f"FusedFrontStageKernel<{args}, false, 0, true>::run"),
            ("front_stage_mapped", f"FusedFrontStageKernel<{args}, false, 0, true>::run_mapped"),
            ("front_stage_trig", f"FusedFrontStageKernel<{args}, true, 0, true>::run"),
            ("front_stage_trig_mapped", f"FusedFrontStageKernel<{args}, true, 0, true>::run_mapped"),
            ("front_stage_mapped_counted", f"FusedFrontStageKernel<{args}, false, 0, true>::run_mapped_counted"),  # wexp ECOUNT v0.1
            ("front_stage_trig_mapped_counted", f"FusedFrontStageKernel<{args}, true, 0, true>::run_mapped_counted"),
        ],
        extra_cuda_cflags=_front_cflags(),
    )


_STAGE_FOLD_LOGGED = set()


@cache_once
def available() -> bool:
    import logging

    try:
        _jit_module()
        return True
    except Exception as e:  # pragma: no cover - toolchain dependent
        logging.getLogger(__name__).warning(
            f"Failed to load the JIT MoE front kernels: {e}"
        )
        return False


# K3.1 MoE front split-K (FSK1; wcore WCORER153.10, 11-30 PST, Claude Code; VR200 internal). Under
# SGLANG_K31_MOE_FRONT_SPLITK (default off) the merged [896 + latent, 7168] BF16 -> FP32 front GEMM runs vLLM's
# split-K kernel (each cluster rank accumulates one exact K slice in FP32, rank 0 sums the peers' partials through
# DSMEM and stores once: no separate split-K reduce launch; weights are requested before the PDL wait) at 1-96 rows,
# with vLLM's ROUTER_LATENT tactics (M tile, token tile, split, stages). Elsewhere, and for a weight first seen
# inside a CUDA-graph capture, cuBLAS as before.
# Ported from wzhao18/vllm eafa84b50 vllm/models/kimi_k3/nvidia/specialized_decode/runtime/sp_mlp.py
# (ROUTER_LATENT, SplitKFront); the kernel is the VPORT-vendored copy of its gemm/projection.py + gemm/splitk.py.
_FRONT_SPLITK_TACTICS = (
    (1, 32, (64, 32, 2, 9)),
    (33, 64, (64, 64, 2, 6)),
    (65, 80, (64, 80, 2, 5)),
    (81, 96, (64, 96, 2, 5)),
)
_FRONT_SPLITK_MAX_ROWS = 96
_FRONT_SPLITK_STATE = {"prepared": 0, "capture_miss": 0}


def _front_splitk_on() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_K31_MOE_FRONT_SPLITK.get()


# 2CTA v0.2 (wcore WCORER162.10, 12-02 PST, Claude Code; internal only, rule 25). Modified by NVIDIA.
# Under SGLANG_K31_MOE_FRONT_2CTA (default off) the split-K front at _FRONT_2CTA_ROWS rows runs SplitKGemm2Cta: each
# CTA pair issues one tcgen05 cta_group::2 M128 MMA a K16 (64 weight rows a CTA as before, half the token tile a CTA),
# so the same launch SMEM holds more ring stages. Same weight rows a CTA, split, K slices and split-K adds: bitwise
# the off path (wcore f2c2b at 33-96, f2c6 at 1-32, M). Rig (M, 1-GPU chain): -0.60..-1.67 us a call vs the table
# tactic and -0.07..-1.39 vs FTN at 40-92 rows; about 0 (copy between calls) to -1.5 (back to back under PDL) at 17-32.
# Tactic (64, N, 2, stages, 'cg2'), N = rows rounded up to 16.
_FRONT_2CTA_ROWS = (1, 96)
_FRONT_2CTA_LOGGED = []


def _front_2cta_on() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_K31_MOE_FRONT_2CTA.get()


def front_2cta_policies(policies: dict) -> dict:
    """``policies`` with every row count in _FRONT_2CTA_ROWS moved to a SplitKGemm2Cta tactic (64, N, 2, stages,
    'cg2'): N = the rows rounded up to 16, the most stages that fit the launch SMEM."""
    from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.gemm.splitk_cg2 import (
        cg2_stages_fit,
    )

    lo, hi = _FRONT_2CTA_ROWS
    out = dict(policies)
    for m in policies:
        if lo <= m <= hi:
            n = -(-m // 16) * 16
            out[m] = (64, n, 2, cg2_stages_fit(n, 2), "cg2")
    return out


# 2CTA v0.3 HI (wcore WCORER165.11, 12-02 PST, Claude Code; internal only, rule 25). Modified by NVIDIA.
# Under SGLANG_K31_MOE_FRONT_2CTA_HI (default off; acts only with SGLANG_K31_MOE_FRONT_SPLITK=1 and
# SGLANG_K31_MOE_FRONT_2CTA=1) the front at _FRONT_2CTA_HI_ROWS rows (served: cuBLAS) runs SplitKGemm2Cta as well:
# N = rows rounded up to 16, the most stages that fit (N 112 / 128 -> 6, 144 / 160 -> 5). Not bitwise cuBLAS there
# (split-K FP32 order; error vs FP64 about half cuBLAS's, wcore f2c7 / f2c8, M). Rig (f2c7 / f2c8, M, 1-GPU chain):
# -0.43..-1.33 us a call vs cuBLAS at 104-160 rows with a copy between calls; +0.55 at 176, so the band stops at 160.
_FRONT_2CTA_HI_ROWS = (97, 160)
_FRONT_2CTA_HI_LOGGED = []


def _front_2cta_hi_on() -> bool:
    from sglang.srt.environ import envs

    return (
        envs.SGLANG_K31_MOE_FRONT_2CTA_HI.get()
        and envs.SGLANG_K31_MOE_FRONT_2CTA.get()
        and envs.SGLANG_K31_MOE_FRONT_SPLITK.get()
    )


def front_2cta_hi_policies(policies: dict) -> dict:
    """``policies`` plus a SplitKGemm2Cta tactic (64, N, 2, stages, 'cg2') at every row of _FRONT_2CTA_HI_ROWS:
    N = the rows rounded up to 16, the most stages that fit the launch SMEM."""
    from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.gemm.splitk_cg2 import (
        cg2_stages_fit,
    )

    lo, hi = _FRONT_2CTA_HI_ROWS
    out = dict(policies)
    for m in range(lo, hi + 1):
        n = -(-m // 16) * 16
        out[m] = (64, n, 2, cg2_stages_fit(n, 2), "cg2")
    return out


# FTN v0.1 (wcore WCORER162.5, 12-02 PST, Claude Code; internal only, rule 25). Modified by NVIDIA.
# Under SGLANG_K31_MOE_FRONT_TIGHT_N (default off) the split-K front at _FRONT_TIGHT_N_ROWS rows uses a token tile of
# the call's rows rounded up to 8 (cg1 M64 N steps of 8; the epilogue's 4-value stores need 64 x N / 128 % 4 == 0)
# instead of the table's 64 / 80 / 96, and the most ring stages that fit the launch SMEM. Same M tile, split and K
# slices, so every output element keeps its FP32 accumulation order: bitwise the off path. Rig (wcore f2c1, M, chain):
# -0.77 / -0.68 / -0.24 us a call at 40 / 48 / 88 rows.
_FRONT_TIGHT_N_ROWS = (33, 96)
_FRONT_TIGHT_N_LOGGED = []


def _front_tight_n_on() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_K31_MOE_FRONT_TIGHT_N.get()


def front_tight_policies(policies: dict) -> dict:
    """``policies`` (rows -> (M tile, token tile, split, stages)) with the token tile of each row count in
    _FRONT_TIGHT_N_ROWS cut to the rows rounded up to 8 and its stages raised to the most that fit; rows whose
    rounded count equals the table's token tile, and rows outside the band, keep the table tactic."""
    from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.gemm.splitk import (
        splitk_smem_bytes,
        splitk_smem_capacity,
    )

    cap = splitk_smem_capacity()
    lo, hi = _FRONT_TIGHT_N_ROWS
    out = dict(policies)
    for m, (mt, n, split, stages) in policies.items():
        nt = -(-m // 8) * 8
        if not lo <= m <= hi or nt >= n:
            continue
        st = stages
        while splitk_smem_bytes((mt, nt, split, st + 1)) <= cap:
            st += 1
        out[m] = (mt, nt, split, st)
    return out


# K3.1 MPREF v0.1 (wcore WCORER330.8, 12-07 PST, Claude Code; internal only, rule 25). Modified by NVIDIA.
# Under SGLANG_K31_MOE_FRONT_MPREF (default off; 0 = the A/B off value) the merged front's cg2 codes at _FRONT_MPREF_ROWS rows
# (the split-K / 2CTA front: (64, N, 2, the stages that fit the launch SMEM), N = rows rounded up to 16) are swapped for codes
# of the same M tile, N tile and split with k31_front_graph v0.5's RPREF ring (min(stages that fit 334,848 B, K tiles a
# split): 12 / 11 / 10 at N 64 / 80 / 96, K 7168), launched in VR200's oversized shared-memory mode, so the GEMM loads more of
# its weight tiles before its PDL wait. Same tactic shape and split -> the same FP32 sum order: bitwise the off path (wcore
# flp2 SMP, M: 0 mismatches at 64 / 96 rows, -0.28 / -0.29 us a call on 1 GPU). The stage-fold epilogue after the GEMM is
# unchanged; rows without a cg2 tactic keep their code. A ring that does not fit or a refused mode raises at preparation
# (the word is on: no silent fall-back).
_FRONT_MPREF_ROWS = (49, 96)
_FRONT_MPREF_LOGGED = []


def _front_mpref_on() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_K31_MOE_FRONT_MPREF.get()


def front_mpref_apply(prep) -> dict:
    """MPREF v0.1: swap ``prep``'s cg2 codes at _FRONT_MPREF_ROWS rows for RPREF-ring codes (same M tile, N tile and split);
    returns {rows: RPREF tactic}, also kept as ``prep.mpref``."""
    from sglang.kernels.ops.moe import k31_front_graph as fg
    from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.common.host import (
        architecture,
    )

    lo, hi = _FRONT_MPREF_ROWS
    idx = prep.device.index if prep.device.index is not None else torch.cuda.current_device()
    k, arch = prep.weight.shape[1], architecture(prep.device)
    out = {}
    with torch.accelerator.device_index(idx):
        for m in range(lo, hi + 1):
            t = prep.policies.get(m)
            if t is None or t[-1] != "cg2":
                continue
            rt = fg.rpref_tactic(t[1], k, t[2])
            prep.kernels[m] = fg._compile_rpref(rt, arch, idx)
            prep.extra[m] = prep.weight_map(rt[0])
            prep.policies[m] = (*rt, "cg2")
            out[m] = rt
    prep.mpref = out
    return out


def _front_splitk_projection(weight: torch.Tensor):
    """The prepared split-K projection bound to ``weight`` (compile is cached per
    tactic; the weight TMA map is per weight), or None inside a CUDA-graph capture
    when ``weight`` was never seen eagerly (the graph then keeps cuBLAS)."""
    prep = getattr(weight, "_k31_front_splitk", None)
    if (
        prep is not None
        and prep.weight.data_ptr() == weight.data_ptr()
        and prep.weight.shape == weight.shape
    ):
        return prep
    if torch.cuda.is_current_stream_capturing():
        _FRONT_SPLITK_STATE["capture_miss"] += 1
        if _FRONT_SPLITK_STATE["capture_miss"] == 1:
            import logging

            logging.getLogger(__name__).warning(
                "K31 MoE front split-K: a front weight was first seen inside a "
                "CUDA-graph capture; that graph keeps cuBLAS for it"
            )
        return None
    from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.gemm.projection import (
        PreparedProjection,
    )

    policies = {
        m: tactic for lo, hi, tactic in _FRONT_SPLITK_TACTICS for m in range(lo, hi + 1)
    }
    if _front_tight_n_on():  # FTN v0.1
        policies = front_tight_policies(policies)
        if not _FRONT_TIGHT_N_LOGGED:
            import logging

            _FRONT_TIGHT_N_LOGGED.append(1)
            changed = sorted({tuple(t) for t in policies.values()} - {t for _, _, t in _FRONT_SPLITK_TACTICS})
            logging.getLogger(__name__).info(
                "K31_MOE_FRONT_TIGHT_N ENGAGED weight %s rows %d-%d tactics %s",
                tuple(weight.shape), *_FRONT_TIGHT_N_ROWS, changed,
            )
    if _front_2cta_on():  # 2CTA v0.2 (after any FTN block: 2CTA wins at 1-96)
        policies = front_2cta_policies(policies)
        if not _FRONT_2CTA_LOGGED:
            import logging

            _FRONT_2CTA_LOGGED.append(1)
            cg2 = sorted({tuple(t) for t in policies.values() if t[-1] == "cg2"})
            logging.getLogger(__name__).info(
                "K31_MOE_FRONT_2CTA ENGAGED weight %s rows %d-%d tactics %s",
                tuple(weight.shape), *_FRONT_2CTA_ROWS, cg2,
            )
    if _front_2cta_hi_on():  # 2CTA v0.3 HI (after the v0.2 block): cg2 at 97-160 rows
        policies = front_2cta_hi_policies(policies)
        if not _FRONT_2CTA_HI_LOGGED:
            import logging

            _FRONT_2CTA_HI_LOGGED.append(1)
            lo, hi = _FRONT_2CTA_HI_ROWS
            tac = sorted({tuple(policies[m]) for m in range(lo, hi + 1)})
            logging.getLogger(__name__).info(
                "K31_MOE_FRONT_2CTA_HI ENGAGED weight %s rows %d-%d tactics %s",
                tuple(weight.shape), lo, hi, tac,
            )
    prep = PreparedProjection(weight, policies, output_dtype=torch.float32).prepare()
    if _front_mpref_on():  # MPREF v0.1 (wcore, 12-07): RPREF-ring cg2 codes at _FRONT_MPREF_ROWS rows, same tactic and split
        swapped = front_mpref_apply(prep)
        if not _FRONT_MPREF_LOGGED:
            import logging

            from sglang.kernels.ops.moe import k31_front_graph as _fg

            _FRONT_MPREF_LOGGED.append(1)
            logging.getLogger(__name__).info(
                "K31_MOE_FRONT_MPREF ENGAGED weight %s rows %d-%d swapped %d tactics %s (oversized smem %d B, mode %d)",
                tuple(weight.shape), *_FRONT_MPREF_ROWS, len(swapped), sorted(set(swapped.values())),
                _fg.RPREF_SMEM, _fg.SMEM_MODE_OVERSIZED,
            )  # fmt: skip
    weight._k31_front_splitk = prep
    _FRONT_SPLITK_STATE["prepared"] += 1
    if _FRONT_SPLITK_STATE["prepared"] == 1:
        import logging

        logging.getLogger(__name__).info(
            "K31 MoE front split-K ON (SGLANG_K31_MOE_FRONT_SPLITK=1): vLLM SplitKGemm "
            "at 1-%d rows, FP32 out, weight %s",
            _FRONT_SPLITK_MAX_ROWS,
            tuple(weight.shape),
        )
    return prep


def _front_gemm_fp32(hidden_states: torch.Tensor, merged_weight: torch.Tensor) -> torch.Tensor:
    """[M, 7168] bf16 x [N, 7168]^T bf16 -> [M, N] fp32: the split-K kernel under
    SGLANG_K31_MOE_FRONT_SPLITK at 1-96 rows, else cuBLAS."""
    m = hidden_states.shape[0]
    if (
        (1 <= m <= _FRONT_SPLITK_MAX_ROWS or (m <= _FRONT_2CTA_HI_ROWS[1] and _front_2cta_hi_on()))  # 2CTA v0.3 HI
        and _front_splitk_on()
        and hidden_states.stride(1) == 1
        and (hidden_states.stride(0) * hidden_states.element_size()) % 16 == 0
        and hidden_states.data_ptr() % 16 == 0
        and hidden_states.shape[1] % 256 == 0
    ):
        prep = _front_splitk_projection(merged_weight)
        # 2CTA v0.3 HI: above 96 rows only a projection prepared with the HI band runs (else cuBLAS, as served)
        if prep is not None and (m <= _FRONT_SPLITK_MAX_ROWS or m in prep.kernels):
            out = torch.empty(
                (m, merged_weight.shape[0]),
                dtype=torch.float32,
                device=hidden_states.device,
            )
            return prep.run(hidden_states, out)
    return torch.mm(hidden_states, merged_weight.t(), out_dtype=torch.float32)


# merged front: [gate | down] GEMM -> top-k + routed_input


def fused_front_covered(
    hidden_states: torch.Tensor,
    merged_weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    topk: int,
    latent: int,
) -> bool:
    """[T<=MERGED_FRONT_MAX_TOKENS, 7168] bf16 x [896 + latent, 7168] bf16, fp32
    bias, top-16, latent a multiple of 4."""
    return (
        hidden_states.dim() == 2
        and merged_weight.dim() == 2
        and hidden_states.dtype == torch.bfloat16
        and merged_weight.dtype == torch.bfloat16
        and bias is not None
        and bias.dtype == torch.float32
        and bias.numel() == NUM_EXPERTS
        and int(topk) == TOPK
        and merged_weight.shape[0] == NUM_EXPERTS + latent
        and merged_weight.shape[1] == hidden_states.shape[1]
        and latent % 4 == 0
        and 0 < hidden_states.shape[0] <= MERGED_FRONT_MAX_TOKENS
        and hidden_states.stride(1) == 1
        and merged_weight.stride(1) == 1
    )


def fused_front(
    hidden_states: torch.Tensor,
    merged_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    latent: int,
    topk: int = TOPK,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    apply_routed_scaling_factor_on_output: bool = False,
    config: Optional[dict] = None,
    id_map: Optional[torch.Tensor] = None,
    early_trigger: bool = False,  # K3.1 EPITRIG: the epilogue releases its PDL dependent right after its wait
    stage: Optional[FrontStage] = None,  # K3.1 STFOLD: also write these GenPhase staged inputs
    front_graph: Optional[bool] = None,  # K3.1 FRONT_GRAPH (wcore WCORER218.15): None = the word decides, False = served
    count: Optional[torch.Tensor] = None,  # wexp ECOUNT v0.1: [E] int32 logical-id row counts (needs stage and id_map)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merged front GEMM + fused top-k/cast epilogue.

    ``id_map`` (optional [E] int32, SGLANG_K3_ROUTER_PHYSICAL_ORDER): emit
    ``id_map[row]`` as each selected expert's id; slot order and weights are
    those of the unmapped call.

    Returns ``(topk_weights [M, topk] fp32, topk_ids [M, topk] int32,
    routed_input [M, latent] bf16)``.
    """
    M = hidden_states.shape[0]
    device = hidden_states.device
    if config is None:
        config = get_config("epilogue", M, device, DEFAULT_EPILOGUE_CONFIG)

    if count is not None and (stage is None or id_map is None):  # wexp ECOUNT v0.1
        raise ValueError("fused_front: count needs stage (STAGE_FOLD) and id_map (the counted form is mapped)")
    if stage is not None and front_graph is not False:  # wexp ECFG (ECOUNT v0.1.3): FRONT_GRAPH takes the mapped + counted form
        # K3.1 FRONT_GRAPH (wcore WCORER218.15, 12-04, Claude Code; SGLANG_K31_FRONT_GRAPH, default off; k31_front_graph.py):
        # router GEMM + select-only staging on a side stream beside the latent GEMM whose epilogue writes the latent
        # stage, joined here. None = not covered (rows outside 1-96, id_map, a capture-time first sight): served below.
        from sglang.kernels.ops.moe import k31_front_graph

        if k31_front_graph.enabled():
            out = k31_front_graph.front_graph(
                hidden_states,
                merged_weight,
                correction_bias,
                latent,
                topk,
                renormalize,
                routed_scaling_factor,
                apply_routed_scaling_factor_on_output,
                int(config["block_size"]),
                early_trigger,
                stage,
                id_map=id_map,
                count=count,  # wexp ECFG (ECOUNT v0.1.3)
            )
            if out is not None:
                return out

    # fp32 out keeps routing exact; the extra output traffic versus bf16 is
    # M x (896 + latent) x 2 bytes, negligible against the 64 MB weight read at
    # the sizes this path serves.
    merged = _front_gemm_fp32(hidden_states, merged_weight)

    weights = torch.empty((M, topk), dtype=torch.float32, device=device)
    ids = torch.empty((M, topk), dtype=torch.int32, device=device)
    routed = torch.empty((M, latent), dtype=torch.bfloat16, device=device)

    args = (
        merged,
        correction_bias,
        weights,
        ids,
        routed,
        topk,
        float(routed_scaling_factor if routed_scaling_factor is not None else 1.0),
        bool(renormalize),
        bool(apply_routed_scaling_factor_on_output),
        int(config["block_size"]),
        int(config["cast_vec"]),
        bool(config["cast_first"]),
    )
    if stage is not None:  # K3.1 STFOLD: the staging epilogue (no cast_vec: 8 fp32 a thread, four threads a scale block)
        fargs = args[:10] + (
            args[11],
            stage.x,
            stage.x_sf,
            stage.topk_idx,
            stage.topk_weights,
            stage.route_error,
            stage.pad if stage.pad is not None else stage.x_sf,
            stage.pad is not None,
            int(stage.num_experts),
        )
        fsplit = M <= _FRONT_SPLITCAST_MAX_ROWS and _front_splitcast_on()  # K3.1 SPLITCAST under STFOLD
        fmod = _jit_module_fold_split() if fsplit else _jit_module_fold()
        name = "front_stage_trig" if early_trigger else "front_stage"
        if fsplit:
            skey = ("fold", bool(early_trigger), torch.cuda.is_current_stream_capturing())
            if skey not in _SPLITCAST_LOGGED:
                import logging

                _SPLITCAST_LOGGED.add(skey)
                logging.getLogger(__name__).info(
                    "K3.1 FRONT SPLITCAST ENGAGED (stage-fold epilogue grid 2M + dead rows: top-k blocks + latent stage "
                    "blocks; %s; %s; %d rows, capacity %d)",
                    "early trigger" if early_trigger else "no early trigger",
                    "graph capture" if skey[2] else "eager",
                    M,
                    stage.topk_idx.shape[0],
                )
        key = (bool(early_trigger), torch.cuda.is_current_stream_capturing())
        if key not in _STAGE_FOLD_LOGGED:
            import logging

            _STAGE_FOLD_LOGGED.add(key)
            logging.getLogger(__name__).info(
                "K3.1 GenPhase STAGE_FOLD epilogue writes the staged inputs (%s; %s; %d rows, capacity %d)",
                "early trigger" if early_trigger else "no early trigger",
                "graph capture" if key[1] else "eager",
                M,
                stage.topk_idx.shape[0],
            )
        if count is not None:  # wexp ECOUNT v0.1
            getattr(fmod, name + "_mapped_counted")(*fargs, id_map, count)
        elif id_map is None:
            getattr(fmod, name)(*fargs)
        else:
            getattr(fmod, name + "_mapped")(*fargs, id_map)
        return weights, ids, routed
    split = M <= _FRONT_SPLITCAST_MAX_ROWS and _front_splitcast_on()  # K3.1 SPLITCAST
    name = "front_epilogue"
    if split:
        mod = _jit_module_split()
        if early_trigger:
            name = "front_epilogue_trig"
        key = (bool(early_trigger), torch.cuda.is_current_stream_capturing())
        if key not in _SPLITCAST_LOGGED:
            import logging

            _SPLITCAST_LOGGED.add(key)
            logging.getLogger(__name__).info(
                "K3.1 FRONT SPLITCAST ENGAGED (front epilogue grid 2M: top-k blocks + latent cast blocks; %s; %s; %d rows)",
                "early trigger" if early_trigger else "no early trigger",
                "graph capture" if key[1] else "eager",
                M,
            )
    if early_trigger:  # K3.1 EPITRIG
        if not split:
            mod = _jit_module_trig()
        if not _EPI_TRIGGER_LOGGED:
            import logging

            _EPI_TRIGGER_LOGGED.add(M)
            logging.getLogger(__name__).info(
                "K3.1 GenPhase EPI_TRIGGER ENGAGED (front epilogue releases its PDL dependent after its wait; %d rows)", M
            )
    elif not split:
        mod = _jit_module()
    if id_map is None:
        getattr(mod, name)(*args)
    else:
        getattr(mod, name + "_mapped")(*args, id_map)
    return weights, ids, routed
