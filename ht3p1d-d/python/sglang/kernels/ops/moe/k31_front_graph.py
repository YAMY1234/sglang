# wexp ECFG v0.1 (ECOUNT v0.1.3, WEXPR349.14, 12-08 PST, Claude Code; VR200 internal; RIG ONLY): front_graph(count=) -> the mapped + counted select entries (_mc); see _ecfg_pick.
"""K3.1 FRONT_GRAPH W4PW v0.1 (wcore WCORER331.6, 12-07 PST, Claude Code; VR200 internal; RIG ONLY; NVIDIA-private, rule 25).
W4PW = the base below + SGLANG_K31_FRONT_GRAPH_W4LAT_PREWAIT (EnvInt, default 2 = prewait_w4.W4_PREWAIT, the base exactly: the same
  compile key, codes and bytes). The W4A4 latent (W4LAT) loads this many weight k-blocks of 256 before its griddepcontrol.wait, so
  they stream under the front's PDL predecessor. Values 0..28; a value above the kernel's ring (14 stages at push 7, wcore pfront0)
  raises at preparation (W4PreGemm's check; no silent fall-back). Outputs are bitwise the base's (the prewait moves loads, not math;
  pfront0: every arm bitwise vs the eager served front after a poisoned input).
  Why (wcore pfront0, 1 GPU, graph of 8 (PDL predecessor -> front) pairs, M): prewait 14 vs 2 -0.29..-0.39 us a front after a 3.8-8.7
  us predecessor (M 24 / 48), +0.39 after a 2.7 us predecessor at M 24: it pays only when the front's real predecessor (the SP reduce)
  runs long enough; the bundle's leave-one-out decides.
Base header follows.
K3.1 FRONT_GRAPH RPART v0.2 (wcore WCORER331.4, 12-07 PST, Claude Code; VR200 internal; RIG ONLY; NVIDIA-private, rule 25).
RPART = the base below + SGLANG_K31_FRONT_GRAPH_RPART (EnvBool, default off; off = the base exactly: same tactics, codes, bytes).
  With the word on (needs SGLANG_K31_FRONT_GRAPH_RPREF=1, whose launch recipe it uses; preparation raises otherwise) and W4LAT on,
  a covered front of at most min(SGLANG_K31_FRONT_GRAPH_RPART_MAXROWS (default 48, at most 96), the W4LAT row cap) rows whose input
  has the MXFP4 copy W4LAT reads (looked up per call before the side-stream fork; the copy is handed on to the W4A4 latent) runs the
  router as the partials form of the served cg2 kernel (gemm/splitk_cg2_part.py, CTA-pair cluster (2, 1, 1), split
  SGLANG_K31_FRONT_GRAPH_RPART_SPLIT = 8 (or 4), ring = min(K tiles a split, what fits 327 KB), oversized shared-memory mode): no
  cluster DSMEM split-K sum; every split CTA stores its FP32 plane of a [M, split x 896] workspace (allocated per call on the
  current stream before the fork, as the base's [M, 896] router tensor). The select (kernels/jit/csrc/moe/k31_front_select_part.cuh)
  sums the planes in fixed order 0..split-1 and runs the served top-16 / stage-fold select unchanged. At split 4 the sum is bitwise
  the base router's. Every other call (no copy, W4LAT off, rows above the cap) runs the base router and select.
  Why only beside the W4A4 latent (wcore rpartt2, 1 GPU, graph of 8 fronts, M): split 8 on - off -0.38 / -0.39 us a front at 24 / 48
  rows beside the W4A4 latent, +1.00 / +1.00 beside the served BF16 latent (the 112 router CTAs and the BF16 latent's CTAs do not fit
  side by side, I). Precision: FP32 accumulation, a shorter sum order; error vs FP64 at split 8 1.0-1.35e-6 vs the base's
  2.25-2.65e-6 (rpartu, M).
Base header follows.
K3.1 FRONT_GRAPH v0.6 (FLATW4 piece 3, wcore WCORER330.12, 12-07 PST, Claude Code; VR200 internal; RIG ONLY; rule 25).
v0.6 = v0.5 + SGLANG_K31_FRONT_GRAPH_W4LAT (EnvBool, default off; off = v0.5 exactly: no cast, no new launch, the same bytes).
  With the word on, a covered front of at most SGLANG_K31_FRONT_GRAPH_W4LAT_MAXROWS rows (default 48, at most 64: push 7's limit)
  whose input has the MXFP4 copy that FLATW4 piece 1 publishes (k3_vllm_boundary.mx4_of, or a live view of the published tensor)
  runs its latent as the W4A4 'pre' GEMM (prewait_w4.W4PreGemm, tile ((256, 64), (2, 1), swap, 256), prewait 2 weight k-blocks)
  whose push 7 epilogue (FLATW4 piece 2) writes the latent stage (x nibbles, x_sf data columns of rows < M, routed BF16) as the
  served cg2 stage would from its own FP32 tile. The router branch is unchanged (BF16). The latent weights are cast once, at
  preparation, to MXFP4 (w4.mxfp4_cast, the KPK W4 rule, 128x4 swizzled scales): about 13.6 MB a MoE layer (E).
  push 7 reads its arguments (M, row pitches, x / x_sf / routed addresses) from a device buffer. Eager calls copy them per call
  (host-synchronous, eager only). Inside a CUDA-graph capture a call takes a slot of a per-device table, written once with the
  thread in relaxed capture mode on an idle stream outside the capture, so a replay launches no extra node.
  Without the copy, above the row cap, or with the slot table full, the served latent runs (counted in STATE, logged once).
  SGLANG_K31_FRONT_GRAPH_CHECK compares against the served BF16 latent, so it is skipped for W4LAT calls (counted).
  Precision: MXFP4 W4A4 on a dense linear (the MoE front latent-down), rule 7 "Allowed outright"; our kernel gate applies.
v0.5 header follows.
K3.1 FRONT_GRAPH v0.5 (wcore WCORER218.32, 12-04 PST, Claude Code; VR200 internal; RIG ONLY until a rig A/B keeps it;
NVIDIA-private, rule 25). v0.5 = v0.4 + SGLANG_K31_FRONT_GRAPH_RPREF; v0.4 = v0.3 + the side-stream priority. Both words are
EnvBool(False) in environ.py, so with only v0.3's words v0.5 runs v0.3 exactly (same tactics, same codes, same bytes).
  SGLANG_K31_FRONT_GRAPH_SIDE_PRIO=1 (v0.4, wcore fp7 / fptr1c): the side branch runs on the device's highest-priority stream.
  SGLANG_K31_FRONT_GRAPH_RPREF=1 (v0.5, wcore fp12 / fp13 / fp13r, DESIGN_TPSUM s44-s46): the router GEMM keeps its split and CTA
      count but is compiled with a ring of min(fit in 334,848 B, K tiles a split) stages and launched in VR200's oversized
      shared-memory mode (CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE = 3; c-kda's served OV launch is the precedent), so it loads all
      (N 16-32) or nearly all (N 48: 13 of 14) of its weight tiles before its PDL wait. Same tactic shape and split -> the same
      FP32 sum order: router output bitwise the RPREF-off router (fp13 / fp13r: max abs 0 at 24 / 48 / 96 rows). Rig (1 GPU, M):
      router + latent -0.68 / -0.47 and -0.76 / -0.54 us a call at 24 / 48 rows (two reads) against SIDE_PRIO alone.
      Any failure to set the mode raises at preparation (the word is on: no silent fall-back).
v0.3 header follows.
K3.1 FRONT_GRAPH v0.3 (wcore WCORER218.21, 12-04 PST, Claude Code; VR200 internal; RIG ONLY until a rig A/B keeps it;
NVIDIA-private, rule 25). Modified by NVIDIA. Design: lanes/wcore/DESIGN_TPSUM.md sections 9-15 and 20. v0.2 = v0.1 (WCORER218.15)
plus the HT band word; with SGLANG_K31_FRONT_GRAPH_HI off, v0.2 runs exactly v0.1's tactics and writes v0.1's bytes.
v0.3 = v0.2 plus the row cap SGLANG_K31_FRONT_GRAPH_MAXROWS (default 0 = no cap = v0.2): a front of more rows than the cap
returns None here, so moe_front runs the served front for it (the word-off bytes); the cap also bounds what is prepared.
Why (midx R30P01, M, LEAD ruling 12-04 04:09:25): v0.1 at MID was faster at front rows 24 / 48 and slower at 88 / 96 in situ.

Word SGLANG_K31_FRONT_GRAPH (default off; 0 = the A/B off value). It acts only on moe_front.fused_front(stage=...) calls
(the GenPhase STAGE_FOLD front) without an id_map, at 1-96 rows, and also at 97-208 rows when SGLANG_K31_FRONT_GRAPH_HI=1
(default off; the HT D band: graph bs up to 160 a DP rank x 5 verify tokens / TP4 = up to 200 front rows). Every other call
runs the served front. There the merged front (one [896 + latent, 7168] GEMM, then the stage-fold epilogue) becomes two branches
of the step's graph:
  side stream (one per device, owned here): the router GEMM on W[:896] (SplitKGemm2Cta) -> the select-only staging kernel
      (k31_front_select_stage.cuh: the served stage-fold select blocks, the dead-row ids and the scale pad columns, reading
      the router-only [M, 896] FP32 matrix);
  current stream: the latent GEMM on W[896:] (splitk_cg2_stage.SplitKGemm2CtaStage, split 2, the served cg2 tactic for
      these rows, main loop and split-K adds unchanged) whose split-rank-0 epilogue writes the latent stage (x nibbles and
      x_sf data columns of rows < M, routed bf16) from shared memory (smem mode, cvt nibbles);
  then the current stream waits for the side stream. The two branches write disjoint bytes of one FrontStage.
Router split per N (N = rows rounded up to 16): 4 at N <= 144 (v0.1's split at every N of 1-96), 2 at N >= 160 (wcore fg2, M:
split 4 fits only 2 stages at N 160-192 and loses 0.16 us a call at N 160; split 2 sums in the served merged GEMM's FP32 order).
Bytes (wcore fe5 / fe6 / fg1 / fg2, M, random weights): at 1-160 rows (served = the split-K / 2CTA HI cg2 GEMM) x, x_sf,
routed, staged ids and the dead rows equal the served stage bit for bit; routing weights differ in the last bits under split 4
(error vs FP64 about half the served path's) and are bitwise under split 2. At 161-208 rows the served front GEMM is cuBLAS,
so the latent and router FP32 sums differ in the last bits from ours (latent error vs FP64 within 1 % of served, fg2).
Weights are views of the merged front weight (no copy); the merged weight's own split-K projection is prepared too, so rows
outside the band keep the served split-K / 2CTA path.
Preparation (compiles: router and latent-stage tactics per N of the band, the select module) runs at the first eager call; a
weight first seen inside a CUDA-graph capture keeps the served front in that graph (one warning).
SGLANG_K31_FRONT_GRAPH_CHECK=1 (diagnostic; never in a timed arm): each call also runs the served front into shadow buffers and
compares. Where the served front GEMM is our cg2 tactic (bitwise mode) eager calls log one 'CHECK eager' line per row count and
captured graphs assert x / x_sf / routed / dead-row ids bitwise (torch._assert_async). Where it is not (cuBLAS rows: 161-208, or
97-160 without the served 2CTA HI words; tolerance mode) eager calls log one 'CHECK eager-tol' line per row count and graphs
assert the dead-row ids bitwise and every routed value within 2^-7 relative + 1e-4 of the row block's max |value| of served."""

import importlib
import logging
import os
from typing import Optional

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args
from sglang.kernels.ops.moe.moe_front import _front_cflags
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

NUM_EXPERTS = 896
TOPK = 16
ROWS = (1, 96)
ROWS_HI = (97, 208)
ROUTER_SPLIT4_MAX_N = 144
STATE = {"prepared": 0, "capture_miss": 0, "calls": 0, "captured": 0, "check_eager": 0, "check_graph": 0, "rpref_calls": 0,
         "rpref_codes": 0, "w4lat_calls": 0, "w4lat_captured": 0, "w4lat_nocopy": 0, "w4lat_args": 0, "w4lat_full": 0,
         "w4lat_check_skip": 0}
# v0.5 RPREF: VR200's oversized dynamic shared memory a CTA (334,848 B) and the function attribute that enables it.
RPREF_SMEM = 327 * 1024
SMEM_MODE_ATTR = 17  # CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE, by number when the bindings lack the name
SMEM_MODE_OVERSIZED = 3
LAST_CHECK = {}
_LOGGED = set()
_STREAMS = {}


def enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_K31_FRONT_GRAPH.get()


def side_prio_on() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_K31_FRONT_GRAPH_SIDE_PRIO.get()


def rpref_on() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_K31_FRONT_GRAPH_RPREF.get()


# RPART v0.2 (wcore WCORER331.4): the partials router + plane-summing select, only on calls whose latent runs W4A4.
STATE.update({"rpart_calls": 0, "rpart_captured": 0, "rpart_codes": 0, "rpart_nocopy": 0, "rpart_bf16": 0})
RPART_SPLITS = (4, 8)


def rpart_on() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_K31_FRONT_GRAPH_RPART.get()


def rpart_split() -> int:
    from sglang.srt.environ import envs

    s = int(envs.SGLANG_K31_FRONT_GRAPH_RPART_SPLIT.get())
    if s not in RPART_SPLITS:
        raise ValueError(f"FRONT_GRAPH RPART: SGLANG_K31_FRONT_GRAPH_RPART_SPLIT {s} not in {RPART_SPLITS}")
    return s


def rpart_cap() -> int:
    """SGLANG_K31_FRONT_GRAPH_RPART_MAXROWS (default 48), at most ROWS[1] (96): the rows that may run the partials router."""
    from sglang.srt.environ import envs

    return max(0, min(int(envs.SGLANG_K31_FRONT_GRAPH_RPART_MAXROWS.get()), ROWS[1]))


def _scp():
    return importlib.import_module(
        "sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.gemm.splitk_cg2_part"
    )


def part_tactic(n: int, k: int, split: int):
    """(64, N, split, stages): stages = min(K tiles a split, what fits RPREF_SMEM without the split-K mailbox)."""
    return _scp().part_tactic(int(n), int(k), int(split), RPREF_SMEM)


@cache_once
def _compile_part(tactic, arch, device_index):
    """RPART: splitk_cg2_part.compile_part, form P (cluster (2, 1, 1)), with RPREF's launch recipe (RPREF_SMEM, oversized mode)."""
    code = _scp().compile_part(tactic, "P", arch, device_index, RPREF_SMEM, SMEM_MODE_ATTR, SMEM_MODE_OVERSIZED)
    STATE["rpart_codes"] += 1
    return code


@cache_once
def _jit_select_part():
    args = make_cpp_args(is_arch_support_pdl())
    csrc = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "jit", "csrc")
    return load_jit(
        "k31_front_select_part",
        *args,
        cuda_files=["moe/k31_front_select_part.cuh"],
        cuda_wrappers=[
            ("select_part", f"wcore_rpart::FrontSelectStagePart<{args}, false>::run"),
            ("select_part_trig", f"wcore_rpart::FrontSelectStagePart<{args}, true>::run"),
            ("select_part_mc", f"wcore_rpart::FrontSelectStagePart<{args}, false>::run_mapped_counted"),  # wexp ECFG
            ("select_part_trig_mc", f"wcore_rpart::FrontSelectStagePart<{args}, true>::run_mapped_counted"),  # wexp ECFG
        ],
        extra_cuda_cflags=_front_cflags(),
        extra_include_paths=[csrc],
    )


def _w4_copy_checked(w, h: torch.Tensor):
    """RPART v0.2: h's MXFP4 copy (data, scales) when the W4A4 latent w covers this call and the copy fits it (fold_w4's own
    checks), else None. No count, no log: fold_w4 counts and logs a missing copy itself."""
    m = h.shape[0]
    if w is None or not w.covers(m) or h.shape[1] != w.k:
        return None
    cp = _mx4_copy(h)
    if cp is None:
        return None
    xq, xs = cp
    if not (
        xq.dtype == torch.uint8 and tuple(xq.shape) == (m, w.k // 2) and xq.is_contiguous() and xs.dtype == torch.uint8
        and xs.numel() >= _n128(m) * (w.k // 32)
    ):  # fmt: skip
        return None
    return cp


def hi_on() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_K31_FRONT_GRAPH_HI.get()


def check_on() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_K31_FRONT_GRAPH_CHECK.get()


def w4lat_on() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_K31_FRONT_GRAPH_W4LAT.get()


def w4lat_cap() -> int:
    """SGLANG_K31_FRONT_GRAPH_W4LAT_MAXROWS (default 48 = FLATW4 piece 1's publish rows at MID), at most W4LAT_MAX_ROWS."""
    from sglang.srt.environ import envs

    return min(int(envs.SGLANG_K31_FRONT_GRAPH_W4LAT_MAXROWS.get()), W4LAT_MAX_ROWS)


def w4lat_prewait() -> int:
    """W4PW: SGLANG_K31_FRONT_GRAPH_W4LAT_PREWAIT, the W4A4 latent's weight k-blocks (of 256) loaded before griddepcontrol.wait
    (default 2 = the base). Outside 0..28 raises."""
    from sglang.srt.environ import envs

    v = int(envs.SGLANG_K31_FRONT_GRAPH_W4LAT_PREWAIT.get())
    if not 0 <= v <= 28:
        raise ValueError(f"SGLANG_K31_FRONT_GRAPH_W4LAT_PREWAIT {v}: want 0..28 weight k-blocks of 256")
    return v


def cap() -> int:
    """SGLANG_K31_FRONT_GRAPH_MAXROWS: the most rows a covered front may have; 0 (default) or below = no cap."""
    from sglang.srt.environ import envs

    return int(envs.SGLANG_K31_FRONT_GRAPH_MAXROWS.get())


def band():
    """The rows this call may cover: 1-96, or 1-208 under SGLANG_K31_FRONT_GRAPH_HI, then at most cap() rows when cap() > 0."""
    lo, hi = (ROWS[0], ROWS_HI[1]) if hi_on() else ROWS
    c = cap()
    if c > 0:
        hi = min(hi, c)
    return (lo, hi)


def router_split(n: int) -> int:
    return 4 if n <= ROUTER_SPLIT4_MAX_N else 2


def _once(key, msg, *args):
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(msg, *args)


def _n16(m: int) -> int:
    return -(-m // 16) * 16


@cache_once
def _jit_select():
    args = make_cpp_args(is_arch_support_pdl())
    csrc = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "jit", "csrc")
    return load_jit(
        "k31_front_select_stage",
        *args,
        cuda_files=["moe/k31_front_select_stage.cuh"],
        cuda_wrappers=[
            ("select_stage", f"wcore_fe6::FrontSelectStage<{args}, false>::run"),
            ("select_stage_trig", f"wcore_fe6::FrontSelectStage<{args}, true>::run"),
            ("select_stage_mc", f"wcore_fe6::FrontSelectStage<{args}, false>::run_mapped_counted"),  # wexp ECFG
            ("select_stage_trig_mc", f"wcore_fe6::FrontSelectStage<{args}, true>::run_mapped_counted"),  # wexp ECFG
        ],
        extra_cuda_cflags=_front_cflags(),
        extra_include_paths=[csrc],
    )


@cache_once
def _compile_stage(tactic, arch):
    from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.gemm.splitk_cg2_stage import (
        compile_stage,
    )

    return compile_stage(tactic, arch, mode="smem", nib="cvt")


def rpref_tactic(n: int, k: int, split: int):
    """v0.5 RPREF: (64, N, split, stages) = the served router tactic with a ring of min(stages that fit RPREF_SMEM, K tiles a
    split) stages (N 16 / 32 / 48 / 96 at K 7168, split 4: 14 / 14 / 13 / 9; the served ring is 11 / 10 / 8 / 5)."""
    from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.gemm.splitk import CTA_K
    from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.gemm.splitk_cg2 import (
        cg2_stages_fit,
    )

    if k % (CTA_K * split):
        raise ValueError(f"FRONT_GRAPH RPREF: K {k} is not a multiple of {CTA_K} x split {split}")
    return (64, int(n), int(split), min(cg2_stages_fit(n, split, cap=RPREF_SMEM), k // (CTA_K * split)))


@cache_once
def _compile_rpref(tactic, arch, device_index):
    """v0.5 RPREF: projection._compile_cg2's code (FP32 out, compile_cg2's default SplitKGemm2Cta options) for ``tactic``
    with the launch's dynamic shared memory set to RPREF_SMEM, its function put in the oversized shared-memory mode on
    ``device_index``. Raises when the ring does not fit or the attribute is refused."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
    from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import SplitKTactic

    from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.common.host import resolve_kernel
    from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.gemm.splitk_cg2 import (
        SplitKGemm2Cta,
        cg2_smem_bytes,
    )

    need = cg2_smem_bytes(tactic)
    if need > RPREF_SMEM:
        raise ValueError(f"FRONT_GRAPH RPREF: tactic {tactic} needs {need} B shared memory > {RPREF_SMEM} B")

    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    y = fake(0, cutlass.Float32)
    kernel = SplitKGemm2Cta(tactic=SplitKTactic(*tactic))
    kernel.launch_smem = RPREF_SMEM  # plain Python, read when the launch is traced
    args = (fake(1), fake(1), y, y, cutlass.Int64(0), make_fake_stream())
    code = cute.experimental.compile(kernel, *args, options=f"--gpu-arch={arch}")
    with torch.accelerator.device_index(device_index):
        _executor, function = resolve_kernel(code, device_index)
        attr = getattr(cuda.CUfunction_attribute, "CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE", None)
        attr = attr if attr is not None else cuda.CUfunction_attribute(SMEM_MODE_ATTR)
        (status,) = cuda.cuFuncSetAttribute(function, attr, SMEM_MODE_OVERSIZED)
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"FRONT_GRAPH RPREF: oversized shared-memory mode refused for {tactic}: {status}")
    STATE["rpref_codes"] += 1
    return code


def _side_stream(device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _STREAMS:
        # v0.4 (wcore WCORER218.27, fp7): the side branch runs on the device's highest-priority stream, so the router GEMM's clusters are
        # dispatched before the latent GEMM's in whatever order the graph executor launches the two branches (fp7, 1 GPU, 96 rows: latent
        # captured first -> router launched at -0.99 us from the predecessor's end, +0.81 us a call; the same on a high-priority stream ->
        # router first again, +0.28). v0.5: SGLANG_K31_FRONT_GRAPH_SIDE_PRIO is an EnvBool, default off (0 = the default priority,
        # v0.3's stream; the A/B off value); v0.4 read it from os.environ with default on.
        prio = -100 if side_prio_on() else 0  # torch maps -100 to the highest
        _STREAMS[idx] = torch.cuda.Stream(device=device, priority=prio)
    return _STREAMS[idx]


# v0.6 W4LAT (FLATW4 piece 3): constants, the MXFP4 copy lookup, push 7's argument buffers and the per-layer W4A4 latent.
_GEMM = "sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.gemm."
W4LAT_TACTIC = ((256, 64), (2, 1), True, 256)  # tile b (flp3 W44b): 3584 / 256 = 14 clusters = 28 CTAs, one tile each, full K
W4LAT_MAX_ROWS = 64  # push 7: token tile 64, one tile a CTA
W4LAT_SLOTS = 4096  # captured calls a device (distinct argument sets); 64 B each
_W4ARGS = {}  # device index -> [table float32 [W4LAT_SLOTS, ARGS], {args key: slot}, idle stream]


def _n128(m: int) -> int:
    return -(-m // 128) * 128


def _mx4_copy(h: torch.Tensor):
    """(data uint8 [m, K/2], 128x4-swizzled scale bytes) of the MXFP4 copy FLATW4 piece 1 published for h's bytes, else None:
    k3_vllm_boundary.mx4_of(h) (that exact tensor), or a recorded tensor that is still alive and has h's address, shape, strides,
    dtype and device (the MoE layer's hidden_states.view(-1, H) is a new tensor object over the same bytes). A live record keeps
    its storage from being reused, so an address match is a match of the same bytes."""
    from sglang.srt.layers.communication import k3_vllm_boundary as vb

    f = getattr(vb, "mx4_of", None)
    if f is None:
        return None
    c = f(h)
    if c is not None:
        return c
    for e in (getattr(vb, "_MX4_LAST", None) or {}).values():
        if e is None:
            continue
        o = e[0]()
        if (
            o is not None and o.data_ptr() == h.data_ptr() and tuple(o.shape) == tuple(h.shape) and o.stride() == h.stride()
            and o.dtype == h.dtype and o.device == h.device
        ):  # fmt: skip
            return e[1], e[2]
    return None


def _w4_args_cpu(m: int, x: torch.Tensor, x_sf: torch.Tensor, routed: torch.Tensor) -> torch.Tensor:
    """prewait_w4.stage_args' buffer (FLATW4 piece 2) on the host: float32 [ARGS]: [0] alpha 1.0; int32 [1] M, [2] x row pitch (bytes),
    [3] x_sf row pitch (bytes), [4] routed row pitch (BF16 elements); int64 [4] x, [5] x_sf, [6] routed."""
    pe = importlib.import_module(_GEMM + "sm107.push_epilogue")
    a = torch.zeros(pe.ARGS, dtype=torch.float32)
    a[0] = 1.0
    i32, i64 = a.view(torch.int32), a.view(torch.int64)
    i32[1], i32[2], i32[3], i32[4] = int(m), int(x.stride(0)), int(x_sf.stride(0)), int(routed.stride(0))
    i64[4], i64[5], i64[6] = int(x.data_ptr()), int(x_sf.data_ptr()), int(routed.data_ptr())
    return a


def _w4_args_table(dev):
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if idx not in _W4ARGS:
        pe = importlib.import_module(_GEMM + "sm107.push_epilogue")
        _W4ARGS[idx] = [torch.zeros((W4LAT_SLOTS, pe.ARGS), dtype=torch.float32, device=dev), {}, torch.cuda.Stream(device=dev)]
    return _W4ARGS[idx]


def _h2d_outside_capture(dst: torch.Tensor, src: torch.Tensor, stream: torch.cuda.Stream) -> None:
    """dst (device) <- src (pageable host) during another stream's graph capture: the thread's capture mode is relaxed for the
    copy (cuThreadExchangeStreamCaptureMode, as PyTorch's allocator does around cudaMalloc), and the copy runs on an idle stream
    that is not capturing and is synchronized before returning, so it is complete before any replay and is not in the graph."""
    import cuda.bindings.driver as cuda

    err, old = cuda.cuThreadExchangeStreamCaptureMode(cuda.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_RELAXED)
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"FRONT_GRAPH W4LAT: capture mode exchange refused: {err}")
    try:
        with torch.cuda.stream(stream):
            dst.copy_(src)
        stream.synchronize()
    finally:
        (err,) = cuda.cuThreadExchangeStreamCaptureMode(old)[:1]
        if err != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"FRONT_GRAPH W4LAT: capture mode restore refused: {err}")


def _w4_args(m: int, stage, routed: torch.Tensor, dev) -> Optional[torch.Tensor]:
    a = _w4_args_cpu(m, stage.x, stage.x_sf, routed)
    if not torch.cuda.is_current_stream_capturing():
        return a.to(dev)  # eager: a fresh copy on the current stream, freed into stream-ordered reuse after the launch
    tab, slots, stream = _w4_args_table(dev)
    key = tuple(a.view(torch.int64).tolist())
    s = slots.get(key)
    if s is None:
        if len(slots) >= tab.shape[0]:
            STATE["w4lat_full"] += 1
            _once(("w4full",), "K3.1 FRONT_GRAPH W4LAT: argument table full (%d slots); later captured calls run the served latent",
                  tab.shape[0])
            return None
        s = len(slots)
        _h2d_outside_capture(tab[s], a, stream)
        slots[key] = s
        STATE["w4lat_args"] += 1
    return tab[s]


class _W4Lat:
    """FLATW4 piece 3: one layer's MXFP4 latent weights (cast once) and its W4PreGemm(push 7) per row count of its band."""

    def __init__(self, wl: torch.Tensor, rows, dev):
        pe = importlib.import_module(_GEMM + "sm107.push_epilogue")
        if getattr(pe, "STAGE", None) != 7:
            raise RuntimeError("SGLANG_K31_FRONT_GRAPH_W4LAT needs FLATW4 piece 2 (push_epilogue STAGE 7; apply_flatw4s.py)")
        w4 = importlib.import_module("sglang.kernels.ops.gemm.k31_pre.w4")
        pw4 = importlib.import_module(_GEMM + "sm107.prewait_w4")
        self.n, self.k = int(wl.shape[0]), int(wl.shape[1])
        self.q, self.s = w4.mxfp4_cast(wl, swizzle=True)  # packed E2M1 [N, K/2] + 128x4-swizzled E8M0 (pad rows 127)
        self.rows = (int(rows[0]), min(int(rows[1]), w4lat_cap()))
        self.prewait = w4lat_prewait()  # W4PW (default 2 = the base)
        self.gemm = {
            m: pw4.W4PreGemm(self.n, self.k, m, W4LAT_TACTIC, act="mxfp4", prewait=self.prewait, push=7, device=dev)
            for m in range(self.rows[0], self.rows[1] + 1)
        }
        _w4_args_table(dev)
        self.mb = (self.q.numel() + self.s.numel()) / 2 ** 20

    def covers(self, m: int) -> bool:
        return self.rows[0] <= m <= self.rows[1]


class _Prep:
    """Per merged front weight and band: the router projection on W[:896] (split per N), the latent-stage GEMM on W[896:]
    (split 2), the select module and the side stream."""

    def __init__(self, merged_weight: torch.Tensor, latent: int, rows):
        from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.common.host import (
            architecture,
        )
        from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.gemm.projection import (
            PreparedProjection,
            matrix_view,
            weight_map,
        )
        from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.gemm.splitk_cg2 import (
            cg2_stages_fit,
        )

        dev = merged_weight.device
        self.ptr, self.shape = merged_weight.data_ptr(), tuple(merged_weight.shape)
        self.latent = int(latent)
        self.rows = (int(rows[0]), int(rows[1]))
        wr, wl = merged_weight[:NUM_EXPERTS], merged_weight[NUM_EXPERTS:]
        if not (wr.is_contiguous() and wl.is_contiguous() and wl.shape[0] == self.latent):
            raise ValueError(f"FRONT_GRAPH: merged front weight {self.shape} views are not row blocks of {NUM_EXPERTS} + {latent}")
        lo, hi = self.rows
        arch = architecture(dev)
        self.rpref = rpref_on()
        pol = {}
        for m in range(lo, hi + 1):
            n = _n16(m)
            s = router_split(n)
            if self.rpref:
                pol[m] = (*rpref_tactic(n, wr.shape[1], s), "cg2")
            else:
                pol[m] = (64, n, s, cg2_stages_fit(n, s), "cg2")
        if self.rpref:
            # v0.5 RPREF: not prepare(): its cg2 branch refuses rings above the normal launch's shared memory. The same
            # tables prepare() fills, with the oversized codes (one compile per tactic a process).
            self.router = PreparedProjection(wr, pol, output_dtype=torch.float32)
            with torch.accelerator.device_index(dev.index):
                for m, t in pol.items():
                    self.router.kernels[m] = _compile_rpref(tuple(t[:4]), arch, dev.index)
                    self.router.extra[m] = self.router.weight_map(t[0])
        else:
            self.router = PreparedProjection(wr, pol, output_dtype=torch.float32).prepare()
        # RPART v0.2: planes[m] = the partials router's split for rows <= min(RPART cap, W4LAT cap) when RPART and W4LAT are
        # on, else 0. The base router above stays prepared for every row (calls without the MXFP4 copy run it); the partials
        # router is a second projection over the same weight rows (its own codes and weight map).
        self.rpart = rpart_split() if rpart_on() else 0
        if self.rpart and not self.rpref:
            raise ValueError("FRONT_GRAPH RPART needs SGLANG_K31_FRONT_GRAPH_RPREF=1 (its launch recipe)")
        rcap = min(rpart_cap(), w4lat_cap()) if (self.rpart and w4lat_on()) else 0
        self.planes = {m: (self.rpart if m <= rcap else 0) for m in range(lo, hi + 1)}
        self.part_policy = {m: (*part_tactic(_n16(m), wr.shape[1], p), "cg2") for m, p in self.planes.items() if p}
        self.router_part = None
        if self.part_policy:
            self.router_part = PreparedProjection(wr, self.part_policy, output_dtype=torch.float32)
            with torch.accelerator.device_index(dev.index):
                for m, t in self.part_policy.items():
                    self.router_part.kernels[m] = _compile_part(tuple(t[:4]), arch, dev.index)
                    self.router_part.extra[m] = self.router_part.weight_map(t[0])
        self.wl = wl
        self.wl_view = matrix_view(wl)
        self.wl_map = weight_map(wl, 64)  # kept alive here: the kernels read the map at this address
        self.code = {}
        for m in range(lo, hi + 1):
            n = _n16(m)
            self.code[m] = _compile_stage((64, n, 2, cg2_stages_fit(n, 2)), arch)
        self.tactics = sorted({(64, _n16(m), 2, cg2_stages_fit(_n16(m), 2)) for m in range(lo, hi + 1)})
        self.router_tactics = sorted({tuple(t) for t in pol.values()})
        self.router_policy = pol
        self.select = _jit_select()
        self.stream = _side_stream(dev)
        self.selp = _jit_select_part() if self.router_part is not None else None  # RPART
        # v0.6 W4LAT (FLATW4 piece 3): None when the word is off (v0.5 exactly).
        self.w4 = _W4Lat(wl, self.rows, dev) if w4lat_on() else None
        bad = [m for m, p in self.planes.items() if p and not (self.w4 is not None and self.w4.covers(m))]
        if bad:  # RPART v0.2: every partials row must be a row the W4A4 latent covers
            raise RuntimeError(f"FRONT_GRAPH RPART: rows {bad[:4]}.. have planes but the W4A4 latent does not cover them")

    def fold_w4(self, h: torch.Tensor, stage, routed: torch.Tensor, cp=None) -> bool:
        """v0.6 W4LAT: the latent as the W4A4 push 7 GEMM on h's MXFP4 copy; False (nothing launched) when not covered."""
        w = self.w4
        m = h.shape[0]
        if w is None or not w.covers(m) or h.shape[1] != w.k:
            return False
        cp = cp if cp is not None else _mx4_copy(h)  # RPART v0.2 hands on the copy it looked up before the fork
        if cp is not None:
            xq, xs = cp
            if not (
                xq.dtype == torch.uint8 and tuple(xq.shape) == (m, w.k // 2) and xq.is_contiguous() and xs.dtype == torch.uint8
                and xs.numel() >= _n128(m) * (w.k // 32)
            ):  # fmt: skip
                _once(("w4shape", m), "K3.1 FRONT_GRAPH W4LAT: MXFP4 copy %s %s / scales %d B do not fit %d rows; the served latent runs",
                      tuple(xq.shape), xq.dtype, xs.numel(), m)
                cp = None
        if cp is None:
            STATE["w4lat_nocopy"] += 1
            _once(("w4nocopy", m), "K3.1 FRONT_GRAPH W4LAT: no MXFP4 copy of this front's input (rank %d, %d rows); the served latent runs",
                  h.device.index, m)
            return False
        args = _w4_args(m, stage, routed, h.device)
        if args is None:
            return False
        w.gemm[m](xq, xs, w.q, w.s, routed, push_args=args)
        capturing = torch.cuda.is_current_stream_capturing()
        STATE["w4lat_calls"] += 1
        STATE["w4lat_captured"] += int(capturing)
        _once(("w4on", capturing, m), "K3.1 FRONT_GRAPH W4LAT ENGAGED rank %d (%s; %d rows; W4A4 latent %dx%d push 7 tile %s prewait %d; %.1f MB MXFP4 "
              "weights)", h.device.index, "graph capture" if capturing else "eager", m, w.n, w.k, W4LAT_TACTIC, w.prewait, w.mb)
        return True

    def ok(self, w: torch.Tensor) -> bool:
        return w.data_ptr() == self.ptr and tuple(w.shape) == self.shape

    def covers(self, m: int) -> bool:
        return self.rows[0] <= m <= self.rows[1]

    def fold(self, h: torch.Tensor, stage, routed: torch.Tensor):
        import cutlass

        from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.common.host import (
            stream as cur_stream,
        )
        from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.gemm.projection import (
            matrix_view,
        )

        m = h.shape[0]
        # smem mode stores no FP32 tile: c only gives the kernel its [M, latent] shape.
        c = torch.empty((m, self.latent), dtype=torch.float32, device=h.device)
        y = matrix_view(c, output=True)
        self.code[m](
            self.wl_view, matrix_view(h), y, y, cutlass.Int64(self.wl_map.data_ptr()),
            cutlass.Int64(stage.x.data_ptr()), cutlass.Int64(stage.x_sf.data_ptr()), cutlass.Int64(routed.data_ptr()),
            cutlass.Int32(stage.x.stride(0)), cutlass.Int32(stage.x_sf.stride(0)), cutlass.Int32(routed.stride(0)),
            cur_stream(h.device),
        )  # fmt: skip


def _prep(merged_weight: torch.Tensor, latent: int, m: int, rows) -> Optional[_Prep]:
    prep = getattr(merged_weight, "_k31_front_graph", None)
    if prep is not None and prep.ok(merged_weight) and prep.covers(m):
        return prep
    if torch.cuda.is_current_stream_capturing():
        STATE["capture_miss"] += 1
        if STATE["capture_miss"] == 1:
            logger.warning(
                "K3.1 FRONT_GRAPH: a front weight (or a row count outside its prepared band) was first seen inside a "
                "CUDA-graph capture; that graph keeps the served front for it"
            )
        return None
    from sglang.kernels.ops.moe import moe_front as mf

    if mf._front_splitk_on():
        # The served split-K projection of the merged weight, prepared eagerly here as the served first call would
        # (rows outside the band keep the served split-K / 2CTA path; a capture-time first sight would fall back to cuBLAS).
        mf._front_splitk_projection(merged_weight)
    prep = _Prep(merged_weight, latent, rows)
    merged_weight._k31_front_graph = prep
    STATE["prepared"] += 1
    if prep.rpart:
        pr = sorted(m for m, p in prep.planes.items() if p)
        _once(
            ("rpart_prep",),
            "K3.1 FRONT_GRAPH RPART PREPARED rank %d (v0.2; partials router split %d, cluster (2, 1, 1), rows %s of %d-%d, on calls whose "
            "latent runs W4A4; tactics %s)",
            merged_weight.device.index, prep.rpart, f"{pr[0]}-{pr[-1]}" if pr else "none (W4LAT off)", prep.rows[0], prep.rows[1],
            sorted({tuple(t[:4]) for t in prep.part_policy.values()}),
        )  # fmt: skip
    if STATE["prepared"] == 1:
        logger.info(
            "K3.1 FRONT_GRAPH PREPARED rank %d (weight %s, rows %d-%d; router %s; latent stage %s; side stream %s priority %d; maxrows %d; "
            "rpref %s)",
            merged_weight.device.index, prep.shape, prep.rows[0], prep.rows[1], prep.router_tactics, prep.tactics,
            hex(prep.stream.cuda_stream), prep.stream.priority, cap(),
            f"on (oversized smem {RPREF_SMEM} B, mode {SMEM_MODE_OVERSIZED})" if prep.rpref else "off",
        )  # fmt: skip
    return prep


def _ecfg_pick(mod, name, early_trigger, id_map):
    """Online builds take just the map. ECOUNT builds take the map and counts."""
    return getattr(mod, name + ("_trig" if early_trigger else "") + ("_mc" if id_map is not None else ""))


_ONLINE_EPLB = envs.SGLANG_K31_ONLINE_EPLB.get()


def _ecfg_args(id_map, count):
    if id_map is None:
        return ()
    return (id_map,) if count is None else (id_map, count)


def front_graph(
    hidden_states: torch.Tensor,
    merged_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    latent: int,
    topk: int,
    renormalize: bool,
    routed_scaling_factor,
    apply_routed_scaling_factor_on_output: bool,
    block_size: int,
    early_trigger: bool,
    stage,
    id_map: Optional[torch.Tensor] = None,
    count: Optional[torch.Tensor] = None,  # wexp ECFG (ECOUNT v0.1.3): [E] int32 logical-id counts; needs id_map
):
    """The FRONT_GRAPH form of moe_front.fused_front(stage=...): returns (topk_weights [M, topk] fp32, topk_ids [M, topk]
    int32, routed_input [M, latent] bf16) with the stage written, or None when this call is not covered (the caller then
    runs the served front)."""
    m = hidden_states.shape[0]
    dev_idx = hidden_states.device.index
    rows = band()
    reason = None
    if count is not None and id_map is None:  # wexp ECFG: the counted form is mapped (as moe_front's served counted path)
        raise ValueError("front_graph: count needs id_map")
    if id_map is not None and count is None and not _ONLINE_EPLB:
        reason = "id_map (SGLANG_K3_ROUTER_PHYSICAL_ORDER) is not supported"
    elif not rows[0] <= m <= rows[1]:
        return None  # outside the band: the served front, silently
    elif int(topk) != TOPK or correction_bias.numel() != NUM_EXPERTS or latent % 256 != 0:
        reason = f"shape (topk {topk}, experts {correction_bias.numel()}, latent {latent})"
    elif not (
        hidden_states.stride(1) == 1
        and (hidden_states.stride(0) * hidden_states.element_size()) % 16 == 0
        and hidden_states.data_ptr() % 16 == 0
        and hidden_states.shape[1] % 256 == 0
        and merged_weight.is_contiguous()
    ):
        reason = "input / weight alignment"
    elif int(block_size) not in (224, 448):
        reason = f"block_size {block_size}"
    if reason is not None:
        _once(("no", reason), "K3.1 FRONT_GRAPH not engaged rank %d (%s); the served front runs", dev_idx, reason)
        return None
    prep = _prep(merged_weight, latent, m, rows)
    if prep is None:
        return None
    dev = hidden_states.device
    capturing = torch.cuda.is_current_stream_capturing()
    STATE["calls"] += 1
    STATE["captured"] += int(capturing)
    STATE["rpref_calls"] += int(prep.rpref)
    # RPART v0.2: the partials router only where this call's latent runs W4A4: rows with planes, and h's MXFP4 copy published
    # (looked up here, before the fork, and handed on to fold_w4). 0 = the base router and select.
    planes, w4cp = prep.planes.get(m, 0), None
    if planes:
        w4cp = _w4_copy_checked(prep.w4, hidden_states)
        if w4cp is None:
            planes = 0
            STATE["rpart_nocopy"] += 1
    if planes:
        STATE["rpart_calls"] += 1
        STATE["rpart_captured"] += int(capturing)
        _once(
            ("rpart_on", capturing, m),
            "K3.1 FRONT_GRAPH RPART ENGAGED rank %d (%s; %d rows; router %s; %d planes summed in fixed order; beside the W4A4 latent)",
            dev_idx, "graph capture" if capturing else "eager", m, tuple(prep.part_policy[m][:4]), planes,
        )  # fmt: skip
    _once(
        ("on", capturing, m),
        "K3.1 FRONT_GRAPH ENGAGED rank %d (%s; %d rows, capacity %d, early trigger %s, pad %s; router %s rpref %s; side priority %d)",
        dev_idx, "graph capture" if capturing else "eager", m, stage.topk_idx.shape[0], bool(early_trigger),
        stage.pad is not None, tuple(prep.router_policy[m][:4]), "on" if prep.rpref else "off", prep.stream.priority,
    )  # fmt: skip
    cur = torch.cuda.current_stream(dev)
    side = prep.stream
    # Everything the side branch writes is allocated on the current stream before the fork; the join below orders
    # every later reuse of these blocks after the side branch.
    router = torch.empty((m, NUM_EXPERTS * max(planes, 1)), dtype=torch.float32, device=dev)  # RPART: planes x 896 a row
    weights = torch.empty((m, topk), dtype=torch.float32, device=dev)
    ids = torch.empty((m, topk), dtype=torch.int32, device=dev)
    routed = torch.empty((m, latent), dtype=torch.bfloat16, device=dev)
    side.wait_stream(cur)
    with torch.cuda.stream(side):
        if planes:  # RPART: the partials router, then the select sums its planes in fixed order 0..planes-1 (served select after)
            prep.router_part.run(hidden_states, router)
            selp = _ecfg_pick(prep.selp, "select_part", early_trigger, id_map)  # wexp ECFG
            selp(
                router[:, :NUM_EXPERTS], correction_bias, weights, ids, stage.x_sf, stage.topk_idx, stage.topk_weights,
                stage.route_error, stage.pad if stage.pad is not None else stage.x_sf, stage.pad is not None,
                float(routed_scaling_factor if routed_scaling_factor is not None else 1.0), bool(renormalize),
                bool(apply_routed_scaling_factor_on_output), int(block_size), int(latent), int(stage.num_experts), 0,
                int(planes), *_ecfg_args(id_map, count),
            )  # fmt: skip
        else:
            prep.router.run(hidden_states, router)
            sel = _ecfg_pick(prep.select, "select_stage", early_trigger, id_map)  # wexp ECFG
            sel(
                router, correction_bias, weights, ids, stage.x_sf, stage.topk_idx, stage.topk_weights, stage.route_error,
                stage.pad if stage.pad is not None else stage.x_sf, stage.pad is not None,
                float(routed_scaling_factor if routed_scaling_factor is not None else 1.0), bool(renormalize),
                bool(apply_routed_scaling_factor_on_output), int(block_size), int(latent), int(stage.num_experts), 0, *_ecfg_args(id_map, count),
            )  # fmt: skip
    w4 = prep.w4 is not None and prep.fold_w4(hidden_states, stage, routed, w4cp)  # v0.6 W4LAT (FLATW4 piece 3); RPART v0.2 copy
    if planes and not w4:
        STATE["rpart_bf16"] += 1
        _once(("rpart_bf16",), "K3.1 FRONT_GRAPH RPART: a call ran the partials router beside the served BF16 latent (W4LAT argument "
              "table full); correct, slower")
    if not w4:
        prep.fold(hidden_states, stage, routed)
    cur.wait_stream(side)
    if check_on() and w4:
        STATE["w4lat_check_skip"] += 1
        _once(("w4chk",), "K3.1 FRONT_GRAPH CHECK skipped for W4LAT calls (the W4A4 latent differs from the served BF16 latent by design)")
    elif check_on():
        _check(
            hidden_states, merged_weight, correction_bias, latent, topk, renormalize, routed_scaling_factor,
            apply_routed_scaling_factor_on_output, early_trigger, stage, weights, ids, routed, capturing, id_map=id_map,
        )  # fmt: skip
    return weights, ids, routed


def served_is_cg2(m: int, merged_weight: torch.Tensor) -> bool:
    """True where the served front GEMM at m rows is the split-K / 2CTA HI cg2 projection (our latent tactic's sum order),
    False where it is cuBLAS (moe_front._front_gemm_fp32's rule)."""
    from sglang.kernels.ops.moe import moe_front as mf

    if not mf._front_splitk_on() or m < 1:
        return False
    if m <= mf._FRONT_SPLITK_MAX_ROWS:
        return True
    if m > mf._FRONT_2CTA_HI_ROWS[1] or not mf._front_2cta_hi_on():
        return False
    sp = getattr(merged_weight, "_k31_front_splitk", None)
    return sp is not None and m in sp.kernels


def _check(h, w, bias, latent, topk, renorm, rsf, apply_rsf, early_trigger, stage, weights, ids, routed, capturing, id_map=None):
    """SGLANG_K31_FRONT_GRAPH_CHECK: the served front (front_graph=False) into shadow stage buffers on the current
    stream, after the join; compare. Diagnostic only."""
    from sglang.kernels.ops.moe import moe_front as mf

    m, cap = h.shape[0], stage.topk_idx.shape[0]
    sh = mf.FrontStage(
        x=torch.empty_like(stage.x),
        x_sf=torch.empty_like(stage.x_sf),
        topk_idx=torch.empty_like(stage.topk_idx),
        topk_weights=torch.empty_like(stage.topk_weights),
        route_error=torch.zeros_like(stage.route_error),
        pad=stage.pad,
        num_experts=stage.num_experts,
    )
    w_s, i_s, r_s = mf.fused_front(
        h, w, bias, latent, topk=topk, renormalize=renorm, routed_scaling_factor=rsf,
        apply_routed_scaling_factor_on_output=apply_rsf, early_trigger=early_trigger, stage=sh, front_graph=False, id_map=id_map,  # wexp ECFG: mapped shadow, never counted
    )  # fmt: skip
    bitwise = served_is_cg2(m, w)
    x_bad = (stage.x[:m] != sh.x[:m]).sum()
    sf_bad = (stage.x_sf[:m] != sh.x_sf[:m]).sum()
    r_bad = (routed.view(torch.int16) != r_s.view(torch.int16)).sum()
    dead_bad = (stage.topk_idx[m:cap] != sh.topk_idx[m:cap]).sum()
    if bitwise:
        r_over = None
    else:
        rs = r_s.float()
        bound = rs.abs() * (2.0**-7) + 1e-4 * rs.abs().amax()
        r_over = ((routed.float() - rs).abs() > bound).sum()
    if capturing:
        STATE["check_graph"] += 1
        if bitwise:
            torch._assert_async((x_bad + sf_bad + r_bad + dead_bad) == 0, "K3.1 FRONT_GRAPH CHECK: stage bytes differ from the served front")
        else:
            torch._assert_async((r_over + dead_bad) == 0, "K3.1 FRONT_GRAPH CHECK (tolerance): routed or dead rows differ from the served front")
        _once(("chkg", m), "K3.1 FRONT_GRAPH CHECK armed in graph rank %d (%d rows, %s)", h.device.index, m, "bitwise" if bitwise else "tolerance")
        return
    STATE["check_eager"] += 1
    id_rows = int((stage.topk_idx[:m] != sh.topk_idx[:m]).any(dim=1).sum().item())
    ret_rows = int((ids != i_s).any(dim=1).sum().item())
    den = sh.topk_weights[:m].abs().clamp_min(1e-30)
    wrel = float(((stage.topk_weights[:m] - sh.topk_weights[:m]).abs() / den).max().item())
    LAST_CHECK.clear()
    LAST_CHECK.update(
        mode="bitwise" if bitwise else "tolerance", rows=m, x_mism=int(x_bad.item()), sf_mism=int(sf_bad.item()),
        routed_mism=int(r_bad.item()), routed_over=(None if r_over is None else int(r_over.item())),
        dead_mism=int(dead_bad.item()), staged_id_rows=id_rows, returned_id_rows=ret_rows, staged_w_maxrel=wrel,
    )  # fmt: skip
    if bitwise:
        _once(
            ("chke", m),
            "K3.1 FRONT_GRAPH CHECK eager rank %d rows %d capacity %d: x_mism %d sf_mism %d routed_mism %d dead_mism %d "
            "staged_id_rows_differ %d returned_id_rows_differ %d staged_w_maxrel %.3e",
            h.device.index, m, cap, int(x_bad.item()), int(sf_bad.item()), int(r_bad.item()), int(dead_bad.item()), id_rows,
            ret_rows, wrel,
        )  # fmt: skip
    else:
        _once(
            ("chkt", m),
            "K3.1 FRONT_GRAPH CHECK eager-tol rank %d rows %d capacity %d (served front GEMM is not our cg2 tactic here): "
            "routed_over_bound %d dead_mism %d x_mism %d sf_mism %d routed_mism %d staged_id_rows_differ %d "
            "returned_id_rows_differ %d staged_w_maxrel %.3e",
            h.device.index, m, cap, int(r_over.item()), int(dead_bad.item()), int(x_bad.item()), int(sf_bad.item()),
            int(r_bad.item()), id_rows, ret_rows, wrel,
        )  # fmt: skip
