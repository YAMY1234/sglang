"""One-boot decode A/B (TOOLS5; BOOT3 design, depstack/README.md §4). Off unless SGLANG_Q38_AB_ARMS is set.

SGLANG_Q38_AB_ARMS: JSON list of env overlays on the boot env, one per arm (a null value unsets the key). Every
decode-phase graph (target verify, draft, draft extend) is captured once per arm with that arm's overlay applied, and
stored under ShapeKey.ab = arm (FullCudaGraphBackend); runners keep building ab = 0 keys and the backend maps them.
The arm of a decode round follows SGLANG_Q38_AB_BLOCK rounds per block in A B .. B A order, counted per rank at the
target-verify load, so all DP ranks switch on the same round with no signal. SGLANG_Q38_AB_PIN_FILE (node-local)
holding an arm index pins that arm. Each block logs `Q38_AB_BLOCK arm= bs= rounds= ms=` (mean round period from the
CPU tick clock, the first SGLANG_Q38_AB_SKIP rounds after a switch left out). Only keys in KEYS may be toggled.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import replace

logger = logging.getLogger(__name__)

_ARMS = [dict(a) for a in json.loads(os.environ.get("SGLANG_Q38_AB_ARMS") or "[]")]
ACTIVE = bool(_ARMS)
BLOCK = int(os.environ.get("SGLANG_Q38_AB_BLOCK") or 40)
SKIP = int(os.environ.get("SGLANG_Q38_AB_SKIP") or 4)
_PIN = os.environ.get("SGLANG_Q38_AB_PIN_FILE", "")
_SEQ = list(range(len(_ARMS))) + list(reversed(range(len(_ARMS))))
_BOOT: dict = {}  # boot values of the toggled keys, read at the first capture (after any env-default hooks)
_GAP_S = 0.25  # a longer tick gap is idle time, not a round: it closes the block


def _b(default="0"):
    return lambda v: (default if v is None else v) == "1"


def _rows(v):
    return tuple(int(x) for x in ((v if v is not None else "") or "17-48").split("-"))


# env key -> [(module, attribute, parser of the raw value)]: each parser repeats the module's own import-time expression;
# prepare() checks that at the boot env before any capture.
_PX = "sglang.kernels.ops.attention.q38_gdn_front.promote_x"
_MR = "sglang.kernels.ops.gemm.mid_rows"
_HC = "sglang.srt.layers.q38_dp.hc_tm64"
_SW = "sglang.kernels.ops.gemm.mid_rows.hc_up_gate_swap"
_S1 = "sglang.srt.layers.attention.qsa.qsaf_stage1"
_QI = "sglang.srt.layers.attention.qsa.qsa_indexer"
_EPI = "SGLANG_Q38_GDN_VERIFY_CONV_EPILOGUE"
_HF = "sglang.srt.layers.q38_dp.hc_fold"
_TF = f"{_MR}.hc_decode_tc_first"
_GU = "sglang.kernels.ops.attention.linear.gdn_ucache_rubin.gdn_replay_mtp_umma_rubin"
_DD = "sglang.srt.layers.moe.moe_runner.q38_d3_dep"


def _k46map(v):
    """flashinfer_trtllm's SGLANG_K46_MTP_FP8_TACTIC_MAP parse (same expression as its import)."""
    return [
        (int(r.split("-")[0]), int(r.split("-")[1]), -1 if t.strip() == "-1" else tuple(int(x) for x in t.split(",")))
        for r, t in (kv.split(":") for kv in (v or "").split(";") if kv.strip())
    ]


def _d3_opts(v):
    return dict(kv.split("=") for kv in (v or "").split(",") if kv)


def _fold(v):
    return sys.modules.get(_HF) if v == "1" else None


def _fold_rows(v):
    return tuple(int(x) for x in ("17:96" if v is None else v).split(":"))


KEYS = {
    # HC5 (hc5/pkg/tree2 e3fe32c8): K2 swap-AB, read per call; R5 weight paths at <= WCP / WSMEM rows
    "SGLANG_Q38_HC_UP_SWAP": [(_HC, "UP_SWAP", _b())],
    "SGLANG_Q38_HC_UP_SWAP_WCP_ROWS": [(_SW, "WCP_ROWS", lambda v: int("0" if v is None else v))],
    "SGLANG_Q38_HC_UP_SWAP_WSMEM_ROWS": [(_SW, "WSMEM_ROWS", lambda v: int("0" if v is None else v))],
    "SGLANG_Q38_HC_UP_SWAP_MIN_ROWS": [(_HC, "UP_SWAP_MIN_ROWS", lambda v: int("0" if v is None else v))],
    "SGLANG_Q38_HC_UP_SWAP_SMEM_MIN": [(_SW, "SMEM_MIN", lambda v: int("0" if v is None else v))],
    "SGLANG_Q38_HC_UP_SWAP_CP_STAGES": [(_SW, "CP_STAGES", lambda v: int("3" if v is None else v))],
    # DRAFT1 F2 / F8 (draft1/ovl6 1b3f680d): read per call
    "SGLANG_Q38_DRAFT_ENTRY_GATHER": [("sglang.srt.models.qwen4_exp_mtp", "_ENTRY_GATHER", _b())],
    "SGLANG_Q38_DRAFT_STEP_FOLD": [("sglang.srt.speculative.eagle_worker_v2", "_DRAFT_STEP_FOLD", _b())],
    # DPOVH F3b (b10c8b68120): qwen4_exp._ple_ids_gather reads lamport.IDS per call (needs SGLANG_Q38_DP_LAMPORT=1 at boot)
    "SGLANG_Q38_DP_LAMPORT_IDS": [("sglang.srt.layers.q38_dp.lamport", "IDS", _b())],
    # DPGATE1 (dpgate/README.md §4): TP1 agg recipe Q1 keys, module constants read per call (eagle_utils: ds7 overlay
    # 3b4e6c1e; overlap_utils: V6f image)
    "SGLANG_Q35MF_FUSED_ACCEPT": [("sglang.srt.speculative.eagle_utils", "_FUSED_ACCEPT", _b())],
    "SGLANG_PERFLL_HOST_INDEX_OPS": [("sglang.srt.managers.overlap_utils", "_INDEX_OPS", _b())],
    "SGLANG_PERFLL_HOST_DECODE_ALLOC": [("sglang.srt.speculative.eagle_utils", "_DECODE_ALLOC", _b())],
    _EPI: [(_PX, "GDN_VERIFY_CONV_EPILOGUE", _b()), ("sglang.srt.models.qwen3_5", "_GDN_VERIFY_CONV_EPILOGUE", _b()),
           ("sglang.srt.layers.attention.hybrid_linear_attn_backend", "GDN_VERIFY_CONV_EPILOGUE", _b()),
           ("sglang.srt.layers.attention.linear.gdn_backend", "GDN_VERIFY_CONV_EPILOGUE", _b())],
    "SGLANG_Q38_GDN_VERIFY_CONV_EPI_ROWS": [(_PX, "_MIN_ROWS", lambda v: _rows(v)[0]),
                                            (_PX, "_MAX_ROWS", lambda v: _rows(v)[1])],
    "SGLANG_Q38_GDN_CONV_EPI_FAST": [(f"{_MR}.mid_rows_mm", "CONV_EPI_FAST", _b())],
    # GDND1 epib: mid_mm_conv_bf16 reads CONV_EPI_BAL per call; _compiled_mm_conv is cached on (fast, bal)
    "SGLANG_Q38_GDN_CONV_EPI_BAL": [(f"{_MR}.mid_rows_mm", "CONV_EPI_BAL", _b())],
    "SGLANG_Q38_HC_UP_W64": [(_HC, "UP_W64", _b())],
    # QSAD1: the index prologue fold (q_prep + k_compress in one launch, bit-identical; qsa_indexer reads QPF_ENABLED per
    # call) and the K21 verify scorer's ring depth / CTAs per SM (verify_score_k21.score reads both per call; stages are in
    # its compile key, PERSIST only sizes the grid). QPF needs SGLANG_QSA_QPF_SRC_DIR in the boot env.
    "SGLANG_QSA_QPF": [("sglang.srt.layers.attention.qsa.prologue_fold", "QPF_ENABLED",
                        lambda v: ("0" if v is None else v) != "0")],
    "SGLANG_QSA_K21_VSCORE_STAGES": [("sglang.srt.layers.attention.qsa.verify_score_k21", "K_STAGES",
                                      lambda v: int(("4" if v is None else v) or 4))],
    "SGLANG_QSA_K21_VSCORE_PERSIST": [("sglang.srt.layers.attention.qsa.verify_score_k21", "PERSIST",
                                       lambda v: int(("0" if v is None else v) or 0))],
    # QSAD1 Q3: the output gate inside the TRT grouped verify / its merge (backend reads _QSAD_TRT_GATE per call; the
    # model passes the gate only while SGLANG_ENABLE_QSA_POOL_MERGE_GATE=1, also a per-call key below).
    "SGLANG_QSAD_TRT_VERIFY_GATE": [("sglang.srt.layers.attention.qwen_sparse_attn_backend", "_QSAD_TRT_GATE",
                                     lambda v: ("0" if v is None else v) == "1")],
    # Model passes the verify gate to the backend; the backend's pool merge applies it (both read per call).
    "SGLANG_ENABLE_QSA_POOL_MERGE_GATE": [("sglang.srt.models.qwen4_exp", "_QSA_POOL_MERGE_GATE",
                                           lambda v: ("0" if v is None else v) == "1"),
                                          ("sglang.srt.layers.attention.qwen_sparse_attn_backend", "_QSA_POOL_MERGE_GATE",
                                           lambda v: ("0" if v is None else v) == "1")],
    # QSAD1 / AUDIT17 F2: the verify row floor of the union / TRT grouped verify path (pool_union_decode.admits reads
    # MIN_ROWS per call); below it the verify takes fused_kv_prepare + trtllm-gen.
    "SGLANG_QSA_FP8_POOL_VERIFY_MIN_ROWS": [("sglang.srt.layers.attention.qsa.pool_union_decode", "MIN_ROWS",
                                             lambda v: int(("64" if v is None else v) or 64))],
    # QSAD2 Q8b: K14 MTP pool decode (draft decode straight from the FP8 pool) on attention-DP ranks of attention TP 1.
    "SGLANG_QSAD_K14_DEP": [("sglang.srt.layers.attention.qwen_sparse_attn_backend", "_QSAD_K14_DEP",
                             lambda v: ("0" if v is None else v) == "1")],
    # QSAD2 Q6: target-verify K/V written by the q/k norm-rope launch on Rubin DEP ranks (kv_prestored downstream).
    "SGLANG_QSAD_KV_FOLD_DEP": [("sglang.srt.layers.attention.qwen_sparse_attn_backend", "_QSAD_KV_FOLD_DEP",
                                 lambda v: ("0" if v is None else v) == "1")],
    "SGLANG_Q38_HC_K3": [(_HC, "K3", _b())],
    "SGLANG_Q38_HC_MIDW": [(_HC, "MIDW", _b())],
    "SGLANG_Q38_HC_MIDW_T64": [(_HC, "MIDW_T64", _b())],
    "SGLANG_Q38_HC_INJ2": [("sglang.kernels.ops.gemm.hc_mix_splitk", "_INJ2", _b())],
    # QSAV6 compact front (q38fn-rubin-qsav6): verify_topk reads _QSAV6_BM per call; the verify keys on _BM_FLAGS
    "SGLANG_Q38_QSAV6_BM": [("sglang.srt.layers.attention.qsa.verify_topk", "_QSAV6_BM", _b())],
    "SGLANG_Q38_QSAV6_BM_FLAGS": [("sglang.kernels.ops.trtllm_cute.qsa_paged_sparse_gqa_fp8_verify", "_BM_FLAGS",
                                   lambda v: int(("3" if v is None else v) or 3) | 1)],
    "SGLANG_Q38_QSAF_TRT_BLKSEL": [("sglang.srt.layers.attention.qsa.pool_union_ws_sm103", "_BLKSEL",
                                    lambda v: int(("0" if v is None else v) or 0))],
    "SGLANG_Q38_QSAF_STAGE1": [(_QI, "_QSAF_STAGE1", _b()), (_S1, "ENABLED", _b())],
    "SGLANG_Q38_QSAF_STAGE1_REQ": [(_QI, "_QSAF_STAGE1_REQ", lambda v: tuple(
        int(x) for x in ((v if v is not None else "") or "0-1048576").split("-")))],
    "SGLANG_Q38_QSAF_STAGE1_KC_MULT": [(_S1, "KC_MULT", lambda v: float(("3" if v is None else v) or 3))],
    "SGLANG_Q38_QSAF_STAGE1_STATS": [(_S1, "STATS", _b())],
    "SGLANG_Q38_QSAF_STAGE1_MIN_REQUESTS": [(_S1, "MIN_REQUESTS", lambda v: int(("13" if v is None else v) or 13))],
    "SGLANG_Q38_QSAF_STAGE1_MAX_REQUESTS": [(_S1, "MAX_REQUESTS", lambda v: int(("64" if v is None else v) or 64))],
    "SGLANG_Q38_MID_ROWS_ROUTER": [(_MR, "_MID_ROUTER", _b())],
    "SGLANG_Q38_MID_ROWS_ROUTER_MAX_ROWS": [(_MR, "MID_ROUTER_MAX_ROWS", lambda v: int("256" if v is None else v))],
    "SGLANG_Q38_MID_ROWS_ROUTER_NS": [(_MR, "_MID_ROUTER_NS", lambda v: tuple(
        int(x) for x in ("512,640" if v is None else v).split(",")))],
    "SGLANG_Q38_MID_ROWS_ROUTER_RT": [(_MR, "_MID_ROUTER_RT", lambda v: int("0" if v is None else v))],
    "SGLANG_Q38_MID_ROWS_OUT_KS8": [],  # _OUT table: _ks8() below
    "SGLANG_Q38_SHARED_EXPERT_FIRST": [("sglang.srt.models.qwen2_moe", "_SHARED_EXPERT_FIRST", _b()),
                                       ("sglang.srt.layers.q38_dp.packed_moe", "SHARED_FIRST", _b())],
    # SF' (MOED2 F4a / PXa): fork the shared expert after the router GEMM; read per call, needs SHARED_FIRST on
    "SGLANG_Q38_SHARED_EXPERT_AFTER_ROUTER": [("sglang.srt.layers.q38_dp.packed_moe", "SHARED_AFTER_ROUTER", _b())],
    "SGLANG_Q38_HEAD_SHARD_DIE_LOCAL": [("sglang.srt.layers.q38_dp.head_shard_peer", "_DIE_LOCAL", _b())],
    # L49 fold (HC3 L49R): the call sites test their module-level _HC_FOLD handle
    "SGLANG_Q38_HC_OUT_PROJ_FOLD": [("sglang.srt.models.qwen4_exp", "_HC_FOLD", _fold),
                                    ("sglang.srt.layers.quantization.unquant", "_HC_FOLD", _fold)],
    "SGLANG_Q38_HC_OUT_PROJ_FOLD_ROWS": [(_HF, "LO", lambda v: _fold_rows(v)[0]), (_HF, "HI", lambda v: _fold_rows(v)[1])],
    "SGLANG_Q38_HC_FOLD_L49R": [(_HF, "_L49R", _b())],
    "SGLANG_Q38_HC_FOLD_EPI_PRE": [(f"{_MR}.mid_rows_mm", "INJ_PRE", lambda v: int(("0" if v is None else v) or 0))],
    "SGLANG_Q38_HC_SS_PUSH_LANES": [(_TF, "SS_PUSH_LANES", lambda v: int("1" if v is None else v))],
    "SGLANG_Q38_HC_SS_PUSH_TMA": [(_TF, "SS_PUSH_TMA", _b())],
    # QSAD1 / AUDIT17 F2: the verify row floor of the union / TRT grouped verify path (pool_union_decode.admits reads
    "SGLANG_Q38_MID_ROWS_INPROJ_CTA2": [],  # _INPROJ table: _cta2() below (DENSE3 tree)
    # DENSE4 R107 (q38fn-rubin-dense4 369f979f1d2): the KS = 1 ring cap (compiled kernels key on the ring it gives) and
    # the in_proj table (_inproj() below rebuilds it from both R107 and CTA2)
    "SGLANG_Q38_MID_ROWS_RING107": [(f"{_MR}.mid_rows_mm", "RING107_CAP",
                                     lambda v: (334848 if v in ("1", "2") else 232448) - 1024),
                                    (f"{_MR}.mid_rows_mm", "RING107_ROWS", lambda v: {"1": 64, "2": 96}.get(v or "0", 0))],
    # DEPSTACK4 composite levers (render keys of the vtqe hours): VT, QE, hpc1 window, OUT80
    "SGLANG_Q35MF_BK_VEC_COPY": [("sglang.kernels.ops.memory.small_field_copy", "_VEC", _b())],
    "SGLANG_Q38_LOGIT_TOPK_V2": [("sglang.kernels.ops.sampling.logits_topk", "_V2", _b())],
    "SGLANG_Q38_DRAFT_ENTRY_CAT": [("sglang.srt.models.qwen4_exp_mtp", "_ENTRY_CAT", lambda v: "0" if v is None else v)],
    "SGLANG_Q38_DRAFT_KV_DEFER": [("sglang.srt.layers.attention.qwen_sparse_attn_backend", "_DRAFT_KV_DEFER", _b())],
    # F7 (MOED4): the FP8 draft MoE stages its finalize into the fused RS; qwen4_exp reads _DRAFT_DFIN per call
    "SGLANG_Q38_DRAFT_FP8_DFIN": [("sglang.srt.models.qwen4_exp", "_DRAFT_DFIN", _b())],
    # DMOE1 FP8 D3 draft MoE (riders/d3render): maybe_run reads ENABLED / MIN_ROWS / MAX_ROWS per call; needs F7 (DFIN)
    "SGLANG_Q38_DRAFT_FP8_D3": [("sglang.srt.layers.moe.moe_runner.q38_fp8_draft", "ENABLED", _b())],
    "SGLANG_Q38_DRAFT_FP8_D3_ROWS": [("sglang.srt.layers.moe.moe_runner.q38_fp8_draft", "MIN_ROWS", lambda v: int((v or "1-512").split("-")[0])),
                                     ("sglang.srt.layers.moe.moe_runner.q38_fp8_draft", "MAX_ROWS", lambda v: int((v or "1-512").split("-")[1]))],
    "SGLANG_GDN_UCACHE_HPC1_MAX_WAVES": [(_GU, "_HPC1_MAX_WAVES", lambda v: float("1.0" if v is None else v))],
    "SGLANG_GDN_UCACHE_HPC1_MIN_BATCH": [(_GU, "_HPC1_MIN_BATCH", lambda v: int(("0" if v is None else v) or 0))],
    # GDND2 FCAD: per-step host cadence (boot SGLANG_GDN_UCACHE_FOLD_CADENCE=4 builds the mechanism for every arm;
    # -1 = the boot cadence, 0 = no forced folds = the served fold rule, bitwise)
    "SGLANG_GDN_UCACHE_FOLD_CADENCE_ARM": [
        ("sglang.srt.layers.attention.linear.gdn_replayssm_ucache", "_CAD_ARM", lambda v: int(v or -1))],
    "SGLANG_Q38_MID_ROWS_OUT_80_STAGES": [],  # _OUT table: _o80() below (pdrun/o80 mid_rows/__init__.py)
    # R1C tree (q38fn-rubin-r1c): hc_tm64 reads both at call time; hc_r1c compiles per plan on first use
    "SGLANG_Q38_HC_R1C_K1": [(_HC, "R1C_K1", lambda v: {"0": "", "1": "t128"}.get("0" if v is None else v, v))],
    "SGLANG_Q38_HC_R1C_K2": [(_HC, "R1C_K2", lambda v: {"0": ""}.get("0" if v is None else v, v))],
    # MGRAPH1: eagle_sample reads _MG_TAIL per call (the attention-DP post-verify path is eager)
    "SGLANG_Q38_MG_TAIL": [("sglang.srt.speculative.eagle_utils", "_MG_TAIL", _b())],
    "SGLANG_Q38_MG_TAIL_CHECK": [("sglang.srt.speculative.eagle_utils", "_MG_TAIL_CHECK", _b())],
    # P' (PFRONT1): packed_moe reads q38_d3_dep.ROUTE per call; only `route` may differ from the boot options
    "SGLANG_Q38_D3_OPTS": [(_DD, "ROUTE", lambda v: _d3_opts(v).get("route", "0") == "1")],
    # PX (MOED2): the PX pack is built at first use only when on at boot; an arm with PX off keeps the router's early
    # release, so the call site's LATE_OUT check falls back to the plain (PDL) pack. PDL itself stays boot-only.
    "SGLANG_Q38_DP_PACK_PX": [(_MR, "PX", _b()), ("sglang.srt.layers.q38_dp.pack_gather", "PX", _b())],
    # FX (MOED5): packed_moe reads pack_gather.FX per call (FX packs built at boot only when on); the routed MoE call
    # picks the FX front from the ids buffer, so an arm with FX off runs today's pack + front unchanged
    "SGLANG_Q38_FRONT_FX": [("sglang.srt.layers.q38_dp.pack_gather", "FX", _b())],
    # DPSYNC1 P2 (5a2d2d8a77a): rs_inject fin hoists the first peer's e2p / weight loads above the PDL wait behind D3
    "SGLANG_Q38_DP_RS_FIN_HOIST": [("sglang.srt.layers.q38_dp.lamport_rs_inject", "_HOIST", _b())],
    # DRAFT1 F6: the MTP forward runs in one LamportSteps region per call (qwen4_exp_mtp reads it per call)
    "SGLANG_Q38_MTP_LAMPORT_REGION": [("sglang.srt.models.qwen4_exp_mtp", "_MTP_REGION", _b())],
    # DPSYNC1: today's PLE DP chain (id gather, shard lookup, TP all-reduce, scatter) on an attn-TP n-gram boot
    "SGLANG_Q38_PLE_EMU_GATHER": [("sglang.srt.models.qwen4_exp", "_PLE_EMU_GATHER", _b())],
    # DPSYNC2 RF: packed_moe captures the routed child of the shared-expert fork first (read per call)
    "SGLANG_Q38_SHARED_ROUTED_FIRST": [("sglang.srt.layers.q38_dp.packed_moe", "ROUTED_FIRST", _b())],
    # EAGER1 (eager/README.md): eager-region stalls, module constants read per call. EH: verify hidden states into the
    # draft extend input buffer on a side stream after the verify forward; H2D: decode KV lengths off the WAR-chained
    # schedule stream; N3B: the verify replay's input re-copy skip, made per call
    "SGLANG_Q38_EAGER_EH": [("sglang.srt.speculative.eagle_worker_v2", "_EAGER_EH", _b())],
    "SGLANG_Q38_EAGER_H2D": [("sglang.srt.speculative.eagle_utils", "_EAGER_H2D", _b())],
    "SGLANG_Q35MF_MKH_N3B": [("sglang.srt.model_executor.runner.decode_cuda_graph_runner", "_N3B", _b())],
    # DMOE1 (b) (dmoe1/README.md §4): per-row-count tactic map of the MTP FP8 MoE, read by the K46 choose_one hook per
    # call; the hook installs at the first MoE call with a non-empty map, so arms toggle it at capture
    "SGLANG_K46_MTP_FP8_TACTIC_MAP": [("sglang.srt.layers.moe.moe_runner.flashinfer_trtllm", "_K46_MAP", _k46map)],
    # EAGER2 (eager/README.md stage 2): one launch per eager region (R1 draft extend, R2 draft, R3 verify prep)
    "SGLANG_Q38_EAGER2_R1": [("sglang.kernels.ops.speculative.eager2_prep", "R1", _b())],
    "SGLANG_Q38_EAGER2_R2": [("sglang.kernels.ops.speculative.eager2_prep", "R2", _b())],
    "SGLANG_Q38_EAGER2_R3": [("sglang.kernels.ops.speculative.eager2_prep", "R3", _b())],
}
# Boot-time state the arms cannot change: the boot value must already allow every arm (checked in prepare()).
_BOOT_ON = {_EPI: "xsave rows and the backend's support check are made at boot",
            "SGLANG_Q38_HEAD_SHARD_DIE_LOCAL": "the die-local shard copy is placed at load",
            "SGLANG_Q38_HC_OUT_PROJ_FOLD": "hc_fold is imported at boot only when on",
            "SGLANG_Q38_DP_PACK_PX": "the PX pack is built only when on at boot (with SGLANG_Q38_DP_PACK_PDL=1)",
            "SGLANG_Q38_FRONT_FX": "the FX packs and their armed ids buffer are built only when on at boot",
            "SGLANG_Q38_DRAFT_FP8_DFIN": "the draft's FP8 experts are made deferred-capable at load only when on"}

_cur = 0
_round = 0
_switch_round = 0
_ready = False
_out0 = None  # mid_rows._OUT at boot (KS8 off)
_in0 = None  # mid_rows._INPROJ at boot (CTA2 off)
_blk = None  # [arm, bs, block index, intervals counted, t_first, t_last, ticks after the first, first round]
_last_t = 0.0
_pin_seen = (None, None)
_LOGGED: set = set()


def _ks8(table):
    """mid_rows' SGLANG_Q38_MID_ROWS_OUT_KS8 rewrite of its _OUT table (same expression as the module's import)."""
    plan = type(table[0][3])
    return tuple((lo, hi, mp, plan(8, 4, 9, 2) if (hi <= 28 or 49 <= lo <= 96) else p) for lo, hi, mp, p in table)


def _o80(table, n):
    """pdrun/o80 mid_rows' SGLANG_Q38_MID_ROWS_OUT_80_STAGES=n rewrite of _OUT (same expression as its import)."""
    plan = type(table[0][3])
    return tuple((lo, hi, mp, plan(p.ks, p.kpb, n, p.l2, p.epi) if lo == 65 else p) for lo, hi, mp, p in table)


def _cta2(table):
    """sglang-d3f mid_rows' SGLANG_Q38_MID_ROWS_INPROJ_CTA2 rewrite of _INPROJ (same expression as its import)."""
    plan = type(table[-1][2])
    return table[:-1] + ((144, "fine", table[-1][2]), (224, "fine32", plan(1, 4, 7, 1, 16, 0, 1)), table[-1])


def _set(key, value):
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value
    for mod, attr, parse in KEYS[key]:
        if mod in sys.modules:
            setattr(sys.modules[mod], attr, parse(value))
    if key.startswith(("SGLANG_Q38_GDN_VERIFY_CONV_EPI_ROWS", "SGLANG_Q38_MID_ROWS")) and _PX in sys.modules:
        sys.modules[_PX].verify_conv_epilogue_rows_ok.cache_clear()  # rows_ok also reads mid_plan (router, _OUT)
    if key == "SGLANG_Q38_QSAF_STAGE1_KC_MULT" and _S1 in sys.modules:
        sys.modules[_S1]._PLANS.clear()  # plans hold KC (kc_for reads KC_MULT); workspaces are keyed by KC
    if key == "SGLANG_Q38_MID_ROWS_OUT_KS8" and _MR in sys.modules:
        sys.modules[_MR]._OUT = _ks8(_out0) if value == "1" else _out0
    if key == "SGLANG_Q38_MID_ROWS_OUT_80_STAGES" and _MR in sys.modules:
        sys.modules[_MR]._OUT = _o80(_out0, int(value)) if int(value or 0) else _out0
    if key.startswith("SGLANG_Q38_HC_R1C_K") and _HC in sys.modules:
        sys.modules[_HC]._logged.clear()  # R1C_HC_ENGAGED logs once per rows: once per arm at its capture
    if key in _INPROJ_KEYS and _MR in sys.modules:
        sys.modules[_MR]._INPROJ = _inproj()


_INPROJ_KEYS = ("SGLANG_Q38_MID_ROWS_INPROJ_CTA2", "SGLANG_Q38_MID_ROWS_RING107")


def _inproj():
    """_INPROJ for the current CTA2 and R107 values, from the boot table (both off at boot; they touch disjoint rows)."""
    t = _cta2(_in0) if os.environ.get("SGLANG_Q38_MID_ROWS_INPROJ_CTA2") == "1" else _in0
    r = {"1": 64, "2": 96}.get(os.environ.get("SGLANG_Q38_MID_ROWS_RING107") or "0", 0)
    return sys.modules[_MR].ring107_inproj(t, r) if r else t


def prepare():
    """At the first decode capture: unknown keys and boot-time conflicts fail the boot; parsers checked at boot env."""
    global _ready, _out0, _in0
    if _ready:
        return
    _BOOT.update({k: os.environ.get(k) for a in _ARMS for k in a})
    bad = sorted({k for a in _ARMS for k in a} - set(KEYS))
    assert not bad, f"SGLANG_Q38_AB_ARMS: keys with no refresh hook {bad}; allowed: {sorted(KEYS)}"
    for k, why in _BOOT_ON.items():
        if any(k in a for a in _ARMS):
            assert _BOOT[k] == "1", f"SGLANG_Q38_AB_ARMS toggles {k}: boot it at 1 ({why})"
    rows = [_rows(a["SGLANG_Q38_GDN_VERIFY_CONV_EPI_ROWS"])[1] for a in _ARMS if "SGLANG_Q38_GDN_VERIFY_CONV_EPI_ROWS" in a]
    assert not rows or max(rows) <= _rows(_BOOT["SGLANG_Q38_GDN_VERIFY_CONV_EPI_ROWS"])[1], (
        "an arm's EPI_ROWS exceeds the boot value, which sized xsave")
    if any("SGLANG_Q38_D3_OPTS" in a for a in _ARMS):
        boot = _d3_opts(_BOOT["SGLANG_Q38_D3_OPTS"])
        assert boot.get("route") == "1", "boot SGLANG_Q38_D3_OPTS with route=1 (the ranked pack is built at boot)"
        for a in _ARMS:
            if "SGLANG_Q38_D3_OPTS" in a:
                o = _d3_opts(a["SGLANG_Q38_D3_OPTS"])
                assert {k: v for k, v in o.items() if k != "route"} == {k: v for k, v in boot.items() if k != "route"}, (
                    "SGLANG_Q38_D3_OPTS arms may differ from the boot value in route only")
    if any("SGLANG_Q38_MID_ROWS_OUT_KS8" in a or "SGLANG_Q38_MID_ROWS_OUT_80_STAGES" in a for a in _ARMS):
        assert _BOOT.get("SGLANG_Q38_MID_ROWS_OUT_KS8") != "1" and not int(_BOOT.get("SGLANG_Q38_MID_ROWS_OUT_80_STAGES") or 0), (
            "boot SGLANG_Q38_MID_ROWS_OUT_KS8 and _OUT_80_STAGES off (they rewrite _OUT)")
        assert not (any("SGLANG_Q38_MID_ROWS_OUT_KS8" in a for a in _ARMS)
                    and any("SGLANG_Q38_MID_ROWS_OUT_80_STAGES" in a for a in _ARMS)), "toggle one _OUT rewrite per run"
        import sglang.kernels.ops.gemm.mid_rows as mr  # noqa: F401

        _out0 = sys.modules[_MR]._OUT
    if any(k in a for a in _ARMS for k in _INPROJ_KEYS):
        assert (os.environ.get("SGLANG_Q38_MID_ROWS_INPROJ_CTA2") != "1" and os.environ.get("SGLANG_Q38_MID_ROWS_NMW2") != "1"
                and os.environ.get("SGLANG_Q38_MID_ROWS_RING107") in (None, "0")), (
            "boot SGLANG_Q38_MID_ROWS_INPROJ_CTA2, _NMW2 and _RING107 off (they rewrite _INPROJ)")
        import sglang.kernels.ops.gemm.mid_rows as mr  # noqa: F401,F811

        _in0 = sys.modules[_MR]._INPROJ
    for k in {k for a in _ARMS for k in a}:
        for mod, attr, parse in KEYS[k]:
            if mod in sys.modules:
                got, want = getattr(sys.modules[mod], attr), parse(os.environ.get(k))
                assert got == want, f"q38_ab parser for {k} disagrees with {mod}.{attr}: {got!r} vs {want!r}"
    _ready = True
    apply(0)  # the server rests on arm 0 from the first capture on
    logger.info("Q38_AB on: %d arms %s, block %d rounds, skip %d, pin file %r", len(_ARMS), _ARMS, BLOCK, SKIP, _PIN)


def apply(i: int) -> None:
    global _cur
    for k in _BOOT:
        _set(k, _ARMS[i][k] if k in _ARMS[i] else _BOOT[k])
    _cur = i


def capture_arms(runner, shape_key):
    """Arms to capture this shape for: every arm for a decode-phase runner (prefill graphs keep arm 0)."""
    if not ACTIVE or shape_key.ab or not any(c.__name__ == "DecodeCudaGraphRunner" for c in type(runner).__mro__):
        return None
    assert not getattr(runner, "ragged_verify_mode", False), "q38_ab counts rounds on the static verify path only"
    prepare()
    if type(runner).__name__ not in _LOGGED:
        _LOGGED.add(type(runner).__name__)
        logger.info("Q38_AB capture %s: %d arms per shape", type(runner).__name__, len(_ARMS))
    return [(i, replace(shape_key, ab=i)) for i in range(len(_ARMS))]


def replay_key(shape_key, graphs):
    if not ACTIVE or _cur == 0 or shape_key.ab:
        return shape_key
    k = replace(shape_key, ab=_cur)
    return k if k in graphs else shape_key


def _pinned():
    global _pin_seen
    try:
        st = os.stat(_PIN)
    except OSError:
        return None
    if _pin_seen[0] != st.st_mtime_ns:
        with open(_PIN) as f:
            txt = f.read().strip()
        _pin_seen = (st.st_mtime_ns, int(txt) if txt.isdigit() else None)
    return _pin_seen[1]


def _close():
    global _blk
    b = _blk
    if b and b[3] > 0:
        logger.info("Q38_AB_BLOCK arm=%d bs=%d rounds=%d ms=%.4f blk=%d r0=%d", b[0], b[1], b[3],
                    1e3 * (b[5] - b[4]) / b[3], b[2], b[7])  # r0: first round (ranks must agree)
    _blk = None


def tick(bs: int) -> None:
    """One target-verify round starts (every rank, before its replay): pick its arm, keep the block clock."""
    global _round, _switch_round, _blk, _last_t
    if not _ready:
        return
    t = time.perf_counter()
    if not _round:  # capture is over: a hook whose module never loaded would be a silent no-op
        gone = sorted({f"{k}: {m}" for k in _BOOT for m, _, _ in KEYS[k] if m not in sys.modules})
        if gone:
            logger.warning("Q38_AB WARN toggled keys whose module is not loaded (no-op there): %s", gone)
    gap = t - _last_t
    _last_t = t
    _round += 1
    want = _pinned() if _PIN else None
    if want is None or not 0 <= want < len(_ARMS):
        want = _SEQ[(_round // BLOCK) % len(_SEQ)]
    if _blk is not None and (gap > _GAP_S or bs != _blk[1] or want != _cur):
        _close()
    if want != _cur:
        apply(want)
        _switch_round = _round
    if _blk is None:
        _blk = [_cur, bs, _round // BLOCK, 0, t, t, 0, _round]
        return
    _blk[6] += 1  # intervals after this block's first tick; the first SKIP (switch transient) are left out
    if _blk[6] == SKIP:
        _blk[4] = t
    elif _blk[6] > SKIP:
        _blk[3] += 1
        _blk[5] = t


def log_tag(interval: int) -> str:
    """The arm of a decode log line whose interval saw no switch, else 'x'."""
    return str(_cur) if _round - _switch_round >= interval + 2 else "x"
