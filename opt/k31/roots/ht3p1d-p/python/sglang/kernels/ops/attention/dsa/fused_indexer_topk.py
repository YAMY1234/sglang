"""Fused DSA indexer scorer + threshold top-k (FSTK) for the packed PAGED prefill.

Scores are bitwise DeepGEMM's legacy ``fp8_mqa_logits`` (32 heads x 128, FP8, FP32
reduction); the [rows, num_kv] score matrix is never written. Each row first gets a
threshold ``tau`` from every ``sample_stride``-th key of its window (the ``rank``-th largest
sample score its threads kept), the main pass appends the scores >= tau of the row's window
to per-warp candidate sub-lists, and the exact top-k (equal scores: smaller column first) is
selected and mapped through the page table. Rows whose sub-list overflowed or that hold fewer
than ``topk`` candidates (tau too high) are rescored on the device by a pass whose sub-lists
compact (they keep a superset of each warp's exact top-k), so every row is exact with no host
sync.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import sys
import zlib
from typing import NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import cache_once, cuda_stubs_dir, load_jit, override_jit_cuda_arch

logger = logging.getLogger(__name__)

MODE_LOGITS, MODE_NO_EPI, MODE_NO_STORE, MODE_FILTER, MODE_TAU, MODE_FILTER_COMPACT = 0, 1, 2, 3, 4, 5
# layout -> (rows per q-block, keys per split); see LayoutTraits in the kernel.
LAYOUTS = {0: (4, 256), 1: (4, 256), 2: (8, 128), 3: (4, 256), 4: (8, 128), 5: (4, 256)}
DEFAULT_LAYOUT = 5  # measured fastest for the filter pass (VR, 11-20)
MATH_WARPS = 8  # candidate sub-lists per row in layouts 0-4: one per math warp of the row's CTA
SUB_LISTS = 4  # layout 5 (the fused path): one per warp of the row's warpgroup
SELECT_KEYS, SELECT_REPAIR_KEYS = 8192, 16384  # select kernel shared-memory capacity, in keys
# Device counters (int64) of fused_indexer_topk; see Stat in the kernel.
STAT_CALLS, STAT_REPAIR_ROWS, STAT_MAX_REPAIR, STAT_COMPACTIONS, STAT_UNREPAIRED, STAT_REPAIR_CALLS = range(6)
STAT_SEL2P_GLOBAL = 6  # K31PF_FSTK_SEL2P: select2 rows whose keys did not fit the 32-bit staging (read from global)
STAT_TLO_ROWS = 7  # K31PF_FSTK_TLO: listed rows repaired from a ladder threshold instead of -inf
NUM_STATS = 8

# K3.1 prefill-k words (PFKG254.2), read once at import; unset = his path unchanged.
#   K31PF_FSTK_SEL2=1: the main select runs fstk_select2_kernel (same exact set; 128 threads a row, fixed output order).
#   K31PF_FSTK_TAU=<stride>/<rank>: the threshold sample stride and rank when the caller passes none (stock 16/192);
#     stride >= 16 so the caller's workspace (sized at stride 16) always fits. Repair keeps every row exact.
_K31PF_SEL2_ENV, _K31PF_TAU_ENV = "K31PF_FSTK_SEL2", "K31PF_FSTK_TAU"


def _k31pf_words():
    sel2 = os.environ.get(_K31PF_SEL2_ENV, "")
    if sel2 not in ("", "0", "1"):
        raise ValueError(f"{_K31PF_SEL2_ENV}={sel2!r}: use 0 or 1")
    tau = os.environ.get(_K31PF_TAU_ENV, "")
    stride_rank = None
    if tau:
        try:
            stride_rank = tuple(int(x) for x in tau.split("/"))
        except ValueError:
            stride_rank = None
        if stride_rank is None or len(stride_rank) != 2 or stride_rank[0] < 16 or stride_rank[1] < 1:
            raise ValueError(f"{_K31PF_TAU_ENV}={tau!r}: use <stride>/<rank> with stride >= 16, rank >= 1")
    return sel2 == "1", stride_rank


K31PF_SEL2, K31PF_TAU = _k31pf_words()
# K31PF_FSTK_K64=1 (PFKG257.2): the score kernels issue dense K = 64 UMMAs (sm_107f only; same scores bitwise as K = 32).
_K31PF_K64_ENV = "K31PF_FSTK_K64"
_k64_word = os.environ.get(_K31PF_K64_ENV, "")
if _k64_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_K64_ENV}={_k64_word!r}: use 0 or 1")
K31PF_K64 = _k64_word == "1"
if _k64_word:
    logger.info("FSTK words: %s=%s", _K31PF_K64_ENV, _k64_word)
# K31PF_FSTK_MX=1 (PFKG259): the score kernels take MXFP4 index q / k (the K31_IDXK4 format: packed E2M1 rows + one int32 of 4
# UE8M0 block scales a row) and issue .kind::mxf4.block32 UMMAs (layout 5, sm_107f only). Needs K31_IDXK4=1 on this server (one
# index-K format on P and D); the MX path refuses FP8 operands and the FP8 path MXFP4 ones. K31PF_FSTK_K64 does not apply to it.
_K31PF_MX_ENV = "K31PF_FSTK_MX"
_mx_word = os.environ.get(_K31PF_MX_ENV, "")
if _mx_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_MX_ENV}={_mx_word!r}: use 0 or 1")
K31PF_MX = _mx_word == "1"
if K31PF_MX and os.environ.get("K31_IDXK4", "") != "1":
    raise ValueError(f"{_K31PF_MX_ENV}=1 needs K31_IDXK4=1 (the MXFP4 index-K format) on this server")
if _mx_word:
    logger.info("FSTK words: %s=%s", _K31PF_MX_ENV, _mx_word)
_MX_SAID = []
# K31PF_FSTK_BF16R=1 (PFKG261.2): with K31PF_FSTK_MX=1 the MX score kernels reduce the 32 heads in BF16, op for op DeepGEMM's
# BF16 head-weight reduction (scores bit-equal to deep_gemm.fp8_fp4_mqa_logits with BF16 weights and BF16 logits, the precision
# vLLM runs). Needs K31PF_FSTK_MX=1; unset / 0 = the FP32 reduction.
_K31PF_BF16R_ENV = "K31PF_FSTK_BF16R"
_bf16r_word = os.environ.get(_K31PF_BF16R_ENV, "")
if _bf16r_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_BF16R_ENV}={_bf16r_word!r}: use 0 or 1")
K31PF_BF16R = _bf16r_word == "1"
if K31PF_BF16R and not K31PF_MX:
    raise ValueError(f"{_K31PF_BF16R_ENV}=1 needs {_K31PF_MX_ENV}=1 (the BF16 head reduction is on the MXFP4 path only)")
if _bf16r_word:
    logger.info("FSTK words: %s=%s", _K31PF_BF16R_ENV, _bf16r_word)
_BF16R_SAID = []
# K31PF_FSTK_LSTORE=1 (PFKG262.3): the layout-5 main pass (MODE_FILTER) stores its survivors through a leaner path (sub-list
# pointer once a q-block, one predicated store, two-op order-preserving key): the same candidate keys at the same positions and
# the same counts, so every output is unchanged. FP8 and MX; unset / 0 = his store path.
_K31PF_LSTORE_ENV = "K31PF_FSTK_LSTORE"
_lstore_word = os.environ.get(_K31PF_LSTORE_ENV, "")
if _lstore_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_LSTORE_ENV}={_lstore_word!r}: use 0 or 1")
K31PF_LSTORE = _lstore_word == "1"
if _lstore_word:
    logger.info("FSTK words: %s=%s", _K31PF_LSTORE_ENV, _lstore_word)
_LSTORE_SAID = []
# K31PF_FSTK_SEL2T=1 (PFKG263): with select2 on, the main select stops its radix rounds once the bin holding the k-th key has at
# most 128 keys and takes the k-th key by rank among them (BF16 head-reduction logits tie often, so his rounds run on through the
# column bits): the same exact set in the same output order. Applies only where select2 runs (K31PF_FSTK_SEL2=1 or select2=True);
# unset / 0 = his radix rounds.
_K31PF_SEL2T_ENV = "K31PF_FSTK_SEL2T"
_sel2t_word = os.environ.get(_K31PF_SEL2T_ENV, "")
if _sel2t_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_SEL2T_ENV}={_sel2t_word!r}: use 0 or 1")
K31PF_SEL2T = _sel2t_word == "1"
if _sel2t_word:
    logger.info("FSTK words: %s=%s", _K31PF_SEL2T_ENV, _sel2t_word)
_SEL2T_SAID = []
# K31PF_FSTK_SFW=1 (PFKG264): with K31PF_FSTK_MX=1 the MX score passes move the per-split SF KV transpose to an idle warp and release
# each KV stage by the UMMA commit (kit/fspd1): same outputs bitwise. Needs K31PF_FSTK_MX=1; unset / 0 = his pipeline.
_K31PF_SFW_ENV = "K31PF_FSTK_SFW"
_sfw_word = os.environ.get(_K31PF_SFW_ENV, "")
if _sfw_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_SFW_ENV}={_sfw_word!r}: use 0 or 1")
K31PF_SFW = _sfw_word == "1"
if K31PF_SFW and not K31PF_MX:
    raise ValueError(f"{_K31PF_SFW_ENV}=1 needs {_K31PF_MX_ENV}=1 (the SF KV pipeline change is on the MXFP4 path only)")
if _sfw_word:
    logger.info("FSTK words: %s=%s", _K31PF_SFW_ENV, _sfw_word)
_SFW_SAID = []


def _sfw_engaged(dev) -> None:
    """The SF-warp pipeline's proof line, once a process."""
    if not _SFW_SAID:
        _SFW_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_SFW ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]}", file=sys.stderr, flush=True)


# K31PF_FSTK_RING3=1 (PFKG266): with K31PF_FSTK_MX=1 and K31PF_FSTK_SFW=1 the MX math warps run their split loop in blocks of 3
# splits with the TMEM ring's stages, columns and parities fixed per q-block (kit/fspd2): same outputs bitwise. Unset / 0 = his loop.
_K31PF_RING3_ENV = "K31PF_FSTK_RING3"
_ring3_word = os.environ.get(_K31PF_RING3_ENV, "")
if _ring3_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_RING3_ENV}={_ring3_word!r}: use 0 or 1")
K31PF_RING3 = _ring3_word == "1"
if K31PF_RING3 and not (K31PF_MX and K31PF_SFW):
    raise ValueError(f"{_K31PF_RING3_ENV}=1 needs {_K31PF_MX_ENV}=1 and {_K31PF_SFW_ENV}=1 (the math-loop change sits on the SF-warp pipeline)")
if _ring3_word:
    logger.info("FSTK words: %s=%s", _K31PF_RING3_ENV, _ring3_word)
_RING3_SAID = []


# K31PF_FSTK_MXK128=1 (PFKG267): with K31PF_FSTK_MX=1 the MX score passes issue one dense K = 128 mxf4 UMMA a 128-key half instead of
# DeepGEMM's two K = 64 (kit/fspd3: the MMA warp's serial path binds the filter), and the MX module is built for sm_107f, where PTX
# ISA 9.4 documents that K field (MX review R2 option (b)). Same outputs bitwise (unit mxk1). Needs K31PF_FSTK_MX=1; unset / 0 = his form.
_K31PF_MXK128_ENV = "K31PF_FSTK_MXK128"
_mxk128_word = os.environ.get(_K31PF_MXK128_ENV, "")
if _mxk128_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_MXK128_ENV}={_mxk128_word!r}: use 0 or 1")
K31PF_MXK128 = _mxk128_word == "1"
if K31PF_MXK128 and not K31PF_MX:
    raise ValueError(f"{_K31PF_MXK128_ENV}=1 needs {_K31PF_MX_ENV}=1 (the K = 128 UMMA form is on the MXFP4 path only)")
if _mxk128_word:
    logger.info("FSTK words: %s=%s", _K31PF_MXK128_ENV, _mxk128_word)
_MXK128_SAID = []


def _mxk128_engaged(dev) -> None:
    """The K = 128 UMMA form's proof line, once a process."""
    if not _MXK128_SAID:
        _MXK128_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_MXK128 ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]} arch=sm_107f", file=sys.stderr, flush=True)


# K31PF_FSTK_MDIET=1 (PFKG268): with K31PF_FSTK_MXK128=1 and K31PF_FSTK_SFW=1 the MMA warp's K = 128 split loop takes its UMMA / UTCCP
# descriptors from per-CTA constants instead of rebuilding them a split (kit/fmd1: the MMA warp's serial path binds the MX filter; the
# loop drops 103 -> 93 instructions a split). Same outputs bitwise (unit mdi1). Unset / 0 = the loop as before.
_K31PF_MDIET_ENV = "K31PF_FSTK_MDIET"
_mdiet_word = os.environ.get(_K31PF_MDIET_ENV, "")
if _mdiet_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_MDIET_ENV}={_mdiet_word!r}: use 0 or 1")
K31PF_MDIET = _mdiet_word == "1"
if K31PF_MDIET and not (K31PF_MXK128 and K31PF_SFW):
    raise ValueError(f"{_K31PF_MDIET_ENV}=1 needs {_K31PF_MXK128_ENV}=1 and {_K31PF_SFW_ENV}=1 (the descriptor form is on the K = 128 SFW loop only)")
if _mdiet_word:
    logger.info("FSTK words: %s=%s", _K31PF_MDIET_ENV, _mdiet_word)
_MDIET_SAID = []
# K31PF_FSTK_SEL2H=1 (PFKG269): with select2 on, select2's radix rounds count keys with plain per-lane shared atomics (no
# match_any aggregation) and fix a digit every key of the row shares without a pass (kit/sd2: select2 -24 % at S1). The same
# exact set in the same output order. Applies only where select2 runs (K31PF_FSTK_SEL2=1 or select2=True); independent of
# K31PF_FSTK_SEL2T. Unset / 0 = his rounds.
_K31PF_SEL2H_ENV = "K31PF_FSTK_SEL2H"
_sel2h_word = os.environ.get(_K31PF_SEL2H_ENV, "")
if _sel2h_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_SEL2H_ENV}={_sel2h_word!r}: use 0 or 1")
K31PF_SEL2H = _sel2h_word == "1"
if _sel2h_word:
    logger.info("FSTK words: %s=%s", _K31PF_SEL2H_ENV, _sel2h_word)
_SEL2H_SAID = []
# K31PF_FSTK_TAUR4=1 (PFKG270): the tau pass picks each row's tau in about 13 barrier rounds instead of a 32-round bisection
# (bounds from the round that counts the real keys, then radix-4 rounds; kit/td1: the bisection is 27 % of the tau pass at S1).
# The same tau bit for bit, so the same candidates and outputs. FP8 and MX. Unset / 0 = the bisection.
_K31PF_TAUR4_ENV = "K31PF_FSTK_TAUR4"
_taur4_word = os.environ.get(_K31PF_TAUR4_ENV, "")
if _taur4_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_TAUR4_ENV}={_taur4_word!r}: use 0 or 1")
K31PF_TAUR4 = _taur4_word == "1"
if _taur4_word:
    logger.info("FSTK words: %s=%s", _K31PF_TAUR4_ENV, _taur4_word)
_TAUR4_SAID = []
# K31PF_FSTK_TSPLIT=1 (PFKG271, v2): the tau pass stores each row's 1024 kept keys (one sorted run of 8 a thread) and a separate
# select kernel (one warp a row; the bisection inside TAUR4's bounds, 4 compares a run, warp reductions) writes tau, so the tau pass
# runs no named-barrier round (kit/ts1, kit/sv1). The same tau bit for bit, so the same candidates and outputs. FP8 and MX. Unset / 0 =
# the select inside the tau pass. JIT variant suffix 84 (v1 was 83).
_K31PF_TSPLIT_ENV = "K31PF_FSTK_TSPLIT"
_tsplit_word = os.environ.get(_K31PF_TSPLIT_ENV, "")
if _tsplit_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_TSPLIT_ENV}={_tsplit_word!r}: use 0 or 1")
K31PF_TSPLIT = _tsplit_word == "1"
if _tsplit_word:
    logger.info("FSTK words: %s=%s", _K31PF_TSPLIT_ENV, _tsplit_word)
_TSPLIT_SAID = []
# K31PF_FSTK_TLO=1 (PFKG288.3, v0.1; DESIGN_REPAIR2_1202 part 1): with K31PF_FSTK_TSPLIT=1 the split tau select also writes each row's
# repair ladder (8 thresholds from the kept-key runs + the count B of kept keys >= tau), and repair_prep gives a row with too few
# survivors the highest ladder threshold that still guarantees topk keys instead of -inf (exact, no second round; .cuh header).
# Needs K31PF_FSTK_TSPLIT=1; unset / 0 = the stock -inf repair.
_K31PF_TLO_ENV = "K31PF_FSTK_TLO"
_tlo_word = os.environ.get(_K31PF_TLO_ENV, "")
if _tlo_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_TLO_ENV}={_tlo_word!r}: use 0 or 1")
K31PF_TLO = _tlo_word == "1"
if _tlo_word:
    logger.info("FSTK words: %s=%s", _K31PF_TLO_ENV, _tlo_word)
_TLO_SAID = []
TLO_WORDS = 12  # int32 a row of the ladder (t_0..t_7, B, 3 pad)


def _tlo_engaged(dev) -> None:
    if not _TLO_SAID:
        _TLO_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_TLO ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]} ver=0.1", file=sys.stderr, flush=True)
# K31PF_FSTK_RSPLIT=1 (PFKG288.7 v0.1, PFKG288.8 v0.2 merge; DESIGN_RSPLIT_1203): the device repair splits each listed row's window into S segments (S <= 64,
# a multiple of 4, from the list size), rescored as S compact rows and merged by the repair select; the same exact sets (a repaired row's
# output order is run-dependent, as stock). Compile-time (-DFSTK_RSPLIT=1). Unset / 0 = today's repair.
_K31PF_RSPLIT_ENV = "K31PF_FSTK_RSPLIT"
_rsplit_word = os.environ.get(_K31PF_RSPLIT_ENV, "")
if _rsplit_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_RSPLIT_ENV}={_rsplit_word!r}: use 0 or 1")
K31PF_RSPLIT = _rsplit_word == "1"
if _rsplit_word:
    logger.info("FSTK words: %s=%s", _K31PF_RSPLIT_ENV, _rsplit_word)
_RSPLIT_SAID = []


def _rsplit_engaged(dev) -> None:
    if not _RSPLIT_SAID:
        _RSPLIT_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_RSPLIT ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]} ver=0.2", file=sys.stderr, flush=True)
_TSPLIT_DUMP_I64 = 512  # int64 a row of the key dump (1024 uint32 keys)


def _tsplit_engaged(dev) -> None:
    """The split tau select's proof line, once a process."""
    if not _TSPLIT_SAID:
        _TSPLIT_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_TSPLIT ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]} ver=2", file=sys.stderr, flush=True)


def _taur4_engaged(dev) -> None:
    """The tau select form's proof line, once a process."""
    if not _TAUR4_SAID:
        _TAUR4_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_TAUR4 ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]}", file=sys.stderr, flush=True)


def _sel2h_engaged(dev) -> None:
    """The select2 round form's proof line, once a process."""
    if not _SEL2H_SAID:
        _SEL2H_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_SEL2H ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]}", file=sys.stderr, flush=True)


def _mdiet_engaged(dev) -> None:
    """The descriptor form's proof line, once a process."""
    if not _MDIET_SAID:
        _MDIET_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_MDIET ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]}", file=sys.stderr, flush=True)


# K31PF_FSTK_MR3=1 (PFKG283): with K31PF_FSTK_MDIET=1 the MMA warp's split loop runs in blocks of 3 splits with the TMEM ring's
# stages, columns and empty-TMEM wait parities fixed per q-block, and each split's UMMA operands computed before its waits (kit/ot1
# arm OTB: filter -1.5..-1.9 %). Same outputs bitwise (unit mr3). Unset / 0 = the MDIET loop.
_K31PF_MR3_ENV = "K31PF_FSTK_MR3"
_mr3_word = os.environ.get(_K31PF_MR3_ENV, "")
if _mr3_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_MR3_ENV}={_mr3_word!r}: use 0 or 1")
K31PF_MR3 = _mr3_word == "1"
if K31PF_MR3 and not K31PF_MDIET:
    raise ValueError(f"{_K31PF_MR3_ENV}=1 needs {_K31PF_MDIET_ENV}=1 (the ring-block MMA loop is on the MDIET loop only)")
if _mr3_word:
    logger.info("FSTK words: %s=%s", _K31PF_MR3_ENV, _mr3_word)
_MR3_SAID = []


def _mr3_engaged(dev) -> None:
    """The ring-block MMA loop's proof line, once a process."""
    if not _MR3_SAID:
        _MR3_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_MR3 ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]}", file=sys.stderr, flush=True)


# K31PF_FSTK_W3=1 (PFKG283): with K31PF_FSTK_MDIET=1 the MMA warp waits one barrier a split (DeepGEMM's 1d1d form): the SF KV TMA
# goes first on the SFW barrier, the transposer arrives on full_kv (count 1 + 32), the MMA warp waits full_kv only + the tcgen05
# fence (kit/w2 arm W3: filter -0.6 % at H1). Same outputs bitwise (unit w3). Unset / 0 = the two-barrier form.
_K31PF_W3_ENV = "K31PF_FSTK_W3"
_w3_word = os.environ.get(_K31PF_W3_ENV, "")
if _w3_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_W3_ENV}={_w3_word!r}: use 0 or 1")
K31PF_W3 = _w3_word == "1"
if K31PF_W3 and not K31PF_MDIET:
    raise ValueError(f"{_K31PF_W3_ENV}=1 needs {_K31PF_MDIET_ENV}=1 (the one-barrier MMA path is on the MDIET loops only)")
if _w3_word:
    logger.info("FSTK words: %s=%s", _K31PF_W3_ENV, _w3_word)
_W3_SAID = []


def _w3_engaged(dev) -> None:
    """The one-barrier MMA path's proof line, once a process."""
    if not _W3_SAID:
        _W3_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_W3 ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]}", file=sys.stderr, flush=True)


# K31PF_FSTK_SEL2F=1 (PFKG271, ported PFKG283): with select2 and its SEL2T tie path on, the tie-collection pass also gives each
# warp's take count, so select2 skips its separate count pass on rows that end on the tie stop. The same exact set in the same
# output order (units fsf1b, sf2). Applies only where select2 runs with SEL2T. Unset / 0 = the count pass.
_K31PF_SEL2F_ENV = "K31PF_FSTK_SEL2F"
_sel2f_word = os.environ.get(_K31PF_SEL2F_ENV, "")
if _sel2f_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_SEL2F_ENV}={_sel2f_word!r}: use 0 or 1")
K31PF_SEL2F = _sel2f_word == "1"
if _sel2f_word:
    logger.info("FSTK words: %s=%s", _K31PF_SEL2F_ENV, _sel2f_word)
_SEL2F_SAID = []


def _sel2f_engaged(dev) -> None:
    """The select2 count-fold form's proof line, once a process."""
    if not _SEL2F_SAID:
        _SEL2F_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_SEL2F ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]}", file=sys.stderr, flush=True)


# K31PF_FSTK_TAUNV=1 (PFKG283): the tau pass's keep step inserts every sample with no warp vote (kit/tsp1 arm tNV: tau pass -3.3 %
# at H1). The same tau (unit sf2). Unset / 0 = the voted insertion.
_K31PF_TAUNV_ENV = "K31PF_FSTK_TAUNV"
_taunv_word = os.environ.get(_K31PF_TAUNV_ENV, "")
if _taunv_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_TAUNV_ENV}={_taunv_word!r}: use 0 or 1")
K31PF_TAUNV = _taunv_word == "1"
if _taunv_word:
    logger.info("FSTK words: %s=%s", _K31PF_TAUNV_ENV, _taunv_word)
_TAUNV_SAID = []


def _taunv_engaged(dev) -> None:
    """The no-vote tau keep step's proof line, once a process."""
    if not _TAUNV_SAID:
        _TAUNV_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_TAUNV ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]}", file=sys.stderr, flush=True)


# K31PF_FSTK_SEL2W=1 (PFKG283): select2's SEL2T tie collection appends to one list a warp (no shared atomic a round); the rank step
# reads the 4 lists. The same exact set in the same output order (unit sw1). Applies only where select2 runs with SEL2T. Unset / 0 =
# one shared tie list.
_K31PF_SEL2W_ENV = "K31PF_FSTK_SEL2W"
_sel2w_word = os.environ.get(_K31PF_SEL2W_ENV, "")
if _sel2w_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_SEL2W_ENV}={_sel2w_word!r}: use 0 or 1")
K31PF_SEL2W = _sel2w_word == "1"
if _sel2w_word:
    logger.info("FSTK words: %s=%s", _K31PF_SEL2W_ENV, _sel2w_word)
_SEL2W_SAID = []


def _sel2w_engaged(dev) -> None:
    """The warp-list tie collection's proof line, once a process."""
    if not _SEL2W_SAID:
        _SEL2W_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_SEL2W ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]}", file=sys.stderr, flush=True)


# K31PF_FSTK_SEL2P=1 (PFKG283): select2 stages each key in shared memory as 32 bits (score bits 61..48, index bits 17..0) and
# rebuilds it on read; a row whose keys differ outside those bits reads global (counted in stats[STAT_SEL2P_GLOBAL]). The same exact
# set in the same output order (unit sp1). Applies only where select2 runs with BF16R. Unset / 0 = 64-bit staging.
_K31PF_SEL2P_ENV = "K31PF_FSTK_SEL2P"
_sel2p_word = os.environ.get(_K31PF_SEL2P_ENV, "")
if _sel2p_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_SEL2P_ENV}={_sel2p_word!r}: use 0 or 1")
K31PF_SEL2P = _sel2p_word == "1"
if _sel2p_word:
    logger.info("FSTK words: %s=%s", _K31PF_SEL2P_ENV, _sel2p_word)
_SEL2P_SAID = []


def _sel2p_engaged(dev) -> None:
    """The 32-bit key staging's proof line, once a process."""
    if not _SEL2P_SAID:
        _SEL2P_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_SEL2P ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]}", file=sys.stderr, flush=True)


# K31PF_FSTK_MCV=1 (PFKG283.23): with K31PF_FSTK_MR3=1 the MMA warp runs the MR3 split loops converged (every lane waits and computes
# the ring state; each UTCCP, UMMA and commit is elected), so ptxas keeps the loop in uniform registers (kit/mcv1: H1 filter -5.4 %,
# fused call -0.25 ms). Same outputs bitwise (unit mcv). Unset / 0 = the MR3 loops as before.
_K31PF_MCV_ENV = "K31PF_FSTK_MCV"
_mcv_word = os.environ.get(_K31PF_MCV_ENV, "")
if _mcv_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_MCV_ENV}={_mcv_word!r}: use 0 or 1")
K31PF_MCV = _mcv_word == "1"
if K31PF_MCV and not K31PF_MR3:
    raise ValueError(f"{_K31PF_MCV_ENV}=1 needs {_K31PF_MR3_ENV}=1 (the converged MMA warp is on the MR3 loops only)")
if _mcv_word:
    logger.info("FSTK words: %s=%s", _K31PF_MCV_ENV, _mcv_word)
_MCV_SAID = []


def _mcv_engaged(dev) -> None:
    """The converged MMA warp's proof line, once a process."""
    if not _MCV_SAID:
        _MCV_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_MCV ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]}", file=sys.stderr, flush=True)


# K31PF_FSTK_LDP=1 (PFKG283.31): with K31PF_FSTK_RING3=1, K31PF_FSTK_MR3=1 and K31PF_FSTK_BF16R=1 the layout-5 math warps' RING3 block
# loop (filter and tau modes; the compact mode keeps its loop) issues the next half's one 32-column TMEM load right after this half's
# reduction and appends this half while it lands (kit/ldp2 LDP32: same outputs bitwise, H1 filter -1.68 %, M). Unset / 0 = today's loop.
_K31PF_LDP_ENV = "K31PF_FSTK_LDP"
_ldp_word = os.environ.get(_K31PF_LDP_ENV, "")
if _ldp_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_LDP_ENV}={_ldp_word!r}: use 0 or 1")
K31PF_LDP = _ldp_word == "1"
if K31PF_LDP and not (K31PF_RING3 and K31PF_MR3 and K31PF_BF16R):
    raise ValueError(f"{_K31PF_LDP_ENV}=1 needs {_K31PF_RING3_ENV}=1, {_K31PF_MR3_ENV}=1 and {_K31PF_BF16R_ENV}=1 "
                     "(the prefetch is written for the served BF16R ring-block loop only)")
if _ldp_word:
    logger.info("FSTK words: %s=%s", _K31PF_LDP_ENV, _ldp_word)
_LDP_SAID = []
# K31PF_FSTK_LDPL=1 (prefill-k PFKG210.5; sass5 Tier 0 probe): with K31PF_FSTK_LDP=1 the LDP math-warp loop is built once per ring
# entry stage (LDP-LEAN), so every TMEM stage index is a compile-time constant; same waits, TMEM loads, fences and arrives in the same
# order, same outputs. Compile-time (-DFSTK_LDPL=1). Unset / 0 = LDP as handed.
_K31PF_LDPL_ENV = "K31PF_FSTK_LDPL"
_ldpl_word = os.environ.get(_K31PF_LDPL_ENV, "")
if _ldpl_word not in ("", "0", "1"):
    raise ValueError(f"{_K31PF_LDPL_ENV}={_ldpl_word!r}: use 0 or 1")
K31PF_LDPL = _ldpl_word == "1"
if K31PF_LDPL and not K31PF_LDP:
    raise ValueError(f"{_K31PF_LDPL_ENV}=1 needs {_K31PF_LDP_ENV}=1 (LDP-LEAN specializes the LDP loop; fail closed)")
if _ldpl_word:
    logger.info("FSTK words: %s=%s", _K31PF_LDPL_ENV, _ldpl_word)
_LDPL_SAID = []


def _ldp_engaged(dev) -> None:
    """The math-warp TMEM prefetch's proof line, once a process."""
    if not _LDP_SAID:
        _LDP_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_LDP ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]}", file=sys.stderr, flush=True)


def _ldpl_engaged(dev) -> None:
    """LDP-LEAN's proof line, once a process."""
    if not _LDPL_SAID:
        _LDPL_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_LDPL ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]}", file=sys.stderr, flush=True)


def _ring3_engaged(dev) -> None:
    """The ring-block math loop's proof line, once a process."""
    if not _RING3_SAID:
        _RING3_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_RING3 ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]}", file=sys.stderr, flush=True)


def _sel2t_engaged(dev) -> None:
    """The select2 tie path's proof line, once a process."""
    if not _SEL2T_SAID:
        _SEL2T_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_SEL2T ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]}", file=sys.stderr, flush=True)


def _lstore_engaged(dev) -> None:
    """The lean store path's proof line, once a process."""
    if not _LSTORE_SAID:
        _LSTORE_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_LSTORE ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]}", file=sys.stderr, flush=True)


def _bf16r_engaged(dev) -> None:
    """The BF16 reduction's proof line, once a process."""
    if not _BF16R_SAID:
        _BF16R_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_BF16R ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]}", file=sys.stderr, flush=True)


def _mx_engaged(dev) -> None:
    """The MX path's proof line, once a process (PD bootstrap has no P / D format handshake: engage lines are the check)."""
    if not _MX_SAID:
        _MX_SAID.append(1)
        cc = torch.cuda.get_device_capability(dev)
        print(f"K31PF_FSTK_MX ENGAGED site=fstk pid={os.getpid()} cc={cc[0]}.{cc[1]}", file=sys.stderr, flush=True)


def _check_operands(q, q_sf, kv, kv_scale, mx: bool, bf16r: bool = False):
    """Fail closed on a format mismatch. MX: q [T, 32, 64] packed + q_sf int32 [T, 32], kv [N, 64] packed + 4-byte scale words
    [N] (any 4-byte dtype, viewed as int32). FP8: refuses those MX signatures. Returns kv_scale as the kernel takes it."""
    if bf16r and not mx:
        raise RuntimeError(f"{_K31PF_BF16R_ENV}: the BF16 head reduction is MXFP4-only, called with mx=False (fail closed)")
    if mx:
        if kv_scale.dtype != torch.int32 and kv_scale.element_size() == 4:
            kv_scale = kv_scale.view(torch.int32)
        kv_scale = kv_scale.reshape(-1)
        if (q_sf is None or q_sf.dtype != torch.int32 or q.dim() != 3 or q.shape[-1] != 64 or q.element_size() != 1
                or kv.dim() != 2 or kv.shape[1] != 64 or kv.element_size() != 1 or kv_scale.dtype != torch.int32
                or kv_scale.shape[0] != kv.shape[0]):
            raise RuntimeError(f"{_K31PF_MX_ENV}: needs MXFP4 operands (q [T, 32, 64] packed + q_sf int32 [T, 32], kv [N, 64] packed "
                               f"+ int32 [N] scales), got q {tuple(q.shape)} {q.dtype}, q_sf {None if q_sf is None else q_sf.dtype}, "
                               f"kv {tuple(kv.shape)} {kv.dtype}, kv_scale {kv_scale.dtype} (fail closed)")
        _mx_engaged(q.device)
        if bf16r:
            _bf16r_engaged(q.device)
    elif q_sf is not None or q.shape[-1] == 64 or kv.shape[1] == 64:
        raise RuntimeError("fused indexer top-k (FP8): MXFP4 operands need K31PF_FSTK_MX=1 (fail closed)")
    return kv_scale
if K31PF_SEL2 or K31PF_TAU is not None:
    logger.info("FSTK words: %s=%d %s=%s", _K31PF_SEL2_ENV, int(K31PF_SEL2), _K31PF_TAU_ENV,
                "%d/%d" % K31PF_TAU if K31PF_TAU is not None else "16/192 (stock)")


def _deep_gemm_include() -> tuple[str, bool]:
    """DeepGEMM's header root, and whether the MQA logits kernel sits under legacy/."""
    import deep_gemm

    root = os.path.join(os.path.dirname(deep_gemm.__file__), "include")
    legacy = os.path.exists(os.path.join(root, "deep_gemm/legacy/impls/sm100_mqa_logits.cuh"))
    if not legacy and not os.path.exists(os.path.join(root, "deep_gemm/impls/sm100_mqa_logits.cuh")):
        raise RuntimeError(f"fused indexer top-k: no sm100_mqa_logits.cuh under {root}")
    return root, legacy


@cache_once
def _jit_module(cuh_path: Optional[str] = None, serving: bool = False, k64: bool = False, mx: bool = False, bf16r: bool = False,
                lstore: bool = False, sel2t: bool = False, sfw: bool = False, ring3: bool = False, mxk128: bool = False,
                mdiet: bool = False, sel2h: bool = False, taur4: bool = False, tsplit: bool = False, mr3: bool = False,
                w3: bool = False, sel2f: bool = False, taunv: bool = False,
                sel2w: bool = False, sel2p: bool = False, mcv: bool = False, ldp: bool = False, rsplit: bool = False, ldpl: bool = False):
    """serving builds only what the prefill path runs (DEFAULT_LAYOUT, threshold and filter). ``k64``: the
    K31PF_FSTK_K64 build (dense K = 64 UMMAs, sm_107f only). ``mx``: the K31PF_FSTK_MX build (MXFP4 operands, sm_107f only;
    k64 does not apply to it). ``bf16r``: the K31PF_FSTK_BF16R build (BF16 head reduction; MX only). ``lstore``: the
    K31PF_FSTK_LSTORE build (lean main-pass survivor store; FP8 and MX). ``sel2t``: the K31PF_FSTK_SEL2T build (select2 tie
    path; same outputs). ``sfw``: the K31PF_FSTK_SFW build (MX score pipeline; same outputs; MX only). ``sel2h``: the
    K31PF_FSTK_SEL2H build (select2 round form; same outputs). ``taur4``: the K31PF_FSTK_TAUR4 build (tau select form; same
    tau). ``tsplit``: the K31PF_FSTK_TSPLIT build (split tau select; same tau; adds the tau_select wrapper)."""
    dg_root, dg_legacy = _deep_gemm_include()
    if sfw and not mx:
        raise RuntimeError(f"{_K31PF_SFW_ENV}: the SF KV pipeline change is MXFP4-only (fail closed)")
    if ring3 and not (mx and sfw):
        raise RuntimeError(f"{_K31PF_RING3_ENV}: the ring-block math loop needs the MX build with SFW (fail closed)")
    if mxk128 and not mx:
        raise RuntimeError(f"{_K31PF_MXK128_ENV}: the K = 128 UMMA form is MXFP4-only (fail closed)")
    if mdiet and not (mxk128 and sfw):
        raise RuntimeError(f"{_K31PF_MDIET_ENV}: the descriptor form needs the K = 128 SFW build (fail closed)")
    if mr3 and not mdiet:
        raise RuntimeError(f"{_K31PF_MR3_ENV}: the ring-block MMA loop needs the MDIET build (fail closed)")
    if mcv and not mr3:
        raise RuntimeError(f"{_K31PF_MCV_ENV}: the converged MMA warp needs the MR3 build (fail closed)")
    if ldp and not (ring3 and mr3 and bf16r):
        raise RuntimeError(f"{_K31PF_LDP_ENV}: the math-warp TMEM prefetch needs the RING3 + MR3 + BF16R build (fail closed)")
    if ldpl and not ldp:
        raise RuntimeError(f"{_K31PF_LDPL_ENV}: LDP-LEAN specializes the LDP loop, needs the LDP build (fail closed)")
    if w3 and not mdiet:
        raise RuntimeError(f"{_K31PF_W3_ENV}: the one-barrier MMA path needs the MDIET build (fail closed)")
    if sel2f and not sel2t:
        raise RuntimeError(f"{_K31PF_SEL2F_ENV}: the count fold lives in the SEL2T tie path (fail closed)")
    if sel2w and not sel2t:
        raise RuntimeError(f"{_K31PF_SEL2W_ENV}: the warp tie lists live in the SEL2T tie path (fail closed)")
    if sel2p and not bf16r:
        raise RuntimeError(f"{_K31PF_SEL2P_ENV}: the 32-bit key staging needs the BF16R score form (fail closed)")
    k64 = k64 and not mx
    if bf16r and not mx:
        raise RuntimeError(f"{_K31PF_BF16R_ENV}: the BF16 head reduction is MXFP4-only (fail closed)")
    if (k64 or mx) and torch.cuda.get_device_capability() < (10, 7):
        word = _K31PF_MX_ENV if mx else _K31PF_K64_ENV
        raise RuntimeError(f"{word}: needs sm_107f (VR200), got {torch.cuda.get_device_capability()}")
    # Any build other than his (the K64 / MX words or another source file) gets its own module name.
    variant = ((4,) if mx else ()) + ((16,) if bf16r else ()) + ((64,) if k64 else ()) + ((75,) if lstore else ()) + ((76,) if sel2t else ()) + ((77,) if sfw else ()) + ((78,) if ring3 else ()) + ((79,) if mxk128 else ()) + ((80,) if mdiet else ()) + ((81,) if sel2h else ()) + ((82,) if taur4 else ()) + ((84,) if tsplit else ()) + ((85,) if mr3 else ()) + ((86,) if w3 else ()) + ((87,) if sel2f else ()) + ((88,) if taunv else ()) + ((89,) if sel2w else ()) + ((90,) if sel2p else ()) + ((91,) if mcv else ()) + ((92,) if ldp else ()) + ((93,) if rsplit else ()) + ((97,) if ldpl else ()) + (() if cuh_path is None else (zlib.crc32(cuh_path.encode()) % 100000,))
    # K31PF_FSTK_K64 v2: the K = 64 descriptor bit is documented for sm_107f only, so the K64 module is built for sm_107f
    # explicitly (his JIT target on cc 10.7 is sm_100f when FlashInfer's CUTLASS lacks sm_107); every other build keeps his target.
    # K31PF_FSTK_MXK128: the K = 128 mxf4 K field is documented for sm_107f, so that module is built for sm_107f the same way.
    with override_jit_cuda_arch(10, 7, "f") if (k64 or mxk128) else contextlib.nullcontext():
        return load_jit(
            "dsa_fused_indexer_topk",
            int(dg_legacy),
            int(serving),
            *variant,
            cuda_files=[cuh_path or "dsa/fused_indexer_topk.cuh"],
            cuda_wrappers=[
                ("score", "fstk::FusedIndexerTopK::score"),
                ("select", "fstk::FusedIndexerTopK::select"),
                ("select2", "fstk::FusedIndexerTopK::select2"),
                ("repair_prep", "fstk::FusedIndexerTopK::repair_prep"),
            ] + ([("tau_select", "fstk::FusedIndexerTopK::tau_select")] if tsplit else []),
            # DeepGEMM's own JIT flags; no fast-math, the bitwise contract depends on it.
            extra_cuda_cflags=[
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "--compiler-options=-fconcepts",
                "--ptxas-options=--register-usage-level=10",
                f"-DFSTK_DG_LEGACY={int(dg_legacy)}",
                f"-DFSTK_SERVING={int(serving)}",
                f"-DFSTK_SERVING_LAYOUT={DEFAULT_LAYOUT}",
            ] + (["-DFSTK_K64=1"] if k64 else []) + (["-DFSTK_MX=1"] if mx else []) + (["-DFSTK_BF16R=1"] if bf16r else [])
              + (["-DFSTK_LSTORE=1"] if lstore else []) + (["-DFSTK_SEL2T=1"] if sel2t else []) + (["-DFSTK_SFW=1"] if sfw else []) + (["-DFSTK_RING3=1"] if ring3 else [])
              + (["-DFSTK_MX_K128=1"] if mxk128 else []) + (["-DFSTK_MDIET=1"] if mdiet else []) + (["-DFSTK_SEL2H=1"] if sel2h else []) + (["-DFSTK_TAUR4=1"] if taur4 else []) + (["-DFSTK_TSPLIT=1"] if tsplit else []) + (["-DFSTK_MR3=1"] if mr3 else []) + (["-DFSTK_W3=1"] if w3 else []) + (["-DFSTK_SEL2F=1"] if sel2f else []) + (["-DFSTK_TAUNV=1"] if taunv else []) + (["-DFSTK_SEL2W=1"] if sel2w else []) + (["-DFSTK_SEL2P=1"] if sel2p else []) + (["-DFSTK_MCV=1"] if mcv else []) + (["-DFSTK_LDP=1"] if ldp else []) + (["-DFSTK_RSPLIT=1"] if rsplit else []) + (["-DFSTK_LDPL=1"] if ldpl else []),
            extra_include_paths=[dg_root],
            extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
        )


def _empty(device, dtype=torch.float32):
    return torch.empty(0, device=device, dtype=dtype)


def lpt_order(ks: torch.Tensor, ke: torch.Tensor, num_kv: int, layout: int = DEFAULT_LAYOUT) -> torch.Tensor:
    """q-blocks by descending KV span (the kernel deals them out snake-wise)."""
    block_q, split_kv = LAYOUTS[layout]
    t = ks.shape[0]
    nb = (t + block_q - 1) // block_q
    pad = nb * block_q - t
    s = ks.clamp(max=num_kv).to(torch.int64)
    e = ke.clamp(max=num_kv).to(torch.int64)
    if pad:
        s = torch.cat([s, s[-1:].expand(pad)])
        e = torch.cat([e, e[-1:].expand(pad)])
    s = s.view(nb, block_q).amin(1) // 4 * 4
    e = e.view(nb, block_q).amax(1)
    span = (e - s + split_kv - 1) // split_kv
    return torch.argsort(span, descending=True, stable=True).to(torch.int32)


def score(
    q_fp8: torch.Tensor,
    kv_fp8: torch.Tensor,
    kv_scale: torch.Tensor,
    weights: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    *,
    mode: int,
    order: Optional[torch.Tensor] = None,
    logits: Optional[torch.Tensor] = None,
    tau: Optional[torch.Tensor] = None,
    cand_key: Optional[torch.Tensor] = None,
    cand_count: Optional[torch.Tensor] = None,
    tau_out: Optional[torch.Tensor] = None,
    lengths: Optional[torch.Tensor] = None,
    row_map: Optional[torch.Tensor] = None,
    num_rows: Optional[torch.Tensor] = None,
    stats: Optional[torch.Tensor] = None,
    topk: int = 0,
    rank: int = 0,
    keep_all: int = 0,
    ks_div: int = 1,
    reuse_kv: bool = False,
    layout: int = DEFAULT_LAYOUT,
    alu_heads: int = 0,
    num_ctas: Optional[int] = None,
    cuh_path: Optional[str] = None,
    serving: bool = False,
    k64: Optional[bool] = None,
    q_sf: Optional[torch.Tensor] = None,
    mx: Optional[bool] = None,
    bf16r: Optional[bool] = None,
    lstore: Optional[bool] = None,
    sel2t: bool = False,
    sfw: Optional[bool] = None,
    ring3: Optional[bool] = None,
    mxk128: Optional[bool] = None,
    mdiet: Optional[bool] = None,
    sel2h: bool = False,
    taur4: Optional[bool] = None,
    tsplit: Optional[bool] = None,
    mr3: Optional[bool] = None,
    w3: Optional[bool] = None,
    sel2f: bool = False,
    taunv: Optional[bool] = None,
    sel2w: bool = False,
    sel2p: bool = False,
    mcv: Optional[bool] = None,
    ldp: Optional[bool] = None,
    tlo_out: Optional[torch.Tensor] = None,
    rsplit: Optional[bool] = None,
    ldpl: Optional[bool] = None,
) -> None:
    """One score pass. ``mx`` None: the K31PF_FSTK_MX word; MX passes q_sf (int32 [T, 32]) and int32 kv scale words.
    ``bf16r`` None: the K31PF_FSTK_BF16R word (MX only). ``lstore`` None: the K31PF_FSTK_LSTORE word."""
    dev = q_fp8.device
    if num_ctas is None:
        num_ctas = _num_sms(dev)
    i32 = _empty(dev, torch.int32)
    mx = K31PF_MX if mx is None else mx
    bf16r = K31PF_BF16R if bf16r is None else bf16r
    lstore = K31PF_LSTORE if lstore is None else lstore
    sfw = K31PF_SFW if sfw is None else sfw
    ring3 = K31PF_RING3 if ring3 is None else ring3
    mxk128 = K31PF_MXK128 if mxk128 is None else mxk128
    mdiet = K31PF_MDIET if mdiet is None else mdiet
    taur4 = K31PF_TAUR4 if taur4 is None else taur4
    tsplit = K31PF_TSPLIT if tsplit is None else tsplit
    mr3 = K31PF_MR3 if mr3 is None else mr3
    w3 = K31PF_W3 if w3 is None else w3
    sel2f = sel2f and sel2t
    sel2w = sel2w and sel2t
    taunv = K31PF_TAUNV if taunv is None else taunv
    mcv = K31PF_MCV if mcv is None else mcv
    ldp = K31PF_LDP if ldp is None else ldp
    rsplit = K31PF_RSPLIT if rsplit is None else rsplit
    ldpl = K31PF_LDPL if ldpl is None else ldpl
    tau_split = tsplit and mode == MODE_TAU
    if tau_split:
        # K31PF_FSTK_TSPLIT: cand_key is the key dump (int64, at least rows * 512, contiguous; a temporary when None).
        if tau_out is None or lengths is None:
            raise RuntimeError(f"{_K31PF_TSPLIT_ENV}: the tau pass needs tau_out and lengths (fail closed)")
        n_dump = tau_out.shape[0] * _TSPLIT_DUMP_I64
        if cand_key is None:
            cand_key = torch.empty(n_dump, device=dev, dtype=torch.int64)
        if cand_key.dtype != torch.int64 or not cand_key.is_contiguous() or cand_key.numel() < n_dump:
            raise RuntimeError(f"{_K31PF_TSPLIT_ENV}: the key dump must be contiguous int64 of at least {n_dump} (fail closed)")
        cand_key = cand_key.reshape(-1)
    mod = _jit_module(cuh_path, serving, K31PF_K64 if k64 is None else k64, mx, bf16r, lstore, sel2t, sfw, ring3, mxk128, mdiet, sel2h, taur4, tsplit, mr3,
                      w3, sel2f, taunv, sel2w, sel2p, mcv, ldp, rsplit=rsplit, ldpl=ldpl)
    mod.score(
        q_fp8,
        kv_fp8,
        kv_scale,
        weights,
        ks,
        ke,
        order if order is not None else i32,
        logits if logits is not None else _empty(dev),
        tau if tau is not None else _empty(dev),
        cand_key if cand_key is not None else _empty(dev, torch.int64),
        cand_count if cand_count is not None else i32,
        tau_out if tau_out is not None else _empty(dev),
        lengths if lengths is not None else i32,
        row_map if row_map is not None else i32,
        num_rows if num_rows is not None else i32,
        stats if stats is not None else _empty(dev, torch.int64),
        q_sf if q_sf is not None else i32,
        topk,
        rank,
        keep_all,
        ks_div,
        mode,
        int(reuse_kv),
        layout,
        alu_heads,
        num_ctas,
    )
    if tau_split:  # the split select reads the dump after the tau pass, same stream (both launches PDL off)
        mod.tau_select(cand_key[:n_dump].view(torch.int32), lengths, tau_out, rank, topk, keep_all,
                       tlo_out if tlo_out is not None else _empty(dev, torch.int32))


@cache_once
def _num_sms_cached(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def _num_sms(dev: torch.device) -> int:
    return _num_sms_cached(dev.index if dev.index is not None else torch.cuda.current_device())


class _Carver:
    """Hands out 256-byte aligned views of one byte workspace (no allocation per call)."""

    def __init__(self, ws: Optional[torch.Tensor]):
        self.ws, self.off = ws, 0

    def take(self, shape, dtype, device) -> torch.Tensor:
        if self.ws is None:
            return torch.empty(shape, device=device, dtype=dtype)
        n = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        start = (self.off + 255) // 256 * 256
        if start + n > self.ws.numel():
            raise ValueError(f"fused indexer top-k: workspace of {self.ws.numel()} B is too small")
        self.off = start + n
        return self.ws[start : start + n].view(dtype).view(shape)


def _sub_cap(cand_cap: int) -> int:
    return cand_cap // SUB_LISTS


def scratch_bytes_per_row(num_kv: int, sample_stride: int = 16, cand_cap: int = 16384) -> int:
    """Device scratch of fused_indexer_topk per query row: candidates, threshold, counts, and
    the compact copy of a row for the device-side repair."""
    del num_kv, sample_stride
    # + the K31PF_FSTK_TLO ladder + the K31PF_FSTK_RSPLIT row map (2 int32)
    return 8 * cand_cap + 4 * SUB_LISTS + 4 + 4 + (32 * 128 + 4 * 32 + 3 * 4) + 4 * TLO_WORDS + 8


def workspace_fixed_bytes(num_kv: int, sample_stride: int = 16) -> int:
    """Workspace bytes of a call that do not scale with its rows (sample keys, alignment)."""
    num_samples = (num_kv + sample_stride - 1) // sample_stride
    return num_samples * (128 + 4) + 16 + 16 * 256 + 2 * 256 + 16  # + K31PF_FSTK_RSPLIT's two carves


# K3.1 prefill-k K-3 per-call line (PFKG283.29): calls 1-3 and every power of two, per process, naming every FSTK word in effect
# for that call (after the select2 / sel2t / bf16r gating), so a path proof sees each word ride a real call. Host-only print.
_K31PF_FSTK_CALLS = 0


def _k31pf_fstk_call_line(rows: int, num_kv: int, serving: bool, sample_stride: int, rank: int, words) -> None:
    global _K31PF_FSTK_CALLS
    _K31PF_FSTK_CALLS += 1
    n = _K31PF_FSTK_CALLS
    if n > 3 and n & (n - 1):
        return
    on = ",".join(name for name, val in words if val)
    print(f"K31PF_FSTK_CALL pid={os.getpid()} calls={n} rows={rows} num_kv={num_kv} serving={int(bool(serving))} "
          f"tau={sample_stride}/{rank} words={on or '-'}", file=sys.stderr, flush=True)


class FusedTopKResult(NamedTuple):
    out: torch.Tensor  # [rows, topk] int32 physical KV slots, -1 padded
    num_repaired: torch.Tensor  # [1] int32: rows rescored on the device with tau = -inf
    repaired_rows: torch.Tensor  # [rows] int32, first num_repaired valid
    tau: torch.Tensor
    cand_count: torch.Tensor


def fused_indexer_topk(
    q_fp8: torch.Tensor,
    kv_fp8: torch.Tensor,
    kv_scale: torch.Tensor,
    weights: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    lengths: torch.Tensor,
    row_to_batch: torch.Tensor,
    page_table: torch.Tensor,
    page_size: int,
    topk: int,
    *,
    sample_stride: Optional[int] = None,
    rank: Optional[int] = None,
    cand_cap: int = 16384,
    keep_all: Optional[int] = None,
    lpt: bool = False,
    out: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
    stats: Optional[torch.Tensor] = None,
    cuh_path: Optional[str] = None,
    serving: bool = False,
    select2: Optional[bool] = None,
    k64: Optional[bool] = None,
    q_sf: Optional[torch.Tensor] = None,
    mx: Optional[bool] = None,
    bf16r: Optional[bool] = None,
    lstore: Optional[bool] = None,
    sel2t: Optional[bool] = None,
    sfw: Optional[bool] = None,
    ring3: Optional[bool] = None,
    mxk128: Optional[bool] = None,
    mdiet: Optional[bool] = None,
    sel2h: Optional[bool] = None,
    taur4: Optional[bool] = None,
    tsplit: Optional[bool] = None,
    mr3: Optional[bool] = None,
    w3: Optional[bool] = None,
    sel2f: Optional[bool] = None,
    taunv: Optional[bool] = None,
    sel2w: Optional[bool] = None,
    sel2p: Optional[bool] = None,
    mcv: Optional[bool] = None,
    ldp: Optional[bool] = None,
    tlo: Optional[bool] = None,
    rsplit: Optional[bool] = None,
    ldpl: Optional[bool] = None,
) -> FusedTopKResult:
    """Exact top-k of every packed row, written to ``out``; no host sync.

    ``workspace`` (uint8, at least ``rows * scratch_bytes_per_row + workspace_fixed_bytes``)
    holds every scratch buffer, so a call allocates nothing large. ``stats``: optional
    [NUM_STATS] int64 device counters. ``lpt``: visit q-blocks longest span first (else in
    order; the kernel deals them out snake-wise either way). ``sample_stride`` / ``rank`` None: the
    K31PF_FSTK_TAU word, else 16 / 192. ``select2`` None: the K31PF_FSTK_SEL2 word. ``k64`` None: the
    K31PF_FSTK_K64 word (dense K = 64 UMMAs in the score passes). ``mx`` None: the K31PF_FSTK_MX word; MX operands are q_fp8 =
    packed q int8 [T, 32, 64] with ``q_sf`` int32 [T, 32], kv_fp8 = packed keys [N, 64] with 4-byte UE8M0 scale words [N].
    ``bf16r`` None: the K31PF_FSTK_BF16R word (BF16 head reduction, MX only). ``lstore`` None: the K31PF_FSTK_LSTORE word
    (lean main-pass survivor store; same outputs). ``sel2t`` None: the K31PF_FSTK_SEL2T word (select2 tie path; same outputs;
    applies only when select2 runs). ``sel2h`` None: the K31PF_FSTK_SEL2H word (select2 round form; same outputs; applies only
    when select2 runs). ``taur4`` None: the K31PF_FSTK_TAUR4 word (tau select form; same tau). ``tsplit`` None: the
    K31PF_FSTK_TSPLIT word (split tau select; same tau). ``sel2f`` None: the K31PF_FSTK_SEL2F word (select2 count fold; same
    outputs; applies only when select2 runs with sel2t). ``taunv`` None: the K31PF_FSTK_TAUNV word (no-vote tau keep; same tau). ``sel2w``
    None: the K31PF_FSTK_SEL2W word (select2 warp tie lists; same outputs; applies only when select2 runs with sel2t). ``sel2p``
    None: the K31PF_FSTK_SEL2P word (select2 32-bit key staging; same outputs; applies only when select2 runs with bf16r)."""
    tau_sr = K31PF_TAU if K31PF_TAU is not None else (16, 192)
    sample_stride = tau_sr[0] if sample_stride is None else sample_stride
    rank = tau_sr[1] if rank is None else rank
    select2 = K31PF_SEL2 if select2 is None else select2
    k64 = K31PF_K64 if k64 is None else k64
    mx = K31PF_MX if mx is None else mx
    bf16r = K31PF_BF16R if bf16r is None else bf16r
    lstore = K31PF_LSTORE if lstore is None else lstore
    sel2t = (K31PF_SEL2T if sel2t is None else sel2t) and select2
    sel2h = (K31PF_SEL2H if sel2h is None else sel2h) and select2
    taur4 = K31PF_TAUR4 if taur4 is None else taur4
    tsplit = K31PF_TSPLIT if tsplit is None else tsplit
    sfw = K31PF_SFW if sfw is None else sfw
    ring3 = K31PF_RING3 if ring3 is None else ring3
    mxk128 = K31PF_MXK128 if mxk128 is None else mxk128
    mdiet = K31PF_MDIET if mdiet is None else mdiet
    mr3 = K31PF_MR3 if mr3 is None else mr3
    w3 = K31PF_W3 if w3 is None else w3
    sel2f = (K31PF_SEL2F if sel2f is None else sel2f) and select2 and sel2t
    taunv = K31PF_TAUNV if taunv is None else taunv
    sel2w = (K31PF_SEL2W if sel2w is None else sel2w) and select2 and sel2t
    sel2p = (K31PF_SEL2P if sel2p is None else sel2p) and select2 and bf16r
    mcv = K31PF_MCV if mcv is None else mcv
    ldp = K31PF_LDP if ldp is None else ldp
    tlo = K31PF_TLO if tlo is None else tlo
    rsplit = K31PF_RSPLIT if rsplit is None else rsplit
    ldpl = K31PF_LDPL if ldpl is None else ldpl
    kv_scale = _check_operands(q_fp8, q_sf, kv_fp8, kv_scale, mx, bf16r)
    dev = q_fp8.device
    if lstore:
        _lstore_engaged(dev)
    if sel2t:
        _sel2t_engaged(dev)
    if sel2h:
        _sel2h_engaged(dev)
    if taur4:
        _taur4_engaged(dev)
    if tsplit:
        _tsplit_engaged(dev)
    if sfw:
        if not mx:
            raise RuntimeError(f"{_K31PF_SFW_ENV}: the SF KV pipeline change is MXFP4-only, called with mx=False (fail closed)")
        _sfw_engaged(dev)
    if ring3:
        if not (mx and sfw):
            raise RuntimeError(f"{_K31PF_RING3_ENV}: the ring-block math loop needs mx and sfw, called with mx={mx} sfw={sfw} (fail closed)")
        _ring3_engaged(dev)
    if mxk128:
        if not mx:
            raise RuntimeError(f"{_K31PF_MXK128_ENV}: the K = 128 UMMA form is MXFP4-only, called with mx=False (fail closed)")
        _mxk128_engaged(dev)
    if mdiet:
        if not (mxk128 and sfw):
            raise RuntimeError(f"{_K31PF_MDIET_ENV}: the descriptor form needs mxk128 and sfw, called with mxk128={mxk128} sfw={sfw} (fail closed)")
        _mdiet_engaged(dev)
    if mr3:
        if not mdiet:
            raise RuntimeError(f"{_K31PF_MR3_ENV}: the ring-block MMA loop needs mdiet, called with mdiet={mdiet} (fail closed)")
        _mr3_engaged(dev)
    if w3:
        if not mdiet:
            raise RuntimeError(f"{_K31PF_W3_ENV}: the one-barrier MMA path needs mdiet, called with mdiet={mdiet} (fail closed)")
        _w3_engaged(dev)
    if sel2f:
        _sel2f_engaged(dev)
    if taunv:
        _taunv_engaged(dev)
    if sel2w:
        _sel2w_engaged(dev)
    if sel2p:
        _sel2p_engaged(dev)
    if mcv:
        if not mr3:
            raise RuntimeError(f"{_K31PF_MCV_ENV}: the converged MMA warp needs mr3, called with mr3={mr3} (fail closed)")
        _mcv_engaged(dev)
    if ldp:
        if not (ring3 and mr3 and bf16r):
            raise RuntimeError(f"{_K31PF_LDP_ENV}: the math-warp TMEM prefetch needs ring3, mr3 and bf16r, called with "
                               f"ring3={ring3} mr3={mr3} bf16r={bf16r} (fail closed)")
        _ldp_engaged(dev)
    if ldpl:
        if not ldp:
            raise RuntimeError(f"{_K31PF_LDPL_ENV}: LDP-LEAN specializes the LDP loop, called with ldp={ldp} (fail closed)")
        _ldpl_engaged(dev)
    if tlo:
        if not tsplit:
            raise RuntimeError(f"{_K31PF_TLO_ENV}: the repair ladder is written by the split tau select, called with tsplit={tsplit} "
                               "(fail closed)")
        _tlo_engaged(dev)
    if rsplit:
        _rsplit_engaged(dev)
    _k31pf_fstk_call_line(q_fp8.shape[0], kv_fp8.shape[0], serving, sample_stride, rank, (
        ("K64", k64), ("MX", mx), ("BF16R", bf16r), ("LSTORE", lstore), ("SEL2", select2), ("SEL2T", sel2t), ("SEL2H", sel2h),
        ("TAUR4", taur4), ("TSPLIT", tsplit), ("SFW", sfw), ("RING3", ring3), ("MXK128", mxk128), ("MDIET", mdiet), ("MR3", mr3),
        ("W3", w3), ("SEL2F", sel2f), ("TAUNV", taunv), ("SEL2W", sel2w), ("SEL2P", sel2p), ("MCV", mcv), ("LDP", ldp), ("TLO", tlo), ("RSPLIT", rsplit), ("LDPL", ldpl)))
    ws = _Carver(workspace)
    rows = q_fp8.shape[0]
    num_kv = kv_fp8.shape[0]
    sub_cap = _sub_cap(cand_cap)
    # Rows this short keep every score: at most keep_all / SUB_LISTS per sub-list.
    keep_all = cand_cap // 2 if keep_all is None else keep_all
    jit = _jit_module(cuh_path, serving, k64, mx, bf16r, lstore, sel2t, sfw, ring3, mxk128, mdiet, sel2h, taur4, tsplit, mr3, w3,
                      sel2f, taunv, sel2w, sel2p, mcv, ldp, rsplit=rsplit, ldpl=ldpl)
    common = dict(layout=DEFAULT_LAYOUT, cuh_path=cuh_path, serving=serving, stats=stats, topk=topk, k64=k64, mx=mx, bf16r=bf16r,
                  lstore=lstore, sel2t=sel2t, sfw=sfw, ring3=ring3, mxk128=mxk128, mdiet=mdiet, sel2h=sel2h, taur4=taur4,
                  tsplit=tsplit, mr3=mr3, w3=w3, sel2f=sel2f, taunv=taunv, sel2w=sel2w, sel2p=sel2p, mcv=mcv, ldp=ldp, rsplit=rsplit, ldpl=ldpl)
    i32, i64 = _empty(dev, torch.int32), _empty(dev, torch.int64)
    st = stats if stats is not None else i64
    sms = _num_sms(dev)

    # Sample keys: every sample_stride-th flattened position; a row's window [ks, ke)
    # holds the samples [ceil(ks / s), ceil(ke / s)) (the kernel divides).
    n_s = (num_kv + sample_stride - 1) // sample_stride
    kv_s = ws.take((n_s, kv_fp8.shape[1]), kv_fp8.dtype, dev)
    kv_s.copy_(kv_fp8[::sample_stride])
    sc_s = ws.take((n_s,), kv_scale.dtype, dev)
    sc_s.copy_(kv_scale[::sample_stride])
    sample_order = order = None
    if lpt:
        sks = (ks + sample_stride - 1) // sample_stride
        sample_order = lpt_order(sks, (ke + sample_stride - 1) // sample_stride, n_s)
        order = lpt_order(ks, ke, num_kv)
    tau = ws.take((rows,), torch.float32, dev)
    # K31PF_FSTK_TSPLIT: the tau pass's key dump is the first rows * 4 KiB of the candidate buffer (carved here, in the same order as
    # without the word); the filter pass overwrites it after the split select has read it (same stream, PDL off).
    cand_key = ws.take((rows, SUB_LISTS, sub_cap), torch.int64, dev) if tsplit else None
    # K31PF_FSTK_TLO: the repair ladder [rows, 12] int32, written by the split tau select, read by repair_prep.
    tlo_buf = ws.take((rows, TLO_WORDS), torch.int32, dev) if tlo else None
    score(
        q_fp8, kv_s, sc_s, weights, ks, ke, mode=MODE_TAU, order=sample_order, tau_out=tau, q_sf=q_sf,
        lengths=lengths, rank=rank, keep_all=keep_all, ks_div=sample_stride, cand_key=cand_key, tlo_out=tlo_buf, **common,
    )

    # Select keys: (order-preserving score bits << 32) | ~window column, one sub-list per warp.
    if cand_key is None:
        cand_key = ws.take((rows, SUB_LISTS, sub_cap), torch.int64, dev)
    counts = ws.take((rows * SUB_LISTS + 1,), torch.int32, dev)
    counts.zero_()
    cand_count = counts[: rows * SUB_LISTS].view(rows, SUB_LISTS)
    num_repair = counts[rows * SUB_LISTS:]
    score(
        q_fp8, kv_fp8, kv_scale, weights, ks, ke, mode=MODE_FILTER, order=order,
        tau=tau, cand_key=cand_key, cand_count=cand_count, q_sf=q_sf, **common,
    )
    # The select kernel writes rows of exactly topk entries.
    dst = out if out is not None and out.is_contiguous() else None
    if dst is None:
        dst = torch.empty(rows, topk, device=dev, dtype=torch.int32)
    repair_rows = ws.take((rows,), torch.int32, dev)
    if select2:
        jit.select2(cand_key, cand_count, lengths, row_to_batch, page_table, dst, repair_rows, num_repair, st,
                    page_size, 0)
    else:
        jit.select(cand_key, cand_count, lengths, row_to_batch, page_table, dst,
                   repair_rows, num_repair, i32, i32, st, page_size, sms, SELECT_KEYS)

    # Device-side repair of the listed rows (overflowed, or tau too high): rescored by the
    # compacting filter and selected again; three launches that do nothing when the list is empty.
    q_c = ws.take((rows, 32, q_fp8.shape[2]), q_fp8.dtype, dev)  # FP8 [rows, 32, 128]; MX packed [rows, 32, 64]
    q_sf_c = ws.take((rows, 32), torch.int32, dev) if mx else i32
    w_c = ws.take((rows, 32), torch.float32, dev)
    ks_c = ws.take((rows,), torch.int32, dev)
    ke_c = ws.take((rows,), torch.int32, dev)
    tau_c = ws.take((rows,), torch.float32, dev)
    # K31PF_FSTK_RSPLIT: out rows + key column bases [2 * rows] and {n S, n, S, 0} (prep2 writes both); the compacting filter writes
    # regions 0 .. n S - 1 of the candidate buffers (consumed by the main select already) and the repair select merges them.
    rmap = ws.take((2 * rows,), torch.int32, dev) if rsplit else i32
    seg_info = ws.take((4,), torch.int32, dev) if rsplit else i32
    jit.repair_prep(repair_rows, num_repair, q_fp8, weights, ks, ke, q_c, w_c, ks_c, ke_c, tau, tau_c,
                    cand_count, st, q_sf if mx else i32, q_sf_c, sub_cap, 4 * sms, tlo_buf if tlo_buf is not None else i32, topk,
                    rmap, seg_info)
    score(
        q_c, kv_fp8, kv_scale, w_c, ks_c, ke_c, mode=MODE_FILTER_COMPACT, tau=tau_c, q_sf=q_sf_c if mx else None,
        cand_key=cand_key, cand_count=cand_count, row_map=rmap if rsplit else repair_rows,
        num_rows=seg_info[:1] if rsplit else num_repair, **common,
    )
    jit.select(cand_key, cand_count, lengths, row_to_batch, page_table, dst,
               i32, i32, repair_rows, seg_info[1:] if rsplit else num_repair, st, page_size, 4 * sms, SELECT_REPAIR_KEYS)
    if out is None:
        out = dst
    elif dst is not out:
        out.copy_(dst)
    return FusedTopKResult(out, num_repair, repair_rows, tau, cand_count)


def bf16r_reference_logits(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end, clean_logits=False, max_seqlen_k=0):
    """The sampled serving check's reference under K31PF_FSTK_BF16R: DeepGEMM's MXFP4 logits with BF16 weights and BF16 logits
    (the reduction the word runs), returned as FP32. q: the MXFP4 query (.q4 int8 [T, H, 64], .sf int32 [T, H]); kv: (packed keys
    int8 [N, 64], 4-byte UE8M0 scale words [N]); weights [T, H] or [T, H, 1], any float dtype (rounded to BF16 here, RN)."""
    import deep_gemm

    k4, ksf = kv
    if ksf.dtype != torch.int32 and ksf.element_size() == 4:
        ksf = ksf.view(torch.int32)
    w = weights.reshape(weights.shape[0], -1).to(torch.bfloat16)
    out = deep_gemm.fp8_fp4_mqa_logits_legacy((q.q4, q.sf), (k4, ksf.reshape(-1)), w, cu_seq_len_k_start, cu_seq_len_k_end,
                                              clean_logits, max_seqlen_k, torch.bfloat16)
    # Keep DeepGEMM's aligned row stride: out.float() of this sliced view is contiguous (row stride = num_kv), which the v2 top-k
    # refuses unless num_kv % 4 == 0 (_topk_transform_v2_packed asserts a 16-byte aligned score stride).
    f = torch.empty((out.shape[0], max(out.stride(0), out.shape[1])), dtype=torch.float32, device=out.device)[:, : out.shape[1]]
    f.copy_(out)
    return f


class DeviceStatsReader:
    """Reads the [NUM_STATS] device counters without a host sync: a snapshot is copied to
    pinned memory behind an event and read once the event has completed."""

    def __init__(self, device: torch.device):
        self.stats = torch.zeros(NUM_STATS, device=device, dtype=torch.int64)
        self._host = torch.zeros(NUM_STATS, dtype=torch.int64, pin_memory=True)
        self._event: Optional[torch.cuda.Event] = None
        self.last: Optional[list] = None

    def poll(self) -> Optional[list]:
        """The newest completed snapshot (and starts the next one)."""
        if self._event is not None and self._event.query():
            self.last = self._host.tolist()
            self._event = None
        if self._event is None:
            self._host.copy_(self.stats, non_blocking=True)
            self._event = torch.cuda.Event()
            self._event.record()
        return self.last


class FusedTopKStats:
    """Process-wide counters of the serving path, logged every ``log_interval`` calls. Host
    counters are exact; the device counters (repaired rows, compactions) come from the newest
    completed snapshot, so they may trail by one interval."""

    _DEVICE_KEYS = ("dev_calls", "repair_rows", "max_repair", "compactions", "unrepaired", "repair_calls")

    def __init__(self, log_interval: int, check_interval: int):
        self.log_interval = log_interval
        self.check_interval = check_interval
        self.total = dict(calls=0, rows=0, long_rows=0, chunks=0, budget_mb=0, gated_calls=0, gated_rows=0,
                          check_rows=0, check_differ=0, check_tie_explained=0, check_tie_checked=0)
        self.window = dict(self.total)
        self.events = 0
        self.device: Optional[DeviceStatsReader] = None

    def device_stats(self, device: torch.device) -> torch.Tensor:
        if self.device is None:
            self.device = DeviceStatsReader(device)
        return self.device.stats

    def _tick(self) -> None:
        self.events += 1
        if self.log_interval and self.events % self.log_interval == 0:
            snap = self.device.poll() if self.device is not None else None
            dev = dict(zip(self._DEVICE_KEYS, snap)) if snap is not None else {}
            logger.info("FSTK window %s total %s device %s", self.window, self.total, dev)
            self.window = {k: 0 for k in self.window}

    def record(self, *, rows: int, long_rows: int, chunks: int = 1, budget: int = 0) -> bool:
        """Counts one call; True when this call should also run the stock-path check."""
        for d in (self.total, self.window):
            d["calls"] += 1
            d["rows"] += rows
            d["long_rows"] += long_rows
            d["chunks"] += chunks
            d["budget_mb"] = budget >> 20
        self._tick()
        return bool(self.check_interval) and self.total["calls"] % self.check_interval == 0

    def record_gated(self, rows: int) -> None:
        """A call left to the unfused path because its rows are too short to pay."""
        for d in (self.total, self.window):
            d["gated_calls"] += 1
            d["gated_rows"] += rows
        self._tick()

    def record_check(self, *, rows: int, differ: int, tie_explained: int, tie_checked: int) -> None:
        for d in (self.total, self.window):
            d["check_rows"] += rows
            d["check_differ"] += differ
            d["check_tie_explained"] += tie_explained
            d["check_tie_checked"] += tie_checked
        logger.info("FSTK check rows=%d differ=%d tie_explained=%d/%d", rows, differ, tie_explained, tie_checked)
