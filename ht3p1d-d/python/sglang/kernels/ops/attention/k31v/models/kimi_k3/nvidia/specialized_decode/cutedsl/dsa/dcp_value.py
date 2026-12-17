# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ported from wzhao18/vllm eafa84b50 vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/dcp_value.py
# Modified by NVIDIA (wattn WATTNR319.2 apply_b2s_v01, 12-09-2026, K3.1 internal): SGLANG_K31_DCPV_B2 (Form B2 consumer: per-row-block
# ready-counter acquires instead of the PDL wait while the MLA core runs; default 0: no code).
# Modified by NVIDIA (wattn WATTNR320.1 apply_lse1_v01, 12-09-2026, K3.1 internal rig): SGLANG_K31_DCPV_B2 LSE1 (each LSE read once:
# the EPI8 send decision takes the LSEW reader's read through a shared slot; B2 builds only).
# Modified by NVIDIA (wattn P7b, 12-01-2026, K3.1 internal): import root 'vllm.' renamed 'sglang.kernels.ops.attention.k31v.'; code otherwise unchanged.
# Modified by NVIDIA (wattn dcpe, 12-02-2026, K3.1 internal): SGLANG_K31_DCPV_EARLY=1 adds merge_rows_early (per row-chunk merge start
# above 256 rows); default 0 runs the code above unchanged.
# Modified by NVIDIA (wattn dcpq, 12-02-2026, K3.1 internal): SGLANG_K31_DCPV_PREMATH (bits 1 / 2) adds merge_rows_pre /
# merge_rows_early_pre (gate sigmoids and source weights computed before the last value lands); default 0 runs the code above unchanged.
# Modified by NVIDIA (wattn dcpw, 12-02-2026, K3.1 internal): SGLANG_K31_DCPV_EPI8=1 stages each projected unit on 8 epilogue warps (TMEM
# columns 64-127 on warps TC_EPI + 4..); default 0 runs the served epilogue block unchanged.
# Modified by NVIDIA (wattn dcpx, 12-02-2026, K3.1 internal): SGLANG_K31_DCPV_EPI8=2 = EPI8 with each epilogue thread's 64 TMEM columns
# in one tcgen05.ld 32x32b.x64 and one tcgen05.wait::ld (EPI8=1 keeps its two x32 loads); 0 / 1 run the code above unchanged.
# Modified by NVIDIA (wattn dcpl, 12-02-2026, K3.1 internal): SGLANG_K31_DCPV_PACKZ=1 clears the tcgen05 epilogue's negative BF16 zeros
# with one add.rn.bf16x2 of (+0, +0) instead of the 6-op integer test; bench probe bits KNOBS 16384 / 32768; default 0 runs the code
# above unchanged.
# Modified by NVIDIA (wattn dcpb, 12-02-2026, K3.1 internal): SGLANG_K31_DCPV_SPLIT (1 balanced, 2 at most 64 rows) sets the rows of
# the "proj" tcgen05 units (A TMA box, expect-tx bytes, push length, LSE stores); default 0 runs the code above unchanged.
# Modified by NVIDIA (wattn dcpy, 12-02-2026, K3.1 internal): TC_SPLIT_PLANT unit plant (default 0: dead code).
# Modified by NVIDIA (wattn dcpd, 12-02-2026, K3.1 internal rig probe): SGLANG_K31_DCPV_DEEP, a deeper "proj" TMA ring (default 0: served code).
# Modified by NVIDIA (wattn dcpu, 12-02-2026, K3.1 internal): DEEP only for <= 64-row units while a CTA projects <= TC_DEEP_MAXU units; TC_DEEP_PLANT unit plant (default 0: dead code).
# Modified by NVIDIA (wattn dcplw, 12-02-2026, K3.1 internal): SGLANG_K31_DCPV_LSEW (LSE stores on idle warps); LSEW_PLANT unit plant (default 0: dead code).
# Modified by NVIDIA (wattn dcpgw, 12-02-2026, K3.1 internal): SGLANG_K31_DCPV_GATEW (merge gate sigmoids staged in shared memory by idle warps); GATEW_PLANT unit plant (default 0: dead code).
# Modified by NVIDIA (wattn dcpgwr, 12-02-2026, K3.1 internal): SGLANG_K31_DCPV_GATEW_MINN (GATEW only at 2+ row chunks a merging thread by default).
"""DcpValue of the K3.1 DSA layers under decode context parallelism (DCP = TP, rank d
owns head block d; each rank's KV cache holds 1 / DCP of every context): re-arms the
q mailbox, pushes this rank's partial rows (BF16 latent rows, or "proj": BF16 value
rows through W_UV) and LSE of the gathered heads to their owner's Lamport mailbox
(peer stores; a source with nothing to merge sends only its LSE); the owner
LSE-merges its H heads over the DCP sources, then W_UV and the gate (padding from the
global lengths). The mailboxes are the model's DSA DcpBox (mla.dcp) and, for "proj"
rows, a DcpMailbox beside it (r1.DsaBox)."""

import math
import os
import sys
from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import torch.distributed._symmetric_memory as symm_mem
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass.cute.runtime import make_fake_stream

from sglang.kernels.ops.attention.k31v.models.kimi_k3.nvidia.k31_spin_guard import spin_start, spin_tick

from ...symm import peer_rendezvous
from ..common import tensormap
from ..common.host import fake
from ..common.policy import batch_table
from ..common.primitives import (
    alloc,
    asm,
    at,
    bf16x2,
    bits_float,
    div_rn,
    float_bits,
    launch,
    load_volatile,
    load_words,
    mma_into,
    no_neg_zero,
    pack_pair,
    prefetch_l2,
    published,
    sigmoid,
    store_relaxed,
    store_shared_words,
    store_words,
    unpack_bf16,
    warp_sum,
    zeros,
)
from .sparse_mla import (
    SDESC_SW128,
    fence_mbar_init,
    globaltimer,
    ld_shared_u32,
    mbar_arrive,
    mbar_arrive_tx,
    mbar_init,
    mbar_wait,
    st_global_u64,
    tc_commit,
    tc_fence_after,
    tc_fence_before,
)

# Bench probe (benchmarks/kernels/k31_vr/bench_dattn_dcpv.py): the address of a
# [CTAs, 16] u64 globaltimer buffer the "proj" tcgen05 DcpValue stamps its phases
# into when compiled while it is nonzero (0, the default: no stamping code).
STAMP_ADDR = 0
STAMP_SLOTS = 32
# Bench probe (KNOBS 4096): this rank's view of a [2] u32 symmetric counter per
# rank (BAR_PEERS[r] = rank r's counter, BAR_OWN this rank's, BAR_DONE a local
# [2] u32): every CTA
# adds 1 to each rank's counter after its pushes drained, then the merge waits
# for all ranks' CTAs (the merge over resident data).
BAR_PEERS = (0, 0, 0, 0)
BAR_OWN = 0
BAR_DONE = 0
# Bench probe ablation bits (0, the default: production code): 1 no projection
# (no TMA loads or MMAs; stale value rows pushed), 2 no push and no merge,
# 4 no merge, 8 merge without value polls, 16 merge without LSE polls,
# 32 every LSE read as 0, 128 (+256) a 64 (256) ns sleep between polls,
# 8192 every unit's LSEs pushed after the CTA's value pushes completed instead of
# before the projection (unit probe: LSEs land late; outputs unchanged),
# 16384 the tcgen05 epilogue packs with the bare cvt.rn.bf16x2 (negative zeros kept:
# wrong only for them), 32768 it stages each FP32 value's high 16 bits (no conversion:
# wrong values; the floor of the pack's cost). Timing probes only.
KNOBS = 0
# SGLANG_K31_DCPV_EARLY=1 (default 0): a merging thread that holds two or more row
# chunks (above 256 rows on 8 merge CTAs a head) merges each chunk as soon as every
# lane of its warp holds that chunk, instead of after all of its chunks landed
# (merge_rows_early). Same arithmetic per chunk, so the same output bits.
MERGE_EARLY = os.environ.get("SGLANG_K31_DCPV_EARLY", "0") == "1"
# Unit plant only (never served, no env word): 1 = merge_rows_early votes on chunk 0's
# readiness for every chunk (a later chunk merges before its inputs landed).
MERGE_EARLY_PLANT = 0
# SGLANG_K31_DCPV_PREMATH (default 0; bits): 1 = a merging thread computes its rows'
# gate sigmoids right after its first loads, before the first poll check; 2 = it
# computes a row chunk's source weights (exp2(lse - max) times the IEEE reciprocal
# of their sum) in the poll loop as soon as all of the chunk's LSEs are in (they
# are pushed before the projection), before the next reload, and at the merge only
# if still missing. Same arithmetic, so the same output bits; only the work after
# the last value lands shrinks (merge_rows_pre / merge_rows_early_pre).
MERGE_PRE = int(os.environ.get("SGLANG_K31_DCPV_PREMATH", "0") or "0")
# Unit plant only (never served, no env word): 1 = the weights of every live chunk
# are taken right after the first loads without checking that its LSEs are in.
MERGE_PRE_PLANT = 0
# SGLANG_K31_DCPV_EPI8=1 (default 0): the "proj" tcgen05 epilogue runs on 8 warps
# instead of 4: warps TC_EPI.. TC_EPI + 3 stage TMEM columns 0-63 of their rows and
# warps TC_EPI + 4.. TC_EPI + 7 (the same lane quadrants, warp % 4) columns 64-127, so
# each epilogue thread does half the TMEM loads and BF16 packs; the same bytes are
# staged and pushed by the same thread (tid 32 TC_EPI), so the same output bits.
EPI8 = os.environ.get("SGLANG_K31_DCPV_EPI8", "0") in ("1", "2")
# SGLANG_K31_DCPV_EPI8=2: EPI8 whose epilogue threads load their 64 TMEM columns with one
# tcgen05.ld 32x32b.x64 and one tcgen05.wait::ld instead of two x32 loads, each with its own
# wait (the same registers, packs and stores, so the same bytes; one TMEM load round trip
# fewer a unit).
EPI8_V2 = os.environ.get("SGLANG_K31_DCPV_EPI8", "0") == "2"
# Unit plants only (never served, no env word): 1 = each half stages its two
# 32-column blocks swapped (a wrong column map); 2 = the staging barrier keeps the
# 4-warp count (bar.sync 1, 128) with 8 warps arriving.
EPI8_PLANT = 0
# SGLANG_K31_DCPV_PACKZ=1 (default 0): the "proj" tcgen05 epilogue clears negative BF16
# zeros (the mailbox sentinel's high half) with one add.rn.bf16x2 of (+0, +0) on each
# packed word instead of pack_pair's 6-op integer test: under round-to-nearest
# -0 + +0 = +0 and x + 0 = x for every other non-NaN x, so the same bits wherever the
# values are not NaN (NaN payloads may differ; the unit checks every BF16 pattern).
EPI_PACKZ = os.environ.get("SGLANG_K31_DCPV_PACKZ", "0") == "1"
# SGLANG_K31_DCPV_LSEW=1 (default 0): the "proj" tcgen05 kernel stores every unit's LSEs from the 4 warps after the
# epilogue's (EPI8: TC_EPI + 8.. TC_EPI + 11; else TC_EPI + 4.. TC_EPI + 7; thread = row), idle until the merge, instead of
# from the epilogue warps before their first unit, so the epilogue starts unit 0 as soon as its accumulator is full. The same
# values reach the same words with the same st.relaxed; every issuing thread has executed the kernel's griddepcontrol.wait
# before its loads and stores and reaches the same CTA barrier before the merge.
LSEW = os.environ.get("SGLANG_K31_DCPV_LSEW", "0") == "1"
# Unit plant only (never served, no env word): 1 = the LSE warps raise every live LSE they store by the rank (rank 0
# unchanged): wrong merge weights, liveness unchanged.
LSEW_PLANT = 0
# SGLANG_K31_DCPV_GATEW (default 0) with SGLANG_K31_DCPV_PREMATH on the "proj" tcgen05 path: the merge's gate sigmoids (the same
# sigmoid(g, False) of the same BF16 gate words, FP32) are computed during the projection by warps idle there and staged in shared
# memory, [N][2][512] x 16 B (N row chunks a merging thread; half h = its sigmoids 4 h .. 4 h + 3); the merge reads its 8 values a row
# chunk with two ld.shared.v4 instead of loading the gate and computing them after the PDL trigger. 1: warps 2-3 and the 4 warps after
# the epilogue's (after their LSE stores under LSEW), 192 producer threads; 2: warps 2-3 only (64). The CTA barrier before the merge
# (bar.sync 0, all 512 threads) orders the stores before the loads; the region is written once a launch, by generic stores only, and
# shares no byte with the TMA ring, the staging buffers or the mbarriers. Compiled only where the region fits the 227 KB opt-in with
# the ring depth already chosen (never at the cost of a stage) and N >= GATEW_MINN (below), else the merge loads and computes
# as before.
GATEW = int(os.environ.get("SGLANG_K31_DCPV_GATEW", "0") or "0")
# Unit plant only (never served, no env word): 1 = the producers stage the last row chunk's sigmoids from the gate row of r ^ 1 (a
# wrong row; the merge's row map is unchanged).
GATEW_PLANT = 0
# SGLANG_K31_DCPV_GATEW_MINN (default 2): GATEW compiles only where a merging thread has at least this many row chunks (N =
# ceil(merge tiles / 2): 1 at <= 256 rows, 2 above). At N = 1 the merge's sigmoid math hides behind its loads and word 1 measured
# +0.15..+0.16 us a call (wattn dcpgw / dcpgw3, 152 rows), so there the merge loads and computes as before. 1 = stage at every size.
GATEW_MINN = int(os.environ.get("SGLANG_K31_DCPV_GATEW_MINN", "2") or "2")
# SGLANG_K31_DCPV_SPLIT (default 0: 128-row units, ceil(B / 128) a gathered head): the rows of a "proj" tcgen05 unit. 1: balanced,
# q ceil(ceil(B / 128) / q) row chunks a gathered head (q = CTAs / gathered heads when that divides, so every CTA projects the same
# number of units) of ceil8(B / chunks) rows; 2: ceil(B / 64) chunks (at most 64 rows). The A TMA box is the unit's rows and each
# ring stage expects that many A bytes; the MMA stays M = 128, so TMEM lanes past the unit's rows hold stale A rows: they are
# neither pushed (push length = the unit's live rows) nor used for an LSE store (that row's own unit stores it).
TC_SPLIT = int(os.environ.get("SGLANG_K31_DCPV_SPLIT", "0") or "0")
# Unit plant only (dcpy; default 0): 1 leaves the A TMA box origin at the served 128-row stride while the rest uses the unit rows.
TC_SPLIT_PLANT = 0
# SGLANG_K31_DCPV_DEEP (default 0: the served 4-stage ring): n = up to n "proj" TMA ring stages for units of at most 64 rows
# (SGLANG_K31_DCPV_SPLIT=2) while a CTA projects at most TC_DEEP_MAXU (3) units, as many as fit the 227 KB opt-in SMEM with the
# scales and two staging buffers of the unit's rows; every other shape compiles the served ring (wattn dcpd / dcpg: 6 stages saved
# 0.26-0.55 us a call at 2-3 units a CTA and cost +0.5..+0.8 us at 4). Stages are 24 KB: the A box (<= 8 KB) at the stage base and
# the B box at +8 KB, so the M = 128 MMA's dead A rows 64-127 read the stage's own B bytes, which land under the same full barrier
# (their TMEM lanes are never sent).
# TC_DEEP_PB (probe only): stages whose B box loads before the PDL wait (served: all 4). TC_DEEP_MAXU: the units-a-CTA cap (probes
# raise it to force the depth at 4 units). TC_DEEP_PLANT (unit plant only; default 0: dead code): 1 points the MMA's B descriptor at
# the served +16 KB offset while the TMA writes the B box at +8 KB.
TC_DEEP = int(os.environ.get("SGLANG_K31_DCPV_DEEP", "0") or "0")
TC_DEEP_PB = 4  # served: every one of the TC_STAGES (4) stages (TC_STAGES is defined below)
TC_DEEP_MAXU = 3
TC_DEEP_PLANT = 0
# SGLANG_K31_DCPV_PFPEER=1 (default 0: no code; wattn apply_pfpeer_v01.py): thread 0 of every "proj" tcgen05 CTA L2-prefetches the
# value push's peer pointer table (args[5], 32 B) before the PDL wait (a hint, no ordering effect; kit/dcold9: +0.06 / +0.15 us of a
# cold call recovered at 128 / 256 rows). Prints 'K31 DCPV PFPEER compile batch=<rows>' once per compile while on.
PFPEER = os.environ.get("SGLANG_K31_DCPV_PFPEER", "0") == "1"
# SGLANG_K31_DCPV_PFAM=1 (default 0: no code; wattn apply_pfam_v01.py): thread 0 of every "proj" tcgen05 CTA prefetches the A map
# (am) descriptor before the PDL wait (a hint, no ordering effect; kit/dcold4: -0.03 / -0.07 us a cold call at 128 / 256 rows).
# Prints 'K31 DCPV PFAM compile batch=<rows>' once per compile while on.
PFAM = os.environ.get("SGLANG_K31_DCPV_PFAM", "0") == "1"
# SGLANG_K31_DCPV_B2 (wattn WATTNR318.1; default 0: no code; values 1, 2): Form B2 (wcore interface v0.1 + wattn review R1-R3). The
# "proj" tcgen05 kernel takes one more runtime argument (args[14], before the stream): ready, the device address of the MLA core's
# 'mine' counter set (u32 per 64-row block m, B2_STRIDE words apart; the core red.release.gpu adds 1 per correction warp and item,
# target T_m = 8 min(64, rows - 64 m)). ready == 0: the served griddepcontrol.wait. ready != 0 (armed): no wait at entry; thread 0
# acquires its first unit's block (block 0 without a unit) before the TMEM sync, the TMA thread acquires each later unit's block
# before its A box (fence.proxy.async.global after every acquire), every LSE reader acquires the unit's block itself, and every
# CTA executes griddepcontrol.wait at its end (R1: the grid completes only after the core). Requires the served form: "proj"
# tcgen05, SPLIT 2 with 64-row units, EPI8, LSEW, KNOBS & 8194 == 0. 2 = 1 with GATEW staging before the LSEW stores.
B2 = int(os.environ.get("SGLANG_K31_DCPV_B2", "0") or "0")
assert B2 in (0, 1, 2), f"SGLANG_K31_DCPV_B2 must be 0, 1 or 2, got {B2}"
# u32 words between two blocks' counters (wcore v0.1: 1, one 64 B row of 16 counters a set; 32 = one 128 B line a counter)
B2_STRIDE = int(os.environ.get("SGLANG_K31_DCPV_B2_STRIDE", "1") or "1")
# Unit plants only (never served, no env word; set the module global before compile): 1 = target T_m + 8 (never reached: the
# guarded poll must trap, no output), 2 = armed with no poll and no wait (reads the core output unordered: must differ on poisoned
# buffers / skewed cores).
B2_PLANT = 0
B2_SMID_SLOT = STAMP_SLOTS - 1  # stamp slot (STAMP_ADDR set) for %smid of the CTA at entry (past the unit marks 2 + 2 j, 3 + 2 j)

LSE_SENT = 0xFFFFFFFF  # a NaN pattern the merge never sends
# The LSE of an empty or invalid source: finite, so the merge never forms inf - inf.
EMPTY_LSE = -3.0e38
Q_SENT = 0xFFFFFFFF  # four FP8 0xFF bytes: never written (satfinite, canonical NaN)
PAIR_SENT = 0x80000000  # BF16 pair (+0, -0); sent pairs have no negative zero
# "proj": every source applies W_UV of each gathered head to its own partial row before
# the exchange (the merge is linear in the rows: sum_s w_s O_s W = sum_s w_s (O_s W)),
# so the owners receive BF16 [H, 128] value rows instead of [H, 512] latents: 4x fewer
# NVLink bytes, for a replicated W_UV (all DCP * H heads) per layer.
PROJECTED = "proj"
# Latent rows a "proj" projecting CTA stages per pipelined step (at most; DCP8
# GB300 DcpValue at 320 rows: 16 -> 64.7 us, 32 -> 55.7, 64 -> 54.6, but 64 loses
# 1-2 us at 80-160 rows).
PROJ_ROWS = 32
# "proj" above TC_ROWS rows (every DSA "proj" batch: DSA_PARTIALS serves "proj" from
# 17 rows): the projection on tcgen05 (kind::f16, BF16 in, FP32
# accumulation; the legacy mma.sync path runs at a quarter of its rate): units of
# (gathered head, 128 rows) [128 x 512] x [512 x 128] spread over every CTA, K in
# 64-element blocks through a TMA ring (A: the latent rows, B: the head's W_UV).
TC_ROWS = 16
TC_STAGES = 4
TC_STAGE = 2 * 128 * 128  # A + B: [128 x 64] BF16 each, SW128
# A unit's BF16 value rows [128 x 128], staged for its one bulk push (two buffers:
# a unit's push is in flight while the next one's epilogue writes).
TC_OUT = 128 * 128 * 2
# Its epilogue warps (warp % 4 = TMEM lane quadrant), clear of the TMA and MMA
# issuers (warps 0 and 1), which run ahead into the next unit.
TC_EPI = 4
# kind::f16: FP32 D, BF16 A and B (K-major), N = 128, M = 128
TC_IDESC = (1 << 4) | (1 << 7) | (1 << 10) | ((128 >> 3) << 17) | ((128 >> 4) << 24)


def projects_on_tc(batch):
    """Whether a DSA "proj" DcpValue of ``batch`` rows projects on tcgen05 itself
    (dcp_stage then passes the gathered W_UV, not the bmm's value rows). At 17-32
    rows too: the preprojected path's stock W_UV bmm is a separate dependent kernel
    (cuBLAS, 4.6 us on the DCP16 B4 critical path) and the tcgen05 grid has one
    128-row unit per gathered head from 1 to 128 rows."""
    return batch > TC_ROWS


@asm()
def _tma3d(dst, tmap, bar, c0, c1, c2):
    code = (
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx"
        "::bytes [$0], [$1, {$3, $4, $5}], [$2];"
    )
    return code, "r,l,r,r,r,r,~{memory}", (
        Uint32(dst), Int64(tmap), Uint32(bar), Int32(c0), Int32(c1), Int32(c2))


@asm()
def _mma_f16(d, a, b, idesc, acc):
    code = (
        "{ .reg .pred p; setp.ne.b32 p, $4, 0; "
        "tcgen05.mma.cta_group::1.kind::f16 [$0], $1, $2, $3, p; }"
    )
    return code, "r,l,l,r,r,~{memory}", (
        Uint32(d), Uint64(a), Uint64(b), Uint32(idesc), Uint32(acc))


@asm()
def _tmem_alloc256(dst):
    code = (
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], 256; "
        "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
    )
    return code, "r,~{memory}", (Uint32(dst),)


@asm()
def _tmem_free256(taddr):
    return ("tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, 256;", "r,~{memory}",
            (Uint32(taddr),))


@asm()
def _bulk_push(dst, src, nbytes):
    """One bulk copy of ``nbytes`` from shared memory to (peer) global memory."""
    return ("cp.async.bulk.global.shared::cta.bulk_group [$0], [$1], $2; "
            "cp.async.bulk.commit_group;", "l,r,r,~{memory}",
            (Int64(dst), Uint32(src), Uint32(nbytes)))


@asm()
def _bulk_read_wait1():
    return "cp.async.bulk.wait_group.read 1;", "~{memory}", ()


@asm()
def _bulk_wait0():
    return "cp.async.bulk.wait_group 0;", "~{memory}", ()


@asm()
def _nanosleep64():
    return "nanosleep.u32 64;", "~{memory}", ()


@asm()
def _nanosleep256():
    return "nanosleep.u32 256;", "~{memory}", ()


@asm()
def _red_max_u64(ptr, value):
    return "red.relaxed.gpu.global.max.u64 [$0], $1;", "l,l,~{memory}", (ptr, value)


@asm()
def _bar_arrive_sys(ptr):
    return "red.release.sys.global.add.u32 [$0], 1;", "l,~{memory}", (ptr,)


@asm()
def _ld_acquire_sys(ptr):
    return "ld.acquire.sys.global.u32 $0, [$1];", "=r,l,~{memory}", (ptr,), (Uint32,)


@asm()
def _atom_add_gpu(ptr):
    return "atom.relaxed.gpu.global.add.u32 $0, [$1], 1;", "=r,l,~{memory}", (ptr,), (
        Uint32,)


@asm()
def _store_u32(ptr, value):
    return "st.relaxed.gpu.global.u32 [$0], $1;", "l,r,~{memory}", (ptr, value)


@asm()
def _ld_acquire_gpu(ptr):
    return "ld.acquire.gpu.global.u32 $0, [$1];", "=r,l,~{memory}", (ptr,), (Uint32,)


@asm()
def _st_relaxed_cta_shared(addr, value):
    """SGLANG_K31_DCPV_B2 LSE1: one u32 to shared memory, relaxed at CTA scope (slot init and the LSEW reader's slot store)."""
    return "st.relaxed.cta.shared.b32 [$0], $1;", "r,r,~{memory}", (Uint32(addr), Uint32(value))


@asm()
def _ld_relaxed_cta_shared(addr):
    """SGLANG_K31_DCPV_B2 LSE1: one u32 from shared memory, relaxed at CTA scope (the epilogue's slot poll)."""
    return "ld.relaxed.cta.shared.b32 $0, [$1];", "=r,r,~{memory}", (Uint32(addr),), (Uint32,)


@asm()
def _fence_proxy_async_global():
    return "fence.proxy.async.global;", "~{memory}", ()


@asm()
def _smid_u32():
    return "mov.u32 $0, %smid;", "=r,~{memory}", (), (Uint32,)


@asm()
def _fence_sys():
    return "fence.acq_rel.sys;", "~{memory}", ()


@asm()
def _fence_async_shared():
    return "fence.proxy.async.shared::cta;", "~{memory}", ()


@asm()
def _epi_sync():
    """Barrier 1 over the 128 epilogue threads."""
    return "bar.sync 1, 128;", "~{memory}", ()


@asm()
def _epi_sync256():
    """Barrier 1 over the 256 EPI8 epilogue threads."""
    return "bar.sync 1, 256;", "~{memory}", ()


@asm(Uint32, pure=False)
def _warp_none(flag):
    """1 when ``flag`` is 0 in every lane of the warp (all 32 lanes must execute it
    converged: vote.sync with the full mask)."""
    code = (
        "{ .reg .pred p, q; setp.eq.u32 p, $1, 0; vote.sync.all.pred q, p, 0xffffffff; "
        "selp.u32 $0, 1, 0, q; }"
    )
    return code, "=r,r", (Uint32(flag),)


@asm()
def _st_shared4(addr, w0, w1, w2, w3):
    return "st.shared.v4.b32 [$0], {$1, $2, $3, $4};", "r,r,r,r,r,~{memory}", (
        Uint32(addr), Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3))


@asm()
def _ld_shared4f(addr):
    """Four FP32 words from shared memory (SGLANG_K31_DCPV_GATEW's staged sigmoids)."""
    return "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,r,~{memory}", (Uint32(addr),), (Float32,) * 4


@asm()
def _tmem_ld32(addr):
    regs = ",".join(f"${i}" for i in range(32))
    code = (f"tcgen05.ld.sync.aligned.32x32b.x32.b32 {{{regs}}}, [$32]; "
            "tcgen05.wait::ld.sync.aligned;")
    return code, ",".join(["=f"] * 32 + ["r", "~{memory}"]), (Uint32(addr),), (
        Float32,) * 32


@asm()
def _tmem_ld64(addr):
    """64 FP32 TMEM columns of this lane in one load and one wait (EPI8=2)."""
    regs = ",".join(f"${i}" for i in range(64))
    code = (f"tcgen05.ld.sync.aligned.32x32b.x64.b32 {{{regs}}}, [$64]; "
            "tcgen05.wait::ld.sync.aligned;")
    return code, ",".join(["=f"] * 64 + ["r", "~{memory}"]), (Uint32(addr),), (
        Float32,) * 64


@asm(Uint32, pure=True)
def _pack_epi(low, high, *, mode=1):
    """BF16x2 word of (low, high) for the tcgen05 epilogue: mode 1 (PACKZ) clears negative zeros
    with one add.rn.bf16x2 of (+0, +0); bench probes: 2 the bare conversion, 3 no conversion (each
    value's FP32 high 16 bits, one prmt)."""
    if mode == 1:
        code = "{ .reg .b32 w, z; cvt.rn.bf16x2.f32 w,$2,$1; mov.b32 z,0; add.rn.bf16x2 $0,w,z; }"
    elif mode == 2:
        code = "cvt.rn.bf16x2.f32 $0,$2,$1;"
    else:
        code = "{ .reg .b32 fl, fh; mov.b32 fl,$1; mov.b32 fh,$2; prmt.b32 $0,fl,fh,0x7632; }"
    return code, "=r,f,f", (Float32(low), Float32(high))
# Both formats are exact up to BF16 rounding (no lossy 8-bit partials).
FORMATS = ("bf16", PROJECTED)
# The default exchange per layer kind. K3.1 DSA: the one automatic policy
# (``DSA_PARTIALS``, also r1.AUTO_PARTIALS on FlashInfer sparse): "bf16" at 1-16 rows
# (the DSA sparse core pushes BF16 partials there; "proj" ties BF16 at few rows) and
# "proj" from 17 rows on, open-ended (r1.auto_partials: "proj" at every row of a q
# the core does not serve). "proj" numerics are what production already served (the
# C48-C256 recipes ran "proj", C1 / C8 "1-16:bf16,17-512:proj"). DCP8 GB300 attention layer (q5, slowest rank)
# measured "proj" from 160 rows (-6 to -7 us at 160, -17 to -19 at 320, a tie with
# BF16 at 5-80 rows, where its serial per-head projection costs what the 4x fewer
# NVLink bytes save). MLA ("proj" from 40 rows: -1 at 40, -2 to -3 at 60-80, -9 at
# 160, -17 to -23 at 320; +1 to +3.5 at 5-20 rows) starts at 65 rows for now: the
# step serves at most 64 rows today, so K3's served numerics stay those of the BF16
# exchange until a gsm8k run gates "proj" (then lower it to 40). The DcpBox allocates
# the "proj" mailbox and the layers gather W_UV only when a batch up to its cap uses
# "proj".
DSA_PARTIALS = "1-16:bf16,17-:proj"
PARTIALS_DEFAULT = {"mla": "1-64:bf16,65-320:proj", "dsa": DSA_PARTIALS}


def resolve_partials(spec, kind):
    """The DcpBox policy of a ``spec`` ("default": PARTIALS_DEFAULT of the layer
    ``kind``, "mla" or "dsa"; anything else as given)."""
    return PARTIALS_DEFAULT[kind] if spec in (None, "default") else spec


def partials_for(spec, batch):
    """The partials format of a ``batch`` of rows under the ``spec`` policy: a format
    ("bf16", "proj") or a batch table of formats."""
    if spec in FORMATS:
        return spec
    table = batch_table(spec)
    fmt = table.get(batch, "bf16")
    assert fmt in FORMATS, (spec, fmt)
    return fmt


class DcpMailbox:
    """One partials format's peer-store mailboxes: partial rows [2, DCP, CAP, H, 512]
    BF16 and LSE [2, DCP, CAP, H] FP32 ("proj": head-major value rows [2, DCP, H,
    CAP, 128] BF16, the 16 B chunks of row t XOR-permuted by t % 8, and LSE [2, DCP,
    H, CAP]), sentinel-filled, and their peers' addresses."""

    def __init__(self, group, device, size, cap, heads, fmt):
        assert fmt in FORMATS, fmt
        shape, empty = (2, size, cap, heads), symm_mem.empty
        if fmt == PROJECTED:  # head-major: a unit's rows are contiguous
            shape = (2, size, heads, cap)
        self.format = fmt
        width = 128 if fmt == PROJECTED else 512
        self.partial = empty((*shape, width), dtype=torch.bfloat16, device=device)
        self.lse = empty(shape, dtype=torch.float32, device=device)
        # Peer stores only: no multicast object.
        handles = [peer_rendezvous(t, group) for t in (self.partial, self.lse)]
        i64 = dict(dtype=torch.int64, device=device)
        self.peers = torch.tensor(handles[0].buffer_ptrs, **i64)
        self.lse_peers = torch.tensor(handles[1].buffer_ptrs, **i64)
        self.partial.view(torch.int32).fill_(PAIR_SENT - (1 << 32))
        self.lse.view(torch.int32).fill_(-1)


def gather_heads(w_uv, size, group):
    """Every rank's W_UV [H, 512, 128] (latent-contiguous) -> [DCP * H, 512, 128] in
    the same layout, gathered head block d = rank d's heads ("proj" sources project
    the rows of every gathered head). Collective: call on every rank of ``group``
    (``size`` ranks)."""
    heads = w_uv.transpose(1, 2).contiguous()  # [H, 128, 512]
    gathered = heads.new_empty((size * heads.shape[0], *heads.shape[1:]))
    torch.distributed.all_gather_into_tensor(gathered, heads, group=group)
    return gathered.transpose(1, 2)


class DcpValue:
    """The DCP tail of one MLA layer, one 512-thread CTA per (head, 16 requests).
    Every rank re-arms this parity's q mailbox (tokenspeed has read it) and pushes its
    local tokenspeed rows (+ LSE) to their head owner's Lamport mailbox; a row of an
    empty local shard (or an invalid LSE) sends only the LSE EMPTY_LSE, and the owner
    neither polls nor re-arms its partial. Warp r then LSE-weights request t0 + r of
    this head over the DCP sources (exp2(lse - max) / sum in FP32), the CTA merges the
    polled rows in FP32 (one BF16 rounding, re-arming what it read) into shared
    memory, and W_UV (BF16 MMA, FP32 accumulation) and the sigmoid gate follow as in
    MlaValue: warp w owns outputs 32 (w // 4) + 8 (w % 4) .. + 7. Rows are tokens,
    ``q`` per request. Above 64 rows a merging CTA owns every ``grid[1]``-th 16-row
    tile: at most one CTA per SM, so every CTA's pushes land while the merging CTAs
    poll.

    ``per_row``: the emptiness test reads ``lens`` per row (a sparse decode's valid
    counts of the local shard), else per request (the local lengths).

    ``partials`` "proj" (``w_uv``: the gathered [DCP * H, 512, 128] W_UV, see
    DcpBox.gather_heads): CTA (h, d < DCP) projects the local rows of gathered head
    d * H + h through its W_UV (steps of up to PROJ_ROWS rows staged in shared
    memory, the BF16 MMAs of the merge; the next step's latents and LSEs load while
    one projects) and pushes BF16 [rows, 128] value rows; CTA (h, DCP + m) merges
    request tiles m, m + M, .. of head h over the DCP sources (FP32, one BF16
    rounding: the merge is linear, sum_s w_s (O_s W) = (sum_s w_s O_s) W, so only
    the rounding points differ from the latent merge) and applies the gate.
    No CTA waits on a CTA that may not be dispatched: projecting CTAs wait on
    nothing but the sparse decode before them (griddepcontrol_wait); merging CTAs
    poll only values and LSEs the projecting CTAs of every rank push. Those have
    the lowest linear block indices, so the scheduler dispatches them before any
    merging CTA, and independently the grid is at most one CTA per SM, while
    everything else that can hold SMs during DcpValue (the PDL-overlapped sparse
    decode, the prefetch stream) finishes without waiting on it, and the next
    kernel only launches once every CTA here passed its PDL trigger, which the
    projecting CTAs reach after their projections. M fills the SMs left by the
    DCP * H projecting CTAs."""

    def __init__(
        self,
        heads,
        size,
        batch,
        sms=148,
        q=1,
        q_chunks=36,
        q_heads=0,
        lse_scale=1.0,
        per_row=False,
        partials="bf16",
        preprojected=False,
        rearm=True,
    ):
        """``rearm`` False: no reader polls this parity's q mailbox (the query of
        every gathered head is computed on each rank, dsa.local_query), so it is
        never re-armed. ``q_chunks``: 16 B chunks per q mailbox head row (36 FP8, 72 BF16);
        ``q_heads``: q mailbox rows per token (default DCP * H); ``lse_scale``: to
        base 2 (LOG2E for a natural-log LSE). ``preprojected`` ("proj" only): the
        W_UV argument holds the value rows [DCP * H, B, 128] BF16 a batched GEMM
        already projected (the stock W_UV bmm over the gathered heads), so the
        projecting CTAs only push them."""
        self.heads, self.size, self.batch = heads, size, batch
        self.stamp_addr = STAMP_ADDR
        self.bar_peers, self.bar_own, self.bar_done = BAR_PEERS, BAR_OWN, BAR_DONE
        self.knobs = KNOBS
        self.early, self.early_plant = MERGE_EARLY, MERGE_EARLY_PLANT
        self.pre, self.pre_plant = MERGE_PRE, MERGE_PRE_PLANT
        self.epi_groups, self.epi_plant = (2 if EPI8 else 1), EPI8_PLANT
        self.epi_v2 = int(EPI8 and EPI8_V2)
        self.lsew, self.lsew_plant = LSEW, LSEW_PLANT
        # SGLANG_K31_DCPV_B2: b2 is set to B2 below only where this instance can arm (tcgen05 SPLIT 2, 64-row units, <= 16 blocks)
        self.b2, self.b2_plant, self.b2_stride = 0, B2_PLANT, B2_STRIDE
        self.gatew, self.gatew_plant, self.gw_bytes = 0, 0, 0  # SGLANG_K31_DCPV_GATEW (set on the tcgen05 path where it fits)
        # tcgen05 epilogue pack: 0 served (pack_pair "latent"), 1 PACKZ, 2 / 3 the KNOBS 16384 / 32768 probes
        self.epi_pack = 3 if KNOBS & 32768 else 2 if KNOBS & 16384 else int(EPI_PACKZ)
        assert not (EPI8 and KNOBS & 8192), "EPI8 has no late-LSE probe"
        assert partials in FORMATS, partials
        self.q, self.per_row, self.partials = q, per_row, partials
        self.projected = partials == PROJECTED
        self.tc = False
        self.preprojected = preprojected and self.projected
        self.rearm_q = rearm
        # Rows with nothing to merge send only their LSE (neither polled nor
        # re-armed): "proj", and BF16 for a sparse decode's per-row counts. The MLA
        # BF16 layout (rarely empty: padded requests, short contexts) sends zeros
        # and polls every row, which keeps its merge loop branch-free.
        self.skip_empty = per_row or self.projected
        self.q_chunks, self.q_heads = q_chunks, q_heads or size * heads
        self.lse_scale = lse_scale
        # Push-only CTAs (z > 0) spread the NVLink stores over more SMs: up to one
        # wave, at least 4 16 B chunks per thread.
        self.tiles = tiles = (batch + 15) // 16
        if self.projected:
            # Rows each projecting step stages and pushes (16-row MMA blocks).
            self.prows = min(PROJ_ROWS, tiles * 16)
            # Above one step the projection runs on tcgen05 (TC_IDESC) in units of
            # (gathered head, 128 rows) over every CTA (grid <= SMs), which then
            # merge; no CTA waits before its units (see the class docstring).
            self.tc = not self.preprojected and per_row and projects_on_tc(batch)
            if self.tc:
                self.mtiles = -(-batch // 128)
                self.urows = 128
                self.grid = (heads, max(1, sms // heads), 1)
                self.tc_split = TC_SPLIT
                self.split_plant = TC_SPLIT_PLANT
                if self.tc_split:
                    cg, dh = heads * self.grid[1], size * heads
                    q = cg // dh if cg % dh == 0 and cg >= dh else 1
                    m = q * -(-self.mtiles // q) if self.tc_split == 1 else -(-batch // 64)
                    r = -(-(-(-batch // m)) // 8) * 8
                    # every unit holds a live row (t0 < B) and fits the M = 128 accumulator
                    assert r <= 128 and (m - 1) * r < batch, (batch, m, r)
                    self.mtiles, self.urows = m, r
                self.units = size * heads * self.mtiles
                # SGLANG_K31_DCPV_B2 LSE1 (wattn WATTNR320.1): an armable instance keeps one shared u32 per (local unit, unit row) for
                # the LSEW reader's LSE, which the EPI8 send decision reads instead of a second LSE read; reserved in the budgets below.
                self.b2_lse_cand = (4 * self.urows * -(-self.units // (self.grid[0] * self.grid[1]))
                                    if B2 and self.tc_split == 2 and self.urows == 64 and self.mtiles <= 16 else 0)
                assert self.b2_lse_cand <= 4 * 512, ("SGLANG_K31_DCPV_B2 LSE1: one init store a thread", self.b2_lse_cand)
                self.merge_tiles = -(-tiles // self.grid[1])
                self.deep, self.nstages, self.sstride, self.pre_b = False, TC_STAGES, TC_STAGE, TC_STAGES
                self.deep_plant = 0
                # units a CTA: CTA c projects units c, c + G, .. (G = the grid's CTAs)
                if TC_DEEP and self.urows <= 64 and -(-self.units // (self.grid[0] * self.grid[1])) <= TC_DEEP_MAXU:
                    ss = TC_STAGE // 2 + 8192  # B box + the A slot (<= 64 rows x 128 B)
                    sc = -(-64 * self.merge_tiles * size // 1024) * 1024  # scales, then the 1024-aligned ring
                    ns = min(TC_DEEP, (232448 - sc - 2 * 256 * self.urows - 192 - self.b2_lse_cand) // ss)  # 227 KB opt-in (VR200)
                    assert ns >= 2, (TC_DEEP, ns, self.urows)
                    self.deep, self.nstages, self.sstride, self.pre_b = True, ns, ss, min(TC_DEEP_PB, ns)
                    self.deep_plant = TC_DEEP_PLANT
                if GATEW and self.pre != 0:
                    # SGLANG_K31_DCPV_GATEW: N row chunks a merging thread x 512 threads x 32 B after the ring, the staging
                    # buffers and the mbarriers, inside the 227 KB opt-in (VR200) with the ring depth chosen above
                    gw = 16384 * -(-16 * self.merge_tiles * 16 // 512)
                    sc = -(-64 * self.merge_tiles * size // 1024) * 1024
                    ob = 256 * self.urows if self.deep else TC_OUT
                    if (sc + self.nstages * self.sstride + 2 * ob + (192 if self.deep else 128) + gw + self.b2_lse_cand <= 232448
                            and gw // 16384 >= GATEW_MINN):
                        self.gatew, self.gatew_plant, self.gw_bytes = GATEW, GATEW_PLANT, gw
                if B2 and self.tc_split == 2 and self.urows == 64 and self.mtiles <= 16:
                    # SGLANG_K31_DCPV_B2: an armable instance (one 64-row unit = one core row block); other row counts compile the
                    # served kernel (b2 stays 0). R-1: no q-mailbox re-arm while the core may still read it; N-1: stride 1.
                    assert EPI8 and self.lsew and self.knobs & 8194 == 0, (EPI8, self.lsew, self.knobs)
                    assert not self.rearm_q, "SGLANG_K31_DCPV_B2 needs rearm=False (review R-1)"
                    assert self.b2_plant in (0, 1, 2) and self.b2_stride == 1, (self.b2_plant, self.b2_stride)
                    self.b2 = B2
                return
            merge = min(tiles, max(1, (sms - size * heads) // heads))
            self.grid = (heads, size + merge, 1)
            # One CTA per SM at most (the progress argument above).
            assert heads * (size + merge) <= sms, (self.grid, sms)
            return
        if batch > 64:
            tiles = min(tiles, max(1, sms // heads))
        merge = heads * tiles
        chunks = batch * size * heads * 64
        pushers = min(max(1, sms // merge), -(-chunks // (merge * 512 * 4)))
        self.grid = (heads, tiles, pushers)

    @cute.jit
    def __call__(self, *args):
        if cutlass.const_expr(self.projected and self.tc):
            rows, w_uv = args[0], args[8]
            bf = cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16
            sw = cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B
            l2 = cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B
            # A: latent rows of one gathered head [128 rows x 64]; B: its W_UV
            # [128 outputs x 64] (latent-contiguous, gather_heads' layout)
            am = tensormap.encode_map(
                rows.iterator.toint(), bf, (512, self.q_heads, self.batch),
                (1024, self.q_heads * 1024), (64, 1, self.urows), sw, l2)
            bm = tensormap.encode_map(
                w_uv.iterator.toint(), bf, (512, 128, self.size * self.heads),
                (1024, 128 * 1024), (64, 128, 1), sw, l2)
            # The descriptors are grid-constant parameters (not tuple members, which
            # the kernel would copy to local memory, an invalid TMA source).
            self.kernel_tc(args[:-1], am, bm).launch(
                grid=self.grid, block=(512, 1, 1), stream=args[-1], use_pdl=True)
        else:
            kernel = self.kernel_projected if self.projected else self.kernel
            launch(kernel, args, self.grid, 512)

    @cute.jit
    def rearm(self, mailbox, me, threads):
        """Re-arm this parity's q mailbox (the sparse decode has read it): thread
        ``me`` of ``threads`` stores the sentinel into every threads-th 16 B chunk of
        the published rows."""
        H, D, B = self.heads, self.size, self.batch
        C, P = self.q_chunks, self.q_heads
        if cutlass.const_expr(self.rearm_q):
            for c in range(me, B * D * H * C, threads):  # 16 B q mailbox chunks
                row = c // (D * H * C) * P * C + c % (D * H * C)
                store_words(mailbox.iterator + row * 16, (Uint32(Q_SENT),) * 4)

    @cute.kernel
    def kernel(self, args):
        rows, rows_lse, lens, box, lbox, peers, lpeers, mailbox = args[0:8]
        w_uv, gate, totals, output, parity, rank = args[8:14]
        H, D, B, cap = self.heads, self.size, self.batch, box.shape[1]
        smem = cutlass.utils.SmemAllocator()
        latent = alloc(smem, BFloat16, (16, 544), 128)
        scales = alloc(smem, Float32, (16, D))
        tid, _, _ = cute.arch.thread_idx()
        head, tile, pusher = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        v = 32 * (warp // 4) + 8 * (warp % 4) + group
        # B fragments: 8 latent values per 32-wide chunk; A uses the same permutation.
        wb = [
            load_words(at(w_uv, head, 32 * c + 8 * quarter, v), count=4)
            for c in range(16)
        ]
        cute.arch.griddepcontrol_wait()
        threads = H * self.grid[1] * self.grid[2] * 512
        me = ((pusher * self.grid[1] + tile) * H + head) * 512 + tid
        for i in range(me, B * D * H * 64, threads):
            r, k = i // 64, i % 64  # r = b * D * H + global head
            b, gh = r // (D * H), r % (D * H)
            sent = self.sent_lse(rows_lse, lens, b, gh) > Float32(EMPTY_LSE)
            slot = ((parity * D + rank) * cap + b) * H + gh % H
            address = peers[gh // H] + (Int64(slot) * 512 + 8 * k) * 2
            if cutlass.const_expr(self.skip_empty):
                if sent:
                    words = load_words(at(rows, b, 0, gh, 8 * k), count=4, mutable=True)
                    store_relaxed(address, tuple(no_neg_zero(w) for w in words))
            else:  # zeros for an empty row: every row is polled
                words = (Uint32(0),) * 4
                if sent:
                    words = load_words(at(rows, b, 0, gh, 8 * k), count=4, mutable=True)
                store_relaxed(address, tuple(no_neg_zero(w) for w in words))
        for i in range(me, B * D * H, threads):
            b, gh = i // (D * H), i % (D * H)
            value = self.sent_lse(rows_lse, lens, b, gh)
            slot = ((parity * D + rank) * cap + b) * H + gh % H
            store_relaxed(lpeers[gh // H] + Int64(slot) * 4, (float_bits(value),))
        # The peer stores leave first; the local re-arm overlaps their flight.
        self.rearm(mailbox, me, threads)
        cute.arch.griddepcontrol_launch_dependents()
        if pusher == 0:
            if cutlass.const_expr(self.grid[1] == self.tiles):
                self.merge(args, latent, scales, wb, tid, tile)
            else:
                for t in range(tile, self.tiles, self.grid[1]):
                    self.merge(args, latent, scales, wb, tid, t)

    @cute.kernel
    def kernel_projected(self, args):
        """``partials`` "proj": the projecting CTAs (y < DCP) and the merging CTAs
        (y >= DCP). The projecting CTAs come first in launch order and never wait
        on another CTA (only griddepcontrol_wait on the sparse decode before them),
        so every rank's projections finish however many merging CTAs are
        resident; see the class docstring."""
        mailbox, w_uv = args[7], args[8]
        H, D, R = self.heads, self.size, self.prows
        merges: cutlass.Constexpr = self.grid[1] - D
        smem = cutlass.utils.SmemAllocator()
        latent = alloc(smem, BFloat16, (R, 544), 128)
        values = alloc(smem, BFloat16, (R, 136), 16)
        scales = alloc(smem, Float32, (16, D))
        tid, _, _ = cute.arch.thread_idx()
        head, y, _ = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        threads: cutlass.Constexpr = H * self.grid[1] * 512
        me = (y * H + head) * 512 + tid
        if y < D:
            gh = y * H + head
            if cutlass.const_expr(self.preprojected):
                cute.arch.griddepcontrol_wait()
                self.push_values(args, gh, tid)
            else:
                v = 32 * (warp // 4) + 8 * (warp % 4) + group
                wb = [
                    load_words(at(w_uv, gh, 32 * c + 8 * quarter, v), count=4)
                    for c in range(16)
                ]
                cute.arch.griddepcontrol_wait()
                # Software pipeline: step t + 1's latents and LSEs load while
                # step t projects and pushes.
                ahead = self.load_tile(args, gh, 0, tid)
                for t0 in range(0, self.batch, R):
                    ahead = self.project(args, latent, values, wb, gh, t0, tid, ahead)
            self.rearm(mailbox, me, threads)
            cute.arch.griddepcontrol_launch_dependents()
        else:
            cute.arch.griddepcontrol_wait()
            self.rearm(mailbox, me, threads)
            cute.arch.griddepcontrol_launch_dependents()
            for t in range(y - D, self.tiles, merges):
                self.merge_projected(args, scales, tid, t)

    @cute.kernel
    def kernel_tc(self, args, am: tensormap.GridMap, bm: tensormap.GridMap):
        """"proj" above PROJ_ROWS rows: CTA c = y H + head projects units c, c + G,
        .. (unit u: gathered head u % (DCP H), rows 128 (u // (DCP H)) ..) on
        tcgen05 and pushes each unit's value rows to the head's owner in one bulk
        copy (the rows are contiguous there, rows with nothing to merge carry the
        sentinel) and its LSEs, then merges tiles y, y + grid[1], .. of head
        ``head``. Warp 0 issues the TMA ring and warp 1 the MMAs into two TMEM
        accumulators, both running ahead of the epilogue warps TC_EPI.. TC_EPI + 3
        (thread = row), which stage a unit's BF16 rows in one of two buffers while
        the previous unit's push is in flight."""
        rows_lse, lens, box, _, peers, lpeers, mailbox = args[1:8]
        parity, rank = args[12], args[13]
        H, D, B = self.heads, self.size, self.batch
        G: cutlass.Constexpr = H * self.grid[1]
        DH: cutlass.Constexpr = D * H
        UR: cutlass.Constexpr = self.urows  # rows a unit (SGLANG_K31_DCPV_SPLIT; 128 served)
        TX: cutlass.Constexpr = TC_STAGE // 2 + 128 * self.urows  # bytes a ring stage receives: B box + A box (UR rows x 128 B)
        DP: cutlass.Constexpr = self.deep  # SGLANG_K31_DCPV_DEEP (False: the served ring)
        NS: cutlass.Constexpr = self.nstages  # ring stages (served TC_STAGES)
        SS: cutlass.Constexpr = self.sstride  # ring stage stride (served TC_STAGE; 24 KB for units of <= 64 rows)
        BO: cutlass.Constexpr = self.sstride - TC_STAGE // 2  # the B box's offset in a stage (served TC_STAGE // 2)
        BM: cutlass.Constexpr = TC_STAGE // 2 if self.deep_plant else self.sstride - TC_STAGE // 2  # the MMA's B offset (plant: served)
        PB: cutlass.Constexpr = self.pre_b  # stages whose B box loads before the PDL wait (served TC_STAGES)
        OB: cutlass.Constexpr = 256 * self.urows if self.deep else TC_OUT  # one value staging buffer (DEEP: the unit's rows)
        LB: cutlass.Constexpr = self.b2_lse_cand if self.b2 != 0 else 0  # SGLANG_K31_DCPV_B2 LSE1 slot bytes (0: no slots)
        cap = box.shape[2]
        smem = cutlass.utils.SmemAllocator()
        scales = alloc(smem, Float32, (16 * self.merge_tiles, D))
        ring = Uint32(smem.allocate_array(
            Uint8, NS * SS + 2 * OB + (192 if DP else 128) + self.gw_bytes + LB, byte_alignment=1024
        ).toint())
        outs = ring + Uint32(NS * SS)
        bars = outs + Uint32(2 * OB)  # full[st], empty[st]
        acc_full = bars + Uint32(16 * NS)  # [2]
        acc_free = acc_full + Uint32(16)  # [2]
        slot_addr = acc_free + Uint32(16)
        sgs = ring + Uint32(NS * SS + 2 * OB + (192 if DP else 128))  # SGLANG_K31_DCPV_GATEW's staged sigmoids (gw_bytes)
        if cutlass.const_expr(self.b2 != 0):
            lse_s = sgs + Uint32(self.gw_bytes)  # SGLANG_K31_DCPV_B2 LSE1: u32 [local unit][UR rows] after the staged sigmoids
        tid, _, _ = cute.arch.thread_idx()
        head, y, _ = cute.arch.block_idx()
        lane = tid % 32
        warp = cute.arch.make_warp_uniform(tid // 32)
        c = y * H + head
        if tid == 0:
            for st in cutlass.range_constexpr(NS):
                mbar_init(bars + Uint32(8 * st), Uint32(1))
                mbar_init(bars + Uint32(8 * (NS + st)), Uint32(1))
            for b in cutlass.range_constexpr(2):
                mbar_init(acc_full + Uint32(8 * b), Uint32(1))
                mbar_init(acc_free + Uint32(8 * b), Uint32(128 * self.epi_groups))
            fence_mbar_init()
        tm_a, tm_b = tensormap.map_address(am), tensormap.map_address(bm)
        self.mark(c, 0, tid)
        # W_UV does not depend on the predecessor: the first unit's B halves of the
        # first TC_STAGES stages load before the PDL wait (their A halves after).
        if cutlass.const_expr(self.knobs & 1 == 0):
            if tid == 0:
                if c < self.units:
                    for k in cutlass.range_constexpr(PB):
                        full = bars + Uint32(8 * k)
                        mbar_arrive_tx(full, Uint32(TX))
                        dst = ring + Uint32(SS * k + BO)
                        _tma3d(dst, tm_b, full, 64 * k, 0, c % DH)
        if cutlass.const_expr(PFAM):  # SGLANG_K31_DCPV_PFAM: prefetch the A map's descriptor before the PDL wait
            print(f"K31 DCPV PFAM compile batch={self.batch} pid={os.getpid()}", file=sys.stderr, flush=True)
            if tid == 0:
                tensormap.prefetch_map(tm_a)
        if cutlass.const_expr(PFPEER):  # SGLANG_K31_DCPV_PFPEER: L2-prefetch the peer pointer table before the PDL wait
            print(f"K31 DCPV PFPEER compile batch={self.batch} pid={os.getpid()}", file=sys.stderr, flush=True)
            if tid == 0:
                prefetch_l2(peers.iterator)
        # Allocate TMEM only once the predecessor grid is complete: under PDL its
        # CTAs may still be resident here and allocate TMEM after this CTA would.
        if cutlass.const_expr(self.b2 != 0):
            ready = args[14]  # SGLANG_K31_DCPV_B2: the core's 'mine' set, 0 = not armed
            if ready == Int64(0):
                cute.arch.griddepcontrol_wait()
        else:
            cute.arch.griddepcontrol_wait()
        if warp == 0:
            _tmem_alloc256(slot_addr)
        if cutlass.const_expr(self.b2 != 0):
            # Armed: thread 0 (also the TMA issuer) acquires its first unit's block; the sync below orders every thread behind it
            # (gate, lens, GATEW staging, mailbox pushes and re-arms). TMEM alloc stays early (interface edge E3).
            if tid == 0:
                if cutlass.const_expr(self.stamp_addr != 0):  # bench probe: %smid of this CTA (B2_SMID_SLOT)
                    st_global_u64(Int64(self.stamp_addr) + (Int64(c) * STAMP_SLOTS + Int64(B2_SMID_SLOT)) * 8,
                                  Uint64(_smid_u32()[0]))
                if ready != Int64(0):
                    m0 = Int32(0)
                    if c < self.units:
                        m0 = c // DH
                    self.b2_acquire(ready, m0)
        if cutlass.const_expr(self.b2 != 0):
            # SGLANG_K31_DCPV_B2 LSE1: every slot holds LSE_SENT (a NaN pattern sent_lse never returns) before the CTA sync below,
            # which orders these stores before every LSEW slot store and every epilogue slot poll
            if tid < LB // 4:
                _st_relaxed_cta_shared(lse_s + Uint32(4) * Uint32(tid), Uint32(LSE_SENT))
        tc_fence_before()
        cute.arch.sync_threads()
        tc_fence_after()
        taddr = ld_shared_u32(slot_addr)
        self.mark(c, 1, tid)
        if cutlass.const_expr(self.knobs & 1 == 0):
            if warp == 0:
                if lane == 0:
                    kc = Int32(0)
                    for u in range(c, self.units, G):
                        gh = u % DH
                        t0 = (u // DH) * UR
                        if cutlass.const_expr(self.split_plant == 1):
                            t0 = (u // DH) * 128  # unit plant: A box origin left at the served 128-row stride
                        if cutlass.const_expr(DP):  # SGLANG_K31_DCPV_DEEP: NS stages of SS bytes, B at BO; the first PB stages' B went before the wait
                            for k in cutlass.range_constexpr(8):
                                st = (kc + k) % NS
                                ph = ((kc + k) // NS) & 1
                                full = bars + Uint32(8) * Uint32(st)
                                dst = ring + Uint32(SS) * Uint32(st)
                                if kc + k >= PB:  # (else B issued before the wait)
                                    if kc + k >= NS:  # the slot's MMAs of NS blocks ago have read it
                                        mbar_wait(bars + Uint32(8) * Uint32(NS + st), ph ^ 1)
                                    mbar_arrive_tx(full, Uint32(TX))
                                    _tma3d(dst + Uint32(BO), tm_b, full, 64 * k, 0, gh)
                                if cutlass.const_expr(self.b2 != 0 and k == 0):
                                    if (ready != Int64(0)) & (kc > 0):  # SGLANG_K31_DCPV_B2: a later unit's block (the first: above)
                                        self.b2_acquire(ready, u // DH)
                                _tma3d(dst, tm_a, full, 64 * k, gh, t0)
                        else:
                            for k in cutlass.range_constexpr(8):
                                st = (kc + k) % TC_STAGES
                                ph = ((kc + k) // TC_STAGES) & 1
                                full = bars + Uint32(8) * Uint32(st)
                                dst = ring + Uint32(TC_STAGE) * Uint32(st)
                                if kc + k >= TC_STAGES:  # (else B issued before the wait)
                                    mbar_wait(
                                        bars + Uint32(8) * Uint32(TC_STAGES + st), ph ^ 1)
                                    mbar_arrive_tx(full, Uint32(TX))
                                    _tma3d(dst + Uint32(TC_STAGE // 2), tm_b, full, 64 * k,
                                           0, gh)
                                if cutlass.const_expr(self.b2 != 0 and k == 0):
                                    if (ready != Int64(0)) & (kc > 0):  # SGLANG_K31_DCPV_B2: a later unit's block (the first: above)
                                        self.b2_acquire(ready, u // DH)
                                _tma3d(dst, tm_a, full, 64 * k, gh, t0)
                        kc = kc + 8
        if warp == 1:
            if lane == 0:
                kc = Int32(0)
                j = Int32(0)
                for u in range(c, self.units, G):
                    b = j & 1
                    mbar_wait(acc_free + Uint32(8) * Uint32(b), ((j >> 1) & 1) ^ 1)
                    tc_fence_after()
                    acc = taddr + Uint32(128) * Uint32(b)
                    if cutlass.const_expr(self.knobs & 1 == 0):
                        for k in cutlass.range_constexpr(8):
                            st = (kc + k) % NS
                            ph = ((kc + k) // NS) & 1
                            mbar_wait(bars + Uint32(8) * Uint32(st), ph)
                            tc_fence_after()
                            if j == 0:
                                if cutlass.const_expr(k == 0):
                                    self.mark(c, 6, lane)
                                if cutlass.const_expr(k == 7):
                                    self.mark(c, 7, lane)
                            src = ring + Uint32(SS) * Uint32(st)
                            for kk in cutlass.range_constexpr(4):
                                ad = Uint64(SDESC_SW128) | Uint64((src + Uint32(32 * kk)) >> 4)
                                bd = Uint64(SDESC_SW128) | Uint64(
                                    (src + Uint32(BM + 32 * kk)) >> 4)
                                _mma_f16(acc, ad, bd, Uint32(TC_IDESC),
                                         Uint32(1 if k + kk > 0 else 0))
                            tc_commit(bars + Uint32(8) * Uint32(NS + st))
                    tc_commit(acc_full + Uint32(8) * Uint32(b))
                    kc = kc + 8
                    j = j + 1
        if cutlass.const_expr(self.gatew != 0 and self.b2 == 2):  # SGLANG_K31_DCPV_B2=2: staging before the per-unit LSEW stores
            # SGLANG_K31_DCPV_GATEW: warps idle during the projection stage the merge's gate sigmoids (stage_sigmoids); they
            # reach the CTA barrier below after their stores
            GL0: cutlass.Constexpr = TC_EPI + 4 * self.epi_groups  # the 4 warps after the epilogue's (LSEW's)
            pw = Int32(-1)
            if (warp == 2) | (warp == 3):
                pw = tid - 64
            if cutlass.const_expr(self.gatew == 1):
                if (warp >= GL0) & (warp < GL0 + 4):
                    pw = 64 + tid - 32 * GL0
            if pw >= 0:
                self.stage_sigmoids(args, sgs, pw, y)
        if cutlass.const_expr(self.lsew and self.knobs & 8194 == 0):
            # SGLANG_K31_DCPV_LSEW: every unit's LSEs from the 4 warps after the epilogue's (thread = row), after the PDL
            # wait above; the epilogue warps skip their LSE prologue and start unit 0 at acc_full
            LW: cutlass.Constexpr = TC_EPI + 4 * self.epi_groups
            if (warp >= LW) & (warp < LW + 4):
                row = tid - 32 * LW
                for u in range(c, self.units, G):
                    gh = u % DH
                    t = (u // DH) * UR + row
                    if cutlass.const_expr(UR < 128):
                        if row >= UR:  # another unit's row (SGLANG_K31_DCPV_SPLIT): that unit's CTA stores its LSE
                            t = Int32(B)
                    if t < B:
                        if cutlass.const_expr(self.b2 != 0):
                            if ready != Int64(0):  # SGLANG_K31_DCPV_B2: this LSE reader's own acquire of the unit's block
                                self.b2_acquire(ready, u // DH)
                        base = ((parity * D + rank) * H + gh % H) * cap
                        lse_at = lpeers[gh // H] + Int64(base + t) * 4
                        lse = self.sent_lse(rows_lse, lens, t, gh)
                        if cutlass.const_expr(self.lsew_plant == 1):
                            if lse > Float32(EMPTY_LSE):
                                lse = lse + Float32(rank)
                        store_relaxed(lse_at, (float_bits(lse),))
                        if cutlass.const_expr(self.b2 != 0):
                            # SGLANG_K31_DCPV_B2 LSE1: the pushed LSE is also both EPI8 halves' send decision (no second read)
                            _st_relaxed_cta_shared(lse_s + Uint32(4) * Uint32(((u - c) // G) * UR + row), float_bits(lse))
        if cutlass.const_expr(self.gatew != 0 and self.b2 != 2):
            # SGLANG_K31_DCPV_GATEW: warps idle during the projection stage the merge's gate sigmoids (stage_sigmoids); they
            # reach the CTA barrier below after their stores
            GL0: cutlass.Constexpr = TC_EPI + 4 * self.epi_groups  # the 4 warps after the epilogue's (LSEW's)
            pw = Int32(-1)
            if (warp == 2) | (warp == 3):
                pw = tid - 64
            if cutlass.const_expr(self.gatew == 1):
                if (warp >= GL0) & (warp < GL0 + 4):
                    pw = 64 + tid - 32 * GL0
            if pw >= 0:
                self.stage_sigmoids(args, sgs, pw, y)
        if cutlass.const_expr(self.epi_groups == 1):
            if (warp >= TC_EPI) & (warp < TC_EPI + 4):
                row = tid - 32 * TC_EPI
                quad = Uint32(32 * (warp - TC_EPI)) << Uint32(16)
                # Every unit's LSEs first (they do not wait for the projection): the
                # owners' weights are ready before the value rows land.
                if cutlass.const_expr(self.knobs & 8194 == 0 and not self.lsew):
                    for u in range(c, self.units, G):
                        gh = u % DH
                        t = (u // DH) * UR + row
                        if cutlass.const_expr(UR < 128):
                            if row >= UR:  # another unit's row (SGLANG_K31_DCPV_SPLIT): that unit's CTA stores its LSE
                                t = Int32(B)
                        if t < B:
                            base = ((parity * D + rank) * H + gh % H) * cap
                            lse_at = lpeers[gh // H] + Int64(base + t) * 4
                            lse = self.sent_lse(rows_lse, lens, t, gh)
                            store_relaxed(lse_at, (float_bits(lse),))
                j = Int32(0)
                for u in range(c, self.units, G):
                    b = j & 1
                    gh = u % DH
                    t0 = (u // DH) * UR
                    t = t0 + row
                    if cutlass.const_expr(UR < 128):
                        if row >= UR:  # stale A rows past the unit (SGLANG_K31_DCPV_SPLIT): staged as sentinels, never pushed
                            t = Int32(B)
                    live = t < B
                    if cutlass.const_expr(self.b2 != 0):
                        if ready != Int64(0):  # SGLANG_K31_DCPV_B2: this LSE reader's own acquire of the unit's block
                            self.b2_acquire(ready, u // DH)
                    lse = Float32(EMPTY_LSE)
                    if live:
                        lse = self.sent_lse(rows_lse, lens, t, gh)
                    send = live & (lse > Float32(EMPTY_LSE))
                    owner = gh // H
                    base = ((parity * D + rank) * H + gh % H) * cap
                    if row == 0:  # this buffer's push (two units ago) has read it
                        _bulk_read_wait1()
                    _epi_sync()
                    mbar_wait(acc_full + Uint32(8) * Uint32(b), (j >> 1) & 1)
                    tc_fence_after()
                    self.mark(c, 2 + 2 * j, row)
                    out = outs + Uint32(OB) * Uint32(b) + Uint32(256) * Uint32(row)
                    swz = row % 8  # chunk ^ (t % 8): conflict-free rows, as the mailbox
                    acc = taddr + Uint32(128) * Uint32(b) + quad
                    for c4 in cutlass.range_constexpr(4):  # (warp-collective TMEM loads)
                        v = _tmem_ld32(acc + Uint32(32 * c4))
                        for q4 in cutlass.range_constexpr(4):
                            words = (Uint32(PAIR_SENT),) * 4
                            if send:
                                words = tuple(
                                    self.pack_epi(v[8 * q4 + 2 * i], v[8 * q4 + 2 * i + 1])
                                    for i in range(4))
                            chunk = Uint32(swz ^ Int32(4 * c4 + q4))
                            if cutlass.const_expr(OB < TC_OUT):
                                if row < UR:  # DEEP: the staging buffer holds the unit's rows only
                                    _st_shared4(out + chunk * Uint32(16), *words)
                            else:
                                _st_shared4(out + chunk * Uint32(16), *words)
                    tc_fence_before()
                    mbar_arrive(acc_free + Uint32(8) * Uint32(b))  # TMEM read
                    _fence_async_shared()
                    _epi_sync()
                    if cutlass.const_expr(self.knobs & 2 == 0):
                        if row == 0:
                            n = B - t0
                            if n > UR:
                                n = UR
                            _bulk_push(peers[owner] + Int64(base + t0) * 256,
                                       outs + Uint32(OB) * Uint32(b), Uint32(256 * n))
                    self.mark(c, 3 + 2 * j, row)
                    j = j + 1
                if row == 0:
                    _bulk_wait0()
                if cutlass.const_expr(self.knobs & 8194 == 8192):
                    _epi_sync()
                    for u in range(c, self.units, G):
                        gh = u % DH
                        t = (u // DH) * UR + row
                        if cutlass.const_expr(UR < 128):
                            if row >= UR:  # another unit's row (SGLANG_K31_DCPV_SPLIT): that unit's CTA stores its LSE
                                t = Int32(B)
                        if t < B:
                            base = ((parity * D + rank) * H + gh % H) * cap
                            lse_at = lpeers[gh // H] + Int64(base + t) * 4
                            lse = self.sent_lse(rows_lse, lens, t, gh)
                            store_relaxed(lse_at, (float_bits(lse),))
                self.mark(c, 8, row)
        else:  # EPI8
            if (warp >= TC_EPI) & (warp < TC_EPI + 8):
                rel = tid - 32 * TC_EPI  # 0: the push issuer (its bulk groups and waits) and stamper
                half = (warp - TC_EPI) // 4  # 0: TMEM columns 0-63, 1: 64-127 of the same rows
                row = rel - 128 * half
                cols = 2 * half  # this half's first 32-column block
                quad = Uint32(32 * ((warp - TC_EPI) % 4)) << Uint32(16)
                # Every unit's LSEs first (they do not wait for the projection): the
                # owners' weights are ready before the value rows land.
                if cutlass.const_expr(self.knobs & 8194 == 0 and not self.lsew):
                    for u in range(c, self.units, G):
                        gh = u % DH
                        t = (u // DH) * UR + row
                        if cutlass.const_expr(UR < 128):
                            if row >= UR:  # another unit's row (SGLANG_K31_DCPV_SPLIT): that unit's CTA stores its LSE
                                t = Int32(B)
                        if (t < B) & (half == 0):
                            base = ((parity * D + rank) * H + gh % H) * cap
                            lse_at = lpeers[gh // H] + Int64(base + t) * 4
                            lse = self.sent_lse(rows_lse, lens, t, gh)
                            store_relaxed(lse_at, (float_bits(lse),))
                j = Int32(0)
                for u in range(c, self.units, G):
                    b = j & 1
                    gh = u % DH
                    t0 = (u // DH) * UR
                    t = t0 + row
                    if cutlass.const_expr(UR < 128):
                        if row >= UR:  # stale A rows past the unit (SGLANG_K31_DCPV_SPLIT): staged as sentinels, never pushed
                            t = Int32(B)
                    live = t < B
                    lse = Float32(EMPTY_LSE)
                    if cutlass.const_expr(self.b2 != 0):
                        # SGLANG_K31_DCPV_B2 LSE1: both halves take the LSEW reader's one read of this LSE from its shared slot (that
                        # reader acquired the unit's block before it); no LSE read and no block acquire of their own
                        if live:
                            lse = self.b2_lse_take(lse_s, j * UR + row)
                    else:
                        if live:
                            lse = self.sent_lse(rows_lse, lens, t, gh)
                    send = live & (lse > Float32(EMPTY_LSE))
                    owner = gh // H
                    base = ((parity * D + rank) * H + gh % H) * cap
                    if rel == 0:  # this buffer's push (two units ago) has read it
                        _bulk_read_wait1()
                    self.epi_sync8()
                    mbar_wait(acc_full + Uint32(8) * Uint32(b), (j >> 1) & 1)
                    tc_fence_after()
                    self.mark(c, 2 + 2 * j, rel)
                    out = outs + Uint32(OB) * Uint32(b) + Uint32(256) * Uint32(row)
                    swz = row % 8  # chunk ^ (t % 8): conflict-free rows, as the mailbox
                    acc = taddr + Uint32(128) * Uint32(b) + quad
                    if cutlass.const_expr(self.epi_v2):
                        # EPI8=2: this half's 64 columns (blocks 2 half, 2 half + 1) in one warp-collective
                        # load and one wait; block c4 is v64[32 c4 .. 32 c4 + 31], staged as EPI8=1 does
                        v64 = _tmem_ld64(acc + Uint32(64) * Uint32(half))
                        for c4 in cutlass.range_constexpr(2):
                            for q4 in cutlass.range_constexpr(4):
                                words = (Uint32(PAIR_SENT),) * 4
                                if send:
                                    words = tuple(
                                        self.pack_epi(v64[32 * c4 + 8 * q4 + 2 * i], v64[32 * c4 + 8 * q4 + 2 * i + 1])
                                        for i in range(4))
                                chunk = Uint32(swz ^ Int32(4 * ((c4 if self.epi_plant != 1 else 1 - c4) + cols) + q4))  # plant 1: blocks swapped
                                if cutlass.const_expr(OB < TC_OUT):
                                    if row < UR:  # DEEP: the staging buffer holds the unit's rows only
                                        _st_shared4(out + chunk * Uint32(16), *words)
                                else:
                                    _st_shared4(out + chunk * Uint32(16), *words)
                    else:
                        for c4 in cutlass.range_constexpr(2):  # (warp-collective TMEM loads; this half's 2 of 4 blocks)
                            v = _tmem_ld32(acc + Uint32(32) * Uint32(c4 + 2 * half))
                            for q4 in cutlass.range_constexpr(4):
                                words = (Uint32(PAIR_SENT),) * 4
                                if send:
                                    words = tuple(
                                        self.pack_epi(v[8 * q4 + 2 * i], v[8 * q4 + 2 * i + 1])
                                        for i in range(4))
                                chunk = Uint32(swz ^ Int32(4 * ((c4 if self.epi_plant != 1 else 1 - c4) + cols) + q4))  # plant 1: blocks swapped
                                if cutlass.const_expr(OB < TC_OUT):
                                    if row < UR:  # DEEP: the staging buffer holds the unit's rows only
                                        _st_shared4(out + chunk * Uint32(16), *words)
                                else:
                                    _st_shared4(out + chunk * Uint32(16), *words)
                    tc_fence_before()
                    mbar_arrive(acc_free + Uint32(8) * Uint32(b))  # TMEM read
                    _fence_async_shared()
                    self.epi_sync8()
                    if cutlass.const_expr(self.knobs & 2 == 0):
                        if rel == 0:
                            n = B - t0
                            if n > UR:
                                n = UR
                            _bulk_push(peers[owner] + Int64(base + t0) * 256,
                                       outs + Uint32(OB) * Uint32(b), Uint32(256 * n))
                    self.mark(c, 3 + 2 * j, rel)
                    j = j + 1
                if rel == 0:
                    _bulk_wait0()
                self.mark(c, 8, rel)
        cute.arch.sync_threads()
        # Free TMEM before the dependents launch: a dependent CTA placed on this SM
        # while the merge spins may require TMEM column 0 (exclusive allocators).
        if warp == 0:
            tc_fence_after()
            _tmem_free256(taddr)
        self.rearm(mailbox, c * 512 + tid, G * 512)
        cute.arch.griddepcontrol_launch_dependents()
        self.resident_barrier(c, tid, parity)
        if cutlass.const_expr(self.knobs & 6 == 0):
            if cutlass.const_expr(self.early and -(-self.merge_tiles * 256 // 512) >= 2):
                if cutlass.const_expr(self.pre != 0):
                    self.merge_rows_early_pre(args, scales, tid, y, sgs)
                else:
                    self.merge_rows_early(args, scales, tid, y)
            else:
                if cutlass.const_expr(self.pre != 0):
                    self.merge_rows_pre(args, scales, tid, y, sgs)
                else:
                    self.merge_rows(args, scales, tid, y)
        if cutlass.const_expr(self.stamp_addr != 0):
            cute.arch.sync_threads()
        self.mark(c, 10, tid)
        if cutlass.const_expr(self.b2 != 0):
            if ready != Int64(0):  # SGLANG_K31_DCPV_B2 (R1): the grid completes only after the core grid did (PG 4.5.2 pattern)
                cute.arch.griddepcontrol_wait()

    @staticmethod
    def stale_chunk(words, k):
        """Whether the 16 B chunk words[k .. k + 3] still holds the sentinel."""
        stale = words[k] == Uint32(PAIR_SENT)
        for e in range(1, 4):
            stale |= words[k + e] == Uint32(PAIR_SENT)
        return stale

    def stale(self, words, need):
        """Whether the chunk of a source in ``need`` is still unpublished."""
        pending = need[0] & self.stale_chunk(words, 0)
        for k in range(1, len(need)):
            pending |= need[k] & self.stale_chunk(words, 4 * k)
        return pending

    @cute.jit
    def backoff(self):
        """Bench probe (KNOBS 128 / 384): sleep between polls."""
        if cutlass.const_expr(self.knobs & 128 != 0):
            if cutlass.const_expr(self.knobs & 256 != 0):
                _nanosleep256()
            else:
                _nanosleep64()

    @cute.jit
    def b2_acquire(self, ready, m):
        """SGLANG_K31_DCPV_B2: spin ld.acquire.gpu on block m's ready counter until it reaches T_m = 8 min(64, B - 64 m) (the
        core's correction warps release once per item), then fence.proxy.async.global (the core's O is read by TMA). Guarded
        (k31_spin_guard: prints K31_SPIN_TIMEOUT and traps). Plant 1: T_m + 8 (never reached); plant 2: no poll."""
        if cutlass.const_expr(self.b2_plant != 2):
            at_ = ready + Int64(m) * Int64(4 * self.b2_stride)
            live = Int32(self.batch) - Int32(64) * m
            if live > Int32(64):
                live = Int32(64)
            target = Uint32(8) * Uint32(live)
            if cutlass.const_expr(self.b2_plant == 1):
                target = target + Uint32(8)
            seen = _ld_acquire_gpu(at_)[0]
            sgn, sgt = spin_start()
            while seen < target:
                _nanosleep64()
                seen = _ld_acquire_gpu(at_)[0]
                sgn, sgt = spin_tick(sgn, sgt, observed=seen, target=target, size=self.size)
            _fence_proxy_async_global()

    @cute.jit
    def b2_lse_take(self, lse_s, i):
        """SGLANG_K31_DCPV_B2 LSE1: the LSE the LSEW reader stored in slot i: spin ld.relaxed.cta.shared until it is not LSE_SENT (the
        word is the whole payload, so no acquire is needed). Guarded (k31_spin_guard: prints K31_SPIN_TIMEOUT and traps)."""
        at_ = lse_s + Uint32(4) * Uint32(i)
        w = _ld_relaxed_cta_shared(at_)[0]
        sgn, sgt = spin_start()
        while w == Uint32(LSE_SENT):
            _nanosleep64()
            w = _ld_relaxed_cta_shared(at_)[0]
            sgn, sgt = spin_tick(sgn, sgt, observed=w, target=Uint32(LSE_SENT), size=self.size)
        return bits_float(w)

    @cute.jit
    def mark(self, c, slot, who):
        """Bench probe: thread ``who`` == 0 stamps globaltimer into slot ``slot`` of
        CTA ``c`` (STAMP_ADDR; slots past STAMP_SLOTS are dropped)."""
        if cutlass.const_expr(self.stamp_addr != 0):
            if (who == 0) & (slot < STAMP_SLOTS):
                at_ = Int64(self.stamp_addr) + (
                    Int64(c) * STAMP_SLOTS + Int64(slot)) * 8
                st_global_u64(at_, globaltimer())

    @cute.jit
    def mark_max(self, c, slot):
        """Bench probe: every caller folds globaltimer into slot ``slot`` (max)."""
        if cutlass.const_expr(self.stamp_addr != 0):
            at_ = Int64(self.stamp_addr) + (Int64(c) * STAMP_SLOTS + Int64(slot)) * 8
            _red_max_u64(at_, globaltimer())

    @cute.jit
    def resident_barrier(self, c, tid, parity):
        """Bench probe (KNOBS 4096): after this CTA's pushes drained, wait until every
        rank's CTAs drained theirs (stamp slot 24), then reset for the parity's
        next use (the last local CTA through)."""
        if cutlass.const_expr(self.knobs & 4096 != 0):
            if tid == 0:
                _fence_sys()
                for r in cutlass.range_constexpr(self.size):
                    _bar_arrive_sys(Int64(self.bar_peers[r]) + Int64(parity) * 4)
                mine = Int64(self.bar_done)
                target = Uint32(self.size * self.grid[0] * self.grid[1])
                count = Int64(self.bar_own) + Int64(parity) * 4
                while _ld_acquire_sys(count)[0] < target:
                    pass
                if _atom_add_gpu(mine + Int64(parity) * 4)[0] == Uint32(
                        self.grid[0] * self.grid[1] - 1):
                    _store_u32(count, Uint32(0))
                    _store_u32(mine + Int64(parity) * 4, Uint32(0))
            cute.arch.sync_threads()
            self.mark(c, 24, tid)

    @cute.jit
    def merge_rows(self, args, scales, tid, y):
        """merge_projected over every row of tiles y, y + grid[1], .. at once: a
        thread merges chunk i % 16 of slot row i // 16 for i = tid, tid + 512, ..
        (slot r = 16 j + i' is row 16 (y + j grid[1]) + i'), and issues every load
        of its rows first (the DCP sources' LSEs and value chunks, the gate): one
        round trip once they landed, then rounds that reload only what is still
        unpublished. The 16 threads of a row are one half warp; its chunk-0 thread
        re-arms the row's LSEs after a warp sync. Same arithmetic: the source
        weights exp2(lse - max) times the IEEE reciprocal of their butterfly sum,
        the FP32 merge in source order, one BF16 rounding, the gate."""
        lbox, gate, totals, output = args[4], args[9], args[10], args[11]
        box = args[3]
        D, B = self.size, self.batch
        head, _, _ = cute.arch.block_idx()
        R: cutlass.Constexpr = 16 * self.merge_tiles
        step: cutlass.Constexpr = self.grid[1]
        N: cutlass.Constexpr = -(-R * 16 // 512)  # rows chunks per thread
        chunk = tid % 16
        rows, lives, gates, actives, srcs, lsrcs = [], [], [], [], [], []
        lses = cute.make_rmem_tensor((N * D,), Uint32)
        words = cute.make_rmem_tensor((N * D * 4,), Uint32)
        for n in cutlass.range_constexpr(N):
            r = (tid + 512 * n) // 16
            t = (y + (r // 16) * step) * 16 + r % 16
            live = (r < R) & (t < B)
            if not live:
                t = Int32(0)
            col = head * 128 + 8 * chunk
            gates.append(load_words(at(gate, t, col), count=4, mutable=True))
            actives.append(totals[t // self.q] > 0)
            swz = chunk ^ (t % 8)
            srcs.append([at(box, s, head, t, 8 * swz) for s in range(D)])
            lsrcs.append([at(lbox, s, head, t) for s in range(D)])
            for s in cutlass.range_constexpr(D):
                lses[n * D + s] = load_volatile(lsrcs[n][s])[0]
                loaded = load_volatile(srcs[n][s], count=4)
                for e in cutlass.range_constexpr(4):
                    words[(n * D + s) * 4 + e] = loaded[e]
            rows.append(t)
            lives.append(live)
        pending = self.unmerged(lses, words, lives)
        sgn, sgt = spin_start()
        while pending:
            self.backoff()
            for n in cutlass.range_constexpr(N):
                for s in cutlass.range_constexpr(D):
                    k = n * D + s
                    if lives[n] & (lses[k] == Uint32(LSE_SENT)):
                        lses[k] = load_volatile(lsrcs[n][s])[0]
                    if self.value_due(lses, words, lives, n, s):
                        loaded = load_volatile(srcs[n][s], count=4)
                        for e in cutlass.range_constexpr(4):
                            words[4 * k + e] = loaded[e]
            pending = self.unmerged(lses, words, lives)
            sgn, sgt = spin_tick(sgn, sgt, observed=pending, target=0, size=D)
        self.mark(y * self.heads + head, 9, tid)
        cute.arch.sync_warp()  # every thread of a row read its LSEs
        for n in cutlass.range_constexpr(N):
            if lives[n]:
                t = rows[n]
                values = [bits_float(lses[n * D + s]) for s in range(D)]
                if chunk == 0:
                    for s in cutlass.range_constexpr(D):
                        store_words(lsrcs[n][s], (Uint32(LSE_SENT),))
                top = values[0]
                for s in cutlass.range_constexpr(1, D):
                    top = max(top, values[s])
                top = max(top, Float32(EMPTY_LSE))
                weights = []
                for s in cutlass.range_constexpr(D):
                    w = Float32(0)
                    if values[s] > Float32(EMPTY_LSE):
                        w = cute.math.exp2(values[s] - top, fastmath=True)
                    weights.append(w)
                sums = weights + [Float32(0)] * ((1 << (D - 1).bit_length()) - D)
                for _ in cutlass.range_constexpr((len(sums) - 1).bit_length()):
                    half = len(sums) // 2
                    sums = [sums[k] + sums[k + half] for k in range(half)]
                total = sums[0]
                inverse = Float32(0)
                if total > 0:
                    inverse = div_rn(Float32(1), total)
                merged = zeros(8, Float32)
                for s in cutlass.range_constexpr(D):
                    if values[s] > Float32(EMPTY_LSE):
                        w = weights[s] * inverse
                        k = (n * D + s) * 4
                        store_words(srcs[n][s], (Uint32(PAIR_SENT),) * 4)
                        for e in cutlass.range_constexpr(4):
                            lo, hi = unpack_bf16(words[k + e])
                            merged[2 * e] += w * lo
                            merged[2 * e + 1] += w * hi
                col = head * 128 + 8 * chunk
                out_words = []
                for e in cutlass.range_constexpr(4):
                    # Padded rows may hold a NaN gate; keep inactive rows zero.
                    lo, hi = Float32(0), Float32(0)
                    if actives[n]:
                        g = unpack_bf16(gates[n][e])
                        lo, hi = (
                            Float32(BFloat16(merged[2 * e + k])) * sigmoid(g[k], False)
                            for k in range(2)
                        )
                    out_words.append(bf16x2(lo, hi))
                store_words(at(output, t, col), tuple(out_words))
                self.mark_max(y * self.heads + head, 17 + 2 * n)
            self.mark(y * self.heads + head, 11 + n, tid)

    @cute.jit
    def merge_rows_early(self, args, scales, tid, y):
        """merge_rows with a per row-chunk start (SGLANG_K31_DCPV_EARLY=1; compiled only
        when a thread holds N >= 2 row chunks). The same loads, polls and per-chunk
        arithmetic as merge_rows, but the poll loop is warp-uniform: it runs while any
        chunk of the warp is unmerged, and row chunk n merges as soon as every lane of
        the warp holds chunk n complete (_warp_none over the lanes' waiting flags).
        A bar.warp.sync then orders every lane's reads of the row's LSEs before the
        row's chunk-0 thread re-arms them, as merge_rows' sync_warp does once for all
        chunks. A lane reloads only words its registers still hold as sentinels, so
        no lane reads a word after its re-arm. The chunks are independent, so the
        output bits equal merge_rows'. Probe stamps: slot 9 after the loop (every
        chunk of thread 0's warp merged), 11 + n / 17 + 2 n as in merge_rows."""
        lbox, gate, totals, output = args[4], args[9], args[10], args[11]
        box = args[3]
        D, B = self.size, self.batch
        head, _, _ = cute.arch.block_idx()
        R: cutlass.Constexpr = 16 * self.merge_tiles
        step: cutlass.Constexpr = self.grid[1]
        N: cutlass.Constexpr = -(-R * 16 // 512)  # rows chunks per thread
        chunk = tid % 16
        rows, lives, gates, actives, srcs, lsrcs = [], [], [], [], [], []
        lses = cute.make_rmem_tensor((N * D,), Uint32)
        words = cute.make_rmem_tensor((N * D * 4,), Uint32)
        done = cute.make_rmem_tensor((N,), Uint32)
        for n in cutlass.range_constexpr(N):
            r = (tid + 512 * n) // 16
            t = (y + (r // 16) * step) * 16 + r % 16
            live = (r < R) & (t < B)
            if not live:
                t = Int32(0)
            col = head * 128 + 8 * chunk
            gates.append(load_words(at(gate, t, col), count=4, mutable=True))
            actives.append(totals[t // self.q] > 0)
            swz = chunk ^ (t % 8)
            srcs.append([at(box, s, head, t, 8 * swz) for s in range(D)])
            lsrcs.append([at(lbox, s, head, t) for s in range(D)])
            for s in cutlass.range_constexpr(D):
                lses[n * D + s] = load_volatile(lsrcs[n][s])[0]
                loaded = load_volatile(srcs[n][s], count=4)
                for e in cutlass.range_constexpr(4):
                    words[(n * D + s) * 4 + e] = loaded[e]
            rows.append(t)
            lives.append(live)
            done[n] = Uint32(0)
        left = Uint32(1)
        sgn, sgt = spin_start()
        while left != Uint32(0):
            for n in cutlass.range_constexpr(N):
                vn = 0 if self.early_plant == 1 else n  # trace time
                if done[n] == Uint32(0):
                    if _warp_none(self.unmerged_chunk(lses, words, lives, vn)) != Uint32(0):
                        cute.arch.sync_warp()  # every lane of the row read chunk n's LSEs
                        if lives[n]:
                            tr = rows[n]
                            values = [bits_float(lses[n * D + s]) for s in range(D)]
                            if chunk == 0:
                                for s in cutlass.range_constexpr(D):
                                    store_words(lsrcs[n][s], (Uint32(LSE_SENT),))
                            top = values[0]
                            for s in cutlass.range_constexpr(1, D):
                                top = max(top, values[s])
                            top = max(top, Float32(EMPTY_LSE))
                            weights = []
                            for s in cutlass.range_constexpr(D):
                                w = Float32(0)
                                if values[s] > Float32(EMPTY_LSE):
                                    w = cute.math.exp2(values[s] - top, fastmath=True)
                                weights.append(w)
                            sums = weights + [Float32(0)] * ((1 << (D - 1).bit_length()) - D)
                            for _ in cutlass.range_constexpr((len(sums) - 1).bit_length()):
                                half = len(sums) // 2
                                sums = [sums[k] + sums[k + half] for k in range(half)]
                            total = sums[0]
                            inverse = Float32(0)
                            if total > 0:
                                inverse = div_rn(Float32(1), total)
                            merged = zeros(8, Float32)
                            for s in cutlass.range_constexpr(D):
                                if values[s] > Float32(EMPTY_LSE):
                                    w = weights[s] * inverse
                                    k = (n * D + s) * 4
                                    store_words(srcs[n][s], (Uint32(PAIR_SENT),) * 4)
                                    for e in cutlass.range_constexpr(4):
                                        lo, hi = unpack_bf16(words[k + e])
                                        merged[2 * e] += w * lo
                                        merged[2 * e + 1] += w * hi
                            ocol = head * 128 + 8 * chunk
                            out_words = []
                            for e in cutlass.range_constexpr(4):
                                # Padded rows may hold a NaN gate; keep inactive rows zero.
                                lo, hi = Float32(0), Float32(0)
                                if actives[n]:
                                    g = unpack_bf16(gates[n][e])
                                    lo, hi = (
                                        Float32(BFloat16(merged[2 * e + k])) * sigmoid(g[k], False)
                                        for k in range(2)
                                    )
                                out_words.append(bf16x2(lo, hi))
                            store_words(at(output, tr, ocol), tuple(out_words))
                            self.mark_max(y * self.heads + head, 17 + 2 * n)
                        self.mark(y * self.heads + head, 11 + n, tid)
                        done[n] = Uint32(1)
            left = done[0] ^ Uint32(1)
            for n in cutlass.range_constexpr(1, N):
                left = left | (done[n] ^ Uint32(1))
            if left != Uint32(0):
                self.backoff()
                for n in cutlass.range_constexpr(N):
                    for s in cutlass.range_constexpr(D):
                        k = n * D + s
                        if lives[n] & (lses[k] == Uint32(LSE_SENT)):
                            lses[k] = load_volatile(lsrcs[n][s])[0]
                        if self.value_due(lses, words, lives, n, s):
                            loaded = load_volatile(srcs[n][s], count=4)
                            for e in cutlass.range_constexpr(4):
                                words[4 * k + e] = loaded[e]
            sgn, sgt = spin_tick(sgn, sgt, observed=left, target=0, size=D)
        self.mark(y * self.heads + head, 9, tid)

    @cute.jit
    def merge_rows_pre(self, args, scales, tid, y, sgs):
        """merge_rows with SGLANG_K31_DCPV_PREMATH (bits 1 / 2): the same loads, polls,
        re-arms and arithmetic, but the gate sigmoids (bit 1) and the source weights
        (bit 2) of a row chunk are computed before its last value lands (pre_math,
        pre_weights); the merge after the poll loop then does only the FMAs, the BF16
        rounding, the gate multiply and the stores."""
        lbox, gate, totals, output = args[4], args[9], args[10], args[11]
        box = args[3]
        D, B = self.size, self.batch
        head, _, _ = cute.arch.block_idx()
        R: cutlass.Constexpr = 16 * self.merge_tiles
        step: cutlass.Constexpr = self.grid[1]
        N: cutlass.Constexpr = -(-R * 16 // 512)  # rows chunks per thread
        chunk = tid % 16
        rows, lives, gates, actives, srcs, lsrcs = [], [], [], [], [], []
        lses = cute.make_rmem_tensor((N * D,), Uint32)
        words = cute.make_rmem_tensor((N * D * 4,), Uint32)
        for n in cutlass.range_constexpr(N):
            r = (tid + 512 * n) // 16
            t = (y + (r // 16) * step) * 16 + r % 16
            live = (r < R) & (t < B)
            if not live:
                t = Int32(0)
            col = head * 128 + 8 * chunk
            if cutlass.const_expr(self.gatew != 0):  # SGLANG_K31_DCPV_GATEW: this thread's staged sigmoids (shared address)
                gates.append(sgs + Uint32(16) * Uint32(tid + 1024 * n))
            else:
                gates.append(load_words(at(gate, t, col), count=4, mutable=True))
            actives.append(totals[t // self.q] > 0)
            swz = chunk ^ (t % 8)
            srcs.append([at(box, s, head, t, 8 * swz) for s in range(D)])
            lsrcs.append([at(lbox, s, head, t) for s in range(D)])
            for s in cutlass.range_constexpr(D):
                lses[n * D + s] = load_volatile(lsrcs[n][s])[0]
                loaded = load_volatile(srcs[n][s], count=4)
                for e in cutlass.range_constexpr(4):
                    words[(n * D + s) * 4 + e] = loaded[e]
            rows.append(t)
            lives.append(live)
        sg = cute.make_rmem_tensor((N * 8,), Float32)
        wts = cute.make_rmem_tensor((N * D,), Float32)
        wok = cute.make_rmem_tensor((N,), Uint32)
        self.pre_math(gates, actives, lses, lives, sg, wts, wok)
        pending = self.unmerged(lses, words, lives)
        sgn, sgt = spin_start()
        while pending:
            self.backoff()
            if cutlass.const_expr(self.pre & 2 != 0):
                self.pre_weights(lses, wts, wok, lives, True)
            for n in cutlass.range_constexpr(N):
                for s in cutlass.range_constexpr(D):
                    k = n * D + s
                    if lives[n] & (lses[k] == Uint32(LSE_SENT)):
                        lses[k] = load_volatile(lsrcs[n][s])[0]
                    if self.value_due(lses, words, lives, n, s):
                        loaded = load_volatile(srcs[n][s], count=4)
                        for e in cutlass.range_constexpr(4):
                            words[4 * k + e] = loaded[e]
            pending = self.unmerged(lses, words, lives)
            sgn, sgt = spin_tick(sgn, sgt, observed=pending, target=0, size=D)
        self.mark(y * self.heads + head, 9, tid)
        cute.arch.sync_warp()  # every thread of a row read its LSEs
        for n in cutlass.range_constexpr(N):
            if lives[n]:
                t = rows[n]
                values = [bits_float(lses[n * D + s]) for s in range(D)]
                if chunk == 0:
                    for s in cutlass.range_constexpr(D):
                        store_words(lsrcs[n][s], (Uint32(LSE_SENT),))
                if cutlass.const_expr(self.pre & 2 != 0):
                    if wok[n] == Uint32(0):
                        self.chunk_weights(lses, wts, n)
                else:
                    self.chunk_weights(lses, wts, n)
                merged = zeros(8, Float32)
                for s in cutlass.range_constexpr(D):
                    if values[s] > Float32(EMPTY_LSE):
                        w = wts[n * D + s]
                        k = (n * D + s) * 4
                        store_words(srcs[n][s], (Uint32(PAIR_SENT),) * 4)
                        for e in cutlass.range_constexpr(4):
                            lo, hi = unpack_bf16(words[k + e])
                            merged[2 * e] += w * lo
                            merged[2 * e + 1] += w * hi
                col = head * 128 + 8 * chunk
                if cutlass.const_expr(self.pre & 1 == 0):
                    if actives[n]:
                        self.chunk_sigmoids(gates, sg, n)
                out_words = []
                for e in cutlass.range_constexpr(4):
                    # Padded rows may hold a NaN gate; keep inactive rows zero.
                    lo, hi = Float32(0), Float32(0)
                    if actives[n]:
                        lo, hi = (
                            Float32(BFloat16(merged[2 * e + k])) * sg[n * 8 + 2 * e + k]
                            for k in range(2)
                        )
                    out_words.append(bf16x2(lo, hi))
                store_words(at(output, t, col), tuple(out_words))
                self.mark_max(y * self.heads + head, 17 + 2 * n)
            self.mark(y * self.heads + head, 11 + n, tid)

    @cute.jit
    def merge_rows_early_pre(self, args, scales, tid, y, sgs):
        """merge_rows_early with SGLANG_K31_DCPV_PREMATH (bits 1 / 2), as merge_rows_pre:
        the warp-uniform per-chunk merge start of merge_rows_early, with the gate
        sigmoids and the source weights computed before a chunk's last value lands."""
        lbox, gate, totals, output = args[4], args[9], args[10], args[11]
        box = args[3]
        D, B = self.size, self.batch
        head, _, _ = cute.arch.block_idx()
        R: cutlass.Constexpr = 16 * self.merge_tiles
        step: cutlass.Constexpr = self.grid[1]
        N: cutlass.Constexpr = -(-R * 16 // 512)  # rows chunks per thread
        chunk = tid % 16
        rows, lives, gates, actives, srcs, lsrcs = [], [], [], [], [], []
        lses = cute.make_rmem_tensor((N * D,), Uint32)
        words = cute.make_rmem_tensor((N * D * 4,), Uint32)
        done = cute.make_rmem_tensor((N,), Uint32)
        for n in cutlass.range_constexpr(N):
            r = (tid + 512 * n) // 16
            t = (y + (r // 16) * step) * 16 + r % 16
            live = (r < R) & (t < B)
            if not live:
                t = Int32(0)
            col = head * 128 + 8 * chunk
            if cutlass.const_expr(self.gatew != 0):  # SGLANG_K31_DCPV_GATEW: this thread's staged sigmoids (shared address)
                gates.append(sgs + Uint32(16) * Uint32(tid + 1024 * n))
            else:
                gates.append(load_words(at(gate, t, col), count=4, mutable=True))
            actives.append(totals[t // self.q] > 0)
            swz = chunk ^ (t % 8)
            srcs.append([at(box, s, head, t, 8 * swz) for s in range(D)])
            lsrcs.append([at(lbox, s, head, t) for s in range(D)])
            for s in cutlass.range_constexpr(D):
                lses[n * D + s] = load_volatile(lsrcs[n][s])[0]
                loaded = load_volatile(srcs[n][s], count=4)
                for e in cutlass.range_constexpr(4):
                    words[(n * D + s) * 4 + e] = loaded[e]
            rows.append(t)
            lives.append(live)
            done[n] = Uint32(0)
        sg = cute.make_rmem_tensor((N * 8,), Float32)
        wts = cute.make_rmem_tensor((N * D,), Float32)
        wok = cute.make_rmem_tensor((N,), Uint32)
        self.pre_math(gates, actives, lses, lives, sg, wts, wok)
        left = Uint32(1)
        sgn, sgt = spin_start()
        while left != Uint32(0):
            for n in cutlass.range_constexpr(N):
                vn = 0 if self.early_plant == 1 else n  # trace time
                if done[n] == Uint32(0):
                    if _warp_none(self.unmerged_chunk(lses, words, lives, vn)) != Uint32(0):
                        cute.arch.sync_warp()  # every lane of the row read chunk n's LSEs
                        if lives[n]:
                            tr = rows[n]
                            values = [bits_float(lses[n * D + s]) for s in range(D)]
                            if chunk == 0:
                                for s in cutlass.range_constexpr(D):
                                    store_words(lsrcs[n][s], (Uint32(LSE_SENT),))
                            if cutlass.const_expr(self.pre & 2 != 0):
                                if wok[n] == Uint32(0):
                                    self.chunk_weights(lses, wts, n)
                            else:
                                self.chunk_weights(lses, wts, n)
                            merged = zeros(8, Float32)
                            for s in cutlass.range_constexpr(D):
                                if values[s] > Float32(EMPTY_LSE):
                                    w = wts[n * D + s]
                                    k = (n * D + s) * 4
                                    store_words(srcs[n][s], (Uint32(PAIR_SENT),) * 4)
                                    for e in cutlass.range_constexpr(4):
                                        lo, hi = unpack_bf16(words[k + e])
                                        merged[2 * e] += w * lo
                                        merged[2 * e + 1] += w * hi
                            ocol = head * 128 + 8 * chunk
                            if cutlass.const_expr(self.pre & 1 == 0):
                                if actives[n]:
                                    self.chunk_sigmoids(gates, sg, n)
                            out_words = []
                            for e in cutlass.range_constexpr(4):
                                # Padded rows may hold a NaN gate; keep inactive rows zero.
                                lo, hi = Float32(0), Float32(0)
                                if actives[n]:
                                    lo, hi = (
                                        Float32(BFloat16(merged[2 * e + k])) * sg[n * 8 + 2 * e + k]
                                        for k in range(2)
                                    )
                                out_words.append(bf16x2(lo, hi))
                            store_words(at(output, tr, ocol), tuple(out_words))
                            self.mark_max(y * self.heads + head, 17 + 2 * n)
                        self.mark(y * self.heads + head, 11 + n, tid)
                        done[n] = Uint32(1)
            left = done[0] ^ Uint32(1)
            for n in cutlass.range_constexpr(1, N):
                left = left | (done[n] ^ Uint32(1))
            if left != Uint32(0):
                self.backoff()
                if cutlass.const_expr(self.pre & 2 != 0):
                    self.pre_weights(lses, wts, wok, lives, True)
                for n in cutlass.range_constexpr(N):
                    for s in cutlass.range_constexpr(D):
                        k = n * D + s
                        if lives[n] & (lses[k] == Uint32(LSE_SENT)):
                            lses[k] = load_volatile(lsrcs[n][s])[0]
                        if self.value_due(lses, words, lives, n, s):
                            loaded = load_volatile(srcs[n][s], count=4)
                            for e in cutlass.range_constexpr(4):
                                words[4 * k + e] = loaded[e]
            sgn, sgt = spin_tick(sgn, sgt, observed=left, target=0, size=D)
        self.mark(y * self.heads + head, 9, tid)

    @cute.jit
    def pack_epi(self, low, high):
        """The tcgen05 epilogue's BF16x2 word of (low, high): pack_pair "latent" (served, 0),
        PACKZ (1) or a KNOBS timing probe (2, 3)."""
        if cutlass.const_expr(self.epi_pack == 0):
            word = pack_pair(low, high, policy="latent")
        else:
            word = _pack_epi(low, high, mode=self.epi_pack)
        return word

    @cute.jit
    def epi_sync8(self):
        """EPI8's staging barrier over its 256 epilogue threads (unit plant 2: the
        4-warp count)."""
        if cutlass.const_expr(self.epi_plant == 2):
            _epi_sync()
        else:
            _epi_sync256()

    @cute.jit
    def chunk_sigmoids(self, gates, sg, n):
        """Row chunk n's 8 gate sigmoids into sg[8 n ..] (merge_rows' gate arithmetic); SGLANG_K31_DCPV_GATEW: gates[n] is the
        shared address of this thread's two staged 16 B halves (stage_sigmoids), read after the CTA barrier."""
        if cutlass.const_expr(self.gatew != 0):
            lo = _ld_shared4f(gates[n])
            hi = _ld_shared4f(gates[n] + Uint32(8192))
            for j in cutlass.range_constexpr(4):
                sg[n * 8 + j] = lo[j]
                sg[n * 8 + 4 + j] = hi[j]
        else:
            for e in cutlass.range_constexpr(4):
                g = unpack_bf16(gates[n][e])
                for k in cutlass.range_constexpr(2):
                    sg[n * 8 + 2 * e + k] = sigmoid(g[k], False)

    @cute.jit
    def stage_sigmoids(self, args, sgs, p, y):
        """SGLANG_K31_DCPV_GATEW producer p of 192 (1) or 64 (2): items i = p, p + 192 (64), .. below N 512, item i = merging
        thread i % 512's row chunk i // 512 (the merge's own row / column map): a live row's 8 gate sigmoids (chunk_sigmoids'
        arithmetic on the same words) into two 16 B halves at sgs + 16 (i + 512 (i // 512)) and 8192 bytes on (consecutive
        items, consecutive 16 B). Rows that are not live are skipped: the merge reads only live rows' values. Unit plant 1: the
        last row chunk's items take the gate row of r ^ 1."""
        gate = args[9]
        B = self.batch
        head, _, _ = cute.arch.block_idx()
        R: cutlass.Constexpr = 16 * self.merge_tiles
        step: cutlass.Constexpr = self.grid[1]
        N: cutlass.Constexpr = -(-R * 16 // 512)  # rows chunks per merging thread
        P: cutlass.Constexpr = 64 if self.gatew == 2 else 192
        v = cute.make_rmem_tensor((8,), Float32)
        for i in range(p, N * 512, P):
            r = i // 16
            t = (y + (r // 16) * step) * 16 + r % 16
            if (r < R) & (t < B):
                if cutlass.const_expr(self.gatew_plant == 1):
                    if i >= (N - 1) * 512:
                        rp = r ^ Int32(1)
                        tp = (y + (rp // 16) * step) * 16 + rp % 16
                        if tp < B:
                            t = tp
                words = load_words(at(gate, t, head * 128 + 8 * (i % 16)), count=4, mutable=True)
                for e in cutlass.range_constexpr(4):
                    g = unpack_bf16(words[e])
                    for k in cutlass.range_constexpr(2):
                        v[2 * e + k] = sigmoid(g[k], False)
                a0 = sgs + Uint32(16) * Uint32(i + 512 * (i // 512))
                _st_shared4(a0, float_bits(v[0]), float_bits(v[1]), float_bits(v[2]), float_bits(v[3]))
                _st_shared4(a0 + Uint32(8192), float_bits(v[4]), float_bits(v[5]), float_bits(v[6]), float_bits(v[7]))

    @cute.jit
    def chunk_weights(self, lses, wts, n):
        """Row chunk n's source weights into wts[D n ..]: exp2(lse - max) times the IEEE
        reciprocal of their butterfly sum (merge_rows' arithmetic, same order); every
        LSE of the chunk must be in (not LSE_SENT)."""
        D = self.size
        values = [bits_float(lses[n * D + s]) for s in range(D)]
        top = values[0]
        for s in cutlass.range_constexpr(1, D):
            top = max(top, values[s])
        top = max(top, Float32(EMPTY_LSE))
        weights = []
        for s in cutlass.range_constexpr(D):
            w = Float32(0)
            if values[s] > Float32(EMPTY_LSE):
                w = cute.math.exp2(values[s] - top, fastmath=True)
            weights.append(w)
        sums = weights + [Float32(0)] * ((1 << (D - 1).bit_length()) - D)
        for _ in cutlass.range_constexpr((len(sums) - 1).bit_length()):
            half = len(sums) // 2
            sums = [sums[k] + sums[k + half] for k in range(half)]
        total = sums[0]
        inverse = Float32(0)
        if total > 0:
            inverse = div_rn(Float32(1), total)
        for s in cutlass.range_constexpr(D):
            wts[n * D + s] = weights[s] * inverse

    @cute.jit
    def pre_weights(self, lses, wts, wok, lives, check):
        """The weights of every live row chunk not yet weighted whose LSEs are all in
        (``check`` False, the unit plant only: without the LSE check)."""
        D = self.size
        for n in cutlass.range_constexpr(len(lives)):
            ready = lives[n] & (wok[n] == Uint32(0))
            if cutlass.const_expr(check):
                for s in cutlass.range_constexpr(D):
                    ready = ready & (lses[n * D + s] != Uint32(LSE_SENT))
            if ready:
                self.chunk_weights(lses, wts, n)
                wok[n] = Uint32(1)

    @cute.jit
    def pre_math(self, gates, actives, lses, lives, sg, wts, wok):
        """After a merging thread's first loads: its live active chunks' gate sigmoids
        (bit 1) and the weights of the chunks whose LSEs are already in (bit 2)."""
        for n in cutlass.range_constexpr(len(lives)):
            wok[n] = Uint32(0)
        if cutlass.const_expr(self.pre & 1 != 0):
            for n in cutlass.range_constexpr(len(lives)):
                if lives[n] & actives[n]:
                    self.chunk_sigmoids(gates, sg, n)
        if cutlass.const_expr(self.pre & 2 != 0):
            self.pre_weights(lses, wts, wok, lives, self.pre_plant == 0)

    def unmerged_chunk(self, lses, words, lives, n):
        """Whether live row chunk n still waits for an LSE or a value chunk."""
        d = self.size
        pending = None
        for s in range(d):
            waiting = lives[n] & (lses[n * d + s] == Uint32(LSE_SENT))
            waiting |= self.value_due(lses, words, lives, n, s)
            pending = waiting if pending is None else pending | waiting
        return pending

    def value_due(self, lses, words, lives, n, s):
        """Whether row chunk n's source s value chunk must still be (re)loaded: its
        LSE arrived, names a live source, and the chunk holds the sentinel."""
        i = n * self.size + s
        word = lses[i]
        due = lives[n] & (word != Uint32(LSE_SENT))
        due &= bits_float(word) > Float32(EMPTY_LSE)
        stale = words[4 * i] == Uint32(PAIR_SENT)
        for e in range(1, 4):
            stale |= words[4 * i + e] == Uint32(PAIR_SENT)
        return due & stale

    def unmerged(self, lses, words, lives):
        """Whether a live row chunk still waits for an LSE or a value chunk."""
        d = self.size
        pending = None
        for n in range(len(lives)):
            for s in range(d):
                waiting = lives[n] & (lses[n * d + s] == Uint32(LSE_SENT))
                waiting |= self.value_due(lses, words, lives, n, s)
                pending = waiting if pending is None else pending | waiting
        return pending

    @cute.jit
    def push_values(self, args, gh, tid):
        """``preprojected``: push gathered head ``gh``'s value rows (the W_UV
        argument, [DCP * H, B, 128] BF16) and every row's LSE to the head's owner,
        a row with nothing to merge only its LSE (as ``project``). Thread tid
        takes 16 B chunk tid % 16 of rows tid // 16, + 32, ..: four rows' loads in
        flight per thread."""
        rows_lse, lens, box, _, peers, lpeers = args[1:7]
        values, parity, rank = args[8], args[12], args[13]
        H, D, B = self.heads, self.size, self.batch
        cap = box.shape[2]
        chunk, owner = tid % 16, gh // H
        per: cutlass.Constexpr = 4  # rows per thread per round
        for r0 in range(tid // 16, B, 32 * per):
            loads = []
            for i in cutlass.range_constexpr(per):
                t = r0 + 32 * i
                lse = Float32(EMPTY_LSE)
                words = (Uint32(0),) * 4
                if t < B:
                    lse = self.sent_lse(rows_lse, lens, t, gh)
                    if lse > Float32(EMPTY_LSE):
                        words = load_words(
                            at(values, gh, t, 8 * chunk), count=4, mutable=True
                        )
                loads.append((t, lse, words))
            for t, lse, words in loads:
                if t < B:
                    slot = ((parity * D + rank) * H + gh % H) * cap + t
                    if lse > Float32(EMPTY_LSE):
                        chunk_at = Int64(slot) * 128 + 8 * (chunk ^ (t % 8))
                        target = peers[owner] + chunk_at * 2
                        store_relaxed(target, tuple(no_neg_zero(w) for w in words))
                    if chunk == 0:
                        address = lpeers[owner] + Int64(slot) * 4
                        store_relaxed(address, (float_bits(lse),))

    @cute.jit
    def load_tile(self, args, gh, t0, tid):
        """This thread's 16 B chunks of the BF16 latent rows t0.. t0 + prows - 1 of
        gathered head ``gh`` (chunk tid + 512 j: row // 64, 8 (chunk % 64)); zeros
        beyond the batch), led by the LSEs of the rows it pushes ((tid + 512 j)
        // 16; sent_lse, EMPTY_LSE beyond the batch)."""
        rows, rows_lse, lens = args[0:3]
        R = self.prows
        chunks = []
        for j in cutlass.range_constexpr((16 * R + 511) // 512):  # pushed rows
            lse = Float32(EMPTY_LSE)
            row = (tid + 512 * j) // 16
            if (row < R) & (t0 + row < self.batch):
                lse = self.sent_lse(rows_lse, lens, t0 + row, gh)
            chunks.append(lse)
        for j in cutlass.range_constexpr(R // 8):
            r, k = (tid + 512 * j) // 64, (tid + 512 * j) % 64
            words = (Uint32(0),) * 4
            if t0 + r < self.batch:
                words = load_words(
                    at(rows, t0 + r, 0, gh, 8 * k), count=4, mutable=True
                )
            chunks.append(words)
        return tuple(chunks)

    @cute.jit
    def project(self, args, latent, values, wb, gh, t0, tid, tile):
        """Rows t0.. t0 + prows - 1 of gathered head ``gh`` (``tile``: this
        thread's latent chunks and LSE of them, load_tile): stage the BF16 latents,
        issue the next step's loads, W_UV (BF16 MMA, FP32 accumulation, rounded to
        BF16; one 16-row block per accumulator set) and push the [prows, 128] value
        rows (and every row's LSE; a row with nothing to merge sends only its LSE).
        Returns the next step's load_tile."""
        box, _, peers, lpeers = args[3:7]
        parity, rank = args[12], args[13]
        H, D, B, R = self.heads, self.size, self.batch, self.prows
        cap = box.shape[2]
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        cute.arch.sync_threads()  # the previous step's readers are done
        pushes = (16 * R + 511) // 512  # the LSEs lead the tile (load_tile)
        for j in cutlass.range_constexpr(R // 8):
            r, k = (tid + 512 * j) // 64, (tid + 512 * j) % 64
            store_shared_words(latent.iterator + r * 544 + 8 * k, tile[pushes + j])
        cute.arch.sync_threads()
        ahead = self.load_tile(args, gh, t0 + R, tid)
        col = 32 * (warp // 4) + 8 * (warp % 4) + 2 * quarter
        for g in cutlass.range_constexpr(R // 16):
            parts = zeros((2, 4), Float32)  # two accumulation chains
            for c in cutlass.range_constexpr(16):
                x, y = (
                    load_words(
                        latent.iterator + (16 * g + r) * 544 + 32 * c + 8 * quarter,
                        count=4,
                        shared=True,
                    )
                    for r in (group, group + 8)
                )
                for s in cutlass.range_constexpr(2):
                    a = (x[2 * s], y[2 * s], x[2 * s + 1], y[2 * s + 1])
                    b = (wb[c][2 * s], wb[c][2 * s + 1])
                    mma_into(parts[s, None], a, b, bf16=True)
            for r in cutlass.range_constexpr(2):
                pair = bf16x2(
                    parts[0, 2 * r] + parts[1, 2 * r],
                    parts[0, 2 * r + 1] + parts[1, 2 * r + 1],
                )
                address = values.iterator + (16 * g + group + 8 * r) * 136 + col
                store_shared_words(address, (no_neg_zero(pair),))
        cute.arch.sync_threads()
        for j in cutlass.range_constexpr(pushes):
            row, chunk = (tid + 512 * j) // 16, tid % 16
            t = t0 + row
            if (row < R) & (t < B):
                lse = tile[j]
                slot = ((parity * D + rank) * H + gh % H) * cap + t
                owner = gh // H
                if lse > Float32(EMPTY_LSE):
                    sent = load_words(
                        values.iterator + row * 136 + 8 * chunk, count=4, shared=True
                    )
                    chunk_at = Int64(slot) * 128 + 8 * (chunk ^ (t % 8))
                    target = peers[owner] + chunk_at * 2
                    store_relaxed(target, sent)
                if chunk == 0:
                    store_relaxed(lpeers[owner] + Int64(slot) * 4, (float_bits(lse),))
        return ahead

    @cute.jit
    def merge_projected(self, args, scales, tid, tile):
        """The owner's merge of the value rows of request rows t0.. of this head over
        the DCP sources (FP32, polled 8 at a time, re-armed as read), rounded to
        BF16 as the latent merge's W_UV output, then the gate."""
        box, lbox, gate, totals, output = args[3], args[4], args[9], args[10], args[11]
        D, B = self.size, self.batch
        head, _, _ = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        t0 = tile * 16
        if t0 + warp < B:  # warp r: the source weights of request t0 + r
            lse = Float32(EMPTY_LSE)
            if lane < D:
                source = at(lbox, lane, head, t0 + warp)
                word = load_volatile(source)[0]
                sgn, sgt = spin_start()
                while word == Uint32(LSE_SENT):
                    word = load_volatile(source)[0]
                    sgn, sgt = spin_tick(sgn, sgt, observed=word, target=0, size=D)
                store_words(source, (Uint32(LSE_SENT),))
                lse = bits_float(word)
            top = lse
            for shift in cutlass.range_constexpr(4, -1, -1):
                top = max(top, cute.arch.shuffle_sync_bfly(top, 1 << shift))
            weight = Float32(0)
            if lse > Float32(EMPTY_LSE):
                weight = cute.math.exp2(lse - top, fastmath=True)
            total = warp_sum(weight)
            # As dcp_direct_a2a_lse_reduce: weight * (1 / sum) (IEEE reciprocal).
            inverse = Float32(0)
            if total > 0:
                inverse = div_rn(Float32(1), total)
            scale = weight * inverse
            if lse <= Float32(EMPTY_LSE):
                scale = Float32(-1)  # no value row: neither polled nor re-armed
            if lane < D:
                scales[warp, lane] = scale
        cute.arch.sync_threads()
        if tid < 256:
            r, chunk = tid // 16, tid % 16
            t = t0 + r
            if t < B:
                merged = zeros(8, Float32)
                for s0 in cutlass.range_constexpr(0, D, 8):  # 8 polls in flight
                    sources = [
                        at(box, s, head, t, 8 * (chunk ^ (t % 8)))
                        for s in range(s0, min(D, s0 + 8))
                    ]
                    loads = [load_volatile(source, count=4) for source in sources]
                    for i in cutlass.range_constexpr(len(sources)):
                        w = scales[r, s0 + i]
                        if w >= Float32(0):
                            self.poll_pair(sources[i], loads[i], w, merged)
                col = head * 128 + 8 * chunk
                gates = load_words(at(gate, t, col), count=4, mutable=True)
                words = []
                for e in cutlass.range_constexpr(4):
                    # Padded rows may hold a NaN gate; keep inactive rows zero.
                    lo, hi = Float32(0), Float32(0)
                    if totals[t // self.q] > 0:
                        g = unpack_bf16(gates[e])
                        lo, hi = (
                            Float32(BFloat16(merged[2 * e + k])) * sigmoid(g[k], False)
                            for k in range(2)
                        )
                    words.append(bf16x2(lo, hi))
                store_words(at(output, t, col), tuple(words))
        cute.arch.sync_threads()  # the next tile rewrites the weights

    @cute.jit
    def sent_lse(self, rows_lse, lens, b, gh):
        """The base-2 LSE row (b, gh) sends: EMPTY_LSE for an empty local shard or a
        NaN / infinite LSE (then its partial row is not sent)."""
        value = rows_lse[b, 0, gh] * Float32(self.lse_scale)
        n = lens[b] if cutlass.const_expr(self.per_row) else lens[b // self.q]
        bad = (value != value) | (value <= Float32(EMPTY_LSE))  # NaN, -inf
        if (n <= 0) | bad | (value >= Float32(-EMPTY_LSE)):  # or +inf
            value = Float32(EMPTY_LSE)
        return value

    @cute.jit
    def merge(self, args, latent, scales, wb, tid, tile):
        """The owner's merge of request rows t0.. of this head, then W_UV + gate."""
        box, lbox, gate, totals, output = args[3], args[4], args[9], args[10], args[11]
        D, B = self.size, self.batch
        head, _, _ = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        t0 = tile * 16
        col = head * 128 + 32 * (warp // 4) + 8 * (warp % 4) + 2 * quarter
        gates = []
        for r in cutlass.range_constexpr(2):
            word = Uint32(0)
            if t0 + group + 8 * r < B:
                word = load_words(
                    at(gate, t0 + group + 8 * r, col), count=1, mutable=True
                )[0]
            gates.append(unpack_bf16(word))
        if t0 + warp < B:  # warp r: the source weights of request t0 + r
            lse = Float32(EMPTY_LSE)
            if lane < D:
                source = at(lbox, lane, t0 + warp, head)
                word = load_volatile(source)[0]
                sgn, sgt = spin_start()
                while word == Uint32(LSE_SENT):
                    word = load_volatile(source)[0]
                    sgn, sgt = spin_tick(sgn, sgt, observed=word, target=0, size=D)
                store_words(source, (Uint32(LSE_SENT),))
                lse = bits_float(word)
            top = lse
            for shift in cutlass.range_constexpr(4, -1, -1):
                top = max(top, cute.arch.shuffle_sync_bfly(top, 1 << shift))
            weight = Float32(0)
            if lse > Float32(EMPTY_LSE):
                weight = cute.math.exp2(lse - top, fastmath=True)
            total = warp_sum(weight)
            # As dcp_direct_a2a_lse_reduce: weight * (1 / sum) (IEEE reciprocal).
            inverse = Float32(0)
            if total > 0:
                inverse = div_rn(Float32(1), total)
            scale = weight * inverse
            if cutlass.const_expr(self.skip_empty):  # noqa: SIM102 (compile time)
                if lse <= Float32(EMPTY_LSE):
                    scale = Float32(-1)  # no partial row: neither polled nor re-armed
            if lane < D:
                scales[warp, lane] = scale
        cute.arch.sync_threads()
        chunk = tid % 64
        for half in cutlass.range_constexpr(2):  # rows r and r + 8, 16 B chunk
            r = tid // 64 + 8 * half
            merged = zeros(8, Float32)
            if t0 + r < B:
                for s0 in cutlass.range_constexpr(0, D, 8):  # 8 polls in flight
                    sources = [
                        at(box, s, t0 + r, head, 8 * chunk)
                        for s in range(s0, min(D, s0 + 8))
                    ]
                    loads = [load_volatile(source, count=4) for source in sources]
                    for i in cutlass.range_constexpr(len(sources)):
                        w = scales[r, s0 + i]
                        if cutlass.const_expr(self.skip_empty):
                            if w >= Float32(0):
                                self.poll_pair(sources[i], loads[i], w, merged)
                        else:
                            self.poll_pair(sources[i], loads[i], w, merged)
            pairs = tuple(
                pack_pair(merged[2 * e], merged[2 * e + 1], policy=None)
                for e in range(4)
            )
            store_shared_words(latent.iterator + r * 544 + 8 * chunk, pairs)
        cute.arch.sync_threads()
        parts = zeros((2, 4), Float32)  # two accumulation chains
        for c in cutlass.range_constexpr(16):
            x, y = (
                load_words(
                    latent.iterator + r * 544 + 32 * c + 8 * quarter,
                    count=4,
                    shared=True,
                )
                for r in (group, group + 8)
            )
            for s in cutlass.range_constexpr(2):
                a = (x[2 * s], y[2 * s], x[2 * s + 1], y[2 * s + 1])
                b = (wb[c][2 * s], wb[c][2 * s + 1])
                mma_into(parts[s, None], a, b, bf16=True)
        acc = [parts[0, k] + parts[1, k] for k in range(4)]
        for r in cutlass.range_constexpr(2):
            t = t0 + group + 8 * r
            if t < B:
                # Padded rows may hold a NaN gate; keep inactive rows zero.
                lo, hi = Float32(0), Float32(0)
                if totals[t // self.q] > 0:
                    lo, hi = (
                        Float32(BFloat16(acc[2 * r + e])) * sigmoid(gates[r][e], False)
                        for e in range(2)
                    )
                store_words(at(output, t, col), (bf16x2(lo, hi),))

    @cute.jit
    def poll_pair(self, source, words, w, merged):
        """Polls a BF16 partial chunk (8 values) until published, re-arms it and adds
        it, weighted by ``w``, to ``merged``."""
        sgn, sgt = spin_start()
        while not published(words):
            self.backoff()
            words = load_volatile(source, count=4)
            sgn, sgt = spin_tick(sgn, sgt, observed=0, target=0)
        store_words(source, (Uint32(PAIR_SENT),) * 4)
        for e in cutlass.range_constexpr(4):
            lo, hi = unpack_bf16(words[e])
            merged[2 * e] += w * lo
            merged[2 * e + 1] += w * hi


@cache
def compile_value(
    heads,
    size,
    batch,
    cap,
    uv,
    pitch,
    device,
    sms=148,
    q=1,
    dsa_heads=0,
    dsa_bf16=True,
    lse_base_e=True,
    partials="bf16",
    preprojected=False,
    rearm=True,
):
    """DcpValue of one batch (``q`` rows per request); ``uv``: the (shape, stride,
    dtype) of W_UV, ``pitch``: the projected rows' (the gate follows the 2112 query /
    KV columns). ``dsa_heads``: DSA layout, its padded head count: q mailbox rows
    (BF16 for FlashMLA sparse, else FP8), rows / LSE as the sparse decode returns
    them (``lse_base_e``: natural-log, else base 2) and ``lens`` the sparse decode's
    per-row valid counts. ``partials``: the format of its DcpMailbox."""
    f32, i32 = torch.float32, torch.int32
    w_uv, gate = fake(*uv), fake((batch, heads * 128), (pitch, 1))
    rows = fake((batch, 1, size * heads, 512))
    rows_lse = fake((batch, 1, size * heads), None, f32, 4)
    mailbox = fake((cap, size * heads, 576), None, torch.uint8)
    lens = fake((batch // q,), None, i32, 4)
    value = DcpValue(heads, size, batch, sms, q, partials=partials)
    if dsa_heads:
        rows = fake((batch, 1, size * heads, 512), (dsa_heads * 512, 0, 512, 1))
        rows_lse = fake((batch, 1, size * heads), (dsa_heads, 0, 1), f32, 4)
        row_bytes = 1152 if dsa_bf16 else 576
        mailbox = fake((cap, dsa_heads, row_bytes), None, torch.uint8)
        lens = fake((batch,), None, i32, 4)
        scale = math.log2(math.e) if lse_base_e else 1.0
        chunks = row_bytes // 16
        value = DcpValue(
            heads,
            size,
            batch,
            sms,
            q,
            chunks,
            dsa_heads,
            scale,
            True,
            partials,
            preprojected,
            rearm,
        )
    totals = fake((batch // q,), None, i32, 4)
    width = 512
    if partials == PROJECTED:  # the gathered W_UV (DcpBox.gather_heads) and values
        gathered = size * heads
        w_uv, width = fake((gathered, 512, 128), (128 * 512, 1, 512)), 128
        if preprojected:  # the bmm's value rows instead
            w_uv = fake((gathered, batch, 128), (batch * 128, 128, 1))
    lead = (size, heads, cap) if partials == PROJECTED else (size, cap, heads)
    box = fake((*lead, width), None, torch.bfloat16)
    lbox = fake(lead, None, f32, 4)
    peers = fake((size,), None, torch.int64, 8)
    output = fake((batch, heads * 128), (heads * 128, 1))
    args: tuple = (rows, rows_lse, lens, box, lbox, peers, peers, mailbox, w_uv)
    if value.b2:  # SGLANG_K31_DCPV_B2 armable instance: args[14] = ready (0 = not armed: the served griddepcontrol.wait)
        args += (gate, totals, output, Int32(0), Int32(0), Int64(0), make_fake_stream())
    else:
        args += (gate, totals, output, Int32(0), Int32(0), make_fake_stream())
    if B2 and dsa_heads and partials == PROJECTED and not preprojected:  # the host passes args[14] by b2_takes(rows)
        assert bool(value.b2) == b2_takes(batch), ("SGLANG_K31_DCPV_B2 instance / b2_takes disagree", value.b2, batch)
    with torch.accelerator.device_index(device):
        return cute.compile(value, *args)

# ---- SGLANG_K31_DCPV_B2 host helpers (wattn WATTNR319.2 apply_b2s_v01) ----

def b2_unit_rows(rows):
    """(unit rows, units a head) of SGLANG_K31_DCPV_SPLIT=2 for ``rows`` (DcpValue.__init__'s formula)."""
    m = -(-rows // 64)
    return -(-(-(-rows // m)) // 8) * 8, m


def b2_takes(rows):
    """Whether a DcpValue of ``rows`` rows is an armable Form B2 instance: the served "proj" tcgen05 form (projects_on_tc) with
    64-row units (one unit = one core row block) and at most 16 blocks (the core's counter set). compile_value asserts that the
    compiled instance agrees (DcpValue.__init__ sets b2 only there); other row counts compile the served kernel."""
    r, m = b2_unit_rows(rows)
    return B2 != 0 and TC_SPLIT == 2 and projects_on_tc(rows) and r == 64 and m <= 16


def b2_ptx_report(compiled):
    """R4: PTX facts of a compiled armed kernel: the count of ld.global.nc (must be 0 while the core is live), ld.acquire.gpu,
    fence.proxy.async.global and griddepcontrol.wait instructions, and the .version line. None when the DSL exposes no PTX."""
    ptx = getattr(compiled, "__ptx__", None)
    if not ptx:
        return None
    if isinstance(ptx, bytes):
        ptx = ptx.decode(errors="replace")
    lines = ptx.splitlines()
    ver = next((ln.strip() for ln in lines if ln.strip().startswith(".version")), "?")

    def n(pat):
        return sum(pat in ln for ln in lines)

    return dict(version=ver, ld_global_nc=n("ld.global.nc"), ld_acquire_gpu=n("ld.acquire.gpu"),
                fence_proxy_async_global=n("fence.proxy.async.global"), griddepcontrol_wait=n("griddepcontrol.wait"),
                red_or_atom=n("red.") + n("atom."), lines=len(lines))
