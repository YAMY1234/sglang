# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Vendored from wzhao18/vllm eafa84b50 vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/kda/flow.py (wkda KFP step 2b, 11-30; internal only, rule 25).
"""Persistent KDA record core with the deferred RecoverSSM fold: one state pass per
item, two independent item streams per SM, all per-item global traffic as
asynchronous bulk copies (KdaFlow).

One CTA per SM (256 threads) walks a contiguous, head-major range of (request, head)
items (at most two heads, at most MAX_ITEMS items) in two groups of 4 warps; group g
runs the CTA's items g, g + 2, ... start to finish.

Prologue (once per CTA): the items' slots, pending counts, record rows and betas are
tabled; the per-head channel weights are staged; the F_B gate projection of every
item (mma.sync; the F_B rows of the CTA's heads bulk-copied before the PDL wait)
leaves the raw gates in shared memory.

Per item (group g):

1. **prep** (thread c = channel c), shared memory only: convolution + SiLU, q / k
   normalization, decays, the fold's per-key operands. Its inputs (projection rows,
   convolution window, the pending commit's records) were bulk-copied one item
   ahead; its outputs (the new key / raw-gate records, the convolution window) leave
   by bulk stores.
2. **scan** (thread (b, l), b = c // 8, l = c % 8: rows 8 b + [0, 8), keys
   4 (l + 8 j) + [0, 4), j < 4): the item's FP32 state page goes from its slot of
   the CTA's page ring to registers, the pending commit is folded in (the stock
   Triton commit's math), the committed checkpoint leaves straight from the
   registers (streaming 16 B stores), the q tokens are verified and the outputs
   RMS-normed and gated; corrections and outputs leave by bulk stores. Each loaded
   4-key vector chunk feeds 8 rows: the shared-memory data path (128 B per clock,
   whatever the broadcast) carries ~3K cycles per item, not the ~7K of a 2-row
   layout. A row's dot product: KdaWS's per-thread partials and 8-lane transposed
   butterfly (lane l ends with row 8 b + l); its correction goes to the store
   buffer, from which the lane group reads its 8 rows' corrections back.

State stream: a ring of three page slots per CTA (two above q4, ``ring_slots``); item
j uses slot j % slots, and each warp refills its own rows of the slot with item
j + slots's as soon as its scan has read them.

Verify lengths q2..q8 (DSpark k1..k7): odd q pad the 2q scan vectors to whole float4
chunks (``vectors``); above q4 the block sums run in rounds of 32 (``sums_count``) and
the scan walks its 8 rows in two halves of 4 (``scan_halves``: the q8 partials fit the
register file), with a lane -> row permutation the epilogue follows.

Prologue order: the head constants (synchronous loads) and the small copies the
prologue waits on (F_B, F_A with the betas' 16 B row chunks, the first items'
inputs) come before the first-page burst; issued after it, they wait behind the
chip-wide burst for thousands of cycles.

Synchronous global accesses wait behind the saturated state stream (L2 round trips
of thousands of cycles), so the item loops issue none: one thread per group issues
every bulk copy, and the groups wait only on mbarriers of data loaded an item ahead.

Fold (prep, thread c = key c): the recorded keys normalized as the commit's
``rsqrt.approx.ftz(sum k^2 + 1e-6) * k`` (warp butterfly, then the four warps'
partials as (w0 + w2) + (w1 + w3), KdaWide's order), the suffix decays P_t (the
commit's final_decay before token t) and D_n; per state element (scan)
fc = fma(u_t * kn_t, P_t, fc) over t = q - 1 .. 0, then S = fma(S_0, D_n, fc), the
commit's association. Tokens t >= n (n pending) enter with u = kn = P = 0, which
leaves fc at its start value bit for bit: +0 (the commit's) when n > 0; -0 when
n = 0, with D_n = 1, so S is unchanged bit for bit. Branch-free.

Per item the math is the stock Triton verify's (KdaWS's formulas and instructions):
BF16 roundings of the convolution outputs, raw gates and recurrence outputs, FP32
state; only the FP32 reduction order of the recurrence's dot products differs.
"""

import os

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32

from ..common import mx_rows
from ..common.primitives import bits_float  # wkda KFTC v0.1

from ..common.primitives import (
    alloc,
    asm,
    at,
    copy_g2s,
    fma,
    fma2,
    launch,
    mul2,
    load_bf16x8,
    load_words,
    mma_into,
    sleep_ns,
    scatter_reduce,
    store_words,
    try_wait,
    wait,
    warp_sum,
    zeros,
)
from .recover import (
    div_full,
    mul_rn,
    reciprocal,
    sqrt_approx,
    triton_exp,
    triton_sigmoid,
)
from .specialized import (
    COPY_BYTES,
    PAGE_BYTES,
    KdaWS,
    fence_async_shared,
    load_shared_f32x4,
    load_shared_u32x2,
    sync_threads,
    wait_bulk_reads,
)
from .wide import rsqrt_ftz

K = 128
GROUPS = 2
GROUP_THREADS = 128
THREADS = GROUPS * GROUP_THREADS
ROWS = 8  # state rows per scan thread: 8 (c // 8) + [0, 8)
LANES = 8  # scan threads per row
CHUNKS = 4  # 4-key chunks per thread and row: keys 4 (c % 8 + 8 j)
SLOTS = 3  # the CTA's state page ring (q <= 4)
# The page ring above q4 (q5..q8): two slots. The groups take alternate items, so slot
# j % 2 is always the same group's: its next page loads under its own prep and solve
# (more work per item than at q4). Two slots leave room for the larger per-group
# blocks (2q scan vectors, q^2 couplings) in the 320 KiB budget.
SLOTS_WIDE = 2


# wkda KFSOL v0.1 (12-19 PT): SGLANG_K31_KDA_KFLOW_SOLX bit 1 = the three-slot ring above q4 too, sized to sm_107's whole
# per-CTA opt-in (OVERSIZED_MAX, 327 KiB); the groups then alternate on each slot as at q4. Same math and order: bit-identical.
SOLX = int(os.environ.get("SGLANG_K31_KDA_KFLOW_SOLX", "") or 0)
OVERSIZED_MAX = 327 * 1024
# Bit 2 = the q5 / q6 fused scan's two row halves in one key-chunk pass (scan_merged): the chunk's vectors, fold weights and
# decays are read from shared memory once, not once per half. Same chains, same row trees, same lanes: bit-identical.
_SOLX_BUILT = set()


def ring_slots(tokens):
    """Page slots of the ring at verify length ``tokens``."""
    return SLOTS if tokens <= 4 or (SOLX & 1) else SLOTS_WIDE
MAX_ITEMS = 16  # items per CTA (tables, raw gates) of the default build
# Item-capacity builds (a KdaFlow specialization parameter): 16 serves up to 141
# requests per DP group at 24 heads on Rubin's 212 SMs (24 n / 212 <= 16); 20 serves
# only the captured sizes above that, up to 176 (C1152 / C1280); 24 serves 177 to 212
# (decode 192 / 208 per rank). The 16 and 20 builds are unchanged; ``sp.make_core``
# picks the smallest build that fits per captured shape.
ITEM_BUILDS = (16, 20, 24)
# Rubin's oversized shared memory mode (327 KiB per CTA; budget 320 KiB). Elsewhere
# the opt-in limit.
OVERSIZED_BUDGET = 320 * 1024
# Diagnostics (benchmarks only): per-phase cycle breakdown printed by a few CTAs.
TRACE = False
# Diagnostics (benchmarks only): parts of the scan to leave out ("fold", "store",
# "verify", "prep", "reduce", "epi"); results are wrong with any of them set.
SKIP = ()
# Diagnostics (benchmarks only): bounded mbarrier waits that report a stuck wait.
HANG = False
# FP32 pair ops as packed f32x2 instructions (False: scalar; bit-identical).
PACKED = True
# Tuning: a warp sync after every FOLD_FENCE scan chunks (bounds how far ptxas
# hoists the independent chunks' loads into spills).
FOLD_FENCE = 1
# Code size (G1-F1): in step KdaFlow runs after foreign code (in-proj GEMM, MegaMoE), and
# its hot loop is refetched each item pass (instruction-supply bound: 2 warps/scheduler,
# no_instruction ~48 % of stalls), so its bytes cost time per pass. ROLL bits: 1 the
# scan's 4 key chunks as a runtime loop, 2 scan_halves' two row halves as a runtime loop
# (smaller, but slower warm: off), 4 prep's coupling-norm select chain decoded per
# thread. Same operations in the same order: outputs, records and state bit-identical
# (q4, q8). Default 5: q8 hot loop 71.3 -> 47.1 KB; DB32 24L slice k7 B25 -3.3 %, k3 B59
# -2.1 % (G1F1, Hecate 2026-11-27).
# wkda KFRW v0.2 (12-01 PST, Claude Code; ours, not vLLM code; internal only, rule 25): SGLANG_K31_KDA_KFLOW_ROLL = R sets
# the ROLL (0..7) of the fused persistent kernel at import; unset / empty keeps vLLM's 5. The phase-split kernels (prep +
# scan) keep vLLM's 5 (ROLL_SPLIT). Rig (U-KFRS, Rhea 12-01, same GPU, ABBA, o_proj after every KdaFlow): 7 - 5 = -2.0 /
# -1.5 us a layer fused at n8 / n16, -0.8..-1.4 at n32-46, -0.1 at n56, but +0.9 in the split form at n24 (U-KFRL: +1.2
# split at n16). A build line (K31_KFLOW_ROLL) per built kernel names the value when the word is set.
ROLL_WORD = os.environ.get("SGLANG_K31_KDA_KFLOW_ROLL", "")
ROLL = int(ROLL_WORD or 5)
ROLL_SPLIT = 5
# wkda KFRD v0.1 (12-02 PST, Claude Code; ours, not vLLM code; internal only, rule 25): SGLANG_K31_KDA_KFLOW_SCAN_RD = 1 runs the
# q5..q8 scan's key chunk (halves_chunk: fused body and split main) in a register-diet order: the fc chains one token at a time,
# the accumulators one key at a time. Same chains in the same order, same loads and stores: bit-identical. Rig-only plant token
# "rdplant" (flow.SKIP). 0 / unset keeps the base order.
SCAN_RD_WORD = os.environ.get("SGLANG_K31_KDA_KFLOW_SCAN_RD", "")
assert SCAN_RD_WORD in ("", "0", "1"), "SGLANG_K31_KDA_KFLOW_SCAN_RD must be 0 or 1"
SCAN_RD = SCAN_RD_WORD == "1"
# wkda KFSI v0.1 (12-02 PST, Claude Code; ours, not vLLM code; internal only, rule 25): SGLANG_K31_KDA_KFLOW_STAGE_LANES = 1
# issues stage_item's bulk copies one a lane (fused kernel): lane t < T of group warp 0 copies gate row t, of warp w = 1..3 x
# part w - 1 row t (no token loop); with two window buffers the 3 window copies go to lanes T..T+2 of warp 1, the record copies to
# lane T of warps 2 / 3. Same bulk copies on the same mbarrier, same expect_tx total from thread 0: bit-identical. Rig-only plant
# token "siplant" (flow.SKIP). 0 / unset keeps the base code.
STAGE_LANES_WORD = os.environ.get("SGLANG_K31_KDA_KFLOW_STAGE_LANES", "")
assert STAGE_LANES_WORD in ("", "0", "1"), "SGLANG_K31_KDA_KFLOW_STAGE_LANES must be 0 or 1"
STAGE_LANES = STAGE_LANES_WORD == "1"
assert not STAGE_LANES or GROUP_THREADS == 128, GROUP_THREADS
_STAGE_LANES_BUILT = set()
# wkda KFOD v0.1 (12-02 PST, Claude Code; ours, not vLLM code; internal only, rule 25): SGLANG_K31_KDA_KFLOW_ODD_DELAY = D (cycles)
# delays item group 1 of the fused kernel by D cycles before its item loop, only in CTAs with an odd item count (group 1 has one
# item less there). Timing only: no data change, no sync edge (clock64 + nanosleep, then sync_warp). 0 / unset keeps the base code.
ODD_DELAY = int(os.environ.get("SGLANG_K31_KDA_KFLOW_ODD_DELAY", "") or 0)
assert 0 <= ODD_DELAY < (1 << 30), ODD_DELAY
_ODD_DELAY_BUILT = set()
# wkda KFOD v0.2 (12-02 PST, Claude Code; ours, not vLLM code; internal only, rule 25): SGLANG_K31_KDA_KFLOW_ODD_MAXODD = 1 (with
# ODD_DELAY) delays group 1 only when the grid's max item count a CTA, ceil(heads x requests / ctas), is odd: at odd max the same CTAs
# as v0.1, at even max none. Timing only: no data change, no sync edge. 0 / unset keeps v0.1.
ODD_MAXODD = int(os.environ.get("SGLANG_K31_KDA_KFLOW_ODD_MAXODD", "") or 0)
assert ODD_MAXODD in (0, 1), ODD_MAXODD
# wkda KFOD v0.3 (12-07 PST, Claude Code; ours, not vLLM code; internal only, rule 25; RIG ONLY until a unit passes):
# SGLANG_K31_KDA_KFLOW_ODD_MINCNT = k (with ODD_DELAY) delays group 1 only in CTAs whose own item count is >= k (and odd, as in
# v0.1 / v0.2): a count-1 CTA (group 1 has no item) no longer waits out the delay. Timing only: no data change, no sync edge.
# Refused with GTAIL 2 (its gt_full arrival rides on the delay in every odd count >= 3 CTA). 0 / unset keeps v0.2.
ODD_MINCNT = int(os.environ.get("SGLANG_K31_KDA_KFLOW_ODD_MINCNT", "") or 0)
assert 0 <= ODD_MINCNT <= 64, ODD_MINCNT
# wkda KFGT v0.2 (12-05 PST, Claude Code; ours, not vLLM code; internal only, rule 25; RIG ONLY until a unit passes):
# SGLANG_K31_KDA_KFLOW_GTAIL = 2 moves the fused kernel's gate projection tail (items >= 2) out of the prologue in the CTAs where
# KFOD v0.2 delays group 1 (odd item count >= 3 at odd max items a CTA): the prologue projects items 0 / 1 only, the tail items'
# F_A rows go to raw[j] (fas layout), and group 1 projects them there in place inside its delay (per item: reads, group barrier,
# writes); then every group-1 thread fences its F_B reads (async proxy) and arrives on gt_full (count 128: the wait orders each
# arriving thread's own tail writes), a group barrier, and group 1's thread 0 issues the last slot's page (F_B lives in that slot
# until then). Group 0 waits on gt_full before its second item (the first read of raw[2]). Same MMA chain per item: bit-identical.
# Composes with GDS (KFGDS v0.1). Rig plant 'gtplant' (flow.SKIP) zeroes the tail gates (must change the results at odd max).
# Needs tokens 8, ROLL bits 64 + 128, FB_FRAG, FUSED_SWZ, ODD_DELAY > 0 and ODD_MAXODD = 1 (else eff=0). 0 / unset keeps the base
# code. 1 (KFGT v0.1, one arrival after the group barrier) was rig only and is refused here.
GTAIL = int(os.environ.get("SGLANG_K31_KDA_KFLOW_GTAIL", "") or 0)
assert GTAIL in (0, 2), "SGLANG_K31_KDA_KFLOW_GTAIL must be 0 or 2 (KFGT v0.2)"
_GTAIL_BUILT = set()
# wkda KFPH v0.1 (12-07 PST, Claude Code; ours, not vLLM code; internal only, rule 25; RIG ONLY until a unit passes):
# SGLANG_K31_KDA_KFLOW_PRO_HOIST = 1: the bulk-head-constant path loads a_log (a weight) into a register before the PDL wait; exp and the
# hcs A_EXP store stay after the betas. One serial global-load latency less in the prologue chain; bit-identical; no sync edge.
# Rig plant 'phplant' (flow.SKIP) halves the hoisted value. 0 / unset keeps the base code.
PRO_HOIST = int(os.environ.get("SGLANG_K31_KDA_KFLOW_PRO_HOIST", "") or 0)
assert PRO_HOIST in (0, 1), "SGLANG_K31_KDA_KFLOW_PRO_HOIST must be 0 or 1 (KFPH v0.1)"
_PRO_HOIST_BUILT = set()
# SGLANG_K31_KDA_KFLOW_KEY_ROT = 1 (wkda KFKR v0.1, LEAD 12-07 03:00:37 PST; ours, rule 25): scan_tc_item's fold-weight loads for pass kp
# issue during pass kp - 1 (pass 0's before the key loop), so the pass head no longer waits on them. Bit-identical (same values, ops and
# order); no sync edge. Engages on the tensor-core-fold scan (FOLD_TC 1). Unset / 0 = today's code. Rig plant 'krplant' in flow.SKIP.
KEY_ROT = int(os.environ.get("SGLANG_K31_KDA_KFLOW_KEY_ROT", "") or 0)
assert KEY_ROT in (0, 1), "SGLANG_K31_KDA_KFLOW_KEY_ROT must be 0 or 1 (KFKR v0.1)"
_KEY_ROT_BUILT = set()
# SGLANG_K31_KDA_KFLOW_PAGE_SEG = 1 | 2 (wkda KFPSW v0.1, 12-08 PST, Claude Code; ours, not vLLM code; internal only, rule 25; RIG ONLY
# until its unit passes): the fused build's state-page quarters land as [seg 8][row 32][16 keys] by TMA tensor copies from a
# global-memory map of the state pool (page_map_operand: verify.py appends it as the last operand); scan_tc_item reads rows in that
# layout (no 2-way bank conflict on its page-row LDS.128). 1 = one 5D copy a quarter, 2 = eight 4D copies a quarter. Bit-identical.
# v0.4: tid 0 acquires the map (fence only) in the prologue's mbarrier-init block; the CTA barrier after the item table publishes it.
# Rig plant 'pswp' in flow.SKIP. 0 / unset = today's code.
PAGE_SEG_WORD = os.environ.get("SGLANG_K31_KDA_KFLOW_PAGE_SEG", "")
assert PAGE_SEG_WORD in ("", "0", "1", "2"), "SGLANG_K31_KDA_KFLOW_PAGE_SEG must be 0, 1 or 2 (KFPSW v0.1)"
PAGE_SEG = int(PAGE_SEG_WORD or 0)
_PAGE_SEG_BUILT = set()
# SGLANG_K31_KDA_KFLOW_REC_DIRECT = 1 (wkda REC-DIRECT v0.1, 12-08 PST, Claude Code; ours; internal only, rule 25): the TC scan reads the
# staged old corrections in place (double-buffered uss) instead of prep's fu_s copy. 0 / unset keeps the base code.
REC_DIRECT_WORD = os.environ.get("SGLANG_K31_KDA_KFLOW_REC_DIRECT", "")
assert REC_DIRECT_WORD in ("", "0", "1"), "SGLANG_K31_KDA_KFLOW_REC_DIRECT must be 0 or 1 (REC-DIRECT v0.1)"
REC_DIRECT = int(REC_DIRECT_WORD or 0)
_REC_DIRECT_BUILT = set()
_PAGE_MAPS = {}
_PAGE_MAP_LOGGED = set()
# SGLANG_K31_KDA_KFLOW_EXIT_WAIT = 1 (wkda KFEW v0.1, 12-07 PST, Claude Code; ours, rule 25; RIG ONLY until a unit passes): before the fused
# CTA exits, its group lead threads wait for their committed record / window bulk stores to read shared memory (cp.async.bulk.wait_group.read
# 0). Outputs unchanged by construction (a wait only). Unset / 0 = today's code.
EXIT_WAIT = int(os.environ.get("SGLANG_K31_KDA_KFLOW_EXIT_WAIT", "") or 0)
assert EXIT_WAIT in (0, 1), "SGLANG_K31_KDA_KFLOW_EXIT_WAIT must be 0 or 1 (KFEW v0.1)"
_EXIT_WAIT_BUILT = set()

# wkda KFMX4 v0.1 (12-07 PST, Claude Code; ours, not vLLM code; internal only, rule 25): SGLANG_K31_KDA_KFLOW_MX4 = 1 / 2 lets a KdaFlow MX
# core write o_proj's input as MXFP4 instead of MXFP8 when the host passes MXFP4 buffers (verify.py: mx = 4 for packed E2M1 bytes [R, D / 2],
# even element in the low nibble, + the same F8_128x4 E8M0 scale layout): wcore's W4A4 o_proj contract (WCORER330.4), bytes = k31_pre
# w4.mxfp4_cast(o, swizzle=True) on every real row: e = floor(log2(max(amax, 2^-126))) - 2 clamped to [-127, 127] (byte e + 127), codes =
# RN-even E2M1 of |x| 2^-e saturating at 6, sign bit = x < 0. Word 1 converts with cvt.rn.satfinite.e2m1x2.f32, word 2 with the cast's
# threshold code. Same loads, same 4-lane amax and scale store as MXFP8; one 4-byte data store per lane instead of two. Word unset or 0:
# MXFP8 only (verify.py refuses MXFP4 buffers). No synchronization change (plain stores the next kernel reads, as the MXFP8 bytes).
MX4 = int(os.environ.get("SGLANG_K31_KDA_KFLOW_MX4", "") or 0)
assert MX4 in (0, 1, 2), "SGLANG_K31_KDA_KFLOW_MX4 must be 0, 1 or 2 (KFMX4 v0.1)"
_MX4_BUILT = set()
_MX4_T = ("0f3E800000", "0f3F400000", "0f3FA00000", "0f3FE00000", "0f40200000", "0f40600000", "0f40A00000")  # 0.25 0.75 .. 3.5 5.0
_MX4_GT = (True, False, True, False, True, False, True)  # '>' where the tie rounds down to the even code, '>=' where it rounds up


@asm(Uint32, pure=True)
def mx4_scale_byte(amax: Float32, low=2):
    """w4.mxfp4_cast's E8M0 byte of a block (amax >= 0): max(biased exponent, 2) - 2 = e + 127 clamped at 0. ``low`` 3: rig-only
    plant 'mx4e' (the scale one binade low)."""
    code = f"{{ .reg .u32 b; mov.b32 b, $1; shr.b32 b, b, 23; and.b32 b, b, 255; max.u32 b, b, {low}; sub.u32 $0, b, {low}; }}"
    return code, "=r,f", (amax,)


@asm(Float32, pure=True)
def mx4_inverse(byte):
    """2^-e of a scale byte (e = byte - 127): FP32 bits (254 - byte) << 23, 2^127 .. 2^-126 exactly."""
    return "{ .reg .u32 t; sub.u32 t, 254, $1; shl.b32 t, t, 23; mov.b32 $0, t; }", "=f,r", (byte,)


@asm(Uint32, pure=True)
def mx4_pack8(inv, values, thresholds=False, nib=False, signbit=False):
    """8 E2M1 codes of |values[i]| * inv (exact: inv is a power of two) in one word, value i at bits 4 i .. 4 i + 3, sign bit 4 i + 3
    = values[i] < 0 (a -0 gives +0, as w4.mxfp4_cast). ``thresholds``: the cast's compare code (word 2) instead of cvt (word 1).
    Rig-only plants: ``nib`` ('mx4nib') swaps each byte's nibbles; ``signbit`` ('mx4sgn') takes the sign from the sign bit (a -0
    gets 0x8)."""
    c = "{ .reg .f32 a<8>; .reg .b8 c<4>; .reg .pred p; .reg .u32 t, w, k; "
    for i in range(8):
        c += f"abs.f32 a{i}, ${i + 2}; mul.rn.f32 a{i}, a{i}, $1; "
    if thresholds:
        c += "mov.u32 w, 0; "
        for i in range(8):
            c += "mov.u32 k, 0; "
            for th, gt in zip(_MX4_T, _MX4_GT):
                c += f"setp.{'gt' if gt else 'ge'}.f32 p, a{i}, {th}; selp.u32 t, 1, 0, p; add.u32 k, k, t; "
            c += f"shl.b32 k, k, {4 * (i ^ 1) if nib else 4 * i}; or.b32 w, w, k; "
    else:
        for j in range(4):
            hi, lo = (2 * j, 2 * j + 1) if nib else (2 * j + 1, 2 * j)
            c += f"cvt.rn.satfinite.e2m1x2.f32 c{j}, a{hi}, a{lo}; "
        c += "mov.b32 w, {c0, c1, c2, c3}; "
    for i in range(8):
        s = 4 * (i ^ 1) + 3 if nib else 4 * i + 3
        if signbit:
            c += f"mov.b32 t, ${i + 2}; shr.b32 t, t, 31; shl.b32 t, t, {s}; or.b32 w, w, t; "
        else:
            c += f"setp.lt.f32 p, ${i + 2}, 0f00000000; selp.u32 t, {1 << s:#x}, 0, p; or.b32 w, w, t; "
    c += "mov.b32 $0, w; }"
    return c, "=r" + ",f" * 9, (inv, *values)
# wkda KFPL v0.1 (12-04 PST, Claude Code; ours, not vLLM code; internal only, rule 25; RIG ONLY until a unit passes):
# SGLANG_K31_KDA_KFLOW_PREP_LAT = mask reorders prep_item for latency (fused kernel only): bit 1 the raw-gate loads, records
# and new decays before the conv runtime loop; bit 2 the recorded-key decays without the pending branch; bit 4 (needs bit 1)
# the recorded-key decays in bit 1's block. Same operations per value: bit-identical. 0 / unset keeps the base code.
PREP_LAT = int(os.environ.get("SGLANG_K31_KDA_KFLOW_PREP_LAT", "") or 0)
assert 0 <= PREP_LAT < 8 and (not PREP_LAT & 4 or PREP_LAT & 1), PREP_LAT
_PREP_LAT_BUILT = set()
# wkda KFCP v0.1 (12-04 PST, Claude Code; ours, not vLLM code; internal only, rule 25; RIG ONLY until a unit passes):
# SGLANG_K31_KDA_KFLOW_CONV_PF = 1 loads the conv runtime loop's (ROLL bit 8) next part (3 window taps + T inputs) one part
# ahead in registers (fused kernel only). Same values into the same math: bit-identical. 0 / unset keeps the base code.
CONV_PF_WORD = os.environ.get("SGLANG_K31_KDA_KFLOW_CONV_PF", "")
assert CONV_PF_WORD in ("", "0", "1"), "SGLANG_K31_KDA_KFLOW_CONV_PF must be 0 or 1"
CONV_PF = int(CONV_PF_WORD == "1")
_CONV_PF_BUILT = set()
# wkda KFCV2 v0.1 (12-08 PST, Claude Code; ours, not vLLM code; internal only, rule 25; RIG ONLY until its unit passes):
# SGLANG_K31_KDA_KFLOW_CONV_X2 = 1 runs the conv runtime loop's (ROLL bit 8, PREP_X2 bit 128) 4-tap FMAs over token pairs (t, t + 1)
# as fma.rn.f32x2 with the part's weight in both lanes: per lane the same fma.rn.f32 on the same operands in the same tap order, so
# bit-identical (fused kernel, even tokens). Rig-only plant 'cvx2p' (flow.SKIP): lane t + 1 takes tap ii ^ 1's weight (must change
# the results). 0 / unset keeps the base code.
CONV_X2_WORD = os.environ.get("SGLANG_K31_KDA_KFLOW_CONV_X2", "")
assert CONV_X2_WORD in ("", "0", "1"), "SGLANG_K31_KDA_KFLOW_CONV_X2 must be 0 or 1"
CONV_X2 = int(CONV_X2_WORD == "1")
_CONV_X2_BUILT = set()
# wkda KFWPF v0.1 (12-08 PST, Claude Code; ours, not vLLM code; internal only, rule 25; RIG ONLY until its unit passes):
# SGLANG_K31_KDA_KFLOW_CONV_WPF = 1 loads the conv runtime loop's (ROLL bit 8, with CONV_PF) per-part conv weights one part ahead in
# registers: same values into the same fma chain, bit-identical. Rig-only plant 'wpfp' (flow.SKIP): weight ii ^ 1 (must change the
# results). 0 / unset keeps the base code.
CONV_WPF_WORD = os.environ.get("SGLANG_K31_KDA_KFLOW_CONV_WPF", "")
assert CONV_WPF_WORD in ("", "0", "1"), "SGLANG_K31_KDA_KFLOW_CONV_WPF must be 0 or 1"
CONV_WPF = int(CONV_WPF_WORD == "1")
_CONV_WPF_BUILT = set()
# wkda KFXL v0.1 (12-04 PST, Claude Code; ours, not vLLM code; internal only, rule 25; RIG ONLY until a unit passes):
# SGLANG_K31_KDA_KFLOW_BSUM_KX = 1 stores prep_item's block-sum terms in a level-1 kind-XOR layout (fused kernel, tokens 8,
# ROLL bit 4): coupling pair (t, s), s <= t, j = t (t + 1) / 2 + s, holds k_s R_ts k_t (k_t^2 at s = t) in row j + (j & 48) and
# k_s R_ts q_t 16 rows later; a lane with bit 4 set computes both with q_t / k_t swapped (one select pair a token for every s),
# so the first butterfly stage (lanes xor 16) keeps values[i] and sends values[i + 16] with no selects for those 36 pairs
# (scatter_reduce_kx). Same products, same adds in the same tree: every block sum keeps its bits; the consumers read the
# new rows (kx_row; coupling rows from the ROLL bit-4 decode). 0 / unset keeps the base code.
BSUM_KX_WORD = os.environ.get("SGLANG_K31_KDA_KFLOW_BSUM_KX", "")
assert BSUM_KX_WORD in ("", "0", "1"), "SGLANG_K31_KDA_KFLOW_BSUM_KX must be 0 or 1"
BSUM_KX = int(BSUM_KX_WORD == "1")
_BSUM_KX_BUILT = set()
# wkda KFUNI v0.1 (12-04 PST, Claude Code; internal only, rule 25; RIG ONLY until a unit passes). Ported from weizha Hecate overlay
# dh-9af1cc5973 (unpublished), flow.py (vLLM KdaFlow UNI, KDA-3), read 2026-12-04. SGLANG_K31_KDA_KFLOW_UNI = 1 computes prep_item's
# 32 channel-uniform factors (the 8 q and 8 k norm factors 1 / sqrt(s + 1e-6), the 8 fold factors rsqrt(s + 1e-6), the previous
# item's 8 RMSNorm factors 1 / sqrt(s / 128 + eps)) once a warp: lane l reads its one block-sum row (uni_row: kx_row's rows, so the
# BSUM_KX layout when that word is on) and computes value l with the per-thread forms' ops (quad_sum; + 1e-6; the RMSNorm's
# s * 1/128 + eps as one FFMA, finish's fma2 lanes); the warp reads them by SHFL.IDX; finish_uni uses the factors with finish's
# products (KFP2X bit-256 pairing kept). Fused kernel, tokens 8 only; no shared-memory store added. Rig plant 'unip' (flow.SKIP):
# the base rows even with BSUM_KX on. 0 / unset keeps the base code.
UNI_WORD = os.environ.get("SGLANG_K31_KDA_KFLOW_UNI", "")
assert UNI_WORD in ("", "0", "1"), "SGLANG_K31_KDA_KFLOW_UNI must be 0 or 1"
UNI = int(UNI_WORD == "1")
_UNI_BUILT = set()
# wkda KFGDS v0.1 (12-04 PST, Claude Code; internal only, rule 25; RIG ONLY until a unit passes). The residual of vLLM's GROLL (KDAFLOW-4),
# ported from weizha Hecate overlay dh-9af1cc5973 (unpublished), flow.py gate_projection_loop, read 2026-12-04; this form is ours.
# SGLANG_K31_KDA_KFLOW_GDS = 1: gate_projection's runtime item loop (ROLL bit 64) stores each item's raw gates to shared memory as
# they are computed (runtime item index) instead of holding them in a register array placed by select on static indices (bit 128;
# bit 64 alone: runtime index, local memory) for a static store loop, and drops the CTA barrier before that loop. raw is its own
# allocation (it overlays neither the F_A scratch over qkvd / fu_s nor the F_B rows in the last page slot), so no WAR hazard needs that
# barrier; the caller's barrier after the projection orders the stores before every read (prep_item). Same MMAs in the same order,
# same BF16 rounding: bit-identical. Fused kernel, tokens 8, ROLL bit 64 only. Rig plant 'gdsp' (flow.SKIP): features f and f ^ 8
# swapped in the direct store (must change the outputs). 0 / unset keeps the base code (const_expr: same SASS).
GDS_WORD = os.environ.get("SGLANG_K31_KDA_KFLOW_GDS", "")
assert GDS_WORD in ("", "0", "1"), "SGLANG_K31_KDA_KFLOW_GDS must be 0 or 1"
GDS = int(GDS_WORD == "1")
_GDS_BUILT = set()
# wkda KFW2 v0.1 (12-04 PST, Claude Code; internal only, rule 25; RIG ONLY until a unit passes). The idea is vLLM's WARM2 (weizha Hecate
# overlay dh-9af1cc5973 (unpublished), flow.py l.240-249 / l.1570-1660, read 2026-12-04); this form is ours. SGLANG_K31_KDA_KFLOW_WARM2 =
# C (a request cap; 0 / unset: off): on the fused kernel with the TC scan (SCAN_TC, tokens 8) at 0 < requests per rank <= C (static at
# build), item 0 of each group (slot > 0) runs the scan + solve code twice through one runtime loop: a dry pass before the page wait
# (group 0: scan_tc_item with one key pass; group 1: solve), then the real pass after it. Purpose: instruction-cache warm-up (the two
# groups fetch the scan and solve code in parallel before either needs it). The dry pass stores nothing: no checkpoint store, no
# transpose-tile store into the page slot, no correction record, no refill, no pm update. Its page-row and tile loads read slot s while
# that slot's bulk copy may still be in flight: their values reach only the dry pass's registers (no branch, address or store depends
# on them) and the real pass recomputes every value it keeps after the mbarrier wait (zeroed accumulators; vals / po rewritten).
# Rig plant 'w2p' (flow.SKIP): the dry pass's transpose-tile stores stay on. 0 / unset keeps the base code (const_expr: same SASS).
# KFW2 v0.2 (wkda WKDAR200.38): group 0 waits for its page before its dry scan, so every page read follows the slot's mbarrier wait
# (v0.1's dry-scan loads raced the slot's bulk copy: PTX 8.7.1 data race, mixed-size under 8.7.2). Group 1's dry solve (no page
# access) still runs before its wait; the real pass's second wait on the same completed phase returns at once (the slot's other
# barrier carries the next generation). SGLANG_K31_KDA_KFLOW_WARM2_UNSOUND_PREWAIT = 1 (rig only, default off): v0.1's placement.
WARM2_PREWAIT_WORD = os.environ.get("SGLANG_K31_KDA_KFLOW_WARM2_UNSOUND_PREWAIT", "")
assert WARM2_PREWAIT_WORD in ("", "0", "1"), "SGLANG_K31_KDA_KFLOW_WARM2_UNSOUND_PREWAIT must be 0 or 1"
WARM2_PREWAIT = int(WARM2_PREWAIT_WORD == "1")
WARM2_WORD = os.environ.get("SGLANG_K31_KDA_KFLOW_WARM2", "")
# KFW2 v0.3 (wkda WKDAR200.39): 'L:C' = the dry pass at L <= requests <= C (a band; U-KFW2B: costs at n 10 / 12, saves at n 46 / 48);
# 'C' alone = 'L:C' with L = 1 (v0.2's meaning).
_W2 = WARM2_WORD.split(":") if WARM2_WORD else []
assert WARM2_WORD == "" or (len(_W2) in (1, 2) and all(x.isdigit() for x in _W2)), \
    "SGLANG_K31_KDA_KFLOW_WARM2 must be C or L:C (integers >= 0)"
WARM2 = int(_W2[-1]) if _W2 else 0
WARM2_MIN = int(_W2[0]) if len(_W2) == 2 else 1
assert WARM2 == 0 or 1 <= WARM2_MIN <= WARM2, "SGLANG_K31_KDA_KFLOW_WARM2 = L:C needs 1 <= L <= C"
_WARM2_BUILT = set()
_SCAN_RD_BUILT = set()
# wkda KFH v0.2 (12-01 PST, Claude Code; ours, not vLLM code; internal only, rule 25): ROLL bit 8 (prep's conv + SiLU as a
# runtime loop over q / k / v) shrinks the fused item loop's code; bit-identical (same operations on the same values). 0..15; the
# split kernels keep 5.
# wkda KFST v0.1 (12-01 PST, Claude Code; ours, not vLLM code; internal only, rule 25): ROLL bit 32 issues stage_item's gate and
# q / k / v row copies as runtime token loops (same bulk copies on the same mbarrier, same expect_tx total; about 8 KB less code,
# KFSASS3). 0..63. Bit 32 needs GROUP_THREADS 128 (threads 32 / 64 / 96 issue the parts).
# wkda KFGP v0.1 (12-01 PST, Claude Code; ours, not vLLM code; internal only, rule 25): ROLL bit 64 runs gate_projection's item
# loop as a runtime loop (results by runtime index, local memory); 64 | 128 places them by select on static indices instead. 0..255.
# wkda KFQO v0.1 (12-01 PST, Claude Code; ours, not vLLM code; internal only, rule 25): ROLL bit 256 runs quantize_outputs'
# quantize loop as a runtime loop over the rounds the CTA fills (held values by runtime index, local memory); 256 | 512 places them
# by select on static indices instead. 0..1023.
assert 0 <= ROLL <= 1023, ROLL
assert not ROLL & 32 or GROUP_THREADS == 128, GROUP_THREADS
assert not ROLL & 128 or ROLL & 64, ROLL
assert not ROLL & 512 or ROLL & 256, ROLL
_ROLL_BUILT = set()
# wkda KFFG v0.1 (12-03 PST, Claude Code; ours, not vLLM code; internal only, rule 25): SGLANG_K31_KDA_KFLOW_FOLD_GUARD = 1 | 2
# skips the scan fold's token groups (2 | 4 tokens) whose tokens are all >= pending (exact zero terms on the chain's start);
# KFRD path only. Bit-identical. Rig-only plant token 'ffgp' guards on lowest + 1 < pending (outputs must differ).
FOLD_GUARD = int(os.environ.get("SGLANG_K31_KDA_KFLOW_FOLD_GUARD", "") or 0)
assert FOLD_GUARD in (0, 1, 2), "SGLANG_K31_KDA_KFLOW_FOLD_GUARD must be 0, 1 or 2"
_FOLD_GUARD_BUILT = set()
# wkda KFQG v0.1 (12-03 PST, Claude Code; ours, not vLLM code; internal only, rule 25): SGLANG_K31_KDA_KFLOW_QO_GUARD = 1 skips
# quantize_outputs' unrolled quantize rounds that no lane of the CTA fills (r * THREADS >= count * units, a CTA-uniform
# branch, so quantize8_plain's shuffles stay converged); 3 also skips their load rounds. Filled rounds run the same code and
# empty rounds stored nothing before: bit-identical. Fused MX build only; not with ROLL bit 256. Rig-only plant token 'qgp'
# guards on the next round's start (skips the CTA's last filled round r >= 1: the digests must differ).
QO_GUARD = int(os.environ.get("SGLANG_K31_KDA_KFLOW_QO_GUARD", "") or 0)
assert QO_GUARD in (0, 1, 3), "SGLANG_K31_KDA_KFLOW_QO_GUARD must be 0, 1 or 3"
_QO_GUARD_BUILT = set()
# wkda KFQR v0.1 (12-07 PST, Claude Code; ours, not vLLM code; internal only, rule 25; RIG ONLY until a unit passes):
# SGLANG_K31_KDA_KFLOW_QO_FORM selects the form of the fused MX kernel's quantize pass: 0 / unset today's code; 1 (KR) a CTA that fills
# one round (count * units <= THREADS, CTA-uniform) runs the ROLL 256 | 512 rolled loop, others today's unrolled rounds; 2 (K1) the same
# branch before any load, a one-round CTA loads / quantizes / stores round 0 only; 3 (QS) a select-free runtime loop over the rounds the
# CTA fills, the next round's load issued before the current round's quantize; 4 (H4, v0.2) form 2 for one-round CTAs, else form 3.
# Bit-identical. Not with ROLL bit 256. Rig-only plant 'qfp' (flow.SKIP): forms 2-4 drop the CTA's last 4 lanes' stores.
QO_FORM = int(os.environ.get("SGLANG_K31_KDA_KFLOW_QO_FORM", "") or 0)
assert QO_FORM in (0, 1, 2, 3, 4), "SGLANG_K31_KDA_KFLOW_QO_FORM must be 0, 1, 2, 3 or 4"
_QO_FORM_BUILT = set()
# wkda KFPLR v0.3 (12-07 PST, Claude Code; ours, not vLLM code; internal only, rule 25; RIG ONLY until U-KFPLRU passes):
# SGLANG_K31_KDA_KFLOW_PLOOP = 1: load_page issues its PAGE_BYTES // COPY_BYTES quarter copies from one runtime loop (unroll=1)
# instead of one inlined load_quarter per quarter, at the call sites SGLANG_K31_KDA_KFLOW_PLOOP_SITES names (mask: 1 release_slot,
# the in-loop refill; 2 the last slot after the gate projection; 4 the prologue / split pre-wait pages; unset = 7). Served value:
# PLOOP 1 + PLOOP_SITES 6. Same thread, same order, same arrive.expect_tx bytes and bulk copies: no synchronization edge changes.
# Bit-identical. PLOOP 0 / unset: today's code.
PLOOP = int(os.environ.get("SGLANG_K31_KDA_KFLOW_PLOOP", "") or 0)
assert PLOOP in (0, 1), "SGLANG_K31_KDA_KFLOW_PLOOP must be 0 or 1 (KFPLR v0.3)"
PLOOP_SITES = int(os.environ.get("SGLANG_K31_KDA_KFLOW_PLOOP_SITES", "") or 7)
assert 1 <= PLOOP_SITES <= 7, "SGLANG_K31_KDA_KFLOW_PLOOP_SITES must be 1..7 (KFPLR v0.3)"
_PLOOP_BUILT = set()
# wkda KFW0 v0.2 (12-07 PST, Claude Code; ours, not vLLM code; internal only, rule 25): SGLANG_K31_KDA_KFLOW_W0OFF = mask, the
# fused body only: 1 the prologue page burst and 2 the last slot's page are issued by group 1's four warps' lane 0, one quarter
# each (the refill's per-warp form) instead of thread 0. Same copies, bytes and arrival counts; no new synchronization edge
# (U-KFPRO: warp 0 carried this issue work serially; U-KFW0B: 3 saves in the served order). 0 / unset: today's code.
# Bit-identical. Rig-only plant 'w0p' (flow.SKIP; never served): each such quarter copy reads the page's next quarter.
W0OFF = int(os.environ.get("SGLANG_K31_KDA_KFLOW_W0OFF", "") or 0)
assert 0 <= W0OFF <= 3, "SGLANG_K31_KDA_KFLOW_W0OFF must be 0..3 (KFW0 v0.2)"
_W0OFF_BUILT = set()
# Phase split (KDAFLOW2): at these verify lengths (even q) the prep runs in its own
# kernel ahead of the scan (``prep_kernel``: one 128-thread CTA per (request, head) item,
# PREP_CTAS_PER_SM resident per SM), which leaves each item's scan operands in a global
# scratch (the last operand, ``split_words`` FP32 words per item); the persistent kernel
# then streams them in (two blocks per group) and runs only the scan, the solve and the
# gated norm (``finish_alone``: the same reduction trees). Same operations, same order:
# bit-identical. In step the prep is latency-bound on one warp per scheduler and group,
# serial over the group's items, and at q8 its 28.8 KB push the item loop past the
# instruction cache (KDAFLOW2, Hecate 2026-11-27). On at q8 (``split_for`` limits it
# to one prep wave: B <= 26 at 24 heads / 212 SMs); q4 / q6 stay fused (a second-wave
# prep CTA faults there, cause open).
SPLIT_TOKENS = (8,)
PREP_CTAS_PER_SM = 3  # prep CTAs resident per SM (smem ~70 KB, <= 168 registers)
# Diagnostics (benchmarks only): which split kernels launch ("prep", "scan" or both).
SPLIT_LAUNCH = ("prep", "scan")

# wkda KFNS v0.1 (12-01 PST, Claude Code; ours, not vLLM code; internal only, rule 25): SGLANG_K31_KDA_KFLOW_FUSED_MAX_N = N
# keeps q8 steps of at most N requests on the fused kernel (no phase split); 0 / unset keeps the rule above unchanged. The
# two forms run the same operations in the same order (bit-identical, U-KFNS). Behind an in-proj-like GEMM with graph
# replay the fused form was 3.28 us a layer faster at n16 (U-KFD2, Rhea 12-01); the served step decides (LOO arm).
FUSED_MAX_N = int(os.environ.get("SGLANG_K31_KDA_KFLOW_FUSED_MAX_N", "0") or 0)
# wkda KFSZ v0.1 (12-02 PST, Claude Code; ours, not vLLM code; internal only, rule 25): SGLANG_K31_KDA_KFLOW_PREP_SWZ = 1 stores
# the split prep's F_B rows and F_A rows in shared memory with the 16-byte chunk index rotated by (row mod 8), and its gate
# projection reads them back the same way. Its fragment loads read 8 rows (256 B apart) at one column: row-major they hit the
# same 8 banks (8 wavefronts an LDS.64), rotated they spread over all 32 (2). Same values into the same registers, same MMA
# order: bit-identical. 0 / unset keeps the row-major layout; the fused kernel keeps it always. Rig (U-KFGC, Rhea 12-01): the
# split prep's gate projection costs 1.7 / 2.8 / 3.4 / 3.7 us a layer at n 16 / 32 / 44 / 46 (skip arm, CPKO).
PREP_SWZ_WORD = os.environ.get("SGLANG_K31_KDA_KFLOW_PREP_SWZ", "")
assert PREP_SWZ_WORD in ("", "0", "1"), "SGLANG_K31_KDA_KFLOW_PREP_SWZ must be 0 or 1"
PREP_SWZ = PREP_SWZ_WORD == "1"
_PREP_SWZ_BUILT = set()
# wkda KFGD GR v0.1 (12-02 PST, Claude Code; ours, not vLLM code; internal only, rule 25): SGLANG_K31_KDA_KFLOW_PREP_GR = 1 makes
# the split prep load its gate projection's F_B MMA fragments (static weights) from global memory straight into registers before
# the PDL wait, instead of staging the F_B rows in shared memory by cp.async and reading them back by LDS. Same words in the same
# registers, same MMA order: bit-identical. Only static weights are read before griddepcontrol.wait, as the staged rows were.
# 0 / unset keeps the staging; the fused kernel keeps it always. Rig (U-KFGX, Rhea 12-02, CPKO): F_B fragments without LDS were
# 0.6 / 1.1 / 1.1 us a layer faster at n 16 / 32 / 46.
PREP_GR_WORD = os.environ.get("SGLANG_K31_KDA_KFLOW_PREP_GR", "")
assert PREP_GR_WORD in ("", "0", "1"), "SGLANG_K31_KDA_KFLOW_PREP_GR must be 0 or 1"
PREP_GR = PREP_GR_WORD == "1"
_PREP_GR_BUILT = set()
assert not (PREP_GR and ROLL_SPLIT & 64), "KFGD GR v0.1 preloads the unrolled gate path only (ROLL_SPLIT bit 64 off)"
assert not (PREP_SWZ and ROLL_SPLIT & 64), "KFSZ v0.1 swizzles gate_projection's unrolled read path only (ROLL_SPLIT bit 64 must be off)"

# wkda KFSA v0.1 (12-01 PST, Claude Code; ours, not vLLM code; internal only, rule 25): SGLANG_K31_KDA_KFLOW_SPLIT_ALL = 1 routes
# the q8 phase split beyond one wave of prep CTAs, up to SPLIT_ALL_ROWS items (heads x requests: n <= 85 at 24 heads); 0 / unset
# keeps the one-wave rule above. The prep grid runs its items in more waves and the scan reads scratch row = item, so the shared
# scratch holds split_rows(sms) rows (2048 x split_words(8) x 4 B = 47.7 MB a device at q8 instead of 14.8 MB). Same operations
# in the same order: bit-identical (U-KFSA). Behind the o_proj (CPKO) the split beat fused by 1.0-3.1 us a layer at n 32 / 46
# (U-KFSN, U-KFSC, Rhea 12-01); the served step decides (LOO arm).
SPLIT_ALL_ROWS = 2048
_SPLIT_ALL_WORD = os.environ.get("SGLANG_K31_KDA_KFLOW_SPLIT_ALL", "0") or "0"
if _SPLIT_ALL_WORD not in ("0", "1"):
    raise ValueError(f"SGLANG_K31_KDA_KFLOW_SPLIT_ALL must be 0 or 1, got {_SPLIT_ALL_WORD!r}")
SPLIT_ALL = _SPLIT_ALL_WORD == "1"


def split_rows(sms):
    """Rows of the split scratch, which is also ``split_for``'s item bound: one wave of
    prep CTAs, or SPLIT_ALL_ROWS (if larger) under KFSA."""
    one_wave = PREP_CTAS_PER_SM * sms
    return max(one_wave, SPLIT_ALL_ROWS) if SPLIT_ALL else one_wave
# wkda KFSB v0.1 (12-02 PST, Claude Code; ours, not vLLM code; internal only, rule 25): SGLANG_K31_KDA_KFLOW_FUSED_SWZ = 1 lays
# out the fused kernel's gate-projection buffers so its shared accesses spread over all 32 banks: F_B rows (the host passes a
# copy whose row r has 32-byte unit u at unit (u + r % 8) % 8: swz_rows / fb_operand, called by KfpVerify), F_A rows (32-byte
# units rotated by the token row t) and the raw gates (16-byte chunks rotated by t // 2); every writer and reader matched, so the
# values and the MMA order are unchanged (bit-identical). Row-major they hit 8 of 32 banks (LDS.64: 8 wavefronts, not 2; raw
# STS.U16: 4-way). Split builds keep row-major. 0 / unset keeps the base code. Rig (U-KFGZ, Rhea 12-02): a timing fake of a
# conflict-free layout saved 1.0-1.2 us a layer at n 32-84 (bound). F_B's rotated copy is made once per weight outside graph
# capture; a weight reload while CUDA graphs replay is not followed (our serving loads weights once).
FUSED_SWZ_WORD = os.environ.get("SGLANG_K31_KDA_KFLOW_FUSED_SWZ", "")
assert FUSED_SWZ_WORD in ("", "0", "1"), "SGLANG_K31_KDA_KFLOW_FUSED_SWZ must be 0 or 1"
FUSED_SWZ = FUSED_SWZ_WORD == "1"
_FUSED_SWZ_BUILT = set()
# wkda KFP2X v0.1 (12-03 PST, Claude Code; ours, not vLLM code; internal only, rule 25): SGLANG_K31_KDA_KFLOW_PREP_X2 = <mask>
# pairs independent FP32 multiplies / adds of prep_item as packed f32x2 instructions (mul.rn / add.rn .f32x2: two IEEE
# round-to-nearest ops in one instruction, the same operands per lane): bit-identical, fewer SASS instructions in a phase that
# runs at the instruction-fetch rate (U-KFPTS, Rhea 12-03: about 3.4 clk a SASS instruction alone). Bits: 1 block-sum squares,
# 2 butterfly adds, 4 decays, 8 decay ratios, 16 couplings, 32 quad sums, 64 scan-vector products. 0 / unset keeps the base
# code. Rig-only plant token 'x2p' (flow.SKIP) pairs the quad sums in a wrong order (r0 + r1, r2 + r3).
PREP_X2 = int(os.environ.get("SGLANG_K31_KDA_KFLOW_PREP_X2", "") or 0)
# v0.2 (WKDAR166.10, 12-03 PST): bits 128 SiLU pairs (+ decay2's quotients with bit 4), 256 finish pairs, 512 transposed
# butterfly adds paired (scan_half, scan_halves; q5..q8). Same IEEE ops on the same operands per lane: bit-identical.
assert 0 <= PREP_X2 < 1024, "SGLANG_K31_KDA_KFLOW_PREP_X2 must be a mask in [0, 1023]"
# wkda KFPS v0.1 (12-03 PST, Claude Code; ours, not vLLM code; internal only, rule 25): SGLANG_K31_KDA_KFLOW_PEND_SEL = mask makes
# prep_item's two pending-guarded token loops branch-free (U-KFTS3 / sass_lat desk: each runs one dynamic branch a token, so ptxas
# cannot overlap the tokens' shared loads and MUFU, about 60-95 cycles a pending token on one warp). Bit 1: the commit's record rows
# (old keys, old gates, fu_s) are loaded for every token t and kept by select (t < pending); rows t >= pending are read from the
# same completed stage copy (all T rows) and discarded. Bit 2: the fold's per-token norms (quad sums, rsqrt, x old key) are computed
# for every token, then the reverse chain keeps w_t and final_decay by select. Same operations on the same operands for every
# t < pending, the same values (+0, unchanged final_decay) otherwise: bit-identical. 0 / unset keeps the base code.
# v0.2 (WKDAR167.11): bit 4 loads every token's staged gate and raw gate before the decay head's first store; bit 8 loads every
# token's record rows before the first fu_s store (then bit 1's selects; 8 implies 1). The loaded buffers (gs, raw, kgs, uss) and
# the stored ones (g_s, kgo, v_s, fu_s) are disjoint allocations, so only the issue order changes: bit-identical.
PEND_SEL = int(os.environ.get("SGLANG_K31_KDA_KFLOW_PEND_SEL", "") or 0)
assert 0 <= PEND_SEL < 16, "SGLANG_K31_KDA_KFLOW_PEND_SEL must be a mask in [0, 15]"
_PEND_SEL_BUILT = set()
# wkda KFPC v0.1 (12-03 PST, Claude Code; ours, not vLLM code; internal only, rule 25): SGLANG_K31_KDA_KFLOW_PREP_CUT = mask removes
# prep_item instructions without changing any output bit (U-KFBSI2: at n 46 each prep instruction costs about 0.54 us a layer per
# 100). Bit 1: decay2 (KFP2X bit 4) takes 1 / d as rcp.approx.ftz(d) without div_full's overflow guard. For d <= 2^126 the guard is
# off and the operations are the same; for d > 2^126 the guarded quotient is a denormal or 0 and the unguarded one is 0, and both
# end in ex2.approx.ftz of +-0 or a product of magnitude below 2^-120 at the served lower bound, which is 1.0 (checked exhaustively
# over every d > 2^126 on the GPU, U-KFPCT step G). Bit 2: the KFH conv loop (ROLL bit 8) places each part's outputs by register
# rotation (q <- k, k <- v, v <- new) instead of three selects a token. Bit 4 (fused builds only): the old key / old gate rows are
# kept unmasked; every consumer of a row t >= pending is masked downstream (the fold's selects or branches; each block-sum total is
# its own reduction), so every output is the same bits. Bit 8 (fused builds only): this item's output gates are read from the
# staged gs rows instead of the g_s copy (the same BF16 bits; gs is rewritten only by the next stage, issued after the group sync).
# 0 / unset keeps the base code.
PREP_CUT = int(os.environ.get("SGLANG_K31_KDA_KFLOW_PREP_CUT", "") or 0)
assert 0 <= PREP_CUT < 16, "SGLANG_K31_KDA_KFLOW_PREP_CUT must be a mask in [0, 15]"
_PREP_CUT_BUILT = set()
# wkda KFSPF v0.1 (12-03 PST, Claude Code; ours, not vLLM code; internal only, rule 25): SGLANG_K31_KDA_KFLOW_SCAN_PF = mask changes
# when the scan chunk body's at-once shared loads issue and how the runtime halves loop carries its rows, without changing any output
# bit (the same loads at the same addresses, the same FMAs, shuffles and adds in the same order). Bits 1 / 2 / 4 apply to the served
# scan form only (q 8, SCAN_RD=1, FOLD_GUARD=2): bit 1 issues the chunk's 4 page rows at the chunk top, before the fold; bit 2 issues
# the first fold-weight quad of each token group early (group 0's prefetched for the next chunk during this chunk's dot and carried
# in registers over the runtime chunk loop, group 1's at the chunk top); bit 4 does that for all 4 quads (excludes bit 2). Bit 8
# (runtime halves loop, ROLL bit 2): one carried row set instead of red[2][2q]; half 1 does the cross-half combine at its end.
# 0 / unset keeps the base code.
SCAN_PF = int(os.environ.get("SGLANG_K31_KDA_KFLOW_SCAN_PF", "") or 0)
assert 0 <= SCAN_PF < 16 and SCAN_PF & 6 != 6, "SGLANG_K31_KDA_KFLOW_SCAN_PF must be a mask in [0, 15] without both 2 and 4"
_SCAN_PF_BUILT = set()
# wkda KFTC v0.1 (12-03 PST, Claude Code; ours, not vLLM code; internal only, rule 25; RIG ONLY): SGLANG_K31_KDA_KFLOW_SCAN_TC = 1
# runs the q8 scan's dot as a 3xTF32 mma.sync dot (prep stores the scan vectors in A-fragment order; the scan takes rows 32 w + 8 j +
# g and keys 16 kp + 4 t + [0, 4) a lane; outputs to the served lane order through the warp's page quarter). The fold and the
# checkpoint stores keep the served bits; the dot sums change rounding (rule 7: rig-only until a serving ruling). 0 / unset = the word.
# wkda KFTC v0.2 (12-04 PST, Claude Code; RIG ONLY): SGLANG_K31_KDA_KFLOW_SCAN_TC = 2 = KFTC with the cheap hi / lo split (hi
# cvt.rn.satfinite, lo the raw bits of x - hi; U-KFCVT / U-KFTSP; tmp/r20017/mk_kftc2_rig.py). 1 keeps v0.1 (cvt.rna both).
SCAN_TC_WORD = os.environ.get("SGLANG_K31_KDA_KFLOW_SCAN_TC", "")
assert SCAN_TC_WORD in ("", "0", "1", "2"), "SGLANG_K31_KDA_KFLOW_SCAN_TC must be 0, 1 or 2"
SCAN_TC = SCAN_TC_WORD in ("1", "2")
SCAN_TC_V = 2 if SCAN_TC_WORD == "2" else 1
_SCAN_TC_BUILT = set()
# wkda KFTF v0.1 (12-05 PST, Claude Code; ours, not vLLM code; internal only, rule 25; RIG ONLY until its correctness unit passes and
# the LEAD reads P-1 PREC-O8 for it): SGLANG_K31_KDA_KFLOW_FOLD_TC = 1 runs the q8 TC scan's fold (the pending commit's rank-8 state
# update) as 3xTF32 mma.sync m16n8k8 (m = the lane's state rows, n = its keys, k = the 8 tokens; the accumulator is the fold's register
# layout, no shuffles) instead of the FFMA2 fold. Needs SCAN_TC 2; engages at tokens 8, fused and split builds. Not bit-identical
# (tensor-core FP32 accumulation of 3xTF32 products). 0 / unset = the word's code. Rig-only plants: tcfplant_lo, tcfplant_frag.
FOLD_TC = int(os.environ.get("SGLANG_K31_KDA_KFLOW_FOLD_TC", "") or 0)
assert FOLD_TC in (0, 1), "SGLANG_K31_KDA_KFLOW_FOLD_TC must be 0 or 1"
assert not FOLD_TC or SCAN_TC_WORD == "2", "SGLANG_K31_KDA_KFLOW_FOLD_TC=1 needs SGLANG_K31_KDA_KFLOW_SCAN_TC=2 (KFTC v0.2)"
_FOLD_TC_BUILT = set()
_PREP_X2_BUILT = set()


@asm((Float32, Float32), pure=True)
def add2(a, b):
    """Lanewise a + b of FP32 pairs in one packed instruction (IEEE round-to-nearest per lane; KFP2X)."""
    code = "{ .reg .b64 a,b,d; mov.b64 a,{$2,$3}; mov.b64 b,{$4,$5}; "
    code += "add.rn.f32x2 d,a,b; mov.b64 {$0,$1},d; }"
    return code, "=f,=f,f,f,f,f", (*a, *b)


@asm(Float32, pure=True)
def ex2_ftz(value):
    """triton_exp's ex2 alone (its multiply by log2 e done by the caller, paired; KFP2X)."""
    return "ex2.approx.ftz.f32 $0,$1;", "=f,f", (value,)


@asm((Float32, Float32), pure=True)
def div_full2(n, d):
    """div_full of two lanes (KFP2X bit 128): per lane the same setp, predicated scaling and rcp.approx.ftz; the two final
    products a * r in one mul.rn.f32x2 (the scalar mul.f32 rounds to nearest; its product feeds no add at any caller, so it
    is not contracted)."""
    code = "{ .reg .f32 a0,a1,b0,b1,r0,r1; .reg .pred p0,p1; .reg .b64 A,R,D; "
    code += "mov.f32 a0,$2; mov.f32 a1,$3; mov.f32 b0,$4; mov.f32 b1,$5; "
    code += "setp.gt.f32 p0,b0,0f7E800000; @p0 mul.f32 a0,a0,0f3E800000; @p0 mul.f32 b0,b0,0f3E800000; "
    code += "setp.gt.f32 p1,b1,0f7E800000; @p1 mul.f32 a1,a1,0f3E800000; @p1 mul.f32 b1,b1,0f3E800000; "
    code += "rcp.approx.ftz.f32 r0,b0; rcp.approx.ftz.f32 r1,b1; "
    code += "mov.b64 A,{a0,a1}; mov.b64 R,{r0,r1}; mul.rn.f32x2 D,A,R; mov.b64 {$0,$1},D; }"
    return code, "=f,=f,f,f,f,f", (*n, *d)


@asm((Float32, Float32), pure=True)
def rcp2(d):
    """KFPC bit 1: 1 / d of two lanes as rcp.approx.ftz.f32 each: div_full(1, d)'s operations when its overflow guard is off
    (the final product 1 * r is exact, so it is dropped)."""
    return "rcp.approx.ftz.f32 $0,$2; rcp.approx.ftz.f32 $1,$3;", "=f,=f,f,f", (*d,)


@asm((Float32, Float32), pure=True)
def bf16_round2(a):
    """Float32(BFloat16(x)) of two lanes (KFP2X bit 128): one cvt.rn.bf16x2.f32 (lane 1 into the high half), each half
    widened exactly."""
    code = "{ .reg .b32 p,l,h; cvt.rn.bf16x2.f32 p,$3,$2; shl.b32 l,p,16; and.b32 h,p,0xFFFF0000; "
    code += "mov.b32 $0,l; mov.b32 $1,h; }"
    return code, "=f,=f,f,f", (*a,)


@cute.jit
def scatter_reduce_x2(values, lane, count: cutlass.Constexpr[int]):
    """primitives.scatter_reduce with each stage's independent adds paired (add.rn.f32x2): every add keeps its operands
    (keep + received), so every total is the same bits (KFP2X bit 2)."""
    selected = Int32(0)
    for stage in cutlass.range_constexpr(5):
        offset = 16 >> stage
        remaining = max(count >> stage, 1)
        if cutlass.const_expr(remaining > 1):
            half = remaining // 2
            upper = (lane & offset) != 0
            keeps = []
            gots = []
            for i in cutlass.range_constexpr(half):
                send = values[i] if upper else values[i + half]
                keep = values[i + half] if upper else values[i]
                keeps.append(keep)
                gots.append(cute.arch.shuffle_sync_bfly(send, offset))
            for i in cutlass.range_constexpr(half // 2):
                values[2 * i], values[2 * i + 1] = add2((keeps[2 * i], keeps[2 * i + 1]), (gots[2 * i], gots[2 * i + 1]))
            if cutlass.const_expr(half % 2 == 1):
                values[half - 1] = keeps[half - 1] + gots[half - 1]
            if upper:
                selected += half
        else:
            values[0] += cute.arch.shuffle_sync_bfly(values[0], offset)
    return values[0], selected


@cute.jit
def scatter_reduce_kx(values, lane, count: cutlass.Constexpr[int], swap0: cutlass.Constexpr[int]):
    """wkda KFXL v0.1: scatter_reduce_x2 whose first stage (lanes xor 16) keeps values[i] and sends values[i + half] with no
    selects for i < swap0: the caller stored those pairs kind-XOR (a lane with bit 4 set holds pair i swapped), so each lane keeps
    the term scatter_reduce_x2 keeps and sends its partner the term the partner keeps there. Same adds (keep + received) of the
    same operands in the same tree: every total has the same bits at the same lane."""
    selected = Int32(0)
    for stage in cutlass.range_constexpr(5):
        offset = 16 >> stage
        remaining = max(count >> stage, 1)
        if cutlass.const_expr(remaining > 1):
            half = remaining // 2
            upper = (lane & offset) != 0
            keeps = []
            gots = []
            for i in cutlass.range_constexpr(half):
                if cutlass.const_expr(stage == 0 and i < swap0):
                    send = values[i + half]
                    keep = values[i]
                else:
                    send = values[i] if upper else values[i + half]
                    keep = values[i + half] if upper else values[i]
                keeps.append(keep)
                gots.append(cute.arch.shuffle_sync_bfly(send, offset))
            for i in cutlass.range_constexpr(half // 2):
                values[2 * i], values[2 * i + 1] = add2((keeps[2 * i], keeps[2 * i + 1]), (gots[2 * i], gots[2 * i + 1]))
            if cutlass.const_expr(half % 2 == 1):
                values[half - 1] = keeps[half - 1] + gots[half - 1]
            if upper:
                selected += half
        else:
            values[0] += cute.arch.shuffle_sync_bfly(values[0], offset)
    return values[0], selected
# wkda KFBQ v0.1 (12-03 PST, Claude Code; ours, not vLLM code; internal only, rule 25): SGLANG_K31_KDA_KFLOW_FB_FRAG = 1 (with
# FUSED_SWZ = 1, whose host path makes the copy) hands the fused kernel its F_B operand in mma.sync A-fragment order (frag_rows,
# made by fb_operand once per weight outside CUDA graph capture, like swz_rows): per head, 16-feature block b, K chunk c and lane
# (g = lane // 4, q = lane % 4) 16 bytes = F_B[16b+g][k:k+2], F_B[16b+g+8][k:k+2], F_B[16b+g][k+2:k+4], F_B[16b+g+8][k+2:k+4],
# k = 16c + 4q. The gate projection's runtime item loop (ROLL bit 64) loads each cached fragment by one 16-byte LDS (a warp reads
# 512 contiguous bytes: conflict-free) straight into the 4 words the MMA takes, instead of two 8-byte row loads whose word pairs
# ptxas copies into the operand quad before every MMA (66 MOV a warp-item in the served SASS, U-KFNS sass_W_2). Same words in
# the same MMA operands and order: bit-identical. Rig-only plant tokens (flow.SKIP): 'zfq' hands the KFBQ kernel the rotated
# row copy (swz_rows), 'fqk' swaps fragment words 1 and 2 in the kernel. 0 / unset keeps the base code.
FB_FRAG_WORD = os.environ.get("SGLANG_K31_KDA_KFLOW_FB_FRAG", "")
assert FB_FRAG_WORD in ("", "0", "1"), "SGLANG_K31_KDA_KFLOW_FB_FRAG must be 0 or 1"
FB_FRAG = FB_FRAG_WORD == "1"
assert not (FB_FRAG and not FUSED_SWZ), "SGLANG_K31_KDA_KFLOW_FB_FRAG=1 needs SGLANG_K31_KDA_KFLOW_FUSED_SWZ=1 (its host path)"
_FB_FRAG_BUILT = set()


def swz_rows(w):
    """KFSB (host): [rows, 128] BF16 rows -> a new tensor with row r's 32-byte unit u at unit (u + r % 8) % 8."""
    rows = w.shape[0]
    assert w.dim() == 2 and w.shape[1] == K and w.dtype == torch.bfloat16 and w.is_contiguous(), (tuple(w.shape), w.dtype)
    r = torch.arange(rows, device=w.device) % 8
    src = (torch.arange(8, device=w.device)[None, :] - r[:, None]) % 8  # unit p of row r holds unit (p - r % 8) % 8
    out = torch.empty_like(w)
    out.view(rows, 8, 16).copy_(torch.gather(w.view(rows, 8, 16), 1, src[:, :, None].expand(rows, 8, 16)))
    return out


def frag_rows(w):
    """KFBQ (host): [heads * 128, 128] BF16 F_B -> a new tensor of the same shape holding, per head, the fused gate
    projection's mma.sync A fragments in (block b, chunk c, lane) order: 16 B = F_B[16b+g][k:k+2], F_B[16b+g+8][k:k+2],
    F_B[16b+g][k+2:k+4], F_B[16b+g+8][k+2:k+4], g = lane // 4, k = 16c + 4 (lane % 4). Fragment (b, c) of a head starts at
    row 2 (8b + c); the lane's 16 B sit at row + lane // 16, column 8 (lane % 16)."""
    rows = w.shape[0]
    assert (w.dim() == 2 and w.shape[1] == K and rows % K == 0 and w.dtype == torch.bfloat16
            and w.is_contiguous()), (tuple(w.shape), w.dtype)
    src = w.view(rows // K, 8, 2, 8, 8, 4, 2, 2)  # head, block b, row half (g / g + 8), g, chunk c, q, word pair, element
    return src.permute(0, 1, 4, 3, 5, 6, 2, 7).contiguous().view(rows, K)


def _fb_copy(fb):
    """KFSB / KFBQ (host): the fused kernel's F_B copy: fragment order under FB_FRAG (rig plant 'zfq': the rotated rows
    instead, must change the results), else the rotated rows."""
    if FB_FRAG and "zfq" not in SKIP:
        return frag_rows(fb)
    return swz_rows(fb)


def fb_operand(owner, fb, tokens, heads, rows, device):
    """KFSB (host): the F_B operand of a KdaFlow launch at ``rows``: under FUSED_SWZ and a fused build (``split_for`` as
    make_core decides it), F_B's rotated copy (swz_rows), made once per weight on ``owner`` outside CUDA graph capture and
    refilled in place when ``fb`` changed in place before an eager call; else ``fb``."""
    if not FUSED_SWZ:
        return fb
    requests = rows // tokens
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    if split_for(tokens, heads * requests, sms, requests):
        return fb
    if "zfb" in SKIP:  # unit plant only: the fused build reads rotated rows of an unrotated F_B (must change the results)
        return fb
    hit = getattr(owner, "_kfsb_fb", None)
    if hit is not None and hit[0] is fb and hit[1] == fb._version:
        return hit[2]
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("KFSB: F_B's rotated copy is made outside CUDA graph capture (run one eager step first)")
    if hit is not None and hit[0] is fb:
        hit[2].copy_(_fb_copy(fb))  # KFBQ v0.1: fragment order under FB_FRAG
        hit[1] = fb._version
        return hit[2]
    owner._kfsb_fb = [fb, fb._version, _fb_copy(fb)]  # KFBQ v0.1: fragment order under FB_FRAG
    return owner._kfsb_fb[2]


def split_for(tokens, items, sms, requests=None):
    """Whether the phase split serves ``items`` (heads x requests) at verify length
    ``tokens``: q8 in SPLIT_TOKENS, and every item's prep in the first wave of prep
    CTAs (a second wave runs its preps after the first: q8 n28 / n32 +5..+8 us warm,
    -1..-2.6 us at gap3: not worth it). ``requests`` at or below FUSED_MAX_N: fused."""
    if requests is not None and requests <= FUSED_MAX_N:
        return False
    return tokens == 8 and tokens in SPLIT_TOKENS and items <= split_rows(sms)  # KFSA v0.1


def split_words(tokens):
    """FP32 words of one item's scan operands in the split scratch: x / v / w blocks
    (4 q K), the old corrections (q K), D_n (K), the couplings (q^2), then the output
    gates (q K BF16)."""
    return 5 * tokens * K + K + tokens * tokens + tokens * K // 2


# Block sums per prep: 2q norms, q^2 token couplings, q recorded-key norms, q previous
# output squares (q^2 + 4q: 12, 21, 32 at q2..q4; one 32-value reduction). Above q4
# (45 / 60 / 77 / 96 at q5..q8) ``block_sums_rounds`` reduces them 32 at a time.
SUMS = 32


def sums_count(tokens):
    """Block sums one prep reduces (SUMS up to q4, else whole 32-value rounds)."""
    need = tokens * tokens + 4 * tokens
    return SUMS if need <= SUMS else 32 * -(-need // 32)


# Verify lengths KdaFlow serves (DSpark k1..k7), each checked against the stock Triton
# verify / commit (test_specialized_decode_sp_kda_anyq_gpu). q <= 4 is the C512 build
# (q3 padded vectors); q5..8 add the block-sum rounds (``sums_count``), the two-half
# scan (``scan_halves``) and the two-slot page ring (``ring_slots``).
FLOW_TOKENS = (2, 3, 4, 5, 6, 7, 8)


def vectors(tokens):
    """Scan vectors stored per key (float4 chunks): the 2q vectors G_t k_t, G_t q_t,
    padded to a multiple of 4 with zeros (odd q: 2q = 6, 10, 14). Without the pad the
    chunk loops (2q // 4 chunks) dropped the last two output vectors at odd q (q3:
    the outputs of tokens 1, 2 were wrong, corrections and checkpoints right)."""
    return 4 * -(-2 * tokens // 4)


def padded_vectors_bytes(tokens):
    """Shared bytes of the separate padded vector block (odd q) per group; 0 where
    the 2q vectors fill whole float4 chunks (their block overlays qkvd as before)."""
    if vectors(tokens) == 2 * tokens:
        return 0
    return vectors(tokens) * K * 4


# Item table columns.
SLOT, HEAD, REQUEST, CONV_SLOT, CONV_OFFSET, PENDING, RECORD = range(7)
META = 8
# Per-head channel constants: conv weights [3, 4], biases [3], exp(A_log), dt.
CONSTS = 17
A_EXP, DT = 15, 16


def group_bytes(tokens, window, conv_size, conv_bufs=2):
    """One group's operand block, staging and store buffers (bytes); ``conv_bufs``
    convolution window buffers (see ``conv_buffers``)."""
    block = 6 * tokens * K * 4 + K * 4 + tokens * K * 2 + sums_count(tokens) * 16  # x v w u, D
    staging = (4 * tokens * K * 2 + conv_bufs * 3 * K * window * conv_size
               + tokens * K * 8)  # fmt: skip
    stores = tokens * 2 * K * 2  # new key / gate records
    return block + staging + stores + 16 * 4 * 4


def fa_spill_bytes(tokens, items):
    """Bytes of the prologue F_A scratch (``items`` x tokens x K BF16) beyond the region
    it overlays (the q / k / v / decay blocks and the old corrections u_t, which are
    unused until the first prep). 0 for the 16- and 20-item builds at every token
    count; the 24-item build reserves the rest so the scratch never runs into the
    buffers after it (D_n, couplings, staging), which are live in the prologue."""
    covered = GROUPS * 4 * tokens * K * 4 + GROUPS * tokens * K * 4
    return max(0, items * tokens * K * 2 - covered)


def shared_bytes(tokens, conv_dim_first, window, conv_size, stages=1, items=MAX_ITEMS,
                 conv_bufs=2):  # fmt: skip
    pages = ring_slots(tokens) * PAGE_BYTES
    heads = 2 * CONSTS * K * 4
    gates = items * tokens * K * 2
    tables = items * (META + 8) * 4
    groups = GROUPS * (group_bytes(tokens, window, conv_size, conv_bufs)
                       + padded_vectors_bytes(tokens))  # fmt: skip
    spill = fa_spill_bytes(tokens, items)
    return pages + heads + gates + tables + groups + spill + 64 * 8 + 4096  # (+ alignment)


def smem_budget(device):
    """Shared memory one KdaFlow CTA may use on ``device``."""
    props = torch.cuda.get_device_properties(device)
    limit = props.shared_memory_per_block_optin
    if (props.major, props.minor) == (10, 7):
        limit = max(limit, OVERSIZED_MAX if SOLX & 1 else OVERSIZED_BUDGET)
    return limit


def max_stages(tokens, conv_dim_first, window, conv_size, limit, items=MAX_ITEMS):
    """1 when KdaFlow (an ``items``-item build) runs this layout (dim-first
    convolution window) within ``limit`` bytes of shared memory (with one window
    buffer per group at least), else 0."""
    if not conv_dim_first:
        return 0
    size = shared_bytes(tokens, conv_dim_first, window, conv_size, items=items,
                        conv_bufs=1)  # fmt: skip
    return int(size <= limit)


def conv_buffers(tokens, window, conv_size, limit, items=MAX_ITEMS):
    """Convolution window buffers per group: 2 (the next item's window streams in
    while this item's leaves) where they fit ``limit``, else 1. One buffer is
    refilled only after this item's window bulk store has read it (FP32 conv
    state: q4 20- / 24-item builds, q7 / q8). The window bytes and the math are the
    same either way; only when the next window copy is issued differs."""
    two = shared_bytes(tokens, True, window, conv_size, items=items, conv_bufs=2)
    return 2 if two <= limit else 1


def page_barrier(state_full, j, slots=SLOTS):
    """The page barrier of item j: ring slot j % SLOTS, one of two barriers by the
    slot's generation j // SLOTS. The two groups share the ring, so the consumer of
    item j can reach its wait before item j - SLOTS's page has landed (the other
    group's item, refilled by this group). On a single barrier per slot that wait
    tests the parity of the phase two back, which is complete: it passes before the
    page is loaded, and the refills then arrive in the wrong phase (a fifth arrival:
    'Warp Barrier Arrival Mismatch'). With a barrier per generation parity, the
    phase two back on item j's barrier is item j - 2 SLOTS's, which this group
    consumed itself, so the parity wait is exact."""
    return state_full + j % slots + slots * ((j // slots) % 2)


def page_parity(j, slots=SLOTS):
    """The mbarrier phase parity of item j's page on page_barrier(j)."""
    return (j // (2 * slots)) % 2


def item_build(items, requests, sms):
    """(persistent CTAs, items per CTA, the smallest ITEM_BUILDS capacity serving
    them or None) for ``items`` (heads x requests) on ``sms`` SMs."""
    ctas = min(items, sms)
    per_cta = -(-items // ctas)
    build = next(
        (c for c in ITEM_BUILDS if per_cta <= max_items_per_cta(requests, c)), None
    )
    return ctas, per_cta, build


def max_items_per_cta(requests, items=MAX_ITEMS):
    """KdaFlow tables the weights of two heads (a CTA's head-major item range may span
    at most two heads) and ``items`` items (the build's capacity)."""
    return min(requests + 1, items)


@asm(Int64)
def clock64():
    return "mov.u64 $0, %clock64;", "=l", ()


@asm()
def psw_tma5(dst, descriptor, barrier, row, head, slot):
    """wkda KFPSW v0.1 (PAGE_SEG 1): one 5D tile copy, coordinates (key 0, row, segment 0, head, slot), box 16 x 32 x 8 x 1 x 1:
    16 KB landing as [seg 8][row 32][16 keys], complete_tx on ``barrier``."""
    code = "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
    code += " [$0],[$1,{0,$3,0,$4,$5}],[$2];"
    return code, "r,l,r,r,r,r", (dst, descriptor, barrier, Int32(row), Int32(head), Int32(slot))


@asm()
def psw_tma4(dst, descriptor, barrier, key, row, head, slot):
    """wkda KFPSW v0.1 (PAGE_SEG 2): one 4D tile copy, coordinates (key, row, head, slot), box 16 x 32 x 1 x 1: 2 KB landing as
    [row 32][16 keys], complete_tx on ``barrier``."""
    code = "cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
    code += " [$0],[$1,{$3,$4,$5,$6}],[$2];"
    return code, "r,l,r,r,r,r,r", (dst, descriptor, barrier, Int32(key), Int32(row), Int32(head), Int32(slot))


@asm()
def page_map_acquire(descriptor):
    """wkda KFPSW v0.4: tid 0's acquire of the host-copied page map (CUDA PG 4.12.2.2.3: .sys for a cudaMemcpy'd map; no
    prefetch.tensormap: U-KFPSWQ priced fence + prefetch at about +0.5 us a call over the fence alone)."""
    return "fence.proxy.tensormap::generic.acquire.sys [$0],128;", "l,~{memory}", (descriptor,)


def page_map_operand(state, device):
    """wkda KFPSW v0.1 (host): the 128-byte TMA descriptor of the state pool ``state`` [slots, heads, K, K] FP32 as a uint8 device
    tensor (KdaFlow's last operand when PAGE_SEG is set). PAGE_SEG 1: dims (16 keys, K rows, K / 16 segments, heads, slots), box
    (16, 32, K / 16, 1, 1); 2: dims (K keys, K rows, heads, slots), box (16, 32, 1, 1). Built once per pool (pointer, shape,
    strides) outside CUDA graph capture and kept for the process (never rewritten: the kernel's acquire fence covers the upload)."""
    key = (state.data_ptr(), tuple(state.shape), tuple(state.stride()), PAGE_SEG, str(device))
    found = _PAGE_MAPS.get(key)
    if found is not None:
        return found
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("KFPSW: a page map for a new state pool during CUDA graph capture (call once before capture)")
    if state.dtype != torch.float32 or state.dim() != 4 or tuple(state.shape[2:]) != (K, K) or tuple(state.stride()[2:]) != (K, 1):
        raise ValueError(f"KFPSW: state {tuple(state.shape)} {tuple(state.stride())} {state.dtype}: want [slots, heads, {K}, {K}] FP32")
    import cuda.bindings.driver as cuda

    from ..common import host

    slots, heads = int(state.shape[0]), int(state.shape[1])
    hs, ss = int(state.stride(1)) * 4, int(state.stride(0)) * 4
    rows = COPY_BYTES // (K * 4)
    if PAGE_SEG == 1:
        dims, strides, box = (16, K, K // 16, heads, slots), (K * 4, 64, hs, ss), (16, rows, K // 16, 1, 1)
    else:
        dims, strides, box = (K, K, heads, slots), (K * 4, hs, ss), (16, rows, 1, 1)
    spec = (state.data_ptr(), cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32, dims, strides, box,
            cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE, cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B)
    found = host.tensor_maps([spec], device)
    _PAGE_MAPS[key] = found
    lkey = (PAGE_SEG, slots, heads, strides)
    if lkey not in _PAGE_MAP_LOGGED:  # one line per pool form
        _PAGE_MAP_LOGGED.add(lkey)
        print(f"K31_KFLOW_PAGE_MAP {PAGE_SEG} slots={slots} heads={heads} dims={dims} strides={strides} box={box} v=0.1", flush=True)
    return found


@asm(Uint32, pure=True)
def cvt_tf32(x):
    """wkda KFTC: round to nearest (ties away) to TF32, the 32-bit pattern an mma.sync tf32 operand takes."""
    return "cvt.rna.tf32.f32 $0, $1;", "=r,f", (Float32(x),)


@asm(Uint32, pure=True)
def cvt_tf32_rn(x):
    """wkda KFTC v0.2: round to nearest even to TF32 (satfinite); one F2FP on sm_107a (U-KFCVT)."""
    return "cvt.rn.satfinite.tf32.f32 $0, $1;", "=r,f", (Float32(x),)


@asm(Uint32, pure=True)
def f32_raw_bits(x):
    """wkda KFTC v0.2: the FP32 bits as an mma tf32 operand (the tensor core ignores the low 13 bits on sm_107a, U-KFCVT)."""
    return "mov.b32 $0, $1;", "=r,f", (Float32(x),)


@asm((Float32,) * 4, pure=True)
def mma_tf32(a, b, accumulator):
    """wkda KFTC: one m16n8k8 tf32 mma.sync, acc += a @ b (a 4 words, b 2 words)."""
    code = "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
    code += "{$0,$1,$2,$3},{$4,$5,$6,$7},{$8,$9},{$10,$11,$12,$13};"
    return code, "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f", (*a, *b, *accumulator)


@asm()
def store_shared_f32x2(pointer, values):
    """wkda KFTC: 8 B register -> shared store (one A-fragment element pair)."""
    return "st.shared.v2.f32 [$0], {$1, $2};", "r,f,f,~{memory}", (pointer, *values)


@asm()
def store_shared_f32x4(pointer, values):
    return "st.shared.v4.f32 [$0], {$1, $2, $3, $4};", "r,f,f,f,f,~{memory}", (
        pointer,
        *values,
    )


@asm((Uint32,) * 4)
def load_global_u32x4(pointer):
    return "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", (pointer,)


@asm((Uint32,) * 2)
def load_global_u32x2(pointer):
    """KFGD GR: one 8-byte F_B fragment word pair (static weights). Side-effecting asm, so it stays where it is issued
    (before the PDL wait) instead of sinking to its use."""
    return "ld.global.v2.u32 {$0, $1}, [$2];", "=r,=r,l", (pointer,)


def load_shared_u32x4(pointer):
    """KFBQ v0.1: one 16-byte shared load into 4 words (an mma.sync A fragment); side-effecting like load_shared_u32x2."""
    return load_words(pointer, count=4, shared=True, mutable=True, word_type="u32")


@asm()
def store_shared_u32x4(pointer, values):
    return "st.shared.v4.b32 [$0], {$1, $2, $3, $4};", "r,r,r,r,r,~{memory}", (
        pointer,
        *values,
    )


@asm()
def store_global_f32x4(pointer, values):
    """16 B register -> global store, streaming (evict-first) cache policy."""
    return "st.global.cs.v4.f32 [$0], {$1, $2, $3, $4};", "l,f,f,f,f,~{memory}", (
        pointer,
        *values,
    )


@asm()
def store_bulk(dst, src, size):
    """Shared -> global bulk copy (in the open bulk group)."""
    code = "cp.async.bulk.global.shared::cta.bulk_group [$0], [$1], $2;"
    return code, "l,r,r,~{memory}", (dst, src, Int32(size))


@asm()
def store_bulk_evict(dst, src, size):
    """Shared -> global bulk copy, L2 evict-first (in the open bulk group)."""
    code = "{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
    code += "cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint "
    code += "[$0], [$1], $2, pol; }"
    return code, "l,r,r,~{memory}", (dst, src, Int32(size))


@asm()
def arrive_threads(barrier_id, count):
    """bar.arrive: count this warp in and go on (the waiters use bar.sync)."""
    return "bar.arrive $0, $1;", "r,r,~{memory}", (Int32(barrier_id), Int32(count))


@asm()
def bulk_commit():
    return "cp.async.bulk.commit_group;", "~{memory}", ()


class KdaFlow(KdaWS):
    """KdaWS's operands and semantics for RecoverSSM record steps (``tokens`` q > 1,
    records always written, dim-first convolution window); with the deferred
    operands (``record_rows``, ``pending`` after the records) every item folds its
    pending commit first. ``stages``: 1 (the page ring has ring_slots(tokens) slots); ``ctas``
    persistent CTAs."""

    def __init__(
        self,
        heads,
        tokens,
        gate_mode,
        has_bias,
        conv_dim_first,
        window,
        ctas,
        stages=1,
        mx=False,
        items=MAX_ITEMS,
        conv_bufs=2,
        split=None,
    ):
        assert tokens in FLOW_TOKENS and stages == 1 and conv_dim_first
        assert conv_bufs in (1, 2), conv_bufs
        assert items in ITEM_BUILDS and items % 2 == 0, items
        super().__init__(
            heads, tokens, True, gate_mode, has_bias, conv_dim_first, window, ctas
        )
        self.stages = stages
        self.slots = ring_slots(tokens)  # page ring depth (3 up to q4, 2 above)
        self.conv_bufs = conv_bufs  # convolution window buffers per group
        self.items = items  # items per CTA this build tables (ITEM_BUILDS)
        # MXFP8 output (``quantize_outputs``): two more operands after the others,
        # the E4M3 bytes [R, D] and the F8_128x4 scales of the online-MXFP8
        # o_proj's input.
        self.mx = mx
        self.mx4 = mx == 4  # wkda KFMX4 v0.1: MXFP4 output buffers (verify.py passes mx = 4 only under SGLANG_K31_KDA_KFLOW_MX4)
        assert not self.mx4 or MX4, "KdaFlow MXFP4 output needs SGLANG_K31_KDA_KFLOW_MX4"
        self.trace, self.hang, self.packed = TRACE, HANG, PACKED
        self.fold_fence = FOLD_FENCE
        self.skip = tuple(SKIP)
        # wkda KFMX4 v0.1: mx4_quantize's Python options (scale offset 2 or plant 'mx4e' 3, word 2's threshold code, plants 'mx4nib' / 'mx4sgn')
        self.mx4_opts = (3 if "mx4e" in self.skip else 2, MX4 == 2, "mx4nib" in self.skip, "mx4sgn" in self.skip)
        self.mx4_plant = "+".join(s for s in self.skip if s.startswith("mx4")) or "-"
        self.prep_swz = PREP_SWZ  # KFSZ v0.1 (split prep only)
        if PREP_SWZ and (heads, tokens) not in _PREP_SWZ_BUILT:  # KFSZ: one build line per shape
            _PREP_SWZ_BUILT.add((heads, tokens))
            print("K31_KFLOW_PREP_SWZ 1 heads=%d tokens=%d" % (heads, tokens), flush=True)
        self.prep_gr = PREP_GR  # KFGD GR v0.1 (split prep only)
        if PREP_GR and (heads, tokens) not in _PREP_GR_BUILT:  # GR: one build line per shape
            _PREP_GR_BUILT.add((heads, tokens))
            print("K31_KFLOW_PREP_GR 1 heads=%d tokens=%d" % (heads, tokens), flush=True)
        self.scan_rd = SCAN_RD  # KFRD v0.1 (halves_chunk, fused and split)
        if SCAN_RD and (heads, tokens) not in _SCAN_RD_BUILT:  # KFRD: one build line per shape
            _SCAN_RD_BUILT.add((heads, tokens))
            print("K31_KFLOW_SCAN_RD 1 heads=%d tokens=%d" % (heads, tokens), flush=True)
        self.split = tokens in SPLIT_TOKENS if split is None else bool(split)
        self.roll = ROLL_SPLIT if self.split else ROLL  # KFRW v0.2: the word sets the fused kernel only
        self.exit_wait = 0 if self.split else EXIT_WAIT  # wkda KFEW v0.1: the fused body only (the split prep kernel already waits)
        assert not self.roll & 1 or self.fold_fence == 1, "ROLL syncs after every chunk"
        if ROLL_WORD:  # KFRW: one line per distinct built kernel
            key = (heads, tokens, ctas, items, mx, self.split)
            if key not in _ROLL_BUILT:
                _ROLL_BUILT.add(key)
                print(f"K31_KFLOW_ROLL built roll={self.roll} heads={heads} tokens={tokens} ctas={ctas} items={items} "
                      f"mx={mx} split={self.split}", flush=True)
        self.stage_lanes = STAGE_LANES and not self.split  # KFSI v0.1: stage_item runs in the fused kernel only
        if self.stage_lanes:
            assert tokens + 3 <= 32, tokens
            skey = (heads, tokens, ctas, items, mx)
            if skey not in _STAGE_LANES_BUILT:  # one build line per built shape
                _STAGE_LANES_BUILT.add(skey)
                print(f"K31_KFLOW_STAGE_LANES 1 heads={heads} tokens={tokens} ctas={ctas} items={items} mx={mx} "
                      f"conv_bufs={self.conv_bufs} roll={self.roll} plant={int('siplant' in self.skip)} v=0.1", flush=True)
        self.odd_delay = ODD_DELAY if not self.split else 0  # KFOD v0.1: group_items (fused kernel) only
        self.odd_maxodd = ODD_MAXODD if self.odd_delay else 0  # KFOD v0.2: only at odd max items a CTA
        self.odd_mincnt = ODD_MINCNT if self.odd_delay else 0  # wkda KFOD v0.3: only in CTAs with >= ODD_MINCNT items
        self.plat = PREP_LAT if not self.split else 0  # wkda KFPL v0.1: fused kernel only
        self.cpf = CONV_PF if not self.split else 0  # wkda KFCP v0.1: fused kernel only
        # wkda KFXL v0.1: fused kernel, tokens 8 (NS 96) and ROLL bit 4 (its coupling decode gives the rows) only
        self.bkx = BSUM_KX if (not self.split and tokens == 8 and self.roll & 4) else 0
        self.fswz = FUSED_SWZ and not self.split  # KFSB v0.1: the fused kernel only (its F_B operand from fb_operand)
        if self.fswz:
            zkey = (heads, tokens, ctas, items, mx)
            if zkey not in _FUSED_SWZ_BUILT:  # one build line per built shape
                _FUSED_SWZ_BUILT.add(zkey)
                zpl = ','.join(x for x in SKIP if x in ('zfb', 'zfa', 'zraw')) or '-'
                print(f"K31_KFLOW_FUSED_SWZ 1 heads={heads} tokens={tokens} ctas={ctas} items={items} mx={mx} "
                      f"roll={self.roll} plant={zpl} v=0.1", flush=True)
        self.fbq = FB_FRAG and self.fswz  # KFBQ v0.1: the fused kernel only (its F_B operand from fb_operand's frag_rows)
        # wkda KFGT v0.2: the fused kernel at tokens 8 with the served gate loop (ROLL 64 + 128, F_B fragments, swizzled rows), KFOD v0.2
        self.gtail = GTAIL if (not self.split and tokens == 8 and (self.roll & 192) == 192 and self.fbq and self.fswz
                               and self.odd_delay > 0 and self.odd_maxodd) else 0
        assert not (self.gtail and any(x in self.skip for x in ('gate', 'loop', 'prep'))), 'KFGT v0.2: no gate / loop / prep skip'
        assert not (self.odd_mincnt and self.gtail), 'KFOD v0.3: ODD_MINCNT needs GTAIL 0 (gt_full arrives inside the delay)'
        self.w0 = W0OFF if not self.split else 0  # wkda KFW0 v0.2: fused body only
        if self.fbq:
            assert self.roll & 64, "KFBQ v0.1 loads F_B fragments in the runtime gate item loop only (ROLL bit 64)"
            qkey = (heads, tokens, ctas, items, mx)
            if qkey not in _FB_FRAG_BUILT:  # one build line per built shape
                _FB_FRAG_BUILT.add(qkey)
                qpl = ','.join(x for x in SKIP if x in ('zfq', 'fqk')) or '-'
                print(f"K31_KFLOW_FB_FRAG 1 heads={heads} tokens={tokens} ctas={ctas} items={items} mx={mx} "
                      f"roll={self.roll} plant={qpl} v=0.1", flush=True)
        self.px2 = PREP_X2  # KFP2X v0.1: prep_item's packed f32x2 sites (fused and split builds)
        # wkda KFCV2 v0.1: fused kernel, ROLL bit 8 runtime part loop, PREP_X2 bit 128 (pre-SiLU outputs), even tokens only
        self.cvx2 = int(bool(CONV_X2 and not self.split and (self.roll & 8) and (self.px2 & 128) and tokens % 2 == 0))
        # wkda KFWPF v0.1: the carried weights ride CONV_PF's carried taps (fused kernel, ROLL bit 8 runtime part loop)
        self.cwpf = int(bool(CONV_WPF and self.cpf and not self.split and (self.roll & 8)))
        self.psel = PEND_SEL  # wkda KFPS v0.1: prep_item's pending-guarded loops by select (fused and split builds)
        # wkda KFPC v0.1: bits 1 / 2 in fused and split builds; bits 4 / 8 in fused builds only (split builds hand g_s and the
        # block sums to the split kernel through scratch).
        self.pcut = PREP_CUT if not self.split else PREP_CUT & 3
        if PREP_CUT:
            ckey = (heads, tokens, self.split, self.roll)
            if ckey not in _PREP_CUT_BUILT:  # one build line per built shape
                _PREP_CUT_BUILT.add(ckey)
                print(f"K31_KFLOW_PREP_CUT {PREP_CUT} eff={self.pcut} heads={heads} tokens={tokens} split={self.split} "
                      f"roll={self.roll} v=0.1", flush=True)
        if self.psel:
            pkey = (heads, tokens, self.split, self.roll)
            if pkey not in _PEND_SEL_BUILT:  # one build line per built shape
                _PEND_SEL_BUILT.add(pkey)
                print(f"K31_KFLOW_PEND_SEL {self.psel} heads={heads} tokens={tokens} split={self.split} roll={self.roll} v=0.2",
                      flush=True)
        if self.px2:
            xkey = (heads, tokens, ctas, items, mx, self.split)
            if xkey not in _PREP_X2_BUILT:  # one build line per built shape
                _PREP_X2_BUILT.add(xkey)
                xpl = ','.join(x for x in self.skip if x in ('x2p',)) or '-'
                print(f"K31_KFLOW_PREP_X2 {self.px2} heads={heads} tokens={tokens} ctas={ctas} items={items} mx={mx} "
                      f"split={self.split} roll={self.roll} plant={xpl} v=0.2", flush=True)
        if self.odd_delay:
            okey = (heads, tokens, ctas, items, mx)
            if okey not in _ODD_DELAY_BUILT:  # one build line per built shape
                _ODD_DELAY_BUILT.add(okey)
                print(f"K31_KFLOW_ODD_DELAY {self.odd_delay} heads={heads} tokens={tokens} ctas={ctas} items={items} mx={mx} "
                      f"roll={self.roll} v={'0.2' if self.odd_maxodd else '0.1'}"
                      + (f" mincnt={self.odd_mincnt}" if self.odd_mincnt else ""), flush=True)  # wkda KFOD v0.3
        if BSUM_KX and not self.split:
            xkey = (heads, tokens, ctas, items, mx)
            if xkey not in _BSUM_KX_BUILT:  # one build line per built shape
                _BSUM_KX_BUILT.add(xkey)
                xpl = 'kxp' if 'kxp' in SKIP else '-'
                print(f"K31_KFLOW_BSUM_KX {BSUM_KX} heads={heads} tokens={tokens} ctas={ctas} items={items} mx={mx} "
                      f"roll={self.roll} eff={int(bool(self.bkx))} plant={xpl} v=0.1", flush=True)
        self.uni = UNI if (not self.split and tokens == 8) else 0  # wkda KFUNI v0.1: fused kernel, tokens 8 only
        if UNI and not self.split:
            ukey = (heads, tokens, ctas, items, mx)
            if ukey not in _UNI_BUILT:  # one build line per built shape
                _UNI_BUILT.add(ukey)
                upl = 'unip' if 'unip' in self.skip else '-'
                print(f"K31_KFLOW_UNI {UNI} heads={heads} tokens={tokens} ctas={ctas} items={items} mx={mx} roll={self.roll} "
                      f"bkx={self.bkx} eff={int(bool(self.uni))} plant={upl} v=0.1", flush=True)
        self.gds = GDS if (not self.split and tokens == 8 and self.roll & 64) else 0  # wkda KFGDS v0.1: fused, q 8, ROLL bit 64
        if GDS and not self.split:
            gkey = (heads, tokens, ctas, items, mx)
            if gkey not in _GDS_BUILT:  # one build line per built shape
                _GDS_BUILT.add(gkey)
                gpl = 'gdsp' if 'gdsp' in self.skip else '-'
                print(f"K31_KFLOW_GDS {GDS} heads={heads} tokens={tokens} ctas={ctas} items={items} mx={mx} roll={self.roll} "
                      f"fswz={int(bool(self.fswz))} eff={int(bool(self.gds))} plant={gpl} v=0.1", flush=True)
        if GTAIL and not self.split:
            tkey = (heads, tokens, ctas, items, mx)
            if tkey not in _GTAIL_BUILT:  # one build line per built shape
                _GTAIL_BUILT.add(tkey)
                tpl = 'gtplant' if 'gtplant' in self.skip else '-'
                print(f"K31_KFLOW_GTAIL {GTAIL} heads={heads} tokens={tokens} ctas={ctas} items={items} mx={mx} roll={self.roll} "
                      f"odd_delay={self.odd_delay} maxodd={self.odd_maxodd} gds={self.gds} eff={self.gtail} plant={tpl} v=0.2", flush=True)
        if self.cpf:
            ckey = (heads, tokens, ctas, items, mx)
            if ckey not in _CONV_PF_BUILT:  # one build line per built shape
                _CONV_PF_BUILT.add(ckey)
                print(f"K31_KFLOW_CONV_PF {self.cpf} heads={heads} tokens={tokens} ctas={ctas} items={items} mx={mx} "
                      f"roll={self.roll} eff={int(bool(self.roll & 8))} v=0.1", flush=True)
        if CONV_X2:
            vkey = (heads, tokens, ctas, items, mx, self.split)
            if vkey not in _CONV_X2_BUILT:  # one build line per built shape
                _CONV_X2_BUILT.add(vkey)
                print(f"K31_KFLOW_CONV_X2 {CONV_X2} heads={heads} tokens={tokens} ctas={ctas} items={items} mx={mx} split={self.split} "
                      f"roll={self.roll} px2={self.px2} eff={self.cvx2} plant={'cvx2p' if 'cvx2p' in self.skip else '-'} v=0.1",
                      flush=True)
        if CONV_WPF:
            wkey = (heads, tokens, ctas, items, mx, self.split)
            if wkey not in _CONV_WPF_BUILT:  # one build line per built shape
                _CONV_WPF_BUILT.add(wkey)
                print(f"K31_KFLOW_CONV_WPF {CONV_WPF} heads={heads} tokens={tokens} ctas={ctas} items={items} mx={mx} split={self.split} "
                      f"roll={self.roll} cpf={self.cpf} x2={self.cvx2} eff={self.cwpf} plant={'wpfp' if 'wpfp' in self.skip else '-'} v=0.1",
                      flush=True)
        if self.plat:
            lkey = (heads, tokens, ctas, items, mx)
            if lkey not in _PREP_LAT_BUILT:  # one build line per built shape
                _PREP_LAT_BUILT.add(lkey)
                print(f"K31_KFLOW_PREP_LAT {self.plat} heads={heads} tokens={tokens} ctas={ctas} items={items} mx={mx} "
                      f"roll={self.roll} v=0.1", flush=True)
        self.qog = QO_GUARD if (mx and not self.split) else 0  # KFQG v0.1: the fused kernel's MX output only
        self.qof = QO_FORM if (mx and not self.split) else 0  # wkda KFQR v0.1: the fused kernel's MX output only
        assert not self.qof or not self.roll & 256, "KFQR replaces the quantize pass's form; not with ROLL bit 256"
        if self.qog:
            assert not self.roll & 256, "KFQG guards the unrolled quantize rounds; ROLL bit 256 replaces them"
            gkey = (heads, tokens, ctas, items, mx)
            if gkey not in _QO_GUARD_BUILT:  # one build line per built shape
                _QO_GUARD_BUILT.add(gkey)
                gpl = ','.join(x for x in self.skip if x in ('qgp',)) or '-'
                print(f"K31_KFLOW_QO_GUARD {self.qog} heads={heads} tokens={tokens} ctas={ctas} items={items} mx={mx} "
                      f"roll={self.roll} plant={gpl} v=0.1", flush=True)
        self.ffg = FOLD_GUARD  # KFFG v0.1: the scan fold's all-zero token groups skipped
        if self.ffg:
            assert self.scan_rd, "KFFG guards halves_chunk_rd (SGLANG_K31_KDA_KFLOW_SCAN_RD=1)"
            fkey = (heads, tokens, ctas, items, mx)
            if fkey not in _FOLD_GUARD_BUILT:  # one build line per built shape
                _FOLD_GUARD_BUILT.add(fkey)
                fpl = ','.join(x for x in self.skip if x in ('ffgp',)) or '-'
                print(f"K31_KFLOW_FOLD_GUARD {self.ffg} heads={heads} tokens={tokens} ctas={ctas} items={items} mx={mx} "
                      f"split={self.split} roll={self.roll} plant={fpl} v=0.1", flush=True)
        # wkda KFSPF v0.1: bits 1 / 2 / 4 on the served scan form only (q 8, SCAN_RD=1, FOLD_GUARD=2); bit 8 on the runtime halves loop.
        spf_served = bool(self.scan_rd) and self.ffg == 2 and tokens == 8
        self.spf = (SCAN_PF & 7 if spf_served else 0) | (SCAN_PF & 8 if self.roll & 2 else 0)
        if SCAN_PF:
            skey = (heads, tokens, self.split, self.roll)
            if skey not in _SCAN_PF_BUILT:  # one build line per built shape
                _SCAN_PF_BUILT.add(skey)
                print(f"K31_KFLOW_SCAN_PF {SCAN_PF} eff={self.spf} heads={heads} tokens={tokens} split={self.split} "
                      f"roll={self.roll} v=0.1", flush=True)
        self.scan_tc = SCAN_TC and tokens == 8  # wkda KFTC v0.1: q 8 only (16 vectors = one m16 tile)
        # KFSOL bit 2: the q5 / q6 fused scan in one key-chunk pass over all 8 rows (scan_merged).
        self.merge = bool(SOLX & 2) and tokens in (5, 6) and self.scan_rd and not self.spf and not self.split
        if SOLX and (SOLX, heads, tokens, self.split) not in _SOLX_BUILT:
            _SOLX_BUILT.add((SOLX, heads, tokens, self.split))
            print(f"K31_KFLOW_SOLX {SOLX} heads={heads} tokens={tokens} split={self.split} slots={self.slots} "
                  f"merge={int(self.merge)} v=0.2", flush=True)
        self.tc_v = SCAN_TC_V  # wkda KFTC v0.2: 2 = rn.satfinite hi + raw-bits lo; 1 = v0.1's cvt.rna split
        if SCAN_TC:
            tkey = (heads, tokens, self.split, tuple(self.skip))
            if tkey not in _SCAN_TC_BUILT:  # one build line per built shape
                _SCAN_TC_BUILT.add(tkey)
                tpl = ",".join(p for p in ("tcplant_frag", "tcplant_corr", "tcplant_tr", "tcplant_hiraw") if p in self.skip) or "-"
                print(f"K31_KFLOW_SCAN_TC {SCAN_TC_V} eff={int(self.scan_tc)} heads={heads} tokens={tokens} split={self.split} "
                      f"plant={tpl} v={'0.2' if SCAN_TC_V == 2 else '0.1'}", flush=True)
        self.ftc = 1 if (FOLD_TC and self.scan_tc and self.tc_v == 2) else 0  # wkda KFTF v0.1: the TC scan's fold on the tensor cores
        if FOLD_TC:
            ftkey = (heads, tokens, self.split, tuple(self.skip))
            if ftkey not in _FOLD_TC_BUILT:  # one build line per built shape
                _FOLD_TC_BUILT.add(ftkey)
                ftpl = ",".join(p for p in ("tcfplant_lo", "tcfplant_frag") if p in self.skip) or "-"
                print(f"K31_KFLOW_FOLD_TC {FOLD_TC} eff={self.ftc} heads={heads} tokens={tokens} split={self.split} plant={ftpl} v=0.1",
                      flush=True)
        self.warm2 = WARM2 if (not self.split and tokens == 8 and self.scan_tc) else 0  # wkda KFW2 v0.1: fused TC scan, q 8
        self.w2_prewait = WARM2_PREWAIT  # wkda KFW2 v0.2: 1 = v0.1's dry scan before the page wait (UNSOUND, rig only)
        self.w2_min = WARM2_MIN  # wkda KFW2 v0.3: the band's lower bound (1 = v0.2's cap-only word)
        if WARM2:
            wkey = (heads, tokens, ctas, items, mx, self.split)
            if wkey not in _WARM2_BUILT:  # one build line per built shape
                _WARM2_BUILT.add(wkey)
                wpl = 'w2p' if 'w2p' in self.skip else '-'
                print(f"K31_KFLOW_WARM2 {WARM2} heads={heads} tokens={tokens} ctas={ctas} items={items} mx={mx} split={self.split} "
                      f"scan_tc={int(bool(self.scan_tc))} eff={int(bool(self.warm2))} plant={wpl} unsound_prewait={self.w2_prewait} min={self.w2_min} v=0.3", flush=True)
        self.pro_hoist = PRO_HOIST  # wkda KFPH v0.1 (engages only where the head constants are bulk-copied: build line at trace)
        self.key_rot = KEY_ROT  # wkda KFKR v0.1 (engages in scan_tc_item's tensor-core-fold path: build line at trace)
        self.pmap = int(PAGE_SEG != 0)  # wkda KFPSW v0.1: the page-map operand follows every other operand (verify.py)
        self.psw = PAGE_SEG if (self.pmap and not self.split and self.scan_tc and tokens == 8) else 0
        if PAGE_SEG:
            pkey = (heads, tokens, ctas, items, mx, self.split)
            if pkey not in _PAGE_SEG_BUILT:  # one build line per built shape
                _PAGE_SEG_BUILT.add(pkey)
                print(f"K31_KFLOW_PAGE_SEG {PAGE_SEG} heads={heads} tokens={tokens} ctas={ctas} items={items} mx={mx} split={self.split} "
                      f"scan_tc={int(bool(self.scan_tc))} eff={self.psw} plant={'pswp' if 'pswp' in self.skip else '-'} v=0.4", flush=True)
        # wkda REC-DIRECT v0.1: fused scan_tc q8 with the TC fold and PEND_SEL bit 8 only; +GROUPS T K FP32 (8 KB at q8) of shared memory,
        # which the 16- and 20-item builds have (24,000 / about 7,900 B free to the code budget) and the 24-item build does not.
        self.rdir = REC_DIRECT if (not self.split and self.scan_tc and self.ftc and tokens == 8 and (self.psel & 8) and items <= 20) else 0
        if REC_DIRECT:
            rkey = (heads, tokens, ctas, items, mx, self.split)
            if rkey not in _REC_DIRECT_BUILT:  # one build line per built shape
                _REC_DIRECT_BUILT.add(rkey)
                print(f"K31_KFLOW_REC_DIRECT {REC_DIRECT} heads={heads} tokens={tokens} ctas={ctas} items={items} mx={mx} split={self.split} "
                      f"ftc={self.ftc} psel={self.psel} eff={self.rdir} plant={'rdp' if 'rdp' in self.skip else '-'} v=0.1", flush=True)
        self.prep_ctas, self.split_launch = PREP_CTAS_PER_SM, tuple(SPLIT_LAUNCH)
        # Validated at q8 only (bitwise q8 n18-48, any number of prep waves); at q4 / q6
        # a prep CTA of a second wave faults (unspecified launch failure; open, KDAFLOW2).
        assert not self.split or tokens == 8, "the phase split runs q8 only"

    @cute.jit
    def __call__(self, *args):
        if cutlass.const_expr(self.pmap):  # wkda KFPSW v0.1: the page map is the last operand before the stream
            assert args[-2].element_type == Uint8, "KFPSW: PAGE_SEG needs the page-map operand last (verify.py; SpKdaCore lacks it)"
        if cutlass.const_expr(self.split and "prep" in self.split_launch):
            items: cutlass.Constexpr = self.heads * (args[10].shape[0] // self.tokens)
            launch(self.prep_kernel, args, self.prep_grid(items), GROUP_THREADS,
                   min_blocks_per_mp=self.prep_ctas)  # fmt: skip
        if cutlass.const_expr(not self.split or "scan" in self.split_launch):
            launch(self.kernel, args, self.ctas, THREADS, min_blocks_per_mp=1)

    def prep_grid(self, items):
        """Split mode: the prep kernel's grid (one CTA per item)."""
        return items

    def extra_args(self):
        """Operands after the deferred ones: MXFP8 output (2), split scratch (1)."""
        return (2 if self.mx else 0) + (1 if self.split else 0) + self.pmap  # wkda KFPSW v0.1: + the page map

    def folds(self, args):
        """Whether the deferred operands (record rows, pending counts) follow."""
        return len(args) - self.extra_args() > 20

    @cute.jit
    def quantize_outputs(self, args, tid, count, table):
        """wkda KFQR v0.1: the form of the quantize pass (SGLANG_K31_KDA_KFLOW_QO_FORM; 0 = quantize_outputs_base, today's code)."""
        if cutlass.const_expr(self.qof == 0):
            self.quantize_outputs_base(args, tid, count, table)
        else:
            T: cutlass.Constexpr = self.tokens
            units: cutlass.Constexpr = T * (K // 8)  # 8-column lane units per item
            fk = (self.heads, T, self.ctas, self.items, self.qof, self.mx)  # wkda KFW0 v0.2: + mx (one line per output format)
            if cutlass.const_expr(fk not in _QO_FORM_BUILT):  # trace time: one build line per traced shape
                _QO_FORM_BUILT.add(fk)
                print(f"K31_KFLOW_QO_FORM {self.qof} heads={self.heads} tokens={T} ctas={self.ctas} items={self.items} mx={self.mx} "
                      f"qog={self.qog} roll={self.roll} mx4={int(bool(getattr(self, 'mx4', False)))} plant={'qfp' if 'qfp' in self.skip else '-'} v=0.2",
                      flush=True)
            if cutlass.const_expr(self.qof == 3):
                self.quantize_outputs_pipe(args, tid, count, table)
            else:
                lanes = count * units
                if lanes <= THREADS:  # CTA-uniform: this CTA fills one round
                    if cutlass.const_expr(self.qof == 1):
                        self.quantize_outputs_base(args, tid, count, table, qroll=True)
                    else:
                        self.quantize_outputs_pipe(args, tid, count, table, one=True)
                else:
                    if cutlass.const_expr(self.qof == 4):  # v0.2 H4: other CTAs run form 3's loop
                        self.quantize_outputs_pipe(args, tid, count, table)
                    else:
                        self.quantize_outputs_base(args, tid, count, table)

    @cute.jit
    def quantize_outputs_pipe(self, args, tid, count, table, one: cutlass.Constexpr = False):
        """wkda KFQR v0.1 / v0.2 forms 2 and 4 (one=True: called only when the CTA fills one round; round 0 only) and 3 (a runtime loop over the
        rounds this CTA fills; each iteration issues the next round's BF16 load before it quantizes the current round). Values and
        row / column live in register tensors indexed statically (no local memory, no select chain). The same loads, quantization and
        guarded stores as quantize_outputs_base for every filled round: bit-identical."""
        last: cutlass.Constexpr = len(args) - 1 - (1 if self.split else 0) - self.pmap
        output, data, scale = args[10], args[last - 1], args[last]
        if cutlass.const_expr("mx4adv" in self.skip):  # wkda KFMX4 v0.1 rig-only token: quantize the gate input rows (unit edge classes)
            output = args[11]
        T: cutlass.Constexpr = self.tokens
        width: cutlass.Constexpr = self.heads * K
        if cutlass.const_expr(self.mx4):  # KFMX4: one build line per traced shape
            m4k = (self.heads, T, self.ctas, self.items, bool(self.split))
            if cutlass.const_expr(m4k not in _MX4_BUILT):
                _MX4_BUILT.add(m4k)
                print(f"K31_KFLOW_MX4 {MX4} heads={self.heads} tokens={T} ctas={self.ctas} items={self.items} "
                      f"split={bool(self.split)} plant={self.mx4_plant} v=0.1", flush=True)
        units: cutlass.Constexpr = T * (K // 8)  # 8-column lane units per item
        lanes = count * units
        slim = lanes  # the store guard's lane limit
        if cutlass.const_expr("qfp" in self.skip):  # wkda KFQR v0.2 rig-only plant: the CTA's last 4 lanes store nothing (digests must differ)
            slim = lanes - 4
        cur = cute.make_rmem_tensor(8, Float32)
        rc = cute.make_rmem_tensor(2, Int32)
        unit = tid
        j = unit // units
        if unit >= lanes:
            j = Int32(0)
        within = unit % units
        rc[0] = table[j, REQUEST] * T + within // (K // 8)
        rc[1] = table[j, HEAD] * K + (within % (K // 8)) * 8
        for i in cutlass.range_constexpr(8):
            cur[i] = Float32(0)
        if unit < lanes:
            loaded = load_bf16x8(at(output, rc[0], rc[1]), mutable=True)
            for i in cutlass.range_constexpr(8):
                cur[i] = loaded[i]
        if cutlass.const_expr(one):
            values = [cur[i] for i in range(8)]
            if cutlass.const_expr(self.mx4):  # KFMX4: MXFP4 output (one 4-byte data store a lane)
                w4, e = self.mx4_quantize(values)
                if tid < slim:
                    row, col = rc[0], rc[1]
                    store_words(at(data, row, col // 2), (w4,))
                    if tid % 4 == 0:
                        where = mx_rows.scale_offset(row, col // mx_rows.BLOCK, width // mx_rows.BLOCK)  # fmt: skip
                        scale[where] = Uint8(e)
            else:
                w0, w1, e = mx_rows.quantize8_plain(values)
                if tid < slim:
                    row, col = rc[0], rc[1]
                    store_words(at(data, row, col), (w0, w1))
                    if tid % 4 == 0:
                        where = mx_rows.scale_offset(row, col // mx_rows.BLOCK,
                                                     width // mx_rows.BLOCK)  # fmt: skip
                        scale[where] = Uint8(e)
        else:
            nxt = cute.make_rmem_tensor(8, Float32)
            nrc = cute.make_rmem_tensor(2, Int32)
            qrounds = (lanes + (THREADS - 1)) // THREADS  # CTA-uniform trip count
            for qit in cutlass.range(qrounds, unroll=1):
                nunit = (qit + 1) * THREADS + tid
                nj = nunit // units
                if nunit >= lanes:
                    nj = Int32(0)
                nwithin = nunit % units
                nrc[0] = table[nj, REQUEST] * T + nwithin // (K // 8)
                nrc[1] = table[nj, HEAD] * K + (nwithin % (K // 8)) * 8
                for i in cutlass.range_constexpr(8):
                    nxt[i] = Float32(0)
                if nunit < lanes:
                    nloaded = load_bf16x8(at(output, nrc[0], nrc[1]), mutable=True)
                    for i in cutlass.range_constexpr(8):
                        nxt[i] = nloaded[i]
                values = [cur[i] for i in range(8)]
                if cutlass.const_expr(self.mx4):  # KFMX4: MXFP4 output (one 4-byte data store a lane)
                    w4, e = self.mx4_quantize(values)
                    if qit * THREADS + tid < slim:
                        row, col = rc[0], rc[1]
                        store_words(at(data, row, col // 2), (w4,))
                        if tid % 4 == 0:
                            where = mx_rows.scale_offset(row, col // mx_rows.BLOCK, width // mx_rows.BLOCK)  # fmt: skip
                            scale[where] = Uint8(e)
                else:
                    w0, w1, e = mx_rows.quantize8_plain(values)
                    if qit * THREADS + tid < slim:
                        row, col = rc[0], rc[1]
                        store_words(at(data, row, col), (w0, w1))
                        if tid % 4 == 0:
                            where = mx_rows.scale_offset(row, col // mx_rows.BLOCK,
                                                         width // mx_rows.BLOCK)  # fmt: skip
                            scale[where] = Uint8(e)
                for i in cutlass.range_constexpr(8):
                    cur[i] = nxt[i]
                rc[0] = nrc[0]
                rc[1] = nrc[1]

    @cute.jit
    def quantize_outputs_base(self, args, tid, count, table, qroll: cutlass.Constexpr = False):
        """``mx``: after both groups stored their items' BF16 outputs (the caller's
        CTA barrier makes them visible), the CTA quantizes its items' output rows
        into the MXFP8 o_proj input, ``ops.mxfp8_act.quantize`` bit for bit (4
        lanes per 32-wide block, 8 columns each: its quant8_store). Off the item
        chains: the scan loop is unchanged."""
        last: cutlass.Constexpr = len(args) - 1 - (1 if self.split else 0) - self.pmap
        output, data, scale = args[10], args[last - 1], args[last]
        if cutlass.const_expr("mx4adv" in self.skip):  # wkda KFMX4 v0.1 rig-only token: quantize the gate input rows (unit edge classes)
            output = args[11]
        T: cutlass.Constexpr = self.tokens
        width: cutlass.Constexpr = self.heads * K
        if cutlass.const_expr(self.mx4):  # KFMX4: one build line per traced shape
            m4k = (self.heads, T, self.ctas, self.items, bool(self.split))
            if cutlass.const_expr(m4k not in _MX4_BUILT):
                _MX4_BUILT.add(m4k)
                print(f"K31_KFLOW_MX4 {MX4} heads={self.heads} tokens={T} ctas={self.ctas} items={self.items} "
                      f"split={bool(self.split)} plant={self.mx4_plant} v=0.1", flush=True)
        units: cutlass.Constexpr = T * (K // 8)  # 8-column lane units per item
        rounds: cutlass.Constexpr = -(-self.items * units // THREADS)
        lanes = count * units
        # Every round's loads first (one L2 round trip), then the quantization.
        held = cute.make_rmem_tensor((rounds, 8), Float32)
        rows = cute.make_rmem_tensor(rounds, Int32)
        cols = cute.make_rmem_tensor(rounds, Int32)
        for it in cutlass.range_constexpr(rounds):
            if cutlass.const_expr(self.qog & 2 and it > 0):
                # wkda KFQG bit 2: skip a load round no lane of the CTA fills (CTA-uniform; its quantize round is skipped too).
                if it * THREADS < lanes:
                    unit = it * THREADS + tid
                    j = unit // units
                    if unit >= lanes:
                        j = Int32(0)
                    within = unit % units
                    rows[it] = table[j, REQUEST] * T + within // (K // 8)
                    cols[it] = table[j, HEAD] * K + (within % (K // 8)) * 8
                    for i in cutlass.range_constexpr(8):
                        held[it, i] = Float32(0)
                    if unit < lanes:
                        loaded = load_bf16x8(at(output, rows[it], cols[it]), mutable=True)
                        for i in cutlass.range_constexpr(8):
                            held[it, i] = loaded[i]
            else:
                unit = it * THREADS + tid
                j = unit // units
                if unit >= lanes:
                    j = Int32(0)
                within = unit % units
                rows[it] = table[j, REQUEST] * T + within // (K // 8)
                cols[it] = table[j, HEAD] * K + (within % (K // 8)) * 8
                for i in cutlass.range_constexpr(8):
                    held[it, i] = Float32(0)
                if unit < lanes:
                    loaded = load_bf16x8(at(output, rows[it], cols[it]), mutable=True)
                    for i in cutlass.range_constexpr(8):
                        held[it, i] = loaded[i]
        if cutlass.const_expr(self.roll & 256 or qroll):  # wkda KFQR v0.1: qroll (form 1)
            # wkda KFQO bit 256: a runtime loop over the rounds this CTA fills (CTA-uniform trip count; fresh names). Bit-identical.
            qrounds = (lanes + (THREADS - 1)) // THREADS
            for qit in cutlass.range(qrounds, unroll=1):
                if cutlass.const_expr(self.roll & 512 or qroll):
                    qvals = [held[0, qi] for qi in range(8)]
                    qrow, qcol = rows[0], cols[0]
                    for qz in cutlass.range_constexpr(1, rounds):
                        for qi in cutlass.range_constexpr(8):
                            qvals[qi] = Float32(cutlass.select_(qit == qz, held[qz, qi], qvals[qi]))
                        qrow = Int32(cutlass.select_(qit == qz, rows[qz], qrow))
                        qcol = Int32(cutlass.select_(qit == qz, cols[qz], qcol))
                else:
                    qvals = [held[qit, qi] for qi in range(8)]
                    qrow, qcol = rows[qit], cols[qit]
                if cutlass.const_expr(self.mx4):  # wkda KFMX4 v0.1: MXFP4 output (one 4-byte data store a lane)
                    q4w, qe = self.mx4_quantize(qvals)
                    if qit * THREADS + tid < lanes:
                        store_words(at(data, qrow, qcol // 2), (q4w,))
                        if tid % 4 == 0:
                            qwhere = mx_rows.scale_offset(qrow, qcol // mx_rows.BLOCK, width // mx_rows.BLOCK)  # fmt: skip
                            scale[qwhere] = Uint8(qe)
                else:
                    qw0, qw1, qe = mx_rows.quantize8_plain(qvals)
                    if qit * THREADS + tid < lanes:
                        store_words(at(data, qrow, qcol), (qw0, qw1))
                        if tid % 4 == 0:
                            qwhere = mx_rows.scale_offset(qrow, qcol // mx_rows.BLOCK,
                                                          width // mx_rows.BLOCK)  # fmt: skip
                            scale[qwhere] = Uint8(qe)
        qg_next: cutlass.Constexpr = THREADS if "qgp" in self.skip else 0  # KFQG rig-only plant 'qgp'
        for it in cutlass.range_constexpr(0 if (self.roll & 256 or qroll) else rounds):
            if cutlass.const_expr(self.qog & 1 and it > 0):
                # wkda KFQG bit 1: skip a quantize round no lane of the CTA fills (CTA-uniform: shuffles stay converged).
                if it * THREADS + qg_next < lanes:
                    values = [held[it, i] for i in range(8)]
                    if cutlass.const_expr(self.mx4):  # wkda KFMX4 v0.1: MXFP4 output (one 4-byte data store a lane)
                        w4, e = self.mx4_quantize(values)
                        if it * THREADS + tid < lanes:
                            row, col = rows[it], cols[it]
                            store_words(at(data, row, col // 2), (w4,))
                            if tid % 4 == 0:
                                where = mx_rows.scale_offset(row, col // mx_rows.BLOCK, width // mx_rows.BLOCK)  # fmt: skip
                                scale[where] = Uint8(e)
                    else:
                        w0, w1, e = mx_rows.quantize8_plain(values)
                        if it * THREADS + tid < lanes:
                            row, col = rows[it], cols[it]
                            store_words(at(data, row, col), (w0, w1))
                            if tid % 4 == 0:
                                where = mx_rows.scale_offset(row, col // mx_rows.BLOCK,
                                                             width // mx_rows.BLOCK)  # fmt: skip
                                scale[where] = Uint8(e)
            else:
                values = [held[it, i] for i in range(8)]
                if cutlass.const_expr(self.mx4):  # wkda KFMX4 v0.1: MXFP4 output (one 4-byte data store a lane)
                    w4, e = self.mx4_quantize(values)
                    if it * THREADS + tid < lanes:
                        row, col = rows[it], cols[it]
                        store_words(at(data, row, col // 2), (w4,))
                        if tid % 4 == 0:
                            where = mx_rows.scale_offset(row, col // mx_rows.BLOCK, width // mx_rows.BLOCK)  # fmt: skip
                            scale[where] = Uint8(e)
                else:
                    w0, w1, e = mx_rows.quantize8_plain(values)
                    if it * THREADS + tid < lanes:
                        row, col = rows[it], cols[it]
                        store_words(at(data, row, col), (w0, w1))
                        if tid % 4 == 0:
                            where = mx_rows.scale_offset(row, col // mx_rows.BLOCK,
                                                         width // mx_rows.BLOCK)  # fmt: skip
                            scale[where] = Uint8(e)

    @cute.jit
    def mx4_quantize(self, values):
        """wkda KFMX4 v0.1: ``mx_rows.quantize8_plain``'s MXFP4 twin: (this lane's data word = its 8 E2M1 codes, element 0 in the low
        nibble; its block's E8M0 scale byte, w4.mxfp4_cast's rule). Warp-collective (the same two amax shuffles)."""
        amax = Float32(0)
        for i in cutlass.range_constexpr(8):
            amax = mx_rows.max_abs(amax, values[i])
        amax = mx_rows.fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, 1))
        amax = mx_rows.fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, 2))
        low, thr, nib, sgn = self.mx4_opts  # Python values fixed at construction (word 2, rig-only plants)
        e = mx4_scale_byte(amax, low)
        word = mx4_pack8(mx4_inverse(e), tuple(values), thr, nib, sgn)
        return word, e

    # ---------------------------------------------------------------- helpers
    @cute.jit
    def bwait(self, barrier, phase, tag: cutlass.Constexpr):
        """mbarrier parity wait (CTA scope); HANG: report (and leave) a wait stuck
        for more than 2^31 cycles."""
        if cutlass.const_expr(self.hang):
            start = clock64()
            done = try_wait(barrier, phase, scope="cta")
            stuck = Int32(0)
            while done == 0:
                done = try_wait(barrier, phase, scope="cta")
                if stuck == 0:
                    if clock64() - start > Int64(1 << 31):
                        stuck = Int32(1)
                        done = Int32(1)
                        tid, _, _ = cute.arch.thread_idx()
                        cta, _, _ = cute.arch.block_idx()
                        if tid % 32 == 0:
                            if cta < 3:
                                cute.printf(f"HANG {tag} cta {{}} tid {{}} phase {{}}", cta, tid, phase)  # noqa: E501
        else:
            wait(barrier, phase, scope="cta")

    def warm2_on(self, requests):
        """wkda KFW2 v0.1 / v0.3: whether this build runs the dry pass (a Python bool at build: the request count is static);
        v0.3: only inside the band w2_min <= requests <= warm2."""
        assert isinstance(requests, int), "KFW2 needs a static request count"
        return bool(self.warm2) and 0 < requests and self.w2_min <= requests <= self.warm2

    @cute.jit
    def group_sync(self, g):
        cute.arch.sync_warp()  # converged before the aligned barrier
        sync_threads(1 + g, GROUP_THREADS)

    @cute.jit
    def item_slots(self, args, item):
        """(head, request, state slot, conv slot, window offset) of an item; items
        are head-major."""
        slots = args[8]
        requests: cutlass.Constexpr = args[10].shape[0] // self.tokens
        head, request = item // requests, item % requests
        offset = args[17][request] - 1
        slot, conv_slot = slots[request, offset], slots[request, 0]
        return head, request, Int32(slot), Int32(conv_slot), Int32(offset)

    @cute.jit
    def item_info(self, args, item):
        """(head, request, state slot, conv slot, window offset, pending n, record
        slot) of an item; the window offset includes the roll of the pending
        commit (the commit's compaction)."""
        head, request, slot, conv_slot, offset = self.item_slots(args, item)
        pending = Int32(0)
        rec = Int32(request)
        if cutlass.const_expr(self.folds(args)):
            rec = Int32(args[20][request])
            pending = Int32(0)
            if rec >= 0:
                pending = Int32(args[21][rec])
            if pending > self.tokens:
                pending = Int32(self.tokens)
            if pending < 0:
                pending = Int32(0)
        conv_offset = offset
        if pending > 0:
            conv_offset = offset + pending - 1
        return head, request, slot, conv_slot, conv_offset, pending, rec

    @cute.jit
    def load_quarter(self, args, pages, s, table, j, state_full, w):
        """Bulk-copy rows 32 w + [0, 32) (warp w's) of table item j's state page into
        page slot ``s``: one of the slot barrier's four arrivals (a padded row's
        arrival carries no bytes)."""
        slot, head = table[j, SLOT], table[j, HEAD]
        barrier = page_barrier(state_full, j, self.slots)
        if slot > 0:
            rows: cutlass.Constexpr = COPY_BYTES // (K * 4)
            cute.arch.mbarrier_arrive_and_expect_tx(barrier, COPY_BYTES)
            if cutlass.const_expr(self.psw):  # wkda KFPSW v0.1: the quarter lands as [seg 8][row 32][16 keys]
                self.psw_quarter(args, pages, s, slot, head, barrier, w)
            else:
                source = args[9][Int64(slot), None, None, None]
                copy_g2s(at(pages, s, w * rows * K), at(source, head, w * rows, 0),
                         COPY_BYTES, barrier)  # fmt: skip
        else:
            cute.arch.mbarrier_arrive_and_expect_tx(barrier, 0)

    @cute.jit
    def psw_quarter(self, args, pages, s, slot, head, barrier, w):
        """wkda KFPSW v0.1: rows 32 w + [0, 32) of (slot, head)'s state page into quarter w of page slot s as [seg 8][row 32][16
        keys] (16 KB = COPY_BYTES on ``barrier``; the caller armed expect_tx): PAGE_SEG 1 one 5D tensor copy, 2 eight 4D copies (one
        a 16-key segment, 2 KB each). The map is the last operand (this thread acquired it at kernel start). Rig-only plant 'pswp':
        the copy reads the page's next quarter (rows 32 ((w + 1) % 4) + [0, 32)) into quarter w (same bytes, wrong contents)."""
        rows: cutlass.Constexpr = COPY_BYTES // (K * 4)
        desc = args[len(args) - 1].iterator
        wr = w
        if cutlass.const_expr("pswp" in self.skip):
            wr = (w + 1) % (PAGE_BYTES // COPY_BYTES)
        if cutlass.const_expr(self.psw == 1):
            psw_tma5(at(pages, s, w * rows * K), desc, barrier, rows * wr, head, slot)
        else:
            for sg in cutlass.range_constexpr(K // 16):
                psw_tma4(at(pages, s, w * rows * K + sg * rows * 16), desc, barrier, 16 * sg, rows * wr, head, slot)

    @cute.jit
    def load_page(self, args, pages, s, table, j, state_full, site: cutlass.Constexpr):
        """Table item j's whole state page into page slot ``s`` (one thread)."""
        if cutlass.const_expr(PLOOP == 1 and (PLOOP_SITES & site) != 0):  # wkda KFPLR v0.3: one runtime quarter loop at a sited call
            pk = (self.heads, self.tokens, self.ctas, self.items, self.split)
            if cutlass.const_expr(pk not in _PLOOP_BUILT):  # trace time: one build line per traced shape and route
                _PLOOP_BUILT.add(pk)
                print(f"K31_KFLOW_PLOOP 1 heads={self.heads} tokens={self.tokens} ctas={self.ctas} items={self.items} "
                      f"slots={self.slots} quarters={PAGE_BYTES // COPY_BYTES} sites={PLOOP_SITES} split={self.split} "
                      f"plant={'plp' if 'plp' in self.skip else '-'} v=0.3", flush=True)
            if cutlass.const_expr("plp" in self.skip):  # wkda U-KFPLRU rig-only plant (digests must differ)
                self.load_page_plant(args, pages, s, table, j, state_full)
            else:
                for w in cutlass.range(PAGE_BYTES // COPY_BYTES, unroll=1):
                    self.load_quarter(args, pages, s, table, j, state_full, w)
        else:
            for w in cutlass.range_constexpr(PAGE_BYTES // COPY_BYTES):
                self.load_quarter(args, pages, s, table, j, state_full, w)

    @cute.jit
    def load_page_plant(self, args, pages, s, table, j, state_full):
        """wkda U-KFPLRU rig-only plant 'plp' (KFPLR v0.3; never served): load_page's runtime quarter loop with each copy reading
        the page's next quarter (rows 32 ((w + 1) % 4) + [0, 32)) into quarter w: the same arrivals and bytes, wrong page contents."""
        for w in cutlass.range(PAGE_BYTES // COPY_BYTES, unroll=1):
            ws = Int32(w + 1)
            if ws == PAGE_BYTES // COPY_BYTES:
                ws = Int32(0)
            slot, head = table[j, SLOT], table[j, HEAD]
            barrier = page_barrier(state_full, j, self.slots)
            if slot > 0:
                rows: cutlass.Constexpr = COPY_BYTES // (K * 4)
                cute.arch.mbarrier_arrive_and_expect_tx(barrier, COPY_BYTES)
                source = args[9][Int64(slot), None, None, None]
                copy_g2s(at(pages, s, w * rows * K), at(source, head, ws * rows, 0),
                         COPY_BYTES, barrier)  # fmt: skip
            else:
                cute.arch.mbarrier_arrive_and_expect_tx(barrier, 0)

    @cute.jit
    def w0_quarter(self, args, pages, s, table, j, state_full, w):
        """wkda KFW0 v0.2: group-1 warp w's quarter of table item j's page into page slot s (BURST / LAST) = load_quarter. Rig-only
        plant 'w0p' (U-KFW0U; never served): the copy reads the page's next quarter (rows 32 ((w + 1) % 4) + [0, 32)) into quarter w:
        the same arrival, expect_tx bytes and copy size, wrong page contents."""
        if cutlass.const_expr("w0p" in self.skip):
            ws = (w + 1) % (PAGE_BYTES // COPY_BYTES)
            slot, head = table[j, SLOT], table[j, HEAD]
            barrier = page_barrier(state_full, j, self.slots)
            if slot > 0:
                rows: cutlass.Constexpr = COPY_BYTES // (K * 4)
                cute.arch.mbarrier_arrive_and_expect_tx(barrier, COPY_BYTES)
                source = args[9][Int64(slot), None, None, None]
                copy_g2s(at(pages, s, w * rows * K), at(source, head, ws * rows, 0),
                         COPY_BYTES, barrier)  # fmt: skip
            else:
                cute.arch.mbarrier_arrive_and_expect_tx(barrier, 0)
        else:
            self.load_quarter(args, pages, s, table, j, state_full, w)

    @cute.jit
    def stage_item(self, args, table, j, buffers, barrier, parity, c):
        """Bulk-copy table item j's inputs (group thread c; lane 0 of the group's
        warps 0-3 issue one share each): q / k / v and output gate rows, the
        convolution window (buffer ``parity``) and, with a pending commit, its
        records."""
        x, conv_state, gate = args[0], args[3], args[11]
        convs_all, xs, gs, kgs, uss = buffers
        convs = convs_all[parity, None, None]
        T: cutlass.Constexpr = self.tokens
        H: cutlass.Constexpr = self.heads
        dim: cutlass.Constexpr = H * K
        size: cutlass.Constexpr = conv_state.element_type.width // 8
        part_bytes: cutlass.Constexpr = K * self.window * size
        slot, head, pending = table[j, SLOT], table[j, HEAD], table[j, PENDING]
        if cutlass.const_expr("stagein" in self.skip):
            slot = Int32(0)
        if slot > 0:
            rows: cutlass.Constexpr = 4 * T * K * 2 + 3 * part_bytes
            records: cutlass.Constexpr = T * 2 * K * 2 + T * K * 4
            total = Int32(rows)
            if pending > 0:
                total = total + records
            token = table[j, REQUEST] * T
            if cutlass.const_expr(self.stage_lanes):
                # KFSI v0.1: one bulk copy a lane, no token loop. The expect_tx stays with thread 0 (arrival count 1:
                # the phase cannot complete before it, so other lanes' copies may land first, as warps 1-3's do in the base).
                lane = c % 32
                warp = c // 32
                if c == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(barrier, total)
                src_t = lane
                if cutlass.const_expr("siplant" in self.skip):
                    if c == 33:
                        src_t = Int32(0)  # KFSI plant (rig only): x part 0 row 0 into row 1
                if lane < T:
                    if warp == 0:
                        copy_g2s(at(gs, lane, 0), at(gate, token + lane, head * K), K * 2, barrier)
                    else:
                        xpart = warp - 1
                        copy_g2s(at(xs, lane, xpart, 0),
                                 at(x, token + src_t, xpart * dim + head * K), K * 2,
                                 barrier)  # fmt: skip
                if cutlass.const_expr(self.conv_bufs == 2):
                    if warp == 1:
                        if lane >= T:
                            if lane < T + 3:
                                cpart = lane - T
                                cpage = conv_state[Int64(table[j, CONV_SLOT]), None, None]
                                copy_g2s(at(convs, cpart, 0), at(cpage, cpart * dim + head * K, 0),
                                         part_bytes, barrier)  # fmt: skip
                else:
                    if c == 0:  # one buffer: the issuer of this item's window bulk store waits for its reads (base)
                        wait_bulk_reads()
                        cpage = conv_state[Int64(table[j, CONV_SLOT]), None, None]
                        for part in cutlass.range_constexpr(3):
                            copy_g2s(at(convs, part, 0), at(cpage, part * dim + head * K, 0),
                                     part_bytes, barrier)  # fmt: skip
                if pending > 0:
                    rrec = table[j, RECORD]
                    if c == 64 + T:
                        copy_g2s(at(kgs, 0, 0), at(args[19], rrec, head, 0, 0),
                                 T * 2 * K * 2, barrier)  # fmt: skip
                    if c == 96 + T:
                        copy_g2s(at(uss, 0, 0), at(args[18], rrec, head, 0, 0), T * K * 4,
                                 barrier)  # fmt: skip
            else:
                if c == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(barrier, total)
                    if cutlass.const_expr(self.roll & 32):  # KFST: one runtime token loop
                        for t in cutlass.range(T, unroll=1):
                            copy_g2s(at(gs, t, 0), at(gate, token + t, head * K), K * 2, barrier)
                    else:
                        for t in cutlass.range_constexpr(T):
                            copy_g2s(at(gs, t, 0), at(gate, token + t, head * K), K * 2, barrier)
                if cutlass.const_expr(self.roll & 32):
                    # KFST: threads 32 / 64 / 96 issue parts 0 / 1 / 2 through one copy body.
                    if c % 32 == 0:
                        if c > 0:
                            part = c // 32 - 1
                            for t in cutlass.range(T, unroll=1):
                                copy_g2s(at(xs, t, part, 0),
                                         at(x, token + t, part * dim + head * K), K * 2,
                                         barrier)  # fmt: skip
                else:
                    for part in cutlass.range_constexpr(3):
                        if c == 32 * (part + 1):
                            for t in cutlass.range_constexpr(T):
                                copy_g2s(at(xs, t, part, 0),
                                         at(x, token + t, part * dim + head * K), K * 2,
                                         barrier)  # fmt: skip
                # The window: thread 32 with two buffers; with one, thread 0 once its
                # bulk store of the current window (same buffer) has read it.
                conv_thread: cutlass.Constexpr = 32 if self.conv_bufs == 2 else 0
                if c == conv_thread:
                    if cutlass.const_expr(self.conv_bufs == 1):
                        wait_bulk_reads()
                    page = conv_state[Int64(table[j, CONV_SLOT]), None, None]
                    for part in cutlass.range_constexpr(3):
                        copy_g2s(at(convs, part, 0), at(page, part * dim + head * K, 0),
                                 part_bytes, barrier)  # fmt: skip
                if pending > 0:
                    rec = table[j, RECORD]
                    if c == 64:
                        copy_g2s(at(kgs, 0, 0), at(args[19], rec, head, 0, 0),
                                 T * 2 * K * 2, barrier)  # fmt: skip
                    if c == 96:
                        copy_g2s(at(uss, 0, 0), at(args[18], rec, head, 0, 0), T * K * 4,
                                 barrier)  # fmt: skip
        else:
            if c == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(barrier, 0)

    # ----------------------------------------------------------------- kernel
    @cute.kernel
    def kernel(self, args):
        if cutlass.const_expr("noop" not in self.skip):
            if cutlass.const_expr(self.split):
                self.split_body(args)
            else:
                self.body(args)

    # ------------------------------------------------------------ phase split
    @cute.kernel
    def prep_kernel(self, args):
        if cutlass.const_expr("noop" not in self.skip):
            self.prep_body(args)

    @cute.jit
    def prep_body(self, args):
        """Split mode, one item per CTA (128 threads = one group): the persistent
        kernel's prologue pieces for this item (table row, head constants, F_B rows,
        F_A rows, inputs), its gate projection and ``prep_item``; the new records and
        window leave as in ``group_items``, the scan operands into the scratch row.
        No mbarriers (``prep_stage``): any number of CTA waves."""
        f_a = args[4]
        T: cutlass.Constexpr = self.tokens
        H: cutlass.Constexpr = self.heads
        dim: cutlass.Constexpr = H * K
        tid, _, _ = cute.arch.thread_idx()
        item, _, _ = cute.arch.block_idx()
        conv_state = args[3]
        conv_type: cutlass.Constexpr = conv_state.element_type
        scratch = args[len(args) - 1 - self.pmap]
        smem = cutlass.utils.SmemAllocator()
        # F_B rows, read by the gate projection only; the operand block overlays them.
        fbs = alloc(smem, BFloat16, (1, K, K), align=1024)
        hcs = alloc(smem, Float32, (1, CONSTS, K))
        raw = alloc(smem, BFloat16, (1, T, K), align=16)
        table = alloc(smem, Int32, (1, META))
        fas = alloc(smem, BFloat16, (1, T, K), align=16)
        convs = alloc(smem, conv_type, (1, 3, K * self.window), align=128)
        xs = alloc(smem, BFloat16, (1, T, 3, K), align=128)
        gs = alloc(smem, BFloat16, (1, T, K), align=128)
        kgs = alloc(smem, BFloat16, (1, T, 2 * K), align=128)
        uss = alloc(smem, Float32, (1, T, K), align=128)
        # Over F_B (read by the gate projection only): the operand block, then the
        # block sums and the new key / gate records (all written by prep_item).
        base = cute.recast_ptr(at(fbs, 0, 0, 0), dtype=Float32)
        WORDS: cutlass.Constexpr = split_words(T)
        NS: cutlass.Constexpr = sums_count(T)
        sums = cute.make_tensor(base + WORDS, cute.make_layout((1, NS, 4), stride=(NS * 4, 4, 1)))
        kgo = cute.make_tensor(
            cute.recast_ptr(base + WORDS + NS * 4, dtype=BFloat16),
            cute.make_layout((1, T, 2 * K), stride=(T * 2 * K, 2 * K, 1)),
        )
        qkvd = cute.make_tensor(base, cute.make_layout((1, 4, T, K),
                                                       stride=(4 * T * K, T * K, K, 1)))
        xv = cute.make_tensor(base, cute.make_layout((1, 2 * T * K), stride=(4 * T * K, 1)))
        v_s, fw_s = qkvd[None, 2, None, None], qkvd[None, 3, None, None]
        fu_s = cute.make_tensor(base + 4 * T * K,
                                cute.make_layout((1, T, K), stride=(T * K, K, 1)))
        fd_s = cute.make_tensor(base + 5 * T * K, cute.make_layout((1, K), stride=(K, 1)))
        ce_s = cute.make_tensor(base + 5 * T * K + K,
                                cute.make_layout((1, T * T), stride=(T * T, 1)))
        g_s = cute.make_tensor(
            cute.recast_ptr(base + 5 * T * K + K + T * T, dtype=BFloat16),
            cute.make_layout((1, T, K), stride=(T * K, K, 1)),
        )
        if tid == 0:
            head, request, slot, conv_slot, conv_offset, pending, rec = self.item_info(
                args, item
            )
            table[0, SLOT] = slot
            table[0, HEAD] = head
            table[0, REQUEST] = request
            table[0, CONV_SLOT] = conv_slot
            table[0, CONV_OFFSET] = conv_offset
            table[0, PENDING] = pending
            table[0, RECORD] = rec
        cute.arch.sync_warp()
        cute.arch.barrier()
        head = table[0, HEAD]
        # Before the PDL wait: the head constants (synchronous loads: the stock
        # head_constants path, the same values as the bulk rows) and the F_B rows.
        wrg = cute.make_rmem_tensor((2, 8, 4), Uint32)  # KFGD GR: this thread's F_B fragments (dead without GR)
        if cutlass.const_expr(self.prep_gr):  # KFGD GR v0.1: F_B fragments global -> registers, no shared staging
            self.prep_fb_fragments(args, head, tid, wrg)
        if cutlass.const_expr(not self.prep_gr):
            self.prep_stage_fb(args, table, fbs, tid)
        self.head_constants(hcs[0, None, None], args, head, tid)
        buffers = (convs[0, None, None], xs[0, None, None, None], gs[0, None, None],
                   kgs[0, None, None], uss[0, None, None])  # fmt: skip
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        self.prep_stage(args, table, fbs, buffers, tid)
        FA_CHUNKS: cutlass.Constexpr = K * 2 // 16
        if tid < T * FA_CHUNKS:
            t, part = tid // FA_CHUNKS, tid % FA_CHUNKS
            row = table[0, REQUEST] * T + t
            v = load_global_u32x4(at(f_a, row, part * 8))
            dpart = part
            if cutlass.const_expr(self.prep_swz):  # KFSZ v0.1: chunk rotated by (row mod 8)
                dpart = (part + t % 8) % 16
            store_shared_u32x4(at(fas, 0, t, dpart * 8), [v[e] for e in range(4)])
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_warp()
        cute.arch.barrier()  # F_B, F_A, inputs
        self.gate_projection(tid, 1, head, table, fbs, fas, raw, self.prep_swz, self.prep_gr, wrg)
        cute.arch.sync_warp()
        cute.arch.barrier()  # raw gates; F_B is free for the operand block
        slot, pending = table[0, SLOT], table[0, PENDING]
        po = cute.make_rmem_tensor(T, Float32)
        for t in cutlass.range_constexpr(T):
            po[t] = Float32(0)
        pt = zeros(6, Int64)
        ops = (xv, v_s, g_s, fw_s, fu_s, fd_s, ce_s)
        if slot > 0:
            self.prep_item(args, 0, tid, 0, slot, pending, table[0, CONV_OFFSET], raw,
                           hcs[0, None, None], buffers, ops, (sums[0, None, None],),
                           kgo[0, None, None], pt, po, po)  # fmt: skip (KFUNI: pr unused in split builds)
        fence_async_shared()
        self.group_sync(0)
        if tid == 0:
            if slot > 0:
                rec = table[0, RECORD]
                part_bytes: cutlass.Constexpr = K * self.window * conv_type.width // 8
                store_bulk(at(args[19], rec, head, 0, 0), at(kgo, 0, 0, 0), T * 2 * K * 2)
                page = conv_state[Int64(table[0, CONV_SLOT]), None, None]
                for part in cutlass.range_constexpr(3):
                    store_bulk(at(page, part * dim + head * K, 0),
                               at(convs, 0, part, 0), part_bytes)  # fmt: skip
                store_bulk(at(scratch, item, 0), base, WORDS * 4)
                bulk_commit()
                wait_bulk_reads()

    @cute.jit
    def prep_stage_fb(self, args, table, fbs, tid):
        """Split mode: the F_B rows of the item's head by 16-byte cp.async (weights:
        issued before the PDL wait, their own commit group)."""
        f_b = args[16]
        head = table[0, HEAD]
        FB: cutlass.Constexpr = K * K * 2 // 16
        for r in cutlass.range_constexpr(FB // GROUP_THREADS):
            i = tid + r * GROUP_THREADS
            dst = i % 16
            if cutlass.const_expr(self.prep_swz):  # KFSZ v0.1: chunk rotated by (row mod 8)
                dst = (i % 16 + (i // 16) % 8) % 16
            copy_g2s(at(fbs, 0, i // 16, dst * 8), at(f_b, head * K + i // 16, (i % 16) * 8))
        cute.arch.cp_async_commit_group()

    @cute.jit
    def prep_fb_fragments(self, args, head, tid, wr):
        """KFGD GR v0.1 (split prep, one item a CTA, 4 warps): this thread's F_B MMA A-fragments of the item's head, global ->
        registers (static weights, issued before the PDL wait): wr[m, chunk] = F_B[head K + 32 wq + 16 m + group_id (+8),
        16 chunk + 4 quarter .. +3], the words gate_projection's LDS.64 read from the staged rows (row-major or KFSZ-rotated)."""
        f_b = args[16]
        lane, warp = tid % 32, tid // 32
        group_id, quarter = lane >> 2, lane & 3
        wq = warp % 4
        for m in cutlass.range_constexpr(2):
            for chunk in cutlass.range_constexpr(8):
                row = head * K + 32 * wq + 16 * m + group_id
                col = 16 * chunk + 4 * quarter
                low = load_global_u32x2(at(f_b, row, col))
                high = load_global_u32x2(at(f_b, row + 8, col))
                wr[m, chunk, 0], wr[m, chunk, 2] = low
                wr[m, chunk, 1], wr[m, chunk, 3] = high

    @cute.jit
    def prep_stage(self, args, table, fbs, buffers, tid):
        """Split mode's prep inputs by 16-byte cp.async (no mbarrier: with mbarriers, a
        prep CTA that started after another of the same grid had left its SM faulted
        at mbarrier.init, KDAFLOW2 dbg11/12): q / k / v and output gate rows, the
        convolution window and, with a pending commit, its records; the bytes
        ``stage_item`` moves. The caller waits (cp.async.wait_group 0) and syncs."""
        x, conv_state, gate = args[0], args[3], args[11]
        convs, xs, gs, kgs, uss = buffers
        T: cutlass.Constexpr = self.tokens
        H: cutlass.Constexpr = self.heads
        dim: cutlass.Constexpr = H * K
        csize: cutlass.Constexpr = conv_state.element_type.width // 8
        head, slot, pending = table[0, HEAD], table[0, SLOT], table[0, PENDING]
        token = table[0, REQUEST] * T
        if slot > 0:
            ROWS: cutlass.Constexpr = 4 * T * 16  # gates, then x parts: T rows of 16 chunks
            for r in cutlass.range_constexpr(-(-ROWS // GROUP_THREADS)):
                i = tid + r * GROUP_THREADS
                if i < ROWS:
                    part, t, ch = i // (T * 16), (i // 16) % T, i % 16
                    if part == 0:
                        copy_g2s(at(gs, t, ch * 8), at(gate, token + t, head * K + ch * 8))
                    else:
                        copy_g2s(at(xs, t, part - 1, ch * 8),
                                 at(x, token + t, (part - 1) * dim + head * K + ch * 8))  # fmt: skip
            PER: cutlass.Constexpr = 16 // csize  # window elements per chunk
            WCH: cutlass.Constexpr = K * self.window // PER
            page = conv_state[Int64(table[0, CONV_SLOT]), None, None]
            for r in cutlass.range_constexpr(-(-3 * WCH // GROUP_THREADS)):
                i = tid + r * GROUP_THREADS
                if i < 3 * WCH:
                    part, e = i // WCH, (i % WCH) * PER
                    copy_g2s(at(convs, part, e),
                             at(page, part * dim + head * K + e // self.window,
                                e % self.window))  # fmt: skip
            if pending > 0:
                rec = table[0, RECORD]
                KCH: cutlass.Constexpr = T * 2 * K * 2 // 16
                UCH: cutlass.Constexpr = T * K * 4 // 16
                for r in cutlass.range_constexpr(-(-(KCH + UCH) // GROUP_THREADS)):
                    i = tid + r * GROUP_THREADS
                    if i < KCH:
                        copy_g2s(at(kgs, i // 32, (i % 32) * 8),
                                 at(args[19], rec, head, i // 32, (i % 32) * 8))  # fmt: skip
                    elif i < KCH + UCH:
                        u = i - KCH
                        copy_g2s(at(uss, u // 32, (u % 32) * 4),
                                 at(args[18], rec, head, u // 32, (u % 32) * 4))  # fmt: skip
        cute.arch.cp_async_commit_group()

    @cute.jit
    def stage_ops(self, args, table, j, first, blk, ops, barrier, c):
        """Split mode: bulk-copy table item j's scan operands (scratch row first + j)
        into operand block ``blk`` (group thread 0)."""
        xv, v_s, g_s, fw_s, fu_s, fd_s, ce_s = ops
        scratch = args[len(args) - 1 - self.pmap]
        T: cutlass.Constexpr = self.tokens
        if c == 0:
            if table[j, SLOT] > 0:
                row = first + j
                cute.arch.mbarrier_arrive_and_expect_tx(barrier, split_words(T) * 4)
                copy_g2s(at(xv, blk, 0), at(scratch, row, 0), 4 * T * K * 4, barrier)
                copy_g2s(at(fu_s, blk, 0, 0), at(scratch, row, 4 * T * K), T * K * 4,
                         barrier)  # fmt: skip
                copy_g2s(at(fd_s, blk, 0), at(scratch, row, 5 * T * K), K * 4, barrier)
                copy_g2s(at(ce_s, blk, 0), at(scratch, row, 5 * T * K + K), T * T * 4,
                         barrier)  # fmt: skip
                copy_g2s(at(g_s, blk, 0, 0), at(scratch, row, 5 * T * K + K + T * T),
                         T * K * 2, barrier)  # fmt: skip
            else:
                cute.arch.mbarrier_arrive_and_expect_tx(barrier, 0)

    @cute.jit
    def split_body(self, args):
        """Split mode's persistent kernel: ``body`` without the gate projection and the
        prep inputs; the state stream starts before the PDL wait (the prep kernel
        does not write the state); two operand blocks per group."""
        output = args[10]
        beta = args[5]
        T: cutlass.Constexpr = self.tokens
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        requests: cutlass.Constexpr = output.shape[0] // T
        total_items: cutlass.Constexpr = self.heads * requests
        first = Int32(total_items * cta // self.ctas)
        count = Int32(total_items * (cta + 1) // self.ctas) - first
        NB: cutlass.Constexpr = 2 * GROUPS
        smem = cutlass.utils.SmemAllocator()
        pages = alloc(smem, Float32, (self.slots, K * K), align=1024)
        table = alloc(smem, Int32, (self.items, META))
        betas = alloc(smem, Float32, (self.items, 8))
        qkvd = alloc(smem, Float32, (NB, 4, T, K), align=128)
        xv = cute.make_tensor(
            at(qkvd, 0, 0, 0, 0),
            cute.make_layout((NB, 2 * T * K), stride=(4 * T * K, 1)),
        )
        v_s, fw_s = qkvd[None, 2, None, None], qkvd[None, 3, None, None]
        fu_s = alloc(smem, Float32, (NB, T, K), align=128)
        fd_s = alloc(smem, Float32, (NB, K), align=128)
        ce_s = alloc(smem, Float32, (NB, T * T), align=128)
        g_s = alloc(smem, BFloat16, (NB, T, K), align=128)
        sums = alloc(smem, Float32, (GROUPS, sums_count(T), 4))
        # One operand barrier per block (g + GROUPS b): a block's barrier is re-armed
        # only after the whole group finished the item that used it last.
        bars = cute.recast_ptr(smem.allocate(8 * (2 * self.slots + NB), 8),
                               dtype=cutlass.Uint64)
        state_full, stage_full = bars, bars + 2 * self.slots
        if tid == 0:
            for s in cutlass.range_constexpr(2 * self.slots):
                cute.arch.mbarrier_init(state_full + s, PAGE_BYTES // COPY_BYTES)
            for b in cutlass.range_constexpr(NB):
                cute.arch.mbarrier_init(stage_full + b, 1)
            cute.arch.mbarrier_init_fence()
        if tid < count:
            head, request, slot, conv_slot, conv_offset, pending, rec = self.item_info(
                args, first + tid
            )
            table[tid, SLOT] = slot
            table[tid, HEAD] = head
            table[tid, REQUEST] = request
            table[tid, CONV_SLOT] = conv_slot
            table[tid, CONV_OFFSET] = conv_offset
            table[tid, PENDING] = pending
            table[tid, RECORD] = rec
        cute.arch.sync_warp()
        cute.arch.barrier()
        h0 = first // requests
        # The state stream before the PDL wait: the prep kernel does not touch it.
        if tid == 0:
            for s in cutlass.range_constexpr(self.slots):
                if s < count:
                    self.load_page(args, pages, s, table, s, state_full, 4)
        if tid < count * T:
            item, t = tid // T, tid % T
            row = table[item, REQUEST] * T + t
            betas[item, t] = triton_sigmoid(Float32(beta[row, table[item, HEAD]]))
        cute.arch.sync_warp()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        g = tid // GROUP_THREADS
        c = tid % GROUP_THREADS
        ops = (xv, v_s, g_s, fw_s, fu_s, fd_s, ce_s)
        if g < count:
            self.stage_ops(args, table, g, first, g, ops, stage_full + g, c)
        cute.arch.sync_warp()
        cute.arch.barrier()  # betas
        if cutlass.const_expr("loop" not in self.skip):
            self.split_items(args, g, c, count, first, pages, table, betas, ops,
                             (sums[g, None, None],), state_full, stage_full)  # fmt: skip
        if cutlass.const_expr(self.mx):
            cute.arch.barrier()  # both groups' outputs stored
            self.quantize_outputs(args, tid, count, table)

    @cute.jit
    def split_items(self, args, g, c, count, first, pages, table, betas, ops, sums_g,
                    state_full, stage_full):  # fmt: skip
        """``group_items`` in split mode: operands streamed in one item ahead (block
        g + GROUPS (jj % 2)), then scan, solve and the gated norm."""
        xv, v_s, g_s, fw_s, fu_s, fd_s, ce_s = ops
        state, output = args[9], args[10]
        T: cutlass.Constexpr = self.tokens
        lane, warp = c % 32, c // 32
        lane_in, base = c % LANES, (c // LANES) * ROWS
        own = base + lane_in
        if cutlass.const_expr(T > 4):
            own = base + 4 * (lane_in & 1) + 2 * ((lane_in >> 2) & 1) + ((lane_in >> 1) & 1)
        col = c
        if cutlass.const_expr(T > 4):
            col = own
        nw = args[12][col]
        mine = (count - g + 1) // 2
        po = cute.make_rmem_tensor(T, Float32)
        pg = cute.make_rmem_tensor(T, Float32)
        pm = cute.make_rmem_tensor(3, Int32)
        for t in cutlass.range_constexpr(T):
            po[t] = Float32(0)
        pm[0] = Int32(0)
        for jj in cutlass.range(mine, unroll=1):
            j = g + GROUPS * jj
            blk = g + GROUPS * (jj % 2)
            slot, head = table[j, SLOT], table[j, HEAD]
            pending, rec = table[j, PENDING], table[j, RECORD]
            token = table[j, REQUEST] * T
            self.bwait(stage_full + blk, (jj // 2) % 2, "split stage_full")
            for t in cutlass.range_constexpr(T):
                pg[t] = Float32(g_s[blk, t, col])
            if jj + 1 < mine:  # the next item's operands into the other block
                nb = g + GROUPS * ((jj + 1) % 2)
                self.stage_ops(args, table, j + GROUPS, first, nb, ops, stage_full + nb, c)
            cute.arch.sync_warp()
            s = j % self.slots
            self.bwait(page_barrier(state_full, j, self.slots),
                       page_parity(j, self.slots), "state_full")  # fmt: skip
            if slot > 0:
                stored = pending > 0
                destination = state[Int64(slot), head, None, None]
                if cutlass.const_expr(T <= 4):
                    acc = cute.make_rmem_tensor((ROWS, 2 * T), Float32)
                    self.scan(acc, blk, s, pages, pending, lane_in, base, xv, fw_s, fu_s,
                              fd_s, destination, stored)  # fmt: skip
                elif cutlass.const_expr(self.scan_tc):  # wkda KFTC v0.1: 3xTF32 dot, outputs in the served lane order
                    values = self.scan_tc_item(blk, s, pages, pending, lane, warp, xv, fw_s, fu_s, fd_s,
                                               destination, stored)  # fmt: skip
                else:
                    values = self.scan_halves(blk, s, pages, pending, lane_in, base, xv,
                                              fw_s, fu_s, fd_s, destination, stored)  # fmt: skip
                fence_async_shared()
                cute.arch.sync_warp()
                if lane == 0:
                    if j + self.slots < count:
                        self.load_quarter(args, pages, s, table, j + self.slots,
                                          state_full, warp)  # fmt: skip
                cute.arch.sync_warp()
                if cutlass.const_expr(T <= 4):
                    values = self.rows_reduce(acc, lane_in)
                self.solve(values, blk, betas, j, own, v_s, ce_s,
                           args[18][rec, head, None, None], po)  # fmt: skip
                pm[0], pm[1], pm[2] = Int32(1), token, head
                self.finish_alone(args, g, c, sums_g[0], po, pg, pm, nw, col)
                pm[0] = Int32(0)
            else:
                self.release_slot(args, c, j, count, pages, table, state_full, False)
                for t in cutlass.range_constexpr(T):
                    output[token + t, head * K + c] = BFloat16(0)
                # One group sync per item, as finish_alone's on a real item: every warp
                # has waited on and read this item's block before the next iteration
                # re-arms and refills it (else a lagging warp after padded items could
                # see the stage barrier's parity flip twice, or read refilled gates).
                self.group_sync(g)

    @cute.jit
    def body(self, args):
        k0 = Int64(0)
        if cutlass.const_expr(self.trace):
            k0 = clock64()
        conv_state, output = args[3], args[10]
        f_a, beta, f_b = args[4], args[5], args[16]
        T: cutlass.Constexpr = self.tokens
        H: cutlass.Constexpr = self.heads
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        requests: cutlass.Constexpr = output.shape[0] // T
        total_items: cutlass.Constexpr = H * requests
        first = Int32(total_items * cta // self.ctas)
        count = Int32(total_items * (cta + 1) // self.ctas) - first
        conv_type: cutlass.Constexpr = conv_state.element_type

        smem = cutlass.utils.SmemAllocator()
        pages = alloc(smem, Float32, (self.slots, K * K), align=1024)
        hcs = alloc(smem, Float32, (2, CONSTS, K))  # per head slot, channel
        raw = alloc(smem, BFloat16, (self.items, T, K), align=16)  # raw gates
        table = alloc(smem, Int32, (self.items, META))
        betas = alloc(smem, Float32, (self.items, 8))  # sigmoid(beta) per token
        # Per group: the 2q scan vectors (2 blocks), v (then the outputs), the fold
        # weights w_t.
        qkvd = alloc(smem, Float32, (GROUPS, 4, T, K), align=128)
        xv = cute.make_tensor(
            at(qkvd, 0, 0, 0, 0),
            cute.make_layout((GROUPS, 2 * T * K), stride=(4 * T * K, 1)),
        )
        v_s, fw_s = qkvd[None, 2, None, None], qkvd[None, 3, None, None]
        if cutlass.const_expr(vectors(T) != 2 * T):  # odd q: a padded vector block
            xv = alloc(smem, Float32, (GROUPS, vectors(T) * K), align=128)
        fu_s = alloc(smem, Float32, (GROUPS, T, K))  # the old corrections u_t
        # The prologue F_A scratch (``fas`` below) overlays qkvd and fu_s; a build with
        # more items reserves the bytes past them here, directly after fu_s, so the
        # scratch stays off the buffers that follow (fa_spill_bytes).
        FA_SPILL: cutlass.Constexpr = fa_spill_bytes(T, self.items)
        if cutlass.const_expr(FA_SPILL > 0):
            alloc(smem, Uint8, (FA_SPILL,))
        fd_s = alloc(smem, Float32, (GROUPS, K))  # D_n
        ce_s = alloc(smem, Float32, (GROUPS, T * T))  # the scan's token couplings
        g_s = alloc(smem, BFloat16, (GROUPS, T, K))
        convs = alloc(smem, conv_type, (GROUPS, self.conv_bufs, 3, K * self.window),
                      align=128)  # fmt: skip
        xs = alloc(smem, BFloat16, (GROUPS, T, 3, K), align=128)
        gs = alloc(smem, BFloat16, (GROUPS, T, K), align=128)
        kgs = alloc(smem, BFloat16, (GROUPS, T, 2 * K), align=128)
        uss = alloc(smem, Float32, (GROUPS, 2, T, K) if self.rdir else (GROUPS, T, K), align=128)  # wkda REC-DIRECT: 2 a group
        kgo = alloc(smem, BFloat16, (GROUPS, T, 2 * K), align=128)  # new key/gate
        sums = alloc(smem, Float32, (GROUPS, sums_count(T), 4))
        # Two page barriers per ring slot, alternating by the slot's generation
        # (item j // self.slots): see page_barrier.
        # (SmemAllocator.allocate(type, n) is ONE element aligned to n: allocate bytes.)
        NBARS: cutlass.Constexpr = 2 * self.slots + GROUPS + 2 + (1 if self.gtail else 0)  # wkda KFGT v0.2: + gt_full
        bars = cute.recast_ptr(smem.allocate(8 * NBARS, 8), dtype=cutlass.Uint64)
        state_full, stage_full = bars, bars + 2 * self.slots
        fb_full = bars + 2 * self.slots + GROUPS
        fa_full = bars + 2 * self.slots + GROUPS + 1
        gtx = None  # wkda KFGT v0.2: (gta, gt_full, fbs) for group_items
        # Prologue scratch: the F_B rows of the CTA's heads in the last page slot (its
        # page is loaded after the gate projection), the F_A rows of its items over
        # the q / k / v / decay blocks (unused until the first prep).
        fbs = cute.make_tensor(
            cute.recast_ptr(at(pages, self.slots - 1, 0), dtype=BFloat16),
            cute.make_layout((2, K, K), stride=(K * K, K, 1)),
        )
        fas = cute.make_tensor(
            cute.recast_ptr(at(qkvd, 0, 0, 0, 0), dtype=BFloat16),
            cute.make_layout((self.items, T, K), stride=(T * K, K, 1)),
        )

        if tid == 0:
            for s in cutlass.range_constexpr(2 * self.slots):  # one arrival per quarter
                cute.arch.mbarrier_init(state_full + s, PAGE_BYTES // COPY_BYTES)
            for g in cutlass.range_constexpr(GROUPS):
                cute.arch.mbarrier_init(stage_full + g, 1)
            cute.arch.mbarrier_init(fb_full, 1)
            cute.arch.mbarrier_init(fa_full, 1)
            if cutlass.const_expr(self.gtail):  # wkda KFGT v0.2: gt_full, one arrival per group-1 thread
                cute.arch.mbarrier_init(bars + 2 * self.slots + GROUPS + 2, GROUP_THREADS)
            cute.arch.mbarrier_init_fence()
            if cutlass.const_expr(self.psw):  # wkda KFPSW v0.4: tid 0 acquires the page map; the CTA barrier after the item table
                page_map_acquire(args[len(args) - 1].iterator)  # publishes it to every page-copy issuer (CUDA PG 4.12.2.2.3)
        # The item table: host-staged step metadata (slot table, accepted counts,
        # record rows, pending counts), no predecessor output.
        if tid < count:
            head, request, slot, conv_slot, conv_offset, pending, rec = self.item_info(
                args, first + tid
            )
            table[tid, SLOT] = slot
            table[tid, HEAD] = head
            table[tid, REQUEST] = request
            table[tid, CONV_SLOT] = conv_slot
            table[tid, CONV_OFFSET] = conv_offset
            table[tid, PENDING] = pending
            table[tid, RECORD] = rec
        cute.arch.sync_warp()
        cute.arch.barrier()
        if cutlass.const_expr(self.gtail):  # wkda KFGT v0.2: this CTA moves its gate tail to group 1 (KFOD v0.2's delayed CTAs with a tail)
            gta = Int32(0)
            gmax = (self.heads * (args[10].shape[0] // self.tokens) + self.ctas - 1) // self.ctas  # KFOD v0.2's max_count
            if count % 2 == 1:
                if count >= 3:
                    if gmax % 2 == 1:
                        gta = Int32(1)
        ps = zeros(8, Int64)  # TRACE: prologue stamps
        if cutlass.const_expr(self.trace):
            ps[1] = clock64()
        h0 = first // requests
        h1 = (first + count - 1) // requests
        heads = h1 - h0 + 1
        # Before the PDL wait: the channel weights of the CTA's heads (synchronous
        # loads, issued before the state stream they would queue behind), then the
        # first pages (this layer's state) and the F_B rows.
        hslot = tid // K
        BULK_HC: cutlass.Constexpr = self.bulk_head_constants(args)
        if cutlass.const_expr(self.w0):  # wkda KFW0 v0.2: one build line per traced shape
            assert PAGE_BYTES // COPY_BYTES == GROUP_THREADS // 32, "KFW0: one quarter per group-1 warp"
            w0k = (self.heads, self.tokens, self.ctas, self.items, self.mx, self.gtail)
            if cutlass.const_expr(w0k not in _W0OFF_BUILT):
                _W0OFF_BUILT.add(w0k)
                print(f"K31_KFLOW_W0OFF {self.w0} heads={self.heads} tokens={self.tokens} ctas={self.ctas} items={self.items} "
                      f"slots={self.slots} mx={self.mx} burst={int(bool(self.w0 & 1))} last={int(bool(self.w0 & 2) and not self.gtail)} "
                      f"plant={'w0p' if 'w0p' in self.skip else '-'} v=0.2", flush=True)
        if cutlass.const_expr(self.pro_hoist and BULK_HC):  # wkda KFPH v0.1: a_log (a weight) loads before the PDL wait, used after the betas
            phk = (self.heads, self.tokens, self.ctas, self.items, self.split, tuple(self.skip))
            if cutlass.const_expr(phk not in _PRO_HOIST_BUILT):  # trace time: one build line per traced shape
                _PRO_HOIST_BUILT.add(phk)
                print(f"K31_KFLOW_PRO_HOIST {self.pro_hoist} heads={self.heads} tokens={self.tokens} ctas={self.ctas} items={self.items} "
                      f"split={self.split} bulk_hc=1 eff=1 plant={'phplant' if 'phplant' in self.skip else '-'} v=0.1", flush=True)
            alog_r = Float32(0)
            if hslot < heads:
                alog_r = Float32(args[6][h0 + hslot])
            if cutlass.const_expr("phplant" in self.skip):  # rig-only plant: a wrong decay constant
                alog_r = alog_r * Float32(0.5)
        if cutlass.const_expr(BULK_HC):  # conv weight and dt rows: 13 copies a head
            lane, hw = tid % 32, tid // 32
            if hw < heads:
                rows = hcs[hw, None, None]
                if lane < 12:
                    copy_g2s(at(rows, lane, 0),
                             at(args[1], lane // 4, lane % 4, (h0 + hw) * K), K * 4,
                             fb_full)  # fmt: skip
                if lane == 12:
                    copy_g2s(at(rows, DT, 0), at(args[7], (h0 + hw) * K), K * 4, fb_full)
        elif hslot < heads:
            self.head_constants(hcs[hslot, None, None], args, h0 + hslot, tid % K)
        if tid == 0:  # F_B first (L2-resident): the gate projection waits on it
            hc_bytes = 0
            if cutlass.const_expr(BULK_HC):
                hc_bytes = heads * 13 * K * 4
            cute.arch.mbarrier_arrive_and_expect_tx(fb_full,
                                                    heads * K * K * 2 + hc_bytes)  # fmt: skip
            for h in cutlass.range_constexpr(2):
                if h < heads:
                    copy_g2s(at(fbs, h, 0, 0), at(f_b, (h0 + h) * K, 0), K * K * 2,
                             fb_full)  # fmt: skip
        cute.arch.sync_warp()
        if cutlass.const_expr(self.trace):
            ps[2] = clock64()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.trace):
            ps[3] = clock64()
        # The F_A rows (16 B per thread, all in flight at once) and the betas:
        # synchronous loads, before the page burst they would queue behind (dozens
        # of small bulk copies cost thousands of cycles of issue).
        FA_CHUNKS: cutlass.Constexpr = K * 2 // 16
        FA_ROUNDS: cutlass.Constexpr = -(-self.items * T * FA_CHUNKS // THREADS)
        fav = cute.make_rmem_tensor((FA_ROUNDS, 4), Uint32)
        for k in cutlass.range_constexpr(FA_ROUNDS):
            idx = tid + k * THREADS
            item = idx // (T * FA_CHUNKS)
            if item < count:
                t, part = (idx // FA_CHUNKS) % T, idx % FA_CHUNKS
                row = table[item, REQUEST] * T + t
                v = load_global_u32x4(at(f_a, row, part * 8))
                for e in cutlass.range_constexpr(4):
                    fav[k, e] = v[e]
        if tid < count * T:  # read by the groups after the gate projection's barrier
            item, t = tid // T, tid % T
            row = table[item, REQUEST] * T + t
            betas[item, t] = triton_sigmoid(Float32(beta[row, table[item, HEAD]]))
        if cutlass.const_expr(BULK_HC):  # noqa: SIM102
            if hslot < heads:  # read by the groups after the gate projection's barrier
                if cutlass.const_expr(self.pro_hoist):  # wkda KFPH v0.1: the value loaded before the PDL wait
                    hcs[hslot, A_EXP, tid % K] = triton_exp(alog_r)
                else:
                    hcs[hslot, A_EXP, tid % K] = triton_exp(Float32(args[6][h0 + hslot]))
        for k in cutlass.range_constexpr(FA_ROUNDS):
            idx = tid + k * THREADS
            item = idx // (T * FA_CHUNKS)
            if item < count:
                t, part = (idx // FA_CHUNKS) % T, idx % FA_CHUNKS
                fpart = part
                if cutlass.const_expr(self.fswz and "zfa" not in self.skip):  # KFSB v0.1: units rotated by t (zfa: plant)
                    fpart = ((part // 2 + t) % 8) * 2 + part % 2
                if cutlass.const_expr(self.gtail):  # wkda KFGT v0.2: a tail item's F_A rows go to raw[item] (fas layout)
                    fto = Int32(0)
                    if gta == 1:
                        if item >= 2:
                            fto = Int32(1)
                    if fto == 1:
                        store_shared_u32x4(at(raw, item, t, fpart * 8), [fav[k, e] for e in range(4)])
                    else:
                        store_shared_u32x4(at(fas, item, t, fpart * 8), [fav[k, e] for e in range(4)])
                else:
                    store_shared_u32x4(at(fas, item, t, fpart * 8),
                                       [fav[k, e] for e in range(4)])  # fmt: skip
        g = tid // GROUP_THREADS
        c = tid % GROUP_THREADS
        buffers = (
            convs[g, None, None, None], xs[g, None, None, None], gs[g, None, None],
            kgs[g, None, None], uss[g, None, None, None] if self.rdir else uss[g, None, None],
        )  # fmt: skip
        if g < count:  # the group's first item's inputs
            self.stage_item(args, table, g, (*buffers[:4], buffers[4][0, None, None]) if self.rdir else buffers,
                            stage_full + g, 0, c)  # fmt: skip
        cute.arch.sync_warp()
        if cutlass.const_expr(self.trace):
            ps[0] = clock64()
        self.bwait(fb_full, 0, "fb_full")
        if cutlass.const_expr(self.trace):
            ps[7] = clock64()
        # The state stream starts once the small copies the prologue waits on have
        # landed (issued earlier, they queue behind the chip-wide page burst); its
        # first pages fill during the gate projection.
        if cutlass.const_expr(self.w0 & 1):  # wkda KFW0 v0.2 BURST: group 1's warps, one quarter each
            if tid >= GROUP_THREADS:
                if tid % 32 == 0:
                    for s in cutlass.range_constexpr(self.slots - 1):
                        if s < count:
                            self.w0_quarter(args, pages, s, table, s, state_full, (tid - GROUP_THREADS) // 32)
        else:
            if tid == 0:
                for s in cutlass.range_constexpr(self.slots - 1):
                    if s < count:
                        self.load_page(args, pages, s, table, s, state_full, 4)
        cute.arch.sync_warp()
        cute.arch.barrier()  # F_A
        if cutlass.const_expr(self.trace):
            ps[4] = clock64()
        if cutlass.const_expr("gate" not in self.skip):
            if cutlass.const_expr(self.gtail):  # wkda KFGT v0.2: items 0 / 1 only where group 1 takes the tail
                gtop = Int32(count)
                if gta == 1:
                    gtop = Int32(2)
                self.gate_projection(tid, count, h0, table, fbs, fas, raw, top=gtop)
            else:
                self.gate_projection(tid, count, h0, table, fbs, fas, raw)
        if cutlass.const_expr(self.gtail):  # wkda KFGT v0.2: every thread's F_B reads before a later bulk page load into that slot
            fence_async_shared()
            gtx = (gta, bars + 2 * self.slots + GROUPS + 2, fbs)
        cute.arch.sync_warp()
        cute.arch.barrier()  # raw gates; the last page slot and the blocks are free
        if cutlass.const_expr(self.trace):
            ps[5] = clock64()
            if tid == 0:
                self.bwait(state_full, 0, "trace page 0")
                ps[6] = clock64()
                cta_t, _, _ = cute.arch.block_idx()
                if cta_t % 53 == 0:
                    cute.printf("PTRACE cta {} count {} table {} hc+issue {} pdl {} fa+stage-issue {} fbwait {} fawait+burst {} gate {} page0 {}", cta_t, count, ps[1] - k0, ps[2] - ps[1], ps[3] - ps[2], ps[0] - ps[3], ps[7] - ps[0], ps[4] - ps[7], ps[5] - ps[4], ps[6] - k0)  # noqa: E501
        if cutlass.const_expr((self.w0 & 2) and not self.gtail):  # wkda KFW0 v0.2 LAST: group 1's warps, one quarter each
            if tid >= GROUP_THREADS:
                if tid % 32 == 0:
                    if self.slots - 1 < count:
                        self.w0_quarter(args, pages, self.slots - 1, table, self.slots - 1, state_full,
                                        (tid - GROUP_THREADS) // 32)  # fmt: skip
        else:
            if tid == 0:
                if self.slots - 1 < count:
                    last = self.slots - 1
                    if cutlass.const_expr(self.gtail):  # wkda KFGT v0.2: F_B stays in the last slot for group 1's tail; group 1 issues it
                        if gtx[0] == 0:
                            self.load_page(args, pages, last, table, last, state_full, 2)
                    else:
                        self.load_page(args, pages, last, table, last, state_full, 2)
        cute.arch.sync_warp()
        ops = (xv, v_s, g_s, fw_s, fu_s, fd_s, ce_s)
        outs = (kgo[g, None, None],)
        sums_g = (sums[g, None, None],)
        if cutlass.const_expr("loop" not in self.skip):
            self.group_items(args, g, c, count, h0, pages, table, betas, raw, hcs,
                             buffers, ops, outs, sums_g, state_full,
                             stage_full + g, k0, gtx=gtx)  # fmt: skip
        if cutlass.const_expr(self.mx):
            cute.arch.barrier()  # both groups' outputs stored
            self.quantize_outputs(args, tid, count, table)
        if cutlass.const_expr(EXIT_WAIT):  # wkda KFEW v0.1: no bulk store reads this CTA's shared memory after it exits
            ewk = (self.heads, self.tokens, self.ctas, self.items, self.split, tuple(self.skip))
            if cutlass.const_expr(ewk not in _EXIT_WAIT_BUILT):  # trace time: one build line per traced shape
                _EXIT_WAIT_BUILT.add(ewk)
                ewp = 'krplant' if 'krplant' in self.skip else '-'
                print(f"K31_KFLOW_EXIT_WAIT {EXIT_WAIT} heads={self.heads} tokens={self.tokens} ctas={self.ctas} items={self.items} "
                      f"split={self.split} mx={self.mx} plant={ewp} v=0.1", flush=True)
            if tid % GROUP_THREADS == 0:  # the threads that commit the record / window bulk groups (group_items, c == 0)
                wait_bulk_reads()

    @cute.jit
    def gate_projection(self, tid, count, h0, table, fbs, fas, raw, swz: cutlass.Constexpr = False,
                        pre: cutlass.Constexpr = False, wr_pre=None, top=None):
        """raw[j, t, f] = BF16(F_B[head_j] @ F_A[j, t]) for the CTA's items (warp w:
        features 32 (w % 4) + [0, 32), items w // 4, w // 4 + 2, ...; KdaWS's MMA
        chain per item). Results are held until every warp has read F_A (which
        overlays the operand blocks). wkda KFGDS v0.1 (GDS, ROLL bit 64): stored as computed
        instead (raw is its own allocation: it overlays neither F_A nor F_B)."""
        T: cutlass.Constexpr = self.tokens
        lane, warp = tid % 32, tid // 32
        group_id, quarter = lane >> 2, lane & 3
        wq, half = warp % 4, warp // 4
        PER: cutlass.Constexpr = self.items // 2
        fz: cutlass.Constexpr = self.fswz  # KFSB v0.1 (False on split builds: the split prep keeps its own layout)
        assert not (swz and fz), "KFSZ v0.4: the split prep layout and KFSB are exclusive (split builds have fswz False)"
        fq: cutlass.Constexpr = self.fbq  # KFBQ v0.1: F_B in fragment order (runtime item loop only)
        fqk: cutlass.Constexpr = "fqk" in self.skip  # KFBQ rig plant: fragment words 1 and 2 swapped
        gds: cutlass.Constexpr = self.gds  # wkda KFGDS v0.1: raw gates stored as computed (runtime item loop only)
        gdp: cutlass.Constexpr = "gdsp" in self.skip  # KFGDS rig plant: features f and f ^ 8 swapped in the direct store
        acc = cute.make_rmem_tensor((PER, 2, 4), Float32)
        wr = cute.make_rmem_tensor((2, 8, 4), Uint32)
        if cutlass.const_expr(pre):  # KFGD GR v0.1: the split prep preloaded this thread's fragments (one item, one head)
            assert count == 1, "GR: one item a prep CTA"
            wr = wr_pre
        cached = Int32(-1)
        if cutlass.const_expr(self.roll & 64):
            # wkda KFGP bit 64: one runtime item loop (fresh names; no loop-carried Python ints). Bit-identical.
            gchains: cutlass.Constexpr = 4 if self.gate_mode == 1 else 1
            if cutlass.const_expr(self.roll & 128 and not gds):
                for gz in cutlass.range_constexpr(PER):
                    for gm0 in cutlass.range_constexpr(2):
                        for ge0 in cutlass.range_constexpr(4):
                            acc[gz, gm0, ge0] = Float32(0)
            gtop = count if top is None else top  # wkda KFGT v0.2: items < top only (a Python alias of count when top is None)
            for gi in cutlass.range(PER, unroll=1):
                gj = half + 2 * gi
                if gj < gtop:
                    ghead = table[gj, HEAD]
                    if ghead != cached:
                        gfb = fbs[ghead - h0, None, None]
                        for gm in cutlass.range_constexpr(2):
                            for gch in cutlass.range_constexpr(8):
                                if cutlass.const_expr(fq):  # KFBQ v0.1: one 16-byte A fragment, already in operand order
                                    gq = load_shared_u32x4(at(gfb, 2 * (8 * (2 * wq + gm) + gch) + (lane >> 4), 8 * (lane & 15)))
                                    if cutlass.const_expr(fqk):  # rig plant: words 1 and 2 swapped (must change the results)
                                        wr[gm, gch, 0], wr[gm, gch, 2], wr[gm, gch, 1], wr[gm, gch, 3] = gq
                                    if cutlass.const_expr(not fqk):
                                        wr[gm, gch, 0], wr[gm, gch, 1], wr[gm, gch, 2], wr[gm, gch, 3] = gq
                                if cutlass.const_expr(not fq):
                                    gfeat = 32 * wq + 16 * gm + group_id
                                    gcol = 16 * gch + 4 * quarter
                                    if cutlass.const_expr(fz):  # KFSB v0.1: gfeat % 8 == group_id
                                        gcol = ((gch + group_id) % 8) * 16 + 4 * quarter
                                    glow = load_shared_u32x2(at(gfb, gfeat, gcol))
                                    ghigh = load_shared_u32x2(at(gfb, gfeat + 8, gcol))
                                    wr[gm, gch, 0], wr[gm, gch, 2] = glow
                                    wr[gm, gch, 1], wr[gm, gch, 3] = ghigh
                        cached = ghead
                    cute.arch.sync_warp()  # converged for mma.sync
                    for gm in cutlass.range_constexpr(2):
                        gpart = zeros((gchains, 4), Float32)
                        for gch in cutlass.range_constexpr(8):
                            gchain: cutlass.Constexpr = gch // 2 if self.gate_mode == 1 else 0
                            gwa = tuple(wr[gm, gch, gx] for gx in range(4))
                            gacol = 16 * gch + 4 * quarter
                            if cutlass.const_expr(fz):  # KFSB v0.1: row group_id % T, units rotated by it
                                gacol = ((gch + group_id % T) % 8) * 16 + 4 * quarter
                            gab = load_shared_u32x2(at(fas, gj, group_id % T, gacol))
                            mma_into(gpart[gchain, None], gwa, gab, bf16=True)
                        for ge in cutlass.range_constexpr(4):
                            gval = gpart[0, ge]
                            if cutlass.const_expr(self.gate_mode == 1):
                                gval = Float32(0) + (((gval + gpart[1, ge]) + gpart[2, ge]) + gpart[3, ge])
                            if cutlass.const_expr(gds):  # wkda KFGDS v0.1: stored now by runtime item index (raw overlays no F_A / F_B)
                                gt = 2 * quarter + ge % 2
                                gfr = 32 * wq + 16 * gm + group_id + 8 * ((1 - ge // 2) if gdp else (ge // 2))
                                if gt < T:
                                    grc = gfr
                                    if cutlass.const_expr(fz):  # KFSB v0.1: raw row t's 16-byte chunks rotated by t // 2
                                        grc = ((gfr // 8 + gt // 2) % 16) * 8 + gfr % 8
                                    raw[gj, gt, grc] = BFloat16(gval)
                            elif cutlass.const_expr(self.roll & 128):
                                for gz in cutlass.range_constexpr(PER):
                                    acc[gz, gm, ge] = Float32(cutlass.select_(gi == gz, gval, acc[gz, gm, ge]))
                            else:
                                acc[gi, gm, ge] = gval
        for i in cutlass.range_constexpr(0 if self.roll & 64 else PER):
            j = half + 2 * i
            if j < count:
                head = table[j, HEAD]
                if head != cached:
                    if cutlass.const_expr(not pre):  # KFGD GR v0.1: with pre, the caller loaded wr
                        fb = fbs[head - h0, None, None]
                        for m in cutlass.range_constexpr(2):
                            for chunk in cutlass.range_constexpr(8):
                                feature = 32 * wq + 16 * m + group_id
                                col = 16 * chunk + 4 * quarter
                                if cutlass.const_expr(fz):  # KFSB v0.1: feature % 8 == group_id
                                    col = ((chunk + group_id) % 8) * 16 + 4 * quarter
                                if cutlass.const_expr(swz):  # KFSZ v0.1: feature % 8 == group_id
                                    col = ((2 * chunk + (quarter >> 1) + group_id) % 16) * 8 + 4 * (quarter & 1)
                                low = load_shared_u32x2(at(fb, feature, col))
                                high = load_shared_u32x2(at(fb, feature + 8, col))
                                wr[m, chunk, 0], wr[m, chunk, 2] = low
                                wr[m, chunk, 1], wr[m, chunk, 3] = high
                    cached = head
                cute.arch.sync_warp()  # converged for mma.sync
                for m in cutlass.range_constexpr(2):
                    chains: cutlass.Constexpr = 4 if self.gate_mode == 1 else 1
                    part = zeros((chains, 4), Float32)
                    for chunk in cutlass.range_constexpr(8):
                        chain: cutlass.Constexpr = (
                            chunk // 2 if self.gate_mode == 1 else 0
                        )
                        wa = tuple(wr[m, chunk, e] for e in range(4))
                        acol = 16 * chunk + 4 * quarter
                        if cutlass.const_expr(fz):  # KFSB v0.1: row group_id % T, units rotated by it
                            acol = ((chunk + group_id % T) % 8) * 16 + 4 * quarter
                        if cutlass.const_expr(swz):  # KFSZ v0.1: row group_id % T
                            acol = ((2 * chunk + (quarter >> 1) + (group_id % T) % 8) % 16) * 8 + 4 * (quarter & 1)
                        ab = load_shared_u32x2(at(fas, j, group_id % T, acol))
                        mma_into(part[chain, None], wa, ab, bf16=True)
                    for e in cutlass.range_constexpr(4):
                        value = part[0, e]
                        if cutlass.const_expr(self.gate_mode == 1):
                            value = Float32(0) + (
                                ((value + part[1, e]) + part[2, e]) + part[3, e]
                            )
                        acc[i, m, e] = value
        cute.arch.sync_warp()
        if cutlass.const_expr(not gds):  # wkda KFGDS v0.1: with GDS every result is already in raw, which overlays no F_A
            cute.arch.barrier()  # every warp has read F_A
        wtop = count if top is None else top  # wkda KFGT v0.2: raw rows >= top hold F_A rows (group 1 projects them)
        for i in cutlass.range_constexpr(0 if gds else PER):
            j = half + 2 * i
            if j < wtop:
                for m in cutlass.range_constexpr(2):
                    for e in cutlass.range_constexpr(4):
                        t = 2 * quarter + e % 2
                        feature = 32 * wq + 16 * m + group_id + 8 * (e // 2)
                        if t < T:
                            rcol = feature
                            if cutlass.const_expr(fz):  # KFSB v0.1: raw row t's 16-byte chunks rotated by t // 2
                                rcol = ((feature // 8 + t // 2) % 16) * 8 + feature % 8
                            raw[j, t, rcol] = BFloat16(acc[i, m, e])

    # ------------------------------------------------------------- group loop
    @cute.jit
    def gate_tail(self, args, c, count, h0, pages, table, fbs, raw, gt_full, state_full):
        """wkda KFGT v0.2 (group 1, thread c; warp wq = c // 32 projects features 32 wq + [0, 32), as the prologue's
        warp 4 + wq does): raw[j] = BF16(F_B[head_j] @ F_A[j]) in place for the tail items j = 2 .. count - 1, whose
        F_A rows the prologue stored in raw[j] (fas layout). Per item: every warp reads raw[j] (MMA B operand), a group
        barrier, then the gates (raw's layout). Then each thread fences its F_B reads (before the bulk page load into
        their slot) and arrives on gt_full (release.cta; count 128: group 0's wait orders every thread's own tail
        writes), a group barrier (every F_B read fenced), and thread 0 loads the last slot's page.
        The MMA chain per item is gate_projection's runtime loop: bit-identical."""
        T: cutlass.Constexpr = self.tokens
        lane, wq = c % 32, c // 32
        group_id, quarter = lane >> 2, lane & 3
        gchains: cutlass.Constexpr = 4 if self.gate_mode == 1 else 1
        wr = cute.make_rmem_tensor((2, 8, 4), Uint32)
        acc = cute.make_rmem_tensor((2, 4), Float32)
        cached = Int32(-1)
        for gi in cutlass.range(count - 2, unroll=1):
            gj = gi + 2
            ghead = table[gj, HEAD]
            if ghead != cached:
                gfb = fbs[ghead - h0, None, None]
                for gm in cutlass.range_constexpr(2):
                    for gch in cutlass.range_constexpr(8):  # KFBQ fragment order (asserted at build)
                        gq = load_shared_u32x4(at(gfb, 2 * (8 * (2 * wq + gm) + gch) + (lane >> 4), 8 * (lane & 15)))
                        wr[gm, gch, 0], wr[gm, gch, 1], wr[gm, gch, 2], wr[gm, gch, 3] = gq
                cached = ghead
            cute.arch.sync_warp()  # converged for mma.sync
            for gm in cutlass.range_constexpr(2):
                gpart = zeros((gchains, 4), Float32)
                for gch in cutlass.range_constexpr(8):
                    gchain: cutlass.Constexpr = gch // 2 if self.gate_mode == 1 else 0
                    gwa = tuple(wr[gm, gch, gx] for gx in range(4))
                    gacol = ((gch + group_id % T) % 8) * 16 + 4 * quarter  # KFSB: row group_id % T, units rotated by it
                    gab = load_shared_u32x2(at(raw, gj, group_id % T, gacol))
                    mma_into(gpart[gchain, None], gwa, gab, bf16=True)
                for ge in cutlass.range_constexpr(4):
                    gval = gpart[0, ge]
                    if cutlass.const_expr(self.gate_mode == 1):
                        gval = Float32(0) + (((gval + gpart[1, ge]) + gpart[2, ge]) + gpart[3, ge])
                    acc[gm, ge] = gval
            self.group_sync(1)  # every warp of group 1 has read raw[gj]'s F_A rows (in-place WAR)
            for gm in cutlass.range_constexpr(2):
                for ge in cutlass.range_constexpr(4):
                    t = 2 * quarter + ge % 2
                    feature = 32 * wq + 16 * gm + group_id + 8 * (ge // 2)
                    if t < T:
                        rcol = ((feature // 8 + t // 2) % 16) * 8 + feature % 8  # KFSB: raw row t's chunks rotated by t // 2
                        gv = acc[gm, ge]
                        if cutlass.const_expr("gtplant" in self.skip):  # rig plant: the tail gates zeroed (must change results)
                            gv = Float32(0)
                        raw[gj, t, rcol] = BFloat16(gv)
        fence_async_shared()  # this thread's generic F_B reads before the async-proxy page load into the same slot
        cute.arch.mbarrier_arrive_and_expect_tx(gt_full, 0)  # release.cta: this thread's tail writes, for group 0's wait (count 128)
        self.group_sync(1)  # every group-1 thread's F_B reads fenced before thread 0 issues the page
        if c == 0:
            last = self.slots - 1
            self.load_page(args, pages, last, table, last, state_full, 2)
        cute.arch.sync_warp()

    @cute.jit
    def group_items(self, args, g, c, count, h0, pages, table, betas, raw, hcs,
                    buffers, ops, outs, sums_g, state_full, stage_full, k0, gtx=None):  # fmt: skip
        xv, v_s, g_s, fw_s, fu_s, fd_s, ce_s = ops
        (kgo,) = outs
        state, output = args[9], args[10]
        T: cutlass.Constexpr = self.tokens
        NV: cutlass.Constexpr = 2 * T
        H: cutlass.Constexpr = self.heads
        dim: cutlass.Constexpr = H * K
        lane, warp = c % 32, c // 32
        lane_in, base = c % LANES, (c // LANES) * ROWS  # rows base + [0, 8)
        own = base + lane_in
        if cutlass.const_expr(T > 4):  # scan_halves' row order (see there)
            own = base + 4 * (lane_in & 1) + 2 * ((lane_in >> 2) & 1) + ((lane_in >> 1) & 1)
        # The output channel / norm weight / gate of this thread's row: c up to q4.
        col = c
        if cutlass.const_expr(T > 4):
            col = own
        nw = args[12][col]
        mine = (count - g + 1) // 2  # this group's items: g, g + 2, ...
        pt = zeros(6, Int64)  # TRACE: prep sub-phases
        # The group's previous item (outputs before the gated norm, output gates,
        # valid / token / head): its norm rides on the next prep's block reduction.
        po = cute.make_rmem_tensor(T, Float32)
        pg = cute.make_rmem_tensor(T, Float32)
        pm = cute.make_rmem_tensor(3, Int32)
        for t in cutlass.range_constexpr(T):
            po[t] = Float32(0)
        pm[0] = Int32(0)
        pr = po  # wkda KFUNI v0.1: the previous item's RMSNorm factors from this item's prep (UNI); off: an unused alias
        w2: cutlass.Constexpr = self.warm2_on(output.shape[0] // T)  # wkda KFW2 v0.1
        vals = po  # wkda KFW2 v0.1: the scan's row sums across the dry / real passes; off: an unused alias
        if cutlass.const_expr(w2):
            vals = cute.make_rmem_tensor(NV, Float32)
            for m in cutlass.range_constexpr(NV):
                vals[m] = Float32(0)
        if cutlass.const_expr(self.uni):
            pr = cute.make_rmem_tensor(T, Float32)
            for t in cutlass.range_constexpr(T):
                pr[t] = Float32(0)
        tr = zeros(9, Int64)  # TRACE: total, prep, state wait, scan, solve, epi, waits, compute, issue
        t0 = Int64(0)
        ta, tb, tc, td, te = (Int64(0) for _ in range(5))
        if cutlass.const_expr(self.trace):
            t0 = clock64()
        if cutlass.const_expr(self.odd_delay > 0):  # KFOD v0.1: group 1 starts D cycles late when the item count is odd
            odd_go = (count % 2) * g
            if cutlass.const_expr(self.odd_maxodd > 0):  # KFOD v0.2: only when the grid's max item count a CTA is odd
                max_count = (H * (output.shape[0] // T) + self.ctas - 1) // self.ctas
                odd_go = odd_go * (max_count % 2)
            if cutlass.const_expr(self.odd_mincnt > 0):  # wkda KFOD v0.3: only in CTAs with at least ODD_MINCNT items
                if count < self.odd_mincnt:
                    odd_go = odd_go * 0
            if odd_go == 1:
                tod = clock64()
                if cutlass.const_expr(self.gtail):  # wkda KFGT v0.2: group 1 projects the gate tail inside its delay
                    if gtx[0] == 1:
                        self.gate_tail(args, c, count, h0, pages, table, gtx[2], raw, gtx[1], state_full)
                waiting = Int32(1)
                while waiting != 0:
                    sleep_ns(32)
                    if clock64() - tod >= Int64(self.odd_delay):
                        waiting = Int32(0)
            cute.arch.sync_warp()
        for jj in cutlass.range(mine, unroll=1):
            j = g + GROUPS * jj
            slot, head = table[j, SLOT], table[j, HEAD]
            pending, rec = table[j, PENDING], table[j, RECORD]
            token = table[j, REQUEST] * T
            if cutlass.const_expr(self.trace):
                ta = clock64()
            self.bwait(stage_full, jj % 2, "stage_full")
            if cutlass.const_expr(self.gtail):  # wkda KFGT v0.2: group 0's second item reads group 1's tail gates (raw[2])
                if gtx[0] == 1:
                    if g == 0:
                        if jj == 1:
                            self.bwait(gtx[1], 0, "gt_full")
            if c == 0:  # the previous item's bulk stores have read their buffers
                wait_bulk_reads()
            cute.arch.sync_warp()
            if cutlass.const_expr(self.trace):
                tw = clock64()
                tr[6] = tr[6] + (tw - ta)
            item_buffers = (buffers[0][jj % self.conv_bufs, None, None], *buffers[1:4],
                            buffers[4][jj % 2, None, None] if self.rdir else buffers[4])  # fmt: skip
            ud_scan = buffers[4][(jj + (1 if "rdp" in self.skip else 0)) % 2, None, None] if self.rdir else None  # REC-DIRECT (rdp: other)
            if cutlass.const_expr("prep" not in self.skip):
                self.prep_item(args, g, c, j, slot, pending, table[j, CONV_OFFSET],
                               raw, hcs[head - h0, None, None], item_buffers, ops,
                               sums_g, kgo, pt, po, pr)  # fmt: skip
            if cutlass.const_expr(self.trace):
                tp = clock64()
                tr[7] = tr[7] + (tp - tw)
            if pm[0] != 0:  # the previous item's outputs
                if slot > 0:
                    if cutlass.const_expr(self.uni):  # wkda KFUNI v0.1: the factors this item's prep lanes computed
                        self.finish_uni(args, col, pr, po, pg, pm, nw)
                    else:
                        self.finish(args, col, sums_g[0], NV + T * T + T, po, pg, pm, nw)
                else:
                    self.finish_alone(args, g, c, sums_g[0], po, pg, pm, nw, col)
                pm[0] = Int32(0)
            for t in cutlass.range_constexpr(T):  # this item's output gates
                if cutlass.const_expr(self.pcut & 8):  # wkda KFPC bit 8: the staged rows (prep no longer copies them)
                    pg[t] = Float32(item_buffers[2][t, col])
                else:
                    pg[t] = Float32(g_s[g, t, col])
            self.group_sync(g)  # the block is complete; the staging buffers are read
            if c == 0:
                recst = slot > 0
                if cutlass.const_expr("recst" in self.skip):
                    recst = slot < 0
                if recst:  # the new key / gate records and convolution window
                    convs = item_buffers[0]
                    part_bytes: cutlass.Constexpr = (
                        K * self.window * convs.element_type.width // 8
                    )
                    store_bulk(at(args[19], rec, head, 0, 0), at(kgo, 0, 0),
                               T * 2 * K * 2)  # fmt: skip
                    page = args[3][Int64(table[j, CONV_SLOT]), None, None]
                    for part in cutlass.range_constexpr(3):
                        store_bulk(at(page, part * dim + head * K, 0),
                                   at(convs, part, 0), part_bytes)  # fmt: skip
                    bulk_commit()  # read by the next item's start (one window buffer: its stage)
            if jj + 1 < mine:  # the group's next item's inputs
                self.stage_item(args, table, j + GROUPS,
                                (*buffers[:4], buffers[4][(jj + 1) % 2, None, None]) if self.rdir else buffers, stage_full,
                                (jj + 1) % self.conv_bufs, c)  # fmt: skip
            cute.arch.sync_warp()
            if cutlass.const_expr(self.trace):
                tb = clock64()
                tr[1] = tr[1] + (tb - ta)
            s = j % self.slots
            if cutlass.const_expr(w2):  # wkda KFW2 v0.1 (module note): item 0's scan + solve first run as a stores-off dry pass
                reps = Int32(1)
                if (jj == 0) & (slot > 0):
                    reps = Int32(2)
                for rep in cutlass.range(reps, unroll=1):
                    real = rep + 1 >= reps
                    dry = rep + 1 < reps
                    do_scan = real | (g == 0)
                    do_solve = real | (g == 1)
                    if cutlass.const_expr(self.w2_prewait):  # v0.1 placement (UNSOUND: the dry scan reads the page before its wait)
                        if real:
                            self.bwait(page_barrier(state_full, j, self.slots),
                                       page_parity(j, self.slots), "state_full")  # fmt: skip
                    else:  # v0.2: whoever reads the page (the dry scan, every real pass) waits for it first
                        if do_scan:
                            self.bwait(page_barrier(state_full, j, self.slots),
                                       page_parity(j, self.slots), "state_full")  # fmt: skip
                    if cutlass.const_expr(self.trace):
                        tc = clock64()
                        tr[2] = tr[2] + (tc - tb)
                    if slot > 0:
                        stored = (pending > 0) & real
                        if cutlass.const_expr("store" in self.skip):
                            stored = pending < 0
                        destination = state[Int64(slot), head, None, None]
                        kps = Int32(8)
                        if dry:
                            kps = Int32(1)
                        if do_scan:
                            sv = self.scan_tc_item(g, s, pages, pending, lane, warp, xv, fw_s, fu_s, fd_s,
                                                   destination, stored, kps, real, ud=ud_scan)  # fmt: skip
                            for m in cutlass.range_constexpr(NV):
                                vals[m] = sv[m]
                        fence_async_shared()
                        cute.arch.sync_warp()
                        if lane == 0:
                            if (j + self.slots < count) & real:
                                self.load_quarter(args, pages, s, table, j + self.slots,
                                                  state_full, warp)  # fmt: skip
                        cute.arch.sync_warp()
                        if cutlass.const_expr(self.trace):
                            td = clock64()
                            tr[3] = tr[3] + (td - tc)
                        if cutlass.const_expr("solve" not in self.skip):
                            if do_solve:
                                self.solve([vals[m] for m in range(NV)], g, betas, j, own, v_s, ce_s,
                                           args[18][rec, head, None, None], po, real)  # fmt: skip
                            if real:
                                pm[0], pm[1], pm[2] = Int32(1), token, head
                        if cutlass.const_expr(self.trace):
                            te = clock64()
                            tr[4] = tr[4] + (te - td)
                            tr[5] = tr[5] + (clock64() - te)
                if slot <= 0:
                    self.release_slot(args, c, j, count, pages, table, state_full, False)
                    for t in cutlass.range_constexpr(T):
                        output[token + t, head * K + c] = BFloat16(0)
            else:
                self.bwait(page_barrier(state_full, j, self.slots),
                           page_parity(j, self.slots), "state_full")  # fmt: skip
                if cutlass.const_expr(self.trace):
                    tc = clock64()
                    tr[2] = tr[2] + (tc - tb)
                if slot > 0:
                    stored = pending > 0
                    if cutlass.const_expr("store" in self.skip):
                        stored = pending < 0
                    destination = state[Int64(slot), head, None, None]
                    if cutlass.const_expr(T <= 4):
                        acc = cute.make_rmem_tensor((ROWS, NV), Float32)
                        self.scan(acc, g, s, pages, pending, lane_in, base, xv, fw_s, fu_s,
                                  fd_s, destination, stored)  # fmt: skip
                    elif cutlass.const_expr(self.scan_tc):  # wkda KFTC v0.1: 3xTF32 dot, outputs in the served lane order
                        values = self.scan_tc_item(g, s, pages, pending, lane, warp, xv, fw_s, fu_s, fd_s,
                                                   destination, stored, ud=ud_scan)  # fmt: skip
                    elif cutlass.const_expr(self.merge):  # KFSOL bit 2
                        values = self.scan_merged(g, s, pages, pending, lane_in, base, xv,
                                                  fw_s, fu_s, fd_s, destination, stored)  # fmt: skip
                    else:
                        values = self.scan_halves(g, s, pages, pending, lane_in, base, xv,
                                                  fw_s, fu_s, fd_s, destination, stored)  # fmt: skip
                    # The checkpoint left from registers: the warp's quarter of the slot
                    # (its own rows, read) is free for the next page at once.
                    fence_async_shared()
                    cute.arch.sync_warp()
                    if lane == 0:
                        if j + self.slots < count:
                            self.load_quarter(args, pages, s, table, j + self.slots,
                                              state_full, warp)  # fmt: skip
                    cute.arch.sync_warp()
                    if cutlass.const_expr(self.trace):
                        td = clock64()
                        tr[3] = tr[3] + (td - tc)
                    if cutlass.const_expr("solve" not in self.skip):
                        if cutlass.const_expr(T <= 4):
                            values = self.rows_reduce(acc, lane_in)
                        self.solve(values, g, betas, j, own, v_s, ce_s,
                                   args[18][rec, head, None, None], po)  # fmt: skip
                        pm[0], pm[1], pm[2] = Int32(1), token, head
                    # Each warp refills its own quarter of the slot once that quarter's
                    # checkpoint store has read it (no group barrier: thread c owns row
                    # c's outputs, which its epilogue thread reads).
                    if cutlass.const_expr(self.trace):
                        te = clock64()
                        tr[4] = tr[4] + (te - td)
                    if cutlass.const_expr(self.trace):
                        tr[5] = tr[5] + (clock64() - te)
                else:
                    self.release_slot(args, c, j, count, pages, table, state_full, False)
                    for t in cutlass.range_constexpr(T):
                        output[token + t, head * K + c] = BFloat16(0)
        if pm[0] != 0:  # the group's last item
            self.finish_alone(args, g, c, sums_g[0], po, pg, pm, nw, col)
        if cutlass.const_expr(self.trace):  # noqa: SIM102
            if c == 0:
                cta, _, _ = cute.arch.block_idx()
                if cta % 53 == 0:
                    cute.printf("TRACE cta {} g {} items {} prologue {} total {} prep {} (waits {} compute {}) wstate {} scan {} solve {} epi {} | conv {} decay {} bsum {} sync {} vec {} fold {}", cta, g, mine, t0 - k0, clock64() - t0, tr[1], tr[6], tr[7], tr[2], tr[3], tr[4], tr[5], pt[0], pt[1], pt[2], pt[3], pt[4], pt[5])  # noqa: E501

    @cute.jit
    def release_slot(self, args, c, j, count, pages, table, state_full, stored):
        """Item j's slot is free once its checkpoint store has read it: each warp
        refills its own quarter with item j + self.slots's page, as a real item does.
        With all four arrivals from thread 0, item j + 2 * self.slots's page could flip
        this barrier back before another warp had seen item j's phase: its wait never ends."""
        if c % 32 == 0:
            if stored:
                wait_bulk_reads()
            if j + self.slots < count:
                self.load_quarter(args, pages, j % self.slots, table, j + self.slots,
                                  state_full, c // 32)  # fmt: skip
        cute.arch.sync_warp()

    # ------------------------------------------------------------------- scan
    def pfma(self, a, b, c):
        """Lanewise a * b + c of FP32 pairs (packed, or two FFMAs: the same bits)."""
        if self.packed:
            return fma2(a, b, c)
        return (fma(a[0], b[0], c[0]), fma(a[1], b[1], c[1]))

    @cute.jit
    def scan(self, acc, b, s, pages, pending, lane_in, base, xv, fw_s, fu_s, fd_s,
             destination, stored):
        """One pass over this thread's state elements (rows base + [0, 8), keys
        4 (lane_in + 8 j) + [0, 4)): the pending commit is folded in,
        S = fma(S_0, D_n, fc), fc = sum_t fma(u_t, w_t, fc) over t = q - 1 .. 0
        (w_t = kn_t P_t; tokens t >= n are zeros), the committed element goes back
        into the page slot, and acc[r, m] += S[r, key] x_m[key] over the 2q scan
        vectors (x = [G_t k_t; G_t q_t])."""
        T: cutlass.Constexpr = self.tokens
        NV: cutlass.Constexpr = 2 * T
        NVP: cutlass.Constexpr = vectors(T)
        start = Float32(0)
        if pending == 0:
            start = Float32(-0.0)  # S + (-0) == S for every S, -0 included
        us = cute.make_rmem_tensor((ROWS, T), Float32)
        for t in cutlass.range_constexpr(T):
            for h in cutlass.range_constexpr(2):
                u4 = load_shared_f32x4(at(fu_s, b, t, base + 4 * h))
                for e in cutlass.range_constexpr(4):
                    us[4 * h + e, t] = u4[e]
        for rr in cutlass.range_constexpr(ROWS):
            for m in cutlass.range_constexpr(NV):
                acc[rr, m] = Float32(0)
        if cutlass.const_expr(self.roll & 1):
            for ch in cutlass.range(CHUNKS, unroll=1):
                self.scan_chunk(acc, ch, b, s, pages, start, us, lane_in, base, xv,
                                fw_s, fd_s, destination, stored)  # fmt: skip
                cute.arch.sync_warp()  # bounds ptxas's load hoisting (spills)
        else:
            for ch in cutlass.range_constexpr(CHUNKS):
                self.scan_chunk(acc, ch, b, s, pages, start, us, lane_in, base, xv,
                                fw_s, fd_s, destination, stored)  # fmt: skip
                if cutlass.const_expr(ch % self.fold_fence == self.fold_fence - 1):
                    cute.arch.sync_warp()  # bounds ptxas's load hoisting (spills)

    @cute.jit
    def scan_chunk(self, acc, ch, b, s, pages, start, us, lane_in, base, xv, fw_s, fd_s,
                   destination, stored):
        """``scan``'s key chunk ch (keys 4 (lane_in + 8 ch) + [0, 4)) over the 8 rows."""
        T: cutlass.Constexpr = self.tokens
        NV: cutlass.Constexpr = 2 * T
        NVP: cutlass.Constexpr = vectors(T)
        key = 4 * (lane_in + LANES * ch)
        d4 = load_shared_f32x4(at(fd_s, b, key))
        w4 = [load_shared_f32x4(at(fw_s, b, t, key)) for t in range(T)]
        xs = cute.make_rmem_tensor((4, NVP), Float32)
        for e in cutlass.range_constexpr(4):
            for h in cutlass.range_constexpr(NVP // 4):
                # swizzled: [chunk][e][h][lane][4] (lanes read 128 B in a row)
                pos = (((ch * 4 + e) * (NVP // 4) + h) * LANES + lane_in) * 4
                x4 = load_shared_f32x4(at(xv, b, pos))
                for i in cutlass.range_constexpr(4):
                    xs[e, 4 * h + i] = x4[i]
        if cutlass.const_expr("scan" in self.skip):
            for e in cutlass.range_constexpr(4):
                for m in cutlass.range_constexpr(NV):
                    acc[0, m] = acc[0, m] + xs[e, m] + w4[0][e] + d4[e]
        for rr in cutlass.range_constexpr(ROWS):
            address = at(pages, s, (base + rr) * K + key)
            sv = load_shared_f32x4(address)
            new = [Float32(0) for _ in range(4)]
            if cutlass.const_expr("scan" in self.skip):
                new = [sv[e] for e in range(4)]
            else:
                for p in cutlass.range_constexpr(2):
                    fc = (start, start)
                    for i in cutlass.range_constexpr(T):
                        t = T - 1 - i
                        fc = self.pfma((us[rr, t], us[rr, t]),
                                       (w4[t][2 * p], w4[t][2 * p + 1]), fc)  # fmt: skip
                    pair = self.pfma((sv[2 * p], sv[2 * p + 1]),
                                     (d4[2 * p], d4[2 * p + 1]), fc)  # fmt: skip
                    new[2 * p], new[2 * p + 1] = pair
                for e in cutlass.range_constexpr(4):
                    for p in cutlass.range_constexpr(NV // 2):
                        pair = (acc[rr, 2 * p], acc[rr, 2 * p + 1])
                        pair = self.pfma((new[e], new[e]),
                                         (xs[e, 2 * p], xs[e, 2 * p + 1]), pair)  # fmt: skip
                        acc[rr, 2 * p], acc[rr, 2 * p + 1] = pair
            if cutlass.const_expr("store" not in self.skip):  # noqa: SIM102
                if stored:
                    store_global_f32x4(at(destination, base + rr, key), new)

    @cute.jit
    def scan_tc_item(self, b, s, pages, pending, lane, warp, xv, fw_s, fu_s, fd_s, destination, stored, kps=None, real=None,
                     ud=None):
        """wkda KFTC v0.1 / v0.2: the q8 scan with a 3xTF32 mma.sync dot (see mk_kftc_rig.py; v0.2 split: mk_kftc2_rig.py). Returns this lane's 2q row sums of row
        8 (lane >> 3) + 4 (l & 1) + 2 ((l >> 2) & 1) + ((l >> 1) & 1) of the warp's 32 rows (l = lane & 7), scan_halves' order."""
        T: cutlass.Constexpr = self.tokens
        NV: cutlass.Constexpr = 2 * T
        TRS: cutlass.Constexpr = 20  # transpose tile row stride (floats): conflict-free STS (bench_tcd v0.4)
        gq = lane >> 2
        tq = lane & 3
        row0 = 32 * warp + gq
        start = Float32(0)
        if pending == 0:
            start = Float32(-0.0)  # S + (-0) == S for every S, -0 included (as scan_halves)
        us = cute.make_rmem_tensor((4, T), Float32)
        for t in cutlass.range_constexpr(T):
            for j in cutlass.range_constexpr(4):
                if cutlass.const_expr(ud is not None):  # wkda REC-DIRECT v0.1: the staged row, t >= pending as prep's masked value
                    us[j, t] = Float32(cutlass.select_(t < pending, Float32(ud[t, row0 + 8 * j]), start))
                else:
                    us[j, t] = fu_s[b, t, row0 + 8 * j]
        cm = cute.make_rmem_tensor((4, 4), Float32)
        cc = cute.make_rmem_tensor((4, 4), Float32)
        for j in cutlass.range_constexpr(4):
            for e in cutlass.range_constexpr(4):
                cm[j, e] = Float32(0)
                cc[j, e] = Float32(0)
        corr: cutlass.Constexpr = "tcplant_corr" not in self.skip
        if cutlass.const_expr(self.ftc):  # wkda KFTF v0.1: the fold's A fragments (m = rows, k = tokens), hi / lo once an item
            fah = cute.make_rmem_tensor((2, 4), Uint32)
            fal = cute.make_rmem_tensor((2, 4), Uint32)
            for mt in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(4):
                    if cutlass.const_expr(ud is not None):  # wkda REC-DIRECT v0.1: staged row, t >= pending as prep's masked value
                        fx = Float32(cutlass.select_(tq + 4 * (i >> 1) < pending,
                                                     Float32(ud[tq + 4 * (i >> 1), row0 + 16 * mt + 8 * (i & 1)]), start))  # fmt: skip
                    else:
                        fx = fu_s[b, tq + 4 * (i >> 1), row0 + 16 * mt + 8 * (i & 1)]
                    # a0 (gq, tq), a1 (gq + 8, tq), a2 (gq, tq + 4), a3
                    fh = cvt_tf32_rn(fx)
                    fah[mt, i] = fh
                    fal[mt, i] = f32_raw_bits(fx - bits_float(fh))
            if cutlass.const_expr(self.key_rot):  # wkda KFKR v0.1: pass 0's fold weights before the key loop
                krk = (self.heads, self.tokens, self.ctas, self.items, self.split, kps is None)
                krp: cutlass.Constexpr = "krplant" if "krplant" in self.skip else "-"
                krs: cutlass.Constexpr = 32 if "krplant" in self.skip else 16  # the plant reads two passes ahead (wrong weights)
                if cutlass.const_expr(krk not in _KEY_ROT_BUILT):  # trace time: one build line per traced shape / call form
                    _KEY_ROT_BUILT.add(krk)
                    print(f"K31_KFLOW_KEY_ROT {self.key_rot} heads={self.heads} tokens={self.tokens} ctas={self.ctas} items={self.items} "
                          f"split={self.split} ftc=1 plant={krp} v=0.1", flush=True)
                ftq0: cutlass.Constexpr = 0 if "tcfplant_frag" in self.skip else 4
                kb0 = 2 * gq
                twn = cute.make_rmem_tensor(4, Float32)
                twn[0] = fw_s[b, tq, kb0]
                twn[1] = fw_s[b, tq, kb0 + 1]
                twn[2] = fw_s[b, tq + ftq0, kb0]
                twn[3] = fw_s[b, tq + ftq0, kb0 + 1]
        kpn = 8
        if cutlass.const_expr(kps is not None):  # wkda KFW2 v0.1: the dry pass runs one key pass (the loop body's code)
            kpn = kps
        for kp in cutlass.range(kpn, unroll=1):
            key = 16 * kp + 4 * tq
            d4 = load_shared_f32x4(at(fd_s, b, key))
            fct = cute.make_rmem_tensor((4, 4), Float32)
            for j in cutlass.range_constexpr(4):
                for e in cutlass.range_constexpr(4):
                    fct[j, e] = start
            if cutlass.const_expr(self.ftc):  # wkda KFTF v0.1: the fold on the tensor cores (m = rows, n = keys, k = tokens; 3xTF32)
                # Tokens t >= pending carry u = +-0 and w = 0 in fu_s / fw_s (prep writes every t of a slot > 0 item), so no gate.
                kb = 16 * kp + 2 * gq  # n = gq -> key 16 kp + 4 (gq >> 1) + 2 (gq & 1) + tu = kb + tu = key + e (e = 2 (n & 1) + tu)
                ftq: cutlass.Constexpr = 0 if "tcfplant_frag" in self.skip else 4  # rig-only plant: b1 from token tq
                if cutlass.const_expr(self.key_rot):  # wkda KFKR v0.1: loaded during the previous pass; issue the next pass's now
                    tw = (twn[0], twn[1], twn[2], twn[3])
                    kbn = (kb + krs) & 127  # pass 7 reloads pass 0's columns: in bounds, unused (krs 16; the plant 32)
                    twn[0] = fw_s[b, tq, kbn]
                    twn[1] = fw_s[b, tq, kbn + 1]
                    twn[2] = fw_s[b, tq + ftq, kbn]
                    twn[3] = fw_s[b, tq + ftq, kbn + 1]
                else:
                    tw = (fw_s[b, tq, kb], fw_s[b, tq, kb + 1], fw_s[b, tq + ftq, kb], fw_s[b, tq + ftq, kb + 1])
                twh = [cvt_tf32_rn(tw[i]) for i in range(4)]
                twl = [f32_raw_bits(tw[i] - bits_float(twh[i])) for i in range(4)]
                for tu in cutlass.range_constexpr(2):
                    for mt in cutlass.range_constexpr(2):
                        tr = (fct[2 * mt, tu], fct[2 * mt, 2 + tu], fct[2 * mt + 1, tu], fct[2 * mt + 1, 2 + tu])
                        if cutlass.const_expr("tcfplant_lo" not in self.skip):  # rig-only plant: 1xTF32 (no correction mma)
                            tr = mma_tf32((fal[mt, 0], fal[mt, 1], fal[mt, 2], fal[mt, 3]), (twh[tu], twh[2 + tu]), tr)
                            tr = mma_tf32((fah[mt, 0], fah[mt, 1], fah[mt, 2], fah[mt, 3]), (twl[tu], twl[2 + tu]), tr)
                        tr = mma_tf32((fah[mt, 0], fah[mt, 1], fah[mt, 2], fah[mt, 3]), (twh[tu], twh[2 + tu]), tr)
                        fct[2 * mt, tu] = tr[0]
                        fct[2 * mt, 2 + tu] = tr[1]
                        fct[2 * mt + 1, tu] = tr[2]
                        fct[2 * mt + 1, 2 + tu] = tr[3]
            elif cutlass.const_expr(self.ffg):  # KFFG token groups (highest first) under 'lowest < pending', as the served fold
                GS: cutlass.Constexpr = 2 if self.ffg == 1 else 4
                fg_next: cutlass.Constexpr = 1 if "ffgp" in self.skip else 0
                for gi in cutlass.range_constexpr(-(-T // GS)):
                    g_hi: cutlass.Constexpr = T - 1 - gi * GS
                    g_lo: cutlass.Constexpr = max(g_hi - GS + 1, 0)
                    if g_lo + fg_next < pending:
                        for k in cutlass.range_constexpr(g_hi - g_lo + 1):
                            t = g_hi - k
                            w = load_shared_f32x4(at(fw_s, b, t, key))
                            for j in cutlass.range_constexpr(4):
                                for p in cutlass.range_constexpr(2):
                                    fct[j, 2 * p], fct[j, 2 * p + 1] = self.pfma(
                                        (us[j, t], us[j, t]), (w[2 * p], w[2 * p + 1]),
                                        (fct[j, 2 * p], fct[j, 2 * p + 1]))  # fmt: skip
            else:
                for i in cutlass.range_constexpr(T):
                    t = T - 1 - i
                    w = load_shared_f32x4(at(fw_s, b, t, key))
                    for j in cutlass.range_constexpr(4):
                        for p in cutlass.range_constexpr(2):
                            fct[j, 2 * p], fct[j, 2 * p + 1] = self.pfma(
                                (us[j, t], us[j, t]), (w[2 * p], w[2 * p + 1]),
                                (fct[j, 2 * p], fct[j, 2 * p + 1]))  # fmt: skip
            bh = cute.make_rmem_tensor((4, 4), Uint32)
            bl = cute.make_rmem_tensor((4, 4), Uint32)
            for j in cutlass.range_constexpr(4):
                row = row0 + 8 * j
                if cutlass.const_expr(self.psw):  # wkda KFPSW v0.1: quarter = [seg 8][row 32][16 keys] (row = 32 warp + gq + 8 j)
                    sv = load_shared_f32x4(at(pages, s, 32 * warp * K + 512 * kp + 16 * (gq + 8 * j) + 4 * tq))
                else:
                    sv = load_shared_f32x4(at(pages, s, row * K + key))
                new = [Float32(0) for _ in range(4)]
                for p in cutlass.range_constexpr(2):
                    new[2 * p], new[2 * p + 1] = self.pfma((sv[2 * p], sv[2 * p + 1]),
                                                           (d4[2 * p], d4[2 * p + 1]),
                                                           (fct[j, 2 * p], fct[j, 2 * p + 1]))  # fmt: skip
                if cutlass.const_expr("store" not in self.skip):  # noqa: SIM102
                    if stored:
                        store_global_f32x4(at(destination, row, key), new)
                for e in cutlass.range_constexpr(4):
                    if cutlass.const_expr(self.tc_v == 2 and "tcplant_hiraw" in self.skip):  # rig-only plant (v0.2): hi passed raw
                        hb = cvt_tf32_rn(new[e])
                        bh[j, e] = f32_raw_bits(new[e])
                        bl[j, e] = f32_raw_bits(new[e] - bits_float(hb))
                    elif cutlass.const_expr(self.tc_v == 2):  # wkda KFTC v0.2: rn.satfinite hi, raw-bits lo
                        hb = cvt_tf32_rn(new[e])
                        bh[j, e] = hb
                        bl[j, e] = f32_raw_bits(new[e] - bits_float(hb))
                    else:
                        hb = cvt_tf32(new[e])
                        bh[j, e] = hb
                        bl[j, e] = cvt_tf32(new[e] - bits_float(hb))
            for u in cutlass.range_constexpr(2):
                kt = 2 * kp + u
                flane = lane
                if cutlass.const_expr("tcplant_frag" in self.skip):  # rig-only plant: another lane's keys
                    flane = lane ^ 4
                x4 = load_shared_f32x4(at(xv, b, (kt * 32 + flane) * 4))
                if cutlass.const_expr(self.tc_v == 2 and "tcplant_hiraw" in self.skip):  # rig-only plant (v0.2): hi passed raw
                    a_rn = [cvt_tf32_rn(x4[i]) for i in range(4)]
                    ah = [f32_raw_bits(x4[i]) for i in range(4)]
                    al = [f32_raw_bits(x4[i] - bits_float(a_rn[i])) for i in range(4)]
                elif cutlass.const_expr(self.tc_v == 2):  # wkda KFTC v0.2: rn.satfinite hi, raw-bits lo
                    ah = [cvt_tf32_rn(x4[i]) for i in range(4)]
                    al = [f32_raw_bits(x4[i] - bits_float(ah[i])) for i in range(4)]
                else:
                    ah = [cvt_tf32(x4[i]) for i in range(4)]
                    al = [cvt_tf32(x4[i] - bits_float(ah[i])) for i in range(4)]
                for j in cutlass.range_constexpr(4):
                    if cutlass.const_expr(corr):
                        r = mma_tf32(al, (bh[j, 2 * u], bh[j, 2 * u + 1]), tuple(cc[j, i] for i in range(4)))
                        for i in cutlass.range_constexpr(4):
                            cc[j, i] = r[i]
                        r = mma_tf32(ah, (bl[j, 2 * u], bl[j, 2 * u + 1]), tuple(cc[j, i] for i in range(4)))
                        for i in cutlass.range_constexpr(4):
                            cc[j, i] = r[i]
                for j in cutlass.range_constexpr(4):
                    r = mma_tf32(ah, (bh[j, 2 * u], bh[j, 2 * u + 1]), tuple(cm[j, i] for i in range(4)))
                    for i in cutlass.range_constexpr(4):
                        cm[j, i] = r[i]
            cute.arch.sync_warp()  # converged for mma.sync; bounds ptxas's load hoisting, as the served chunk loop
        # The outputs to the served lane order through a 32 x TRS tile in the warp's own page quarter (rows 32 w .. 32 w + 31 of slot
        # s): only this warp reads those rows, and its last page-row load is above. The caller's fence_async_shared() + sync_warp
        # then order these generic accesses before lane 0's refill of the quarter (load_quarter, async proxy).
        tb = 32 * warp * K
        if cutlass.const_expr(real is None or "w2p" in self.skip):
            for j in cutlass.range_constexpr(4):
                for e in cutlass.range_constexpr(4):
                    rloc = 8 * j + 2 * tq + (e & 1)
                    pages[s, tb + rloc * TRS + gq + 8 * (e >> 1)] = cm[j, e] + cc[j, e]
        else:
            if real:  # wkda KFW2 v0.1: the dry pass stores nothing into the page slot (its bulk copy may be in flight)
                for j in cutlass.range_constexpr(4):
                    for e in cutlass.range_constexpr(4):
                        rloc = 8 * j + 2 * tq + (e & 1)
                        pages[s, tb + rloc * TRS + gq + 8 * (e >> 1)] = cm[j, e] + cc[j, e]
        cute.arch.sync_warp()
        lb = lane & 7
        rown = 8 * (lane >> 3) + 4 * (lb & 1) + 2 * ((lb >> 2) & 1) + ((lb >> 1) & 1)
        if cutlass.const_expr("tcplant_tr" in self.skip):  # rig-only plant: the neighbour row
            rown = rown ^ 1
        values = []
        for h in cutlass.range_constexpr(NV // 4):
            v4 = load_shared_f32x4(at(pages, s, tb + rown * TRS + 4 * h))
            for i in cutlass.range_constexpr(4):
                values.append(v4[i])
        return values

    @cute.jit
    def scan_halves(self, b, s, pages, pending, lane_in, base, xv, fw_s, fu_s, fd_s,
                    destination, stored):
        """``scan`` + ``rows_reduce`` above q4 (2q = 10..16 vectors): the thread's 8 rows
        in two halves of 4 (rows base + 4 h + [0, 4)), so the live partials are
        acc[4][2q] and us[4][q] (~200 registers at q8, not ~290). Each half walks every
        key chunk (the chunk's vectors and fold weights are read once per half) and is
        reduced over the 8 lanes by the transposed butterfly's ^4, ^2 stages; a last
        transposed ^1 across the two halves leaves lane l the full sums of row
        base + 4 (l & 1) + 2 ((l >> 2) & 1) + ((l >> 1) & 1). Per element the fold and
        the dot-product partials are ``scan``'s operations in ``scan``'s order (chunks,
        then keys), and every row sum is the same xor-4, 2, 1 tree: only which lane ends
        up with which row differs."""
        T: cutlass.Constexpr = self.tokens
        NV: cutlass.Constexpr = 2 * T
        NVP: cutlass.Constexpr = vectors(T)
        HALF: cutlass.Constexpr = ROWS // 2
        start = Float32(0)
        if pending == 0:
            start = Float32(-0.0)  # S + (-0) == S for every S, -0 included
        rcarry = bool(self.spf & 8)
        red = cute.make_rmem_tensor((1 if rcarry else 2, NV), Float32)  # KFSPF bit 8: one carried row set
        if cutlass.const_expr(self.roll & 2):  # the halves as a runtime loop
            for hf in cutlass.range(2, unroll=1):
                self.scan_half(red, hf, b, s, pages, start, pending, lane_in, base, xv, fw_s, fu_s,
                               fd_s, destination, stored)  # fmt: skip
        else:
            for hf in cutlass.range_constexpr(2):
                self.scan_half(red, hf, b, s, pages, start, pending, lane_in, base, xv, fw_s, fu_s,
                               fd_s, destination, stored)  # fmt: skip
        if cutlass.const_expr(rcarry):  # KFSPF bit 8: half 1 already combined the halves into red[0]
            values = [red[0, m] for m in range(NV)]
        else:
            reduced = [[red[h, m] for m in range(NV)] for h in range(2)]
            # Across the halves: transposed ^1 (lane bit 0 keeps the second half's row).
            upper = (lane_in & 1) != 0
            values = []
            if cutlass.const_expr(self.px2 & 512):  # KFP2X bit 512: the adds of (m, m + 1) paired
                for m2 in cutlass.range_constexpr(NV // 2):
                    hk = []
                    hg = []
                    for m in cutlass.range_constexpr(2 * m2, 2 * m2 + 2):
                        send = reduced[0][m] if upper else reduced[1][m]
                        keep = reduced[1][m] if upper else reduced[0][m]
                        hk.append(keep)
                        hg.append(cute.arch.shuffle_sync_bfly(send, 1))
                    ha, hb = add2((hk[0], hk[1]), (hg[0], hg[1]))
                    values.append(ha)
                    values.append(hb)
            else:
                for m in cutlass.range_constexpr(NV):
                    send = reduced[0][m] if upper else reduced[1][m]
                    keep = reduced[1][m] if upper else reduced[0][m]
                    values.append(keep + cute.arch.shuffle_sync_bfly(send, 1))
        return values

    @cute.jit
    def scan_merged(self, b, s, pages, pending, lane_in, base, xv, fw_s, fu_s, fd_s,
                    destination, stored):
        """KFSOL bit 2: ``scan_halves`` with both halves' rows in one pass over the key chunks
        (``merged_chunk``), then each half's transposed ^4, ^2 and the ^1 across the halves
        exactly as there. Per element and per row the same chains in the same order."""
        T: cutlass.Constexpr = self.tokens
        NV: cutlass.Constexpr = 2 * T
        HALF: cutlass.Constexpr = ROWS // 2
        start = Float32(0)
        if pending == 0:
            start = Float32(-0.0)  # S + (-0) == S for every S, -0 included
        us = cute.make_rmem_tensor((ROWS, T), Float32)
        for hf in cutlass.range_constexpr(2):
            for t in cutlass.range_constexpr(T):
                u4 = load_shared_f32x4(at(fu_s, b, t, base + HALF * hf))
                for e in cutlass.range_constexpr(4):
                    us[HALF * hf + e, t] = u4[e]
        acc = cute.make_rmem_tensor((ROWS, NV), Float32)
        for rr in cutlass.range_constexpr(ROWS):
            for m in cutlass.range_constexpr(NV):
                acc[rr, m] = Float32(0)
        if cutlass.const_expr(self.roll & 1):
            for ch in cutlass.range(CHUNKS, unroll=1):
                self.merged_chunk(acc, ch, b, s, pages, start, pending, us, lane_in, base, xv,
                                  fw_s, fd_s, destination, stored)  # fmt: skip
                cute.arch.sync_warp()  # bounds ptxas's load hoisting (spills)
        else:
            for ch in cutlass.range_constexpr(CHUNKS):
                self.merged_chunk(acc, ch, b, s, pages, start, pending, us, lane_in, base, xv,
                                  fw_s, fd_s, destination, stored)  # fmt: skip
                if cutlass.const_expr(ch % self.fold_fence == self.fold_fence - 1):
                    cute.arch.sync_warp()  # bounds ptxas's load hoisting (spills)
        reduced = []
        for hf in cutlass.range_constexpr(2):
            # scan_half's transposed ^4, ^2 over this half's 4 rows.
            rows = [[acc[HALF * hf + rr, m] for m in range(NV)] for rr in range(HALF)]
            for stage in cutlass.range_constexpr(2):
                offset: cutlass.Constexpr = 4 >> stage
                half: cutlass.Constexpr = len(rows) // 2
                upper = (lane_in & offset) != 0
                merged = []
                for i in cutlass.range_constexpr(half):
                    row_v = []
                    if cutlass.const_expr(self.px2 & 512):
                        for m2 in cutlass.range_constexpr(NV // 2):
                            sk = []
                            sg = []
                            for m in cutlass.range_constexpr(2 * m2, 2 * m2 + 2):
                                send = rows[i][m] if upper else rows[i + half][m]
                                keep = rows[i + half][m] if upper else rows[i][m]
                                sk.append(keep)
                                sg.append(cute.arch.shuffle_sync_bfly(send, offset))
                            sa, sb = add2((sk[0], sk[1]), (sg[0], sg[1]))
                            row_v.append(sa)
                            row_v.append(sb)
                    else:
                        for m in cutlass.range_constexpr(NV):
                            send = rows[i][m] if upper else rows[i + half][m]
                            keep = rows[i + half][m] if upper else rows[i][m]
                            row_v.append(keep + cute.arch.shuffle_sync_bfly(send, offset))
                    merged.append(row_v)
                rows = merged
            reduced.append(rows[0])
        # scan_halves' transposed ^1 across the halves.
        upper = (lane_in & 1) != 0
        values = []
        if cutlass.const_expr(self.px2 & 512):
            for m2 in cutlass.range_constexpr(NV // 2):
                hk = []
                hg = []
                for m in cutlass.range_constexpr(2 * m2, 2 * m2 + 2):
                    send = reduced[0][m] if upper else reduced[1][m]
                    keep = reduced[1][m] if upper else reduced[0][m]
                    hk.append(keep)
                    hg.append(cute.arch.shuffle_sync_bfly(send, 1))
                ha, hb = add2((hk[0], hk[1]), (hg[0], hg[1]))
                values.append(ha)
                values.append(hb)
        else:
            for m in cutlass.range_constexpr(NV):
                send = reduced[0][m] if upper else reduced[1][m]
                keep = reduced[1][m] if upper else reduced[0][m]
                values.append(keep + cute.arch.shuffle_sync_bfly(send, 1))
        return values

    @cute.jit
    def merged_chunk(self, acc, ch, b, s, pages, start, pend, us, lane_in, base, xv, fw_s,
                     fd_s, destination, stored):
        """KFSOL bit 2: ``halves_chunk_rd`` over all 8 rows (base + [0, 8)) at once: the fold
        chains one token at a time (tokens groups guarded as there), the rows' stores, then
        the accumulators one key at a time. Same loads per row, each shared operand once."""
        T: cutlass.Constexpr = self.tokens
        NV: cutlass.Constexpr = 2 * T
        NVP: cutlass.Constexpr = vectors(T)
        key = 4 * (lane_in + LANES * ch)
        d4 = load_shared_f32x4(at(fd_s, b, key))
        fcs = [[(start, start) for _p in range(2)] for _r in range(ROWS)]
        if cutlass.const_expr(self.ffg):
            GS: cutlass.Constexpr = 2 if self.ffg == 1 else 4
            fg_next: cutlass.Constexpr = 1 if "ffgp" in self.skip else 0  # KFFG rig-only plant 'ffgp'
            fct = cute.make_rmem_tensor((ROWS, 4), Float32)
            for r in cutlass.range_constexpr(ROWS):
                for e4 in cutlass.range_constexpr(4):
                    fct[r, e4] = start
            for gi in cutlass.range_constexpr(-(-T // GS)):
                g_hi: cutlass.Constexpr = T - 1 - gi * GS
                g_lo: cutlass.Constexpr = max(g_hi - GS + 1, 0)
                if g_lo + fg_next < pend:
                    for k in cutlass.range_constexpr(g_hi - g_lo + 1):
                        t = g_hi - k
                        w = load_shared_f32x4(at(fw_s, b, t, key))
                        for r in cutlass.range_constexpr(ROWS):
                            for p in cutlass.range_constexpr(2):
                                fct[r, 2 * p], fct[r, 2 * p + 1] = self.pfma(
                                    (us[r, t], us[r, t]), (w[2 * p], w[2 * p + 1]),
                                    (fct[r, 2 * p], fct[r, 2 * p + 1]))  # fmt: skip
            fcs = [[(fct[r, 2 * p], fct[r, 2 * p + 1]) for p in range(2)] for r in range(ROWS)]
        else:
            for i in cutlass.range_constexpr(T):
                t = T - 1 - i
                w = load_shared_f32x4(at(fw_s, b, t, key))
                for r in cutlass.range_constexpr(ROWS):
                    for p in cutlass.range_constexpr(2):
                        fcs[r][p] = self.pfma((us[r, t], us[r, t]),
                                              (w[2 * p], w[2 * p + 1]), fcs[r][p])  # fmt: skip
        news = []
        for r in cutlass.range_constexpr(ROWS):
            row = base + r
            sv = load_shared_f32x4(at(pages, s, row * K + key))
            new = [Float32(0) for _ in range(4)]
            for p in cutlass.range_constexpr(2):
                pair = self.pfma((sv[2 * p], sv[2 * p + 1]),
                                 (d4[2 * p], d4[2 * p + 1]), fcs[r][p])  # fmt: skip
                new[2 * p], new[2 * p + 1] = pair
            if cutlass.const_expr("store" not in self.skip):  # noqa: SIM102
                if stored:
                    store_global_f32x4(at(destination, row, key), new)
            news.append(new)
        for e in cutlass.range_constexpr(4):
            ek = self.rd_key(e)
            xe = [Float32(0) for _ in range(NVP)]
            for h in cutlass.range_constexpr(NVP // 4):
                pos = (((ch * 4 + ek) * (NVP // 4) + h) * LANES + lane_in) * 4
                x4 = load_shared_f32x4(at(xv, b, pos))
                for q in cutlass.range_constexpr(4):
                    xe[4 * h + q] = x4[q]
            for r in cutlass.range_constexpr(ROWS):
                for p in cutlass.range_constexpr(NV // 2):
                    pair = (acc[r, 2 * p], acc[r, 2 * p + 1])
                    pair = self.pfma((news[r][e], news[r][e]),
                                     (xe[2 * p], xe[2 * p + 1]), pair)  # fmt: skip
                    acc[r, 2 * p], acc[r, 2 * p + 1] = pair

    @cute.jit
    def scan_half(self, red, hf, b, s, pages, start, pend, lane_in, base, xv, fw_s, fu_s, fd_s,
                  destination, stored):
        """``scan_halves``' half hf (rows base + 4 hf + [0, 4)): every key chunk, then the
        ^4, ^2 transposed butterfly; this lane's partial row sums into red[hf]."""
        T: cutlass.Constexpr = self.tokens
        NV: cutlass.Constexpr = 2 * T
        HALF: cutlass.Constexpr = ROWS // 2
        us = cute.make_rmem_tensor((HALF, T), Float32)
        for t in cutlass.range_constexpr(T):
            u4 = load_shared_f32x4(at(fu_s, b, t, base + HALF * hf))
            for e in cutlass.range_constexpr(4):
                us[e, t] = u4[e]
        acc = cute.make_rmem_tensor((HALF, NV), Float32)
        for rr in cutlass.range_constexpr(HALF):
            for m in cutlass.range_constexpr(NV):
                acc[rr, m] = Float32(0)
        nq0 = self.spf_nq()
        if cutlass.const_expr(nq0 > 0):  # KFSPF bits 2 / 4: chunk 0's leading group-0 quads, before the chunk loop
            self.spf_w = cute.make_rmem_tensor((nq0, 4), Float32)
            for k in cutlass.range_constexpr(nq0):
                w0 = load_shared_f32x4(at(fw_s, b, T - 1 - k, 4 * lane_in))
                for e4 in cutlass.range_constexpr(4):
                    self.spf_w[k, e4] = w0[e4]
        if cutlass.const_expr(self.roll & 1):
            for ch in cutlass.range(CHUNKS, unroll=1):
                self.halves_chunk(acc, ch, b, s, pages, start, pend, us, hf, lane_in, base, xv,
                                  fw_s, fd_s, destination, stored)  # fmt: skip
                cute.arch.sync_warp()  # bounds ptxas's load hoisting (spills)
        else:
            for ch in cutlass.range_constexpr(CHUNKS):
                self.halves_chunk(acc, ch, b, s, pages, start, pend, us, hf, lane_in, base, xv,
                                  fw_s, fd_s, destination, stored)  # fmt: skip
                if cutlass.const_expr(ch % self.fold_fence == self.fold_fence - 1):
                    cute.arch.sync_warp()  # bounds ptxas's load hoisting (spills)
        # This half's 4 rows over the 8 lanes: transposed ^4, ^2.
        rows = [[acc[rr, m] for m in range(NV)] for rr in range(HALF)]
        for stage in cutlass.range_constexpr(2):
            offset: cutlass.Constexpr = 4 >> stage
            half: cutlass.Constexpr = len(rows) // 2
            upper = (lane_in & offset) != 0
            merged = []
            for i in cutlass.range_constexpr(half):
                row_v = []
                if cutlass.const_expr(self.px2 & 512):  # KFP2X bit 512: the adds of (m, m + 1) paired
                    for m2 in cutlass.range_constexpr(NV // 2):
                        sk = []
                        sg = []
                        for m in cutlass.range_constexpr(2 * m2, 2 * m2 + 2):
                            send = rows[i][m] if upper else rows[i + half][m]
                            keep = rows[i + half][m] if upper else rows[i][m]
                            sk.append(keep)
                            sg.append(cute.arch.shuffle_sync_bfly(send, offset))
                        sa, sb = add2((sk[0], sk[1]), (sg[0], sg[1]))
                        row_v.append(sa)
                        row_v.append(sb)
                else:
                    for m in cutlass.range_constexpr(NV):
                        send = rows[i][m] if upper else rows[i + half][m]
                        keep = rows[i + half][m] if upper else rows[i][m]
                        row_v.append(keep + cute.arch.shuffle_sync_bfly(send, offset))
                merged.append(row_v)
            rows = merged
        if cutlass.const_expr(self.spf & 8):  # KFSPF bit 8: carry half 0's rows; at half 1 combine as scan_halves does
            if hf == 0:
                for m in cutlass.range_constexpr(NV):
                    red[0, m] = rows[0][m]
            else:
                # scan_halves' transposed ^1 with reduced[0] = red[0] (half 0) and reduced[1] = rows[0] (half 1)
                upper1 = (lane_in & 1) != 0
                if cutlass.const_expr(self.px2 & 512):  # KFP2X bit 512: the adds of (m, m + 1) paired
                    for m2 in cutlass.range_constexpr(NV // 2):
                        hk = []
                        hg = []
                        for m in cutlass.range_constexpr(2 * m2, 2 * m2 + 2):
                            send = red[0, m] if upper1 else rows[0][m]
                            keep = rows[0][m] if upper1 else red[0, m]
                            hk.append(keep)
                            hg.append(cute.arch.shuffle_sync_bfly(send, 1))
                        ha, hb = add2((hk[0], hk[1]), (hg[0], hg[1]))
                        red[0, 2 * m2] = ha
                        red[0, 2 * m2 + 1] = hb
                else:
                    for m in cutlass.range_constexpr(NV):
                        send = red[0, m] if upper1 else rows[0][m]
                        keep = rows[0][m] if upper1 else red[0, m]
                        red[0, m] = keep + cute.arch.shuffle_sync_bfly(send, 1)
        else:
            if cutlass.const_expr(isinstance(hf, int)):
                for m in cutlass.range_constexpr(NV):
                    red[hf, m] = rows[0][m]
            else:
                if hf == 0:
                    for m in cutlass.range_constexpr(NV):
                        red[0, m] = rows[0][m]
                else:
                    for m in cutlass.range_constexpr(NV):
                        red[1, m] = rows[0][m]

    @cute.jit
    def halves_chunk(self, acc, ch, b, s, pages, start, pend, us, hf, lane_in, base, xv, fw_s,
                     fd_s, destination, stored):
        """KFRD v0.1 dispatch: the register-diet order under SGLANG_K31_KDA_KFLOW_SCAN_RD=1, else the base order."""
        if cutlass.const_expr(self.scan_rd):
            self.halves_chunk_rd(acc, ch, b, s, pages, start, pend, us, hf, lane_in, base, xv, fw_s,
                                 fd_s, destination, stored)  # fmt: skip
        else:
            self.halves_chunk_base(acc, ch, b, s, pages, start, us, hf, lane_in, base, xv, fw_s,
                                   fd_s, destination, stored)  # fmt: skip

    def spf_nq(self):
        """KFSPF bits 2 / 4: leading fold-weight quads per token group issued early (0 = off)."""
        return 4 if self.spf & 4 else 1 if self.spf & 2 else 0

    def rd_key(self, e):
        """KFRD: the key whose scan vectors the accumulators read for key e (rig-only plant 'rdplant': e + 1 mod 4)."""
        return (e + 1) % 4 if "rdplant" in self.skip else e

    @cute.jit
    def halves_chunk_rd(self, acc, ch, b, s, pages, start, pend, us, hf, lane_in, base, xv, fw_s,
                        fd_s, destination, stored):
        """KFRD v0.1: halves_chunk_base's operations in a register-diet order. (1) The HALF x 2 fc chains advance one
        token at a time (t = T-1 .. 0, then the decay term), so one token's w4 is live; the rows' stores follow. (2) The
        accumulators take one key at a time (keys 0..3 for every acc[r, m], as in the base), so one key's scan vectors
        are live. Same loads (addresses and count), same stores, same per-chain order: bit-identical."""
        T: cutlass.Constexpr = self.tokens
        NV: cutlass.Constexpr = 2 * T
        NVP: cutlass.Constexpr = vectors(T)
        HALF: cutlass.Constexpr = ROWS // 2
        key = 4 * (lane_in + LANES * ch)
        d4 = load_shared_f32x4(at(fd_s, b, key))
        nq = self.spf_nq()
        if cutlass.const_expr(self.spf & 1):  # KFSPF bit 1: the page rows issued before the fold
            svp = [load_shared_f32x4(at(pages, s, (base + HALF * hf + r4) * K + key)) for r4 in range(HALF)]
        if cutlass.const_expr(nq > 0):  # KFSPF bits 2 / 4: group 1's leading quads (t = 3 ..) issued before group 0's fold
            g1w = [load_shared_f32x4(at(fw_s, b, T - 5 - k, key)) for k in range(nq)]
        fcs = [[(start, start) for _p in range(2)] for _r in range(HALF)]
        if cutlass.const_expr(self.ffg):
            # wkda KFFG: token groups (highest first) under 'lowest < pending'; an all-zero group returns its input exactly.
            GS: cutlass.Constexpr = 2 if self.ffg == 1 else 4
            fg_next: cutlass.Constexpr = 1 if "ffgp" in self.skip else 0  # KFFG rig-only plant 'ffgp'
            fct = cute.make_rmem_tensor((HALF, 4), Float32)
            for r4 in cutlass.range_constexpr(HALF):
                for e4 in cutlass.range_constexpr(4):
                    fct[r4, e4] = start
            for gi in cutlass.range_constexpr(-(-T // GS)):
                g_hi: cutlass.Constexpr = T - 1 - gi * GS
                g_lo: cutlass.Constexpr = max(g_hi - GS + 1, 0)
                if g_lo + fg_next < pend:
                    for k in cutlass.range_constexpr(g_hi - g_lo + 1):
                        t = g_hi - k
                        if cutlass.const_expr(gi == 0 and k < nq):  # KFSPF bits 2 / 4: prefetched by the previous chunk's dot
                            w = [self.spf_w[k, 0], self.spf_w[k, 1], self.spf_w[k, 2], self.spf_w[k, 3]]
                        else:
                            if cutlass.const_expr(gi == 1 and k < nq):  # KFSPF bits 2 / 4: issued at the chunk top
                                w = g1w[k]
                            else:
                                w = load_shared_f32x4(at(fw_s, b, t, key))
                        for r4 in cutlass.range_constexpr(HALF):
                            for p in cutlass.range_constexpr(2):
                                fct[r4, 2 * p], fct[r4, 2 * p + 1] = self.pfma(
                                    (us[r4, t], us[r4, t]), (w[2 * p], w[2 * p + 1]),
                                    (fct[r4, 2 * p], fct[r4, 2 * p + 1]))  # fmt: skip
            fcs = [[(fct[r4, 2 * p], fct[r4, 2 * p + 1]) for p in range(2)] for r4 in range(HALF)]
        else:
            for i in cutlass.range_constexpr(T):
                t = T - 1 - i
                w = load_shared_f32x4(at(fw_s, b, t, key))
                for r4 in cutlass.range_constexpr(HALF):
                    for p in cutlass.range_constexpr(2):
                        fcs[r4][p] = self.pfma((us[r4, t], us[r4, t]),
                                               (w[2 * p], w[2 * p + 1]), fcs[r4][p])  # fmt: skip
        news = []
        for r4 in cutlass.range_constexpr(HALF):
            row = base + HALF * hf + r4
            if cutlass.const_expr(self.spf & 1):  # KFSPF bit 1: issued at the chunk top
                sv = svp[r4]
            else:
                sv = load_shared_f32x4(at(pages, s, row * K + key))
            new = [Float32(0) for _ in range(4)]
            for p in cutlass.range_constexpr(2):
                pair = self.pfma((sv[2 * p], sv[2 * p + 1]),
                                 (d4[2 * p], d4[2 * p + 1]), fcs[r4][p])  # fmt: skip
                new[2 * p], new[2 * p + 1] = pair
            if cutlass.const_expr("store" not in self.skip):  # noqa: SIM102
                if stored:
                    store_global_f32x4(at(destination, row, key), new)
            news.append(new)
        for e in cutlass.range_constexpr(4):
            ek = self.rd_key(e)
            xe = [Float32(0) for _ in range(NVP)]
            for h in cutlass.range_constexpr(NVP // 4):
                pos = (((ch * 4 + ek) * (NVP // 4) + h) * LANES + lane_in) * 4
                x4 = load_shared_f32x4(at(xv, b, pos))
                for q in cutlass.range_constexpr(4):
                    xe[4 * h + q] = x4[q]
            for r4 in cutlass.range_constexpr(HALF):
                for p in cutlass.range_constexpr(NV // 2):
                    pair = (acc[r4, 2 * p], acc[r4, 2 * p + 1])
                    pair = self.pfma((news[r4][e], news[r4][e]),
                                     (xe[2 * p], xe[2 * p + 1]), pair)  # fmt: skip
                    acc[r4, 2 * p], acc[r4, 2 * p + 1] = pair
            if cutlass.const_expr(nq > 0 and e == 0):  # KFSPF bits 2 / 4: the next chunk's leading group-0 quads (chunk 0 after the last)
                nkey = 4 * (lane_in + LANES * ((ch + 1) % CHUNKS))
                for k in cutlass.range_constexpr(nq):
                    wn = load_shared_f32x4(at(fw_s, b, T - 1 - k, nkey))
                    for e4 in cutlass.range_constexpr(4):
                        self.spf_w[k, e4] = wn[e4]

    @cute.jit
    def halves_chunk_base(self, acc, ch, b, s, pages, start, us, hf, lane_in, base, xv, fw_s,
                          fd_s, destination, stored):
        """``scan_halves``' key chunk ch of half hf (rows base + 4 hf + [0, 4))."""
        T: cutlass.Constexpr = self.tokens
        NV: cutlass.Constexpr = 2 * T
        NVP: cutlass.Constexpr = vectors(T)
        HALF: cutlass.Constexpr = ROWS // 2
        key = 4 * (lane_in + LANES * ch)
        d4 = load_shared_f32x4(at(fd_s, b, key))
        w4 = [load_shared_f32x4(at(fw_s, b, t, key)) for t in range(T)]
        xs = cute.make_rmem_tensor((4, NVP), Float32)
        for e in cutlass.range_constexpr(4):
            for h in cutlass.range_constexpr(NVP // 4):
                pos = (((ch * 4 + e) * (NVP // 4) + h) * LANES + lane_in) * 4
                x4 = load_shared_f32x4(at(xv, b, pos))
                for i in cutlass.range_constexpr(4):
                    xs[e, 4 * h + i] = x4[i]
        for r4 in cutlass.range_constexpr(HALF):
            row = base + HALF * hf + r4
            sv = load_shared_f32x4(at(pages, s, row * K + key))
            new = [Float32(0) for _ in range(4)]
            for p in cutlass.range_constexpr(2):
                fc = (start, start)
                for i in cutlass.range_constexpr(T):
                    t = T - 1 - i
                    fc = self.pfma((us[r4, t], us[r4, t]),
                                   (w4[t][2 * p], w4[t][2 * p + 1]), fc)  # fmt: skip
                pair = self.pfma((sv[2 * p], sv[2 * p + 1]),
                                 (d4[2 * p], d4[2 * p + 1]), fc)  # fmt: skip
                new[2 * p], new[2 * p + 1] = pair
            for e in cutlass.range_constexpr(4):
                for p in cutlass.range_constexpr(NV // 2):
                    pair = (acc[r4, 2 * p], acc[r4, 2 * p + 1])
                    pair = self.pfma((new[e], new[e]),
                                     (xs[e, 2 * p], xs[e, 2 * p + 1]), pair)  # fmt: skip
                    acc[r4, 2 * p], acc[r4, 2 * p + 1] = pair
            if cutlass.const_expr("store" not in self.skip):  # noqa: SIM102
                if stored:
                    store_global_f32x4(at(destination, row, key), new)

    @cute.jit
    def rows_reduce(self, acc, lane_in):
        """The 8 lanes' partials of rows base + [0, 8) -> lane l holds the 2q full
        sums of row base + l (transposed butterfly: lanes ^4, ^2, ^1)."""
        NV: cutlass.Constexpr = 2 * self.tokens
        rows = [[acc[rr, m] for m in range(NV)] for rr in range(ROWS)]
        for stage in cutlass.range_constexpr(3):
            offset: cutlass.Constexpr = 4 >> stage
            half: cutlass.Constexpr = len(rows) // 2
            upper = (lane_in & offset) != 0
            merged = []
            for i in cutlass.range_constexpr(half):
                row = []
                for m in cutlass.range_constexpr(NV):
                    send = rows[i][m] if upper else rows[i + half][m]
                    keep = rows[i + half][m] if upper else rows[i][m]
                    row.append(keep + cute.arch.shuffle_sync_bfly(send, offset))
                merged.append(row)
            rows = merged
        return rows[0]

    @cute.jit
    def solve(self, values, b, betas, j, own, v_s, ce_s, u_dst, po, real=None):
        """Row ``own``'s tokens from its scan sums A_t = S_0 (G_t k_t),
        B_t = S_0 (G_t q_t): dot_t = A_t + sum_s<t c_ts u_s, u_t = (v_t - dot_t) beta_t,
        out_t = B_t + sum_s<=t e_ts u_s (BF16-rounded, into ``po``); the corrections
        leave from registers into ``u_dst``."""
        T: cutlass.Constexpr = self.tokens
        index = couplings(T)
        u = [Float32(0) for _ in range(T)]
        vs = [v_s[b, t, own] for t in range(T)]
        for t in cutlass.range_constexpr(T):
            dot = values[t]
            for s in cutlass.range_constexpr(t):
                dot = fma(ce_s[b, index[("c", t, s)]], u[s], dot)
            u[t] = (vs[t] - dot) * betas[j, t]
            if cutlass.const_expr(real is None):
                u_dst[t, own] = u[t]
        if cutlass.const_expr(real is not None):
            if real:  # wkda KFW2 v0.1: the dry pass stores no correction record
                for t in cutlass.range_constexpr(T):
                    u_dst[t, own] = u[t]
        for t in cutlass.range_constexpr(T):
            o = values[T + t]
            for s in cutlass.range_constexpr(t + 1):
                o = fma(ce_s[b, index[("e", t, s)]], u[s], o)
            po[t] = Float32(BFloat16(o))

    @cute.jit
    def finish(self, args, c, sums, at_sum, po, pg, pm, nw):
        """Gated RMSNorm of the group's previous item (``c``: this thread's channel,
        its scan row: c itself up to q4, scan_halves' permutation above) from its squares' block sums sums[at_sum + t] (synced by the caller);
        the outputs leave from registers."""
        eps, output = args[15], args[10]
        T: cutlass.Constexpr = self.tokens
        token, head = pm[1], pm[2]
        if cutlass.const_expr(self.px2 & 256):  # KFP2X bit 256: token pairs (t, t + 1), the same ops per lane
            f128 = Float32(1.0 / 128)
            feps = Float32(eps)  # the scalar code's promotion of eps (exact)
            fnw = Float32(nw)  # the scalar code's promotion of the norm weight (exact)
            fone = Float32(1)
            fnl2e = Float32(float.fromhex("-0x1.715476p+0"))  # -(0f3FB8AA3B)
            for f2 in cutlass.range_constexpr(T // 2):
                fa = 2 * f2
                fs = (self.quad_sum2(sums[at_sum + fa, None]), self.quad_sum2(sums[at_sum + fa + 1, None]))
                fv = fma2(fs, (f128, f128), (feps, feps))  # the served FFMA (contracted) of each lane
                fr = (reciprocal(sqrt_approx(fv[0])), reciprocal(sqrt_approx(fv[1])))
                fn = mul2((pg[fa], pg[fa + 1]), (fnl2e, fnl2e))
                fd = add2((fone, fone), (ex2_ftz(fn[0]), ex2_ftz(fn[1])))
                fg = div_full2((fone, fone), fd)
                fo = mul2(mul2(mul2((po[fa], po[fa + 1]), fr), (fnw, fnw)), fg)
                output[token + fa, head * K + c] = BFloat16(fo[0])
                output[token + fa + 1, head * K + c] = BFloat16(fo[1])
            if cutlass.const_expr(T % 2 == 1):
                sumsq = self.quad_sum(sums[at_sum + T - 1, None])
                variance = sumsq * (1.0 / 128) + eps
                rstd = reciprocal(sqrt_approx(variance))
                sigmoid_gate = triton_sigmoid(pg[T - 1])
                result = po[T - 1] * rstd * nw * sigmoid_gate
                output[token + T - 1, head * K + c] = BFloat16(result)
        else:
            for t in cutlass.range_constexpr(T):
                sumsq = self.quad_sum(sums[at_sum + t, None])
                variance = sumsq * (1.0 / 128) + eps
                rstd = reciprocal(sqrt_approx(variance))
                sigmoid_gate = triton_sigmoid(pg[t])
                result = po[t] * rstd * nw * sigmoid_gate
                output[token + t, head * K + c] = BFloat16(result)

    @cute.jit
    def finish_uni(self, args, c, pr, po, pg, pm, nw):
        """wkda KFUNI v0.1: ``finish`` with the RMSNorm factors pr[t] = 1 / sqrt(s_t / 128 + eps) the prep's UNI lanes computed
        (ported from weizha Hecate overlay dh-9af1cc5973 (unpublished), flow.py finish_uni, read 2026-12-04); the gate and the
        products as ``finish`` (KFP2X bit 256: token pairs)."""
        output = args[10]
        T: cutlass.Constexpr = self.tokens
        token, head = pm[1], pm[2]
        if cutlass.const_expr(self.px2 & 256):  # KFP2X bit 256: token pairs (t, t + 1), the same ops per lane as finish
            fnw = Float32(nw)  # the scalar code's promotion of the norm weight (exact)
            fone = Float32(1)
            fnl2e = Float32(float.fromhex("-0x1.715476p+0"))  # -(0f3FB8AA3B)
            for f2 in cutlass.range_constexpr(T // 2):
                fa = 2 * f2
                fr = (pr[fa], pr[fa + 1])
                fn = mul2((pg[fa], pg[fa + 1]), (fnl2e, fnl2e))
                fd = add2((fone, fone), (ex2_ftz(fn[0]), ex2_ftz(fn[1])))
                fg = div_full2((fone, fone), fd)
                fo = mul2(mul2(mul2((po[fa], po[fa + 1]), fr), (fnw, fnw)), fg)
                output[token + fa, head * K + c] = BFloat16(fo[0])
                output[token + fa + 1, head * K + c] = BFloat16(fo[1])
            if cutlass.const_expr(T % 2 == 1):
                sigmoid_gate = triton_sigmoid(pg[T - 1])
                result = po[T - 1] * pr[T - 1] * nw * sigmoid_gate
                output[token + T - 1, head * K + c] = BFloat16(result)
        else:
            for t in cutlass.range_constexpr(T):
                sigmoid_gate = triton_sigmoid(pg[t])
                result = po[t] * pr[t] * nw * sigmoid_gate
                output[token + t, head * K + c] = BFloat16(result)

    @cute.jit
    def finish_alone(self, args, g, c, sums, po, pg, pm, nw, col):
        """``finish`` with its own block reduction (no prep to ride on)."""
        T: cutlass.Constexpr = self.tokens
        count: cutlass.Constexpr = 2 if T <= 2 else (4 if T <= 4 else 8)
        terms = [Float32(0) for _ in range(count)]
        if cutlass.const_expr(self.px2 & 256):  # KFP2X bit 256: the squares in token pairs
            for a2 in cutlass.range_constexpr(T // 2):
                ap = (po[2 * a2], po[2 * a2 + 1])
                terms[2 * a2], terms[2 * a2 + 1] = mul2(ap, ap)
            if cutlass.const_expr(T % 2 == 1):
                terms[T - 1] = po[T - 1] * po[T - 1]
        else:
            for t in cutlass.range_constexpr(T):
                terms[t] = po[t] * po[t]
        self.block_sums(terms, sums, c, count)
        self.group_sync(g)
        self.finish(args, col, sums, 0, po, pg, pm, nw)
        self.group_sync(g)  # sums free again

    @cute.jit
    def block_sums_rounds(self, values, sums, p, count: cutlass.Constexpr):
        """``block_sums`` for more than 32 values: rounds of 32 (sums[32 r + i, warp]).
        Every value's reduction tree is the 32-value one (lanes xor 16, 8, 4, 2, 1),
        whatever its index, so each total is the q <= 4 build's bit for bit."""
        lane, warp = p % 32, p // 32
        for r in cutlass.range_constexpr(count // 32):
            chunk = [values[32 * r + i] for i in range(32)]
            if cutlass.const_expr(self.bkx):  # wkda KFXL v0.1: the first stage's kind-XOR pairs need no selects
                kxs: cutlass.Constexpr = min(16, max(0, self.tokens * (self.tokens + 1) // 2 - 16 * r))
                total, selected = scatter_reduce_kx(chunk, lane, 32, kxs)
            else:
                if cutlass.const_expr(self.px2 & 2):  # KFP2X bit 2: the butterfly adds paired
                    total, selected = scatter_reduce_x2(chunk, lane, 32)
                else:
                    total, selected = scatter_reduce(chunk, lane, 32)
            sums[32 * r + selected, warp] = total

    # ------------------------------------------------------------------- prep
    @cute.jit
    def decay2(self, a, raws, dt, lower_bound):
        """``decay`` of two tokens with its multiplies / adds paired (KFP2X bit 4): per lane the same IEEE ops on the same
        operands (exp(-x) as ex2(x * -log2 e), which is ex2((-x) * log2 e) bit for bit: round-to-nearest is symmetric);
        ex2 and div_full stay per lane."""
        sm = add2(raws, (dt, dt))
        x = mul2((a, a), sm)
        nl2e = Float32(float.fromhex("-0x1.715476p+0"))  # -(0f3FB8AA3B)
        ng = mul2(x, (nl2e, nl2e))
        one = Float32(1)
        d = add2((one, one), (ex2_ftz(ng[0]), ex2_ftz(ng[1])))
        if cutlass.const_expr(self.pcut & 1):  # wkda KFPC bit 1: 1 / d without div_full's overflow guard (see PREP_CUT)
            g = mul2((lower_bound, lower_bound), rcp2(d))
        elif cutlass.const_expr(self.px2 & 128):  # KFP2X bit 128: the quotients' products paired too
            g = mul2((lower_bound, lower_bound), div_full2((one, one), d))
        else:
            g = mul2((lower_bound, lower_bound), (div_full(one, d[0]), div_full(one, d[1])))
        l2e = Float32(float.fromhex("0x1.715476p+0"))  # 0f3FB8AA3B
        u = mul2(g, (l2e, l2e))
        return ex2_ftz(u[0]), ex2_ftz(u[1])

    def kx_row(self, kind, t):
        """wkda KFXL v0.1: block-sum row of q_t^2 ('q'), k_t^2 ('k') or the recorded key's square ('o') in prep_item's
        reduction; the base rows when BSUM_KX is off (tokens 8 when on: rows 0..67 and 80..83 hold the 36 coupling pairs,
        q_t^2 68 + t, recorded keys 76..79 / 84..87, previous outputs 88 + t as in the base layout)."""
        T = self.tokens
        if not self.bkx:
            return {"q": 2 * t, "k": 2 * t + 1, "o": 2 * T + T * T + t}[kind]
        assert T == 8, T
        if kind == "k":
            j = t * (t + 1) // 2 + t
            return j + (j & 48)
        if kind == "q":
            return 68 + t
        assert kind == "o", kind
        return 76 + t if t < 4 else 80 + t

    def uni_row(self, lane):
        """wkda KFUNI v0.1: block-sum row of UNI lane ``lane`` (runtime Int32, 0..31): lanes 2t / 2t + 1 q_t^2 / k_t^2, 2T + t the
        recorded key's square, 3T + t the previous output's square; the rows kx_row gives (the BSUM_KX layout when on). Plant 'unip'
        (rig only): the base rows even with BSUM_KX on."""
        T = self.tokens
        assert T == 8, T
        if not self.bkx or "unip" in self.skip:  # base rows: q_t 2t, k_t 2t + 1, recorded keys 80 + t, previous outputs 88 + t
            return Int32(cutlass.select_(lane < 2 * T, lane, lane + T * T))
        tq = lane >> 1
        jk = (tq * (tq + 3)) >> 1  # pair (t, t): j = t (t + 1) / 2 + t
        r_qk = Int32(cutlass.select_((lane & 1) != 0, jk + (jk & 48), tq + 68))  # k_t: j + (j & 48); q_t: 68 + t
        to = lane - 2 * T
        r_o = Int32(cutlass.select_(to >= 4, to + 80, to + 76))  # recorded keys: 76 + t (t < 4), 80 + t
        r_hi = Int32(cutlass.select_(lane < 3 * T, r_o, lane + T * T))  # previous outputs: 88 + t
        return Int32(cutlass.select_(lane < 2 * T, r_qk, r_hi))

    def plat_decays(self, a, xs, dt, lower_bound):
        """wkda KFPL v0.1: ``decay`` of T gates exactly as prep_item computes them (KFP2X bit 4: token pairs through
        decay2, an odd last token through decay; else decay per token)."""
        T = self.tokens
        out = [Float32(0) for _ in range(T)]
        if self.px2 & 4:
            for t2 in range(T // 2):
                out[2 * t2], out[2 * t2 + 1] = self.decay2(a, (xs[2 * t2], xs[2 * t2 + 1]), dt, lower_bound)
            if T % 2 == 1:
                out[T - 1] = self.decay(a, xs[T - 1], dt, lower_bound)
        else:
            for t in range(T):
                out[t] = self.decay(a, xs[t], dt, lower_bound)
        return out

    @cute.jit
    def silu2(self, x):
        """``silu`` of two lanes (KFP2X bit 128): exp(-x) as ex2(x * -log2 e) (bit for bit, as in decay2), 1 + e paired,
        div_full2, both BF16 roundings in one cvt.rn.bf16x2.f32."""
        snl2e = Float32(float.fromhex("-0x1.715476p+0"))  # -(0f3FB8AA3B)
        sn = mul2(x, (snl2e, snl2e))
        sone = Float32(1)
        sd = add2((sone, sone), (ex2_ftz(sn[0]), ex2_ftz(sn[1])))
        return bf16_round2(div_full2(x, sd))

    def quad_sum2(self, r):
        """``quad_sum`` with its two inner adds paired: lanes (r0 + r2, r1 + r3), then their sum: the same adds in the same
        order (KFP2X bit 32). Plant 'x2p' (rig only): lanes (r0 + r1, r2 + r3), a different order the bitwise check must
        catch."""
        if "x2p" in self.skip:
            lo, hi = add2((r[0], r[2]), (r[1], r[3]))
        else:
            lo, hi = add2((r[0], r[1]), (r[2], r[3]))
        return lo + hi

    def bulk_head_constants(self, args):
        """The conv weight and dt rows bulk-copy straight into the head table (FP32,
        no conv bias)."""
        return (
            not self.has_bias
            and args[1].element_type == Float32
            and args[7].element_type == Float32
        )

    @cute.jit
    def head_constants(self, hc, args, head, c):
        """Per-head operands of channel c into hc[:, c]: conv weights [3, 4], biases
        [3], exp(A_log), dt."""
        weights, bias, a_log, dt_bias = args[1], args[2], args[6], args[7]
        H: cutlass.Constexpr = self.heads
        dim: cutlass.Constexpr = H * K
        consts = hc[None, c]
        for part in cutlass.range_constexpr(3):
            for i in cutlass.range_constexpr(4):
                consts[4 * part + i] = Float32(weights[part, i, head * K + c])
            if cutlass.const_expr(self.has_bias):
                consts[12 + part] = Float32(bias[part * dim + head * K + c])
            else:
                consts[12 + part] = Float32(0)
        consts[A_EXP] = triton_exp(Float32(a_log[head]))
        consts[DT] = Float32(dt_bias[head * K + c])

    @cute.jit
    def prep_item(self, args, g, c, j, slot, pending, offset, raw, hc, buffers, ops,
                  sums_g, kgo, pt, po, pr):  # fmt: skip
        """Item j's scan operands into the group's block (thread c = channel / key c):
        the 2q scan vectors G_t k_t, G_t q_t (G_t: the decays of tokens 0 .. t), the
        token couplings c_ts = k_s R_ts k_t, e_ts = k_s R_ts q_t (R_ts: the decays of
        tokens s + 1 .. t), v, the fold weights w_t = kn_t P_t and D_n; its new key /
        raw-gate records into ``kgo`` and its window into the staged one. One block
        reduction for the q / k norms, the couplings and the recorded-key norms.
        Shared memory only."""
        lower_bound, scale = args[13], args[14]
        xv, v_s, g_s, fw_s, fu_s, fd_s, ce_s = ops
        convs, xs, gs, kgs, uss = buffers
        (sums,) = sums_g
        T: cutlass.Constexpr = self.tokens
        NV: cutlass.Constexpr = 2 * T
        FOLD: cutlass.Constexpr = self.folds(args)
        blk = g
        conv_type: cutlass.Constexpr = convs.element_type
        consts = hc[None, c]
        index = couplings(T)
        q0 = Int64(0)
        if cutlass.const_expr(self.trace):
            q0 = clock64()
        if slot > 0:
            # The pending commit's records (staged before this verify writes the new
            # ones); tokens t >= n fold as zeros (+0, or -0 corrections when nothing
            # is pending: the fold's identity).
            masked = Float32(0)
            if pending == 0:
                masked = Float32(-0.0)
            old_keys = zeros(T, Float32)
            old_gates = zeros(T, Float32)
            if cutlass.const_expr(FOLD and (self.psel & 8)):
                # wkda KFPS v0.2 bit 8: every token's record rows loaded before the first fu_s store, then bit 1's selects.
                ps_ok = [Float32(kgs[t, c]) for t in range(T)]
                ps_og = [Float32(kgs[t, K + c]) for t in range(T)]
                ps_ou = [Float32(uss[t, c]) for t in range(T)] if not self.rdir else None  # REC-DIRECT: the scan reads uss itself
                for t in cutlass.range_constexpr(T):
                    ps_on = t < pending
                    if cutlass.const_expr(self.pcut & 4):  # wkda KFPC bit 4: unmasked; rows t >= pending are masked downstream
                        old_keys[t] = ps_ok[t]
                        old_gates[t] = ps_og[t]
                    else:
                        old_keys[t] = Float32(cutlass.select_(ps_on, ps_ok[t], Float32(0)))
                        old_gates[t] = Float32(cutlass.select_(ps_on, ps_og[t], Float32(0)))
                    if cutlass.const_expr(not self.rdir):  # wkda REC-DIRECT v0.1: no u copy
                        fu_s[blk, t, c] = Float32(cutlass.select_(ps_on, ps_ou[t], masked))
            for t in cutlass.range_constexpr(0 if FOLD and (self.psel & 8) else T):
                if cutlass.const_expr(FOLD and (self.psel & 1)):
                    # wkda KFPS bit 1: every row loaded, kept by select; rows t >= pending give the base values (+0, masked).
                    ps_on = t < pending
                    if cutlass.const_expr(self.pcut & 4):  # wkda KFPC bit 4: unmasked; rows t >= pending are masked downstream
                        old_keys[t] = Float32(kgs[t, c])
                        old_gates[t] = Float32(kgs[t, K + c])
                    else:
                        old_keys[t] = Float32(cutlass.select_(ps_on, Float32(kgs[t, c]), Float32(0)))
                        old_gates[t] = Float32(cutlass.select_(ps_on, Float32(kgs[t, K + c]), Float32(0)))
                    fu_s[blk, t, c] = Float32(cutlass.select_(ps_on, Float32(uss[t, c]), masked))
                else:
                    fu_s[blk, t, c] = masked
                    if cutlass.const_expr(FOLD):  # noqa: SIM102
                        if t < pending:
                            old_keys[t] = Float32(kgs[t, c])
                            old_gates[t] = Float32(kgs[t, K + c])
                            fu_s[blk, t, c] = uss[t, c]
            a = consts[A_EXP]
            dt = consts[DT]

            pl_dec = [Float32(0) for _ in range(T)]  # wkda KFPL v0.1
            pl_old = [Float32(0) for _ in range(T)]
            if cutlass.const_expr(self.plat & 1):
                # wkda KFPL v0.1 bit 1: raw-gate loads, raw-gate records and new decays before the conv runtime loop.
                pl_raw = []
                for t in cutlass.range_constexpr(T):
                    plc = c
                    if cutlass.const_expr(self.fswz and "zraw" not in self.skip):  # KFSB v0.1: rotated raw rows
                        plc = ((c // 8 + t // 2) % 16) * 8 + c % 8
                    pl_raw.append(raw[j, t, plc])
                for t in cutlass.range_constexpr(T):
                    kgo[t, K + c] = pl_raw[t]
                pl_dec = self.plat_decays(a, [Float32(pl_raw[t]) for t in range(T)], dt, lower_bound)
                if cutlass.const_expr(FOLD and (self.plat & 4)):  # bit 4: the recorded-key decays here, unconditional
                    pl_old = self.plat_decays(a, [old_gates[t] for t in range(T)], dt, lower_bound)
            # Convolution + SiLU of q, k, v (thread c: channel c of each part).
            values = cute.make_rmem_tensor((3, T), Float32)
            if cutlass.const_expr(self.roll & 8):
                # wkda KFH bit 8: the three parts as a runtime loop (one SiLU copy per token); each result is placed by select on
                # static indices (registers); fresh names in the runtime loop (no loop-carried Python ints). Bit-identical.
                for qq in cutlass.range_constexpr(3):
                    for tt in cutlass.range_constexpr(T):
                        values[qq, tt] = Float32(0)
                if cutlass.const_expr(self.cpf):  # wkda KFCP v0.1: part 0's taps / inputs before the loop
                    cpt = cute.make_rmem_tensor(3, conv_type)
                    cpi = cute.make_rmem_tensor(T, BFloat16)
                    for tt in cutlass.range_constexpr(3):
                        cpt[tt] = convs[0, c * self.window + offset + tt]
                    for tt in cutlass.range_constexpr(T):
                        cpi[tt] = xs[tt, 0, c]
                    if cutlass.const_expr(self.cwpf):  # wkda KFWPF v0.1: part 0's weights before the loop
                        cpw = cute.make_rmem_tensor(4, Float32)
                        for ii in cutlass.range_constexpr(4):
                            cpw[ii] = consts[ii]
                for pd in cutlass.range(3, unroll=1):
                    k8taps = cute.make_rmem_tensor(3, conv_type)
                    if cutlass.const_expr(self.cpf):
                        # wkda KFCP v0.1: this part's taps / inputs came one part ahead; part pd + 1's load now (after the
                        # last part it wraps to part 0: in bounds, unused). Thread c reads only its own window rows (part
                        # pn > pd is not yet rewritten for this item) and xs (read-only here): same values, bit-identical.
                        for tt in cutlass.range_constexpr(3):
                            k8taps[tt] = cpt[tt]
                        k8ins = [cpi[tt] for tt in range(T)]
                        pn = cutlass.select_(pd == 2, Int32(0), pd + 1)
                        for tt in cutlass.range_constexpr(3):
                            cpt[tt] = convs[pn, c * self.window + offset + tt]
                        for tt in cutlass.range_constexpr(T):
                            cpi[tt] = xs[tt, pn, c]
                        if cutlass.const_expr(self.cwpf):
                            # wkda KFWPF v0.1: this part's weights came one part ahead (plant 'wpfp': weight ii ^ 1); part pn's
                            # load now. The head table is not written after the prologue: same values, bit-identical.
                            cwc = [cpw[ii ^ 1] if "wpfp" in self.skip else cpw[ii] for ii in range(4)]
                            for ii in cutlass.range_constexpr(4):
                                cpw[ii] = consts[4 * pn + ii]
                    else:
                        for tt in cutlass.range_constexpr(3):
                            k8taps[tt] = convs[pd, c * self.window + offset + tt]
                        k8ins = [xs[tt, pd, c] for tt in range(T)]
                    k8pre = [Float32(0) for _ in range(T)]  # KFP2X bit 128: the conv outputs before SiLU
                    if cutlass.const_expr(self.cvx2):
                        # wkda KFCV2 v0.1: tokens (2 u, 2 u + 1) as one fma.rn.f32x2 a tap, the part's weight in both lanes (plant
                        # 'cvx2p': lane 2 u + 1 takes tap ii ^ 1's weight); per lane the base fma chain: bit-identical.
                        cvw = cwc if self.cwpf else [consts[4 * pd + ii] for ii in range(4)]  # KFWPF v0.1: carried weights
                        for cu in cutlass.range_constexpr(T // 2):
                            cva = (Float32(0), Float32(0))
                            if cutlass.const_expr(self.has_bias):
                                cva = (consts[12 + pd], consts[12 + pd])
                            for ii in cutlass.range_constexpr(4):
                                cta, ctb = 2 * cu + ii, 2 * cu + 1 + ii
                                cxa = k8taps[cta] if cta < 3 else k8ins[cta - 3]
                                cxb = k8taps[ctb] if ctb < 3 else k8ins[ctb - 3]
                                cwb = cvw[ii ^ 1] if "cvx2p" in self.skip else cvw[ii]
                                cva = fma2((Float32(cxa), Float32(cxb)), (cvw[ii], cwb), cva)
                            k8pre[2 * cu], k8pre[2 * cu + 1] = cva[0], cva[1]
                    for tt in cutlass.range_constexpr(0 if self.cvx2 else T):
                        k8acc = Float32(0)
                        if cutlass.const_expr(self.has_bias):
                            k8acc = consts[12 + pd]
                        for ii in cutlass.range_constexpr(4):
                            k8tap = tt + ii
                            k8term = k8taps[k8tap] if k8tap < 3 else k8ins[k8tap - 3]
                            k8acc = fma(Float32(k8term), cwc[ii] if self.cwpf else consts[4 * pd + ii], k8acc)  # KFWPF v0.1
                        if cutlass.const_expr(self.px2 & 128):
                            k8pre[tt] = k8acc
                        else:
                            k8act = self.silu(k8acc)
                            if cutlass.const_expr(self.pcut & 2):  # wkda KFPC bit 2: rotation (parts run 0, 1, 2)
                                values[0, tt] = values[1, tt]
                                values[1, tt] = values[2, tt]
                                values[2, tt] = k8act
                            else:
                                for qq in cutlass.range_constexpr(3):
                                    values[qq, tt] = Float32(cutlass.select_(pd == qq, k8act, values[qq, tt]))
                    if cutlass.const_expr(self.px2 & 128):  # KFP2X bit 128: SiLU in token pairs (t, t + 1)
                        for k82 in cutlass.range_constexpr(T // 2):
                            k8pre[2 * k82], k8pre[2 * k82 + 1] = self.silu2((k8pre[2 * k82], k8pre[2 * k82 + 1]))
                        if cutlass.const_expr(T % 2 == 1):
                            k8pre[T - 1] = self.silu(k8pre[T - 1])
                        for tt in cutlass.range_constexpr(T):
                            if cutlass.const_expr(self.pcut & 2):  # wkda KFPC bit 2: rotation (parts run 0, 1, 2)
                                values[0, tt] = values[1, tt]
                                values[1, tt] = values[2, tt]
                                values[2, tt] = k8pre[tt]
                            else:
                                for qq in cutlass.range_constexpr(3):
                                    values[qq, tt] = Float32(cutlass.select_(pd == qq, k8pre[tt], values[qq, tt]))
                    k8row = c * self.window  # the window [k8tap 1, k8tap 2, x_0, ..., x_q-1]
                    convs[pd, k8row] = conv_type(k8taps[1])
                    convs[pd, k8row + 1] = conv_type(k8taps[2])
                    for tt in cutlass.range_constexpr(T):
                        convs[pd, k8row + 2 + tt] = conv_type(k8ins[tt])
            else:
                for part in cutlass.range_constexpr(3):
                    taps = cute.make_rmem_tensor(3, conv_type)
                    for t in cutlass.range_constexpr(3):
                        taps[t] = convs[part, c * self.window + offset + t]
                    inputs = [xs[t, part, c] for t in range(T)]
                    for t in cutlass.range_constexpr(T):
                        accum = Float32(0)
                        if cutlass.const_expr(self.has_bias):
                            accum = consts[12 + part]
                        for i in cutlass.range_constexpr(4):
                            tap = t + i
                            term = taps[tap] if tap < 3 else inputs[tap - 3]
                            accum = fma(Float32(term), consts[4 * part + i], accum)
                        if cutlass.const_expr(self.px2 & 128):
                            values[part, t] = accum  # KFP2X bit 128: SiLU below, in token pairs
                        else:
                            values[part, t] = self.silu(accum)
                    if cutlass.const_expr(self.px2 & 128):  # KFP2X bit 128: SiLU in token pairs (t, t + 1)
                        for u2 in cutlass.range_constexpr(T // 2):
                            values[part, 2 * u2], values[part, 2 * u2 + 1] = self.silu2(
                                (values[part, 2 * u2], values[part, 2 * u2 + 1]))
                        if cutlass.const_expr(T % 2 == 1):
                            values[part, T - 1] = self.silu(values[part, T - 1])
                    row = c * self.window  # the window [tap 1, tap 2, x_0, ..., x_q-1]
                    convs[part, row] = conv_type(taps[1])
                    convs[part, row + 1] = conv_type(taps[2])
                    for t in cutlass.range_constexpr(T):
                        convs[part, row + 2 + t] = conv_type(inputs[t])
            if cutlass.const_expr(self.trace):
                q1 = clock64()
            if cutlass.const_expr(self.plat & 1):  # wkda KFPL v0.1 bit 1: loads / records / decays ran before the conv loop
                decays = pl_dec
                for t in cutlass.range_constexpr(T):
                    v_s[blk, t, c] = values[2, t]
                    if cutlass.const_expr(not (self.pcut & 8)):  # the g_s copy (PREP_CUT bit 8 drops it)
                        g_s[blk, t, c] = gs[t, c]
                    kgo[t, c] = BFloat16(values[1, t])
            else:
                decays = zeros(T, Float32)
                raws = [Float32(0) for _ in range(T)]
                ps_g, ps_r = [], []
                if cutlass.const_expr(self.psel & 4):
                    # wkda KFPS v0.2 bit 4: every token's staged gate and raw gate loaded before the first store below.
                    for t in cutlass.range_constexpr(T):
                        if cutlass.const_expr(not (self.pcut & 8)):  # wkda KFPC bit 8: no g_s copy, so no load for it
                            ps_g.append(gs[t, c])
                        prgc = c
                        if cutlass.const_expr(self.fswz and "zraw" not in self.skip):  # KFSB v0.1: rotated raw rows
                            prgc = ((c // 8 + t // 2) % 16) * 8 + c % 8
                        ps_r.append(raw[j, t, prgc])
                for t in cutlass.range_constexpr(T):
                    v_s[blk, t, c] = values[2, t]
                    if cutlass.const_expr(self.pcut & 8):  # wkda KFPC bit 8: group_items reads the output gates from gs
                        pass
                    elif cutlass.const_expr(self.psel & 4):
                        g_s[blk, t, c] = ps_g[t]
                    else:
                        g_s[blk, t, c] = gs[t, c]
                    kgo[t, c] = BFloat16(values[1, t])
                    rgc = c
                    if cutlass.const_expr(self.fswz and "zraw" not in self.skip):  # KFSB v0.1: rotated raw rows (zraw: plant)
                        rgc = ((c // 8 + t // 2) % 16) * 8 + c % 8
                    if cutlass.const_expr(self.psel & 4):
                        raw_g = ps_r[t]
                    else:
                        raw_g = raw[j, t, rgc]
                    kgo[t, K + c] = raw_g
                    if cutlass.const_expr(self.px2 & 4):
                        raws[t] = Float32(raw_g)
                    else:
                        decays[t] = self.decay(a, Float32(raw_g), dt, lower_bound)
                if cutlass.const_expr(self.px2 & 4):  # KFP2X bit 4: token pairs (t, t + 1)
                    for t2 in cutlass.range_constexpr(T // 2):
                        decays[2 * t2], decays[2 * t2 + 1] = self.decay2(a, (raws[2 * t2], raws[2 * t2 + 1]), dt, lower_bound)
                    if cutlass.const_expr(T % 2 == 1):
                        decays[T - 1] = self.decay(a, raws[T - 1], dt, lower_bound)
            # The decay products of this key: G_t (tokens 0 .. t), R_ts (s + 1 .. t).
            cumulative = [decays[0]]
            for t in cutlass.range_constexpr(1, T):
                cumulative.append(mul_rn(cumulative[t - 1], decays[t]))
            ratio = {}
            for t in cutlass.range_constexpr(1, T):
                ratio[(t, t - 1)] = decays[t]
                if cutlass.const_expr(self.px2 & 8):  # KFP2X bit 8: products s = 0 .. t - 2 in pairs (s, s + 1), s even
                    for s2 in cutlass.range_constexpr(t // 2):
                        if cutlass.const_expr(2 * s2 + 1 <= t - 2):
                            ratio[(t, 2 * s2)], ratio[(t, 2 * s2 + 1)] = mul2(
                                (ratio[(t - 1, 2 * s2)], ratio[(t - 1, 2 * s2 + 1)]), (decays[t], decays[t]))
                        else:
                            ratio[(t, 2 * s2)] = mul_rn(ratio[(t - 1, 2 * s2)], decays[t])
                else:
                    for s in cutlass.range_constexpr(t - 1):
                        ratio[(t, s)] = mul_rn(ratio[(t - 1, s)], decays[t])

            # The pending commit's recorded-key squares and decays.
            old_decays = zeros(T, Float32)
            if cutlass.const_expr(FOLD and (self.plat & 6)):  # wkda KFPL v0.1 bits 2 / 4: unconditional recorded-key decays
                if cutlass.const_expr(self.plat & 4):
                    old_decays = pl_old
                else:
                    old_decays = self.plat_decays(a, [old_gates[t] for t in range(T)], dt, lower_bound)
            else:
                if cutlass.const_expr(FOLD):  # noqa: SIM102
                    if pending > 0:
                        if cutlass.const_expr(self.px2 & 4):  # KFP2X bit 4: token pairs (t, t + 1)
                            for t2 in cutlass.range_constexpr(T // 2):
                                old_decays[2 * t2], old_decays[2 * t2 + 1] = self.decay2(
                                    a, (old_gates[2 * t2], old_gates[2 * t2 + 1]), dt, lower_bound)
                            if cutlass.const_expr(T % 2 == 1):
                                old_decays[T - 1] = self.decay(a, old_gates[T - 1], dt, lower_bound)
                        else:
                            for t in cutlass.range_constexpr(T):
                                old_decays[t] = self.decay(a, old_gates[t], dt, lower_bound)
            if cutlass.const_expr(self.trace):
                q2 = clock64()

            # One block reduction: q / k squares, the couplings (raw q / k), the
            # recorded-key squares.
            NS: cutlass.Constexpr = sums_count(T)
            terms = [Float32(0) for _ in range(NS)]
            if cutlass.const_expr(self.bkx):
                # wkda KFXL v0.1: kind-XOR rows (BSUM_KX): pair (t, s) at rows j + (j & 48) / + 16 with q_t / k_t swapped on
                # lanes with bit 4 set; the same products of the same operands as the base code below (mul.rn per lane).
                kxb = 16
                if cutlass.const_expr("kxp" in self.skip):  # kxp: rig plant (the swap by the wrong lane bit)
                    kxb = 8
                kxu = (c & kxb) != 0
                kxoc = [Float32(cutlass.select_(kxu, values[0, t], values[1, t])) for t in range(T)]
                kxoe = [Float32(cutlass.select_(kxu, values[1, t], values[0, t])) for t in range(T)]
                for t in cutlass.range_constexpr(T):
                    wt = {}
                    for s2 in cutlass.range_constexpr((t + 1) // 2):
                        if cutlass.const_expr(2 * s2 + 1 < t):
                            wt[2 * s2], wt[2 * s2 + 1] = mul2((values[1, 2 * s2], values[1, 2 * s2 + 1]),
                                                              (ratio[(t, 2 * s2)], ratio[(t, 2 * s2 + 1)]))
                        else:
                            wt[2 * s2] = mul_rn(values[1, 2 * s2], ratio[(t, 2 * s2)])
                    wt[t] = values[1, t]  # s = t: k_t^2 and k_t q_t
                    for s in cutlass.range_constexpr(t + 1):
                        kxj = t * (t + 1) // 2 + s
                        terms[kxj + (kxj & 48)], terms[kxj + (kxj & 48) + 16] = mul2((wt[s], wt[s]), (kxoc[t], kxoe[t]))
                for t2 in cutlass.range_constexpr(T // 2):
                    sq2 = (values[0, 2 * t2], values[0, 2 * t2 + 1])
                    terms[self.kx_row("q", 2 * t2)], terms[self.kx_row("q", 2 * t2 + 1)] = mul2(sq2, sq2)
                    o2 = (old_keys[2 * t2], old_keys[2 * t2 + 1])
                    terms[self.kx_row("o", 2 * t2)], terms[self.kx_row("o", 2 * t2 + 1)] = mul2(o2, o2)
                    p2 = (po[2 * t2], po[2 * t2 + 1])
                    terms[NV + T * T + T + 2 * t2], terms[NV + T * T + T + 2 * t2 + 1] = mul2(p2, p2)
            else:
                if cutlass.const_expr(self.px2 & 1):  # KFP2X bit 1: each square in token pairs (t, t + 1)
                    for t2 in cutlass.range_constexpr(T // 2):
                        sq2 = (values[0, 2 * t2], values[0, 2 * t2 + 1])
                        terms[4 * t2], terms[4 * t2 + 2] = mul2(sq2, sq2)
                        k2 = (values[1, 2 * t2], values[1, 2 * t2 + 1])
                        terms[4 * t2 + 1], terms[4 * t2 + 3] = mul2(k2, k2)
                        o2 = (old_keys[2 * t2], old_keys[2 * t2 + 1])
                        terms[NV + T * T + 2 * t2], terms[NV + T * T + 2 * t2 + 1] = mul2(o2, o2)
                        p2 = (po[2 * t2], po[2 * t2 + 1])
                        terms[NV + T * T + T + 2 * t2], terms[NV + T * T + T + 2 * t2 + 1] = mul2(p2, p2)
                    if cutlass.const_expr(T % 2 == 1):
                        terms[2 * (T - 1)] = values[0, T - 1] * values[0, T - 1]
                        terms[2 * (T - 1) + 1] = values[1, T - 1] * values[1, T - 1]
                        terms[NV + T * T + T - 1] = old_keys[T - 1] * old_keys[T - 1]
                        terms[NV + T * T + T + T - 1] = po[T - 1] * po[T - 1]
                else:
                    for t in cutlass.range_constexpr(T):
                        terms[2 * t] = values[0, t] * values[0, t]
                        terms[2 * t + 1] = values[1, t] * values[1, t]
                        terms[NV + T * T + t] = old_keys[t] * old_keys[t]
                        terms[NV + T * T + T + t] = po[t] * po[t]  # the previous outputs
                if cutlass.const_expr(self.px2 & 16):  # KFP2X bit 16: weighted keys and products in pairs (s, s + 1), s even
                    for t in cutlass.range_constexpr(T):
                        wt = {}
                        for s2 in cutlass.range_constexpr((t + 1) // 2):
                            if cutlass.const_expr(2 * s2 + 1 < t):
                                wt[2 * s2], wt[2 * s2 + 1] = mul2((values[1, 2 * s2], values[1, 2 * s2 + 1]),
                                                                  (ratio[(t, 2 * s2)], ratio[(t, 2 * s2 + 1)]))
                                cc = mul2((wt[2 * s2], wt[2 * s2 + 1]), (values[1, t], values[1, t]))
                                ee = mul2((wt[2 * s2], wt[2 * s2 + 1]), (values[0, t], values[0, t]))
                                terms[NV + index[("c", t, 2 * s2)]], terms[NV + index[("c", t, 2 * s2 + 1)]] = cc
                                terms[NV + index[("e", t, 2 * s2)]], terms[NV + index[("e", t, 2 * s2 + 1)]] = ee
                            else:
                                wt[2 * s2] = mul_rn(values[1, 2 * s2], ratio[(t, 2 * s2)])
                                terms[NV + index[("c", t, 2 * s2)]] = mul_rn(wt[2 * s2], values[1, t])
                                terms[NV + index[("e", t, 2 * s2)]] = mul_rn(wt[2 * s2], values[0, t])
                        terms[NV + index[("e", t, t)]] = mul_rn(values[1, t], values[0, t])
                else:
                    for i in cutlass.range_constexpr(len(index)):
                        key = list(index)[i]
                        kind, t, s = key
                        weighted = values[1, s]
                        if cutlass.const_expr(s < t):
                            weighted = mul_rn(weighted, ratio[(t, s)])
                        other = values[1, t] if kind == "c" else values[0, t]
                        terms[NV + i] = mul_rn(weighted, other)
            if cutlass.const_expr(NS == SUMS):
                self.block_sums(terms, sums, c, SUMS)
            else:
                self.block_sums_rounds(terms, sums, c, NS)
            if cutlass.const_expr(self.trace):
                q3 = clock64()
            fence_async_shared()  # the window and records leave by bulk stores
            self.group_sync(g)  # the partial sums
            if cutlass.const_expr(self.trace):
                q4 = clock64()
            fq = [Float32(0) for _ in range(T)]
            fk = [Float32(0) for _ in range(T)]
            if cutlass.const_expr(self.uni):
                # wkda KFUNI v0.1 (ported from weizha Hecate overlay dh-9af1cc5973 (unpublished), flow.py, read 2026-12-04): lane l
                # computes value l of the 32 uniform factors from its one block-sum row (uni_row), the same ops as the per-thread
                # forms below and in finish / the fold (quad_sum = quad_sum2's adds; + 1e-6; s * 1/128 + eps as one FFMA = finish's
                # fma2 lane); the warp reads them by SHFL.IDX: fq / fk from lanes 2t / 2t + 1, the fold factors fr from 2T + t, the
                # previous item's RMSNorm factors pr from 3T + t.
                fr = [Float32(0) for _ in range(T)]
                ulane = c % 32
                s_l = self.quad_sum(sums[self.uni_row(ulane), None])
                a_l = s_l + 1.0e-6
                b_l = fma(s_l, Float32(1.0 / 128), Float32(args[15]))
                x_l = Float32(cutlass.select_(ulane >= 3 * T, b_l, a_l))
                r_l = reciprocal(sqrt_approx(x_l))
                z_l = rsqrt_ftz(a_l)
                for t in cutlass.range_constexpr(T):
                    fq[t] = cute.arch.shuffle_sync(r_l, 2 * t)
                    fk[t] = cute.arch.shuffle_sync(r_l, 2 * t + 1)
                    fr[t] = cute.arch.shuffle_sync(z_l, 2 * T + t)
                    pr[t] = cute.arch.shuffle_sync(r_l, 3 * T + t)
            else:
                for t in cutlass.range_constexpr(T):
                    if cutlass.const_expr(self.px2 & 32):  # KFP2X bit 32: paired quad sums, the q / k epsilon adds paired
                        eps = Float32(1.0e-6)
                        qn, kn = add2((self.quad_sum2(sums[self.kx_row("q", t), None]), self.quad_sum2(sums[self.kx_row("k", t), None])), (eps, eps))
                    else:
                        qn = self.quad_sum(sums[self.kx_row("q", t), None]) + 1.0e-6
                        kn = self.quad_sum(sums[self.kx_row("k", t), None]) + 1.0e-6
                    fq[t] = reciprocal(sqrt_approx(qn))
                    fk[t] = reciprocal(sqrt_approx(kn))
            # The scan vectors (swizzled: [chunk][e][h][lane][4], key c =
            # 4 (lane + 8 chunk) + e).
            NVP: cutlass.Constexpr = vectors(T)
            vec = [Float32(0) for _ in range(NVP)]  # the pad stays +0
            if cutlass.const_expr(self.px2 & 64):  # KFP2X bit 64: token pairs (t, t + 1)
                for t2 in cutlass.range_constexpr(T // 2):
                    a2 = mul2((values[0, 2 * t2], values[0, 2 * t2 + 1]), (fq[2 * t2], fq[2 * t2 + 1]))
                    vq2 = mul2(a2, (scale, scale))
                    k2 = mul2((values[1, 2 * t2], values[1, 2 * t2 + 1]), (fk[2 * t2], fk[2 * t2 + 1]))
                    c2 = (cumulative[2 * t2], cumulative[2 * t2 + 1])
                    vec[2 * t2], vec[2 * t2 + 1] = mul2(c2, k2)
                    vec[T + 2 * t2], vec[T + 2 * t2 + 1] = mul2(c2, vq2)
                if cutlass.const_expr(T % 2 == 1):
                    q_t = mul_rn(mul_rn(values[0, T - 1], fq[T - 1]), scale)
                    k_t = mul_rn(values[1, T - 1], fk[T - 1])
                    vec[T - 1] = mul_rn(cumulative[T - 1], k_t)
                    vec[2 * T - 1] = mul_rn(cumulative[T - 1], q_t)
            else:
                for t in cutlass.range_constexpr(T):
                    q_t = mul_rn(mul_rn(values[0, t], fq[t]), scale)
                    k_t = mul_rn(values[1, t], fk[t])
                    vec[t] = mul_rn(cumulative[t], k_t)
                    vec[T + t] = mul_rn(cumulative[t], q_t)
            if cutlass.const_expr(self.scan_tc):  # wkda KFTC v0.1: key c's vectors in A-fragment order (FP32)
                kt_c = 2 * (c >> 4) + ((c >> 1) & 1)
                tq_c = (c >> 2) & 3
                v_c = c & 1
                for gg in cutlass.range_constexpr(8):
                    fpos = (kt_c * 32 + 4 * gg + tq_c) * 4 + 2 * v_c
                    store_shared_f32x2(at(xv, blk, fpos), [vec[gg], vec[gg + 8]])
            else:
                chunk, lane_in, e = c // (4 * LANES), (c // 4) % LANES, c % 4
                for h in cutlass.range_constexpr(NVP // 4):
                    pos = (((chunk * 4 + e) * (NVP // 4) + h) * LANES + lane_in) * 4
                    store_shared_f32x4(at(xv, blk, pos), [vec[4 * h + i] for i in range(4)])
            if cutlass.const_expr(self.trace):
                q5 = clock64()
            # The couplings, normalized (thread i: coupling i; one select chain, no
            # per-lane branches).
            norm = Float32(0)
            if cutlass.const_expr(self.roll & 4):
                # Coupling c's (kind, t, s) decoded (token t's block starts at t^2: its
                # t key-key then t + 1 key-query couplings), its operands selected by
                # token: the same products as below, ~4x fewer instructions.
                tc = Int32(0)
                for u in cutlass.range_constexpr(1, T):
                    tc = tc + Int32(cutlass.select_(c >= u * u, Int32(1), Int32(0)))
                rc = c - tc * tc
                sc = rc
                if rc >= tc:  # a key-query coupling
                    sc = rc - tc
                fk_s, fk_t, fq_t = Float32(0), Float32(0), Float32(0)
                for t in cutlass.range_constexpr(T):
                    fk_s = Float32(cutlass.select_(sc == t, fk[t], fk_s))
                    fk_t = Float32(cutlass.select_(tc == t, fk[t], fk_t))
                    fq_t = Float32(cutlass.select_(tc == t, fq[t], fq_t))
                norm = mul_rn(fk_s, fk_t)
                if rc >= tc:
                    norm = mul_rn(fk_s, mul_rn(fq_t, scale))
            else:
                for i in cutlass.range_constexpr(len(index)):
                    key = list(index)[i]
                    kind, t, s = key
                    norm_i = mul_rn(fk[s], fk[t])
                    if cutlass.const_expr(kind == "e"):
                        norm_i = mul_rn(fk[s], mul_rn(fq[t], scale))
                    norm = Float32(cutlass.select_(c == i, norm_i, norm))
            kxr = NV + c
            if cutlass.const_expr(self.bkx):  # wkda KFXL v0.1: coupling c's row (tc, sc, rc: the ROLL bit-4 decode above)
                kxj = ((tc * (tc + 1)) >> 1) + sc
                kxr = kxj + (kxj & 48) + Int32(cutlass.select_(rc >= tc, Int32(16), Int32(0)))
            if c < len(index):
                if cutlass.const_expr(self.px2 & 32):  # KFP2X bit 32
                    ce_s[blk, c] = mul_rn(self.quad_sum2(sums[kxr, None]), norm)
                else:
                    ce_s[blk, c] = mul_rn(self.quad_sum(sums[kxr, None]), norm)
            # The commit's reverse token loop over this key: w_t = kn_t P_t (P_t:
            # the final_decay token t's update is scaled by) and D_n; tokens t >= n
            # are zeros.
            final_decay = Float32(1)
            if cutlass.const_expr(FOLD and (self.psel & 2)):
                # wkda KFPS bit 2: every token's norm (independent of the chain), then the reverse chain by select.
                ps_kn = []
                for t in cutlass.range_constexpr(T):
                    if cutlass.const_expr(self.uni):  # wkda KFUNI v0.1: the lane-computed fold factor
                        ps_kn.append(mul_rn(fr[t], old_keys[t]))
                    else:
                        if cutlass.const_expr(self.px2 & 32):  # KFP2X bit 32
                            ps_total = self.quad_sum2(sums[self.kx_row("o", t), None]) + 1.0e-6
                        else:
                            ps_total = self.quad_sum(sums[self.kx_row("o", t), None]) + 1.0e-6
                        ps_kn.append(mul_rn(rsqrt_ftz(ps_total), old_keys[t]))
                for i in cutlass.range_constexpr(T):
                    t = T - 1 - i
                    ps_on = t < pending
                    w_t = Float32(cutlass.select_(ps_on, mul_rn(ps_kn[t], final_decay), Float32(0)))
                    final_decay = Float32(cutlass.select_(ps_on, mul_rn(final_decay, old_decays[t]), final_decay))
                    fw_s[blk, t, c] = w_t
            else:
                for i in cutlass.range_constexpr(T):
                    t = T - 1 - i
                    w_t = Float32(0)
                    if cutlass.const_expr(FOLD):  # noqa: SIM102
                        if t < pending:
                            if cutlass.const_expr(self.uni):  # wkda KFUNI v0.1: the lane-computed fold factor
                                kn_t = mul_rn(fr[t], old_keys[t])
                            else:
                                if cutlass.const_expr(self.px2 & 32):  # KFP2X bit 32
                                    total = self.quad_sum2(sums[self.kx_row("o", t), None]) + 1.0e-6
                                else:
                                    total = self.quad_sum(sums[self.kx_row("o", t), None]) + 1.0e-6
                                kn_t = mul_rn(rsqrt_ftz(total), old_keys[t])
                            w_t = mul_rn(kn_t, final_decay)
                            final_decay = mul_rn(final_decay, old_decays[t])
                    fw_s[blk, t, c] = w_t
            fd_s[blk, c] = final_decay
            if cutlass.const_expr(self.trace):
                q6 = clock64()
                pt[0] = pt[0] + (q1 - q0)
                pt[1] = pt[1] + (q2 - q1)
                pt[2] = pt[2] + (q3 - q2)
                pt[3] = pt[3] + (q4 - q3)
                pt[4] = pt[4] + (q5 - q4)
                pt[5] = pt[5] + (q6 - q5)


def couplings(tokens):
    """Index of each token coupling: ("c", t, s) for s < t (key-key), ("e", t, s)
    for s <= t (key-query)."""
    index = {}
    for t in range(tokens):
        for s in range(t):
            index[("c", t, s)] = len(index)
        for s in range(t + 1):
            index[("e", t, s)] = len(index)
    return index
