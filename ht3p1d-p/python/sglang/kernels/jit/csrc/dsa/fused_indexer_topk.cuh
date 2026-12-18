// Fused DSA indexer scorer + threshold candidate filter (FSTK) for SM100-family GPUs.
//
// The scoring core is DeepGEMM's legacy contiguous-KV FP8 MQA logits kernel
// (sm100_mqa_logits: 32 heads x 128, 4 rows per block, 256-key splits, 3 Q / 5 KV stages, two
// 128-thread math warpgroups), reusing its UMMA instruction sequence and its epilogue
// arithmetic in the same order, so every score is bitwise the one DeepGEMM writes.
// What changes is around the score:
//   - q-blocks run in a caller-given order (longest KV span first, snake over CTAs), so one
//     launch covers the whole batch without a wave tail;
//   - kModeTau scores every sample_stride-th key and keeps each thread's largest samples in
//     registers; the row's threshold is the rank-th largest of those (no score store);
//   - kModeFilter never writes the [rows, num_kv] score matrix: a score >= tau[row] inside
//     the row's window is appended, as (score, window-relative column), to a per-warp
//     candidate sub-list; in layout 5 a sub-list about to overflow is compacted to a superset
//     of the warp's exact top-k, so no row overflows. The exact top-k is selected afterwards;
//     rows with fewer than k candidates are rescored on the device with tau = -inf.
//   - kModeLogits writes the scores exactly as DeepGEMM (used for the bitwise check).
//   - kModeNoEpi / kModeNoStore exist for calibration only: no TMEM reads at all, or the
//     full epilogue arithmetic without a store.

#pragma once

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>

#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cuda_runtime.h>

// FSTK_SERVING=1 builds only the layout and passes the prefill path runs.
#ifndef FSTK_SERVING
#define FSTK_SERVING 0
#endif
#ifndef FSTK_SERVING_LAYOUT
#define FSTK_SERVING_LAYOUT 5
#endif
// K31PF_FSTK_K64 (K3.1 prefill-k): dense K = 64 UMMAs in the score kernels (sm_107f instruction-descriptor K bit).
// 0 (default): his K = 32 loop unchanged. The Python word sets -DFSTK_K64=1 and gives the module its own name.
#ifndef FSTK_K64
#define FSTK_K64 0
#endif
// Unit plant only (K31PF_FSTK_K64 unit): the second K = 64 UMMA reads K offset 32 instead of 64 (must fail the unit).
#ifndef FSTK_K64_MUTANT
#define FSTK_K64_MUTANT 0
#endif
// K31PF_FSTK_K64 v2: the dense K = 64 descriptor bit (29) is valid for sm_107f or higher in the same family only (PTX ISA,
// tcgen05 instruction descriptor, target ISA note). The Python word builds the K64 module for sm_107f; a K64 device build
// for any lower target (his JIT default on cc 10.7 can be sm_100f) refuses to compile.
#if FSTK_K64 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1070)
#error "FSTK_K64: dense K = 64 UMMAs (instruction-descriptor bit 29) need an sm_107f target"
#endif
// K31PF_FSTK_MX (K3.1 prefill-k, PFKG259; DESIGN_FSTKMX_1130): MXFP4 index q / k in the layout-5 score kernel (the K31_IDXK4 page
// format: packed E2M1 rows + one int32 of 4 UE8M0 block scales a row). 0 (default): the FP8 path unchanged. 1: q [T, 32, 64] packed
// + q_sf [T, 32] int32, kv [N, 64] packed + kv_sf [N] int32; DeepGEMM 0.2.8's MX MMA-warp sequence (legacy sm100_mqa_logits.cuh
// l.296-352) and .kind::mxf4.block32 UMMAs; the per-key FP32 scale multiply is gone (the scales are in the UMMA, legacy l.575).
#ifndef FSTK_MX
#define FSTK_MX 0
#endif
// 0 (default; review R2 (a), 11-30): DeepGEMM's two K = 64 UMMAs with SF ids 0 / 2 (documented for sm_100f, the JIT's build
// target; bit-equal to DeepGEMM's MXFP4 logits; no slower than 1 at the power cap). 1: one dense K = 128 UMMA a 128-key block
// (instruction-descriptor K field = 2: bit 3 = 1, bit 31 = 0; PTX ISA 9.4 Table 53 documents that K bit for sm_107f only).
#ifndef FSTK_MX_K128
#define FSTK_MX_K128 0
#endif
// K31PF_FSTK_MXK128 (K3.1 prefill-k, PFKG267; kit/fspd3): the word sets FSTK_MX_K128 1 and builds the module for sm_107f (review
// R2 option (b)). Unit plants only (must fail the mxk1 unit): 1 = K field left at K = 64; 2 = each half takes the other half's SF KV
// TMEM columns; 3 = each half reads the other half's keys.
#ifndef FSTK_MXK128_MUTANT
#define FSTK_MXK128_MUTANT 0
#endif
static_assert(FSTK_MXK128_MUTANT == 0 or FSTK_MX_K128 != 0, "FSTK_MXK128_MUTANT needs FSTK_MX_K128");
// K31PF_FSTK_MDIET (K3.1 prefill-k, PFKG268; kit/fmd1, kit/fmd2): the MMA warp's K = 128 split loop takes its UMMA / UTCCP
// descriptors from per-CTA constants (the stage-0 descriptor plus stage / half / UTCCP-block deltas) instead of rebuilding them a
// split. Unit plants only (must fail the mdi1 unit): 1 = A-operand stage delta 0 (every split reads stage 0's keys); 2 = half delta 0
// (both halves read keys 0-127); 3 = UTCCP block delta 0 (both SF KV blocks copied from block 0).
#ifndef FSTK_MDIET
#define FSTK_MDIET 0
#endif
#ifndef FSTK_MDIET_MUTANT
#define FSTK_MDIET_MUTANT 0
#endif
static_assert(FSTK_MDIET == 0 or (FSTK_MX != 0 and FSTK_MX_K128 != 0), "FSTK_MDIET needs FSTK_MX and FSTK_MX_K128");
static_assert(FSTK_MDIET_MUTANT == 0 or FSTK_MDIET != 0, "FSTK_MDIET_MUTANT needs FSTK_MDIET");
// Unit plants only (must fail the fmx1 unit): 2 = the SF KV transpose reads the next lane's scale word; 3 = repair_prep skips the
// q scale copy.
#ifndef FSTK_MX_MUTANT
#define FSTK_MX_MUTANT 0
#endif
// Unit timing arm only: the FP8 kernel at 3 TMEM stages (separates the MX stage cut from the MX change).
#ifndef FSTK_FORCE_TMEM3
#define FSTK_FORCE_TMEM3 0
#endif
// K31PF_FSTK_BF16R (K3.1 prefill-k, PFKG261; FSTK_SOL_1130): with FSTK_MX, the layout-5 head reduction is DeepGEMM's BF16
// head-weight reduction (legacy sm100_mqa_logits.cuh, kIsReduceBF16 branch), op for op: weights rounded to BF16 (RN) once a
// q-block, ReLU + BF16 convert (cvt.rn.relu.bf16x2.f32), two bf16x2 FMA chains, __hadd2_rn, __hadd_rn. Scores are bit-equal to
// deep_gemm.fp8_fp4_mqa_logits with BF16 weights and BF16 logits (the precision vLLM runs). 0 (default): the FP32 reduction.
#ifndef FSTK_BF16R
#define FSTK_BF16R 0
#endif
// Unit plants only (must fail the fbr1 unit): 1 = the BF16 convert swaps its halves; 2 = weights rounded toward zero; 3 = one
// FMA chain instead of two.
#ifndef FSTK_BF16R_MUTANT
#define FSTK_BF16R_MUTANT 0
#endif
static_assert(FSTK_BF16R == 0 or FSTK_MX != 0, "FSTK_BF16R needs FSTK_MX");
#if FSTK_BF16R
#include <cuda_bf16.h>
#endif
// K31PF_FSTK_LSTORE (K3.1 prefill-k, PFKG262): a leaner survivor store in the layout-5 main pass (kModeFilter, append_plain):
// the warp's sub-list pointer once a q-block, the position by one add, one predicated st.global (inline PTX, so no divergent
// branch around the store) and the order-preserving key in two ops. Same keys at the same positions and the same counts as his
// path. 0 (default): his store path unchanged.
#ifndef FSTK_LSTORE
#define FSTK_LSTORE 0
#endif
// Unit plants only (must fail the fls1 unit): 1 = the key's sign mask inverted; 2 = the sub-list cap check dropped; 3 = the lane
// prefix counts the lane itself (positions off by one).
#ifndef FSTK_LSTORE_MUTANT
#define FSTK_LSTORE_MUTANT 0
#endif
static_assert(FSTK_LSTORE_MUTANT == 0 or FSTK_LSTORE != 0, "FSTK_LSTORE_MUTANT needs FSTK_LSTORE");
// K31PF_FSTK_SEL2T (K3.1 prefill-k, PFKG263): select2 stops its radix rounds once the bin that holds the k-th key has at most
// kSel2TieMax keys; it collects that bin's keys in shared memory and takes the k-th key by rank (keys are unique), so the
// rounds over the remaining score bits and the column bits do not run. Same set, same output order. 0 (default): his rounds.
#ifndef FSTK_SEL2T
#define FSTK_SEL2T 0
#endif
// Unit plants only (must fail the fst1 unit): 1 = rank target off by one; 2 = sub-list 3's bin keys left out of the collection;
// 3 = the rank counts smaller keys (the k-th smallest of the bin).
#ifndef FSTK_SEL2T_MUTANT
#define FSTK_SEL2T_MUTANT 0
#endif
static_assert(FSTK_SEL2T_MUTANT == 0 or FSTK_SEL2T != 0, "FSTK_SEL2T_MUTANT needs FSTK_SEL2T");
// K31PF_FSTK_SEL2H (K3.1 prefill-k, PFKG269): select2's radix rounds add each key under the prefix to the shared histogram with
// a plain per-lane atomicAdd (no __match_any_sync aggregation; cheaper on VR200, kit/sd2), and fix a digit on which every key
// of the row agrees (from the row's OR / AND) without a pass. Same histograms, same prefix: the same set in the same output
// order. Independent of K31PF_FSTK_SEL2T. 0 (default): his rounds.
#ifndef FSTK_SEL2H
#define FSTK_SEL2H 0
#endif
// Unit plants only (must fail the fsh1 unit): 1 = a key is counted in the next bin (bin + 1 mod 256); 2 = warp 3's keys are not
// counted; 3 = a skipped digit is fixed to the wrong value (digit ^ 1).
#ifndef FSTK_SEL2H_MUTANT
#define FSTK_SEL2H_MUTANT 0
#endif
static_assert(FSTK_SEL2H_MUTANT == 0 or FSTK_SEL2H != 0, "FSTK_SEL2H_MUTANT needs FSTK_SEL2H");
// K31PF_FSTK_SEL2F (K3.1 prefill-k, PFKG271; ported to the MR3 + W3 stack in PFKG283): in select2's SEL2T tie path, the
// tie-collection pass also counts each warp's keys strictly above the picked bin and records each tie's warp; after the exact pick,
// each taken tie adds 1 to its warp's count. These are the counts the separate count pass gives, so that pass and its barrier are
// skipped. Same set, same output order. Needs FSTK_SEL2T. 0 (default): the count pass.
#ifndef FSTK_SEL2F
#define FSTK_SEL2F 0
#endif
// Unit plants only (must fail the sf2 unit): 1 = the above count also takes the bin's keys (>=); 2 = every taken tie is credited to
// warp 0; 3 = warp 0's above count is dropped.
#ifndef FSTK_SEL2F_MUTANT
#define FSTK_SEL2F_MUTANT 0
#endif
static_assert(FSTK_SEL2F_MUTANT == 0 or FSTK_SEL2F != 0, "FSTK_SEL2F_MUTANT needs FSTK_SEL2F");
static_assert(FSTK_SEL2F == 0 or FSTK_SEL2T != 0, "FSTK_SEL2F needs FSTK_SEL2T");
// K31PF_FSTK_TAUNV (K3.1 prefill-k, PFKG283): the tau pass's keep step runs its insertion on every sample, with no warp vote
// (kit/tsp1 arm tNV: tau pass -3.3 % at H1). With v <= top[kTauKeep - 1] the insertion leaves top[] as it is, as it already does
// today for the lanes of a warp whose vote passed. Same tau. 0 (default): the voted insertion.
#ifndef FSTK_TAUNV
#define FSTK_TAUNV 0
#endif
// Unit plants only (must fail the sf2 unit): 1 = lane 0 of every warp never inserts; 2 = the window mask is dropped.
#ifndef FSTK_TAUNV_MUTANT
#define FSTK_TAUNV_MUTANT 0
#endif
static_assert(FSTK_TAUNV_MUTANT == 0 or FSTK_TAUNV != 0, "FSTK_TAUNV_MUTANT needs FSTK_TAUNV");
// K31PF_FSTK_SEL2W (K3.1 prefill-k, PFKG283): select2's SEL2T tie collection without the shared atomic: each warp appends its
// ties to its own list (a warp-uniform count, no lane-0 atomicAdd / shuffle a round); the rank step reads the 4 lists in warp order.
// Keys are unique, so the threshold, the set and the output order are unchanged. Needs FSTK_SEL2T. 0 (default): one shared list.
#ifndef FSTK_SEL2W
#define FSTK_SEL2W 0
#endif
// Unit plants only (must fail the sw1 unit): 1 = the lane prefix dropped; 2 = the rank skips warp 3's list; 3 = with SEL2F, every
// taken tie credited to warp 0.
#ifndef FSTK_SEL2W_MUTANT
#define FSTK_SEL2W_MUTANT 0
#endif
static_assert(FSTK_SEL2W_MUTANT == 0 or FSTK_SEL2W != 0, "FSTK_SEL2W_MUTANT needs FSTK_SEL2W");
static_assert(FSTK_SEL2W == 0 or FSTK_SEL2T != 0, "FSTK_SEL2W needs FSTK_SEL2T");
static_assert(FSTK_SEL2W == 0 or FSTK_SEL2T_MUTANT == 0, "FSTK_SEL2W replaces the rank code the SEL2T plants 1 / 3 edit");
// K31PF_FSTK_SEL2P (K3.1 prefill-k, PFKG283): select2 stages each key in shared memory as 32 bits (score bits 61..48 << 18 |
// index bits 17..0) and rebuilds it on read from the row's other bits, which are the same in every key of a row that fits. A row whose
// keys differ outside those bits reads its keys from global memory (CTA-uniform), counted in stats slot kStatSel2pGlobal. Static
// shared memory 37,376 -> 20,992 B a CTA, 8 CTAs an SM. Same keys, so the same outputs. 0 (default): 64-bit staging.
#ifndef FSTK_SEL2P
#define FSTK_SEL2P 0
#endif
// Unit plants only (must fail the sp1 unit): 1 = rebuild shift 47; 2 = the fit check's global switch dropped; 3 = the index field
// stored with 17 bits.
#ifndef FSTK_SEL2P_MUTANT
#define FSTK_SEL2P_MUTANT 0
#endif
static_assert(FSTK_SEL2P_MUTANT == 0 or FSTK_SEL2P != 0, "FSTK_SEL2P_MUTANT needs FSTK_SEL2P");
#if FSTK_SEL2P
#define FSTK_SEL2_MIN_BLOCKS 8
#else
#define FSTK_SEL2_MIN_BLOCKS 6
#endif
// K31PF_FSTK_TAUR4 (K3.1 prefill-k, PFKG270): the tau pass's end-of-q-block select finds the same tau (the largest ordered key T
// with at least rank kept keys >= T) in about 13 barrier rounds instead of 32: bounds from the round that counts the real keys,
// then radix-4 rounds (kit/td1: the bisection was 82.9 of the 310.8 us tau pass at S1). 0 (default): the bisection.
#ifndef FSTK_TAUR4
#define FSTK_TAUR4 0
#endif
// Unit plants only (must fail the tr4 unit): 1 = the middle threshold's count is read from the first field; 2 = the upper bound
// is the min instead of the max; 3 = a threshold needs rank + 1 keys (strict count).
#ifndef FSTK_TAUR4_MUTANT
#define FSTK_TAUR4_MUTANT 0
#endif
static_assert(FSTK_TAUR4_MUTANT == 0 or FSTK_TAUR4 != 0, "FSTK_TAUR4_MUTANT needs FSTK_TAUR4");
// K31PF_FSTK_TSPLIT v2 (K3.1 prefill-k, PFKG271): the tau pass sorts each thread's 8 kept keys (descending) and stores them, and runs
// no select (no named-barrier round); fstk_tau_select_kernel, launched next on the same stream, finds tau with R's bisection on the
// ordered key inside TAUR4's bounds, counting each sorted run in 4 compares (one warp a row), and writes tau_out. The same tau bit for
// bit (kit/ts1, kit/sv1: v1's tau stage 274.8 us vs 310.9 with TAUR4 at S1; v2's select 25.1 us vs v1's 37.8). 0 (default): the select
// inside the tau pass (TAUR4 or the bisection). Under the word TAUR4 has no effect.
#ifndef FSTK_TSPLIT
#define FSTK_TSPLIT 0
#endif
// Unit plants only (must fail the ts2 unit): 1 = the run search counts keys > mid (strict compare); 2 = the dump drops each thread's
// 8th (smallest, after the sort) kept key; 3 = the select reads the neighbour row's (row ^ 1) keys; 4 = the bisection's upper bound is
// the lower bound (hi = min_t run_t[j]).
#ifndef FSTK_TSPLIT_MUTANT
#define FSTK_TSPLIT_MUTANT 0
#endif
static_assert(FSTK_TSPLIT_MUTANT == 0 or FSTK_TSPLIT != 0, "FSTK_TSPLIT_MUTANT needs FSTK_TSPLIT");
// K31PF_FSTK_TLO v0.1 (K3.1 prefill-k, PFKG288.3; DESIGN_REPAIR2_1202 part 1, ladder form): with TSPLIT, fstk_tau_select_kernel also
// writes each row's repair ladder: t_j = the min over the row's 128 sorted runs of run[j] (j = 0..7), so at least 128 (j + 1) kept keys
// are >= t_j, and B = the number of kept keys whose float compares >= tau. repair_prep gives a listed row with c < topk filter survivors
// (no overflow) the highest t_j with c + 128 (j + 1) - B >= topk instead of -inf. Kept keys are scores of distinct in-window keys,
// bitwise the filter's (same q, k bytes and UMMA sequence), so at least 128 (j + 1) - B keys in [t_j, tau) join the c keys >= tau and the
// compacting filter keeps >= topk keys: exact with no second round, for NaN-free scores (the reference's own contract). Rows with no
// such t_j keep -inf. Runtime-gated: tlo == nullptr is the stock path, bit for bit.
#ifndef FSTK_TLO_MUTANT
#define FSTK_TLO_MUTANT 0
#endif
// Unit plants only (must fail the tlo unit): 1 = repair_prep ignores B (claims 128 (j + 1) new keys); 2 = t_j is the max over the runs
// (not the min); 3 = B counts keys >= lo for tau = +0.0 too (drops the -0.0 keys that compare equal); 4 = the ladder goes to row ^ 1.
static_assert(FSTK_TLO_MUTANT == 0 or FSTK_TSPLIT != 0, "FSTK_TLO_MUTANT needs FSTK_TSPLIT");
// K31PF_FSTK_RSPLIT v0.1 (K3.1 prefill-k, PFKG288.7; DESIGN_RSPLIT_1203): the device repair splits each listed row's window into S
// segments (S = the largest multiple of 4 <= min(64, rows / n), else 1), so a q-block of the compacting filter holds 4 segments of ONE
// row (union = 4 segments, no foreign window) and a long window is S / 4 CTAs instead of one. fstk_repair_prep2_kernel writes the
// compact rows (segment j of list entry i is compact row i S + j), their own regions as out rows and the row's window start as the key
// column base (rmap), so every segment's keys carry the row's own columns; the repair select merges the 4 S sub-lists of a list entry
// (parallel count scan, binary-search gather). Each sub-list keeps a superset of its top-k, so the row's top-k is in the union: exact.
// The regions 0 .. n S - 1 are free once the main select has consumed them (stream order). Compile-time: 0 = today's repair.
#ifndef FSTK_RSPLIT
#define FSTK_RSPLIT 0
#endif
#ifndef FSTK_RSPLIT_MUTANT
#define FSTK_RSPLIT_MUTANT 0
#endif
// Unit plants only (must fail unit rsp1): 1 = key column from the segment start; 2 = each segment ends one key short; 3 = the merge reads
// S - 1 regions; 4 = S = 6 (not a multiple of 4) whenever S >= 8; 5 (v0.2) = pass C drops the in-bin keys at odd positions.
static_assert(FSTK_RSPLIT_MUTANT == 0 or FSTK_RSPLIT != 0, "FSTK_RSPLIT_MUTANT needs FSTK_RSPLIT");
#if FSTK_RSPLIT
// K31PF_FSTK_RSPLIT v0.2 merge (PFKG288.8): a repair-select row over the smem budget runs pass A (k_or / k_and), pass B (a
// 2^FSTK_RSPLIT_B0-bin histogram of the top differing bits) and pass C (keys above the chosen bin -> out, keys in it -> smem), then the
// remaining radix steps from smem; a bin over the budget takes the v0.1 global loop. FSTK_RSPLIT_FB = 1 (test build only) always takes it.
#ifndef FSTK_RSPLIT_B0
#define FSTK_RSPLIT_B0 12
#endif
#ifndef FSTK_RSPLIT_FB
#define FSTK_RSPLIT_FB 0
#endif
static_assert(FSTK_RSPLIT_B0 >= 8 and FSTK_RSPLIT_B0 <= 12, "FSTK_RSPLIT_B0: 8..12 bits");
#endif
// K31PF_FSTK_SFW (K3.1 prefill-k, PFKG264; kit/fspd1): MX layout-5 score pipeline. (a) The per-split SF KV warp transpose runs
// on the idle specialized warp 3, which arrives (every lane, after its proxy fence) on a per-stage mbarrier the MMA warp waits before
// the SF KV UTCCP; (b) the KV stage is released by the MMA warp's tcgen05.commit after the split's UTCCP + UMMAs (DeepGEMM legacy
// l.166 form), so the math warps no longer wait full_kv or arrive on empty_kv. Same scores bitwise. 0 (default): his pipeline.
#ifndef FSTK_SFW
#define FSTK_SFW 0
#endif
// LOO probes only: bit 1 = part (a), bit 2 = part (b); the word builds 3.
#ifndef FSTK_SFW_PARTS
#define FSTK_SFW_PARTS 3
#endif
// Unit plants only (must fail the sfw1 unit): 1 = the KV commit release issued before the split's UTCCP + UMMAs; 2 = the MMA warp
// skips the sfw_ready wait; 3 = the transposer takes the next lane's words.
#ifndef FSTK_SFW_MUTANT
#define FSTK_SFW_MUTANT 0
#endif
static_assert(FSTK_SFW_MUTANT == 0 or FSTK_SFW != 0, "FSTK_SFW_MUTANT needs FSTK_SFW");
static_assert(FSTK_SFW == 0 or FSTK_MX != 0, "FSTK_SFW: MX score kernel only");
// K31PF_FSTK_RING3 (K3.1 prefill-k, PFKG266; kit/fspd2): the MX layout-5 math warps run their split loop in blocks of 3 splits.
// A split is two 128-key halves, one TMEM accumulator stage each; with 3 stages a block (6 halves) turns the ring twice and ends at
// the (stage, phase) it began with, so the 3 stages' indices, TMEM columns and wait parities are fixed for the q-block and the
// per-half ring arithmetic leaves the loop. The num_kv_splits % 3 left-over splits run first on the existing loop. Same waits,
// arrives, TMEM loads and appends in the same order: same scores bitwise. Needs FSTK_SFW part (b). 0 (default): his loop.
#ifndef FSTK_RING3
#define FSTK_RING3 0
#endif
// Unit plants only (must fail the ring1 unit): 1 = the second ring turn waits with the first turn's parity (stale TMEM read when
// the ring's UMMAs lag); 2 = stage 1's TMEM column taken from stage 0 (the wrong accumulator); 3 = the blocks' key offsets ignore the
// left-over splits run before them.
#ifndef FSTK_RING3_MUTANT
#define FSTK_RING3_MUTANT 0
#endif
// Unit only: the MMA warp spins this many clocks before each half's UMMAs (an MMA-bound ring: every math wait really waits).
#ifndef FSTK_RING3_DELAY
#define FSTK_RING3_DELAY 0
#endif
static_assert(FSTK_RING3_MUTANT == 0 or FSTK_RING3 != 0, "FSTK_RING3_MUTANT needs FSTK_RING3");
static_assert(FSTK_RING3 == 0 or (FSTK_SFW != 0 and (FSTK_SFW_PARTS & 2) != 0), "FSTK_RING3: needs FSTK_SFW part (b)");
// K31PF_FSTK_MR3 (K3.1 prefill-k, PFKG283; kit/ot1 arm OTB): the MDIET MMA warp runs its split loop in blocks of 3 splits. A split
// is two UMMAs, one TMEM accumulator stage each; with 3 stages a block (6 UMMAs) turns the ring twice and ends at the (stage, phase)
// it began with, so the 3 positions' stages, TMEM columns and empty-TMEM wait parities are fixed for the q-block and the per-UMMA
// ring arithmetic leaves the MMA warp's wait-to-UMMA chain; each split's UMMA operands are computed before its first wait. The
// num_kv_splits % 3 left-over splits run first. Same waits, UTCCPs, UMMAs and commits in the same order on the same barriers with
// the same parities: same scores bitwise. Needs FSTK_MDIET. 0 (default): the MDIET loop.
#ifndef FSTK_MR3
#define FSTK_MR3 0
#endif
// Unit plants only (must fail the mr3 unit): 1 = the second ring turn waits with the first turn's parity (the UMMA overwrites an
// accumulator the math warps have not read, or the warp hangs); 2 = position 1's TMEM column taken from position 0 (the wrong
// accumulator); 3 = the blocks' ring copy taken before the left-over splits (stages / parities off by the left-over UMMAs).
#ifndef FSTK_MR3_MUTANT
#define FSTK_MR3_MUTANT 0
#endif
// Unit only: the math warps spin this many clocks before each full-TMEM wait (a slow math side: the MMA warp runs ahead and its
// empty-TMEM waits really wait).
#ifndef FSTK_MR3_DELAY
#define FSTK_MR3_DELAY 0
#endif
static_assert(FSTK_MR3 == 0 or FSTK_MDIET != 0, "FSTK_MR3 needs FSTK_MDIET");
static_assert(FSTK_MR3_MUTANT == 0 or FSTK_MR3 != 0, "FSTK_MR3_MUTANT needs FSTK_MR3");
static_assert(FSTK_MR3_DELAY == 0 or FSTK_MR3 != 0, "FSTK_MR3_DELAY needs FSTK_MR3");
// K31PF_FSTK_MCV (K3.1 prefill-k, PFKG283.23; kit/mcv1, DESIGN_MCV_1202.md): the MR3 split loops (left-over and blocks) run converged
// on the whole MMA warp: every lane computes the ring state and descriptors and waits full KV / SFW (a) / empty TMEM; each UTCCP, UMMA
// and tcgen05.commit is issued under its own cute::elect_one_sync() (the CUTLASS SM100 atom form). The same lane (lane 0 of the
// converged warp) issues the same tcgen05 ops in the same order on the same barriers with the same parities: same scores bitwise.
// ptxas then keeps the loop state in uniform registers (mcv1: R2UR 92-120 -> 20-48 a filter kernel). Needs FSTK_MR3. 0 (default):
// the MR3 loops as before.
#ifndef FSTK_MCV
#define FSTK_MCV 0
#endif
// Unit plant only (must fail the mcv unit): 1 = the full-TMEM commit issued by every lane of the converged warp (31 extra arrives on
// the count-1 full-TMEM barrier: the math warps may read an accumulator before its UMMA completes, or the ring loses step).
#ifndef FSTK_MCV_MUTANT
#define FSTK_MCV_MUTANT 0
#endif
#ifndef FSTK_LDP
#define FSTK_LDP 0
#endif
#ifndef FSTK_LDP_MUTANT
#define FSTK_LDP_MUTANT 0
#endif
#ifndef FSTK_LDPL
#define FSTK_LDPL 0
#endif
#ifndef FSTK_LDPL_CHECK
#define FSTK_LDPL_CHECK 0
#endif
#ifndef FSTK_LDPL_MUTANT
#define FSTK_LDPL_MUTANT 0
#endif
#if FSTK_LDPL && !FSTK_LDP
#error "K31PF_FSTK_LDPL: LDP-LEAN specializes the FSTK_LDP loop (needs FSTK_LDP)"
#endif
#if (FSTK_LDPL_CHECK || FSTK_LDPL_MUTANT) && !FSTK_LDPL
#error "K31PF_FSTK_LDPL: the check / plant builds need FSTK_LDPL"
#endif
static_assert(FSTK_MCV == 0 or FSTK_MR3 != 0, "FSTK_MCV needs FSTK_MR3");
static_assert(FSTK_MCV_MUTANT == 0 or FSTK_MCV != 0, "FSTK_MCV_MUTANT needs FSTK_MCV");
// K31PF_FSTK_W3 (K3.1 prefill-k, PFKG283; kit/w2 arm W3): one barrier a split on the MMA warp, DeepGEMM's form (main 09e7d8e7,
// sm100_fp8_fp4_gemm_1d1d.cuh l.170-173 / 259-294 / 364-366 / 477-494). The SF KV TMA goes first, on the SFW (a) barrier (count 1,
// its own expect_tx); the transposer waits it, transposes, proxy-fences and arrives on full_kv, which counts 1 + 32 (the producer's
// KV arrive_and_expect_tx + every transposer lane); the MMA warp waits full_kv only, then tcgen05_after_thread_sync, then its UTCCPs
// and UMMAs. Same UTCCPs, UMMAs, commits, issuer and order: same scores bitwise. Needs FSTK_SFW parts (a) + (b) and FSTK_MDIET.
// 0 (default): the two-barrier form.
#ifndef FSTK_W3
#define FSTK_W3 0
#endif
// Unit plants only (must fail the w3 unit): 1 = the transposer arrives on full_kv before its transpose, then spins (the UTCCP reads
// untransposed SF words); 2 = only lane 0 of the transposer arrives (full_kv never completes: hang); 3 = the SF KV TMA completes on
// full_kv while the SFW barrier gets a plain arrive (the transposer may read the SF words before they land).
#ifndef FSTK_W3_MUTANT
#define FSTK_W3_MUTANT 0
#endif
// Unit only: the transposer spins this many clocks before each transpose (a slow transposer: the MMA warp's full_kv waits wait on
// the transposer's releases, not on the KV bytes).
#ifndef FSTK_W3_DELAY
#define FSTK_W3_DELAY 0
#endif
static_assert(FSTK_W3 == 0 or (FSTK_SFW != 0 and (FSTK_SFW_PARTS & 3) == 3 and FSTK_MDIET != 0),
              "FSTK_W3 needs FSTK_SFW parts (a) + (b) and FSTK_MDIET");
static_assert(FSTK_W3_MUTANT == 0 or FSTK_W3 != 0, "FSTK_W3_MUTANT needs FSTK_W3");
static_assert(FSTK_W3_DELAY == 0 or FSTK_W3 != 0, "FSTK_W3_DELAY needs FSTK_W3");

// DeepGEMM >= 0.2.8 keeps the original MQA logits kernel and its layout under legacy/.
#if FSTK_DG_LEGACY
#include <deep_gemm/legacy/impls/sm100_mqa_logits.cuh>
namespace fstk_dg_layout = deep_gemm::legacy::layout;
#else
#include <deep_gemm/impls/sm100_mqa_logits.cuh>
namespace fstk_dg_layout = deep_gemm::layout;
#endif

#include <algorithm>
#include <type_traits>
#include <cstdint>

// Top-level namespace: sglang::device / sglang::host must not shadow DeepGEMM names.
namespace fstk {

using namespace deep_gemm;

constexpr uint32_t kNumHeads = 32;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kNumQStages = 3;
constexpr uint32_t kNumSpecializedThreads = 128;
// Candidate sub-lists per row (one per math warp that can see the row) in layouts 0-4.
constexpr uint32_t kNumMathWarps = 8;
// Layout 5: a row is seen by the 4 warps of one warpgroup.
constexpr uint32_t kNumSubLists5 = 4;
// kModeTau: samples kept per thread (128 threads per row).
constexpr uint32_t kTauKeep = 8;
// kModeTau: hardware barriers kTauBarrierBase + warpgroup. 0 is __syncthreads, 1-7 are CUTLASS's
// reserved ids, and NamedBarrier(n, 0) at the end of the math warps is hardware barrier 8.
constexpr uint32_t kTauBarrierBase = 12;

enum Mode : int {
  kModeLogits = 0,
  kModeNoEpi = 1,
  kModeNoStore = 2,
  kModeFilter = 3,
  // Layout 5 only: per-row threshold from sample scores (no score store).
  kModeTau = 4,
  // Layout 5 only: kModeFilter whose sub-lists compact instead of overflowing (the repair pass).
  kModeFilterCompact = 5,
};

// Device counters of the fused path (uint64, read asynchronously by the host).
enum Stat : int {
  kStatCalls = 0,        // repair-prep launches (one per fused call)
  kStatRepairRows = 1,   // rows whose threshold was above their k-th score, rescored on the device
  kStatMaxRepair = 2,    // most such rows in one call
  kStatCompactions = 3,  // candidate sub-list compactions in the filter pass
  kStatUnrepaired = 4,   // rows the repair select could not settle (must stay 0)
  kStatRepairCalls = 5,  // calls with at least one row repaired
  kStatSel2pGlobal = 6,  // K31PF_FSTK_SEL2P: select2 rows whose keys did not fit the 32-bit staging (read from global)
  kStatTloRows = 7,      // K31PF_FSTK_TLO: listed rows repaired from a ladder threshold instead of -inf
  kNumStats = 8,
};

struct ScoreParams {
  uint32_t num_q_tokens;
  uint32_t num_kv_tokens;
  uint32_t logits_stride;
  uint32_t num_q_blocks;
  const uint32_t* ks;
  const uint32_t* ke;
  const int32_t* order;  // [num_q_blocks] q-block visit order; nullptr: identity
  float* logits;         // kModeLogits
  const float* tau;      // kModeFilter: per-row threshold
  // kModeFilter: [num_q_tokens, sub-lists, cand_sub_cap] select keys,
  // (ordered score << 32) | ~window column; one sub-list per math warp that sees the row.
  uint64_t* cand_key;
  // kModeFilter: [num_q_tokens, sub-lists], zeroed by the caller; may exceed the cap in
  // layouts 0-4, never in layout 5 (it compacts).
  int32_t* cand_count;
  uint32_t cand_sub_cap;
  float* sink;  // kModeNoStore
  // Layout 5 filter: a sub-list about to overflow keeps a superset of its top-k (k = topk).
  uint32_t topk;
  unsigned long long* stats;  // optional [kNumStats]
  // Repair pass: rows are compact (row i holds row_map[i]'s query); only rows < *num_rows_dev
  // exist, so the pass is empty when it is 0.
  const int32_t* row_map;
  const int32_t* num_rows_dev;
  // kModeTau: tau_out[row] = the rank-th largest sample score kept by the row's threads (a lower
  // bound of the rank-th largest sample); +inf when lengths[row] <= topk, -inf when
  // lengths[row] <= keep_all or the row has fewer samples.
  float* tau_out;
  const int32_t* lengths;
  uint32_t rank;
  uint32_t keep_all;
  // Windows are [ceil(ks / ks_div), ceil(ke / ks_div)) (the sample pass: ks_div = sample stride).
  uint32_t ks_div;
};

// Score layouts. All three issue the same UMMA (kind::f8f6f4, M128, K32 x 4, A = 128 keys,
// B = rows x 32 heads) per element, so every score is bitwise DeepGEMM's; they differ in how
// many rows share a KV tile and how the two math warpgroups split the TMEM accumulators.
//   0: DeepGEMM's (4 rows, N 128, 256-key splits, warpgroup g takes key half g, 3 stages).
//   1: row split (4 rows, N 128, 256-key splits, warpgroup g takes rows 2g, 2g+1 of both halves).
//   2: wide (8 rows, N 256, 128-key splits, warpgroup g takes rows 4g..4g+3): 48 instead of
//      64 SMEM operand bytes per (row, key), the bound of the narrow layouts.
//   3, 4: layouts 0, 2 with two rows' accumulators loaded per TMEM wait (64 registers).
//   5: four math warpgroups, warpgroup g takes row g of both 128-key halves (4 rows, N 128,
//      256-key splits, 4 stages read by all): 32 weight registers per thread, so 4 math
//      warps per SM sub-partition hide the TMEM load latency.
template <int kLayout>
struct LayoutTraits {
  static constexpr int kBase = kLayout == 3 ? 0 : (kLayout == 4 ? 2 : kLayout);
  static constexpr bool kPairLoads = kLayout == 3 or kLayout == 4;
  static constexpr uint32_t kBlockQ = kBase == 2 ? 8 : 4;
  static constexpr uint32_t kSplitKV = kBase == 2 ? 128 : 256;
  static constexpr uint32_t kNumTmemStages = kBase == 0 ? 3 : (kBase == 2 ? 2 : 4);
  static constexpr uint32_t kNumKVStages = kBase == 2 ? 6 : 5;
  // Every math warpgroup reads every accumulator stage (layouts 1, 2, 5) or one each (layout 0).
  static constexpr bool kSharedStage = kBase != 0;
  static constexpr uint32_t kUmmaN = kBlockQ * kNumHeads;
  static constexpr uint32_t kNumMathWG = kBase == 5 ? 4 : 2;
  static constexpr uint32_t kNumMathThreads = kNumMathWG * 128;
  static constexpr uint32_t kNumThreads = kNumSpecializedThreads + kNumMathThreads;
  // The CTA's 64K registers: specialized warps keep 56, math warps get the rest (multiples of 8).
  static constexpr uint32_t kNumMathRegisters = kNumMathWG == 2 ? 224 : 104;
};

// FSTK_MX: TMEM accumulator stages (layout 5 has 4 x N 128 = 512 columns; the MX scale columns need 12 more, and 512 is the
// largest non-exclusive allocation, so MX runs 3 stages) and the q / k element type, shared by the kernel and the host.
template <int kLayout>
constexpr uint32_t fstk_tmem_stages() {
  return ((FSTK_MX or FSTK_FORCE_TMEM3) and LayoutTraits<kLayout>::kNumTmemStages > 3) ? 3
                                                                                    : LayoutTraits<kLayout>::kNumTmemStages;
}
using fstk_qk_t = cute::conditional_t<FSTK_MX != 0, cutlass::float_e2m1_t, cutlass::float_e4m3_t>;

// DeepGEMM 0.2.8 legacy sm100_mqa_logits.cuh l.298-305 (utccp_required_smem_warp_transpose), the whole warp: 128 scale words into
// the layout UTCCP 4x32dp128bit reads. kRotate: unit plant 2 only (each lane takes the next lane's words).
template <bool kRotate>
__device__ __forceinline__ void fstk_utccp_transpose(uint32_t* smem_ptr, const uint32_t lane_idx) {
  uint32_t values[4];
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) values[i] = ptx::ld_shared(smem_ptr + i * 32 + (kRotate ? (lane_idx + 1) % 32 : lane_idx));
  __syncwarp();
  ptx::st_shared(smem_ptr + lane_idx * 4, values[0], values[1], values[2], values[3]);
}

#if FSTK_MDIET
// K31PF_FSTK_MDIET: a descriptor of the same type as d with its 64 bits set to v.
template <typename D>
__device__ __forceinline__ D fstk_desc_with(D d, const uint64_t v) {
  static_assert(sizeof(D) == 8, "fstk_desc_with: 64-bit descriptor");
  __builtin_memcpy(&d, &v, 8);
  return d;
}
#endif

// Snake round-robin over the caller's order: round r gives CTA b the entry
// r*G + b (even r) or r*G + G-1-b (odd r); each round is a bijection, so every
// q-block is visited exactly once.
template <uint32_t kBlockQ, uint32_t kSplitKV>
struct OrderedScheduler {
  const ScoreParams& p;
  uint32_t round = 0;
  uint32_t num_q_blocks;

  CUTLASS_DEVICE explicit OrderedScheduler(const ScoreParams& params) : p(params), num_q_blocks(params.num_q_blocks) {
    if (p.num_rows_dev != nullptr) {
      const uint32_t n = static_cast<uint32_t>(max(*p.num_rows_dev, 0));
      num_q_blocks = cute::min(num_q_blocks, (n + kBlockQ - 1) / kBlockQ);
    }
  }

  template <bool kLoadSeqBounds = false>
  CUTLASS_DEVICE bool next_q_block(
      uint32_t& q_block_idx,
      uint32_t& kv_token_base,
      uint32_t& num_kv_splits,
      uint32_t* seq_k_start = nullptr,
      uint32_t* seq_k_end = nullptr) {
    const uint32_t grid = gridDim.x;
    while (true) {
      const uint32_t base = round * grid;
      if (base >= num_q_blocks) return false;
      const uint32_t pos = (round & 1) ? base + grid - 1 - blockIdx.x : base + blockIdx.x;
      ++round;
      if (pos >= num_q_blocks) continue;
      q_block_idx = p.order == nullptr ? pos : static_cast<uint32_t>(__ldg(p.order + pos));
      uint32_t start = cute::numeric_limits<uint32_t>::max();
      uint32_t end = cute::numeric_limits<uint32_t>::min();
#pragma unroll
      for (uint32_t t = 0; t < kBlockQ; ++t) {
        const auto row = cute::min(q_block_idx * kBlockQ + t, p.num_q_tokens - 1);
        const auto k_start = cute::min((__ldg(p.ks + row) + p.ks_div - 1) / p.ks_div, p.num_kv_tokens);
        const auto k_end = cute::min((__ldg(p.ke + row) + p.ks_div - 1) / p.ks_div, p.num_kv_tokens);
        if constexpr (kLoadSeqBounds) {
          seq_k_start[t] = k_start;
          seq_k_end[t] = k_end;
        }
        start = cute::min(start, k_start);
        end = cute::max(end, k_end);
      }
      kv_token_base = start / 4 * 4;
      num_kv_splits = math::ceil_div(end - kv_token_base, kSplitKV);
      return true;
    }
  }
};

// Order-preserving float -> uint32 (larger key = larger score).
CUTLASS_DEVICE uint32_t ordered_key(float x) {
  const uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Inverse of ordered_key.
CUTLASS_DEVICE float ordered_key_to_float(uint32_t k) {
  return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}

// Ascending sort of one 64-bit value per lane across the warp (bitonic).
CUTLASS_DEVICE uint64_t warp_sort_asc(uint64_t v, uint32_t lane) {
#pragma unroll
  for (uint32_t k = 2; k <= 32; k <<= 1) {
#pragma unroll
    for (uint32_t j = k >> 1; j > 0; j >>= 1) {
      const uint64_t o = __shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(v), j);
      const bool keep_min = ((lane & j) == 0) == ((lane & k) == 0);
      v = keep_min ? (v < o ? v : o) : (v < o ? o : v);
    }
  }
  return v;
}

// Loads per lane kept in flight by the compaction passes (the sub-list sits in L2).
constexpr uint32_t kCompactBatch = 16;

// Keys of the first n entries of a warp's sub-list that are >= thr.
CUTLASS_DEVICE uint32_t warp_count_ge(const uint64_t* list, uint32_t n, uint64_t thr, uint32_t lane) {
  const auto* src = reinterpret_cast<const unsigned long long*>(list);
  uint32_t c = 0;
#pragma unroll 1
  for (uint32_t base = 0; base < n; base += 32 * kCompactBatch) {
    uint64_t k[kCompactBatch];
#pragma unroll
    for (uint32_t b = 0; b < kCompactBatch; ++b) {
      const uint32_t t = base + b * 32 + lane;
      k[b] = t < n ? __ldcg(src + t) : 0ull;
    }
#pragma unroll
    for (uint32_t b = 0; b < kCompactBatch; ++b) c += base + b * 32 + lane < n and k[b] >= thr;
  }
  return __reduce_add_sync(0xffffffffu, c);
}

struct Compacted {
  uint64_t thr;
  uint32_t n;
};

// Called by a whole warp whose sub-list (n distinct keys) is about to overflow: picks thr with
// topk <= count(key >= thr) <= keep_max and drops every key below it. Every key of the warp's
// top-k is >= the k-th largest stored key >= thr, so the kept set still holds the warp's top-k,
// and a later key can enter the warp's top-k only if it is >= thr.
// Probes start at a 32-key sample's quantiles, then bisect on the key value: count(>= x) drops
// by at most 1 per unit of x (keys are distinct), so a valid thr exists between the bounds.
__device__ __noinline__ Compacted
fstk_compact(uint64_t* list, uint32_t n, uint32_t topk, uint32_t keep_max, unsigned long long* stats) {
  const uint32_t lane = threadIdx.x % 32;
  __syncwarp();
  const auto* src = reinterpret_cast<const unsigned long long*>(list);
  const uint64_t sample = warp_sort_asc(__ldcg(src + ((2 * lane + 1) * n) / 64), lane);
  const uint32_t target = (topk + keep_max) / 2;
  // count(>= the i-th smallest sample) ~ (32 - i) / 32 * n
  int i = 32 - static_cast<int>((static_cast<uint64_t>(target) * 32 + n / 2) / n);
  uint64_t lo = 0, hi = ~0ull;  // count(>= lo) > keep_max, count(>= hi) < topk
  uint64_t thr = 0;
#pragma unroll 1
  for (uint32_t iter = 0; iter < 72; ++iter) {
    uint64_t cand = __shfl_sync(0xffffffffu, static_cast<unsigned long long>(sample), cute::max(0, cute::min(31, i)));
    if (iter >= 4 or not(cand > lo and cand < hi)) cand = lo + (hi - lo) / 2;
    const uint32_t c = warp_count_ge(list, n, cand, lane);
    if (c > keep_max) {
      lo = cand;
      i += 2;
    } else if (c < topk) {
      hi = cand;
      i -= 2;
    } else {
      thr = cand;
      break;
    }
  }
  // In place: a batch's keys are all loaded before any is stored, and a store never passes the
  // batch being read (out <= the batch's first index + 32 * its round).
  uint32_t out = 0;
#pragma unroll 1
  for (uint32_t base = 0; base < n; base += 32 * kCompactBatch) {
    uint64_t k[kCompactBatch];
#pragma unroll
    for (uint32_t b = 0; b < kCompactBatch; ++b) {
      const uint32_t t = base + b * 32 + lane;
      k[b] = t < n ? __ldcg(src + t) : 0ull;
    }
#pragma unroll
    for (uint32_t b = 0; b < kCompactBatch; ++b) {
      const bool keep = base + b * 32 + lane < n and k[b] >= thr;
      const uint32_t m = __ballot_sync(0xffffffffu, keep);
      if (keep) list[out + __popc(m & ((1u << lane) - 1u))] = k[b];
      out += __popc(m);
    }
  }
  __syncwarp();
  if (stats != nullptr and lane == 0) atomicAdd(stats + kStatCompactions, 1ull);
  return {thr, out};
}

// The FP32 head reduction of one (row, key), operation for operation DeepGEMM's
// (bitwise contract): pairs of heads, 2*relu as a + |a|, two f32x2 FMA chains.
// kAluHeads: heads [0, kAluHeads) take relu as max(a, 0) on the ALU pipe against weights
// stored doubled (fma(max(a,0), 2w, s) == fma(a+|a|, w, s) bit for bit: same exact product,
// one rounding); the rest keep a + |a| on the FMA pipe. Balances the two pipes.
template <uint32_t kAluHeads = 0>
CUTLASS_DEVICE float dg_reduce(const float* accum, const float* w) {
  static_assert(kAluHeads % 4 == 0 and kAluHeads <= kNumHeads);
  auto sum_0 = make_float2(0, 0);
  auto sum_1 = make_float2(0, 0);
  const auto transform = [&](const uint32_t& j, const float2& sum) {
    auto b = make_float2(w[j], w[j + 1]);
    if (j < kAluHeads) {
      return __ffma2_rn(make_float2(fmaxf(accum[j], 0.0f), fmaxf(accum[j + 1], 0.0f)), b, sum);
    }
    auto a_0 = make_float2(accum[j], accum[j + 1]);
    auto a_1 = make_float2(fabsf(accum[j]), fabsf(accum[j + 1]));
    return __ffma2_rn(__fadd2_rn(a_0, a_1), b, sum);
  };
#pragma unroll
  for (uint32_t j = 0; j < kNumHeads; j += 4) {
    sum_0 = transform(j, sum_0);
    sum_1 = transform(j + 2, sum_1);
  }
  auto sum = __fadd2_rn(sum_0, sum_1);
  return (sum.x + sum.y) / 2;
}

#if FSTK_BF16R
// K31PF_FSTK_BF16R: DeepGEMM's BF16 head-weight reduction (legacy sm100_mqa_logits.cuh, kIsReduceBF16 branch), op for op.
CUTLASS_DEVICE nv_bfloat162 fstk_cvt_relu_bf16x2(const float lo, const float hi) {
  uint32_t r;  // PTX cvt: the first source goes to the upper half, the second to the lower half; .x (low) = lo
#if FSTK_BF16R_MUTANT == 1
  asm("cvt.rn.relu.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(lo), "f"(hi));
#else
  asm("cvt.rn.relu.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
#endif
  return *reinterpret_cast<nv_bfloat162*>(&r);
}
CUTLASS_DEVICE float dg_reduce_bf16(const float* accum, const nv_bfloat162* w2) {
  auto sum_0 = __floats2bfloat162_rn(0.0f, 0.0f);
  auto sum_1 = __floats2bfloat162_rn(0.0f, 0.0f);
  const auto transform = [&](const uint32_t& j, const nv_bfloat162& sum) {
    const auto a = fstk_cvt_relu_bf16x2(accum[j], accum[j + 1]);
    return __hfma2(a, w2[j / 2], sum);
  };
#pragma unroll
  for (uint32_t j = 0; j < kNumHeads; j += 4) {
    sum_0 = transform(j, sum_0);
#if FSTK_BF16R_MUTANT == 3
    sum_0 = transform(j + 2, sum_0);
#else
    sum_1 = transform(j + 2, sum_1);
#endif
  }
  const auto sum = __hadd2_rn(sum_0, sum_1);
  return __bfloat162float(__hadd_rn(sum.x, sum.y));
}
#endif  // FSTK_BF16R

#if FSTK_LSTORE
// K31PF_FSTK_LSTORE: one 64-bit global store under a predicate (setp + @q st.global.u64; the same form as CUTLASS's
// arch/memory.h global_store). A weak generic-proxy store like the C++ store it replaces; the "memory" clobber is a compiler
// barrier only.
CUTLASS_DEVICE void fstk_st_global_pred(uint64_t* p, const uint64_t v, const bool pred) {
  asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q st.global.u64 [%0], %1;\n}" ::"l"(p), "l"(v), "r"(static_cast<uint32_t>(pred))
               : "memory");
}
// ordered_key in two ops: sign 1 -> ~bits, sign 0 -> bits | 0x80000000 (equal to ordered_key on all 2^32 bit patterns).
CUTLASS_DEVICE uint32_t ordered_key2(const float x) {
  const uint32_t bits = __float_as_uint(x);
#if FSTK_LSTORE_MUTANT == 1
  return bits ^ (static_cast<uint32_t>(~(static_cast<int32_t>(bits) >> 31)) | 0x80000000u);
#else
  return bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u);
#endif
}
#endif  // FSTK_LSTORE

template <int kMode, bool kReuseKV, int kLayout, uint32_t kAluHeads>
__global__ __launch_bounds__(LayoutTraits<kLayout>::kNumThreads, 1) void fstk_score_kernel(
    const __grid_constant__ ScoreParams params,
    const __grid_constant__ cute::TmaDescriptor tensor_map_q,
    const __grid_constant__ cute::TmaDescriptor tensor_map_kv,
    const __grid_constant__ cute::TmaDescriptor tensor_map_sf_kv,
    const __grid_constant__ cute::TmaDescriptor tensor_map_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_sf_q) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  using Traits = LayoutTraits<kLayout>;
  constexpr bool kMX = FSTK_MX != 0;
  static_assert(not kMX or Traits::kBase == 5, "FSTK_MX: layout 5 only");
  // K31PF_FSTK_SFW parts: (a) SF KV transpose on warp kSpecWarpStart + 3; (b) KV stage released by the UMMA commit.
  constexpr bool kSfwT = FSTK_SFW != 0 and kMX and (FSTK_SFW_PARTS & 1) != 0;
  constexpr bool kSfwC = FSTK_SFW != 0 and kMX and (FSTK_SFW_PARTS & 2) != 0;
  using qk_dtype_t = fstk_qk_t;
  using reduce_dtype_t = float;
  using Scheduler = OrderedScheduler<Traits::kBlockQ, Traits::kSplitKV>;
  constexpr uint32_t kBlockQ = Traits::kBlockQ;
  constexpr uint32_t kSplitKV = Traits::kSplitKV;
  constexpr uint32_t kNumKVStagesL = Traits::kNumKVStages;

  const auto warp_idx = cutlass::canonical_warp_idx_sync();
  const auto lane_idx = ptx::get_lane_idx();
  constexpr uint32_t kNumMathWarpGroups = Traits::kNumMathWG;
  constexpr uint32_t kNumMathThreads = Traits::kNumMathThreads;
  constexpr uint32_t kSpecWarpStart = kNumMathWarpGroups * 4;

  if (warp_idx == kSpecWarpStart) {
    cute::prefetch_tma_descriptor(&tensor_map_q);
    cute::prefetch_tma_descriptor(&tensor_map_weights);
    cute::prefetch_tma_descriptor(&tensor_map_kv);
    cute::prefetch_tma_descriptor(&tensor_map_sf_kv);
    if constexpr (FSTK_MX != 0) cute::prefetch_tma_descriptor(&tensor_map_sf_q);
  }

  static constexpr uint32_t kNumTmemStages = fstk_tmem_stages<kLayout>();
  static constexpr uint32_t UMMA_M = 128;
  static constexpr uint32_t UMMA_N = Traits::kUmmaN;
  static constexpr uint32_t UMMA_K = 32;
  static constexpr uint32_t kMmaPerSplit = kSplitKV / UMMA_M;
  static constexpr uint32_t kNumQKBytesPerToken = kMX ? kHeadDim / 2 : kHeadDim;
  static constexpr uint32_t SMEM_Q_SIZE_PER_STAGE = UMMA_N * kNumQKBytesPerToken;
  static constexpr uint32_t SMEM_KV_SIZE_PER_STAGE = kSplitKV * kNumQKBytesPerToken;
  static constexpr uint32_t kNumUTCCPAlignedElems = 128;
  static constexpr uint32_t kNumSFQ = kMX ? math::constexpr_align(UMMA_N, kNumUTCCPAlignedElems) : 0;
  static constexpr uint32_t kNumSFKV = kMX ? math::constexpr_align(kSplitKV, kNumUTCCPAlignedElems) : 0;
  static constexpr uint32_t SMEM_SF_Q_SIZE_PER_STAGE = kMX ? UMMA_N * sizeof(uint32_t) : 0;
  static constexpr uint32_t SMEM_SF_KV_SIZE_PER_STAGE = kMX ? kNumSFKV * sizeof(uint32_t) : kSplitKV * sizeof(float);
  static_assert(not kMX or (kNumSFQ == UMMA_N and kNumSFKV == kSplitKV), "FSTK_MX: scale counts must fill whole UTCCP blocks");
  static constexpr uint32_t kNumWeightBytesPerRow =
      math::constexpr_align(kNumHeads * static_cast<uint32_t>(sizeof(reduce_dtype_t)), 16u);
  static constexpr uint32_t kNumWeightElementsPerRow =
      kNumWeightBytesPerRow / static_cast<uint32_t>(sizeof(reduce_dtype_t));
  static constexpr uint32_t SMEM_WEIGHT_SIZE_PER_STAGE = kBlockQ * kNumWeightBytesPerRow;
  static_assert(kMmaPerSplit * UMMA_M == kSplitKV and UMMA_N <= 256);

  using SharedStorage = fstk_dg_layout::MQALogitsSharedStorage<
      kNumHeads,
      kHeadDim,
      kMX,
      kBlockQ,
      kSplitKV,
      kNumQStages,
      kNumKVStagesL,
      kNumTmemStages,
      qk_dtype_t,
      reduce_dtype_t>;
  extern __shared__ __align__(SharedStorage::kSwizzleAlignment) uint8_t smem_buffer[];
  auto& smem = *reinterpret_cast<SharedStorage*>(smem_buffer);
  // K31PF_FSTK_SFW (a): one mbarrier a KV stage after the DeepGEMM storage (the host adds kSfwBytes to the dynamic SMEM).
  using FstkBarrier = std::remove_reference_t<decltype(smem.full_kv_barriers[0])>;
  static_assert(sizeof(FstkBarrier) == 8 and sizeof(SharedStorage) % 8 == 0, "FSTK_SFW: barrier placement");
  auto* const sfw_ready = reinterpret_cast<FstkBarrier*>(smem_buffer + sizeof(SharedStorage));

  constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumTmemStages;
  constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols + kNumSFQ / 32 + kNumSFKV / 32>();
  constexpr uint32_t kTmemStartColOfSFQ = kNumAccumTmemCols;
  constexpr uint32_t kTmemStartColOfSFKV = kNumAccumTmemCols + kNumSFQ / 32;
  static_assert(kNumTmemCols <= 512, "FSTK: TMEM columns exceed the non-exclusive allocation");

  if (warp_idx == kSpecWarpStart + 1 and cute::elect_one_sync()) {
#pragma unroll
    for (uint32_t i = 0; i < kNumQStages; ++i) {
      smem.full_q_barriers[i].init(1);
      smem.empty_q_barriers[i].init(kNumMathThreads + 32);
    }
#pragma unroll
    for (uint32_t i = 0; i < kNumKVStagesL; ++i) {
#if FSTK_W3
      smem.full_kv_barriers[i].init(kSfwT ? 1 + 32 : 1);  // K31PF_FSTK_W3: the producer's KV arrive + every transposer lane
      smem.empty_kv_barriers[i].init(kSfwC ? 1 : kNumMathThreads);
      if constexpr (kSfwT) sfw_ready[i].init(1);  // K31PF_FSTK_W3: the SF KV TMA's own barrier (producer arrive + tx)
#else
      smem.full_kv_barriers[i].init(1);
      smem.empty_kv_barriers[i].init(kSfwC ? 1 : kNumMathThreads);
      if constexpr (kSfwT) sfw_ready[i].init(32);  // every lane of the transposer warp arrives
#endif  // FSTK_W3
    }
#pragma unroll
    for (uint32_t i = 0; i < kNumTmemStages; ++i) {
      smem.full_tmem_barriers[i].init(1);
      smem.empty_tmem_barriers[i].init(Traits::kSharedStage ? kNumMathThreads : 128);
    }
    cutlass::arch::fence_barrier_init();
  }
  __syncwarp();

  if (warp_idx == kSpecWarpStart + 2) cute::TMEM::Allocator1Sm().allocate(kNumTmemCols, &smem.tmem_ptr_in_smem);
  __syncthreads();

  RingPipeline<kNumQStages> q_pipeline;
  RingPipeline<kNumKVStagesL> kv_pipeline;
  RingPipeline<kNumTmemStages> tmem_pipeline;

  constexpr uint32_t kNumSpecializedRegisters = 56;
  constexpr uint32_t kNumMathRegisters = Traits::kNumMathRegisters;

  cudaGridDependencySynchronize();

  if (warp_idx == kSpecWarpStart) {
    cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();
    if (cute::elect_one_sync()) {
      Scheduler scheduler(params);
      uint32_t q_block_idx, kv_base, num_kv_splits;
      while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
        CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
        smem.empty_q_barriers[q_stage_idx].wait(q_phase ^ 1);

        const uint32_t q_token_base = q_block_idx * kBlockQ;
        tma::copy<kHeadDim, kBlockQ * kNumHeads, 0>(
            &tensor_map_q,
            &smem.full_q_barriers[q_stage_idx],
            smem.smem_q[q_stage_idx],
            0,
            q_token_base * kNumHeads);
        tma::copy<kNumWeightElementsPerRow, kBlockQ, 0>(
            &tensor_map_weights,
            &smem.full_q_barriers[q_stage_idx],
            smem.smem_weights[q_stage_idx],
            0,
            q_token_base);
        if constexpr (kMX)
          tma::copy<kBlockQ * kNumHeads, 1, 0>(
              &tensor_map_sf_q, &smem.full_q_barriers[q_stage_idx], smem.smem_sf_q[q_stage_idx], q_token_base * kNumHeads, 0);
        smem.full_q_barriers[q_stage_idx].arrive_and_expect_tx(
            SMEM_Q_SIZE_PER_STAGE + SMEM_SF_Q_SIZE_PER_STAGE + SMEM_WEIGHT_SIZE_PER_STAGE);
      }
    }
    __syncwarp();
  } else if (warp_idx == kSpecWarpStart + 1) {
    cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();
    if (cute::elect_one_sync()) {
      Scheduler scheduler(params);
      uint32_t q_block_idx, kv_base, num_kv_splits;
      uint32_t num_loaded = 0;
      while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
#pragma unroll 1
        for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++kv_split_idx) {
          CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
          smem.empty_kv_barriers[kv_stage_idx].wait(kv_phase ^ 1);
          if (kReuseKV and num_loaded >= kNumKVStagesL) {
            // Calibration only: the stage keeps the data of an earlier split.
#if FSTK_W3
            smem.full_kv_barriers[kv_stage_idx].arrive();
            if constexpr (kSfwT) sfw_ready[kv_stage_idx].arrive();  // K31PF_FSTK_W3: the SF barrier's producer arrive
            continue;
#else
            smem.full_kv_barriers[kv_stage_idx].arrive();
            continue;
#endif  // FSTK_W3
          }
          ++num_loaded;
          const uint32_t kv_tma_offset = kv_base + kv_split_idx * kSplitKV;
#if FSTK_W3
          if constexpr (kSfwT) {
#if FSTK_W3_MUTANT == 3
            // PLANT: the SF KV TMA completes on full_kv and the SFW barrier gets a plain arrive (no tx)
            tma::copy<kSplitKV, 1, 0>(
                &tensor_map_sf_kv, &smem.full_kv_barriers[kv_stage_idx], smem.smem_sf_kv[kv_stage_idx], kv_tma_offset, 0);
            sfw_ready[kv_stage_idx].arrive();
            tma::copy<kHeadDim, kSplitKV, 0>(
                &tensor_map_kv, &smem.full_kv_barriers[kv_stage_idx], smem.smem_kv[kv_stage_idx], 0, kv_tma_offset);
            smem.full_kv_barriers[kv_stage_idx].arrive_and_expect_tx(SMEM_KV_SIZE_PER_STAGE + SMEM_SF_KV_SIZE_PER_STAGE);
#else
            // K31PF_FSTK_W3 (DeepGEMM 1d1d l.259-294): the SF KV TMA first, on its own barrier, so the transpose overlaps the KV bytes
            tma::copy<kSplitKV, 1, 0>(
                &tensor_map_sf_kv, &sfw_ready[kv_stage_idx], smem.smem_sf_kv[kv_stage_idx], kv_tma_offset, 0);
            sfw_ready[kv_stage_idx].arrive_and_expect_tx(SMEM_SF_KV_SIZE_PER_STAGE);
            tma::copy<kHeadDim, kSplitKV, 0>(
                &tensor_map_kv, &smem.full_kv_barriers[kv_stage_idx], smem.smem_kv[kv_stage_idx], 0, kv_tma_offset);
            smem.full_kv_barriers[kv_stage_idx].arrive_and_expect_tx(SMEM_KV_SIZE_PER_STAGE);
#endif
          } else {
            tma::copy<kHeadDim, kSplitKV, 0>(
                &tensor_map_kv, &smem.full_kv_barriers[kv_stage_idx], smem.smem_kv[kv_stage_idx], 0, kv_tma_offset);
            tma::copy<kSplitKV, 1, 0>(
                &tensor_map_sf_kv, &smem.full_kv_barriers[kv_stage_idx], smem.smem_sf_kv[kv_stage_idx], kv_tma_offset, 0);
            smem.full_kv_barriers[kv_stage_idx].arrive_and_expect_tx(SMEM_KV_SIZE_PER_STAGE + SMEM_SF_KV_SIZE_PER_STAGE);
          }
#else
          tma::copy<kHeadDim, kSplitKV, 0>(
              &tensor_map_kv, &smem.full_kv_barriers[kv_stage_idx], smem.smem_kv[kv_stage_idx], 0, kv_tma_offset);
          tma::copy<kSplitKV, 1, 0>(
              &tensor_map_sf_kv, &smem.full_kv_barriers[kv_stage_idx], smem.smem_sf_kv[kv_stage_idx], kv_tma_offset, 0);
          smem.full_kv_barriers[kv_stage_idx].arrive_and_expect_tx(SMEM_KV_SIZE_PER_STAGE + SMEM_SF_KV_SIZE_PER_STAGE);
#endif  // FSTK_W3
        }
      }
    }
    __syncwarp();
  } else if (warp_idx == kSpecWarpStart + 2) {
    cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();

    Scheduler scheduler(params);
#if FSTK_MDIET
    // K31PF_FSTK_MDIET: per-CTA descriptor constants. The KV stages, the two 128-key halves of a stage and the two SF KV UTCCP blocks
    // sit at fixed SMEM strides, so each descriptor of the split loop is the stage-0 one plus deltas in the 14-bit start-address field
    // (addr >> 4). The loop below in the #else form masks that field to 14 bits, so it is correct only when every operand address fits
    // it; under that same condition these sums never carry out of the field, and the strides change no other field: every descriptor
    // equals the one the #else form builds (unit mdi1: outputs byte-equal on every case).
    constexpr uint32_t kMdiPack = get_smem_pack_factor<qk_dtype_t>();
    constexpr uint32_t kMdiSw = kHeadDim / kMdiPack;
    const uint64_t mdi_a0 =
        static_cast<uint64_t>(mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kMdiSw>(smem.smem_kv[0], 0, 0));
#if FSTK_MDIET_MUTANT == 1
    const uint32_t mdi_a_st = 0;  // PLANT: every split reads stage 0's keys
#else
    const uint32_t mdi_a_st = static_cast<uint32_t>(
        static_cast<uint64_t>(mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kMdiSw>(smem.smem_kv[1], 0, 0)) - mdi_a0);
#endif
#if FSTK_MDIET_MUTANT == 2
    const uint32_t mdi_a_h = 0;  // PLANT: both halves read keys 0-127
#else
    const uint32_t mdi_a_h = static_cast<uint32_t>(
        static_cast<uint64_t>(mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kMdiSw>(smem.smem_kv[0], UMMA_M, 0)) - mdi_a0);
#endif
    auto mdi_sf_t = mma::sm100::make_sf_desc(nullptr);
    mma::sm100::replace_smem_desc_addr(mdi_sf_t, smem.smem_sf_kv[0]);
    const uint64_t mdi_sf0 = static_cast<uint64_t>(mdi_sf_t);
    mma::sm100::replace_smem_desc_addr(mdi_sf_t, smem.smem_sf_kv[1]);
    const uint32_t mdi_sf_st = static_cast<uint32_t>(static_cast<uint64_t>(mdi_sf_t) - mdi_sf0);
#if FSTK_MDIET_MUTANT == 3
    const uint32_t mdi_sf_s = 0;  // PLANT: both SF KV blocks copied from block 0
#else
    mma::sm100::replace_smem_desc_addr(mdi_sf_t, smem.smem_sf_kv[0] + kNumUTCCPAlignedElems);
    const uint32_t mdi_sf_s = static_cast<uint32_t>(static_cast<uint64_t>(mdi_sf_t) - mdi_sf0);
#endif
#endif
    uint32_t q_block_idx, kv_base, num_kv_splits;
    while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
      CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
      smem.full_q_barriers[q_stage_idx].wait(q_phase);
      auto sf_desc = mma::sm100::make_sf_desc(nullptr);
      // Review R3 (11-30): a q-block with no KV split (an all-empty tau-pass window) issues no SF Q UTCCP, since no UMMA commit
      // would track it. num_kv_splits is warp-uniform (every lane runs the same scheduler), so the elect below stays converged.
      if constexpr (kMX) if (num_kv_splits > 0) {
        // DeepGEMM 0.2.8 legacy sm100_mqa_logits.cuh l.316-330: SF Q warp transpose, proxy fence, UTCCP into TMEM.
#pragma unroll
        for (uint32_t s = 0; s < kNumSFQ / kNumUTCCPAlignedElems; ++s)
          fstk_utccp_transpose<false>(smem.smem_sf_q[q_stage_idx] + s * kNumUTCCPAlignedElems, lane_idx);
        cutlass::arch::fence_view_async_shared();
        __syncwarp();  // review N-2: every lane's transpose and proxy fence precede the elected lane's UTCCP
#pragma unroll
        for (uint32_t s = 0; s < kNumSFQ / kNumUTCCPAlignedElems; ++s) {
          mma::sm100::replace_smem_desc_addr(sf_desc, smem.smem_sf_q[q_stage_idx] + s * kNumUTCCPAlignedElems);
          if (cute::elect_one_sync()) cute::SM100_UTCCP_4x32dp128bit_1cta::copy(sf_desc, kTmemStartColOfSFQ + s * 4);
          __syncwarp();
        }
      }

#if FSTK_MDIET
#if FSTK_SFW_MUTANT || FSTK_MXK128_MUTANT || FSTK_RING3_DELAY || !FSTK_MX || !FSTK_MX_K128
#error "K31PF_FSTK_MDIET: the served MX K = 128 SFW form only (no SFW / MXK128 plants, no RING3 delay)"
#endif
      // K31PF_FSTK_MDIET (kit/fmd1 arm d1): the split loop with the per-CTA descriptor constants above. Same waits (full KV, SFW (a)
      // ready, empty TMEM), UTCCPs, UMMAs (K = 128, as the FSTK_MX_K128 form below), commits, issuer (the elected lane) and order as
      // the #else form; only descriptor arithmetic changes (kernel-sync-audit: no sync edge added or changed).
      static_assert(kMX and kSfwT and kSfwC, "K31PF_FSTK_MDIET: SFW (a) + (b) only");
      {
        const auto mdi_b = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kMdiSw>(smem.smem_q[q_stage_idx], 0, 0);
        auto mdi_instr = cute::UMMA::make_instr_desc_block_scaled<qk_dtype_t, qk_dtype_t, float, cutlass::float_ue8m0_t, UMMA_M, UMMA_N,
                                                                  cute::UMMA::Major::K, cute::UMMA::Major::K>();
        uint64_t mdi_idesc = mma::sm100::make_runtime_instr_desc_with_sf_id(mdi_instr, 0, 0);
        mdi_idesc |= (uint64_t(1) << (32 + 3));  // K = 128, as the FSTK_MX_K128 form
        mdi_idesc &= ~(uint64_t(1) << (32 + 31));
        // Held at 2x (R's unroll): unrolled 4x by the compiler, this loop cost +0.06 ms a call with RING3 off (kit/fmd3).
#if FSTK_MR3
        // K31PF_FSTK_MR3: the num_kv_splits % 3 left-over splits first (tmem_pipeline advanced a UMMA, as the #else loop), then blocks
        // of 3 splits = 6 UMMAs = two turns of the 3-stage ring with the ring positions fixed for the q-block.
        static_assert(kNumTmemStages == 3 and kMmaPerSplit == 2, "K31PF_FSTK_MR3: 3 TMEM stages, 2 UMMAs a split");
        const uint32_t ot_plain = num_kv_splits % 3;
#if FSTK_MR3_MUTANT == 3
        const RingPipeline<kNumTmemStages> ot_ring0 = tmem_pipeline;  // PLANT: the blocks' ring copy taken before the left-over splits
#endif
#pragma unroll 1
        for (uint32_t kv_split_idx = 0; kv_split_idx < ot_plain; ++kv_split_idx) {
          CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
#if FSTK_W3
          // K31PF_FSTK_W3: one barrier a split: the KV TMA bytes + the transposer's 32 releases (DeepGEMM 1d1d l.364-366)
          smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
          ptx::tcgen05_after_thread_sync();  // before the UTCCP / UMMAs (DeepGEMM 1d1d l.366)
#else
          smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
          sfw_ready[kv_stage_idx].wait(kv_phase);  // K31PF_FSTK_SFW (a): the transposer's release (acquire)
#endif  // FSTK_W3
#if FSTK_MCV
          {  // K31PF_FSTK_MCV: the whole warp (each tcgen05 issue is elected below)
#else
          if (cute::elect_one_sync()) {
#endif
            const uint64_t mdi_sfd = mdi_sf0 + kv_stage_idx * mdi_sf_st;
            const uint64_t mdi_ad = mdi_a0 + kv_stage_idx * mdi_a_st;
            // both UMMAs' operands before the UTCCPs and the first empty-TMEM wait (pure arithmetic; no memory access)
            std::remove_cv_t<decltype(mdi_b)> ot_a[kMmaPerSplit];
            uint32_t ot_s[kMmaPerSplit], ot_p[kMmaPerSplit];
#pragma unroll
            for (uint32_t i = 0; i < kMmaPerSplit; ++i) {
              CUTE_TIE_DECL(tmem_pipeline.advance(), tmem_stage_idx, tmem_phase);
              ot_s[i] = tmem_stage_idx;
              ot_p[i] = tmem_phase;
            }
#pragma unroll
            for (uint32_t i = 0; i < kMmaPerSplit; ++i) ot_a[i] = fstk_desc_with(mdi_b, mdi_ad + i * mdi_a_h);
#pragma unroll
            for (uint32_t s = 0; s < kNumSFKV / kNumUTCCPAlignedElems; ++s)
#if FSTK_MCV
              if (cute::elect_one_sync())
#endif
              cute::SM100_UTCCP_4x32dp128bit_1cta::copy(mdi_sfd + s * mdi_sf_s, kTmemStartColOfSFKV + s * 4);
#pragma unroll
            for (uint32_t i = 0; i < kMmaPerSplit; ++i) {
              const uint32_t ot_st = ot_s[i], ot_ph = ot_p[i], ot_ta = ot_s[i] * UMMA_N;
              smem.empty_tmem_barriers[ot_st].wait(ot_ph ^ 1);
              ptx::tcgen05_after_thread_sync();
#if FSTK_MCV
              if (cute::elect_one_sync())
#endif
              ptx::SM100_MMA_MXF4_SS::fma(ot_a[i], mdi_b, ot_ta, 0u, mdi_idesc, kTmemStartColOfSFKV + i * 4, kTmemStartColOfSFQ);
#if FSTK_MCV && FSTK_MCV_MUTANT != 1  // PLANT 1 (unit only): every lane commits
              if (cute::elect_one_sync())
#endif
              ptx::umma_arrive_no_elect(smem.full_tmem_barriers[ot_st]);
            }
            // K31PF_FSTK_SFW (b): same issuer, after the split's UTCCP + UMMAs (Y-4).
#if FSTK_MCV
            if (cute::elect_one_sync())
#endif
            ptx::umma_arrive_no_elect(smem.empty_kv_barriers[kv_stage_idx]);
          }
          __syncwarp();
        }
        {
          // The elected lane's ring after the left-over splits (the other lanes never use theirs). RingPipeline::advance returns the
          // pair before the step and flips the phase on wrap: 6 steps later the ring is back here, so tmem_pipeline is not advanced by
          // the blocks.
#if FSTK_MR3_MUTANT == 3
          RingPipeline<kNumTmemStages> ot_ring = ot_ring0;
#else
          RingPipeline<kNumTmemStages> ot_ring = tmem_pipeline;
#endif
          uint32_t ot_rs[3], ot_rp[3], ot_rt[3];
#pragma unroll
          for (uint32_t s = 0; s < 3; ++s) {
            CUTE_TIE_DECL(ot_ring.advance(), ring_stage, ring_phase);
            ot_rs[s] = ring_stage;
            ot_rp[s] = ring_phase;
            ot_rt[s] = ring_stage * UMMA_N;
          }
#if FSTK_MR3_MUTANT == 2
          ot_rt[1] = ot_rt[0];  // PLANT: position 1's UMMAs write position 0's accumulator
#endif
#pragma unroll 1
          for (uint32_t kv_split_idx = ot_plain; kv_split_idx < num_kv_splits; kv_split_idx += 3) {
#pragma unroll
            for (uint32_t j = 0; j < 3; ++j) {
          CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
#if FSTK_W3
          // K31PF_FSTK_W3: one barrier a split: the KV TMA bytes + the transposer's 32 releases (DeepGEMM 1d1d l.364-366)
          smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
          ptx::tcgen05_after_thread_sync();  // before the UTCCP / UMMAs (DeepGEMM 1d1d l.366)
#else
          smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
          sfw_ready[kv_stage_idx].wait(kv_phase);  // K31PF_FSTK_SFW (a): the transposer's release (acquire)
#endif  // FSTK_W3
#if FSTK_MCV
          {  // K31PF_FSTK_MCV: the whole warp (each tcgen05 issue is elected below)
#else
          if (cute::elect_one_sync()) {
#endif
            const uint64_t mdi_sfd = mdi_sf0 + kv_stage_idx * mdi_sf_st;
            const uint64_t mdi_ad = mdi_a0 + kv_stage_idx * mdi_a_st;
            // both UMMAs' operands before the UTCCPs and the first empty-TMEM wait (pure arithmetic; no memory access)
            std::remove_cv_t<decltype(mdi_b)> ot_a[kMmaPerSplit];

#pragma unroll
            for (uint32_t i = 0; i < kMmaPerSplit; ++i) ot_a[i] = fstk_desc_with(mdi_b, mdi_ad + i * mdi_a_h);
#pragma unroll
            for (uint32_t s = 0; s < kNumSFKV / kNumUTCCPAlignedElems; ++s)
#if FSTK_MCV
              if (cute::elect_one_sync())
#endif
              cute::SM100_UTCCP_4x32dp128bit_1cta::copy(mdi_sfd + s * mdi_sf_s, kTmemStartColOfSFKV + s * 4);
#pragma unroll
            for (uint32_t i = 0; i < kMmaPerSplit; ++i) {
              const uint32_t ot_k = j * kMmaPerSplit + i;  // UMMA of the block, 0..5 (a constant after unrolling)
#if FSTK_MR3_MUTANT == 1
              const uint32_t ot_st = ot_rs[ot_k % 3], ot_ph = ot_rp[ot_k % 3], ot_ta = ot_rt[ot_k % 3];  // PLANT: turn 2 = turn 1 parity
#else
              const uint32_t ot_st = ot_rs[ot_k % 3], ot_ph = ot_rp[ot_k % 3] ^ (ot_k / 3), ot_ta = ot_rt[ot_k % 3];
#endif
              smem.empty_tmem_barriers[ot_st].wait(ot_ph ^ 1);
              ptx::tcgen05_after_thread_sync();
#if FSTK_MCV
              if (cute::elect_one_sync())
#endif
              ptx::SM100_MMA_MXF4_SS::fma(ot_a[i], mdi_b, ot_ta, 0u, mdi_idesc, kTmemStartColOfSFKV + i * 4, kTmemStartColOfSFQ);
#if FSTK_MCV && FSTK_MCV_MUTANT != 1  // PLANT 1 (unit only): every lane commits
              if (cute::elect_one_sync())
#endif
              ptx::umma_arrive_no_elect(smem.full_tmem_barriers[ot_st]);
            }
            // K31PF_FSTK_SFW (b): same issuer, after the split's UTCCP + UMMAs (Y-4).
#if FSTK_MCV
            if (cute::elect_one_sync())
#endif
            ptx::umma_arrive_no_elect(smem.empty_kv_barriers[kv_stage_idx]);
          }
          __syncwarp();
            }
          }
        }
#else
#pragma unroll 2
        for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++kv_split_idx) {
          CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
#if FSTK_W3
          // K31PF_FSTK_W3: one barrier a split: the KV TMA bytes + the transposer's 32 releases (DeepGEMM 1d1d l.364-366)
          smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
          ptx::tcgen05_after_thread_sync();  // before the UTCCP / UMMAs (DeepGEMM 1d1d l.366)
#else
          smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
          sfw_ready[kv_stage_idx].wait(kv_phase);  // K31PF_FSTK_SFW (a): the transposer's release (acquire)
#endif  // FSTK_W3
          if (cute::elect_one_sync()) {
            const uint64_t mdi_sfd = mdi_sf0 + kv_stage_idx * mdi_sf_st;
            const uint64_t mdi_ad = mdi_a0 + kv_stage_idx * mdi_a_st;
#pragma unroll
            for (uint32_t s = 0; s < kNumSFKV / kNumUTCCPAlignedElems; ++s)
              cute::SM100_UTCCP_4x32dp128bit_1cta::copy(mdi_sfd + s * mdi_sf_s, kTmemStartColOfSFKV + s * 4);
#pragma unroll
            for (uint32_t i = 0; i < kMmaPerSplit; ++i) {
              CUTE_TIE_DECL(tmem_pipeline.advance(), tmem_stage_idx, tmem_phase);
              const uint32_t tmem_addr = tmem_stage_idx * UMMA_N;
              smem.empty_tmem_barriers[tmem_stage_idx].wait(tmem_phase ^ 1);
              ptx::tcgen05_after_thread_sync();
              const auto a_desc = fstk_desc_with(mdi_b, mdi_ad + i * mdi_a_h);
              ptx::SM100_MMA_MXF4_SS::fma(a_desc, mdi_b, tmem_addr, 0u, mdi_idesc, kTmemStartColOfSFKV + i * 4, kTmemStartColOfSFQ);
              ptx::umma_arrive_no_elect(smem.full_tmem_barriers[tmem_stage_idx]);
            }
            // K31PF_FSTK_SFW (b): same issuer, after the split's UTCCP + UMMAs (Y-4).
            ptx::umma_arrive_no_elect(smem.empty_kv_barriers[kv_stage_idx]);
          }
          __syncwarp();
        }
#endif  // FSTK_MR3
      }
#else
      for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++kv_split_idx) {
        CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
        smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
        if constexpr (kSfwT) {
#if FSTK_SFW_MUTANT != 2
          // K31PF_FSTK_SFW (a): warp kSpecWarpStart + 3 transposed this stage's SF KV words and proxy-fenced them (acquire).
          sfw_ready[kv_stage_idx].wait(kv_phase);
#endif
        } else if constexpr (kMX) {
          // DeepGEMM 0.2.8 legacy l.337-344: SF KV warp transpose and proxy fence before the UTCCP below.
#pragma unroll
          for (uint32_t s = 0; s < kNumSFKV / kNumUTCCPAlignedElems; ++s)
            fstk_utccp_transpose<FSTK_MX_MUTANT == 2>(smem.smem_sf_kv[kv_stage_idx] + s * kNumUTCCPAlignedElems, lane_idx);
          cutlass::arch::fence_view_async_shared();
          __syncwarp();  // review N-2: ... and the elected UTCCP + KV release commit below (DeepGEMM legacy l.400-402)
        }

        if (cute::elect_one_sync()) {
#if FSTK_SFW_MUTANT == 1
          if constexpr (kSfwC) ptx::umma_arrive_no_elect(smem.empty_kv_barriers[kv_stage_idx]);  // PLANT: released too early
#endif
          if constexpr (kMX) {
            // DeepGEMM 0.2.8 legacy l.347-353: UTCCP the KV scales (same thread as the UMMAs and their commits).
#pragma unroll
            for (uint32_t s = 0; s < kNumSFKV / kNumUTCCPAlignedElems; ++s) {
              mma::sm100::replace_smem_desc_addr(sf_desc, smem.smem_sf_kv[kv_stage_idx] + s * kNumUTCCPAlignedElems);
              cute::SM100_UTCCP_4x32dp128bit_1cta::copy(sf_desc, kTmemStartColOfSFKV + s * 4);
            }
          }
#pragma unroll
          for (uint32_t i = 0; i < kMmaPerSplit; ++i) {
            CUTE_TIE_DECL(tmem_pipeline.advance(), tmem_stage_idx, tmem_phase);
            uint32_t tmem_addr = tmem_stage_idx * UMMA_N;

            smem.empty_tmem_barriers[tmem_stage_idx].wait(tmem_phase ^ 1);
#if FSTK_RING3_DELAY
            {  // K31PF_FSTK_RING3 unit only: an MMA-bound ring (timing only; no memory effect)
              const long long t0 = clock64();
              while (clock64() - t0 < static_cast<long long>(FSTK_RING3_DELAY)) {
              }
            }
#endif
            ptx::tcgen05_after_thread_sync();

#if FSTK_MX
            {
              constexpr uint32_t kPackFactor = get_smem_pack_factor<qk_dtype_t>();
              constexpr uint32_t kQKSwizzleMode = kHeadDim / kPackFactor;
              auto instr_desc = cute::UMMA::make_instr_desc_block_scaled<qk_dtype_t, qk_dtype_t, float, cutlass::float_ue8m0_t,
                                                                         UMMA_M, UMMA_N, cute::UMMA::Major::K, cute::UMMA::Major::K>();
#if FSTK_MX_K128
              // One dense K = 128 UMMA: K field = 2 (bit 3 = 1 upper, bit 31 = 0 lower; PTX ISA 9.4 Table 53, .kind::mxf4,
              // sm_107f). .block32 at K = 128 reads M x 4 / 4 x N UE8M0 scales (PTX 9.4 9.7.18.10.7): the whole scale word, SF id 0.
              uint64_t runtime_instr_desc = mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, 0, 0);
#if FSTK_MXK128_MUTANT != 1
              runtime_instr_desc |= (uint64_t(1) << (32 + 3));
#endif
              runtime_instr_desc &= ~(uint64_t(1) << (32 + 31));
#if FSTK_MXK128_MUTANT == 3
              const uint32_t mxk_row_half = i ^ 1u;  // PLANT: the other half's keys
#else
              const uint32_t mxk_row_half = i;
#endif
#if FSTK_MXK128_MUTANT == 2
              const uint32_t mxk_sf_half = i ^ 1u;  // PLANT: the other half's SF KV columns
#else
              const uint32_t mxk_sf_half = i;
#endif
              auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kQKSwizzleMode>(
                  smem.smem_kv[kv_stage_idx], mxk_row_half * UMMA_M, 0);
              auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kQKSwizzleMode>(smem.smem_q[q_stage_idx], 0, 0);
              ptx::SM100_MMA_MXF4_SS::fma(
                  a_desc, b_desc, tmem_addr, 0u, runtime_instr_desc, kTmemStartColOfSFKV + mxk_sf_half * 4, kTmemStartColOfSFQ);
#else
              // DeepGEMM 0.2.8 legacy l.372-382: two K = 64 UMMAs, SF ids 0 / 2.
#pragma unroll
              for (uint32_t k = 0; k < kHeadDim / 64; ++k) {
                auto runtime_instr_desc =
                    mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, k * kPackFactor, k * kPackFactor);
                auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kQKSwizzleMode>(
                    smem.smem_kv[kv_stage_idx], i * UMMA_M, k * 64);
                auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kQKSwizzleMode>(
                    smem.smem_q[q_stage_idx], 0, k * 64);
                ptx::SM100_MMA_MXF4_SS::fma(
                    a_desc, b_desc, tmem_addr, k, runtime_instr_desc, kTmemStartColOfSFKV + i * 4, kTmemStartColOfSFQ);
              }
#endif
            }
#else
            // Same descriptors and K order as DeepGEMM: the FP32 accumulators are bitwise its.
            auto instr_desc = cute::UMMA::make_instr_desc<
                cutlass::float_e4m3_t,
                cutlass::float_e4m3_t,
                float,
                UMMA_M,
                UMMA_N,
                cute::UMMA::Major::K,
                cute::UMMA::Major::K>();
#if FSTK_K64
            // K31PF_FSTK_K64: dense K = 64 (instruction-descriptor bit 29 = 1: PTX ISA tcgen05 instruction descriptor,
            // .kind::f8f6f4 'Dense K=64'; sm_107f). Two UMMAs a 128-B row, same K order, operands advanced 64 B a step.
            static_assert(kHeadDim % 64 == 0, "FSTK_K64: head dim must be a multiple of 64");
            constexpr uint32_t kStepK64 = FSTK_K64_MUTANT ? 32 : 64;
            instr_desc.desc_ |= (1u << 29);
            auto runtime_instr_desc = cute::UMMA::make_runtime_instr_desc(instr_desc);
#pragma unroll
            for (uint32_t k = 0; k < kHeadDim / 64; ++k) {
              auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                  smem.smem_kv[kv_stage_idx], i * UMMA_M, k * kStepK64);
              auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                  smem.smem_q[q_stage_idx], 0, k * kStepK64);
              ptx::SM100_MMA_F8F6F4_SS::fma(a_desc, b_desc, tmem_addr, k, runtime_instr_desc);
            }
#else
            auto runtime_instr_desc = cute::UMMA::make_runtime_instr_desc(instr_desc);
#pragma unroll
            for (uint32_t k = 0; k < kHeadDim / UMMA_K; ++k) {
              auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                  smem.smem_kv[kv_stage_idx], i * UMMA_M, k * UMMA_K);
              auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                  smem.smem_q[q_stage_idx], 0, k * UMMA_K);
              ptx::SM100_MMA_F8F6F4_SS::fma(a_desc, b_desc, tmem_addr, k, runtime_instr_desc);
            }
#endif
#endif  // FSTK_MX
            ptx::umma_arrive_no_elect(smem.full_tmem_barriers[tmem_stage_idx]);
          }
#if FSTK_SFW_MUTANT != 1
          // K31PF_FSTK_SFW (b): DeepGEMM 0.2.8 legacy l.166 form: this commit (same elected issuer, Y-4) tracks the split's SF KV
          // UTCCP and UMMAs, the last async reads of the KV stage; the producer's TMA overwrite waits on it.
          if constexpr (kSfwC) ptx::umma_arrive_no_elect(smem.empty_kv_barriers[kv_stage_idx]);
#endif
        }
        __syncwarp();
      }
#endif  // K31PF_FSTK_MDIET
      smem.empty_q_barriers[q_stage_idx].arrive();
    }
  } else if (warp_idx == kSpecWarpStart + 3) {
    cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();
    if constexpr (kSfwT) {
      // K31PF_FSTK_SFW (a): DeepGEMM 0.2.8 legacy l.337-344 (SF KV warp transpose + proxy fence), moved off the MMA warp. Same
      // scheduler sequence as the producer and the MMA warp, so stage and phase match theirs split for split.
      Scheduler scheduler(params);
      uint32_t q_block_idx, kv_base, num_kv_splits;
      while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
        for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++kv_split_idx) {
          CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
#if FSTK_W3
          sfw_ready[kv_stage_idx].wait(kv_phase);  // K31PF_FSTK_W3: the SF KV TMA bytes of the stage (acquire)
#if FSTK_W3_DELAY
          {
            const long long w3_t0 = clock64();
            while (clock64() - w3_t0 < static_cast<long long>(FSTK_W3_DELAY)) {
            }
          }
#endif
#if FSTK_W3_MUTANT == 1
          smem.full_kv_barriers[kv_stage_idx].arrive();  // PLANT: released BEFORE the transpose
          {
            const long long w3_t0 = clock64();
            while (clock64() - w3_t0 < static_cast<long long>(8000)) {
            }
          }
#endif
#pragma unroll
          for (uint32_t s = 0; s < kNumSFKV / kNumUTCCPAlignedElems; ++s)
            fstk_utccp_transpose<FSTK_SFW_MUTANT == 3>(smem.smem_sf_kv[kv_stage_idx] + s * kNumUTCCPAlignedElems, lane_idx);
          cutlass::arch::fence_view_async_shared();  // each lane: its generic writes before the async-proxy UTCCP read
#if FSTK_W3_MUTANT == 2
          if (lane_idx == 0) smem.full_kv_barriers[kv_stage_idx].arrive();  // PLANT: one lane of the 32 (full_kv never completes)
#elif FSTK_W3_MUTANT != 1
          smem.full_kv_barriers[kv_stage_idx].arrive();  // K31PF_FSTK_W3: each lane (32 of the count 33): release
#endif
#else
          smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);  // the TMA bytes of the stage (acquire)
#pragma unroll
          for (uint32_t s = 0; s < kNumSFKV / kNumUTCCPAlignedElems; ++s)
            fstk_utccp_transpose<FSTK_SFW_MUTANT == 3>(smem.smem_sf_kv[kv_stage_idx] + s * kNumUTCCPAlignedElems, lane_idx);
          cutlass::arch::fence_view_async_shared();  // each lane: its generic writes before the async-proxy UTCCP read
          sfw_ready[kv_stage_idx].arrive();          // each lane (count 32): release
#endif  // FSTK_W3
        }
      }
    }
  } else if (warp_idx < kSpecWarpStart) {
    cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();

    constexpr bool kCompact = (kMode == kModeFilterCompact);
    constexpr bool kFilter = (kMode == kModeFilter) or kCompact;
    constexpr bool kTau = (kMode == kModeTau);
    static_assert(not(kTau or kCompact) or Traits::kBase == 5, "kModeTau / kModeFilterCompact are layout 5 only");
    constexpr bool kWindowed = kFilter or kTau;
    uint32_t seq_k_start[kWindowed ? kBlockQ : 1];
    uint32_t seq_k_end[kWindowed ? kBlockQ : 1];
    float tau[kFilter ? kBlockQ : 1] = {};
    const auto math_warpgroup_idx = warp_idx / 4;
    float sink_acc = 0.0f;

    // One (row, key) result: store, accumulate, or filter into the row's list. Callers
    // pass the row's window and tau as values so the per-row arrays stay in registers.
    // Each math warp appends to its own sub-list of the row, so the position is a
    // warp-uniform register count plus the ballot prefix: no atomic in the scoring loop.
    // ci: this warp's counter slot for the row (a compile-time index).
    constexpr uint32_t kCnt = Traits::kBase == 0 ? kBlockQ : (Traits::kBase == 5 ? 1 : kBlockQ / 2);
    uint32_t sub_cnt[kFilter ? kCnt : 1] = {};
    // A row is seen by all 8 math warps (layout 0), by its warpgroup's 4 (layouts 1, 2, 5).
    const uint32_t sub_idx = Traits::kBase == 5 ? warp_idx % 4 : warp_idx;
    const auto handle = [&](const uint32_t q_block_idx,
                            const uint32_t li,
                            const uint32_t ci,
                            const uint32_t win_start,
                            const uint32_t win_len,
                            const float row_tau,
                            const uint32_t kv_offset,
                            const float result) {
      const uint32_t row = q_block_idx * kBlockQ + li;
      if constexpr (kMode == kModeLogits) {
        params.logits[row * static_cast<uint64_t>(params.logits_stride) + kv_offset] = result;
      } else if constexpr (kMode == kModeNoStore) {
        sink_acc += result;
      } else if constexpr (kFilter) {
        const uint32_t rel = kv_offset - win_start;
        const bool take = rel < win_len and result >= row_tau;
        const uint32_t mask = __ballot_sync(0xffffffffu, take);
        if (mask != 0) {  // warp-uniform: most warps have no survivor and skip the rest
          const uint32_t base = sub_cnt[kFilter ? ci : 0];
          sub_cnt[kFilter ? ci : 0] = base + __popc(mask);
          if (take) {
            const uint32_t pos = base + __popc(mask & ((1u << lane_idx) - 1u));
            if (pos < params.cand_sub_cap)
              params.cand_key[(static_cast<uint64_t>(row) * kNumMathWarps + sub_idx) * params.cand_sub_cap + pos] =
                  (static_cast<uint64_t>(ordered_key(result)) << 32) | static_cast<uint64_t>(~rel);
          }
        }
      }
    };
    // Publishes this warp's per-row counts of the q-block (li_of(ci): the row of slot ci).
    const auto flush_counts = [&](const uint32_t q_block_idx, const uint32_t li_base) {
      if constexpr (kFilter) {
#pragma unroll
        for (uint32_t c = 0; c < kCnt; ++c) {
          const uint32_t row = q_block_idx * kBlockQ + li_base + c;
          if (lane_idx == 0 and row < params.num_q_tokens)
            params.cand_count[row * kNumMathWarps + sub_idx] = static_cast<int32_t>(sub_cnt[c]);
          sub_cnt[c] = 0;
        }
      }
    };
    const auto load_tau = [&](const uint32_t q_block_idx) {
      if constexpr (kFilter) {
#pragma unroll
        for (uint32_t i = 0; i < kBlockQ; ++i) {
          const uint32_t row = q_block_idx * kBlockQ + i;
          // Rows past the batch take no candidates.
          tau[i] = row < params.num_q_tokens ? __ldg(params.tau + row) : cute::numeric_limits<float>::infinity();
        }
      }
    };
    // Row r of this warpgroup's group of kRows (rows kRows*g + r), by constant indices.
    const auto pick = [&](const auto* arr, const uint32_t r, const uint32_t rows_per_wg) {
      return math_warpgroup_idx != 0 ? arr[rows_per_wg + r] : arr[r];
    };

    if constexpr (Traits::kBase == 0) {
      const auto math_thread_idx = warp_idx * 32 + lane_idx;
      tmem_pipeline.advance(math_warpgroup_idx);
      float weights[kBlockQ][kNumHeads];
      float accum[Traits::kPairLoads ? 2 : 1][kNumHeads];

      Scheduler scheduler(params);
      uint32_t q_block_idx, kv_base, num_kv_splits;
      while (scheduler.template next_q_block<kFilter>(q_block_idx, kv_base, num_kv_splits, seq_k_start, seq_k_end)) {
        CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
        smem.full_q_barriers[q_stage_idx].wait(q_phase);
        load_tau(q_block_idx);
        if constexpr (kMode != kModeNoEpi) {
#pragma unroll
          for (uint32_t i = 0; i < kBlockQ; ++i) {
            const auto smem_weights_row = smem.smem_weights[q_stage_idx] + i * kNumWeightElementsPerRow;
#pragma unroll
            for (uint32_t j = 0; j < kNumHeads; ++j)
              weights[i][j] = ptx::ld_shared(smem_weights_row + j) * (j < kAluHeads ? 2.0f : 1.0f);
          }
        }

        for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++kv_split_idx) {
          const uint32_t kv_offset = kv_base + kv_split_idx * kSplitKV + math_thread_idx;

          CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
          smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
          float scale_kv = 0.0f;
          if constexpr (kMode != kModeNoEpi) scale_kv = ptx::ld_shared(smem.smem_sf_kv[kv_stage_idx] + math_thread_idx);

          CUTE_TIE_DECL(tmem_pipeline.advance(kNumMathWarpGroups), tmem_stage_idx, tmem_phase);
          smem.full_tmem_barriers[tmem_stage_idx].wait(tmem_phase);
          ptx::tcgen05_after_thread_sync();

          // Release KV smem only after UMMA commits TMEM; earlier release races TMA overwrite
          cutlass::arch::fence_view_async_shared();
          smem.empty_kv_barriers[kv_stage_idx].arrive();

          if constexpr (kMode == kModeNoEpi) {
            ptx::tcgen05_before_thread_sync();
            smem.empty_tmem_barriers[tmem_stage_idx].arrive();
            continue;
          }

          if constexpr (Traits::kPairLoads) {
#pragma unroll
            for (uint32_t i = 0; i < kBlockQ; i += 2) {
              const uint32_t tmem_addr = tmem_stage_idx * UMMA_N + i * kNumHeads;
              ptx::tmem_load_32dp32b<kNumHeads>(tmem_addr, reinterpret_cast<uint32_t*>(accum[0]));
              ptx::tmem_load_32dp32b<kNumHeads>(tmem_addr + kNumHeads, reinterpret_cast<uint32_t*>(accum[1]));
              cutlass::arch::fence_view_async_tmem_load();
              if (i + 2 == kBlockQ) {
                ptx::tcgen05_before_thread_sync();
                smem.empty_tmem_barriers[tmem_stage_idx].arrive();
              }
              const float r0 = dg_reduce<kAluHeads>(accum[0], weights[i]) * scale_kv;
              const float r1 = dg_reduce<kAluHeads>(accum[1], weights[i + 1]) * scale_kv;
#pragma unroll
              for (uint32_t r = 0; r < 2; ++r) {
                const uint32_t ii = i + r;
                handle(
                    q_block_idx,
                    ii,
                    ii,
                    seq_k_start[kFilter ? ii : 0],
                    seq_k_end[kFilter ? ii : 0] - seq_k_start[kFilter ? ii : 0],
                    tau[kFilter ? ii : 0],
                    kv_offset,
                    r == 0 ? r0 : r1);
              }
            }
          } else {
            // Filter: all rows' scores first, appends after; a vote and branch per row
            // between them would stop the rows' loads and FMA chains from overlapping.
            float results[kFilter ? kBlockQ : 1];
#pragma unroll
            for (uint32_t i = 0; i < kBlockQ; ++i) {
              uint32_t tmem_addr = tmem_stage_idx * UMMA_N + i * kNumHeads;
              ptx::tmem_load_32dp32b<kNumHeads / 2>(tmem_addr, reinterpret_cast<uint32_t*>(accum[0]));
              cutlass::arch::fence_view_async_tmem_load();
              ptx::tmem_load_32dp32b<kNumHeads / 2>(
                  tmem_addr + kNumHeads / 2, reinterpret_cast<uint32_t*>(accum[0] + kNumHeads / 2));
              cutlass::arch::fence_view_async_tmem_load();

              if (i == kBlockQ - 1) {
                ptx::tcgen05_before_thread_sync();
                smem.empty_tmem_barriers[tmem_stage_idx].arrive();
              }
              const float result = dg_reduce<kAluHeads>(accum[0], weights[i]) * scale_kv;
              if constexpr (kFilter) {
                results[i] = result;
              } else {
                handle(q_block_idx, i, i, 0, 0, 0.0f, kv_offset, result);
              }
            }
            if constexpr (kFilter) {
#pragma unroll
              for (uint32_t i = 0; i < kBlockQ; ++i)
                handle(q_block_idx, i, i, seq_k_start[i], seq_k_end[i] - seq_k_start[i], tau[i], kv_offset, results[i]);
            }
          }
        }

        flush_counts(q_block_idx, 0);
        cutlass::arch::fence_view_async_shared();
        smem.empty_q_barriers[q_stage_idx].arrive();
      }
    } else if constexpr (Traits::kBase == 5) {
      // Thread t of warpgroup g: TMEM lane t (key t of each 128-key half), row g.
      const uint32_t lane_key = (warp_idx % 4) * 32 + lane_idx;
      const uint32_t my_row = math_warpgroup_idx;
      float weights[kNumHeads];
#if FSTK_BF16R
      nv_bfloat162 w2[kNumHeads / 2];
#endif
      float accum[kNumHeads];
      // Filter: rows past the batch (or past the repair list) take nothing and publish nothing.
      const uint32_t valid_rows = params.num_rows_dev != nullptr
          ? cute::min(params.num_q_tokens, static_cast<uint32_t>(max(*params.num_rows_dev, 0)))
          : params.num_q_tokens;
      // kModeTau: the kTauKeep largest in-window sample scores this thread has seen, descending.
      float top[kTau ? kTauKeep : 1];
      // kModeTau: per-warpgroup partial sums, double-buffered across calls of wg_sum.
      __shared__ uint32_t s_wg_red[kTau ? 4 : 1][2][4];
      uint32_t red_parity = 0;
#if FSTK_TAUR4
      // K31PF_FSTK_TAUR4: one uint4 a warp, the same named barrier and double buffering as wg_sum (wg_sum is not called under the
      // word). Reuse: the buffer written by call k + 2 was last read in call k, before every reader arrived at call k + 1's barrier,
      // which the writer has passed.
      __shared__ uint4 s_wg_q[kTau ? 4 : 1][2][4];
      const auto wg_gather = [&](const uint4 v, uint4 (&o)[4]) {
        if (lane_idx == 0) s_wg_q[kTau ? my_row : 0][red_parity][warp_idx % 4] = v;
        asm volatile("bar.sync %0, 128;" ::"r"(kTauBarrierBase + my_row) : "memory");
#pragma unroll
        for (uint32_t w = 0; w < 4; ++w) o[w] = s_wg_q[kTau ? my_row : 0][red_parity][w];
        red_parity ^= 1;
      };
#endif
      const auto wg_sum = [&](uint32_t v) -> uint32_t {
        v = __reduce_add_sync(0xffffffffu, v);
        if (lane_idx == 0) s_wg_red[kTau ? my_row : 0][red_parity][warp_idx % 4] = v;
        asm volatile("bar.sync %0, 128;" ::"r"(kTauBarrierBase + my_row) : "memory");
        const uint32_t* s = s_wg_red[kTau ? my_row : 0][red_parity];
        red_parity ^= 1;
        return s[0] + s[1] + s[2] + s[3];
      };

      Scheduler scheduler(params);
      uint32_t q_block_idx, kv_base, num_kv_splits;
      while (scheduler.template next_q_block<kWindowed>(q_block_idx, kv_base, num_kv_splits, seq_k_start, seq_k_end)) {
        CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
        smem.full_q_barriers[q_stage_idx].wait(q_phase);
        load_tau(q_block_idx);
        const uint32_t row = q_block_idx * kBlockQ + my_row;
        uint32_t win_start = 0, win_len = 0;
        float row_tau = 0.0f;
        if constexpr (kWindowed) {
          // Constant indices only, so the per-row arrays stay in registers.
#pragma unroll
          for (uint32_t r = 0; r < kBlockQ; ++r) {
            if (my_row == r) {
              win_start = seq_k_start[r];
              win_len = seq_k_end[r] - seq_k_start[r];
              if constexpr (kFilter) row_tau = tau[r];
            }
          }
        }
        // Filter: this warp's count of the row (kModeFilter: may pass the cap, which sends the row
        // to the repair pass); kModeFilterCompact: its sub-list and exact-top-k threshold.
        uint64_t* sub_list = nullptr;
        uint32_t sub_n = 0;
        uint64_t row_thr = 0;
        uint32_t out_row = row;
#if FSTK_RSPLIT
        uint32_t col_off = 0;  // K31PF_FSTK_RSPLIT: segment start - row window start (the key column is rel + col_off)
#endif
        if constexpr (kCompact) {
          if (row < valid_rows) {
            out_row = params.row_map != nullptr ? static_cast<uint32_t>(__ldg(params.row_map + row)) : row;
#if FSTK_RSPLIT && FSTK_RSPLIT_MUTANT != 1
            // K31PF_FSTK_RSPLIT: row_map is [2 * rows]: out rows, then each compact row's key column base (its row's window start).
            if (params.row_map != nullptr)
              col_off = win_start - static_cast<uint32_t>(__ldg(params.row_map + params.num_q_tokens + row));
#endif
          } else {
            win_len = 0;
          }
          sub_list = params.cand_key + (static_cast<uint64_t>(out_row) * kNumSubLists5 + sub_idx) * params.cand_sub_cap;
        }
        if constexpr (kTau) {
#pragma unroll
          for (uint32_t j = 0; j < kTauKeep; ++j) top[j] = -cute::numeric_limits<float>::infinity();
        }
        // kModeFilter (main pass): one vote per 32 keys, stores only for survivors, no call in the
        // loop; a count past the cap marks the row for the repair pass.
#if FSTK_LSTORE
        // K31PF_FSTK_LSTORE: this warp's sub-list of the row (row and sub_idx are fixed for the q-block), the address his store
        // computes per key.
        uint64_t* const plain_list = params.cand_key + (static_cast<uint64_t>(row) * kNumSubLists5 + sub_idx) * params.cand_sub_cap;
#if FSTK_LSTORE_MUTANT == 3
        const uint32_t lanes_below = (2u << lane_idx) - 1u;
#else
        const uint32_t lanes_below = (1u << lane_idx) - 1u;
#endif
#endif
        const auto append_plain = [&](const uint32_t kv_offset, const float result) {
          const uint32_t rel = kv_offset - win_start;
          const bool take = rel < win_len and result >= row_tau;
          const uint32_t mask = __ballot_sync(0xffffffffu, take);
          if (mask != 0) {  // warp-uniform: most warps have no survivor and skip the rest
#if FSTK_LSTORE
            const uint32_t pos = sub_n + __popc(mask & lanes_below);
#if FSTK_LSTORE_MUTANT == 2
            const bool st = take;
#else
            const bool st = take and pos < params.cand_sub_cap;
#endif
            fstk_st_global_pred(plain_list + pos, (static_cast<uint64_t>(ordered_key2(result)) << 32) | static_cast<uint64_t>(~rel), st);
            sub_n += __popc(mask);
#else
            const uint32_t base = sub_n;
            sub_n = base + __popc(mask);
            if (take) {
              const uint32_t pos = base + __popc(mask & ((1u << lane_idx) - 1u));
              if (pos < params.cand_sub_cap)
                params.cand_key[(static_cast<uint64_t>(row) * kNumSubLists5 + sub_idx) * params.cand_sub_cap + pos] =
                    (static_cast<uint64_t>(ordered_key(result)) << 32) | static_cast<uint64_t>(~rel);
            }
#endif
          }
        };
        // kModeFilterCompact: appends one score per lane to the warp's sub-list if it can be in
        // the row's top-k; compacts first if the sub-list would overflow.
        const auto append = [&](const uint32_t kv_offset, const float result) {
          const uint32_t rel = kv_offset - win_start;
          const bool take0 = rel < win_len and result >= row_tau;
          if (__any_sync(0xffffffffu, take0)) {  // warp-uniform: most warps have no survivor
#if FSTK_RSPLIT
            const uint64_t key = (static_cast<uint64_t>(ordered_key(result)) << 32) | static_cast<uint64_t>(~(rel + col_off));
#else
            const uint64_t key = (static_cast<uint64_t>(ordered_key(result)) << 32) | static_cast<uint64_t>(~rel);
#endif
            bool take = take0 and key >= row_thr;
            uint32_t mask = __ballot_sync(0xffffffffu, take);
            if (mask != 0) {
              if (sub_n + __popc(mask) > params.cand_sub_cap) {
                const Compacted c =
                    fstk_compact(sub_list, sub_n, params.topk, params.cand_sub_cap - 64, params.stats);
                sub_n = c.n;
                row_thr = c.thr;
                row_tau = fmaxf(row_tau, ordered_key_to_float(static_cast<uint32_t>(row_thr >> 32)));
                take = take and key >= row_thr;
                mask = __ballot_sync(0xffffffffu, take);
              }
              const uint32_t pos = sub_n + __popc(mask & ((1u << lane_idx) - 1u));
              if (take and pos < params.cand_sub_cap) sub_list[pos] = key;
              // Never taken (fstk_compact always lands): a dropped key is counted, not written out of bounds.
              if (take and pos >= params.cand_sub_cap and params.stats != nullptr)
                atomicAdd(params.stats + kStatUnrepaired, 1ull);
              sub_n = cute::min(sub_n + __popc(mask), params.cand_sub_cap);
            }
          }
        };
        // kModeTau: keeps the thread's kTauKeep largest in-window samples.
        const auto keep_sample = [&](const uint32_t kv_offset, const float result) {
#if FSTK_TAUNV_MUTANT == 2
          float v = result;  // PLANT: the window mask dropped
#else
          float v = (kv_offset - win_start) < win_len ? result : -cute::numeric_limits<float>::infinity();
#endif
#if FSTK_TAUNV_MUTANT == 1
          if ((threadIdx.x & 31u) == 0u) v = -cute::numeric_limits<float>::infinity();  // PLANT: lane 0 never inserts
#endif
#if FSTK_TAUNV
          // K31PF_FSTK_TAUNV: the insertion on every sample, no warp vote (v <= top[kTauKeep - 1] leaves top[] as it is).
#pragma unroll
          for (uint32_t j = 0; j < kTauKeep; ++j) {
            const float hi = fmaxf(top[j], v);
            v = fminf(top[j], v);
            top[j] = hi;
          }
#else
          if (__any_sync(0xffffffffu, v > top[kTauKeep - 1])) {
#pragma unroll
            for (uint32_t j = 0; j < kTauKeep; ++j) {
              const float hi = fmaxf(top[j], v);
              v = fminf(top[j], v);
              top[j] = hi;
            }
          }
#endif
        };
        if constexpr (kMode != kModeNoEpi) {
          const auto smem_weights_row = smem.smem_weights[q_stage_idx] + my_row * kNumWeightElementsPerRow;
#pragma unroll
          for (uint32_t j = 0; j < kNumHeads; ++j)
            weights[j] = ptx::ld_shared(smem_weights_row + j) * (j < kAluHeads ? 2.0f : 1.0f);
#if FSTK_BF16R  // BF16 weights once a q-block (DeepGEMM takes them in BF16 from the host; RN both ways)
#pragma unroll
          for (uint32_t j = 0; j < kNumHeads / 2; ++j)
#if FSTK_BF16R_MUTANT == 2
            w2[j] = __halves2bfloat162(__float2bfloat16_rz(weights[2 * j]), __float2bfloat16_rz(weights[2 * j + 1]));
#else
            w2[j] = __floats2bfloat162_rn(weights[2 * j], weights[2 * j + 1]);
#endif
#endif
        }

        // K31PF_FSTK_RING3: the splits left over by blocks of 3 run first on this loop; the blocks follow it. (Under SFW part (b)
        // the math warps use no KV barrier, so kv_pipeline is dead here and the blocks do not advance it.)
        constexpr bool kRing3 = FSTK_RING3 != 0 and kMX and kSfwC and kWindowed and kNumTmemStages == 3 and kMmaPerSplit == 2;
        const uint32_t num_plain = kRing3 ? num_kv_splits % 3 : num_kv_splits;
        for (uint32_t kv_split_idx = 0; kv_split_idx < num_plain; ++kv_split_idx) {
          CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
          if constexpr (not kSfwC) smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);  // K31PF_FSTK_SFW (b): MX reads no KV smem here
          float scale_kv[kMmaPerSplit];
          float results[kWindowed ? kMmaPerSplit : 1];
#pragma unroll
          for (uint32_t h = 0; h < kMmaPerSplit; ++h)
            if constexpr (kMX)
              scale_kv[h] = 1.0f;  // FSTK_MX: the block scales are in the UMMA (DeepGEMM legacy l.575); x * 1.0f is exact
            else
              scale_kv[h] = kMode != kModeNoEpi ? ptx::ld_shared(smem.smem_sf_kv[kv_stage_idx] + h * UMMA_M + lane_key) : 0.0f;

#pragma unroll
          for (uint32_t h = 0; h < kMmaPerSplit; ++h) {
            CUTE_TIE_DECL(tmem_pipeline.advance(), tmem_stage_idx, tmem_phase);
#if FSTK_MR3_DELAY
            {  // K31PF_FSTK_MR3 unit only: a slow math side (timing only; no memory effect)
              const long long t0 = clock64();
              while (clock64() - t0 < static_cast<long long>(FSTK_MR3_DELAY)) {
              }
            }
#endif
            smem.full_tmem_barriers[tmem_stage_idx].wait(tmem_phase);
            ptx::tcgen05_after_thread_sync();
            if (h == kMmaPerSplit - 1) {
              // Every UMMA of the split has committed: the KV stage is free (K31PF_FSTK_SFW (b): the MMA warp's commit frees it).
              if constexpr (not kSfwC) {
                cutlass::arch::fence_view_async_shared();
                smem.empty_kv_barriers[kv_stage_idx].arrive();
              }
            }
            if constexpr (kMode == kModeNoEpi) {
              ptx::tcgen05_before_thread_sync();
              smem.empty_tmem_barriers[tmem_stage_idx].arrive();
              continue;
            }
            ptx::tmem_load_32dp32b<kNumHeads>(tmem_stage_idx * UMMA_N + my_row * kNumHeads, reinterpret_cast<uint32_t*>(accum));
            cutlass::arch::fence_view_async_tmem_load();
            ptx::tcgen05_before_thread_sync();
            smem.empty_tmem_barriers[tmem_stage_idx].arrive();
#if FSTK_BF16R  // MX launches alu_heads 0 only (host RuntimeCheck), so weights[] holds the served values
            const float result = dg_reduce_bf16(accum, w2) * scale_kv[h];
#else
            const float result = dg_reduce<kAluHeads>(accum, weights) * scale_kv[h];
#endif
            if constexpr (kWindowed) {
              results[h] = result;
            } else {
              handle(q_block_idx, my_row, 0, 0, 0, 0.0f, kv_base + kv_split_idx * kSplitKV + h * UMMA_M + lane_key, result);
            }
          }
          // Appends after both halves are scored (see the layout-0 path).
#pragma unroll
          for (uint32_t h = 0; h < kMmaPerSplit; ++h) {
            const uint32_t kv_offset = kv_base + kv_split_idx * kSplitKV + h * UMMA_M + lane_key;
            if constexpr (kCompact)
              append(kv_offset, results[h]);
            else if constexpr (kFilter)
              append_plain(kv_offset, results[h]);
            if constexpr (kTau) keep_sample(kv_offset, results[h]);
          }
        }
        if constexpr (kRing3) {
          // K31PF_FSTK_RING3: blocks of 3 splits = 6 halves = two turns of the 3-stage ring. RingPipeline::advance returns the pair
          // before the step and flips the phase on wrap, so turn 1 sees (r_stage[s], r_par[s]) and turn 2 (r_stage[s], r_par[s] ^ 1),
          // and after 6 steps the ring is back at the pair it began with: tmem_pipeline keeps its value across the blocks.
          RingPipeline<kNumTmemStages> ring = tmem_pipeline;
          uint32_t r_stage[3], r_par[3], r_col[3];
#pragma unroll
          for (uint32_t s = 0; s < 3; ++s) {
            CUTE_TIE_DECL(ring.advance(), ring_stage, ring_phase);
            r_stage[s] = ring_stage;
            r_par[s] = ring_phase;
            r_col[s] = ring_stage * UMMA_N + my_row * kNumHeads;
          }
#if FSTK_RING3_MUTANT == 2
          r_col[1] = r_col[0];  // PLANT: stage 1's accumulator read from stage 0's columns
#endif
#if FSTK_LDP
#if !FSTK_BF16R || !FSTK_MR3 || FSTK_RING3_MUTANT == 1 || FSTK_RING3_MUTANT == 3 || FSTK_MR3_DELAY
#error "K31PF_FSTK_LDP: the served BF16R + MR3 ring-block form only (no RING3 plants 1 / 3, no MR3 delay)"
#endif
          if constexpr (!kCompact) {  // K31PF_FSTK_LDP (kit/ldp2 LDP32); the compact mode keeps today's loop (spill)
#if FSTK_LDPL
#if FSTK_LDP_MUTANT
#error "K31PF_FSTK_LDPL: no LDP plants under LDPL"
#endif
          // K31PF_FSTK_LDPL (LDP-LEAN, prefill-k PFKG210.4 sass5): the LDP loop below with the same waits, TMEM loads, fences and
          // arrives in the same order; only the ring indices change form. The ring copy above gives slot s the pair
          // ((S0 + s) % 3, r_par[0] ^ (S0 + s >= 3)) with S0 = r_stage[0] (RingPipeline::advance flips the phase on the 2 -> 0
          // wrap), so one specialization per S0 makes every stage index a constant and keeps only r_par[0] and the column base live
          // in the loop (sass4: LDP re-derived the ring in the loop each pass, +14 uniform +6 address instructions).
          const uint32_t ldpl_ph0 = r_par[0];
          const uint32_t ldpl_col0 = r_col[0] - r_stage[0] * UMMA_N;  // my_row * kNumHeads
          const auto ldpl_run = [&](auto s0c) {
            constexpr uint32_t S0 = decltype(s0c)::value;
#if FSTK_LDPL_CHECK
#pragma unroll
            for (uint32_t s = 0; s < 3; ++s) {  // unit build only: the static ring must equal the dynamic one (fail closed)
              const uint32_t st = (S0 + s) % 3;
              if (r_stage[s] != st or r_par[s] != (ldpl_ph0 ^ (S0 + s >= 3 ? 1u : 0u)) or r_col[s] != st * UMMA_N + ldpl_col0)
                __trap();
            }
#endif
            if (num_plain < num_kv_splits) {  // prologue: half 0 of the first block (slot 0, turn 1), as LDP
              smem.full_tmem_barriers[S0].wait(ldpl_ph0);
              ptx::tcgen05_after_thread_sync();
              ptx::tmem_load_32dp32b<kNumHeads>(S0 * UMMA_N + ldpl_col0, reinterpret_cast<uint32_t*>(accum));
              cutlass::arch::fence_view_async_tmem_load();
              ptx::tcgen05_before_thread_sync();
              smem.empty_tmem_barriers[S0].arrive();
            }
            for (uint32_t kv_split_idx = num_plain; kv_split_idx < num_kv_splits; kv_split_idx += 3) {
              const bool ldp_more = kv_split_idx + 3 < num_kv_splits;  // warp-uniform: another block follows
#pragma unroll
              for (uint32_t k = 0; k < 6; ++k) {  // half k of the block (a constant after unrolling)
                const uint32_t kn = (k + 1) % 6;  // the next half, or half 0 of the next block (same stage / parity pair)
                const uint32_t sn = kn % 3;
                const uint32_t stn = (S0 + sn) % 3;  // a constant after unrolling
#if FSTK_LDPL_MUTANT == 1
                const uint32_t parn = ldpl_ph0 ^ (kn / 3);  // PLANT: the 2 -> 0 wrap flip dropped
#else
                const uint32_t parn = ldpl_ph0 ^ ((S0 + sn >= 3 ? 1u : 0u) ^ (kn / 3));
#endif
                const bool next = k < 5 or ldp_more;
                const float scale_one = 1.0f;  // the existing loop's scale_kv[h] under MX (x * 1.0f is exact)
                const float result = dg_reduce_bf16(accum, w2) * scale_one;
                if (next) {
                  smem.full_tmem_barriers[stn].wait(parn);
                  ptx::tcgen05_after_thread_sync();
#if FSTK_LDPL_MUTANT == 2
                  ptx::tmem_load_32dp32b<kNumHeads>((stn * UMMA_N + ldpl_col0) ^ kNumHeads, reinterpret_cast<uint32_t*>(accum));  // PLANT
#else
                  ptx::tmem_load_32dp32b<kNumHeads>(stn * UMMA_N + ldpl_col0, reinterpret_cast<uint32_t*>(accum));
#endif
                }
                const uint32_t kv_offset = kv_base + (kv_split_idx + k / kMmaPerSplit) * kSplitKV + (k % kMmaPerSplit) * UMMA_M + lane_key;
                if constexpr (kCompact)
                  append(kv_offset, result);
                else if constexpr (kFilter)
                  append_plain(kv_offset, result);
                if constexpr (kTau) keep_sample(kv_offset, result);
                if (next) {
                  cutlass::arch::fence_view_async_tmem_load();
                  ptx::tcgen05_before_thread_sync();
                  smem.empty_tmem_barriers[stn].arrive();
                }
              }
            }
          };
          if (r_stage[0] == 0)
            ldpl_run(cute::Int<0>{});
          else if (r_stage[0] == 1)
            ldpl_run(cute::Int<1>{});
          else
            ldpl_run(cute::Int<2>{});
#else
          // ldp2 LDP32 prologue: half 0 of the first block, today's per-stage sequence.
          if (num_plain < num_kv_splits) {
            smem.full_tmem_barriers[r_stage[0]].wait(r_par[0]);
            ptx::tcgen05_after_thread_sync();
            ptx::tmem_load_32dp32b<kNumHeads>(r_col[0], reinterpret_cast<uint32_t*>(accum));
            cutlass::arch::fence_view_async_tmem_load();
            ptx::tcgen05_before_thread_sync();
            smem.empty_tmem_barriers[r_stage[0]].arrive();
          }
          for (uint32_t kv_split_idx = num_plain; kv_split_idx < num_kv_splits; kv_split_idx += 3) {
            const bool ldp_more = kv_split_idx + 3 < num_kv_splits;  // warp-uniform: another block follows
#pragma unroll
            for (uint32_t k = 0; k < 6; ++k) {  // half k of the block (a constant after unrolling)
              const uint32_t kn = (k + 1) % 6;  // the next half: k + 1 here, or half 0 of the next block (same stage / parity pair)
              const uint32_t sn = kn % 3;
#if FSTK_LDP_MUTANT == 2
              const uint32_t parn = r_par[sn];  // PLANT: turn 2 not flipped
#else
              const uint32_t parn = r_par[sn] ^ (kn / 3);
#endif
              const bool next = k < 5 or ldp_more;
              const float scale_one = 1.0f;  // the existing loop's scale_kv[h] under MX (x * 1.0f is exact)
              const float result = dg_reduce_bf16(accum, w2) * scale_one;
              if (next) {
                smem.full_tmem_barriers[r_stage[sn]].wait(parn);
                ptx::tcgen05_after_thread_sync();
#if FSTK_LDP_MUTANT == 1
                ptx::tmem_load_32dp32b<kNumHeads>(r_col[sn] ^ kNumHeads, reinterpret_cast<uint32_t*>(accum));  // PLANT
#else
                ptx::tmem_load_32dp32b<kNumHeads>(r_col[sn], reinterpret_cast<uint32_t*>(accum));
#endif
              }
              const uint32_t kv_offset = kv_base + (kv_split_idx + k / kMmaPerSplit) * kSplitKV + (k % kMmaPerSplit) * UMMA_M + lane_key;
              if constexpr (kCompact)
                append(kv_offset, result);
              else if constexpr (kFilter)
                append_plain(kv_offset, result);
              if constexpr (kTau) keep_sample(kv_offset, result);
              if (next) {
                cutlass::arch::fence_view_async_tmem_load();
                ptx::tcgen05_before_thread_sync();
                smem.empty_tmem_barriers[r_stage[sn]].arrive();
              }
            }
          }
#endif  // FSTK_LDPL
          } else {
          for (uint32_t kv_split_idx = num_plain; kv_split_idx < num_kv_splits; kv_split_idx += 3) {
#pragma unroll
            for (uint32_t j = 0; j < 3; ++j) {
              float results[kMmaPerSplit];
#pragma unroll
              for (uint32_t h = 0; h < kMmaPerSplit; ++h) {
                const uint32_t k = j * kMmaPerSplit + h;  // half of the block, 0..5 (a constant after unrolling)
                const uint32_t s = k % 3;
#if FSTK_RING3_MUTANT == 1
                const uint32_t par = r_par[s];  // PLANT: turn 2 waits with turn 1's parity
#else
                const uint32_t par = r_par[s] ^ (k / 3);
#endif
#if FSTK_MR3_DELAY
                {  // K31PF_FSTK_MR3 unit only: a slow math side (timing only; no memory effect)
                  const long long t0 = clock64();
                  while (clock64() - t0 < static_cast<long long>(FSTK_MR3_DELAY)) {
                  }
                }
#endif
                smem.full_tmem_barriers[r_stage[s]].wait(par);
                ptx::tcgen05_after_thread_sync();
                ptx::tmem_load_32dp32b<kNumHeads>(r_col[s], reinterpret_cast<uint32_t*>(accum));
                cutlass::arch::fence_view_async_tmem_load();
                ptx::tcgen05_before_thread_sync();
                smem.empty_tmem_barriers[r_stage[s]].arrive();
                const float scale_one = 1.0f;  // the existing loop's scale_kv[h] under MX (x * 1.0f is exact)
#if FSTK_BF16R
                results[h] = dg_reduce_bf16(accum, w2) * scale_one;
#else
                results[h] = dg_reduce<kAluHeads>(accum, weights) * scale_one;
#endif
              }
#if FSTK_RING3_MUTANT == 3
              const uint32_t split = kv_split_idx - num_plain + j;  // PLANT: offsets ignore the left-over splits
#else
              const uint32_t split = kv_split_idx + j;
#endif
#pragma unroll
              for (uint32_t h = 0; h < kMmaPerSplit; ++h) {
                const uint32_t kv_offset = kv_base + split * kSplitKV + h * UMMA_M + lane_key;
                if constexpr (kCompact)
                  append(kv_offset, results[h]);
                else if constexpr (kFilter)
                  append_plain(kv_offset, results[h]);
                if constexpr (kTau) keep_sample(kv_offset, results[h]);
              }
            }
          }
          }
#else
          for (uint32_t kv_split_idx = num_plain; kv_split_idx < num_kv_splits; kv_split_idx += 3) {
#pragma unroll
            for (uint32_t j = 0; j < 3; ++j) {
              float results[kMmaPerSplit];
#pragma unroll
              for (uint32_t h = 0; h < kMmaPerSplit; ++h) {
                const uint32_t k = j * kMmaPerSplit + h;  // half of the block, 0..5 (a constant after unrolling)
                const uint32_t s = k % 3;
#if FSTK_RING3_MUTANT == 1
                const uint32_t par = r_par[s];  // PLANT: turn 2 waits with turn 1's parity
#else
                const uint32_t par = r_par[s] ^ (k / 3);
#endif
#if FSTK_MR3_DELAY
                {  // K31PF_FSTK_MR3 unit only: a slow math side (timing only; no memory effect)
                  const long long t0 = clock64();
                  while (clock64() - t0 < static_cast<long long>(FSTK_MR3_DELAY)) {
                  }
                }
#endif
                smem.full_tmem_barriers[r_stage[s]].wait(par);
                ptx::tcgen05_after_thread_sync();
                ptx::tmem_load_32dp32b<kNumHeads>(r_col[s], reinterpret_cast<uint32_t*>(accum));
                cutlass::arch::fence_view_async_tmem_load();
                ptx::tcgen05_before_thread_sync();
                smem.empty_tmem_barriers[r_stage[s]].arrive();
                const float scale_one = 1.0f;  // the existing loop's scale_kv[h] under MX (x * 1.0f is exact)
#if FSTK_BF16R
                results[h] = dg_reduce_bf16(accum, w2) * scale_one;
#else
                results[h] = dg_reduce<kAluHeads>(accum, weights) * scale_one;
#endif
              }
#if FSTK_RING3_MUTANT == 3
              const uint32_t split = kv_split_idx - num_plain + j;  // PLANT: offsets ignore the left-over splits
#else
              const uint32_t split = kv_split_idx + j;
#endif
#pragma unroll
              for (uint32_t h = 0; h < kMmaPerSplit; ++h) {
                const uint32_t kv_offset = kv_base + split * kSplitKV + h * UMMA_M + lane_key;
                if constexpr (kCompact)
                  append(kv_offset, results[h]);
                else if constexpr (kFilter)
                  append_plain(kv_offset, results[h]);
                if constexpr (kTau) keep_sample(kv_offset, results[h]);
              }
            }
          }
#endif  // FSTK_LDP
        }

        if constexpr (kFilter) {
          if (lane_idx == 0 and row < valid_rows)
            params.cand_count[out_row * kNumSubLists5 + sub_idx] = static_cast<int32_t>(sub_n);
        }
        if constexpr (kTau) {
          // tau = the largest T with at least rank kept samples >= T (bisection on the ordered key).
          constexpr uint32_t kNegInfKey = 0x007FFFFFu;  // ordered_key(-inf)
          uint32_t keys[kTauKeep];
          uint32_t real = 0;
#pragma unroll
          for (uint32_t j = 0; j < kTauKeep; ++j) {
            keys[j] = ordered_key(top[j]);
            real += keys[j] > kNegInfKey;
          }
#if FSTK_TSPLIT
          // K31PF_FSTK_TSPLIT: no select here. Thread t of the row's warpgroup stores its kTauKeep kept keys, sorted descending, as 2 x uint4 at
          // key word (row * 128 + t) * 8 of the dump (params.cand_key); fstk_tau_select_kernel reads them after this grid completes
          // (next launch on the stream, PDL off). Rows past num_q_tokens store nothing; every row below it is in exactly one q-block.
          static_assert(kTauKeep == 8, "the key dump is 2 x uint4 a thread");
          (void)real;
          if (row < params.num_q_tokens) {
            uint4* const tsplit_dst = reinterpret_cast<uint4*>(params.cand_key) +
                                      (static_cast<uint64_t>(row) * 128u + (warp_idx % 4) * 32u + lane_idx) * 2u;
            {  // descending by key (TAUR4's 19-comparator network), so the dump holds one sorted run a thread
              const auto cas = [](uint32_t& a, uint32_t& b) {
                const uint32_t h = a > b ? a : b;
                b = a > b ? b : a;
                a = h;
              };
              cas(keys[0], keys[2]); cas(keys[1], keys[3]); cas(keys[4], keys[6]); cas(keys[5], keys[7]);
              cas(keys[0], keys[4]); cas(keys[1], keys[5]); cas(keys[2], keys[6]); cas(keys[3], keys[7]);
              cas(keys[0], keys[1]); cas(keys[2], keys[3]); cas(keys[4], keys[5]); cas(keys[6], keys[7]);
              cas(keys[2], keys[4]); cas(keys[3], keys[5]);
              cas(keys[1], keys[4]); cas(keys[3], keys[6]);
              cas(keys[1], keys[2]); cas(keys[3], keys[4]); cas(keys[5], keys[6]);
            }
            tsplit_dst[0] = make_uint4(keys[0], keys[1], keys[2], keys[3]);
#if FSTK_TSPLIT_MUTANT == 2
            tsplit_dst[1] = make_uint4(keys[4], keys[5], keys[6], kNegInfKey);  // PLANT: the 8th key dropped
#else
            tsplit_dst[1] = make_uint4(keys[4], keys[5], keys[6], keys[7]);
#endif
          }
#elif FSTK_TAUR4
          // K31PF_FSTK_TAUR4. Bounds (j = ceil(rank / 128) - 1, rank <= 128 * kTauKeep; each thread's kept keys sorted descending):
          // every thread has j + 1 keys >= its j-th, so count(>= min over threads) >= 128 (j + 1) >= rank; a key above the max over
          // threads is one of a thread's first j, so count(> max) <= 128 j < rank. So T is in [max(min, -inf key + 1), max]
          // (count(>= -inf key + 1) = total >= rank covers a min of -inf). Rounds keep the invariant count(>= lo) >= rank,
          // count(> hi) < rank: three thresholds m1 <= m2 <= m3 in [lo, hi] (m3 > lo), keep the quarter that holds T. Every thread
          // of the warpgroup reads the same words, so all run the same rounds.
          const bool tau_narrow = params.rank >= 1 and params.rank <= 128u * kTauKeep;
          const uint32_t tau_j = tau_narrow ? (params.rank - 1) / 128u : 0u;
          static_assert(kTauKeep == 8, "the sort network is for 8 keys");
          uint32_t sk[kTauKeep];
#pragma unroll
          for (uint32_t j = 0; j < kTauKeep; ++j) sk[j] = keys[j];
          {  // descending by key (19-comparator network): top[] is sorted by value, and +0 / -0 may sit in either order
            const auto cas = [](uint32_t& a, uint32_t& b) {
              const uint32_t h = a > b ? a : b;
              b = a > b ? b : a;
              a = h;
            };
            cas(sk[0], sk[2]); cas(sk[1], sk[3]); cas(sk[4], sk[6]); cas(sk[5], sk[7]);
            cas(sk[0], sk[4]); cas(sk[1], sk[5]); cas(sk[2], sk[6]); cas(sk[3], sk[7]);
            cas(sk[0], sk[1]); cas(sk[2], sk[3]); cas(sk[4], sk[5]); cas(sk[6], sk[7]);
            cas(sk[2], sk[4]); cas(sk[3], sk[5]);
            cas(sk[1], sk[4]); cas(sk[3], sk[6]);
            cas(sk[1], sk[2]); cas(sk[3], sk[4]); cas(sk[5], sk[6]);
          }
          uint32_t kj = sk[0];
#pragma unroll
          for (uint32_t j = 1; j < kTauKeep; ++j)
            if (j == tau_j) kj = sk[j];
          uint4 wv[4];
          wg_gather(make_uint4(__reduce_add_sync(0xffffffffu, real), __reduce_min_sync(0xffffffffu, kj),
                               __reduce_max_sync(0xffffffffu, kj), 0u), wv);
          const uint32_t total = wv[0].x + wv[1].x + wv[2].x + wv[3].x;
          uint32_t lo = 0;
          if (total >= params.rank) {
            const uint32_t b_min = cute::min(cute::min(wv[0].y, wv[1].y), cute::min(wv[2].y, wv[3].y));
            const uint32_t b_max = cute::max(cute::max(wv[0].z, wv[1].z), cute::max(wv[2].z, wv[3].z));
            lo = tau_narrow ? cute::max(b_min, kNegInfKey + 1) : kNegInfKey + 1;
#if FSTK_TAUR4_MUTANT == 2
            uint32_t hi = tau_narrow ? b_min : 0xFFFFFFFFu;  // PLANT: upper bound = the min
#else
            uint32_t hi = tau_narrow ? b_max : 0xFFFFFFFFu;
#endif
#if FSTK_TAUR4_MUTANT == 3
            const uint32_t need = params.rank + 1;  // PLANT: strict count
#else
            const uint32_t need = params.rank;
#endif
#pragma unroll 1
            while (lo < hi) {
              const uint64_t q = static_cast<uint64_t>(hi - lo) + 1;  // >= 2
              const uint32_t m1 = lo + static_cast<uint32_t>(q >> 2);
              const uint32_t m2 = lo + static_cast<uint32_t>(q >> 1);
              const uint32_t m3 = lo + static_cast<uint32_t>((3 * q) >> 2);
              uint32_t c = 0;  // per thread <= 8 a field, per warp <= 256: fields 10 bits apart do not carry
#pragma unroll
              for (uint32_t j = 0; j < kTauKeep; ++j)
                c += (keys[j] >= m1 ? 1u : 0u) + (keys[j] >= m2 ? (1u << 10) : 0u) + (keys[j] >= m3 ? (1u << 20) : 0u);
              wg_gather(make_uint4(__reduce_add_sync(0xffffffffu, c), 0u, 0u, 0u), wv);
              const uint32_t s01 = wv[0].x + wv[1].x, s23 = wv[2].x + wv[3].x;  // <= 512 a field
              const uint32_t c1 = (s01 & 1023u) + (s23 & 1023u);
#if FSTK_TAUR4_MUTANT == 1
              const uint32_t c2 = c1;  // PLANT: the middle count from the first field
#else
              const uint32_t c2 = ((s01 >> 10) & 1023u) + ((s23 >> 10) & 1023u);
#endif
              const uint32_t c3 = ((s01 >> 20) & 1023u) + ((s23 >> 20) & 1023u);
              if (c3 >= need) {
                lo = m3;
              } else if (c2 >= need) {
                lo = m2;
                hi = m3 - 1;
              } else if (c1 >= need) {
                lo = m1;
                hi = m2 - 1;
              } else {
                hi = m1 - 1;
              }
            }
          }
#else
          const uint32_t total = wg_sum(real);
          uint32_t lo = 0;
          if (total >= params.rank) {
            lo = kNegInfKey + 1;
            uint32_t hi = 0xFFFFFFFFu;
#pragma unroll 1
            while (lo < hi) {
              const uint32_t mid = lo + (hi - lo + 1) / 2;
              uint32_t c = 0;
#pragma unroll
              for (uint32_t j = 0; j < kTauKeep; ++j) c += keys[j] >= mid;
              if (wg_sum(c) >= params.rank)
                lo = mid;
              else
                hi = mid - 1;
            }
          }
#endif  // FSTK_TAUR4
#if !FSTK_TSPLIT
          if (warp_idx % 4 == 0 and lane_idx == 0 and row < params.num_q_tokens) {
            const int32_t len = __ldg(params.lengths + row);
            float t = ordered_key_to_float(lo);
            if (len <= static_cast<int32_t>(params.topk))
              t = cute::numeric_limits<float>::infinity();
            else if (len <= static_cast<int32_t>(params.keep_all) or total < params.rank)
              t = -cute::numeric_limits<float>::infinity();
            params.tau_out[row] = t;
          }
#endif  // !FSTK_TSPLIT
        }
        cutlass::arch::fence_view_async_shared();
        smem.empty_q_barriers[q_stage_idx].arrive();
      }
    } else {
      // Thread t of warpgroup g: TMEM lane t (key t of each 128-key MMA), rows kRows*g + r.
      constexpr uint32_t kRows = kBlockQ / 2;
      const uint32_t lane_key = (warp_idx % 4) * 32 + lane_idx;
      const uint32_t row0 = kRows * math_warpgroup_idx;
      float weights[kRows][kNumHeads];
      float accum[(Traits::kBase == 1 or Traits::kPairLoads) ? 2 : 1][kNumHeads];

      Scheduler scheduler(params);
      uint32_t q_block_idx, kv_base, num_kv_splits;
      while (scheduler.template next_q_block<kFilter>(q_block_idx, kv_base, num_kv_splits, seq_k_start, seq_k_end)) {
        CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
        smem.full_q_barriers[q_stage_idx].wait(q_phase);
        load_tau(q_block_idx);
        uint32_t win_start[kRows] = {}, win_len[kRows] = {};
        float row_tau[kRows] = {};
        if constexpr (kFilter) {
#pragma unroll
          for (uint32_t r = 0; r < kRows; ++r) {
            win_start[r] = pick(seq_k_start, r, kRows);
            win_len[r] = pick(seq_k_end, r, kRows) - win_start[r];
            row_tau[r] = pick(tau, r, kRows);
          }
        }
        if constexpr (kMode != kModeNoEpi) {
#pragma unroll
          for (uint32_t r = 0; r < kRows; ++r) {
            const auto smem_weights_row = smem.smem_weights[q_stage_idx] + (row0 + r) * kNumWeightElementsPerRow;
#pragma unroll
            for (uint32_t j = 0; j < kNumHeads; ++j)
              weights[r][j] = ptx::ld_shared(smem_weights_row + j) * (j < kAluHeads ? 2.0f : 1.0f);
          }
        }

        for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++kv_split_idx) {
          CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
          smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
          float scale_kv[kMmaPerSplit];
#pragma unroll
          for (uint32_t h = 0; h < kMmaPerSplit; ++h)
            if constexpr (kMX)
              scale_kv[h] = 1.0f;  // FSTK_MX: the block scales are in the UMMA (DeepGEMM legacy l.575); x * 1.0f is exact
            else
              scale_kv[h] = kMode != kModeNoEpi ? ptx::ld_shared(smem.smem_sf_kv[kv_stage_idx] + h * UMMA_M + lane_key) : 0.0f;

#pragma unroll
          for (uint32_t h = 0; h < kMmaPerSplit; ++h) {
            CUTE_TIE_DECL(tmem_pipeline.advance(), tmem_stage_idx, tmem_phase);
            smem.full_tmem_barriers[tmem_stage_idx].wait(tmem_phase);
            ptx::tcgen05_after_thread_sync();
            if (h == kMmaPerSplit - 1) {
              // Every UMMA of the split has committed: the KV stage is free.
              cutlass::arch::fence_view_async_shared();
              smem.empty_kv_barriers[kv_stage_idx].arrive();
            }
            if constexpr (kMode == kModeNoEpi) {
              ptx::tcgen05_before_thread_sync();
              smem.empty_tmem_barriers[tmem_stage_idx].arrive();
              continue;
            }
            const uint32_t tmem_addr = tmem_stage_idx * UMMA_N + row0 * kNumHeads;
            const uint32_t kv_offset = kv_base + kv_split_idx * kSplitKV + h * UMMA_M + lane_key;
            if constexpr (Traits::kBase == 1) {
              ptx::tmem_load_32dp32b<kNumHeads>(tmem_addr, reinterpret_cast<uint32_t*>(accum[0]));
              ptx::tmem_load_32dp32b<kNumHeads>(tmem_addr + kNumHeads, reinterpret_cast<uint32_t*>(accum[1]));
              cutlass::arch::fence_view_async_tmem_load();
              ptx::tcgen05_before_thread_sync();
              smem.empty_tmem_barriers[tmem_stage_idx].arrive();
              const float r0 = dg_reduce<kAluHeads>(accum[0], weights[0]) * scale_kv[h];
              const float r1 = dg_reduce<kAluHeads>(accum[1], weights[1]) * scale_kv[h];
              handle(q_block_idx, row0, 0, win_start[0], win_len[0], row_tau[0], kv_offset, r0);
              handle(q_block_idx, row0 + 1, 1, win_start[1], win_len[1], row_tau[1], kv_offset, r1);
            } else if constexpr (Traits::kPairLoads) {
#pragma unroll
              for (uint32_t r = 0; r < kRows; r += 2) {
                const uint32_t addr = tmem_addr + r * kNumHeads;
                ptx::tmem_load_32dp32b<kNumHeads>(addr, reinterpret_cast<uint32_t*>(accum[0]));
                ptx::tmem_load_32dp32b<kNumHeads>(addr + kNumHeads, reinterpret_cast<uint32_t*>(accum[1]));
                cutlass::arch::fence_view_async_tmem_load();
                if (r + 2 == kRows) {
                  ptx::tcgen05_before_thread_sync();
                  smem.empty_tmem_barriers[tmem_stage_idx].arrive();
                }
                const float r0 = dg_reduce<kAluHeads>(accum[0], weights[r]) * scale_kv[h];
                const float r1 = dg_reduce<kAluHeads>(accum[1], weights[r + 1]) * scale_kv[h];
                handle(q_block_idx, row0 + r, r, win_start[r], win_len[r], row_tau[r], kv_offset, r0);
                handle(q_block_idx, row0 + r + 1, r + 1, win_start[r + 1], win_len[r + 1], row_tau[r + 1], kv_offset, r1);
              }
            } else {
              // DeepGEMM's per-row load pattern over this warpgroup's rows; filter appends deferred.
              float results[kFilter ? kRows : 1];
#pragma unroll
              for (uint32_t r = 0; r < kRows; ++r) {
                const uint32_t addr = tmem_addr + r * kNumHeads;
                ptx::tmem_load_32dp32b<kNumHeads / 2>(addr, reinterpret_cast<uint32_t*>(accum[0]));
                cutlass::arch::fence_view_async_tmem_load();
                ptx::tmem_load_32dp32b<kNumHeads / 2>(addr + kNumHeads / 2, reinterpret_cast<uint32_t*>(accum[0] + kNumHeads / 2));
                cutlass::arch::fence_view_async_tmem_load();
                if (r == kRows - 1) {
                  ptx::tcgen05_before_thread_sync();
                  smem.empty_tmem_barriers[tmem_stage_idx].arrive();
                }
                const float result = dg_reduce<kAluHeads>(accum[0], weights[r]) * scale_kv[h];
                if constexpr (kFilter) {
                  results[r] = result;
                } else {
                  handle(q_block_idx, row0 + r, r, 0, 0, 0.0f, kv_offset, result);
                }
              }
              if constexpr (kFilter) {
#pragma unroll
                for (uint32_t r = 0; r < kRows; ++r)
                  handle(q_block_idx, row0 + r, r, win_start[r], win_len[r], row_tau[r], kv_offset, results[r]);
              }
            }
          }
        }

        flush_counts(q_block_idx, row0);
        cutlass::arch::fence_view_async_shared();
        smem.empty_q_barriers[q_stage_idx].arrive();
      }
    }

    if constexpr (kMode == kModeNoStore) {
      // Keeps the arithmetic alive; never true for finite inputs.
      if (sink_acc == 1.2345e-38f) params.sink[0] = sink_acc;
    }

    cutlass::arch::NamedBarrier(kNumMathThreads, 0).sync();
    if (warp_idx == 0) cute::TMEM::Allocator1Sm().free(0, kNumTmemCols);
  }
#endif
}


// ---------------------------------------------------------------------------
// Exact selection over the candidate lists
// ---------------------------------------------------------------------------

// One radix step: the bin (counted from the top) holding the remaining-th largest key.
// Warp 0 scans kBins histogram bins, kBins/32 per lane; publishes {bin, count above it}.
template <uint32_t kBins>
CUTLASS_DEVICE void radix_pick_bin(const uint32_t* hist, uint32_t remaining, uint32_t* s_bin, uint32_t* s_above) {
  constexpr uint32_t kPer = kBins / 32;
  const uint32_t lane = threadIdx.x;
  if (lane >= 32) return;
  uint32_t lsum = 0;
#pragma unroll 8
  for (uint32_t b = 0; b < kPer; ++b) lsum += hist[kBins - 1 - (lane * kPer + b)];
  uint32_t incl = lsum;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= static_cast<uint32_t>(o)) incl += v;
  }
  uint32_t above = incl - lsum;
  if (above < remaining and above + lsum >= remaining) {
#pragma unroll 1
    for (uint32_t b = 0; b < kPer; ++b) {
      const uint32_t c = hist[kBins - 1 - (lane * kPer + b)];
      if (above + c >= remaining) {
        *s_bin = kBins - 1 - (lane * kPer + b);
        *s_above = above;
        break;
      }
      above += c;
    }
  }
}

constexpr uint32_t kSelectThreads = 256;
constexpr uint32_t kSelectWarps = kSelectThreads / 32;
// Keys a row may hold in the select kernel's shared memory: 64 KiB for the main select (several
// CTAs per SM), 128 KiB for the repair select (rows of up to 4 full sub-lists). A row with more
// candidates reads them from global memory in every radix step.
constexpr uint32_t kSelectMaxKeys = 8192;
constexpr uint32_t kSelectRepairKeys = 16384;
#if FSTK_RSPLIT
constexpr uint32_t kRsplitSMax = 64;  // K31PF_FSTK_RSPLIT: most segments a listed row
static_assert(kSelectThreads >= 4 * kRsplitSMax, "K31PF_FSTK_RSPLIT: one sub-list count a select thread");
static_assert((1u << FSTK_RSPLIT_B0) * 4u <= kSelectMaxKeys * 8u, "K31PF_FSTK_RSPLIT v0.2: pass B's histogram lives in the key smem");

// K31PF_FSTK_RSPLIT v0.2: f(key, active, position in sub-list order) for every key slot of a repair row's nsub sub-lists. Warp w takes
// sub-lists w, w + 8, ... two at a time; each lane loads kU 16-byte key pairs from each (16 keys a lane in flight), so the reads coalesce
// and need no search. Loop bounds are warp-uniform, so f may use warp collectives (inactive slots pass active = false). The pair past an
// odd count is read but inactive (cand_sub_cap is even and a count never exceeds it here, so the read stays inside the sub-list).
template <typename Fn>
CUTLASS_DEVICE void rsplit_for_keys(const uint64_t* row_keys, const uint32_t* s_off, const uint32_t nsub, const uint32_t cap,
                                    const uint32_t warp, const uint32_t lane, Fn&& f) {
  constexpr uint32_t kU = 4;
  constexpr uint32_t kStep = 64 * kU;  // keys a sub-list a step
#pragma unroll 1
  for (uint32_t a = warp; a < nsub; a += 2 * kSelectWarps) {
    const uint32_t b = a + kSelectWarps;
    const uint32_t oa = s_off[a], ca = s_off[a + 1] - oa;
    const uint32_t ob = b < nsub ? s_off[b] : 0u, cb = b < nsub ? s_off[b + 1] - ob : 0u;
    const ulonglong2* pa = reinterpret_cast<const ulonglong2*>(row_keys + static_cast<uint64_t>(a) * cap);
    const ulonglong2* pb = reinterpret_cast<const ulonglong2*>(row_keys + static_cast<uint64_t>(b < nsub ? b : a) * cap);
    const uint32_t cm = ca > cb ? ca : cb;
#pragma unroll 1
    for (uint32_t t0 = 0; t0 < cm; t0 += kStep) {
      ulonglong2 va[kU], vb[kU];
#pragma unroll
      for (uint32_t u = 0; u < kU; ++u) {
        const uint32_t t = t0 + 2 * (u * 32 + lane);
        va[u] = t < ca ? __ldg(pa + t / 2) : make_ulonglong2(0ull, 0ull);
        vb[u] = t < cb ? __ldg(pb + t / 2) : make_ulonglong2(0ull, 0ull);
      }
#pragma unroll
      for (uint32_t u = 0; u < kU; ++u) {
        const uint32_t t = t0 + 2 * (u * 32 + lane);
        f(static_cast<uint64_t>(va[u].x), t < ca, oa + t);
        f(static_cast<uint64_t>(va[u].y), t + 1 < ca, oa + t + 1);
        f(static_cast<uint64_t>(vb[u].x), t < cb, ob + t);
        f(static_cast<uint64_t>(vb[u].y), t + 1 < cb, ob + t + 1);
      }
    }
  }
}
#endif

struct SelectParams {
  const uint64_t* cand_key;     // [rows, num_sub, cand_sub_cap]
  const int32_t* cand_count;    // [rows, num_sub]
  const int32_t* lengths;       // per-row window length
  const int32_t* row_to_batch;  // per-row page-table row
  const int32_t* page_table;
  int32_t* out;           // [rows, topk]
  int32_t* fallback;      // [rows] row ids with fewer than topk candidates (nullptr: count them unrepaired)
  int32_t* num_fallback;  // [1]
  // Optional: select only rows row_list[0 .. *num_list) (grid-stride); else row = blockIdx.x.
  const int32_t* row_list;
  const int32_t* num_list;
  unsigned long long* stats;  // optional [kNumStats]
  int64_t page_table_stride;
  uint32_t num_rows;
  uint32_t topk;
  uint32_t cand_sub_cap;
  uint32_t num_sub;
  uint32_t page_bits;
  uint32_t smem_keys;  // keys that fit the launch's dynamic shared memory
};

// Adds 1 to hist[bin] for every lane with a bin; lanes with equal bins share one atomic.
CUTLASS_DEVICE void warp_hist_add(uint32_t* hist, bool active, uint32_t bin) {
  const uint32_t act = __ballot_sync(0xffffffffu, active);
  if (!active) return;
  const uint32_t peers = __match_any_sync(act, bin);
  if ((__ffs(peers) - 1) == static_cast<int>(threadIdx.x % 32)) atomicAdd(hist + bin, __popc(peers));
}

// One CTA per row. Keys are (ordered score, ~column): unique, larger is better, so the
// top-k is every key >= the k-th largest, found by 8-bit radix steps that start at the
// highest bit where the row's keys differ (candidates share their leading score bits).
// Equal scores at the k-th place resolve to the smaller columns.
__global__ __launch_bounds__(kSelectThreads) void fstk_select_kernel(const SelectParams p) {
  extern __shared__ __align__(16) uint8_t select_smem[];
  auto* keys = reinterpret_cast<uint64_t*>(select_smem);
  __shared__ uint32_t hist[256];
  __shared__ uint32_t s_bin, s_above, s_out;
  __shared__ uint64_t s_or[kSelectWarps], s_and[kSelectWarps];
#if FSTK_RSPLIT
  // K31PF_FSTK_RSPLIT: the repair select merges a list entry's 4 S segment sub-lists (S <= kRsplitSMax).
  __shared__ uint32_t s_off[4 * kRsplitSMax + 1];
  __shared__ uint32_t s_wsum[kSelectWarps];
  __shared__ uint32_t s_nb;  // v0.2 pass C: keys of the chosen bin written to smem
#else
  __shared__ uint32_t s_off[kNumMathWarps + 1];
#endif
  __shared__ uint32_t s_bad;

  const uint32_t tx = threadIdx.x;
  const uint32_t lane = tx % 32, warp = tx / 32;
  const uint32_t page_mask = (1u << p.page_bits) - 1u;
  const uint32_t list_len = p.row_list != nullptr ? static_cast<uint32_t>(max(*p.num_list, 0)) : gridDim.x;
#if FSTK_RSPLIT
  // K31PF_FSTK_RSPLIT: with a row list (the repair select) num_list = {n, S} (prep2's seg_info + 1): list entry it owns the compact
  // regions it * S .. it * S + S - 1, i.e. 4 S consecutive sub-lists from sub-list it * S * num_sub. No list: the stock select.
  const bool rsplit = p.row_list != nullptr;
  const uint32_t seg_s = rsplit ? cute::min(static_cast<uint32_t>(max(p.num_list[1], 1)), static_cast<uint32_t>(kRsplitSMax)) : 1u;
#if FSTK_RSPLIT_MUTANT == 3
  const uint32_t nsub = rsplit ? (seg_s - 1u) * p.num_sub : p.num_sub;  // PLANT: the merge reads S - 1 regions
#else
  const uint32_t nsub = rsplit ? seg_s * p.num_sub : p.num_sub;
#endif
#endif

#pragma unroll 1
  for (uint32_t it = blockIdx.x; it < list_len; it += gridDim.x) {
    const uint32_t row = p.row_list != nullptr ? static_cast<uint32_t>(p.row_list[it]) : it;
    const uint32_t len = static_cast<uint32_t>(max(p.lengths[row], 0));
    const int32_t* table = p.page_table + static_cast<int64_t>(p.row_to_batch[row]) * p.page_table_stride;
    int32_t* out = p.out + static_cast<uint64_t>(row) * p.topk;
    const auto to_slot = [&](uint32_t idx) { return (table[idx >> p.page_bits] << p.page_bits) | (idx & page_mask); };

    if (len <= p.topk) {
      for (uint32_t t = tx; t < p.topk; t += kSelectThreads) out[t] = t < len ? to_slot(t) : -1;
      __syncthreads();
      continue;
    }
    // Gather the row's sub-lists; an overflowing sub-list (layouts 0-4) or too few keys -> fallback.
#if FSTK_RSPLIT
    const uint64_t sub0 = rsplit ? static_cast<uint64_t>(it) * seg_s * p.num_sub : static_cast<uint64_t>(row) * p.num_sub;
    if (rsplit) {
      // K31PF_FSTK_RSPLIT: one count a thread and an exclusive scan across the CTA (4 S serial dependent loads would cost ~0.1 ms).
      const uint32_t c = tx < nsub ? static_cast<uint32_t>(p.cand_count[sub0 + tx]) : 0u;
      uint32_t incl = c;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const uint32_t v = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= static_cast<uint32_t>(o)) incl += v;
      }
      if (lane == 31) s_wsum[warp] = incl;
      const int any_over = __syncthreads_or(c > p.cand_sub_cap);
      uint32_t wbase = 0;
      for (uint32_t w = 0; w < warp; ++w) wbase += s_wsum[w];
      if (tx < nsub) s_off[tx] = wbase + incl - c;
      if (tx == kSelectThreads - 1) {
        const uint32_t acc = wbase + incl;
        s_off[nsub] = acc;
        s_bad = any_over != 0 or acc < p.topk;
        if (s_bad) {
          if (p.fallback != nullptr)
            p.fallback[atomicAdd(p.num_fallback, 1)] = static_cast<int32_t>(row);
          else if (p.stats != nullptr)
            atomicAdd(p.stats + kStatUnrepaired, 1ull);
        }
      }
    } else
#endif
    if (tx == 0) {
      uint32_t acc = 0, bad = 0;
      for (uint32_t w = 0; w < p.num_sub; ++w) {
        const uint32_t c = static_cast<uint32_t>(p.cand_count[row * p.num_sub + w]);
        bad |= c > p.cand_sub_cap;
        s_off[w] = acc;
        acc += c;
      }
      s_off[p.num_sub] = acc;
      s_bad = bad or acc < p.topk;
      if (s_bad) {
        if (p.fallback != nullptr)
          p.fallback[atomicAdd(p.num_fallback, 1)] = static_cast<int32_t>(row);
        else if (p.stats != nullptr)
          atomicAdd(p.stats + kStatUnrepaired, 1ull);
      }
    }
    __syncthreads();
    if (s_bad) {
      __syncthreads();
      continue;
    }
#if FSTK_RSPLIT
    const uint32_t n = s_off[nsub];
    const bool in_smem = n <= p.smem_keys;
    const uint64_t* row_keys = p.cand_key + sub0 * p.cand_sub_cap;
    // The t-th candidate of the row in sub-list order (K31PF_FSTK_RSPLIT merge: binary search over the 4 S offsets).
    const auto gather = [&](uint32_t t) {
      uint32_t w = 0;
      if (rsplit) {
        uint32_t hi = nsub;  // s_off[w] <= t < s_off[hi]
        while (hi - w > 1) {
          const uint32_t mid = (w + hi) >> 1;
          if (s_off[mid] <= t)
            w = mid;
          else
            hi = mid;
        }
      } else {
#pragma unroll
        for (uint32_t v = 1; v < kNumMathWarps; ++v) w += v < p.num_sub and t >= s_off[v];
      }
      return row_keys[w * p.cand_sub_cap + (t - s_off[w])];
    };
#else
    const uint32_t n = s_off[p.num_sub];
    const bool in_smem = n <= p.smem_keys;
    const uint64_t* row_keys = p.cand_key + static_cast<uint64_t>(row) * p.num_sub * p.cand_sub_cap;
    // The t-th candidate of the row in sub-list order.
    const auto gather = [&](uint32_t t) {
      uint32_t w = 0;
#pragma unroll
      for (uint32_t v = 1; v < kNumMathWarps; ++v) w += v < p.num_sub and t >= s_off[v];
      return row_keys[w * p.cand_sub_cap + (t - s_off[w])];
    };
#endif
    const auto key_at = [&](uint32_t t) { return in_smem ? keys[t] : gather(t); };
    uint64_t k_or = 0, k_and = ~0ull;
#if FSTK_RSPLIT
    if (rsplit) {
      // K31PF_FSTK_RSPLIT v0.2 pass A: a warp per sub-list pair, 16-byte loads, no search; keys go to smem when the row fits.
      rsplit_for_keys(row_keys, s_off, nsub, p.cand_sub_cap, warp, lane, [&](const uint64_t k, const bool act, const uint32_t pos) {
        if (act) {
          if (in_smem) keys[pos] = k;
          k_or |= k;
          k_and &= k;
        }
      });
    } else
#endif
    // One flat pass over all sub-lists, so every thread's loads are in flight together.
    for (uint32_t t = tx; t < n; t += kSelectThreads) {
      const uint64_t k = gather(t);
      if (in_smem) keys[t] = k;
      k_or |= k;
      k_and &= k;
    }
    // Bits set in some key and clear in another: the radix steps start at the highest one.
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      k_or |= __shfl_xor_sync(0xffffffffu, k_or, o);
      k_and &= __shfl_xor_sync(0xffffffffu, k_and, o);
    }
    if (lane == 0) {
      s_or[warp] = k_or;
      s_and[warp] = k_and;
    }
    __syncthreads();
    k_or = 0;
    k_and = ~0ull;
#pragma unroll
    for (uint32_t w = 0; w < kSelectWarps; ++w) {
      k_or |= s_or[w];
      k_and &= s_and[w];
    }
    const uint64_t diff = k_or & ~k_and;
    const int top = 63 - __clzll(diff);  // >= 0: keys are unique and n > topk >= 1
#if FSTK_RSPLIT
    // K31PF_FSTK_RSPLIT v0.2 merge, a repair row over the smem budget. Pass B: a 2^B0-bin histogram of the bits [top - B0 + 1, top] in
    // the dynamic smem (it holds no keys on this path). Pass C: a key above the chosen bin is in the top-k and goes straight to out; a
    // key in the bin goes to smem. The remaining radix steps and the take then run from smem, as the stock loop below does. 3 global
    // passes, no search. A bin over the budget falls through to the v0.1 global loop below, which reuses pass A's top.
    if (rsplit and not in_smem) {
      constexpr int kB0 = FSTK_RSPLIT_B0;
      constexpr uint32_t kBins0 = 1u << FSTK_RSPLIT_B0;
      uint32_t* const hist0 = reinterpret_cast<uint32_t*>(select_smem);
      const int shift0 = max(top - kB0 + 1, 0);
      const uint64_t dmask0 = (1ull << (top - shift0 + 1)) - 1;
      for (uint32_t b = tx; b < kBins0; b += kSelectThreads) hist0[b] = 0;
      __syncthreads();
      rsplit_for_keys(row_keys, s_off, nsub, p.cand_sub_cap, warp, lane, [&](const uint64_t k, const bool act, const uint32_t) {
        warp_hist_add(hist0, act, static_cast<uint32_t>((k >> shift0) & dmask0));
      });
      __syncthreads();
      radix_pick_bin<kBins0>(hist0, p.topk, &s_bin, &s_above);
      __syncthreads();
      const uint32_t bin0 = s_bin, above0 = s_above, cnt0 = hist0[bin0];
      __syncthreads();  // every thread has read hist0 before pass C writes keys over it
      if (not FSTK_RSPLIT_FB and cnt0 <= p.smem_keys) {
        if (tx == 0) {
          s_out = 0;
          s_nb = 0;
        }
        __syncthreads();
        rsplit_for_keys(row_keys, s_off, nsub, p.cand_sub_cap, warp, lane, [&](const uint64_t k, const bool act, const uint32_t pos) {
          const uint32_t b = static_cast<uint32_t>((k >> shift0) & dmask0);
          const bool up = act and b > bin0;
#if FSTK_RSPLIT_MUTANT == 5
          const bool in = act and b == bin0 and (pos & 1u) == 0u;  // PLANT: the in-bin keys at odd positions are dropped
#else
          const bool in = act and b == bin0;
          (void)pos;
#endif
          const uint32_t mu = __ballot_sync(0xffffffffu, up), mi = __ballot_sync(0xffffffffu, in);
          const uint32_t lt = (1u << lane) - 1u;
          uint32_t bu = 0, bi = 0;
          if (lane == 0) {
            if (mu) bu = atomicAdd(&s_out, __popc(mu));
            if (mi) bi = atomicAdd(&s_nb, __popc(mi));
          }
          bu = __shfl_sync(0xffffffffu, bu, 0);
          bi = __shfl_sync(0xffffffffu, bi, 0);
          const uint32_t ou = bu + __popc(mu & lt), oi = bi + __popc(mi & lt);
          if (up and ou < p.topk) out[ou] = to_slot(~static_cast<uint32_t>(k));
          if (in and oi < p.smem_keys) keys[oi] = k;
        });
        __syncthreads();
        const uint32_t n2 = min(s_nb, p.smem_keys);
        uint64_t prefix2 = static_cast<uint64_t>(bin0) << shift0, mask2 = dmask0 << shift0;
        uint32_t remaining2 = p.topk - above0;
        bool whole = remaining2 == cnt0;
        const uint32_t rounds2 = (n2 + kSelectThreads - 1) / kSelectThreads;
#pragma unroll 1
        for (int hi = shift0 - 1; hi >= 0 and not whole; hi -= 8) {
          const int shift = max(hi - 7, 0);
          const uint64_t dmask = (1ull << (hi - shift + 1)) - 1;
          hist[tx] = 0;
          __syncthreads();
          for (uint32_t r = 0; r < rounds2; ++r) {
            const uint32_t t = r * kSelectThreads + tx;
            const uint64_t k = t < n2 ? keys[t] : 0;
            warp_hist_add(hist, t < n2 and (k & mask2) == prefix2, static_cast<uint32_t>((k >> shift) & dmask));
          }
          __syncthreads();
          radix_pick_bin<256>(hist, remaining2, &s_bin, &s_above);
          __syncthreads();
          remaining2 -= s_above;
          prefix2 |= static_cast<uint64_t>(s_bin) << shift;
          mask2 |= dmask << shift;
          whole = remaining2 == hist[s_bin];
          __syncthreads();
        }
        // The in-bin keys >= prefix2 under the bits fixed so far complete the top-k (after the above-bin keys of pass C).
        for (uint32_t r = 0; r < rounds2; ++r) {
          const uint32_t t = r * kSelectThreads + tx;
          const uint64_t k = t < n2 ? keys[t] : 0;
          const bool take = t < n2 and (k & mask2) >= prefix2;
          const uint32_t m = __ballot_sync(0xffffffffu, take);
          uint32_t base = 0;
          if (lane == 0 and m) base = atomicAdd(&s_out, __popc(m));
          base = __shfl_sync(0xffffffffu, base, 0);
          const uint32_t o = base + __popc(m & ((1u << lane) - 1u));
          if (take and o < p.topk) out[o] = to_slot(~static_cast<uint32_t>(k));
        }
        __syncthreads();
        continue;
      }
    }
#endif

    uint64_t prefix = 0, prefix_mask = 0;
    uint32_t remaining = p.topk;
    const uint32_t rounds = (n + kSelectThreads - 1) / kSelectThreads;
#pragma unroll 1
    for (int hi = top; hi >= 0; hi -= 8) {
      const int shift = max(hi - 7, 0);
      const uint64_t dmask = (1ull << (hi - shift + 1)) - 1;
      hist[tx] = 0;
      __syncthreads();
      for (uint32_t r = 0; r < rounds; ++r) {
        const uint32_t t = r * kSelectThreads + tx;
        const uint64_t k = t < n ? key_at(t) : 0;
        warp_hist_add(hist, t < n and (k & prefix_mask) == prefix, static_cast<uint32_t>((k >> shift) & dmask));
      }
      __syncthreads();
      radix_pick_bin<256>(hist, remaining, &s_bin, &s_above);
      __syncthreads();
      remaining -= s_above;
      prefix |= static_cast<uint64_t>(s_bin) << shift;
      prefix_mask |= dmask << shift;
      const bool whole_bin = remaining == hist[s_bin];
      __syncthreads();
      if (whole_bin) break;
    }
    // The keys >= prefix under the bits fixed so far are exactly the top-k (the last bin is taken whole).
    if (tx == 0) s_out = 0;
    __syncthreads();
    for (uint32_t r = 0; r < rounds; ++r) {
      const uint32_t t = r * kSelectThreads + tx;
      const uint64_t k = t < n ? key_at(t) : 0;
      const bool take = t < n and (k & prefix_mask) >= prefix;
      const uint32_t m = __ballot_sync(0xffffffffu, take);
      uint32_t base = 0;
      if (lane == 0 and m) base = atomicAdd(&s_out, __popc(m));
      base = __shfl_sync(0xffffffffu, base, 0);
      if (take) out[base + __popc(m & ((1u << lane) - 1u))] = to_slot(~static_cast<uint32_t>(k));
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// select2 (word K31PF_FSTK_SEL2=1; K3.1 prefill-k, PFKG254.2): the main select at 128 threads a row
// ---------------------------------------------------------------------------
// The same selection as fstk_select_kernel: keys (ordered score, ~column) are unique and larger is better, the top-k
// is every key >= the k-th largest, found by 8-bit radix steps that start at the highest bit where the row's keys
// differ, the last bin taken whole (equal scores at the k-th place resolve to the smaller columns). What changes:
//   - 128 threads, warp w owns sub-list w, 32 KiB of keys in static shared memory: 6 rows per SM (stock: 3);
//   - every thread reads the row's 4 counts itself (no serial thread-0 loop and no barrier before the gather);
//   - the gather issues kSel2Batch independent loads per lane before it stores any;
//   - two histogram buffers, the next one cleared a round ahead, and the picked bin's count published with the bin:
//     2 barriers a radix round (stock: 4);
//   - output positions from per-warp counts (one barrier, no shared atomics): the row's output order is fixed
//     (sub-list 0..3, then list order), and the page-table loads of a batch are in flight together.
// Layout 5 only (4 sub-lists), one CTA per row, no row list. A row with more than kSel2Keys candidates reads its keys
// from global memory in every pass, as the stock kernel does past its shared memory.
constexpr uint32_t kSel2Threads = 128;
constexpr uint32_t kSel2Subs = 4;
constexpr uint32_t kSel2Keys = 4096;
constexpr uint32_t kSel2Batch = 8;
#if FSTK_SEL2T
constexpr uint32_t kSel2TieMax = kSel2Threads;  // one bin key a thread
#endif

struct Select2Params {
  const uint64_t* cand_key;     // [rows, 4, cand_sub_cap]
  const int32_t* cand_count;    // [rows, 4]
  const int32_t* lengths;       // per-row window length
  const int32_t* row_to_batch;  // per-row page-table row
  const int32_t* page_table;
  int32_t* out;           // [rows, topk]
  int32_t* fallback;      // [rows] row ids with fewer than topk candidates (nullptr: count them unrepaired)
  int32_t* num_fallback;  // [1]
  unsigned long long* stats;  // optional [kNumStats]
  int64_t page_table_stride;
  uint32_t topk;
  uint32_t cand_sub_cap;
  uint32_t page_bits;
  uint32_t mutant;  // unit plant only (1: drops the boundary bin, must fail the unit); serving passes 0
};

// radix_pick_bin, also publishing the picked bin's count (so no thread reads the histogram after the pick).
template <uint32_t kBins>
CUTLASS_DEVICE void radix_pick_bin2(
    const uint32_t* hist, uint32_t remaining, uint32_t* s_bin, uint32_t* s_above, uint32_t* s_cnt) {
  constexpr uint32_t kPer = kBins / 32;
  const uint32_t lane = threadIdx.x;
  if (lane >= 32) return;
  uint32_t lsum = 0;
#pragma unroll 8
  for (uint32_t b = 0; b < kPer; ++b) lsum += hist[kBins - 1 - (lane * kPer + b)];
  uint32_t incl = lsum;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= static_cast<uint32_t>(o)) incl += v;
  }
  uint32_t above = incl - lsum;
  if (above < remaining and above + lsum >= remaining) {
#pragma unroll 1
    for (uint32_t b = 0; b < kPer; ++b) {
      const uint32_t c = hist[kBins - 1 - (lane * kPer + b)];
      if (above + c >= remaining) {
        *s_bin = kBins - 1 - (lane * kPer + b);
        *s_above = above;
        *s_cnt = c;
        break;
      }
      above += c;
    }
  }
}

__global__ __launch_bounds__(kSel2Threads, FSTK_SEL2_MIN_BLOCKS) void fstk_select2_kernel(const Select2Params p) {
#if FSTK_SEL2P
  __shared__ __align__(16) uint32_t keys[kSel2Keys];  // K31PF_FSTK_SEL2P: score bits 61..48 << 18 | index bits 17..0
#else
  __shared__ __align__(16) uint64_t keys[kSel2Keys];
#endif
  __shared__ uint32_t hist[2][256];
  __shared__ uint32_t s_bin, s_above, s_cnt;
  __shared__ uint64_t s_or[kSel2Subs], s_and[kSel2Subs];
  __shared__ uint32_t s_take[kSel2Subs];
#if FSTK_SEL2T
#if FSTK_SEL2W
  __shared__ __align__(16) uint64_t s_ties[kSel2Subs * kSel2TieMax];  // K31PF_FSTK_SEL2W: warp w's ties at [w * kSel2TieMax, ...)
  __shared__ uint32_t s_tie_c[kSel2Subs];                             // K31PF_FSTK_SEL2W: warp w's tie count
#else
  __shared__ __align__(16) uint64_t s_ties[kSel2TieMax];
#endif
  __shared__ uint64_t s_thr;
  __shared__ uint32_t s_tie_n;
#if FSTK_SEL2F
  __shared__ uint8_t s_tie_w[kSel2TieMax];  // K31PF_FSTK_SEL2F: each tie's warp
#endif
#endif

  const uint32_t tx = threadIdx.x;
  const uint32_t lane = tx % 32, warp = tx / 32;
  const uint32_t row = blockIdx.x;
  const uint32_t page_mask = (1u << p.page_bits) - 1u;
  const uint32_t len = static_cast<uint32_t>(max(p.lengths[row], 0));
  const int32_t* table = p.page_table + static_cast<int64_t>(p.row_to_batch[row]) * p.page_table_stride;
  int32_t* out = p.out + static_cast<uint64_t>(row) * p.topk;

  if (len <= p.topk) {
    for (uint32_t t = tx; t < p.topk; t += kSel2Threads)
      out[t] = t < len ? ((table[t >> p.page_bits] << p.page_bits) | static_cast<int32_t>(t & page_mask)) : -1;
    return;
  }
  // Every thread reads the 4 counts (same addresses, one broadcast each); all threads agree on bad / n.
  uint32_t off[kSel2Subs + 1];
  bool bad = false;
  off[0] = 0;
#pragma unroll
  for (uint32_t w = 0; w < kSel2Subs; ++w) {
    const uint32_t c = static_cast<uint32_t>(p.cand_count[row * kSel2Subs + w]);
    bad |= c > p.cand_sub_cap;
    off[w + 1] = off[w] + c;
  }
  const uint32_t n = off[kSel2Subs];
  if (bad or n < p.topk) {
    if (tx == 0) {
      if (p.fallback != nullptr)
        p.fallback[atomicAdd(p.num_fallback, 1)] = static_cast<int32_t>(row);
      else if (p.stats != nullptr)
        atomicAdd(p.stats + kStatUnrepaired, 1ull);
    }
    return;
  }
#if FSTK_SEL2P
  bool in_smem = n <= kSel2Keys;  // K31PF_FSTK_SEL2P: cleared (CTA-uniform) after the gather when the keys do not fit 32 bits
#else
  const bool in_smem = n <= kSel2Keys;
#endif
  uint32_t my_c = 0, my_off = 0;
#pragma unroll
  for (uint32_t w = 0; w < kSel2Subs; ++w) {
    if (w == warp) {
      my_c = off[w + 1] - off[w];
      my_off = off[w];
    }
  }
  const uint64_t* my_src =
      p.cand_key + (static_cast<uint64_t>(row) * kSel2Subs + warp) * static_cast<uint64_t>(p.cand_sub_cap);
#if FSTK_SEL2P
  uint32_t* const skeys = keys;  // the lambdas below use this pointer, not the __shared__ array
  uint64_t cbits = 0;  // K31PF_FSTK_SEL2P: the row's key bits outside the stored fields (set after the gather barrier)
  const auto key_at = [&](uint32_t j) -> uint64_t {
    if (not in_smem) return my_src[j];
    const uint32_t pk = skeys[my_off + j];
#if FSTK_SEL2P_MUTANT == 1
    return cbits | (static_cast<uint64_t>(pk >> 18) << 47) | static_cast<uint64_t>(pk & 0x3FFFFu);  // PLANT: shift 47
#else
    return cbits | (static_cast<uint64_t>(pk >> 18) << 48) | static_cast<uint64_t>(pk & 0x3FFFFu);
#endif
  };
#else
  uint64_t* const skeys = keys;  // the lambdas below use this pointer, not the __shared__ array
  const auto key_at = [&](uint32_t j) -> uint64_t { return in_smem ? skeys[my_off + j] : my_src[j]; };
#endif

  // Gather: kSel2Batch loads in flight per lane, then the shared-memory stores and the OR / AND of the keys.
  uint64_t k_or = 0, k_and = ~0ull;
#pragma unroll 1
  for (uint32_t base = 0; base < my_c; base += 32 * kSel2Batch) {
    uint64_t v[kSel2Batch];
#pragma unroll
    for (uint32_t b = 0; b < kSel2Batch; ++b) {
      const uint32_t j = base + b * 32 + lane;
      v[b] = j < my_c ? my_src[j] : 0ull;
    }
#pragma unroll
    for (uint32_t b = 0; b < kSel2Batch; ++b) {
      const uint32_t j = base + b * 32 + lane;
      if (j < my_c) {
#if FSTK_SEL2P
        if (in_smem)
#if FSTK_SEL2P_MUTANT == 3
          skeys[my_off + j] = (static_cast<uint32_t>((v[b] >> 48) & 0x3FFFull) << 18) | static_cast<uint32_t>(v[b] & 0x1FFFFull);  // PLANT
#else
          skeys[my_off + j] = (static_cast<uint32_t>((v[b] >> 48) & 0x3FFFull) << 18) | static_cast<uint32_t>(v[b] & 0x3FFFFull);
#endif
#else
        if (in_smem) skeys[my_off + j] = v[b];
#endif
        k_or |= v[b];
        k_and &= v[b];
      }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    k_or |= __shfl_xor_sync(0xffffffffu, k_or, o);
    k_and &= __shfl_xor_sync(0xffffffffu, k_and, o);
  }
  if (lane == 0) {
    s_or[warp] = k_or;
    s_and[warp] = k_and;
  }
  hist[0][tx] = 0;
  hist[0][tx + kSel2Threads] = 0;
#if FSTK_SEL2T
  if (tx == 0) s_tie_n = 0;
#endif
  __syncthreads();  // keys, s_or / s_and and hist[0] visible to the CTA
  k_or = 0;
  k_and = ~0ull;
#pragma unroll
  for (uint32_t w = 0; w < kSel2Subs; ++w) {
    k_or |= s_or[w];
    k_and &= s_and[w];
  }
  const uint64_t diff = k_or & ~k_and;
#if FSTK_SEL2P
  {  // K31PF_FSTK_SEL2P: CTA-uniform (every thread read the same s_or / s_and after the barrier above)
    constexpr uint64_t kStoredMask = (0x3FFFull << 48) | 0x3FFFFull;
    cbits = k_and & ~kStoredMask;
    if (in_smem and (diff & ~kStoredMask) != 0) {  // keys differ outside the stored bits
#if FSTK_SEL2P_MUTANT != 2
      in_smem = false;  // read global, as a row over kSel2Keys does
#endif
      if (tx == 0 and p.stats != nullptr) atomicAdd(p.stats + kStatSel2pGlobal, 1ull);
    }
  }
#endif
  const int top = 63 - __clzll(diff);  // -1 only when n == topk == 1 (then every key is taken)

  uint64_t prefix = 0, prefix_mask = 0;
  uint32_t remaining = p.topk;
  uint32_t buf = 0;
#if FSTK_SEL2F
  bool f_done = false;  // K31PF_FSTK_SEL2F: the tie path set s_take (CTA-uniform)
#endif
  const uint32_t my_rounds = (my_c + 31) / 32;  // warp-uniform
#pragma unroll 1
  for (int hi = top; hi >= 0; hi -= 8) {
    const int shift = max(hi - 7, 0);
    const uint64_t dmask = (1ull << (hi - shift + 1)) - 1;
    uint32_t* h = hist[buf];
#if FSTK_SEL2H
    // K31PF_FSTK_SEL2H (b): no key of the row differs in this digit (diff has none of its bits), so the pass would put every key
    // under the prefix in one bin: s_above 0, the count unchanged (> remaining, and > kSel2TieMax with the tie stop on, as the
    // last pass found) and no stop. Fix the digit without the pass. CTA-uniform: diff, hi and shift are the same in every thread.
    // The first digit is never skipped (diff's top bit is in it); the histogram buffers stay as they are (h is still clear).
    if (((diff >> shift) & dmask) == 0) {
#if FSTK_SEL2H_MUTANT == 3
      prefix |= (((k_and >> shift) & dmask) ^ 1ull) << shift;
#else
      prefix |= ((k_and >> shift) & dmask) << shift;
#endif
      prefix_mask |= dmask << shift;
      continue;
    }
#endif
    // The other buffer's last reader (warp 0's pick of the previous round) finished before the previous round's
    // second barrier; it is next read after this round's two barriers.
    hist[buf ^ 1][tx] = 0;
    hist[buf ^ 1][tx + kSel2Threads] = 0;
#pragma unroll 4
    for (uint32_t r = 0; r < my_rounds; ++r) {
      const uint32_t j = r * 32 + lane;
      const uint64_t k = j < my_c ? key_at(j) : 0ull;
#if FSTK_SEL2H
      {  // K31PF_FSTK_SEL2H (a): one plain shared atomicAdd a key under the prefix (the counts warp_hist_add gives)
        const bool act = j < my_c and (k & prefix_mask) == prefix;
#if FSTK_SEL2H_MUTANT == 1
        const uint32_t bin = (static_cast<uint32_t>((k >> shift) & dmask) + 1u) & 255u;
#else
        const uint32_t bin = static_cast<uint32_t>((k >> shift) & dmask);
#endif
#if FSTK_SEL2H_MUTANT == 2
        if (act and warp != 3) atomicAdd(h + bin, 1u);
#else
        if (act) atomicAdd(h + bin, 1u);
#endif
      }
#else
      warp_hist_add(h, j < my_c and (k & prefix_mask) == prefix, static_cast<uint32_t>((k >> shift) & dmask));
#endif
    }
    __syncthreads();  // histogram complete
    if (warp == 0) radix_pick_bin2<256>(h, remaining, &s_bin, &s_above, &s_cnt);
    __syncthreads();  // pick published; s_* are rewritten only after the next round's first barrier
    remaining -= s_above;
    prefix |= static_cast<uint64_t>(s_bin) << shift;
    prefix_mask |= dmask << shift;
    const bool whole_bin = remaining == s_cnt;
    buf ^= 1;
    if (whole_bin) break;  // uniform: every thread read the same s_* values
#if FSTK_SEL2T
    // K31PF_FSTK_SEL2T: the picked bin (the keys that match the new prefix) holds s_cnt > remaining keys. With at most
    // kSel2TieMax of them, collect them and take the remaining-th largest as the exact threshold (keys are unique): the keys
    // >= it are the top-k, the same set the further rounds would fix. Uniform: every thread read the same s_cnt.
    if (s_cnt <= kSel2TieMax) {
#if FSTK_SEL2F
      uint32_t f_above = 0;  // this warp's keys above the picked bin
#endif
#if FSTK_SEL2W
      uint32_t w_n = 0;  // K31PF_FSTK_SEL2W: this warp's ties so far (warp-uniform; the CTA total is s_cnt <= kSel2TieMax)
      uint64_t* const w_ties = s_ties + warp * kSel2TieMax;
#endif
#pragma unroll 4
      for (uint32_t r = 0; r < my_rounds; ++r) {
        const uint32_t j = r * 32 + lane;
        const uint64_t k = j < my_c ? key_at(j) : 0ull;
#if FSTK_SEL2T_MUTANT == 2
        const bool in_bin = j < my_c and warp != 3 and (k & prefix_mask) == prefix;
#else
        const bool in_bin = j < my_c and (k & prefix_mask) == prefix;
#endif
#if FSTK_SEL2F
        {  // K31PF_FSTK_SEL2F: keys strictly above the picked bin under the fixed digits (every one is taken)
#if FSTK_SEL2F_MUTANT == 1
          const bool f_up = j < my_c and (k & prefix_mask) >= prefix;  // PLANT: the bin's keys counted as above
#else
          const bool f_up = j < my_c and (k & prefix_mask) > prefix;
#endif
          f_above += __popc(__ballot_sync(0xffffffffu, f_up));
        }
#endif
        const uint32_t m = __ballot_sync(0xffffffffu, in_bin);
#if FSTK_SEL2W
#if FSTK_SEL2W_MUTANT == 1
        if (in_bin) w_ties[w_n] = k;  // PLANT: the lane prefix dropped
#else
        if (in_bin) w_ties[w_n + __popc(m & ((1u << lane) - 1u))] = k;
#endif
        w_n += static_cast<uint32_t>(__popc(m));
#else
        if (m != 0) {  // warp-uniform
          uint32_t base = 0;
          if (lane == 0) base = atomicAdd(&s_tie_n, static_cast<uint32_t>(__popc(m)));
          base = __shfl_sync(0xffffffffu, base, 0);
#if FSTK_SEL2F
          if (in_bin) {
            const uint32_t f_i = base + __popc(m & ((1u << lane) - 1u));
            s_ties[f_i] = k;
#if FSTK_SEL2F_MUTANT == 2
            s_tie_w[f_i] = 0;  // PLANT: every tie credited to warp 0
#else
            s_tie_w[f_i] = static_cast<uint8_t>(warp);
#endif
          }
#else
          if (in_bin) s_ties[base + __popc(m & ((1u << lane) - 1u))] = k;
#endif
        }
#endif
      }
#if FSTK_SEL2W
      if (lane == 0) s_tie_c[warp] = w_n;
#endif
#if FSTK_SEL2F
#if FSTK_SEL2F_MUTANT == 3
      if (lane == 0) s_take[warp] = warp == 0 ? 0u : f_above;  // PLANT: warp 0's above count dropped
#else
      if (lane == 0) s_take[warp] = f_above;  // the taken ties are added before the s_thr barrier below
#endif
#endif
      __syncthreads();  // the bin's keys and s_tie_n (SEL2W: the 4 lists and s_tie_c) complete
#if FSTK_SEL2W
      {  // K31PF_FSTK_SEL2W: thread tx takes tie tx of the 4 lists in warp order (list w holds s_tie_c[w] keys)
        uint32_t wc[kSel2Subs];
#pragma unroll
        for (uint32_t w = 0; w < kSel2Subs; ++w) wc[w] = s_tie_c[w];
        const uint32_t nt = wc[0] + wc[1] + wc[2] + wc[3];
        if (tx < nt) {
          uint32_t tw = 0, ti = tx;
#pragma unroll
          for (uint32_t w = 0; w + 1 < kSel2Subs; ++w) {
            if (tw == w and ti >= wc[w]) {
              ti -= wc[w];
              tw = w + 1;
            }
          }
          const uint64_t kt = s_ties[tw * kSel2TieMax + ti];
          uint32_t rank = 0;
#pragma unroll
#if FSTK_SEL2W_MUTANT == 2
          for (uint32_t w = 0; w + 1 < kSel2Subs; ++w) {  // PLANT: warp 3's list skipped
#else
          for (uint32_t w = 0; w < kSel2Subs; ++w) {
#endif
            const uint64_t* const lt = s_ties + w * kSel2TieMax;
#pragma unroll 4
            for (uint32_t i = 0; i < wc[w]; ++i) rank += lt[i] > kt ? 1u : 0u;
          }
          if (rank == remaining - 1) s_thr = kt;  // exactly one thread: the keys are unique
#if FSTK_SEL2F
#if FSTK_SEL2W_MUTANT == 3
          if (rank < remaining) atomicAdd(&s_take[0], 1u);  // PLANT: every taken tie credited to warp 0
#else
          if (rank < remaining) atomicAdd(&s_take[tw], 1u);  // K31PF_FSTK_SEL2F: a taken tie, to its list's warp
#endif
#endif
        }
      }
#else
      const uint32_t nt = s_tie_n;
      if (tx < nt) {
        const uint64_t kt = s_ties[tx];
        uint32_t rank = 0;
#pragma unroll 4
        for (uint32_t i = 0; i < nt; ++i) {
#if FSTK_SEL2T_MUTANT == 3
          rank += s_ties[i] < kt ? 1u : 0u;
#else
          rank += s_ties[i] > kt ? 1u : 0u;
#endif
        }
#if FSTK_SEL2T_MUTANT == 1
        if (rank == remaining) s_thr = kt;
#else
        if (rank == remaining - 1) s_thr = kt;  // exactly one thread: the keys are unique
#endif
#if FSTK_SEL2F
        if (rank < remaining) atomicAdd(&s_take[s_tie_w[tx]], 1u);  // K31PF_FSTK_SEL2F: a taken tie, to its warp's count
#endif
      }
#endif
      __syncthreads();  // s_thr published
      prefix = s_thr;
      prefix_mask = ~0ull;
#if FSTK_SEL2F
      f_done = true;
#endif
      break;
    }
#endif
  }
  // The keys >= prefix under the bits fixed so far are exactly the top-k (the last bin is taken whole).
  const auto takes = [&](uint64_t k) {
    const uint64_t m = k & prefix_mask;
    return p.mutant == 1 ? m > prefix : m >= prefix;
  };
#if FSTK_SEL2F
  if (not f_done) {  // K31PF_FSTK_SEL2F: CTA-uniform; the tie path already set s_take
#endif
  uint32_t cnt = 0;
#pragma unroll 4
  for (uint32_t r = 0; r < my_rounds; ++r) {
    const uint32_t j = r * 32 + lane;
    const bool take = j < my_c and takes(key_at(j));
    cnt += __popc(__ballot_sync(0xffffffffu, take));
  }
  if (lane == 0) s_take[warp] = cnt;
  __syncthreads();
#if FSTK_SEL2F
  }
#endif
  uint32_t pos = 0;
#pragma unroll
  for (uint32_t w = 0; w < kSel2Subs; ++w) pos += w < warp ? s_take[w] : 0u;
#pragma unroll 1
  for (uint32_t base = 0; base < my_c; base += 32 * kSel2Batch) {
    uint32_t idx[kSel2Batch], wpos[kSel2Batch];
    bool tk[kSel2Batch];
#pragma unroll
    for (uint32_t b = 0; b < kSel2Batch; ++b) {
      const uint32_t j = base + b * 32 + lane;
      const uint64_t k = j < my_c ? key_at(j) : 0ull;
      tk[b] = j < my_c and takes(k);
      const uint32_t m = __ballot_sync(0xffffffffu, tk[b]);
      wpos[b] = pos + __popc(m & ((1u << lane) - 1u));
      pos += __popc(m);
      idx[b] = ~static_cast<uint32_t>(k);
    }
    int32_t pg[kSel2Batch];
#pragma unroll
    for (uint32_t b = 0; b < kSel2Batch; ++b) pg[b] = tk[b] ? table[idx[b] >> p.page_bits] : 0;
#pragma unroll
    for (uint32_t b = 0; b < kSel2Batch; ++b)
      if (tk[b] and wpos[b] < p.topk) out[wpos[b]] = (pg[b] << p.page_bits) | static_cast<int32_t>(idx[b] & page_mask);
  }
}

// ---------------------------------------------------------------------------
// Device-side repair of rows whose threshold was above their k-th score
// ---------------------------------------------------------------------------

struct RepairParams {
  const int32_t* fallback;      // [rows] from the select kernel
  const int32_t* num_fallback;  // [1]
  const uint4* q;               // [rows, 32 x 128 fp8] = 256 uint4 per row (FSTK_MX: 32 x 64 B packed = 128 uint4)
  uint4* q_c;
  const uint4* q_sf;  // FSTK_MX: [rows, 32] int32 = 8 uint4 per row; else unused
  uint4* q_sf_c;
  const float* w;  // [rows, 32], row stride w_stride
  float* w_c;      // [rows, 32]
  const int32_t* ks;
  const int32_t* ke;
  int32_t* ks_c;
  int32_t* ke_c;
  const float* tau;      // the main pass's thresholds
  float* tau_c;
  int32_t* cand_count;  // [rows, num_sub]: read (overflow or too few), then reset
  unsigned long long* stats;
  uint32_t w_stride;
  uint32_t rows;
  uint32_t num_sub;
  uint32_t cand_sub_cap;
  const int32_t* tlo;  // K31PF_FSTK_TLO: [rows, kTloWords] ladders from fstk_tau_select_kernel; nullptr = the stock -inf repair
  uint32_t topk;
#if FSTK_RSPLIT
  int32_t* rmap;      // K31PF_FSTK_RSPLIT: [2 * rows] out rows (c), then key column bases (the row's ks)
  int32_t* seg_info;  // K31PF_FSTK_RSPLIT: [4] = {n S, n, S, 0}
#endif
};

constexpr uint32_t kRepairThreads = 256;
constexpr uint32_t kTloWords = 12;  // K31PF_FSTK_TLO: a row's ladder = t_0..t_7 (ordered keys), B, 3 pad words (48 B)

// Gathers the listed rows into compact arrays for a compacting filter pass: a row whose sub-list
// overflowed keeps its threshold (it has more than topk keys above it), a row with fewer than topk
// candidates gets tau = -inf. Rows after the list up to the q-block boundary get an empty window at
// the last listed row's start. A no-op when the list is empty.
__global__ __launch_bounds__(kRepairThreads) void fstk_repair_prep_kernel(const RepairParams p) {
  const uint32_t n = cute::min(static_cast<uint32_t>(max(*p.num_fallback, 0)), p.rows);
  const uint32_t n_pad = cute::min((n + 3) / 4 * 4, p.rows);
  const uint32_t tx = threadIdx.x;
  if (blockIdx.x == 0 and tx == 0 and p.stats != nullptr) {
    atomicAdd(p.stats + kStatCalls, 1ull);
    atomicAdd(p.stats + kStatRepairRows, static_cast<unsigned long long>(n));
    atomicMax(p.stats + kStatMaxRepair, static_cast<unsigned long long>(n));
    if (n > 0) atomicAdd(p.stats + kStatRepairCalls, 1ull);
  }
#pragma unroll 1
  for (uint32_t i = blockIdx.x; i < n_pad; i += gridDim.x) {
    if (i < n) {
      const uint32_t src = static_cast<uint32_t>(p.fallback[i]);
      constexpr uint32_t kQU4 = FSTK_MX ? 128 : 256;
      if (tx < kQU4) p.q_c[static_cast<uint64_t>(i) * kQU4 + tx] = p.q[static_cast<uint64_t>(src) * kQU4 + tx];
      if constexpr (FSTK_MX != 0 and FSTK_MX_MUTANT != 3)
        if (tx < 8) p.q_sf_c[static_cast<uint64_t>(i) * 8 + tx] = p.q_sf[static_cast<uint64_t>(src) * 8 + tx];
      if (tx < 32) p.w_c[i * 32 + tx] = p.w[static_cast<uint64_t>(src) * p.w_stride + tx];
      if (tx == 0) {
        bool overflow = false;
        uint32_t c_sum = 0;  // K31PF_FSTK_TLO: the row's filter survivors (meaningful when no sub-list overflowed)
        for (uint32_t w = 0; w < p.num_sub; ++w) {
          const uint32_t cw = static_cast<uint32_t>(p.cand_count[src * p.num_sub + w]);
          overflow |= cw > p.cand_sub_cap;
          c_sum += cw;
        }
        for (uint32_t w = 0; w < p.num_sub; ++w) p.cand_count[src * p.num_sub + w] = 0;
        p.ks_c[i] = p.ks[src];
        p.ke_c[i] = p.ke[src];
        float tc = overflow ? p.tau[src] : -cute::numeric_limits<float>::infinity();
        if (not overflow and p.tlo != nullptr and isfinite(p.tau[src])) {
          // K31PF_FSTK_TLO: the highest ladder threshold whose guaranteed survivors reach topk (c was read above, before the reset).
          const int32_t* lad = p.tlo + static_cast<uint64_t>(src) * kTloWords;
#if FSTK_TLO_MUTANT == 1
          const int64_t b = 0;  // PLANT: B ignored
#else
          const int64_t b = lad[8];
#endif
#pragma unroll 1
          for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t t = static_cast<uint32_t>(lad[j]);
            if (t > 0x007FFFFFu and static_cast<int64_t>(c_sum) + 128 * static_cast<int64_t>(j + 1) - b >= static_cast<int64_t>(p.topk)) {
              tc = ordered_key_to_float(t);
              if (p.stats != nullptr) atomicAdd(p.stats + kStatTloRows, 1ull);
              break;
            }
          }
        }
        p.tau_c[i] = tc;
      }
    } else if (tx == 0) {
      const int32_t start = p.ks[p.fallback[n - 1]];
      p.ks_c[i] = start;
      p.ke_c[i] = start;
      p.tau_c[i] = cute::numeric_limits<float>::infinity();
    }
  }
}

#if FSTK_RSPLIT
// K31PF_FSTK_RSPLIT: S for n listed rows in a rows-row compact buffer: the largest multiple of 4 <= min(kRsplitSMax, rows / n), or 1
// (the stock layout) when that is below 4 or the list is empty. n S <= rows always.
CUTLASS_DEVICE uint32_t fstk_rsplit_s(const uint32_t n, const uint32_t rows) {
  if (n == 0) return 1u;
  uint32_t s = cute::min(static_cast<uint32_t>(kRsplitSMax), rows / n) / 4u * 4u;
#if FSTK_RSPLIT_MUTANT == 4
  if (s >= 8u) s = 6u;  // PLANT: S not a multiple of 4
#endif
  return s < 4u ? 1u : s;
}

// K31PF_FSTK_RSPLIT: the split repair's prep. List entry i owns compact rows c = i S + j (j < S): the row's q / q_sf / w, the window
// segment [ks + j seg, ks + (j + 1) seg) clipped to [ks, ke) with seg = ceil(len / S) (empty segments: ks_c = ke_c = ke), and the stock
// threshold rule (overflow -> tau; else the TLO ladder threshold when one fits; else -inf) from the main pass's counts, read without the
// stock reset (no CTA here writes cand_count, so segment CTAs cannot race a reset). rmap[c] = c, rmap[rows + c] = ks; seg_info =
// {n S, n, S, 0}. kStatTloRows counts a list entry once (j == 0). S == 1: the stock layout and padding.
__global__ __launch_bounds__(kRepairThreads) void fstk_repair_prep2_kernel(const RepairParams p) {
  const uint32_t n = cute::min(static_cast<uint32_t>(max(*p.num_fallback, 0)), p.rows);
  const uint32_t S = fstk_rsplit_s(n, p.rows);
  const uint32_t nc = n * S;
  const uint32_t n_pad = S == 1u ? cute::min((n + 3) / 4 * 4, p.rows) : nc;
  const uint32_t tx = threadIdx.x;
  if (blockIdx.x == 0 and tx == 0) {
    if (p.stats != nullptr) {
      atomicAdd(p.stats + kStatCalls, 1ull);
      atomicAdd(p.stats + kStatRepairRows, static_cast<unsigned long long>(n));
      atomicMax(p.stats + kStatMaxRepair, static_cast<unsigned long long>(n));
      if (n > 0) atomicAdd(p.stats + kStatRepairCalls, 1ull);
    }
    p.seg_info[0] = static_cast<int32_t>(nc);
    p.seg_info[1] = static_cast<int32_t>(n);
    p.seg_info[2] = static_cast<int32_t>(S);
    p.seg_info[3] = 0;
  }
#pragma unroll 1
  for (uint32_t c = blockIdx.x; c < n_pad; c += gridDim.x) {
    if (c < nc) {
      const uint32_t i = c / S, j = c - i * S;
      const uint32_t src = static_cast<uint32_t>(p.fallback[i]);
      constexpr uint32_t kQU4 = FSTK_MX ? 128 : 256;
      if (tx < kQU4) p.q_c[static_cast<uint64_t>(c) * kQU4 + tx] = p.q[static_cast<uint64_t>(src) * kQU4 + tx];
      if constexpr (FSTK_MX != 0 and FSTK_MX_MUTANT != 3)
        if (tx < 8) p.q_sf_c[static_cast<uint64_t>(c) * 8 + tx] = p.q_sf[static_cast<uint64_t>(src) * 8 + tx];
      if (tx < 32) p.w_c[static_cast<uint64_t>(c) * 32 + tx] = p.w[static_cast<uint64_t>(src) * p.w_stride + tx];
      if (tx == 0) {
        const int64_t ks = p.ks[src];
        const int64_t ke = p.ke[src] > p.ks[src] ? p.ke[src] : p.ks[src];
        const int64_t seg = (ke - ks + S - 1) / S;
        const int64_t a = ks + static_cast<int64_t>(j) * seg, b = ks + static_cast<int64_t>(j + 1) * seg;
        const int64_t s0 = a < ke ? a : ke;
        int64_t s1 = b < ke ? b : ke;
#if FSTK_RSPLIT_MUTANT == 2
        if (s1 > s0) s1 -= 1;  // PLANT: the segment's last key dropped
#endif
        p.ks_c[c] = static_cast<int32_t>(s0);
        p.ke_c[c] = static_cast<int32_t>(s1);
        p.rmap[c] = static_cast<int32_t>(c);
        p.rmap[p.rows + c] = static_cast<int32_t>(ks);
        bool overflow = false;
        uint32_t c_sum = 0;
        for (uint32_t w = 0; w < p.num_sub; ++w) {
          const uint32_t cw = static_cast<uint32_t>(p.cand_count[src * p.num_sub + w]);
          overflow |= cw > p.cand_sub_cap;
          c_sum += cw;
        }
        float tc = overflow ? p.tau[src] : -cute::numeric_limits<float>::infinity();
        if (not overflow and p.tlo != nullptr and isfinite(p.tau[src])) {
          const int32_t* lad = p.tlo + static_cast<uint64_t>(src) * kTloWords;
          const int64_t bk = lad[8];
#pragma unroll 1
          for (uint32_t jj = 0; jj < 8; ++jj) {
            const uint32_t t = static_cast<uint32_t>(lad[jj]);
            if (t > 0x007FFFFFu and static_cast<int64_t>(c_sum) + 128 * static_cast<int64_t>(jj + 1) - bk >= static_cast<int64_t>(p.topk)) {
              tc = ordered_key_to_float(t);
              if (j == 0 and p.stats != nullptr) atomicAdd(p.stats + kStatTloRows, 1ull);
              break;
            }
          }
        }
        p.tau_c[c] = tc;
      }
    } else if (tx == 0) {
      const int32_t start = p.ks[p.fallback[n - 1]];
      p.ks_c[c] = start;
      p.ke_c[c] = start;
      p.tau_c[c] = cute::numeric_limits<float>::infinity();
      p.rmap[c] = static_cast<int32_t>(c);
      p.rmap[p.rows + c] = start;
    }
  }
}
#endif  // FSTK_RSPLIT

// ---------------------------------------------------------------------------
// Host
// ---------------------------------------------------------------------------

inline CUtensorMap make_map_2d(
    const void* base,
    CUtensorMapDataType dtype,
    uint64_t inner,
    uint64_t outer,
    uint64_t outer_stride_bytes,
    uint32_t box_inner,
    uint32_t box_outer,
    CUtensorMapSwizzle swizzle) {
  CUtensorMap map{};
  uint64_t dim[2] = {inner, outer};
  uint64_t stride[1] = {outer_stride_bytes};
  uint32_t box[2] = {box_inner, box_outer};
  uint32_t elem_stride[2] = {1, 1};
  const CUresult rc = cuTensorMapEncodeTiled(
      &map,
      dtype,
      2,
      const_cast<void*>(base),
      dim,
      stride,
      box,
      elem_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  sglang::host::RuntimeCheck(rc == CUDA_SUCCESS, "fstk: cuTensorMapEncodeTiled failed with ", static_cast<int>(rc));
  return map;
}

namespace {
// Sets a kernel's dynamic-SMEM limit once per JIT module, kernel and device. Internal linkage on purpose: his
// runtime::init_per_device keeps its flag in a template static keyed only by (Tag, Fn), which is one process-wide (GNU unique)
// symbol, so a second JIT module instantiating the same kernel names in one process skipped the attribute and its launch
// failed with 'invalid argument' (prefill-k fkv2-6705; fcal2's probe build).
template <auto kKernel>
inline void set_smem_once(const DLDevice device, const size_t bytes) {
  using namespace sglang::host;
  static bool done[64] = {};
  bool& d = done[static_cast<uint32_t>(device.device_id) & 63u];
  if (!d) {
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != device.device_id) cudaSetDevice(device.device_id);
    runtime::set_max_dynamic_smem(kKernel, bytes);
    if (prev != device.device_id) cudaSetDevice(prev);
    d = true;
  }
}
}  // namespace

template <typename T>
inline T* opt_ptr(tvm::ffi::TensorView t) {
  return t.size(0) > 0 ? static_cast<T*>(t.data_ptr()) : nullptr;
}

// The optional tensors of a score call (empty tensors when unused).
struct ScoreExtras {
  tvm::ffi::TensorView tau_out;       // kModeTau: [T] fp32
  tvm::ffi::TensorView lengths;       // kModeTau: [T] int32
  tvm::ffi::TensorView row_map;       // repair: [T] int32
  tvm::ffi::TensorView num_rows_dev;  // repair: [1] int32
  tvm::ffi::TensorView stats;         // [kNumStats] int64
  int64_t topk;
  int64_t rank;
  int64_t keep_all;
  int64_t ks_div;
  tvm::ffi::TensorView q_sf;  // FSTK_MX: [T, 32] int32 UE8M0 words; unused by the FP8 build
};

template <int kMode, bool kReuseKV, int kLayout, uint32_t kAluHeads>
inline void score_impl(
    tvm::ffi::TensorView q,        // [T, 32, 128] e4m3
    tvm::ffi::TensorView kv,       // [N, 128] e4m3
    tvm::ffi::TensorView kv_scale, // [N] fp32
    tvm::ffi::TensorView weights,  // [T, 32] fp32
    tvm::ffi::TensorView ks,       // [T] int32
    tvm::ffi::TensorView ke,       // [T] int32
    tvm::ffi::TensorView order,    // [num_q_blocks] int32 (or empty: identity)
    tvm::ffi::TensorView logits,   // kModeLogits: [T, stride] fp32
    tvm::ffi::TensorView tau,      // kModeFilter: [T] fp32
    tvm::ffi::TensorView cand_key,
    tvm::ffi::TensorView cand_count,
    const ScoreExtras& x,
    int64_t num_ctas) {
  using namespace sglang::host;
  using Traits = LayoutTraits<kLayout>;
  const auto num_q = static_cast<uint32_t>(q.size(0));
  const auto num_kv = static_cast<uint32_t>(kv.size(0));
#if FSTK_MX
  RuntimeCheck(q.size(1) == kNumHeads and q.size(2) == kHeadDim / 2 and q.stride(0) == kNumHeads * kHeadDim / 2,
               "fstk mx: q must be contiguous [T, 32, 64] packed e2m1");
  RuntimeCheck(kv.size(1) == kHeadDim / 2, "fstk mx: kv must be [N, 64] packed e2m1");
  RuntimeCheck(x.q_sf.size(0) == num_q and x.q_sf.size(1) == kNumHeads and x.q_sf.stride(0) == kNumHeads,
               "fstk mx: q_sf must be contiguous [T, 32] int32");
  RuntimeCheck(kv_scale.size(0) == num_kv, "fstk mx: kv_scale must be [N] int32 UE8M0 words");
#else
  RuntimeCheck(q.size(1) == kNumHeads and q.size(2) == kHeadDim, "fstk: q must be [T, 32, 128]");
  RuntimeCheck(kv.size(1) == kHeadDim, "fstk: kv must be [N, 128]");
#endif
  RuntimeCheck(weights.size(0) == num_q and weights.size(1) == kNumHeads, "fstk: weights must be [T, 32]");
  RuntimeCheck(num_q > 0 and num_kv > 0, "fstk: empty input");

  ScoreParams params{};
  params.num_q_tokens = num_q;
  params.num_kv_tokens = num_kv;
  params.num_q_blocks = (num_q + Traits::kBlockQ - 1) / Traits::kBlockQ;
  params.ks = static_cast<const uint32_t*>(ks.data_ptr());
  params.ke = static_cast<const uint32_t*>(ke.data_ptr());
  params.ks_div = static_cast<uint32_t>(x.ks_div);
  RuntimeCheck(x.ks_div >= 1, "fstk: ks_div must be >= 1");
  params.order = order.size(0) > 0 ? static_cast<const int32_t*>(order.data_ptr()) : nullptr;
  if (params.order != nullptr) RuntimeCheck(order.size(0) == params.num_q_blocks, "fstk: order must list every q-block");
  params.stats = opt_ptr<unsigned long long>(x.stats);
  params.row_map = opt_ptr<const int32_t>(x.row_map);
  params.num_rows_dev = opt_ptr<const int32_t>(x.num_rows_dev);
  RuntimeCheck((params.row_map == nullptr) == (params.num_rows_dev == nullptr), "fstk: row_map needs num_rows");
  RuntimeCheck(params.row_map == nullptr or kMode == kModeFilterCompact, "fstk: row_map is for the compacting filter");
#if FSTK_RSPLIT
  RuntimeCheck(params.row_map == nullptr or x.row_map.size(0) >= 2 * static_cast<int64_t>(num_q),
               "fstk: K31PF_FSTK_RSPLIT row_map must be int32 [2 * rows] (out rows, then key column bases)");
#endif
  if constexpr (kMode == kModeLogits) {
    params.logits = static_cast<float*>(logits.data_ptr());
    params.logits_stride = static_cast<uint32_t>(logits.stride(0));
  }
  if constexpr (kMode == kModeNoStore) params.sink = static_cast<float*>(logits.data_ptr());
  if constexpr (kMode == kModeFilter or kMode == kModeFilterCompact) {
    constexpr uint32_t kSub = Traits::kBase == 5 ? kNumSubLists5 : kNumMathWarps;
    params.tau = static_cast<const float*>(tau.data_ptr());
    RuntimeCheck(cand_key.size(1) == kSub and cand_count.size(1) == kSub,
                 "fstk: candidate buffers must be [T, ", kSub, ", sub_cap] and [T, ", kSub, "]");
    params.cand_key = static_cast<uint64_t*>(cand_key.data_ptr());
    params.cand_count = static_cast<int32_t*>(cand_count.data_ptr());
    params.cand_sub_cap = static_cast<uint32_t>(cand_key.size(2));
    params.topk = static_cast<uint32_t>(x.topk);
    if constexpr (Traits::kBase == 5)
      RuntimeCheck(x.topk > 0 and params.cand_sub_cap >= params.topk + 64, "fstk: layout 5 needs sub_cap >= topk + 64");
  }
  if constexpr (kMode == kModeTau) {
    RuntimeCheck(x.tau_out.size(0) == num_q and x.lengths.size(0) == num_q, "fstk: tau mode needs tau_out and lengths");
    params.tau_out = static_cast<float*>(x.tau_out.data_ptr());
    params.lengths = static_cast<const int32_t*>(x.lengths.data_ptr());
    params.topk = static_cast<uint32_t>(x.topk);
    params.rank = static_cast<uint32_t>(x.rank);
    params.keep_all = static_cast<uint32_t>(x.keep_all);
#if FSTK_TSPLIT
    // K31PF_FSTK_TSPLIT: the key dump (int64 [>= T * 512], 4 KiB a row) in place of the in-kernel select (fail closed when short).
    RuntimeCheck(cand_key.size(0) >= static_cast<int64_t>(num_q) * 512, "fstk: K31PF_FSTK_TSPLIT needs a key dump of T * 512 int64");
    params.cand_key = static_cast<uint64_t*>(cand_key.data_ptr());
#endif
  }

#if FSTK_MX
  constexpr uint32_t kRowBytes = kHeadDim / 2;  // packed e2m1: 64 B a (token, head) or a key; 64-B swizzle (DeepGEMM FP4)
  const auto map_q = make_map_2d(
      q.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, kRowBytes, uint64_t(num_q) * kNumHeads, kRowBytes, kRowBytes,
      Traits::kBlockQ * kNumHeads, CU_TENSOR_MAP_SWIZZLE_64B);
  const auto map_kv = make_map_2d(
      kv.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, kRowBytes, num_kv, kv.stride(0), kRowBytes, Traits::kSplitKV,
      CU_TENSOR_MAP_SWIZZLE_64B);
  const auto map_sf_kv = make_map_2d(
      kv_scale.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_INT32, num_kv, 1, (uint64_t(num_kv) * 4 + 15) / 16 * 16,
      Traits::kSplitKV, 1, CU_TENSOR_MAP_SWIZZLE_NONE);
  const auto map_sf_q = make_map_2d(
      x.q_sf.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_INT32, uint64_t(num_q) * kNumHeads, 1,
      (uint64_t(num_q) * kNumHeads * 4 + 15) / 16 * 16, Traits::kBlockQ * kNumHeads, 1, CU_TENSOR_MAP_SWIZZLE_NONE);
#else
  const auto map_q = make_map_2d(
      q.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, kHeadDim, uint64_t(num_q) * kNumHeads, kHeadDim, kHeadDim,
      Traits::kBlockQ * kNumHeads, CU_TENSOR_MAP_SWIZZLE_128B);
  const auto map_kv = make_map_2d(
      kv.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, kHeadDim, num_kv, kv.stride(0), kHeadDim, Traits::kSplitKV,
      CU_TENSOR_MAP_SWIZZLE_128B);
  const auto map_sf_kv = make_map_2d(
      kv_scale.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, num_kv, 1, (uint64_t(num_kv) * 4 + 15) / 16 * 16,
      Traits::kSplitKV, 1, CU_TENSOR_MAP_SWIZZLE_NONE);
  const auto& map_sf_q = map_sf_kv;  // unused by the FP8 kernel
#endif
  const auto map_w = make_map_2d(
      weights.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, kNumHeads, num_q, weights.stride(0) * 4, kNumHeads,
      Traits::kBlockQ, CU_TENSOR_MAP_SWIZZLE_NONE);

  using SharedStorage = fstk_dg_layout::MQALogitsSharedStorage<
      kNumHeads, kHeadDim, FSTK_MX != 0, Traits::kBlockQ, Traits::kSplitKV, kNumQStages, Traits::kNumKVStages,
      fstk_tmem_stages<kLayout>(), fstk_qk_t, float>;
  // K31PF_FSTK_SFW (a): one 8-byte mbarrier a KV stage after the DeepGEMM storage.
  constexpr size_t kSfwBytes = (FSTK_SFW != 0 and FSTK_MX != 0 and (FSTK_SFW_PARTS & 1) != 0) ? 8 * Traits::kNumKVStages : 0;
  constexpr size_t kSmem = sizeof(SharedStorage) + kSfwBytes;
  constexpr auto kernel = fstk_score_kernel<kMode, kReuseKV, kLayout, kAluHeads>;
  const DLDevice device = q.device();
  set_smem_once<kernel>(device, kSmem);
  LaunchKernel(static_cast<uint32_t>(num_ctas), Traits::kNumThreads, device, kSmem)
      .enable_pdl(false)(kernel, params, map_q, map_kv, map_sf_kv, map_w, map_sf_q);
}

template <int kLayout, uint32_t kAluHeads>
inline void score_dispatch(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView kv,
    tvm::ffi::TensorView kv_scale,
    tvm::ffi::TensorView weights,
    tvm::ffi::TensorView ks,
    tvm::ffi::TensorView ke,
    tvm::ffi::TensorView order,
    tvm::ffi::TensorView logits,
    tvm::ffi::TensorView tau,
    tvm::ffi::TensorView cand_key,
    tvm::ffi::TensorView cand_count,
    const ScoreExtras& x,
    int64_t mode,
    int64_t reuse_kv,
    int64_t num_ctas) {
#define FSTK_SCORE(M, R) \
  score_impl<M, R, kLayout, kAluHeads>(q, kv, kv_scale, weights, ks, ke, order, logits, tau, cand_key, cand_count, x, num_ctas)
#if FSTK_SERVING
  // The serving build instantiates only the threshold, filter and repair passes.
  sglang::host::RuntimeCheck(
      mode == kModeTau or mode == kModeFilter or mode == kModeFilterCompact, "fstk serving: bad mode ", mode);
  if (mode == kModeTau) return FSTK_SCORE(kModeTau, false);
  if (mode == kModeFilterCompact) return FSTK_SCORE(kModeFilterCompact, false);
  return FSTK_SCORE(kModeFilter, false);
#else
  switch (mode) {
    case kModeLogits:
      return FSTK_SCORE(kModeLogits, false);
    case kModeNoEpi:
      if (reuse_kv) return FSTK_SCORE(kModeNoEpi, true);
      return FSTK_SCORE(kModeNoEpi, false);
    case kModeNoStore:
      return FSTK_SCORE(kModeNoStore, false);
    case kModeFilter:
      return FSTK_SCORE(kModeFilter, false);
    case kModeTau:
      if constexpr (LayoutTraits<kLayout>::kBase == 5) return FSTK_SCORE(kModeTau, false);
      [[fallthrough]];
    case kModeFilterCompact:
      if constexpr (LayoutTraits<kLayout>::kBase == 5) return FSTK_SCORE(kModeFilterCompact, false);
      [[fallthrough]];
    default:
      sglang::host::RuntimeCheck(false, "fstk: bad mode ", mode, " for layout ", kLayout);
  }
#endif
#undef FSTK_SCORE
}

#if FSTK_TSPLIT
// K31PF_FSTK_TSPLIT v2: the split tau select. One warp a row; lane L holds the sorted runs of threads L, L + 32, L + 64 and L + 96 of
// the row's warpgroup (32 keys in registers). tau = the largest ordered key T with at least rank kept keys >= T, found by R's bisection
// on the ordered key with one warp reduction a round, inside TAUR4's bounds when 1 <= rank <= 1024: with j = (rank - 1) / 128,
// min_t run_t[j] <= tau <= max_t run_t[j] (at most 128 j < rank keys exceed max_t run_t[j]; at least 128 (j + 1) >= rank keys are
// >= min_t run_t[j]). Each run is counted in 4 compares (a binary search on its first 7 keys, then the 8th). R's +inf / -inf rules, so
// tau_out[row] is R's bit for bit. The keys were written by the tau pass, the previous grid on this stream (PDL off on both launches),
// so the read-only path is safe here.
struct TauSelParams {
  const uint32_t* keys;  // [rows, 1024]: thread t's 8 kept keys at t * 8, descending (the tau pass's dump)
  const int32_t* lengths;
  float* tau_out;
  uint32_t rows;
  uint32_t rank;
  uint32_t topk;
  uint32_t keep_all;
  int32_t* tlo;  // K31PF_FSTK_TLO: [rows, kTloWords] repair ladders out; nullptr = not written
};

__device__ __forceinline__ bool tsplit_ge(const uint32_t x, const uint32_t m) {
#if FSTK_TSPLIT_MUTANT == 1
  return x > m;  // PLANT: strict compare in the run search
#else
  return x >= m;
#endif
}

// a[b .. b + 7] descending: the number of keys >= m, in 4 compares.
template <uint32_t b>
__device__ __forceinline__ uint32_t tsplit_run_count(const uint32_t (&a)[32], const uint32_t m) {
  uint32_t n = tsplit_ge(a[b + 3], m) ? 4u : 0u;
  const uint32_t x = n ? a[b + 5] : a[b + 1];
  n += tsplit_ge(x, m) ? 2u : 0u;
  const uint32_t y = (n & 4u) ? ((n & 2u) ? a[b + 6] : a[b + 4]) : ((n & 2u) ? a[b + 2] : a[b + 0]);
  n += tsplit_ge(y, m) ? 1u : 0u;
  n += tsplit_ge(a[b + 7], m) ? 1u : 0u;
  return n;
}

__global__ __launch_bounds__(128) void fstk_tau_select_kernel(const TauSelParams p) {
  constexpr uint32_t kNegInfKey = 0x007FFFFFu;  // ordered_key(-inf)
  const uint32_t lane = threadIdx.x % 32u;
  const uint32_t row = blockIdx.x * 4u + threadIdx.x / 32u;
  if (row >= p.rows) return;  // warp-uniform: the whole warp leaves before any warp reduction
#if FSTK_TSPLIT_MUTANT == 3
  const uint32_t src_row = (row ^ 1u) < p.rows ? (row ^ 1u) : row;  // PLANT: the neighbour row's keys
#else
  const uint32_t src_row = row;
#endif
  const uint4* src = reinterpret_cast<const uint4*>(p.keys) + static_cast<uint64_t>(src_row) * 256u;
  uint32_t k[32];  // k[8 q .. 8 q + 7] = the sorted run of thread lane + 32 q
#pragma unroll
  for (uint32_t q = 0; q < 4; ++q) {
    const uint4 v0 = __ldg(src + 2u * (lane + 32u * q));
    const uint4 v1 = __ldg(src + 2u * (lane + 32u * q) + 1u);
    k[8 * q + 0] = v0.x;
    k[8 * q + 1] = v0.y;
    k[8 * q + 2] = v0.z;
    k[8 * q + 3] = v0.w;
    k[8 * q + 4] = v1.x;
    k[8 * q + 5] = v1.y;
    k[8 * q + 6] = v1.z;
    k[8 * q + 7] = v1.w;
  }
  uint32_t real = 0;
#pragma unroll
  for (uint32_t j = 0; j < 32; ++j) real += k[j] > kNegInfKey ? 1u : 0u;
  const uint32_t total = __reduce_add_sync(0xffffffffu, real);
  uint32_t lo = 0;
  if (total >= p.rank) {
    lo = kNegInfKey + 1;
    uint32_t hi = 0xFFFFFFFFu;
    if (p.rank >= 1u and p.rank <= 1024u) {  // TAUR4's bounds over the 128 runs (proof above)
      const uint32_t j = (p.rank - 1u) / 128u;
      uint32_t mn = 0xFFFFFFFFu, mx = 0u;
#pragma unroll
      for (uint32_t q = 0; q < 4; ++q) {
        uint32_t kj = k[8 * q];
#pragma unroll
        for (uint32_t i = 1; i < 8; ++i)
          if (i == j) kj = k[8 * q + i];
        mn = cute::min(mn, kj);
        mx = cute::max(mx, kj);
      }
      lo = cute::max(__reduce_min_sync(0xffffffffu, mn), kNegInfKey + 1);
#if FSTK_TSPLIT_MUTANT == 4
      hi = __reduce_min_sync(0xffffffffu, mn);  // PLANT: the upper bound is the lower bound
#else
      hi = __reduce_max_sync(0xffffffffu, mx);
#endif
    }
#pragma unroll 1
    while (lo < hi) {
      const uint32_t mid = lo + static_cast<uint32_t>((static_cast<uint64_t>(hi - lo) + 1) / 2);
      const uint32_t c = (tsplit_run_count<0>(k, mid) + tsplit_run_count<8>(k, mid)) +
                         (tsplit_run_count<16>(k, mid) + tsplit_run_count<24>(k, mid));
      if (__reduce_add_sync(0xffffffffu, c) >= p.rank)
        lo = mid;
      else
        hi = mid - 1;
    }
  }
  if (p.tlo != nullptr) {  // K31PF_FSTK_TLO: the row's repair ladder (warp-uniform branch)
#if FSTK_TLO_MUTANT == 3
    const uint32_t u = lo;  // PLANT: the -0.0 keys that compare equal to tau = +0.0 are not counted in B
#else
    const uint32_t u = lo == 0x80000000u ? 0x7FFFFFFFu : lo;  // the smallest ordered key whose float compares >= tau
#endif
    uint32_t cb = 0;
#pragma unroll
    for (uint32_t j = 0; j < 32; ++j) cb += k[j] >= u ? 1u : 0u;
    const uint32_t b = __reduce_add_sync(0xffffffffu, cb);
    uint32_t tj = 0;
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
#if FSTK_TLO_MUTANT == 2
      const uint32_t t = __reduce_max_sync(0xffffffffu, cute::max(cute::max(k[j], k[8 + j]), cute::max(k[16 + j], k[24 + j])));  // PLANT
#else
      const uint32_t t = __reduce_min_sync(0xffffffffu, cute::min(cute::min(k[j], k[8 + j]), cute::min(k[16 + j], k[24 + j])));
#endif
      if (lane == j) tj = t;
    }
#if FSTK_TLO_MUTANT == 4
    const uint32_t lrow = (row ^ 1u) < p.rows ? (row ^ 1u) : row;  // PLANT: the neighbour row's slot
#else
    const uint32_t lrow = row;
#endif
    int32_t* const lad = p.tlo + static_cast<uint64_t>(lrow) * kTloWords;
    if (lane < 8)
      lad[lane] = static_cast<int32_t>(tj);
    else if (lane == 8)
      lad[8] = static_cast<int32_t>(b);
    else if (lane < kTloWords)
      lad[lane] = 0;
  }
  if (lane == 0) {
    const int32_t len = __ldg(p.lengths + row);
    float t = ordered_key_to_float(lo);
    if (len <= static_cast<int32_t>(p.topk))
      t = cute::numeric_limits<float>::infinity();
    else if (len <= static_cast<int32_t>(p.keep_all) or total < p.rank)
      t = -cute::numeric_limits<float>::infinity();
    p.tau_out[row] = t;
  }
}
#endif  // FSTK_TSPLIT

struct FusedIndexerTopK {
  // mode: 0 logits, 1 no-epilogue, 2 no-store, 3 filter, 4 tau, 5 compacting filter (4, 5: layout 5);
  // reuse_kv only with
  // mode 1 (calibration). layout: see LayoutTraits; alu_heads: 0 or 16 (dg_reduce).
  static void score(
      tvm::ffi::TensorView q,
      tvm::ffi::TensorView kv,
      tvm::ffi::TensorView kv_scale,
      tvm::ffi::TensorView weights,
      tvm::ffi::TensorView ks,
      tvm::ffi::TensorView ke,
      tvm::ffi::TensorView order,
      tvm::ffi::TensorView logits,
      tvm::ffi::TensorView tau,
      tvm::ffi::TensorView cand_key,
      tvm::ffi::TensorView cand_count,
      tvm::ffi::TensorView tau_out,
      tvm::ffi::TensorView lengths,
      tvm::ffi::TensorView row_map,
      tvm::ffi::TensorView num_rows,
      tvm::ffi::TensorView stats,
      tvm::ffi::TensorView q_sf,
      int64_t topk,
      int64_t rank,
      int64_t keep_all,
      int64_t ks_div,
      int64_t mode,
      int64_t reuse_kv,
      int64_t layout,
      int64_t alu_heads,
      int64_t num_ctas) {
    const ScoreExtras x{tau_out, lengths, row_map, num_rows, stats, topk, rank, keep_all, ks_div, q_sf};
#define FSTK_DISPATCH(LY, AH) \
  return score_dispatch<LY, AH>(q, kv, kv_scale, weights, ks, ke, order, logits, tau, cand_key, cand_count, x, mode, reuse_kv, num_ctas)
#if FSTK_SERVING
    sglang::host::RuntimeCheck(
        layout == FSTK_SERVING_LAYOUT and alu_heads == 0, "fstk serving: only layout ", FSTK_SERVING_LAYOUT);
    FSTK_DISPATCH(FSTK_SERVING_LAYOUT, 0);
#elif FSTK_MX
    // FSTK_MX: the MX score kernel is layout 5 only (static_assert in the kernel), dg_reduce without ALU heads.
    sglang::host::RuntimeCheck(layout == 5 and alu_heads == 0, "fstk mx: only layout 5 with alu_heads 0");
    FSTK_DISPATCH(5, 0);
#else
    sglang::host::RuntimeCheck(alu_heads == 0 or alu_heads == 16, "fstk: alu_heads must be 0 or 16");
    sglang::host::RuntimeCheck(layout >= 0 and layout <= 5, "fstk: layout must be 0..5");
    if (layout == 0) {
      if (alu_heads) FSTK_DISPATCH(0, 16);
      FSTK_DISPATCH(0, 0);
    }
    if (layout == 1) {
      if (alu_heads) FSTK_DISPATCH(1, 16);
      FSTK_DISPATCH(1, 0);
    }
    if (layout == 3) {
      if (alu_heads) FSTK_DISPATCH(3, 16);
      FSTK_DISPATCH(3, 0);
    }
    if (layout == 4) {
      if (alu_heads) FSTK_DISPATCH(4, 16);
      FSTK_DISPATCH(4, 0);
    }
    if (layout == 5) {
      if (alu_heads) FSTK_DISPATCH(5, 16);
      FSTK_DISPATCH(5, 0);
    }
    if (alu_heads) FSTK_DISPATCH(2, 16);
    FSTK_DISPATCH(2, 0);
#endif
#undef FSTK_DISPATCH
  }

  // row_list / num_list empty: one CTA per row of out; else the listed rows (grid-stride), with
  // rows that still lack topk candidates counted in stats instead of listed in fallback.
  static void select(
      tvm::ffi::TensorView cand_key,
      tvm::ffi::TensorView cand_count,
      tvm::ffi::TensorView lengths,
      tvm::ffi::TensorView row_to_batch,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView fallback,
      tvm::ffi::TensorView num_fallback,
      tvm::ffi::TensorView row_list,
      tvm::ffi::TensorView num_list,
      tvm::ffi::TensorView stats,
      int64_t page_size,
      int64_t num_ctas,
      int64_t smem_keys) {
    using namespace sglang::host;
    SelectParams p{};
    p.cand_key = static_cast<const uint64_t*>(cand_key.data_ptr());
    p.cand_count = static_cast<const int32_t*>(cand_count.data_ptr());
    p.lengths = static_cast<const int32_t*>(lengths.data_ptr());
    p.row_to_batch = static_cast<const int32_t*>(row_to_batch.data_ptr());
    p.page_table = static_cast<const int32_t*>(page_table.data_ptr());
    p.out = static_cast<int32_t*>(out.data_ptr());
    p.fallback = opt_ptr<int32_t>(fallback);
    p.num_fallback = opt_ptr<int32_t>(num_fallback);
    p.row_list = opt_ptr<const int32_t>(row_list);
    p.num_list = opt_ptr<const int32_t>(num_list);
    p.stats = opt_ptr<unsigned long long>(stats);
    p.page_table_stride = page_table.stride(0);
    p.num_rows = static_cast<uint32_t>(out.size(0));
    p.topk = static_cast<uint32_t>(out.size(1));
    p.num_sub = static_cast<uint32_t>(cand_key.size(1));
    p.cand_sub_cap = static_cast<uint32_t>(cand_key.size(2));
    RuntimeCheck(p.num_sub >= 1 and p.num_sub <= kNumMathWarps, "fstk: 1..8 candidate sub-lists");
    RuntimeCheck((p.fallback == nullptr) == (p.num_fallback == nullptr), "fstk: fallback needs num_fallback");
    RuntimeCheck((p.row_list == nullptr) == (p.num_list == nullptr), "fstk: row_list needs num_list");
#if FSTK_RSPLIT
    RuntimeCheck(p.row_list == nullptr or (num_list.size(0) >= 2 and p.num_sub == kNumSubLists5),
                 "fstk: K31PF_FSTK_RSPLIT repair select needs num_list = {n, S} and 4 sub-lists");
    RuntimeCheck(p.row_list == nullptr or (p.cand_sub_cap % 2 == 0 and reinterpret_cast<uintptr_t>(p.cand_key) % 16 == 0),
                 "fstk: K31PF_FSTK_RSPLIT v0.2 merge reads 16-byte key pairs (even cand_sub_cap, 16-byte aligned cand_key)");
#endif
    RuntimeCheck(page_size > 0 and (page_size & (page_size - 1)) == 0, "fstk: page_size must be a power of two");
    p.page_bits = static_cast<uint32_t>(__builtin_ctzll(static_cast<unsigned long long>(page_size)));
    if (p.num_rows == 0) return;
    RuntimeCheck(smem_keys == kSelectMaxKeys or smem_keys == kSelectRepairKeys, "fstk: select smem_keys 8192 or 16384");
    p.smem_keys = static_cast<uint32_t>(smem_keys);
    const uint32_t grid = p.row_list != nullptr ? static_cast<uint32_t>(std::min<int64_t>(num_ctas, p.num_rows)) : p.num_rows;
    const size_t smem = static_cast<size_t>(smem_keys) * sizeof(uint64_t);
    const DLDevice device = out.device();
    set_smem_once<fstk_select_kernel>(device, static_cast<size_t>(kSelectRepairKeys) * sizeof(uint64_t));
    LaunchKernel(grid, kSelectThreads, device, smem)(fstk_select_kernel, p);
  }

#if FSTK_TSPLIT
  // K31PF_FSTK_TSPLIT: keys int32 [>= rows * 1024] (the tau pass's dump), lengths int32 [rows], tau_out float32 [rows]. Same stream as
  // the tau pass, PDL off.
  static void tau_select(
      tvm::ffi::TensorView keys,
      tvm::ffi::TensorView lengths,
      tvm::ffi::TensorView tau_out,
      int64_t rank,
      int64_t topk,
      int64_t keep_all,
      tvm::ffi::TensorView tlo) {
    using namespace sglang::host;
    TauSelParams p{};
    p.tlo = opt_ptr<int32_t>(tlo);  // K31PF_FSTK_TLO: [rows, kTloWords] int32, or empty
    p.keys = static_cast<const uint32_t*>(keys.data_ptr());
    p.lengths = static_cast<const int32_t*>(lengths.data_ptr());
    p.tau_out = static_cast<float*>(tau_out.data_ptr());
    p.rows = static_cast<uint32_t>(tau_out.size(0));
    p.rank = static_cast<uint32_t>(rank);
    p.topk = static_cast<uint32_t>(topk);
    p.keep_all = static_cast<uint32_t>(keep_all);
    RuntimeCheck(keys.size(0) >= static_cast<int64_t>(p.rows) * 1024 and lengths.size(0) >= static_cast<int64_t>(p.rows),
                 "fstk: tau_select needs keys [rows * 1024] and lengths [rows]");
    RuntimeCheck(p.tlo == nullptr or (tlo.size(0) >= static_cast<int64_t>(p.rows) and tlo.size(1) == kTloWords and
                                      tlo.stride(0) == kTloWords),
                 "fstk: K31PF_FSTK_TLO ladder must be contiguous int32 [>= rows, 12]");
    if (p.rows == 0) return;
    LaunchKernel((p.rows + 3u) / 4u, 128u, tau_out.device()).enable_pdl(false)(fstk_tau_select_kernel, p);
  }
#endif  // FSTK_TSPLIT

  // K31PF_FSTK_SEL2: the main select (one CTA per row of out, layout 5's 4 sub-lists); same fallback contract as
  // select. mutant is a unit plant only (serving passes 0).
  static void select2(
      tvm::ffi::TensorView cand_key,
      tvm::ffi::TensorView cand_count,
      tvm::ffi::TensorView lengths,
      tvm::ffi::TensorView row_to_batch,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView fallback,
      tvm::ffi::TensorView num_fallback,
      tvm::ffi::TensorView stats,
      int64_t page_size,
      int64_t mutant) {
    using namespace sglang::host;
    Select2Params p{};
    p.cand_key = static_cast<const uint64_t*>(cand_key.data_ptr());
    p.cand_count = static_cast<const int32_t*>(cand_count.data_ptr());
    p.lengths = static_cast<const int32_t*>(lengths.data_ptr());
    p.row_to_batch = static_cast<const int32_t*>(row_to_batch.data_ptr());
    p.page_table = static_cast<const int32_t*>(page_table.data_ptr());
    p.out = static_cast<int32_t*>(out.data_ptr());
    p.fallback = opt_ptr<int32_t>(fallback);
    p.num_fallback = opt_ptr<int32_t>(num_fallback);
    p.stats = opt_ptr<unsigned long long>(stats);
    p.page_table_stride = page_table.stride(0);
    p.topk = static_cast<uint32_t>(out.size(1));
    p.cand_sub_cap = static_cast<uint32_t>(cand_key.size(2));
    p.mutant = static_cast<uint32_t>(mutant);
    RuntimeCheck(cand_key.size(1) == kSel2Subs and cand_count.size(1) == kSel2Subs, "fstk: select2 needs 4 sub-lists");
    RuntimeCheck(cand_count.stride(0) == kSel2Subs and out.stride(0) == out.size(1), "fstk: select2 needs contiguous rows");
    RuntimeCheck((p.fallback == nullptr) == (p.num_fallback == nullptr), "fstk: fallback needs num_fallback");
    RuntimeCheck(page_size > 0 and (page_size & (page_size - 1)) == 0, "fstk: page_size must be a power of two");
    p.page_bits = static_cast<uint32_t>(__builtin_ctzll(static_cast<unsigned long long>(page_size)));
    const int64_t rows = out.size(0);
    if (rows == 0) return;
    LaunchKernel(static_cast<uint32_t>(rows), kSel2Threads, out.device())(fstk_select2_kernel, p);
  }

  static void repair_prep(
      tvm::ffi::TensorView fallback,
      tvm::ffi::TensorView num_fallback,
      tvm::ffi::TensorView q,
      tvm::ffi::TensorView weights,
      tvm::ffi::TensorView ks,
      tvm::ffi::TensorView ke,
      tvm::ffi::TensorView q_c,
      tvm::ffi::TensorView w_c,
      tvm::ffi::TensorView ks_c,
      tvm::ffi::TensorView ke_c,
      tvm::ffi::TensorView tau,
      tvm::ffi::TensorView tau_c,
      tvm::ffi::TensorView cand_count,
      tvm::ffi::TensorView stats,
      tvm::ffi::TensorView q_sf,
      tvm::ffi::TensorView q_sf_c,
      int64_t cand_sub_cap,
      int64_t num_ctas,
      tvm::ffi::TensorView tlo,
      int64_t topk,
      tvm::ffi::TensorView rmap,
      tvm::ffi::TensorView seg_info) {
    using namespace sglang::host;
    RepairParams p{};
    p.tlo = opt_ptr<int32_t>(tlo);  // K31PF_FSTK_TLO: ladders from tau_select, or empty (stock repair)
    p.topk = static_cast<uint32_t>(topk);
    p.fallback = static_cast<const int32_t*>(fallback.data_ptr());
    p.num_fallback = static_cast<const int32_t*>(num_fallback.data_ptr());
    p.q = static_cast<const uint4*>(q.data_ptr());
    p.q_c = static_cast<uint4*>(q_c.data_ptr());
    p.w = static_cast<const float*>(weights.data_ptr());
    p.w_c = static_cast<float*>(w_c.data_ptr());
    p.w_stride = static_cast<uint32_t>(weights.stride(0));
    p.ks = static_cast<const int32_t*>(ks.data_ptr());
    p.ke = static_cast<const int32_t*>(ke.data_ptr());
    p.ks_c = static_cast<int32_t*>(ks_c.data_ptr());
    p.ke_c = static_cast<int32_t*>(ke_c.data_ptr());
    p.tau = static_cast<const float*>(tau.data_ptr());
    p.tau_c = static_cast<float*>(tau_c.data_ptr());
    p.cand_count = static_cast<int32_t*>(cand_count.data_ptr());
    p.cand_sub_cap = static_cast<uint32_t>(cand_sub_cap);
    p.stats = opt_ptr<unsigned long long>(stats);
    p.rows = static_cast<uint32_t>(q.size(0));
    p.num_sub = static_cast<uint32_t>(cand_count.size(1));
#if FSTK_MX
    RuntimeCheck(q.size(1) * q.size(2) == 128 * 16 and q.stride(0) == 128 * 16, "fstk mx: q rows must be 2048 contiguous bytes");
    RuntimeCheck(q_sf.size(0) == q.size(0) and q_sf.size(1) == kNumHeads and q_sf.stride(0) == kNumHeads and
                     q_sf_c.size(0) >= q.size(0) and q_sf_c.size(1) == kNumHeads and q_sf_c.stride(0) == kNumHeads,
                 "fstk mx: q_sf / q_sf_c must be contiguous [rows, 32] int32");
    p.q_sf = static_cast<const uint4*>(q_sf.data_ptr());
    p.q_sf_c = static_cast<uint4*>(q_sf_c.data_ptr());
#else
    RuntimeCheck(q.size(1) * q.size(2) == 256 * 16 and q.stride(0) == 256 * 16, "fstk: q rows must be 4096 contiguous bytes");
#endif
    RuntimeCheck(q_c.size(0) >= q.size(0) and ks_c.size(0) >= q.size(0), "fstk: compact buffers too small");
    RuntimeCheck(p.tlo == nullptr or (tlo.size(0) >= static_cast<int64_t>(p.rows) and tlo.size(1) == kTloWords and
                                      tlo.stride(0) == kTloWords and topk > 0),
                 "fstk: K31PF_FSTK_TLO ladder must be contiguous int32 [>= rows, 12], topk > 0");
#if FSTK_RSPLIT
    // K31PF_FSTK_RSPLIT: rmap int32 [>= 2 * rows], seg_info int32 [>= 4]; prep2 replaces the stock prep.
    RuntimeCheck(rmap.size(0) >= 2 * q.size(0) and seg_info.size(0) >= 4 and p.num_sub == kNumSubLists5,
                 "fstk: K31PF_FSTK_RSPLIT needs rmap int32 [2 * rows], seg_info int32 [4] and 4 sub-lists");
    p.rmap = static_cast<int32_t*>(rmap.data_ptr());
    p.seg_info = static_cast<int32_t*>(seg_info.data_ptr());
    if (p.rows == 0) return;
    LaunchKernel(static_cast<uint32_t>(std::min<int64_t>(num_ctas, p.rows)), kRepairThreads, q.device())(
        fstk_repair_prep2_kernel, p);
#else
    if (p.rows == 0) return;
    LaunchKernel(static_cast<uint32_t>(std::min<int64_t>(num_ctas, p.rows)), kRepairThreads, q.device())(
        fstk_repair_prep_kernel, p);
#endif
  }
};

}  // namespace fstk
