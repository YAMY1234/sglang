/// \file topk_impl.cuh
/// \brief DeepSeek-V4 (DSA indexer) top-k implementation classes.
///
/// This header holds ONLY the device-side implementation classes + helpers; the
/// `__global__` kernels and the host dispatcher live in csrc/deepseek_v4/topk_v2.cuh.
///
/// Design notes:
///  - top-k (`topk`) is a *runtime* value (<= kMaxTopK = 2048), never a
///    compile-time constant.
///  - the dispatcher optionally transforms selected raw indices through a page
///    table after the device implementation writes them.
///  - each block reads its own `seq_len` (per-batch ragged lengths) -- the host
///    launches one universal kernel and dispatches per block.
///  - the dispatcher selects cluster size 8 or 16 from the probed occupancy.
///
/// Algorithm: fp16 coarse histogram -> threshold bin -> fp32-boundary collect ->
/// exact radix tie-break, plus an exact-key refinement when the threshold bin
/// overflows the staging buffer (refine_ties).

#pragma once

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <limits>

#if !defined(USE_ROCM)
// currently only apply cluster for SM90 & SM100, SM120 has poor cluster performance
#define SUPPORT_CLUSTER (SGL_CUDA_ARCH >= 900 && SGL_CUDA_ARCH < 1100)
#else
// AMD doesn't support cluster
#define SUPPORT_CLUSTER false
#endif

#if SUPPORT_CLUSTER
#include <cooperative_groups.h>
#endif

#ifndef SGL_TOPK_ONE_CTA_PER_SM  // 1 when an SM holds one 1024-thread block (set at JIT time from the device)
#define SGL_TOPK_ONE_CTA_PER_SM 0
#endif
// 1 (the DSA DCP push module built for SGLANG_K31_DCP_PUSH_SAMPLED_LATE_TRIGGER; K3.1 wattn 11-30): TopKSampled does not trigger
// its dependent launch after the threshold; the caller triggers once the selection is done, where the exact path triggers.
#ifndef SGL_TOPK_SAMPLED_LATE_TRIGGER
#define SGL_TOPK_SAMPLED_LATE_TRIGGER 0
#endif
// pw1: the CTA size of every kernel built from this header: 1024 (default), or 512 for the DSA DCP push module built for
// SGLANG_K31_DCP_PUSH_HALF_BLOCK (K3.1 wattn 11-30): two CTAs an SM where an SM holds one 1024-thread CTA, so 2 x num_SMs rows
// run in one wave. pw1: SGL_TOPK_PW1_TIE_MUTANT is a planted bug for the pw1 unit only; never set it elsewhere.
#ifndef SGL_TOPK_BLOCK_SIZE
#define SGL_TOPK_BLOCK_SIZE 1024
#endif
#ifndef SGL_TOPK_PW1_TIE_MUTANT
#define SGL_TOPK_PW1_TIE_MUTANT 0
#endif
// S2' (K3.1 wattn WATTNR172.19, 12-02; SGLANG_K31_DCP_PUSH_SELECT_MASK512, default off): SGL_TOPK_COLLECT_MASK4=1 makes the 512-thread
// push module's sampled collect (kCollectUnroll 4) the masked form (collect_masked4): one 16-bit compare mask a round, only the set
// bits written. 2 = the S2' unit's planted bug only (v1.2: each round's first set bit keeps its index, its value moves up), never served. 0 builds the code as before.
#ifndef SGL_TOPK_COLLECT_MASK4
#define SGL_TOPK_COLLECT_MASK4 0
#endif
// M4p (SGLANG_K31_DCP_SEL_SQUEEZE bit 1, wattn 12-02, default off): SGL_TOPK_TIE_SKIP=1 lets radix_tie_select skip the rounds whose
// digit is the same for every tie; 2 = the M4 unit's planted bug (also skips a live index round; the last round fills its threshold
// bin, so the set stays complete but wrong), never served. 0 builds the code exactly as before.
#ifndef SGL_TOPK_TIE_SKIP
#define SGL_TOPK_TIE_SKIP 0
#endif
// sel3: 1 (the DSA DCP push module built for SGLANG_K31_DCP_PUSH_SELECT_RR; K3.1 wattn 11-30): TopKSampled loads a row of up to
// 8 x 1024 full vectors once, the sample and the compares reading registers (TopKSampled::collect_rr). SGL_TOPK_SEL3_MUTANT is a
// planted bug for the sel3 unit only; never set it elsewhere.
#ifndef SGL_TOPK_SAMPLED_RR
#define SGL_TOPK_SAMPLED_RR 0
#endif
#ifndef SGL_TOPK_SEL3_MUTANT
#define SGL_TOPK_SEL3_MUTANT 0
#endif
// sel4: 1 (the DSA DCP push modules built for SGLANG_K31_DCP_PUSH_SELECT_FINE; K3.1 wattn 11-30): TopKSampled's select half bins the
// candidates linearly on [theta, largest candidate] (TopKSampled::select_fine) instead of by fp16 key. SGL_TOPK_FINE_MUTANT is a
// planted bug for the sel4 unit only; never set it elsewhere.
#ifndef SGL_TOPK_SELECT_FINE
#define SGL_TOPK_SELECT_FINE 0
#endif
#ifndef SGL_TOPK_FINE_MUTANT
#define SGL_TOPK_FINE_MUTANT 0
#endif
// S4a CLIP (K3.1 wattn WATTNR172.23, 12-02; SGLANG_K31_DCP_PUSH_FINE_CLIP, default off): SGL_TOPK_FINE_CLIP=1 stops select_fine's
// load / bin / count / emit loops after the last round that holds a candidate (n is block-uniform, so every ballot stays full-warp);
// a skipped round holds no valid entry, so it writes nothing and adds 0 to every count: the same output slots. 2 = the S4a unit's
// planted bug only (the last kept round's above entries carry a flipped score bit 16; every slot still written), never served.
#ifndef SGL_TOPK_FINE_CLIP
#define SGL_TOPK_FINE_CLIP 0
#endif

// 1: the large-tie radix select resolves equal scores to the smallest indices
// (built only into the module the DSA decode context-parallel merge uses)
#ifndef SGL_TOPK_STABLE_TIES
#define SGL_TOPK_STABLE_TIES 0
#endif

// K31_IDXK4_VARLEN (wattn vl1): SGL_TOPK_SCORE_BF16=1 builds a module for BF16 score rows (DeepGEMM's current SM100 paged MQA logits
// kernel writes BF16 only). Every read widens a BF16 score to FP32 exactly, so a selection equals the FP32 module's on the widened
// rows; padding writes narrow FP32 NaN to BF16 NaN. Unset / 0: scores are FP32 and nothing below changes.
#ifndef SGL_TOPK_SCORE_BF16
#define SGL_TOPK_SCORE_BF16 0
#endif
#ifndef SGL_TOPK_S16_MUTANT  // unit-only planted bugs, never served: 1 vector lane order, 2 scalar read of the neighbour
#define SGL_TOPK_S16_MUTANT 0
#endif
// NSF (wattn WATTNR218.4, rig; see apply_nsf.py): 1 = select_fine fills a one-score threshold bin of > 32 entries in buffer order;
// 2 = the tkm5 unit's planted bug only (no one-score check), never served. 0 builds the code as before.
#ifndef SGL_TOPK_NSF
#define SGL_TOPK_NSF 0
#endif

namespace sglang {

namespace device::topk {

/// Hints that `value` is warp-uniform so it can live in a uniform register. The
/// caller must already guarantee that: on ROCm this is the identity, since the
/// 32-bit mask below covers only half of a 64-lane wavefront and there is no
/// uniform register file to hint at.
template <typename T>
SGL_DEVICE T broadcast(T value, uint32_t src = 0) {
#if defined(USE_ROCM)
  static_cast<void>(src);
  return value;
#else
  return __shfl_sync(0xFFFFFFFF, value, src);
#endif
}

template <typename... Smems>
struct MaxSmem {
  static constexpr size_t kSize = std::max({sizeof(Smems)...});
  static constexpr size_t kAlign = std::max({alignof(Smems)...});
  alignas(kAlign) uint8_t storage[kSize];
};

// ---------------------------------------------------------------------------
// Order-preserving float -> integer key extraction
// ---------------------------------------------------------------------------

SGL_DEVICE uint32_t extract_exact_bin(float x) {
  uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

constexpr float padding_value() {
  return std::numeric_limits<float>::quiet_NaN();
}

// vl1: the score element type of this module and its exact FP32 view
#if SGL_TOPK_SCORE_BF16
using topk_score_t = bf16_t;
#else
using topk_score_t = float;
#endif

SGL_DEVICE float topk_load_score(const topk_score_t* __restrict__ p, int64_t i) {
#if SGL_TOPK_SCORE_BF16
#if SGL_TOPK_S16_MUTANT == 2
  return __bfloat162float(p[i ^ 1]);
#else
  return __bfloat162float(p[i]);
#endif
#else
  return p[i];
#endif
}

SGL_DEVICE topk_score_t topk_to_score(float x) {
#if SGL_TOPK_SCORE_BF16
  return __float2bfloat16_rn(x);
#else
  return x;
#endif
}

#if SGL_TOPK_SCORE_BF16
// TopKRadixBase::vec_t for BF16 rows: 4 scores a vector (one 8-byte load) widened to FP32 registers; the vector index math of the
// FP32 module (4 scores a vector) is unchanged.
struct ScoreVec4 {
  float v[4];
  SGL_DEVICE void load(const topk_score_t* ptr, int64_t offset) {
    AlignedVector<bf16_t, 4> raw;
    raw.load(ptr, offset);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#if SGL_TOPK_S16_MUTANT == 1
      v[j] = __bfloat162float(raw[3 - j]);
#else
      v[j] = __bfloat162float(raw[j]);
#endif
    }
  }
  SGL_DEVICE void fill(float x) {
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = x;
  }
  SGL_DEVICE float& operator[](std::size_t i) { return v[i]; }
  SGL_DEVICE float operator[](std::size_t i) const { return v[i]; }
};
#endif

constexpr float infinity_value() {
  return std::numeric_limits<float>::infinity();
}

template <uint32_t kBits>
SGL_DEVICE uint32_t extract_coarse_bin(float x) {
  static_assert(0 < kBits && kBits < 15);
  uint32_t b = (uint32_t)__half_as_ushort(__float2half_rn(x)) << 16;
  uint32_t s = (uint32_t)((int32_t)b >> 31);
  return (b ^ (s | 0x80000000u)) >> (32 - kBits);
}

/// fp32 bounds {lo, hi} of coarse bin `bin`: "above" iff v >= hi, "tie" iff lo <= v < hi,
/// agreeing with extract_coarse_bin<kBits> on every non-NaN score. A zero hi moves to
/// the smallest subnormal, since fp32 compares cannot put -0.0 below +0.0.
template <uint32_t kBits>
SGL_DEVICE float2 coarse_bin_bounds(uint32_t bin) {
  constexpr uint32_t kShift = 16 - kBits;
  static_assert(kShift >= 1, "edge keys must be even for the rounding rule below");
  constexpr uint32_t kNegInfBin = 0x03FFu >> kShift;  // bin holding the -inf key
  constexpr uint32_t kInfBin = 0xFC00u >> kShift;     // bin holding the +inf key
  // ordered16 edge keys, {lo, hi} packed in the {low, high} halves.
  const uint32_t keys = (bin << kShift) | ((bin + 1) << (kShift + 16));
  // ordered16 -> fp16 bits per half: ~key below 0x8000 (negative), key ^ 0x8000 above.
  const auto to_fp32 = [](uint32_t k) {
    const uint32_t bits = k ^ 0x80008000u ^ ((~k >> 15) & 0x00010001u) * 0x7FFFu;
    return cast<fp32x2_t>(*reinterpret_cast<const fp16x2_t*>(&bits));
  };
  const auto [v_lo, v_hi] = to_fp32(keys);
  const auto [u_lo, u_hi] = to_fp32(keys - 0x00010001u);
  // Exact midpoints of adjacent fp16 values; the clamp puts one against inf on the
  // +/-65520 overflow point.
  const auto midpoint = [](float a, float b) { return fminf(fmaxf(0.5f * (a + b), -65520.0f), 65520.0f); };
  const int32_t lo = __float_as_int(midpoint(v_lo, u_lo));
  const int32_t hi = __float_as_int(midpoint(v_hi, u_hi));
  // Ties round to even and edge keys are even, so negative edges sit one ulp above
  // the midpoint. A zero hi steps past +0.
  const float lo_edge = __int_as_float(lo + (lo >> 31));
  const float hi_edge = __int_as_float(hi + (hi >> 31) + (hi == 0));
  // Edges inside the NaN key space: every score is >= lo, none is >= hi.
  return {bin <= kNegInfBin ? -infinity_value() : lo_edge, bin >= kInfBin ? infinity_value() : hi_edge};
}

SGL_DEVICE uint32_t warp_sum_bool(bool pred, uint32_t mask = 0xFFFFFFFF) {
#ifdef USE_ROCM
  // The ballot covers the whole hardware wave, which on wave64 holds two of
  // these 32-lane logical warps, so a plain __popc would report the wave's
  // lower half to both of them. Shift the caller's mask onto this warp's half
  // and count all 64 bits. __lane_id() / kWarpSize is 0 on wave32.
  const uint32_t half = __lane_id() / kWarpSize;
  return __popcll(__ballot(pred) & (static_cast<uint64_t>(mask) << (kWarpSize * half)));
#else
  return __popc(__ballot_sync(mask, pred));
#endif
}

struct alignas(8) TieValue {
  float value;
  uint32_t idx;
  inline static constexpr TieValue invalid() {
    return TieValue{padding_value(), 0xFFFFFFFFu};
  }
};

// ---------------------------------------------------------------------------
// Per-batch problem description + page-table transform sink
// ---------------------------------------------------------------------------

struct TopKProblem {
  const topk_score_t* __restrict__ in;
  int32_t* __restrict__ out;  // page_indices [topk]
  uint32_t topk;
  uint32_t seq_len;
  int32_t bias = 0;
  uint32_t input_start = 0;  // needed by ragged mode

  SGL_DEVICE void emit(uint32_t pos, uint32_t raw_idx) const {
    out[pos] = static_cast<int32_t>(raw_idx) + bias;
  }
};

// ---------------------------------------------------------------------------
// Shared configuration + tie handling (exact radix select on the threshold bin)
// ---------------------------------------------------------------------------

struct TopKConfig {
  static constexpr uint32_t kMaxTopK = 2048;
  static constexpr uint32_t kBlockSize = SGL_TOPK_BLOCK_SIZE;
  static_assert(kBlockSize == 1024 || kBlockSize == 512, "pw1: the 32-warp block or the 16-warp push block");
  static constexpr uint32_t kOccupancy = 2;
  static constexpr uint32_t kNumWarps = kBlockSize / kWarpSize;
  // kMaxNumTie must be >= kMaxTopK: the collect pass keeps at most kMaxNumTie
  // threshold-bin candidates, and up to `topk` output slots may have to be
  // filled from them (above_count can be 0, e.g. heavily tied or all-inf
  // scores). A smaller cap leaves slots that handle_tie can only pad, and
  // padded slots inside the first min(seq_len, topk) entries are dereferenced
  // by downstream sparse attention.
  static constexpr uint32_t kMaxNumTie = 2048;
  static constexpr uint32_t kRadixSize = 1 << 8;
  // Radix width of the threshold-bin refinement (refine_ties). Wider
  // than kRadixSize so that ceil(32 / kRefineBits) == 3 rounds cover the whole
  // key: the histogram overlays the tie staging buffer, which that path
  // re-derives anyway, so the extra bins are free. 12 is the widest that fits.
  static constexpr uint32_t kRefineBits = 12;
  static constexpr uint32_t kRefineSize = 1 << kRefineBits;
  static constexpr uint32_t kRefineItems = kRefineSize / kBlockSize;
  static_assert(
      kRefineSize * sizeof(uint32_t) <= kMaxNumTie * sizeof(TieValue),
      "the refinement histogram must fit the tie staging buffer it overlays");
  static_assert(kRefineSize % kBlockSize == 0);
  static constexpr uint32_t kTopKItems = (kMaxTopK + kBlockSize - 1) / kBlockSize;
  // tie candidates owned per thread in the strided handle_tie loops
  static constexpr uint32_t kTieItems = kMaxNumTie / kBlockSize;
  static constexpr bool kStableTies = SGL_TOPK_STABLE_TIES;
  static_assert(kMaxNumTie >= kMaxTopK && kMaxNumTie % kBlockSize == 0 && kBlockSize % kNumWarps == 0);

  struct TieHandleSmem {
    struct MatchBin {
      uint32_t bin;
      uint32_t above_count;
      uint32_t equal_count;
    };
    uint32_t counter;
    uint32_t counter_final;
    MatchBin match;
    uint32_t warp_sum[kNumWarps];
    uint32_t histogram[2][kRadixSize];
  };

  /// Resolve the threshold bin's ties exactly. `base` is the number of strictly
  /// "above" elements already emitted (final output starts at slot `base`);
  /// `topk` here is the number of remaining slots to fill (== global_topk - base).
  SGL_DEVICE static void handle_tie(  //
      const TieValue* tie_buffer,
      const TopKProblem& problem,
      const uint32_t base,
      const uint32_t num_ties,
      const uint32_t topk,
      TieHandleSmem* smem) {
    constexpr auto is_greater = [](const TieValue& a, const TieValue& b) {
      return (a.value > b.value) || (a.value == b.value && a.idx < b.idx);
    };
    const auto tx = threadIdx.x;
    const auto lane_id = tx % kWarpSize;
    const auto warp_id = broadcast(tx / kWarpSize);
#if SGL_TOPK_BLOCK_SIZE != 1024  // pw1
    static_assert(kNumWarps == kWarpSize / 2);
    if (num_ties > topk && num_ties <= kWarpSize * 4) {
      return handle_tie_16warps(tie_buffer, problem, base, num_ties, topk);
    }
#else  // pw1
    static_assert(kNumWarps == kWarpSize);
#endif  // pw1

    if (num_ties <= topk) {
      for (uint32_t t = tx; t < num_ties; t += kBlockSize) {
        problem.emit(base + t, tie_buffer[t].idx);
      }
      for (uint32_t t = num_ties + tx; t < topk; t += kBlockSize) {
        problem.emit(base + t, base + t);
      }
    } else if (num_ties <= kWarpSize) {
      if (lane_id >= num_ties || warp_id >= num_ties) return;  // some threads are idle
      /// NOTE: use long long to avoid mask overflow when num_tie == 32
      const uint32_t mask = (1ull << num_ties) - 1u;
      const auto tie = tie_buffer[lane_id];
      const auto target = tie_buffer[warp_id];
      const auto rank = warp_sum_bool(is_greater(tie, target), mask);
      if (lane_id == 0 && rank < topk) problem.emit(base + rank, target.idx);
    } else if (num_ties <= kWarpSize * 2) {
      // 64 x 64 topk implementation: each thread takes 2 elements
      const auto warp_id_0 = warp_id;
      const auto warp_id_1 = warp_id + kWarpSize;
      const auto lane_id_1 = lane_id + kWarpSize;
      const auto invalid = TieValue::invalid();
      const auto tie_0 = tie_buffer[lane_id];
      const auto tie_1 = lane_id_1 < num_ties ? tie_buffer[lane_id_1] : invalid;
      const auto target_0 = tie_buffer[warp_id_0];
      const auto target_1 = tie_buffer[warp_id_1];
      if (true) {  // NOTE: warp_id_0 <= kNumWarps < num_ties
        const auto rank_0 = warp_sum_bool(is_greater(tie_0, target_0));
        const auto rank_1 = warp_sum_bool(is_greater(tie_1, target_0));
        const auto rank = rank_0 + rank_1;
        if (lane_id == 0 && rank < topk) problem.emit(base + rank, target_0.idx);
      }
      if (warp_id_1 < num_ties) {
        const auto rank_0 = warp_sum_bool(is_greater(tie_0, target_1));
        const auto rank_1 = warp_sum_bool(is_greater(tie_1, target_1));
        const auto rank = rank_0 + rank_1;
        if (lane_id == 0 && rank < topk) problem.emit(base + rank, target_1.idx);
      }
    } else if (num_ties <= kWarpSize * 4) {
      // 128 x 128 topk implementation: each thread takes 4 elements and does local sort + merge
      const auto invalid = TieValue::invalid();
      const TieValue tie[] = {
          tie_buffer[lane_id + 0 * kWarpSize],
          tie_buffer[lane_id + 1 * kWarpSize],
          lane_id + 2 * kWarpSize < num_ties ? tie_buffer[lane_id + 2 * kWarpSize] : invalid,
          lane_id + 3 * kWarpSize < num_ties ? tie_buffer[lane_id + 3 * kWarpSize] : invalid,
      };
      const TieValue target[] = {
          tie_buffer[warp_id + 0 * kWarpSize],
          tie_buffer[warp_id + 1 * kWarpSize],
          tie_buffer[warp_id + 2 * kWarpSize],
          tie_buffer[warp_id + 3 * kWarpSize],
      };
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i >= 2 && warp_id + i * kWarpSize >= num_ties) break;
        uint32_t rank = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          rank += warp_sum_bool(is_greater(tie[j], target[i]));
        }
        if (lane_id == 0 && rank < topk) problem.emit(base + rank, target[i].idx);
      }
    } else if (num_ties <= kBlockSize) {
      // Common case: one candidate per thread.
      return radix_tie_select<1>(tie_buffer, problem, base, num_ties, topk, smem);
    } else {
      // Rare overflow case.
#if SGL_TOPK_BLOCK_SIZE != 1024  // pw1
      if (num_ties <= 2 * kBlockSize) return radix_tie_select<2>(tie_buffer, problem, base, num_ties, topk, smem);
      static_assert(kTieItems == 4);
      return radix_tie_select<4>(tie_buffer, problem, base, num_ties, topk, smem);
#else  // pw1
      static_assert(kTieItems == 2);
      return radix_tie_select<2>(tie_buffer, problem, base, num_ties, topk, smem);
#endif  // pw1
    }
  }

#if SGL_TOPK_BLOCK_SIZE != 1024  // pw1
  /// handle_tie's small-tie paths (topk < num_ties <= 128) for a 16-warp block (SGL_TOPK_BLOCK_SIZE 512; wattn pw1): lane l holds
  /// ties l, l + 32, l + 64, l + 96 (invalid past num_ties), and warp w ranks the targets w, w + 16, ...: a target's rank is the
  /// number of ties before it in is_greater order (score desc, then index asc), as the 32-warp paths compute, so the same slots
  /// get the same indices. The loop bound is warp-uniform, so every lane reaches each ballot.
  SGL_DEVICE static void handle_tie_16warps(  //
      const TieValue* tie_buffer,
      const TopKProblem& problem,
      const uint32_t base,
      const uint32_t num_ties,
      const uint32_t topk) {
    constexpr auto is_greater = [](const TieValue& a, const TieValue& b) {
#if SGL_TOPK_PW1_TIE_MUTANT  // planted bug for the pw1 unit only: equal scores ranked by index desc
      return (a.value > b.value) || (a.value == b.value && a.idx > b.idx);
#else
      return (a.value > b.value) || (a.value == b.value && a.idx < b.idx);
#endif
    };
    const auto tx = threadIdx.x;
    const auto lane_id = tx % kWarpSize;
    const auto warp_id = broadcast(tx / kWarpSize);
    const auto invalid = TieValue::invalid();
    TieValue tie[4];
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const auto t = lane_id + j * kWarpSize;
      tie[j] = t < num_ties ? tie_buffer[t] : invalid;
    }
#pragma unroll 1
    for (uint32_t t = warp_id; t < num_ties; t += kNumWarps) {
      const auto target = tie_buffer[t];
      uint32_t rank = 0;
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) rank += warp_sum_bool(is_greater(tie[j], target));
      if (lane_id == 0 && rank < topk) problem.emit(base + rank, target.idx);
    }
  }
#endif  // pw1
  /// Threshold-digit search over the kRefineSize-bin refinement histogram in
  /// `hist`, by the same rule radix_tie_select uses. One thread owns kRefineItems
  /// contiguous bins. Publishes the result in `smem->match`. Block-wide; ends
  /// with a barrier.
  SGL_DEVICE static void refine_find_threshold(  //
      const uint32_t* hist,
      const uint32_t total_active,
      const uint32_t topk_remain,
      TieHandleSmem* smem) {
    const auto tx = threadIdx.x;
    const auto lane_id = tx % kWarpSize;
    const auto warp_id = broadcast(tx / kWarpSize);

    uint32_t counts[kRefineItems];
    uint32_t local_sum = 0;
#pragma unroll
    for (uint32_t i = 0; i < kRefineItems; ++i) {
      counts[i] = hist[tx * kRefineItems + i];
      local_sum += counts[i];
    }
    const auto warp_inc = warp::inclusive_sum(local_sum, lane_id);
    if (lane_id == kWarpSize - 1) smem->warp_sum[warp_id] = warp_inc;
    __syncthreads();

    // Inclusive prefix over all bins below this thread's first one.
    uint32_t prefix = warp::reduce_sum(lane_id < warp_id ? smem->warp_sum[lane_id] : 0);
    prefix += warp_inc - local_sum;
#pragma unroll
    for (uint32_t i = 0; i < kRefineItems; ++i) {
      prefix += counts[i];
      const auto above = total_active - prefix;  // active elements in bins ABOVE this one
      if (above < topk_remain && above + counts[i] >= topk_remain) {
        smem->match = {tx * kRefineItems + i, above, counts[i]};
      }
    }
    __syncthreads();
  }

  /// Exact radix select over the tie candidates: each thread owns kItems
  /// strided elements (inactive beyond num_ties). Requires
  /// num_ties <= kItems * kBlockSize. Rounds 0-3 select on the score; equal
  /// scores at the k-th place fill the last slots arbitrarily, unless
  /// kStableTies: then, while they still outnumber the free slots, rounds 4-7
  /// select on the inverted index, so they resolve to the smallest indices (the
  /// `is_greater` order of the small-tie paths).
  template <uint32_t kItems>
  SGL_DEVICE static void radix_tie_select(  //
      const TieValue* tie_buffer,
      const TopKProblem& problem,
      const uint32_t base,
      const uint32_t num_ties,
      const uint32_t topk,
      TieHandleSmem* smem) {
    const auto tx = threadIdx.x;
    const auto lane_id = tx % kWarpSize;
    const auto warp_id = broadcast(tx / kWarpSize);

    bool active[kItems];
    uint32_t key[kItems];
    uint32_t idx[kItems];
    uint32_t write_pos[kItems];
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
      const auto t = tx + i * kBlockSize;
      active[i] = t < num_ties;
      const auto tie = active[i] ? tie_buffer[t] : TieValue::invalid();
      key[i] = extract_exact_bin(tie.value);
      idx[i] = tie.idx;
      write_pos[i] = topk;
    }
#if SGL_TOPK_TIE_SKIP
    // M4p (wattn 12-02, DESIGN_DSACRIT_1202 s7): bit r of `live` = round r's digit differs between two ties. A round whose digit is
    // the same for every tie puts them all into one bin and changes no state, so it is skipped (never the last round, which ends the
    // stable order). Exact BF16 ties share all 4 value digits and, below 2^16 positions, the top 2 index digits (6 of 8 rounds).
    // Per-warp masks go through warp_sum, which the rounds write only after their first barrier.
    {
      const auto ref = tie_buffer[0];  // num_ties > 4 warps of ties here
      const uint32_t ref_key = extract_exact_bin(ref.value), ref_idx = ref.idx;
      uint32_t dk = 0, di = 0;
#pragma unroll
      for (uint32_t i = 0; i < kItems; ++i) {
        if (active[i]) {
          dk |= key[i] ^ ref_key;
          di |= idx[i] ^ ref_idx;
        }
      }
      dk = __reduce_or_sync(0xFFFFFFFFu, dk);
      di = __reduce_or_sync(0xFFFFFFFFu, di);
      uint32_t m = 0;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        m |= ((dk >> (24 - 8 * r)) & 0xFFu) ? 1u << r : 0u;
        m |= ((di >> (24 - 8 * r)) & 0xFFu) ? 1u << (4 + r) : 0u;
      }
      if (lane_id == 0) smem->warp_sum[warp_id] = m;
    }
#endif
    uint32_t topk_remain = topk;
    if (tx < kRadixSize) smem->histogram[0][tx] = 0;
    if (tx == kRadixSize) smem->counter = smem->counter_final = 0;
    __syncthreads();
    uint32_t total_active = num_ties;

    constexpr int kRounds = kStableTies ? 8 : 4;
#if SGL_TOPK_TIE_SKIP
    uint32_t live = 0;
#pragma unroll
    for (uint32_t w = 0; w < kNumWarps; ++w) live |= smem->warp_sum[w];
#if SGL_TOPK_TIE_SKIP == 2
    live &= ~(1u << 6);  // the M4 unit's planted bug: index bits 15:8 differ between the ties, yet their round is skipped
#endif
    uint32_t n_exec = 0;  // rounds run: the histogram buffers alternate by it
#endif
#pragma unroll
    for (int round = 0; round < kRounds; round++) {
      const uint32_t shift = 24 - (round % 4) * 8;
#if SGL_TOPK_TIE_SKIP
      if (round < kRounds - 1 && !((live >> round) & 1u)) continue;  // one bin for every tie: no state change
      const auto hist_idx = n_exec++ & 1u;
#else
      const auto hist_idx = round % 2;
#endif
      const auto histogram = smem->histogram[hist_idx];
      const auto radix_key = [&](uint32_t i) { return round < 4 ? key[i] : ~idx[i]; };

#pragma unroll
      for (uint32_t i = 0; i < kItems; ++i) {
        if (active[i]) atomicAdd(&histogram[(radix_key(i) >> shift) & 0xFFu], 1);
      }
      if (round < kRounds - 1 && tx < kRadixSize) {
        smem->histogram[hist_idx ^ 1][tx] = 0;
      }
      __syncthreads();

      uint32_t hist_val = 0;
      uint32_t warp_inc = 0;
      if (tx < kRadixSize) {
        hist_val = histogram[tx];
        warp_inc = warp::inclusive_sum(hist_val, lane_id);
        if (lane_id == kWarpSize - 1) smem->warp_sum[warp_id] = warp_inc;
      }
      __syncthreads();
      if (tx < kRadixSize) {
        const auto inter = warp::reduce_sum(lane_id < warp_id ? smem->warp_sum[lane_id] : 0);
        const auto prefix = inter + warp_inc;      // inclusive prefix through this bin
        const auto above = total_active - prefix;  // elements in bins ABOVE this one
        // 3. Find threshold bin
        if (above < topk_remain && above + hist_val >= topk_remain) {
          smem->match = {tx, above, hist_val};
        }
      }
      __syncthreads();

      const auto [threshold_bin, above_count, equal_count] = smem->match;
      total_active = equal_count;
      topk_remain -= above_count;
      // Stable: once the whole threshold bin fits, take it (round 7 always ends
      // here since indices are unique). Otherwise round 3 takes it as is.
#if SGL_TOPK_TIE_SKIP == 2
      const bool last = round == kRounds - 1 || (kStableTies && equal_count == topk_remain);  // planted bug: complete, wrong set
#else
      const bool last = kStableTies ? equal_count == topk_remain : round == kRounds - 1;
#endif

      // 4. Scatter
#pragma unroll
      for (uint32_t i = 0; i < kItems; ++i) {
        if (!active[i]) continue;
        const uint32_t bin = (radix_key(i) >> shift) & 0xFFu;
        if (bin > threshold_bin) {
          write_pos[i] = atomicAdd(&smem->counter, 1);
          active[i] = false;
        } else if (bin < threshold_bin) {
          active[i] = false;
        } else if (last) {
          write_pos[i] = topk - topk_remain + atomicAdd(&smem->counter_final, 1);
        }
        // my_bin == thr && !last: stay active for next round
      }

      if (last || topk_remain == 0) break;
    }

#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
      if (write_pos[i] < topk) problem.emit(base + write_pos[i], idx[i]);
    }
  }
};

// ---------------------------------------------------------------------------
// Radix base: histogram storage + input iteration + threshold-bin search
// ---------------------------------------------------------------------------

template <uint32_t kHistBits_>
struct TopKRadixBase : TopKConfig {
 public:
  static constexpr uint32_t kVecSize = 4;
  static constexpr uint32_t kHistBits = kHistBits_;
  static constexpr uint32_t kHistSize = 1 << kHistBits;
#if SGL_TOPK_SCORE_BF16
  using vec_t = ScoreVec4;
  static_assert(kVecSize == 4, "vl1: ScoreVec4 holds 4 scores");
#else
  using vec_t = AlignedVector<float, kVecSize>;
#endif

  struct Smem {
    uint32_t count_eq;
    uint32_t count_gt;
    float v_hi;
    float v_lo;
    union {
      uint32_t warp_sum[kNumWarps];
      uint32_t tie_nonzero;
    };
    // The coarse histogram is dead once find_threshold() has published its
    // boundaries, and the tie machinery only comes alive after that, so the two
    // phases overlay. tie_handle and tie_values are live TOGETHER, so they sit
    // side by side inside the overlay, not in a union with each other.
    union {
      alignas(16) uint32_t histogram[kHistSize];
      struct {
        // refine_ties re-derives the candidates instead of trusting
        // what the collect pass staged, so the buffer is free to carry that
        // path's radix histogram until its staging pass writes values back.
        union {
          TieValue tie_values[kMaxNumTie];
          uint32_t refine_hist[kRefineSize];
        };
        TieHandleSmem tie_handle;
      };
    };
  };

 protected:
  SGL_DEVICE static bool is_zero_bin(float lower) {
#ifdef USE_ROCM
    return __float_as_uint(lower) == 0u;
#else
    return false;
#endif
  }

  template <uint32_t N = 1, typename F>
  SGL_DEVICE static void for_each_input(const topk_score_t* __restrict__ in, uint32_t seq_len, F&& fn) {
    constexpr auto kStride = N * kBlockSize;
    const auto tx = threadIdx.x;
    const auto num_full = seq_len / kVecSize;  // fully-in-bounds vectors
    const auto kChunk = 128u;
    // lane | rank | warp
    auto vi = N == 1 ? tx : (tx % kChunk) + blockIdx.y * kChunk + (tx / kChunk) * (N * kChunk);
    if (vi < num_full) {
      vec_t next_vec;
      next_vec.load(in, vi);
#pragma unroll 1
      do {
        const auto cur = next_vec;
        vi += kStride;
        if (vi < num_full) next_vec.load(in, vi);
        const auto base = (vi - kStride) * kVecSize;
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          fn(cur[j], base + j);
        }
      } while (vi < num_full);
    }

    if (vi == num_full) {
      const auto base = vi * kVecSize;
      if (base == seq_len) return;
      vec_t cur;
      cur.load(in, vi);
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        if (base + j < seq_len) fn(cur[j], base + j);
      }
    }
  }

  template <uint32_t kSize>
  SGL_DEVICE static void init_histogram(uint32_t (&histogram)[kSize], uint32_t tx) {
    static_assert(kSize % kBlockSize == 0);
    constexpr uint32_t kItems = kSize / kBlockSize;
    AlignedVector<uint32_t, kItems> vec;
    vec.fill(0);
    vec.store(histogram, tx);
  }

  /// Same, but scanning a histogram that need not be `smem`'s own -- the cluster
  /// path merges into one rank's copy and scans it there.
  template <typename Smem, typename Fn>
  SGL_DEVICE static void find_threshold(const uint32_t topk, const uint32_t seq_len, Smem* smem, Fn fn) {
    const auto tx = threadIdx.x;
    // the histogram's own size: the cluster path may bin finer than this base
    constexpr uint32_t kItems = sizeof(Smem::histogram) / sizeof(uint32_t) / kBlockSize;
    uint32_t local_exc_sum[kItems + 1];
    AlignedVector<uint32_t, kItems> hist_vec;
    hist_vec.load(smem->histogram, tx);

    local_exc_sum[0] = 0;
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
      local_exc_sum[i + 1] = hist_vec[i] + local_exc_sum[i];
    }

    const auto local_sum = local_exc_sum[kItems];
    const auto lane_id = tx % kWarpSize;
    const auto warp_id = broadcast(tx / kWarpSize);
    const auto warp_inc_sum = warp::inclusive_sum(local_sum, lane_id);
    const auto warp_exc_sum = warp_inc_sum - local_sum;
    if (lane_id == kWarpSize - 1) smem->warp_sum[warp_id] = warp_inc_sum;

    __syncthreads();

#if SGL_TOPK_BLOCK_SIZE != 1024  // pw1
    const auto tmp = lane_id < kNumWarps ? smem->warp_sum[lane_id] : 0u;  // 16 warp sums: no read past the array
#else  // pw1
    const auto tmp = smem->warp_sum[lane_id];
#endif  // pw1
    const auto warp_prefix_sum = warp::reduce_sum(lane_id < warp_id ? tmp : 0);
    const auto exc_sum = static_cast<int32_t>(warp_prefix_sum + warp_exc_sum);
    const auto remained = static_cast<int32_t>(seq_len - topk - exc_sum);
    // only 1 lane will execute this
    if (remained >= 0 && remained < static_cast<int32_t>(local_sum)) [[unlikely]] {
      uint32_t target = 0;
#pragma unroll
      for (uint32_t i = 0; i < kItems; ++i) {
        const auto prev = static_cast<int32_t>(local_exc_sum[i + 0]);
        const auto next = static_cast<int32_t>(local_exc_sum[i + 1]);
        if (remained >= prev && remained < next) target = tx * kItems + i;
      }
      fn(target);
    }

    __syncthreads();
  }

  /// Re-stages the tie buffer exactly when the threshold bin overflows it: radix
  /// rounds narrow the bin to one bucket, then a final scan emits what lies above
  /// it and stages the bucket for the caller's handle_tie.
  SGL_DEVICE static void refine_ties(  //
      const TopKProblem& problem,
      Smem* smem,
      const float v_lo,
      const float v_hi,
      const uint32_t count_eq) {
    constexpr uint32_t kRefineRounds = (32 + kRefineBits - 1) / kRefineBits;
    const auto topk = problem.topk;
    if (smem->count_gt >= topk) [[unlikely]]
      return;
    const auto tx = threadIdx.x;
    const auto handle = &smem->tie_handle;
    const auto hist = smem->refine_hist;
    // for_each_input's elements with one copy of `fn` and reversed lanes, so this
    // cold scan shares no load address (hence no registers) with the fast path.
    const auto scan = [&](auto&& fn) {
      const auto seq_len = problem.seq_len;
      const auto num_vec = (seq_len + kVecSize - 1) / kVecSize;
      uint32_t vi = kBlockSize - 1 - tx;
      vec_t cur;
      if (vi < num_vec) cur.load(problem.in, vi);
#pragma unroll 1
      while (vi < num_vec) {
        const auto next_vi = vi + kBlockSize;
        vec_t next;
        if (next_vi < num_vec) next.load(problem.in, next_vi);
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          if (vi * kVecSize + j < seq_len) fn(cur[j], vi * kVecSize + j);
        }
        cur = next;
        vi = next_vi;
      }
    };

    // refine_find_threshold needs 0 < remain <= active; its match rule keeps it.
    uint32_t remain = topk - smem->count_gt;
    uint32_t active = count_eq;
    // Candidates are [bucket_lo, bucket_lo + bucket_mask]; round 0 takes the whole bin.
    uint32_t bucket_lo = 0;
    uint32_t bucket_mask = ~0u;

#pragma unroll
    for (uint32_t round = 0; round < kRefineRounds; ++round) {
      // round 0: bits [20, 32), round 1: bits [8, 20), round 2: bits [0, 8)
      const uint32_t lo = (round + 1) * kRefineBits < 32 ? 32 - (round + 1) * kRefineBits : 0;
#pragma unroll
      for (uint32_t i = 0; i < kRefineItems; ++i) {
        hist[tx * kRefineItems + i] = 0;
      }
      __syncthreads();
      // bucket_lo is aligned to the previous digit, so (key - bucket_lo) >> lo is this digit.
      scan([&](float val, uint32_t) {
        if (!(val >= v_lo && val < v_hi)) return;
        const auto d = extract_exact_bin(val) - bucket_lo;
        if (d <= bucket_mask) atomicAdd(&hist[d >> lo], 1);
      });
      __syncthreads();
      refine_find_threshold(hist, active, remain, handle);
      const auto match = handle->match;
      bucket_lo |= match.bin << lo;
      bucket_mask = (1u << lo) - 1u;
      remain -= match.above_count;
      active = match.equal_count;
      if (lo == 0 || active <= kMaxNumTie) break;
    }

    // Candidates are never NaN, so keys stay <= key(+inf) and bucket_hi cannot wrap.
    // Staging overwrites the histogram, which refine_find_threshold has consumed.
    const auto bucket_hi = bucket_lo + bucket_mask + 1u;
    if (tx == 0) smem->count_eq = 0;
    __syncthreads();
    scan([&](float val, uint32_t idx) {
      if (!(val >= v_lo && val < v_hi)) return;
      const auto key = extract_exact_bin(val);
      if (key >= bucket_hi) {
        const auto pos = atomicAdd(&smem->count_gt, 1);
        if (pos < topk) [[likely]]
          problem.emit(pos, idx);
      } else if (key >= bucket_lo) {
        const auto slot = atomicAdd(&smem->count_eq, 1);
        if (slot < kMaxNumTie) smem->tie_values[slot] = {val, idx};
      }
    });
    __syncthreads();
  }
};

// ---------------------------------------------------------------------------
// Register path: scores stay resident in registers across both passes (read
// once). Templated on kLocalVecs so the caller picks the smallest covering
// kernel -- a larger kLocalVecs raises kMaxSeqLen but its fixed-unrolled loop
// wastes work on shorter sequences.
// ---------------------------------------------------------------------------

template <uint32_t kLocalVecs_>
struct TopKRegister : TopKRadixBase<12> {
  static constexpr uint32_t kLocalVecs = kLocalVecs_;
  static constexpr uint32_t kMaxSeqLen = kBlockSize * kVecSize * kLocalVecs;
  using Smem = typename TopKRadixBase<12>::Smem;

  template <bool kUsePDL>
  SGL_DEVICE static void forward(const TopKProblem& problem, void* _smem) {
    const auto tx = threadIdx.x;
    const auto smem = static_cast<Smem*>(_smem);

    init_histogram(smem->histogram, tx);
    if (tx == 0) {
      smem->count_eq = 0;
      smem->count_gt = 0;
    }

    __syncthreads();
    PDLWaitPrimary<kUsePDL>();
    const uint32_t num_full = div_ceil(problem.seq_len, kVecSize);

    // Phase 1: load full vectors + build histogram
    vec_t local_vecs[kLocalVecs];
#pragma unroll
    for (uint32_t i = 0; i < kLocalVecs; ++i) {
      const auto vi = tx + kBlockSize * i;
      if (vi < num_full) local_vecs[i].load(problem.in, vi);
    }

    const auto tail_start = (problem.seq_len - 1) % kVecSize + 1;
#pragma unroll
    for (uint32_t i = 0; i < kLocalVecs; ++i) {
      const auto vi = tx + kBlockSize * i;
      if (vi >= num_full) break;
      if (vi == num_full - 1) {
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          if (j >= tail_start) local_vecs[i][j] = padding_value();
        }
      }
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        atomicAdd(&smem->histogram[extract_coarse_bin<kHistBits>(local_vecs[i][j])], 1);
      }
    }
    const auto num_padding = kVecSize - tail_start + problem.input_start;
    if (tx == 0 && num_padding > 0) {
      // Ask the histogram's own binning where the platform's NaN landed.
      atomicSub(&smem->histogram[extract_coarse_bin<kHistBits>(padding_value())], num_padding);
      atomicAdd(&smem->histogram[0], num_padding);
    }
    __syncthreads();

    // Phase 2: Find the threshold bin
    find_threshold(problem.topk, num_full * kVecSize, smem, [&](uint32_t threshold_bin) {
      const auto [v_lo, v_hi] = coarse_bin_bounds<kHistBits>(threshold_bin);
      smem->v_hi = v_hi;
      smem->v_lo = v_lo;
    });

    // Phase 3: collect by two fp32 boundaries
    const auto topk = problem.topk;
    const auto v_hi = smem->v_hi;
    const auto v_lo = smem->v_lo;
    const bool zero_bin = is_zero_bin(v_lo);
    if (zero_bin) {
      // find_threshold has finished using the overlaid warp sums.
      if (tx == 0) smem->tie_nonzero = 0;
      __syncthreads();
    }

#pragma unroll
    for (uint32_t i = 0; i < kLocalVecs; ++i) {
      const auto vi = tx + kBlockSize * i;
      const auto base = vi * kVecSize;
      if (vi >= num_full) break;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        const auto idx = base + j;
        const auto val = local_vecs[i][j];
        if (val >= v_hi) {
          const auto pos = atomicAdd(&smem->count_gt, 1);
          if (pos < topk) [[likely]] {
            problem.emit(pos, idx);
          }
        } else if (val >= v_lo) {
          const auto pos = atomicAdd(&smem->count_eq, 1);
          if (zero_bin && __float_as_uint(val) != 0u) atomicOr(&smem->tie_nonzero, 1u);
          if (pos < kMaxNumTie) [[likely]] {
            smem->tie_values[pos] = {val, idx};
          }
        }
      }
    }

    // Phase 4: Handle ties.
    __syncthreads();
    if (smem->count_eq > kMaxNumTie && (!zero_bin || smem->tie_nonzero != 0)) [[unlikely]] {
      // Buffer holds an arrival-order subset; re-stage it on the exact key.
      refine_ties(problem, smem, v_lo, v_hi, smem->count_eq);
    }
    const auto count_gt = smem->count_gt;
    const auto count_eq = smem->count_eq;
    const auto remain_topk = count_gt < topk ? topk - count_gt : 0;
    const auto tie_count = min(count_eq, kMaxNumTie);
    handle_tie(smem->tie_values, problem, count_gt, tie_count, remain_topk, &smem->tie_handle);
  }
};

// ---------------------------------------------------------------------------
// Streaming path: seq_len > 8192 -- two vectorized passes over global memory
// ---------------------------------------------------------------------------

struct TopKStreaming : TopKRadixBase<12> {
 public:
  static constexpr uint32_t kMaxSeqLen = std::numeric_limits<uint32_t>::max();

  template <bool kUsePDL>
  SGL_DEVICE static void forward(TopKProblem problem, void* _smem) {
    const auto tx = threadIdx.x;
    const auto smem = static_cast<Smem*>(_smem);

    init_histogram(smem->histogram, tx);
    if (tx == 0) {
      smem->count_eq = 0;
      smem->count_gt = 0;
    }
    __syncthreads();
    PDLWaitPrimary<kUsePDL>();

    // Phase 1: Load and build histogram
    for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t) {
      const auto bin = extract_coarse_bin<kHistBits>(val);
      atomicAdd(&smem->histogram[bin], 1);
    });
    const auto num_padding = problem.input_start;
    if (tx == 0 && num_padding != 0) {
      atomicSub(&smem->histogram[extract_coarse_bin<kHistBits>(padding_value())], num_padding);
      atomicAdd(&smem->histogram[0], num_padding);
    }
    __syncthreads();

    // Phase 2: Find the threshold bin
    find_threshold(problem.topk, problem.seq_len, smem, [&](uint32_t threshold_bin) {
      const auto [v_lo, v_hi] = coarse_bin_bounds<kHistBits>(threshold_bin);
      smem->v_hi = v_hi;
      smem->v_lo = v_lo;
    });

    // Phase 3: Collect candidates and sort. Classify by two fp32 boundaries derived
    // from the threshold bin instead of recomputing the fp16 bin per element: an
    // element is "above" iff val >= v_hi (bin > threshold) and a "tie" iff
    // v_lo <= val < v_hi (bin == threshold). This drops the F2F + bit-twiddle from
    // the second full pass over the input.
    const auto v_hi = smem->v_hi;
    const auto v_lo = smem->v_lo;
    const auto topk = problem.topk;
    const bool zero_bin = is_zero_bin(v_lo);
    if (zero_bin) {
      if (tx == 0) smem->tie_nonzero = 0;
      __syncthreads();
    }
    for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
      if (val >= v_hi) {
        const auto pos = atomicAdd(&smem->count_gt, 1);
        if (pos < topk) [[likely]] {
          problem.emit(pos, idx);
        }
      } else if (val >= v_lo) {
        const auto pos = atomicAdd(&smem->count_eq, 1);
        if (zero_bin && __float_as_uint(val) != 0u) atomicOr(&smem->tie_nonzero, 1u);
        if (pos < kMaxNumTie) [[likely]] {
          smem->tie_values[pos] = {val, idx};
        }
      }
    });

    // Phase 4: Handle ties. Drive the output layout from the *collect* counts so it
    // is self-consistent with the fp32 classification above (rather than the fp16
    // histogram counts), even if rounding moves a boundary element between the
    // "above" and "tie" sets. above_count is < topk by the threshold-bin invariant,
    // so the count_gt guard above effectively never triggers.
    __syncthreads();
    if (smem->count_eq > kMaxNumTie && (!zero_bin || smem->tie_nonzero != 0)) [[unlikely]] {
      // See the register path.
      refine_ties(problem, smem, v_lo, v_hi, smem->count_eq);
    }
    const auto count_gt = smem->count_gt;
    const auto count_eq = smem->count_eq;
    const auto remain_topk = count_gt < topk ? topk - count_gt : 0;
    const auto tie_count = min(count_eq, kMaxNumTie);
    handle_tie(smem->tie_values, problem, count_gt, tie_count, remain_topk, &smem->tie_handle);
  }
};

#if !defined(USE_ROCM)

// ---------------------------------------------------------------------------
// Sampled-threshold path (CUDA only): a 1/8 sample of the row picks a threshold
// theta, one pass collects every score >= theta into shared memory, and
// TopKStreaming's selection (coarse histogram, threshold bin, handle_tie) runs on
// that buffer. Exact whenever topk <= #{score >= theta} <= kCapacity: the k-th
// largest score is then >= theta.
// ---------------------------------------------------------------------------

struct TopKSampled : TopKRadixBase<12> {
  using Base = TopKRadixBase<12>;
  // A 1/8 sample: 2 adjacent vectors (one 32-byte sector) of every 16.
#ifndef SGL_TOPK_SAMPLE_SHIFT  // Q4 (wattn WATTNR218.3): 2 = one sector of every 4
#define SGL_TOPK_SAMPLE_SHIFT 3
#endif
  static constexpr uint32_t kSampleShift = SGL_TOPK_SAMPLE_SHIFT;
  static constexpr uint32_t kSampleGroup = 2u << kSampleShift;
  static constexpr uint32_t kUnroll = 4;  // vectors in flight per thread
  // collect: 8 in flight when the block has the SM to itself (the kernel then runs (1024, 1), up to 64 registers)
  static constexpr uint32_t kCollectUnroll = SGL_TOPK_ONE_CTA_PER_SM ? 8 : 4;
  // Sampled scores >= theta: topk * 9/64 + kSlack, >= 4.8 sigma over topk / 8 for topk <= 2048.
#ifndef SGL_TOPK_SAMPLE_SLACK  // Q4: 57 with SGL_TOPK_SAMPLE_SHIFT 2 (40 x sqrt 2)
#define SGL_TOPK_SAMPLE_SLACK 40
#endif
  static constexpr uint32_t kSlack = SGL_TOPK_SAMPLE_SLACK;
  // Sampled scores the threshold bin may add past the target before it is cut finer; keeps
  // #{score >= theta} about 5 sigma under kCapacity at topk 2048.
  static constexpr uint32_t kRefineSlack = 32;
  // Fits the 48 KiB static shared memory next to the fallback path's; see SampledCandidatesSmem.
  static constexpr uint32_t kCapacity = 3584;
  static constexpr uint32_t kCheckEvery = 4;  // collect rounds between overflow checks

  struct Smem : Base::Smem {
    uint32_t n_ge;     // scores >= theta, also past kCapacity
    uint32_t bin;      // coarse bin of the sample's target-th largest score
    uint32_t s_above;  // sampled scores in coarser bins above it
    float theta;
#if SGL_TOPK_SELECT_FINE  // sel4
    uint32_t fine_max;    // order-preserving key of the largest candidate (select_fine)
    uint32_t fine_count;  // candidates in select_fine's threshold bin
    uint32_t fine_cnt[(kCapacity + kBlockSize - 1) / kBlockSize * kNumWarps];  // {above, tie} counts per (round, warp)
#endif  // sel4
    union {
      TieValue cand[kCapacity];
      int32_t staged[kMaxTopK];  // the tie slots' indices, once the candidates are consumed
    };
  };
  static_assert(sizeof(TieValue) * kCapacity >= sizeof(int32_t) * kMaxTopK);

  /// Emits the top-k above the threshold bin as `emit_above(slot, score, index)` and leaves
  /// the rest as indices (+ problem.bias) in smem->staged[first_staged, topk); returns false,
  /// having emitted nothing, when theta missed.
  /// Bench only (kStamp): thread 0 takes the globaltimer into stamps[k] at a phase boundary (after a barrier).
  template <bool kStamp>
  SGL_DEVICE static void stamp(uint64_t* stamps, const uint32_t k) {
    if constexpr (kStamp) {
      if (threadIdx.x == 0) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(stamps[k]));
    }
  }

  /// kStamp (bench only): stamps[0..6] = entry, PDL wait done, theta known, collected, select threshold
  /// known, above emitted, ties handled; the production instantiations use kStamp = false.
  template <bool kUsePDL, typename EmitAbove, bool kStamp = false>
  SGL_DEVICE static bool forward(
      const TopKProblem& problem,
      Smem* smem,
      const EmitAbove& emit_above,
      uint32_t& first_staged,
      uint64_t* stamps = nullptr) {
    const auto tx = threadIdx.x;
    stamp<kStamp>(stamps, 0);
    init_histogram(smem->histogram, tx);
    if (tx == 0) {
      smem->count_gt = 0;
      smem->count_eq = 0;
      smem->n_ge = 0;
      smem->bin = 0;  // kept when the sample is too small: theta -inf, every score qualifies
      smem->s_above = 0;
#if SGL_TOPK_SELECT_FINE  // sel4
      smem->fine_max = 0;
#endif  // sel4
    }
    __syncthreads();
    PDLWaitPrimary<kUsePDL>();
    stamp<kStamp>(stamps, 1);

#if SGL_TOPK_SAMPLED_RR  // sel3
    float theta;
    if (problem.seq_len / kVecSize <= kRRVecs * kBlockSize) {
      theta = collect_rr<kStamp>(problem, smem, stamps);  // stamps[2] inside, once theta is known
    } else {
      theta = sample_threshold(problem, smem);
      stamp<kStamp>(stamps, 2);
      init_histogram(smem->histogram, tx);  // for the candidates; sample_threshold ends on a barrier
      collect(problem, theta, smem);
    }
#else  // sel3
    const float theta = sample_threshold(problem, smem);
    stamp<kStamp>(stamps, 2);
    init_histogram(smem->histogram, tx);  // for the candidates; sample_threshold ends on a barrier
    collect(problem, theta, smem);
#endif  // sel3
    __syncthreads();
    stamp<kStamp>(stamps, 3);
    const auto n = smem->n_ge;
    if (n < problem.topk || n > kCapacity) return false;
#if SGL_TOPK_SELECT_FINE  // sel4
    select_fine<kUsePDL, EmitAbove, kStamp>(problem, theta, n, smem, emit_above, first_staged, stamps);
#else  // sel4
    select_candidates<kUsePDL, EmitAbove, kStamp>(problem, theta, n, smem, emit_above, first_staged, stamps);
#endif  // sel4
    return true;
  }

 private:
  /// Full vectors sampled, and the vector of sample m.
  SGL_DEVICE static uint32_t num_sampled_vectors(const uint32_t seq_len) {
    const auto num_full = seq_len / kVecSize;
    return num_full / kSampleGroup * 2 + min(num_full % kSampleGroup, 2u);
  }
  SGL_DEVICE static uint32_t sampled_vector(const uint32_t m) {
    return m / 2 * kSampleGroup + m % 2;
  }

  /// `fn(score)` on the sampled vectors, without the input_start head.
  template <typename F>
  SGL_DEVICE static void for_each_sample(const TopKProblem& problem, const uint32_t num_sampled, F&& fn) {
#pragma unroll 1
    for (uint32_t m0 = threadIdx.x; m0 < num_sampled; m0 += kUnroll * kBlockSize) {
      vec_t v[kUnroll];
#pragma unroll
      for (uint32_t u = 0; u < kUnroll; ++u) {
        if (const auto m = m0 + u * kBlockSize; m < num_sampled) v[u].load(problem.in, sampled_vector(m));
      }
#pragma unroll
      for (uint32_t u = 0; u < kUnroll; ++u) {
        const auto m = m0 + u * kBlockSize;
        if (m >= num_sampled) break;
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          if (sampled_vector(m) * kVecSize + j >= problem.input_start) fn(v[u][j]);
        }
      }
    }
  }

  /// The lower edge of the coarse bin holding the sample's target-th largest score; when
  /// that bin would overfill the buffer, a second look at the sample cuts it into
  /// kHistSize equal slices and theta is the edge of the slice holding that score.
  SGL_DEVICE static float sample_threshold(const TopKProblem& problem, Smem* smem) {
    constexpr uint32_t kHistItems = kHistSize / kBlockSize;
    const auto tx = threadIdx.x;
    const auto num_sampled = num_sampled_vectors(problem.seq_len);
    const auto num_samples = num_sampled * kVecSize - problem.input_start;  // vector 0 holds the head
    const uint32_t target = ((problem.topk + (problem.topk >> 3)) >> kSampleShift) + kSlack;
    for_each_sample(
        problem, num_sampled, [&](float val) { atomicAdd(&smem->histogram[extract_coarse_bin<kHistBits>(val)], 1); });
    __syncthreads();
    find_threshold(target, num_samples, smem, [&](uint32_t bin) { smem->bin = bin; });

    const auto bin = smem->bin;
    const auto s_bin = smem->histogram[bin];
    const float2 bounds = coarse_bin_bounds<kHistBits>(bin);
    const float lo = bounds.x;
    const float hi = bounds.y;
    uint32_t above = 0;
#pragma unroll
    for (uint32_t i = 0; i < kHistItems; ++i) {
      if (const auto b = tx * kHistItems + i; b > bin) above += smem->histogram[b];
    }
    above = warp::reduce_sum(above);
    if (tx % kWarpSize == 0 && above != 0) atomicAdd(&smem->s_above, above);
    __syncthreads();  // also ends the histogram reads: the buffer overwrites it next
    const auto s_above = smem->s_above;
    const bool unbounded = lo == -infinity_value() || hi == infinity_value();
    if (s_above + s_bin <= target + kRefineSlack || unbounded) return lo;

    init_histogram(smem->histogram, tx);
    if (tx == 0) smem->theta = lo;
    __syncthreads();
    const float scale = kHistSize / (hi - lo);
    for_each_sample(problem, num_sampled, [&](float val) {
      if (val >= lo && val < hi) {
        atomicAdd(&smem->histogram[min(static_cast<uint32_t>((val - lo) * scale), kHistSize - 1)], 1);
      }
    });
    __syncthreads();
    // s_above < target <= s_above + s_bin, so the slice exists
    find_threshold(
        target - s_above, s_bin, smem, [&](uint32_t slice) { smem->theta = lo + static_cast<float>(slice) / scale; });
    return smem->theta;
  }

  /// Appends every score >= theta to smem->cand (warp-aggregated), counting all of them in n_ge.
  SGL_DEVICE static void collect(const TopKProblem& problem, const float theta, Smem* smem) {
    if constexpr (kCollectUnroll == 8) {
      collect_masked(problem, theta, smem);
    } else {
#if SGL_TOPK_COLLECT_MASK4  // S2'
      collect_masked4(problem, theta, smem);
#else
      collect_per_score(problem, theta, smem);
#endif
    }
  }

  /// collect for kCollectUnroll == 8 (one block per SM): the compares pack into a bit mask and only the set bits are
  /// written, each value re-read from L1 (per-score write blocks made the loop issue-bound; a register array indexed
  /// by a runtime bit would go to local memory).
  SGL_DEVICE static void collect_masked(const TopKProblem& problem, const float theta, Smem* smem) {
    constexpr uint32_t kU = 8;
    constexpr uint32_t kStride = kU * kBlockSize;
    static_assert(kU * kVecSize <= 32, "one mask bit per score of a round");
    const auto tx = threadIdx.x;
    const auto lane_id = tx % kWarpSize;
    const auto num_full = problem.seq_len / kVecSize;
    // warp-uniform trip count: the warp scan below needs every lane
#pragma unroll 1
    for (uint32_t base = 0; base < num_full; base += kStride) {
      vec_t v[kU];
      if (base + kStride <= num_full) {  // block-uniform: a full round needs no bounds
#pragma unroll
        for (uint32_t u = 0; u < kU; ++u) v[u].load(problem.in, base + u * kBlockSize + tx);
      } else {
#pragma unroll
        for (uint32_t u = 0; u < kU; ++u) {
          if (const auto vi = base + u * kBlockSize + tx; vi < num_full) {
            v[u].load(problem.in, vi);
          } else {
            v[u].fill(padding_value());  // NaN is never >= theta
          }
        }
      }
      uint32_t mask = 0;
#pragma unroll
      for (uint32_t u = 0; u < kU; ++u) {
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          mask |= (v[u][j] >= theta ? 1u : 0u) << (u * kVecSize + j);
        }
      }
      const uint32_t count = __popc(mask);
      const auto inc = warp::inclusive_sum(count, lane_id);
      uint32_t pos = 0;
      if (lane_id == kWarpSize - 1 && inc != 0) pos = atomicAdd(&smem->n_ge, inc);
      pos = __shfl_sync(0xFFFFFFFFu, pos, kWarpSize - 1) + inc - count;
#pragma unroll 1
      for (; mask != 0; mask &= mask - 1, ++pos) {
        const auto k = static_cast<uint32_t>(__ffs(mask)) - 1u;
        const auto idx = (base + k / kVecSize * kBlockSize + tx) * kVecSize + k % kVecSize;
        if (pos < kCapacity) smem->cand[pos] = {topk_load_score(problem.in, idx), idx};
      }
      // the row is redone on the exact path anyway
      const bool check = base / kStride % kCheckEvery == kCheckEvery - 1;
      if (check && broadcast(*reinterpret_cast<volatile uint32_t*>(&smem->n_ge)) > kCapacity) break;
    }
    if (const auto idx = num_full * kVecSize + tx; idx < problem.seq_len) {
      const float val = topk_load_score(problem.in, idx);
      if (val >= theta) {
        const auto pos = atomicAdd(&smem->n_ge, 1);
        if (pos < kCapacity) smem->cand[pos] = {val, idx};
      }
    }
  }

#if SGL_TOPK_COLLECT_MASK4  // S2'
  /// collect for kCollectUnroll == 4 under SGL_TOPK_COLLECT_MASK4: collect_masked's form with kCollectUnroll vectors a round (16 mask
  /// bits). Bit u * kVecSize + j is score j of vector u, and set bits are taken lowest first, which is collect_per_score's write
  /// order; the warp scan and the shared atomic are collect_per_score's, so each (value, index) pair lands in the same slot.
  SGL_DEVICE static void collect_masked4(const TopKProblem& problem, const float theta, Smem* smem) {
    constexpr uint32_t kU = kCollectUnroll;
    constexpr uint32_t kStride = kU * kBlockSize;
    static_assert(kU * kVecSize <= 32, "one mask bit per score of a round");
    const auto tx = threadIdx.x;
    const auto lane_id = tx % kWarpSize;
    const auto num_full = problem.seq_len / kVecSize;
    // warp-uniform trip count: the warp scan below needs every lane
#pragma unroll 1
    for (uint32_t base = 0; base < num_full; base += kStride) {
      vec_t v[kU];
      if (base + kStride <= num_full) {  // block-uniform: a full round needs no bounds
#pragma unroll
        for (uint32_t u = 0; u < kU; ++u) v[u].load(problem.in, base + u * kBlockSize + tx);
      } else {
#pragma unroll
        for (uint32_t u = 0; u < kU; ++u) {
          if (const auto vi = base + u * kBlockSize + tx; vi < num_full) {
            v[u].load(problem.in, vi);
          } else {
            v[u].fill(padding_value());  // NaN is never >= theta
          }
        }
      }
      uint32_t mask = 0;
#pragma unroll
      for (uint32_t u = 0; u < kU; ++u) {
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          mask |= (v[u][j] >= theta ? 1u : 0u) << (u * kVecSize + j);
        }
      }
      const uint32_t count = __popc(mask);
      const auto inc = warp::inclusive_sum(count, lane_id);
      uint32_t pos = 0;
      if (lane_id == kWarpSize - 1 && inc != 0) pos = atomicAdd(&smem->n_ge, inc);
      pos = __shfl_sync(0xFFFFFFFFu, pos, kWarpSize - 1) + inc - count;
#if SGL_TOPK_COLLECT_MASK4 == 2
      const uint32_t plant_bit = mask & (0u - mask);  // planted bug (S2' unit only, v1.2): this round's first set bit
#endif
#pragma unroll 1
      for (; mask != 0; mask &= mask - 1, ++pos) {
        const auto k = static_cast<uint32_t>(__ffs(mask)) - 1u;
        const auto idx = (base + k / kVecSize * kBlockSize + tx) * kVecSize + k % kVecSize;
#if SGL_TOPK_COLLECT_MASK4 == 2
        // keeps its index (the candidate set is the served one); its value moves up, so it stays >= theta
        float val = topk_load_score(problem.in, idx);
        if (mask & plant_bit) val = val > 0.0f ? 2.0f * val : 0.5f * val;
        if (pos < kCapacity) smem->cand[pos] = {val, idx};
#else
        if (pos < kCapacity) smem->cand[pos] = {topk_load_score(problem.in, idx), idx};
#endif
      }
      // the row is redone on the exact path anyway
      const bool check = base / kStride % kCheckEvery == kCheckEvery - 1;
      if (check && broadcast(*reinterpret_cast<volatile uint32_t*>(&smem->n_ge)) > kCapacity) break;
    }
    if (const auto idx = num_full * kVecSize + tx; idx < problem.seq_len) {
      const float val = topk_load_score(problem.in, idx);
      if (val >= theta) {
        const auto pos = atomicAdd(&smem->n_ge, 1);
        if (pos < kCapacity) smem->cand[pos] = {val, idx};
      }
    }
  }
#endif

  /// collect for kCollectUnroll == 4 (two blocks per SM): one predicated write per score.
  SGL_DEVICE static void collect_per_score(const TopKProblem& problem, const float theta, Smem* smem) {
    constexpr uint32_t kStride = kUnroll * kBlockSize;
    const auto tx = threadIdx.x;
    const auto lane_id = tx % kWarpSize;
    const auto num_full = problem.seq_len / kVecSize;
    // warp-uniform trip count: the warp scan below needs every lane
#pragma unroll 1
    for (uint32_t base = 0; base < num_full; base += kStride) {
      vec_t v[kUnroll];
#pragma unroll
      for (uint32_t u = 0; u < kUnroll; ++u) {
        if (const auto vi = base + u * kBlockSize + tx; vi < num_full) {
          v[u].load(problem.in, vi);
        } else {
          v[u].fill(padding_value());  // NaN is never >= theta
        }
      }
      uint32_t count = 0;
#pragma unroll
      for (uint32_t u = 0; u < kUnroll; ++u) {
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          count += v[u][j] >= theta ? 1u : 0u;
        }
      }
      const auto inc = warp::inclusive_sum(count, lane_id);
      uint32_t pos = 0;
      if (lane_id == kWarpSize - 1 && inc != 0) pos = atomicAdd(&smem->n_ge, inc);
      pos = __shfl_sync(0xFFFFFFFFu, pos, kWarpSize - 1) + inc - count;
      if (count != 0) {
#pragma unroll
        for (uint32_t u = 0; u < kUnroll; ++u) {
#pragma unroll
          for (uint32_t j = 0; j < kVecSize; ++j) {
            if (v[u][j] >= theta) {
              if (pos < kCapacity) smem->cand[pos] = {v[u][j], (base + u * kBlockSize + tx) * kVecSize + j};
              ++pos;
            }
          }
        }
      }
      // the row is redone on the exact path anyway
      const bool check = base / kStride % kCheckEvery == kCheckEvery - 1;
      if (check && broadcast(*reinterpret_cast<volatile uint32_t*>(&smem->n_ge)) > kCapacity) break;
    }
    if (const auto idx = num_full * kVecSize + tx; idx < problem.seq_len) {
      const float val = topk_load_score(problem.in, idx);
      if (val >= theta) {
        const auto pos = atomicAdd(&smem->n_ge, 1);
        if (pos < kCapacity) smem->cand[pos] = {val, idx};
      }
    }
  }

#if SGL_TOPK_SAMPLED_RR  // sel3
  // sel3 (K3.1 wattn 11-30): a row of up to kRRVecs x kBlockSize full vectors loads ONCE. The thread's served sample vector (m = tx:
  // such a row has <= 1024 sampled vectors, so for_each_sample's first round is all of it) and its kRRVecs row vectors go in flight
  // together; sample_threshold's two looks read the sample vector from registers while the row is still landing, and collect_masked's
  // one round compares the row from registers. Same sample, histograms, theta and candidate set as sample_threshold + collect; only
  // the append order may differ, as it may between two runs of the served pair. No new memory edge: smem and barriers as served.
  // SGL_TOPK_SEL3_MUTANT (the sel3 unit's planted bug only): the compares skip the last register vector.
  static constexpr uint32_t kRRVecs = 8;
  static_assert(kBlockSize == 1024 && kCollectUnroll == 8, "sel3: the 1024-thread, one-CTA-an-SM push module only");
  static_assert(kRRVecs * kVecSize <= 32, "one mask bit per score");

  template <bool kStamp>
  SGL_DEVICE static float collect_rr(const TopKProblem& problem, Smem* smem, uint64_t* stamps) {
    constexpr uint32_t kHistItems = kHistSize / kBlockSize;
    const auto tx = threadIdx.x;
    const auto lane_id = tx % kWarpSize;
    const auto num_full = problem.seq_len / kVecSize;
    const auto num_sampled = num_sampled_vectors(problem.seq_len);
    const bool has_s = tx < num_sampled;
    const auto s_base = sampled_vector(tx) * kVecSize;
    vec_t s;
    if (has_s) s.load(problem.in, sampled_vector(tx));
    vec_t v[kRRVecs];
#pragma unroll
    for (uint32_t u = 0; u < kRRVecs; ++u) {
      if (const auto vi = u * kBlockSize + tx; vi < num_full) {
        v[u].load(problem.in, vi);
      } else {
        v[u].fill(padding_value());  // NaN is never >= theta
      }
    }
    // sample_threshold's first look, from the sample register
    const auto num_samples = num_sampled * kVecSize - problem.input_start;  // vector 0 holds the head
    const uint32_t target = ((problem.topk + (problem.topk >> 3)) >> kSampleShift) + kSlack;
    if (has_s) {
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        if (s_base + j >= problem.input_start) atomicAdd(&smem->histogram[extract_coarse_bin<kHistBits>(s[j])], 1);
      }
    }
    __syncthreads();
    find_threshold(target, num_samples, smem, [&](uint32_t bin) { smem->bin = bin; });
    const auto bin = smem->bin;
    const auto s_bin = smem->histogram[bin];
    const float2 bounds = coarse_bin_bounds<kHistBits>(bin);
    const float lo = bounds.x;
    const float hi = bounds.y;
    uint32_t above = 0;
#pragma unroll
    for (uint32_t i = 0; i < kHistItems; ++i) {
      if (const auto b = tx * kHistItems + i; b > bin) above += smem->histogram[b];
    }
    above = warp::reduce_sum(above);
    if (tx % kWarpSize == 0 && above != 0) atomicAdd(&smem->s_above, above);
    __syncthreads();  // also ends the histogram reads: the buffer overwrites it next
    const auto s_above = smem->s_above;
    const bool unbounded = lo == -infinity_value() || hi == infinity_value();
    float theta = lo;
    if (!(s_above + s_bin <= target + kRefineSlack || unbounded)) {
      // the second look, on the same register
      init_histogram(smem->histogram, tx);
      if (tx == 0) smem->theta = lo;
      __syncthreads();
      const float scale = kHistSize / (hi - lo);
      if (has_s) {
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          const float val = s[j];
          if (s_base + j >= problem.input_start && val >= lo && val < hi) {
            atomicAdd(&smem->histogram[min(static_cast<uint32_t>((val - lo) * scale), kHistSize - 1)], 1);
          }
        }
      }
      __syncthreads();
      // s_above < target <= s_above + s_bin, so the slice exists
      find_threshold(
          target - s_above, s_bin, smem, [&](uint32_t slice) { smem->theta = lo + static_cast<float>(slice) / scale; });
      theta = smem->theta;
    }
    stamp<kStamp>(stamps, 2);
    init_histogram(smem->histogram, tx);  // for the candidates; both looks end on a barrier
    // collect_masked's one round (num_full <= kRRVecs x kBlockSize), compares from the registers
    uint32_t mask = 0;
#pragma unroll
    for (uint32_t u = 0; u < kRRVecs; ++u) {
#if SGL_TOPK_SEL3_MUTANT
      if (u == kRRVecs - 1) continue;
#endif
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        mask |= (v[u][j] >= theta ? 1u : 0u) << (u * kVecSize + j);
      }
    }
    const uint32_t count = __popc(mask);
    const auto inc = warp::inclusive_sum(count, lane_id);
    uint32_t pos = 0;
    if (lane_id == kWarpSize - 1 && inc != 0) pos = atomicAdd(&smem->n_ge, inc);
    pos = __shfl_sync(0xFFFFFFFFu, pos, kWarpSize - 1) + inc - count;
#pragma unroll 1
    for (; mask != 0; mask &= mask - 1, ++pos) {
      const auto k = static_cast<uint32_t>(__ffs(mask)) - 1u;
      const auto idx = (k / kVecSize * kBlockSize + tx) * kVecSize + k % kVecSize;
      if (pos < kCapacity) smem->cand[pos] = {topk_load_score(problem.in, idx), idx};
    }
    if (const auto idx = num_full * kVecSize + tx; idx < problem.seq_len) {
      const float val = topk_load_score(problem.in, idx);
      if (val >= theta) {
        const auto p1 = atomicAdd(&smem->n_ge, 1);
        if (p1 < kCapacity) smem->cand[p1] = {val, idx};
      }
    }
    return theta;
  }
#endif  // sel3

  /// One output slot per lane with `pred`; every lane of the warp must call it.
  SGL_DEVICE static uint32_t warp_append(const bool pred, uint32_t* counter) {
    const auto lane_id = threadIdx.x % kWarpSize;
    const auto mask = __ballot_sync(0xFFFFFFFFu, pred);
    uint32_t base = 0;
    if (lane_id == 0 && mask != 0) base = atomicAdd(counter, __popc(mask));
    return __shfl_sync(0xFFFFFFFFu, base, 0) + __popc(mask & ((1u << lane_id) - 1u));
  }

  /// TopKStreaming's phases 2-4 on the n buffered candidates. An overflowing threshold bin
  /// goes to refine_ties, whose rescans of the row keep to the candidates through v_lo >= theta.
  template <bool kUsePDL, typename EmitAbove, bool kStamp = false>
  SGL_DEVICE static void select_candidates(
      const TopKProblem& problem,
      const float theta,
      const uint32_t n,
      Smem* smem,
      const EmitAbove& emit_above,
      uint32_t& first_staged,
      uint64_t* stamps = nullptr) {
    const auto tx = threadIdx.x;
    const auto topk = problem.topk;
    for (uint32_t i = tx; i < n; i += kBlockSize) {
      atomicAdd(&smem->histogram[extract_coarse_bin<kHistBits>(smem->cand[i].value)], 1);
    }
    __syncthreads();
    find_threshold(topk, n, smem, [&](uint32_t bin) {
      const float2 bounds = coarse_bin_bounds<kHistBits>(bin);
      smem->v_lo = fmaxf(bounds.x, theta);
      smem->v_hi = bounds.y;
    });

    // The tie buffer overlays the histogram, which find_threshold has consumed.
    const auto v_lo = smem->v_lo;
    const auto v_hi = smem->v_hi;
    stamp<kStamp>(stamps, 4);
#if !SGL_TOPK_SAMPLED_LATE_TRIGGER
    PDLTriggerSecondary<kUsePDL>();
#endif
#pragma unroll 1
    for (uint32_t i0 = 0; i0 < n; i0 += kBlockSize) {
      const auto i = i0 + tx;
      const auto c = i < n ? smem->cand[i] : TieValue::invalid();
      const bool above = c.value >= v_hi;
      const bool tie = !above && c.value >= v_lo;
      const auto gt = warp_append(above, &smem->count_gt);
      const auto eq = warp_append(tie, &smem->count_eq);
      if (above && gt < topk) emit_above(gt, c.value, c.idx);
      if (tie && eq < kMaxNumTie) smem->tie_values[eq] = c;
    }
    __syncthreads();
    stamp<kStamp>(stamps, 5);
    first_staged = smem->count_gt;
    // The staged slots overlay the candidates, consumed above.
    auto staged = problem;
    staged.out = smem->staged;
    if (smem->count_eq > kMaxNumTie) [[unlikely]] {
      refine_ties(staged, smem, v_lo, v_hi, smem->count_eq);
    }
    const auto count_gt = smem->count_gt;
    const auto count_eq = smem->count_eq;
    const auto remain_topk = count_gt < topk ? topk - count_gt : 0;
    handle_tie(smem->tie_values, staged, count_gt, min(count_eq, kMaxNumTie), remain_topk, &smem->tie_handle);
    if constexpr (kStamp) __syncthreads();
    stamp<kStamp>(stamps, 6);
  }

#if SGL_TOPK_SELECT_FINE  // sel4
  // sel4 (K3.1 wattn 11-30): the select half on the n buffered candidates with kHistSize LINEAR bins on [theta, hi], hi = the largest
  // candidate: bin(v) = min(rz((v - theta) * scale), kHistSize - 1), scale = kHistSize / (hi - theta). bin is non-decreasing in v (the
  // fp32 subtract and the multiply by a positive finite scale round monotonically; the conversion saturates), so a candidate in a higher
  // bin scores strictly more than one in a lower bin, and equal scores share a bin: the top-k is every bin above the threshold bin plus
  // that bin's best by (score desc, index asc), handle_tie's order. Near theta the candidates spread over many bins, so the threshold bin
  // holds a few ties (select_candidates' fp16-key bin holds about a hundred on random rows). Output positions come from one block scan
  // (no counter atomics); a threshold bin of <= 32 ties is ranked by one ballot a tie and emitted with its score (no staged slots), a
  // larger one goes to handle_tie as served. Non-finite theta / hi / scale take select_candidates (the histogram is still zero then); a
  // threshold bin over kMaxNumTie zeroes the histogram again and takes select_candidates. Same selected set as select_candidates; the
  // slot order differs, as it does between the served modules. No new memory edge: intra-CTA smem and __syncthreads only; the emit
  // stores and the PDL trigger site as in select_candidates.
  // SGL_TOPK_FINE_MUTANT (the sel4 unit's planted bug only): the <= 32-tie path takes the ties in buffer order instead of by rank.
  static constexpr uint32_t kFineR = (kCapacity + kBlockSize - 1) / kBlockSize;  // candidates a thread holds

  SGL_DEVICE static bool fine_finite(const float x) {
    return fabsf(x) <= 3.402823466e38f;  // false for +-inf and NaN
  }
  SGL_DEVICE static float fine_unkey(const uint32_t k) {  // inverse of extract_exact_bin
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
  }

  template <bool kUsePDL, typename EmitAbove, bool kStamp = false>
  SGL_DEVICE static void select_fine(
      const TopKProblem& problem,
      const float theta,
      const uint32_t n,
      Smem* smem,
      const EmitAbove& emit_above,
      uint32_t& first_staged,
      uint64_t* stamps = nullptr) {
    const auto tx = threadIdx.x;
    const auto lane_id = tx % kWarpSize;
    const auto warp_id = broadcast(tx / kWarpSize);
    const auto topk = problem.topk;
    TieValue c[kFineR];
    float mx = -infinity_value();
#if SGL_TOPK_FINE_CLIP  // S4a: the rounds that hold a candidate, 1 .. kFineR (block-uniform, as n is)
    const uint32_t fine_rounds = (n + kBlockSize - 1) / kBlockSize;
#endif
#pragma unroll
    for (uint32_t r = 0; r < kFineR; ++r) {
#if SGL_TOPK_FINE_CLIP
      if (r >= fine_rounds) break;
#endif
      const auto i = r * kBlockSize + tx;
      c[r] = i < n ? smem->cand[i] : TieValue::invalid();
      if (i < n) mx = fmaxf(mx, c[r].value);
    }
    const auto wmax = __reduce_max_sync(0xFFFFFFFFu, extract_exact_bin(mx));
    if (lane_id == 0) atomicMax(&smem->fine_max, wmax);
    __syncthreads();
    const float hi = fine_unkey(smem->fine_max);
    const float scale = static_cast<float>(kHistSize) / (hi - theta);
    // block-uniform: every thread reads the same theta and fine_max
    if (!(fine_finite(theta) && fine_finite(hi) && hi > theta && fine_finite(scale) && scale > 0.0f)) [[unlikely]] {
      select_candidates<kUsePDL, EmitAbove, kStamp>(problem, theta, n, smem, emit_above, first_staged, stamps);
      return;
    }
    uint32_t b[kFineR];
#pragma unroll
    for (uint32_t r = 0; r < kFineR; ++r) {
#if SGL_TOPK_FINE_CLIP
      if (r >= fine_rounds) break;
#endif
      b[r] = min(__float2uint_rz((c[r].value - theta) * scale), kHistSize - 1);
      if (r * kBlockSize + tx < n) atomicAdd(&smem->histogram[b[r]], 1);
    }
    __syncthreads();
    find_threshold(topk, n, smem, [&](uint32_t bin) {
      smem->bin = bin;
      smem->fine_count = smem->histogram[bin];
    });
    const auto tbin = smem->bin;
    if (smem->fine_count > kMaxNumTie) [[unlikely]] {
      init_histogram(smem->histogram, tx);  // find_threshold ended on a barrier: every histogram read is done
      __syncthreads();
      select_candidates<kUsePDL, EmitAbove, kStamp>(problem, theta, n, smem, emit_above, first_staged, stamps);
      return;
    }
    stamp<kStamp>(stamps, 4);
#if !SGL_TOPK_SAMPLED_LATE_TRIGGER
    PDLTriggerSecondary<kUsePDL>();
#endif
    // output positions in round-major order: round r's above (tie) candidates of warp w take the slots after every one of rounds < r
    // and of warps < w in round r, lane-consecutive inside the warp, as warp_append places them (so one store instruction's pushed
    // 8-byte entries stay in as few memory segments as served); counts per (round, warp) from ballots, one barrier, no counter atomics
    const uint32_t lt_mask = (1u << lane_id) - 1u;
#pragma unroll
    for (uint32_t r = 0; r < kFineR; ++r) {
#if SGL_TOPK_FINE_CLIP
      if (r >= fine_rounds) break;
#endif
      const bool valid = r * kBlockSize + tx < n;
      const auto ma = __ballot_sync(0xFFFFFFFFu, valid && b[r] > tbin);
      const auto me = __ballot_sync(0xFFFFFFFFu, valid && b[r] == tbin);
      // per-field block sums are <= n <= kCapacity < 2^16, so the packed {above, tie} sums never carry across fields
      if (lane_id == 0) smem->fine_cnt[r * kNumWarps + warp_id] = __popc(ma) | (__popc(me) << 16);
    }
    __syncthreads();
    uint32_t run = 0;  // packed {above, tie} count of all warps' earlier rounds
    // the tie buffer overlays the histogram, which find_threshold has consumed
#pragma unroll
    for (uint32_t r = 0; r < kFineR; ++r) {
#if SGL_TOPK_FINE_CLIP
      if (r >= fine_rounds) break;
#endif
      const bool valid = r * kBlockSize + tx < n;
      const bool above = valid && b[r] > tbin;
      const bool tie = valid && b[r] == tbin;
      const auto ma = __ballot_sync(0xFFFFFFFFu, above);
      const auto me = __ballot_sync(0xFFFFFFFFu, tie);
      const auto v = lane_id < kNumWarps ? smem->fine_cnt[r * kNumWarps + lane_id] : 0u;
      const auto base = run + warp::reduce_sum(lane_id < warp_id ? v : 0u);
      run += warp::reduce_sum(v);
      if (above) {
        const auto pa = (base & 0xFFFFu) + __popc(ma & lt_mask);
#if SGL_TOPK_FINE_CLIP == 2  // the S4a unit's planted bug only: the last kept round's above entries carry a flipped score bit 16
        if (pa < topk)
          emit_above(pa, r + 1 == fine_rounds ? __uint_as_float(__float_as_uint(c[r].value) ^ 0x10000u) : c[r].value, c[r].idx);
#else
        if (pa < topk) emit_above(pa, c[r].value, c[r].idx);
#endif
      } else if (tie) {
        smem->tie_values[(base >> 16) + __popc(me & lt_mask)] = c[r];
      }
    }
    const uint32_t count_gt = run & 0xFFFFu;  // < topk (find_threshold)
    const uint32_t count_eq = run >> 16;      // == fine_count <= kMaxNumTie
    __syncthreads();
    stamp<kStamp>(stamps, 5);
    const auto remain = topk - count_gt;  // 0 < remain <= count_eq
    if (count_eq <= kWarpSize) {
      constexpr auto is_greater = [](const TieValue& a, const TieValue& b) {
        return (a.value > b.value) || (a.value == b.value && a.idx < b.idx);
      };
      const bool live = lane_id < count_eq;
      const auto tie = live ? smem->tie_values[lane_id] : TieValue::invalid();
#pragma unroll 1
      for (uint32_t t = warp_id; t < count_eq; t += kNumWarps) {
        const auto target = smem->tie_values[t];
#if SGL_TOPK_FINE_MUTANT
        const uint32_t rank = t;
#else
        const uint32_t rank = __popc(__ballot_sync(0xFFFFFFFFu, live && is_greater(tie, target)));
#endif
        if (lane_id == 0 && rank < remain) emit_above(count_gt + rank, target.value, target.idx);
      }
      first_staged = topk;
    } else {
#if SGL_TOPK_NSF
      // NSF: every entry of the threshold bin holds the k-th score, so any `remain` of them complete an exact top-k
      // (count_eq is block-uniform, so every thread reaches the barrier; NaN != NaN keeps handle_tie)
      bool mixed = false;
#if SGL_TOPK_NSF == 1
      const float ref = smem->tie_values[0].value;
      for (uint32_t t = tx; t < count_eq; t += kBlockSize) mixed |= !(smem->tie_values[t].value == ref);
#endif
      if (!__syncthreads_or(mixed)) {
        for (uint32_t t = tx; t < remain; t += kBlockSize) {
          const auto c = smem->tie_values[t];
          emit_above(count_gt + t, c.value, c.idx);
        }
        first_staged = topk;
      } else
#endif
      {
      // the staged slots overlay the candidates, which every thread read into registers before the barriers above
      auto staged = problem;
      staged.out = smem->staged;
      handle_tie(smem->tie_values, staged, count_gt, count_eq, remain, &smem->tie_handle);
      first_staged = count_gt;
      }
    }
    if constexpr (kStamp) __syncthreads();
    stamp<kStamp>(stamps, 6);
  }
#endif  // sel4
};

#endif  // !USE_ROCM

// ---------------------------------------------------------------------------
// Cluster path: very long seq_len, small batch. `kClusterSize` blocks cooperate
// on one batch element via distributed shared memory (one cluster per element).
//
// CUDA only: thread-block clusters and distributed shared memory have no CDNA
// equivalent.
//
// Still truncates an overflowing threshold bin, unlike the register, streaming
// and ROCm split paths: the candidate set is split across kClusterSize ranks
// and no single block resolves the row, so refining needs cluster-wide
// histogram and emit counters rather than the block-local ones refine_ties uses.
// ---------------------------------------------------------------------------

#if SUPPORT_CLUSTER

// kBits: the coarse bin width (fp16 key bits). Finer bins overflow the 2048-entry tie buffer less often
// but cost a larger DSMEM fold.
template <uint32_t N, uint32_t kBits = 10>
struct TopKCluster : TopKRadixBase<10> {
 public:
  static constexpr uint32_t kClusterSize = N;
  static constexpr uint32_t kCoarseBits = kBits;
  static constexpr uint32_t kCoarseSize = 1u << kBits;
  static_assert(kBits >= 10 && kBits <= 12 && kCoarseSize % kBlockSize == 0);
  static constexpr uint32_t kMaxSeqLen = std::numeric_limits<uint32_t>::max();
  struct Smem {
    uint32_t count_eq;
    uint32_t count_gt;
    uint32_t local_start_eq;
    uint32_t local_start_gt;
    float v_lo;
    float v_hi;
    uint32_t warp_sum[kNumWarps];
    union {
      alignas(16) uint32_t histogram[kCoarseSize];
      TieHandleSmem tie_handle;
      int32_t stage_out_idxs[kMaxTopK];
    };
    TieValue tie_values[kMaxNumTie];
  };

  SGL_DEVICE static void barrier_cluster_arrive_relaxed() {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }

  SGL_DEVICE static void barrier_cluster_arrive_release() {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  }

  SGL_DEVICE static void barrier_cluster_wait() {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }

  template <bool kUsePDL>
  SGL_DEVICE static void forward(TopKProblem problem, void* _smem) {
    const auto tx = threadIdx.x;
    const auto smem = static_cast<Smem*>(_smem);
    const auto cluster = cooperative_groups::this_cluster();
    const auto this_rank = blockIdx.y;

    init_histogram(smem->histogram, tx);
    if (tx == 0) {
      smem->count_eq = 0;
      smem->count_gt = 0;
    }
    __syncthreads();
    // Rank 0's shared memory is read by its peers: the zeroed histogram they fold
    // into after bar-0, v_hi / v_lo after bar-2. Those arrives release so the
    // peers' acquire wait orders the reads after the writes at cluster scope;
    // __syncthreads() alone is CTA-scoped. The peers publish nothing at these two
    // barriers and keep the cheaper relaxed arrive.
    if (this_rank == 0) {
      barrier_cluster_arrive_release();  // bar-0 arrive
    } else {
      barrier_cluster_arrive_relaxed();  // bar-0 arrive
    }
    PDLWaitPrimary<kUsePDL>();

    // Phase 1: Load and build histogram over this rank's contiguous chunk.
    for_each_input<N>(problem.in, problem.seq_len, [&](float val, uint32_t) {
      const auto bin = extract_coarse_bin<kCoarseBits>(val);
      atomicAdd(&smem->histogram[bin], 1);
    });

    barrier_cluster_wait();  // bar-0 wait
    __syncthreads();
    if (this_rank != 0) {
      const auto smem_0 = cluster.map_shared_rank(smem, 0);
      // Phase 2. atomic flush all histogram into rank 0
      constexpr uint32_t kFoldItems = kCoarseSize / kBlockSize;
#pragma unroll
      for (uint32_t k = 0; k < kFoldItems; ++k) {
        if (const auto count = smem->histogram[tx + k * kBlockSize]; count != 0) {
          atomicAdd(&smem_0->histogram[tx + k * kBlockSize], count);
        }
      }

      barrier_cluster_arrive_release();  // bar-1 arrive
      barrier_cluster_wait();            // bar-1 wait

      barrier_cluster_arrive_relaxed();  // bar-2 arrive
      barrier_cluster_wait();            // bar-2 wait

      // Phase 4. non-0 rank stage to local smem, then write to rank-0 via DSMEM
      const auto topk = problem.topk;
      const auto v_hi = smem_0->v_hi;
      const auto v_lo = smem_0->v_lo;
      for_each_input<N>(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
        if (val >= v_hi) {
          const auto pos = atomicAdd(&smem->count_gt, 1);
          if (pos < topk) [[likely]] {
            smem->stage_out_idxs[pos] = idx;
          }
        } else if (val >= v_lo) {
          const auto pos = atomicAdd(&smem->count_eq, 1);
          if (pos < kMaxNumTie) [[likely]] {
            smem->tie_values[pos] = {val, idx};
          }
        }
      });
      __syncthreads();
      const auto local_count_gt = smem->count_gt;
      const auto local_count_eq = min(smem->count_eq, kMaxNumTie);
      if (tx == 0) {
        const auto gt = atomicAdd(&smem_0->count_gt, local_count_gt);
        const auto eq = atomicAdd(&smem_0->count_eq, local_count_eq);
        smem->local_start_gt = gt;
        smem->local_start_eq = eq;
      }
      __syncthreads();
      const auto local_start_gt = smem->local_start_gt;
      const auto local_start_eq = smem->local_start_eq;
#pragma unroll
      for (uint32_t i = 0; i < kTieItems; ++i) {
        const auto t = tx + i * kBlockSize;
        if (t < local_count_eq && local_start_eq + t < kMaxNumTie) {
          smem_0->tie_values[local_start_eq + t] = smem->tie_values[t];
        }
      }

      cluster.sync();  // bar 3

      const auto start_write = local_start_gt;
      const auto num_write = local_count_gt;
#pragma unroll
      for (uint32_t i = 0; i < kTopKItems; ++i) {
        if (const auto t = tx + i * kBlockSize; t < num_write && start_write + t < topk) {
          problem.emit(start_write + t, smem->stage_out_idxs[t]);
        }
      }
    } else {
      barrier_cluster_arrive_relaxed();  // bar-1 arrive
      barrier_cluster_wait();            // bar-1 wait

      // Phase 3. rank-0 find threshold and write to local smem for other ranks to read
      find_threshold(problem.topk, problem.seq_len, smem, [&](uint32_t threshold_bin) {
        const auto [v_lo, v_hi] = coarse_bin_bounds<kCoarseBits>(threshold_bin);
        smem->v_hi = v_hi;
        smem->v_lo = v_lo;
      });

      barrier_cluster_arrive_release();  // bar-2 arrive: publishes v_hi / v_lo
      barrier_cluster_wait();            // bar-2 wait

      // Phase 4. rank-0 directly write to output
      const auto topk = problem.topk;
      const auto v_hi = smem->v_hi;
      const auto v_lo = smem->v_lo;
      for_each_input<N>(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
        if (val >= v_hi) {
          const auto pos = atomicAdd(&smem->count_gt, 1);
          if (pos < topk) [[likely]] {
            problem.emit(pos, idx);
          }
        } else if (val >= v_lo) {
          const auto pos = atomicAdd(&smem->count_eq, 1);
          if (pos < kMaxNumTie) [[likely]] {
            smem->tie_values[pos] = {val, idx};
          }
        }
      });

      cluster.sync();     // bar-3

      // Phase 4: Handle ties.
      const auto count_gt = smem->count_gt;
      const auto count_eq = smem->count_eq;
      const auto remain_topk = count_gt < topk ? topk - count_gt : 0;
      const auto tie_count = min(count_eq, kMaxNumTie);
      handle_tie(smem->tie_values, problem, count_gt, tie_count, remain_topk, &smem->tie_handle);
    }
  }
};

#endif  // !USE_ROCM

}  // namespace device::topk

}  // namespace sglang
