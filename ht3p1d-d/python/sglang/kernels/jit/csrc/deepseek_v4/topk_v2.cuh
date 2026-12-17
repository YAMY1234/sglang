/**
 * \file topk_v2.cuh
 * \brief TopK kernel for DeepSeek v4.
 * Adapted from
 * 1:
 *   https://github.com/vllm-project/vllm/blob/a8c6ee9b787d273916206a29b77feebadb80c368/csrc/persistent_topk.cuh
 * 2:
 *   https://github.com/flashinfer-ai/flashinfer/blob/c2b4db2b1a84448d802f0e6ac445243312bd6a4c/include/flashinfer/topk.cuh
 * DarkSharpness never took a detailed look at these 2 implementation, but his claude code did.
 * So we add credit to the reference implementations.
 */
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/deepseek_v4/topk_impl.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <bit>
#include <climits>
#include <cstdint>
#include <iterator>
#include <mutex>
#include <type_traits>
#include <utility>

namespace sglang {

namespace impl = device::topk;
using impl::TopKProblem;

enum class TopKMode {
  INDICES,      ///< raw selected indices into `out`; `page_table` unused
  PAGE_TABLE,   ///< page-table-transformed indices into `out`
  DUAL_OUTPUT,  ///< page-table-transformed indices into `out` and raw indices into `raw_indices`
  KPOOL,
};

using Register2 = impl::TopKRegister<2>;  // <= 8192, register-resident, 1 read
using Register4 = impl::TopKRegister<4>;  // <= 16384, register-resident, 1 read
using Streaming = impl::TopKStreaming;

constexpr uint32_t kBlockSize = impl::TopKConfig::kBlockSize;
constexpr uint32_t kOccupancy = impl::TopKConfig::kOccupancy;
constexpr uint32_t kMaxTopK = impl::TopKConfig::kMaxTopK;
constexpr uint32_t kReg2MaxSeqLen = Register2::kMaxSeqLen;  // 8192
constexpr uint32_t kReg4MaxSeqLen = Register4::kMaxSeqLen;  // 16384

#ifdef USE_ROCM
// HIP reads the second __launch_bounds__ argument as waves per SIMD, CUDA as
// blocks per SM, so kOccupancy asks ROCm for 2 waves/SIMD -- below the 4 a
// 1024-thread block already forces. Do NOT translate kOccupancy into this:
// "kOccupancy blocks per CU" is 8 waves/SIMD, which caps the allocator at
// 512/8 = 64 VGPRs and spills, and a second resident block is unreachable with
// a grid of batch_size. wave64 is a literal because __AMDGCN_WAVEFRONT_SIZE__
// is gone in ROCm 7 and warpSize is not constexpr.
inline constexpr uint32_t kSimdsPerCu = 4;
inline constexpr uint32_t kWavefrontSize = 64;  // CDNA
inline constexpr uint32_t kWavesPerBlock = kBlockSize / kWavefrontSize;
inline constexpr uint32_t kMinWavesPerSimd = kWavesPerBlock / kSimdsPerCu;
static_assert(kMinWavesPerSimd > 0, "kBlockSize must cover at least one wave per SIMD");
#define TOPK_KERNEL __global__ __launch_bounds__(kBlockSize, kMinWavesPerSimd)
#else
// topk_small_batch_cluster_kernel shadows kOccupancy with its own template
// parameter and CLUSTER_TOPK_KERNEL relies on that, so leave the CUDA spelling.
#define TOPK_KERNEL __global__ __launch_bounds__(kBlockSize, kOccupancy)
#endif
// The sampled kernel asks for one block per SM where that is all an SM holds: no residency lost, and its
// 8-deep collect gets up to 64 registers.
#if defined(USE_ROCM)
#define SAMPLED_TOPK_KERNEL TOPK_KERNEL
#else
#define SAMPLED_TOPK_KERNEL __global__ __launch_bounds__(kBlockSize, SGL_TOPK_ONE_CTA_PER_SM ? 1 : kOccupancy)
#endif

/// Metadata tensor rows (each 8 B / 2 int32). Row 0 is the global plan result;
/// rows 1..N are the (batch_id, seq_len) of items routed to the cluster pool.
struct alignas(8) GlobalMetadata {
  uint32_t cluster_threshold;
  uint32_t num_cluster_items;  // N = number of items routed to the cluster pool
};
struct alignas(8) PlanItem {
  uint32_t batch_id;
  uint32_t seq_len;
};
static_assert(sizeof(GlobalMetadata) == 2 * sizeof(int32_t) && sizeof(PlanItem) == sizeof(GlobalMetadata));

struct PageTransform {
  const int32_t* __restrict__ page_table;
  uint32_t page_bits;
  int32_t* __restrict__ raw_out;  // the row's raw output, written in DUAL_OUTPUT only
  int32_t offset = 0;
  uint32_t pool_bits = 0;
  uint32_t tail_count = 0;
  uint32_t out_cols = 0;

  SGL_DEVICE int32_t page_to_indices(uint32_t i) const {
    const uint32_t mask = (1u << page_bits) - 1u;
    return (page_table[i >> page_bits] << page_bits) | (i & mask);
  }
  SGL_DEVICE int32_t kpool_token(uint32_t i) const {
    return page_table != nullptr ? page_to_indices(i) : static_cast<int32_t>(i) + offset;
  }
};

struct TopKPagedParams {
  const impl::topk_score_t* __restrict__ scores;
  const int32_t* __restrict__ seq_lens;
  const int32_t* __restrict__ page_table;
  int32_t* __restrict__ page_indices;
  int32_t* __restrict__ raw_indices;      // DUAL_OUTPUT only, nullptr otherwise
  const PlanItem* __restrict__ metadata;  // [0]=GlobalMetadata, [1+i]=PlanItem
  int64_t score_stride;
  int64_t page_table_stride;
  uint32_t topk;
  uint32_t page_bits;
  uint32_t static_cluster_floor;  // only used in small batch variant
  uint32_t batch_size;
  int64_t out_stride;
  const int32_t* __restrict__ token_seq_lens;
  const int32_t* __restrict__ out_offsets;
  uint32_t pool_bits;
  uint32_t out_cols;

  SGL_DEVICE const GlobalMetadata& global() const {
    return *reinterpret_cast<const GlobalMetadata*>(metadata);
  }
  SGL_DEVICE uint32_t cluster_threshold() const {
    return global().cluster_threshold;
  }
  SGL_DEVICE const PlanItem& item(uint32_t i) const {
    return metadata[1 + i];
  }
  SGL_DEVICE int32_t* get_output_ptr(uint32_t batch_id) const {
    return page_indices + batch_id * out_stride;
  }
  template <TopKMode kMode>
  SGL_DEVICE PageTransform get_transform(uint32_t batch_id) const {
    auto transform = PageTransform{
        page_table == nullptr ? nullptr : page_table + batch_id * page_table_stride,
        page_bits,
        raw_indices == nullptr ? nullptr : raw_indices + batch_id * static_cast<int64_t>(topk)};
    if constexpr (kMode == TopKMode::KPOOL) {
      const uint32_t pool_mask = (1u << pool_bits) - 1u;
      transform.offset = out_offsets == nullptr ? 0 : out_offsets[batch_id];
      transform.pool_bits = pool_bits;
      transform.tail_count =
          token_seq_lens == nullptr ? 0u : static_cast<uint32_t>(token_seq_lens[batch_id]) & pool_mask;
      transform.out_cols = out_cols;
    }
    return transform;
  }
  SGL_DEVICE TopKProblem problem(uint32_t batch_id, uint32_t seq_len) const {
    return TopKProblem{
        .in = scores + batch_id * score_stride,
        .out = page_indices + batch_id * out_stride,
        .topk = topk,
        .seq_len = seq_len,
    };
  }
  SGL_DEVICE TopKProblem problem(uint32_t batch_id) const {
    return this->problem(batch_id, static_cast<uint32_t>(seq_lens[batch_id]));
  }
};

struct TopKRaggedParams {
  impl::topk_score_t* __restrict__ scores;  // NOTE: may write
  const int32_t* __restrict__ seq_lens;
  const int32_t* __restrict__ row_starts;
  const int32_t* __restrict__ out_offsets;
  int32_t* __restrict__ topk_indices;
  int64_t score_stride;
  uint32_t topk;
};

template <typename F>
SGL_DEVICE void for_each_item(uint32_t topk, const F& f) {
  static_assert(kMaxTopK % kBlockSize == 0);
  constexpr uint32_t kNumElems = kMaxTopK / kBlockSize;
#pragma unroll
  for (uint32_t i = 0; i < kNumElems; ++i) {
    if (const auto tx = i * kBlockSize + threadIdx.x; tx < topk) {
      __builtin_assume(tx < kMaxTopK);
      f(tx, i);
    }
  }
}

template <typename F>
SGL_DEVICE void
kpool_expand(uint32_t num_pools, uint32_t topk, int32_t* out, const PageTransform& t, const F& selected) {
  const auto pool_bits = t.pool_bits;
  const uint32_t pool_mask = (1u << pool_bits) - 1u;
  const uint32_t history = min(num_pools, topk) << pool_bits;
  const uint32_t tail_end = history + t.tail_count;
  const uint32_t tail_base = num_pools << pool_bits;
  for (uint32_t col = threadIdx.x; col < t.out_cols; col += kBlockSize) {
    int32_t value = -1;
    if (col < history) {
      const int32_t pool_id = selected(col >> pool_bits);
      if (pool_id >= 0) value = t.kpool_token((static_cast<uint32_t>(pool_id) << pool_bits) | (col & pool_mask));
    } else if (col < tail_end) {
      value = t.kpool_token(tail_base + (col - history));
    }
    out[col] = value;
  }
}

template <bool kPDL, TopKMode kMode>
SGL_DEVICE void trivial_transform(const TopKProblem& problem, const PageTransform& transform) {
  device::PDLWaitPrimary<kPDL>();
  device::PDLTriggerSecondary<kPDL>();
  if constexpr (kMode == TopKMode::KPOOL) {
    return kpool_expand(
        problem.seq_len, problem.topk, problem.out, transform, [](uint32_t r) { return static_cast<int32_t>(r); });
  }
  for_each_item(problem.topk, [&](uint32_t tx, uint32_t) {
    if constexpr (kMode == TopKMode::INDICES) {
      problem.out[tx] = tx < problem.seq_len ? static_cast<int32_t>(tx) : -1;
    } else {
      problem.out[tx] = tx < problem.seq_len ? transform.page_to_indices(tx) : -1;
      if constexpr (kMode == TopKMode::DUAL_OUTPUT) {
        transform.raw_out[tx] = tx < problem.seq_len ? static_cast<int32_t>(tx) : -1;
      }
    }
  });
}

template <TopKMode kMode>
SGL_DEVICE void paged_transform(const TopKProblem& problem, int32_t* out, const PageTransform& transform) {
  static_assert(kMode != TopKMode::INDICES, "paged_transform requires page-table output");
  static_assert(kMaxTopK % kBlockSize == 0);
  if constexpr (kMode == TopKMode::KPOOL) {
    const auto staged = problem.out;
    return kpool_expand(problem.seq_len, problem.topk, out, transform, [staged](uint32_t r) { return staged[r]; });
  }
  constexpr uint32_t kNumElems = kMaxTopK / kBlockSize;
  int32_t indices[kNumElems];
  for_each_item(problem.topk, [&](uint32_t tx, uint32_t i) {
    // load into register at once
    indices[i] = problem.out[tx];
  });
  for_each_item(problem.topk, [&](uint32_t tx, uint32_t i) {
    // safe write to output
    out[tx] = indices[i] >= 0 ? transform.page_to_indices(indices[i]) : -1;
    if constexpr (kMode == TopKMode::DUAL_OUTPUT) transform.raw_out[tx] = indices[i];
  });
}

using RaggedSmem = impl::MaxSmem<Register2::Smem, Register4::Smem, Streaming::Smem>;

/**
 * \brief Non-trivial (`seq_len > topk`) selection of the ragged window
 * `score[row_start : row_start + seq_len]`: writes each selected column plus
 * `offset` into `out`. The head mask is explained at `topk_ragged_kernel`.
 */
template <bool kPDL>
SGL_DEVICE void ragged_window_topk(
    impl::topk_score_t* score,
    const uint32_t row_start,
    const uint32_t seq_len,
    const uint32_t topk,
    int32_t* out,
    const int32_t offset,
    RaggedSmem* smem) {
  constexpr uint32_t kVecSize = impl::TopKStreaming::kVecSize;
  const auto rem = row_start % kVecSize;
  if (rem != 0) {
    // The mask has to land after the indexer has retired
    // Otherwise it may be accidentally overwritten by DG upstream
    device::PDLWaitPrimary<kPDL>();
    static_assert(kVecSize <= kBlockSize, "not enough threads ");
    if (const auto tx = threadIdx.x; tx < rem) {
      score[row_start - rem + tx] = impl::topk_to_score(impl::padding_value());
    }
  }
  using device::topk::broadcast;
  const auto problem = TopKProblem{
      .in = score + (row_start - rem),
      .out = out,
      .topk = topk,
      .seq_len = seq_len + rem,
      .bias = broadcast(offset - static_cast<int32_t>(rem)),
      .input_start = broadcast(rem),
  };
  if (problem.seq_len <= Register2::kMaxSeqLen) {
    Register2::forward<kPDL>(problem, smem);
  } else if (problem.seq_len <= Register4::kMaxSeqLen) {
    Register4::forward<kPDL>(problem, smem);
  } else {
    Streaming::forward<kPDL>(problem, smem);
  }
}

/**
 * \brief Ragged (prefill) top-k: select inside a per-row window, emit indices
 * rebased onto the flattened KV.
 *
 * Row `b` selects the top-k of `scores[b][ks : ks + seq_lens[b]]` (`ks =
 * row_starts[b]`) and writes `selected_position + out_offsets[b]`, `-1` padded.
 * No page table and no plan: the DeepGEMM contiguous-KV indexer emits columns
 * that are already absolute positions in the batch's flattened KV, so an add is
 * the whole transform. One block per row -- prefill has thousands of rows, so
 * the cluster path (which exists to split ONE row across blocks) is never worth
 * it here.
 *
 * The window start is an arbitrary token offset, so the 16-byte vectorized load
 * needs the row pointer rounded down to a 4-float boundary. The <= 3 elements
 * that pulls in are columns of a preceding request -- real finite scores that
 * would otherwise win the selection -- so they are masked in place first. That
 * write races with nothing and needs no barrier of its own:
 *   - one block owns the row, and a column of row `b` is read by no other row;
 *   - the score buffer is dead once the top-k has run;
 *   - every forward() below opens with its smem init and a `__syncthreads()`
 *     before it reads any score. That barrier both publishes the mask to
 *     whichever thread loads the head vector and keeps the compiler from
 *     hoisting those loads above the store -- store and loads reach the same row
 *     through two `__restrict__` pointers, which otherwise licenses exactly that
 *     reordering.
 * It must however land after the PDL wait, or the indexer overwrites it.
 */
template <bool kPDL>
TOPK_KERNEL void topk_ragged_kernel(const __grid_constant__ TopKRaggedParams params) {
  device::enable_smem_spilling();
  const auto bx = blockIdx.x;
  // issue all metadata prefetch ahead of time
  const auto seq_len = static_cast<uint32_t>(params.seq_lens[bx]);
  const auto offset = params.out_offsets[bx];
  const auto row_start = params.row_starts == nullptr ? 0u : params.row_starts[bx];
  const auto topk = params.topk;
  const auto out = params.topk_indices + bx * static_cast<int64_t>(topk);

  if (seq_len <= topk) {
    device::PDLWaitPrimary<kPDL>();
    for_each_item(topk, [&](uint32_t tx, uint32_t) {
      out[tx] = tx < seq_len ? static_cast<int32_t>(tx) + offset : -1;  // note: need offset
    });
    return;
  }

  __shared__ RaggedSmem smem;
  const auto score = params.scores + bx * params.score_stride;
  ragged_window_topk<kPDL>(score, row_start, seq_len, topk, out, offset, &smem);
  // PDL trigger secondary at the end the block typically has no use, so ignore it
}

struct TopKRaggedKpoolParams {
  impl::topk_score_t* __restrict__ scores;
  const int32_t* __restrict__ pool_lens;
  const int32_t* __restrict__ row_starts;
  const int32_t* __restrict__ token_seq_lens;
  const int32_t* __restrict__ page_table;
  const int32_t* __restrict__ page_table_row_index;
  const int32_t* __restrict__ out_offsets;
  int32_t* __restrict__ out;
  int64_t score_stride;
  int64_t page_table_stride;
  int64_t out_stride;
  uint32_t topk;
  uint32_t page_bits;
  uint32_t pool_bits;
  uint32_t out_cols;

  SGL_DEVICE PageTransform get_transform(uint32_t bx) const {
    const auto table_row = page_table_row_index == nullptr ? bx : static_cast<uint32_t>(page_table_row_index[bx]);
    const uint32_t pool_mask = (1u << pool_bits) - 1u;
    auto transform = PageTransform{
        page_table == nullptr ? nullptr : page_table + static_cast<int64_t>(table_row) * page_table_stride,
        page_bits,
        nullptr};
    transform.offset = out_offsets == nullptr ? 0 : out_offsets[bx];
    transform.pool_bits = pool_bits;
    transform.tail_count = token_seq_lens == nullptr ? 0u : static_cast<uint32_t>(token_seq_lens[bx]) & pool_mask;
    transform.out_cols = out_cols;
    return transform;
  }
};

// Writes `score` in place: the <= 3 columns ahead of an unaligned window are masked, as in topk_ragged_kernel.
template <bool kPDL, TopKMode kMode>
SGL_DEVICE void ragged_select_transform(
    impl::topk_score_t* score,
    const uint32_t row_start,
    const uint32_t seq_len,
    const uint32_t topk,
    int32_t* out,
    const PageTransform& transform,
    int32_t* s_topk_indices,
    RaggedSmem* smem) {
  constexpr uint32_t kVecSize = impl::TopKStreaming::kVecSize;
  auto problem = TopKProblem{
      .in = score + row_start,
      .out = out,
      .topk = topk,
      .seq_len = seq_len,
  };
  if (seq_len <= topk) {
    return trivial_transform<kPDL, kMode>(problem, transform);
  }

  const auto rem = row_start % kVecSize;
  if (rem != 0) {
    // The mask has to land after the indexer has retired
    // Otherwise it may be accidentally overwritten by DG upstream
    device::PDLWaitPrimary<kPDL>();
    static_assert(kVecSize <= kBlockSize, "not enough threads ");
    if (const auto tx = threadIdx.x; tx < rem) {
      score[row_start - rem + tx] = impl::topk_to_score(impl::padding_value());
    }
  }
  using device::topk::broadcast;
  problem.in -= rem;
  problem.out = s_topk_indices;  // write into stage buffer in smem first
  problem.seq_len = seq_len + rem;
  problem.bias = broadcast(-static_cast<int32_t>(rem));
  problem.input_start = broadcast(rem);

  if (problem.seq_len <= Register2::kMaxSeqLen) {
    Register2::forward<kPDL>(problem, smem);
  } else if (problem.seq_len <= Register4::kMaxSeqLen) {
    Register4::forward<kPDL>(problem, smem);
  } else {
    Streaming::forward<kPDL>(problem, smem);
  }
  device::PDLTriggerSecondary<kPDL>();
  __syncthreads();
  problem.seq_len = seq_len;
  paged_transform<kMode>(problem, out, transform);
}

template <bool kPDL>
TOPK_KERNEL void topk_ragged_kpool_kernel(const __grid_constant__ TopKRaggedKpoolParams params) {
  device::enable_smem_spilling();
  __shared__ RaggedSmem smem;
  __shared__ int32_t s_topk_indices[kMaxTopK];
  const auto bx = blockIdx.x;
  ragged_select_transform<kPDL, TopKMode::KPOOL>(
      params.scores + bx * params.score_stride,
      params.row_starts == nullptr ? 0u : static_cast<uint32_t>(params.row_starts[bx]),
      static_cast<uint32_t>(params.pool_lens[bx]),
      params.topk,
      params.out + bx * params.out_stride,
      params.get_transform(bx),
      s_topk_indices,
      &smem);
}

/// Candidates for a distributed top-k merge (DSA decode context parallel): the
/// row's top-k as (fp32 score bits, global position) int32 pairs, where local
/// position l on rank `cand_rank` is global position `l * cand_world + cand_rank`.
/// With `cand_page_bits` b > 0, pages of 2^b tokens interleave across ranks instead.
struct TopKCandidatesParams {
  impl::topk_score_t* __restrict__ scores;  // NOTE: may write, as for the ragged layout
  const int32_t* __restrict__ seq_lens;
  const int32_t* __restrict__ row_starts;  // null => every window starts at 0
  int32_t* __restrict__ candidates;        // [rows, topk, 2]
  int64_t score_stride;
  uint32_t topk;
  int32_t cand_world;
  int32_t cand_rank;
  uint32_t static_cluster_floor;  // cluster variant only: longer rows split across a cluster
  int32_t cand_page_bits;
  int32_t* overflow_rows;  // nullable: rows the cluster (tie buffer) or sampled variant redoes
  // Push variant only (DSA DCP decode merge, dsa/dcp_topk_merge.cuh): the row's
  // entries go straight to its candidate block on every rank, not to `candidates`.
  uint64_t* push_mc = nullptr;                 // multicast address of the merge buffer
  const int64_t* push_counters = nullptr;      // [push_max_rows] merge calls per row slot
  int64_t push_slot = 0;                       // entries per row slot
  int32_t push_max_rows = 0;
  uint32_t sampled_min_len = 0;  // sampled variant only: rows up to this length stay on the exact path
  const int32_t* row_map = nullptr;  // kLpt: [1 + rows] {rows built for, the row each block runs} (lpt_row_map_kernel)
  int64_t* lpt_trace = nullptr;      // bench only, kTrace: [rows, 16] per block, see topk_candidates_sampled_kernel
  // Push, owner mode (kOwner): [cand_world] each rank's merge buffer; row r goes only to rank r % cand_world, and
  // this rank's own block of every row is also kept in its own buffer for the merge's output step.
  const int64_t* push_peers = nullptr;

  SGL_DEVICE int32_t global_position(int32_t local) const {
    const auto b = cand_page_bits;
    return (((local >> b) * cand_world + cand_rank) << b) | (local & ((1 << b) - 1));
  }
};

/// Where a candidate goes: the [rows, topk, 2] tensor, or (kPush) this rank's
/// candidate block of the row in every rank's merge buffer, as the merge's
/// tagged 64-bit entry (score bits << 32 | 24-bit position << 8 | call tag).
/// kOwner: only into the block in the row owner's buffer (rank bx % cand_world), plus a copy in this rank's own.
template <bool kPush, bool kOwner = false>
struct CandidateSink {
  int2* out;
  uint64_t* push;
  uint64_t tag;
  uint64_t* mine = nullptr;  // kOwner, row owned by another rank: this rank's own copy

  SGL_DEVICE static CandidateSink make(const TopKCandidatesParams& params, const uint32_t bx) {
    if constexpr (kPush) {
      // the merge kernel of the previous call has finished with this row slot
      const int64_t c = params.push_counters[bx];
      const int64_t row_slot = (c & 1) * params.push_max_rows + bx;
      const int64_t off = row_slot * params.push_slot + static_cast<int64_t>(params.cand_rank) * params.topk;
      const auto tag = static_cast<uint64_t>(c % 255) + 1;
      if constexpr (kOwner) {
        const auto owner = static_cast<int32_t>(bx % static_cast<uint32_t>(params.cand_world));
        auto* own = reinterpret_cast<uint64_t*>(params.push_peers[params.cand_rank]) + off;
        if (owner == params.cand_rank) return {nullptr, own, tag, nullptr};
        return {nullptr, reinterpret_cast<uint64_t*>(params.push_peers[owner]) + off, tag, own};
      } else {
        return {nullptr, params.push_mc + off, tag};
      }
    } else {
      return {reinterpret_cast<int2*>(params.candidates) + bx * static_cast<int64_t>(params.topk), nullptr, 0};
    }
  }

  SGL_DEVICE void put(uint32_t slot, int32_t score_bits, int32_t pos) const {
    if constexpr (kPush) {
      const uint64_t p = pos >= 0 ? static_cast<uint32_t>(pos) : 0xFFFFFFu;
      const uint64_t e = (static_cast<uint64_t>(static_cast<uint32_t>(score_bits)) << 32) | (p << 8) | tag;
      if constexpr (kOwner) {
        asm volatile("st.relaxed.sys.global.b64 [%0], %1;" ::"l"(push + slot), "l"(e) : "memory");
        if (mine != nullptr) mine[slot] = e;
      } else {
#if SGL_ARCH_HOPPER_OR_GREATER
        asm volatile("multimem.st.relaxed.sys.global.b64 [%0], %1;" ::"l"(push + slot), "l"(e) : "memory");
#else
        __trap();
#endif
      }
    } else {
      out[slot] = make_int2(score_bits, pos);
    }
  }
};

/**
 * \brief Ragged top-k emitting merge candidates (see TopKCandidatesParams).
 * \tparam kPDL whether to use PDL to synchronize with the indexer kernel
 *
 * The selection is `topk_ragged_kernel`'s (same window handling and tie order),
 * staged in shared memory; the epilogue then reads each selected score and
 * writes (score bits, global position), `(0, -1)` padded.
 */
template <bool kPDL, bool kPush = false, bool kOwner = false>
SGL_DEVICE void
candidates_one_block(const TopKCandidatesParams& params, const uint32_t bx, RaggedSmem* smem, int32_t* s_topk_indices) {
  const auto seq_len = static_cast<uint32_t>(params.seq_lens[bx]);
  const auto row_start = params.row_starts == nullptr ? 0u : params.row_starts[bx];
  const auto topk = params.topk;
  const auto score = params.scores + bx * params.score_stride;
  const auto emit = [&](const CandidateSink<kPush, kOwner>& sink, uint32_t tx, int32_t idx) {
    sink.put(tx, idx >= 0 ? __float_as_int(impl::topk_load_score(score, row_start + idx)) : 0, idx >= 0 ? params.global_position(idx) : -1);
  };

  if (seq_len <= topk) {
    device::PDLWaitPrimary<kPDL>();
    device::PDLTriggerSecondary<kPDL>();
    const auto sink = CandidateSink<kPush, kOwner>::make(params, bx);
    for_each_item(topk, [&](uint32_t tx, uint32_t) { emit(sink, tx, tx < seq_len ? static_cast<int32_t>(tx) : -1); });
    return;
  }

  ragged_window_topk<kPDL>(score, row_start, seq_len, topk, s_topk_indices, 0, smem);
  device::PDLTriggerSecondary<kPDL>();
  __syncthreads();
  const auto sink = CandidateSink<kPush, kOwner>::make(params, bx);
  for_each_item(topk, [&](uint32_t tx, uint32_t) { emit(sink, tx, s_topk_indices[tx]); });
}

template <bool kPDL, bool kPush = false, bool kOwner = false>
TOPK_KERNEL void topk_candidates_kernel(const __grid_constant__ TopKCandidatesParams params) {
  device::enable_smem_spilling();
  __shared__ RaggedSmem smem;
  __shared__ int32_t s_topk_indices[kMaxTopK];
  candidates_one_block<kPDL, kPush, kOwner>(params, blockIdx.x, &smem, s_topk_indices);
}

#if !defined(USE_ROCM)
using Sampled = impl::TopKSampled;

union SampledCandidatesSmem {
  struct {
    RaggedSmem ragged;
    int32_t staged[kMaxTopK];
  } exact;  // rows the sampled path does not take, or misses
  Sampled::Smem sampled;
};
static_assert(sizeof(SampledCandidatesSmem) <= 48 * 1024, "static shared memory limit");

/// `candidates_one_block`, except that rows longer than `sampled_min_len` and past the
/// register paths take the sampled single pass (impl::TopKSampled), falling back to the
/// exact path when it misses, counted in `overflow_rows`. Same selected set; slot order differs.
/// kStamp (bench only): stamps[0..6] as Sampled::forward, stamps[7] after the staged slots are emitted.
template <bool kPDL, bool kPush, bool kStamp = false, bool kOwner = false>
SGL_DEVICE void candidates_sampled_one_block(
    const TopKCandidatesParams& params, const uint32_t bx, SampledCandidatesSmem* smem, uint64_t* stamps = nullptr) {
  constexpr uint32_t kVecSize = impl::TopKStreaming::kVecSize;
  const auto seq_len = static_cast<uint32_t>(params.seq_lens[bx]);
  const auto row_start = params.row_starts == nullptr ? 0u : static_cast<uint32_t>(params.row_starts[bx]);
  const auto rem = row_start % kVecSize;
  const auto topk = params.topk;
  if (seq_len <= topk || seq_len + rem <= Register4::kMaxSeqLen || seq_len <= params.sampled_min_len) {
    return candidates_one_block<kPDL, kPush, kOwner>(params, bx, &smem->exact.ragged, smem->exact.staged);
  }

  // the sink reads the merge's row counter, and the head mask must land after the indexer
  device::PDLWaitPrimary<kPDL>();
  const auto score = params.scores + bx * params.score_stride;
  if (threadIdx.x < rem) score[row_start - rem + threadIdx.x] = impl::topk_to_score(impl::padding_value());
  const auto sink = CandidateSink<kPush, kOwner>::make(params, bx);
  const auto problem = TopKProblem{
      .in = score + (row_start - rem),
      .out = nullptr,
      .topk = topk,
      .seq_len = seq_len + rem,
      .bias = -static_cast<int32_t>(rem),
      .input_start = rem,
  };
  uint32_t first_staged = 0;
  const auto emit_above = [&](uint32_t slot, float val, uint32_t idx) {
    sink.put(slot, __float_as_int(val), params.global_position(static_cast<int32_t>(idx - rem)));
  };
  if (Sampled::template forward<kPDL, decltype(emit_above), kStamp>(
          problem, &smem->sampled, emit_above, first_staged, stamps)) {
#if SGL_TOPK_SAMPLED_LATE_TRIGGER
    device::PDLTriggerSecondary<kPDL>();  // selection done (late trigger: where candidates_one_block triggers)
#endif
    __syncthreads();
    for (uint32_t slot = first_staged + threadIdx.x; slot < topk; slot += kBlockSize) {
      const auto idx = smem->sampled.staged[slot];
      sink.put(slot, __float_as_int(impl::topk_load_score(score, row_start + idx)), params.global_position(idx));
    }
    if constexpr (kStamp) {
      __syncthreads();
      Sampled::stamp<kStamp>(stamps, 7);
    }
    return;
  }
  if (threadIdx.x == 0 && params.overflow_rows != nullptr) atomicAdd(params.overflow_rows, 1);
  __syncthreads();  // every thread has read n_ge before the exact path reuses the storage
  candidates_one_block<kPDL, kPush, kOwner>(params, bx, &smem->exact.ragged, smem->exact.staged);
}

/// LPT row map, once per decode step (lpt_row_map_kernel, one block): row_map[0] = rows, the count it was built
/// for, and row_map[1 + r] = the r-th longest row (ties by row index), from seq_lens alone. rows <= kBlockSize.
/// Every DSA layer's candidates top-k of the step reads it.
__global__ __launch_bounds__(kBlockSize, 1) void lpt_row_map_kernel(
    const int32_t* __restrict__ seq_lens, int32_t* __restrict__ row_map, const uint32_t rows) {
  __shared__ uint32_t len[kBlockSize];
  const auto tx = threadIdx.x;
  const auto mine = tx < rows ? static_cast<uint32_t>(seq_lens[tx]) : 0u;
  len[tx] = mine;
  __syncthreads();
  if (tx < rows) {
    uint32_t rank = 0;
#pragma unroll 4
    for (uint32_t j = 0; j < rows; ++j) {  // every lane reads the same len[j]: a broadcast
      const auto l = len[j];
      rank += (l > mine || (l == mine && j < tx)) ? 1u : 0u;
    }
    row_map[1 + rank] = static_cast<int32_t>(tx);
  }
  if (tx == 0) row_map[0] = static_cast<int32_t>(rows);
}

/// LPT order (kLpt): block b runs row params.row_map[1 + b], so on a two-wave launch (one 1024-thread
/// block per SM) the longest rows start first and the second wave holds the shortest. The map is read
/// after the PDL wait, so it may come from any earlier kernel of the stream, the one just before
/// included. A map built for another row count (row_map[0] != rows), or an entry out of range, falls
/// back to block b running row b: a map that is late or foreign costs the order, never the result.
/// kTrace (bench only, with kLpt): thread 0 writes {start, row read, the sampled row's 8 phase stamps (0 when the
/// row takes another path), end, row} into params.lpt_trace [rows, 16];
/// the production launch uses kTrace = false and carries no timestamp code.
template <bool kPDL, bool kPush, bool kLpt = false, bool kTrace = false, bool kOwner = false>
SAMPLED_TOPK_KERNEL void topk_candidates_sampled_kernel(const __grid_constant__ TopKCandidatesParams params) {
  device::enable_smem_spilling();
  __shared__ SampledCandidatesSmem smem;
  static_assert(kLpt || !kTrace);
  if constexpr (kLpt) {
    uint64_t t0 = 0, t1 = 0;
    uint64_t stamps[8] = {};  // kTrace: the phase boundaries of a sampled row (thread 0)
    if constexpr (kTrace) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    device::PDLWaitPrimary<kPDL>();  // the map's producer is done (candidates_sampled_one_block waits again: a no-op)
    const auto rows = gridDim.x;
    const auto built_for = static_cast<uint32_t>(params.row_map[0]);
    const auto mapped = static_cast<uint32_t>(params.row_map[1 + blockIdx.x]);
    const auto row = built_for == rows && mapped < rows ? mapped : blockIdx.x;
    if constexpr (kTrace) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    candidates_sampled_one_block<kPDL, kPush, kTrace, kOwner>(params, row, &smem, stamps);
    if constexpr (kTrace) {
      __syncthreads();
      if (threadIdx.x == 0) {
        uint64_t t2;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t2));
        auto* r = params.lpt_trace + 16 * static_cast<int64_t>(blockIdx.x);
        r[0] = static_cast<int64_t>(t0);
        r[1] = static_cast<int64_t>(t1);
#pragma unroll
        for (int k = 0; k < 8; ++k) r[2 + k] = static_cast<int64_t>(stamps[k]);
        r[10] = static_cast<int64_t>(t2);
        r[11] = row;
      }
    }
  } else {
    candidates_sampled_one_block<kPDL, kPush, false, kOwner>(params, blockIdx.x, &smem);
  }
}
#endif  // !USE_ROCM

// Packed DSA extend layout.

/**
 * \brief Parameters of the packed (DSA extend) layout.
 *
 * Same addressing as the ragged layout -- every row's window lives inside one
 * batch-global score buffer starting at `row_starts[i]` -- but the selected
 * columns are mapped through a page table before they are written out. Prefill
 * expands one request into many query-token rows, so several score rows share a
 * page-table row; `row_to_batch[i]` says which one.
 */
struct TopKPackedParams {
  // NOTE: may write. The head of the window is masked in place, see the kernel.
  impl::topk_score_t* __restrict__ scores;
  const int32_t* __restrict__ seq_lens;      // per-row window length
  const int32_t* __restrict__ row_starts;    // per-row score column offset
  const int32_t* __restrict__ row_to_batch;  // per-row page-table row; null => identity
  const int32_t* __restrict__ page_table;
  int32_t* __restrict__ page_indices;
  int64_t score_stride;
  int64_t page_table_stride;
  uint32_t topk;
  uint32_t page_bits;

  SGL_DEVICE PageTransform get_transform(uint32_t bx) const {
    const auto table_row = row_to_batch == nullptr ? bx : static_cast<uint32_t>(row_to_batch[bx]);
    return {page_table + static_cast<int64_t>(table_row) * page_table_stride, page_bits, nullptr};
  }
};

/**
 * \brief Top-k over packed rows, emitting page-table indices.
 * \tparam kPDL whether to use PDL to synchronize with the indexer kernel
 *
 * Dispatch mirrors `topk_ragged_kernel`: both are prefill kernels, so the level
 * is picked per row at runtime and only the register and streaming
 * implementations are instantiated (no plan, no cluster path).
 */
template <bool kPDL>
TOPK_KERNEL void topk_packed_kernel(const __grid_constant__ TopKPackedParams params) {
  device::enable_smem_spilling();
  __shared__ RaggedSmem smem;
  __shared__ int32_t s_topk_indices[kMaxTopK];
  const auto bx = blockIdx.x;
  ragged_select_transform<kPDL, TopKMode::PAGE_TABLE>(
      params.scores + bx * params.score_stride,
      static_cast<uint32_t>(params.row_starts[bx]),
      static_cast<uint32_t>(params.seq_lens[bx]),
      params.topk,
      params.page_indices + bx * static_cast<int64_t>(params.topk),
      params.get_transform(bx),
      s_topk_indices,
      &smem);
}

/**
 * \brief Main kernel for the short items and epilogue of long items.
 * \tparam kPDL whether to use PDL to synchronize with the cluster kernel (if any)
 * \tparam kLevel:
 * - Level 0: max_seq_len <= 8192           -> trivial + register<2>
 * - Level 1: max_seq_len <= 16384          -> trivial + register<4>
 * - Level 2: max_seq_len <= cluster_floor  -> trivial + register<4> + streaming
 * - Level 3: max_seq_len > cluster_floor   -> + epilogue process of cluster path
 */
template <bool kPDL, int kLevel, TopKMode kMode>
TOPK_KERNEL void topk_main_kernel(const __grid_constant__ TopKPagedParams params) {
  device::enable_smem_spilling();
  constexpr bool kNeedStaging = kMode != TopKMode::INDICES;
  constexpr bool kHandleCluster = (kLevel == 3);
  // Only the cluster path consumes the cluster kernel's output, so only it waits
  // on that kernel (kPDLFinal). Every other path waits at most on the indexer
  // (kPDLEarly) and must not be held on an SM slot until the long-running
  // persistent pool retires -- that would serialize the short items behind it.
  constexpr bool kPDLEarly = kPDL && !kHandleCluster;
  constexpr bool kPDLFinal = kPDL && kHandleCluster;
  __shared__ impl::MaxSmem<Register2::Smem, Register4::Smem, Streaming::Smem> smem;
  __shared__ int32_t s_topk_indices[kMaxTopK];

  const auto bx = blockIdx.x;
  auto problem = params.problem(bx);
  if (problem.seq_len <= problem.topk) {
    return trivial_transform<kPDLEarly, kMode>(problem, params.template get_transform<kMode>(bx));
  }
  if constexpr (kNeedStaging) {
    problem.out = s_topk_indices;  // write into stage buffer in smem first
  }

  // non-trivial path: dispatch based on level and seq_len
  if constexpr (kLevel == 0) {
    __builtin_assume(problem.seq_len <= kReg2MaxSeqLen);
    Register2::forward<kPDL>(problem, &smem);
  } else if constexpr (kLevel == 1) {
    __builtin_assume(problem.seq_len <= kReg4MaxSeqLen);
    Register4::forward<kPDL>(problem, &smem);  // max_seq_len <= 16384 guarantees seq <= 16384
  } else {
    const auto cluster_threshold = kHandleCluster ? params.cluster_threshold() : UINT_MAX;
    static_assert(kLevel == 2 || kLevel == 3, "we only support level = 0,1,2,3 now");
    if (problem.seq_len <= kReg4MaxSeqLen) {
      Register4::forward<kPDLEarly>(problem, &smem);
    } else if (problem.seq_len <= cluster_threshold) {
      Streaming::forward<kPDLEarly>(problem, &smem);
    } else [[unlikely]] {
      // Cluster path: the pool already selected into our output row; the only
      // work left is the epilogue, so this is the one path that waits for it.
      if constexpr (kNeedStaging) {
        device::PDLWaitPrimary<kPDLFinal>();
        problem.out = params.get_output_ptr(bx);  // in-place transform
        device::PDLTriggerSecondary<kPDL>();
        if constexpr (kMode == TopKMode::KPOOL) {
          for_each_item(problem.topk, [&](uint32_t tx, uint32_t) { s_topk_indices[tx] = problem.out[tx]; });
          __syncthreads();
          const auto out = problem.out;
          problem.out = s_topk_indices;
          return paged_transform<kMode>(problem, out, params.template get_transform<kMode>(bx));
        }
        return paged_transform<kMode>(problem, problem.out, params.template get_transform<kMode>(bx));
      } else {
        return device::PDLTriggerSecondary<kPDL>();
      }
    }
  }

  device::PDLTriggerSecondary<kPDL>();
  if constexpr (kNeedStaging) {
    __syncthreads();
    paged_transform<kMode>(problem, params.get_output_ptr(bx), params.template get_transform<kMode>(bx));
  }
}

#if SUPPORT_CLUSTER

#ifndef SGL_TOPK_V2_MAX_C8_OCC2
#if SGL_ARCH_BLACKWELL_OR_GREATER
#define SGL_TOPK_V2_MAX_C8_OCC2 33  // NOTE: B200
#else
#define SGL_TOPK_V2_MAX_C8_OCC2 30  // NOTE: H200
#endif
#endif

#ifndef SGL_TOPK_V2_MAX_C16_OCC1
// Non-portable clusters require a positive device probe.
#define SGL_TOPK_V2_MAX_C16_OCC1 0
#endif

constexpr uint32_t kNumPersistentClusters = SGL_TOPK_V2_MAX_C8_OCC2;
constexpr uint32_t kMaxCluster16BatchSize = SGL_TOPK_V2_MAX_C16_OCC1;
constexpr uint32_t kClusterMaxBatch = 512;
#define CLUSTER_TOPK_KERNEL TOPK_KERNEL __cluster_dims__(1, kClusterSize, 1)

/// Persistent cluster kernel for the items the plan routed to the pool; topk_main_kernel handles the rest.
template <bool kPDL, uint32_t kClusterSize>
CLUSTER_TOPK_KERNEL void topk_persistent_cluster_kernel(const __grid_constant__ TopKPagedParams params) {
  device::enable_smem_spilling();
  using ClusterN = impl::TopKCluster<kClusterSize>;
  __shared__ impl::MaxSmem<typename ClusterN::Smem> smem;
  const auto bx = blockIdx.x;
  const auto num_cluster_items = params.global().num_cluster_items;
  device::PDLWaitPrimary<kPDL>();
  if (bx >= params.batch_size) return;
  device::PDLTriggerSecondary<kPDL>();
  auto idx = static_cast<int32_t>(num_cluster_items - 1 - bx);
#pragma unroll 1
  while (idx >= 0) {
    const auto it = params.item(idx);
    const auto problem = params.problem(it.batch_id, it.seq_len);
    ClusterN::template forward<false>(problem, &smem);
    idx -= kNumPersistentClusters;
    if (idx >= 0) __syncthreads();
  }
}

template <bool kPDL, TopKMode kMode, uint32_t kClusterSize, uint32_t kOccupancy>
CLUSTER_TOPK_KERNEL void topk_small_batch_cluster_kernel(const __grid_constant__ TopKPagedParams params) {
  device::enable_smem_spilling();
  constexpr bool kNeedStaging = kMode != TopKMode::INDICES;
  const auto bx = blockIdx.x;
  const auto by = blockIdx.y;
  auto problem = params.problem(bx);
  __shared__ int32_t s_topk_indices[kMaxTopK];
  using ClusterN = impl::TopKCluster<kClusterSize>;
  __shared__ impl::MaxSmem<Register4::Smem, Streaming::Smem, typename ClusterN::Smem> smem;

  // randomly elect one worker rank to avoid workload imbalance
  const auto worker_rank = bx % kClusterSize;
  if (problem.seq_len <= problem.topk) {
    if (by != worker_rank) return;
    return trivial_transform<kPDL, kMode>(problem, params.template get_transform<kMode>(bx));
  }

  if constexpr (kNeedStaging) {
    problem.out = s_topk_indices;  // write into stage buffer in smem first
  }
  // for small batch, we will fuse in the cluster case
  if (problem.seq_len <= kReg4MaxSeqLen) {
    if (by != worker_rank) return;
    Register4::forward<kPDL>(problem, &smem);
  } else if (problem.seq_len <= params.static_cluster_floor) {
    if (by != worker_rank) return;
    Streaming::forward<kPDL>(problem, &smem);
  } else {
    auto cluster = cooperative_groups::this_cluster();
    if constexpr (kNeedStaging) {
      problem.out = cluster.map_shared_rank(s_topk_indices, 0);
    }
    ClusterN::forward<kPDL>(problem, &smem);
    if constexpr (kNeedStaging) {
      device::PDLTriggerSecondary<kPDL>();
      cluster.sync();
      if (by != 0) return;
      problem.out = s_topk_indices;
      return paged_transform<kMode>(problem, params.get_output_ptr(bx), params.template get_transform<kMode>(bx));
    } else {
      return device::PDLTriggerSecondary<kPDL>();
    }
  }

  device::PDLTriggerSecondary<kPDL>();
  if constexpr (kNeedStaging) {
    __syncthreads();
    paged_transform<kMode>(problem, params.get_output_ptr(bx), params.template get_transform<kMode>(bx));
  }
}

// NOTE(nvpohanh): DCP-only. Splits a long local row of the per-rank candidate top-k (input of dcp_topk_merge) over
// a cluster: a DCP decode batch has too few rows to fill the GPU. Keeps the one-block 12-bit selection.
template <uint32_t N>
struct TopKCandidatesCluster : impl::TopKRadixBase<12> {
  using Base = impl::TopKRadixBase<12>;
  static constexpr uint32_t kHistItems = kHistSize / kBlockSize;

  struct Smem : Base::Smem {
    uint32_t base_gt;
    uint32_t base_eq;
    uint32_t warp_gt[kNumWarps];
    uint32_t warp_eq[kNumWarps];
  };

  SGL_DEVICE static void arrive(bool release) {
    if (release) {
      asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    } else {
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    }
  }
  SGL_DEVICE static void wait() {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }

  SGL_DEVICE static uint32_t block_exclusive_sum(uint32_t v, uint32_t* warp_sums, uint32_t& total) {
    const auto lane = threadIdx.x % device::kWarpSize;
    const auto warp_id = threadIdx.x / device::kWarpSize;
    const auto inc = device::warp::inclusive_sum(v, lane);
    if (lane == device::kWarpSize - 1) warp_sums[warp_id] = inc;
    __syncthreads();
#if SGL_TOPK_BLOCK_SIZE != 1024  // pw1
    const auto w = lane < kNumWarps ? warp_sums[lane] : 0u;  // 16 warp sums: total must not read past the array
#else  // pw1
    const auto w = warp_sums[lane];
#endif  // pw1
    const auto before = device::warp::reduce_sum(lane < warp_id ? w : 0u);
    total = device::warp::reduce_sum(w);
    return before + inc - v;
  }

  template <bool kPDL, typename EmitAbove>
  SGL_DEVICE static void
  forward(const TopKProblem& problem, Smem* smem, const EmitAbove& emit_above, uint32_t* first_staged) {
    const auto tx = threadIdx.x;
    const auto rank = blockIdx.y;
    auto cluster = cooperative_groups::this_cluster();
    Smem* const smem_0 = cluster.map_shared_rank(smem, 0);

    init_histogram(smem->histogram, tx);
    if (tx == 0) {
      smem->count_gt = 0;
      smem->count_eq = 0;
    }
    __syncthreads();
    arrive(rank == 0);
    device::PDLWaitPrimary<kPDL>();

    for_each_input<N>(problem.in, problem.seq_len, [&](float val, uint32_t) {
      atomicAdd(&smem->histogram[impl::extract_coarse_bin<kHistBits>(val)], 1);
    });
    __syncthreads();
    wait();
    if (rank != 0) {
#pragma unroll
      for (uint32_t i = 0; i < kHistItems; ++i) {
        const auto bin = tx * kHistItems + i;
        if (const auto n = smem->histogram[bin]; n != 0) atomicAdd(&smem_0->histogram[bin], n);
      }
    }
    arrive(true);
    wait();
    if (rank == 0) {
      find_threshold(problem.topk, problem.seq_len, smem, [&](uint32_t threshold_bin) {
        const auto [v_lo, v_hi] = impl::coarse_bin_bounds<kHistBits>(threshold_bin);
        smem->v_hi = v_hi;
        smem->v_lo = v_lo;
      });
    }
    arrive(rank == 0);
    wait();

    const auto topk = problem.topk;
    const auto v_hi = smem_0->v_hi;
    const auto v_lo = smem_0->v_lo;
    uint32_t n_gt = 0, n_eq = 0;
    for_each_input<N>(problem.in, problem.seq_len, [&](float val, uint32_t) {
      n_gt += val >= v_hi ? 1u : 0u;
      n_eq += (val < v_hi && val >= v_lo) ? 1u : 0u;
    });
    uint32_t total_gt, total_eq;
    auto pos_gt = block_exclusive_sum(n_gt, smem->warp_gt, total_gt);
    auto pos_eq = block_exclusive_sum(n_eq, smem->warp_eq, total_eq);
    if (tx == 0) {
      smem->base_gt = atomicAdd(&smem_0->count_gt, total_gt);
      smem->base_eq = atomicAdd(&smem_0->count_eq, total_eq);
    }
    __syncthreads();
    pos_gt += smem->base_gt;
    pos_eq += smem->base_eq;
    for_each_input<N>(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
      if (val >= v_hi) {
        if (pos_gt < topk) [[likely]]
          emit_above(pos_gt, val, idx);
        ++pos_gt;
      } else if (val >= v_lo) {
        if (pos_eq < kMaxNumTie) [[likely]]
          smem_0->tie_values[pos_eq] = {val, idx};
        ++pos_eq;
      }
    });
    device::PDLTriggerSecondary<kPDL>();
    cluster.sync();
    if (rank != 0) return;

    *first_staged = smem->count_gt;
    if (smem->count_eq > kMaxNumTie) [[unlikely]] {
      refine_ties(problem, smem, v_lo, v_hi, smem->count_eq);
    }
    const auto count_gt = smem->count_gt;
    const auto count_eq = smem->count_eq;
    const auto remain_topk = count_gt < topk ? topk - count_gt : 0;
    const auto tie_count = min(count_eq, kMaxNumTie);
    handle_tie(smem->tie_values, problem, count_gt, tie_count, remain_topk, &smem->tie_handle);
  }
};

template <bool kPDL, uint32_t kClusterSize, bool kPush = false>
__global__ __launch_bounds__(kBlockSize, 1) __cluster_dims__(1, kClusterSize, 1) void topk_dcp_candidates_cluster_kernel(
    const __grid_constant__ TopKCandidatesParams params, const uint32_t cluster_floor) {
  device::enable_smem_spilling();
  using Cluster = TopKCandidatesCluster<kClusterSize>;
  __shared__ impl::MaxSmem<RaggedSmem, typename Cluster::Smem> smem;
  __shared__ int32_t s_topk_indices[kMaxTopK];
  __shared__ uint32_t s_first_staged;

  const auto bx = blockIdx.x;
  const auto seq_len = static_cast<uint32_t>(params.seq_lens[bx]);
  const auto topk = params.topk;
  if (seq_len <= cluster_floor || seq_len <= topk) {
    if (blockIdx.y != bx % kClusterSize) return;
    return candidates_one_block<kPDL, kPush>(params, bx, reinterpret_cast<RaggedSmem*>(&smem), s_topk_indices);
  }

  // the push sink reads the merge's row counter, so wait for the indexer first
  if constexpr (kPush) device::PDLWaitPrimary<kPDL>();
  const auto sink = CandidateSink<kPush>::make(params, bx);
  const auto score = params.scores + bx * params.score_stride;
  const auto world = params.cand_world;
  const auto rank = params.cand_rank;
  const auto problem = TopKProblem{.in = score, .out = s_topk_indices, .topk = topk, .seq_len = seq_len};
  Cluster::template forward<kPDL>(
      problem,
      reinterpret_cast<typename Cluster::Smem*>(&smem),
      [&](uint32_t slot, float val, uint32_t idx) {
        sink.put(slot, __float_as_int(val), static_cast<int32_t>(idx) * world + rank);
      },
      &s_first_staged);
  if (blockIdx.y != 0) return;
  __syncthreads();
  for (uint32_t slot = s_first_staged + threadIdx.x; slot < topk; slot += kBlockSize) {
    const auto idx = s_topk_indices[slot];
    sink.put(slot, idx >= 0 ? __float_as_int(impl::topk_load_score(score, idx)) : 0, idx >= 0 ? idx * world + rank : -1);
  }
}

// --- Plan: choose cluster_threshold from the seq_len distribution -----------
__global__ __launch_bounds__(kBlockSize, 1) void topk_plan_cluster(
    const uint32_t* __restrict__ seq_lens,
    PlanItem* __restrict__ metadata,  // [0]=GlobalMetadata, [1+i]=PlanItem
    const uint32_t batch_size,
    const int32_t static_cluster_threshold) {
  // Candidate (threshold T_j, cap_j) pairs, T strictly increasing. The plan lowers
  // cluster_threshold to T_j while #(items with seq_len > T_j) <= cap_j, so cap_j
  // bounds how many long items go to the persistent pool. The pool runs N items in
  // ceil(N / kNumPersistentClusters) waves; the longer the seq the more waves pay
  // off (streaming a single block over a long item is very slow), so cap_j is the
  // measured cluster-vs-streaming crossover (B200, occ2) and GROWS with T -- a flat
  // cap = pool size only fits the shortest (~98K, one-wave) bucket. (Plan is tunable.)
  struct Pair {
    uint32_t threshold;
    uint32_t max_batch_size;
  };
  constexpr Pair kCandidates[] = {
#if SGL_ARCH_BLACKWELL_OR_GREATER  // tuned on B200
      {32768, 48},
      {131072, 66},
      {163840, 99},
      {196608, 132},
      {262144, 198},
      {393216, 231},
      {524288, 264},
#else  // tuned on H200
      {65536, 30},
      {98304, 45},
      {131072, 60},
      {196608, 80},
      {262144, 112},
      {393216, 128},
#endif
  };
  constexpr uint32_t kNumCandidates = std::size(kCandidates);

  __shared__ uint32_t s_counts[kNumCandidates];
  __shared__ uint32_t s_threshold;
  __shared__ uint32_t s_count;

  const auto tx = threadIdx.x;
  if (tx < kNumCandidates) s_counts[tx] = 0;
  if (tx == 0) s_count = 0;
  __syncthreads();

  if (static_cluster_threshold >= 0) {
    if (tx == 0) s_threshold = static_cluster_threshold;
  } else {
    for (uint32_t i = tx; i < batch_size; i += kBlockSize) {
      const uint32_t seq_len = seq_lens[i];
      uint32_t count = 0;
#pragma unroll
      for (uint32_t j = 0; j < kNumCandidates; ++j) {
        count += (seq_len > kCandidates[j].threshold ? 1 : 0);
      }
      if (count > 0) atomicAdd(&s_counts[count - 1], 1);
    }
    __syncthreads();
    if (tx == 0) {
      uint32_t accum = 0;
      uint32_t chosen = kCandidates[kNumCandidates - 1].threshold;
#pragma unroll
      for (uint32_t i = 0; i < kNumCandidates; ++i) {
        const auto j = kNumCandidates - 1 - i;
        accum += s_counts[j];  // # items with seq_len > kCandidates[j].threshold
        if (accum > kCandidates[j].max_batch_size) break;
        chosen = kCandidates[j].threshold;
      }
      s_threshold = chosen;
    }
  }
  __syncthreads();

  constexpr uint32_t kClusterFloor = 32768;  // a very loose lower bound on threshold
  const auto cluster_threshold = max(s_threshold, kClusterFloor);

  // Compact items with seq_len > threshold into metadata[1..N]: their batch ids
  // are the work list the persistent cluster pool fetches.
  for (uint32_t i = tx; i < batch_size; i += kBlockSize) {
    const uint32_t seq_len = seq_lens[i];
    assert(static_cast<int32_t>(seq_len) >= 0 && "negative seq_len detected");
    if (seq_len > cluster_threshold) {
      const auto pos = atomicAdd(&s_count, 1);
      metadata[1 + pos] = {i, seq_len};
    }
  }
  __syncthreads();
  if (tx == 0) {
    auto* g = reinterpret_cast<GlobalMetadata*>(metadata);
    *g = {.cluster_threshold = cluster_threshold, .num_cluster_items = s_count};
  }
}

/**
 * \brief Candidates (see TopKCandidatesParams) for a few long rows starting at column 0:
 * rows longer than `static_cluster_floor` are split across the cluster, the rest run one block.
 * \tparam kBits the cluster pass's coarse bin width (10 / 11 / 12)
 */
template <bool kPDL, uint32_t kClusterSize, uint32_t kOccupancy, uint32_t kBits = 10>
CLUSTER_TOPK_KERNEL void topk_candidates_cluster_kernel(const __grid_constant__ TopKCandidatesParams params) {
  device::enable_smem_spilling();
  const auto bx = blockIdx.x;
  const auto by = blockIdx.y;
  __shared__ int32_t s_topk_indices[kMaxTopK];
  using ClusterN = impl::TopKCluster<kClusterSize, kBits>;
  __shared__ impl::MaxSmem<Register4::Smem, Streaming::Smem, typename ClusterN::Smem> smem;

  const auto seq_len = static_cast<uint32_t>(params.seq_lens[bx]);
  const auto topk = params.topk;
  const auto out = reinterpret_cast<int2*>(params.candidates) + bx * static_cast<int64_t>(topk);
  const impl::topk_score_t* score = params.scores + bx * params.score_stride;
  const auto emit = [&](uint32_t tx, int32_t idx) {
    out[tx] = idx >= 0 ? make_int2(__float_as_int(impl::topk_load_score(score, idx)), params.global_position(idx))
                       : make_int2(0, -1);
  };
  auto problem = TopKProblem{.in = score, .out = s_topk_indices, .topk = topk, .seq_len = seq_len};
  // randomly elect one worker rank to avoid workload imbalance
  const auto worker_rank = bx % kClusterSize;
  if (seq_len <= topk) {
    if (by != worker_rank) return;
    device::PDLWaitPrimary<kPDL>();
    device::PDLTriggerSecondary<kPDL>();
    for_each_item(topk, [&](uint32_t tx, uint32_t) { emit(tx, tx < seq_len ? static_cast<int32_t>(tx) : -1); });
    return;
  }
  if (seq_len <= params.static_cluster_floor) {
    if (by != worker_rank) return;
    if (seq_len <= kReg4MaxSeqLen) {
      Register4::forward<kPDL>(problem, &smem);
    } else {
      Streaming::forward<kPDL>(problem, &smem);
    }
    device::PDLTriggerSecondary<kPDL>();
    __syncthreads();
  } else {
    auto cluster = cooperative_groups::this_cluster();
    problem.out = cluster.map_shared_rank(s_topk_indices, 0);
    ClusterN::template forward<kPDL>(problem, &smem);
    device::PDLTriggerSecondary<kPDL>();
    cluster.sync();
    if (by != 0) return;
    // The merge needs this rank's exact top-k: past kMaxNumTie the cluster path truncated the
    // threshold bin (rank 0's count_eq), so redo the row with the exact streaming path.
    const auto bin_count = reinterpret_cast<typename ClusterN::Smem*>(&smem)->count_eq;
    __syncthreads();
    if (bin_count > impl::TopKConfig::kMaxNumTie) {
      if (threadIdx.x == 0 && params.overflow_rows != nullptr) atomicAdd(params.overflow_rows, 1);
      problem.out = s_topk_indices;
      Streaming::template forward<false>(problem, &smem);
    }
    __syncthreads();
  }
  for_each_item(topk, [&](uint32_t tx, uint32_t) { emit(tx, s_topk_indices[tx]); });
}

#endif  // SUPPORT_CLUSTER

#ifdef USE_ROCM
// Split path (ROCm): no clusters/DSMEM on CDNA, so a row spans blocks over two launches with the
// kernel boundary as the barrier: hist accumulates chunk histograms in global memory, select appends
// candidates, and the last block resolves ties and re-zeroes the row (so the scratch is single-stream).

constexpr uint32_t kSplitMax = 32;  ///< most blocks one row may take
constexpr uint32_t kSplitMin = 4;   ///< fewest that pays for the second launch

/// Blocks a launch may spread its rows over: the cross-block cost grows with
/// rows * split, while the scan it buys back only shrinks as L / split.
constexpr uint32_t kSplitBlocks = 64;

/// Shortest row worth splitting: the second launch and the once-per-row
/// epilogue have to be covered, and their cost tracks the batch, not the spread.
inline constexpr uint32_t split_floor(uint32_t batch_size) {
  return batch_size <= 8 ? 40960 : batch_size <= 16 ? 49152 : batch_size <= 32 ? 65536 : 114688;
}

/// A cache line each: rows reserve their output slots with atomics on these,
/// and packing four rows into one line makes those atomics serialize across
/// rows that have nothing to do with each other.
struct alignas(128) SplitCounters {
  uint32_t count_gt;
  uint32_t count_eq;
  uint32_t arrive;
  uint32_t tie_nonzero;
};

struct SplitWorkspace {
  uint32_t* __restrict__ hist;        ///< [rows][kHistSize], accumulated, left zeroed
  SplitCounters* __restrict__ ctr;    ///< [rows]
  impl::TieValue* __restrict__ ties;  ///< [rows][kMaxNumTie]
  uint32_t split;
  uint32_t floor;  ///< same value the host dispatched on
};

/// 12 histogram bits, the width TopKStreaming uses: a 10-bit threshold bin overflows
/// kMaxNumTie far more often, and each overflowing row costs the epilogue a
/// refine_ties rescan of the whole row in one block.
struct TopKSplit : impl::TopKRadixBase<12> {
  using Base = impl::TopKRadixBase<12>;
  static_assert(kHistSize % kBlockSize == 0, "the histogram is transferred kHistItems bins per thread");
  /// Bins per thread, in the contiguous tx * kHistItems layout the base uses.
  static constexpr uint32_t kHistItems = kHistSize / kBlockSize;
  static constexpr uint32_t kWarp = kBlockSize / impl::TopKConfig::kNumWarps;

  struct Smem : Base::Smem {
    uint32_t base_gt, base_eq, total_gt, total_eq, is_last;
    int32_t staged[kMaxTopK];
  };

  struct Chunk {
    uint32_t start, len;
  };

  /// This rank's slice. Chunk starts are rounded up to a whole wavefront of
  /// vector loads so that for_each_input's 16-byte path stays aligned on every
  /// rank, not just the first.
  SGL_DEVICE static Chunk chunk_of(uint32_t seq_len, uint32_t rank, uint32_t split) {
    constexpr uint32_t kAlign = kWarp * kVecSize;
    const uint32_t per = (seq_len + split - 1) / split;
    const uint32_t size = ((per + kAlign - 1) / kAlign) * kAlign;
    const uint32_t start = min(rank * size, seq_len);
    return {start, min(start + size, seq_len) - start};
  }

  SGL_DEVICE static void
  histogram_chunk(const TopKProblem& problem, Chunk chunk, uint32_t* __restrict__ row_hist, Smem* smem) {
    const auto tx = threadIdx.x;
    init_histogram(smem->histogram, tx);
    __syncthreads();
    for_each_input(problem.in + chunk.start, chunk.len, [&](float val, uint32_t) {
      atomicAdd(&smem->histogram[impl::extract_coarse_bin<kHistBits>(val)], 1);
    });
    __syncthreads();
    // One atomic per bin per rank, so `split` of them per address at worst.
#pragma unroll
    for (uint32_t i = 0; i < kHistItems; ++i) {
      const auto bin = tx * kHistItems + i;
      if (const auto n = smem->histogram[bin]; n != 0) atomicAdd(&row_hist[bin], n);
    }
  }

  /// Hand a row's histogram back zeroed, so the next launch needs no reset.
  SGL_DEVICE static void clear_row(uint32_t* __restrict__ row_hist) {
#pragma unroll
    for (uint32_t i = 0; i < kHistItems; ++i)
      row_hist[threadIdx.x * kHistItems + i] = 0;
  }

  /// Scan this rank's chunk and append what clears the threshold. Staged in LDS
  /// and committed with one global atomic per block: the threshold bin is
  /// unbounded, and per-candidate global atomics serialize on one address.
  SGL_DEVICE static void select_chunk(
      const TopKProblem& problem,
      Chunk chunk,
      const uint32_t* __restrict__ row_hist,
      SplitCounters* __restrict__ ctr,
      impl::TieValue* __restrict__ ties,
      Smem* smem) {
    const auto tx = threadIdx.x;
#pragma unroll
    for (uint32_t i = 0; i < kHistItems; ++i) {
      const auto bin = tx * kHistItems + i;
      smem->histogram[bin] = row_hist[bin];
    }
    if (tx == 0) {
      smem->count_eq = 0;
      smem->count_gt = 0;
      smem->v_hi = impl::padding_value();
      smem->v_lo = impl::padding_value();
    }
    __syncthreads();
    // The full row's histogram and the full row's seq_len, so every rank picks
    // the same bin and the appends below agree on what "above" means.
    find_threshold(problem.topk, problem.seq_len, smem, [&](uint32_t threshold_bin) {
      const auto [v_lo, v_hi] = impl::coarse_bin_bounds<kHistBits>(threshold_bin);
      smem->v_hi = v_hi;
      smem->v_lo = v_lo;
    });

    const auto topk = problem.topk;
    const auto v_hi = smem->v_hi;
    const auto v_lo = smem->v_lo;
    const bool zero_bin = is_zero_bin(v_lo);
    if (zero_bin && tx == 0) smem->tie_nonzero = 0;
    __syncthreads();

    for_each_input(problem.in + chunk.start, chunk.len, [&](float val, uint32_t local) {
      const auto idx = chunk.start + local;
      if (val >= v_hi) {
        const auto pos = atomicAdd(&smem->count_gt, 1u);
        // The whole row has fewer than topk of these, so this rank has too.
        if (pos < topk) [[likely]]
          smem->staged[pos] = static_cast<int32_t>(idx);
      } else if (val >= v_lo) {
        const auto slot = atomicAdd(&smem->count_eq, 1u);
        if (zero_bin && __float_as_uint(val) != 0u) atomicOr(&smem->tie_nonzero, 1u);
        if (slot < kMaxNumTie) [[likely]]
          smem->tie_values[slot] = {val, idx};
      }
    });
    __syncthreads();

    const auto n_gt = min(smem->count_gt, topk);
    const auto n_eq = min(smem->count_eq, kMaxNumTie);
    if (tx == 0) {
      smem->base_gt = atomicAdd(&ctr->count_gt, n_gt);
      // Uncapped: finish_ties needs the row's exact bin size to detect overflow and refine.
      smem->base_eq = atomicAdd(&ctr->count_eq, smem->count_eq);
      if (zero_bin && smem->tie_nonzero != 0) atomicOr(&ctr->tie_nonzero, 1u);
    }
    __syncthreads();
    const auto base_gt = smem->base_gt;
    const auto base_eq = smem->base_eq;

    for (uint32_t t = tx; t < n_gt; t += kBlockSize) {
      if (base_gt + t < topk) problem.emit(base_gt + t, static_cast<uint32_t>(smem->staged[t]));
    }
    for (uint32_t t = tx; t < n_eq; t += kBlockSize) {
      if (base_eq + t < kMaxNumTie) ties[base_eq + t] = smem->tie_values[t];
    }
  }

  /// True in exactly one block per row, once every rank's appends are visible.
  /// Nobody waits: the epilogue simply runs wherever the last arrival lands.
  SGL_DEVICE static bool arrive_last(SplitCounters* __restrict__ ctr, uint32_t split, Smem* smem) {
    __syncthreads();  // this block's appends are done and visible to thread 0
    if (threadIdx.x == 0) {
      // Fences from thread 0 only: a device-scope fence is cross-L2 on a
      // multi-die part, and the __syncthreads above already covers the block.
      __threadfence();  // release: the appends land before the arrival does
      const bool last = atomicAdd(&ctr->arrive, 1u) == split - 1;
      smem->is_last = last ? 1u : 0u;
      if (last) {
        __threadfence();  // acquire the other ranks' appends
        // Through the atomic path that wrote them: a plain load could be
        // served out of this CU's own stale cache.
        smem->total_gt = atomicAdd(&ctr->count_gt, 0u);
        smem->total_eq = atomicAdd(&ctr->count_eq, 0u);
        if (is_zero_bin(smem->v_lo)) smem->tie_nonzero = atomicAdd(&ctr->tie_nonzero, 0u);
      }
    }
    __syncthreads();
    return smem->is_last != 0;
  }

  /// Fill the slots the threshold bin has to break ties for, staging the ties
  /// into LDS first since handle_tie's ranking pass is all-to-all. `problem`
  /// must be the whole row: an overflowing bin is re-derived by rescanning it.
  SGL_DEVICE static void finish_ties(const TopKProblem& problem, const impl::TieValue* ties, Smem* smem) {
    const auto tx = threadIdx.x;
    uint32_t above_count, tie_count;
    const bool zero_ties = is_zero_bin(smem->v_lo) && smem->tie_nonzero == 0;
    if (smem->total_eq > kMaxNumTie && !zero_ties) [[unlikely]] {
      // The global list holds an arrival-order subset. refine_ties emits after
      // the slots every rank already took, so seed its counter with their total.
      if (tx == 0) smem->count_gt = smem->total_gt;
      __syncthreads();
      refine_ties(problem, smem, smem->v_lo, smem->v_hi, smem->total_eq);
      above_count = smem->count_gt;
      tie_count = min(smem->count_eq, kMaxNumTie);
    } else {
      above_count = smem->total_gt;
      tie_count = zero_ties ? min(smem->total_eq, kMaxNumTie) : smem->total_eq;
      for (uint32_t t = tx; t < tie_count; t += kBlockSize)
        smem->tie_values[t] = ties[t];
      __syncthreads();
    }
    const auto remain_topk = above_count < problem.topk ? problem.topk - above_count : 0;
    handle_tie(smem->tie_values, problem, above_count, tie_count, remain_topk, &smem->tie_handle);
  }
};

TOPK_KERNEL void topk_split_hist(const __grid_constant__ TopKPagedParams params, const SplitWorkspace ws) {
  device::enable_smem_spilling();
  const auto row = blockIdx.x;
  const auto rank = blockIdx.y;
  const auto tx = threadIdx.x;
  // One launch boundary ahead of the only reader, so no fence is needed.
  if (rank == 0 && tx < sizeof(SplitCounters) / sizeof(uint32_t)) {
    reinterpret_cast<uint32_t*>(&ws.ctr[row])[tx] = 0;
  }

  const auto problem = params.problem(row);
  if (problem.seq_len <= ws.floor) return;  // the select pass takes it whole

  __shared__ impl::MaxSmem<TopKSplit::Smem> smem;
  const auto chunk = TopKSplit::chunk_of(problem.seq_len, rank, ws.split);
  auto* row_hist = ws.hist + static_cast<size_t>(row) * TopKSplit::kHistSize;
  TopKSplit::histogram_chunk(problem, chunk, row_hist, reinterpret_cast<TopKSplit::Smem*>(&smem));
}

template <TopKMode kMode>
TOPK_KERNEL void topk_split_select(const __grid_constant__ TopKPagedParams params, const SplitWorkspace ws) {
  device::enable_smem_spilling();
  const auto row = blockIdx.x;
  const auto rank = blockIdx.y;
  auto problem = params.problem(row);
  constexpr bool kNeedStaging = kMode != TopKMode::INDICES;
  __shared__ impl::MaxSmem<Register4::Smem, Streaming::Smem, TopKSplit::Smem> smem;

  // Rows too short to be worth splitting were skipped by the histogram pass;
  // rank 0 runs them on the ordinary one-block paths and the rest retire, the
  // same election the cluster kernel makes for its short items.
  if (problem.seq_len <= ws.floor) {
    if (rank != 0) return;
    __shared__ int32_t s_topk_indices[kNeedStaging ? kMaxTopK : 1];
    if (problem.seq_len <= problem.topk) {
      return trivial_transform<false, kMode>(problem, params.template get_transform<kMode>(row));
    }
    if constexpr (kNeedStaging) problem.out = s_topk_indices;
    if (problem.seq_len <= kReg4MaxSeqLen) {
      Register4::forward<false>(problem, &smem);
    } else {
      Streaming::forward<false>(problem, &smem);
    }
    if constexpr (kNeedStaging) {
      __syncthreads();
      paged_transform<kMode>(problem, params.get_output_ptr(row), params.template get_transform<kMode>(row));
    }
    return;
  }

  auto* const split_smem = reinterpret_cast<TopKSplit::Smem*>(&smem);
  auto* const ctr = &ws.ctr[row];
  auto* const ties = ws.ties + static_cast<size_t>(row) * TopKSplit::kMaxNumTie;
  const auto chunk = TopKSplit::chunk_of(problem.seq_len, rank, ws.split);
  auto* const row_hist = ws.hist + static_cast<size_t>(row) * TopKSplit::kHistSize;

  TopKSplit::select_chunk(problem, chunk, row_hist, ctr, ties, split_smem);
  if (!TopKSplit::arrive_last(ctr, ws.split, split_smem)) return;

  TopKSplit::clear_row(row_hist);
  TopKSplit::finish_ties(problem, ties, split_smem);
  if constexpr (kNeedStaging) {
    // problem.out is already the destination, and paged_transform reads every
    // slot into registers before writing any, so transforming in place is safe.
    __syncthreads();
    paged_transform<kMode>(problem, problem.out, params.template get_transform<kMode>(row));
  }
}

/// Per-device scratch for the split path, sized for the worst case and never
/// freed: HIP graphs bake the address into their kernel arguments. The gate
/// bounds it by the CU count, not the batch -- about 2 MB on a 256-CU part.
struct SplitResources {
  int cu = 0;
  uint32_t max_rows = 0;
  SplitWorkspace ws{};

  SplitResources() = default;  // the "no split path here" state

  explicit SplitResources(int device_id) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device_id) != hipSuccess) {
      (void)hipGetLastError();  // do not leave it for the next launch to trip on
      return;
    }
    cu = prop.multiProcessorCount;
    max_rows = std::max<uint32_t>(cu / kSplitMin, 1);

    const size_t hist_bytes = static_cast<size_t>(max_rows) * TopKSplit::kHistSize * sizeof(uint32_t);
    const size_t ctr_bytes = static_cast<size_t>(max_rows) * sizeof(SplitCounters);
    const size_t tie_bytes = static_cast<size_t>(max_rows) * TopKSplit::kMaxNumTie * sizeof(impl::TieValue);

    int prev = 0;
    (void)hipGetDevice(&prev);
    (void)hipSetDevice(device_id);
    void* base = nullptr;
    const auto total = hist_bytes + ctr_bytes + tie_bytes;
    // Zeroed once here; from then on each launch leaves the histogram clean.
    const bool ok = hipMalloc(&base, total) == hipSuccess && hipMemset(base, 0, total) == hipSuccess;
    (void)hipSetDevice(prev);
    if (!ok) {
      (void)hipGetLastError();
      cu = 0;  // the caller falls back to one block per row
      return;
    }
    auto* p = static_cast<char*>(base);
    ws.hist = reinterpret_cast<uint32_t*>(p);
    p += hist_bytes;
    ws.ctr = reinterpret_cast<SplitCounters*>(p);
    p += ctr_bytes;
    ws.ties = reinterpret_cast<impl::TieValue*>(p);
  }
};

inline const SplitResources& split_resources(int device_id) {
  // One slot per device: the buffer is a raw device pointer, so a single shared
  // one would be valid on exactly one of them.
  constexpr int kMaxDevices = 16;
  static std::once_flag once[kMaxDevices];
  static const SplitResources* slots[kMaxDevices] = {};
  static const SplitResources kNone{};
  if (device_id < 0 || device_id >= kMaxDevices) return kNone;
  std::call_once(once[device_id], [device_id] { slots[device_id] = new SplitResources(device_id); });
  return *slots[device_id];
}

/// How many blocks to give each row (zero = one block per row) and their scratch.
/// Both bounds are measured: split_floor for length, kSplitBlocks for spread.
inline auto split_plan(uint32_t batch_size, uint32_t max_seq_len, DLDevice device)
    -> std::pair<uint32_t, SplitWorkspace> {
  const auto& res = split_resources(device.device_id);
  if (res.cu <= 0 || batch_size == 0 || batch_size > res.max_rows) return {0, {}};
  const auto split = std::clamp<uint32_t>(kSplitBlocks / batch_size, kSplitMin, kSplitMax);
  const auto floor = split_floor(batch_size);
  if (split < kSplitMin || max_seq_len <= floor) return {0, {}};
  auto ws = res.ws;
  ws.split = split;
  ws.floor = floor;
  return {split, ws};
}
#endif  // USE_ROCM

/// \tparam kStableTies the build's SGL_TOPK_STABLE_TIES. Both builds can be
/// loaded in one process; as a template argument it keeps their host symbols,
/// and so the once-per-kernel launch setup below, apart.
template <bool kUsePDL, bool kStableTies>
struct TopKKernel {
  static_assert(kStableTies == impl::TopKConfig::kStableTies);

  static void plan(  //
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::TensorView metadata,
      const int32_t static_cluster_threshold) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto Bp1 = SymbolicSize{"batch_size_plus_1"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B})  // seq_lens
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(seq_lens);
    TensorMatcher({-1, 2})  // metadata: [0]=GlobalMetadata, [1..N]=PlanItem(batch_id, seq_len)
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(metadata);

    RuntimeCheck(metadata.size(0) == B.unwrap() + 1, "invalid metadata shape");
#if SUPPORT_CLUSTER
    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    // persistent cluster not supported
    if (kNumPersistentClusters == 0) return;
    // will not route to persistent cluster
    if (batch_size <= kNumPersistentClusters || batch_size > kClusterMaxBatch) return;
    const auto device = device_.unwrap();
    LaunchKernel(1, kBlockSize, device)(  //
        topk_plan_cluster,
        static_cast<const uint32_t*>(seq_lens.data_ptr()),
        static_cast<PlanItem*>(metadata.data_ptr()),
        batch_size,
        static_cluster_threshold);
#else
    static_cast<void>(static_cluster_threshold);
#endif
  }

  static uint32_t get_static_cluster_floor(uint32_t batch_size) {
    // NOTE: 15 is exactly 0.5 wave which saturate all cluster-8 SMs on Hopper/Blackwell
    if constexpr (SGL_ARCH_BLACKWELL_OR_GREATER) {
      return batch_size <= 15 ? 24576 : 30720;
    } else if constexpr (SGL_ARCH_HOPPER_OR_GREATER) {
      return batch_size <= 15 ? 32768 : 65536;
    } else {
      return UINT_MAX;
    }
  }

  template <TopKMode kMode>
  static void launch(const TopKPagedParams& params, const uint32_t max_seq_len, const DLDevice device) {
    using namespace host;
    const auto batch_size = params.batch_size;
#if SUPPORT_CLUSTER
    const bool use_cluster = (max_seq_len > params.static_cluster_floor) && (batch_size <= kClusterMaxBatch);
    if (use_cluster) {
      if constexpr (kMaxCluster16BatchSize > 0) {
        if (batch_size <= kMaxCluster16BatchSize) {
          constexpr uint32_t kClusterSize = 16;
          // Widths above 8 are non-portable; the launch is rejected without this.
          const auto kernel = topk_small_batch_cluster_kernel<kUsePDL, kMode, kClusterSize, 1>;
          const auto kernel_ptr = reinterpret_cast<const void*>(kernel);
          runtime::init_per_device(device, [kernel_ptr] {
            CHECK_CUDA(::cudaFuncSetAttribute(kernel_ptr, ::cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
          });
          return LaunchKernel({batch_size, kClusterSize}, kBlockSize, device)
              .config({.use_pdl = kUsePDL, .cluster_dim = dim3{1, kClusterSize}})
              .launch(kernel, params);
        }
      }

      if constexpr (kNumPersistentClusters > 0) {
        if (batch_size <= kNumPersistentClusters) {
          constexpr uint32_t kClusterSize = 8;
          return LaunchKernel({batch_size, kClusterSize}, kBlockSize, device)
              .config({.use_pdl = kUsePDL, .cluster_dim = dim3{1, kClusterSize}})
              .launch(topk_small_batch_cluster_kernel<kUsePDL, kMode, kClusterSize, 2>, params);
        } else {
          constexpr uint32_t kClusterSize = 8;
          const uint32_t num_clusters = std::min(batch_size, kNumPersistentClusters);
          LaunchKernel({num_clusters, kClusterSize}, kBlockSize, device)
              .config({.use_pdl = kUsePDL, .cluster_dim = dim3{1, kClusterSize}})
              .launch(topk_persistent_cluster_kernel<kUsePDL, kClusterSize>, params);
          LaunchKernel(batch_size, kBlockSize, device)
              .config({.use_pdl = kUsePDL})
              .launch(topk_main_kernel<kUsePDL, /*kLevel=*/3, kMode>, params);
          return void();
        }
      }
    }
#elif defined(USE_ROCM)
    // Split dispatch. One block per row leaves a long row latency bound on one
    // CU however idle the rest is; split_plan decides where a second launch pays.
    // PDL stays off: the hist -> select kernel boundary is the barrier.
    if constexpr (kMode != TopKMode::KPOOL) {
      if (const auto [split, split_ws] = split_plan(batch_size, max_seq_len, device); split >= kSplitMin) {
        LaunchKernel({batch_size, split}, kBlockSize, device)
            .config({.use_pdl = false})
            .launch(topk_split_hist, params, split_ws);
        LaunchKernel({batch_size, split}, kBlockSize, device)
            .config({.use_pdl = false})
            .launch(topk_split_select<kMode>, params, split_ws);
        return;
      }
    }
#endif
    if (max_seq_len <= kReg2MaxSeqLen) {
      LaunchKernel(batch_size, kBlockSize, device)
          .config({.use_pdl = kUsePDL})
          .launch(topk_main_kernel<kUsePDL, /*kLevel=*/0, kMode>, params);
    } else if (max_seq_len <= kReg4MaxSeqLen) {
      LaunchKernel(batch_size, kBlockSize, device)
          .config({.use_pdl = kUsePDL})
          .launch(topk_main_kernel<kUsePDL, /*kLevel=*/1, kMode>, params);
    } else {
      LaunchKernel(batch_size, kBlockSize, device)
          .config({.use_pdl = kUsePDL})
          .launch(topk_main_kernel<kUsePDL, /*kLevel=*/2, kMode>, params);
    }
  }

  static void transform_paged(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::Optional<tvm::ffi::TensorView> page_table,
      const tvm::ffi::TensorView page_indices,
      const uint32_t page_size,
      const tvm::ffi::TensorView metadata,
      const tvm::ffi::Optional<tvm::ffi::TensorView> raw_indices) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto K = SymbolicSize{"topk"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<impl::topk_score_t>()
        .with_device(device_)
        .verify(scores);
    TensorMatcher({B})  // seq_lens
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(seq_lens);
    // Absent means "no page transform": `page_indices` then receives the raw
    // selected indices and nothing dereferences a page table.
    const int32_t* page_table_ptr = nullptr;
    int64_t page_table_stride = 0;
    if (page_table.has_value()) {
      TensorMatcher({B, -1})  // page_table
          .with_strides({-1, 1})
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(page_table.value());
      page_table_ptr = static_cast<const int32_t*>(page_table.value().data_ptr());
      page_table_stride = (page_table.value()).stride(0);
    }
    TensorMatcher({B, K})  // page_indices
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(page_indices);
    TensorMatcher({-1, 2})  // metadata: [0]=GlobalMetadata, [1..N]=PlanItem(batch_id, seq_len)
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(metadata);
    // Present means "both outputs": `page_indices` receives the page-table
    // transform and `raw_indices` the selected raw indices, same -1 padding.
    int32_t* raw_indices_ptr = nullptr;
    if (raw_indices.has_value()) {
      RuntimeCheck(page_table.has_value(), "raw_indices requires a page table");
      TensorMatcher({B, K})  // raw_indices
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(raw_indices.value());
      raw_indices_ptr = static_cast<int32_t*>(raw_indices.value().data_ptr());
    }

    RuntimeCheck(std::has_single_bit(page_size), "page_size must be power of 2");
    RuntimeCheck(S.unwrap() % 4 == 0, "score_stride must be a multiple of 4 (16-byte vectorized load)");
    RuntimeCheck(metadata.size(0) == B.unwrap() + 1, "invalid metadata shape");
    const auto topk = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(topk > 0 && topk <= kMaxTopK, "topk must be in (0, 2048]");

    const auto page_bits = static_cast<uint32_t>(std::countr_zero(page_size));
    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    const auto max_seq_len = static_cast<uint32_t>(L.unwrap());
    const auto device = device_.unwrap();

    const auto params = TopKPagedParams{
        .scores = static_cast<const impl::topk_score_t*>(scores.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .page_table = page_table_ptr,
        .page_indices = static_cast<int32_t*>(page_indices.data_ptr()),
        .raw_indices = raw_indices_ptr,
        .metadata = static_cast<const PlanItem*>(metadata.data_ptr()),
        .score_stride = S.unwrap(),
        .page_table_stride = page_table_stride,
        .topk = topk,
        .page_bits = page_bits,
        // only used in small batch variant
        .static_cluster_floor = get_static_cluster_floor(batch_size),
        // used for persistent cluster kernel and main kernel
        .batch_size = batch_size,
        .out_stride = static_cast<int64_t>(topk),
        .token_seq_lens = nullptr,
        .out_offsets = nullptr,
        .pool_bits = 0,
        .out_cols = topk,
    };

    const auto dispatch = [&]<typename F>(F&& f) {
      const auto mode = raw_indices.has_value()  ? TopKMode::DUAL_OUTPUT
                        : page_table.has_value() ? TopKMode::PAGE_TABLE
                                                 : TopKMode::INDICES;
      switch (mode) {
        case TopKMode::INDICES:
          return f.template operator()<TopKMode::INDICES>();
        case TopKMode::PAGE_TABLE:
          return f.template operator()<TopKMode::PAGE_TABLE>();
        case TopKMode::DUAL_OUTPUT:
          return f.template operator()<TopKMode::DUAL_OUTPUT>();
        default:
          Panic("Invalid mode, this path should be unreachable");
      }
    };
    dispatch([&]<TopKMode kMode>() { launch<kMode>(params, max_seq_len, device); });
  }

  /**
   * \brief GLM k-pool variant of `transform_paged`: top-k over per-pool scores,
   * fused with pool expansion, tail append and the output transform.
   *
   * Row `b` selects the `topk` best of `scores[b, :pool_lens[b]]`, where
   * `topk = (out.size(1) - tail_cols) / pool_size` and `tail_cols` is
   * `pool_size - 1` when `token_seq_lens` is given, else 0. Each selected pool `g`
   * expands to tokens `g * pool_size + [0, pool_size)`; then the
   * `token_seq_lens[b] % pool_size` tokens of the open tail pool follow. Tokens
   * map through `page_table` (page size `page_size`) when given, else get
   * `out_offsets[b]` added (0 when absent); the rest of the row is `-1`.
   *
   * \param scores 16-byte-aligned float32 rows; width and row stride must be multiples of 4.
   * \param pool_lens NON-NEGATIVE; `metadata` must be `plan` over these values.
   * \param metadata Read before the PDL wait, so it must be written before the kernel
   * that produces `scores` is launched, not between that kernel and this one.
   */
  static void transform_kpool(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView pool_lens,
      const tvm::ffi::Optional<tvm::ffi::TensorView> token_seq_lens,
      const tvm::ffi::Optional<tvm::ffi::TensorView> page_table,
      const tvm::ffi::Optional<tvm::ffi::TensorView> out_offsets,
      const tvm::ffi::TensorView out,
      const uint32_t page_size,
      const uint32_t pool_size,
      const tvm::ffi::TensorView metadata) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto C = SymbolicSize{"out_cols"};
    auto O = SymbolicSize{"out_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<impl::topk_score_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(scores);
    TensorMatcher({B})  // pool_lens
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(pool_lens);
    TensorMatcher({B, C})  // out
        .with_strides({O, 1})
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(out);
    TensorMatcher({-1, 2})  // metadata
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(metadata);
    const int32_t* token_seq_lens_ptr = nullptr;
    if (token_seq_lens.has_value()) {
      TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(token_seq_lens.value());
      token_seq_lens_ptr = static_cast<const int32_t*>(token_seq_lens.value().data_ptr());
    }
    const int32_t* page_table_ptr = nullptr;
    int64_t page_table_stride = 0;
    if (page_table.has_value()) {
      TensorMatcher({B, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(
          page_table.value());
      page_table_ptr = static_cast<const int32_t*>(page_table.value().data_ptr());
      page_table_stride = page_table.value().stride(0);
    }
    const int32_t* out_offsets_ptr = nullptr;
    if (out_offsets.has_value()) {
      RuntimeCheck(!page_table.has_value(), "page_table and out_offsets are mutually exclusive");
      TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(out_offsets.value());
      out_offsets_ptr = static_cast<const int32_t*>(out_offsets.value().data_ptr());
    }

    RuntimeCheck(std::has_single_bit(page_size), "page_size must be power of 2");
    RuntimeCheck(pool_size > 1 && std::has_single_bit(pool_size), "pool_size must be a power of 2 > 1");
    RuntimeCheck(S.unwrap() % 4 == 0, "score_stride must be a multiple of 4 (16-byte vectorized load)");
    CHECK_HOST(L.unwrap() % 4 == 0) << "score width must be a multiple of 4 (16-byte vectorized load)";
    RuntimeCheck(metadata.size(0) == B.unwrap() + 1, "invalid metadata shape");
    const auto out_cols = static_cast<uint32_t>(C.unwrap());
    const auto tail_cols = token_seq_lens.has_value() ? pool_size - 1 : 0u;
    RuntimeCheck(out_cols > tail_cols && (out_cols - tail_cols) % pool_size == 0, "invalid out width ", out_cols);
    const auto topk = (out_cols - tail_cols) / pool_size;
    RuntimeCheck(topk > 0 && topk <= kMaxTopK, "pool-level topk must be in (0, 2048]");

    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    const auto params = TopKPagedParams{
        .scores = static_cast<const impl::topk_score_t*>(scores.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(pool_lens.data_ptr()),
        .page_table = page_table_ptr,
        .page_indices = static_cast<int32_t*>(out.data_ptr()),
        .raw_indices = nullptr,
        .metadata = static_cast<const PlanItem*>(metadata.data_ptr()),
        .score_stride = S.unwrap(),
        .page_table_stride = page_table_stride,
        .topk = topk,
        .page_bits = static_cast<uint32_t>(std::countr_zero(page_size)),
        .static_cluster_floor = get_static_cluster_floor(batch_size),
        .batch_size = batch_size,
        .out_stride = O.unwrap(),
        .token_seq_lens = token_seq_lens_ptr,
        .out_offsets = out_offsets_ptr,
        .pool_bits = static_cast<uint32_t>(std::countr_zero(pool_size)),
        .out_cols = out_cols,
    };
    launch<TopKMode::KPOOL>(params, static_cast<uint32_t>(L.unwrap()), device_.unwrap());
  }

  /**
   * \brief Ragged (prefill) variant of `transform`: per-row window, additive
   * output transform, no page table and no plan.
   *
   * `scores` is written in place: the <= 3 columns the 16-byte-aligned read base
   * pulls in ahead of each row's window are masked out (see
   * `topk_ragged_kernel`). They are invalid for that row, and the buffer has no
   * consumer after this call.
   *
   * `row_starts` absent means every window starts at column 0, which is the
   * single-request case; `out_offsets` is added to every selected position and
   * is what rebases them onto the flattened KV.
   */
  static void transform_ragged(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::Optional<tvm::ffi::TensorView> row_starts,
      const tvm::ffi::TensorView out_offsets,
      const tvm::ffi::TensorView topk_indices) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto K = SymbolicSize{"topk"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<impl::topk_score_t>()
        .with_device(device_)
        .verify(scores);
    TensorMatcher({B})  // seq_lens
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(seq_lens);
    TensorMatcher({B})  // out_offsets
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(out_offsets);
    TensorMatcher({B, K})  // topk_indices
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(topk_indices);
    const int32_t* row_starts_ptr = nullptr;
    if (row_starts.has_value()) {
      TensorMatcher({B})  // row_starts
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(row_starts.value());
      row_starts_ptr = static_cast<const int32_t*>(row_starts.value().data_ptr());
    }

    RuntimeCheck(S.unwrap() % 4 == 0, "score_stride must be a multiple of 4 (16-byte vectorized load)");
    const auto topk = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(topk > 0 && topk <= kMaxTopK, "topk must be in (0, 2048]");

    const auto params = TopKRaggedParams{
        .scores = static_cast<impl::topk_score_t*>(scores.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .row_starts = row_starts_ptr,
        .out_offsets = static_cast<const int32_t*>(out_offsets.data_ptr()),
        .topk_indices = static_cast<int32_t*>(topk_indices.data_ptr()),
        .score_stride = S.unwrap(),
        .topk = topk,
    };
    LaunchKernel(static_cast<uint32_t>(B.unwrap()), kBlockSize, device_.unwrap())
        .config({.use_pdl = kUsePDL})
        .launch(topk_ragged_kernel<kUsePDL>, params);
  }

  /**
   * \brief Ragged (prefill) variant of `transform_kpool`: per-row window, no plan.
   *
   * Row `b` selects among `scores[b, ks : ks + pool_lens[b]]` (`ks = row_starts[b]`,
   * 0 when absent), with the same expansion, tail and output transform as
   * `transform_kpool`. `page_table_row_index[b]` picks the page-table row when
   * several score rows share one; without it `page_table` needs one row per score row.
   *
   * `scores` is written in place: the <= 3 columns ahead of an unaligned window
   * are masked, as in `transform_ragged`. The buffer must have no other consumer.
   */
  static void transform_kpool_ragged(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView pool_lens,
      const tvm::ffi::Optional<tvm::ffi::TensorView> row_starts,
      const tvm::ffi::Optional<tvm::ffi::TensorView> token_seq_lens,
      const tvm::ffi::Optional<tvm::ffi::TensorView> page_table,
      const tvm::ffi::Optional<tvm::ffi::TensorView> page_table_row_index,
      const tvm::ffi::Optional<tvm::ffi::TensorView> out_offsets,
      const tvm::ffi::TensorView out,
      const uint32_t page_size,
      const uint32_t pool_size) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto S = SymbolicSize{"score_stride"};
    auto C = SymbolicSize{"out_cols"};
    auto O = SymbolicSize{"out_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, -1}).with_strides({S, 1}).with_dtype<impl::topk_score_t>().with_device(device_).ensure_alignment(16).verify(
        scores);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(pool_lens);
    TensorMatcher({B, C}).with_strides({O, 1}).with_dtype<int32_t>().with_device(device_).verify(out);
    const auto optional_rows = [&](const tvm::ffi::Optional<tvm::ffi::TensorView>& t) -> const int32_t* {
      if (!t.has_value()) return nullptr;
      TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(t.value());
      return static_cast<const int32_t*>(t.value().data_ptr());
    };
    const int32_t* page_table_ptr = nullptr;
    int64_t page_table_stride = 0;
    if (page_table.has_value()) {
      TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(
          page_table.value());
      if (!page_table_row_index.has_value()) {
        RuntimeCheck(page_table.value().size(0) == B.unwrap(), "page_table needs one row per score row");
      }
      page_table_ptr = static_cast<const int32_t*>(page_table.value().data_ptr());
      page_table_stride = page_table.value().stride(0);
    }
    RuntimeCheck(!page_table_row_index.has_value() || page_table.has_value(), "page_table_row_index needs page_table");
    RuntimeCheck(!(page_table.has_value() && out_offsets.has_value()), "page_table and out_offsets are exclusive");

    RuntimeCheck(std::has_single_bit(page_size), "page_size must be power of 2");
    RuntimeCheck(pool_size > 1 && std::has_single_bit(pool_size), "pool_size must be a power of 2 > 1");
    RuntimeCheck(S.unwrap() % 4 == 0, "score_stride must be a multiple of 4 (16-byte vectorized load)");
    const auto out_cols = static_cast<uint32_t>(C.unwrap());
    const auto tail_cols = token_seq_lens.has_value() ? pool_size - 1 : 0u;
    RuntimeCheck(out_cols > tail_cols && (out_cols - tail_cols) % pool_size == 0, "invalid out width ", out_cols);
    const auto topk = (out_cols - tail_cols) / pool_size;
    RuntimeCheck(topk > 0 && topk <= kMaxTopK, "pool-level topk must be in (0, 2048]");

    const auto params = TopKRaggedKpoolParams{
        .scores = static_cast<impl::topk_score_t*>(scores.data_ptr()),
        .pool_lens = static_cast<const int32_t*>(pool_lens.data_ptr()),
        .row_starts = optional_rows(row_starts),
        .token_seq_lens = optional_rows(token_seq_lens),
        .page_table = page_table_ptr,
        .page_table_row_index = optional_rows(page_table_row_index),
        .out_offsets = optional_rows(out_offsets),
        .out = static_cast<int32_t*>(out.data_ptr()),
        .score_stride = S.unwrap(),
        .page_table_stride = page_table_stride,
        .out_stride = O.unwrap(),
        .topk = topk,
        .page_bits = static_cast<uint32_t>(std::countr_zero(page_size)),
        .pool_bits = static_cast<uint32_t>(std::countr_zero(pool_size)),
        .out_cols = out_cols,
    };
    LaunchKernel(static_cast<uint32_t>(B.unwrap()), kBlockSize, device_.unwrap())
        .config({.use_pdl = kUsePDL})
        .launch(topk_ragged_kpool_kernel<kUsePDL>, params);
  }

#if SUPPORT_CLUSTER
  /// Launches the cluster candidates kernel at coarse bin width kBits; false when no cluster width fits the batch.
  /// The per-device setup is tagged per width and build: its static flag is shared across same-named JIT modules.
  template <uint32_t kBits>
  static bool launch_candidates_cluster(const TopKCandidatesParams& params, uint32_t batch_size, DLDevice device) {
    using namespace host;
    if constexpr (kMaxCluster16BatchSize > 0) {
      if (batch_size <= kMaxCluster16BatchSize) {
        constexpr uint32_t kClusterSize = 16;
        const auto kernel = topk_candidates_cluster_kernel<kUsePDL, kClusterSize, 1, kBits>;
        const auto kernel_ptr = reinterpret_cast<const void*>(kernel);
        using Tag = std::integral_constant<int, static_cast<int>(kBits)>;
        runtime::init_per_device<Tag>(device, [kernel_ptr] {
          CHECK_CUDA(::cudaFuncSetAttribute(kernel_ptr, ::cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        });
        LaunchKernel({batch_size, kClusterSize}, kBlockSize, device)
            .config({.use_pdl = kUsePDL, .cluster_dim = dim3{1, kClusterSize}})
            .launch(kernel, params);
        return true;
      }
    }
    if constexpr (kNumPersistentClusters > 0) {
      if (batch_size <= kNumPersistentClusters) {
        constexpr uint32_t kClusterSize = 8;
        LaunchKernel({batch_size, kClusterSize}, kBlockSize, device)
            .config({.use_pdl = kUsePDL, .cluster_dim = dim3{1, kClusterSize}})
            .launch(topk_candidates_cluster_kernel<kUsePDL, kClusterSize, 2, kBits>, params);
        return true;
      }
    }
    return false;
  }
#endif

  /**
   * \brief Ragged top-k emitting distributed-merge candidates: `candidates`
   * [rows, topk, 2] int32 gets (fp32 score bits, `local * world + rank`) for
   * every selected local position, `(0, -1)` padded. `scores` is written in
   * place as for `transform_ragged`.
   */
  static void transform_candidates(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::Optional<tvm::ffi::TensorView> row_starts,
      const tvm::ffi::TensorView candidates,
      const int64_t world,
      const int64_t rank,
      const int64_t cluster_floor,
      const int64_t page_bits,
      const tvm::ffi::Optional<tvm::ffi::TensorView> overflow_rows,
      const int64_t coarse_bits) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto K = SymbolicSize{"topk"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<impl::topk_score_t>()
        .with_device(device_)
        .verify(scores);
    TensorMatcher({B})  // seq_lens
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(seq_lens);
    TensorMatcher({B, K, 2})  // candidates
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(candidates);
    const int32_t* row_starts_ptr = nullptr;
    if (row_starts.has_value()) {
      TensorMatcher({B})  // row_starts
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(row_starts.value());
      row_starts_ptr = static_cast<const int32_t*>(row_starts.value().data_ptr());
    }

    RuntimeCheck(S.unwrap() % 4 == 0, "score_stride must be a multiple of 4 (16-byte vectorized load)");
    const auto topk = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(topk > 0 && topk <= kMaxTopK, "topk must be in (0, 2048]");
    RuntimeCheck(world >= 1 && rank >= 0 && rank < world, "invalid world/rank");
    RuntimeCheck(page_bits >= 0 && page_bits < 16, "page_bits must be in [0, 16)");
    RuntimeCheck(coarse_bits >= 10 && coarse_bits <= 12, "coarse_bits must be 10, 11 or 12");
    int32_t* overflow_ptr = nullptr;
    if (overflow_rows.has_value()) {
      TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(overflow_rows.value());
      overflow_ptr = static_cast<int32_t*>(overflow_rows.value().data_ptr());
    }

    const auto params = TopKCandidatesParams{
        .scores = static_cast<impl::topk_score_t*>(scores.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .row_starts = row_starts_ptr,
        .candidates = static_cast<int32_t*>(candidates.data_ptr()),
        .score_stride = S.unwrap(),
        .topk = topk,
        .cand_world = static_cast<int32_t>(world),
        .cand_rank = static_cast<int32_t>(rank),
        .static_cluster_floor = cluster_floor < 0 ? UINT_MAX : static_cast<uint32_t>(cluster_floor),
        .cand_page_bits = static_cast<int32_t>(page_bits),
        .overflow_rows = overflow_ptr,
    };
    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    const auto device = device_.unwrap();
#if SUPPORT_CLUSTER
    const bool use_cluster = cluster_floor >= 0 && row_starts_ptr == nullptr &&
                             static_cast<uint64_t>(L.unwrap()) > params.static_cluster_floor &&
                             batch_size <= kClusterMaxBatch;
    if (use_cluster) {
      const bool launched = coarse_bits == 12   ? launch_candidates_cluster<12>(params, batch_size, device)
                            : coarse_bits == 11 ? launch_candidates_cluster<11>(params, batch_size, device)
                                                : launch_candidates_cluster<10>(params, batch_size, device);
      if (launched) return;
    }
#endif
    LaunchKernel(batch_size, kBlockSize, device)
        .config({.use_pdl = kUsePDL})
        .launch(topk_candidates_kernel<kUsePDL>, params);
  }

#ifndef USE_ROCM
  static const int32_t* verify_row_map(const tvm::ffi::TensorView row_map, const uint32_t rows, host::SymbolicDevice& device_) {
    using namespace host;
    auto M = SymbolicSize{"row_map_rows"};
    TensorMatcher({M}).with_dtype<int32_t>().with_device(device_).verify(row_map);
    RuntimeCheck(M.unwrap() >= 1 + rows, "row_map needs 1 + rows entries");
    return static_cast<const int32_t*>(row_map.data_ptr());
  }
#endif

  /**
   * \brief The LPT row map of a decode step (`lpt_row_map_kernel`): `row_map[0]` = rows, `row_map[1 + r]` =
   * the r-th longest of the `seq_lens` rows (ties by row index), for the `row_map` argument of the sampled DCP
   * candidates launches (which fall back to their own order when `row_map[0]` is not their row count).
   * One block, rows <= 1024. Launch it once per step on the stream, any time before those launches: they
   * read the map after their PDL wait.
   */
  static void lpt_row_map(const tvm::ffi::TensorView seq_lens, const tvm::ffi::TensorView row_map) {
    using namespace host;
    auto B = SymbolicSize{"rows"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(seq_lens);
    const auto rows = static_cast<uint32_t>(B.unwrap());
#ifdef USE_ROCM
    static_cast<void>(row_map);
    RuntimeCheck(false, "the LPT row map needs CUDA");
#else
    RuntimeCheck(rows >= 1 && rows <= kBlockSize, "lpt_row_map: rows must be in [1, 1024], got ", rows);
    const auto* map = verify_row_map(row_map, rows, device_);
    LaunchKernel(1, kBlockSize, device_.unwrap())
        .launch(lpt_row_map_kernel, static_cast<const int32_t*>(seq_lens.data_ptr()), const_cast<int32_t*>(map), rows);
#endif
  }

  /**
   * \brief DCP decode variant of `transform_candidates` (token interleave): `cluster_size` 2 / 4
   * runs rows longer than `cluster_floor` on that many blocks, 0 one block. With `cluster_size` 0,
   * `sampled` takes rows longer than `sampled_min_len` and past the register paths through the
   * sampled single pass, counting the rows it redoes on the exact path in `fallback_rows`
   * (int32 [1], optional); `row_map` (int32, `lpt_row_map`) launches its blocks longest row first (rows <= 1024).
   */
  static void transform_candidates_dcp(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::Optional<tvm::ffi::TensorView> row_starts,
      const tvm::ffi::TensorView candidates,
      const int64_t world,
      const int64_t rank,
      const int64_t cluster_size,
      const int64_t cluster_floor,
      const bool sampled,
      const int64_t sampled_min_len,
      const tvm::ffi::Optional<tvm::ffi::TensorView> fallback_rows,
      const tvm::ffi::Optional<tvm::ffi::TensorView> row_map,
      const tvm::ffi::Optional<tvm::ffi::TensorView> lpt_trace) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto K = SymbolicSize{"topk"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<impl::topk_score_t>()
        .with_device(device_)
        .verify(scores);
    TensorMatcher({B})  // seq_lens
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(seq_lens);
    TensorMatcher({B, K, 2})  // candidates
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(candidates);
    const int32_t* row_starts_ptr = nullptr;
    if (row_starts.has_value()) {
      TensorMatcher({B})  // row_starts
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(row_starts.value());
      row_starts_ptr = static_cast<const int32_t*>(row_starts.value().data_ptr());
    }

    RuntimeCheck(S.unwrap() % 4 == 0, "score_stride must be a multiple of 4 (16-byte vectorized load)");
    const auto topk = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(topk > 0 && topk <= kMaxTopK, "topk must be in (0, 2048]");
    RuntimeCheck(world >= 1 && rank >= 0 && rank < world, "invalid world/rank");
    RuntimeCheck(sampled_min_len >= 0 && sampled_min_len <= UINT32_MAX, "invalid sampled_min_len");
    int32_t* fallback_ptr = nullptr;
    if (fallback_rows.has_value()) {
      TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(fallback_rows.value());
      fallback_ptr = static_cast<int32_t*>(fallback_rows.value().data_ptr());
    }

    const auto params = TopKCandidatesParams{
        .scores = static_cast<impl::topk_score_t*>(scores.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .row_starts = row_starts_ptr,
        .candidates = static_cast<int32_t*>(candidates.data_ptr()),
        .score_stride = S.unwrap(),
        .topk = topk,
        .cand_world = static_cast<int32_t>(world),
        .cand_rank = static_cast<int32_t>(rank),
        .overflow_rows = fallback_ptr,
        .sampled_min_len = static_cast<uint32_t>(sampled_min_len),
    };
    const auto rows = static_cast<uint32_t>(B.unwrap());
#if SUPPORT_CLUSTER
    if (cluster_size != 0 && rows > 0) {
      RuntimeCheck(row_starts_ptr == nullptr, "the cluster candidate top-k takes rows starting at column 0");
      RuntimeCheck(cluster_floor >= 0 && cluster_floor <= UINT32_MAX, "invalid cluster_floor");
      const auto floor = static_cast<uint32_t>(cluster_floor);
      const auto launch = [&]<uint32_t kClusterSize>() {
        LaunchKernel({rows, kClusterSize}, kBlockSize, device_.unwrap())
            .config({.use_pdl = kUsePDL, .cluster_dim = dim3{1, kClusterSize}})
            .launch(topk_dcp_candidates_cluster_kernel<kUsePDL, kClusterSize>, params, floor);
      };
      switch (cluster_size) {
        case 2:
          return launch.template operator()<2>();
        case 4:
          return launch.template operator()<4>();
        default:
          RuntimeCheck(false, "cluster_size must be 0, 2 or 4, got ", cluster_size);
      }
    }
#else
    RuntimeCheck(cluster_size == 0, "the cluster candidate top-k needs sm90 / sm100");
    static_cast<void>(cluster_floor);
#endif
    if (sampled) {
#ifdef USE_ROCM
      static_cast<void>(row_map);
      static_cast<void>(lpt_trace);
      RuntimeCheck(false, "the sampled candidate top-k needs CUDA");
#else
      if (row_map.has_value() && rows <= kBlockSize) {  // longest rows first (topk_candidates_sampled_kernel)
        auto lpt = params;
        lpt.row_map = verify_row_map(row_map.value(), rows, device_);
        if (lpt_trace.has_value()) {  // bench only: int64 [>= rows, 16], the timestamped instantiation
          auto G = SymbolicSize{"lpt_trace_blocks"};
          TensorMatcher({G, 16}).with_dtype<int64_t>().with_device(device_).verify(lpt_trace.value());
          RuntimeCheck(G.unwrap() >= rows, "lpt_trace has fewer rows than the grid");
          lpt.lpt_trace = static_cast<int64_t*>(lpt_trace.value().data_ptr());
          return LaunchKernel(rows, kBlockSize, device_.unwrap())
              .config({.use_pdl = kUsePDL})
              .launch(topk_candidates_sampled_kernel<kUsePDL, false, true, true>, lpt);
        }
        return LaunchKernel(rows, kBlockSize, device_.unwrap())
            .config({.use_pdl = kUsePDL})
            .launch(topk_candidates_sampled_kernel<kUsePDL, false, true>, lpt);
      }
      return LaunchKernel(rows, kBlockSize, device_.unwrap())
          .config({.use_pdl = kUsePDL})
          .launch(topk_candidates_sampled_kernel<kUsePDL, false>, params);
#endif
    }
    LaunchKernel(rows, kBlockSize, device_.unwrap())
        .config({.use_pdl = kUsePDL})
        .launch(topk_candidates_kernel<kUsePDL>, params);
  }

  /**
   * \brief `transform_candidates_dcp` that pushes instead of writing `candidates`:
   * row i's top-`cand_k` entries go to this rank's candidate block of row slot i in
   * every rank's DCP merge buffer (multicast address `push_mc`; the int64 layout
   * of dsa/dcp_topk_merge.cuh, `slot` entries per row slot, `max_rows` slots per
   * parity), tagged with the call of `counters[i]`. The merge kernel that reads
   * them advances the counters. `sampled` / `sampled_min_len` / `fallback_rows` / `row_map` / `lpt_trace`
   * (bench only): as in `transform_candidates_dcp`.
   */
  static void transform_candidates_dcp_push(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView seq_lens,
      const int64_t push_mc,
      const tvm::ffi::TensorView counters,
      const int64_t world,
      const int64_t rank,
      const int64_t cand_k,
      const int64_t slot,
      const int64_t cluster_size,
      const int64_t cluster_floor,
      const bool sampled,
      const int64_t sampled_min_len,
      const tvm::ffi::Optional<tvm::ffi::TensorView> fallback_rows,
      const tvm::ffi::Optional<tvm::ffi::TensorView> row_map,
      const tvm::ffi::Optional<tvm::ffi::TensorView> lpt_trace,
      const tvm::ffi::Optional<tvm::ffi::TensorView> owner_peers) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto M = SymbolicSize{"max_rows"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<impl::topk_score_t>()
        .with_device(device_)
        .verify(scores);
    TensorMatcher({B})  // seq_lens
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(seq_lens);
    TensorMatcher({M})  // counters
        .with_dtype<int64_t>()
        .with_device(device_)
        .verify(counters);

    RuntimeCheck(S.unwrap() % 4 == 0, "score_stride must be a multiple of 4 (16-byte vectorized load)");
    RuntimeCheck(cand_k > 0 && cand_k <= kMaxTopK, "cand_k must be in (0, 2048]");
    RuntimeCheck(world >= 1 && rank >= 0 && rank < world, "invalid world/rank");
    RuntimeCheck(push_mc != 0 && slot >= world * cand_k, "invalid push buffer");
    RuntimeCheck(B.unwrap() <= M.unwrap(), "more rows than merge row slots");
    RuntimeCheck(sampled_min_len >= 0 && sampled_min_len <= UINT32_MAX, "invalid sampled_min_len");
    int32_t* fallback_ptr = nullptr;
    if (fallback_rows.has_value()) {
      TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(fallback_rows.value());
      fallback_ptr = static_cast<int32_t*>(fallback_rows.value().data_ptr());
    }

    const auto params = TopKCandidatesParams{
        .scores = static_cast<impl::topk_score_t*>(scores.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .row_starts = nullptr,
        .candidates = nullptr,
        .score_stride = S.unwrap(),
        .topk = static_cast<uint32_t>(cand_k),
        .cand_world = static_cast<int32_t>(world),
        .cand_rank = static_cast<int32_t>(rank),
        .overflow_rows = fallback_ptr,
        .push_mc = reinterpret_cast<uint64_t*>(push_mc),
        .push_counters = static_cast<const int64_t*>(counters.data_ptr()),
        .push_slot = slot,
        .push_max_rows = static_cast<int32_t>(M.unwrap()),
        .sampled_min_len = static_cast<uint32_t>(sampled_min_len),
    };
    const auto rows = static_cast<uint32_t>(B.unwrap());
    if (rows == 0) return;
#if SGL_TOPK_BLOCK_SIZE != 1024  // pw1
    RuntimeCheck(cluster_size == 0, "the 512-thread push module (SGLANG_K31_DCP_PUSH_HALF_BLOCK) has no cluster launch");
#endif  // pw1
    if (owner_peers.has_value()) {  // owner mode: row r to rank r % world only (merge_pushed_owner_kernel)
      TensorMatcher({world}).with_dtype<int64_t>().with_device(device_).verify(owner_peers.value());
      RuntimeCheck(cluster_size == 0, "the owner-mode push has no cluster variant");
      auto owner = params;
      owner.push_peers = static_cast<const int64_t*>(owner_peers.value().data_ptr());
      return launch_push<true>(owner, rows, sampled, row_map, lpt_trace, device_);
    }
#if SUPPORT_CLUSTER
    if (cluster_size != 0) {
      RuntimeCheck(cluster_floor >= 0 && cluster_floor <= UINT32_MAX, "invalid cluster_floor");
      const auto floor = static_cast<uint32_t>(cluster_floor);
      const auto launch = [&]<uint32_t kClusterSize>() {
        LaunchKernel({rows, kClusterSize}, kBlockSize, device_.unwrap())
            .config({.use_pdl = kUsePDL, .cluster_dim = dim3{1, kClusterSize}})
            .launch(topk_dcp_candidates_cluster_kernel<kUsePDL, kClusterSize, true>, params, floor);
      };
      switch (cluster_size) {
        case 2:
          return launch.template operator()<2>();
        case 4:
          return launch.template operator()<4>();
        default:
          RuntimeCheck(false, "cluster_size must be 0, 2 or 4, got ", cluster_size);
      }
    }
#else
    RuntimeCheck(cluster_size == 0, "the cluster candidate top-k needs sm90 / sm100");
    static_cast<void>(cluster_floor);
#endif
    launch_push<false>(params, rows, sampled, row_map, lpt_trace, device_);
  }

  /// transform_candidates_dcp_push's launch after the cluster variant: multicast (kOwner = false) or owner mode.
  template <bool kOwner>
  static void launch_push(
      const TopKCandidatesParams& params,
      const uint32_t rows,
      const bool sampled,
      const tvm::ffi::Optional<tvm::ffi::TensorView>& row_map,
      const tvm::ffi::Optional<tvm::ffi::TensorView>& lpt_trace,
      host::SymbolicDevice& device_) {
    using namespace host;
    const auto device = device_.unwrap();
    if (sampled) {
#ifdef USE_ROCM
      static_cast<void>(row_map);
      static_cast<void>(lpt_trace);
      RuntimeCheck(false, "the sampled candidate top-k needs CUDA");
#else
      if (row_map.has_value() && rows <= kBlockSize) {  // longest rows first (topk_candidates_sampled_kernel)
        auto lpt = params;
        lpt.row_map = verify_row_map(row_map.value(), rows, device_);
        if (lpt_trace.has_value()) {  // bench only: int64 [>= rows, 16], the timestamped instantiation
          auto G = SymbolicSize{"lpt_trace_blocks"};
          TensorMatcher({G, 16}).with_dtype<int64_t>().with_device(device_).verify(lpt_trace.value());
          RuntimeCheck(G.unwrap() >= rows, "lpt_trace has fewer rows than the grid");
          lpt.lpt_trace = static_cast<int64_t*>(lpt_trace.value().data_ptr());
          return LaunchKernel(rows, kBlockSize, device)
              .config({.use_pdl = kUsePDL})
              .launch(topk_candidates_sampled_kernel<kUsePDL, true, true, true, kOwner>, lpt);
        }
        return LaunchKernel(rows, kBlockSize, device)
            .config({.use_pdl = kUsePDL})
            .launch(topk_candidates_sampled_kernel<kUsePDL, true, true, false, kOwner>, lpt);
      }
      return LaunchKernel(rows, kBlockSize, device)
          .config({.use_pdl = kUsePDL})
          .launch(topk_candidates_sampled_kernel<kUsePDL, true, false, false, kOwner>, params);
#endif
    }
    LaunchKernel(rows, kBlockSize, device)
        .config({.use_pdl = kUsePDL})
        .launch(topk_candidates_kernel<kUsePDL, true, kOwner>, params);
  }

  /**
   * \brief Packed (DSA extend prefill) variant of `transform_paged`: per-row
   * window inside one batch-global score buffer, page-table output, no plan.
   *
   * `scores` is written in place exactly like `transform_ragged` does, so rows
   * must not overlap and the buffer must have no consumer after this call.
   *
   * `row_to_batch` absent means the page table is indexed by score row; present,
   * it maps each score row onto the table row of the request it belongs to,
   * which is what prefill needs (one request expands into many query rows).
   */
  static void transform_packed(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::TensorView row_starts,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView page_indices,
      const uint32_t page_size,
      const tvm::ffi::Optional<tvm::ffi::TensorView> row_to_batch) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto R = SymbolicSize{"page_table_rows"};
    auto K = SymbolicSize{"topk"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<impl::topk_score_t>()
        .with_device(device_)
        .verify(scores);
    TensorMatcher({B})  // seq_lens
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(seq_lens);
    TensorMatcher({B})  // row_starts
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(row_starts);
    TensorMatcher({R, -1})  // page_table
        .with_strides({-1, 1})
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(page_table);
    TensorMatcher({B, K})  // page_indices
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(page_indices);
    const int32_t* row_to_batch_ptr = nullptr;
    if (row_to_batch.has_value()) {
      TensorMatcher({B})  // row_to_batch
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(row_to_batch.value());
      row_to_batch_ptr = static_cast<const int32_t*>(row_to_batch.value().data_ptr());
    } else {
      RuntimeCheck(R.unwrap() == B.unwrap(), "page_table must have one row per score row unless row_to_batch is given");
    }

    RuntimeCheck(std::has_single_bit(page_size), "page_size must be power of 2");
    RuntimeCheck(S.unwrap() % 4 == 0, "score_stride must be a multiple of 4 (16-byte vectorized load)");
    // The kernel masks the head of each window in place, so overlapping rows
    // would clobber each other.
    RuntimeCheck(S.unwrap() >= L.unwrap(), "scores rows must not overlap");
    const auto topk = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(topk > 0 && topk <= kMaxTopK, "topk must be in (0, 2048]");

    const auto params = TopKPackedParams{
        .scores = static_cast<impl::topk_score_t*>(scores.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .row_starts = static_cast<const int32_t*>(row_starts.data_ptr()),
        .row_to_batch = row_to_batch_ptr,
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .page_indices = static_cast<int32_t*>(page_indices.data_ptr()),
        .score_stride = S.unwrap(),
        .page_table_stride = page_table.stride(0),
        .topk = topk,
        .page_bits = static_cast<uint32_t>(std::countr_zero(page_size)),
    };
    LaunchKernel(static_cast<uint32_t>(B.unwrap()), kBlockSize, device_.unwrap())
        .config({.use_pdl = kUsePDL})
        .launch(topk_packed_kernel<kUsePDL>, params);
  }
};

}  // namespace sglang
