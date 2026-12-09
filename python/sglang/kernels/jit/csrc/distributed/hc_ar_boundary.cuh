// A TP all-reduce folded into the decode HC boundary kernel of the macro path
// (hc_combine_norm_gate): one kernel per write-back in place of the all-reduce
// launch followed by hc_combine_norm_gate (SGLANG_AF_ARFOLD).
//
//   y               = all_reduce(stage(row))   (1shot lamport push over the CustomAllReduceV2 plane)
//   stage(row)      = input[row]                                   (kTopK == 0: a plain TP partial)
//                   | bf16(gate_sh * shared + bf16(finalize(row)))  (kTopK > 0: moe_finalize_shared_gate)
//   gate[b]         = 2 * sigmoid(sum_s partials_in[row, s, b] / 4)
//   combined        = bf16(residual[b] + gate[b] * y)
//   normalized      = bf16(combined * rsqrt(mean_b(combined^2) + eps) * (1 + w[b]))
//   partials_out[2b + p, c] = dot(normalized[b, half p], inject[c, b, half p])    (kGate)
//
// Bits: the stage is all_reduce_fusion.cuh's finalize_vec (or the plain load),
// the push / poll / rank-order fp32 reduce / one bf16 rounding are the 1shot
// push kernel's (as in hc_all_reduce_combine_norm.cuh), and the epilogue is
// hc_combine_norm_gate_kernel's arithmetic: the same per-thread 16-element
// slices, warp order of the square sum and per-part gate dots (threads outside
// a part contribute exact zeros, as there). The rank-order sum equals the
// MNNVL one-shot and TRT Lamport TP sums the unfused chain may use (up to the
// sign of an exact zero).
//
// Geometry and push-plane protocol: hc_all_reduce_combine_norm.cuh (one 4-CTA
// cluster per row, cluster rank = branch, each CTA stages and reduces a quarter
// row and hands it to the other three through distributed shared memory; one
// phase counter per row cluster plus a trailing bumper cluster).
#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tile.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/ptx.cuh>

#include <cooperative_groups.h>
#include <cstdint>

namespace sglang {

namespace hc_arb {

inline constexpr uint32_t kHidden = 2560;
inline constexpr uint32_t kBranches = 4;
inline constexpr uint32_t kRow = kBranches * kHidden;
inline constexpr uint32_t kSplit = 8;
inline constexpr uint32_t kParts = 2;
inline constexpr uint32_t kThreads = 160;
inline constexpr uint32_t kWarps = kThreads / 32;
inline constexpr uint32_t kPartThreads = kThreads / kParts;
inline constexpr uint32_t kRowVecs = kHidden / 8;
inline constexpr uint32_t kVecsPerCta = kRowVecs / kBranches;
inline constexpr uint32_t kMaxRows = 16;
inline constexpr uint32_t kTriggerEntry = 0;
inline constexpr uint32_t kTriggerWait = 1;
inline constexpr uint32_t kTriggerReduced = 2;
static_assert(kThreads * 16 == kHidden, "thread t owns elements [16t, 16t + 16) of a branch");
static_assert(kBranches * kParts == kSplit, "one gate partial slot per (branch, part)");

SGL_DEVICE void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory");
}

SGL_DEVICE void cluster_wait() {
  asm volatile("barrier.cluster.wait;" ::: "memory");
}

}  // namespace hc_arb

template <uint32_t kWorldSize, typename WeightT>
struct HcArBoundaryParams {
  MoeFinalizeAllReduceParams<kWorldSize, WeightT> fin;  // finalize_vec's inputs (kTopK > 0)
  const bf16_t* input;        // [rows, 2560] this rank's partial (kTopK == 0)
  const bf16_t* residual;     // [rows, 4 * 2560]
  const float* partials_in;   // [rows, 8, 4]
  const bf16_t* norm_weight;  // [4 * 2560]
  const bf16_t* inject;       // [4, 4 * 2560] (kGate)
  bf16_t* combined;           // [rows, 4 * 2560]
  bf16_t* normalized;         // [rows, 4 * 2560]
  float* partials_out;        // [rows, 8, 4] (kGate)
  float eps;
  uint32_t rank;
  uint32_t num_rows;
  uint32_t num_push_counters;
  uint32_t trigger;
  PushWorkSpace<kWorldSize> ws;
};

template <uint32_t kWorldSize, bool kUsePDL, uint32_t kTopK, typename WeightT, bool kGate>
__global__ __launch_bounds__(hc_arb::kThreads) __cluster_dims__(1, hc_arb::kBranches, 1)
    void hc_ar_boundary_kernel(const __grid_constant__ HcArBoundaryParams<kWorldSize, WeightT> params) {
  namespace cg = cooperative_groups;
  using namespace device;
  using namespace hc_arb;
  using BFloat16x2 = packed_t<bf16_t>;
  using Storage = AlignedVector<BFloat16x2, 8>;

  const uint32_t tid = threadIdx.x;
  const uint32_t row = blockIdx.x;
  const uint32_t branch = blockIdx.y;
  const uint32_t warp_id = tid / kWarpThreads;
  const uint32_t lane = tid % kWarpThreads;
  if (params.trigger == kTriggerEntry) PDLTriggerSecondary<kUsePDL>();

  if (row == params.num_rows) {
    PDLWaitPrimary<kUsePDL>();
    if (branch == 0) {
      const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};
      __syncthreads();
      epoch.unsafe_flip_range(row, params.num_push_counters);
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }
  __shared__ uint4 reduced_raw[kRowVecs];
  const auto reduced_row = reinterpret_cast<StageVec*>(reduced_raw);
  __shared__ float warp_sums[kWarpThreads];
  __shared__ float gate_sums[kParts][kBranches][kWarps];
  const auto gmem = tile::Memory<Storage>::cta(kThreads);
  const int64_t branch_offset = (static_cast<int64_t>(row) * kBranches + branch) * kHidden;

  // Constants: no producer writes them.
  const auto weight_values = gmem.load(params.norm_weight + branch * kHidden, 0);
  Storage inject_values[kBranches];
  if constexpr (kGate) {
#pragma unroll
    for (uint32_t c = 0; c < kBranches; ++c) {
      inject_values[c] = gmem.load(params.inject + c * kRow + branch * kHidden, 0);
    }
  }

  PDLWaitPrimary<kUsePDL>();
  if (params.trigger == kTriggerWait) PDLTriggerSecondary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};
  const uint32_t r = params.rank;
  const bool reduces = tid < kVecsPerCta;
  const uint32_t hvec = branch * kVecsPerCta + tid;
  const uint32_t vid = row * kRowVecs + hvec;

  if (reduces) {
    StageVec staged;
    if constexpr (kTopK == 0) {
      staged.load(params.input + static_cast<int64_t>(row) * kHidden, hvec);
    } else {
      staged = finalize_vec<kHidden, kTopK, /*kHasShared=*/true, kUsePDL, kWorldSize, WeightT, /*kGatedShared=*/true>(
          params.fin, row, hvec);
    }
    Lamport::clear_pos_zero(staged.data());
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      ptx::st_relaxed_16B(staged, epoch.slot_ptr(/*dst=*/i, /*src=*/r), vid);
    }
  }
  cluster_arrive_relaxed();

  const auto residual_values = gmem.load(params.residual + branch_offset, 0);
  float total = 0.0f;
#pragma unroll
  for (uint32_t split = 0; split < kSplit; ++split) {
    total += params.partials_in[(row * kSplit + split) * kBranches + branch];
  }
  const float gate = 2.0f / (1.0f + math::exp(-total / kBranches));

  cluster_wait();

  const auto cluster = cg::this_cluster();
  if (reduces) {
    StageVec vec[kWorldSize];
    do {
      bool has_zero = false;
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        ptx::ld_relaxed_16B(vec[i], epoch.slot_ptr(/*dst=*/r, /*src=*/i), vid);
      }
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        has_zero |= Lamport::has_pos_zero(vec[i].data());
      }
      if (!has_zero) break;
    } while (true);
    const auto out_vec = reduce_vec(vec);
#pragma unroll
    for (uint32_t c = 0; c < kBranches; ++c) {
      *cluster.map_shared_rank(&reduced_row[hvec], c) = out_vec;
    }
  }
  cluster.sync();
  PDLTriggerSecondary<kUsePDL>();

  // hc_combine_norm_gate_kernel's epilogue on the reduced row
  Storage block_values;
  reinterpret_cast<StageVec*>(&block_values)[0] = reduced_row[2 * tid];
  reinterpret_cast<StageVec*>(&block_values)[1] = reduced_row[2 * tid + 1];
  Storage combined;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const auto [rx, ry] = cast<fp32x2_t>(residual_values[i]);
    const auto [yx, yy] = cast<fp32x2_t>(block_values[i]);
    combined[i] = cast<BFloat16x2>(fp32x2_t{rx + gate * yx, ry + gate * yy});
  }
  float sum = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const auto [x, y] = cast<fp32x2_t>(combined[i]);
    sum += x * x + y * y;
  }
  sum = warp::reduce_sum(sum);
  warp_sums[warp_id] = sum;
  __syncthreads();
  if (warp_id == 0) {
    const float local_sum = tid < kWarps ? warp_sums[tid] : 0.0f;
    sum = warp::reduce_sum(local_sum);
    warp_sums[tid] = math::rsqrt(sum / kHidden + params.eps);
  }
  __syncthreads();
  const float inv_rms = warp_sums[warp_id];
  Storage normalized;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const auto [x, y] = cast<fp32x2_t>(combined[i]);
    const auto [wx, wy] = cast<fp32x2_t>(weight_values[i]);
    normalized[i] = cast<BFloat16x2>(fp32x2_t{x * inv_rms * (1.0f + wx), y * inv_rms * (1.0f + wy)});
  }
  gmem.store(params.combined + branch_offset, combined, 0);
  gmem.store(params.normalized + branch_offset, normalized, 0);

  if constexpr (kGate) {
    const uint32_t my_part = tid / kPartThreads;
    float dots[kParts][kBranches];
#pragma unroll
    for (uint32_t p = 0; p < kParts; ++p) {
#pragma unroll
      for (uint32_t c = 0; c < kBranches; ++c) dots[p][c] = 0.0f;
    }
#pragma unroll
    for (uint32_t p = 0; p < kParts; ++p) {
      if (p != my_part) continue;
#pragma unroll
      for (uint32_t i = 0; i < 8; ++i) {
        const auto [nx, ny] = cast<fp32x2_t>(normalized[i]);
#pragma unroll
        for (uint32_t c = 0; c < kBranches; ++c) {
          const auto [wx, wy] = cast<fp32x2_t>(inject_values[c][i]);
          dots[p][c] += nx * wx + ny * wy;
        }
      }
    }
#pragma unroll
    for (uint32_t p = 0; p < kParts; ++p) {
#pragma unroll
      for (uint32_t c = 0; c < kBranches; ++c) dots[p][c] = warp::reduce_sum(dots[p][c]);
    }
    if (lane == 0) {
#pragma unroll
      for (uint32_t p = 0; p < kParts; ++p) {
#pragma unroll
        for (uint32_t c = 0; c < kBranches; ++c) gate_sums[p][c][warp_id] = dots[p][c];
      }
    }
    __syncthreads();
    if (tid < kParts) {
      float sums[kBranches];
#pragma unroll
      for (uint32_t c = 0; c < kBranches; ++c) {
        sums[c] = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < kWarps; ++w) sums[c] += gate_sums[tid][c][w];
      }
      const fp32x4_t partial{sums[0], sums[1], sums[2], sums[3]};
      reinterpret_cast<fp32x4_t*>(params.partials_out)[row * kSplit + branch * kParts + tid] = partial;
    }
  }

  // re-establish the empty markers for the next same-phase round
  if (reduces) {
    StageVec zero_vec;
    Lamport::fill_pos_zero(zero_vec.data());
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      ptx::st_global_16B(zero_vec, epoch.slot_ptr(/*dst=*/r, /*src=*/i), vid);
    }
  }
  if (branch == 0) epoch.flip();
}

template <uint32_t kWorldSize, bool kUsePDL, uint32_t kTopK>
struct HcArBoundary {
  using TensorView = tvm::ffi::TensorView;

  template <typename WeightT, bool kGate>
  static void launch(
      host::distributed::CommunicatorRef ref,
      std::optional<TensorView> input,
      std::optional<TensorView> gemm2_out,
      std::optional<TensorView> permuted_idx,
      std::optional<TensorView> expert_weights,
      std::optional<TensorView> shared_output,
      std::optional<TensorView> shared_gate,
      TensorView residual,
      TensorView partials_in,
      TensorView norm_weight,
      std::optional<TensorView> inject,
      TensorView combined,
      TensorView normalized,
      std::optional<TensorView> partials_out,
      double eps,
      int64_t trigger) {
    using namespace host;
    using namespace hc_arb;
    const auto& comm = *ref.get();
    const auto& push = comm.get_push_obj();
    CHECK_HOST(push.world_size == kWorldSize)
        << "communicator holds " << push.world_size << " ranks, kernel built for " << kWorldSize;

    auto M = SymbolicSize{"rows"};
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    TensorMatcher({M, kRow})
        .with_strides({kRow, 1})
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(device)
        .verify(residual)
        .verify(combined)
        .verify(normalized);
    TensorMatcher({M, kSplit, kBranches})
        .with_strides({kSplit * kBranches, kBranches, 1})
        .with_dtype<fp32_t>()
        .with_device<kDLCUDA>(device)
        .verify(partials_in);
    TensorMatcher({kRow}).with_strides({1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(norm_weight);
    CHECK_HOST(inject.has_value() == kGate && partials_out.has_value() == kGate) << "inject and partials_out go together";
    if constexpr (kGate) {
      TensorMatcher({M, kSplit, kBranches})
          .with_strides({kSplit * kBranches, kBranches, 1})
          .with_dtype<fp32_t>()
          .with_device<kDLCUDA>(device)
          .verify(partials_out.value());
      TensorMatcher({kBranches, kRow})
          .with_strides({kRow, 1})
          .with_dtype<bf16_t>()
          .with_device<kDLCUDA>(device)
          .verify(inject.value());
      CHECK_HOST(reinterpret_cast<uintptr_t>(inject.value().data_ptr()) % 32 == 0) << "inject must be 32B aligned";
      CHECK_HOST(reinterpret_cast<uintptr_t>(partials_out.value().data_ptr()) % 16 == 0) << "partials_out alignment";
    }
    const auto num_rows = static_cast<uint32_t>(M.unwrap());
    CHECK_HOST(num_rows > 0 && num_rows <= kMaxRows) << "rows = " << num_rows << " outside 1.." << kMaxRows;

    MoeFinalizeAllReduceParams<kWorldSize, WeightT> fin{};
    const bf16_t* input_ptr = nullptr;
    if constexpr (kTopK == 0) {
      TensorMatcher({M, kHidden})
          .with_strides({kHidden, 1})
          .with_dtype<bf16_t>()
          .with_device<kDLCUDA>(device)
          .verify(input.value());
      input_ptr = static_cast<const bf16_t*>(input.value().data_ptr());
      CHECK_HOST(reinterpret_cast<uintptr_t>(input_ptr) % 16 == 0) << "input must be 16B aligned";
    } else {
      auto P = SymbolicSize{"permuted_rows"};
      auto TK = SymbolicSize{"expanded_rows"};
      TensorMatcher({P, kHidden})
          .with_strides({kHidden, 1})
          .with_dtype<bf16_t>()
          .with_device<kDLCUDA>(device)
          .verify(gemm2_out.value());
      TensorMatcher({M, kTopK})
          .with_strides({kTopK, 1})
          .with_dtype<WeightT>()
          .template with_device<kDLCUDA>(device)
          .verify(expert_weights.value());
      TK.set_value(M.unwrap() * kTopK);
      TensorMatcher({TK}).with_strides({1}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(
          permuted_idx.value());
      TensorMatcher({M, kHidden})
          .with_strides({kHidden, 1})
          .with_dtype<bf16_t>()
          .with_device<kDLCUDA>(device)
          .verify(shared_output.value());
      TensorMatcher({M}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(shared_gate.value());
      fin.gemm2 = static_cast<const bf16_t*>(gemm2_out.value().data_ptr());
      fin.idx = static_cast<const int32_t*>(permuted_idx.value().data_ptr());
      fin.weights = static_cast<const WeightT*>(expert_weights.value().data_ptr());
      fin.shared = static_cast<const bf16_t*>(shared_output.value().data_ptr());
      fin.shared_gate = static_cast<const float*>(shared_gate.value().data_ptr());
      CHECK_HOST(reinterpret_cast<uintptr_t>(fin.gemm2) % 16 == 0 && reinterpret_cast<uintptr_t>(fin.shared) % 16 == 0)
          << "finalize inputs must be 16B aligned";
    }
    for (const auto* ptr : {residual.data_ptr(), combined.data_ptr(), normalized.data_ptr(), norm_weight.data_ptr()}) {
      CHECK_HOST(reinterpret_cast<uintptr_t>(ptr) % 32 == 0) << "tensors must be 32B aligned";
    }
    const int64_t nbytes = int64_t(num_rows) * kHidden * sizeof(bf16_t);
    CHECK_HOST(nbytes <= push.slot_bytes)
        << nbytes << " bytes exceed the " << push.slot_bytes << "-byte push slot of the plane";
    CHECK_HOST(num_rows <= push.num_blocks)
        << "rows = " << num_rows << " exceeds the " << push.num_blocks << " push phase counters of the plane";
    CHECK_HOST(trigger == kTriggerEntry || trigger == kTriggerWait || trigger == kTriggerReduced) << trigger;
    const uint32_t num_clusters = num_rows + (num_rows < push.num_blocks ? 1 : 0);

    const auto params = HcArBoundaryParams<kWorldSize, WeightT>{
        .fin = fin,
        .input = input_ptr,
        .residual = static_cast<const bf16_t*>(residual.data_ptr()),
        .partials_in = static_cast<const float*>(partials_in.data_ptr()),
        .norm_weight = static_cast<const bf16_t*>(norm_weight.data_ptr()),
        .inject = kGate ? static_cast<const bf16_t*>(inject.value().data_ptr()) : nullptr,
        .combined = static_cast<bf16_t*>(combined.data_ptr()),
        .normalized = static_cast<bf16_t*>(normalized.data_ptr()),
        .partials_out = kGate ? static_cast<float*>(partials_out.value().data_ptr()) : nullptr,
        .eps = static_cast<float>(eps),
        .rank = push.rank,
        .num_rows = num_rows,
        .num_push_counters = push.num_blocks,
        .trigger = static_cast<uint32_t>(trigger),
        .ws = push.get_workspace<kWorldSize>(nbytes),
    };
    // __cluster_dims__(1, 4, 1) is compiled in: a plain launch forms the clusters along y
    LaunchKernel(dim3(num_clusters, kBranches), kThreads, residual.device())
        .enable_pdl(kUsePDL)(hc_ar_boundary_kernel<kWorldSize, kUsePDL, kTopK, WeightT, kGate>, params);
  }

  // A plain TP partial: [rows, 2560] bf16. inject / partials_out given = the gate epilogue.
  static void plain(
      host::distributed::CommunicatorRef ref,
      TensorView input,
      TensorView residual,
      TensorView partials_in,
      TensorView norm_weight,
      std::optional<TensorView> inject,
      TensorView combined,
      TensorView normalized,
      std::optional<TensorView> partials_out,
      double eps,
      int64_t trigger) {
    using Plain = HcArBoundary<kWorldSize, kUsePDL, 0>;
    auto fn = inject.has_value() ? &Plain::template launch<bf16_t, true> : &Plain::template launch<bf16_t, false>;
    fn(ref, input, std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt, residual, partials_in,
       norm_weight, inject, combined, normalized, partials_out, eps, trigger);
  }

  // The deferred MoE output (moe_finalize_shared_gate's stage), then the sum.
  template <typename WeightT>
  static void moe(
      host::distributed::CommunicatorRef ref,
      TensorView gemm2_out,
      TensorView permuted_idx,
      TensorView expert_weights,
      TensorView shared_output,
      TensorView shared_gate,
      TensorView residual,
      TensorView partials_in,
      TensorView norm_weight,
      std::optional<TensorView> inject,
      TensorView combined,
      TensorView normalized,
      std::optional<TensorView> partials_out,
      double eps,
      int64_t trigger) {
    static_assert(kTopK > 0);
    auto fn = inject.has_value() ? &launch<WeightT, true> : &launch<WeightT, false>;
    fn(ref, std::nullopt, gemm2_out, permuted_idx, expert_weights, shared_output, shared_gate, residual, partials_in,
       norm_weight, inject, combined, normalized, partials_out, eps, trigger);
  }
};

}  // namespace sglang
