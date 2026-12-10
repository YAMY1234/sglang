#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/tile.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {

struct L44AddGroupedGemmaRMSNormParams {
  void* hidden;  // [M, G * kGroupSize]: x on entry, x + addend[row] (bf16-rounded) on exit
  const void* __restrict__ addend;  // [M, kGroupSize], broadcast over the G groups of a row
  const void* __restrict__ weight;
  void* output;
  uint32_t num_groups;
  float eps;
};

/**
 * SGLANG_L44_ELFOLD: the MTP input fusion's broadcast residual add (fc_embedding(e) over the hc streams
 * of fc_hidden(h)) folded into the first hc read's grouped_gemma_rmsnorm. The sum is rounded to the
 * element type exactly as torch's add, stored back, and normalized from the rounded values with
 * grouped_gemma_rmsnorm_kernel's loads, reduction order and epilogue, so both outputs are bit-identical.
 */
template <int64_t kGroupSize, bool kUsePDL, typename Float>
__global__ __launch_bounds__(kGroupSize / 16) void l44_add_grouped_gemma_rmsnorm_kernel(
    const L44AddGroupedGemmaRMSNormParams __grid_constant__ params) {
  using namespace device;
  using Float2 = packed_t<Float>;
#if SGL_ARCH_BLACKWELL_OR_GREATER
  using Storage = AlignedVector<Float2, 8>;
  constexpr uint32_t kNumLoads = 1;
#else
  using Storage = AlignedVector<Float2, 4>;
  constexpr uint32_t kNumLoads = 2;
#endif
  constexpr uint32_t kVecLen = kNumLoads == 1 ? 8 : 4;
  constexpr auto kNumThreads = kGroupSize / 16;
  constexpr auto kNumWarps = kNumThreads / kWarpThreads;

  const uint32_t bid = blockIdx.x;
  const uint32_t group = bid % params.num_groups;
  const uint32_t row = bid / params.num_groups;
  const auto gmem = tile::Memory<Storage>::cta(kNumThreads);
  __shared__ float smem[kWarpThreads];

  PDLWaitPrimary<kUsePDL>();

  const auto hidden_ptr = pointer::offset<Float>(params.hidden, static_cast<int64_t>(bid) * kGroupSize);
  const auto addend_ptr = pointer::offset<Float>(params.addend, static_cast<int64_t>(row) * kGroupSize);
  const auto output_ptr = pointer::offset<Float>(params.output, static_cast<int64_t>(bid) * kGroupSize);
  const auto weight_ptr = pointer::offset<Float>(params.weight, static_cast<int64_t>(group) * kGroupSize);

  Storage input_vec[kNumLoads];
  Storage weight_vec[kNumLoads];
#pragma unroll
  for (uint32_t j = 0; j < kNumLoads; ++j) {
    const Storage x_vec = gmem.load(hidden_ptr, j);
    const Storage a_vec = gmem.load(addend_ptr, j);
    weight_vec[j] = gmem.load(weight_ptr, j);
#pragma unroll
    for (uint32_t i = 0; i < kVecLen; ++i) {
      const auto [xx, xy] = cast<fp32x2_t>(x_vec[i]);
      const auto [ax, ay] = cast<fp32x2_t>(a_vec[i]);
      input_vec[j][i] = cast<Float2>(fp32x2_t{xx + ax, xy + ay});
    }
    gmem.store(hidden_ptr, input_vec[j], j);
  }

  float sum_of_squares = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < kNumLoads; ++j) {
#pragma unroll
    for (uint32_t i = 0; i < kVecLen; ++i) {
      const auto [x, y] = cast<fp32x2_t>(input_vec[j][i]);
      sum_of_squares += x * x + y * y;
    }
  }

  sum_of_squares = warp::reduce_sum(sum_of_squares);
  float norm_factor;
  if constexpr (kNumWarps == 1) {
    norm_factor = math::rsqrt(sum_of_squares / kGroupSize + params.eps);
  } else {
    const auto warp_id = threadIdx.x / kWarpThreads;
    smem[warp_id] = sum_of_squares;
    __syncthreads();
    if (warp_id == 0) {
      const auto tx = threadIdx.x;
      const auto local_sum = tx < kNumWarps ? smem[tx] : 0.0f;
      sum_of_squares = warp::reduce_sum(local_sum);
      smem[tx] = math::rsqrt(sum_of_squares / kGroupSize + params.eps);
    }
    __syncthreads();
    norm_factor = smem[warp_id];
  }

#pragma unroll
  for (uint32_t j = 0; j < kNumLoads; ++j) {
    Storage output_vec;
#pragma unroll
    for (uint32_t i = 0; i < kVecLen; ++i) {
      const auto [ix, iy] = cast<fp32x2_t>(input_vec[j][i]);
      const auto [wx, wy] = cast<fp32x2_t>(weight_vec[j][i]);
      output_vec[i] = cast<Float2>(fp32x2_t{ix * norm_factor * (1.0f + wx), iy * norm_factor * (1.0f + wy)});
    }
    gmem.store(output_ptr, output_vec, j);
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kGroupSize, bool kUsePDL, typename DType>
struct L44AddGroupedGemmaRMSNormKernel {
  static_assert(sizeof(DType) == 2, "only 2-byte dtypes");
  static_assert(kGroupSize % 512 == 0, "kGroupSize must be a multiple of 512");
  static constexpr auto kernel = l44_add_grouped_gemma_rmsnorm_kernel<kGroupSize, kUsePDL, DType>;
  static constexpr auto kBlockSize = static_cast<uint32_t>(kGroupSize / 16);

  // hidden [M, H] (updated in place), addend [M, kGroupSize], weight [H], output [M, H]; all contiguous.
  static void
  run(const tvm::ffi::TensorView hidden,
      const tvm::ffi::TensorView addend,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView output,
      float eps) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    auto G = SymbolicSize{"group_size"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M, H}).with_dtype<DType>().with_device(device).verify(hidden);
    TensorMatcher({M, G}).with_dtype<DType>().with_device(device).verify(addend);
    TensorMatcher({H}).with_dtype<DType>().with_device(device).verify(weight);
    TensorMatcher({M, H}).with_dtype<DType>().with_device(device).verify(output);

    const int64_t hidden_size = H.unwrap();
    CHECK_HOST(G.unwrap() == kGroupSize) << "l44_add_grouped_gemma_rmsnorm: addend width must equal group_size";
    CHECK_HOST(hidden_size % kGroupSize == 0) << "l44_add_grouped_gemma_rmsnorm: hidden_size % group_size != 0";

    const auto params = L44AddGroupedGemmaRMSNormParams{
        .hidden = hidden.data_ptr(),
        .addend = addend.data_ptr(),
        .weight = weight.data_ptr(),
        .output = output.data_ptr(),
        .num_groups = static_cast<uint32_t>(hidden_size / kGroupSize),
        .eps = eps,
    };

    const auto num_tokens = static_cast<uint32_t>(M.unwrap());
    const uint32_t num_blocks = num_tokens * params.num_groups;
    if (num_blocks == 0) return;
    LaunchKernel(num_blocks, kBlockSize, device.unwrap())  //
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
