#include <sgl_kernel/deepseek_v4/fp8_utils.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {

struct GlmFp8Output {
  fp8_e4m3_t* codes;
  uint32_t* scales;

  SGL_DEVICE void store(
      const device::AlignedVector<packed_t<bf16_t>, 8>& x, uint32_t row, uint32_t vec, uint32_t width) const {
    using namespace device;
    using namespace deepseek_v4::fp8;
    auto peak = math::abs(x[0]);
#pragma unroll
    for (int j = 1; j < 8; ++j) peak = math::max(peak, math::abs(x[j]));
    auto pair = cast<float2>(warp::reduce_max<8>(peak));
    int exp = cast_to_ue8m0(fmaxf(fmaxf(pair.x, pair.y), 1e-10f) * (1.f / 448.f));
    float inv = inv_scale_ue8m0(exp);
    AlignedVector<fp8x2_e4m3_t, 8> out;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      auto v = cast<float2>(x[j]);
      out[j] = cast<fp8x2_e4m3_t>(float2{v.x * inv, v.y * inv});
    }
    out.store(codes + row * width, vec);
    if (vec % 8 == 0) {
      // MXFP8 128x4 swizzle. Four adjacent 32-column groups share this exponent.
      uint32_t offset = (row / 128 * (width / 128) + vec / 8) * 128 + (row % 32) * 4 + row % 128 / 32;
      scales[offset] = exp * 0x01010101u;
    }
  }
};

// One block quantizes `kRows` rows of 2048 columns.
template <uint32_t kRows>
__global__ void glm_fp8_quant_kernel(
    const bf16_t* input, int64_t stride, uint32_t width, uint32_t num_rows, GlmFp8Output output) {
  uint32_t vec = blockIdx.x * blockDim.x + threadIdx.x;
#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
    const uint32_t row = blockIdx.y * kRows + r;
    if (kRows > 1 && row >= num_rows) return;
    device::AlignedVector<packed_t<bf16_t>, 8> x;
    x.load(input + row * stride, vec);
    output.store(x, row, vec, width);
  }
}

template <uint32_t kRows>
void glm_fp8_quant(tvm::ffi::TensorView input, tvm::ffi::TensorView codes, tvm::ffi::TensorView scales) {
  // All seven K dimensions are multiples of 2048.
  const auto width = static_cast<uint32_t>(input.size(1));
  const auto rows = static_cast<uint32_t>(input.size(0));
  GlmFp8Output output{static_cast<fp8_e4m3_t*>(codes.data_ptr()), static_cast<uint32_t*>(scales.data_ptr())};
  host::LaunchKernel({width / 2048, host::div_ceil(rows, kRows)}, 128, input.device())(
      glm_fp8_quant_kernel<kRows>, static_cast<const bf16_t*>(input.data_ptr()), input.stride(0), width, rows, output);
}

// act_and_mul_kernel<bf16_t, kSiLU, kUsePDL> (BF16 rounding included) followed by glm_fp8_quant_kernel, without the
// BF16 tensor: gate_up [T, 2 * width] -> the operand of [T, width]. Build it with the activation module's flags.
template <uint32_t kRows, bool kUsePDL>
__global__ void glm_fp8_silu_mul_quant_kernel(
    const bf16_t* input, int64_t stride, uint32_t width, uint32_t num_rows, GlmFp8Output output) {
  using namespace device;
  const uint32_t vec = blockIdx.x * blockDim.x + threadIdx.x;
  PDLWaitPrimary<kUsePDL>();
#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
    const uint32_t row = blockIdx.y * kRows + r;
    if (kRows > 1 && row >= num_rows) break;
    AlignedVector<packed_t<bf16_t>, 8> gate, up, x;
    gate.load(input + row * stride, vec);
    up.load(input + row * stride + width, vec);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const auto g = cast<fp32x2_t>(gate[j]);
      const auto u = cast<fp32x2_t>(up[j]);
      x[j] = packed_t<bf16_t>{
          cast<bf16_t>(apply_activation_f32<ActivationKind::kSiLU>(g.x) * u.x),
          cast<bf16_t>(apply_activation_f32<ActivationKind::kSiLU>(g.y) * u.y)};
    }
    output.store(x, row, vec, width);
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <uint32_t kRows, bool kUsePDL>
void glm_fp8_silu_mul_quant(tvm::ffi::TensorView input, tvm::ffi::TensorView codes, tvm::ffi::TensorView scales) {
  const auto width = static_cast<uint32_t>(input.size(1) / 2);
  const auto rows = static_cast<uint32_t>(input.size(0));
  if (rows == 0) return;
  GlmFp8Output output{static_cast<fp8_e4m3_t*>(codes.data_ptr()), static_cast<uint32_t*>(scales.data_ptr())};
  host::LaunchKernel({width / 2048, host::div_ceil(rows, kRows)}, 128, input.device())
      .enable_pdl(kUsePDL)(
          glm_fp8_silu_mul_quant_kernel<kRows, kUsePDL>,
          static_cast<const bf16_t*>(input.data_ptr()),
          input.stride(0),
          width,
          rows,
          output);
}

struct GlmNormParams : RMSNormParams {
  GlmFp8Output extra;
};

template <int64_t kDim, RMSNormMode mode, uint32_t threads, uint32_t rows, bool pdl>
void glm_fp8_norm(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView output,
    tvm::ffi::Optional<tvm::ffi::TensorView> residual,
    tvm::ffi::TensorView codes,
    tvm::ffi::TensorView scales,
    float eps) {
  using Tile = RMSNormTile<bf16_t, kDim, 32, threads, rows>;
  GlmNormParams params{};
  params.input = input.data_ptr();
  params.input_stride = input.stride(0);
  params.weight = weight.data_ptr();
  params.output = output.data_ptr();
  params.output_stride = output.stride(0);
  if constexpr (mode == FUSED_ADD) {
    params.residual = residual.value().data_ptr();
    params.residual_stride = residual.value().stride(0);
  }
  params.num_tokens = input.size(0);
  params.eps = eps;
  params.extra = {static_cast<fp8_e4m3_t*>(codes.data_ptr()), static_cast<uint32_t*>(scales.data_ptr())};
  host::LaunchKernel(host::div_ceil(params.num_tokens, rows), Tile::kNumThreads, input.device())
      .enable_pdl(pdl)(rmsnorm_kernel<Tile, mode, false, pdl, GlmNormParams>, params);
}

}  // namespace sglang
