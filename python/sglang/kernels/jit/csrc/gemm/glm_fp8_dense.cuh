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

__global__ void glm_fp8_quant_kernel(const bf16_t* input, int64_t stride, uint32_t width, GlmFp8Output output) {
  uint32_t vec = blockIdx.x * blockDim.x + threadIdx.x;
  device::AlignedVector<packed_t<bf16_t>, 8> x;
  x.load(input + blockIdx.y * stride, vec);
  output.store(x, blockIdx.y, vec, width);
}

void glm_fp8_quant(tvm::ffi::TensorView input, tvm::ffi::TensorView codes, tvm::ffi::TensorView scales) {
  // All seven K dimensions are multiples of 2048.
  const auto width = static_cast<uint32_t>(input.size(1));
  GlmFp8Output output{static_cast<fp8_e4m3_t*>(codes.data_ptr()), static_cast<uint32_t*>(scales.data_ptr())};
  host::LaunchKernel({width / 2048, static_cast<uint32_t>(input.size(0))}, 128, input.device())(
      glm_fp8_quant_kernel, static_cast<const bf16_t*>(input.data_ptr()), input.stride(0), width, output);
}

struct GlmNormParams : RMSNormParams {
  GlmFp8Output extra;
};

template <RMSNormMode mode, uint32_t threads, bool pdl>
void glm_fp8_norm(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView output,
    tvm::ffi::Optional<tvm::ffi::TensorView> residual,
    tvm::ffi::TensorView codes,
    tvm::ffi::TensorView scales,
    float eps) {
  using Tile = RMSNormTile<bf16_t, 6144, 32, threads, 1>;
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
  host::LaunchKernel(params.num_tokens, threads, input.device())
      .enable_pdl(pdl)(rmsnorm_kernel<Tile, mode, false, pdl, GlmNormParams>, params);
}

}  // namespace sglang
