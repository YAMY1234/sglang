#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

// Gemma fused add + RMSNorm whose output is also quantized to FP8 with 1x128
// groups and column-major fp32 scales (the DeepGEMM block-FP8 input). The norm
// repeats flashinfer's CuTe DSL FusedAddRMSNormKernel (what gemma_fused_add_rmsnorm
// runs on SM90): 64 threads per row, 8-wide vectors at column b * 512 + t * 8,
// the same thread-local, warp and cross-warp reduction order. The quantization
// repeats per_token_group_quant.

namespace sglang {

struct GemmaAddRMSNormGroupQuantParams {
  bf16_t* __restrict__ input;         // [N, D]; the bf16 norm output overwrites it
  bf16_t* __restrict__ residual;      // [N, D]; residual += input
  const bf16_t* __restrict__ weight;  // [D]; applied as (1 + weight)
  __nv_fp8_e4m3* __restrict__ q;      // [N, D]
  float* __restrict__ scale;          // scale of (token t, group g) at scale[g * scale_stride + t]
  int64_t input_stride;
  int64_t residual_stride;
  int64_t q_stride;
  int64_t scale_stride;
  uint32_t num_tokens;
  float eps;
};

SGL_DEVICE float rsqrt_approx(float x) {
  float y;
  asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

constexpr uint32_t kThreadsPerRow = 64;
constexpr uint32_t kRowsPerCTA = 4;

// bf16 <-> fp32 on packed words, without taking register addresses (keeps them out of local memory)
SGL_DEVICE uint32_t word(const uint4& v, uint32_t k) {
  return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w;
}
SGL_DEVICE float bf16_at(const uint4& v, uint32_t j) {
  const uint32_t w = word(v, j / 2);
  return __uint_as_float(j % 2 == 0 ? w << 16 : w & 0xffff0000u);
}
SGL_DEVICE uint32_t pack_bf16(float lo, float hi) {
  return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(lo))) |
         (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(hi))) << 16);
}

template <int64_t kDim, bool kWriteBf16>
__global__ void gemma_add_rmsnorm_group_quant_kernel(const __grid_constant__ GemmaAddRMSNormGroupQuantParams p) {
  constexpr uint32_t kVec = 8;
  constexpr uint32_t kBlocks = kDim / (kVec * kThreadsPerRow);
  const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const uint32_t t = threadIdx.x % kThreadsPerRow;
  const uint32_t row_in_cta = threadIdx.x / kThreadsPerRow;
  const uint32_t row = blockIdx.x * kRowsPerCTA + row_in_cta;
  const bool valid = row < p.num_tokens;
  __shared__ float red[kRowsPerCTA][kThreadsPerRow / 32];

  uint4 in_raw[kBlocks], res_raw[kBlocks];
#pragma unroll
  for (uint32_t b = 0; b < kBlocks; b++) {
    const int64_t col = b * kVec * kThreadsPerRow + t * kVec;
    in_raw[b] = res_raw[b] = make_uint4(0, 0, 0, 0);
    if (valid) {
      in_raw[b] = *reinterpret_cast<const uint4*>(p.input + row * p.input_stride + col);
      res_raw[b] = *reinterpret_cast<const uint4*>(p.residual + row * p.residual_stride + col);
    }
  }
  // h = fp32(x) + fp32(residual), recomputed where needed. CuTe's thread-local
  // reduce runs in fragment order and is contracted to FMA.
  float sum_sq = 0.f;
#pragma unroll
  for (uint32_t b = 0; b < kBlocks; b++) {
    uint32_t out[4];
#pragma unroll
    for (uint32_t k = 0; k < 4; k++) {
      const float h0 = __fadd_rn(bf16_at(in_raw[b], 2 * k), bf16_at(res_raw[b], 2 * k));
      const float h1 = __fadd_rn(bf16_at(in_raw[b], 2 * k + 1), bf16_at(res_raw[b], 2 * k + 1));
      sum_sq = __fmaf_rn(h0, h0, sum_sq);
      sum_sq = __fmaf_rn(h1, h1, sum_sq);
      out[k] = pack_bf16(h0, h1);
    }
    if (valid) {
      const int64_t col = b * kVec * kThreadsPerRow + t * kVec;
      *reinterpret_cast<uint4*>(p.residual + row * p.residual_stride + col) = make_uint4(out[0], out[1], out[2], out[3]);
    }
  }

#pragma unroll
  for (uint32_t o = 1; o < 32; o *= 2) sum_sq = __fadd_rn(sum_sq, __shfl_xor_sync(0xffffffff, sum_sq, o));
  if (lane == 0) red[row_in_cta][warp % (kThreadsPerRow / 32)] = sum_sq;
  __syncthreads();
  float v = lane < kThreadsPerRow / 32 ? red[row_in_cta][lane] : 0.f;
#pragma unroll
  for (uint32_t o = 1; o < 32; o *= 2) v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, o));
  const float rstd = rsqrt_approx(__fadd_rn(__fdiv_rn(v, float(kDim)), p.eps));
  if (!valid) return;

  constexpr float kFp8Max = 448.f;
#pragma unroll
  for (uint32_t b = 0; b < kBlocks; b++) {
    const int64_t col = b * kVec * kThreadsPerRow + t * kVec;
    const uint4 w_raw = *reinterpret_cast<const uint4*>(p.weight + col);
    float y[kVec];
    uint32_t y_packed[4];
    float amax = 0.f;
#pragma unroll
    for (uint32_t k = 0; k < 4; k++) {
#pragma unroll
      for (uint32_t e = 0; e < 2; e++) {
        const uint32_t j = 2 * k + e;
        const float h = __fadd_rn(bf16_at(in_raw[b], j), bf16_at(res_raw[b], j));
        y[j] = __bfloat162float(__float2bfloat16(__fmul_rn(__fmul_rn(h, rstd), __fadd_rn(bf16_at(w_raw, j), 1.f))));
        amax = fmaxf(amax, fabsf(y[j]));
      }
      y_packed[k] = pack_bf16(y[2 * k], y[2 * k + 1]);
    }
    if constexpr (kWriteBf16) {
      *reinterpret_cast<uint4*>(p.input + row * p.input_stride + col) =
          make_uint4(y_packed[0], y_packed[1], y_packed[2], y_packed[3]);
    }
    // 1x128 group = 16 lanes of one 8-wide block (a half warp)
#pragma unroll
    for (uint32_t o = 8; o > 0; o /= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    amax = fmaxf(amax, 1e-10f);
    const float quant_scale = __fdividef(kFp8Max, amax);
    uint32_t q_lo = 0, q_hi = 0;
#pragma unroll
    for (uint32_t k = 0; k < 4; k++) {
      const __nv_fp8x2_e4m3 q2(make_float2(y[2 * k] * quant_scale, y[2 * k + 1] * quant_scale));
      const uint32_t bits = static_cast<uint32_t>(q2.__x);
      if (k < 2) q_lo |= bits << (16 * k);
      else q_hi |= bits << (16 * (k - 2));
    }
    *reinterpret_cast<uint2*>(p.q + row * p.q_stride + col) = make_uint2(q_lo, q_hi);
    if (t % 16 == 0) p.scale[(col / 128) * p.scale_stride + row] = amax * (1.f / kFp8Max);
  }
}

template <int64_t kDim, bool kWriteBf16>
struct GemmaAddRMSNormGroupQuantKernel {
  static_assert(kDim % (8 * kThreadsPerRow) == 0, "whole 8-wide blocks per thread");

  static void
  run(const tvm::ffi::TensorView input,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView scale,
      const float eps) {
    using namespace host;
    auto N = SymbolicSize{"num_tokens"};
    auto device_sym = SymbolicDevice{};
    device_sym.set_options<kDLGPU>();
    TensorMatcher({N, kDim}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device_sym).ensure_alignment(16).verify(input);
    TensorMatcher({N, kDim}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device_sym).ensure_alignment(16).verify(residual);
    TensorMatcher({kDim}).with_dtype<bf16_t>().with_device(device_sym).ensure_alignment(16).verify(weight);
    TensorMatcher({N, kDim}).with_strides({-1, 1}).with_dtype<fp8_e4m3_t>().with_device(device_sym).ensure_alignment(8).verify(q);
    TensorMatcher({N, kDim / 128}).with_strides({1, -1}).with_dtype<fp32_t>().with_device(device_sym).verify(scale);

    const auto num_tokens = static_cast<uint32_t>(N.unwrap());
    if (num_tokens == 0) return;
    GemmaAddRMSNormGroupQuantParams params{};
    params.input = static_cast<bf16_t*>(input.data_ptr());
    params.residual = static_cast<bf16_t*>(residual.data_ptr());
    params.weight = static_cast<const bf16_t*>(weight.data_ptr());
    params.q = static_cast<__nv_fp8_e4m3*>(q.data_ptr());
    params.scale = static_cast<float*>(scale.data_ptr());
    params.input_stride = input.stride(0);
    params.residual_stride = residual.stride(0);
    params.q_stride = q.stride(0);
    params.scale_stride = scale.stride(1);
    params.eps = eps;
    params.num_tokens = num_tokens;
    LaunchKernel(div_ceil(num_tokens, kRowsPerCTA), kThreadsPerRow * kRowsPerCTA, device_sym.unwrap())(
        gemma_add_rmsnorm_group_quant_kernel<kDim, kWriteBf16>, params);
  }
};

}  // namespace sglang
