/*
 * Copyright (c) 2019-2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Quantize-on-write for the NVFP4 MLA row (360 content bytes, stride 360 or 368; layout: nvfp4_mla_row360_layout.cuh),
 * numerics of TensorRT-LLM 9badd1eb kernels/mlaKernels.cu quantizeAndWriteMlaFp4 /
 * quantizeAndWriteMlaFp4Residual and kernels/quantization.cuh cvt_warp_fp16_to_fp4<T, 16, false>.
 * WriteKernel is ONE launch per layer: it reads the nope / RoPE halves where the caller holds
 * them (row-strided BF16), quantizes every 16-value group and scatters the rows to their slots.
 */
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <climits>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "nvfp4_mla_row360_cvt.cuh"
#include "nvfp4_mla_row360_layout.cuh"

namespace sglang {
namespace nvfp4_mla_r360 {

// cvt_warp_fp16_to_fp4<T, 16, UE8M0=false> for one 16-value nope group: SF = second * (amax / 6)
// as E4M3 (no floor). Writes 8 data bytes and one scale byte.
__device__ __forceinline__ void quantize_main_group(const float (&x)[16], float second_level, uint8_t* data, uint8_t* scale) {
  float vec_max = 0.F;
#pragma unroll
  for (int32_t i = 0; i < 16; ++i) vec_max = fmaxf(vec_max, fabsf(x[i]));
  float sf = second_level * (vec_max * rcp_approx_ftz(6.F));
  __nv_fp8_e4m3 stored(sf);
  *scale = stored.__x;
  float narrowed = static_cast<float>(stored);
  float out_scale = vec_max != 0.F ? rcp_approx_ftz(narrowed * rcp_approx_ftz(second_level)) : 0.F;
  float low[8];
  float high[8];
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    low[i] = x[i] * out_scale;
    high[i] = x[i + 8] * out_scale;
  }
  *reinterpret_cast<uint2*>(data) = make_uint2(f32x8_to_e2m1(low), f32x8_to_e2m1(high));
}

// quantizeAndWriteMlaFp4Residual for one 16-value RoPE group: inputs pre-scaled by second;
// main and residual (= x - dequant(main)) each get their own E4M3 scale (amax / 6, floor 2^-9).
__device__ __forceinline__ void quantize_residual_group(
    const float (&x)[16], float second_level, uint8_t* main_data, uint8_t* residual_data, uint8_t* scales) {
  constexpr float kMinFp4Scale = 0.001953125F;
  float input[16];
  float max_value = 0.F;
#pragma unroll
  for (int32_t i = 0; i < 16; ++i) {
    input[i] = x[i] * second_level;
    max_value = fmaxf(max_value, fabsf(input[i]));
  }
  float main_scale = fmaxf(max_value * rcp_approx_ftz(6.F), kMinFp4Scale);
  __nv_fp8_e4m3 stored_main(main_scale);
  scales[0] = stored_main.__x;
  float narrowed_main = static_cast<float>(stored_main);
  float main_inv = narrowed_main == 0.F ? 0.F : rcp_approx_ftz(narrowed_main);
  float low[8];
  float high[8];
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    low[i] = input[i] * main_inv;
    high[i] = input[i + 8] * main_inv;
  }
  uint32_t packed_low = f32x8_to_e2m1(low);
  uint32_t packed_high = f32x8_to_e2m1(high);
  *reinterpret_cast<uint2*>(main_data) = make_uint2(packed_low, packed_high);

  float deq_low[8];
  float deq_high[8];
  e2m1x8_to_f32(packed_low, deq_low);
  e2m1x8_to_f32(packed_high, deq_high);
  float residual[16];
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    residual[i] = input[i] - deq_low[i] * narrowed_main;
    residual[i + 8] = input[i + 8] - deq_high[i] * narrowed_main;
  }
  max_value = 0.F;
#pragma unroll
  for (int32_t i = 0; i < 16; ++i) max_value = fmaxf(max_value, fabsf(residual[i]));
  float residual_scale = fmaxf(max_value * rcp_approx_ftz(6.F), kMinFp4Scale);
  __nv_fp8_e4m3 stored_residual(residual_scale);
  scales[1] = stored_residual.__x;
  float narrowed_residual = static_cast<float>(stored_residual);
  float residual_inv = narrowed_residual == 0.F ? 0.F : rcp_approx_ftz(narrowed_residual);
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    low[i] = residual[i] * residual_inv;
    high[i] = residual[i + 8] * residual_inv;
  }
  *reinterpret_cast<uint2*>(residual_data) = make_uint2(f32x8_to_e2m1(low), f32x8_to_e2m1(high));
}

// Quantize group `group` (0..35) of one token into its 360-byte `row`; `src` points at the
// group's 16 BF16 inputs (16-byte aligned).
__device__ __forceinline__ void quantize_group_to_row(const __nv_bfloat16* src, int32_t group, float second_level, uint8_t* row) {
  uint4 raw[2] = {reinterpret_cast<const uint4*>(src)[0], reinterpret_cast<const uint4*>(src)[1]};
  const auto* values = reinterpret_cast<const __nv_bfloat16*>(raw);
  float x[16];
#pragma unroll
  for (int32_t i = 0; i < 16; ++i) x[i] = __bfloat162float(values[i]);
  if (group < kMainGroups) {
    quantize_main_group(x, second_level, row + main_data_offset(group), row + main_scale_offset(group));
  } else {
    int32_t r = group - kMainGroups;
    quantize_residual_group(
        x, second_level, row + residual_main_data_offset(r), row + residual_res_data_offset(r), row + residual_main_scale_offset(r));
  }
}

struct WriteParams {
  uint8_t* kv_rows;  // per-layer base
  const void* loc;
  const __nv_bfloat16* k_nope;
  const __nv_bfloat16* k_rope;
  const float* quant_scale;
  int64_t page_size;
  int64_t page_stride_bytes;
  int64_t row_stride_bytes;  // 360, or 368 with 8 zero pad bytes
  int64_t nope_stride;       // elements
  int64_t rope_stride;       // elements
  int64_t num_tokens;
};

constexpr int32_t kWriteThreads = 256;

// One thread per (token, 16-value group); the 36 threads of a token write its row together,
// group 0 also zeroes the pad of a 368-byte stride.
template <typename TLoc>
__global__ __launch_bounds__(kWriteThreads) void write_kernel(const WriteParams p) {
  int64_t work = static_cast<int64_t>(blockIdx.x) * kWriteThreads + threadIdx.x;
  if (work >= p.num_tokens * kGroupsPerToken) return;
  int64_t token = work / kGroupsPerToken;
  int32_t group = static_cast<int32_t>(work % kGroupsPerToken);
  const __nv_bfloat16* src = group < kMainGroups ? p.k_nope + token * p.nope_stride + group * 16
                                                 : p.k_rope + token * p.rope_stride + (group - kMainGroups) * 16;
  int64_t slot = static_cast<int64_t>(static_cast<const TLoc*>(p.loc)[token]);
  uint8_t* row = p.kv_rows + slot_offset_bytes(slot, p.page_size, p.page_stride_bytes, p.row_stride_bytes);
  quantize_group_to_row(src, group, p.quant_scale[0], row);
  if (group == 0 && p.row_stride_bytes == kCompactRowStride) {
    *reinterpret_cast<uint2*>(row + kRowBytes) = make_uint2(0, 0);
  }
}

struct WriteKernel {
  // kv_rows: [slots, row_stride] uint8 view of one layer's pool (stride(0) = row stride);
  // page_size / page_stride_bytes describe a paged pool (page_size 1 = flat).
  static void
  run(tvm::ffi::TensorView kv_rows,
      tvm::ffi::TensorView loc,
      tvm::ffi::TensorView k_nope,
      tvm::ffi::TensorView k_rope,
      tvm::ffi::TensorView quant_scale,
      int64_t page_size,
      int64_t page_stride_bytes) {
    using namespace host;
    auto tokens = SymbolicSize{"tokens"};
    auto loc_dtype = SymbolicDType{};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<uint8_t>().with_device(device).ensure_alignment(8).verify(kv_rows);
    TensorMatcher({tokens}).with_strides({1}).with_dtype<int32_t, int64_t>(loc_dtype).with_device(device).verify(loc);
    TensorMatcher({tokens, kHeadDim - kResidualDim})
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(k_nope);
    TensorMatcher({tokens, kResidualDim}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(k_rope);
    TensorMatcher({1}).with_dtype<float>().with_device(device).verify(quant_scale);
    int64_t row_stride = kv_rows.stride(0);
    int64_t align = row_stride == kCompactRowStride ? 16 : 8;
    RuntimeCheck(supported_row_stride(row_stride) && kv_rows.size(1) == row_stride, "NVFP4 MLA row stride must be 360 or 368");
    RuntimeCheck(reinterpret_cast<uintptr_t>(kv_rows.data_ptr()) % align == 0, "NVFP4 MLA rows misaligned for their stride");
    RuntimeCheck(page_size >= 1 && page_stride_bytes % align == 0 && (page_size == 1 || page_stride_bytes >= page_size * row_stride),
                 "NVFP4 MLA page stride");
    RuntimeCheck(k_nope.stride(0) % 8 == 0 && k_rope.stride(0) % 8 == 0, "NVFP4 MLA write inputs must keep 16-byte rows");
    int64_t n = tokens.unwrap();
    if (n == 0) return;
    RuntimeCheck(n * kGroupsPerToken / kWriteThreads < INT32_MAX, "NVFP4 MLA row write too large");
    const WriteParams params{
        static_cast<uint8_t*>(kv_rows.data_ptr()),
        loc.data_ptr(),
        static_cast<const __nv_bfloat16*>(k_nope.data_ptr()),
        static_cast<const __nv_bfloat16*>(k_rope.data_ptr()),
        static_cast<const float*>(quant_scale.data_ptr()),
        page_size,
        page_stride_bytes,
        row_stride,
        k_nope.stride(0),
        k_rope.stride(0),
        n};
    int32_t blocks = static_cast<int32_t>((n * kGroupsPerToken + kWriteThreads - 1) / kWriteThreads);
    LaunchKernel(blocks, kWriteThreads, device.unwrap())(
        loc_dtype.is_type<int32_t>() ? write_kernel<int32_t> : write_kernel<int64_t>, params);
  }
};

}  // namespace nvfp4_mla_r360
}  // namespace sglang
