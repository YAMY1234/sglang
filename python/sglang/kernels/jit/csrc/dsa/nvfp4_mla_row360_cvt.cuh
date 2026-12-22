/*
 * Copyright (c) 2019-2026, NVIDIA CORPORATION.  All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * SM100+ conversion primitives of TensorRT-LLM 9badd1eb (kernels/quantization.cuh
 * reciprocal_approximate_ftz / fp32_vec_to_e2m1, kernels/mlaKernels.cu decodeMlaE2m1x8,
 * kernels/nvfp4MlaKvCacheGather.cu convertE2m1x4ToFp16x4), shared by the 360-byte row
 * quantizer and dequantizer so both use the exact instructions TensorRT-LLM uses.
 */
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

namespace sglang {
namespace nvfp4_mla_r360 {

__device__ __forceinline__ float rcp_approx_ftz(float a) {
  float b;
  asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(b) : "f"(a));
  return b;
}

// Eight FP32 values -> eight E2M1 (element 0 in the low nibble of byte 0), RN, saturating.
__device__ __forceinline__ uint32_t f32x8_to_e2m1(const float (&v)[8]) {
  uint32_t val;
  asm volatile(
      "{\n"
      ".reg .b8 byte0;\n"
      ".reg .b8 byte1;\n"
      ".reg .b8 byte2;\n"
      ".reg .b8 byte3;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte3, %8, %7;\n"
      "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
      "}"
      : "=r"(val)
      : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
  return val;
}

__device__ __forceinline__ void e2m1x8_to_f32(uint32_t packed, float (&out)[8]) {
  uint32_t fp16[4];
  asm volatile(
      "{\n"
      ".reg .b8 byte0, byte1, byte2, byte3;\n"
      "mov.b32 {byte0, byte1, byte2, byte3}, %4;\n"
      "cvt.rn.f16x2.e2m1x2 %0, byte0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, byte1;\n"
      "cvt.rn.f16x2.e2m1x2 %2, byte2;\n"
      "cvt.rn.f16x2.e2m1x2 %3, byte3;\n"
      "}\n"
      : "=r"(fp16[0]), "=r"(fp16[1]), "=r"(fp16[2]), "=r"(fp16[3])
      : "r"(packed));
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    float2 pair = __half22float2(reinterpret_cast<const __half2&>(fp16[i]));
    out[2 * i] = pair.x;
    out[2 * i + 1] = pair.y;
  }
}

__device__ __forceinline__ uint2 e2m1x4_to_fp16x4(uint16_t packed) {
  uint32_t low;
  uint32_t high;
  asm volatile(
      "{\n"
      ".reg .b8 lo_byte, hi_byte;\n"
      "mov.b16 {lo_byte, hi_byte}, %2;\n"
      "cvt.rn.f16x2.e2m1x2 %0, lo_byte;\n"
      "cvt.rn.f16x2.e2m1x2 %1, hi_byte;\n"
      "}\n"
      : "=r"(low), "=r"(high)
      : "h"(packed));
  return make_uint2(low, high);
}

__device__ __forceinline__ float4 e2m1x4_to_float4(uint16_t packed) {
  uint2 fp16 = e2m1x4_to_fp16x4(packed);
  float2 low = __half22float2(reinterpret_cast<const __half2&>(fp16.x));
  float2 high = __half22float2(reinterpret_cast<const __half2&>(fp16.y));
  return make_float4(low.x, low.y, high.x, high.y);
}

}  // namespace nvfp4_mla_r360
}  // namespace sglang
