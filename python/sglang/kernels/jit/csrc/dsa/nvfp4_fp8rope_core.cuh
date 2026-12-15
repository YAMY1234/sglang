// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Shared record-quantization core of the "nvfp4.fp8rope" 352 B record (layout: nvfp4_fp8rope_d_writer.cuh), for kernels whose NoPE values arrive as FP32 registers
// (K1 receive-side conversion from the 368 B TRT row, K2 fused D writer from BF16). Bit-exact with the torch reference fp8rope_records() (d576_micro_v4.py) applied to the same FP32 values.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace sglang::nvfp4_fp8rope_core {

inline constexpr int kRecBytes = 352;
inline constexpr int kRopeOff = 256;
inline constexpr int kScaleOff = 320;
inline constexpr float kInvSix = 1.0f / 6.0f;  // torch divides a CUDA tensor by the python scalar 6.0 as a multiply by float(1/6)

__device__ __forceinline__ float e4m3_to_f32(__nv_fp8_storage_t s) {
  const __half_raw h = __nv_cvt_fp8_to_halfraw(s, __NV_E4M3);
  return __half2float(*reinterpret_cast<const __half*>(&h));
}
__device__ __forceinline__ float rcp_approx_ftz(float a) {
  float b;
  asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(b) : "f"(a));
  return b;
}
__device__ __forceinline__ uint32_t f32x8_to_e2m1(const float (&v)[8]) {
  uint32_t val;
  asm volatile(
      "{\n.reg .b8 byte0;\n.reg .b8 byte1;\n.reg .b8 byte2;\n.reg .b8 byte3;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte0, %2, %1;\ncvt.rn.satfinite.e2m1x2.f32   byte1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte2, %6, %5;\ncvt.rn.satfinite.e2m1x2.f32   byte3, %8, %7;\n"
      "mov.b32 %0, {byte0, byte1, byte2, byte3};\n}"
      : "=r"(val)
      : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
  return val;
}
// nearest E2M1 magnitude, ties to the lower code (the reference's argmin rule); sign from the scaled value (-0 gets no sign bit)
__device__ __forceinline__ uint32_t e2m1_code_ref(float x) {
  const float m = fminf(fabsf(x), 6.0f);
  const uint32_t idx = (m > 0.25f) + (m > 0.75f) + (m > 1.25f) + (m > 1.75f) + (m > 2.5f) + (m > 3.5f) + (m > 5.0f);
  return idx | (x < 0.0f ? 8u : 0u);
}

// One NoPE block of 16 FP32 values -> 8 packed bytes (even index in the low nibble) and the E4M3 block scale byte.
// kRecipScale: scale = amax * fl(1/6) (what torch does); false: IEEE amax / 6. q = v * rcp(scale) feeds the hardware E2M1 convert; elements within ~1e-5 of a midpoint or code
// (low 20 mantissa bits of |q| within +-128 ulp of zero) recompute IEEE q = v / scale and take the reference rule.
template <bool kRecipScale>
__device__ __forceinline__ void quantize_block16(const float (&v)[16], uint32_t (&packed)[2], __nv_fp8_storage_t& s8) {
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
  s8 = __nv_cvt_float_to_fp8(kRecipScale ? amax * kInvSix : __fdiv_rn(amax, 6.0f), __NV_SATFINITE, __NV_E4M3);
  const float sf = e4m3_to_f32(s8);
  packed[0] = 0;
  packed[1] = 0;
  if (!(sf > 0.0f)) return;
  const float rs = rcp_approx_ftz(sf);
  float lo[8], hi[8];
  uint32_t sg0 = 0, sg1 = 0, nr = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float q = fabsf(v[i] * rs);
    (i < 8 ? lo : hi)[i & 7] = q;
    const uint32_t sgn = v[i] < 0.0f ? 8u : 0u;
    if (i < 8) sg0 |= sgn << (4 * i); else sg1 |= sgn << (4 * (i - 8));
    nr |= (((__float_as_uint(q) + 128u) & 0xFFFFFu) < 256u ? 1u : 0u) << i;
  }
  packed[0] = f32x8_to_e2m1(lo) | sg0;
  packed[1] = f32x8_to_e2m1(hi) | sg1;
  while (nr) {
    const int i = __ffs(nr) - 1;
    nr &= nr - 1;
    const uint32_t code = e2m1_code_ref(__fdiv_rn(v[i], sf));
    const int sh = 4 * (i & 7);
    uint32_t& wd = packed[i >> 3];
    wd = (wd & ~(0xFu << sh)) | (code << sh);
  }
}


// Two lanes per NoPE block (adjacent lanes): this lane's 8 FP32 values plus the pair-joined |max| (amax of the whole 16-value block) -> this lane's 4 packed bytes and the block's E4M3 scale byte.
// Same arithmetic as quantize_block16 (bit-identical output).
template <bool kRecipScale>
__device__ __forceinline__ void quantize_half8(const float (&v)[8], float amax, uint32_t& packed, __nv_fp8_storage_t& s8) {
  s8 = __nv_cvt_float_to_fp8(kRecipScale ? amax * kInvSix : __fdiv_rn(amax, 6.0f), __NV_SATFINITE, __NV_E4M3);
  const float sf = e4m3_to_f32(s8);
  packed = 0;
  if (!(sf > 0.0f)) return;
  const float rs = rcp_approx_ftz(sf);
  float q[8];
  uint32_t sg = 0, nr = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    q[i] = fabsf(v[i] * rs);
    sg |= (v[i] < 0.0f ? 8u : 0u) << (4 * i);
    nr |= (((__float_as_uint(q[i]) + 128u) & 0xFFFFFu) < 256u ? 1u : 0u) << i;
  }
  packed = f32x8_to_e2m1(q) | sg;
  while (nr) {
    const int i = __ffs(nr) - 1;
    nr &= nr - 1;
    const uint32_t code = e2m1_code_ref(__fdiv_rn(v[i], sf));
    packed = (packed & ~(0xFu << (4 * i))) | (code << (4 * i));
  }
}

__device__ __forceinline__ uint8_t fp8_byte(float x) { return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3)); }

}  // namespace sglang::nvfp4_fp8rope_core
