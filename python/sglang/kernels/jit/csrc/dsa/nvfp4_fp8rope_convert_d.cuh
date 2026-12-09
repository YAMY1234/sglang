// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// K1: receive-side conversion of TensorRT-LLM NVFP4 MLA rows (368 B compact stride, or 360; layout: nvfp4_mla_row360_layout.cuh) to the 352 B "nvfp4.fp8rope" record, in ONE launch.
// Per row (one warp): decode to FP32 exactly as e9's micro "column 3": NoPE v = E2M1 * (E4M3 block scale * GLOBAL_DEQUANT_SCALE); RoPE (4 groups of 16) = main E2M1 * (main scale * G) + residual E2M1 * (residual scale * G),
// each product and the sum rounded to FP32 separately; then ONE record quantization from those FP32 values (nvfp4_fp8rope_core.cuh): NoPE block scale = E4M3(amax / 6), E2M1 codes, RoPE as an unscaled E4M3 cast.
// dst row src_rows[i] -> dst_rows[i]; entries < 0 are skipped.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

#include "nvfp4_fp8rope_core.cuh"

namespace sglang::nvfp4_fp8rope_convert_d {

namespace core = ::sglang::nvfp4_fp8rope_core;

inline constexpr int kWarpsPerBlock = 4;
inline constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;
inline constexpr int kScaleOffset = 320;       // TRT row: nope scales at 320 + g
inline constexpr int kResidualDataOffset = 256;  // RoPE group r: main at 256 + 16r, residual at 264 + 16r
inline constexpr int kRopeScaleOffset = 352;     // main at 352 + 2r, residual at 353 + 2r
inline constexpr double kGlobalDequantScale = 100.0 / (448.0 * 6.0);

struct ConvertParams {
  const uint8_t* __restrict__ src;
  uint8_t* __restrict__ dst;
  const int64_t* __restrict__ src_rows;
  const int64_t* __restrict__ dst_rows;
  int64_t src_stride;
  float global_dequant_scale;
  uint32_t n;
};

__device__ __constant__ float kE2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

__device__ __forceinline__ float e2m1_value(uint32_t nibble) {
  const float m = kE2m1[nibble & 7u];
  return (nibble & 8u) ? -m : m;
}

template <bool kRecipScale>
__global__ void __launch_bounds__(kThreadsPerBlock) convert_kernel(const __grid_constant__ ConvertParams p) {
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t i = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
  if (i >= p.n) return;
  const int64_t s = p.src_rows[i], d = p.dst_rows[i];
  if (s < 0 || d < 0) return;
  const uint8_t* row = p.src + s * p.src_stride;
  uint8_t* rec = p.dst + d * core::kRecBytes;

  // NoPE group `lane`: 8 packed bytes, one scale byte
  const uint2 pk = *reinterpret_cast<const uint2*>(row + 8 * lane);
  const float sc = __fmul_rn(core::e4m3_to_f32(static_cast<__nv_fp8_storage_t>(row[kScaleOffset + lane])), p.global_dequant_scale);
  float v[16];
  const uint32_t words[2] = {pk.x, pk.y};
#pragma unroll
  for (int w = 0; w < 2; ++w)
#pragma unroll
    for (int j = 0; j < 8; ++j) v[8 * w + j] = __fmul_rn(e2m1_value((words[w] >> (4 * j)) & 0xFu), sc);

  uint32_t packed[2];
  __nv_fp8_storage_t s8;
  core::quantize_block16<kRecipScale>(v, packed, s8);
  *reinterpret_cast<uint2*>(rec + 8 * lane) = make_uint2(packed[0], packed[1]);
  rec[core::kScaleOff + 8 * (lane & 3) + (lane >> 2)] = static_cast<uint8_t>(s8);

  // RoPE: lane = (group r = lane / 8, byte pair p = lane % 8): one main byte + one residual byte = two values
  const uint32_t r = lane >> 3, pb = lane & 7;
  const uint8_t mb = row[kResidualDataOffset + 16 * r + pb], rb = row[kResidualDataOffset + 16 * r + 8 + pb];
  const float msc = __fmul_rn(core::e4m3_to_f32(static_cast<__nv_fp8_storage_t>(row[kRopeScaleOffset + 2 * r])), p.global_dequant_scale);
  const float rsc = __fmul_rn(core::e4m3_to_f32(static_cast<__nv_fp8_storage_t>(row[kRopeScaleOffset + 2 * r + 1])), p.global_dequant_scale);
  const float x0 = __fadd_rn(__fmul_rn(e2m1_value(mb & 0xFu), msc), __fmul_rn(e2m1_value(rb & 0xFu), rsc));
  const float x1 = __fadd_rn(__fmul_rn(e2m1_value(mb >> 4), msc), __fmul_rn(e2m1_value(rb >> 4), rsc));
  *reinterpret_cast<uint16_t*>(rec + core::kRopeOff + 16 * r + 2 * pb) = static_cast<uint16_t>(core::fp8_byte(x0) | (static_cast<uint32_t>(core::fp8_byte(x1)) << 8));
}

template <bool kRecipScale>
struct ConvertKernel {
  // src [rows_in, stride] uint8 (stride 360 or 368), dst [rows, 352] uint8, src_rows / dst_rows int64 [n]
  static void run(
      const tvm::ffi::TensorView src,
      const tvm::ffi::TensorView dst,
      const tvm::ffi::TensorView src_rows,
      const tvm::ffi::TensorView dst_rows,
      double global_dequant_scale) {
    using namespace host;
    auto N = SymbolicSize{"n"};
    auto S = SymbolicSize{"src_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({-1, S}).with_strides({S, 1}).with_dtype<uint8_t>().with_device(device).verify(src);
    TensorMatcher({-1, core::kRecBytes}).with_strides({core::kRecBytes, 1}).with_dtype<uint8_t>().with_device(device).verify(dst);
    TensorMatcher({N}).with_strides({1}).with_dtype<int64_t>().with_device(device).verify(src_rows);
    TensorMatcher({N}).with_strides({1}).with_dtype<int64_t>().with_device(device).verify(dst_rows);
    const int64_t stride = S.unwrap();
    RuntimeCheck(stride == 360 || stride == 368, "TRT row stride must be 360 or 368");
    const auto aligned = [](const void* ptr, int64_t a) { return reinterpret_cast<uintptr_t>(ptr) % static_cast<uintptr_t>(a) == 0; };
    RuntimeCheck(aligned(src.data_ptr(), 8) && stride % 8 == 0, "source rows must be 8-byte aligned");
    RuntimeCheck(aligned(dst.data_ptr(), 16), "record pool base must be 16-byte aligned");
    const auto n = static_cast<uint32_t>(N.unwrap());
    if (n == 0) return;
    const auto params = ConvertParams{
        .src = static_cast<const uint8_t*>(src.data_ptr()),
        .dst = static_cast<uint8_t*>(dst.data_ptr()),
        .src_rows = static_cast<const int64_t*>(src_rows.data_ptr()),
        .dst_rows = static_cast<const int64_t*>(dst_rows.data_ptr()),
        .src_stride = stride,
        .global_dequant_scale = static_cast<float>(global_dequant_scale),
        .n = n,
    };
    LaunchKernel(div_ceil(n, static_cast<uint32_t>(kWarpsPerBlock)), kThreadsPerBlock, device.unwrap())(convert_kernel<kRecipScale>, params);
  }
};

}  // namespace sglang::nvfp4_fp8rope_convert_d
