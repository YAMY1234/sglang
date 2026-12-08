/*
 * Copyright (c) 2019-2026, NVIDIA CORPORATION.  All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * TensorRT-LLM's default NVFP4 MLA KV row (TRTLLM_NVFP4_MLA_RESIDUAL_QUANTIZATION=1) as ONE
 * interleaved row per token (TensorRT-LLM keeps the same data and scales in two pools):
 *   [0, 256)    32 nope groups g:  E2M1 x16 at 8 * g
 *   [256, 320)  4 RoPE groups r:   main E2M1 x16 at 256 + 16 * r, residual E2M1 x16 at 264 + 16 * r
 *   [320, 352)  nope E4M3 block scales g at 320 + g
 *   [352, 360)  RoPE E4M3 scales: main at 352 + 2 * r, residual at 353 + 2 * r
 *   [360, 368)  zero padding of the 16-byte-aligned (TensorRT-LLM "compact") stride only
 * E2M1 element i of a group sits in byte i / 2, low nibble first. The row STRIDE is a runtime
 * parameter: 360 (8-byte aligned rows) or 368 (16-byte aligned). Mirrored by nvfp4_mla_row360_layout.py.
 */
#pragma once

#include <cstdint>

namespace sglang {
namespace nvfp4_mla_r360 {

constexpr int32_t kHeadDim = 576;
constexpr int32_t kResidualDim = 64;
constexpr int32_t kMainGroups = (kHeadDim - kResidualDim) / 16;  // 32 nope groups
constexpr int32_t kResidualGroups = kResidualDim / 16;          // 4 RoPE groups
constexpr int32_t kGroupsPerToken = kMainGroups + kResidualGroups;
constexpr int32_t kResidualDataOffset = kMainGroups * 8;                    // 256
constexpr int32_t kDataBytes = (kHeadDim + kResidualDim) / 2;                // 320
constexpr int32_t kScaleOffset = kDataBytes;                                 // 320
constexpr int32_t kRowBytes = kDataBytes + (kHeadDim + kResidualDim) / 16;   // 360 content bytes
constexpr int32_t kCompactRowStride = (kRowBytes + 15) / 16 * 16;            // 368
static_assert(kRowBytes == 360 && kCompactRowStride == 368, "TensorRT-LLM row sizes");

__host__ __device__ constexpr bool supported_row_stride(int64_t s) { return s == kRowBytes || s == kCompactRowStride; }
__host__ __device__ constexpr int32_t main_data_offset(int32_t g) { return 8 * g; }
__host__ __device__ constexpr int32_t main_scale_offset(int32_t g) { return kScaleOffset + g; }
__host__ __device__ constexpr int32_t residual_main_data_offset(int32_t r) { return kResidualDataOffset + 16 * r; }
__host__ __device__ constexpr int32_t residual_res_data_offset(int32_t r) { return kResidualDataOffset + 16 * r + 8; }
__host__ __device__ constexpr int32_t residual_main_scale_offset(int32_t r) { return kScaleOffset + kMainGroups + 2 * r; }
__host__ __device__ constexpr int32_t residual_res_scale_offset(int32_t r) { return kScaleOffset + kMainGroups + 2 * r + 1; }

// Slot -> row address for a (possibly paged) pool; callers pass the per-layer base pointer.
__host__ __device__ inline int64_t slot_offset_bytes(int64_t slot, int64_t page_size, int64_t page_stride_bytes, int64_t row_stride_bytes) {
  return (slot / page_size) * page_stride_bytes + (slot % page_size) * row_stride_bytes;
}

}  // namespace nvfp4_mla_r360
}  // namespace sglang
