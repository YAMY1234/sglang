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
 * Dequantize NVFP4 MLA rows (360 content bytes, stride 360 or 368; layout: nvfp4_mla_row360_layout.cuh) to
 * FP8 E4M3 with the global scale folded in, numerics of TensorRT-LLM 9badd1eb kernels/nvFp4MlaKvCacheGather.cu
 * dequantizeRow<kUnitGlobalScale=false> (SM100+ conversions), in its warp shape: one 16-byte store per lane per
 * main group, four lanes per RoPE residual group. Entry points (no [layer] dimension: pass per-layer bases):
 *   stage_row_async / wait_staged  copy one row into shared memory: 16-byte cp.async (368) or 8-byte (360).
 *   dequantize_staged_row          warp-per-row dequant of a staged row; global scale by DEVICE pointer.
 *   gather_rows_warp               grid-strided warps over an index list; page / row strides in bytes.
 *   GatherKernel                   decode-shape gather binding: out[i] = dequant(rows[indices[i]]).
 */
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "nvfp4_mla_row360_cvt.cuh"
#include "nvfp4_mla_row360_layout.cuh"

namespace sglang {
namespace nvfp4_mla_r360 {

// convertGloballyScaledE2m1x4ToE4m3 (SM100+): the global scale is folded into the block scale in FP16.
__device__ __forceinline__ uint32_t dequant_main_x4(uint16_t packed, __nv_fp8_e4m3 scale, float global_scale) {
  uint2 fp16 = e2m1x4_to_fp16x4(packed);
  __half2 scale2 = __float2half2_rn(static_cast<float>(scale) * global_scale);
  __half2 low = __hmul2(reinterpret_cast<const __half2&>(fp16.x), scale2);
  __half2 high = __hmul2(reinterpret_cast<const __half2&>(fp16.y), scale2);
  return __nv_fp8x4_e4m3(low, high).__x;
}

// convertGloballyScaledResidualE2m1x4ToE4m3: main + residual summed in FP32, one E4M3 rounding.
// Same source expression as TensorRT-LLM so the compiler's FMA contraction matches.
__device__ __forceinline__ uint32_t dequant_residual_x4(
    uint16_t main_packed,
    uint16_t residual_packed,
    __nv_fp8_e4m3 main_scale,
    __nv_fp8_e4m3 residual_scale,
    float global_scale) {
  float4 main_values = e2m1x4_to_float4(main_packed);
  float4 residual_values = e2m1x4_to_float4(residual_packed);
  float const main_combined = static_cast<float>(main_scale) * global_scale;
  float const residual_combined = static_cast<float>(residual_scale) * global_scale;
  main_values.x = main_values.x * main_combined + residual_values.x * residual_combined;
  main_values.y = main_values.y * main_combined + residual_values.y * residual_combined;
  main_values.z = main_values.z * main_combined + residual_values.z * residual_combined;
  main_values.w = main_values.w * main_combined + residual_values.w * residual_combined;
  uint32_t output;
  reinterpret_cast<__nv_fp8x4_e4m3&>(output) = __nv_fp8x4_e4m3(main_values);
  return output;
}

namespace detail {
__device__ __forceinline__ void
dequantize_row(const uint8_t* row, __nv_fp8_e4m3* output_row, float global_scale, int32_t lane) {
  const auto* scales = reinterpret_cast<const __nv_fp8_e4m3*>(row + kScaleOffset);
  for (int32_t group = lane; group < kMainGroups; group += 32) {
    uint2 packed = *reinterpret_cast<const uint2*>(row + main_data_offset(group));
    __nv_fp8_e4m3 scale = scales[group];
    *reinterpret_cast<uint4*>(output_row + group * 16) = make_uint4(
        dequant_main_x4(static_cast<uint16_t>(packed.x), scale, global_scale),
        dequant_main_x4(static_cast<uint16_t>(packed.x >> 16), scale, global_scale),
        dequant_main_x4(static_cast<uint16_t>(packed.y), scale, global_scale),
        dequant_main_x4(static_cast<uint16_t>(packed.y >> 16), scale, global_scale));
  }
  int32_t r = lane / 4;
  int32_t group_lane = lane % 4;
  if (r < kResidualGroups) {
    uint16_t main_packed = *reinterpret_cast<const uint16_t*>(row + residual_main_data_offset(r) + group_lane * 2);
    uint16_t residual_packed = *reinterpret_cast<const uint16_t*>(row + residual_res_data_offset(r) + group_lane * 2);
    *reinterpret_cast<uint32_t*>(output_row + (kMainGroups + r) * 16 + group_lane * 4) = dequant_residual_x4(
        main_packed, residual_packed, scales[kMainGroups + 2 * r], scales[kMainGroups + 2 * r + 1], global_scale);
  }
}
}  // namespace detail

// Issue the copy of one row (`row_stride_bytes` 368: 23 x 16-byte cp.async.cg; 360: 45 x 8-byte cp.async.ca)
// into `staged_row` (shared memory, 16-byte aligned, >= 368 bytes) as one commit group. All lanes call it;
// then wait_staged(). `valid` false zero-fills the staged row without reading `row` (still a pool address).
__device__ __forceinline__ void stage_row_async(
    uint8_t* staged_row, const uint8_t* row, int64_t row_stride_bytes, int32_t lane, bool valid = true) {
  uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(staged_row));
  if (row_stride_bytes == kCompactRowStride) {
    if (lane < kCompactRowStride / 16) {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst + lane * 16),
                   "l"(row + lane * 16),
                   "r"(valid ? 16U : 0U));
    }
  } else {
    for (int32_t chunk = lane; chunk < kRowBytes / 8; chunk += 32) {
      asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst + chunk * 8),
                   "l"(row + chunk * 8),
                   "r"(valid ? 8U : 0U));
    }
  }
  asm volatile("cp.async.commit_group;\n");
}

__device__ __forceinline__ void wait_staged() {
  asm volatile("cp.async.wait_group 0;\n");
  __syncwarp();
}

// Warp-per-row dequant of a STAGED row (shared memory, 16-byte aligned) into 576 FP8 values at
// `output_row` (16-byte aligned); the global scale is read through a device pointer.
__device__ __forceinline__ void
dequantize_staged_row(const uint8_t* staged_row, __nv_fp8_e4m3* output_row, const float* global_scale, int32_t lane) {
  detail::dequantize_row(staged_row, output_row, *global_scale, lane);
}

// out[i * output_stride] = dequant(row of slot indices[i]) for i = warp_id, warp_id + num_warps, ...
// `rows` is the per-layer base; slot -> base + (slot / page_size) * page_stride + (slot % page_size) * row_stride.
// Slots < 0 or >= num_slots are skipped (their output rows untouched). `staged_row`: this warp's
// shared-memory row (16-byte aligned, >= 368 bytes).
__device__ __forceinline__ void gather_rows_warp(
    const uint8_t* rows,
    int64_t page_size,
    int64_t page_stride_bytes,
    int64_t row_stride_bytes,
    int64_t num_slots,
    const int32_t* indices,
    int64_t num_indices,
    __nv_fp8_e4m3* output,
    int64_t output_stride,
    const float* global_scale,
    uint8_t* staged_row,
    int64_t warp_id,
    int64_t num_warps,
    int32_t lane) {
  for (int64_t i = warp_id; i < num_indices; i += num_warps) {
    int32_t slot = indices[i];
    if (slot < 0 || static_cast<int64_t>(slot) >= num_slots) continue;
    stage_row_async(staged_row, rows + slot_offset_bytes(slot, page_size, page_stride_bytes, row_stride_bytes), row_stride_bytes, lane);
    wait_staged();
    dequantize_staged_row(staged_row, output + i * output_stride, global_scale, lane);
    __syncwarp();
  }
}

constexpr int32_t kGatherWarpsPerBlock = 8;

struct GatherParams {
  const uint8_t* rows;
  int64_t page_size;
  int64_t page_stride_bytes;
  int64_t row_stride_bytes;
  int64_t num_slots;
  const int32_t* indices;
  int64_t num_indices;
  __nv_fp8_e4m3* output;
  int64_t output_stride;
  const float* global_scale;
};

__global__ __launch_bounds__(kGatherWarpsPerBlock * 32) void gather_kernel(const GatherParams p) {
  __shared__ __align__(16) uint8_t staged[kGatherWarpsPerBlock][kCompactRowStride];
  int32_t warp = threadIdx.x / 32;
  gather_rows_warp(
      p.rows,
      p.page_size,
      p.page_stride_bytes,
      p.row_stride_bytes,
      p.num_slots,
      p.indices,
      p.num_indices,
      p.output,
      p.output_stride,
      p.global_scale,
      staged[warp],
      static_cast<int64_t>(blockIdx.x) * kGatherWarpsPerBlock + warp,
      static_cast<int64_t>(gridDim.x) * kGatherWarpsPerBlock,
      static_cast<int32_t>(threadIdx.x % 32));
}

struct GatherKernel {
  // rows: [slots, row_stride] uint8 view of one layer's pool (stride(0) = row stride, 360 or 368);
  // page_size / page_stride_bytes describe a paged pool (page_size 1 = flat).
  static void
  run(tvm::ffi::TensorView rows,
      tvm::ffi::TensorView indices,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView global_scale,
      int64_t page_size,
      int64_t page_stride_bytes) {
    using namespace host;
    auto n = SymbolicSize{"indices"};
    auto out_rows = SymbolicSize{"output_rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<uint8_t>().with_device(device).ensure_alignment(8).verify(rows);
    TensorMatcher({n}).with_strides({1}).with_dtype<int32_t>().with_device(device).verify(indices);
    TensorMatcher({out_rows, kHeadDim}).with_strides({-1, 1}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(output);
    TensorMatcher({1}).with_dtype<float>().with_device(device).verify(global_scale);
    int64_t row_stride = rows.stride(0);
    int64_t align = row_stride == kCompactRowStride ? 16 : 8;
    RuntimeCheck(supported_row_stride(row_stride) && rows.size(1) == row_stride, "NVFP4 MLA row stride must be 360 or 368");
    RuntimeCheck(reinterpret_cast<uintptr_t>(rows.data_ptr()) % align == 0, "NVFP4 MLA rows misaligned for their stride");
    RuntimeCheck(page_size >= 1 && page_stride_bytes % align == 0 && (page_size == 1 || page_stride_bytes >= page_size * row_stride),
                 "NVFP4 MLA page stride");
    RuntimeCheck(output.stride(0) % 16 == 0, "NVFP4 MLA gather output rows must be 16-byte aligned");
    RuntimeCheck(out_rows.unwrap() >= n.unwrap(), "NVFP4 MLA gather output is too small");
    if (n.unwrap() == 0) return;
    const GatherParams params{
        static_cast<const uint8_t*>(rows.data_ptr()),
        page_size,
        page_stride_bytes,
        row_stride,
        rows.size(0),
        static_cast<const int32_t*>(indices.data_ptr()),
        n.unwrap(),
        static_cast<__nv_fp8_e4m3*>(output.data_ptr()),
        output.stride(0),
        static_cast<const float*>(global_scale.data_ptr())};
    static const uint32_t sm_count = runtime::get_sm_count(device.unwrap().device_id);
    int64_t work_blocks = (n.unwrap() + kGatherWarpsPerBlock - 1) / kGatherWarpsPerBlock;
    int32_t blocks = static_cast<int32_t>(std::max<int64_t>(1, std::min<int64_t>(work_blocks, int64_t(sm_count) * 8)));
    LaunchKernel(blocks, kGatherWarpsPerBlock * 32, device.unwrap())(gather_kernel, params);
  }
};

}  // namespace nvfp4_mla_r360
}  // namespace sglang
