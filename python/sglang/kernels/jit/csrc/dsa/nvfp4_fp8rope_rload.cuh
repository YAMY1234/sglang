// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// K1 in reverse (P load from a D-written host pool): 352 B "nvfp4.fp8rope" records (64-row pages, page stride 22528) -> TRT NVFP4 MLA
// rows (368 B stride) in P's pool, ALL LAYERS in ONE launch; one warp per row, grid-stride loop, page lists in device memory (no host sync).
// Row global scale g (row value = E2M1 * scale * g; P's pool uses g = KV_CACHE_AMAX / 2688, here a parameter):
//   NoPE: the 256 E2M1 bytes are copied; each block scale moves from record byte 320+8*(b%4)+b//4 to row byte 320+b, times 1/g
//         (a byte copy when g == 1; exact for power-of-two g unless it saturates past 448, which is counted).
//   RoPE: the 64 E4M3 values are decoded exactly and re-encoded with P's own row writer (quantize_residual_group, second level 1/g),
//         i.e. the row P would write from those values. Pad bytes 360..367 are zeroed.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

#include "nvfp4_fp8rope_core.cuh"
#include "nvfp4_mla_row360_quant.cuh"

namespace sglang::nvfp4_fp8rope_rload {

namespace core = ::sglang::nvfp4_fp8rope_core;
namespace r360 = ::sglang::nvfp4_mla_r360;

inline constexpr int kWarpsPerBlock = 8;
inline constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;
inline constexpr int kDstRowBytes = 368;

struct Params {
  const int64_t* __restrict__ src_bases;  // [layers] record pool (or host staging) base per layer
  const int64_t* __restrict__ dst_bases;  // [layers] P row pool base per layer
  const int64_t* __restrict__ src_pages;  // [n_pages]
  const int64_t* __restrict__ dst_pages;  // [n_pages]
  int64_t src_page_stride;                // bytes
  int64_t dst_page_stride;                // bytes
  int64_t total_rows;                     // layers * n_pages * rows_per_page
  int64_t rows_per_layer;                 // n_pages * rows_per_page
  uint32_t rows_per_page;
  float second_level;                     // 1 / g
  int32_t* __restrict__ saturated;        // optional count of NoPE scales clipped at 448 (nullptr: not counted)
};

__device__ __forceinline__ void load_row(const uint8_t* __restrict__ rec, uint8_t* __restrict__ row, uint32_t lane, float second, int32_t* saturated) {
  // NoPE group `lane`: data bytes unchanged, scale moved (and scaled by 1/g)
  *reinterpret_cast<uint2*>(row + r360::main_data_offset(lane)) = *reinterpret_cast<const uint2*>(rec + 8 * lane);
  const uint8_t s = rec[core::kScaleOff + 8 * (lane & 3) + (lane >> 2)];
  uint8_t out = s;
  if (second != 1.0f) {
    const float v = __fmul_rn(core::e4m3_to_f32(static_cast<__nv_fp8_storage_t>(s)), second);
    out = core::fp8_byte(v);
    if (saturated != nullptr && fabsf(v) > 448.0f) atomicAdd(saturated, 1);
  }
  row[r360::main_scale_offset(lane)] = out;
  // RoPE group r = lane (lanes 0..3): decode 16 E4M3, re-encode as P's main + residual
  if (lane < r360::kResidualGroups) {
    float x[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = core::e4m3_to_f32(static_cast<__nv_fp8_storage_t>(rec[core::kRopeOff + 16 * lane + i]));
    r360::quantize_residual_group(
        x, second, row + r360::residual_main_data_offset(lane), row + r360::residual_res_data_offset(lane), row + r360::residual_main_scale_offset(lane));
  } else if (lane == r360::kResidualGroups) {
    *reinterpret_cast<uint2*>(row + r360::kRowBytes) = make_uint2(0u, 0u);
  }
}

__global__ void __launch_bounds__(kThreadsPerBlock) rload_kernel(const __grid_constant__ Params p) {
  const uint32_t lane = threadIdx.x & 31;
  const int64_t warps = static_cast<int64_t>(gridDim.x) * kWarpsPerBlock;
  for (int64_t w = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5); w < p.total_rows; w += warps) {
    const int64_t layer = w / p.rows_per_layer;
    const int64_t rem = w - layer * p.rows_per_layer;
    const int64_t pi = rem / p.rows_per_page;
    const int64_t r = rem - pi * p.rows_per_page;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(p.src_bases[layer]) + p.src_pages[pi] * p.src_page_stride + r * core::kRecBytes;
    uint8_t* dst = reinterpret_cast<uint8_t*>(p.dst_bases[layer]) + p.dst_pages[pi] * p.dst_page_stride + r * kDstRowBytes;
    load_row(src, dst, lane, p.second_level, p.saturated);
  }
}

struct RLoadKernel {
  static void run(
      const tvm::ffi::TensorView src_bases,
      const tvm::ffi::TensorView dst_bases,
      const tvm::ffi::TensorView src_pages,
      const tvm::ffi::TensorView dst_pages,
      const tvm::ffi::TensorView saturated,
      int64_t src_page_stride,
      int64_t dst_page_stride,
      int64_t rows_per_page,
      int64_t max_ctas,
      double row_global_scale) {
    using namespace host;
    auto L = SymbolicSize{"layers"};
    auto N = SymbolicSize{"n_pages"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({L}).with_strides({1}).with_dtype<int64_t>().with_device(device).verify(src_bases).verify(dst_bases);
    TensorMatcher({N}).with_strides({1}).with_dtype<int64_t>().with_device(device).verify(src_pages).verify(dst_pages);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(saturated);
    RuntimeCheck(src_page_stride % 8 == 0 && rows_per_page > 0 && src_page_stride >= rows_per_page * core::kRecBytes, "bad source (record) page geometry");
    RuntimeCheck(dst_page_stride % 8 == 0 && dst_page_stride >= rows_per_page * kDstRowBytes, "bad destination (row) page geometry");
    RuntimeCheck(row_global_scale > 0.0, "row global scale must be positive");
    const int64_t layers = L.unwrap(), n = N.unwrap();
    if (layers == 0 || n == 0) return;
    const int64_t rows_per_layer = n * rows_per_page, total = layers * rows_per_layer;
    int64_t blocks = (total + kWarpsPerBlock - 1) / kWarpsPerBlock;
    if (max_ctas > 0 && blocks > max_ctas) blocks = max_ctas;
    const auto params = Params{
        .src_bases = static_cast<const int64_t*>(src_bases.data_ptr()),
        .dst_bases = static_cast<const int64_t*>(dst_bases.data_ptr()),
        .src_pages = static_cast<const int64_t*>(src_pages.data_ptr()),
        .dst_pages = static_cast<const int64_t*>(dst_pages.data_ptr()),
        .src_page_stride = src_page_stride,
        .dst_page_stride = dst_page_stride,
        .total_rows = total,
        .rows_per_layer = rows_per_layer,
        .rows_per_page = static_cast<uint32_t>(rows_per_page),
        .second_level = static_cast<float>(1.0 / row_global_scale),
        .saturated = static_cast<int32_t*>(saturated.data_ptr()),
    };
    LaunchKernel(static_cast<uint32_t>(blocks), kThreadsPerBlock, device.unwrap())(rload_kernel, params);
  }
};

}  // namespace sglang::nvfp4_fp8rope_rload
