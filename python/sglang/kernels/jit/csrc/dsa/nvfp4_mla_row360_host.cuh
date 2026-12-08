/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Host-tier (HiCache L2 / L3) form of the NVFP4 MLA row: the device row (nvfp4_mla_row360_layout.cuh,
 * stride 360 or 368) minus the RoPE residual, 324 bytes = 28,500 B per token as before:
 *   [0, 256)    32 nope groups g:      E2M1 x16 at 8 * g          (= device bytes 8 * g)
 *   [256, 288)  4 RoPE main groups r:  E2M1 x16 at 256 + 8 * r    (= device bytes 256 + 16 * r)
 *   [288, 320)  nope E4M3 scales g at 288 + g                     (= device byte 320 + g)
 *   [320, 324)  RoPE main E4M3 scales r at 320 + r                 (= device byte 352 + 2 * r)
 * Device -> host (pack) drops the residual data, residual scales and pad; host -> device (unpack)
 * writes them as 0 (an E4M3 0 scale: the residual contributes exactly 0). Pure byte shuffles in
 * 4-byte words (host rows are 4-byte aligned); no dequantization.
 */
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <climits>
#include <cstdint>

#include "nvfp4_mla_row360_layout.cuh"

namespace sglang {
namespace nvfp4_mla_r360 {

constexpr int32_t kHostRowBytes = 324;
constexpr int32_t kHostWords = kHostRowBytes / 4;  // 81
constexpr int32_t kHostRopeMainOffset = kMainGroups * 8;              // 256
constexpr int32_t kHostScaleOffset = kHostRopeMainOffset + kResidualGroups * 8;  // 288
constexpr int32_t kHostRopeScaleOffset = kHostScaleOffset + kMainGroups;         // 320
static_assert(kHostRopeScaleOffset + kResidualGroups == kHostRowBytes, "host row layout");

__device__ __forceinline__ uint32_t load_u32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }

// Host word w (0..80) from a device row.
__device__ __forceinline__ uint32_t host_word_from_device(const uint8_t* dev_row, int32_t w) {
  if (w < 64) return load_u32(dev_row + 4 * w);
  if (w < 72) return load_u32(dev_row + residual_main_data_offset((w - 64) >> 1) + 4 * ((w - 64) & 1));
  if (w < 80) return load_u32(dev_row + kScaleOffset + 4 * (w - 72));
  const uint8_t* s = dev_row + residual_main_scale_offset(0);  // main scales at +0, +2, +4, +6
  return uint32_t(s[0]) | (uint32_t(s[2]) << 8) | (uint32_t(s[4]) << 16) | (uint32_t(s[6]) << 24);
}

// Device word v (0 .. row_stride / 4 - 1) from a host row; residual bytes, residual scales and pad are 0.
__device__ __forceinline__ uint32_t device_word_from_host(const uint8_t* host_row, int32_t v) {
  if (v < 64) return load_u32(host_row + 4 * v);
  if (v < 80) {
    int32_t r = (v - 64) >> 2;
    int32_t q = (v - 64) & 3;
    return q < 2 ? load_u32(host_row + kHostRopeMainOffset + 8 * r + 4 * q) : 0U;
  }
  if (v < 88) return load_u32(host_row + kHostScaleOffset + 4 * (v - 80));
  if (v < 90) {
    const uint8_t* s = host_row + kHostRopeScaleOffset + 2 * (v - 88);  // [main r, 0, main r+1, 0]
    return uint32_t(s[0]) | (uint32_t(s[1]) << 16);
  }
  return 0U;  // pad of a 368 stride
}

// Warp-cooperative: all lanes call it for the same row.
__device__ __forceinline__ void pack_row_to_host(const uint8_t* dev_row, uint8_t* host_row, int32_t lane) {
  for (int32_t w = lane; w < kHostWords; w += 32) {
    *reinterpret_cast<uint32_t*>(host_row + 4 * w) = host_word_from_device(dev_row, w);
  }
}

__device__ __forceinline__ void
unpack_row_from_host(const uint8_t* host_row, uint8_t* dev_row, int64_t row_stride_bytes, int32_t lane) {
  for (int32_t v = lane; v < row_stride_bytes / 4; v += 32) {
    *reinterpret_cast<uint32_t*>(dev_row + 4 * v) = device_word_from_host(host_row, v);
  }
}

// ---- multi-layer staging kernels: one launch per staged chunk, all its layers ----
// stage: [pages, layers, units, 324] uint8 (contiguous), item = (page, layer, unit) in stage order;
// device row of item = layer_ptrs[first_layer + layer] + slot_offset_bytes(indices[page * units + unit]).

struct StageParams {
  uint8_t* stage;
  const int64_t* layer_ptrs;  // per-layer device bases, indexed by host layer
  const void* indices;        // device slots, pages * units entries
  int64_t first_layer;
  int64_t stage_layers;
  int64_t units;
  int64_t num_items;
  int64_t page_size;
  int64_t page_stride_bytes;
  int64_t row_stride_bytes;
};

constexpr int32_t kStageWarpsPerBlock = 8;

template <bool kPack, typename TIdx>
__global__ __launch_bounds__(kStageWarpsPerBlock * 32) void stage_kernel(const StageParams p) {
  int32_t lane = threadIdx.x % 32;
  int64_t warps = static_cast<int64_t>(gridDim.x) * kStageWarpsPerBlock;
  for (int64_t item = static_cast<int64_t>(blockIdx.x) * kStageWarpsPerBlock + threadIdx.x / 32; item < p.num_items;
       item += warps) {
    int64_t unit = item % p.units;
    int64_t layer = (item / p.units) % p.stage_layers;
    int64_t page = item / (p.units * p.stage_layers);
    int64_t slot = static_cast<int64_t>(static_cast<const TIdx*>(p.indices)[page * p.units + unit]);
    uint8_t* dev_row = reinterpret_cast<uint8_t*>(p.layer_ptrs[p.first_layer + layer]) +
                       slot_offset_bytes(slot, p.page_size, p.page_stride_bytes, p.row_stride_bytes);
    uint8_t* host_row = p.stage + item * kHostRowBytes;
    if constexpr (kPack) {
      pack_row_to_host(dev_row, host_row, lane);
    } else {
      unpack_row_from_host(host_row, dev_row, p.row_stride_bytes, lane);
    }
  }
}

template <bool kPack>
struct StageKernel {
  // pack:   stage[p, l, u] = host form of device row (layer l, slot indices[p * units + u])
  // unpack: device row (layer first_layer + l, slot indices[...]) = device form of stage[p, l, u]
  static void
  run(tvm::ffi::TensorView stage,
      tvm::ffi::TensorView layer_ptrs,
      tvm::ffi::TensorView indices,
      int64_t first_layer,
      int64_t row_stride_bytes,
      int64_t page_size,
      int64_t page_stride_bytes) {
    using namespace host;
    auto pages = SymbolicSize{"pages"};
    auto layers = SymbolicSize{"layers"};
    auto units = SymbolicSize{"units"};
    auto n = SymbolicSize{"indices"};
    auto idx_dtype = SymbolicDType{};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({pages, layers, units, kHostRowBytes}).with_dtype<uint8_t>().with_device(device).ensure_alignment(4).verify(stage);
    TensorMatcher({-1}).with_strides({1}).with_dtype<int64_t>().with_device(device).verify(layer_ptrs);
    TensorMatcher({n}).with_strides({1}).with_dtype<int32_t, int64_t>(idx_dtype).with_device(device).verify(indices);
    RuntimeCheck(stage.IsContiguous(), "NVFP4 MLA host stage must be contiguous");
    RuntimeCheck(n.unwrap() == pages.unwrap() * units.unwrap(), "NVFP4 MLA host stage / index count mismatch");
    RuntimeCheck(supported_row_stride(row_stride_bytes), "NVFP4 MLA row stride must be 360 or 368");
    RuntimeCheck(page_size >= 1 && page_stride_bytes % 4 == 0, "NVFP4 MLA page stride");
    RuntimeCheck(first_layer >= 0 && first_layer + layers.unwrap() <= layer_ptrs.size(0), "NVFP4 MLA layer range");
    int64_t items = pages.unwrap() * layers.unwrap() * units.unwrap();
    if (items == 0) return;
    const StageParams params{
        static_cast<uint8_t*>(stage.data_ptr()),
        static_cast<const int64_t*>(layer_ptrs.data_ptr()),
        indices.data_ptr(),
        first_layer,
        layers.unwrap(),
        units.unwrap(),
        items,
        page_size,
        page_stride_bytes,
        row_stride_bytes};
    static const uint32_t sm_count = runtime::get_sm_count(device.unwrap().device_id);
    int64_t work_blocks = (items + kStageWarpsPerBlock - 1) / kStageWarpsPerBlock;
    int32_t blocks = static_cast<int32_t>(std::max<int64_t>(1, std::min<int64_t>(work_blocks, int64_t(sm_count) * 8)));
    LaunchKernel(blocks, kStageWarpsPerBlock * 32, device.unwrap())(
        idx_dtype.is_type<int32_t>() ? stage_kernel<kPack, int32_t> : stage_kernel<kPack, int64_t>, params);
  }
};

using PackKernel = StageKernel<true>;
using UnpackKernel = StageKernel<false>;

}  // namespace nvfp4_mla_r360
}  // namespace sglang
