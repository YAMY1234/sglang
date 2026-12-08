/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Full-row host tier for the device NVFP4 MLA row (SGLANG_NVFP4_HOST_FULL_ROW=1, lead 11-24): HiCache L2 / L3 keep the
 * whole device row (stride 360 or 368: data, RoPE residual, every E4M3 scale, pad). The copy-only twin of
 * nvfp4_mla_row360_host.cuh's stage kernel: same layer-pointer table, same stage order (page, layer, unit), one launch per
 * staged chunk covering all its layers; the stage row is the device stride and the copy is word for word (no shuffle).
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
namespace nvfp4_mla_fullrow {

using nvfp4_mla_r360::slot_offset_bytes;
using nvfp4_mla_r360::supported_row_stride;

// stage: [pages, layers, units, row_stride] uint8 (contiguous), item = (page, layer, unit) in stage order;
// device row of item = layer_ptrs[first_layer + layer] + slot_offset_bytes(indices[page * units + unit]).
struct FullRowStageParams {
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

template <bool kToStage, typename TIdx>
__global__ __launch_bounds__(kStageWarpsPerBlock * 32) void fullrow_stage_kernel(const FullRowStageParams p) {
  int32_t lane = threadIdx.x % 32;
  int64_t warps = static_cast<int64_t>(gridDim.x) * kStageWarpsPerBlock;
  int32_t words = static_cast<int32_t>(p.row_stride_bytes / 4);
  for (int64_t item = static_cast<int64_t>(blockIdx.x) * kStageWarpsPerBlock + threadIdx.x / 32; item < p.num_items;
       item += warps) {
    int64_t unit = item % p.units;
    int64_t layer = (item / p.units) % p.stage_layers;
    int64_t page = item / (p.units * p.stage_layers);
    int64_t slot = static_cast<int64_t>(static_cast<const TIdx*>(p.indices)[page * p.units + unit]);
    uint32_t* dev_row = reinterpret_cast<uint32_t*>(
        reinterpret_cast<uint8_t*>(p.layer_ptrs[p.first_layer + layer]) +
        slot_offset_bytes(slot, p.page_size, p.page_stride_bytes, p.row_stride_bytes));
    uint32_t* host_row = reinterpret_cast<uint32_t*>(p.stage + item * p.row_stride_bytes);
    for (int32_t w = lane; w < words; w += 32) {
      if constexpr (kToStage) {
        host_row[w] = dev_row[w];
      } else {
        dev_row[w] = host_row[w];
      }
    }
  }
}

template <bool kToStage>
struct FullRowStageKernel {
  // to_stage:   stage[p, l, u] = device row (layer l, slot indices[p * units + u]), whole row
  // from_stage: device row (layer first_layer + l, slot indices[...]) = stage[p, l, u], whole row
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
    auto row = SymbolicSize{"row"};
    auto n = SymbolicSize{"indices"};
    auto idx_dtype = SymbolicDType{};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({pages, layers, units, row}).with_dtype<uint8_t>().with_device(device).ensure_alignment(4).verify(stage);
    TensorMatcher({-1}).with_strides({1}).with_dtype<int64_t>().with_device(device).verify(layer_ptrs);
    TensorMatcher({n}).with_strides({1}).with_dtype<int32_t, int64_t>(idx_dtype).with_device(device).verify(indices);
    RuntimeCheck(stage.IsContiguous(), "NVFP4 MLA full-row stage must be contiguous");
    RuntimeCheck(row.unwrap() == row_stride_bytes, "NVFP4 MLA full-row stage row must equal the device row stride");
    RuntimeCheck(n.unwrap() == pages.unwrap() * units.unwrap(), "NVFP4 MLA full-row stage / index count mismatch");
    RuntimeCheck(supported_row_stride(row_stride_bytes), "NVFP4 MLA row stride must be 360 or 368");
    RuntimeCheck(page_size >= 1 && page_stride_bytes % 4 == 0, "NVFP4 MLA page stride");
    RuntimeCheck(first_layer >= 0 && first_layer + layers.unwrap() <= layer_ptrs.size(0), "NVFP4 MLA layer range");
    int64_t items = pages.unwrap() * layers.unwrap() * units.unwrap();
    if (items == 0) return;
    const FullRowStageParams params{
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
        idx_dtype.is_type<int32_t>() ? fullrow_stage_kernel<kToStage, int32_t> : fullrow_stage_kernel<kToStage, int64_t>,
        params);
  }
};

using ToStageKernel = FullRowStageKernel<true>;
using FromStageKernel = FullRowStageKernel<false>;

}  // namespace nvfp4_mla_fullrow
}  // namespace sglang
