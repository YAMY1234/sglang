// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// HiCache stage copy for P's 352 B "nvfp4.fp8rope" record pool (SGLANG_DSA_P_RECORDS): the full-row stage kernel of
// nvfp4_mla_fullrow_stage.cuh (same params, same stage order, word-for-word copy) launched at the record width. A separate
// module so the 360 / 368 B full-row build and its checks stay exactly as they are.

#pragma once

#include "nvfp4_mla_fullrow_stage.cuh"

namespace sglang {
namespace nvfp4_mla_record_stage {

using nvfp4_mla_fullrow::FullRowStageParams;
using nvfp4_mla_fullrow::fullrow_stage_kernel;
using nvfp4_mla_fullrow::kStageWarpsPerBlock;

constexpr int64_t kRecordBytes = 352;

template <bool kToStage>
struct RecordStageKernel {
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
    RuntimeCheck(stage.IsContiguous(), "record stage must be contiguous");
    RuntimeCheck(row_stride_bytes == kRecordBytes, "record stage row must be 352 B");
    RuntimeCheck(row.unwrap() == row_stride_bytes, "record stage row must equal the device row stride");
    RuntimeCheck(n.unwrap() == pages.unwrap() * units.unwrap(), "record stage / index count mismatch");
    RuntimeCheck(page_size >= 1 && page_stride_bytes % 4 == 0, "record page stride");
    RuntimeCheck(first_layer >= 0 && first_layer + layers.unwrap() <= layer_ptrs.size(0), "record layer range");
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

using ToStageKernel = RecordStageKernel<true>;
using FromStageKernel = RecordStageKernel<false>;

}  // namespace nvfp4_mla_record_stage
}  // namespace sglang
