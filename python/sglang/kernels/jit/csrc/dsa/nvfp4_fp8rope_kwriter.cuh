// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// P-side K-only writer of the 352 B "nvfp4.fp8rope" record (no global scale): BF16 k_nope [T, 512] and the already RoPE'd
// BF16 k_pe [T, 64] -> kv_rows[loc]. Byte-identical to the KV role of the fused D writer K2 (nvfp4_fp8rope_fused2_d_writer.cuh):
// same two warps per token, two lanes per NoPE block, quantize_half8<true> with the pair-joined amax, same scale placement, and
// RoPE bytes = fp8_byte of each BF16 value (K2 rounds its rotated pe to BF16 first; here the BF16 input is that value).
// Rows with loc == reserved_skip_index are skipped (pass -1 to write every row). No allocation, no host sync.

#pragma once

#include <sgl_kernel/tensor.h>  // TensorMatcher, SymbolicSize, SymbolicDType, SymbolicDevice
#include <sgl_kernel/utils.h>   // RuntimeCheck, div_ceil

#include <sgl_kernel/utils.cuh>  // LaunchKernel, SGL_DEVICE, PDL helpers, bf16_t

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "nvfp4_fp8rope_core.cuh"

namespace sglang::nvfp4_fp8rope_kwriter {

namespace rec = ::sglang::nvfp4_fp8rope_core;

inline constexpr int kNopeDim = 512;
inline constexpr int kRopeDim = 64;
inline constexpr int kWarpsPerBlock = 4;
inline constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;

struct KWriterParams {
  const bf16_t* __restrict__ k_nope;  // [T, 512]
  const bf16_t* __restrict__ k_pe;    // [T, 64], already RoPE'd
  const void* __restrict__ loc;       // [T], int32 or int64
  uint8_t* __restrict__ kv_rows;      // per-layer base of the record pool
  int64_t k_nope_stride_t;            // elements
  int64_t k_pe_stride_t;
  int64_t page_size;
  int64_t page_stride_bytes;
  int64_t row_stride_bytes;  // 352
  int64_t reserved_skip_index;
  uint32_t num_tokens;
};

SGL_DEVICE int64_t slot_offset_bytes(int64_t slot, int64_t page_size, int64_t page_stride_bytes, int64_t row_stride_bytes) {
  return (slot / page_size) * page_stride_bytes + (slot % page_size) * row_stride_bytes;
}

template <bool kUsePDL, typename TLoc>
__global__ void __launch_bounds__(kThreadsPerBlock) nvfp4_fp8rope_kwriter_kernel(const __grid_constant__ KWriterParams p) {
  using namespace device;
  const uint32_t lane = threadIdx.x % kWarpThreads;
  const uint32_t warp = threadIdx.x / kWarpThreads;
  const uint32_t flat_warp = blockIdx.x * kWarpsPerBlock + warp;

  PDLWaitPrimary<kUsePDL>();
  if (flat_warp >= 2 * p.num_tokens) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }
  // Two warps per token: warp hw quantizes NoPE blocks [16 * hw, 16 * hw + 16), two lanes per block; warp 0 also writes RoPE pair `lane`.
  const uint32_t t = flat_warp >> 1;
  const uint32_t hw = flat_warp & 1;
  const int64_t loc = static_cast<int64_t>(static_cast<const TLoc*>(p.loc)[t]);
  uint32_t rw = 0;
  if (hw == 0) rw = reinterpret_cast<const uint32_t*>(p.k_pe + static_cast<int64_t>(t) * p.k_pe_stride_t)[lane];
  const uint32_t blk = hw * 16 + (lane >> 1);
  const uint32_t half = lane & 1;
  const uint4 na = *reinterpret_cast<const uint4*>(p.k_nope + static_cast<int64_t>(t) * p.k_nope_stride_t + blk * 16 + half * 8);

  PDLTriggerSecondary<kUsePDL>();

  float v[8];
  const uint32_t nw[4] = {na.x, na.y, na.z, na.w};
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[2 * i] = __uint_as_float(nw[i] << 16);
    v[2 * i + 1] = __uint_as_float(nw[i] & 0xffff0000u);
    amax = fmaxf(amax, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  uint32_t packed;
  __nv_fp8_storage_t s8;
  rec::quantize_half8<true>(v, amax, packed, s8);
  if (loc != p.reserved_skip_index) {
    uint8_t* record = p.kv_rows + slot_offset_bytes(loc, p.page_size, p.page_stride_bytes, p.row_stride_bytes);
    *reinterpret_cast<uint32_t*>(record + 8 * blk + 4 * half) = packed;
    if (half == 0) record[rec::kScaleOff + 8 * (blk & 3) + (blk >> 2)] = static_cast<uint8_t>(s8);
    if (hw == 0) {
      *reinterpret_cast<uint16_t*>(record + rec::kRopeOff + 2 * lane) =
          static_cast<uint16_t>(rec::fp8_byte(__uint_as_float(rw << 16)) | (static_cast<uint32_t>(rec::fp8_byte(__uint_as_float(rw & 0xffff0000u))) << 8));
    }
  }
}

template <bool kUsePDL>
struct KWriterKernel {
  template <typename TLoc>
  static constexpr auto kernel = nvfp4_fp8rope_kwriter_kernel<kUsePDL, TLoc>;

  // kv_rows: [slots, 352] uint8 view of one layer's record pool (stride(0) = 352); page_size / page_stride_bytes as K2 (page_size 1 = flat).
  static void run(tvm::ffi::TensorView kv_rows,
      tvm::ffi::TensorView loc,
      tvm::ffi::TensorView k_nope,
      tvm::ffi::TensorView k_pe,
      int64_t reserved_skip_index,
      int64_t page_size,
      int64_t page_stride_bytes) {
    using namespace host;

    auto T = SymbolicSize{"num_tokens"};
    auto D_nope = SymbolicSize{"nope_dim"};
    auto D_rope = SymbolicSize{"rope_dim"};
    auto S_kn_t = SymbolicSize{"k_nope_stride_t"};
    auto S_kp_t = SymbolicSize{"k_pe_stride_t"};
    auto loc_dtype = SymbolicDType{};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    D_nope.set_value(kNopeDim);
    D_rope.set_value(kRopeDim);

    TensorMatcher({T, D_nope}).with_strides({S_kn_t, 1}).with_dtype<bf16_t>().with_device(device).verify(k_nope);
    TensorMatcher({T, D_rope}).with_strides({S_kp_t, 1}).with_dtype<bf16_t>().with_device(device).verify(k_pe);
    TensorMatcher({T}).with_strides({1}).with_dtype<int32_t, int64_t>(loc_dtype).with_device(device).verify(loc);
    TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<uint8_t>().with_device(device).verify(kv_rows);

    const int64_t row_stride = kv_rows.stride(0);
    const int64_t row_align = 16;  // 352 = 22 * 16
    const auto aligned = [](const void* ptr, int64_t align) {
      return reinterpret_cast<uintptr_t>(ptr) % static_cast<uintptr_t>(align) == 0;
    };
    RuntimeCheck(row_stride == rec::kRecBytes && kv_rows.size(1) == row_stride, "fp8rope record row stride must be 352");
    RuntimeCheck(aligned(kv_rows.data_ptr(), row_align), "fp8rope records misaligned");
    RuntimeCheck(
        page_size >= 1 && page_stride_bytes % row_align == 0 && (page_size == 1 || page_stride_bytes >= page_size * row_stride),
        "fp8rope record page stride");
    RuntimeCheck(aligned(k_nope.data_ptr(), 16) && (S_kn_t.unwrap() * 2) % 16 == 0, "k_nope base/stride must be 16-byte aligned");
    RuntimeCheck(aligned(k_pe.data_ptr(), 4) && (S_kp_t.unwrap() * 2) % 4 == 0, "k_pe base/stride must be 4-byte aligned");

    const auto num_tokens = static_cast<uint32_t>(T.unwrap());
    if (num_tokens == 0) return;

    const auto params = KWriterParams{
        .k_nope = static_cast<const bf16_t*>(k_nope.data_ptr()),
        .k_pe = static_cast<const bf16_t*>(k_pe.data_ptr()),
        .loc = loc.data_ptr(),
        .kv_rows = static_cast<uint8_t*>(kv_rows.data_ptr()),
        .k_nope_stride_t = S_kn_t.unwrap(),
        .k_pe_stride_t = S_kp_t.unwrap(),
        .page_size = page_size,
        .page_stride_bytes = page_stride_bytes,
        .row_stride_bytes = row_stride,
        .reserved_skip_index = reserved_skip_index,
        .num_tokens = num_tokens,
    };
    const auto kernel_ptr = loc_dtype.is_type<int32_t>() ? kernel<int32_t> : kernel<int64_t>;
    const uint32_t num_blocks = div_ceil(2 * num_tokens, static_cast<uint32_t>(kWarpsPerBlock));
    LaunchKernel(num_blocks, kThreadsPerBlock, device.unwrap()).enable_pdl(kUsePDL)(kernel_ptr, params);
  }
};

}  // namespace sglang::nvfp4_fp8rope_kwriter
