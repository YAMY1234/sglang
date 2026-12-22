// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// D-side MLA KV half for the TRT NVFP4 row (368 B stride; layout: nvfp4_mla_row360_layout.cuh), in ONE
// PDL launch per layer:
//   q:  GPT-J RoPE of q_pe and E4M3 quantization of q = [q_nope | q_pe] into q_out [T, H, 576]. The device
//       code of this role is adapted from sgl_nvidia_mega glm5_3/ll/csrc/attention/mla_kv_half.cuh
//       (Apache-2.0, bit-identical to FlashInfer mla_rope_quantize_fp8 on Rubin) with the same instruction
//       shapes: mul.rn.ftz / fma.rn.ftz RoPE, cvt.rn.satfinite.e4m3x2.f32.
//   k:  GPT-J RoPE of k_pe with the same FMA shapes, rounded to BF16 as the stock BF16 path stores it, then
//       [k_nope | k_pe] quantized into the row at kv_rows[loc] by formal's core quantizer
//       (quantize_group_to_row, TRT numerics); rows with loc == reserved_skip_index are skipped.
// No allocation, no host sync.
// P variant (large M): each Q warp handles kHPW heads of one token, all loads issued before any store
// (more bytes in flight per lane, kHPW x fewer CTAs). Per-element math is the D kernel's, so the bytes are identical.

#pragma once

#include <sgl_kernel/tensor.h>  // TensorMatcher, SymbolicSize, SymbolicDType, SymbolicDevice
#include <sgl_kernel/utils.h>   // RuntimeCheck, div_ceil

#include <sgl_kernel/utils.cuh>  // LaunchKernel, SGL_DEVICE, PDL helpers, bf16_t

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

// formal's core (trtrow-core/csrc/dsa), included read-only.
#include "nvfp4_mla_row360_quant.cuh"
#include "nvfp4_fp8rope_core.cuh"

namespace sglang::nvfp4_fp8rope_fused_p {

namespace r360 = ::sglang::nvfp4_mla_r360;
namespace rec = ::sglang::nvfp4_fp8rope_core;

inline constexpr int kNopeDim = 512;
inline constexpr int kRopeDim = 64;
inline constexpr int kQRowBytes = kNopeDim + kRopeDim;  // one FP8 q row
inline constexpr int kWarpsPerBlock = 4;
inline constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;
static_assert(r360::kHeadDim == kQRowBytes && r360::kResidualDim == kRopeDim, "row360 core shape");
static_assert(r360::kMainGroups == 32 && r360::kResidualGroups == 4, "one lane per nope group, lanes 0..3 per RoPE group");

struct WriterParams {
  const bf16_t* __restrict__ q_nope;        // [T, H, 512], absorbed q_nope
  const bf16_t* __restrict__ q_pe;          // [T, H, 64]
  const bf16_t* __restrict__ k_nope;        // [T, 512], normalized latent
  const bf16_t* __restrict__ k_pe;          // [T, 64], before RoPE
  const float* __restrict__ cos_sin_cache;  // [P, 64]: cos[0, 32) | sin[32, 64)
  const void* __restrict__ positions;       // [T], int32 or int64
  const void* __restrict__ loc;             // [T], int32 or int64
  uint8_t* __restrict__ q_out;              // [T, H, 576] FP8
  uint8_t* __restrict__ kv_rows;            // per-layer base of the row pool
  const float* __restrict__ kv_quant_scale; // [1] device: global quant scale (448 * 6 / amax)
  int64_t q_nope_stride_t;                  // elements
  int64_t q_nope_stride_h;
  int64_t q_pe_stride_t;
  int64_t q_pe_stride_h;
  int64_t k_nope_stride_t;
  int64_t k_pe_stride_t;
  int64_t q_out_stride_t;  // bytes (FP8)
  int64_t q_out_stride_h;
  int64_t page_size;
  int64_t page_stride_bytes;
  int64_t row_stride_bytes;  // 368 (or 360)
  int64_t reserved_skip_index;
  float quant_scale_q;
  uint32_t num_tokens;
  uint32_t num_heads;
  uint32_t* debug_pe = nullptr;  // test only: rotated BF16 k_pe as [T, 32] words
};

// ---- mla_kv_half.cuh device functions (same instructions) ----------------------------------

SGL_DEVICE float2 unpack_bf16x2(uint32_t word) {
  bf16x2_t v;
  *reinterpret_cast<uint32_t*>(&v) = word;
  return __bfloat1622float2(v);  // exact
}

// RopeQuantizeKernel is built with -use_fast_math: its FP32 ops are FTZ. Pin the same instructions.
SGL_DEVICE float mul_ftz(float a, float b) {
  float d;
  asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

SGL_DEVICE float fma_ftz(float a, float b, float c) {
  float d;
  asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
  return d;
}

// cvt.rn.satfinite.e4m3x2.f32; the first value lands in the low byte.
SGL_DEVICE uint16_t to_fp8x2(float a, float b) {
  return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
}

// Eight bf16 (one 16-byte word) -> eight E4M3 bytes, each value times `scale`.
SGL_DEVICE uint2 bf16x8_to_fp8x8(const uint4 v, float scale) {
  const uint32_t words[4] = {v.x, v.y, v.z, v.w};
  uint16_t pairs[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f = unpack_bf16x2(words[j]);
    pairs[j] = to_fp8x2(mul_ftz(f.x, scale), mul_ftz(f.y, scale));
  }
  return make_uint2(
      static_cast<uint32_t>(pairs[0]) | (static_cast<uint32_t>(pairs[1]) << 16),
      static_cast<uint32_t>(pairs[2]) | (static_cast<uint32_t>(pairs[3]) << 16));
}

// GPT-J RoPE of one pair (FMA shapes of the FlashInfer 0.7.1 sm_103a RopeQuantizeKernel SASS):
//   even = fma(x0, c, -(x1 * s)), odd = fma(x1, c, x0 * s).
SGL_DEVICE float2 rope_pair(uint32_t word, float cos_v, float sin_v) {
  const float2 x = unpack_bf16x2(word);
  return make_float2(fma_ftz(x.x, cos_v, -mul_ftz(x.y, sin_v)), fma_ftz(x.y, cos_v, mul_ftz(x.x, sin_v)));
}

SGL_DEVICE uint16_t rope_pair_to_fp8x2(uint32_t word, float cos_v, float sin_v, float scale) {
  const float2 r = rope_pair(word, cos_v, sin_v);
  return to_fp8x2(mul_ftz(r.x, scale), mul_ftz(r.y, scale));
}

// ---- kernel ---------------------------------------------------------------------------------

template <bool kUsePDL, int kHPW, typename TPos, typename TLoc>
__global__ void __launch_bounds__(kThreadsPerBlock) nvfp4_fp8rope_fused_p_writer_kernel(const __grid_constant__ WriterParams p) {
  using namespace device;
  // One warp's rotated k_pe in BF16 (64 values): lanes 0..3 each quantize one 16-value RoPE group from here.
  __shared__ __align__(16) uint32_t staged_pe[kWarpsPerBlock][kRopeDim / 2];
  const uint32_t lane = threadIdx.x % kWarpThreads;
  const uint32_t warp = threadIdx.x / kWarpThreads;
  const uint32_t flat_warp = blockIdx.x * kWarpsPerBlock + warp;
  const uint32_t num_q_warps = p.num_tokens * p.num_heads / kHPW;

  if (flat_warp < 2 * p.num_tokens) {
    // ---- KV role: TWO warps per token; warp 0 rotates k_pe (pair `lane`), both warps quantize 16 NoPE blocks each with two lanes per block --------------
    const uint32_t t = flat_warp >> 1;
    const uint32_t hw = flat_warp & 1;

    PDLWaitPrimary<kUsePDL>();

    const int64_t pos = static_cast<int64_t>(static_cast<const TPos*>(p.positions)[t]);
    const int64_t loc = static_cast<int64_t>(static_cast<const TLoc*>(p.loc)[t]);
    uint32_t pe_word = 0;
    float cos_v = 0.0f, sin_v = 0.0f;
    if (hw == 0) {
      pe_word = reinterpret_cast<const uint32_t*>(p.k_pe + static_cast<int64_t>(t) * p.k_pe_stride_t)[lane];
      cos_v = p.cos_sin_cache[pos * kRopeDim + lane];
      sin_v = p.cos_sin_cache[pos * kRopeDim + kRopeDim / 2 + lane];
    }
    const uint32_t blk = hw * 16 + (lane >> 1);
    const uint32_t half = lane & 1;
    const uint4 na = *reinterpret_cast<const uint4*>(p.k_nope + static_cast<int64_t>(t) * p.k_nope_stride_t + blk * 16 + half * 8);

    PDLTriggerSecondary<kUsePDL>();

    uint32_t rw = 0;
    if (hw == 0) {
      const float2 r = rope_pair(pe_word, cos_v, sin_v);
      const bf16x2_t rb = __floats2bfloat162_rn(r.x, r.y);  // element 2 * lane in the low half
      rw = *reinterpret_cast<const uint32_t*>(&rb);
      if (p.debug_pe != nullptr) p.debug_pe[static_cast<int64_t>(t) * 32 + lane] = rw;
    }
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
      uint8_t* record = p.kv_rows + r360::slot_offset_bytes(loc, p.page_size, p.page_stride_bytes, p.row_stride_bytes);
      *reinterpret_cast<uint32_t*>(record + 8 * blk + 4 * half) = packed;
      if (half == 0) record[rec::kScaleOff + 8 * (blk & 3) + (blk >> 2)] = static_cast<uint8_t>(s8);
      if (hw == 0) {
        *reinterpret_cast<uint16_t*>(record + rec::kRopeOff + 2 * lane) =
            static_cast<uint16_t>(rec::fp8_byte(__uint_as_float(rw << 16)) | (static_cast<uint32_t>(rec::fp8_byte(__uint_as_float(rw & 0xffff0000u))) << 8));
      }
    }
  } else if (flat_warp - 2 * p.num_tokens < num_q_warps) {
    // ---- Q role: one warp per (token, kHPW heads); loads for all kHPW rows first, then convert + store ----
    const uint32_t q_row0 = (flat_warp - 2 * p.num_tokens) * kHPW;
    const uint32_t t = q_row0 / p.num_heads;
    const uint32_t h0 = q_row0 % p.num_heads;

    PDLWaitPrimary<kUsePDL>();

    const int64_t pos = static_cast<int64_t>(static_cast<const TPos*>(p.positions)[t]);
    uint4 a0[kHPW], a1[kHPW];
    uint32_t pe_word[kHPW];
#pragma unroll
    for (int i = 0; i < kHPW; ++i) {
      const uint32_t h = h0 + i;
      const bf16_t* nope_row = p.q_nope + static_cast<int64_t>(t) * p.q_nope_stride_t + h * p.q_nope_stride_h;
      const bf16_t* pe_row = p.q_pe + static_cast<int64_t>(t) * p.q_pe_stride_t + h * p.q_pe_stride_h;
      a0[i] = reinterpret_cast<const uint4*>(nope_row)[2 * lane];
      a1[i] = reinterpret_cast<const uint4*>(nope_row)[2 * lane + 1];
      pe_word[i] = reinterpret_cast<const uint32_t*>(pe_row)[lane];
    }
    const float cos_v = p.cos_sin_cache[pos * kRopeDim + lane];
    const float sin_v = p.cos_sin_cache[pos * kRopeDim + kRopeDim / 2 + lane];

    PDLTriggerSecondary<kUsePDL>();

#pragma unroll
    for (int i = 0; i < kHPW; ++i) {
      const uint2 lo = bf16x8_to_fp8x8(a0[i], p.quant_scale_q);
      const uint2 hi = bf16x8_to_fp8x8(a1[i], p.quant_scale_q);
      uint8_t* out = p.q_out + static_cast<int64_t>(t) * p.q_out_stride_t + (h0 + i) * p.q_out_stride_h;
      reinterpret_cast<uint4*>(out)[lane] = make_uint4(lo.x, lo.y, hi.x, hi.y);
      reinterpret_cast<uint16_t*>(out + kNopeDim)[lane] = rope_pair_to_fp8x2(pe_word[i], cos_v, sin_v, p.quant_scale_q);
    }
  } else {
    PDLWaitPrimary<kUsePDL>();
    PDLTriggerSecondary<kUsePDL>();
  }
}

template <bool kUsePDL, int kHPW>
struct WriterKernel {
  template <typename TPos, typename TLoc>
  static constexpr auto kernel = nvfp4_fp8rope_fused_p_writer_kernel<kUsePDL, kHPW, TPos, TLoc>;

  // kv_rows: [slots, row_stride] uint8 view of one layer's pool (stride(0) = row stride, 368 or 360);
  // page_size / page_stride_bytes describe a paged pool (page_size 1 = flat), as formal's WriteKernel.
  static void
  run_impl(tvm::ffi::TensorView q_nope,
      tvm::ffi::TensorView q_pe,
      tvm::ffi::TensorView k_nope,
      tvm::ffi::TensorView k_pe,
      tvm::ffi::TensorView cos_sin_cache,
      tvm::ffi::TensorView positions,
      tvm::ffi::TensorView loc,
      tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView kv_rows,
      tvm::ffi::TensorView kv_quant_scale,
      float quant_scale_q,
      int64_t reserved_skip_index,
      int64_t page_size,
      int64_t page_stride_bytes,
      uint32_t* debug_pe) {
    using namespace host;

    auto T = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"num_heads"};
    auto D_nope = SymbolicSize{"nope_dim"};
    auto D_rope = SymbolicSize{"rope_dim"};
    auto D_row = SymbolicSize{"row_dim"};
    auto S_qn_t = SymbolicSize{"q_nope_stride_t"};
    auto S_qn_h = SymbolicSize{"q_nope_stride_h"};
    auto S_qp_t = SymbolicSize{"q_pe_stride_t"};
    auto S_qp_h = SymbolicSize{"q_pe_stride_h"};
    auto S_kn_t = SymbolicSize{"k_nope_stride_t"};
    auto S_kp_t = SymbolicSize{"k_pe_stride_t"};
    auto S_qo_t = SymbolicSize{"q_out_stride_t"};
    auto S_qo_h = SymbolicSize{"q_out_stride_h"};
    auto pos_dtype = SymbolicDType{};
    auto loc_dtype = SymbolicDType{};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    D_nope.set_value(kNopeDim);
    D_rope.set_value(kRopeDim);
    D_row.set_value(kQRowBytes);

    TensorMatcher({T, H, D_nope}).with_strides({S_qn_t, S_qn_h, 1}).with_dtype<bf16_t>().with_device(device).verify(q_nope);
    TensorMatcher({T, H, D_rope}).with_strides({S_qp_t, S_qp_h, 1}).with_dtype<bf16_t>().with_device(device).verify(q_pe);
    TensorMatcher({T, D_nope}).with_strides({S_kn_t, 1}).with_dtype<bf16_t>().with_device(device).verify(k_nope);
    TensorMatcher({T, D_rope}).with_strides({S_kp_t, 1}).with_dtype<bf16_t>().with_device(device).verify(k_pe);
    TensorMatcher({-1, D_rope}).with_strides({D_rope, 1}).with_dtype<float>().with_device(device).verify(cos_sin_cache);
    TensorMatcher({T}).with_strides({1}).with_dtype<int32_t, int64_t>(pos_dtype).with_device(device).verify(positions);
    TensorMatcher({T}).with_strides({1}).with_dtype<int32_t, int64_t>(loc_dtype).with_device(device).verify(loc);
    TensorMatcher({T, H, D_row})
        .with_strides({S_qo_t, S_qo_h, 1})
        .with_dtype<fp8_e4m3_t, uint8_t>()
        .with_device(device)
        .verify(q_out);
    TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<uint8_t>().with_device(device).verify(kv_rows);
    TensorMatcher({1}).with_dtype<float>().with_device(device).verify(kv_quant_scale);

    const int64_t row_stride = kv_rows.stride(0);
    const int64_t row_align = 16;   // 352 = 22 * 16
    const auto aligned = [](const void* ptr, int64_t align) {
      return reinterpret_cast<uintptr_t>(ptr) % static_cast<uintptr_t>(align) == 0;
    };
    RuntimeCheck(row_stride == rec::kRecBytes && kv_rows.size(1) == row_stride, "fp8rope record row stride must be 352");
    RuntimeCheck(aligned(kv_rows.data_ptr(), row_align), "NVFP4 MLA rows misaligned for their stride");
    RuntimeCheck(
        page_size >= 1 && page_stride_bytes % row_align == 0 &&
            (page_size == 1 || page_stride_bytes >= page_size * row_stride),
        "NVFP4 MLA page stride");
    RuntimeCheck(
        aligned(q_nope.data_ptr(), 16) && (S_qn_t.unwrap() * 2) % 16 == 0 && (S_qn_h.unwrap() * 2) % 16 == 0,
        "q_nope base/strides must be 16-byte aligned");
    RuntimeCheck(
        aligned(q_pe.data_ptr(), 4) && (S_qp_t.unwrap() * 2) % 4 == 0 && (S_qp_h.unwrap() * 2) % 4 == 0,
        "q_pe base/strides must be 4-byte aligned");
    RuntimeCheck(
        aligned(k_nope.data_ptr(), 16) && (S_kn_t.unwrap() * 2) % 16 == 0, "k_nope base/stride must be 16-byte aligned");
    RuntimeCheck(
        aligned(k_pe.data_ptr(), 4) && (S_kp_t.unwrap() * 2) % 4 == 0, "k_pe base/stride must be 4-byte aligned");
    RuntimeCheck(
        aligned(q_out.data_ptr(), 16) && S_qo_t.unwrap() % 16 == 0 && S_qo_h.unwrap() % 16 == 0,
        "q_out base/strides must be 16-byte aligned");

    const auto num_tokens = static_cast<uint32_t>(T.unwrap());
    const auto num_heads = static_cast<uint32_t>(H.unwrap());
    if (num_tokens == 0) return;
    RuntimeCheck(num_heads % kHPW == 0, "num_heads must be a multiple of kHPW");

    const auto params = WriterParams{
        .q_nope = static_cast<const bf16_t*>(q_nope.data_ptr()),
        .q_pe = static_cast<const bf16_t*>(q_pe.data_ptr()),
        .k_nope = static_cast<const bf16_t*>(k_nope.data_ptr()),
        .k_pe = static_cast<const bf16_t*>(k_pe.data_ptr()),
        .cos_sin_cache = static_cast<const float*>(cos_sin_cache.data_ptr()),
        .positions = positions.data_ptr(),
        .loc = loc.data_ptr(),
        .q_out = static_cast<uint8_t*>(q_out.data_ptr()),
        .kv_rows = static_cast<uint8_t*>(kv_rows.data_ptr()),
        .kv_quant_scale = static_cast<const float*>(kv_quant_scale.data_ptr()),
        .q_nope_stride_t = S_qn_t.unwrap(),
        .q_nope_stride_h = S_qn_h.unwrap(),
        .q_pe_stride_t = S_qp_t.unwrap(),
        .q_pe_stride_h = S_qp_h.unwrap(),
        .k_nope_stride_t = S_kn_t.unwrap(),
        .k_pe_stride_t = S_kp_t.unwrap(),
        .q_out_stride_t = S_qo_t.unwrap(),
        .q_out_stride_h = S_qo_h.unwrap(),
        .page_size = page_size,
        .page_stride_bytes = page_stride_bytes,
        .row_stride_bytes = row_stride,
        .reserved_skip_index = reserved_skip_index,
        .quant_scale_q = quant_scale_q,
        .num_tokens = num_tokens,
        .num_heads = num_heads,
        .debug_pe = debug_pe,
    };

    const bool pos32 = pos_dtype.is_type<int32_t>();
    const bool loc32 = loc_dtype.is_type<int32_t>();
    const auto kernel_ptr = pos32 ? (loc32 ? kernel<int32_t, int32_t> : kernel<int32_t, int64_t>)
                                  : (loc32 ? kernel<int64_t, int32_t> : kernel<int64_t, int64_t>);
    const uint32_t total_warps = 2 * num_tokens + num_tokens * num_heads / kHPW;
    const uint32_t num_blocks = div_ceil(total_warps, static_cast<uint32_t>(kWarpsPerBlock));
    LaunchKernel(num_blocks, kThreadsPerBlock, device.unwrap()).enable_pdl(kUsePDL)(kernel_ptr, params);
  }

  static void run(tvm::ffi::TensorView q_nope, tvm::ffi::TensorView q_pe, tvm::ffi::TensorView k_nope, tvm::ffi::TensorView k_pe, tvm::ffi::TensorView cos_sin_cache,
      tvm::ffi::TensorView positions, tvm::ffi::TensorView loc, tvm::ffi::TensorView q_out, tvm::ffi::TensorView kv_rows, tvm::ffi::TensorView kv_quant_scale,
      float quant_scale_q, int64_t reserved_skip_index, int64_t page_size, int64_t page_stride_bytes) {
    run_impl(q_nope, q_pe, k_nope, k_pe, cos_sin_cache, positions, loc, q_out, kv_rows, kv_quant_scale, quant_scale_q, reserved_skip_index, page_size, page_stride_bytes, nullptr);
  }
  static void run_debug(tvm::ffi::TensorView q_nope, tvm::ffi::TensorView q_pe, tvm::ffi::TensorView k_nope, tvm::ffi::TensorView k_pe, tvm::ffi::TensorView cos_sin_cache,
      tvm::ffi::TensorView positions, tvm::ffi::TensorView loc, tvm::ffi::TensorView q_out, tvm::ffi::TensorView kv_rows, tvm::ffi::TensorView kv_quant_scale,
      float quant_scale_q, int64_t reserved_skip_index, int64_t page_size, int64_t page_stride_bytes, tvm::ffi::TensorView debug_pe) {
    run_impl(q_nope, q_pe, k_nope, k_pe, cos_sin_cache, positions, loc, q_out, kv_rows, kv_quant_scale, quant_scale_q, reserved_skip_index, page_size, page_stride_bytes, static_cast<uint32_t*>(debug_pe.data_ptr()));
  }
};

}  // namespace sglang::nvfp4_fp8rope_fused_p
