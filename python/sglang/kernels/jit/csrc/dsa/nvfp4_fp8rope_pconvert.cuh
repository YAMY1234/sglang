// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// K1 bulk: P-side send-time conversion of TRT NVFP4 MLA rows (368 B stride, 64-row pages) to 352 B "nvfp4.fp8rope" records in a compact staging buffer, ALL LAYERS in ONE launch.
// Row math is byte-for-byte the K1 kernel's (nvfp4_fp8rope_convert_d.cuh): same decode, same single record quantization. Work item = (layer, page-list entry, row); one warp per row,
// grid-stride loop so a launch can be capped at `max_ctas` CTAs (side-stream use). Pointer tables (per-layer src/dst base addresses) and the page lists live in device memory: no host sync.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

#include "nvfp4_fp8rope_core.cuh"

namespace sglang::nvfp4_fp8rope_pconvert {

namespace core = ::sglang::nvfp4_fp8rope_core;

inline constexpr int kWarpsPerBlock = 8;
inline constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;
inline constexpr int kScaleOffset = 320;
inline constexpr int kResidualDataOffset = 256;
inline constexpr int kRopeScaleOffset = 352;
inline constexpr int kSrcRowBytes = 368;

struct BulkParams {
  const int64_t* __restrict__ src_bases;  // [layers] device addresses of each layer's source pool
  const int64_t* __restrict__ dst_bases;  // [layers] device addresses of each layer's staging area; nullptr: contiguous staging dst_base + (layer * n_pages + page_list_index) * dst_page_stride
  uint8_t* __restrict__ dst_base;
  int64_t n_pages;
  const int64_t* __restrict__ src_pages;  // [n_pages] source page index (shared by all layers)
  const int64_t* __restrict__ dst_pages;  // [n_pages] destination page index (unused when dst_bases is null)
  int64_t src_page_stride;                // bytes
  int64_t dst_page_stride;                // bytes
  int64_t total_rows;                     // layers * n_pages * rows_per_page
  int64_t rows_per_layer;                 // n_pages * rows_per_page
  uint32_t rows_per_page;
  float global_dequant_scale;
};

// E2M1 -> FP32 by bit arithmetic (a divergent constant-memory lookup serializes across the warp): codes 0..7 = 0, .5, 1, 1.5, 2, 3, 4, 6
__device__ __forceinline__ float e2m1_value(uint32_t nibble) {
  const uint32_t e = (nibble >> 1) & 3u, m = nibble & 1u;
  const uint32_t bits = e ? (((e + 126u) << 23) | (m << 22)) : (m ? 0x3F000000u : 0u);
  return __uint_as_float(bits | ((nibble & 8u) << 28));
}

template <bool kRecipScale>
__device__ __forceinline__ void convert_row(const uint8_t* __restrict__ row, uint8_t* __restrict__ rec, uint32_t lane, float gds) {
  
  // NoPE group `lane`: 8 packed bytes, one scale byte
  const uint2 pk = *reinterpret_cast<const uint2*>(row + 8 * lane);
  const float sc = __fmul_rn(core::e4m3_to_f32(static_cast<__nv_fp8_storage_t>(row[kScaleOffset + lane])), gds);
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
  const float msc = __fmul_rn(core::e4m3_to_f32(static_cast<__nv_fp8_storage_t>(row[kRopeScaleOffset + 2 * r])), gds);
  const float rsc = __fmul_rn(core::e4m3_to_f32(static_cast<__nv_fp8_storage_t>(row[kRopeScaleOffset + 2 * r + 1])), gds);
  const float x0 = __fadd_rn(__fmul_rn(e2m1_value(mb & 0xFu), msc), __fmul_rn(e2m1_value(rb & 0xFu), rsc));
  const float x1 = __fadd_rn(__fmul_rn(e2m1_value(mb >> 4), msc), __fmul_rn(e2m1_value(rb >> 4), rsc));
  *reinterpret_cast<uint16_t*>(rec + core::kRopeOff + 16 * r + 2 * pb) = static_cast<uint16_t>(core::fp8_byte(x0) | (static_cast<uint32_t>(core::fp8_byte(x1)) << 8));
}

template <bool kRecipScale>
__global__ void __launch_bounds__(kThreadsPerBlock) convert_bulk_kernel(const __grid_constant__ BulkParams p) {
  const uint32_t lane = threadIdx.x & 31;
  const int64_t warps = static_cast<int64_t>(gridDim.x) * kWarpsPerBlock;
  for (int64_t w = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5); w < p.total_rows; w += warps) {
    const int64_t layer = w / p.rows_per_layer;
    const int64_t rem = w - layer * p.rows_per_layer;
    const int64_t pi = rem / p.rows_per_page;
    const int64_t r = rem - pi * p.rows_per_page;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(p.src_bases[layer]) + p.src_pages[pi] * p.src_page_stride + r * kSrcRowBytes;
    uint8_t* dst = (p.dst_bases != nullptr ? reinterpret_cast<uint8_t*>(p.dst_bases[layer]) + p.dst_pages[pi] * p.dst_page_stride : p.dst_base + (layer * p.n_pages + pi) * p.dst_page_stride) + r * core::kRecBytes;
    convert_row<kRecipScale>(src, dst, lane, p.global_dequant_scale);
  }
}

template <bool kRecipScale>
struct BulkKernel {
  static void run(
      const tvm::ffi::TensorView src_bases,
      const tvm::ffi::TensorView dst_bases,
      const tvm::ffi::TensorView src_pages,
      const tvm::ffi::TensorView dst_pages,
      int64_t src_page_stride,
      int64_t dst_page_stride,
      int64_t rows_per_page,
      int64_t max_ctas,
      double global_dequant_scale) {
    using namespace host;
    auto L = SymbolicSize{"layers"};
    auto N = SymbolicSize{"n_pages"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({L}).with_strides({1}).with_dtype<int64_t>().with_device(device).verify(src_bases).verify(dst_bases);
    TensorMatcher({N}).with_strides({1}).with_dtype<int64_t>().with_device(device).verify(src_pages).verify(dst_pages);
    RuntimeCheck(src_page_stride % 8 == 0 && rows_per_page > 0 && src_page_stride >= rows_per_page * kSrcRowBytes, "bad source page geometry");
    RuntimeCheck(dst_page_stride % 16 == 0 && dst_page_stride >= rows_per_page * core::kRecBytes, "bad destination page geometry");
    const int64_t layers = L.unwrap(), n = N.unwrap();
    if (layers == 0 || n == 0) return;
    const int64_t rows_per_layer = n * rows_per_page, total = layers * rows_per_layer;
    int64_t blocks = (total + kWarpsPerBlock - 1) / kWarpsPerBlock;
    if (max_ctas > 0 && blocks > max_ctas) blocks = max_ctas;
    const auto params = BulkParams{
        .src_bases = static_cast<const int64_t*>(src_bases.data_ptr()),
        .dst_bases = static_cast<const int64_t*>(dst_bases.data_ptr()),
        .dst_base = nullptr,
        .n_pages = n,
        .src_pages = static_cast<const int64_t*>(src_pages.data_ptr()),
        .dst_pages = static_cast<const int64_t*>(dst_pages.data_ptr()),
        .src_page_stride = src_page_stride,
        .dst_page_stride = dst_page_stride,
        .total_rows = total,
        .rows_per_layer = rows_per_layer,
        .rows_per_page = static_cast<uint32_t>(rows_per_page),
        .global_dequant_scale = static_cast<float>(global_dequant_scale),
    };
    LaunchKernel(static_cast<uint32_t>(blocks), kThreadsPerBlock, device.unwrap())(convert_bulk_kernel<kRecipScale>, params);
  }
};

// P send path (v2): persistent CTAs; each work item = (layer, page-list entry) = one page of 64 rows. The page is bulk-copied (cp.async.bulk, mbarrier) into a 3-stage smem ring, converted from smem into a
// double-buffered record page, and bulk-stored; a CTA keeps ~3 pages in flight, so a small grid (max_ctas) reaches memory rate. Row math = convert_row (same as K1).
inline constexpr int kStages = 3;
inline constexpr int kMaxRows = 64;
inline constexpr int kPTx = 1024;  // threads: 32 warps (the row math is latency-bound; 64 rows / 32 warps = 2 rows per warp)
inline constexpr int kPWarps = kPTx / 32;

struct PSendParams {
  const int64_t* __restrict__ src_ptrs;
  const int64_t* __restrict__ src_pages;
  uint8_t* __restrict__ dst;
  int64_t n_pages;
  int64_t items;            // layers * n_pages
  int64_t src_page_stride;  // bytes
  uint32_t rows_per_page;
  float global_dequant_scale;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(count)); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT;\n}" ::"r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_load(void* smem_dst, const void* gsrc, uint32_t bytes, uint64_t* b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(smem_dst)), "l"(gsrc), "r"(bytes), "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void bulk_store(void* gdst, const void* smem_src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(gdst), "r"(smem_u32(smem_src)), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

template <bool kRecipScale>
__global__ void __launch_bounds__(kPTx) psend_kernel(const __grid_constant__ PSendParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t in_bytes = p.rows_per_page * kSrcRowBytes, out_bytes = p.rows_per_page * core::kRecBytes;
  uint8_t* in_buf = smem;                                   // kStages * in_bytes
  uint8_t* out_buf = smem + kStages * in_bytes;              // 2 * out_bytes
  __shared__ __align__(8) uint64_t full[kStages];
  const uint32_t t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int64_t my = (p.items - blockIdx.x + gridDim.x - 1) / gridDim.x;   // items for this CTA: blockIdx.x, += gridDim.x
  const auto item_src = [&](int64_t it) {
    const int64_t item = blockIdx.x + it * static_cast<int64_t>(gridDim.x);
    const int64_t layer = item / p.n_pages, pi = item - layer * p.n_pages;
    return reinterpret_cast<const uint8_t*>(p.src_ptrs[layer]) + p.src_pages[pi] * p.src_page_stride;
  };
  if (t == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) mbar_init(&full[s], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < kStages - 1 && s < my; ++s) {
      mbar_expect_tx(&full[s], in_bytes);
      bulk_load(in_buf + s * in_bytes, item_src(s), in_bytes, &full[s]);
    }
  }
  __syncthreads();
  for (int64_t it = 0; it < my; ++it) {
    const uint32_t s = it % kStages, b = it & 1;
    if (t == 0) {
      const int64_t nxt = it + kStages - 1;
      if (nxt < my) {
        const uint32_t ns = nxt % kStages;
        mbar_expect_tx(&full[ns], in_bytes);
        bulk_load(in_buf + ns * in_bytes, item_src(nxt), in_bytes, &full[ns]);
      }
      asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");   // the store that used out buffer b two items ago has been read out
    }
    mbar_wait(&full[s], (it / kStages) & 1);
    __syncthreads();   // out buffer b is free for every warp
    const uint8_t* src = in_buf + s * in_bytes;
    uint8_t* dst = out_buf + b * out_bytes;
    for (uint32_t r = warp; r < p.rows_per_page; r += kPWarps) convert_row<kRecipScale>(src + r * kSrcRowBytes, dst + r * core::kRecBytes, lane, p.global_dequant_scale);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (t == 0) bulk_store(p.dst + (static_cast<int64_t>(blockIdx.x) + it * static_cast<int64_t>(gridDim.x)) * out_bytes, dst, out_bytes);
  }
  if (t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

// P send path: src_ptrs int64 [L] per-layer pool bases (16-byte aligned), dst uint8 [L, n_pages, rows_per_page * 352] contiguous staging, src_pages int64 [n_pages]; dst page i of layer l = record(page src_pages[i]).
template <bool kRecipScale>
struct PSendKernel {
  static void run(
      const tvm::ffi::TensorView src_ptrs,
      const tvm::ffi::TensorView dst,
      const tvm::ffi::TensorView src_pages,
      int64_t page_stride_bytes,
      int64_t rows_per_page,
      int64_t max_ctas,
      double global_dequant_scale) {
    using namespace host;
    auto L = SymbolicSize{"layers"};
    auto N = SymbolicSize{"n_pages"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({L}).with_strides({1}).with_dtype<int64_t>().with_device(device).verify(src_ptrs);
    TensorMatcher({N}).with_strides({1}).with_dtype<int64_t>().with_device(device).verify(src_pages);
    RuntimeCheck(page_stride_bytes % 16 == 0 && rows_per_page > 0 && rows_per_page <= kMaxRows && (rows_per_page * kSrcRowBytes) % 16 == 0 && page_stride_bytes >= rows_per_page * kSrcRowBytes, "bad source page geometry");
    const int64_t layers = L.unwrap(), n = N.unwrap(), dst_stride = rows_per_page * core::kRecBytes;
    RuntimeCheck(dst.dim() == 3 && dst.size(0) == layers && dst.size(1) == n && dst.size(2) == dst_stride && dst.stride(2) == 1 && dst.stride(1) == dst_stride && dst.stride(0) == n * dst_stride, "dst must be contiguous uint8 [layers, n_pages, rows_per_page * 352]");
    RuntimeCheck(reinterpret_cast<uintptr_t>(dst.data_ptr()) % 16 == 0, "staging base must be 16-byte aligned");
    if (layers == 0 || n == 0) return;
    const int64_t items = layers * n;
    int sms = 0;
    RuntimeDeviceCheck(::cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device.unwrap().device_id));
    int64_t blocks = max_ctas > 0 ? max_ctas : sms;
    if (blocks > items) blocks = items;
    const size_t smem = static_cast<size_t>(rows_per_page) * (kStages * kSrcRowBytes + 2 * core::kRecBytes);
    RuntimeDeviceCheck(::cudaFuncSetAttribute(psend_kernel<kRecipScale>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
    const auto params = PSendParams{
        .src_ptrs = static_cast<const int64_t*>(src_ptrs.data_ptr()),
        .src_pages = static_cast<const int64_t*>(src_pages.data_ptr()),
        .dst = static_cast<uint8_t*>(dst.data_ptr()),
        .n_pages = n,
        .items = items,
        .src_page_stride = page_stride_bytes,
        .rows_per_page = static_cast<uint32_t>(rows_per_page),
        .global_dequant_scale = static_cast<float>(global_dequant_scale),
    };
    LaunchKernel(static_cast<uint32_t>(blocks), kPTx, device.unwrap(), smem)(psend_kernel<kRecipScale>, params);
  }
};

}  // namespace sglang::nvfp4_fp8rope_pconvert
