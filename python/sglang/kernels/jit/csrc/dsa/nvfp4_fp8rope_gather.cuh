/*
 * Copyright (c) 2026 NVIDIA CORPORATION. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * P-side reader of the 352 B "nvfp4.fp8rope" MLA record (D's format, no global scale):
 *   [0, 256)    512 NoPE E2M1, element 2i in the low nibble of byte i
 *   [256, 320)  64 RoPE E4M3, unscaled
 *   [320, 352)  32 block-16 E4M3 NoPE scales, block b at 320 + 8 * (b % 4) + b / 4
 * Output: FP8 E4M3 [n, 576] rows for TRTLLM-GEN sparse MLA. NoPE = RN-satfinite E4M3 of E2M1 * scale with D's
 * SM107 converter (prepare_nvfp4_scale / convert_nvfp4x8 in the D576 decode kernel's nvfp4_kv.py): the scale byte
 * placed at bit 7 of each f16 lane and multiplied by 256, cvt.rn.f16x2.e2m1x2, mul.rn.f16x2, one
 * cvt.rn.satfinite.e4m3x2.f16x2; so P's attention reads the bytes D's attention reads. RoPE = byte copy.
 * Entry points (same arguments/semantics as nvfp4_mla_cache_gather.cuh minus the global scale):
 *   GatherKernel::run / run_counted   [pool_tokens, 1, 352] pool, out[pair] = convert(record of indices[pair]),
 *                                     compact_indices[pair] = pair or -1; -1 / out-of-range rows are not written.
 *   PagedGatherKernel::run            [slots, 352] per-layer rows with page_size / page_stride_bytes addressing
 *                                     (nvfp4_mla_row360_dequant.cuh GatherKernel semantics).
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
#include <cuda_fp8.h>

namespace sglang {
namespace nvfp4_fp8rope_gather {

constexpr int32_t kHeadDim = 576;
constexpr int32_t kNopeDim = 512;
constexpr int32_t kRecordBytes = 352;
constexpr int32_t kRopeOffset = 256;
constexpr int32_t kScaleOffset = 320;
constexpr int32_t kRecordChunks = kRecordBytes / 16;  // 22 x 16-byte cp.async
static_assert(kRecordChunks * 16 == kRecordBytes, "records are 16-byte multiples");

constexpr int32_t kWarpSize = 32;
constexpr int32_t kWarpsPerBlock = 8;
constexpr int32_t kThreadsPerBlock = kWarpSize * kWarpsPerBlock;
constexpr int32_t kBlocksPerSm = 6;
constexpr int32_t kStagingRows = 3;

__host__ __device__ constexpr int32_t nope_scale_offset(int32_t block) {
  return kScaleOffset + 8 * (block % 4) + block / 4;
}

// D's prepare_nvfp4_scale (SM107): the E4M3 byte at bit 7 of each f16 lane is scale * 2^-8 (exact for bytes
// 0..0x7E, subnormals included); one mul.rn.f16x2 by 256 restores it. Byte 0x7F gives 480, as on D.
__device__ __forceinline__ uint32_t prepare_scale_pair(uint32_t scale_byte) {
  uint32_t pair;
  asm("{\n.reg .b32 k;\nmov.b32 k, 0x5C005C00;\nmul.rn.f16x2 %0, %1, k;\n}\n" : "=r"(pair) : "r"(scale_byte * 0x00800080U));
  return pair;
}

// D's convert_nvfp4x8 (SM107 branch): eight E2M1 (nibble k -> output byte k) to eight E4M3, one rounding.
__device__ __forceinline__ uint2 convert_x8(uint32_t word, uint32_t scale_pair) {
  uint32_t lo, hi;
  asm("{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      ".reg .b32 h0, h1, h2, h3;\n"
      ".reg .b16 e0, e1, e2, e3;\n"
      "mov.b32 {b0, b1, b2, b3}, %2;\n"
      "cvt.rn.f16x2.e2m1x2 h0, b0;\n"
      "cvt.rn.f16x2.e2m1x2 h1, b1;\n"
      "cvt.rn.f16x2.e2m1x2 h2, b2;\n"
      "cvt.rn.f16x2.e2m1x2 h3, b3;\n"
      "mul.rn.f16x2 h0, h0, %3;\n"
      "mul.rn.f16x2 h1, h1, %3;\n"
      "mul.rn.f16x2 h2, h2, %3;\n"
      "mul.rn.f16x2 h3, h3, %3;\n"
      "cvt.rn.satfinite.e4m3x2.f16x2 e0, h0;\n"
      "cvt.rn.satfinite.e4m3x2.f16x2 e1, h1;\n"
      "cvt.rn.satfinite.e4m3x2.f16x2 e2, h2;\n"
      "cvt.rn.satfinite.e4m3x2.f16x2 e3, h3;\n"
      "mov.b32 %0, {e0, e1};\n"
      "mov.b32 %1, {e2, e3};\n"
      "}\n"
      : "=r"(lo), "=r"(hi)
      : "r"(word), "r"(scale_pair));
  return make_uint2(lo, hi);
}

// Warp-per-record convert of a STAGED record (shared memory, 16-byte aligned) into 576 FP8 values at `output_row`
// (16-byte aligned): lane b converts NoPE block b (one 16-byte store); lanes 0..3 copy 16 RoPE bytes each.
__device__ __forceinline__ void convert_staged_record(const uint8_t* staged, __nv_fp8_e4m3* output_row, int32_t lane) {
  uint2 packed = *reinterpret_cast<const uint2*>(staged + 8 * lane);
  uint32_t pair = prepare_scale_pair(staged[nope_scale_offset(lane)]);
  uint2 low = convert_x8(packed.x, pair);
  uint2 high = convert_x8(packed.y, pair);
  *reinterpret_cast<uint4*>(output_row + 16 * lane) = make_uint4(low.x, low.y, high.x, high.y);
  if (lane < 4) {
    *reinterpret_cast<uint4*>(output_row + kNopeDim + 16 * lane) =
        *reinterpret_cast<const uint4*>(staged + kRopeOffset + 16 * lane);
  }
}

// One commit group per record (22 x 16-byte cp.async.cg); `valid` false zero-fills without reading `record`.
__device__ __forceinline__ void stage_record_async(uint8_t* staged, const uint8_t* record, int32_t lane, bool valid) {
  if (lane < kRecordChunks) {
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(staged)) + lane * 16;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(record + lane * 16), "r"(valid ? 16U : 0U));
  }
  asm volatile("cp.async.commit_group;\n");
}

__device__ __forceinline__ void wait_async_copies() {
  asm volatile("cp.async.wait_group 0;\n");
}

__device__ __forceinline__ void wait_async_copies_keep_one() {
  asm volatile("cp.async.wait_group 1;\n");
}

__device__ __forceinline__ int32_t fetch_index(
    const int32_t* global_indices, int32_t* compact_indices, int64_t pair, int64_t num_pool_tokens, int32_t lane) {
  int32_t global_idx = -1;
  if (lane == 0) {
    global_idx = global_indices[pair];
    bool valid = global_idx >= 0 && static_cast<int64_t>(global_idx) < num_pool_tokens;
    compact_indices[pair] = valid ? static_cast<int32_t>(pair) : -1;
    global_idx = valid ? global_idx : -1;
  }
  return __shfl_sync(0xFFFFFFFFU, global_idx, 0);
}

__device__ __forceinline__ void
prefetch_record(uint8_t* staging, const uint8_t* kv_pool, int32_t global_idx, int32_t lane) {
  bool valid = global_idx >= 0;
  const uint8_t* record = valid ? kv_pool + static_cast<int64_t>(global_idx) * kRecordBytes : kv_pool;
  stage_record_async(staging, record, lane, valid);
}

// The persistent three-stage pipeline of nvfp4_mla_cache_gather.cuh, on records. kCounted: num_pairs is a host-side
// capacity and *num_valid (device) the live prefix.
template <bool kCounted>
__global__ __launch_bounds__(kThreadsPerBlock, kBlocksPerSm) void gather_kernel(
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ global_indices,
    __nv_fp8_e4m3* __restrict__ output,
    int32_t* __restrict__ compact_indices,
    const int32_t* __restrict__ num_valid,
    int64_t num_pairs,
    int64_t num_pool_tokens) {
  int32_t warp = threadIdx.x / kWarpSize;
  int32_t lane = threadIdx.x % kWarpSize;
  if constexpr (kCounted) {
    int64_t live = num_valid[0] > 0 ? static_cast<int64_t>(num_valid[0]) : 0;
    num_pairs = live < num_pairs ? live : num_pairs;
  }
  __shared__ __align__(16) uint8_t staging[kStagingRows][kWarpsPerBlock][kRecordBytes];

  int64_t pair = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
  int64_t pair_stride = static_cast<int64_t>(gridDim.x) * kWarpsPerBlock;
  if (pair >= num_pairs) return;

  int32_t global_idx = fetch_index(global_indices, compact_indices, pair, num_pool_tokens, lane);
  int32_t stage = 0;
  prefetch_record(staging[stage][warp], kv_pool, global_idx, lane);

  int64_t next_pair = pair + pair_stride;
  bool has_next = next_pair < num_pairs;
  int32_t next_global_idx = -1;
  if (has_next) {
    next_global_idx = fetch_index(global_indices, compact_indices, next_pair, num_pool_tokens, lane);
    prefetch_record(staging[1][warp], kv_pool, next_global_idx, lane);
  }

  while (true) {
    if (has_next) {
      wait_async_copies_keep_one();
    } else {
      wait_async_copies();
    }
    __syncwarp();

    int64_t following_pair = next_pair + pair_stride;
    bool has_following = has_next && following_pair < num_pairs;
    int32_t following_global_idx = -1;
    if (has_following) {
      following_global_idx = fetch_index(global_indices, compact_indices, following_pair, num_pool_tokens, lane);
      int32_t prefetch_stage = stage == 0 ? 2 : stage - 1;
      prefetch_record(staging[prefetch_stage][warp], kv_pool, following_global_idx, lane);
    }

    if (global_idx >= 0) {
      convert_staged_record(staging[stage][warp], output + pair * kHeadDim, lane);
    }
    if (!has_next) break;

    pair = next_pair;
    global_idx = next_global_idx;
    next_pair = following_pair;
    next_global_idx = following_global_idx;
    has_next = has_following;
    stage = stage == kStagingRows - 1 ? 0 : stage + 1;
  }
}

struct GatherKernel {
  static void
  run(tvm::ffi::TensorView kv_cache,
      tvm::ffi::TensorView physical_indices,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView compact_indices) {
    launch<false>(kv_cache, physical_indices, output, compact_indices, nullptr);
  }

  // Context path: physical_indices holds a capacity of distinct rows; only the first num_valid[0] (device) are live.
  static void run_counted(
      tvm::ffi::TensorView kv_cache,
      tvm::ffi::TensorView physical_indices,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView compact_indices,
      tvm::ffi::TensorView num_valid) {
    launch<true>(kv_cache, physical_indices, output, compact_indices, &num_valid);
  }

  template <bool kCounted>
  static void launch(
      tvm::ffi::TensorView kv_cache,
      tvm::ffi::TensorView physical_indices,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView compact_indices,
      const tvm::ffi::TensorView* num_valid_view) {
    using namespace host;
    auto pool_tokens = SymbolicSize{"pool_tokens"};
    auto rows = SymbolicSize{"rows"};
    auto topk = SymbolicSize{"topk"};
    auto output_rows = SymbolicSize{"output_rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({pool_tokens, 1, kRecordBytes})
        .with_strides({kRecordBytes, -1, 1})
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(kv_cache);
    TensorMatcher({rows, topk}).with_dtype<int32_t>().with_device(device).verify(physical_indices);
    TensorMatcher({output_rows, 1, kHeadDim}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(output);
    TensorMatcher({rows, topk}).with_dtype<int32_t>().with_device(device).verify(compact_indices);
    const int32_t* num_valid = nullptr;
    if constexpr (kCounted) {
      TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(*num_valid_view);
      num_valid = static_cast<const int32_t*>(num_valid_view->data_ptr());
    }

    int64_t num_pairs = rows.unwrap() * topk.unwrap();
    RuntimeCheck(num_pairs > 0, "nvfp4.fp8rope gather requires at least one index");
    RuntimeCheck(output_rows.unwrap() >= num_pairs, "nvfp4.fp8rope gather output is too small");
    RuntimeCheck(num_pairs <= INT32_MAX, "nvfp4.fp8rope gather exceeds int32 compact indexing");

    int32_t work_blocks = static_cast<int32_t>((num_pairs + kWarpsPerBlock - 1) / kWarpsPerBlock);
    static const uint32_t sm_count = host::runtime::get_sm_count(device.unwrap().device_id);
    int32_t blocks = std::max(1, std::min(work_blocks, static_cast<int32_t>(sm_count) * kBlocksPerSm));
    LaunchKernel(blocks, kThreadsPerBlock, device.unwrap())(
        gather_kernel<kCounted>,
        static_cast<const uint8_t*>(kv_cache.data_ptr()),
        static_cast<const int32_t*>(physical_indices.data_ptr()),
        reinterpret_cast<__nv_fp8_e4m3*>(output.data_ptr()),
        static_cast<int32_t*>(compact_indices.data_ptr()),
        num_valid,
        num_pairs,
        pool_tokens.unwrap());
  }
};

// out[i * output_stride] = convert(record of slot indices[i]); slot -> base + (slot / page_size) * page_stride_bytes
// + (slot % page_size) * 352. Slots < 0 or >= num_slots are skipped (output rows untouched).
__global__ __launch_bounds__(kThreadsPerBlock) void paged_gather_kernel(
    const uint8_t* __restrict__ rows,
    int64_t page_size,
    int64_t page_stride_bytes,
    int64_t num_slots,
    const int32_t* __restrict__ indices,
    int64_t num_indices,
    __nv_fp8_e4m3* __restrict__ output,
    int64_t output_stride) {
  __shared__ __align__(16) uint8_t staged[kWarpsPerBlock][kRecordBytes];
  int32_t warp = threadIdx.x / kWarpSize;
  int32_t lane = threadIdx.x % kWarpSize;
  int64_t num_warps = static_cast<int64_t>(gridDim.x) * kWarpsPerBlock;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp; i < num_indices; i += num_warps) {
    int32_t slot = indices[i];
    if (slot < 0 || static_cast<int64_t>(slot) >= num_slots) continue;
    int64_t offset = (slot / page_size) * page_stride_bytes + (slot % page_size) * kRecordBytes;
    stage_record_async(staged[warp], rows + offset, lane, true);
    wait_async_copies();
    __syncwarp();
    convert_staged_record(staged[warp], output + i * output_stride, lane);
    __syncwarp();
  }
}

struct PagedGatherKernel {
  // rows: [slots, 352] uint8 view of one layer's record pool (stride(0) = 352); page_size 1 = flat.
  static void
  run(tvm::ffi::TensorView rows,
      tvm::ffi::TensorView indices,
      tvm::ffi::TensorView output,
      int64_t page_size,
      int64_t page_stride_bytes) {
    using namespace host;
    auto n = SymbolicSize{"indices"};
    auto out_rows = SymbolicSize{"output_rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({-1, kRecordBytes}).with_strides({kRecordBytes, 1}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(rows);
    TensorMatcher({n}).with_strides({1}).with_dtype<int32_t>().with_device(device).verify(indices);
    TensorMatcher({out_rows, kHeadDim}).with_strides({-1, 1}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(output);
    RuntimeCheck(page_size >= 1 && page_stride_bytes % 16 == 0 && (page_size == 1 || page_stride_bytes >= page_size * kRecordBytes),
                 "nvfp4.fp8rope page stride");
    RuntimeCheck(output.stride(0) % 16 == 0, "nvfp4.fp8rope gather output rows must be 16-byte aligned");
    RuntimeCheck(out_rows.unwrap() >= n.unwrap(), "nvfp4.fp8rope gather output is too small");
    if (n.unwrap() == 0) return;
    static const uint32_t sm_count = runtime::get_sm_count(device.unwrap().device_id);
    int64_t work_blocks = (n.unwrap() + kWarpsPerBlock - 1) / kWarpsPerBlock;
    int32_t blocks = static_cast<int32_t>(std::max<int64_t>(1, std::min<int64_t>(work_blocks, int64_t(sm_count) * 8)));
    LaunchKernel(blocks, kThreadsPerBlock, device.unwrap())(
        paged_gather_kernel,
        static_cast<const uint8_t*>(rows.data_ptr()),
        page_size,
        page_stride_bytes,
        rows.size(0),
        static_cast<const int32_t*>(indices.data_ptr()),
        n.unwrap(),
        static_cast<__nv_fp8_e4m3*>(output.data_ptr()),
        output.stride(0));
  }
};

}  // namespace nvfp4_fp8rope_gather
}  // namespace sglang
