/*
 * Copyright (c) 2026 NVIDIA CORPORATION. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Generation-phase NVFP4 MLA cache gather, adapted from TensorRT-LLM's
 * nvfp4MlaKvCacheGather kernel. Rows are TensorRT-LLM's default NVFP4 MLA row
 * (layout: nvfp4_mla_row360_layout.cuh; 360 content bytes at a 368- or 360-byte
 * stride, RoPE groups with a residual term); each staged row is dequantized by
 * nvfp4_mla_row360_dequant.cuh, the same function as every other reader.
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
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "nvfp4_mla_row360_dequant.cuh"

namespace sglang {
namespace nvfp4_mla {

constexpr int32_t kWarpSize = 32;
constexpr int32_t kWarpsPerBlock = 8;
constexpr int32_t kThreadsPerBlock = kWarpSize * kWarpsPerBlock;
constexpr int32_t kBlocksPerSm = 6;
constexpr int32_t kHeadDim = nvfp4_mla_r360::kHeadDim;
constexpr int32_t kStagingRows = 3;
constexpr int32_t kStagingRowBytes = nvfp4_mla_r360::kCompactRowStride;

__device__ __forceinline__ void wait_async_copies() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group 0;\n");
#endif
}

__device__ __forceinline__ void wait_async_copies_keep_one() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group 1;\n");
#endif
}

// One commit group per row: the core's 16-byte (368) / 8-byte (360) copies; invalid rows zero-fill without a read.
__device__ __forceinline__ void
prefetch_row(uint8_t* staging, const uint8_t* kv_pool, int32_t global_idx, int64_t row_stride, int32_t lane) {
  bool valid = global_idx >= 0;
  const uint8_t* row = valid ? kv_pool + static_cast<int64_t>(global_idx) * row_stride : kv_pool;
  nvfp4_mla_r360::stage_row_async(staging, row, row_stride, lane, valid);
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

// kCounted: num_pairs is a host-side capacity and *num_valid (device) the live prefix, so the context path never
// reads its distinct-row count back to the host.
template <bool kCounted>
__global__ __launch_bounds__(kThreadsPerBlock, kBlocksPerSm) void gather_kernel(
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ global_indices,
    __nv_fp8_e4m3* __restrict__ output,
    int32_t* __restrict__ compact_indices,
    const float* __restrict__ global_scale_ptr,
    const int32_t* __restrict__ num_valid,
    int64_t num_pairs,
    int64_t num_pool_tokens,
    int64_t row_stride) {
  int32_t warp = threadIdx.x / kWarpSize;
  int32_t lane = threadIdx.x % kWarpSize;
  if constexpr (kCounted) {
    int64_t live = num_valid[0] > 0 ? static_cast<int64_t>(num_valid[0]) : 0;
    num_pairs = live < num_pairs ? live : num_pairs;
  }
  __shared__ __align__(16) uint8_t staging[kStagingRows][kWarpsPerBlock][kStagingRowBytes];

  int64_t pair = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
  int64_t pair_stride = static_cast<int64_t>(gridDim.x) * kWarpsPerBlock;
  if (pair >= num_pairs) return;

  int32_t global_idx = fetch_index(global_indices, compact_indices, pair, num_pool_tokens, lane);
  int32_t stage = 0;
  prefetch_row(staging[stage][warp], kv_pool, global_idx, row_stride, lane);

  int64_t next_pair = pair + pair_stride;
  bool has_next = next_pair < num_pairs;
  int32_t next_global_idx = -1;
  if (has_next) {
    next_global_idx = fetch_index(global_indices, compact_indices, next_pair, num_pool_tokens, lane);
    prefetch_row(staging[1][warp], kv_pool, next_global_idx, row_stride, lane);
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
      prefetch_row(staging[prefetch_stage][warp], kv_pool, following_global_idx, row_stride, lane);
    }

    if (global_idx >= 0) {
      nvfp4_mla_r360::dequantize_staged_row(
          staging[stage][warp], output + pair * kHeadDim, global_scale_ptr, lane);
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
      tvm::ffi::TensorView compact_indices,
      tvm::ffi::TensorView global_scale) {
    launch<false>(kv_cache, physical_indices, output, compact_indices, global_scale, nullptr);
  }

  // Context path: physical_indices holds a capacity of distinct rows; only the first num_valid[0] (device) are live.
  static void run_counted(
      tvm::ffi::TensorView kv_cache,
      tvm::ffi::TensorView physical_indices,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView compact_indices,
      tvm::ffi::TensorView global_scale,
      tvm::ffi::TensorView num_valid) {
    launch<true>(kv_cache, physical_indices, output, compact_indices, global_scale, &num_valid);
  }

  template <bool kCounted>
  static void launch(
      tvm::ffi::TensorView kv_cache,
      tvm::ffi::TensorView physical_indices,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView compact_indices,
      tvm::ffi::TensorView global_scale,
      const tvm::ffi::TensorView* num_valid_view) {
    using namespace host;
    auto pool_tokens = SymbolicSize{"pool_tokens"};
    auto row_stride = SymbolicSize{"row_stride"};
    auto rows = SymbolicSize{"rows"};
    auto topk = SymbolicSize{"topk"};
    auto output_rows = SymbolicSize{"output_rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({pool_tokens, 1, row_stride}).with_dtype<uint8_t>().with_device(device).verify(kv_cache);
    TensorMatcher({rows, topk}).with_dtype<int32_t>().with_device(device).verify(physical_indices);
    TensorMatcher({output_rows, 1, kHeadDim}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(output);
    TensorMatcher({rows, topk}).with_dtype<int32_t>().with_device(device).verify(compact_indices);
    TensorMatcher({1}).with_dtype<float>().with_device(device).verify(global_scale);
    const int32_t* num_valid = nullptr;
    if constexpr (kCounted) {
      TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(*num_valid_view);
      num_valid = static_cast<const int32_t*>(num_valid_view->data_ptr());
    }

    int64_t stride = row_stride.unwrap();
    RuntimeCheck(nvfp4_mla_r360::supported_row_stride(stride), "NVFP4 MLA row stride must be 360 or 368");
    RuntimeCheck(
        reinterpret_cast<uintptr_t>(kv_cache.data_ptr()) % (stride == nvfp4_mla_r360::kCompactRowStride ? 16 : 8) == 0,
        "NVFP4 MLA rows misaligned for their stride");
    int64_t num_pairs = rows.unwrap() * topk.unwrap();
    RuntimeCheck(num_pairs > 0, "NVFP4 MLA gather requires at least one index");
    RuntimeCheck(output_rows.unwrap() >= num_pairs, "NVFP4 MLA gather output is too small");
    RuntimeCheck(num_pairs <= INT32_MAX, "NVFP4 MLA gather exceeds int32 compact indexing");

    int32_t work_blocks = static_cast<int32_t>((num_pairs + kWarpsPerBlock - 1) / kWarpsPerBlock);
    static const uint32_t sm_count = host::runtime::get_sm_count(device.unwrap().device_id);
    int32_t blocks = std::max(1, std::min(work_blocks, static_cast<int32_t>(sm_count) * kBlocksPerSm));
    LaunchKernel(blocks, kThreadsPerBlock, device.unwrap())(
        gather_kernel<kCounted>,
        static_cast<const uint8_t*>(kv_cache.data_ptr()),
        static_cast<const int32_t*>(physical_indices.data_ptr()),
        reinterpret_cast<__nv_fp8_e4m3*>(output.data_ptr()),
        static_cast<int32_t*>(compact_indices.data_ptr()),
        static_cast<const float*>(global_scale.data_ptr()),
        num_valid,
        num_pairs,
        pool_tokens.unwrap(),
        stride);
  }
};

}  // namespace nvfp4_mla
}  // namespace sglang
