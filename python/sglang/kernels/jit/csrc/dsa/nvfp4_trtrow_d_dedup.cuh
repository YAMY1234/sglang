/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * D-side read of the TRT NVFP4 MLA row (368 B stride; layout: nvfp4_mla_row360_layout.cuh) into a compact FP8
 * scratch [cap, 576] for trtllm-gen sparse MLA, with per-request deduplication of the top-k picks.
 *
 * W > 1 (target_verify): two launches.
 *   union_kernel   one CTA (1024 threads) per request: bitmap over ceil(min(longest row, max_seq_len) / 32) words in smem
 *                  of the request's W rows' valid LOGICAL picks (0 <= v < seq_len of the row); popcount scan; the CTA
 *                  reserves its run of scratch rows with one atomicAdd on counters[parity] and writes
 *                  ulist[base + j] = req_to_token[req_pool_indices[b], j-th distinct logical] (ascending) and
 *                  remap[row][k] = scratch row of that pick, -1 for an invalid pick. CTA 0 zeroes
 *                  counters[1 - parity] for the next call (its last reader, the previous call's gather, is
 *                  ordered before this launch), so no memset launch is needed.
 *   gather_kernel  TensorRT-LLM nvFp4MlaKvCacheGatherKernel generation shape (8 warps per CTA, 6 CTAs per SM,
 *                  triple-buffered staged rows, warp-per-row dequant) over ulist[0 : counters[parity]], the pair
 *                  count read on device; output row = list position. Staging and dequant are formal's core
 *                  (stage_row_async with valid, detail::dequantize_row with the scale read once per CTA).
 * W == 1 (decode, draft extend width 1): no union; the gather runs over every (row, k) pair, looks the physical
 * slot up itself and writes remap[row][k] = row * topk + k (identity), or -1 for an invalid pick.
 * Output rows of invalid picks are not written.
 */
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cub/block/block_scan.cuh>

#include <algorithm>
#include <climits>
#include <unordered_map>
#include <cstdint>
#include <cuda_fp8.h>

// formal's core (trtrow-core/csrc/dsa), included read-only.
#include "nvfp4_mla_row360_dequant.cuh"

namespace sglang {
namespace nvfp4_trtrow_d {

namespace r360 = ::sglang::nvfp4_mla_r360;

constexpr int32_t kUnionThreads = 1024;
constexpr int32_t kGatherWarpsPerBlock = 8;
constexpr int32_t kGatherThreads = kGatherWarpsPerBlock * 32;
constexpr int32_t kGatherBlocksPerSm = 6;
constexpr int32_t kGatherStages = 3;
// Dynamic shared memory of the union: 4 B bitmap word per 32 positions + one int32 prefix per kPrefixGroup words
// (5 B per 32 positions: 160 KB at 1,048,576).
constexpr int64_t kUnionMaxDynamicSmem = 200 * 1024;
constexpr int32_t kPrefixGroup = 4;

struct DedupParams {
  const int32_t* topk;  // [R, K] logical picks, R = num_reqs * rows_per_req
  int64_t topk_stride;
  const int32_t* seq_lens;  // [R] per row, or [num_reqs] per request
  int32_t seq_div;          // 1 (per row) or rows_per_req (per request): seq_len of row = seq_lens[row / seq_div]
  const int32_t* req_to_token;
  int64_t req_to_token_stride;
  const void* req_pool_indices;  // [num_reqs], int32 or int64
  int32_t* ulist;                // [cap] physical slot of scratch row j
  int32_t* remap;                // [R, K] scratch row of each pick
  int64_t remap_stride;
  int32_t* counters;  // [2] parity counters
  int32_t parity;
  int32_t rows_per_req;
  int32_t topk_k;
  int32_t ctx_words;
  int64_t max_seq_len;
  int64_t num_reqs;
  unsigned long long* stats;  // optional int64 [4]: unique rows, valid picks, union launches, requests
};

__device__ __forceinline__ bool valid_pick(int32_t v, int32_t seq_len, int64_t max_seq_len) {
  return v >= 0 && v < seq_len && static_cast<int64_t>(v) < max_seq_len;
}

constexpr int32_t kUnionMaxRows = 64;  // rows_per_req bound (per-row seq_lens staged in smem)
#ifndef SGL_TRTROW_UCHUNK
#define SGL_TRTROW_UCHUNK 32768
#endif
constexpr int32_t kUChunk = SGL_TRTROW_UCHUNK;  // logical positions per union CTA
constexpr int32_t kUWords = kUChunk / 32;
static_assert(kUWords <= kUnionThreads, "one mask word per thread");

// One CTA per (request, kUChunk-position chunk of its context), grid (chunks, num_reqs). The chunks partition the positions, so a
// distinct pick belongs to exactly one CTA and no CTA needs another's result: each CTA counts its distinct valid picks, reserves
// that many scratch rows with one atomicAdd on counters[parity], and writes its ulist entries (ascending logical order within the
// chunk) and the remap of the picks that fall in the chunk (chunk 0 also writes -1 for invalid picks). Membership is a byte flag
// per position (plain same-value stores, no atomics), compressed with ballot into mask words and scanned with one cub BlockScan.
// kRows / kChunks > 0: rows_per_req == kRows and topk == kChunks * 1024; the picks stay in registers (k = tid + 1024 * j).
template <typename TIdx, int32_t kRows, int32_t kChunks>
__global__ void __launch_bounds__(kUnionThreads) union_kernel(const DedupParams p) {
  __shared__ __align__(16) uint8_t flags[kUChunk];
  __shared__ uint32_t mask_w[kUWords];
  __shared__ int32_t pre_w[kUWords];
  __shared__ int32_t row_len[kUnionMaxRows];
  __shared__ int32_t s_valid;
  __shared__ int32_t s_base;
  using Scan = cub::BlockScan<int32_t, kUnionThreads>;
  __shared__ typename Scan::TempStorage scan_tmp;
  const int32_t tid = threadIdx.x;
  const int32_t c = blockIdx.x;
  const int64_t req = blockIdx.y;
  if (blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) {
    p.counters[1 - p.parity] = 0;
    if (p.stats != nullptr) atomicAdd(p.stats + 2, 1ull);
  }
  if (req >= p.num_reqs) return;  // an empty batch still launches one CTA so the parity protocol advances
  constexpr bool kFixed = kRows > 0;
  constexpr int32_t kPicks = kFixed ? kRows * kChunks : 1;
  const int32_t rows = kFixed ? kRows : p.rows_per_req;
  const int64_t row0 = req * rows;
  const int32_t cstart = c * kUChunk;
  int32_t v[kPicks];
  if constexpr (kFixed) {
#pragma unroll
    for (int32_t j = 0; j < kPicks; ++j) {
      v[j] = p.topk[(row0 + j / kChunks) * p.topk_stride + tid + kUnionThreads * (j % kChunks)];
    }
  }
  if (tid < rows) row_len[tid] = p.seq_lens[(row0 + tid) / p.seq_div];
  if (tid == 0) s_valid = 0;
  __syncthreads();
  int32_t req_len = 0;
  for (int32_t r = 0; r < rows; ++r) req_len = max(req_len, row_len[r]);
  const int64_t bound = req_len < p.max_seq_len ? req_len : p.max_seq_len;
  const bool live = cstart < bound;
  if (!live && c != 0) return;
  const int32_t limit = live ? static_cast<int32_t>((bound - cstart) < kUChunk ? (bound - cstart) : kUChunk) : 0;
  const int32_t live_words = (limit + 31) / 32;

  {
    uint4* f4 = reinterpret_cast<uint4*>(flags);
    for (int32_t i = tid; i < live_words * 2; i += kUnionThreads) f4[i] = make_uint4(0, 0, 0, 0);
  }
  __syncthreads();
  int32_t my_valid = 0;
  if constexpr (kFixed) {
#pragma unroll
    for (int32_t j = 0; j < kPicks; ++j) {
      if (valid_pick(v[j], row_len[j / kChunks], p.max_seq_len)) {
        ++my_valid;
        const uint32_t off = static_cast<uint32_t>(v[j] - cstart);
        if (off < static_cast<uint32_t>(kUChunk)) flags[off] = 1;
      }
    }
  } else {
    for (int32_t r = 0; r < rows; ++r) {
      const int32_t* picks = p.topk + (row0 + r) * p.topk_stride;
      for (int32_t k = tid; k < p.topk_k; k += kUnionThreads) {
        const int32_t x = picks[k];
        if (valid_pick(x, row_len[r], p.max_seq_len)) {
          ++my_valid;
          const uint32_t off = static_cast<uint32_t>(x - cstart);
          if (off < static_cast<uint32_t>(kUChunk)) flags[off] = 1;
        }
      }
    }
  }
  if (p.stats != nullptr && c == 0) {
    my_valid = __reduce_add_sync(0xFFFFFFFFu, my_valid);
    if (tid % 32 == 0 && my_valid) atomicAdd(&s_valid, my_valid);
  }
  __syncthreads();

  // mask words: warp w builds words 32w .. 32w+31 (lane i keeps word 32w+i); then the exclusive scan of their popcounts.
  const int32_t warp = tid / 32, lane = tid % 32;
  uint32_t mw = 0;
#pragma unroll
  for (int32_t i = 0; i < 32; ++i) {
    const int32_t w = warp * 32 + i;
    const uint32_t m = __ballot_sync(0xFFFFFFFFu, w < live_words && flags[w * 32 + lane] != 0);
    if (lane == i) mw = m;
  }
  int32_t excl = 0, total = 0;
  Scan(scan_tmp).ExclusiveSum(static_cast<int32_t>(__popc(mw)), excl, total);
  if (tid == 0) {
    s_base = total > 0 ? atomicAdd(&p.counters[p.parity], total) : 0;
    if (p.stats != nullptr) {
      atomicAdd(p.stats + 0, static_cast<unsigned long long>(total));
      if (c == 0) {
        atomicAdd(p.stats + 1, static_cast<unsigned long long>(s_valid));
        atomicAdd(p.stats + 3, 1ull);
      }
    }
  }
  if (tid < kUWords) {
    mask_w[tid] = mw;
    pre_w[tid] = excl;
  }
  __syncthreads();
  const int32_t b0 = s_base;

  const int32_t* tokens = p.req_to_token + static_cast<int64_t>(static_cast<const TIdx*>(p.req_pool_indices)[req]) * p.req_to_token_stride;
  for (int32_t pos = tid; pos < limit; pos += kUnionThreads) {
    if (flags[pos]) {
      const int32_t w = pos >> 5;
      p.ulist[b0 + pre_w[w] + __popc(mask_w[w] & ((1u << (pos & 31)) - 1u))] = tokens[cstart + pos];
    }
  }
  const auto remap_of = [&](int32_t x, int32_t len, int32_t* dst) {
    if (valid_pick(x, len, p.max_seq_len)) {
      const uint32_t off = static_cast<uint32_t>(x - cstart);
      if (off < static_cast<uint32_t>(kUChunk)) {
        const int32_t w = static_cast<int32_t>(off >> 5);
        *dst = b0 + pre_w[w] + __popc(mask_w[w] & ((1u << (off & 31)) - 1u));
      }
    } else if (c == 0) {
      *dst = -1;
    }
  };
  if constexpr (kFixed) {
#pragma unroll
    for (int32_t j = 0; j < kPicks; ++j) {
      remap_of(v[j], row_len[j / kChunks], p.remap + (row0 + j / kChunks) * p.remap_stride + tid + kUnionThreads * (j % kChunks));
    }
  } else {
    for (int32_t r = 0; r < rows; ++r) {
      const int32_t* picks = p.topk + (row0 + r) * p.topk_stride;
      int32_t* out_row = p.remap + (row0 + r) * p.remap_stride;
      for (int32_t k = tid; k < p.topk_k; k += kUnionThreads) remap_of(picks[k], row_len[r], out_row + k);
    }
  }
}

struct GatherParams {
  const uint8_t* rows;  // per-layer base
  int64_t page_size;
  int64_t page_stride_bytes;
  int64_t row_stride_bytes;
  int64_t num_slots;
  int64_t num_pairs;  // W == 1: R * K; W > 1: unused (the count is counters[parity])
  __nv_fp8_e4m3* output;
  int64_t output_stride;
  const float* global_scale;
  DedupParams d;
};

// Lane 0 resolves pair -> physical slot (-1 when invalid) and, for W == 1, writes the pair's remap entry.
template <bool kDedup, typename TIdx>
__device__ __forceinline__ int32_t fetch_slot(const GatherParams& p, int64_t pair, int32_t lane) {
  int32_t slot = -1;
  if (lane == 0) {
    if constexpr (kDedup) {
      slot = p.d.ulist[pair];
      if (slot < 0 || static_cast<int64_t>(slot) >= p.num_slots) slot = -1;
    } else {
      const int32_t row = static_cast<int32_t>(pair) / p.d.topk_k;  // pairs <= INT32_MAX (host check)
      const int32_t k = static_cast<int32_t>(pair) - row * p.d.topk_k;
      const int32_t v = p.d.topk[row * p.d.topk_stride + k];
      if (valid_pick(v, p.d.seq_lens[row / p.d.seq_div], p.d.max_seq_len)) {
        const int64_t req_slot = static_cast<int64_t>(static_cast<const TIdx*>(p.d.req_pool_indices)[row]);
        slot = p.d.req_to_token[req_slot * p.d.req_to_token_stride + v];
      }
      if (slot < 0 || static_cast<int64_t>(slot) >= p.num_slots) slot = -1;
      p.d.remap[row * p.d.remap_stride + k] = slot >= 0 ? static_cast<int32_t>(pair) : -1;
    }
  }
  return __shfl_sync(0xFFFFFFFFu, slot, 0);
}

// Issue the async copy of one row into a staging buffer; an invalid slot issues zero-byte copies (no pool read)
// so every pair commits exactly one cp.async group, as TensorRT-LLM does. kFlat368: flat pool at the compact stride,
// so the offset and the core's stride branch fold to constants (TRT's compile-time compactRowBytes).
template <bool kFlat368>
__device__ __forceinline__ void prefetch_row(const GatherParams& p, uint8_t* staged, int32_t slot, int32_t lane) {
  const int64_t s = slot >= 0 ? slot : 0;
  if constexpr (kFlat368) {
    r360::stage_row_async(staged, p.rows + s * r360::kCompactRowStride, r360::kCompactRowStride, lane, slot >= 0);
  } else {
    const int64_t offset = p.page_size == 1 ? s * p.row_stride_bytes
                                            : r360::slot_offset_bytes(s, p.page_size, p.page_stride_bytes, p.row_stride_bytes);
    r360::stage_row_async(staged, p.rows + offset, p.row_stride_bytes, lane, slot >= 0);
  }
}

// cp.async.wait_group 1: all but the most recent staged row have landed (the core only has wait_group 0).
__device__ __forceinline__ void wait_staged_keep_one() {
  asm volatile("cp.async.wait_group 1;\n");
  __syncwarp();
}

template <bool kDedup, typename TIdx, bool kFlat368>
__global__ __launch_bounds__(kGatherThreads, kGatherBlocksPerSm) void gather_kernel(const GatherParams p) {
  __shared__ __align__(16) uint8_t staging[kGatherStages][kGatherWarpsPerBlock][r360::kCompactRowStride];
  const int64_t num_pairs = kDedup ? static_cast<int64_t>(p.d.counters[p.d.parity]) : p.num_pairs;
  const float global_scale = p.global_scale[0];  // once per CTA (TRT's dequantScale)
  const int32_t warp = threadIdx.x / 32;
  const int32_t lane = threadIdx.x % 32;
  int64_t pair = static_cast<int64_t>(blockIdx.x) * kGatherWarpsPerBlock + warp;
  const int64_t pair_stride = static_cast<int64_t>(gridDim.x) * kGatherWarpsPerBlock;
  // W == 1 stats: valid pairs counted per warp, reduced in smem, one atomic pair per block.
  __shared__ int32_t block_valid;
  const bool count = !kDedup && p.d.stats != nullptr;
  if (count) {
    if (threadIdx.x == 0) block_valid = 0;
    __syncthreads();
  }
  int32_t warp_valid = 0;
  if (pair < num_pairs) {
    int32_t slot = fetch_slot<kDedup, TIdx>(p, pair, lane);
    int32_t stage = 0;
    prefetch_row<kFlat368>(p, staging[stage][warp], slot, lane);
    int64_t next_pair = pair + pair_stride;
    bool has_next = next_pair < num_pairs;
    int32_t next_slot = -1;
    if (has_next) {
      next_slot = fetch_slot<kDedup, TIdx>(p, next_pair, lane);
      prefetch_row<kFlat368>(p, staging[1][warp], next_slot, lane);
    }
    while (true) {
      if (has_next) {
        wait_staged_keep_one();
      } else {
        r360::wait_staged();
      }

      const int64_t following_pair = next_pair + pair_stride;
      const bool has_following = has_next && following_pair < num_pairs;
      int32_t following_slot = -1;
      if (has_following) {
        following_slot = fetch_slot<kDedup, TIdx>(p, following_pair, lane);
        prefetch_row<kFlat368>(p, staging[stage == 0 ? kGatherStages - 1 : stage - 1][warp], following_slot, lane);
      }

      warp_valid += slot >= 0;
      if (slot >= 0) {
        // The core's row dequant with the hoisted scale (dequantize_staged_row re-reads the pointer per row).
        const int64_t out_stride = kFlat368 ? int64_t{r360::kHeadDim} : p.output_stride;
        r360::detail::dequantize_row(staging[stage][warp], p.output + pair * out_stride, global_scale, lane);
      }
      if (!has_next) break;
      pair = next_pair;
      slot = next_slot;
      next_pair = following_pair;
      next_slot = following_slot;
      has_next = has_following;
      stage = stage == kGatherStages - 1 ? 0 : stage + 1;
    }
  }
  if (count) {
    if (lane == 0 && warp_valid) atomicAdd(&block_valid, warp_valid);
    __syncthreads();
    if (threadIdx.x == 0 && block_valid) {
      atomicAdd(p.d.stats + 0, static_cast<unsigned long long>(block_valid));
      atomicAdd(p.d.stats + 1, static_cast<unsigned long long>(block_valid));
    }
  }
}

struct DedupGatherKernel {
  // rows: [slots, row_stride] uint8 view of one layer's pool (stride(0) = 368 or 360); topk: [R, K] int32 logical
  // picks, R = num_reqs * rows_per_req, rows of one request contiguous; seq_lens: [R] or [num_reqs] int32 (KV length per row or per request);
  // req_to_token: [pool_reqs, ctx] int32; req_pool_indices: [num_reqs] int32/int64; ulist: [cap] int32;
  // remap: [R, K] int32; counters: [2] int32 (zero before the first call; consecutive calls alternate parity);
  // output: [>= cap, 576] FP8. cap >= num_reqs * min(rows_per_req * K, max_seq_len) (W > 1) or R * K (W == 1).
  static void
  run(tvm::ffi::TensorView rows,
      tvm::ffi::TensorView topk,
      tvm::ffi::TensorView seq_lens,
      tvm::ffi::TensorView req_to_token,
      tvm::ffi::TensorView req_pool_indices,
      tvm::ffi::TensorView ulist,
      tvm::ffi::TensorView remap,
      tvm::ffi::TensorView counters,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView global_scale,
      int64_t rows_per_req,
      int64_t max_seq_len,
      int64_t parity,
      int64_t page_size,
      int64_t page_stride_bytes,
      tvm::ffi::Optional<tvm::ffi::TensorView> stats,
      int64_t mode) {
    using namespace host;
    auto R = SymbolicSize{"rows"};
    auto K = SymbolicSize{"topk"};
    auto B = SymbolicSize{"num_reqs"};
    auto cap = SymbolicSize{"cap"};
    auto out_rows = SymbolicSize{"output_rows"};
    auto idx_dtype = SymbolicDType{};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<uint8_t>().with_device(device).verify(rows);
    TensorMatcher({R, K}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device).verify(topk);
    TensorMatcher({-1}).with_strides({1}).with_dtype<int32_t>().with_device(device).verify(seq_lens);
    TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device).verify(req_to_token);
    TensorMatcher({B}).with_strides({1}).with_dtype<int32_t, int64_t>(idx_dtype).with_device(device).verify(req_pool_indices);
    TensorMatcher({cap}).with_strides({1}).with_dtype<int32_t>().with_device(device).verify(ulist);
    TensorMatcher({R, K}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device).verify(remap);
    TensorMatcher({2}).with_strides({1}).with_dtype<int32_t>().with_device(device).verify(counters);
    TensorMatcher({out_rows, r360::kHeadDim})
        .with_strides({-1, 1})
        .with_dtype<fp8_e4m3_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(output);
    TensorMatcher({1}).with_dtype<float>().with_device(device).verify(global_scale);
    if (stats.has_value()) {
      TensorMatcher({4}).with_strides({1}).with_dtype<int64_t>().with_device(device).verify(stats.value());
    }

    const int64_t row_stride = rows.stride(0);
    const int64_t align = row_stride == r360::kCompactRowStride ? 16 : 8;
    RuntimeCheck(r360::supported_row_stride(row_stride) && rows.size(1) == row_stride, "NVFP4 MLA row stride must be 360 or 368");
    RuntimeCheck(reinterpret_cast<uintptr_t>(rows.data_ptr()) % align == 0, "NVFP4 MLA rows misaligned for their stride");
    RuntimeCheck(
        page_size >= 1 && page_stride_bytes % align == 0 && (page_size == 1 || page_stride_bytes >= page_size * row_stride),
        "NVFP4 MLA page stride");
    RuntimeCheck(output.stride(0) % 16 == 0, "NVFP4 MLA gather output rows must be 16-byte aligned");
    RuntimeCheck(rows_per_req >= 1 && R.unwrap() == B.unwrap() * rows_per_req, "top-k rows != num_reqs * rows_per_req");
    RuntimeCheck(parity == 0 || parity == 1, "parity must be 0 or 1");
    RuntimeCheck(max_seq_len >= 1 && max_seq_len <= req_to_token.size(1), "max_seq_len exceeds req_to_token width");

    const int64_t num_reqs = B.unwrap();
    RuntimeCheck(seq_lens.size(0) == R.unwrap() || seq_lens.size(0) == num_reqs, "seq_lens must have one entry per row or per request");
    const int32_t seq_div = seq_lens.size(0) == R.unwrap() ? 1 : static_cast<int32_t>(rows_per_req);
    const int64_t k = K.unwrap();
    const int64_t num_rows = R.unwrap();
    const bool dedup = rows_per_req > 1;
    const int64_t need = dedup ? num_reqs * std::min<int64_t>(rows_per_req * k, max_seq_len) : num_rows * k;
    RuntimeCheck((!dedup || cap.unwrap() >= need) && out_rows.unwrap() >= need, "NVFP4 MLA dedup scratch too small: need ", need, " rows");
    RuntimeCheck(rows_per_req * k <= INT32_MAX && need <= INT32_MAX, "NVFP4 MLA dedup gather too large");
    if (!dedup && (num_reqs == 0 || k == 0)) return;

    const int64_t ctx_words = 0;
    const DedupParams d{
        static_cast<const int32_t*>(topk.data_ptr()),
        topk.stride(0),
        static_cast<const int32_t*>(seq_lens.data_ptr()),
        seq_div,
        static_cast<const int32_t*>(req_to_token.data_ptr()),
        req_to_token.stride(0),
        req_pool_indices.data_ptr(),
        static_cast<int32_t*>(ulist.data_ptr()),
        static_cast<int32_t*>(remap.data_ptr()),
        remap.stride(0),
        static_cast<int32_t*>(counters.data_ptr()),
        static_cast<int32_t>(parity),
        static_cast<int32_t>(rows_per_req),
        static_cast<int32_t>(k),
        static_cast<int32_t>(ctx_words),
        max_seq_len,
        num_reqs,
        stats.has_value() ? static_cast<unsigned long long*>(stats.value().data_ptr()) : nullptr};
    const GatherParams g{
        static_cast<const uint8_t*>(rows.data_ptr()),
        page_size,
        page_stride_bytes,
        row_stride,
        rows.size(0),
        num_rows * k,
        static_cast<__nv_fp8_e4m3*>(output.data_ptr()),
        output.stride(0),
        static_cast<const float*>(global_scale.data_ptr()),
        d};
    const bool idx32 = idx_dtype.is_type<int32_t>();
    const DLDevice dev = device.unwrap();

    // mode 0: union + gather; 1: gather only over the union already in ulist / counters[parity] (same picks, earlier
    // layer of the shared-indexer group); 2: union only (verify shadow). W == 1 has no union: mode must be 0.
    RuntimeCheck(mode >= 0 && mode <= 2 && (dedup || mode == 0), "NVFP4 MLA dedup: bad mode ", mode);
    if (dedup && mode != 1) {
      RuntimeCheck(rows_per_req <= kUnionMaxRows, "NVFP4 MLA dedup: rows_per_req > ", kUnionMaxRows);
      // Register-resident picks for the verify shapes (W 6 / 7 / 8, topk 1024 / 2048); anything else takes the generic form.
      const bool wfix = rows_per_req >= 6 && rows_per_req <= 8 && (k == 1024 || k == 2048);
#define SGL_UNION_FIXED(W)                                                                                    \
  (k == 1024 ? (idx32 ? union_kernel<int32_t, W, 1> : union_kernel<int64_t, W, 1>)                            \
             : (idx32 ? union_kernel<int32_t, W, 2> : union_kernel<int64_t, W, 2>))
      const auto union_ptr = !wfix ? (idx32 ? union_kernel<int32_t, 0, 0> : union_kernel<int64_t, 0, 0>)
                             : rows_per_req == 8 ? SGL_UNION_FIXED(8)
                             : rows_per_req == 7 ? SGL_UNION_FIXED(7)
                                                 : SGL_UNION_FIXED(6);
#undef SGL_UNION_FIXED
      const int64_t bound = std::min<int64_t>(max_seq_len, req_to_token.size(1));
      const dim3 grid(static_cast<uint32_t>((bound + kUChunk - 1) / kUChunk), static_cast<uint32_t>(std::max<int64_t>(num_reqs, 1)));
      LaunchKernel(grid, kUnionThreads, dev)(union_ptr, d);
    }

    static const uint32_t sm_count = runtime::get_sm_count(dev.device_id);
    const int64_t work_blocks = (need + kGatherWarpsPerBlock - 1) / kGatherWarpsPerBlock;
    const int32_t blocks = static_cast<int32_t>(
        std::max<int64_t>(1, std::min<int64_t>(work_blocks, static_cast<int64_t>(sm_count) * kGatherBlocksPerSm)));
    // Production layout (flat 368 B rows, dense [cap, 576] scratch) gets the constant-offset instance.
    const bool flat368 = page_size == 1 && row_stride == r360::kCompactRowStride && output.stride(0) == r360::kHeadDim;
#define SGL_TRTROW_GATHER(D, I) (flat368 ? gather_kernel<D, I, true> : gather_kernel<D, I, false>)
    const auto gather_ptr = dedup ? (idx32 ? SGL_TRTROW_GATHER(true, int32_t) : SGL_TRTROW_GATHER(true, int64_t))
                                  : (idx32 ? SGL_TRTROW_GATHER(false, int32_t) : SGL_TRTROW_GATHER(false, int64_t));
#undef SGL_TRTROW_GATHER
    if (mode != 2) LaunchKernel(blocks, kGatherThreads, dev)(gather_ptr, g);
  }
};

}  // namespace nvfp4_trtrow_d
}  // namespace sglang
