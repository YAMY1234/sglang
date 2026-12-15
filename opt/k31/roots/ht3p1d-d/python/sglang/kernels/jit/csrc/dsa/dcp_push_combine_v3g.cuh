// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the SGLang project
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SGLANG_K31_DCP_GATE_IN_COMBINE=1 / 2 forms (wattn GCOMB v1 / v2, 11-30): the K31HT_DCP_COMBINE=v3 push + combine
// (dcp_push_combine_v3.cuh 0335b765, NOT changed; this file is a copy of it) with the K3 MLA output gate in its epilogue:
//   out = bf16(bf16(combined) * bf16(sigmoid(gate)))
// which is the served pair "v3 combine, then kimi_k3/mla_output_gate.cuh" fused: the same fp32 sigmoid rounded to bf16, the
// combined value rounded to bf16 exactly as v3 stores it, the product rounded once more -> bitwise equal to the unfused pair by
// construction (the unit checks it). gate is [B, H / N * kHeadDim] bf16 contiguous, the layout of out (row = b * hpr + j).
// Only stage 2 changes: each lane loads its 16 B gate word with the partials' first loads (local memory, written before this
// kernel by g_proj on the gate side stream; the caller joins that stream before the launch, and the load sits after the PDL
// wait), and multiplies its 8 outputs before the store.
// Sync: no new or changed sync edge inside the kernel (protocol, slots, phase counter, PDL points as v3). The only ordering
// change is on the host: the gate side stream is joined before the combine instead of before the gate kernel (same join, one
// kernel earlier; the same pattern the served gate kernel uses: stream join, then a PDL kernel that reads gate after its wait).
// kPreSig (v2, word value 2): the caller passes s = bf16(sigmoid(gate)) (computed on the gate side stream right after g_proj,
// off the critical path) and the epilogue only multiplies: out = bf16(bf16(combined) * s), the same math as v1 / the pair.
// K31_GCOMB_PLANT (unit only, never set by the op's served module): 1 = gate row off by one, 2 = sigmoid not rounded to bf16,
// 3 = gate applied before the bf16 rounding of the combined value (one rounding).
// K31_ZCOMB (SGLANG_K31_DCP_ZERO_IN_COMBINE=1, wattn P7a, 11-30): the module built with -DK31_ZCOMB=1 under its own name; without
// the macro this file compiles to the code it had before. run() then takes counts [n_counts] int32, this rank's local KV count of
// each attention row b (rows b >= n_counts, e.g. DP padding rows, keep the served path). For a row with count <= 0 (the served
// fixup_zero_kv_rows rule) the trtllm-gen attention leaves out unwritten and lse stale (wattn pfx0), so the kernel uses what the
// served fixup (out 0, lse -inf) followed by W_UV hands the served kernel: stage 1 pushes zero payload words (mark_payload turns
// them into the served 0x00008000 words) and a -inf LSE word; stage 2 combines a zero own partial with a -inf own LSE. Bitwise
// equal to the served chain (fixup, W_UV, this kernel without the macro) when W_UV(0) is +0 in every word (the unit checks it).
// Sync: no new or changed sync edge: protocol, slot layout, phase counter and PDL points untouched; every pushed word stays
// non-zero (the lamport invariant); counts is read after the PDL wait, like lse, and was written before the attention launch that
// read it and wrote lse. K31_ZCOMB_PLANT (unit only): 1 counts ignored, 2 counts off by one row, 3 own override removed, 4 peer
// override removed, 5 own payload not zeroed (own LSE still -inf), 6 peer payload not zeroed (peer LSE still -inf).
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/ptx.cuh>

#include <tvm/ffi/extra/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#ifndef K31_ZCOMB
#define K31_ZCOMB 0
#endif
#ifndef K31_ZCOMB_PLANT
#define K31_ZCOMB_PLANT 0
#endif

namespace sglang {

using device::distributed::Counter;
using host::distributed::CommunicatorRef;

#ifndef K31_GCOMB_PLANT
#define K31_GCOMB_PLANT 0
#endif

namespace dcp_push_combine_v3g {

constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kRowBytes = kHeadDim * 2;   // bf16 payload
constexpr uint32_t kRowVecs = kRowBytes / 16;  // 16 = one half-warp
constexpr uint32_t kBlockSize = 512;
constexpr uint32_t kWarps = kBlockSize / 32;
constexpr uint32_t kNegZeroWord = 0x80000000u;

struct alignas(16) Vec16 {
  uint32_t w[4];
};

template <uint32_t kWorldSize>
struct Params {
  const uint8_t* v;    // [B, H, kHeadDim] bf16, last dim contiguous
  int64_t v_stride_b;  // bytes
  int64_t v_stride_h;  // bytes
  const float* lse;    // [B, H]
  int64_t lse_stride_b;
  int64_t lse_stride_h;
  uint8_t* out;  // [B, H / N * kHeadDim] bf16, contiguous
  const uint8_t* gate;  // [B, H / N * kHeadDim] bf16, contiguous (the out layout)
  uint8_t* workspaces[kWorldSize];
  Counter* counter;
  uint32_t slot_bytes;
  uint32_t lse_offset;
  uint32_t rank;
  uint32_t num_rows;  // B * H / N
  uint32_t heads_per_rank;
  bool lse_base_e;
#if K31_ZCOMB
  const int32_t* counts;  // [n_counts] int32: this rank's local KV count of attention row b
  uint32_t n_counts;
#endif
};

SGL_DEVICE float bf16_lo(uint32_t w) {
  return __uint_as_float(w << 16);
}

SGL_DEVICE float bf16_hi(uint32_t w) {
  return __uint_as_float(w & 0xffff0000u);
}

SGL_DEVICE uint32_t pack_bf16x2(float lo, float hi) {
  const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&p);
}

// A payload word that is +0.0 in both halves would read as "not arrived".
SGL_DEVICE void mark_payload(Vec16& x) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (x.w[i] == 0) x.w[i] = 0x00008000u;  // low half -0.0
  }
}

SGL_DEVICE bool arrived(const Vec16& x) {
  return x.w[0] != 0 && x.w[1] != 0 && x.w[2] != 0 && x.w[3] != 0;
}

// The DCP combine treats a NaN or +inf LSE (no local key) as -inf.
SGL_DEVICE float sanitize_lse(float lse) {
  return (lse != lse || lse == INFINITY) ? -INFINITY : lse;
}

#if K31_ZCOMB
// Row b has no local key on this rank (the served fixup_zero_kv_rows rule: kv_len <= 0).
template <uint32_t kWorldSize>
SGL_DEVICE bool zero_kv_row(const Params<kWorldSize>& p, uint32_t b) {
#if K31_ZCOMB_PLANT == 1
  (void)p;
  (void)b;
  return false;
#elif K31_ZCOMB_PLANT == 2
  return b + 1 < p.n_counts && p.counts[b + 1] <= 0;
#else
  return b < p.n_counts && p.counts[b] <= 0;
#endif
}
#endif

// kimi_k3/mla_output_gate.cuh's math: fp32 sigmoid, rounded to bf16 (round to nearest even, as its cast<bf16_t>).
SGL_DEVICE float sigmoid_bf16(float g) {
  const float s = 1.0f / (1.0f + expf(-g));
#if K31_GCOMB_PLANT == 2
  return s;
#else
  return __bfloat162float(__float2bfloat16_rn(s));
#endif
}

// The multiplier of one output: v1 takes the raw gate, v2 (kPreSig) the already rounded sigmoid.
template <bool kPreSig>
SGL_DEVICE float gate_scale(float g) {
  if constexpr (kPreSig) {
    return g;
  } else {
    return sigmoid_bf16(g);
  }
}

// Two outputs of one 32-bit word: x as stored by v3 (bf16), times the rounded sigmoid, rounded once (mla_output_gate.cuh).
template <bool kPreSig>
SGL_DEVICE uint32_t gate_bf16x2(uint32_t x, uint32_t g) {
  return pack_bf16x2(bf16_lo(x) * gate_scale<kPreSig>(bf16_lo(g)), bf16_hi(x) * gate_scale<kPreSig>(bf16_hi(g)));
}

SGL_DEVICE uint32_t gate_row(uint32_t row, uint32_t num_rows) {
#if K31_GCOMB_PLANT == 1
  return (row + 1) % num_rows;
#else
  (void)num_rows;
  return row;
#endif
}

template <uint32_t kWorldSize, bool kUsePDL, bool kPreSig>
__global__ __launch_bounds__(kBlockSize, 1) void push_combine_v3g_kernel(const __grid_constant__ Params<kWorldSize> p) {
  static_assert(kWorldSize >= 2 && kWorldSize <= 16, "v3 keeps one LSE lane per peer inside a half-warp");
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t half = lane >> 4;
  const uint32_t hl = lane & 15u;
  const uint32_t warp = threadIdx.x / 32;
  const uint32_t bx = blockIdx.x;
  const uint32_t gwarp = bx * kWarps + warp;
  const uint32_t num_gwarps = gridDim.x * kWarps;
  const uint32_t num_units = (p.num_rows + 1) / 2;
  const uint32_t r = p.rank;
  const uint32_t hpr = p.heads_per_rank;

  device::PDLWaitPrimary<kUsePDL>();
  const uint32_t phase = p.counter[bx].get() & 1;
  const auto slot = [&](uint32_t dst, uint32_t src) {
    return p.workspaces[dst] + (phase * kWorldSize + src) * p.slot_bytes;
  };

  // stage 1: push the partials of every peer's heads into that peer's slot (no shuffles: divergence is harmless)
  for (uint32_t u = gwarp; u < num_units; u += num_gwarps) {
    const uint32_t row = 2 * u + half;
    if (row >= p.num_rows) continue;
    const uint32_t b = row / hpr;
    const uint32_t j = row - b * hpr;
    Vec16 x[kWorldSize - 1];
#pragma unroll
    for (uint32_t k = 1; k < kWorldSize; ++k) {
      const uint32_t h = ((r + k) % kWorldSize) * hpr + j;
      device::ptx::ld_global_16B(x[k - 1], p.v + b * p.v_stride_b + h * p.v_stride_h, hl);
    }
#if K31_ZCOMB
    const bool zr = zero_kv_row(p, b);
#if K31_ZCOMB_PLANT != 4 && K31_ZCOMB_PLANT != 6
    if (zr) {
#pragma unroll
      for (uint32_t k = 1; k < kWorldSize; ++k) x[k - 1] = Vec16{{0u, 0u, 0u, 0u}};
    }
#endif
#endif
#pragma unroll
    for (uint32_t k = 1; k < kWorldSize; ++k) {
      const uint32_t dst = (r + k) % kWorldSize;
      mark_payload(x[k - 1]);
      device::ptx::st_relaxed_16B(x[k - 1], slot(dst, r) + row * kRowBytes, hl);
    }
    if (hl < kWorldSize - 1) {
      const uint32_t k = hl + 1;
      const uint32_t dst = (r + k) % kWorldSize;
      const uint32_t h = dst * hpr + j;
#if K31_ZCOMB && K31_ZCOMB_PLANT != 4
      const float lse = zr ? -INFINITY : p.lse[b * p.lse_stride_b + h * p.lse_stride_h];
#else
      const float lse = p.lse[b * p.lse_stride_b + h * p.lse_stride_h];
#endif
      uint32_t bits = __float_as_uint(lse);
      Vec16 y{{bits == 0 ? kNegZeroWord : bits, kNegZeroWord, kNegZeroWord, kNegZeroWord}};
      device::ptx::st_relaxed_16B(y, slot(dst, r) + p.lse_offset + row * 16, 0);
    }
  }
  device::PDLTriggerSecondary<kUsePDL>();

  // stage 2: combine the N partials of each local head by LSE weight (warp-uniform trip count: shuffles stay convergent)
  const Vec16 zero{{0, 0, 0, 0}};
  for (uint32_t u = gwarp; u < num_units; u += num_gwarps) {
    const uint32_t row = 2 * u + half;
    const bool valid = row < p.num_rows;
    const uint32_t b = valid ? row / hpr : 0;
    const uint32_t j = valid ? row - b * hpr : 0;
    const uint32_t h_local = r * hpr + j;
#if K31_ZCOMB
    const bool zr = valid && zero_kv_row(p, b);
#endif

    Vec16 xs[kWorldSize];
    Vec16 gv{{0, 0, 0, 0}};
    if (valid) {
      // this lane's gate word (8 outputs), issued with the partials' first loads so its latency hides under the polls
      device::ptx::ld_global_16B(gv, p.gate + gate_row(row, p.num_rows) * kRowBytes, hl);
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (i == r) {
          device::ptx::ld_global_16B(xs[i], p.v + b * p.v_stride_b + h_local * p.v_stride_h, hl);
#if K31_ZCOMB && K31_ZCOMB_PLANT != 3 && K31_ZCOMB_PLANT != 5
          if (zr) xs[i] = zero;
#endif
        } else {
          device::ptx::ld_relaxed_16B(xs[i], slot(r, i) + row * kRowBytes, hl);
        }
      }
    }
    float lse = -INFINITY;
    if (valid && hl < kWorldSize) {
      if (hl == r) {
        lse = p.lse[b * p.lse_stride_b + h_local * p.lse_stride_h];
#if K31_ZCOMB && K31_ZCOMB_PLANT != 3
        if (zr) lse = -INFINITY;
#endif
      } else {
        uint8_t* const src_lse = slot(r, hl) + p.lse_offset + row * 16;
        Vec16 x;
        do {
          device::ptx::ld_relaxed_16B(x, src_lse, 0);
        } while (!arrived(x));
        device::ptx::st_global_16B(zero, src_lse, 0);
        lse = __uint_as_float(x.w[0] == kNegZeroWord ? 0u : x.w[0]);
      }
      lse = sanitize_lse(lse);
    }
    float lse_max = lse;  // max over this half's 16 lanes
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      lse_max = fmaxf(lse_max, __shfl_xor_sync(0xffffffffu, lse_max, off));
    }
    if (lse_max == -INFINITY) lse_max = 0.f;
    float w = 0.f;
    if (hl < kWorldSize) {
      w = p.lse_base_e ? expf(lse - lse_max) : exp2f(lse - lse_max);
    }
    float ws[kWorldSize];
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      const uint32_t src_lane = (half << 4) + i;
      ws[i] = __shfl_sync(0xffffffffu, w, src_lane);
    }
    if (valid) {
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (i != r) {
          uint8_t* const src = slot(r, i) + row * kRowBytes;
          while (!arrived(xs[i])) device::ptx::ld_relaxed_16B(xs[i], src, hl);
        }
      }
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (i != r) device::ptx::st_global_16B(zero, slot(r, i) + row * kRowBytes, hl);
      }
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float weight_sum = 0.f;
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {  // served order and ops
        weight_sum += ws[i];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          acc[2 * q] += bf16_lo(xs[i].w[q]) * ws[i];
          acc[2 * q + 1] += bf16_hi(xs[i].w[q]) * ws[i];
        }
      }
      const float inv = 1.f / fmaxf(weight_sum, 1.f);
      Vec16 o;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
#if K31_GCOMB_PLANT == 3
        o.w[q] = pack_bf16x2(acc[2 * q] * inv * gate_scale<kPreSig>(bf16_lo(gv.w[q])),
                             acc[2 * q + 1] * inv * gate_scale<kPreSig>(bf16_hi(gv.w[q])));
#else
        o.w[q] = gate_bf16x2<kPreSig>(pack_bf16x2(acc[2 * q] * inv, acc[2 * q + 1] * inv), gv.w[q]);
#endif
      }
      device::ptx::st_global_16B(o, p.out + row * kRowBytes, hl);
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) p.counter[bx].set(phase ^ 1);
}

}  // namespace dcp_push_combine_v3g

template <uint32_t kWorldSize, bool kUsePDL, bool kPreSig>
struct DcpPushCombineV3GKernel {
  static void
  run(CommunicatorRef ref,
      tvm::ffi::TensorView v,
      tvm::ffi::TensorView lse,
#if K31_ZCOMB
      tvm::ffi::TensorView counts,
#endif
      tvm::ffi::TensorView gate,
      tvm::ffi::TensorView out,
      bool lse_base_e) {
    using namespace host;
    using namespace dcp_push_combine_v3g;
    const auto& push = ref.get()->get_push_obj();
    CHECK_HOST(push.world_size == kWorldSize) << push.world_size;
    SymbolicSize B = {"batch"}, H = {"num_heads"}, HO = {"local_heads_x_head_dim"};
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    TensorMatcher({B, H, kHeadDim}).with_strides({-1, -1, 1}).with_dtype<bf16_t>().with_device(device).verify(v);
    TensorMatcher({B, H}).with_strides({-1, -1}).with_dtype<float>().with_device(device).verify(lse);
    TensorMatcher({B, HO}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({B, HO}).with_dtype<bf16_t>().with_device(device).verify(gate);
    const int64_t num_heads = H.unwrap();
    CHECK_HOST(num_heads % kWorldSize == 0) << num_heads;
    const int64_t hpr = num_heads / kWorldSize;
    CHECK_HOST(HO.unwrap() == hpr * kHeadDim) << HO.unwrap();
    CHECK_HOST(out.stride(0) == hpr * kHeadDim && out.stride(1) == 1);
    CHECK_HOST(gate.stride(0) == hpr * kHeadDim && gate.stride(1) == 1) << "gate must be contiguous [B, H / N * 128]";
    CHECK_HOST(reinterpret_cast<uintptr_t>(gate.data_ptr()) % 16 == 0);
    const int64_t batch = B.unwrap();
    if (batch == 0) return;
    const int64_t num_rows = batch * hpr;
    const int64_t need = num_rows * (kRowBytes + 16);
    CHECK_HOST(need <= push.slot_bytes) << "DCP push-combine v3g needs " << need << " B per slot, plane has "
                                        << push.slot_bytes;
    CHECK_HOST(reinterpret_cast<uintptr_t>(v.data_ptr()) % 16 == 0 && v.stride(0) % 8 == 0 && v.stride(1) % 8 == 0);
    Params<kWorldSize> p{};
    p.v = static_cast<const uint8_t*>(v.data_ptr());
    p.v_stride_b = v.stride(0) * 2;
    p.v_stride_h = v.stride(1) * 2;
    p.lse = static_cast<const float*>(lse.data_ptr());
    p.lse_stride_b = lse.stride(0);
    p.lse_stride_h = lse.stride(1);
    p.out = static_cast<uint8_t*>(out.data_ptr());
    p.gate = static_cast<const uint8_t*>(gate.data_ptr());
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      p.workspaces[i] = push.workspaces[i];
    }
    p.counter = push.counter;
    p.slot_bytes = static_cast<uint32_t>(push.slot_bytes);
    p.lse_offset = static_cast<uint32_t>(num_rows * kRowBytes);
    p.rank = push.rank;
    p.num_rows = static_cast<uint32_t>(num_rows);
    p.heads_per_rank = static_cast<uint32_t>(hpr);
    p.lse_base_e = lse_base_e;
#if K31_ZCOMB
    SymbolicSize NC = {"num_counts"};
    TensorMatcher({NC}).with_dtype<int32_t>().with_device(device).verify(counts);
    const int64_t n_counts = NC.unwrap();
    CHECK_HOST(n_counts <= batch) << "counts has " << n_counts << " rows, v has " << batch;
    CHECK_HOST(n_counts <= 1 || counts.stride(0) == 1) << "counts must be contiguous";
    p.counts = static_cast<const int32_t*>(counts.data_ptr());
    p.n_counts = static_cast<uint32_t>(n_counts);
#endif
    // A half-warp per row: the grid is a function of the row count alone, so every rank maps a row to the same block
    // and that block's phase counter (blocks past it keep their phase), as in the served kernel.
    const int64_t units = div_ceil(num_rows, int64_t{2});
    const auto num_blocks = std::min<int64_t>(push.num_blocks, div_ceil(units, int64_t{kWarps}));
    LaunchKernel(static_cast<uint32_t>(num_blocks), kBlockSize, v.device())
        .enable_pdl(kUsePDL)(push_combine_v3g_kernel<kWorldSize, kUsePDL, kPreSig>, p);
  }
};

}  // namespace sglang
