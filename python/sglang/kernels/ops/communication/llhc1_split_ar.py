"""LLHC1: TEP4 decode HC write-back with the TP sum split around a kernel boundary (B1 low latency, VR200).

Today (TEP4 attention site): tep_allreduce plain TP sum (TRT Lamport one-shot) -> hc_combine_norm_gate<true>.
Here: publish -> reduce_cng.
  publish     [5, rows] x 64: PDL wait, early trigger, this rank's bf16 partial (-0.0 lanes as +0.0) stored
              into the three peers' Lamport slot (tep_allreduce's layout [3 slots, 4 src ranks, MAX_ROWS*2560]).
  reduce_cng  [rows] x 640 (4 branches x 160 threads): constants before the PDL wait; after it, polls the three
              peers' vectors in its own slot (bounded: traps after timeout_ns), reduces the four partials in
              rank order in fp32 with one bf16 rounding (tep_allreduce's arithmetic), self-cleans what it read,
              hands the row through shared memory, then runs hc_combine_norm_gate<true>'s epilogue (combine,
              next grouped Gemma RMSNorm, next gate partials) with its reduction orders.
The peers' publish latency overlaps reduce_cng's launch boundary. Outputs are meant to be bitwise those of the
pair (checked by armb.py PFC). One reader per slot vector, so the tep self-clean argument holds unchanged.
"""
import hashlib
import os

import torch

SRC = r'''#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/tile.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {

namespace llhc1 {
constexpr uint32_t kHc = 4;
constexpr uint32_t kHidden = 2560;
constexpr uint32_t kRow = kHc * kHidden;
constexpr uint32_t kSplit = 8;
constexpr uint32_t kParts = 2;
constexpr uint32_t kBranchThreads = 160;
constexpr uint32_t kThreads = kHc * kBranchThreads;  // 640
constexpr uint32_t kWarpsPerBranch = kBranchThreads / 32;  // 5
constexpr uint32_t kPartThreads = kBranchThreads / kParts;  // 80
constexpr uint32_t kRowVecs = kHidden / 8;  // 320 16-byte vectors
constexpr uint32_t kPubThreads = 64;
constexpr uint32_t kPubChunk = kPubThreads * 8;  // 512 columns a CTA
constexpr uint32_t kWorld = 4;
constexpr uint32_t kSentinel = 0x80008000u;

SGL_DEVICE uint32_t sanitize(uint32_t w) {
  if ((w & 0xFFFFu) == 0x8000u) w &= 0xFFFF0000u;
  if ((w & 0xFFFF0000u) == 0x80000000u) w &= 0xFFFFu;
  return w;
}
SGL_DEVICE void st_volatile_v4(void* p, uint4 v) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
SGL_DEVICE uint4 ld_volatile_v4(const void* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}
SGL_DEVICE bool not_ready(uint4 v) {
  return ((v.x & 0xFFFF0000u) == 0x80000000u) | ((v.y & 0xFFFF0000u) == 0x80000000u) |
         ((v.z & 0xFFFF0000u) == 0x80000000u) | ((v.w & 0xFFFF0000u) == 0x80000000u);
}
SGL_DEVICE uint64_t globaltimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
SGL_DEVICE float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
SGL_DEVICE float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
SGL_DEVICE float add_rn(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
SGL_DEVICE uint32_t pack_rn(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
}  // namespace llhc1

struct Llhc1PublishParams {
  const bf16_t* x;  // [rows, 2560], this rank's partial
  uint64_t peers[4];
  uint32_t rank;
  uint32_t slot;
  uint32_t max_rows;
};

__global__ __launch_bounds__(llhc1::kPubThreads) void llhc1_publish_kernel(const Llhc1PublishParams __grid_constant__ p) {
  using namespace device;
  using namespace llhc1;
  PDLWaitPrimary<true>();
  PDLTriggerSecondary<true>();
  const uint32_t row = blockIdx.y;
  const uint32_t col = (blockIdx.x * kPubThreads + threadIdx.x) * 8;
  uint4 w = *reinterpret_cast<const uint4*>(p.x + static_cast<int64_t>(row) * kHidden + col);
  w.x = sanitize(w.x); w.y = sanitize(w.y); w.z = sanitize(w.z); w.w = sanitize(w.w);
  const int64_t off = ((static_cast<int64_t>(p.slot) * kWorld + p.rank) * p.max_rows + row) * kHidden + col;
#pragma unroll
  for (uint32_t q = 0; q < kWorld; ++q) {
    if (q != p.rank) st_volatile_v4(reinterpret_cast<bf16_t*>(p.peers[q]) + off, w);
  }
}

struct Llhc1FinPublishParams {
  bf16_t* loc;                // [rows, 2560] out: this rank's finalized partial (the reduce kernel's x)
  const bf16_t* gemm2;        // [P, 2560] permuted FC2 rows
  const int32_t* idx;         // [rows * 10], -1 = dropped slot
  const bf16_t* weights;      // [rows, 10]
  const bf16_t* shared;       // [rows, 2560] this rank's shared-expert share
  const float* shared_gate;   // [rows] fp32 sigmoid
  uint64_t peers[4];
  uint32_t rank;
  uint32_t slot;
  uint32_t max_rows;
};

// all_reduce_fusion.cuh finalize_vec<2560, 10, kHasShared, PDL, 4, bf16, kGatedShared> (Blackwell bf16 FMA path),
// then this transport (-0.0 lanes published as +0.0) instead of the push plane's (+0.0 words as -0.0): the TP sum
// differs from the push plane's only in the sign of an all-zero lane.
__global__ __launch_bounds__(llhc1::kPubThreads) void llhc1_fin_publish_kernel(const Llhc1FinPublishParams __grid_constant__ p) {
  using namespace device;
  using namespace llhc1;
  using StageVecL = AlignedVector<packed_t<bf16_t>, 4>;
  constexpr uint32_t kTopK = 10;
  PDLWaitPrimary<true>();
  PDLTriggerSecondary<true>();
  const uint32_t token = blockIdx.y;
  const uint32_t hvec = blockIdx.x * kPubThreads + threadIdx.x;
  const int32_t* idx = p.idx + static_cast<int64_t>(token) * kTopK;
  const bf16_t* weights = p.weights + static_cast<int64_t>(token) * kTopK;
  int32_t rows[kTopK];
  bf16_t w[kTopK];
#pragma unroll
  for (uint32_t k = 0; k < kTopK; ++k) {
    rows[k] = idx[k];
    w[k] = weights[k];
  }
  StageVecL shared_in;
  shared_in.load(p.shared + static_cast<int64_t>(token) * kHidden, hvec);
  StageVecL in[kTopK];
#pragma unroll
  for (uint32_t k = 0; k < kTopK; ++k) {
    if (rows[k] >= 0) in[k].load(p.gemm2 + static_cast<int64_t>(rows[k]) * kHidden, hvec);
  }
  fp32x2_t acc[4];
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) acc[j] = fp32x2_t{0.0f, 0.0f};
#pragma unroll
  for (uint32_t k = 0; k < kTopK; ++k) {
    if (rows[k] < 0) continue;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      acc[j].x = math::fma_f32_bf16(in[k][j].x, w[k], acc[j].x);
      acc[j].y = math::fma_f32_bf16(in[k][j].y, w[k], acc[j].y);
    }
  }
  StageVecL out;
  const float gate = p.shared_gate[token];
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    const auto routed = cast<fp32x2_t>(cast<bf16x2_t>(acc[j]));
    const auto sh = cast<fp32x2_t>(shared_in[j]);
    out[j] = cast<bf16x2_t>(fp32x2_t{fmaf(gate, sh.x, routed.x), fmaf(gate, sh.y, routed.y)});
  }
  uint4 v = *reinterpret_cast<const uint4*>(&out);
  v.x = sanitize(v.x); v.y = sanitize(v.y); v.z = sanitize(v.z); v.w = sanitize(v.w);
  const uint32_t col = hvec * 8;
  *reinterpret_cast<uint4*>(p.loc + static_cast<int64_t>(token) * kHidden + col) = v;
  const int64_t off = ((static_cast<int64_t>(p.slot) * kWorld + p.rank) * p.max_rows + token) * kHidden + col;
#pragma unroll
  for (uint32_t q = 0; q < kWorld; ++q) {
    if (q != p.rank) st_volatile_v4(reinterpret_cast<bf16_t*>(p.peers[q]) + off, v);
  }
}

struct Llhc1ReduceParams {
  const bf16_t* x;            // [rows, 2560], this rank's partial
  const bf16_t* own;          // this rank's Lamport slots
  const bf16_t* residual;     // [rows, 4 * 2560]
  const float* partials_in;   // [rows, 8, 4]
  const bf16_t* norm_weight;  // [4 * 2560]
  const bf16_t* inject;       // [4, 4 * 2560]
  bf16_t* combined;           // [rows, 4 * 2560]
  bf16_t* normalized;         // [rows, 4 * 2560]
  float* partials_out;        // [rows, 8, 4]
  float eps;
  uint32_t rank;
  uint32_t slot;
  uint32_t max_rows;
  uint64_t timeout_ns;
};

__global__ __launch_bounds__(llhc1::kThreads) void llhc1_reduce_cng_kernel(const Llhc1ReduceParams __grid_constant__ params) {
  using namespace device;
  using namespace llhc1;
  using BFloat16x2 = packed_t<bf16_t>;
  using Storage = AlignedVector<BFloat16x2, 8>;  // 16 BF16, 32 bytes
  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t branch = tid / kBranchThreads;
  const uint32_t lt = tid % kBranchThreads;
  const uint32_t wib = lt / 32;  // warp within the branch (branches are warp aligned)
  const uint32_t lane = tid % 32;
  const uint32_t part = lt / kPartThreads;
  const auto gmem = tile::Memory<Storage>{lt, kBranchThreads};
  const int64_t branch_offset = (static_cast<int64_t>(row) * kHc + branch) * kHidden;
  __shared__ uint4 reduced[kRowVecs];
  __shared__ float warp_sums[kHc][kWarpsPerBranch];
  __shared__ float inv_rms_s[kHc];
  __shared__ float gate_sums[kHc][kParts][kHc][kWarpsPerBranch];

  // Constants: independent of the producer, so they load before the wait.
  const Storage weight_values = gmem.load(params.norm_weight + branch * kHidden, 0);
  Storage inject_values[kHc];
#pragma unroll
  for (uint32_t c = 0; c < kHc; ++c) inject_values[c] = gmem.load(params.inject + c * kRow + branch * kHidden, 0);

  PDLWaitPrimary<true>();
  PDLTriggerSecondary<true>();

  // the TP sum: thread v < 320 owns 16-byte vector v of the row (one reader per slot vector)
  if (tid < kRowVecs) {
    const uint32_t v = tid;
    uint4 mine = *reinterpret_cast<const uint4*>(params.x + static_cast<int64_t>(row) * kHidden + v * 8);
    mine.x = sanitize(mine.x); mine.y = sanitize(mine.y); mine.z = sanitize(mine.z); mine.w = sanitize(mine.w);
    const bf16_t* src[kWorld];
#pragma unroll
    for (uint32_t q = 0; q < kWorld; ++q)
      src[q] = params.own + ((static_cast<int64_t>(params.slot) * kWorld + q) * params.max_rows + row) * kHidden + v * 8;
    uint4 got[kWorld];
    const uint64_t t0 = globaltimer();
    while (true) {
      bool wait = false;
#pragma unroll
      for (uint32_t q = 0; q < kWorld; ++q) {
        if (q == params.rank) continue;
        got[q] = ld_volatile_v4(src[q]);
        wait |= not_ready(got[q]);
      }
      if (!wait) break;
      if (globaltimer() - t0 > params.timeout_ns) __trap();
    }
    got[params.rank] = mine;
    float red[8];
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) red[j] = 0.0f;
#pragma unroll
    for (uint32_t q = 0; q < kWorld; ++q) {
      const uint32_t ws[4] = {got[q].x, got[q].y, got[q].z, got[q].w};
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        red[2 * j] = add_rn(red[2 * j], bf_lo(ws[j]));
        red[2 * j + 1] = add_rn(red[2 * j + 1], bf_hi(ws[j]));
      }
    }
    reduced[v] = make_uint4(pack_rn(red[0], red[1]), pack_rn(red[2], red[3]), pack_rn(red[4], red[5]),
                            pack_rn(red[6], red[7]));
    const uint4 s = make_uint4(kSentinel, kSentinel, kSentinel, kSentinel);
#pragma unroll
    for (uint32_t q = 0; q < kWorld; ++q) {
      if (q != params.rank) st_volatile_v4(const_cast<bf16_t*>(src[q]), s);
    }
  }

  // the epilogue's own inputs (written before the producer: complete at the wait)
  float total = 0.0f;
#pragma unroll
  for (uint32_t split = 0; split < kSplit; ++split) {
    total += params.partials_in[(row * kSplit + split) * kHc + branch];
  }
  const float gate = 2.0f / (1.0f + math::exp(-total / kHc));
  const auto residual_values = gmem.load(params.residual + branch_offset, 0);
  __syncthreads();

  // hc_combine_norm_gate_kernel<true>'s epilogue on the reduced row
  Storage block_values;
  reinterpret_cast<uint4*>(&block_values)[0] = reduced[2 * lt];
  reinterpret_cast<uint4*>(&block_values)[1] = reduced[2 * lt + 1];
  Storage combined;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const auto [rx, ry] = cast<fp32x2_t>(residual_values[i]);
    const auto [yx, yy] = cast<fp32x2_t>(block_values[i]);
    combined[i] = cast<BFloat16x2>(fp32x2_t{rx + gate * yx, ry + gate * yy});
  }
  float sum = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const auto [x, y] = cast<fp32x2_t>(combined[i]);
    sum += x * x + y * y;
  }
  sum = warp::reduce_sum(sum);
  warp_sums[branch][wib] = sum;
  __syncthreads();
  if (wib == 0) {
    const float local_sum = lane < kWarpsPerBranch ? warp_sums[branch][lane] : 0.0f;
    sum = warp::reduce_sum(local_sum);
    if (lane == 0) inv_rms_s[branch] = math::rsqrt(sum / kHidden + params.eps);
  }
  __syncthreads();
  const float inv_rms = inv_rms_s[branch];

  Storage normalized;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const auto [x, y] = cast<fp32x2_t>(combined[i]);
    const auto [wx, wy] = cast<fp32x2_t>(weight_values[i]);
    normalized[i] = cast<BFloat16x2>(fp32x2_t{x * inv_rms * (1.0f + wx), y * inv_rms * (1.0f + wy)});
  }
  gmem.store(params.combined + branch_offset, combined, 0);
  gmem.store(params.normalized + branch_offset, normalized, 0);
  float dots[kHc];
#pragma unroll
  for (uint32_t c = 0; c < kHc; ++c) dots[c] = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const auto [nx, ny] = cast<fp32x2_t>(normalized[i]);
#pragma unroll
    for (uint32_t c = 0; c < kHc; ++c) {
      const auto [wx, wy] = cast<fp32x2_t>(inject_values[c][i]);
      dots[c] += nx * wx + ny * wy;
    }
  }
  // per part: the warp sums of the part's CTA in hc_combine_norm_gate (other threads give exact zeros)
#pragma unroll
  for (uint32_t p = 0; p < kParts; ++p) {
    const uint32_t lo = p * kPartThreads, hi = lo + kPartThreads;
    const uint32_t wlo = wib * 32, whi = wlo + 32;
    const bool any = wlo < hi && lo < whi;  // warp-uniform
#pragma unroll
    for (uint32_t c = 0; c < kHc; ++c) {
      float d = 0.0f;
      if (any) d = warp::reduce_sum(part == p ? dots[c] : 0.0f);
      if (lane == 0) gate_sums[branch][p][c][wib] = d;
    }
  }
  __syncthreads();
  if (lt == 0 || lt == kPartThreads) {
    const uint32_t p = lt / kPartThreads;
    float sums[kHc];
#pragma unroll
    for (uint32_t c = 0; c < kHc; ++c) {
      sums[c] = 0.0f;
#pragma unroll
      for (uint32_t w = 0; w < kWarpsPerBranch; ++w) sums[c] += gate_sums[branch][p][c][w];
    }
    const fp32x4_t partial{sums[0], sums[1], sums[2], sums[3]};
    reinterpret_cast<fp32x4_t*>(params.partials_out)[row * kSplit + branch * kParts + p] = partial;
  }
}

struct Llhc1Ar {
  static void publish(tvm::ffi::TensorView x, int64_t p0, int64_t p1, int64_t p2, int64_t p3, int64_t rank,
                      int64_t slot, int64_t max_rows) {
    using namespace host;
    SymbolicSize m{"rows"};
    SymbolicDevice dev;
    dev.set_options<kDLCUDA>();
    TensorMatcher({m, llhc1::kHidden}).with_strides({llhc1::kHidden, 1}).with_dtype<bf16_t>().with_device(dev).verify(x);
    const int64_t rows = m.unwrap();
    CHECK_HOST(rows > 0 && rows <= max_rows) << "llhc1 publish: rows " << rows;
    Llhc1PublishParams p{static_cast<const bf16_t*>(x.data_ptr()),
                         {uint64_t(p0), uint64_t(p1), uint64_t(p2), uint64_t(p3)},
                         uint32_t(rank), uint32_t(slot), uint32_t(max_rows)};
    LaunchKernel(dim3(llhc1::kHidden / llhc1::kPubChunk, rows), llhc1::kPubThreads, dev.unwrap())
        .enable_pdl(true)(llhc1_publish_kernel, p);
  }
  static void fin_publish(tvm::ffi::TensorView loc, tvm::ffi::TensorView gemm2, tvm::ffi::TensorView idx,
                          tvm::ffi::TensorView weights, tvm::ffi::TensorView shared, tvm::ffi::TensorView shared_gate,
                          int64_t p0, int64_t p1, int64_t p2, int64_t p3, int64_t rank, int64_t slot, int64_t max_rows) {
    using namespace host;
    using namespace llhc1;
    SymbolicSize m{"rows"}, P{"fc2_rows"}, K{"idx_len"};
    SymbolicDevice dev;
    dev.set_options<kDLCUDA>();
    TensorMatcher({m, kHidden}).with_strides({kHidden, 1}).with_dtype<bf16_t>().with_device(dev).verify(loc).verify(shared);
    TensorMatcher({P, kHidden}).with_strides({kHidden, 1}).with_dtype<bf16_t>().with_device(dev).verify(gemm2);
    TensorMatcher({m, 10}).with_strides({10, 1}).with_dtype<bf16_t>().with_device(dev).verify(weights);
    TensorMatcher({K}).with_dtype<int32_t>().with_device(dev).verify(idx);
    TensorMatcher({m}).with_dtype<fp32_t>().with_device(dev).verify(shared_gate);
    const int64_t rows = m.unwrap();
    CHECK_HOST(rows > 0 && rows <= max_rows && K.unwrap() == rows * 10) << "llhc1 fin_publish: rows " << rows;
    Llhc1FinPublishParams p{static_cast<bf16_t*>(loc.data_ptr()), static_cast<const bf16_t*>(gemm2.data_ptr()),
                            static_cast<const int32_t*>(idx.data_ptr()), static_cast<const bf16_t*>(weights.data_ptr()),
                            static_cast<const bf16_t*>(shared.data_ptr()), static_cast<const float*>(shared_gate.data_ptr()),
                            {uint64_t(p0), uint64_t(p1), uint64_t(p2), uint64_t(p3)},
                            uint32_t(rank), uint32_t(slot), uint32_t(max_rows)};
    LaunchKernel(dim3(kHidden / kPubChunk, rows), kPubThreads, dev.unwrap()).enable_pdl(true)(llhc1_fin_publish_kernel, p);
  }
  static void reduce_gate(tvm::ffi::TensorView x, int64_t own, tvm::ffi::TensorView residual,
                          tvm::ffi::TensorView partials, tvm::ffi::TensorView norm_weight, tvm::ffi::TensorView inject,
                          tvm::ffi::TensorView combined, tvm::ffi::TensorView normalized,
                          tvm::ffi::TensorView partials_out, double eps, int64_t rank, int64_t slot, int64_t max_rows,
                          int64_t timeout_ns) {
    using namespace host;
    using namespace llhc1;
    SymbolicSize m{"rows"};
    SymbolicDevice dev;
    dev.set_options<kDLCUDA>();
    TensorMatcher({m, kHidden}).with_strides({kHidden, 1}).with_dtype<bf16_t>().with_device(dev).verify(x);
    TensorMatcher({m, kRow}).with_strides({kRow, 1}).with_dtype<bf16_t>().with_device(dev).verify(residual).verify(combined).verify(normalized);
    TensorMatcher({m, kSplit, kHc}).with_dtype<fp32_t>().with_device(dev).verify(partials).verify(partials_out);
    TensorMatcher({kRow}).with_dtype<bf16_t>().with_device(dev).verify(norm_weight);
    TensorMatcher({kHc, kRow}).with_dtype<bf16_t>().with_device(dev).verify(inject);
    const int64_t rows = m.unwrap();
    CHECK_HOST(rows > 0 && rows <= max_rows) << "llhc1 reduce: rows " << rows;
    Llhc1ReduceParams p{static_cast<const bf16_t*>(x.data_ptr()),
                        reinterpret_cast<const bf16_t*>(own),
                        static_cast<const bf16_t*>(residual.data_ptr()),
                        static_cast<const float*>(partials.data_ptr()),
                        static_cast<const bf16_t*>(norm_weight.data_ptr()),
                        static_cast<const bf16_t*>(inject.data_ptr()),
                        static_cast<bf16_t*>(combined.data_ptr()),
                        static_cast<bf16_t*>(normalized.data_ptr()),
                        static_cast<float*>(partials_out.data_ptr()),
                        static_cast<float>(eps), uint32_t(rank), uint32_t(slot), uint32_t(max_rows),
                        uint64_t(timeout_ns)};
    LaunchKernel(dim3(rows), kThreads, dev.unwrap()).enable_pdl(true)(llhc1_reduce_cng_kernel, p);
  }
};

}  // namespace sglang
'''

SLOTS, WORLD, HIDDEN, MAX_ROWS = 3, 4, 2560, 32
TIMEOUT_NS = int(os.environ.get("LLHC1_TIMEOUT_NS", str(20_000_000_000)))


def _source_path():
    from sglang.kernels.jit.utils.compile.cache import cache_root

    data = SRC.encode()
    path = cache_root() / "inline-src" / f"llhc1_ar-{hashlib.sha256(data).hexdigest()[:16]}.cuh"
    if not path.is_file() or path.read_bytes() != data:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
        tmp.write_bytes(data)
        os.replace(tmp, path)
    return str(path)


_MOD = None


def module():
    global _MOD
    if _MOD is None:
        from sglang.kernels.jit.utils import load_jit

        _MOD = load_jit("llhc1_ar", cuda_files=[_source_path()],
                        cuda_wrappers=[("publish", "Llhc1Ar::publish"), ("fin_publish", "Llhc1Ar::fin_publish"),
                                       ("reduce_gate", "Llhc1Ar::reduce_gate")])
    return _MOD


class Fused:
    """One rank's split TP sum + HC write-back. `peers` = the four ranks' slot base addresses (rank order), laid
    out as tep_allreduce's [3, 4, max_rows * 2560] bf16 (its TepTpSum workspace can be shared)."""

    def __init__(self, rank, peers, max_rows=MAX_ROWS, keep=None):
        self.rank, self.peers, self.max_rows, self.keep = int(rank), tuple(int(p) for p in peers), int(max_rows), keep
        self.mod = module()

    def __call__(self, x, residual, partials, norm_weight, eps, inject, slot):
        rows = x.shape[0]
        combined = torch.empty_like(residual)
        normalized = torch.empty_like(residual)
        nxt = torch.empty((rows, 8, 4), device=x.device, dtype=torch.float32)
        self.mod.publish(x, *self.peers, self.rank, int(slot), self.max_rows)
        self.mod.reduce_gate(x, self.peers[self.rank], residual, partials, norm_weight, inject, combined, normalized,
                             nxt, float(eps), self.rank, int(slot), self.max_rows, TIMEOUT_NS)
        return combined, normalized, nxt

    def moe(self, gemm2, idx, weights, shared, shared_gate, residual, partials, norm_weight, eps, inject, slot):
        """The MoE site: finalize (routed slots + gated shared) and publish, then reduce + HC write-back."""
        rows = shared.shape[0]
        loc = torch.empty_like(shared)
        combined = torch.empty_like(residual)
        normalized = torch.empty_like(residual)
        nxt = torch.empty((rows, 8, 4), device=shared.device, dtype=torch.float32)
        self.mod.fin_publish(loc, gemm2, idx.reshape(-1), weights, shared, shared_gate.reshape(-1), *self.peers,
                             self.rank, int(slot), self.max_rows)
        self.mod.reduce_gate(loc, self.peers[self.rank], residual, partials, norm_weight, inject, combined, normalized,
                             nxt, float(eps), self.rank, int(slot), self.max_rows, TIMEOUT_NS)
        return combined, normalized, nxt
