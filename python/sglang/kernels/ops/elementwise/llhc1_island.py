"""LLHC1 island v4: one MK TP1 HC site (write-back + the next read's mix) in one launch, VR200. PARKED (README §3).

Today (MK1l, 4 verify rows): hc_combine_norm_gate<true> [32] -> HC down split-K [5,16] -> HC up + gated mean [160].
Here: one kernel, 160 CTAs x 640 threads in 4-CTA clusters (cluster rank = branch b, CTA i = 4k + b).
  pre-wait  cp.async of the weights: this cluster's 8 down rows on branch b's K, this CTA's 64 up rows (16 j x 4 g),
            the next inject weight (clusters k < rows); norm weight to registers.
  phase A   gate partials staged in smem once per CTA; CNG on branch b for every row with hc_combine_norm_gate's
            map (160 threads per (row, branch), same gate, same square-sum tree), xn to smem; cluster r stores row
            r's combined / normalized. Down partials on mma.sync from smem (20 warps x 128 K), DSMEM hand-off of
            the 4 branch partials and of each CTA's j-slice of xn; cluster barrier; CTA b reduces outputs 2b, 2b+1
            (branch order), silu(acc / 4) -> bf16, published tag-in-word (epoch << 16 | bf16) to the hop buffer.
            Cluster r then computes row r's next gate partials (bitwise order) while the hop is in flight.
  hop       every CTA polls rows x 320 words with 16 B loads (bounded spin, traps after timeout_ns), then
            releases dependents.
  phase B   up logits for its 64 (j, g) over K = 320 on mma.sync, sigmoid, gated mean over g, bf16 store.
Numerics: combined / normalized / partials bitwise; t and the logits are fp32 GEMMs with another accumulation
order (Q2), silu/sigmoid as rcp(exp(-v) + 1). Modes: 0 full, 1 phase A only, 2 weights + wait, 3 empty, +16 stamps.
Epoch: per-CTA counter read after the PDL wait (the previous island launch is complete by then); slot = epoch & 1.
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

#include <cooperative_groups.h>
#include <tvm/ffi/container/tensor.h>

namespace sglang {

namespace hci {
namespace cg = cooperative_groups;
constexpr uint32_t kHc = 4;
constexpr uint32_t kHidden = 2560;
constexpr uint32_t kRow = kHc * kHidden;
constexpr uint32_t kSplit = 8;
constexpr uint32_t kParts = 2;
constexpr uint32_t kBT = 160;                 // threads per (row, branch): hc_combine_norm_gate's map
constexpr uint32_t kSlots = 4;                // rows per pass
constexpr uint32_t kThreads = kSlots * kBT;   // 640
constexpr uint32_t kWpb = kBT / 32;           // 5 warps per (row, branch)
constexpr uint32_t kPartT = kBT / kParts;     // 80
constexpr uint32_t kLow = 320;
constexpr uint32_t kCtas = 160;
constexpr uint32_t kCluster = 4;
constexpr uint32_t kDown = kLow / (kCtas / kCluster);  // 8 down outputs per cluster
constexpr uint32_t kJ = kHidden / kCtas;               // 16 j per CTA
constexpr uint32_t kQ = kJ * kHc;                      // 64 up logits per CTA
constexpr uint32_t kSeg = 10;
constexpr uint32_t kSegK = kLow / kSeg;                // 32
constexpr uint32_t kMaxRows = 8;
// padded strides (bank conflicts): wu rows, ts segments, red rows
constexpr uint32_t kWuStride = kLow + 8;      // 328 bf16 = 656 B
constexpr uint32_t kTsStride = kLow + 8;      // 328 bf16 (t rows, mma B operand)
constexpr uint32_t kKg = 5;                   // phase B: 20 warps = 4 q tiles x 5 K groups of 64
constexpr uint32_t kDbg = 16;                 // stamps per CTA
constexpr uint32_t kWdStride = kHidden + 8;   // 2568 bf16: wd rows / xn rows (mma operands, conflict-free)
constexpr uint32_t kWarps = kThreads / 32;    // 20: down mma K slices of 128
// dynamic shared memory (bytes)
constexpr uint32_t kWdOff = 0;
constexpr uint32_t kWuOff = kWdOff + kDown * kWdStride * 2;      // 41088
constexpr uint32_t kInjOff = kWuOff + kQ * kWuStride * 2;        // 82944
constexpr uint32_t kPartOff = kInjOff + kHc * kHidden * 2;       // 103424
constexpr uint32_t kXsOff = kPartOff + kCluster * kMaxRows * kDown * 4;
constexpr uint32_t kTsOff = kXsOff + kMaxRows * kHc * kJ * 2;
constexpr uint32_t kRedOff = kTsOff + kMaxRows * kTsStride * 2;
constexpr uint32_t kSgOff = kRedOff + kKg * kQ * kMaxRows * 4;
constexpr uint32_t kXnOff = kSgOff + kMaxRows * kQ * 4;
constexpr uint32_t kRed2Off = kXnOff + kMaxRows * kWdStride * 2;
constexpr uint32_t kSmem = kRed2Off + kWarps * kMaxRows * kDown * 4;

SGL_DEVICE void cp_async16(void* smem, const void* gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem) : "memory");
}
SGL_DEVICE void cp_async_wait_all() { asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory"); }
SGL_DEVICE uint32_t ld_volatile_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
SGL_DEVICE uint4 ld_volatile_v4(const uint32_t* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
SGL_DEVICE uint64_t clock64_() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t));
  return t;
}
SGL_DEVICE void st_volatile_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
SGL_DEVICE uint64_t globaltimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
SGL_DEVICE void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory"); }
SGL_DEVICE void cluster_wait() { asm volatile("barrier.cluster.wait;" ::: "memory"); }
SGL_DEVICE float sigmoid_f32(float v) { return 1.0f / (device::math::exp(-v) + 1.0f); }
}  // namespace hci

struct HcIslandParams {
  const bf16_t* y;            // [rows, 2560] block output (the producer's)
  const bf16_t* residual;     // [rows, 4 * 2560]
  const float* partials_in;   // [rows, 8, 4]
  const bf16_t* norm_weight;  // [4 * 2560] next read's grouped norm
  const bf16_t* inject;       // [4, 4 * 2560] next read's gate weight
  const bf16_t* w_down;       // [320, 4 * 2560]
  const bf16_t* w_up;         // [4 * 2560, 320]
  bf16_t* combined;           // [rows, 4 * 2560]
  bf16_t* normalized;         // [rows, 4 * 2560]
  float* partials_out;        // [rows, 8, 4]
  bf16_t* mixed;              // [rows, 2560]
  uint32_t* hop;              // [2, 8, 320] tag-in-word
  uint32_t* ctr;              // [160] per-CTA launch counter
  uint64_t* dbg;              // [160, 16] stamps (mode bit 16)
  float eps;
  uint32_t rows;
  uint32_t mode;              // 0 full, 1 phase A only, 2 weights + wait only, 3 empty; | 16 stamps
  uint64_t timeout_ns;
};

__global__ __launch_bounds__(hci::kThreads, 1) __cluster_dims__(hci::kCluster, 1, 1)
void hc_island_kernel(const HcIslandParams __grid_constant__ p) {
  using namespace device;
  using namespace hci;
  using BFloat16x2 = packed_t<bf16_t>;
  using Storage = AlignedVector<BFloat16x2, 8>;  // 16 BF16, 32 bytes
  extern __shared__ __align__(128) uint8_t smem[];
  bf16_t* wd_s = reinterpret_cast<bf16_t*>(smem + kWdOff);    // [8][2560]
  bf16_t* wu_s = reinterpret_cast<bf16_t*>(smem + kWuOff);    // [64][320], q = jl * 4 + g
  bf16_t* inj_s = reinterpret_cast<bf16_t*>(smem + kInjOff);  // [4][2560] (cluster 0)
  float* part_s = reinterpret_cast<float*>(smem + kPartOff);  // [4 branch][8 rows][8 outputs]
  bf16_t* xs_s = reinterpret_cast<bf16_t*>(smem + kXsOff);    // [8 rows][4 g][16 j]
  bf16_t* ts_s = reinterpret_cast<bf16_t*>(smem + kTsOff);    // [8 rows][328] t (bf16, exact)
  float* red_s = reinterpret_cast<float*>(smem + kRedOff);    // [5 K groups][64 q][8 rows]
  float* sg_s = reinterpret_cast<float*>(smem + kSgOff);      // [8 rows][64 q]
  bf16_t* xn_s = reinterpret_cast<bf16_t*>(smem + kXnOff);    // [8 rows][2568] normalized (branch b)
  float* red2_s = reinterpret_cast<float*>(smem + kRed2Off);  // [20 warps][8 rows][8 outputs]
  __shared__ float warp_sums[kSlots][kWpb];
  __shared__ float inv_rms_s[kSlots];
  __shared__ float gate_sums[kSlots][kParts][kHc][kWpb];
  __shared__ uint32_t epoch_s;
  __shared__ float pin_s[kMaxRows * kSplit * kHc];

  const auto cluster = cg::this_cluster();
  const uint32_t cta = blockIdx.x;
  const uint32_t b = cluster.block_rank();  // branch
  const uint32_t k = cta / kCluster;        // cluster index
  const uint32_t tid = threadIdx.x;
  const uint32_t rs = tid / kBT;            // row slot
  const uint32_t lt = tid % kBT;
  const uint32_t wib = lt / 32;
  const uint32_t lane = tid % 32;
  const uint32_t part = lt / kPartT;
  const auto gmem = tile::Memory<Storage>{lt, kBT};
  const uint32_t mode = p.mode & 15u;
  const bool stamp = (p.mode & 16u) && tid == 0;
  uint64_t* dbg = p.dbg + cta * kDbg;
  if (stamp) { dbg[0] = globaltimer(); dbg[1] = clock64_(); }
  if (mode == 3) {
    PDLWaitPrimary<true>();
    PDLTriggerSecondary<true>();
    return;
  }

  cluster_arrive_relaxed();  // waited on before the first DSMEM store: every CTA of the cluster runs by then
  // ---- weights: independent of the producer, so they load before the wait ----
  for (uint32_t c = tid; c < kDown * (kHidden / 8); c += kThreads) {  // 2560 chunks
    const uint32_t o = c / (kHidden / 8), v = c % (kHidden / 8);
    cp_async16(wd_s + o * kWdStride + v * 8, p.w_down + static_cast<int64_t>(k * kDown + o) * kRow + b * kHidden + v * 8);
  }
  for (uint32_t c = tid; c < kQ * (kLow / 8); c += kThreads) {  // 2560 chunks
    const uint32_t q = c / (kLow / 8), v = c % (kLow / 8);
    const uint32_t jl = q / kHc, g = q % kHc;
    cp_async16(wu_s + q * kWuStride + v * 8, p.w_up + static_cast<int64_t>(g * kHidden + cta * kJ + jl) * kLow + v * 8);
  }
  if (k < p.rows) {  // cluster r writes row r's outputs and next partials
    for (uint32_t c = tid; c < kHc * (kHidden / 8); c += kThreads) {
      const uint32_t cc = c / (kHidden / 8), v = c % (kHidden / 8);
      cp_async16(inj_s + cc * kHidden + v * 8, p.inject + static_cast<int64_t>(cc) * kRow + b * kHidden + v * 8);
    }
  }
  const Storage weight_values = gmem.load(p.norm_weight + b * kHidden, 0);

  PDLWaitPrimary<true>();
  uint32_t epoch = 0;
  if (tid == 0) epoch = p.ctr[cta] + 1;  // consumed after the pass loop: the load latency hides behind it
  if (stamp) dbg[2] = clock64_();
  cluster_wait();
  if (mode == 2) {
    cp_async_wait_all();
    if (tid == 0) p.ctr[cta] = epoch;
    PDLTriggerSecondary<true>();
    return;
  }

  const uint32_t rows = p.rows;
  // gate partials once per CTA (a per-thread broadcast load from 160 CTAs serializes on one L2 line)
  if (tid < rows * kSplit * kHc) pin_s[tid] = p.partials_in[tid];
  for (uint32_t base = 0; base < rows; base += kSlots) {
    const uint32_t r = base + rs;
    const bool active = r < rows;
    Storage combined, normalized, residual_values, block_values;
    float sum = 0.0f;
    if (active) {
      residual_values = gmem.load(p.residual + static_cast<int64_t>(r) * kRow + b * kHidden, 0);
      block_values = gmem.load(p.y + static_cast<int64_t>(r) * kHidden, 0);
    }
    if (base == 0) __syncthreads();  // pin_s
    if (active) {
      float total = 0.0f;
#pragma unroll
      for (uint32_t split = 0; split < kSplit; ++split) total += pin_s[(r * kSplit + split) * kHc + b];
      const float gate = 2.0f / (1.0f + math::exp(-total / kHc));
#pragma unroll
      for (uint32_t i = 0; i < 8; ++i) {
        const auto [rx, ry] = cast<fp32x2_t>(residual_values[i]);
        const auto [yx, yy] = cast<fp32x2_t>(block_values[i]);
        combined[i] = cast<BFloat16x2>(fp32x2_t{rx + gate * yx, ry + gate * yy});
      }
#pragma unroll
      for (uint32_t i = 0; i < 8; ++i) {
        const auto [x, y] = cast<fp32x2_t>(combined[i]);
        sum += x * x + y * y;
      }
    }
    if (stamp && base == 0 && sum != -1.0f) dbg[8] = clock64_();  // control dependency: after the loads land
    sum = warp::reduce_sum(sum);
    if (lane == 0) warp_sums[rs][wib] = sum;
    cp_async_wait_all();  // weights (first pass): their HBM latency overlaps the activation loads
    __syncthreads();
    if (wib == 0) {
      const float local_sum = lane < kWpb ? warp_sums[rs][lane] : 0.0f;
      const float s = warp::reduce_sum(local_sum);
      if (lane == 0) inv_rms_s[rs] = math::rsqrt(s / kHidden + p.eps);
    }
    __syncthreads();
    if (active) {
      const float inv_rms = inv_rms_s[rs];
#pragma unroll
      for (uint32_t i = 0; i < 8; ++i) {
        const auto [x, y] = cast<fp32x2_t>(combined[i]);
        const auto [wx, wy] = cast<fp32x2_t>(weight_values[i]);
        normalized[i] = cast<BFloat16x2>(fp32x2_t{x * inv_rms * (1.0f + wx), y * inv_rms * (1.0f + wy)});
      }
      uint4* xn = reinterpret_cast<uint4*>(xn_s + r * kWdStride + lt * 16);
      xn[0] = reinterpret_cast<const uint4*>(&normalized)[0];
      xn[1] = reinterpret_cast<const uint4*>(&normalized)[1];
      if (k == r) {  // cluster r writes row r
        const int64_t off = static_cast<int64_t>(r) * kRow + b * kHidden;
        gmem.store(p.combined + off, combined, 0);
        gmem.store(p.normalized + off, normalized, 0);
      }
      // the j-slice of xn for the cluster's CTA (4k + t): thread lt = 4k + t holds it for branch b
      if (lt >= k * kCluster && lt < k * kCluster + kCluster && mode == 0) {
        const uint32_t t = lt - k * kCluster;
        uint4* dst = reinterpret_cast<uint4*>(cluster.map_shared_rank(xs_s + (r * kHc + b) * kJ, t));
        dst[0] = reinterpret_cast<const uint4*>(&normalized)[0];
        dst[1] = reinterpret_cast<const uint4*>(&normalized)[1];
      }
    }
  }
  __syncthreads();  // xn_s complete
  if (stamp) dbg[9] = clock64_();
  // ---- down partials on mma.sync m16n8k16: C[r][o] = sum_k xn[r][k] wd[o][k] over branch b's K, warp w: K slice
  {
    const uint32_t warp = tid / 32, g = lane / 4, t4 = lane % 4;
    const bool row_ok = g < rows;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
#pragma unroll
    for (uint32_t ks = 0; ks < kHidden / kWarps / 16; ++ks) {
      const uint32_t k0 = warp * (kHidden / kWarps) + ks * 16 + t4 * 2;
      const uint32_t a0 = row_ok ? *reinterpret_cast<const uint32_t*>(xn_s + g * kWdStride + k0) : 0u;
      const uint32_t a2 = row_ok ? *reinterpret_cast<const uint32_t*>(xn_s + g * kWdStride + k0 + 8) : 0u;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(wd_s + g * kWdStride + k0);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(wd_s + g * kWdStride + k0 + 8);
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
          "{%0, %1, %2, %3};"
          : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
          : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
    }
    if (row_ok) {
      float* rp = red2_s + (warp * kMaxRows + g) * kDown + t4 * 2;
      rp[0] = c0;
      rp[1] = c1;
    }
  }
  __syncthreads();
  if (tid < rows * kDown) {
    const uint32_t r = tid / kDown, o = tid % kDown;
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kWarps; ++w) s += red2_s[(w * kMaxRows + r) * kDown + o];
#pragma unroll
    for (uint32_t t = 0; t < kCluster; ++t)
      *cluster.map_shared_rank(part_s + (b * kMaxRows + r) * kDown + o, t) = s;
  }
  if (tid == 0) {
    p.ctr[cta] = epoch;
    epoch_s = epoch;
  }
  if (stamp) dbg[10] = clock64_();
  cluster.sync();  // part_s and xs_s complete in every CTA of the cluster (and epoch_s in this one)
  if (stamp) dbg[4] = clock64_();

  if (mode == 1) {
    PDLTriggerSecondary<true>();
    if (stamp) { dbg[6] = clock64_(); dbg[7] = globaltimer(); }
    return;
  }
  const uint32_t e = epoch_s;
  const uint32_t tag = e & 0xFFFFu;
  uint32_t* hop = p.hop + (e & 1u) * kMaxRows * kLow;
  if (tid < rows * 2) {  // CTA b reduces outputs 2b, 2b + 1 of the cluster's 8
    const uint32_t r = tid / 2, o = 2 * b + tid % 2;
    float acc = 0.0f;
#pragma unroll
    for (uint32_t bb = 0; bb < kCluster; ++bb) acc += part_s[(bb * kMaxRows + r) * kDown + o];
    const float scaled = acc * 0.25f;
    const bf16_t t = static_cast<bf16_t>(scaled * sigmoid_f32(scaled));
    const uint32_t bits = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&t));
    st_volatile_u32(hop + r * kLow + k * kDown + o, (tag << 16) | bits);
  }
  // next read's gate partials for row k (cluster k), off the hop's critical path: hc_combine_norm_gate's exact order
  if (k < rows && tid < kBT) {
    const uint32_t r = k;
    Storage xnv;
    reinterpret_cast<uint4*>(&xnv)[0] = reinterpret_cast<const uint4*>(xn_s + r * kWdStride + tid * 16)[0];
    reinterpret_cast<uint4*>(&xnv)[1] = reinterpret_cast<const uint4*>(xn_s + r * kWdStride + tid * 16)[1];
    float dots[kHc];
#pragma unroll
    for (uint32_t c = 0; c < kHc; ++c) {
      dots[c] = 0.0f;
      const Storage inj = reinterpret_cast<const Storage*>(inj_s + c * kHidden)[tid];
#pragma unroll
      for (uint32_t i = 0; i < 8; ++i) {
        const auto [nx, ny] = cast<fp32x2_t>(xnv[i]);
        const auto [wx, wy] = cast<fp32x2_t>(inj[i]);
        dots[c] += nx * wx + ny * wy;
      }
    }
#pragma unroll
    for (uint32_t pp = 0; pp < kParts; ++pp) {
      const uint32_t lo = pp * kPartT, hi = lo + kPartT;
      const uint32_t wlo = wib * 32, whi = wlo + 32;
      const bool any = wlo < hi && lo < whi;  // warp-uniform
#pragma unroll
      for (uint32_t c = 0; c < kHc; ++c) {
        float dd = 0.0f;
        if (any) dd = warp::reduce_sum(part == pp ? dots[c] : 0.0f);
        if (lane == 0) gate_sums[0][pp][c][wib] = dd;
      }
    }
    asm volatile("bar.sync 1, %0;" ::"n"(kBT) : "memory");
    if (tid == 0 || tid == kPartT) {
      const uint32_t pp = tid / kPartT;
      float sums[kHc];
#pragma unroll
      for (uint32_t c = 0; c < kHc; ++c) {
        sums[c] = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < kWpb; ++w) sums[c] += gate_sums[0][pp][c][w];
      }
      reinterpret_cast<fp32x4_t*>(p.partials_out)[r * kSplit + b * kParts + pp] = fp32x4_t{sums[0], sums[1], sums[2], sums[3]};
    }
  }
  // ---- hop: every CTA needs all rows x 320 t values ----
  const uint64_t t0 = globaltimer();
  for (uint32_t i4 = tid; i4 < rows * (kLow / 4); i4 += kThreads) {  // one 16 B poll per thread up to 8 rows
    uint4 w;
    while (true) {
      w = ld_volatile_v4(hop + i4 * 4);
      if (((w.x >> 16) == tag) & ((w.y >> 16) == tag) & ((w.z >> 16) == tag) & ((w.w >> 16) == tag)) break;
      if (globaltimer() - t0 > p.timeout_ns) __trap();
    }
    const uint32_t r = (i4 * 4) / kLow, kk = (i4 * 4) % kLow;
    *reinterpret_cast<uint2*>(ts_s + r * kTsStride + kk) =
        make_uint2((w.x & 0xFFFFu) | (w.y << 16), (w.z & 0xFFFFu) | (w.w << 16));
  }
  __syncthreads();
  if (stamp) dbg[5] = clock64_();
  PDLTriggerSecondary<true>();

  // ---- phase B: 64 up logits over K = 320 on mma.sync m16n8k16 (A = wu [q][k], B = t [r][k]), sigmoid, gated mean
  {
    const uint32_t warp = tid / 32, mt = warp % 4, kg = warp / 4, g = lane / 4, t4 = lane % 4;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
#pragma unroll
    for (uint32_t ks = 0; ks < 4; ++ks) {
      const uint32_t k0 = kg * 64 + ks * 16 + t4 * 2;
      const bf16_t* a_lo = wu_s + (mt * 16 + g) * kWuStride + k0;
      const bf16_t* a_hi = a_lo + 8 * kWuStride;
      const bf16_t* bp = ts_s + g * kTsStride + k0;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(a_lo);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(a_hi);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(a_lo + 8);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(a_hi + 8);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(bp);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(bp + 8);
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
          "{%0, %1, %2, %3};"
          : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    float* rp = red_s + (kg * kQ + mt * 16 + g) * kMaxRows + t4 * 2;  // C rows q, cols r
    rp[0] = c0;
    rp[1] = c1;
    rp[8 * kMaxRows] = c2;
    rp[8 * kMaxRows + 1] = c3;
  }
  __syncthreads();
  if (tid < kQ * kMaxRows) {
    const uint32_t q = tid / kMaxRows, r = tid % kMaxRows;
    if (r < rows) {
      float logit = 0.0f;
#pragma unroll
      for (uint32_t kg = 0; kg < kKg; ++kg) logit += red_s[(kg * kQ + q) * kMaxRows + r];
      sg_s[r * kQ + q] = sigmoid_f32(logit);
    }
  }
  __syncthreads();
  if (tid < rows * kJ) {
    const uint32_t r = tid / kJ, jl = tid % kJ;
    float gated = 0.0f;
#pragma unroll
    for (uint32_t g = 0; g < kHc; ++g) {
      const float xv = static_cast<float>(xs_s[(r * kHc + g) * kJ + jl]);
      gated = gated + sg_s[r * kQ + jl * kHc + g] * xv;
    }
    p.mixed[static_cast<int64_t>(r) * kHidden + cta * kJ + jl] = static_cast<bf16_t>(gated * 0.25f);
  }
  if (stamp) { dbg[6] = clock64_(); dbg[7] = globaltimer(); }
}

struct Llhc1Island {
  static void run(tvm::ffi::TensorView y, tvm::ffi::TensorView residual, tvm::ffi::TensorView partials,
                  tvm::ffi::TensorView norm_weight, tvm::ffi::TensorView inject, tvm::ffi::TensorView w_down,
                  tvm::ffi::TensorView w_up, tvm::ffi::TensorView combined, tvm::ffi::TensorView normalized,
                  tvm::ffi::TensorView partials_out, tvm::ffi::TensorView mixed, tvm::ffi::TensorView hop,
                  tvm::ffi::TensorView ctr, tvm::ffi::TensorView dbg, double eps, int64_t mode, int64_t timeout_ns) {
    using namespace host;
    using namespace hci;
    SymbolicSize m{"rows"};
    SymbolicDevice dev;
    dev.set_options<kDLCUDA>();
    TensorMatcher({m, kHidden}).with_strides({kHidden, 1}).with_dtype<bf16_t>().with_device(dev).verify(y).verify(mixed);
    TensorMatcher({m, kRow}).with_strides({kRow, 1}).with_dtype<bf16_t>().with_device(dev).verify(residual).verify(combined).verify(normalized);
    TensorMatcher({m, kSplit, kHc}).with_dtype<fp32_t>().with_device(dev).verify(partials).verify(partials_out);
    TensorMatcher({kRow}).with_dtype<bf16_t>().with_device(dev).verify(norm_weight);
    TensorMatcher({kHc, kRow}).with_strides({kRow, 1}).with_dtype<bf16_t>().with_device(dev).verify(inject);
    TensorMatcher({kLow, kRow}).with_strides({kRow, 1}).with_dtype<bf16_t>().with_device(dev).verify(w_down);
    TensorMatcher({kRow, kLow}).with_strides({kLow, 1}).with_dtype<bf16_t>().with_device(dev).verify(w_up);
    TensorMatcher({2 * kMaxRows * kLow}).with_dtype<uint32_t>().with_device(dev).verify(hop);
    TensorMatcher({kCtas}).with_dtype<uint32_t>().with_device(dev).verify(ctr);
    TensorMatcher({kCtas * kDbg}).with_dtype<int64_t>().with_device(dev).verify(dbg);
    const int64_t rows = m.unwrap();
    CHECK_HOST(rows > 0 && rows <= kMaxRows) << "hc island: rows " << rows;
    static bool attr = false;
    if (!attr) {
      RuntimeDeviceCheck(cudaFuncSetAttribute(hc_island_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
      attr = true;
    }
    HcIslandParams p{static_cast<const bf16_t*>(y.data_ptr()), static_cast<const bf16_t*>(residual.data_ptr()),
                     static_cast<const float*>(partials.data_ptr()), static_cast<const bf16_t*>(norm_weight.data_ptr()),
                     static_cast<const bf16_t*>(inject.data_ptr()), static_cast<const bf16_t*>(w_down.data_ptr()),
                     static_cast<const bf16_t*>(w_up.data_ptr()), static_cast<bf16_t*>(combined.data_ptr()),
                     static_cast<bf16_t*>(normalized.data_ptr()), static_cast<float*>(partials_out.data_ptr()),
                     static_cast<bf16_t*>(mixed.data_ptr()), static_cast<uint32_t*>(hop.data_ptr()),
                     static_cast<uint32_t*>(ctr.data_ptr()), static_cast<uint64_t*>(dbg.data_ptr()), static_cast<float>(eps), uint32_t(rows), uint32_t(mode),
                     uint64_t(timeout_ns)};
    LaunchKernel(dim3(kCtas), kThreads, dev.unwrap(), kSmem).enable_pdl(true)(hc_island_kernel, p);
  }
};

}  // namespace sglang
'''

TIMEOUT_NS = int(os.environ.get("LLHC1_TIMEOUT_NS", str(20_000_000_000)))
HC, HIDDEN, LOW, CTAS, MAX_ROWS = 4, 2560, 320, 160, 8


def _source_path():
    from sglang.kernels.jit.utils.compile.cache import cache_root

    data = SRC.encode()
    path = cache_root() / "inline-src" / f"llhc1_island-{hashlib.sha256(data).hexdigest()[:16]}.cuh"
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

        _MOD = load_jit("llhc1_island", cuda_files=[_source_path()], cuda_wrappers=[("run", "Llhc1Island::run")])
    return _MOD


class Island:
    """One device's island state: the hop buffer and the per-CTA launch counters (zeroed once)."""

    def __init__(self, device):
        self.hop = torch.zeros(2 * MAX_ROWS * LOW, dtype=torch.uint32, device=device)
        self.ctr = torch.zeros(CTAS, dtype=torch.uint32, device=device)
        self.dbg = torch.zeros(CTAS * 16, dtype=torch.int64, device=device)
        self.mod = module()

    def __call__(self, y, residual, partials, norm_weight, eps, inject, w_down, w_up, mode=0):
        rows = y.shape[0]
        combined = torch.empty_like(residual)
        normalized = torch.empty_like(residual)
        nxt = torch.empty((rows, 8, 4), device=y.device, dtype=torch.float32)
        mixed = torch.empty_like(y)
        self.mod.run(y, residual, partials, norm_weight, inject, w_down, w_up, combined, normalized, nxt, mixed,
                     self.hop, self.ctr, self.dbg, float(eps), int(mode), TIMEOUT_NS)
        return combined, normalized, nxt, mixed


_STATE = {}


def get(device):
    """The device's island (state zeroed and the JIT built outside graph capture); None if first asked while capturing."""
    key = device.index if device.index is not None else torch.cuda.current_device()
    island = _STATE.get(key)
    if island is None and not torch.cuda.is_current_stream_capturing():
        island = _STATE[key] = Island(device)
    return island
