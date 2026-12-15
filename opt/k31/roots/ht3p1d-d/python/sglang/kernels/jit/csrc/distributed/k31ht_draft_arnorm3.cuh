// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the SGLang project
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// K31HT_DRAFT_ARNORM v3 (dv2 DV2R332.13; candidate measured as ARTRACE2 kVar 11, gpool rhea 20261205-191340-dv2-artrace2-573b):
//   v2 + kVar bits 1 PF3 (phase 3 loads residual + weight before the gathered-x poll), 2 PF2 (phase 2 loads conv base + delta
//   before the partial poll), 8 ST (start ticket: thread 0 of each CTA takes atom.acq_rel.gpu.add on ctl[1] after its phase-1
//   pushes; the CTA that draws gridDim.x - 1 resets ctl[1] and flips ctl[0]; no exit fence / ticket). Served v3 = kVar 11.
//   Arithmetic, reduce order, conv, residual add and norm order are v2's (bitwise). kVar 0 = v2's kernel.
// K31HT_DRAFT_ARNORM v2 (dv2 DV2R129.16: v1 + kGate phase-3 gate, kSleep nanosleep backoff, P3 = rank rotation, info()).
// K31HT_DRAFT_ARNORM (default off; HT / E16 DFlash drafter, with K31HT_DRAFT_SITE_EPI): ONE kernel per draft-layer site replaces
//     stock all_reduce_2shot_push_kernel (custom_all_reduce.cuh)  ->  k31ht_draft_site_epi_kernel (k31ht_draft_ar_site.cuh)
// with the same arithmetic, so the normed rows and the updated residual are bit-identical to that chain.
// Design (DV2R129.15, lanes/dv2/kit/arnorm/DESIGN_ARNORM.md):
//   * two-shot over COLUMN owners: rank o owns column vectors [o C, (o + 1) C) of every row (C = 896 / W).
//   * phase 1 push: every rank Lamport-pushes its partial's foreign column chunks to their owners (the stock push: +0 -> -0
//     remap, st.relaxed.sys 16 B), no waits.
//   * phase 2 owner: per (request block, 32-vector slice) unit, thread (row i, vector jj) polls the W - 1 peer slots (the stock
//     poll), reduces with the stock reduce_vec (local raw partial at index rank) and remaps +0 -> -0 (the stock output); the
//     unit's y rows go to shared memory; then the conv (side 1) of each row uses y[t - 1] from shared memory (or +0 at block
//     position 0), rounded to bf16 (x), exactly as the epilogue; x is pushed to every rank's gather slot (self included) with
//     the sentinel word 0xFFFFFFFF (cvt.rn.bf16x2.f32 never yields it: a NaN converts to the canonical 0x7FFF), so x needs no
//     zero remap and stays bit-identical; each slot read is re-armed by its one reader.
//   * phase 3 norm: per row, the epilogue's 512-thread form (flashinfer thread k, slices c, c + 4) polls the gathered x, adds the
//     residual, writes it back, and normalizes with flashinfer's order (k31ht_draft_site_epi_kernel, same code).
//   * parity: one rank-local word ctl[0] (read after the PDL wait); the last CTA out (ticket ctl[1]) flips it.
// Every wait is on data some CTA of some rank stores before that CTA's first wait (phase 1), or in phase 2 after waits only on
// phase-1 data, so any grid that is co-resident completes; the grid is min(rows, 2 x SMs) at 2 CTAs / SM.
#include "custom_all_reduce.cuh"
#include "k31ht_draft_ar_site.cuh"

#include <type_traits>

namespace sglang {
namespace k31ht_arnorm3 {

using k31ht_arsite::kHidden;
using k31ht_arsite::kNormThreads;
using k31ht_arsite::kNormVecBlocks;
using k31ht_arsite::kRowVecs;
using k31ht_arsite::kTaps;
using k31ht_arsite::kGroups;

inline constexpr uint32_t kThreads = 512;    // 4 x 128: the epilogue v3 mapping for phase 3
inline constexpr uint32_t kSlice = 32;       // vectors a phase-2 unit holds per row
inline constexpr uint32_t kMaxQ = 8;         // rows per request block (K + 1 <= 8)
inline constexpr uint32_t kUnitThreads = kMaxQ * kSlice;  // 256: two units per CTA
inline constexpr uint32_t kSentinelX = 0xFFFFFFFFu;
inline constexpr uint32_t kSpinTrap = 1u << 28;  // fail closed: trap after this many polls of one slot (tens of seconds)
inline constexpr uint32_t kSpinFree = 2;        // v2 kSleep: polls before the first __nanosleep

// v2 kSleep: back off after kSpinFree polls (32 ns, then 128 ns from the 16th poll); kSleep = false compiles to nothing
template <bool kSleep>
SGL_DEVICE void poll_backoff(uint32_t spins) {
  if constexpr (kSleep) {
    if (spins >= kSpinFree) __nanosleep(spins < 16 ? 32u : 128u);
  }
}

template <uint32_t kW>
struct Params {
  const bf16_t* partial;  // [rows, H] this rank's projection output (unreduced)
  const bf16_t* delta;    // [rows, 2, 448] strides (d_row, d_tap, 1)
  const bf16_t* base;     // [2, H] conv base (side 1), tap stride b_tap
  bf16_t* residual;       // [rows, H] in place
  const bf16_t* weight;   // [H]
  bf16_t* out;            // [rows, H]
  uint32_t* ctl;          // [2] rank-local: parity, ticket
  uint8_t* ws[kW];        // symmetric workspaces (ws[rank] = local)
  int64_t d_row, d_tap, b_tap;
  uint32_t rows, q, rank, cap_rows;
  float eps;
};

// vector index of slot (parity, region, src/owner, row, j) inside one rank's workspace; region 0 = partial pushes (by source),
// region 1 = gathered x (by owner)
template <uint32_t kW>
SGL_DEVICE int64_t slot_vec(uint32_t par, uint32_t region, uint32_t who, uint32_t t, uint32_t j, uint32_t cap_rows) {
  constexpr uint32_t kC = kRowVecs / kW;
  return ((int64_t(par) * 2 + region) * kW + who) * int64_t(cap_rows) * kC + int64_t(t) * kC + j;
}

template <uint32_t kW, bool kUsePDL, int kPlant, bool kGate, bool kSleep, int kVar>
__global__ __launch_bounds__(kThreads, 2) void k31ht_draft_arnorm_kernel(const __grid_constant__ Params<kW> p) {
  using namespace device;
  using vec_t = AlignedVector<packed_t<bf16_t>, 4>;
  static_assert(sizeof(vec_t) == 16 && alignof(vec_t) == 16, "16 B push vector");
  using Lamport = distributed::LamportTrait<bf16_t, 8, /*kAtom=*/4>;
  static_assert(std::is_same_v<packed_t<bf16_t>, bf16x2_t>, "stock push vector must be 4 x bf16x2");
  constexpr uint32_t kC = kRowVecs / kW;
  static_assert(kRowVecs % kW == 0 && kC % kSlice == 0, "W must split 896 vectors into 32-vector slices (W = 2 or 4)");
  constexpr uint32_t kSlices = kC / kSlice;
  constexpr bool kPF3 = (kVar & 1) != 0, kPF2 = (kVar & 2) != 0, kST = (kVar & 8) != 0;
  static_assert((kVar & ~11) == 0, "v3 kVar bits: 1 PF3, 2 PF2, 8 ST");
  static_assert(kST || (kPlant != 4 && kPlant != 5), "plants 4 / 5 are ST plants");

  __shared__ uint32_t s_par;
  __shared__ uint4 ys[2][kMaxQ][kSlice];                       // 8 KB: one unit's reduced rows per half (raw 16 B words)
  __shared__ float sh[kNormVecBlocks * 8][kNormThreads];      // 28 KB: the epilogue's h layout
  __shared__ float red[kNormThreads / kWarpThreads];
  __shared__ float rstd_s;

  const uint32_t tid = threadIdx.x;
  const uint32_t rank = p.rank, rows = p.rows, q = p.q, cap = p.cap_rows;

  PDLWaitPrimary<kUsePDL>();
  if (tid == 0) s_par = *reinterpret_cast<volatile uint32_t*>(p.ctl) & 1u;
  __syncthreads();
  const uint32_t par = s_par;
  uint8_t* const local = p.ws[rank];

  // ---- phase 1: push my partial's foreign chunks to their owners (the stock reduce-scatter push)
  {
    const uint32_t per_row = (kW - 1) * kC;
    const uint32_t total = rows * per_row;
    for (uint32_t f = blockIdx.x * kThreads + tid; f < total; f += gridDim.x * kThreads) {
      const uint32_t t = f / per_row, rem = f % per_row;
      const uint32_t dst = (rank + 1 + rem / kC) % kW, j = rem % kC;
      vec_t v;
      v.load(p.partial, int64_t(t) * kRowVecs + dst * kC + j);
      Lamport::clear_pos_zero(v.data());
      ptx::st_relaxed_16B(v, p.ws[dst], slot_vec<kW>(par, 0, rank, t, j, cap));
    }
  }
  // ---- ST (v3): the parity ticket at the start. Every CTA read ctl[0] (above) before its acq_rel RMW on ctl[1]; the CTA whose RMW
  // returns gridDim.x - 1 acquires every earlier RMW of this grid through the RMW chain (release sequence), so every ctl[0] read of
  // this call happens before its flip and cannot see it. The next call reads ctl after its PDL wait (grid completion), as in v2.
  // The flip touches no slot: par was read once above. (Review brief lanes/dv2/REVIEW_BRIEF_ARNORM3_ST.md.)
  if constexpr (kST) {
    if (tid == 0) {
      uint32_t old;
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p.ctl + 1) : "memory");
      if (old == gridDim.x - (kPlant == 4 ? 0u : 1u)) {  // PLANT P4: compare off by one (never true: no flip, ticket left at grid)
        if constexpr (kPlant != 5) {                     // PLANT P5: no ticket reset (ctl[1] left at grid)
          asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p.ctl + 1), "r"(0u) : "memory");
        }
        asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p.ctl), "r"(par ^ 1u) : "memory");
      }
    }
  }

  // ---- phase 2: owner reduce + conv of my column chunk, x pushed to every rank's gather slot
  {
    const uint32_t half = tid / kUnitThreads;               // 0 / 1
    const uint32_t i = (tid % kUnitThreads) / kSlice;       // row within the request block
    const uint32_t jj = tid % kSlice;
    const uint32_t units = (rows / q) * kSlices;
    vec_t pos_zero_vec;
    Lamport::fill_pos_zero(pos_zero_vec.data());
    for (uint32_t u0 = blockIdx.x * 2; u0 < units; u0 += gridDim.x * 2) {
      const uint32_t u = u0 + half;
      const bool active = u < units && i < q;
      const uint32_t b = u / kSlices, s = u % kSlices;
      const uint32_t t = b * q + i, j = s * kSlice + jj;
      const uint32_t cv = rank * kC + j;
      vec_t pf_b0, pf_b1;
      float pf_d0 = 0.0f, pf_d1 = 0.0f;
      if (active) {
        vec_t vec[kW];
        vec_t local_vec;
        local_vec.load(p.partial, int64_t(t) * kRowVecs + cv);
        if constexpr (kPF2) {
          pf_b0.load(p.base, cv);
          pf_b1.load(p.base + p.b_tap, cv);
          const bf16_t* pdl_ = p.delta + int64_t(t) * p.d_row;
          pf_d0 = k31ht_arsite::bf1(pdl_[cv / 2]);
          pf_d1 = k31ht_arsite::bf1(pdl_[p.d_tap + cv / 2]);
        }
        uint32_t spins = 0;
        do {
          bool has_zero = false;
#pragma unroll
          for (uint32_t r = 0; r < kW; ++r) {
            if (r != rank) ptx::ld_relaxed_16B(vec[r], local, slot_vec<kW>(par, 0, r, t, j, cap));
          }
#pragma unroll
          for (uint32_t r = 0; r < kW; ++r) {
            has_zero |= ((r != rank) & Lamport::has_pos_zero(vec[r].data()));
          }
          if (!has_zero) break;
          if (++spins == kSpinTrap) __trap();
          poll_backoff<kSleep>(spins);
        } while (true);
#pragma unroll
        for (uint32_t r = 0; r < kW; ++r) {
          if (r == rank) vec[r] = local_vec;
        }
        if constexpr (kPlant == 3) {  // PLANT P3 (v2): reduce in rank order rotated by one (vec'[r] = vec[(r + 1) % W])
          const vec_t first = vec[0];
#pragma unroll
          for (uint32_t r = 0; r + 1 < kW; ++r) vec[r] = vec[r + 1];
          vec[kW - 1] = first;
        }
        auto y = reduce_vec(vec);
        Lamport::clear_pos_zero(y.data());  // the stock output remap: every rank holds identical bits
        ys[half][i][jj] = *reinterpret_cast<const uint4*>(&y);
#pragma unroll
        for (uint32_t r = 0; r < kW; ++r) {
          if (r != rank) ptx::st_global_16B(pos_zero_vec, local, slot_vec<kW>(par, 0, r, t, j, cap));
        }
      }
      asm volatile("bar.sync %0, %1;" ::"r"(1 + half), "r"(kUnitThreads) : "memory");
      if (active) {
        vec_t yv;
        *reinterpret_cast<uint4*>(&yv) = ys[half][i][jj];
        vec_t pv;
        const bool has_prev = kPlant == 1 ? true : i >= 1;  // PLANT P1: wrap to the block's last row at position 0
        if (has_prev) {
          *reinterpret_cast<uint4*>(&pv) = ys[half][kPlant == 1 ? (i + q - 1) % q : i - 1][jj];
        } else {
#pragma unroll
          for (int e = 0; e < 4; ++e) reinterpret_cast<uint32_t*>(pv.data())[e] = 0u;  // +0.0 (the masked Triton load)
        }
        vec_t bv0, bv1;
        float d0, d1;
        if constexpr (kPF2) {
          bv0 = pf_b0;
          bv1 = pf_b1;
          d0 = pf_d0;
          d1 = pf_d1;
        } else {
          bv0.load(p.base, cv);
          bv1.load(p.base + p.b_tap, cv);
          const bf16_t* dl = p.delta + int64_t(t) * p.d_row;
          d0 = k31ht_arsite::bf1(dl[cv / 2]);
          d1 = k31ht_arsite::bf1(dl[p.d_tap + cv / 2]);
        }
        vec_t x;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const auto [ya, yb] = cast<fp32x2_t>(yv[e]);
          const auto [pa, pb] = cast<fp32x2_t>(pv[e]);
          const auto [ba0, bb0] = cast<fp32x2_t>(bv0[e]);
          const auto [ba1, bb1] = cast<fp32x2_t>(bv1[e]);
          const float oa = k31ht_arsite::conv_pair(__fadd_rn(ba0, d0), ya, __fadd_rn(ba1, d1), pa);
          const float ob = k31ht_arsite::conv_pair(__fadd_rn(bb0, d0), yb, __fadd_rn(bb1, d1), pb);
          x[e] = cast<bf16x2_t>(fp32x2_t{oa, ob});  // the conv output tensor is bf16
          // fail closed if the sentinel word ever came out of the conversion (it should not: NaN converts to 0x7FFF)
          if (reinterpret_cast<const uint32_t*>(x.data())[e] == kSentinelX) __trap();
        }
#pragma unroll
        for (uint32_t r = 0; r < kW; ++r) {
          ptx::st_relaxed_16B(x, p.ws[r], slot_vec<kW>(par, 1, rank, t, j, cap));
        }
      }
      asm volatile("bar.sync %0, %1;" ::"r"(1 + half), "r"(kUnitThreads) : "memory");  // ys reuse
    }
  }

  // ---- phase 3: per row, poll the gathered x, add the residual, RMSNorm (k31ht_draft_site_epi_kernel v3 arithmetic)
  {
    const uint32_t k = tid % kNormThreads, c = tid / kNormThreads;
    constexpr uint32_t kSl = kThreads / kNormThreads;  // 4
    vec_t sentinel_vec;
#pragma unroll
    for (int e = 0; e < 4; ++e) reinterpret_cast<uint32_t*>(sentinel_vec.data())[e] = kSentinelX;
    for (uint32_t t = blockIdx.x; t < rows; t += gridDim.x) {
      if constexpr (kGate) {
        // v2 gate: lanes 0 .. W x 7 - 1 of warp 0 each wait for the last vector of one (owner, 32-vector slice) of row t, i.e. one
        // word set from every producing unit half; the other warps wait at the barrier instead of polling. A performance hint only:
        // every thread below still polls its own words (the per-word Lamport check is what orders its payload), so correctness
        // does not rest on the gate. The gate only reads (the per-word reader re-arms, after this barrier).
        if (tid < kW * kSlices) {
          const uint32_t o = tid / kSlices, sl = tid % kSlices;
          const int64_t gsv = slot_vec<kW>(par, 1, o, t, sl * kSlice + (kSlice - 1), cap);
          vec_t gv;
          uint32_t spins = 0;
          while (true) {
            ptx::ld_relaxed_16B(gv, local, gsv);
            const uint32_t* w = reinterpret_cast<const uint32_t*>(gv.data());
            if (w[0] != kSentinelX && w[1] != kSentinelX && w[2] != kSentinelX && w[3] != kSentinelX) break;
            if (++spins == kSpinTrap) __trap();
            poll_backoff<kSleep>(spins);
          }
        }
        __syncthreads();
      }
      float h[2][8];
      vec_t pf_w[2];
#pragma unroll
      for (uint32_t s = 0; s < 2; ++s) {
        const uint32_t bb = c + kSl * s;
        if (bb < kNormVecBlocks) {
          const uint32_t cv = k + kNormThreads * bb;
          const uint32_t o = cv / kC, j = cv % kC;
          const int64_t sv = slot_vec<kW>(par, 1, o, t, j, cap);
          vec_t xv;
          vec_t res;
          if constexpr (kPF3) {
            res.load(p.residual, int64_t(t) * kRowVecs + cv);
            pf_w[s].load(p.weight, k + kNormThreads * bb);
          }
          uint32_t spins = 0;
          while (true) {
            ptx::ld_relaxed_16B(xv, local, sv);
            const uint32_t* w = reinterpret_cast<const uint32_t*>(xv.data());
            if (w[0] != kSentinelX && w[1] != kSentinelX && w[2] != kSentinelX && w[3] != kSentinelX) break;
            if (++spins == kSpinTrap) __trap();
            poll_backoff<kSleep>(spins);
          }
          if constexpr (kPlant != 2) ptx::st_global_16B(sentinel_vec, local, sv);  // PLANT P2: no re-arm
          if constexpr (!kPF3) res.load(p.residual, int64_t(t) * kRowVecs + cv);
          vec_t hb;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const auto [xa, xb] = cast<fp32x2_t>(xv[e]);
            const auto [ra, rb] = cast<fp32x2_t>(res[e]);
            h[s][2 * e] = __fadd_rn(xa, ra);
            h[s][2 * e + 1] = __fadd_rn(xb, rb);
            hb[e] = cast<bf16x2_t>(fp32x2_t{h[s][2 * e], h[s][2 * e + 1]});
          }
          hb.store(p.residual, int64_t(t) * kRowVecs + cv);
#pragma unroll
          for (int v = 0; v < 8; ++v) sh[bb * 8 + v][k] = h[s][v];
        }
      }
      __syncthreads();
      if (c == 0) {  // warps 0-3: flashinfer thread k, its warp = k / 32
        const uint32_t lane = k % kWarpThreads, warp = k / kWarpThreads;
        float acc = 0.0f;
#pragma unroll
        for (uint32_t jx = 0; jx < kNormVecBlocks * 8; ++jx) acc = __fmaf_rn(sh[jx][k], sh[jx][k], acc);
#pragma unroll
        for (uint32_t off = 1; off < kWarpThreads; off <<= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
        if (lane == 0) red[warp] = acc;
        asm volatile("bar.sync 3, %0;" ::"r"(kNormThreads) : "memory");
        if (warp == 0) {
          float tot = lane < kNormThreads / kWarpThreads ? red[lane] : 0.0f;
#pragma unroll
          for (uint32_t off = 1; off < kWarpThreads; off <<= 1) tot = __fadd_rn(tot, __shfl_xor_sync(0xffffffffu, tot, off));
          if (lane == 0) rstd_s = k31ht_arsite::rsqrt_approx_ftz(__fadd_rn(__fdiv_rn(tot, float(kHidden)), p.eps));
        }
      }
      __syncthreads();
      const float rstd = rstd_s;
#pragma unroll
      for (uint32_t s = 0; s < 2; ++s) {
        const uint32_t bb = c + kSl * s;
        if (bb < kNormVecBlocks) {
          vec_t o, wv;
          if constexpr (kPF3) {
            wv = pf_w[s];
          } else {
            wv.load(p.weight, k + kNormThreads * bb);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const auto [wa, wb] = cast<fp32x2_t>(wv[e]);
            const float oa = __fmul_rn(__fmul_rn(h[s][2 * e], rstd), __fadd_rn(wa, 0.0f));
            const float ob = __fmul_rn(__fmul_rn(h[s][2 * e + 1], rstd), __fadd_rn(wb, 0.0f));
            o[e] = cast<bf16x2_t>(fp32x2_t{oa, ob});
          }
          o.store(p.out, int64_t(t) * kRowVecs + k + kNormThreads * bb);
        }
      }
    }
  }

  // ---- parity: the last CTA out flips ctl[0] (classic threadfence + ticket); the next call reads it after its PDL wait
  if constexpr (!kST) {
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    const uint32_t old = atomicAdd(p.ctl + 1, 1u);
    if (old == gridDim.x - 1) {
      __threadfence();
      reinterpret_cast<volatile uint32_t*>(p.ctl)[1] = 0u;
      reinterpret_cast<volatile uint32_t*>(p.ctl)[0] = par ^ 1u;
    }
  }
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <uint32_t kW, bool kUsePDL, int kPlant, bool kGate, bool kSleep, int kVar>
struct DraftArNorm {
  using Tensor = tvm::ffi::Tensor;

  static void
  run(const Tensor partial,
      const Tensor delta,
      const Tensor base,
      const Tensor residual,
      const Tensor weight,
      const Tensor out,
      const Tensor ctl,
      const Tensor ws_ptrs,  // int64 [kW] on the host: the symmetric workspace bases, local rank's at [rank]
      const int64_t rank,
      const int64_t cap_rows,
      const double eps,
      const int64_t block_size,
      const int64_t grid_cap) {
    using namespace host;
    auto N = SymbolicSize{"rows"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({N, kHidden}).with_strides({kHidden, 1}).with_dtype<bf16_t>().with_device(dev).verify(partial);
    TensorMatcher({N, kHidden}).with_strides({kHidden, 1}).with_dtype<bf16_t>().with_device(dev).verify(residual);
    TensorMatcher({N, kHidden}).with_strides({kHidden, 1}).with_dtype<bf16_t>().with_device(dev).verify(out);
    TensorMatcher({N, kTaps, kGroups}).with_strides({-1, -1, 1}).with_dtype<bf16_t>().with_device(dev).verify(delta);
    TensorMatcher({kTaps, kHidden}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(dev).verify(base);
    TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(dev).verify(weight);
    TensorMatcher({2}).with_dtype<int32_t>().with_device(dev).verify(ctl);
    const auto rows = static_cast<uint32_t>(N.unwrap());
    CHECK_HOST(rows > 0 && block_size >= 1 && block_size <= int64_t(kMaxQ)) << "block_size " << block_size;
    CHECK_HOST(rows % uint32_t(block_size) == 0) << rows << " rows not a multiple of block " << block_size;
    CHECK_HOST(int64_t(rows) <= cap_rows) << rows << " rows over the plane's " << cap_rows;
    CHECK_HOST(rank >= 0 && rank < int64_t(kW));
    CHECK_HOST(base.stride(0) % 8 == 0) << "base tap stride must keep 16 B alignment";
    CHECK_HOST(ws_ptrs.numel() == int64_t(kW) && ws_ptrs.device().device_type == kDLCPU && is_type<int64_t>(ws_ptrs.dtype()));
    Params<kW> prm{};
    prm.partial = static_cast<const bf16_t*>(partial.data_ptr());
    prm.delta = static_cast<const bf16_t*>(delta.data_ptr());
    prm.base = static_cast<const bf16_t*>(base.data_ptr());
    prm.residual = static_cast<bf16_t*>(residual.data_ptr());
    prm.weight = static_cast<const bf16_t*>(weight.data_ptr());
    prm.out = static_cast<bf16_t*>(out.data_ptr());
    prm.ctl = static_cast<uint32_t*>(ctl.data_ptr());
    const auto* wp = static_cast<const int64_t*>(ws_ptrs.data_ptr());
    for (uint32_t r = 0; r < kW; ++r) {
      CHECK_HOST(wp[r] != 0 && wp[r] % 16 == 0);
      prm.ws[r] = reinterpret_cast<uint8_t*>(wp[r]);
    }
    prm.d_row = delta.stride(0);
    prm.d_tap = delta.stride(1);
    prm.b_tap = base.stride(0);
    prm.rows = rows;
    prm.q = static_cast<uint32_t>(block_size);
    prm.rank = static_cast<uint32_t>(rank);
    prm.cap_rows = static_cast<uint32_t>(cap_rows);
    prm.eps = static_cast<float>(eps);
    static const uint32_t kSm = [] {
      int d = 0;
      CHECK_CUDA(cudaGetDevice(&d));
      return static_cast<uint32_t>(host::runtime::get_sm_count(d));
    }();
    const uint32_t cap_grid = grid_cap > 0 ? static_cast<uint32_t>(grid_cap) : 2 * kSm;
    const uint32_t grid = rows < cap_grid ? rows : cap_grid;
    const auto stream = LaunchKernel::resolve_device(partial.device());
    LaunchKernel(grid, kThreads, stream).enable_pdl(kUsePDL)(k31ht_draft_arnorm_kernel<kW, kUsePDL, kPlant, kGate, kSleep, kVar>, prm);
  }

  // v2: resource use of this instantiation into a CPU int64 [4]: registers a thread, local (spill) bytes a thread, static shared
  // bytes a CTA, resident CTAs a SM at kThreads (cudaOccupancyMaxActiveBlocksPerMultiprocessor)
  static void info(const Tensor out) {
    using namespace host;
    CHECK_HOST(out.numel() == 4 && out.device().device_type == kDLCPU && is_type<int64_t>(out.dtype()));
    const auto kern = k31ht_draft_arnorm_kernel<kW, kUsePDL, kPlant, kGate, kSleep, kVar>;
    cudaFuncAttributes a{};
    CHECK_CUDA(cudaFuncGetAttributes(&a, kern));
    int nb = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, int(kThreads), 0));
    auto* o = static_cast<int64_t*>(out.data_ptr());
    o[0] = a.numRegs;
    o[1] = int64_t(a.localSizeBytes);
    o[2] = int64_t(a.sharedSizeBytes);
    o[3] = nb;
  }
};

}  // namespace k31ht_arnorm3
}  // namespace sglang
