"""DSpark verify and sampling on each rank's vocabulary shard (temperature, top-p,
grammar bitmask, chain accept, residual / bonus / simulated-bonus draws).

The target and draft distributions and FlashInfer's AIR top-p threshold are rebuilt
from per-rank partials: row max and sum, AIR's deterministic radix histograms
(integer mantissa sums, exactly additive over ranks) and the kept mass. Draws use
an exponential race (argmax r_i / E_i), whose maximum over ranks is the global one.
"""

from __future__ import annotations

import os
from typing import Callable, Optional

import torch

_NSPLIT = 16  # column blocks per row on a 65,536-column shard (4,096 columns each)
_HIST_BLOCKS = 4  # histogram blocks per row: fewer 2,048-bucket init / flush passes
_NBUCKETS = 2048

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_bf16.h>
#include <cuda/atomic>
#include <cstdint>

namespace cg = cooperative_groups;

constexpr int NB = 2048;
constexpr int BITS_PER_PASS = 11;
constexpr int SPLIT_THREADS = 512;
#define NEG_INF (-INFINITY)

__device__ __forceinline__ int calc_start_bit(int pass) {
  int s = 32 - (pass + 1) * BITS_PER_PASS;
  return s < 0 ? 0 : s;
}
__device__ __forceinline__ uint32_t calc_mask(int pass) {
  int nbits = calc_start_bit(pass - 1) - calc_start_bit(pass);
  return (1u << nbits) - 1u;
}
// cub TwiddleIn / TwiddleOut for float with selectMin = false (AIR's descending order)
__device__ __forceinline__ uint32_t twiddle_in(float v) {
  uint32_t b = __float_as_uint(v);
  b = (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
  return ~b;
}
__device__ __forceinline__ float twiddle_out(uint32_t b) {
  b = ~b;
  b = (b & 0x80000000u) ? (b ^ 0x80000000u) : ~b;
  return __uint_as_float(b);
}
// FlashInfer air_top_p.cuh calcExponent / calcFloatValue, verbatim
__device__ __forceinline__ uint32_t calc_exponent(float value) {
  return __float_as_uint(value) & ~((1u << 23) - 1);
}
__device__ __forceinline__ float calc_float_value(uint32_t count, uint32_t exponent, uint64_t bitSum) {
  constexpr uint32_t numTotalBits = 64;
  constexpr uint32_t numMantissa = 23;
  uint64_t extraInMantissa = (bitSum >> numMantissa);
  extraInMantissa = (exponent == 0) ? extraInMantissa : extraInMantissa + count;
  uint32_t numExtra = numTotalBits - __clzll(extraInMantissa);
  int numNorm = (exponent == 0) ? 0 : -1;
  exponent = exponent + ((numExtra + numNorm) << numMantissa);
  uint32_t mantissa;
  if (extraInMantissa != 0) {
    int numMove = numMantissa - (numExtra - 1);
    uint32_t mask = (1u << (numExtra - 1)) - 1;
    extraInMantissa = extraInMantissa & mask;
    if (numMove > 0) {
      extraInMantissa = extraInMantissa << numMove;
      mask = (1u << numMantissa) - 1;
      mantissa = ((bitSum & mask) >> (numExtra - 1)) | extraInMantissa;
    } else {
      mantissa = extraInMantissa >> (-1 * numMove);
    }
  } else {
    mantissa = bitSum;
  }
  uint32_t bitFloat = exponent | mantissa;
  return __uint_as_float(bitFloat);
}

// The one place a target probability is computed: every kernel must agree bit for bit.
__device__ __forceinline__ float target_prob(float x, float inv_t, float m, float inv_s) {
  return expf(x * inv_t - m) * inv_s;
}
__device__ __forceinline__ float draft_prob(float y, float inv_t, float m, float inv_s) {
  return expf(y * inv_t - m) * inv_s;
}
__device__ __forceinline__ void online_add(float& m, float& s, float z0, float z1, float z2, float z3) {
  float lm = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
  if (lm == NEG_INF) return;
  if (lm > m) { s = (m == NEG_INF) ? 0.f : s * expf(m - lm); m = lm; }
  s += expf(z0 - m) + expf(z1 - m) + expf(z2 - m) + expf(z3 - m);
}

__device__ __forceinline__ void philox(uint32_t c[4], uint32_t k0, uint32_t k1) {
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    uint32_t hi_b = __umulhi(c[2], 0xCD9E8D57u), lo_b = c[2] * 0xCD9E8D57u;
    uint32_t hi_a = __umulhi(c[0], 0xD2511F53u), lo_a = c[0] * 0xD2511F53u;
    uint32_t n0 = hi_b ^ c[1] ^ k0, n1 = lo_b, n2 = hi_a ^ c[3] ^ k1, n3 = lo_a;
    c[0] = n0; c[1] = n1; c[2] = n2; c[3] = n3;
    k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
  }
}
__device__ __forceinline__ float philox_uniform(uint32_t k0, uint32_t k1, uint32_t a, uint32_t b, uint32_t c, int word) {
  uint32_t ctr[4] = {a, b, c, 0u};
  philox(ctr, k0, k1);
  return ((float)ctr[word] + 0.5f) * 2.3283064365386963e-10f;
}

// ---- stats: grammar mask in place, per-split row max and sum of exp ----
__global__ void stats_kernel(float* __restrict__ X, int64_t ldx, const int32_t* __restrict__ mask, int64_t ldm,
                             int64_t mask_word0,
                             const __nv_bfloat16* __restrict__ Y, int64_t ldy_b, int64_t ldy_j,
                             const float* __restrict__ T, const float* __restrict__ Td,
                             int rt, int rows_per_req, int gamma, int64_t start, int width,
                             float* __restrict__ part) {
  const int split = blockIdx.x, row = blockIdx.y, nsplit = gridDim.x;
  const int span = width / nsplit;
  const int c0 = split * span;
  float m = NEG_INF, s = 0.f;
  __shared__ float red_m[32], red_s[32];
  if (row < rt) {
    float* x = X + (int64_t)row * ldx;
    const float it = 1.f / T[row / rows_per_req];
    const int32_t* w = mask ? mask + (int64_t)row * ldm + mask_word0 : nullptr;
    for (int c00 = c0 + 4 * threadIdx.x; c00 < c0 + span; c00 += 16 * blockDim.x) {
      float4 v[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) v[u] = *reinterpret_cast<float4*>(x + c00 + u * 4 * blockDim.x);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c = c00 + u * 4 * blockDim.x;
        if (w) {
          const uint32_t bits = ((uint32_t)w[c >> 5] >> (c & 31)) & 0xFu;
          if (bits != 0xFu) {
            if (!(bits & 1u)) v[u].x = NEG_INF;
            if (!(bits & 2u)) v[u].y = NEG_INF;
            if (!(bits & 4u)) v[u].z = NEG_INF;
            if (!(bits & 8u)) v[u].w = NEG_INF;
            *reinterpret_cast<float4*>(x + c) = v[u];
          }
        }
        online_add(m, s, v[u].x * it, v[u].y * it, v[u].z * it, v[u].w * it);
      }
    }
  } else {
    const int d = row - rt, b = d / gamma, j = d % gamma;
    const __nv_bfloat16* y = Y + b * ldy_b + j * ldy_j + start;
    const float it = 1.f / Td[b];
    for (int c00 = c0 + 8 * threadIdx.x; c00 < c0 + span; c00 += 16 * blockDim.x) {
      uint4 r[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) r[u] = *reinterpret_cast<const uint4*>(y + c00 + u * 8 * blockDim.x);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&r[u]);
        float2 a0 = __bfloat1622float2(y2[0]), a1 = __bfloat1622float2(y2[1]);
        float2 a2 = __bfloat1622float2(y2[2]), a3 = __bfloat1622float2(y2[3]);
        online_add(m, s, a0.x * it, a0.y * it, a1.x * it, a1.y * it);
        online_add(m, s, a2.x * it, a2.y * it, a3.x * it, a3.y * it);
      }
    }
  }
  // fixed-order block merge (warp shuffles, then warp 0)
  for (int o = 16; o > 0; o >>= 1) {
    float m2 = __shfl_down_sync(0xffffffff, m, o), s2 = __shfl_down_sync(0xffffffff, s, o);
    float mm = fmaxf(m, m2);
    s = (m == NEG_INF ? 0.f : s * expf(m - mm)) + (m2 == NEG_INF ? 0.f : s2 * expf(m2 - mm));
    m = mm;
  }
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  if (lane == 0) { red_m[wid] = m; red_s[wid] = s; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float M = NEG_INF, S = 0.f;
    for (int i = 0; i < nw; ++i) {
      float mi = red_m[i], si = red_s[i];
      if (mi == NEG_INF) continue;
      float mm = fmaxf(M, mi);
      S = (M == NEG_INF ? 0.f : S * expf(M - mm)) + si * expf(mi - mm);
      M = mm;
    }
    part[((int64_t)row * nsplit + split) * 2] = M;
    part[((int64_t)row * nsplit + split) * 2 + 1] = S;
  }
}

// all ranks' partials [world][rows][nsplit][2] -> stats [rows][2]; same order on every rank
__global__ void merge_stats_kernel(const float* __restrict__ gathered, int rows, int nsplit, int world,
                                   int64_t rank_stride, float* __restrict__ stats) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  float M = NEG_INF, S = 0.f;
  for (int r = 0; r < world; ++r)
    for (int k = 0; k < nsplit; ++k) {
      const float* p = gathered + r * rank_stride + ((int64_t)row * nsplit + k) * 2;
      float mi = p[0], si = p[1];
      if (mi == NEG_INF) continue;
      float mm = fmaxf(M, mi);
      S = (M == NEG_INF ? 0.f : S * expf(M - mm)) + si * expf(mi - mm);
      M = mm;
    }
  stats[row * 2] = M;
  stats[row * 2 + 1] = S;
}

// ---- AIR deterministic radix histogram of this rank's columns, one pass ----
__global__ void hist_kernel(const float* __restrict__ X, int64_t ldx, const float* __restrict__ T,
                            const float* __restrict__ stats, const uint32_t* __restrict__ kth,
                            int rows_per_req, int width, int pass,
                            unsigned long long* __restrict__ hist) {
  __shared__ uint32_t hi[NB], lo[NB], cnt[NB];
  for (int i = threadIdx.x; i < NB; i += blockDim.x) { hi[i] = 0; lo[i] = 0; cnt[i] = 0; }
  __syncthreads();
  const int row = blockIdx.y, nblk = gridDim.x, span = width / nblk, c0 = blockIdx.x * span;
  const float* x = X + (int64_t)row * ldx;
  const float it = 1.f / T[row / rows_per_req], m = stats[row * 2], is = 1.f / stats[row * 2 + 1];
  const int sb = calc_start_bit(pass);
  const uint32_t msk = calc_mask(pass);
  const int psb = calc_start_bit(pass - 1);
  const uint32_t prefix = pass ? kth[row] : 0u;
  for (int c00 = c0 + 4 * threadIdx.x; c00 < c0 + span; c00 += 16 * blockDim.x) {
    float vv[16];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const float4 v = *reinterpret_cast<const float4*>(x + c00 + u * 4 * blockDim.x);
      vv[4 * u] = v.x; vv[4 * u + 1] = v.y; vv[4 * u + 2] = v.z; vv[4 * u + 3] = v.w;
    }
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      float p = target_prob(vv[k], it, m, is);
      uint32_t tw = twiddle_in(p);
      if (pass && ((tw >> psb) << psb) != prefix) continue;
      int bk = (tw >> sb) & msk;
      uint32_t mant = __float_as_uint(p) & ((1u << 23) - 1);
      atomicAdd(hi + bk, mant >> 12);
      atomicAdd(lo + bk, mant & 0xFFFu);
      atomicAdd(cnt + bk, 1u);
    }
  }
  __syncthreads();
  unsigned long long* h = hist + (int64_t)row * NB;
  for (int i = threadIdx.x; i < NB; i += blockDim.x)
    if (cnt[i]) atomicAdd(h + i, ((unsigned long long)cnt[i] << 42) + ((unsigned long long)hi[i] << 12) + lo[i]);
}

// AIR's last-block bucket choice on the summed histogram (air_top_p.cuh, deterministic branch)
__global__ void select_kernel(const unsigned long long* __restrict__ hist, const float* __restrict__ top_p,
                              int rows_per_req, int pass, uint32_t* __restrict__ kth,
                              float* __restrict__ cur_sum, float* __restrict__ thr, float* __restrict__ kmass) {
  constexpr int WARP_SIZE = 32, WARP_COUNT = NB / WARP_SIZE;
  const int row = blockIdx.x;
  const unsigned long long* h = hist + (int64_t)row * NB;
  __shared__ float hv[NB];
  __shared__ uint32_t hc[NB];
  __shared__ float warpSum[WARP_COUNT];
  __shared__ cuda::atomic<float, cuda::thread_scope_block> blockSum;
  const uint32_t prefix = pass ? kth[row] : 0u;
  const int sb = calc_start_bit(pass);
  for (int i = threadIdx.x; i < NB; i += blockDim.x) {
    unsigned long long v = h[i];
    uint32_t count = (uint32_t)(v >> 42);
    uint64_t value = v & ((1ull << 42) - 1);
    hc[i] = count;
    if (count != 0) {
      uint32_t bv = pass == 0 ? ((uint32_t)i << sb) : prefix;
      hv[i] = calc_float_value(count, calc_exponent(twiddle_out(bv)), value);
    } else {
      hv[i] = 0.0f;
    }
  }
  __syncthreads();
  cg::thread_block block = cg::this_thread_block();
  cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
  for (int i = threadIdx.x; i < NB; i += blockDim.x)
    cg::reduce_store_async(warp, warpSum + i / WARP_SIZE, hv[i], cg::plus<float>{});
  __syncthreads();
  if (threadIdx.x < WARP_SIZE) {
    cg::reduce_store_async(warp, blockSum, warpSum[threadIdx.x], cg::plus<float>{});
    cg::reduce_update_async(warp, blockSum, warpSum[threadIdx.x + WARP_SIZE], cg::plus<float>{});
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float currentSum = pass == 0 ? blockSum * top_p[row / rows_per_req] : cur_sum[row];
    float prev = 0;
    int targetStep = 0;
    for (int i = 0; i < WARP_COUNT; i++) {
      if (warpSum[i]) {
        targetStep = i;
        if ((prev + warpSum[i]) >= currentSum) break;
        prev += warpSum[i];
      }
    }
    int targetIdx = 0;
    bool hit = false;
    for (int i = targetStep * WARP_SIZE; i < NB; i++) {
      if (hc[i]) {
        targetIdx = i;
        if ((prev + hv[i]) >= currentSum) { hit = true; break; }
        prev += hv[i];
      }
    }
    cur_sum[row] = currentSum - prev;
    // mass of the buckets above the chosen one, plus the threshold's own bucket in the last pass
    float above = hit ? prev : prev - hv[targetIdx];
    float km = (pass == 0 ? 0.f : kmass[row]) + above;
    kmass[row] = pass == 2 ? km + hv[targetIdx] : km;
    uint32_t bits = prefix | ((uint32_t)targetIdx << sb);
    kth[row] = bits;
    if (pass == 2) thr[row] = twiddle_out(bits);
  }
}

// ---- the drafted token's kept p and q, on the rank that owns its column (else -1) ----
__global__ void extract_kernel(const float* __restrict__ X, int64_t ldx, const __nv_bfloat16* __restrict__ Y,
                               int64_t ldy_b, int64_t ldy_j, const float* __restrict__ T, const float* __restrict__ Td,
                               const float* __restrict__ stats, const float* __restrict__ thr,
                               const int64_t* __restrict__ cand, int rt, int rows_per_req, int gamma,
                               int64_t start, int width, float* __restrict__ out) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rt) return;
  const int b = row / rows_per_req, j = row % rows_per_req;
  float pv = -1.f, qv = -1.f;
  if (j < gamma) {
    const int64_t d = cand[(int64_t)b * rows_per_req + j + 1];
    if (d >= start && d < start + width) {
      float p = target_prob(X[(int64_t)row * ldx + d - start], 1.f / T[b], stats[row * 2], 1.f / stats[row * 2 + 1]);
      pv = p >= thr[row] ? p : 0.f;
      const int dr = rt + b * gamma + j;
      float y = __bfloat162float(Y[b * ldy_b + j * ldy_j + d]);
      qv = draft_prob(y, 1.f / Td[b], stats[dr * 2], 1.f / stats[dr * 2 + 1]);
    }
  }
  out[row * 2] = pv;
  out[row * 2 + 1] = qv;
}

struct Cand { float key; int idx; };
__device__ __forceinline__ Cand better(Cand a, Cand b) {
  if (b.key > a.key || (b.key == a.key && b.idx < a.idx)) return b;
  return a;
}
__device__ Cand block_best(Cand c) {
  __shared__ float sk[32];
  __shared__ int si[32];
  for (int o = 16; o > 0; o >>= 1) {
    Cand d{__shfl_down_sync(0xffffffff, c.key, o), __shfl_down_sync(0xffffffff, c.idx, o)};
    c = better(c, d);
  }
  if ((threadIdx.x & 31) == 0) { sk[threadIdx.x >> 5] = c.key; si[threadIdx.x >> 5] = c.idx; }
  __syncthreads();
  Cand r{NEG_INF, 0x7fffffff};
  if (threadIdx.x == 0)
    for (int i = 0; i < (int)(blockDim.x >> 5); ++i) r = better(r, Cand{sk[i], si[i]});
  __syncthreads();
  return r;
}

// ---- walk (same on every rank) and the local race of the sampled row(s) ----
__global__ void walk_race_kernel(const float* __restrict__ X, int64_t ldx, const __nv_bfloat16* __restrict__ Y,
                                 int64_t ldy_b, int64_t ldy_j, const float* __restrict__ T,
                                 const float* __restrict__ Td, const float* __restrict__ stats,
                                 const float* __restrict__ thr, const float* __restrict__ kmass,
                                 const float* __restrict__ g, int64_t rank_stride, int world,
                                 const int64_t* __restrict__ sim_len, const int32_t* __restrict__ seed_words,
                                 int rt, int rows_per_req, int gamma, int64_t start, int width,
                                 float* __restrict__ cand_out, int32_t* __restrict__ num_accept) {
  const int b = blockIdx.y, nblk = gridDim.x, span = width / nblk, c0 = blockIdx.x * span;
  const uint32_t k0 = (uint32_t)seed_words[0], k1 = (uint32_t)seed_words[1];
  __shared__ int s_na;
  if (threadIdx.x == 0) {
    float pj[8], qj[8], kj[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      pj[j] = 0.f; qj[j] = 0.f; kj[j] = 1.f;
      if (j < gamma) {
        const int row = b * rows_per_req + j;
        kj[j] = kmass[row];
        for (int r = 0; r < world; ++r) {
          const float* o = g + r * rank_stride + (int64_t)row * 2;
          float pv = o[0], qv = o[1];
          if (pv >= 0.f) { pj[j] = pv; qj[j] = qv; }
        }
      }
    }
    int na = 0;
    for (int j = 0; j < gamma; ++j) {
      float p = pj[j] / kj[j];
      float coin = philox_uniform(k0, k1, (uint32_t)(j >> 2), (uint32_t)b, 2u, j & 3);
      if ((qj[j] > 0.f) && (qj[j] <= 1.f) && (coin * qj[j] < p)) ++na; else break;
    }
    s_na = na;
    if (blockIdx.x == 0) num_accept[b] = na;
  }
  __syncthreads();
  const int na = s_na;
  const bool all_acc = na == gamma;
  {
    const int row = b * rows_per_req + na;
    const float* x = X + (int64_t)row * ldx;
    const float it = 1.f / T[b], m = stats[row * 2], is = 1.f / stats[row * 2 + 1], th = thr[row];
    const float iK = 1.f / kmass[row];
    const int dr = rt + b * gamma + na;
    const __nv_bfloat16* y = Y + b * ldy_b + na * ldy_j + start;
    float dm = 0.f, dis = 1.f, dit = 1.f / Td[b];
    if (!all_acc) { dm = stats[dr * 2]; dis = 1.f / stats[dr * 2 + 1]; }
    Cand best{NEG_INF, 0x7fffffff};
    for (int c = c0 + 4 * threadIdx.x; c < c0 + span; c += 4 * blockDim.x) {
      const float4 v = *reinterpret_cast<const float4*>(x + c);
      const float vv[4] = {v.x, v.y, v.z, v.w};
      float rr[4];
      bool any = false;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float p = target_prob(vv[k], it, m, is);
        float r = p >= th ? p * iK : 0.f;
        if (!all_acc) {
          float q = draft_prob(__bfloat162float(y[c + k]), dit, dm, dis);
          q = (q >= 0.f && q <= 1.f) ? q : 0.f;
          float diff = r - q;
          r = diff > 0.f ? diff : 0.f;
        }
        rr[k] = r;
        any |= r > 0.f;
      }
      if (any) {
        const int64_t col = start + c;
        uint32_t ctr[4] = {(uint32_t)(col >> 2), (uint32_t)b, 0u, 0u};
        philox(ctr, k0, k1);
#pragma unroll
        for (int k = 0; k < 4; ++k)
          if (rr[k] > 0.f) {
            float u = ((float)ctr[k] + 0.5f) * 2.3283064365386963e-10f;
            best = better(best, Cand{logf(rr[k]) - logf(-log1pf(-u)), (int)(col + k)});
          }
      }
    }
    best = block_best(best);
    if (threadIdx.x == 0) {
      float* o = cand_out + ((int64_t)b * nblk + blockIdx.x) * 4;
      o[0] = best.key; o[1] = __int_as_float(best.idx);
    }
  }
  if (sim_len) {
    const int row = b * rows_per_req + (int)sim_len[0];
    const float* x = X + (int64_t)row * ldx;
    const float it = 1.f / T[b], m = stats[row * 2], is = 1.f / stats[row * 2 + 1], th = thr[row];
    const float iK = 1.f / kmass[row];
    Cand best{NEG_INF, 0x7fffffff};
    for (int c = c0 + 4 * threadIdx.x; c < c0 + span; c += 4 * blockDim.x) {
      const float4 v = *reinterpret_cast<const float4*>(x + c);
      const float vv[4] = {v.x, v.y, v.z, v.w};
      float rr[4];
      bool any = false;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float p = target_prob(vv[k], it, m, is);
        rr[k] = p >= th ? p * iK : 0.f;
        any |= rr[k] > 0.f;
      }
      if (any) {
        const int64_t col = start + c;
        uint32_t ctr[4] = {(uint32_t)(col >> 2), (uint32_t)b, 1u, 0u};
        philox(ctr, k0, k1);
#pragma unroll
        for (int k = 0; k < 4; ++k)
          if (rr[k] > 0.f) {
            float u = ((float)ctr[k] + 0.5f) * 2.3283064365386963e-10f;
            best = better(best, Cand{logf(rr[k]) - logf(-log1pf(-u)), (int)(col + k)});
          }
      }
    }
    best = block_best(best);
    if (threadIdx.x == 0) {
      float* o = cand_out + ((int64_t)b * nblk + blockIdx.x) * 4;
      o[2] = best.key; o[3] = __int_as_float(best.idx);
    }
  }
}

// global winners over [world][bs][nblk][4]; no positive mass: vocab - 1, as the stock kernel
__global__ void finish_kernel(const float* __restrict__ g, int64_t rank_stride, int world, int nblk, int bs,
                              int vocab, int has_sim, int64_t* __restrict__ bonus, int64_t* __restrict__ sim_bonus) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= bs) return;
  for (int which = 0; which < 1 + has_sim; ++which) {
    Cand best{NEG_INF, 0x7fffffff};
    for (int r = 0; r < world; ++r)
      for (int k = 0; k < nblk; ++k) {
        const float* o = g + r * rank_stride + ((int64_t)b * nblk + k) * 4 + which * 2;
        best = better(best, Cand{o[0], __float_as_int(o[1])});
      }
    int64_t tok = best.idx == 0x7fffffff ? (int64_t)vocab - 1 : (int64_t)best.idx;
    (which ? sim_bonus : bonus)[b] = tok;
  }
}

// tests only: the target probabilities exactly as the kernels compute them
__global__ void probs_kernel(const float* __restrict__ X, int64_t ldx, const float* __restrict__ T,
                             const float* __restrict__ stats, int rows_per_req, int width, float* __restrict__ out) {
  const int row = blockIdx.y;
  const float it = 1.f / T[row / rows_per_req], m = stats[row * 2], is = 1.f / stats[row * 2 + 1];
  for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < width; c += gridDim.x * blockDim.x)
    out[(int64_t)row * width + c] = target_prob(X[(int64_t)row * ldx + c], it, m, is);
}

static inline int64_t s0(const torch::Tensor& t) { return t.stride(0); }

void svs_probs(torch::Tensor X, torch::Tensor T, torch::Tensor stats_t, int64_t rows_per_req, torch::Tensor out) {
  auto stream = at::cuda::getCurrentCUDAStream();
  probs_kernel<<<dim3(64, out.size(0)), 256, 0, stream>>>(X.data_ptr<float>(), s0(X), T.data_ptr<float>(),
      stats_t.data_ptr<float>(), rows_per_req, X.size(1), out.data_ptr<float>());
}

void svs_stats(torch::Tensor X, int64_t rt, c10::optional<torch::Tensor> mask, int64_t mask_word0, torch::Tensor Y,
               torch::Tensor T, torch::Tensor Td, int64_t rows_per_req, int64_t start, torch::Tensor part) {
  const int gamma = Y.size(1), rd = (rt / rows_per_req) * gamma, width = X.size(1);
  const int nsplit = part.size(1);
  dim3 grid(nsplit, rt + rd);
  auto stream = at::cuda::getCurrentCUDAStream();
  stats_kernel<<<grid, 256, 0, stream>>>(X.data_ptr<float>(), s0(X),
      mask ? mask->data_ptr<int32_t>() : nullptr, mask ? s0(*mask) : 0, mask_word0,
      reinterpret_cast<const __nv_bfloat16*>(Y.data_ptr<at::BFloat16>()), Y.stride(0), Y.stride(1),
      T.data_ptr<float>(), Td.data_ptr<float>(), rt, rows_per_req, gamma, start, width, part.data_ptr<float>());
}

// the own columns' bitmask words of a pinned host mask, one strided DMA (cudaMemcpy2DAsync)
void svs_mask_h2d(torch::Tensor host, int64_t word0, torch::Tensor dst) {
  TORCH_CHECK(host.is_pinned() && host.dtype() == torch::kInt32 && host.stride(1) == 1);
  auto stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemcpy2DAsync(dst.data_ptr<int32_t>(), dst.stride(0) * 4, host.data_ptr<int32_t>() + word0,
      host.stride(0) * 4, dst.size(1) * 4, dst.size(0), cudaMemcpyHostToDevice, stream));
}

void svs_merge_stats(torch::Tensor gathered, torch::Tensor stats_out) {
  const int world = gathered.size(0), rows = gathered.size(1), nsplit = gathered.size(2);
  auto stream = at::cuda::getCurrentCUDAStream();
  merge_stats_kernel<<<(rows + 127) / 128, 128, 0, stream>>>(gathered.data_ptr<float>(), rows, nsplit, world,
      gathered.stride(0), stats_out.data_ptr<float>());
}

void svs_hist(torch::Tensor X, torch::Tensor T, torch::Tensor stats_t, torch::Tensor kth, int64_t rows_per_req,
          int64_t pass, int64_t nblk, torch::Tensor hist_out) {
  const int rt = hist_out.size(0), width = X.size(1);
  auto stream = at::cuda::getCurrentCUDAStream();
  hist_kernel<<<dim3(nblk, rt), SPLIT_THREADS, 0, stream>>>(X.data_ptr<float>(), s0(X), T.data_ptr<float>(),
      stats_t.data_ptr<float>(), reinterpret_cast<const uint32_t*>(kth.data_ptr<int32_t>()), rows_per_req, width,
      pass, reinterpret_cast<unsigned long long*>(hist_out.data_ptr<int64_t>()));
}

void svs_select(torch::Tensor hist_in, torch::Tensor top_p, int64_t rows_per_req, int64_t pass, torch::Tensor kth,
            torch::Tensor cur_sum, torch::Tensor thr, torch::Tensor kmass) {
  const int rt = hist_in.size(0);
  auto stream = at::cuda::getCurrentCUDAStream();
  select_kernel<<<rt, 512, 0, stream>>>(reinterpret_cast<const unsigned long long*>(hist_in.data_ptr<int64_t>()),
      top_p.data_ptr<float>(), rows_per_req, pass, reinterpret_cast<uint32_t*>(kth.data_ptr<int32_t>()),
      cur_sum.data_ptr<float>(), thr.data_ptr<float>(), kmass.data_ptr<float>());
}

void svs_extract(torch::Tensor X, torch::Tensor Y, torch::Tensor T, torch::Tensor Td, torch::Tensor stats_t,
                 torch::Tensor thr, torch::Tensor cand, int64_t rows_per_req, int64_t start, torch::Tensor out) {
  const int rt = out.size(0), width = X.size(1), gamma = Y.size(1);
  auto stream = at::cuda::getCurrentCUDAStream();
  extract_kernel<<<(rt + 127) / 128, 128, 0, stream>>>(X.data_ptr<float>(), s0(X),
      reinterpret_cast<const __nv_bfloat16*>(Y.data_ptr<at::BFloat16>()), Y.stride(0), Y.stride(1),
      T.data_ptr<float>(), Td.data_ptr<float>(), stats_t.data_ptr<float>(), thr.data_ptr<float>(),
      cand.data_ptr<int64_t>(), rt, rows_per_req, gamma, start, width, out.data_ptr<float>());
}

void svs_walk_race(torch::Tensor X, torch::Tensor Y, torch::Tensor T, torch::Tensor Td, torch::Tensor stats_t,
                   torch::Tensor thr, torch::Tensor kmass, torch::Tensor gathered, c10::optional<torch::Tensor> sim_len,
                   torch::Tensor seed_words, int64_t rows_per_req, int64_t start, torch::Tensor cand_out,
                   torch::Tensor num_accept) {
  const int world = gathered.size(0), rt = gathered.size(1);
  const int bs = cand_out.size(0), nblk = cand_out.size(1), width = X.size(1), gamma = Y.size(1);
  auto stream = at::cuda::getCurrentCUDAStream();
  walk_race_kernel<<<dim3(nblk, bs), SPLIT_THREADS, 0, stream>>>(X.data_ptr<float>(), s0(X),
      reinterpret_cast<const __nv_bfloat16*>(Y.data_ptr<at::BFloat16>()), Y.stride(0), Y.stride(1),
      T.data_ptr<float>(), Td.data_ptr<float>(), stats_t.data_ptr<float>(), thr.data_ptr<float>(),
      kmass.data_ptr<float>(), gathered.data_ptr<float>(), gathered.stride(0), world,
      sim_len ? sim_len->data_ptr<int64_t>() : nullptr, seed_words.data_ptr<int32_t>(), rt, rows_per_req, gamma,
      start, width, cand_out.data_ptr<float>(), num_accept.data_ptr<int32_t>());
}

void svs_finish(torch::Tensor gathered, int64_t vocab, int64_t has_sim, torch::Tensor bonus, torch::Tensor sim_bonus) {
  const int world = gathered.size(0), bs = gathered.size(1), nblk = gathered.size(2);
  auto stream = at::cuda::getCurrentCUDAStream();
  finish_kernel<<<(bs + 127) / 128, 128, 0, stream>>>(gathered.data_ptr<float>(), gathered.stride(0), world, nblk,
      bs, vocab, has_sim, bonus.data_ptr<int64_t>(), sim_bonus.data_ptr<int64_t>());
}
"""

_CPP_SRC = r"""
#include <torch/extension.h>
void svs_stats(torch::Tensor X, int64_t rt, c10::optional<torch::Tensor> mask, int64_t mask_word0, torch::Tensor Y,
               torch::Tensor T, torch::Tensor Td, int64_t rows_per_req, int64_t start, torch::Tensor part);
void svs_mask_h2d(torch::Tensor host, int64_t word0, torch::Tensor dst);
void svs_merge_stats(torch::Tensor gathered, torch::Tensor stats_out);
void svs_hist(torch::Tensor X, torch::Tensor T, torch::Tensor stats_t, torch::Tensor kth, int64_t rows_per_req,
          int64_t pass, int64_t nblk, torch::Tensor hist_out);
void svs_select(torch::Tensor hist_in, torch::Tensor top_p, int64_t rows_per_req, int64_t pass, torch::Tensor kth,
                torch::Tensor cur_sum, torch::Tensor thr, torch::Tensor kmass);
void svs_extract(torch::Tensor X, torch::Tensor Y, torch::Tensor T, torch::Tensor Td, torch::Tensor stats_t,
                 torch::Tensor thr, torch::Tensor cand, int64_t rows_per_req, int64_t start, torch::Tensor out);
void svs_walk_race(torch::Tensor X, torch::Tensor Y, torch::Tensor T, torch::Tensor Td, torch::Tensor stats_t,
                   torch::Tensor thr, torch::Tensor kmass, torch::Tensor gathered, c10::optional<torch::Tensor> sim_len,
                   torch::Tensor seed_words, int64_t rows_per_req, int64_t start, torch::Tensor cand_out,
                   torch::Tensor num_accept);
void svs_finish(torch::Tensor gathered, int64_t vocab, int64_t has_sim, torch::Tensor bonus, torch::Tensor sim_bonus);
void svs_probs(torch::Tensor X, torch::Tensor T, torch::Tensor stats_t, int64_t rows_per_req, torch::Tensor out);
"""

_MODULE = None


def _module():
    global _MODULE
    if _MODULE is None:
        from torch.utils.cpp_extension import load_inline

        _MODULE = load_inline(
            name="dspark_vocab_shard_verify_v4",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=[
                "svs_stats",
                "svs_merge_stats",
                "svs_hist",
                "svs_select",
                "svs_extract",
                "svs_walk_race",
                "svs_finish",
                "svs_probs",
                "svs_mask_h2d",
            ],
            extra_cuda_cflags=["-O3"],
            verbose=bool(os.environ.get("SGLANG_DSPARK_VOCAB_SHARD_VERIFY_VERBOSE")),
        )
    return _MODULE


def build_kernels() -> None:
    _module()


class ShardComm:
    """The two collectives over the attention-TP group (eager, stream-ordered)."""

    def __init__(
        self,
        world: int,
        all_gather: Callable[[torch.Tensor, torch.Tensor], None],
        all_reduce_sum: Callable[[torch.Tensor], None],
    ):
        self.world = world
        self.all_gather = all_gather
        self.all_reduce_sum = all_reduce_sum


def sharded_chain_accept(
    *,
    comm: ShardComm,
    logits: torch.Tensor,
    vocab_start: int,
    vocab_size: int,
    bitmask: Optional[torch.Tensor],
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    draft_logits: torch.Tensor,
    draft_temperatures: torch.Tensor,
    candidates: torch.Tensor,
    simulated_len: Optional[torch.Tensor],
    seed: torch.Tensor,
    debug: Optional[dict] = None,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Chain accept of a DSpark verify on this rank's FP32 logits shard.

    logits [>= bs * stride, width] (masked in place by ``bitmask`` rows [bs * stride,
    words], on the device or pinned on the host); draft_logits [>= bs, gamma, vocab] BF16 (full vocabulary, the own
    columns read); candidates [bs, stride]; temperatures, top_ps, draft_temperatures
    [bs] FP32; seed int32 [2] (rank 0's is used by all ranks). Returns
    (num_accept int32 [bs], bonus int64 [bs], simulated bonus or None)."""
    mod = _module()
    bs, stride = candidates.shape
    gamma = stride - 1
    rt = bs * stride
    width = logits.shape[1]
    world = comm.world
    dev = logits.device
    assert width % (_NSPLIT * 16 * 256) == 0 and width % (_HIST_BLOCKS * 16 * 512) == 0
    assert vocab_start % 32 == 0
    assert draft_logits.dtype == torch.bfloat16 and draft_logits.stride(2) == 1
    assert logits.dtype == torch.float32 and logits.stride(1) == 1
    # 16-byte vector loads of both
    assert draft_logits.stride(0) % 8 == 0 and draft_logits.stride(1) % 8 == 0
    assert draft_logits.data_ptr() % 16 == 0 and logits.data_ptr() % 16 == 0
    assert logits.stride(0) % 4 == 0
    temperatures = temperatures.reshape(-1)[:bs].float().contiguous()
    draft_temperatures = draft_temperatures.reshape(-1)[:bs].float().contiguous()
    top_ps = top_ps.reshape(-1)[:bs].float().contiguous()
    rows = rt + bs * gamma

    # 1. stats (+ mask), exchanged with rank 0's seed
    part = torch.empty((rows * _NSPLIT * 2 + 2,), dtype=torch.float32, device=dev)
    part[-2:].view(torch.int32).copy_(seed.view(torch.int32)[:2])
    word0 = vocab_start // 32
    if bitmask is not None and not bitmask.is_cuda:
        # pinned host mask: copy only this rank's words
        own = torch.empty((rt, width // 32), dtype=torch.int32, device=dev)
        mod.svs_mask_h2d(bitmask, word0, own)
        bitmask, word0 = own, 0
    mod.svs_stats(
        logits,
        rt,
        bitmask,
        word0,
        draft_logits,
        temperatures,
        draft_temperatures,
        stride,
        vocab_start,
        part[:-2].view(rows, _NSPLIT, 2),
    )
    gathered = torch.empty((world, part.numel()), dtype=torch.float32, device=dev)
    comm.all_gather(gathered.view(-1), part)
    seed_words = gathered[0, -2:].view(torch.int32)
    stats = torch.empty((rows, 2), dtype=torch.float32, device=dev)
    mod.svs_merge_stats(gathered[:, :-2].view(world, rows, _NSPLIT, 2), stats)

    # 2. top-p threshold: AIR's three passes on the summed histograms
    kth = torch.zeros((rt,), dtype=torch.int32, device=dev)
    cur_sum = torch.empty((rt,), dtype=torch.float32, device=dev)
    thr = torch.empty((rt,), dtype=torch.float32, device=dev)
    kmass = torch.empty((rt,), dtype=torch.float32, device=dev)
    hist = torch.empty((rt, _NBUCKETS), dtype=torch.int64, device=dev)
    for p in range(3):
        hist.zero_()
        mod.svs_hist(logits, temperatures, stats, kth, stride, p, _HIST_BLOCKS, hist)
        comm.all_reduce_sum(hist)
        mod.svs_select(hist, top_ps, stride, p, kth, cur_sum, thr, kmass)

    # 3. the drafted tokens' kept p and q, from the ranks that own them
    vals = torch.empty((rt, 2), dtype=torch.float32, device=dev)
    mod.svs_extract(
        logits,
        draft_logits,
        temperatures,
        draft_temperatures,
        stats,
        thr,
        candidates.contiguous(),
        stride,
        vocab_start,
        vals,
    )
    vals_all = torch.empty((world, rt, 2), dtype=torch.float32, device=dev)
    comm.all_gather(vals_all.view(-1), vals.view(-1))

    # 4. walk and race; 5. global winners
    cand = torch.empty((bs, _NSPLIT, 4), dtype=torch.float32, device=dev)
    num_accept = torch.empty((bs,), dtype=torch.int32, device=dev)
    mod.svs_walk_race(
        logits,
        draft_logits,
        temperatures,
        draft_temperatures,
        stats,
        thr,
        kmass,
        vals_all,
        simulated_len,
        seed_words.contiguous(),
        stride,
        vocab_start,
        cand,
        num_accept,
    )
    cand_all = torch.empty((world, bs, _NSPLIT, 4), dtype=torch.float32, device=dev)
    comm.all_gather(cand_all.view(-1), cand.view(-1))
    bonus = torch.empty((bs,), dtype=torch.int64, device=dev)
    sim_bonus = torch.empty((bs,), dtype=torch.int64, device=dev)
    mod.svs_finish(cand_all, vocab_size, int(simulated_len is not None), bonus, sim_bonus)
    if debug is not None:
        debug.update(stats=stats, thr=thr, kmass=kmass, vals_all=vals_all, cand_all=cand_all)
    return num_accept, bonus, (sim_bonus if simulated_len is not None else None)
