// v2c (21:3x): candidate ids written as int64 (the served candidate_ids dtype; no conversion kernel).
// v2b (21:1x): the global stage pre-fills sel with -1 and skips unfilled positions (v2's mutant-2 run read a stale SMEM index OOB).
// dv2 D2 select v2 (DV2R1.3, 11-22 PST, Claude Code; K3.1 campaign internal, VR200): the v2 corrector's candidate pool in two
// single-CTA kernels a request, rewritten from v1 (kit/d2k d2sel.cu: local 18.6 us, global 41.8; stage ablation LEDGER DV2-1122-d2k3:
// pass 2 + its find 7.0 / 18.5 us, compaction 1.8 / 9.0; the 'keys only' floor incl. harness is in that entry).
// Changes (before data):
//  - keys live in REGISTERS (no SMEM key array: v1's global stage read keys[t*32+e] with a 16-way bank conflict);
//  - element layout (warp, round, lane, j) = ascending column index, so the stable compaction is ballots + popc (no block scan of keys);
//  - 11-bit pass 1 (2048 bins) + 5-bit pass 2 (32 bins), PLAIN shared atomics (board: match.any lowers to a slow loop on VR,
//    posts a800e210460f / 12ac0ed2774b); optional NC copies of the pass-1 histogram (copy = warp % NC) against cross-warp contention;
//  - pass-2 find done by every warp redundantly (no sync); 6 __syncthreads a stage;
//  - local stage: cp.async 16 B copies of the [SL][10240] BF16 shard tile into SMEM; winners write their own 16 B record from SMEM;
//  - ONE per-rank buffer for ONE all-gather: rec[K] (16 B: SL<=7 scores + u16 column; SL=8: 8 scores, column in cols[K]) + keys[K] u16;
//  - global stage: 16 B key loads from the gathered buffer, select, winners' records gathered after one sync (all loads in flight).
// Set rule (both stages): the K largest keys, ties at the K-th key by smallest index; output order [key > T ascending][key == T ascending].
// Two-stage exactness: an element dropped locally has K local elements that beat it, so it is out globally too. Payload is copied, never
// recomputed (bitwise). 'mut' plants mutants for the unit (1: ties from the END; 2: one tie short); 'stop' is a timing ablation only.
#include <cstdint>
#include <cuda_runtime.h>
#include <cooperative_groups.h>

namespace d2v2 {
constexpr int K = 2048, NLOC = 10240, TP = 16, NG = TP * K;
constexpr int NB1 = 2048, LB = 5;  // pass 1 bins = key >> 5 (11 bits); pass 2 = key & 31
constexpr int REC_OFF = 0, KEY_OFF = K * 16, COL_OFF = K * 18;
__host__ __device__ constexpr int rank_bytes(int SL) { return SL <= 7 ? K * 18 : K * 20; }

__device__ __forceinline__ uint32_t key16(uint32_t u) { return (u & 0x8000u) ? (~u & 0xFFFFu) : (u | 0x8000u); }
__device__ __forceinline__ uint32_t lanemask_lt() { uint32_t m; asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m)); return m; }
__device__ __forceinline__ void cp_async16(void* s, const void* g) {
  const uint32_t sa = (uint32_t)__cvta_generic_to_shared(s);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sa), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }

template <int TH, int NC>
struct Sm {
  uint32_t h1[NC][NB1];
  uint32_t h2[32];
  int wt[2][TH / 32];
  int wg[TH / 32];
  int b1, above1;
  int sel[K];  // global stage only: element index of each output position
};
template <int TH, int NC>
__host__ __device__ constexpr int sm_off() { return ((int)sizeof(Sm<TH, NC>) + 15) & ~15; }

template <int E>
__device__ __forceinline__ uint32_t kget(const uint32_t (&kp)[E / 2], int e) { return (kp[e >> 1] >> ((e & 1) * 16)) & 0xFFFFu; }

template <int TH, int NC>
__device__ __forceinline__ void zero_hist(Sm<TH, NC>& s) {
  uint32_t* h = &s.h1[0][0];
  for (int i = threadIdx.x; i < NC * NB1; i += TH) h[i] = 0;
  if (threadIdx.x < 32) s.h2[threadIdx.x] = 0;
}

// Select core over E register keys a thread (element e of thread (w, lane): round r = e / VW, j = e % VW). Requires zero_hist + a
// __syncthreads before. Calls emit(e, pos) for every selected element. Returns false when 'stop' cut it short (timing ablation).
template <int TH, int NC, int E, int VW, typename Emit>
__device__ __forceinline__ bool select_core(const uint32_t (&kp)[E / 2], Sm<TH, NC>& s, int stop, int mut, Emit emit) {
  constexpr int NW = TH / 32, R = E / VW, BPT = NB1 / TH;
  const int t = threadIdx.x, lane = t & 31, w = t >> 5;
  {  // pass 1
    uint32_t* h = s.h1[NC == 1 ? 0 : (w % NC)];
#pragma unroll
    for (int e = 0; e < E; ++e) atomicAdd(&h[kget<E>(kp, e) >> LB], 1u);
  }
  __syncthreads();
  if (stop == 2) return false;
  {  // descending block scan of the pass-1 bins: thread t owns descending positions [t*BPT, t*BPT+BPT)
    uint32_t c[BPT], tot = 0;
#pragma unroll
    for (int i = 0; i < BPT; ++i) {
      const int bin = NB1 - 1 - (t * BPT + i);
      uint32_t v = 0;
#pragma unroll
      for (int q = 0; q < NC; ++q) v += s.h1[q][bin];
      c[i] = v; tot += v;
    }
    uint32_t incl = tot;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const uint32_t v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
    if (lane == 31) s.wg[w] = (int)incl;
    __syncthreads();
    uint32_t P = incl - tot;
    for (int q = 0; q < w; ++q) P += (uint32_t)s.wg[q];
#pragma unroll
    for (int i = 0; i < BPT; ++i) {
      if (P < (uint32_t)K && P + c[i] >= (uint32_t)K) { s.b1 = NB1 - 1 - (t * BPT + i); s.above1 = (int)P; }
      P += c[i];
    }
  }
  __syncthreads();
  const uint32_t b1 = (uint32_t)s.b1;
  const int above1 = s.above1;
#pragma unroll
  for (int e = 0; e < E; ++e) {  // pass 2: only keys in the threshold bin
    const uint32_t k = kget<E>(kp, e);
    if ((k >> LB) == b1) atomicAdd(&s.h2[k & 31u], 1u);
  }
  __syncthreads();
  // every warp finds T in the 32 low-bit bins (descending), no sync
  const uint32_t c2 = s.h2[31 - lane];
  uint32_t i2 = c2;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { const uint32_t v = __shfl_up_sync(0xffffffffu, i2, o); if (lane >= o) i2 += v; }
  const uint32_t x2 = i2 - c2;
  const unsigned fm = __ballot_sync(0xffffffffu, (above1 + (int)x2 < K) && (above1 + (int)i2 >= K));
  const int src = __ffs(fm) - 1;
  const uint32_t T = (b1 << LB) | (uint32_t)(31 - src);
  const int gtc = above1 + (int)__shfl_sync(0xffffffffu, x2, src);
  const int need = (mut == 2) ? (K - gtc - 1) : (K - gtc);
  if (stop == 3) return false;
  int g = 0, q = 0;
#pragma unroll
  for (int e = 0; e < E; ++e) { const uint32_t k = kget<E>(kp, e); g += k > T; q += k == T; }
  g = __reduce_add_sync(0xffffffffu, g);
  q = __reduce_add_sync(0xffffffffu, q);
  if (lane == 0) { s.wt[0][w] = g; s.wt[1][w] = q; }
  __syncthreads();
  if (stop == 4) return false;
  int rg = 0, rq = 0, qtot = 0;
#pragma unroll 4
  for (int i = 0; i < NW; ++i) {
    const int a = s.wt[0][i], bq = s.wt[1][i];
    if (i < w) { rg += a; rq += bq; }
    qtot += bq;
  }
  const uint32_t lt = lanemask_lt();
#pragma unroll
  for (int r = 0; r < R; ++r) {  // two sweeps a round: ballots -> prefixes, then recompute the predicates (keeps registers low)
    int pg = rg, pq = rq, tg = 0, tq = 0;
#pragma unroll
    for (int j = 0; j < VW; ++j) {
      const uint32_t k = kget<E>(kp, r * VW + j);
      const uint32_t bg = __ballot_sync(0xffffffffu, k > T), bq = __ballot_sync(0xffffffffu, k == T);
      pg += __popc(bg & lt); pq += __popc(bq & lt); tg += __popc(bg); tq += __popc(bq);
    }
#pragma unroll
    for (int j = 0; j < VW; ++j) {
      const uint32_t k = kget<E>(kp, r * VW + j);
      if (k > T) {
        emit(r * VW + j, pg); ++pg;
      } else if (k == T) {
        if (mut == 1) {
          const int fe = qtot - 1 - pq;  // rank of this tie counted from the end
          if (fe < need) emit(r * VW + j, gtc + (need - 1 - fe));
        } else if (pq < need) {
          emit(r * VW + j, gtc + pq);
        }
        ++pq;
      }
    }
    rg += tg; rq += tq;
  }
  return true;
}

// ---- local stage: logits [B] x [SL rows of ldl] BF16 (this rank's shard, columns [0, NLOC)), out [B][rank_bytes(SL)]
template <int TH, int VW, int NC, int SL>
__global__ void __launch_bounds__(TH, 1) local_k(const uint16_t* __restrict__ logits, long long sb, int ldl, int nvalid,
                                                 uint8_t* __restrict__ out, int stop, int mut) {
  constexpr int E = NLOC / TH, R = E / VW, CPR = NLOC / 8, RB = rank_bytes(SL);
  static_assert(NLOC % (TH * VW) == 0 && E % 2 == 0 && E % VW == 0, "shape");
  extern __shared__ __align__(16) unsigned char sm[];
  Sm<TH, NC>& s = *reinterpret_cast<Sm<TH, NC>*>(sm);
  uint16_t* tile = reinterpret_cast<uint16_t*>(sm + sm_off<TH, NC>());
  const int b = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
  const uint16_t* L = logits + (size_t)b * sb;
  for (int i = t; i < SL * CPR; i += TH) {
    const int r = i / CPR, c = i - r * CPR;
    cp_async16(tile + r * NLOC + c * 8, L + (size_t)r * ldl + c * 8);
  }
  zero_hist(s);
  cp_async_wait_all();
  __syncthreads();
  uint32_t kp[E / 2];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int c0 = w * (E * 32) + r * (32 * VW) + lane * VW;
    uint32_t m[VW];
#pragma unroll
    for (int j = 0; j < VW; ++j) m[j] = 0;
#pragma unroll
    for (int sl = 0; sl < SL; ++sl) {
      const uint16_t* p = tile + sl * NLOC + c0;
      uint16_t v[VW];
      if constexpr (VW == 2) { const uint32_t x = *reinterpret_cast<const uint32_t*>(p); v[0] = x & 0xFFFF; v[1] = x >> 16; }
      else if constexpr (VW == 4) { const uint2 x = *reinterpret_cast<const uint2*>(p); v[0] = x.x & 0xFFFF; v[1] = x.x >> 16; v[2] = x.y & 0xFFFF; v[3] = x.y >> 16; }
      else { static_assert(VW == 2 || VW == 4, "VW"); }
#pragma unroll
      for (int j = 0; j < VW; ++j) { const uint32_t k = key16(v[j]); m[j] = k > m[j] ? k : m[j]; }
    }
#pragma unroll
    for (int j = 0; j < VW; ++j) {
      const int e = r * VW + j;
      const uint32_t k = (c0 + j < nvalid) ? m[j] : 0u;
      if (e & 1) kp[e >> 1] |= k << 16; else kp[e >> 1] = k;
    }
  }
  if (stop == 1) { if (kp[0] == 0xFFFFFFFFu && t == 0) out[0] = 0; return; }
  uint8_t* ob = out + (size_t)b * RB;
  select_core<TH, NC, E, VW>(kp, s, stop, mut, [&](int e, int pos) {
    const int r = e / VW, j = e % VW;
    const int col = w * (E * 32) + r * (32 * VW) + lane * VW + j;
    uint32_t h[4];
    uint16_t v[8];
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) v[sl] = (sl < SL) ? tile[sl * NLOC + col] : 0;
    if (SL <= 7) v[7] = (uint16_t)col;
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = (uint32_t)v[2 * i] | ((uint32_t)v[2 * i + 1] << 16);
    *reinterpret_cast<uint4*>(ob + REC_OFF + (size_t)pos * 16) = make_uint4(h[0], h[1], h[2], h[3]);
    reinterpret_cast<uint16_t*>(ob + KEY_OFF)[pos] = (uint16_t)kget<E>(kp, e);
    if (SL == 8) reinterpret_cast<uint16_t*>(ob + COL_OFF)[pos] = (uint16_t)col;
  });
}

// ---- global stage: gathered [TP][B][rank_bytes(SL)] -> ids [B][K] int32 (rank * vstride + column), scores [B][SL][K] BF16
template <int TH, int NC, int SL>
__global__ void __launch_bounds__(TH, 1) global_k(const uint8_t* __restrict__ g, int B, int vstride, int64_t* __restrict__ oid,
                                                  uint16_t* __restrict__ osc, int stop, int mut) {
  constexpr int VW = 8, E = NG / TH, R = E / VW, RB = rank_bytes(SL);
  static_assert(NG % (TH * VW) == 0 && (E * 32) <= K * 2, "shape");
  extern __shared__ __align__(16) unsigned char sm[];
  Sm<TH, NC>& s = *reinterpret_cast<Sm<TH, NC>*>(sm);
  const int b = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
  uint32_t kp[E / 2];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int i0 = w * (E * 32) + r * (32 * VW) + lane * VW;
    const int rk = i0 / K, p0 = i0 - rk * K;
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(g + ((size_t)rk * B + b) * RB + KEY_OFF) + p0 / 8);
    kp[r * 4 + 0] = v.x; kp[r * 4 + 1] = v.y; kp[r * 4 + 2] = v.z; kp[r * 4 + 3] = v.w;
  }
  zero_hist(s);
  for (int i = t; i < K; i += TH) s.sel[i] = -1;  // an unfilled position (internal inconsistency / mutant 2) is skipped, never read OOB
  __syncthreads();
  if (stop == 1) { if (kp[0] == 0xFFFFFFFFu && t == 0) oid[0] = 0; return; }
  const bool full = select_core<TH, NC, E, VW>(kp, s, stop, mut, [&](int e, int pos) {
    const int r = e / VW, j = e % VW;
    s.sel[pos] = w * (E * 32) + r * (32 * VW) + lane * VW + j;
  });
  if (!full) return;
  __syncthreads();
  constexpr int PT = K / TH;
  uint4 rec[PT];
  int cols[PT], rks[PT];
#pragma unroll
  for (int i = 0; i < PT; ++i) {  // all record loads first
    const int pos = t + i * TH, el = s.sel[pos];
    rks[i] = -1; cols[i] = 0; rec[i] = make_uint4(0, 0, 0, 0);
    if (el >= 0 && el < NG) {
      const int rk = el / K, p = el - rk * K;
      const uint8_t* base = g + ((size_t)rk * B + b) * RB;
      rec[i] = __ldg(reinterpret_cast<const uint4*>(base + REC_OFF) + p);
      rks[i] = rk;
      cols[i] = (SL == 8) ? (int)__ldg(reinterpret_cast<const uint16_t*>(base + COL_OFF) + p) : 0;
    }
  }
#pragma unroll
  for (int i = 0; i < PT; ++i) {
    const int pos = t + i * TH;
    if (rks[i] < 0) { oid[(size_t)b * K + pos] = -1; continue; }
    const uint32_t h[4] = {rec[i].x, rec[i].y, rec[i].z, rec[i].w};
    const int col = (SL == 8) ? cols[i] : (int)(h[3] >> 16);
    oid[(size_t)b * K + pos] = (int64_t)rks[i] * vstride + col;
#pragma unroll
    for (int sl = 0; sl < SL; ++sl) osc[((size_t)b * SL + sl) * K + pos] = (uint16_t)(h[sl >> 1] >> ((sl & 1) * 16));
  }
}

template <int TH>
__global__ void __launch_bounds__(TH, 1) empty_k(int* p) {
  extern __shared__ __align__(16) unsigned char sm[];
  if (p != nullptr && threadIdx.x == 0) p[blockIdx.x] = sm[0];
}

template <typename F>
int set_smem(F f, int smem) { return (int)cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); }

template <int TH, int VW, int NC, int SL>
int launch_local(const void* logits, long long sb, int ldl, int nvalid, void* out, int B, cudaStream_t st, int stop, int mut) {
  const int smem = sm_off<TH, NC>() + SL * NLOC * 2;
  if (int e = set_smem(local_k<TH, VW, NC, SL>, smem)) return 1000 + e;
  local_k<TH, VW, NC, SL><<<B, TH, smem, st>>>((const uint16_t*)logits, sb, ldl, nvalid, (uint8_t*)out, stop, mut);
  return (int)cudaGetLastError();
}
template <int TH, int NC, int SL>
int launch_global(const void* gb, int B, int vstride, void* oid, void* osc, cudaStream_t st, int stop, int mut) {
  const int smem = sm_off<TH, NC>();
  if (int e = set_smem(global_k<TH, NC, SL>, smem)) return 1000 + e;
  global_k<TH, NC, SL><<<B, TH, smem, st>>>((const uint8_t*)gb, B, vstride, (int64_t*)oid, (uint16_t*)osc, stop, mut);
  return (int)cudaGetLastError();
}
}  // namespace d2v2

using namespace d2v2;
// variant: 0 = TH 1024 VW 2 NC 1; 1 = TH 1024 VW 2 NC 4; 2 = TH 512 VW 4 NC 1; 3 = TH 512 VW 4 NC 4
extern "C" int d2v2_local(int variant, int SL, const void* logits, long long sb, int ldl, int nvalid, void* out, int B, cudaStream_t st,
                          int stop, int mut) {
  if (nvalid < K || nvalid > NLOC || ldl < NLOC || (ldl & 7) || ((uintptr_t)logits & 15) || ((uintptr_t)out & 15) || (sb & 7)) return -1;
#define L_(TH, VW, NC)                                                                                                    \
  return SL == 7 ? launch_local<TH, VW, NC, 7>(logits, sb, ldl, nvalid, out, B, st, stop, mut)                            \
                 : (SL == 8 ? launch_local<TH, VW, NC, 8>(logits, sb, ldl, nvalid, out, B, st, stop, mut) : -2)
  switch (variant) {
    case 0: L_(1024, 2, 1);
    case 1: L_(1024, 2, 4);
    case 2: L_(512, 4, 1);
    case 3: L_(512, 4, 4);
  }
#undef L_
  return -3;
}
extern "C" int d2v2_global(int variant, int SL, const void* gb, int B, int vstride, void* oid, void* osc, cudaStream_t st, int stop,
                           int mut) {
  if (((uintptr_t)gb & 15)) return -1;
#define G_(TH, NC)                                                                                    \
  return SL == 7 ? launch_global<TH, NC, 7>(gb, B, vstride, oid, osc, st, stop, mut)                  \
                 : (SL == 8 ? launch_global<TH, NC, 8>(gb, B, vstride, oid, osc, st, stop, mut) : -2)
  switch (variant) {
    case 0: G_(1024, 1);
    case 1: G_(1024, 4);
    case 2: G_(512, 1);
    case 3: G_(512, 4);
  }
#undef G_
  return -3;
}
extern "C" int d2v2_rank_bytes(int SL) { return rank_bytes(SL); }
extern "C" int d2v2_ids_int64() { return 1; }  // v2c: ids are int64 (the served candidate_ids dtype)
// harness floor control: an empty kernel with the same block size and dynamic SMEM as the stage it stands beside
extern "C" int d2v2_empty(int th, int smem, int B, cudaStream_t st) {
  if (th == 1024) {
    if (int e = set_smem(empty_k<1024>, smem)) return 1000 + e;
    empty_k<1024><<<B, 1024, smem, st>>>(nullptr);
  } else {
    if (int e = set_smem(empty_k<512>, smem)) return 1000 + e;
    empty_k<512><<<B, 512, smem, st>>>(nullptr);
  }
  return (int)cudaGetLastError();
}
extern "C" int d2v2_local_smem(int variant, int SL) {
  const int base = SL * NLOC * 2;
  switch (variant) {
    case 0: return sm_off<1024, 1>() + base;
    case 1: return sm_off<1024, 4>() + base;
    case 2: return sm_off<512, 1>() + base;
    case 3: return sm_off<512, 4>() + base;
  }
  return -1;
}
extern "C" int d2v2_global_smem(int variant) {
  switch (variant) {
    case 0: return sm_off<1024, 1>();
    case 1: return sm_off<1024, 4>();
    case 2: return sm_off<512, 1>();
    case 3: return sm_off<512, 4>();
  }
  return -1;
}

// ======================================================================================================================================
// v3 (DV2R1.3, 11-22 21:4x PST, before data): CLUSTER form. The v2c amortized ablation (LEDGER DV2-1122-d2v2) put both single-CTA stages at
// local 9.3 us and global 12.5 us a call in a graph (rig). v3 spreads each request over a cluster of NCTA = 8 CTAs
// (256 threads): every CTA histograms its own slice; the 2048-bin pass-1 histogram is reduced by SLICES (CTA q sums bins of slice q from
// all CTAs over DSMEM, then the slice totals are exchanged), pass 2's 32 bins and the per-CTA gt / eq counts are exchanged the same way;
// every CTA then writes its own selected elements at their global positions. Same set rule, order and payload as v2 (the unit compares
// both against one reference). Sync (kernel-sync-audit): 5 cluster barriers (barrier.cluster arrive.release / wait.acquire via
// cg::cluster_group::sync), every DSMEM datum written once a launch before the barrier that publishes it and read only after it, no
// reuse within a launch (no WAR edge); no DSMEM access after the last barrier (no exit hazard). No polling, no async proxy, no atomics
// across CTAs (shared atomics on the CTA's own histogram only).
namespace d2c {
namespace cg = cooperative_groups;
using d2v2::K; using d2v2::NB1; using d2v2::LB; using d2v2::REC_OFF; using d2v2::KEY_OFF; using d2v2::COL_OFF; using d2v2::rank_bytes;
using d2v2::key16; using d2v2::lanemask_lt; using d2v2::cp_async16; using d2v2::cp_async_wait_all;
constexpr int NCTA = 8, TH = 256, NW = TH / 32;

struct Sm {
  uint32_t h1[NB1];
  uint32_t h2[32];
  uint32_t tot[NCTA];
  int cnt[NCTA][2];
  int wt[2][NW];
  int wg[NW];
  int b1, above1;
};
constexpr int SM_OFF = ((int)sizeof(Sm) + 15) & ~15;

// Requires: s.h1 / s.h2 zeroed and a __syncthreads after; keys k[E] (element (w, r, lane, j): local index w*E*32 + r*32*VW + lane*VW + j).
template <int E, int VW, bool WAITCP = false, typename Emit>
__device__ __forceinline__ bool cselect(const uint32_t (&k)[E], Sm& s, int stop, int mut, Emit emit) {
  cg::cluster_group cl = cg::this_cluster();
  const int cr = (int)cl.block_rank(), t = threadIdx.x, lane = t & 31, w = t >> 5;
  constexpr int R = E / VW, SB = NB1 / NCTA;
  static_assert(SB <= TH, "slice");
#pragma unroll
  for (int e = 0; e < E; ++e) atomicAdd(&s.h1[k[e] >> LB], 1u);
  cl.sync();  // B1: every CTA's pass-1 histogram complete
  if (stop == 2) return false;
  // slice reduce: CTA cr owns DESCENDING positions [cr*SB, cr*SB + SB); thread t < SB owns bin NB1 - 1 - (cr*SB + t)
  uint32_t v = 0;
  if (t < SB) {
    const int bin = NB1 - 1 - (cr * SB + t);
#pragma unroll
    for (int q = 0; q < NCTA; ++q) v += cl.map_shared_rank(s.h1, q)[bin];
  }
  uint32_t incl = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { const uint32_t x = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += x; }
  if (lane == 31) s.wg[w] = (int)incl;
  __syncthreads();
  uint32_t pre = incl - v, stot = 0;
  for (int q = 0; q < NW; ++q) { const uint32_t x = (uint32_t)s.wg[q]; if (q < w) pre += x; stot += x; }
  if (t < NCTA) cl.map_shared_rank(s.tot, t)[cr] = stot;
  cl.sync();  // B2: slice totals everywhere
  uint32_t above = 0;
  for (int q = 0; q < cr; ++q) above += s.tot[q];
  {
    const uint32_t P = above + pre;
    if (t < SB && P < (uint32_t)K && P + v >= (uint32_t)K) {
      const int b1 = NB1 - 1 - (cr * SB + t);
#pragma unroll
      for (int q = 0; q < NCTA; ++q) { Sm* r = cl.map_shared_rank(&s, q); r->b1 = b1; r->above1 = (int)P; }
    }
  }
  cl.sync();  // B3: (b1, above1) everywhere
  const uint32_t b1 = (uint32_t)s.b1;
  const int above1 = s.above1;
#pragma unroll
  for (int e = 0; e < E; ++e) if ((k[e] >> LB) == b1) atomicAdd(&s.h2[k[e] & 31u], 1u);
  cl.sync();  // B4: every CTA's pass-2 histogram complete
  uint32_t c2 = 0;
#pragma unroll
  for (int q = 0; q < NCTA; ++q) c2 += cl.map_shared_rank(s.h2, q)[31 - lane];
  uint32_t i2 = c2;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { const uint32_t x = __shfl_up_sync(0xffffffffu, i2, o); if (lane >= o) i2 += x; }
  const uint32_t x2 = i2 - c2;
  const unsigned fm = __ballot_sync(0xffffffffu, (above1 + (int)x2 < K) && (above1 + (int)i2 >= K));
  const int src = __ffs(fm) - 1;
  const uint32_t T = (b1 << LB) | (uint32_t)(31 - src);
  const int gtc = above1 + (int)__shfl_sync(0xffffffffu, x2, src);
  const int need = (mut == 2) ? (K - gtc - 1) : (K - gtc);
  if (stop == 3) { cl.sync(); return false; }  // keep the remote h2 reads before any CTA exits
  int g = 0, qn = 0;
#pragma unroll
  for (int e = 0; e < E; ++e) { g += k[e] > T; qn += k[e] == T; }
  g = __reduce_add_sync(0xffffffffu, g);
  qn = __reduce_add_sync(0xffffffffu, qn);
  if (lane == 0) { s.wt[0][w] = g; s.wt[1][w] = qn; }
  __syncthreads();
  if (t < NCTA) {
    int G = 0, Q = 0;
    for (int q = 0; q < NW; ++q) { G += s.wt[0][q]; Q += s.wt[1][q]; }
    int* r = cl.map_shared_rank(&s.cnt[0][0], t);
    r[2 * cr] = G; r[2 * cr + 1] = Q;
  }
  if constexpr (WAITCP) {  // the caller's prefetch (global stage records): complete in this thread, then CTA-wide by a CTA barrier
    cp_async_wait_all();   // (the cluster barrier B5 does not order async copies)
    __syncthreads();
  }
  cl.sync();  // B5: per-CTA counts everywhere (no DSMEM access after this barrier)
  if (stop == 4) return false;
  int rg = 0, rq = 0, qtot = 0;
  for (int q = 0; q < NCTA; ++q) { if (q < cr) { rg += s.cnt[q][0]; rq += s.cnt[q][1]; } qtot += s.cnt[q][1]; }
  for (int q = 0; q < w; ++q) { rg += s.wt[0][q]; rq += s.wt[1][q]; }
  const uint32_t lt = lanemask_lt();
#pragma unroll
  for (int r = 0; r < R; ++r) {
    int pg = rg, pq = rq, tg = 0, tq = 0;
#pragma unroll
    for (int j = 0; j < VW; ++j) {
      const uint32_t kk = k[r * VW + j];
      const uint32_t bg = __ballot_sync(0xffffffffu, kk > T), bq = __ballot_sync(0xffffffffu, kk == T);
      pg += __popc(bg & lt); pq += __popc(bq & lt); tg += __popc(bg); tq += __popc(bq);
    }
#pragma unroll
    for (int j = 0; j < VW; ++j) {
      const uint32_t kk = k[r * VW + j];
      if (kk > T) {
        emit(r * VW + j, pg); ++pg;
      } else if (kk == T) {
        if (mut == 1) {
          const int fe = qtot - 1 - pq;
          if (fe < need) emit(r * VW + j, gtc + (need - 1 - fe));
        } else if (pq < need) {
          emit(r * VW + j, gtc + pq);
        }
        ++pq;
      }
    }
    rg += tg; rq += tq;
  }
  return true;
}

__device__ __forceinline__ void zero(Sm& s) {
  for (int i = threadIdx.x; i < NB1; i += TH) s.h1[i] = 0;
  if (threadIdx.x < 32) s.h2[threadIdx.x] = 0;
}

// local: grid = B * NCTA CTAs, cluster NCTA; CTA cr of request b selects over columns [cr*M, cr*M + M) of this rank's shard (NLOC columns)
template <int SL, int NLOC>
__global__ void __launch_bounds__(TH, 1) local_c(const uint16_t* __restrict__ logits, long long sb, int ldl, int nvalid,
                                                 uint8_t* __restrict__ out, int stop, int mut) {
  constexpr int M = NLOC / NCTA, E = M / TH, VW = 1, CPR = M / 8, RB = rank_bytes(SL);
  static_assert(M % TH == 0 && M % 8 == 0, "shape");
  extern __shared__ __align__(16) unsigned char sm[];
  Sm& s = *reinterpret_cast<Sm*>(sm);
  uint16_t* tile = reinterpret_cast<uint16_t*>(sm + SM_OFF);  // [SL][M]
  cg::cluster_group cl = cg::this_cluster();
  const int cr = (int)cl.block_rank(), b = blockIdx.x / NCTA, t = threadIdx.x, lane = t & 31, w = t >> 5;
  const uint16_t* L = logits + (size_t)b * sb + (size_t)cr * M;
  for (int i = t; i < SL * CPR; i += TH) {
    const int r = i / CPR, c = i - r * CPR;
    cp_async16(tile + r * M + c * 8, L + (size_t)r * ldl + c * 8);
  }
  zero(s);
  cp_async_wait_all();
  __syncthreads();
  uint32_t k[E];
#pragma unroll
  for (int e = 0; e < E; ++e) {
    const int lc = w * (E * 32) + e * 32 + lane;
    uint32_t m = 0;
#pragma unroll
    for (int sl = 0; sl < SL; ++sl) { const uint32_t x = key16(tile[sl * M + lc]); m = x > m ? x : m; }
    k[e] = (cr * M + lc < nvalid) ? m : 0u;
  }
  if (stop == 1) { cl.sync(); if (k[0] == 0xFFFFFFFFu && t == 0) out[0] = 0; return; }
  uint8_t* ob = out + (size_t)b * RB;
  cselect<E, VW>(k, s, stop, mut, [&](int e, int pos) {
    const int lc = w * (E * 32) + e * 32 + lane;
    uint16_t v[8];
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) v[sl] = (sl < SL) ? tile[sl * M + lc] : 0;
    if (SL <= 7) v[7] = (uint16_t)(cr * M + lc);
    uint32_t h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = (uint32_t)v[2 * i] | ((uint32_t)v[2 * i + 1] << 16);
    *reinterpret_cast<uint4*>(ob + REC_OFF + (size_t)pos * 16) = make_uint4(h[0], h[1], h[2], h[3]);
    reinterpret_cast<uint16_t*>(ob + KEY_OFF)[pos] = (uint16_t)k[e];
    if (SL == 8) reinterpret_cast<uint16_t*>(ob + COL_OFF)[pos] = (uint16_t)(cr * M + lc);
  });
}

// global: gathered [TPN][B][rank_bytes(SL)] -> ids [B][K] int64, scores [B][SL][K]; CTA cr owns candidates [cr*M, cr*M + M)
template <int SL, int TPN>
__global__ void __launch_bounds__(TH, 1) global_c(const uint8_t* __restrict__ g, int B, int vstride, int64_t* __restrict__ oid,
                                                  uint16_t* __restrict__ osc, int stop, int mut) {
  constexpr int NG = TPN * K, M = NG / NCTA, E = M / TH, VW = E < 8 ? E : 8, R = E / VW, RB = rank_bytes(SL);
  static_assert(M % TH == 0 && E % VW == 0 && K % (E * 32) == 0, "shape");
  extern __shared__ __align__(16) unsigned char sm[];
  Sm& s = *reinterpret_cast<Sm*>(sm);
  uint4* srec = reinterpret_cast<uint4*>(sm + SM_OFF);                    // v3b: this CTA's M records, prefetched (cp.async) under the select
  uint16_t* scol = reinterpret_cast<uint16_t*>(sm + SM_OFF + M * 16);     // SL == 8: their columns
  cg::cluster_group cl = cg::this_cluster();
  const int cr = (int)cl.block_rank(), b = blockIdx.x / NCTA, t = threadIdx.x, lane = t & 31, w = t >> 5;
  for (int i = t; i < M; i += TH) {
    const int el = cr * M + i, rk = el / K, p = el - rk * K;
    cp_async16(srec + i, g + ((size_t)rk * B + b) * RB + REC_OFF + (size_t)p * 16);
  }
  if (SL == 8) {
    for (int i = t; i < M / 8; i += TH) {
      const int el = cr * M + i * 8, rk = el / K, p = el - rk * K;
      cp_async16(scol + i * 8, g + ((size_t)rk * B + b) * RB + COL_OFF + (size_t)p * 2);
    }
  }
  uint32_t k[E];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int i0 = cr * M + w * (E * 32) + r * (32 * VW) + lane * VW;
    const int rk = i0 / K, p0 = i0 - rk * K;
    const uint16_t* kp = reinterpret_cast<const uint16_t*>(g + ((size_t)rk * B + b) * RB + KEY_OFF) + p0;
    if constexpr (VW == 8) {
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(kp));
      const uint32_t h[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 8; ++j) k[r * 8 + j] = (h[j >> 1] >> ((j & 1) * 16)) & 0xFFFFu;
    } else if constexpr (VW == 4) {
      const uint2 v = __ldg(reinterpret_cast<const uint2*>(kp));
      const uint32_t h[2] = {v.x, v.y};
#pragma unroll
      for (int j = 0; j < 4; ++j) k[r * 4 + j] = (h[j >> 1] >> ((j & 1) * 16)) & 0xFFFFu;
    } else {
      static_assert(VW == 8 || VW == 4, "VW");
    }
  }
  zero(s);
  __syncthreads();
  if (stop == 1) { cp_async_wait_all(); cl.sync(); if (k[0] == 0xFFFFFFFFu && t == 0) oid[0] = 0; return; }
  const bool full = cselect<E, VW, true>(k, s, stop, mut, [&](int e, int pos) {
    const int r = e / VW, j = e % VW;
    const int li = w * (E * 32) + r * (32 * VW) + lane * VW + j, el = cr * M + li, rk = el / K;
    const uint4 rec = srec[li];
    const uint32_t h[4] = {rec.x, rec.y, rec.z, rec.w};
    const int col = (SL == 8) ? (int)scol[li] : (int)(h[3] >> 16);
    oid[(size_t)b * K + pos] = (int64_t)rk * vstride + col;
#pragma unroll
    for (int sl = 0; sl < SL; ++sl) osc[((size_t)b * SL + sl) * K + pos] = (uint16_t)(h[sl >> 1] >> ((sl & 1) * 16));
  });
  if (!full) cp_async_wait_all();  // ablation exits: no CTA leaves with copies in flight
}

template <typename Kern, typename... Args>
int launch_cluster(Kern kern, int B, int smem, cudaStream_t st, Args... args) {
  if (int e = (int)cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)) return 1000 + e;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * NCTA); cfg.blockDim = dim3(TH); cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = NCTA; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  if (int e = (int)cudaLaunchKernelEx(&cfg, kern, args...)) return 2000 + e;
  return (int)cudaGetLastError();
}
}  // namespace d2c

// v3 exports: tpn in {4, 8, 16} (shard NLOC = 163840 / tpn columns), SL in {3..8}. v3e (DV2R1.14, 11-23): SL 3-6 added for the MID / HT
// drafted counts (K 3-6; MID K 5 declined before: 'd2 shape decline: corrected=5', V2MDRY-c); the SL <= 7 record layout is unchanged
// (16 B: SL scores, zeros, the u16 column in half 7), so every SL <= 7 instance is the same code with a shorter slot loop.
extern "C" int d2v3_local(int SL, int tpn, const void* logits, long long sb, int ldl, int nvalid, void* out, int B, cudaStream_t st,
                          int stop, int mut) {
  const int nloc = 163840 / (tpn > 0 ? tpn : 1);
  if (nvalid < d2v2::K || nvalid > nloc || ldl < nloc || (ldl & 7) || ((uintptr_t)logits & 15) || ((uintptr_t)out & 15) || (sb & 7)) return -1;
  const int smem = d2c::SM_OFF + SL * (nloc / d2c::NCTA) * 2;
#define LC_(S, N)                                                                                                                  \
  return d2c::launch_cluster(d2c::local_c<S, N>, B, smem, st, (const uint16_t*)logits, sb, ldl, nvalid, (uint8_t*)out, stop, mut)
#define LCN_(S) if (SL == S && tpn == 16) LC_(S, 10240); if (SL == S && tpn == 8) LC_(S, 20480); if (SL == S && tpn == 4) LC_(S, 40960);
  LCN_(3) LCN_(4) LCN_(5) LCN_(6) LCN_(7) LCN_(8)
#undef LCN_
#undef LC_
  return -2;
}
extern "C" int d2v3_global(int SL, int tpn, const void* gb, int B, int vstride, void* oid, void* osc, cudaStream_t st, int stop, int mut) {
  if (((uintptr_t)gb & 15)) return -1;
  const int Mg = tpn * d2v2::K / d2c::NCTA;
  const int smem = d2c::SM_OFF + Mg * 16 + (SL == 8 ? Mg * 2 : 0);
#define GC_(S, N)                                                                                                                  \
  return d2c::launch_cluster(d2c::global_c<S, N>, B, smem, st, (const uint8_t*)gb, B, vstride, (int64_t*)oid, (uint16_t*)osc, stop, mut)
#define GCN_(S) if (SL == S && tpn == 16) GC_(S, 16); if (SL == S && tpn == 8) GC_(S, 8); if (SL == S && tpn == 4) GC_(S, 4);
  GCN_(3) GCN_(4) GCN_(5) GCN_(6) GCN_(7) GCN_(8)
#undef GCN_
#undef GC_
  return -2;
}
extern "C" int d2v3_version() { return 4; }  // v3e: SL 3..8  // v3b (21:4x): global stage prefetches its CTA's records into SMEM (cp.async) before the select
