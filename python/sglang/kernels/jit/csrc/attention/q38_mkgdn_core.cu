// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Adapted from TensorRT-LLM (Apache-2.0, NVIDIA): tensorrt_llm/_torch/modules/fla/q35_gdn_core.py
// (q35_gdn_core: work split, MMA fragments and PDL placement), on SGLang's ReplaySSM circular ring
// (python/sglang/kernels/ops/attention/linear/gdn_replayssm_spec_decode.py,
// gdn_replayssm_spec_circular_kernel) and gated RMSNorm (kernels/ops/attention/fla/layernorm_gated.py).
//
// FN adaptation of Q35 source @5474b2cdbc61; sigmoid gate / BF16 output.
// The ReplaySSM verify of a GDN target-verify step (the circular ring's non-flush rows) and its gated
// RMSNorm writing out_proj's BF16 input, in one launch: one CTA per (request, value head), 4
// warps, warp w owns the value columns 32w .. 32w + 31. Products run as mma.m16n8k16 (BF16 in, FP32
// accumulate) on the normalized q / k rows and the checkpoint rows; the forward substitution, the
// intra-step output and the norm run in FP32. The BF16 roundings of SGLang's kernels are kept
// (normalized q, key high / low parts, update high / low parts, the replay output before the norm,
// the final BF16 norm/gate output); FP32 sums run in other orders (numeric).
//
// PDL: before griddepcontrol.wait the kernel reads only data of earlier steps or static data (indices,
// ring cursors, the checkpoint rows, A_log / dt_bias / norm weight); every global store
// and every read of the step's activations (q / k / v, z, a, b) follows the wait. The commit that writes the
// ring cursors and checkpoint rows must stay out of this launch's PDL window (it runs in the previous round).
//
// Defines: TT (rows a request), HK / HV (key / value heads), NORM_F32 (FP32 norm weight), TRIGGER (2: release dependents at entry, 0: at exit),
// STORE_O (also store the BF16 replay output, checks only), EARLY_HIST (1: the committed history -- keys, log-decays,
// update vectors and their decays -- before the wait, held there; the same arithmetic, the same bits), FLAT_STORES
// (1: the ring entries and BF16 outputs computed first and only their stores predicated, one low-part test, the update
// vectors stored after the output; the same bits).
// FUSE_OUT (GDN2 R1): the out_proj GEMM in this launch. Grid = requests x FO_G channel groups x HV heads; a cluster
// spans the HV heads of one (request, group). Each CTA runs its head's core (ring / state / o_out writes only in group
// 0, so the state is the same bits), multiplies its BF16 normalized rows by its W_out slice [OUT_N / FO_G, VD] (copied
// to smem before the wait) with mma.m16n8k16 (fp32), and sends each 16-channel m-tile partial by st.async to the
// cluster CTA owning that m-tile, which sums the HV heads in head order and stores y (one BF16 rounding). PUB also
// stores y (-0.0 as +0.0) into the 3 peers' TP-sum slots (AR1 SR contract; all stores after griddepcontrol.wait).

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;

#define KD 128
#define VD 128
#define RING 16
#ifndef MINB
#define MINB 1  // resident CTAs an SM the registers are capped for
#endif
#ifndef EARLY_HIST
#define EARLY_HIST 0
#endif
#ifndef FLAT_STORES
#define FLAT_STORES 0
#endif
#ifndef NW
#define NW 4  // warps; each owns VD / NW value columns as MT m16 tiles
#endif
#ifndef VROWS
#define VROWS 128
#endif
#define MT (VROWS / (16 * NW))
#if FUSED_NORM && VROWS != 128
#error full-head RMS requires VROWS=128
#endif
#define FULL 0xffffffffu
#ifndef FUSE_OUT
#define FUSE_OUT 0
#endif
#ifndef PUB
#define PUB 0
#endif
#ifndef FO_NRM
#define FO_NRM 0  // FUSE_OUT checks only: also store the normalized rows to y
#endif
#if FUSE_OUT
#ifndef OUT_N
#define OUT_N 2560
#endif
#define FO_NSL (OUT_N / FO_G)          // channels of one group
#define FO_MT (FO_NSL / 16)            // m16 tiles of one group
#define FO_OWN ((FO_MT + HV - 1) / HV) // most m-tiles one cluster CTA owns
#define FO_YS (VD + 8)                 // sY row (BF16), padded against bank conflicts
#define FO_TP (TT > 4 ? 8 : 4)         // token columns of one m-tile partial (TT 5-8: the whole n8)
#define FO_PS (16 * FO_TP)             // floats of one m-tile partial [16 channels][FO_TP]
#ifndef FO_TMA
#define FO_TMA 0
#endif
#ifndef FO_L2
#define FO_L2 0
#endif
#if FO_L2 && FO_TMA
#error FO_L2 keeps W_out out of shared memory: no FO_TMA
#endif
// FO_L2: W_out never staged in smem (so the CTA fits beside a front CTA): its slice is prefetched to L2 before the PDL
// wait and the A fragments are loaded from global, 16 B per row and k-chunk, k permuted within each 32-chunk
#define FO_WB (FO_L2 ? 0 : FO_NSL * VD * 2)
#if FO_TMA
// FO_TMA: the W slice by 2D TMA (tensor map wmap, 128B swizzle): two 64-column halves [FO_NSL][64], row boxes of FO_BR,
// issued by one thread before the PDL wait on its own mbarrier, so the state loads and the threads are not held up
#define FO_BR (FO_NSL > 256 ? FO_NSL / 2 : FO_NSL)
#if FO_NSL % FO_BR || FO_BR % 8
#error FO_TMA needs whole 8-row boxes
#endif
#define FO_WADDR(row, ch) ((((ch) >> 3) * FO_NSL + (row)) * 128 + ((((ch) & 7) ^ ((row) & 7)) << 4))
#else
#define FO_WADDR(row, ch) ((row) * VD * 2 + (((ch) ^ ((row) & 7)) << 4))
#endif
#if FO_NSL % 16 || VROWS != 128 || !FUSED_NORM || FLAT_STORES || TT > 8
#error FUSE_OUT needs 16-channel tiles, full heads, the fused norm, TT <= 8
#endif
#endif

struct alignas(16) U4 { u32 x, y, z, w; };

struct Params {
  const u16* x;          // convolved q | k | v rows
  long long x_stride;
  const u16* z;          // gate rows: z + row * z_stride + hv * VD
  long long z_stride;
  const u16* a;
  const u16* b;
  long long ab_stride;
  const float* A_log;
  const void* dt_bias;
  const u16* state;      // [slots, HV, V, K]
  long long state_slot;
  u16* ring_d;           // [slots, HV, RING, V]
  long long d_slot;
  u16* ring_k;           // [slots, HK, RING, K]
  long long k_slot;
  float* ring_g;         // [slots, HV, RING]
  long long g_slot;
  u16* ring_dlo;         // update low parts (layout of ring_d), or null
  long long dlo_slot;
  u16* ring_klo;         // key low parts (layout of ring_k), or null
  long long klo_slot;
  const void* state_indices;
  const void* replay_indices;
  int state_index64;     // int64 (else int32) state / replay indices
  int replay_index64;
  const int* write_pos;
  const int* cache_base;
  const signed char* is_flush;
  const void* norm_w;
  const float* scale;
  float eps;
  float qscale;
  u16* y;                 // BF16 out_proj input [rows, HV * V]
  long long y_stride;
  u16* o_out;            // [rows, HV, V] replay output (STORE_O)
  long long* prof;       // PROF: clock64 stamps [cta][warp][8]
  const u16* wout;       // FUSE_OUT: out_proj weight [OUT_N, HV * VD], row stride wout_stride
  long long wout_stride;
  u16* yo;               // FUSE_OUT: out_proj output [rows, OUT_N]
  long long yo_stride;
  u16* pub0;             // PUB: the 3 peers' TP-sum slots, laid out as yo
  u16* pub1;
  u16* pub2;
};

__device__ __forceinline__ float bflo(u32 x) { return __int_as_float(x << 16); }
__device__ __forceinline__ float bfhi(u32 x) { return __int_as_float(x & 0xffff0000u); }
__device__ __forceinline__ float bf2f(u16 x) { return __int_as_float(((u32)x) << 16); }
__device__ __forceinline__ u16 f2bf(float x) {
  u16 r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float bfround(float x) { return bf2f(f2bf(x)); }
__device__ __forceinline__ u32 pack2(float lo, float hi) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ u32 word(const U4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ U4 ld16(const void* p) { return *reinterpret_cast<const U4*>(p); }
__device__ __forceinline__ void st16(void* p, U4 v) { *reinterpret_cast<U4*>(p) = v; }
__device__ __forceinline__ U4 zero4() { U4 z; z.x = z.y = z.z = z.w = 0u; return z; }
__device__ __forceinline__ float rcp_rn(float x) {
  float r;
  asm("div.rn.f32 %0, 0f3F800000, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ u8 f2e4m3(float x) {
  u16 r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, 0f00000000, %1;" : "=h"(r) : "f"(x));
  return (u8)(r & 0xff);
}
__device__ __forceinline__ float pick8(const float (&a)[8], int i) {
  float r = a[0];
#pragma unroll
  for (int k = 1; k < 8; ++k) r = (i == k) ? a[k] : r;
  return r;
}
__device__ __forceinline__ void mma16816(float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// K-reduction of 128-wide rows: A = rows r (rows r + 8 zero), B = 8 rows as columns. Lane (r, q) holds the
// elements [32 c + 8 q, + 8) of its row in chunk c; k-step 2c + e takes words (2e, 2e + 1) of both operands.
__device__ __forceinline__ void kred(float (&acc)[4], const U4 (&A)[4], const U4 (&B)[4]) {
#pragma unroll
  for (int c = 0; c < 4; ++c)
#pragma unroll
    for (int e = 0; e < 2; ++e)
      mma16816(acc, word(A[c], 2 * e), 0u, word(A[c], 2 * e + 1), 0u, word(B[c], 2 * e), word(B[c], 2 * e + 1));
}
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
#if FUSE_OUT
__device__ __forceinline__ u32 mapa_u32(u32 a, int rank) {
  u32 r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_async2(u32 a, float x, float y, u32 bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
               :: "r"(a), "f"(x), "f"(y), "r"(bar) : "memory");
}
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ void ldsm4(u32 (&a)[4], u32 addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
// bounded: traps after ~2^31 clocks (~1 s) instead of spinning forever
__device__ __forceinline__ void mbar_wait0(u32 bar) {
  const long long t0 = clock64();
  u32 done = 0;
  while (!done) {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }"
                 : "=r"(done) : "r"(bar) : "memory");
    if (!done && clock64() - t0 > (1ll << 31)) asm volatile("trap;");
  }
}
// two adjacent channels of y and of the published copies (the SR readers treat a -0.0 lane as not-ready)
__device__ __forceinline__ void fo_store2(const Params& p, long long off, u32 v) {
  *reinterpret_cast<u32*>(p.yo + off) = v;
#if PUB
  if ((v & 0xffffu) == 0x8000u) v &= 0xffff0000u;
  if ((v >> 16) == 0x8000u) v &= 0xffffu;
  *reinterpret_cast<u32*>(p.pub0 + off) = v;
  *reinterpret_cast<u32*>(p.pub1 + off) = v;
  *reinterpret_cast<u32*>(p.pub2 + off) = v;
#endif
}
#endif
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

// Holds the loads that `dep` reads (one word of each) ahead of griddepcontrol.wait, which ptxas may otherwise sink
// them below; `never` is a launch constant that is never 0.
__device__ __forceinline__ void pin_before_wait(u32 dep, unsigned long long never) {
  asm volatile("{ .reg .pred a, b; setp.eq.u64 a, %1, 0; setp.eq.u32 b, %0, 1; and.pred a, a, b; @a trap; }"
               :: "r"(dep), "l"(never) : "memory");
}


__device__ __forceinline__ long long load_index(const void* p, int i, bool i64) {
  return i64 ? reinterpret_cast<const long long*>(p)[i] : (long long)reinterpret_cast<const int*>(p)[i];
}

#ifndef PROF
#define PROF 0
#endif
#if PROF
// PROF_GT (micro builds): %globaltimer (ns, comparable across SMs) instead of clock64
__device__ __forceinline__ long long prof_time() {
#ifdef PROF_GT
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return (long long)t;
#else
  return clock64();
#endif
}
#ifdef PROF_GT
// the timer read predicated on a test of `dep`: stamped once dep is available
__device__ __forceinline__ long long prof_time_after(float dep) {
  unsigned long long t;
  asm volatile("{ .reg .pred p; setp.ne.f32 p, %1, 0f7F7FFFFF; @p mov.u64 %0, %%globaltimer; "
               "@!p mov.u64 %0, %%globaltimer; }" : "=l"(t) : "f"(dep));
  return (long long)t;
}
#define STAMP(i, dep) do { if (lane == 0) st_[i] = prof_time_after((float)(dep)); } while (0)
#else
#define STAMP(i, dep) do { if (lane == 0) { asm volatile("" ::"f"((float)(dep))); st_[i] = prof_time(); } } while (0)
#endif
#else
#define STAMP(i, dep) do { } while (0)
#endif

// MINB 3: three CTAs an SM (168 registers, no spill), for grids past two waves of two an SM
struct __align__(64) TMap { unsigned long long v[16]; };
extern "C" __global__ void __launch_bounds__(NW * 32, MINB) q38_mkgdn_core(const Params p
#if FUSE_OUT && FO_TMA
                                                                            , const __grid_constant__ TMap wmap
#endif
) {
  constexpr int GRP = HV / HK;
  const int cta = blockIdx.x;
#if FUSE_OUT
  const int hv = cta % HV;  // == cluster rank
  const int grp = (cta / HV) % FO_G;
  const int n = cta / (HV * FO_G);
  const int slice = 0;
  const bool own_state = grp == 0;
#else
  const int slice = cta % (VD / VROWS);
  const int head_cta = cta / (VD / VROWS);
  const int n = head_cta / HV;
  const int hv = head_cta - n * HV;
  const bool own_state = true;
#endif
  const int hk = hv / GRP;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = lane >> 2;
  const int q = lane & 3;
  const int vb = slice * VROWS + warp * 16 * MT;
  const int t0 = 2 * q;
  const int t1 = 2 * q + 1;
  const long long row0 = (long long)n * TT;

  __shared__ float s_A[8][8];    // A[s][t] = beta_s e^{G_s - G_t} k_s.k_t, s > t
  __shared__ float s_F[8][8];    // F[s][t] = e^{G_t - G_s} k_s.q_t, s <= t
  __shared__ u32 s_sc[2][2][32]; // history scores (q / k, history tile) as BF16 B fragments
  __shared__ float s_norm[NW][8];

#if PROF
#ifndef PROF_N
#define PROF_N 8
#endif
  long long st_[PROF_N];
#pragma unroll
  for (int i = 0; i < PROF_N; ++i) st_[i] = 0;
  st_[0] = prof_time();
#ifdef PROF_MIX
  // clock64 stamps; %globaltimer at entry / end in the last two slots (cycle rate, cross-SM order)
  { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); st_[PROF_N - 2] = (long long)t; }
#endif
#endif
#if TRIGGER == 2
  pdl_launch();
#endif
  // ---------------- before the wait: earlier-step and static data ----------------
  const long long slot = load_index(p.state_indices, n, p.state_index64 != 0);
  bool live = slot >= 0;
  // the checkpoint rows first: they depend on the state index only
  const u16* sp = p.state + (live ? slot : 0) * p.state_slot + (long long)hv * VD * KD;
  U4 H[MT][2][4];  // checkpoint rows v = vb + 16 m + 8 h + r: [m-tile][half][chunk]
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        H[m][h][c] = live ? ld16(sp + (vb + 16 * m + 8 * h + r) * KD + 32 * c + 8 * q) : zero4();
#if FUSE_OUT
#if FO_TMA
  extern __shared__ __align__(1024) unsigned char fo_raw[];
  unsigned char* fo_smem = fo_raw + ((1024u - (smem_u32(fo_raw) & 1023u)) & 1023u);  // 128B-swizzle boxes: 1 KB
#else
  extern __shared__ __align__(128) unsigned char fo_smem[];
#endif
  u16* sW = reinterpret_cast<u16*>(fo_smem);                                  // [FO_NSL][VD], 16 B chunks XOR row
  u16* sY = reinterpret_cast<u16*>(fo_smem + FO_WB);                          // [8][FO_YS]
  float* sRed = reinterpret_cast<float*>(fo_smem + FO_WB + 8 * FO_YS * 2);     // [FO_OWN][HV][64]
  unsigned long long* fo_bar = reinterpret_cast<unsigned long long*>(sRed + FO_OWN * HV * FO_PS);
  unsigned long long* w_bar = fo_bar + 1;  // FO_TMA: the W slice landed
  const int nmine = hv < FO_MT ? (FO_MT - 1 - hv) / HV + 1 : 0;  // m-tiles hv, hv + HV, ... this CTA sums
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(fo_bar)) : "memory");
#if FO_TMA
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(w_bar)) : "memory");
#endif
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (nmine)
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                   :: "r"(smem_u32(fo_bar)), "r"(nmine * HV * FO_PS * 4) : "memory");
#if FO_TMA
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_u32(w_bar)), "r"(FO_NSL * VD * 2) : "memory");
#pragma unroll
    for (int b = 0; b < 2 * (FO_NSL / FO_BR); ++b) {
      const int half = b & 1, rb = b >> 1;
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
                   " [%0], [%1, {%2, %3}], [%4];"
                   :: "r"(smem_u32(sW) + (u32)((half * FO_NSL + rb * FO_BR) * 128)),
                      "l"(reinterpret_cast<unsigned long long>(&wmap)), "r"(hv * VD + half * 64),
                      "r"(grp * FO_NSL + rb * FO_BR), "r"(smem_u32(w_bar)) : "memory");
    }
#endif
  }
#if FO_L2
  {
    const u16* ws = p.wout + (long long)grp * FO_NSL * p.wout_stride + hv * VD;
    for (int i = tid; i < FO_NSL * 2; i += NW * 32)  // two 128 B lines per row
      asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(ws + (i >> 1) * p.wout_stride + (i & 1) * 64));
  }
#elif !FO_TMA
  {
    const u16* ws = p.wout + (long long)grp * FO_NSL * p.wout_stride + hv * VD;
    for (int i = tid; i < FO_NSL * 16; i += NW * 32) {
      const int row = i >> 4, c = i & 15;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                   :: "r"(smem_u32(sW + row * VD + ((c ^ (row & 7)) << 3))), "l"(ws + row * p.wout_stride + (c << 3))
                   : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
#endif
  cluster_arrive();
#endif
  long long rid = 0;
  int wp = 0, base = 0;
  if (live) {
    rid = load_index(p.replay_indices, n, p.replay_index64 != 0);
    wp = p.write_pos[rid];
    base = p.cache_base[rid];
    live = p.is_flush[rid] == 0;
  }
  if (!live) {
    // padding (or a flush row, which the verify never sees): zeros for out_proj
    pdl_wait();
#if FUSE_OUT
    // the whole cluster is this request: each owner stores zeros for its m-tiles (out_proj of zero rows)
    cluster_wait();
#if FO_TMA
    mbar_wait0(smem_u32(w_bar));  // no TMA write in flight into an exiting CTA
#else
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
    for (int e = tid; e < nmine * 8 * FO_TP; e += NW * 32) {
      const int mt = (e / (8 * FO_TP)) * HV + hv, j = e % (8 * FO_TP);
      if (j % FO_TP < TT)
        fo_store2(p, (row0 + j % FO_TP) * p.yo_stride + grp * FO_NSL + mt * 16 + (j / FO_TP) * 2, 0u);
    }
#if FO_NRM
    for (int t = 0; t < TT && tid < VROWS && own_state; ++t) p.y[(row0 + t) * p.y_stride + hv * VD + tid] = 0;
#endif
    return;
#endif
    for (int t = 0; t < TT && tid < VROWS; ++t) {
      p.y[(row0 + t) * p.y_stride + hv * VD + slice * VROWS + tid] = 0;
#if STORE_O
      p.o_out[((row0 + t) * HV + hv) * VD + tid] = 0;
#endif
    }
    return;
  }
  const float negAexp = -__expf(p.A_log[hv]);
#if DT_BF16
  const float dtb = bf2f(reinterpret_cast<const u16*>(p.dt_bias)[hv]);
#else
  const float dtb = reinterpret_cast<const float*>(p.dt_bias)[hv];
#endif
#if FUSED_NORM
  float nw[MT][2];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int v = vb + 16 * m + 8 * h + r;
#if NORM_F32
      nw[m][h] = reinterpret_cast<const float*>(p.norm_w)[v];
#else
      nw[m][h] = bf2f(reinterpret_cast<const u16*>(p.norm_w)[v]);
#endif
    }
#endif
  const float rscale = 1.f;
#if EARLY_HIST
  // the committed history (ring entries j < wp, written by earlier steps; this step writes j >= wp): the history keys
  // of warps 2 / 3, and every lane's update-vector A fragments with their decays (the post-sync block's arithmetic)
  U4 KHe[2][4];
  u32 hist_a[MT][4];
  float hist_td = 0.f;
  {
    u32 dep = 0;
#pragma unroll
    for (int jt = 0; jt < 2; ++jt)
#pragma unroll
      for (int c = 0; c < 4; ++c) KHe[jt][c] = zero4();
    if ((warp == 2 || warp == 3) && wp > 0) {
#pragma unroll
      for (int jt = 0; jt < 2; ++jt) {
        const int j = 8 * jt + r;
        const u16* kh = p.ring_k + rid * p.k_slot + ((long long)hk * RING + ((base + j) & (RING - 1))) * KD;
#pragma unroll
        for (int c = 0; c < 4; ++c) KHe[jt][c] = j < wp ? ld16(kh + 32 * c + 8 * q) : zero4();
      }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int i = 0; i < 4; ++i) hist_a[m][i] = 0u;
    if (wp > 0) {
      float gj = 0.f;
      if (lane < RING && lane < wp) gj = p.ring_g[rid * p.g_slot + hv * RING + ((base + lane) & (RING - 1))];
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const float o = __shfl_up_sync(FULL, gj, d);
        if (lane >= d) gj += o;
      }
      const float gtot = __shfl_sync(FULL, gj, 31);
      const int jj[4] = {2 * q, 2 * q + 1, 2 * q + 8, 2 * q + 9};
      float dec[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float pj = __shfl_sync(FULL, gj, jj[i]);
        dec[i] = jj[i] < wp ? __expf(gtot - pj) : 0.f;
      }
      hist_td = __expf(gtot);
      const u16* dp = p.ring_d + rid * p.d_slot + (long long)hv * RING * VD;
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        float e[2][4];  // [half][j index i]
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int i = 0; i < 4; ++i)
            e[h][i] = jj[i] < wp
                          ? bf2f(dp[((base + jj[i]) & (RING - 1)) * VD + vb + 16 * m + 8 * h + r]) * dec[i]
                          : 0.f;
        hist_a[m][0] = pack2(e[0][0], e[0][1]);
        hist_a[m][1] = pack2(e[1][0], e[1][1]);
        hist_a[m][2] = pack2(e[0][2], e[0][3]);
        hist_a[m][3] = pack2(e[1][2], e[1][3]);
        dep ^= hist_a[m][0] ^ hist_a[m][3];
      }
    }
#pragma unroll
    for (int jt = 0; jt < 2; ++jt)
#pragma unroll
      for (int c = 0; c < 4; ++c) dep ^= KHe[jt][c].x;
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int h = 0; h < 2; ++h) dep ^= H[m][h][0].x;
    pin_before_wait(dep, (unsigned long long)p.write_pos);
  }
#endif

  STAMP(1, bflo(H[1][1][3].w) + bflo(H[0][0][0].x) + rscale);
  // ---------------- the wait: the step's activations from here on ----------------
  pdl_wait();
  STAMP(2, 0.f);

  const u16* xr = p.x + (row0 + (r < TT ? r : 0)) * p.x_stride;
  const bool rowok = r < TT;
  const bool ok0 = t0 < TT, ok1 = t1 < TT;
  // every activation load is issued here, right after the wait
  U4 QN[4], KR[4];  // normalized q (BF16) and raw k rows; rows r >= TT zero
  U4 QR[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    QR[c] = rowok ? ld16(xr + hk * KD + 32 * c + 8 * q) : zero4();
    KR[c] = rowok ? ld16(xr + HK * KD + hk * KD + 32 * c + 8 * q) : zero4();
  }
  // v / z of this lane's (v, t): [m][(h, t)] = (h0, t0), (h0, t1), (h1, t0), (h1, t1)
  u16 vr[MT][4], zr[MT][4];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int v = vb + 16 * m + 8 * h + r;
      const u16* xv = p.x + 2 * HK * KD + hv * VD + v;

      vr[m][2 * h] = ok0 ? xv[(row0 + t0) * p.x_stride] : (u16)0;
      vr[m][2 * h + 1] = ok1 ? xv[(row0 + t1) * p.x_stride] : (u16)0;
#if FUSED_NORM
      const u16* zv = p.z + hv * VD + v;
      zr[m][2 * h] = ok0 ? zv[(row0 + t0) * p.z_stride] : (u16)0;
      zr[m][2 * h + 1] = ok1 ? zv[(row0 + t1) * p.z_stride] : (u16)0;
#endif
    }
  u16 ar = 0, br_ = 0;
  if (lane < TT) {
    ar = p.a[(row0 + lane) * p.ab_stride + hv];
    br_ = p.b[(row0 + lane) * p.ab_stride + hv];
  }
  float kmul;       // 1 / |k_r|
  {
    float sq[4] = {0.f, 0.f, 0.f, 0.f}, sk[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const u32 wq = word(QR[c], i), wk = word(KR[c], i);
        sq[i] += bflo(wq) * bflo(wq) + bfhi(wq) * bfhi(wq);
        sk[i] += bflo(wk) * bflo(wk) + bfhi(wk) * bfhi(wk);
      }
    float sqs = (sq[0] + sq[1]) + (sq[2] + sq[3]), sks = (sk[0] + sk[1]) + (sk[2] + sk[3]);
    sqs += __shfl_xor_sync(FULL, sqs, 1);
    sks += __shfl_xor_sync(FULL, sks, 1);
    sqs += __shfl_xor_sync(FULL, sqs, 2);
    sks += __shfl_xor_sync(FULL, sks, 2);
    const float qmul = rowok ? (1.0f / sqrtf(sqs + 1e-6f)) * p.qscale : 0.f;
    kmul = rowok ? 1.0f / sqrtf(sks + 1e-6f) : 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      QN[c].x = pack2(bflo(QR[c].x) * qmul, bfhi(QR[c].x) * qmul);
      QN[c].y = pack2(bflo(QR[c].y) * qmul, bfhi(QR[c].y) * qmul);
      QN[c].z = pack2(bflo(QR[c].z) * qmul, bfhi(QR[c].z) * qmul);
      QN[c].w = pack2(bflo(QR[c].w) * qmul, bfhi(QR[c].w) * qmul);
    }
  }
  const float km0 = __shfl_sync(FULL, kmul, 4 * t0), km1 = __shfl_sync(FULL, kmul, 4 * t1);
  STAMP(3, km0 + bflo(QN[3].w));
  // gates of token = lane, cumulative log-decay by an 8-lane scan
  float gl = 0.f, beta = 0.f;
  if (lane < TT) {
    const float xg = bf2f(ar) + dtb;
    const float spl = xg <= 20.f ? __logf(1.f + __expf(xg)) : xg;
    gl = negAexp * spl;
    beta = __fdividef(1.f, 1.f + __expf(-bf2f(br_)));
  }
  // the norm's sigmoid(z) gate, here so that z arrives while the products run
#if FUSED_NORM
  float zg[MT][4];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float zv = bf2f(zr[m][i]);
      zg[m][i] = __fdividef(1.f, 1.f + __expf(-zv));
    }
#endif
  float Gv = gl;
#pragma unroll
  for (int d = 1; d < 8; d <<= 1) {
    const float o = __shfl_up_sync(FULL, Gv, d);
    if (lane >= d) Gv += o;
  }
  const float Gt0 = __shfl_sync(FULL, Gv, t0), Gt1 = __shfl_sync(FULL, Gv, t1);
  const float bt0 = __shfl_sync(FULL, beta, t0), bt1 = __shfl_sync(FULL, beta, t1);
  const float Gr = __shfl_sync(FULL, Gv, r), br = __shfl_sync(FULL, beta, r);
  const float eG0 = __expf(Gt0), eG1 = __expf(Gt1);

  // checkpoint products (all warps): rows v, columns = tokens; the key product on raw rows, scaled by 1/|k_t|
  float HQ[MT][4], HKs[MT][4];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
#pragma unroll
    for (int i = 0; i < 4; ++i) HQ[m][i] = HKs[m][i] = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const u32 a0 = word(H[m][0][c], 2 * e), a1 = word(H[m][1][c], 2 * e);
        const u32 a2 = word(H[m][0][c], 2 * e + 1), a3 = word(H[m][1][c], 2 * e + 1);
        mma16816(HKs[m], a0, a1, a2, a3, word(KR[c], 2 * e), word(KR[c], 2 * e + 1));
        mma16816(HQ[m], a0, a1, a2, a3, word(QN[c], 2 * e), word(QN[c], 2 * e + 1));
      }
    HKs[m][0] *= km0;
    HKs[m][1] *= km1;
    HKs[m][2] *= km0;
    HKs[m][3] *= km1;
  }
  // this step's ring entries at (base + wp + t) mod RING, t < TT, wp + t < RING: keys (warp 2) and
  // log-decays (warp 3) now, while warps 0 / 1 finish the head-common products; updates at the end
  if (slice == 0 && own_state && warp == 3 && lane < TT && wp + lane < RING)
    p.ring_g[rid * p.g_slot + hv * RING + ((base + wp + lane) & (RING - 1))] = gl;
  if (slice == 0 && own_state && warp == 2 && hv % GRP == 0 && r < TT && wp + r < RING) {
    const long long off = ((long long)hk * RING + ((base + wp + r) & (RING - 1))) * KD;
    u16* kp = p.ring_k + rid * p.k_slot + off;
    u16* klp = p.ring_klo ? p.ring_klo + rid * p.klo_slot + off : nullptr;
#if FLAT_STORES
    U4 vh[4], vl[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      u32 kh[4], kl[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const u32 wk = word(KR[c], i);
        const float k0 = bflo(wk) * kmul, k1 = bfhi(wk) * kmul;
        kh[i] = pack2(k0, k1);
        kl[i] = pack2(k0 - bflo(kh[i]), k1 - bfhi(kh[i]));
      }
      vh[c].x = kh[0]; vh[c].y = kh[1]; vh[c].z = kh[2]; vh[c].w = kh[3];
      vl[c].x = kl[0]; vl[c].y = kl[1]; vl[c].z = kl[2]; vl[c].w = kl[3];
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) st16(kp + 32 * c + 8 * q, vh[c]);
    if (klp) {
#pragma unroll
      for (int c = 0; c < 4; ++c) st16(klp + 32 * c + 8 * q, vl[c]);
    }
#else
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      u32 kh[4], kl[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const u32 wk = word(KR[c], i);
        const float k0 = bflo(wk) * kmul, k1 = bfhi(wk) * kmul;
        kh[i] = pack2(k0, k1);
        kl[i] = pack2(k0 - bflo(kh[i]), k1 - bfhi(kh[i]));
      }
      U4 vh, vl;
      vh.x = kh[0]; vh.y = kh[1]; vh.z = kh[2]; vh.w = kh[3];
      vl.x = kl[0]; vl.y = kl[1]; vl.z = kl[2]; vl.w = kl[3];
      st16(kp + 32 * c + 8 * q, vh);
      if (klp) st16(klp + 32 * c + 8 * q, vl);
    }
#endif
  }

  // head-common products: warp 0 k k^T (A), warp 1 k q^T (F), warps 2 / 3 the history scores
  if (warp == 0) {
    float kk[4] = {0.f, 0.f, 0.f, 0.f};
    kred(kk, KR, KR);
    const float ks = kmul;  // row s = r
    s_A[r][t0] = (r > t0 && r < TT) ? br * __expf(Gr - Gt0) * (kk[0] * ks * km0) : 0.f;
    s_A[r][t1] = (r > t1 && r < TT) ? br * __expf(Gr - Gt1) * (kk[1] * ks * km1) : 0.f;
  } else if (warp == 1) {
    float kq[4] = {0.f, 0.f, 0.f, 0.f};
    kred(kq, KR, QN);
    s_F[r][t0] = (r <= t0 && t0 < TT) ? __expf(Gt0 - Gr) * (kq[0] * kmul) : 0.f;
    s_F[r][t1] = (r <= t1 && t1 < TT) ? __expf(Gt1 - Gr) * (kq[1] * kmul) : 0.f;
  } else if ((warp == 2 || warp == 3) && wp > 0) {
    // scores[j][t] = khist_j . (q_t | k_t), j = 8 jt + 2q + i (rows j >= wp zero), rounded to BF16
    U4 KHh[4];
#pragma unroll
    for (int jt = 0; jt < 2; ++jt) {
#if EARLY_HIST
#pragma unroll
      for (int c = 0; c < 4; ++c) KHh[c] = KHe[jt][c];
#else
      const int j = 8 * jt + r;
      const u16* kh = p.ring_k + rid * p.k_slot + ((long long)hk * RING + ((base + j) & (RING - 1))) * KD;
#pragma unroll
      for (int c = 0; c < 4; ++c) KHh[c] = j < wp ? ld16(kh + 32 * c + 8 * q) : zero4();
#endif
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      if (warp == 2) {
        kred(acc, QN, KHh);
      } else {
        U4 KH[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          KH[c].x = pack2(bflo(KR[c].x) * kmul, bfhi(KR[c].x) * kmul);
          KH[c].y = pack2(bflo(KR[c].y) * kmul, bfhi(KR[c].y) * kmul);
          KH[c].z = pack2(bflo(KR[c].z) * kmul, bfhi(KR[c].z) * kmul);
          KH[c].w = pack2(bflo(KR[c].w) * kmul, bfhi(KR[c].w) * kmul);
        }
        kred(acc, KH, KHh);
      }
      s_sc[warp - 2][jt][lane] = pack2(acc[0], acc[1]);
    }
  }
  STAMP(4, HQ[MT - 1][3] + HKs[MT - 1][3]);
  __syncthreads();
  STAMP(5, 0.f);

  if (wp > 0) {
#if EARLY_HIST
    const u32 bq0 = s_sc[0][0][lane], bq1 = s_sc[0][1][lane];
    const u32 bk0 = s_sc[1][0][lane], bk1 = s_sc[1][1][lane];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        HQ[m][i] *= hist_td;
        HKs[m][i] *= hist_td;
      }
      mma16816(HQ[m], hist_a[m][0], hist_a[m][1], hist_a[m][2], hist_a[m][3], bq0, bq1);
      mma16816(HKs[m], hist_a[m][0], hist_a[m][1], hist_a[m][2], hist_a[m][3], bk0, bk1);
    }
#else
    // committed history: hw = e^{g_total} hw + bf16(d_j e^{g_total - G_j}) . bf16(scores)
    float gj = 0.f;
    if (lane < RING && lane < wp) gj = p.ring_g[rid * p.g_slot + hv * RING + ((base + lane) & (RING - 1))];
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const float o = __shfl_up_sync(FULL, gj, d);
      if (lane >= d) gj += o;
    }
    const float gtot = __shfl_sync(FULL, gj, 31);
    const int jj[4] = {2 * q, 2 * q + 1, 2 * q + 8, 2 * q + 9};
    float dec[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float pj = __shfl_sync(FULL, gj, jj[i]);
      dec[i] = jj[i] < wp ? __expf(gtot - pj) : 0.f;
    }
    const float td = __expf(gtot);
    const u16* dp = p.ring_d + rid * p.d_slot + (long long)hv * RING * VD;
    const u32 bq0 = s_sc[0][0][lane], bq1 = s_sc[0][1][lane];
    const u32 bk0 = s_sc[1][0][lane], bk1 = s_sc[1][1][lane];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      float e[2][4];  // [half][j index i]
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i)
          e[h][i] = jj[i] < wp
                        ? bf2f(dp[((base + jj[i]) & (RING - 1)) * VD + vb + 16 * m + 8 * h + r]) * dec[i]
                        : 0.f;
      const u32 a0 = pack2(e[0][0], e[0][1]), a1 = pack2(e[1][0], e[1][1]);
      const u32 a2 = pack2(e[0][2], e[0][3]), a3 = pack2(e[1][2], e[1][3]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        HQ[m][i] *= td;
        HKs[m][i] *= td;
      }
      mma16816(HQ[m], a0, a1, a2, a3, bq0, bq1);
      mma16816(HKs[m], a0, a1, a2, a3, bk0, bk1);
    }
#endif
  }

  // rhs = beta (v - e^G hw_k); forward substitution (I + A) U = rhs per value column, every lane of a quad
  // solving the quad's four columns after an all-gather
  float U[2 * MT][8];
  {
    float rhs[MT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      rhs[m][0] = bt0 * (bf2f(vr[m][0]) - eG0 * HKs[m][0]);
      rhs[m][1] = bt1 * (bf2f(vr[m][1]) - eG1 * HKs[m][1]);
      rhs[m][2] = bt0 * (bf2f(vr[m][2]) - eG0 * HKs[m][2]);
      rhs[m][3] = bt1 * (bf2f(vr[m][3]) - eG1 * HKs[m][3]);
    }
    float R[2 * MT][8];
#pragma unroll
    for (int qq = 0; qq < 4; ++qq) {
      const int src = (lane & ~3) | qq;
#pragma unroll
      for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          R[2 * m + h][2 * qq] = __shfl_sync(FULL, rhs[m][2 * h], src);
          R[2 * m + h][2 * qq + 1] = __shfl_sync(FULL, rhs[m][2 * h + 1], src);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float u[2 * MT] = {};
      if (i < TT) {
#pragma unroll
        for (int col = 0; col < 2 * MT; ++col) u[col] = R[col][i];
#pragma unroll
        for (int s = 0; s < i; ++s) {
          const float a = s_A[i][s];
#pragma unroll
          for (int col = 0; col < 2 * MT; ++col) u[col] -= a * U[col][s];
        }
      }
#pragma unroll
      for (int col = 0; col < 2 * MT; ++col) U[col][i] = u[col];
    }
  }
  STAMP(6, U[2 * MT - 1][TT - 1] + U[0][TT - 1]);
#if !FLAT_STORES
  // this step's update vectors (high, low parts) into the ring
  if (own_state) {
    u16* dp = p.ring_d + rid * p.d_slot + (long long)hv * RING * VD;
    u16* dlp = p.ring_dlo ? p.ring_dlo + rid * p.dlo_slot + (long long)hv * RING * VD : nullptr;
    const bool w0 = ok0 && wp + t0 < RING, w1 = ok1 && wp + t1 < RING;
    const int ph0 = (base + wp + t0) & (RING - 1), ph1 = (base + wp + t1) & (RING - 1);
#pragma unroll
    for (int col = 0; col < 2 * MT; ++col) {
      const int v = vb + 16 * (col >> 1) + 8 * (col & 1) + r;
      if (w0) {
        const float d = pick8(U[col], t0);
        const u16 hi = f2bf(d);
        dp[ph0 * VD + v] = hi;
        if (dlp) dlp[ph0 * VD + v] = f2bf(d - bf2f(hi));
      }
      if (w1) {
        const float d = pick8(U[col], t1);
        const u16 hi = f2bf(d);
        dp[ph1 * VD + v] = hi;
        if (dlp) dlp[ph1 * VD + v] = f2bf(d - bf2f(hi));
      }
    }
  }
#endif
  // output O[v, t] = e^{G_t} hw_q + sum_{s <= t} U[v, s] F[s][t]
  float O[MT][4];
  {
    float f0[8], f1[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      f0[s] = s_F[s][t0];
      f1[s] = s_F[s][t1];
    }
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int s = 0; s < TT; ++s) {
          a0 += U[2 * m + h][s] * f0[s];
          a1 += U[2 * m + h][s] * f1[s];
        }
        O[m][2 * h] = eG0 * HQ[m][2 * h] + a0;
        O[m][2 * h + 1] = eG1 * HQ[m][2 * h + 1] + a1;
      }
  }
#if FLAT_STORES
  // this step's update vectors (high, low parts) into the ring, off the output's path
  {
    u16* dp = p.ring_d + rid * p.d_slot + (long long)hv * RING * VD;
    const bool w0 = ok0 && wp + t0 < RING, w1 = ok1 && wp + t1 < RING;
    const int ph0 = (base + wp + t0) & (RING - 1), ph1 = (base + wp + t1) & (RING - 1);
    if (p.ring_dlo) {
      u16* dlp = p.ring_dlo + rid * p.dlo_slot + (long long)hv * RING * VD;
#pragma unroll
      for (int col = 0; col < 2 * MT; ++col) {
        const int v = vb + 16 * (col >> 1) + 8 * (col & 1) + r;
        const float d0 = pick8(U[col], t0), d1 = pick8(U[col], t1);
        const u16 h0 = f2bf(d0), h1 = f2bf(d1);
        const u16 l0 = f2bf(d0 - bf2f(h0)), l1 = f2bf(d1 - bf2f(h1));
        if (w0) dp[ph0 * VD + v] = h0;
        if (w0) dlp[ph0 * VD + v] = l0;
        if (w1) dp[ph1 * VD + v] = h1;
        if (w1) dlp[ph1 * VD + v] = l1;
      }
    } else {
#pragma unroll
      for (int col = 0; col < 2 * MT; ++col) {
        const int v = vb + 16 * (col >> 1) + 8 * (col & 1) + r;
        const u16 h0 = f2bf(pick8(U[col], t0)), h1 = f2bf(pick8(U[col], t1));
        if (w0) dp[ph0 * VD + v] = h0;
        if (w1) dp[ph1 * VD + v] = h1;
      }
    }
  }
#endif

  // gated RMSNorm over the head's 128 columns of the BF16-rounded replay output, then sigmoid gate
  float xb[MT][4];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int i = 0; i < 4; ++i) xb[m][i] = bfround(O[m][i]);
#if STORE_O
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int t = (i & 1) ? t1 : t0;
      const int v = vb + 16 * m + 8 * (i >> 1) + r;
      if (t < TT && own_state) p.o_out[((row0 + t) * HV + hv) * VD + v] = f2bf(O[m][i]);
    }
#endif
#if !FUSED_NORM
  return;
#else
  float p0 = 0.f, p1 = 0.f;
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    p0 += xb[m][0] * xb[m][0] + xb[m][2] * xb[m][2];
    p1 += xb[m][1] * xb[m][1] + xb[m][3] * xb[m][3];
  }
#pragma unroll
  for (int msk = 4; msk < 32; msk <<= 1) {
    p0 += __shfl_xor_sync(FULL, p0, msk);
    p1 += __shfl_xor_sync(FULL, p1, msk);
  }
  if (r == 0) {
    s_norm[warp][t0] = p0;
    s_norm[warp][t1] = p1;
  }
  __syncthreads();
  STAMP(7, 0.f);
  float ss0 = 0.f, ss1 = 0.f;
#pragma unroll
  for (int w = 0; w < NW; ++w) {
    ss0 += s_norm[w][t0];
    ss1 += s_norm[w][t1];
  }
  const float rstd0 = rsqrtf(ss0 / (float)VD + p.eps);
  const float rstd1 = rsqrtf(ss1 / (float)VD + p.eps);
#if FLAT_STORES
  {
    u16* y0 = p.y + (row0 + t0) * p.y_stride + hv * VD + vb + r;
    u16* y1 = p.y + (row0 + t1) * p.y_stride + hv * VD + vb + r;
    u16 yq[MT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float yv = xb[m][i] * ((i & 1) ? rstd1 : rstd0) * nw[m][i >> 1];
        yv *= zg[m][i];
        yq[m][i] = f2bf(yv);
      }
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i & 1) {
          if (ok1) y1[16 * m + 8 * (i >> 1)] = yq[m][i];
        } else {
          if (ok0) y0[16 * m + 8 * (i >> 1)] = yq[m][i];
        }
      }
  }
#else
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int h = i >> 1;
      const bool ok = (i & 1) ? ok1 : ok0;
      if (ok) {
        const int t = (i & 1) ? t1 : t0;
        const int v = vb + 16 * m + 8 * h + r;
        float yv = xb[m][i] * ((i & 1) ? rstd1 : rstd0) * nw[m][h];
        yv *= zg[m][i];
#if FUSE_OUT
        sY[t * FO_YS + v] = f2bf(yv);
#if FO_NRM
        if (own_state) p.y[(row0 + t) * p.y_stride + hv * VD + v] = f2bf(yv);
#endif
#else
        p.y[(row0 + t) * p.y_stride + hv * VD + v] = f2bf(yv);
#endif
      }
    }
#endif
#if FUSE_OUT
  // ---------------- out_proj: this head's K slice of y = nrm . W_out^T, summed over the cluster's heads ----------------
#if FO_TMA
  __syncthreads();
  mbar_wait0(smem_u32(w_bar));
#else
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
#endif
  STAMP(8, 0.f);
  u32 bfr[8][2];  // B = nrm^T (k = v, n = token r); tokens >= TT zero
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
#if FO_L2
    // the A fragments' k order: thread q of k-step ks holds k 32 (ks / 2) + 8 q + 4 (ks % 2) + {0, 1 | 2, 3}
    const int kb = 32 * (ks >> 1) + 8 * q + 4 * (ks & 1);
    bfr[ks][0] = r < TT ? *reinterpret_cast<const u32*>(sY + r * FO_YS + kb) : 0u;
    bfr[ks][1] = r < TT ? *reinterpret_cast<const u32*>(sY + r * FO_YS + kb + 2) : 0u;
#else
    bfr[ks][0] = r < TT ? *reinterpret_cast<const u32*>(sY + r * FO_YS + 16 * ks + 2 * q) : 0u;
    bfr[ks][1] = r < TT ? *reinterpret_cast<const u32*>(sY + r * FO_YS + 16 * ks + 8 + 2 * q) : 0u;
#endif
  }
  cluster_wait();  // every cluster CTA's barrier is initialised (arrived before the PDL wait)
  STAMP(9, bflo(bfr[7][1]));
#ifndef FO_IL
#define FO_IL 0
#endif
#if FO_L2
  {
    // the warp's m-tiles in lockstep over 32-k chunks; rows r and r + 8 of each m-tile, 8 k per thread (16 B)
    constexpr int MTW = (FO_MT + NW - 1) / NW;
    const u16* wg = p.wout + (long long)(grp * FO_NSL + r) * p.wout_stride + hv * VD + 8 * q;
    float d[MTW][4];
#pragma unroll
    for (int j = 0; j < MTW; ++j) d[j][0] = d[j][1] = d[j][2] = d[j][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      U4 w0[MTW], w1[MTW];
#pragma unroll
      for (int j = 0; j < MTW; ++j) {
        const u16* a = wg + (long long)((warp + j * NW) * 16) * p.wout_stride + 32 * kk;
        if (warp + j * NW < FO_MT) {
          asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(w0[j].x), "=r"(w0[j].y), "=r"(w0[j].z), "=r"(w0[j].w) : "l"(a));
          asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(w1[j].x), "=r"(w1[j].y), "=r"(w1[j].z), "=r"(w1[j].w) : "l"(a + 8 * p.wout_stride));
        }
      }
#pragma unroll
      for (int j = 0; j < MTW; ++j)
        if (warp + j * NW < FO_MT) {
          mma16816(d[j], w0[j].x, w1[j].x, w0[j].y, w1[j].y, bfr[2 * kk][0], bfr[2 * kk][1]);
          mma16816(d[j], w0[j].z, w1[j].z, w0[j].w, w1[j].w, bfr[2 * kk + 1][0], bfr[2 * kk + 1][1]);
        }
    }
    STAMP(10, d[0][3]);
    const u32 red0 = smem_u32(sRed) + (u32)(hv * FO_PS + r * FO_TP + 2 * q) * 4u;
    const u32 bar0 = smem_u32(fo_bar);
#pragma unroll
    for (int j = 0; j < MTW; ++j) {
      const int mt = warp + j * NW;
      if (mt < FO_MT && 2 * q < FO_TP) {
        const u32 la = red0 + (u32)((mt / HV) * HV * FO_PS) * 4u;
        const u32 ra = mapa_u32(la, mt % HV), rb = mapa_u32(bar0, mt % HV);
        st_async2(ra, d[j][0], d[j][1], rb);
        st_async2(ra + 32u * FO_TP, d[j][2], d[j][3], rb);
      }
    }
  }
#elif FO_IL
  {
    // the warp's m-tiles in lockstep over k (independent mma chains interleaved)
    constexpr int MTW = (FO_MT + NW - 1) / NW;
    const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lhalf = lane >> 4;
    const u32 sW0 = smem_u32(sW);
    float d[MTW][4];
#pragma unroll
    for (int j = 0; j < MTW; ++j) d[j][0] = d[j][1] = d[j][2] = d[j][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      u32 a[MTW][4];
#pragma unroll
      for (int j = 0; j < MTW; ++j) {
        const int row = (warp + j * NW) * 16 + lrow;
        if (warp + j * NW < FO_MT) ldsm4(a[j], sW0 + (u32)FO_WADDR(row, 2 * ks + lhalf));
      }
#pragma unroll
      for (int j = 0; j < MTW; ++j)
        if (warp + j * NW < FO_MT) mma16816(d[j], a[j][0], a[j][1], a[j][2], a[j][3], bfr[ks][0], bfr[ks][1]);
    }
    STAMP(10, d[0][3]);
    const u32 red0 = smem_u32(sRed) + (u32)(hv * FO_PS + r * FO_TP + 2 * q) * 4u;
    const u32 bar0 = smem_u32(fo_bar);
#pragma unroll
    for (int j = 0; j < MTW; ++j) {
      const int mt = warp + j * NW;
      if (mt < FO_MT && 2 * q < FO_TP) {
        const u32 la = red0 + (u32)((mt / HV) * HV * FO_PS) * 4u;
        const u32 ra = mapa_u32(la, mt % HV), rb = mapa_u32(bar0, mt % HV);
        st_async2(ra, d[j][0], d[j][1], rb);
        st_async2(ra + 32u * FO_TP, d[j][2], d[j][3], rb);
      }
    }
  }
#else
  {
    const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lhalf = lane >> 4;
    const u32 sW0 = smem_u32(sW);
    const u32 red0 = smem_u32(sRed) + (u32)(hv * FO_PS + r * FO_TP + 2 * q) * 4u;
    const u32 bar0 = smem_u32(fo_bar);
    for (int mt = warp; mt < FO_MT; mt += NW) {
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      const int row = mt * 16 + lrow;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        u32 a[4];
        ldsm4(a, sW0 + (u32)FO_WADDR(row, 2 * ks + lhalf));
        mma16816(d, a[0], a[1], a[2], a[3], bfr[ks][0], bfr[ks][1]);
      }
      const int owner = mt % HV;
      if (2 * q < FO_TP) {
        const u32 la = red0 + (u32)((mt / HV) * HV * FO_PS) * 4u;
        const u32 ra = mapa_u32(la, owner), rb = mapa_u32(bar0, owner);
        st_async2(ra, d[0], d[1], rb);
        st_async2(ra + 32u * FO_TP, d[2], d[3], rb);
      }
    }
  }
#endif
  STAMP(11, 0.f);
  if (nmine) {
    mbar_wait0(smem_u32(fo_bar));
    STAMP(12, 0.f);
    for (int e = tid; e < nmine * 8 * FO_TP; e += NW * 32) {
      const int s = e / (8 * FO_TP), j = e % (8 * FO_TP), tok = j % FO_TP, c = (j / FO_TP) * 2;  // channels c, c + 1
      if (tok < TT) {
        const float* src = sRed + s * HV * FO_PS + c * FO_TP + tok;
        float a0 = src[0], a1 = src[FO_TP];
#pragma unroll
        for (int h = 1; h < HV; ++h) {
          a0 += src[h * FO_PS];
          a1 += src[h * FO_PS + FO_TP];
        }
        fo_store2(p, (row0 + tok) * p.yo_stride + grp * FO_NSL + (s * HV + hv) * 16 + c,
                  (u32)f2bf(a0) | ((u32)f2bf(a1) << 16));
      }
    }
    STAMP(13, 0.f);
  }
#endif
#endif  // FUSED_NORM
#if PROF
  if (lane == 0) {
    const long long end = prof_time();
#ifdef PROF_MIX
    { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); st_[PROF_N - 1] = (long long)t; }
#endif
    long long* pw = p.prof + ((long long)cta * NW + warp) * (PROF_N + 1);
#pragma unroll
    for (int i = 0; i < PROF_N; ++i) pw[i] = st_[i];
    pw[PROF_N] = end;
  }
#endif
}
