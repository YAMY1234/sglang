// dv2 d1o v5 (DV2R1.6, 11-23 PST, Claude Code; VR200 internal; rig use only) = v4 with self_out / cross_q / cross_out (K 256) and down
// (K 1024) on mma.sync m16n8k16 like qkv / gate_up (plan layout 6: every block weight in MMA fragment order; A rows from permuted
// BF16 SMEM copies of att / the normalized rows / h). Reorder class (MMA accumulation order). Rounding points as v0.
// was: dv2 d1o v4 (DV2R1.6, 11-23 PST, Claude Code; VR200 internal; rig use only) = v3 + a new context attention (warp = 16 window rows, every
// head, both streams; lane = (head, dim octet): one coalesced 512 B load a row for keys and one for values; per-row online softmax;
// 16 partials a (stream, head) combined in warp order). Reorder class. -DV4_CTX_OLD = v3's context. LEDGER DV2-1123-d1o3 anatomy:
// v3's context is 27.5 us a slot, far above its bytes floor (the floor is in that entry).
// was: dv2 d1o v3 (DV2R1.6, 11-23 PST, Claude Code; VR200 internal; rig use only) = v2a-KONLY + CPAD (defaults now) + (1) the MMA A operand
// read from a permuted SMEM copy (one LDS.128 a k-pair for lanes 0-7, zeros elsewhere: the same mma inputs as v0's ldmatrix, bitwise;
// -DV3_ALDM = v0's ldmatrix), (2) pool scores coalesced: a warp reads one candidate row a load and transpose-reduces 32 rows (reorder
// class; -DV3_POOL_OLD = v2a's per-thread rows, bitwise with v0), (3) -DV3_GU_NOPF: gate / up tiles loaded at their use (no unit
// prefetch inside the gate_up loop). Phase anatomy that motivated it: LEDGER DV2-1123-d1o2b.
// was: dv2 d1o v2a (DV2R1.6, 11-23 PST, Claude Code; VR200 internal; rig use only). d1o v0 (kit/d1o/d1o.cu 28904d5e: the Domino transformer
// corrector rollout, SGLang PR 52165 TransformerCorrector.propose, ONE CTA a request, 512 threads) with every global load software-
// pipelined one unit ahead (see the v2a block below). Same Params, plan layouts, math and rounding points as v0 (bitwise-class change:
// the gate is bitwise equality with v0 on the same inputs). No cluster, no DSMEM, no mbarriers, no async copies: phases are ordered by
// __syncthreads only, as v0.
// Precision: BF16 GEMMs with FP32 accumulation, FP32 norm statistics, FP32 head / scores / softmax (as v0 / d1b).
#include <cstdint>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#ifndef V3_NO_KONLY
#define V2_CTX_KONLY
#endif
#ifndef V3_NO_CPAD
#define V2_CPAD
#endif

constexpr int T = 512;      // threads a CTA (16 warps)
constexpr int D = 256;      // corrector width
constexpr int HEADS = 4, HD = 64, HALF = 32;
constexpr int WIN = 256;    // context window
constexpr int POOL = 2048;  // candidate pool
constexpr int SMAX = 8;     // max slots
constexpr int NBLK = 2;     // corrector blocks

struct Params {  // d1b's Params, field for field
  const __nv_bfloat16* tok_table; const int64_t* anchors; const float* pre; const __nv_bfloat16* unary; const int64_t* cand;
  const __nv_bfloat16* ep2; const __nv_bfloat16* ctx; const uint8_t* valid; const float* ccos; const float* csin;
  const __nv_bfloat16* norm_self[NBLK]; const __nv_bfloat16* norm_cross[NBLK]; const __nv_bfloat16* norm_mlp[NBLK];
  const __nv_bfloat16* qkv_t[NBLK]; const __nv_bfloat16* self_out_t[NBLK]; const __nv_bfloat16* cross_q_t[NBLK];
  const __nv_bfloat16* cross_out_t[NBLK]; const __nv_bfloat16* gate_up_t[NBLK]; const __nv_bfloat16* down_t[NBLK];
  const __nv_bfloat16* norm_out; const float* state_t; float eps_blk, eps_out;
  const float* temps; const uint8_t* greedy; const float* noise; int S; int abl; int mut;
  int64_t* picks; float* q; float* head_in; long long* prof;
};
// ---- helpers copied verbatim from d1b.cu v14 (1c6ffe21) l.133-134, 138-243, 267-295
__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float ldbf(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ void cvt8(const uint4& r, float (&w)[8]) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&r);
#pragma unroll
  for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(p[e]); w[2 * e] = f.x; w[2 * e + 1] = f.y; }
}
__device__ __forceinline__ void ld8(const float* p, float (&v)[8]) {
  const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

// Register transpose-reduce of N (power of 2) per-lane partials over the 32 lanes, fixed order (deterministic). Returns the full sum of
// value index lane >> (5 - log2 N); lanes sharing an index hold bitwise-equal sums.
template <int N>
__device__ __forceinline__ float treduce(float (&v)[N], int lane) {
  constexpr int L = (N >= 32) ? 5 : (N >= 16) ? 4 : (N >= 8) ? 3 : (N >= 4) ? 2 : (N >= 2) ? 1 : 0;
#pragma unroll
  for (int st = 0; st < L; ++st) {  // linear induction: fully unrolled, v stays in registers
    const int h = N >> (st + 1), o = 16 >> st;
    const bool hi = (lane & o) != 0;
#pragma unroll
    for (int k = 0; k < N / 2; ++k) {
      if (k < h) {
        const float keep = hi ? v[k + h] : v[k];
        const float send = hi ? v[k] : v[k + h];
        v[k] = keep + __shfl_xor_sync(0xffffffffu, send, o);
      }
    }
  }
  float r = v[0];
#pragma unroll
  for (int st = L; st < 5; ++st) r += __shfl_xor_sync(0xffffffffu, r, 16 >> st);
  return r;
}

// Weight slice of NCW columns, NQ chunks of 8 k a lane (K = 256 * NQ), from K-contiguous BF16 [cols][K].
template <int NCW, int NQ>
struct WB { uint4 w[NCW * NQ]; };
template <int NCW, int NQ>
__device__ __forceinline__ void wload(WB<NCW, NQ>& r, const __nv_bfloat16* Wk, int col0, int lane, bool skip) {
  if (skip) return;
#pragma unroll
  for (int c = 0; c < NCW; ++c)
#pragma unroll
    for (int q = 0; q < NQ; ++q)
      r.w[c * NQ + q] = __ldg(reinterpret_cast<const uint4*>(Wk + (size_t)(col0 + c) * (D * NQ) + (lane + 32 * q) * 8));
}
// FP32 state weights [cols][256]: NCW2 columns, chunks (lane + 32 q) * 4, q = 0, 1
template <int NCW2>
struct WS { uint4 w[2 * NCW2]; };
template <int NCW2>
__device__ __forceinline__ void wload_state(WS<NCW2>& r, const float* Wk, int col0, int lane, bool skip) {
  if (skip) return;
#pragma unroll
  for (int c = 0; c < NCW2; ++c)
#pragma unroll
    for (int q = 0; q < 2; ++q) r.w[c * 2 + q] = __ldg(reinterpret_cast<const uint4*>(Wk + (size_t)(col0 + c) * D + (lane + 32 * q) * 4));
}

// K = 256, 2 rows: lane inputs in[r][e] = row r, k = lane * 8 + e. NP = padded columns a row (2 * NP a power of 2).
template <int NCW, int NP>
__device__ __forceinline__ float gemv_rows2(const WB<NCW, 1>& wr, const float (&in)[2][8], int lane, bool skip) {
  float acc[2 * NP];
#pragma unroll
  for (int c = 0; c < NP; ++c) { acc[c] = 0.f; acc[NP + c] = 0.f; }
  if (!skip) {
#pragma unroll
    for (int c = 0; c < NCW; ++c) {
      float w[8]; cvt8(wr.w[c], w);
      float a0 = 0.f, a1 = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { a0 = fmaf(in[0][e], w[e], a0); a1 = fmaf(in[1][e], w[e], a1); }
      acc[c] = a0; acc[NP + c] = a1;
    }
  }
  return treduce<2 * NP>(acc, lane);
}
// down: K = 1024 from SMEM h rows (chunks (lane + 32 q) * 8), NCW2 columns, 2 rows -> index lane >> (5 - log2(2 NCW2)) = r * NCW2 + col
template <int NCW2>
__device__ __forceinline__ float gemv_down(const WB<NCW2, 4>& wr, const float* h0, const float* h1, int lane, bool skip) {
  float acc[2 * NCW2];
#pragma unroll
  for (int q = 0; q < 2 * NCW2; ++q) acc[q] = 0.f;
  if (!skip) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float i0[8], i1[8];
      ld8(h0 + (lane + 32 * q) * 8, i0); ld8(h1 + (lane + 32 * q) * 8, i1);
#pragma unroll
      for (int c = 0; c < NCW2; ++c) {
        float w[8]; cvt8(wr.w[c * 4 + q], w);
#pragma unroll
        for (int e = 0; e < 8; ++e) { acc[c] = fmaf(i0[e], w[e], acc[c]); acc[NCW2 + c] = fmaf(i1[e], w[e], acc[NCW2 + c]); }
      }
    }
  }
  return treduce<2 * NCW2>(acc, lane);
}

constexpr int AS = D + 8;  // A-row stride (BF16): ldmatrix rows 528 B apart, conflict-free
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// one 8-column tile, K = 256: A rows (0, 1 real; 2..15 zero) from SMEM an, B from the fragment-ordered weight tile Wt (8 x 16 B a lane);
// returns row g, columns 2t / 2t + 1 in o0 / o1 for lanes 0-7 (g = lane >> 2 in {0, 1}). Two accumulator chains (even / odd k-steps).
__device__ __forceinline__ void mma_tile256(const __nv_bfloat16* an_sh, const __nv_bfloat16* Wt, int lane, float& o0, float& o1) {
  uint4 wb[8];
#pragma unroll
  for (int kp = 0; kp < 8; ++kp) wb[kp] = __ldg(reinterpret_cast<const uint4*>(Wt) + kp * 32 + lane);
  float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
  // ldmatrix rows 2..15 all read the one zero row an[2] (lane row index clamped to 2): A rows 2..15 are zero, from 3 rows of SMEM.
  const int arow = (lane & 15) < 2 ? (lane & 15) : 2;
  const uint32_t abase = (uint32_t)__cvta_generic_to_shared(an_sh) + (uint32_t)((arow * AS + (lane >> 4) * 8) * 2);
#pragma unroll
  for (int kp = 0; kp < 8; ++kp) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4];
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(abase + (uint32_t)((kp * 32 + ks * 16) * 2)));
      const uint32_t b0 = ks ? wb[kp].z : wb[kp].x, b1 = ks ? wb[kp].w : wb[kp].y;
      if (ks) mma16816(d1, a, b0, b1); else mma16816(d0, a, b0, b1);
    }
  }
  o0 = d0[0] + d1[0];
  o1 = d0[1] + d1[1];
}
// the normalized rows of both streams -> SMEM an[0..1] as BF16 (rmsnorm_fp32 formula); every warp computes the row statistics itself,
// then thread t writes (row t >> 8, column t & 255): T == 2 D
constexpr int ANPS = 8 * 4 * 8 + 32;  // v3 permuted A row: [kp][t][8] BF16 + 64 B pad (row 1's lanes 4-7 on the other 16 banks)
__device__ __forceinline__ void norm_rows_to_an512(const float* x0, const float* x1, const __nv_bfloat16* w, float eps, int lane,
                                                   __nv_bfloat16 (*an)[AS], __nv_bfloat16* anp) {
  float xv[2][8];
  ld8(x0 + lane * 8, xv[0]); ld8(x1 + lane * 8, xv[1]);
  float ss[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    float a = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) a = fmaf(xv[r][e], xv[r][e], a);
    ss[r] = a;
  }
  const float red = treduce<2>(ss, lane);
  const float t0 = __shfl_sync(0xffffffffu, red, 0), t1 = __shfl_sync(0xffffffffu, red, 16);
  const float r0 = rsqrtf((t0 * (1.f / (float)D)) + eps), r1 = rsqrtf((t1 * (1.f / (float)D)) + eps);
  const int d = threadIdx.x & (D - 1), rr = threadIdx.x >> 8;
  const float wd = __bfloat162float(w[d]);
  const __nv_bfloat16 v = __float2bfloat16_rn(__fmul_rn(__fmul_rn(rr ? x1[d] : x0[d], rr ? r1 : r0), wd));
  an[rr][d] = v;
  {  // v3: element d of row rr -> anp[rr][kp][t][ks * 4 + h8 * 2 + e] (k = kp * 32 + ks * 16 + h8 * 8 + 2 t + e): lane (rr * 4 + t)
     // reads a0 / a2 of both k-steps of k-pair kp as one 16 B word
    const int kp = d >> 5, wq = d & 31, ks = wq >> 4, w16 = wq & 15, h8 = w16 >> 3, tq = (w16 & 7) >> 1, e = w16 & 1;
    anp[rr * ANPS + (kp * 4 + tq) * 8 + ks * 4 + h8 * 2 + e] = v;
  }
}
// ---- d1o v2a (DV2R1.6): the SAME arithmetic as v0 in the same order (bitwise-class change); only WHERE the global loads are issued
// changes, plus three load-shape changes with identical values:
//  (1) every weight / pool-row read is a 'unit' of 8 x 16 B a lane (a 4 KB warp slice), and the NEXT unit of the lane's static stream
//      is issued (into registers nb[8]) before the current one is consumed, across phase boundaries and syncs (one unit in flight,
//      ~64 KB a CTA); v0 issued each slice at its use point (~86 exposed L2 round trips a slot, DESIGN_D1 s16 / s17);
//  (2) context attention: a pass's keys and values are loaded together and the next pass's while this one computes (double buffer);
//      the rotation partner k[d ^ 32] is the lane's own chunk m ^ 4 (v0 loaded it again); a lane accumulates value dims 2 lane, 2 lane + 1
//      (one 4 B load a row) instead of lane, lane + 32 (the per-element FMA order is unchanged);
//  (3) candidate ids in SMEM (the pick's id read is a SMEM read); unary / noise / pre values of the slot loaded at the head's start.
// No new synchronization: plain loads into registers, __syncthreads only (as v0). Build -DMUT_PF = must-fail twin of the bitwise gate
// (qkv tile 3 computed with tile 4's prefetched weights). -DV2_CTX_KONLY: context values loaded at the top of their own pass (keys
// stay double-buffered): 16 fewer live registers in the context phase, same values. -DV2_CPAD: the SMEM cos / sin rows padded to 40
// floats (v0's 32-float rows put the 4 rows of each LDS.128 phase on the same 8 banks: 4-way conflicts), same values.
__device__ __forceinline__ uint4 ldnc(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint2 ldnc2(const void* p) {
  uint2 r;
  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t ldnc1(const void* p) {
  uint32_t r;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ void cp8(uint4 (&d)[8], const uint4 (&s)[8]) {
#pragma unroll
  for (int k = 0; k < 8; ++k) d[k] = s[k];
}
// unit loaders (the lane's 8 x 16 B of one unit; the same addresses as v0's wload / mma_tile256 / wload_state / pool loads), written
// as one base register + immediate offsets (the compiler otherwise hoists every 64-bit address and spills them)
template <int O0, int O1, int O2, int O3>
__device__ __forceinline__ void ld4o(uint4& a, uint4& b, uint4& c, uint4& d, const char* p) {
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%16+%17];\n\t"
               "ld.global.nc.v4.u32 {%4,%5,%6,%7}, [%16+%18];\n\t"
               "ld.global.nc.v4.u32 {%8,%9,%10,%11}, [%16+%19];\n\t"
               "ld.global.nc.v4.u32 {%12,%13,%14,%15}, [%16+%20];"
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w), "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w),
                 "=r"(c.x), "=r"(c.y), "=r"(c.z), "=r"(c.w), "=r"(d.x), "=r"(d.y), "=r"(d.z), "=r"(d.w)
               : "l"(p), "n"(O0), "n"(O1), "n"(O2), "n"(O3));
}
__device__ __forceinline__ void ld_s512(uint4 (&r)[8], const char* p) {  // 8 x 16 B at 512 B steps
  ld4o<0, 512, 1024, 1536>(r[0], r[1], r[2], r[3], p);
  ld4o<2048, 2560, 3072, 3584>(r[4], r[5], r[6], r[7], p);
}
__device__ __forceinline__ void ld_tile(uint4 (&r)[8], const __nv_bfloat16* Wt, int lane) {  // fragment-ordered tile: kp * 32 + lane
  ld_s512(r, reinterpret_cast<const char*>(Wt) + lane * 16);
}
__device__ __forceinline__ void ld_wb8(uint4 (&r)[8], const __nv_bfloat16* Wk, int col0, int lane) {  // v0 WB<8, 1>: (col0 + c) * D + lane * 8
  ld_s512(r, reinterpret_cast<const char*>(Wk + (size_t)col0 * D) + lane * 16);
}
__device__ __forceinline__ void ld_down(uint4 (&r)[8], const __nv_bfloat16* Wk, int col0, int hh, int lane) {  // v0 WB<4, 4>, q = 2 hh + qq
  const char* p = reinterpret_cast<const char*>(Wk + (size_t)col0 * (4 * D)) + (lane + 64 * hh) * 16;  // r[c * 2 + qq] at c * 2048 + qq * 512
  ld4o<0, 512, 2048, 2560>(r[0], r[1], r[2], r[3], p);
  ld4o<4096, 4608, 6144, 6656>(r[4], r[5], r[6], r[7], p);
}
__device__ __forceinline__ void ld_state(uint4 (&r)[8], const float* Wk, int col0, int lane) {  // v0 WS<4>: r[c * 2 + q] at c * 1024 + q * 512
  ld_s512(r, reinterpret_cast<const char*>(Wk + (size_t)col0 * D) + lane * 16);
}
__device__ __forceinline__ void ld_pool(uint4 (&r)[8], const __nv_bfloat16* row, int g) {  // 64 dims of one candidate row
  const char* p = reinterpret_cast<const char*>(row) + g * 128;
  ld4o<0, 16, 32, 48>(r[0], r[1], r[2], r[3], p);
  ld4o<64, 80, 96, 112>(r[4], r[5], r[6], r[7], p);
}
// context keys: 8 x 8 B of one row at 16 B steps (the lane's chunks 2 m + half); values: one 4 B pair of 16 rows at 2048 B steps
__device__ __forceinline__ void ld_k8(uint2 (&k)[8], const char* p) {
  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%16];\n\t"
               "ld.global.nc.v2.u32 {%2,%3}, [%16+16];\n\t"
               "ld.global.nc.v2.u32 {%4,%5}, [%16+32];\n\t"
               "ld.global.nc.v2.u32 {%6,%7}, [%16+48];\n\t"
               "ld.global.nc.v2.u32 {%8,%9}, [%16+64];\n\t"
               "ld.global.nc.v2.u32 {%10,%11}, [%16+80];\n\t"
               "ld.global.nc.v2.u32 {%12,%13}, [%16+96];\n\t"
               "ld.global.nc.v2.u32 {%14,%15}, [%16+112];"
               : "=r"(k[0].x), "=r"(k[0].y), "=r"(k[1].x), "=r"(k[1].y), "=r"(k[2].x), "=r"(k[2].y), "=r"(k[3].x), "=r"(k[3].y),
                 "=r"(k[4].x), "=r"(k[4].y), "=r"(k[5].x), "=r"(k[5].y), "=r"(k[6].x), "=r"(k[6].y), "=r"(k[7].x), "=r"(k[7].y)
               : "l"(p));
}
__device__ __forceinline__ void ld_v8(uint32_t* v, const char* p) {  // 8 rows at 2048 B steps
  asm volatile("ld.global.nc.u32 %0, [%8];\n\t"
               "ld.global.nc.u32 %1, [%8+2048];\n\t"
               "ld.global.nc.u32 %2, [%8+4096];\n\t"
               "ld.global.nc.u32 %3, [%8+6144];\n\t"
               "ld.global.nc.u32 %4, [%8+8192];\n\t"
               "ld.global.nc.u32 %5, [%8+10240];\n\t"
               "ld.global.nc.u32 %6, [%8+12288];\n\t"
               "ld.global.nc.u32 %7, [%8+14336];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]) : "l"(p));
}
static_assert(NBLK * 2 * D * 2 == 2048, "context row stride");
// compute on a unit (v0's mma_tile256 / gemv_rows2<8, 8> / gemv_down<4> halves, the loads removed)
__device__ __forceinline__ void mma_unit(const __nv_bfloat16* an_sh, const uint4 (&wb)[8], int lane, float& o0, float& o1) {
  float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
  const int arow = (lane & 15) < 2 ? (lane & 15) : 2;
  const uint32_t abase = (uint32_t)__cvta_generic_to_shared(an_sh) + (uint32_t)((arow * AS + (lane >> 4) * 8) * 2);
#pragma unroll
  for (int kp = 0; kp < 8; ++kp) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4];
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(abase + (uint32_t)((kp * 32 + ks * 16) * 2)));
      const uint32_t b0 = ks ? wb[kp].z : wb[kp].x, b1 = ks ? wb[kp].w : wb[kp].y;
      if (ks) mma16816(d1, a, b0, b1); else mma16816(d0, a, b0, b1);
    }
  }
  o0 = d0[0] + d1[0];
  o1 = d0[1] + d1[1];
}
// v3: the same mma inputs as mma_unit's ldmatrix (rows 0 / 1 real, rows 2..15 zero), A from the permuted copy
__device__ __forceinline__ void mma_unit_p(const __nv_bfloat16* anp, const uint4 (&wb)[8], int lane, float& o0, float& o1) {
  float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
  const uint4* ap = reinterpret_cast<const uint4*>(anp + (lane >> 2) * ANPS + (lane & 3) * 8);  // lanes 0-7: row lane >> 2, t = lane & 3
#pragma unroll
  for (int kp = 0; kp < 8; ++kp) {
    uint4 A = make_uint4(0u, 0u, 0u, 0u);
    if (lane < 8) A = ap[kp * 4];
    uint32_t a[4] = {A.x, 0u, A.y, 0u};
    mma16816(d0, a, wb[kp].x, wb[kp].y);
    a[0] = A.z; a[2] = A.w;
    mma16816(d1, a, wb[kp].z, wb[kp].w);
  }
  o0 = d0[0] + d1[0];
  o1 = d0[1] + d1[1];
}
// v5: permuted position of element k of an A row (k = kp * 32 + ks * 16 + h8 * 8 + 2 t + e -> (kp * 4 + t) * 8 + ks * 4 + h8 * 2 + e)
__device__ __forceinline__ int pidx(int k) {
  const int kp = k >> 5, wq = k & 31, ks = wq >> 4, w16 = wq & 15, h8 = w16 >> 3, tq = (w16 & 7) >> 1, e = w16 & 1;
  return (kp * 4 + tq) * 8 + ks * 4 + h8 * 2 + e;
}
// v5: accumulate 8 k-pairs (kp0 .. kp0 + 7) of one 8-column tile; A rows 0 / 1 at ap0 and ap0 + rs (permuted), rows 2..15 zero
__device__ __forceinline__ void mma_acc8(const __nv_bfloat16* ap0, int rs, int kp0, const uint4 (&wb)[8], int lane, float (&d0)[4], float (&d1)[4]) {
  const uint4* ap = reinterpret_cast<const uint4*>(ap0 + (lane >> 2) * rs + (lane & 3) * 8);
#pragma unroll
  for (int kp = 0; kp < 8; ++kp) {
    uint4 A = make_uint4(0u, 0u, 0u, 0u);
    if (lane < 8) A = ap[(kp0 + kp) * 4];
    uint32_t a[4] = {A.x, 0u, A.y, 0u};
    mma16816(d0, a, wb[kp].x, wb[kp].y);
    a[0] = A.z; a[2] = A.w;
    mma16816(d1, a, wb[kp].z, wb[kp].w);
  }
}
constexpr int HPS = 4 * D + 32;  // v5 permuted h row (K 1024) + 64 B pad
#ifdef V3_ALDM
#define MMA_A(cu, o0, o1) mma_unit(&s.an[0][0], cu, lane, o0, o1)
#else
#define MMA_A(cu, o0, o1) mma_unit_p(&s.anp[0], cu, lane, o0, o1)
#endif
__device__ __forceinline__ float gemv8_unit(const uint4 (&wr)[8], const float (&in)[2][8], int lane) {
  float acc[16];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    float w[8]; cvt8(wr[c], w);
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { a0 = fmaf(in[0][e], w[e], a0); a1 = fmaf(in[1][e], w[e], a1); }
    acc[c] = a0; acc[8 + c] = a1;
  }
  return treduce<16>(acc, lane);
}
__device__ __forceinline__ void down_half(float (&acc)[8], const uint4 (&wr)[8], const float* h0, const float* h1, int hh, int lane) {
#pragma unroll
  for (int qq = 0; qq < 2; ++qq) {
    const int q = 2 * hh + qq;
    float i0[8], i1[8];
    ld8(h0 + (lane + 32 * q) * 8, i0); ld8(h1 + (lane + 32 * q) * 8, i1);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float w[8]; cvt8(wr[c * 2 + qq], w);
#pragma unroll
      for (int e = 0; e < 8; ++e) { acc[c] = fmaf(i0[e], w[e], acc[c]); acc[4 + c] = fmaf(i1[e], w[e], acc[4 + c]); }
    }
  }
}

#ifdef V2_CPAD
constexpr int CPS = 40;  // V2_CPAD: context cos / sin rows 160 B apart: the 4 rows x 2 halves of an LDS.128 phase hit 8 distinct bank quads
#else
constexpr int CPS = HALF;
#endif
struct Smem {
  alignas(16) float x0[2][D];       // slot-start streams
  alignas(16) float xa[2][D];       // after self attention
  alignas(16) float xb[2][D];       // after context attention
  alignas(16) float xc[2][D];       // block output (after the MLP)
  alignas(16) float qkv[2][3 * D];
  alignas(16) float att[2][D];
  alignas(16) float qh[2][D];
  alignas(16) float h[2][4 * D];
  alignas(16) float cvec[D];
#ifdef V4_CTX_OLD
  alignas(16) float cpart[2][HEADS][2][HD + 2];  // context partials (stream, head, window half): m, l, o[64]
#else
  alignas(16) float cpart2[2][HEADS][16][HD + 2];  // v4 context partials (stream, head, warp = 16 rows): m, l, o[64]
#endif
  alignas(16) float stats[16][8];                // pick statistics a warp
  alignas(16) float psc[POOL];                   // this slot's scores
  alignas(16) float ccos[WIN][CPS];
  alignas(16) float csin[WIN][CPS];
  alignas(16) int64_t cand[POOL];                // v2a: candidate ids (the pick reads its id here)
  alignas(16) __nv_bfloat16 hist[NBLK][SMAX][HEADS][2 * HD];
  alignas(16) __nv_bfloat16 nw[3 * NBLK + 1][D];
  alignas(16) __nv_bfloat16 an[3][AS];
  alignas(16) __nv_bfloat16 anp[2 * ANPS];      // v3 permuted A rows
  alignas(16) __nv_bfloat16 attp[2 * ANPS];     // v5 permuted att rows (self_out / cross_out A)
  alignas(16) __nv_bfloat16 hp[2 * HPS];        // v5 permuted h rows (down A)
  uint8_t wvalid[WIN];
#ifdef D1O_PROF
  long long ph[20];
  long long ph_last;
#endif
};

// D1O_PROF (rig only): thread 0 adds the SM cycles of each phase (from the previous phase-ending __syncthreads to this one, read right
// after the barrier with an asm volatile memory-clobbered clock read) into SMEM; per CTA at the end: P.prof[b * 24 + 0..17] = phase
// cycles summed over slots / blocks, [18] = their sum, [19] = globaltimer ns of the whole CTA (cycles -> us calibration).
// Phases: 0 prologue, 1 slot_start, 2 norm_self, 3 qkv, 4 hist_att, 5 self_out, 6 norm_cross, 7 cross_q, 8 context, 9 combine, 10 cross_out, 11 norm_mlp, 12 gate_up, 13 down, 14 head_state, 15 pool, 16 pick_stats, 17 pick_q.
#ifdef D1O_PROF
#define PH(k) do { if (threadIdx.x == 0) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); s.ph[k] += c_ - s.ph_last; s.ph_last = c_; } } while (0)
#else
#define PH(k) do { } while (0)
#endif
extern "C" __global__ void __launch_bounds__(T, 1) d1o_rollout(Params P) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  Smem& s = *reinterpret_cast<Smem*>(smem_raw);
#ifdef D1O_PROF
  unsigned long long d1o_gt0 = 0;
  if (threadIdx.x == 0) { for (int q = 0; q < 20; ++q) s.ph[q] = 0; s.ph_last = clock64(); asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(d1o_gt0) :: "memory"); }
#endif
  const int b = blockIdx.x;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int S = P.S;
  uint4 nb[8];  // the lane's next weight / pool unit (in flight)
  ld_tile(nb, P.qkv_t[0] + (size_t)(warp * 6) * 8 * D, lane);  // slot 0, block 0, qkv tile 0
  // ---- step-constant data
  for (int idx = t; idx < WIN * HALF / 4; idx += T) {
    const int r = idx / (HALF / 4), c4 = idx % (HALF / 4);
    *reinterpret_cast<float4*>(&s.ccos[r][c4 * 4]) = __ldg(reinterpret_cast<const float4*>(P.ccos) + idx);
    *reinterpret_cast<float4*>(&s.csin[r][c4 * 4]) = __ldg(reinterpret_cast<const float4*>(P.csin) + idx);
  }
  for (int w = t; w < WIN; w += T) s.wvalid[w] = P.valid[(size_t)b * WIN + w];
  for (int idx = t; idx < (3 * NBLK + 1) * (D / 8); idx += T) {
    const int n = idx / (D / 8), part = idx % (D / 8), j = n / 3, kind = n % 3;
    const __nv_bfloat16* src = (n == 3 * NBLK) ? P.norm_out : (kind == 0 ? P.norm_self[j] : (kind == 1 ? P.norm_cross[j] : P.norm_mlp[j]));
    *reinterpret_cast<uint4*>(&s.nw[n][part * 8]) = __ldg(reinterpret_cast<const uint4*>(src + part * 8));
  }
  for (int k = t; k < POOL; k += T) s.cand[k] = P.cand[(size_t)b * POOL + k];
  for (int idx = t; idx < 3 * AS; idx += T) (&s.an[0][0])[idx] = __float2bfloat16_rn(0.f);
  const float temp = P.temps[b];
  const bool greedy = P.greedy[b] != 0;
  int64_t prev = P.anchors[b];
  float pre_x = t < D ? P.pre[((size_t)b * S) * 2 * D + t] : 0.f;
  __syncthreads(); PH(0);

  for (int i = 0; i < S; ++i) {
    // streams: 0 = token row, 1 = token row + hidden query (BF16 add)
    if (t < D) {
      const float tk = ldbf(P.tok_table + (size_t)prev * D + t);
      s.x0[0][t] = tk;
      s.x0[1][t] = bf(tk + bf(pre_x));
      if (i + 1 < S) pre_x = P.pre[((size_t)b * S + i + 1) * 2 * D + t];
    }
    __syncthreads(); PH(1);
#pragma unroll 1
    for (int j = 0; j < NBLK; ++j) {
      float (*xin)[D] = (j == 0) ? s.x0 : s.xc;
      // ---- self attention: norm, qkv (6 tiles a warp), history attention, self_out + residual
      norm_rows_to_an512(&xin[0][0], &xin[1][0], &s.nw[3 * j][0], P.eps_blk, lane, s.an, s.anp);
      __syncthreads(); PH(2);
      {
        const __nv_bfloat16* qkvw = P.qkv_t[j] + (size_t)i * 3 * D * D;
#pragma unroll
        for (int tt = 0; tt < 6; ++tt) {
          const int col0 = (warp * 6 + tt) * 8;
          uint4 cu[8]; cp8(cu, nb);
          if (tt + 1 < 6) {
#ifdef MUT_PF
            const int tn = (tt == 2) ? tt + 2 : tt + 1;  // must-fail twin: tile 3 gets tile 4's weights
#else
            const int tn = tt + 1;
#endif
            ld_tile(nb, qkvw + (size_t)((warp * 6 + tn) * 8) * D, lane);
          } else {
            ld_wb8(nb, P.self_out_t[j], warp * 16, lane);
          }
          float o0, o1;
          MMA_A(cu, o0, o1);
          if (lane < 8) {
            const int g = lane >> 2, q4 = lane & 3;
            s.qkv[g][col0 + 2 * q4] = bf(o0);
            s.qkv[g][col0 + 2 * q4 + 1] = bf(o1);
          }
        }
      }
      __syncthreads(); PH(3);
      if (warp < 8) {  // warp = (stream, head); v0's code
        const int st = warp >> 2, h = warp & 3;
        const float* kvi = &s.qkv[0][D + h * 2 * HD];
        if (st == 0) {
          __nv_bfloat16* hh = &s.hist[j][i][h][0];
          hh[lane] = __float2bfloat16_rn(kvi[lane]); hh[32 + lane] = __float2bfloat16_rn(kvi[32 + lane]);
          hh[HD + lane] = __float2bfloat16_rn(kvi[HD + lane]); hh[HD + 32 + lane] = __float2bfloat16_rn(kvi[HD + 32 + lane]);
        }
        const float q0 = s.qkv[st][h * HD + lane], q1 = s.qkv[st][h * HD + 32 + lane];
        const int nk = (P.mut == 2 && i > 0) ? i : i + 1;
        float pv[SMAX];
#pragma unroll
        for (int jj = 0; jj < SMAX; ++jj) {
          const __nv_bfloat16* hj = &s.hist[j][jj][h][0];
          const float k0 = (jj == i) ? kvi[lane] : __bfloat162float(hj[lane]);
          const float k1 = (jj == i) ? kvi[32 + lane] : __bfloat162float(hj[32 + lane]);
          pv[jj] = fmaf(q0, k0, q1 * k1);
        }
        const float scj = treduce<SMAX>(pv, lane);
        const bool kok = (lane >> 2) < nk;
        float top = kok ? scj : -INFINITY;
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 4));
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 8));
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 16));
        const float wk = kok ? __expf(scj - top) : 0.f;
        float den = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
        for (int jj = 0; jj < SMAX; ++jj) {
          const float wj = __shfl_sync(0xffffffffu, wk, jj * 4);
          const __nv_bfloat16* hj = &s.hist[j][jj][h][0];
          const bool ok = jj < nk;
          const float v0 = ok ? ((jj == i) ? kvi[HD + lane] : __bfloat162float(hj[HD + lane])) : 0.f;
          const float v1 = ok ? ((jj == i) ? kvi[HD + 32 + lane] : __bfloat162float(hj[HD + 32 + lane])) : 0.f;
          den += wj; o0 = fmaf(wj, v0, o0); o1 = fmaf(wj, v1, o1);
        }
        const float a0v = bf(o0 / den), a1v = bf(o1 / den);
        s.att[st][h * HD + lane] = a0v;
        s.att[st][h * HD + 32 + lane] = a1v;
        s.attp[st * ANPS + pidx(h * HD + lane)] = __float2bfloat16_rn(a0v);
        s.attp[st * ANPS + pidx(h * HD + 32 + lane)] = __float2bfloat16_rn(a1v);
      }
      __syncthreads(); PH(4);
      {  // self_out residual (v5: 2 MMA tiles a warp, columns 16 warp + 8 pz)
#pragma unroll
        for (int pz = 0; pz < 2; ++pz) {
          uint4 cu[8]; cp8(cu, nb);
          if (pz == 0) ld_tile(nb, P.self_out_t[j] + (size_t)(warp * 16 + 8) * D, lane);
          else ld_tile(nb, P.cross_q_t[j] + (size_t)i * D * D + (size_t)(warp * 16) * D, lane);
          float o0, o1;
          mma_unit_p(&s.attp[0], cu, lane, o0, o1);
          if (lane < 8) {
            const int g = lane >> 2, col = warp * 16 + pz * 8 + 2 * (lane & 3);
            s.xa[g][col] = bf(xin[g][col] + o0);
            s.xa[g][col + 1] = bf(xin[g][col + 1] + o1);
          }
        }
      }
      __syncthreads(); PH(5);
      // ---- context attention: norm, cross_q (16 columns a warp), attention over the window, cross_out + residual
      norm_rows_to_an512(&s.xa[0][0], &s.xa[1][0], &s.nw[3 * j + 1][0], P.eps_blk, lane, s.an, s.anp);
      __syncthreads(); PH(6);
      {  // cross_q (v5: 2 MMA tiles a warp)
#pragma unroll
        for (int pz = 0; pz < 2; ++pz) {
          uint4 cu[8]; cp8(cu, nb);
          if (pz == 0) ld_tile(nb, P.cross_q_t[j] + (size_t)i * D * D + (size_t)(warp * 16 + 8) * D, lane);  // pz 1: nothing (context loads its own)
          float o0, o1;
          mma_unit_p(&s.anp[0], cu, lane, o0, o1);
          if (lane < 8) {
            const int g = lane >> 2, col = warp * 16 + pz * 8 + 2 * (lane & 3);
            s.qh[g][col] = bf(o0);
            s.qh[g][col + 1] = bf(o1);
          }
        }
      }
      __syncthreads(); PH(7);
#ifdef V4_CTX_OLD
      {  // warp = (stream, head, window half): 128 rows in 8 passes of 16 (2 lanes a row, interleaved 16 B chunks of the 64 dims);
         // keys rotated on the fly (FP32, the plan's context cos / sin), online softmax over the passes. v2a: a pass's keys + values
         // in one load wave, the next pass's in flight (kc / vc = this pass, kn / vn = next).
        const int st = warp >> 3, h = (warp >> 1) & 3, hf = warp & 1, half = lane & 1;
        const float* qv = &s.qh[st][h * HD];
        const __nv_bfloat16* cbase = P.ctx + ((size_t)b * WIN * NBLK + j) * 2 * D + h * HD;  // row r: + r * NBLK * 2 D
        float M = -1e30f, L = 0.f, oa = 0.f, ob = 0.f;
        uint2 kc[8]; uint32_t vc[16];
        const char* kb = reinterpret_cast<const char*>(cbase + (size_t)(hf * 128 + (lane >> 1)) * NBLK * 2 * D + 4 * half);  // pass 0 keys
        const char* vb = reinterpret_cast<const char*>(cbase + (size_t)(hf * 128) * NBLK * 2 * D + D + 2 * lane);         // pass 0 values
        ld_k8(kc, kb);
        ld_v8(&vc[0], vb); ld_v8(&vc[8], vb + 8 * 2048);
#pragma unroll 1
        for (int ps = 0; ps < 8; ++ps) {
          uint2 kn[8];
#ifndef V2_CTX_KONLY
          uint32_t vn[16];
#endif
          if (ps + 1 < 8) {  // a pass = 16 rows = 32 KB further
            ld_k8(kn, kb + (size_t)(ps + 1) * 16 * 2048);
#ifndef V2_CTX_KONLY
            ld_v8(&vn[0], vb + (size_t)(ps + 1) * 16 * 2048); ld_v8(&vn[8], vb + (size_t)((ps + 1) * 16 + 8) * 2048);
#endif
          }
#ifdef V2_CTX_KONLY
          if (ps > 0) { ld_v8(&vc[0], vb + (size_t)ps * 16 * 2048); ld_v8(&vc[8], vb + (size_t)(ps * 16 + 8) * 2048); }
#endif
          const int r0 = hf * 128 + ps * 16;
          const int r = r0 + (lane >> 1);
          float sa = 0.f;
#pragma unroll
          for (int m = 0; m < HD / 8; ++m) {
            const int c4 = 2 * m + half;              // chunk of 4 dims: d0 = 4 c4
            const int d0 = c4 * 4, dl = d0 & (HALF - 1);
            const uint2 kraw = kc[m];
            const uint2 praw = kc[m ^ 4];              // the rotation partner (d +- 32) = the lane's own chunk m ^ 4
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kraw);
            const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&praw);
            const float4 cs = *reinterpret_cast<const float4*>(&s.ccos[r][dl]);
            const float4 sn4 = *reinterpret_cast<const float4*>(&s.csin[r][dl]);
            const float4 q4 = *reinterpret_cast<const float4*>(qv + d0);
            const float kk[4] = {__bfloat162float(kp[0].x), __bfloat162float(kp[0].y), __bfloat162float(kp[1].x), __bfloat162float(kp[1].y)};
            const float pk[4] = {__bfloat162float(pp[0].x), __bfloat162float(pp[0].y), __bfloat162float(pp[1].x), __bfloat162float(pp[1].y)};
            const float cc[4] = {cs.x, cs.y, cs.z, cs.w};
            float ss4[4] = {sn4.x, sn4.y, sn4.z, sn4.w};
            const float qq[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float sne = (P.mut == 1) ? -ss4[e] : ss4[e];
              const float kv = (d0 < HALF) ? (kk[e] * cc[e] - pk[e] * sne) : (kk[e] * cc[e] + pk[e] * sne);
              sa = fmaf(qq[e], kv, sa);
            }
          }
          sa += __shfl_xor_sync(0xffffffffu, sa, 1);
          const bool vr = s.wvalid[r] != 0;
          const float scv = vr ? sa : -1e30f;
          float mp = scv;
          mp = fmaxf(mp, __shfl_xor_sync(0xffffffffu, mp, 2));
          mp = fmaxf(mp, __shfl_xor_sync(0xffffffffu, mp, 4));
          mp = fmaxf(mp, __shfl_xor_sync(0xffffffffu, mp, 8));
          mp = fmaxf(mp, __shfl_xor_sync(0xffffffffu, mp, 16));
          const float Mn = fmaxf(fmaxf(M, mp), -1e30f);
          const float sc = __expf(M - Mn);
          const float w = vr ? __expf(scv - Mn) : 0.f;
          const float lw = warp_sum(half == 0 ? w : 0.f);
          float pa = 0.f, pb = 0.f;
#pragma unroll
          for (int rr = 0; rr < 16; ++rr) {
            const float wr = __shfl_sync(0xffffffffu, w, 2 * rr);
            const __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162*>(&vc[rr]);
            pa = fmaf(wr, __low2float(v2), pa);   // dim 2 lane
            pb = fmaf(wr, __high2float(v2), pb);  // dim 2 lane + 1
          }
          L = fmaf(L, sc, lw); oa = fmaf(oa, sc, pa); ob = fmaf(ob, sc, pb);
          M = Mn;
          if (ps + 1 < 8) {
#pragma unroll
            for (int m = 0; m < 8; ++m) kc[m] = kn[m];
#ifndef V2_CTX_KONLY
#pragma unroll
            for (int rr = 0; rr < 16; ++rr) vc[rr] = vn[rr];
#endif
          }
        }
        ld_wb8(nb, P.cross_out_t[j], warp * 16, lane);  // cross_out unit 0 in flight over the combine
        float* cp = &s.cpart[st][h][hf][0];
        if (lane == 0) { cp[0] = M; cp[1] = L; }
        cp[2 + 2 * lane] = oa;
        cp[2 + 2 * lane + 1] = ob;
      }
#else
      {  // v4 context: warp w = window rows 16 w .. 16 w + 15, every head, both streams. Lane = (head h = lane >> 3, octet jl = lane & 7):
         // dims 8 jl .. 8 jl + 7 of head h, so a row's keys (512 B) and values (512 B) are one coalesced load each; the rotation partner
         // k[d ^ 32] comes from lane jl ^ 4; scores reduced over the head's 8 lanes (xor butterfly: every lane holds the same bits);
         // per-row online softmax per (stream, head); the next row's keys / values in flight.
        const int h = lane >> 3, jl = lane & 7, dl0 = 8 * (jl & 3);
        float qv[2][8];
        ld8(&s.qh[0][h * HD + 8 * jl], qv[0]); ld8(&s.qh[1][h * HD + 8 * jl], qv[1]);
        float M[2] = {-1e30f, -1e30f}, L[2] = {0.f, 0.f}, O[2][8];
#pragma unroll
        for (int e = 0; e < 8; ++e) { O[0][e] = 0.f; O[1][e] = 0.f; }
        const char* rb = reinterpret_cast<const char*>(P.ctx + ((size_t)b * WIN * NBLK + j) * 2 * D) + lane * 16;  // row r: + r * 2048 B
        const int r0 = warp * 16;
        uint4 kn = ldnc(rb + (size_t)r0 * 2048), vn = ldnc(rb + (size_t)r0 * 2048 + 512);
#pragma unroll 1
        for (int i2 = 0; i2 < 16; ++i2) {
          const int r = r0 + i2;
          const uint4 kc = kn, vcu = vn;
          if (i2 + 1 < 16) { kn = ldnc(rb + (size_t)(r + 1) * 2048); vn = ldnc(rb + (size_t)(r + 1) * 2048 + 512); }
          uint4 kp;
          kp.x = __shfl_xor_sync(0xffffffffu, kc.x, 4); kp.y = __shfl_xor_sync(0xffffffffu, kc.y, 4);
          kp.z = __shfl_xor_sync(0xffffffffu, kc.z, 4); kp.w = __shfl_xor_sync(0xffffffffu, kc.w, 4);
          float kk[8], pk[8], cs[8], sn[8];
          cvt8(kc, kk); cvt8(kp, pk);
          ld8(&s.ccos[r][dl0], cs); ld8(&s.csin[r][dl0], sn);
          float sc0 = 0.f, sc1 = 0.f;
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float sne = (P.mut == 1) ? -sn[e] : sn[e];
            // d < 32 (jl < 4): k[d] cos - k[d + 32] sin; d >= 32: k[d] cos + k[d - 32] sin (the partner is k[d ^ 32])
            const float kv = (jl < 4) ? (kk[e] * cs[e] - pk[e] * sne) : (kk[e] * cs[e] + pk[e] * sne);
            sc0 = fmaf(qv[0][e], kv, sc0);
            sc1 = fmaf(qv[1][e], kv, sc1);
          }
#pragma unroll
          for (int o = 1; o < 8; o <<= 1) { sc0 += __shfl_xor_sync(0xffffffffu, sc0, o); sc1 += __shfl_xor_sync(0xffffffffu, sc1, o); }
          const bool vr = s.wvalid[r] != 0;
          float vv[8];
          cvt8(vcu, vv);
#pragma unroll
          for (int st = 0; st < 2; ++st) {
            const float sv = vr ? (st ? sc1 : sc0) : -1e30f;
            const float Mn = fmaxf(fmaxf(M[st], sv), -1e30f);
            const float scl = __expf(M[st] - Mn);
            const float w = vr ? __expf(sv - Mn) : 0.f;
            L[st] = fmaf(L[st], scl, w);
#pragma unroll
            for (int e = 0; e < 8; ++e) O[st][e] = fmaf(O[st][e], scl, w * vv[e]);
            M[st] = Mn;
          }
        }
        ld_tile(nb, P.cross_out_t[j] + (size_t)(warp * 16) * D, lane);  // cross_out tile 0 in flight over the combine
#pragma unroll
        for (int st = 0; st < 2; ++st) {
          float* cp = &s.cpart2[st][h][warp][0];
          if (jl == 0) { cp[0] = M[st]; cp[1] = L[st]; }
#pragma unroll
          for (int e = 0; e < 8; ++e) cp[2 + 8 * jl + e] = O[st][e];
        }
      }
#endif
      __syncthreads(); PH(8);
#ifdef V4_CTX_OLD
      {  // combine the two window halves: thread t = (stream, column)
        const int st = t >> 8, col = t & (D - 1), h = col / HD, d = col % HD;
        const float* p0 = s.cpart[st][h][0];
        const float* p1 = s.cpart[st][h][1];
        const float M = fmaxf(p0[0], p1[0]);
        const float s0 = __expf(p0[0] - M), s1 = __expf(p1[0] - M);
        const float L = fmaf(p0[1], s0, p1[1] * s1);
        const float O = fmaf(p0[2 + d], s0, p1[2 + d] * s1);
        s.att[st][col] = bf(L > 0.f ? O / L : 0.f);
      }
#else
      {  // v4 combine: thread t = (stream, column): the 16 warps' partials in warp order (fixed order)
        const int st = t >> 8, col = t & (D - 1), h = col / HD, d = col % HD;
        float Mx = s.cpart2[st][h][0][0];
#pragma unroll
        for (int w = 1; w < 16; ++w) Mx = fmaxf(Mx, s.cpart2[st][h][w][0]);
        float L = 0.f, O = 0.f;
#pragma unroll
        for (int w = 0; w < 16; ++w) {
          const float* p = s.cpart2[st][h][w];
          const float sw = __expf(p[0] - Mx);
          L = fmaf(p[1], sw, L);
          O = fmaf(p[2 + d], sw, O);
        }
        const float av = bf(L > 0.f ? O / L : 0.f);
        s.att[st][col] = av;
        s.attp[st * ANPS + pidx(col)] = __float2bfloat16_rn(av);
      }
#endif
      __syncthreads(); PH(9);
      {  // cross_out residual (v5: 2 MMA tiles a warp)
#pragma unroll
        for (int pz = 0; pz < 2; ++pz) {
          uint4 cu[8]; cp8(cu, nb);
          if (pz == 0) ld_tile(nb, P.cross_out_t[j] + (size_t)(warp * 16 + 8) * D, lane);
          else ld_tile(nb, P.gate_up_t[j] + (size_t)(warp * 8) * 8 * D, lane);  // gate tile 0
          float o0, o1;
          mma_unit_p(&s.attp[0], cu, lane, o0, o1);
          if (lane < 8) {
            const int g = lane >> 2, col = warp * 16 + pz * 8 + 2 * (lane & 3);
            s.xb[g][col] = bf(s.xa[g][col] + o0);
            s.xb[g][col + 1] = bf(s.xa[g][col + 1] + o1);
          }
        }
      }
      __syncthreads(); PH(10);
      // ---- MLP: norm, gate / up (8 + 8 tiles a warp), SiLU-mul, down (16 columns a warp in 4 passes of 4, 2 units a pass) + residual
      norm_rows_to_an512(&s.xb[0][0], &s.xb[1][0], &s.nw[3 * j + 2][0], P.eps_blk, lane, s.an, s.anp);
      __syncthreads(); PH(11);
#pragma unroll 1
      for (int tt = 0; tt < 8; ++tt) {
        const int col0 = (warp * 8 + tt) * 8;
        float g0, g1, u0, u1;
#ifdef V3_GU_NOPF
        {  // gate tile tt (tile 0 is in nb), then up tile tt, loaded at their use; down unit 0 issued after the last up tile
          uint4 cu[8];
          if (tt == 0) cp8(cu, nb); else ld_tile(cu, P.gate_up_t[j] + (size_t)col0 * D, lane);
          MMA_A(cu, g0, g1);
        }
        {
          uint4 cu[8]; ld_tile(cu, P.gate_up_t[j] + (size_t)(4 * D + col0) * D, lane);
          if (tt + 1 == 8) ld_s512(nb, reinterpret_cast<const char*>(P.down_t[j] + (size_t)(warp * 16) * (4 * D)) + lane * 16);
          MMA_A(cu, u0, u1);
        }
#else
        {
          uint4 cu[8]; cp8(cu, nb);
          ld_tile(nb, P.gate_up_t[j] + (size_t)(4 * D + col0) * D, lane);  // up tile tt
          MMA_A(cu, g0, g1);
        }
        {
          uint4 cu[8]; cp8(cu, nb);
          if (tt + 1 < 8) ld_tile(nb, P.gate_up_t[j] + (size_t)(col0 + 8) * D, lane);  // gate tile tt + 1
          else ld_s512(nb, reinterpret_cast<const char*>(P.down_t[j] + (size_t)(warp * 16) * (4 * D)) + lane * 16);  // down tile 0, k-pairs 0..7
          MMA_A(cu, u0, u1);
        }
#endif
        if (lane < 8) {
          const int g = lane >> 2, q4 = lane & 3;
          const float ga = bf(g0), gb = bf(g1), ua = bf(u0), ub = bf(u1);
          const float h0v = bf(ga / (1.f + __expf(-ga)) * ua), h1v = bf(gb / (1.f + __expf(-gb)) * ub);
          s.h[g][col0 + 2 * q4] = h0v;
          s.h[g][col0 + 2 * q4 + 1] = h1v;
          s.hp[g * HPS + pidx(col0 + 2 * q4)] = __float2bfloat16_rn(h0v);
          s.hp[g * HPS + pidx(col0 + 2 * q4 + 1)] = __float2bfloat16_rn(h1v);
        }
      }
      __syncthreads(); PH(12);
#pragma unroll 1
      for (int tq2 = 0; tq2 < 2; ++tq2) {  // v5 down: 2 MMA tiles a warp (columns 16 warp + 8 tq2), K 1024 in 4 units of 8 k-pairs
        const int col0 = warp * 16 + tq2 * 8;
        const char* tb = reinterpret_cast<const char*>(P.down_t[j] + (size_t)col0 * (4 * D)) + lane * 16;
        float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
          uint4 cu[8]; cp8(cu, nb);
          if (ch + 1 < 4) ld_s512(nb, tb + (ch + 1) * 4096);
          else if (tq2 == 0) ld_s512(nb, reinterpret_cast<const char*>(P.down_t[j] + (size_t)(col0 + 8) * (4 * D)) + lane * 16);
          else if (j + 1 < NBLK) ld_tile(nb, P.qkv_t[j + 1] + (size_t)i * 3 * D * D + (size_t)(warp * 6) * 8 * D, lane);
          else ld_state(nb, P.state_t, warp * 16, lane);
          mma_acc8(&s.hp[0], HPS, ch * 8, cu, lane, d0, d1);
        }
        if (lane < 8) {
          const int g = lane >> 2, col = col0 + 2 * (lane & 3);
          s.xc[g][col] = bf(s.xb[g][col] + (d0[0] + d1[0]));
          s.xc[g][col + 1] = bf(s.xb[g][col + 1] + (d0[1] + d1[1]));
        }
      }
      __syncthreads(); PH(13);
    }
    // ---- slot values used by the head / pool / pick, loaded early (v0 loaded them at their use points)
#ifdef V3_POOL_OLD
    float pre4[4], un4[4], nz4[4];
#else
    float pre4[4], un8[8], nz4[4];
#endif
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      pre4[q] = P.pre[((size_t)b * S + i) * 2 * D + D + warp * 16 + q * 4 + (lane >> 3)];
#ifdef V3_POOL_OLD
      un4[q] = ldbf(P.unary + ((size_t)b * S + i) * POOL + t + T * q);
#else
      un8[q] = ldbf(P.unary + ((size_t)b * S + i) * POOL + warp * 128 + q * 16 + (lane >> 1));
      un8[q + 4] = ldbf(P.unary + ((size_t)b * S + i) * POOL + warp * 128 + (q + 4) * 16 + (lane >> 1));
#endif
      nz4[q] = P.noise[((size_t)b * S + i) * POOL + warp * 128 + lane + 32 * q];
    }
    // ---- head: state = rmsnorm(stream 1) in FP32; hidden_part + state @ state^T (16 columns a warp, 4 units of 4); SiLU
    {
      float xv[2][4];
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const float4 a = *reinterpret_cast<const float4*>(&s.xc[1][(lane + 32 * q) * 4]);
        xv[q][0] = a.x; xv[q][1] = a.y; xv[q][2] = a.z; xv[q][3] = a.w;
      }
      float ss = 0.f;
#pragma unroll
      for (int q = 0; q < 2; ++q)
#pragma unroll
        for (int e = 0; e < 4; ++e) ss = fmaf(xv[q][e], xv[q][e], ss);
      ss = warp_sum(ss);
      const float rs = rsqrtf((ss * (1.f / (float)D)) + P.eps_out);
      float in4[2][4];
#pragma unroll
      for (int q = 0; q < 2; ++q)
#pragma unroll
        for (int e = 0; e < 4; ++e) in4[q][e] = __fmul_rn(__fmul_rn(xv[q][e], rs), __bfloat162float(s.nw[3 * NBLK][(lane + 32 * q) * 4 + e]));
#pragma unroll
      for (int pz = 0; pz < 4; ++pz) {
        const int c0 = warp * 16 + pz * 4;
        uint4 cu[8]; cp8(cu, nb);
        if (pz + 1 < 4) ld_state(nb, P.state_t, c0 + 4, lane);
#ifdef V3_POOL_OLD
        else ld_pool(nb, P.ep2 + (size_t)s.cand[t] * D, 0);  // pool: candidate t, dims 0..63
#endif
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int q = 0; q < 2; ++q)
#pragma unroll
          for (int cc = 0; cc < 4; ++cc) {
            const float* wf = reinterpret_cast<const float*>(&cu[cc * 2 + q]);
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[cc] = fmaf(in4[q][e], wf[e], acc[cc]);
          }
        const float v = treduce<4>(acc, lane);  // index lane >> 3 = column
        if ((lane & 7) == 0) {
          const int col = c0 + (lane >> 3);
          const float pre = pre4[pz] + v;
          P.head_in[((size_t)b * S + i) * D + col] = pre;
          s.cvec[col] = pre / (1.f + __expf(-pre));
        }
      }
    }
    __syncthreads(); PH(14);
#ifndef V3_POOL_OLD
    // ---- pool scores (v3, coalesced): warp w scores candidates k = w * 128 + 16 bb + r; one candidate row a load (lane l holds dims
    // 8 l .. 8 l + 7: 512 B contiguous, 4 lines), 8 FMAs a lane a row, then a fixed-order transpose-reduce of 16 rows over the lanes
    // (lanes 2 r, 2 r + 1 get row r); + unary. Reorder class vs v0 (per-candidate sum order changes).
    {
      float cv[8];
      ld8(&s.cvec[lane * 8], cv);
#pragma unroll 1
      for (int bb = 0; bb < 8; ++bb) {
        const int kb = warp * 128 + bb * 16;
        float part[16];
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
          uint4 rw[4];
#pragma unroll
          for (int r = 0; r < 4; ++r) rw[r] = ldnc(P.ep2 + (size_t)s.cand[kb + g4 * 4 + r] * D + lane * 8);
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            float w[8]; cvt8(rw[r], w);
            float a = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) a = fmaf(w[e], cv[e], a);
            part[g4 * 4 + r] = a;
          }
        }
        const float sum = treduce<16>(part, lane);  // lanes 2 r, 2 r + 1: row r
        float unm = un8[0];
#pragma unroll
        for (int q = 1; q < 8; ++q) if (bb == q) unm = un8[q];
        if ((lane & 1) == 0) s.psc[kb + (lane >> 1)] = unm + sum;
      }
      if (i + 1 < S) ld_tile(nb, P.qkv_t[0] + (size_t)(i + 1) * 3 * D * D + (size_t)(warp * 6) * 8 * D, lane);  // next slot's qkv tile 0
    }
#else
    // ---- pool scores: 2048 candidates, 4 a thread (k = t + 512 m); row . correction in FP32 (two chains), + unary; 4 units a row
    {
#pragma unroll 1
      for (int m = 0; m < POOL / T; ++m) {
        const int k = t + T * m;
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int g = 0; g < D / 64; ++g) {
          uint4 cu[8]; cp8(cu, nb);
          if (g + 1 < D / 64) ld_pool(nb, P.ep2 + (size_t)s.cand[k] * D, g + 1);
          else if (m + 1 < POOL / T) ld_pool(nb, P.ep2 + (size_t)s.cand[k + T] * D, 0);
          else if (i + 1 < S) ld_tile(nb, P.qkv_t[0] + (size_t)(i + 1) * 3 * D * D + (size_t)(warp * 6) * 8 * D, lane);  // next slot
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            float w[8], c8[8];
            cvt8(cu[u], w);
            ld8(&s.cvec[g * 64 + u * 8], c8);
#pragma unroll
            for (int e = 0; e < 4; ++e) { a0 = fmaf(w[e], c8[e], a0); a1 = fmaf(w[4 + e], c8[4 + e], a1); }
          }
        }
        float unm = un4[0];
#pragma unroll
        for (int q = 1; q < 4; ++q) if (m == q) unm = un4[q];
        s.psc[k] = unm + (a0 + a1);
      }
    }
#endif
    __syncthreads(); PH(15);
    {  // per warp: its 128 candidates (k = warp * 128 + lane + 32 mm), d1b's per-CTA statistics form
      float psc[4];
      float gm = -INFINITY; int gi = 0x7fffffff;
      float m = -INFINITY;
#pragma unroll
      for (int mm = 0; mm < 4; ++mm) {
        const int k = warp * 128 + lane + 32 * mm;
        psc[mm] = s.psc[k];
        const float v = psc[mm];
        if (v > gm || (v == gm && k < gi)) { gm = v; gi = k; }
        m = fmaxf(m, v / temp);
      }
      for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, gm, o); const int oi = __shfl_xor_sync(0xffffffffu, gi, o);
        if (ov > gm || (ov == gm && oi < gi)) { gm = ov; gi = oi; }
      }
      m = warp_max(m);
      float z = 0.f, rv = -1.f; int ri = 0x7fffffff;
#pragma unroll
      for (int mm = 0; mm < 4; ++mm) {
        const int k = warp * 128 + lane + 32 * mm;
        const float w = __expf(psc[mm] / temp - m);
        z += w;
        const float nz = fmaxf(nz4[mm], 1.1754943508222875e-38f);
        const float r = w / nz;
        if (r > rv || (r == rv && k < ri)) { rv = r; ri = k; }
      }
      z = warp_sum(z);
      for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, rv, o); const int oi = __shfl_xor_sync(0xffffffffu, ri, o);
        if (ov > rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; }
      }
      if (lane == 0) {
        float* o = &s.stats[warp][0];
        o[0] = m; o[1] = z; o[2] = rv; o[3] = __int_as_float(ri); o[4] = gm; o[5] = __int_as_float(gi);
      }
    }
    __syncthreads(); PH(16);
    {  // every warp combines the 16 warps' statistics (d1b's cross-CTA combine; ties to the lowest warp), then q of this slot
      const int cc = lane & 15;
      const float sm = s.stats[cc][0], sz = s.stats[cc][1], srv = s.stats[cc][2], sg = s.stats[cc][4];
      const int sbi = __float_as_int(s.stats[cc][3]), sgi = __float_as_int(s.stats[cc][5]);
      float M = sm;
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
      const float scl = __expf(sm - M);
      float Z = sz * scl;
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) Z += __shfl_xor_sync(0xffffffffu, Z, o);
      float bv = srv * scl; int bc = cc;
      float gv = sg; int gc = cc;
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oc = __shfl_xor_sync(0xffffffffu, bc, o);
        if (ov > bv || (ov == bv && oc < bc)) { bv = ov; bc = oc; }
        const float og = __shfl_xor_sync(0xffffffffu, gv, o); const int ogc = __shfl_xor_sync(0xffffffffu, gc, o);
        if (og > gv || (og == gv && ogc < gc)) { gv = og; gc = ogc; }
      }
      const int bi = __shfl_sync(0xffffffffu, sbi, bc);
      const int gbi = __shfl_sync(0xffffffffu, sgi, gc);
      const int pick_idx = greedy ? gbi : bi;
      prev = s.cand[pick_idx];
      if (t == 0) P.picks[(size_t)b * S + i] = prev;
      for (int k = t; k < POOL; k += T)
        P.q[((size_t)b * S + i) * POOL + k] = greedy ? (k == gbi ? 1.f : 0.f) : __expf(s.psc[k] / temp - M) / Z;
    }
    __syncthreads(); PH(17);  // psc / stats / cvec are rewritten by the next slot
  }
#ifdef D1O_PROF
  if (threadIdx.x == 0) {
    unsigned long long g1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1) :: "memory");
    long long tot = 0; for (int q = 0; q < 18; ++q) { P.prof[(size_t)blockIdx.x * 24 + q] = s.ph[q]; tot += s.ph[q]; }
    P.prof[(size_t)blockIdx.x * 24 + 18] = tot; P.prof[(size_t)blockIdx.x * 24 + 19] = (long long)(g1 - d1o_gt0);
  }
#endif
}

extern "C" int d1b_layout() { return 6; }  // v5: every block weight (qkv, self_out, cross_q, cross_out, gate_up, down) in MMA fragment order
extern "C" int d1b_schedchk() { return 0; }
extern "C" int d1b_smem_bytes() { return (int)sizeof(Smem); }
extern "C" int d1b_xwar_form() { return 36; }  // d1o v5: no cross-CTA exchange
extern "C" int d1b_jitter() { return 0; }
// co-resident CTAs on the device (the 'clusters' of the d1b rig's wave arithmetic: one CTA a request here)
extern "C" int d1b_max_active_clusters() {
  cudaError_t e = cudaFuncSetAttribute(d1o_rollout, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(Smem));
  if (e != cudaSuccess) return -1000 - (int)e;
  int per = 0, dev = 0, sms = 0;
  e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, d1o_rollout, T, sizeof(Smem));
  if (e != cudaSuccess) return -3000 - (int)e;
  cudaGetDevice(&dev); cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  return per * sms;
}
extern "C" int d1b_launch(const Params* p, int B, cudaStream_t stream) {
  static bool init = false;
  if (!init) {
    cudaError_t e = cudaFuncSetAttribute(d1o_rollout, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(Smem));
    if (e != cudaSuccess) return 1000 + (int)e;
    init = true;
  }
  d1o_rollout<<<B, T, sizeof(Smem), stream>>>(*p);
  return (int)cudaGetLastError();
}
