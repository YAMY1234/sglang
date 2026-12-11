// SPDX-License-Identifier: Apache-2.0
// KDA ReplaySSM commit fold, F6 form (wkda, K31HT_KDA_FOLD=f6 | f6w2; default off). Bit-identical to kda_replayssm_exact_fold_kernel
// (BV 16, num_warps 1) at K = V = 128, max_cache_len 8 or 16 (<= 8 committed tokens): one block per (request, layer-head) computes each
// committed token's k L2-norm / exp(g) / v / beta ONCE into shared memory (the stock lane map and norm tree: in-thread
// ((p0 + p2) + (p1 + p3)), shfl.bfly 16, 8, 4, 2, 1 with add(own, partner); sqrt.approx.ftz, div.full, ex2.approx(g * log2e)), and its
// W warps walk the head's 8 V-tiles (8 / W each); each 8 KB state tile is cp.async'd into a per-warp shared stage while the previous tile
// computes. Per column: decay, the per-column K dot as a reduce-scatter butterfly with the stock operand pairs (IEEE add commutes, so every
// partial sum equals the stock one), delta, rank-1 update; explicit .rn arithmetic (no contraction), as the stock SASS.
// Index arrays: flags bit 0 = state indices int64 (else int32), bit 1 = accept lens int64, bit 2 = separate ring indices present
// (negative = padding row, skipped), bit 3 = ring indices int64, bit 4 = track indices int32 (else int64), bit 5 = track steps int32
// (else int64), bit 7 = destination indices int64. Separate _dst / _map symbols
// select per-batch destinations / a destination table indexed by logical ring slot.
// Every index array is contiguous (the host wrapper checks). n_commit > 8 traps (the wrapper engages only at
// max_cache_len 8 or 16; L only addresses the ring).
// wkda f6x (11-23): + f6w8b / f6p4b (W8 / P4 with __launch_bounds__(256, 2)) and f6x8 (two items a 256-thread block, every warp one V-tile
// of each item, foldk6_x2); knobs K31HT_KDA_FOLD=f6w8b | f6p4b | f6x8. Natural / f6w8 / f6p4 kernels unchanged.
typedef unsigned short bf16_t;
typedef unsigned long long u64;

__device__ __forceinline__ float bf2f(bf16_t u) { return __uint_as_float(((unsigned)u) << 16); }
__device__ __forceinline__ float mul_rn(float a, float b) { float d; asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b)); return d; }
__device__ __forceinline__ float add_rn(float a, float b) { float d; asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b)); return d; }
__device__ __forceinline__ float sub_rn(float a, float b) { float d; asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b)); return d; }
__device__ __forceinline__ float sqrt_aftz(float a) { float d; asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(d) : "f"(a)); return d; }
__device__ __forceinline__ float div_full(float a, float b) { float d; asm("div.full.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b)); return d; }
__device__ __forceinline__ float ex2_a(float a) { float d; asm("ex2.approx.f32 %0, %1;" : "=f"(d) : "f"(a)); return d; }
__device__ __forceinline__ u64 pk(float lo, float hi) { u64 r; asm("mov.b64 %0, {%1, %2};" : "=l"(r) : "f"(lo), "f"(hi)); return r; }
__device__ __forceinline__ void upk(u64 v, float& lo, float& hi) { asm("mov.b64 {%0, %1}, %2;" : "=f"(lo), "=f"(hi) : "l"(v)); }
__device__ __forceinline__ u64 mul2(u64 a, u64 b) { u64 d; asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(d) : "l"(a), "l"(b)); return d; }
__device__ __forceinline__ u64 add2(u64 a, u64 b) { u64 d; asm("add.rn.f32x2 %0, %1, %2;" : "=l"(d) : "l"(a), "l"(b)); return d; }
__device__ __forceinline__ u64 fma2(u64 a, u64 b, u64 c) { u64 d; asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(d) : "l"(a), "l"(b), "l"(c)); return d; }
__device__ __forceinline__ void cp_async16(float* smem, const float* gmem) {
  const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ long long ld_index(u64 p, long long i, bool is64) {
  return is64 ? reinterpret_cast<const long long*>(p)[i] : (long long)reinterpret_cast<const int*>(p)[i];
}

// wkda f6form (11-23): PAIR = two (request, layer-head) items a block (2 W warps; half h = warps [h W, h W + W) folds request 2 blockIdx.x + h with
// its own records / stages at shared offset h * (records + W stages)). The half's records barrier is a per-half named barrier (unaligned
// barrier.sync, id 1 + h, 32 W threads): the two halves run different ids, and a null / padding half returns before it. Natural forms: PAIR
// false, every expression as before.
template <int W, bool TRACK, bool MUT, bool PAIR = false, int DST = 0>
__device__ __forceinline__ void foldk6_body(
    u64 p_h0, u64 p_rawv, u64 p_rawk, u64 p_gk, u64 p_beta, u64 p_idx, u64 p_acc, u64 p_tidx, u64 p_tstep, u64 p_ring, u64 p_dst,
    long long s_state_slot, long long s_rawv_slot, long long s_rawk_slot, long long s_gk_slot, long long s_beta_slot,
    long long s_state_layer, long long s_rawv_layer, long long s_rawk_layer, long long s_gk_layer, long long s_beta_layer,
    long long HV, long long H, long long L, long long null_id, long long flags) {
  constexpr int K = 128, V = 128, BV = 16, NT = V / BV, TPW = NT / W, MAXT = 8;
  constexpr int RG = 2, NK = 32 / RG, CPL = BV / RG, LOGNK = 4, LOGC = 3;  // F5 g2_rs1 per-tile map
  static_assert(NT % W == 0, "W must divide 8");
  extern __shared__ __align__(16) unsigned char f6_smem[];
  constexpr int PAIR_BYTES = 2 * MAXT * K * 4 + MAXT * V * 2 + MAXT * 4 + W * BV * K * 4;  // records 10272 + W 8 KB stages
  const int half = PAIR ? (int)(threadIdx.x / (32 * W)) : 0;
  float* kn_s = reinterpret_cast<float*>(f6_smem + half * PAIR_BYTES);  // [MAXT][K]
  float* ex_s = kn_s + MAXT * K;                                // [MAXT][K]
  bf16_t* v_s = reinterpret_cast<bf16_t*>(ex_s + MAXT * K);    // [MAXT][V]
  float* b_s = reinterpret_cast<float*>(v_s + MAXT * V);       // [MAXT]
  float* stage_all = b_s + MAXT;                                // byte offset 10272 (16-B aligned); W x [BV][K]
  const int lane = threadIdx.x & 31, w = PAIR ? (int)((threadIdx.x >> 5) % W) : (int)(threadIdx.x >> 5);
  float* stage = stage_all + w * (BV * K);
  const int g = lane / NK, r = lane % NK;
  const long long i_n = PAIR ? 2LL * (long long)blockIdx.x + half : (long long)blockIdx.x;
  const long long i_hvl = blockIdx.y;
  const long long i_layer = i_hvl / HV;
  const long long i_hv = i_hvl % HV;
  const long long i_h = i_hv / (HV / H);
  float* h0 = reinterpret_cast<float*>(p_h0) + i_layer * s_state_layer;
  const bf16_t* rawv = reinterpret_cast<const bf16_t*>(p_rawv) + i_layer * s_rawv_layer;
  const bf16_t* rawk = reinterpret_cast<const bf16_t*>(p_rawk) + i_layer * s_rawk_layer;
  const float* gk = reinterpret_cast<const float*>(p_gk) + i_layer * s_gk_layer;
  const float* beta = reinterpret_cast<const float*>(p_beta) + i_layer * s_beta_layer;
  const long long state_idx = ld_index(p_idx, i_n, (flags & 1) != 0);
  if (state_idx <= null_id) return;  // uniform per block (as the stock kernel's early returns)
  long long ring_idx = state_idx;
  if (flags & 4) {
    ring_idx = ld_index(p_ring, i_n, (flags & 8) != 0);
    if (ring_idx < 0) return;  // padding row (stock SEPARATE_RING_INDEX)
  }
  const long long dst_row = DST == 2 ? ring_idx : i_n;
  const long long dst_idx = DST ? ld_index(p_dst, dst_row, (flags & 128) != 0) : state_idx;
  if (dst_idx <= null_id) return;
  const int n_commit = (int)ld_index(p_acc, i_n, (flags & 2) != 0);
  if (n_commit <= 0) return;
  if (n_commit > MAXT) __trap();
  long long track_idx = null_id, track_step = -1;
  if (TRACK) {
    track_idx = ld_index(p_tidx, i_n, (flags & 16) == 0);
    track_step = (int)ld_index(p_tstep, i_n, (flags & 32) == 0);
  }
  float* gbase = h0 + state_idx * s_state_slot + i_hv * V * K;
  const int tile0 = w * TPW;
  {  // first tile of this warp: in flight while the records are computed
    const float* src = gbase + (long long)tile0 * BV * K;
#pragma unroll
    for (int m = 0; m < 16; m++) cp_async16(stage + 4 * (lane + 32 * m), src + 4 * (lane + 32 * m));
    cp_async_commit();
  }
  // ---- records, once a block (stock lane map and norm tree)
  {
    const bf16_t* kb = rawk + ring_idx * s_rawk_slot + i_h * L * K;
    const float* gb = gk + ring_idx * s_gk_slot + i_hv * L * K;
    const bf16_t* vb = rawv + ring_idx * s_rawv_slot + i_hv * L * V;
    const float* pb_ = beta + ring_idx * s_beta_slot + i_hv * L;
    const float log2e = __uint_as_float(0x3FB8AA3Bu);
    for (int t = w; t < n_commit; t += W) {
      const uint2 kk = *reinterpret_cast<const uint2*>(kb + (long long)t * K + 4 * lane);
      const float4 gg = *reinterpret_cast<const float4*>(gb + (long long)t * K + 4 * lane);
      const uint2 vv = *reinterpret_cast<const uint2*>(vb + (long long)t * V + 4 * lane);
      const float k0 = bf2f((bf16_t)(kk.x & 0xffffu)), k1 = bf2f((bf16_t)(kk.x >> 16));
      const float k2 = bf2f((bf16_t)(kk.y & 0xffffu)), k3 = bf2f((bf16_t)(kk.y >> 16));
      const float4 e4 = make_float4(ex2_a(mul_rn(gg.x, log2e)), ex2_a(mul_rn(gg.y, log2e)), ex2_a(mul_rn(gg.z, log2e)),
                                    ex2_a(mul_rn(gg.w, log2e)));
      float ss = add_rn(add_rn(mul_rn(k0, k0), mul_rn(k2, k2)), add_rn(mul_rn(k1, k1), mul_rn(k3, k3)));
      if (MUT) {
#pragma unroll
        for (int m = 1; m <= 16; m <<= 1) ss = add_rn(ss, __shfl_xor_sync(0xffffffffu, ss, m));
      } else {
#pragma unroll
        for (int m = 16; m >= 1; m >>= 1) ss = add_rn(ss, __shfl_xor_sync(0xffffffffu, ss, m));
      }
      const float rn = sqrt_aftz(add_rn(ss, __uint_as_float(0x358637BDu)));
      *reinterpret_cast<float4*>(kn_s + t * K + 4 * lane) = make_float4(div_full(k0, rn), div_full(k1, rn), div_full(k2, rn), div_full(k3, rn));
      *reinterpret_cast<float4*>(ex_s + t * K + 4 * lane) = e4;
      *reinterpret_cast<uint2*>(v_s + t * V + 4 * lane) = vv;
      if (lane == 0) b_s[t] = pb_[t];
    }
  }
  if (PAIR) {
    asm volatile("barrier.sync %0, %1;" :: "r"(1 + half), "r"(32 * W) : "memory");
  } else {
    __syncthreads();
  }
  // ---- V-tiles of this warp
  for (int it = 0; it < TPW; it++) {
    const int tile = tile0 + it;
    cp_async_wait_all();
    __syncwarp();
    float h[RG][CPL][4];
#pragma unroll
    for (int j = 0; j < CPL; j++)
#pragma unroll
      for (int q = 0; q < RG; q++) {
        const float4 v4 = *reinterpret_cast<const float4*>(stage + (g * CPL + j) * K + 4 * (r + NK * q));
        h[q][j][0] = v4.x; h[q][j][1] = v4.y; h[q][j][2] = v4.z; h[q][j][3] = v4.w;
      }
    __syncwarp();  // every lane's stage reads are done before the next tile's cp.async overwrites the stage
    if (it + 1 < TPW) {
      const float* src = gbase + (long long)(tile + 1) * BV * K;
#pragma unroll
      for (int m = 0; m < 16; m++) cp_async16(stage + 4 * (lane + 32 * m), src + 4 * (lane + 32 * m));
      cp_async_commit();
    }
    for (int t = 0; t < n_commit; t++) {
      float kn[RG][4], ex[RG][4];
#pragma unroll
      for (int q = 0; q < RG; q++) {
        const float4 a = *reinterpret_cast<const float4*>(kn_s + t * K + 4 * (r + NK * q));
        const float4 e = *reinterpret_cast<const float4*>(ex_s + t * K + 4 * (r + NK * q));
        kn[q][0] = a.x; kn[q][1] = a.y; kn[q][2] = a.z; kn[q][3] = a.w;
        ex[q][0] = e.x; ex[q][1] = e.y; ex[q][2] = e.z; ex[q][3] = e.w;
      }
      const uint4 v8 = *reinterpret_cast<const uint4*>(v_s + t * V + tile * BV + g * CPL);
      float vcol[CPL];
      vcol[0] = bf2f((bf16_t)(v8.x & 0xffffu)); vcol[1] = bf2f((bf16_t)(v8.x >> 16));
      vcol[2] = bf2f((bf16_t)(v8.y & 0xffffu)); vcol[3] = bf2f((bf16_t)(v8.y >> 16));
      vcol[4] = bf2f((bf16_t)(v8.z & 0xffffu)); vcol[5] = bf2f((bf16_t)(v8.z >> 16));
      vcol[6] = bf2f((bf16_t)(v8.w & 0xffffu)); vcol[7] = bf2f((bf16_t)(v8.w >> 16));
      const float bt = b_s[t];
      // decay, products, per-stock-lane sums (F5 g2_rs1)
      float sq[RG][CPL];
#pragma unroll
      for (int q = 0; q < RG; q++)
#pragma unroll
        for (int j = 0; j < CPL; j++) {
          u64 hd01 = mul2(pk(h[q][j][0], h[q][j][1]), pk(ex[q][0], ex[q][1]));
          u64 hd23 = mul2(pk(h[q][j][2], h[q][j][3]), pk(ex[q][2], ex[q][3]));
          upk(hd01, h[q][j][0], h[q][j][1]);
          upk(hd23, h[q][j][2], h[q][j][3]);
          const u64 p01 = mul2(pk(kn[q][0], kn[q][1]), hd01);
          const u64 p23 = mul2(pk(kn[q][2], kn[q][3]), hd23);
          float lo, hi;
          upk(add2(p01, p23), lo, hi);  // (e0 + e2, e1 + e3)
          sq[q][j] = add_rn(lo, hi);
        }
      // in-thread butterfly level xor 16 (stock lanes r and r + 16)
      float cur[CPL];
#pragma unroll
      for (int j = 0; j < CPL; j++) cur[j] = add_rn(sq[0][j], sq[1][j]);
      // reduce-scatter over lane bits 8, 4, 2 (8 -> 1 column), all-reduce over bit 1, all-gather back (F5 RS form)
#pragma unroll
      for (int lev = 0; lev < LOGNK; lev++) {
        const int m = (NK / 2) >> lev;
        if (lev < LOGC) {
          const int n = CPL >> lev;
          const bool up = (lane & m) != 0;
#pragma unroll
          for (int i = 0; i < n / 2; i++) {
            const float send = up ? cur[i] : cur[i + n / 2];
            const float keep = up ? cur[i + n / 2] : cur[i];
            cur[i] = add_rn(keep, __shfl_xor_sync(0xffffffffu, send, m));
          }
        } else {
          cur[0] = add_rn(cur[0], __shfl_xor_sync(0xffffffffu, cur[0], m));
        }
      }
      float dot[CPL];
#pragma unroll
      for (int j = 0; j < CPL; j++) dot[j] = __shfl_sync(0xffffffffu, cur[0], (lane & ~(NK - 1)) | (j << 1));
      float bv[CPL];
#pragma unroll
      for (int j = 0; j < CPL; j++) bv[j] = mul_rn(sub_rn(vcol[j], dot[j]), bt);
#pragma unroll
      for (int q = 0; q < RG; q++)
#pragma unroll
        for (int j = 0; j < CPL; j++) {
          const u64 bb = pk(bv[j], bv[j]);
          const u64 n01 = fma2(pk(kn[q][0], kn[q][1]), bb, pk(h[q][j][0], h[q][j][1]));
          const u64 n23 = fma2(pk(kn[q][2], kn[q][3]), bb, pk(h[q][j][2], h[q][j][3]));
          upk(n01, h[q][j][0], h[q][j][1]);
          upk(n23, h[q][j][2], h[q][j][3]);
        }
      if (TRACK) {
        if (t == track_step && track_idx > null_id) {
          float* ttile = h0 + track_idx * s_state_slot + i_hv * V * K + (long long)tile * BV * K;
#pragma unroll
          for (int j = 0; j < CPL; j++)
#pragma unroll
            for (int q = 0; q < RG; q++)
              *reinterpret_cast<float4*>(ttile + (g * CPL + j) * K + 4 * (r + NK * q)) = make_float4(h[q][j][0], h[q][j][1], h[q][j][2], h[q][j][3]);
        }
      }
    }
    float* gtile = h0 + dst_idx * s_state_slot + i_hv * V * K + (long long)tile * BV * K;
#pragma unroll
    for (int j = 0; j < CPL; j++)
#pragma unroll
      for (int q = 0; q < RG; q++)
        *reinterpret_cast<float4*>(gtile + (g * CPL + j) * K + 4 * (r + NK * q)) = make_float4(h[q][j][0], h[q][j][1], h[q][j][2], h[q][j][3]);
  }
}

// wkda f6x (11-23): X forms = two (request, layer-head) items a block, and EVERY warp folds its V-tiles of BOTH items (item A's TPW tiles, then
// item B's), so the warp's next tile load (item B's first tile) is in flight while item A's last tile computes: W4's in-warp prefetch at W8's
// block footprint (W 8: 256 threads, one tile an item a warp, two tiles a warp, 2 blocks a SM with __launch_bounds__(256, 2)). Records of both
// items once a block (all W warps; per item the same per-token code as foldk6_body). An item with a padding (>= nb) / null / padding-ring /
// zero-commit row is skipped; those values are block-uniform, so every thread reaches the one __syncthreads (the block returns before it only
// when both items are skipped, also block-uniform). Per column: the same body, bytes and arithmetic order as foldk6_body.
// XMUT (unit / probe only, must FAIL): item B computes with item A's records.
template <int W, bool TRACK, bool XMUT, int DST = 0>
__device__ __forceinline__ void foldk6_x2(
    u64 p_h0, u64 p_rawv, u64 p_rawk, u64 p_gk, u64 p_beta, u64 p_idx, u64 p_acc, u64 p_tidx, u64 p_tstep, u64 p_ring, u64 p_dst,
    long long s_state_slot, long long s_rawv_slot, long long s_rawk_slot, long long s_gk_slot, long long s_beta_slot,
    long long s_state_layer, long long s_rawv_layer, long long s_rawk_layer, long long s_gk_layer, long long s_beta_layer,
    long long HV, long long H, long long L, long long null_id, long long flags, long long nb) {
  constexpr int K = 128, V = 128, BV = 16, NT = V / BV, TPW = NT / W, MAXT = 8, NI = 2;
  constexpr int RG = 2, NK = 32 / RG, CPL = BV / RG, LOGNK = 4, LOGC = 3;  // F5 g2_rs1 per-tile map
  constexpr int REC_BYTES = 2 * MAXT * K * 4 + MAXT * V * 2 + MAXT * 4;      // 10272 (16-B multiple)
  static_assert(NT % W == 0, "W must divide 8");
  extern __shared__ __align__(16) unsigned char f6_smem[];
  const int lane = threadIdx.x & 31, w = (int)(threadIdx.x >> 5);
  float* stage = reinterpret_cast<float*>(f6_smem + NI * REC_BYTES) + w * (BV * K);
  const int g = lane / NK, r = lane % NK;
  const long long i_hvl = blockIdx.y;
  const long long i_layer = i_hvl / HV;
  const long long i_hv = i_hvl % HV;
  const long long i_h = i_hv / (HV / H);
  float* h0 = reinterpret_cast<float*>(p_h0) + i_layer * s_state_layer;
  const bf16_t* rawv = reinterpret_cast<const bf16_t*>(p_rawv) + i_layer * s_rawv_layer;
  const bf16_t* rawk = reinterpret_cast<const bf16_t*>(p_rawk) + i_layer * s_rawk_layer;
  const float* gk = reinterpret_cast<const float*>(p_gk) + i_layer * s_gk_layer;
  const float* beta = reinterpret_cast<const float*>(p_beta) + i_layer * s_beta_layer;
  long long sidx[NI], didx[NI], ridx[NI], tidx[NI], tstp[NI];
  int ncm[NI];
#pragma unroll
  for (int ii = 0; ii < NI; ii++) {
    ncm[ii] = 0; sidx[ii] = 0; didx[ii] = 0; ridx[ii] = 0; tidx[ii] = null_id; tstp[ii] = -1;
    const long long i_n = NI * (long long)blockIdx.x + ii;
    if (i_n >= nb) continue;  // padding item (request count not a multiple of NI)
    const long long s = ld_index(p_idx, i_n, (flags & 1) != 0);
    if (s <= null_id) continue;  // as foldk6_body's early return
    long long rg = s;
    if (flags & 4) {
      rg = ld_index(p_ring, i_n, (flags & 8) != 0);
      if (rg < 0) continue;  // padding row (stock SEPARATE_RING_INDEX)
    }
    const long long dst_row = DST == 2 ? rg : i_n;
    const long long d = DST ? ld_index(p_dst, dst_row, (flags & 128) != 0) : s;
    if (d <= null_id) continue;
    const int n = (int)ld_index(p_acc, i_n, (flags & 2) != 0);
    if (n <= 0) continue;
    if (n > MAXT) __trap();
    sidx[ii] = s; didx[ii] = d; ridx[ii] = rg; ncm[ii] = n;
    if (TRACK) {
      tidx[ii] = ld_index(p_tidx, i_n, (flags & 16) == 0);
      tstp[ii] = (int)ld_index(p_tstep, i_n, (flags & 32) == 0);
    }
  }
  if (ncm[0] == 0 && ncm[1] == 0) return;  // block-uniform
  {  // this warp's first tile of the first live item: in flight while the records are computed
    const long long s_first = ncm[0] > 0 ? sidx[0] : sidx[1];
    const float* src = h0 + s_first * s_state_slot + i_hv * V * K + (long long)(w * TPW) * BV * K;
#pragma unroll
    for (int m = 0; m < 16; m++) cp_async16(stage + 4 * (lane + 32 * m), src + 4 * (lane + 32 * m));
    cp_async_commit();
  }
  // ---- records of both items, once a block (stock lane map and norm tree; tokens t = w, w + W, ... of each item)
  {
    const float log2e = __uint_as_float(0x3FB8AA3Bu);
#pragma unroll
    for (int ii = 0; ii < NI; ii++) {
      float* kn_s = reinterpret_cast<float*>(f6_smem + ii * REC_BYTES);  // [MAXT][K]
      float* ex_s = kn_s + MAXT * K;                                     // [MAXT][K]
      bf16_t* v_s = reinterpret_cast<bf16_t*>(ex_s + MAXT * K);         // [MAXT][V]
      float* b_s = reinterpret_cast<float*>(v_s + MAXT * V);            // [MAXT]
      const bf16_t* kb = rawk + ridx[ii] * s_rawk_slot + i_h * L * K;
      const float* gb = gk + ridx[ii] * s_gk_slot + i_hv * L * K;
      const bf16_t* vb = rawv + ridx[ii] * s_rawv_slot + i_hv * L * V;
      const float* pb_ = beta + ridx[ii] * s_beta_slot + i_hv * L;
      for (int t = w; t < ncm[ii]; t += W) {
        const uint2 kk = *reinterpret_cast<const uint2*>(kb + (long long)t * K + 4 * lane);
        const float4 gg = *reinterpret_cast<const float4*>(gb + (long long)t * K + 4 * lane);
        const uint2 vv = *reinterpret_cast<const uint2*>(vb + (long long)t * V + 4 * lane);
        const float k0 = bf2f((bf16_t)(kk.x & 0xffffu)), k1 = bf2f((bf16_t)(kk.x >> 16));
        const float k2 = bf2f((bf16_t)(kk.y & 0xffffu)), k3 = bf2f((bf16_t)(kk.y >> 16));
        const float4 e4 = make_float4(ex2_a(mul_rn(gg.x, log2e)), ex2_a(mul_rn(gg.y, log2e)), ex2_a(mul_rn(gg.z, log2e)),
                                      ex2_a(mul_rn(gg.w, log2e)));
        float ss = add_rn(add_rn(mul_rn(k0, k0), mul_rn(k2, k2)), add_rn(mul_rn(k1, k1), mul_rn(k3, k3)));
#pragma unroll
        for (int m = 16; m >= 1; m >>= 1) ss = add_rn(ss, __shfl_xor_sync(0xffffffffu, ss, m));
        const float rn = sqrt_aftz(add_rn(ss, __uint_as_float(0x358637BDu)));
        *reinterpret_cast<float4*>(kn_s + t * K + 4 * lane) = make_float4(div_full(k0, rn), div_full(k1, rn), div_full(k2, rn), div_full(k3, rn));
        *reinterpret_cast<float4*>(ex_s + t * K + 4 * lane) = e4;
        *reinterpret_cast<uint2*>(v_s + t * V + 4 * lane) = vv;
        if (lane == 0) b_s[t] = pb_[t];
      }
    }
  }
  __syncthreads();
  // ---- this warp's V-tiles of item A, then of item B (each next tile's load in flight while the current tile computes)
#pragma unroll
  for (int ii = 0; ii < NI; ii++) {
    if (ncm[ii] == 0) continue;
    const int rec = XMUT ? 0 : ii;
    const float* kn_s = reinterpret_cast<const float*>(f6_smem + rec * REC_BYTES);
    const float* ex_s = kn_s + MAXT * K;
    const bf16_t* v_s = reinterpret_cast<const bf16_t*>(ex_s + MAXT * K);
    const float* b_s = reinterpret_cast<const float*>(v_s + MAXT * V);
    float* gbase = h0 + sidx[ii] * s_state_slot + i_hv * V * K;
    const int n_commit = ncm[ii];
    for (int it = 0; it < TPW; it++) {
      const int tile = w * TPW + it;
      cp_async_wait_all();
      __syncwarp();
      float h[RG][CPL][4];
#pragma unroll
      for (int j = 0; j < CPL; j++)
#pragma unroll
        for (int q = 0; q < RG; q++) {
          const float4 v4 = *reinterpret_cast<const float4*>(stage + (g * CPL + j) * K + 4 * (r + NK * q));
          h[q][j][0] = v4.x; h[q][j][1] = v4.y; h[q][j][2] = v4.z; h[q][j][3] = v4.w;
        }
      __syncwarp();  // every lane's stage reads are done before the next tile's cp.async overwrites the stage
      {
        const float* nsrc = nullptr;
        if (it + 1 < TPW) {
          nsrc = gbase + (long long)(tile + 1) * BV * K;
        } else if (ii + 1 < NI) {
          if (ncm[ii + 1] > 0) nsrc = h0 + sidx[ii + 1] * s_state_slot + i_hv * V * K + (long long)(w * TPW) * BV * K;
        }
        if (nsrc != nullptr) {
#pragma unroll
          for (int m = 0; m < 16; m++) cp_async16(stage + 4 * (lane + 32 * m), nsrc + 4 * (lane + 32 * m));
          cp_async_commit();
        }
      }
      for (int t = 0; t < n_commit; t++) {
        float kn[RG][4], ex[RG][4];
#pragma unroll
        for (int q = 0; q < RG; q++) {
          const float4 a = *reinterpret_cast<const float4*>(kn_s + t * K + 4 * (r + NK * q));
          const float4 e = *reinterpret_cast<const float4*>(ex_s + t * K + 4 * (r + NK * q));
          kn[q][0] = a.x; kn[q][1] = a.y; kn[q][2] = a.z; kn[q][3] = a.w;
          ex[q][0] = e.x; ex[q][1] = e.y; ex[q][2] = e.z; ex[q][3] = e.w;
        }
        const uint4 v8 = *reinterpret_cast<const uint4*>(v_s + t * V + tile * BV + g * CPL);
        float vcol[CPL];
        vcol[0] = bf2f((bf16_t)(v8.x & 0xffffu)); vcol[1] = bf2f((bf16_t)(v8.x >> 16));
        vcol[2] = bf2f((bf16_t)(v8.y & 0xffffu)); vcol[3] = bf2f((bf16_t)(v8.y >> 16));
        vcol[4] = bf2f((bf16_t)(v8.z & 0xffffu)); vcol[5] = bf2f((bf16_t)(v8.z >> 16));
        vcol[6] = bf2f((bf16_t)(v8.w & 0xffffu)); vcol[7] = bf2f((bf16_t)(v8.w >> 16));
        const float bt = b_s[t];
        float sq[RG][CPL];
#pragma unroll
        for (int q = 0; q < RG; q++)
#pragma unroll
          for (int j = 0; j < CPL; j++) {
            u64 hd01 = mul2(pk(h[q][j][0], h[q][j][1]), pk(ex[q][0], ex[q][1]));
            u64 hd23 = mul2(pk(h[q][j][2], h[q][j][3]), pk(ex[q][2], ex[q][3]));
            upk(hd01, h[q][j][0], h[q][j][1]);
            upk(hd23, h[q][j][2], h[q][j][3]);
            const u64 p01 = mul2(pk(kn[q][0], kn[q][1]), hd01);
            const u64 p23 = mul2(pk(kn[q][2], kn[q][3]), hd23);
            float lo, hi;
            upk(add2(p01, p23), lo, hi);  // (e0 + e2, e1 + e3)
            sq[q][j] = add_rn(lo, hi);
          }
        float cur[CPL];
#pragma unroll
        for (int j = 0; j < CPL; j++) cur[j] = add_rn(sq[0][j], sq[1][j]);
#pragma unroll
        for (int lev = 0; lev < LOGNK; lev++) {
          const int m = (NK / 2) >> lev;
          if (lev < LOGC) {
            const int n = CPL >> lev;
            const bool up = (lane & m) != 0;
#pragma unroll
            for (int i = 0; i < n / 2; i++) {
              const float send = up ? cur[i] : cur[i + n / 2];
              const float keep = up ? cur[i + n / 2] : cur[i];
              cur[i] = add_rn(keep, __shfl_xor_sync(0xffffffffu, send, m));
            }
          } else {
            cur[0] = add_rn(cur[0], __shfl_xor_sync(0xffffffffu, cur[0], m));
          }
        }
        float dot[CPL];
#pragma unroll
        for (int j = 0; j < CPL; j++) dot[j] = __shfl_sync(0xffffffffu, cur[0], (lane & ~(NK - 1)) | (j << 1));
        float bv[CPL];
#pragma unroll
        for (int j = 0; j < CPL; j++) bv[j] = mul_rn(sub_rn(vcol[j], dot[j]), bt);
#pragma unroll
        for (int q = 0; q < RG; q++)
#pragma unroll
          for (int j = 0; j < CPL; j++) {
            const u64 bb = pk(bv[j], bv[j]);
            const u64 n01 = fma2(pk(kn[q][0], kn[q][1]), bb, pk(h[q][j][0], h[q][j][1]));
            const u64 n23 = fma2(pk(kn[q][2], kn[q][3]), bb, pk(h[q][j][2], h[q][j][3]));
            upk(n01, h[q][j][0], h[q][j][1]);
            upk(n23, h[q][j][2], h[q][j][3]);
          }
        if (TRACK) {
          if (t == tstp[ii] && tidx[ii] > null_id) {
            float* ttile = h0 + tidx[ii] * s_state_slot + i_hv * V * K + (long long)tile * BV * K;
#pragma unroll
            for (int j = 0; j < CPL; j++)
#pragma unroll
              for (int q = 0; q < RG; q++)
                *reinterpret_cast<float4*>(ttile + (g * CPL + j) * K + 4 * (r + NK * q)) = make_float4(h[q][j][0], h[q][j][1], h[q][j][2], h[q][j][3]);
          }
        }
      }
      float* gtile = h0 + didx[ii] * s_state_slot + i_hv * V * K + (long long)tile * BV * K;
#pragma unroll
      for (int j = 0; j < CPL; j++)
#pragma unroll
        for (int q = 0; q < RG; q++)
          *reinterpret_cast<float4*>(gtile + (g * CPL + j) * K + 4 * (r + NK * q)) = make_float4(h[q][j][0], h[q][j][1], h[q][j][2], h[q][j][3]);
    }
  }
}

#define FK_ARGS u64 a0, u64 a1, u64 a2, u64 a3, u64 a4, u64 a5, u64 a6, u64 a7, u64 a8, u64 a9, u64 a10, long long b0, long long b1, long long b2, \
  long long b3, long long b4, long long b5, long long b6, long long b7, long long b8, long long b9, long long HV, long long H, long long L, long long nid, \
  long long flags
#define FK_PASS a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, HV, H, L, nid, flags
#define FK6_INST(NAME, W, T) extern "C" __global__ void __launch_bounds__(32 * W) NAME(FK_ARGS) { foldk6_body<W, T, false>(FK_PASS); }
FK6_INST(kda_fold_f6_w2_t0, 2, false)
FK6_INST(kda_fold_f6_w2_t1, 2, true)
FK6_INST(kda_fold_f6_w4_t0, 4, false)
FK6_INST(kda_fold_f6_w4_t1, 4, true)
FK6_INST(kda_fold_f6_w8_t0, 8, false)  // wkda f6form: W 8 (one V-tile a warp, 2 blocks a SM)
FK6_INST(kda_fold_f6_w8_t1, 8, true)
#define FK6P_INST(NAME, W, T) extern "C" __global__ void __launch_bounds__(64 * W) NAME(FK_ARGS, long long nb) { \
  if (2LL * (long long)blockIdx.x + (long long)(threadIdx.x / (32 * W)) >= nb) return; /* padding half (odd request count) */ \
  foldk6_body<W, T, false, true>(FK_PASS); }
FK6P_INST(kda_fold_f6_p4_t0, 4, false)  // wkda f6form: two items a 256-thread block
FK6P_INST(kda_fold_f6_p4_t1, 4, true)
// wkda f6x (11-23): the same forms with __launch_bounds__(threads, 2) (<= 128 registers a thread: 2 blocks a SM by registers), and the X form.
#define FK6B_INST(NAME, W, T) extern "C" __global__ void __launch_bounds__(32 * W, 2) NAME(FK_ARGS) { foldk6_body<W, T, false>(FK_PASS); }
FK6B_INST(kda_fold_f6_w8b_t0, 8, false)
FK6B_INST(kda_fold_f6_w8b_t1, 8, true)
#define FK6PB_INST(NAME, W, T) extern "C" __global__ void __launch_bounds__(64 * W, 2) NAME(FK_ARGS, long long nb) { \
  if (2LL * (long long)blockIdx.x + (long long)(threadIdx.x / (32 * W)) >= nb) return; /* padding half (odd request count) */ \
  foldk6_body<W, T, false, true>(FK_PASS); }
FK6PB_INST(kda_fold_f6_p4b_t0, 4, false)
FK6PB_INST(kda_fold_f6_p4b_t1, 4, true)
#define FK6X_INST(NAME, W, T, XM) extern "C" __global__ void __launch_bounds__(32 * W, 2) NAME(FK_ARGS, long long nb) { \
  foldk6_x2<W, T, XM>(FK_PASS, nb); }
FK6X_INST(kda_fold_f6_x8_t0, 8, false, false)  // two items a 256-thread block, every warp one tile of each item
FK6X_INST(kda_fold_f6_x8_t1, 8, true, false)
FK6X_INST(kda_fold_f6_x8m_t0, 8, false, true)  // must-fail mutant (unit / probe only): item B folds with item A's records
FK6X_INST(kda_fold_f6_x8m_t1, 8, true, true)

// Separate symbols keep the original in-place body free of destination loads.
#define FK6_DST(NAME, W, T) \
  extern "C" __global__ void __launch_bounds__(32 * W) NAME##_dst(FK_ARGS) { foldk6_body<W, T, false, false, 1>(FK_PASS); } \
  extern "C" __global__ void __launch_bounds__(32 * W) NAME##_map(FK_ARGS) { foldk6_body<W, T, false, false, 2>(FK_PASS); }
#define FK6P_DST(NAME, W, T) \
  extern "C" __global__ void __launch_bounds__(64 * W) NAME##_dst(FK_ARGS, long long nb) { \
    if (2LL * (long long)blockIdx.x + (long long)(threadIdx.x / (32 * W)) >= nb) return; \
    foldk6_body<W, T, false, true, 1>(FK_PASS); } \
  extern "C" __global__ void __launch_bounds__(64 * W) NAME##_map(FK_ARGS, long long nb) { \
    if (2LL * (long long)blockIdx.x + (long long)(threadIdx.x / (32 * W)) >= nb) return; \
    foldk6_body<W, T, false, true, 2>(FK_PASS); }
#define FK6B_DST(NAME, W, T) \
  extern "C" __global__ void __launch_bounds__(32 * W, 2) NAME##_dst(FK_ARGS) { foldk6_body<W, T, false, false, 1>(FK_PASS); } \
  extern "C" __global__ void __launch_bounds__(32 * W, 2) NAME##_map(FK_ARGS) { foldk6_body<W, T, false, false, 2>(FK_PASS); }
#define FK6PB_DST(NAME, W, T) \
  extern "C" __global__ void __launch_bounds__(64 * W, 2) NAME##_dst(FK_ARGS, long long nb) { \
    if (2LL * (long long)blockIdx.x + (long long)(threadIdx.x / (32 * W)) >= nb) return; \
    foldk6_body<W, T, false, true, 1>(FK_PASS); } \
  extern "C" __global__ void __launch_bounds__(64 * W, 2) NAME##_map(FK_ARGS, long long nb) { \
    if (2LL * (long long)blockIdx.x + (long long)(threadIdx.x / (32 * W)) >= nb) return; \
    foldk6_body<W, T, false, true, 2>(FK_PASS); }
#define FK6X_DST(NAME, W, T, XM) \
  extern "C" __global__ void __launch_bounds__(32 * W, 2) NAME##_dst(FK_ARGS, long long nb) { foldk6_x2<W, T, XM, 1>(FK_PASS, nb); } \
  extern "C" __global__ void __launch_bounds__(32 * W, 2) NAME##_map(FK_ARGS, long long nb) { foldk6_x2<W, T, XM, 2>(FK_PASS, nb); }
FK6_DST(kda_fold_f6_w2_t0, 2, false)
FK6_DST(kda_fold_f6_w2_t1, 2, true)
FK6_DST(kda_fold_f6_w4_t0, 4, false)
FK6_DST(kda_fold_f6_w4_t1, 4, true)
FK6_DST(kda_fold_f6_w8_t0, 8, false)
FK6_DST(kda_fold_f6_w8_t1, 8, true)
FK6P_DST(kda_fold_f6_p4_t0, 4, false)
FK6P_DST(kda_fold_f6_p4_t1, 4, true)
FK6B_DST(kda_fold_f6_w8b_t0, 8, false)
FK6B_DST(kda_fold_f6_w8b_t1, 8, true)
FK6PB_DST(kda_fold_f6_p4b_t0, 4, false)
FK6PB_DST(kda_fold_f6_p4b_t1, 4, true)
FK6X_DST(kda_fold_f6_x8_t0, 8, false, false)
FK6X_DST(kda_fold_f6_x8_t1, 8, true, false)
FK6X_DST(kda_fold_f6_x8m_t0, 8, false, true)
FK6X_DST(kda_fold_f6_x8m_t1, 8, true, true)
