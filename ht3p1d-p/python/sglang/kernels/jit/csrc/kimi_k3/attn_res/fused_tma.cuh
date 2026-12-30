#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/ptx.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/stl.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#ifdef K31PF_SRC_ATTNRES_AUX
// K31PF>>> ATTNRES_AUX (prefill-k AR-AUX v0.4, labelled, default off; VR200 internal): this TU is a renamed instance of
// the file (no host-visible name shared with the stock module: H-JITSTATIC). Params gain mix_dst / stride_mix / cw_f32;
// the epilogue writes the pre-norm mixture bf16(acc * inv_sum) to mix_dst; out == nullptr skips the normed store; host run_aux.
#define AttnResTMAParams K31PfAuxAttnResTMAParams
#define KimiK3AttnResTrait K31PfAuxKimiK3AttnResTrait
#define attn_res_fused_tma_kernel k31pf_aux_attn_res_fused_tma_kernel
#define attn_res_fused_pull_rs_kernel k31pf_aux_attn_res_fused_pull_rs_kernel
#define attn_res_fused_direct_ag_kernel k31pf_aux_attn_res_fused_direct_ag_kernel
#define attn_res_fused_direct_ag_mx_kernel k31pf_aux_attn_res_fused_direct_ag_mx_kernel
#define AttnResFusedTmaKernel K31PfAuxAttnResFusedTmaKernel
#define attn_res_chunk_fence k31pf_aux_attn_res_chunk_fence
#define fma_f32x2 k31pf_aux_fma_f32x2
#define add_rn_f32x2 k31pf_aux_add_rn_f32x2
#define mul_f32x2 k31pf_aux_mul_f32x2
#define f2p_mx_epilogue k31pf_aux_f2p_mx_epilogue
// K31PF<<<
#endif  // K31PF_SRC_ATTNRES_AUX
#ifdef K31PF_SRC_ARMX8
// K31PF>>> ARMX8 (gfwd8-1227, default off): a renamed instance of the file, like ATTNRES_AUX above. Adds the kMx 4 epilogue
// (F2''s MXFP8 bytes stored to this GPU's memory, no BF16 out) and host run_mx over the plain / fold / fold3 kernels.
#ifdef K31PF_SRC_ATTNRES_AUX
#error "K31PF_SRC_ARMX8 and K31PF_SRC_ATTNRES_AUX are separate instances"
#endif
#define AttnResTMAParams K31PfArmx8AttnResTMAParams
#define KimiK3AttnResTrait K31PfArmx8KimiK3AttnResTrait
#define attn_res_fused_tma_kernel k31pf_armx8_attn_res_fused_tma_kernel
#define attn_res_fused_pull_rs_kernel k31pf_armx8_attn_res_fused_pull_rs_kernel
#define attn_res_fused_direct_ag_kernel k31pf_armx8_attn_res_fused_direct_ag_kernel
#define attn_res_fused_direct_ag_mx_kernel k31pf_armx8_attn_res_fused_direct_ag_mx_kernel
#define AttnResFusedTmaKernel K31PfArmx8AttnResFusedTmaKernel
#define attn_res_chunk_fence k31pf_armx8_attn_res_chunk_fence
#define fma_f32x2 k31pf_armx8_fma_f32x2
#define add_rn_f32x2 k31pf_armx8_add_rn_f32x2
#define mul_f32x2 k31pf_armx8_mul_f32x2
#define f2p_mx_epilogue k31pf_armx8_f2p_mx_epilogue
// K31PF<<<
#endif  // K31PF_SRC_ARMX8

// Local PTX primitives (mbarrier / bulk TMA / tcgen05 / warp-group sync)

// K31PO_ARFOLD unit plants (test builds only; 0 in every served build): 1 drops the folded addend, 2 scores the
// unrounded FP32 sum of the prefix row. Both are legal programs that write wrong bytes.
#ifndef K31PO_ARFOLD_PLANT
#define K31PO_ARFOLD_PLANT 0
#endif
// K31PF A3FOLD unit plants (test builds only; 0 in every served build): 1 drops the second addend, 2 adds it as
// a + (b + c). Both are legal programs that write wrong bytes.
#ifndef K31PF_A3_PLANT
#define K31PF_A3_PLANT 0
#endif

namespace sglang {

namespace device::ptx {

// ---- bulk 1D TMA (PTX ISA §9.7.9.25) ---------------------------------------

// global -> shared::cluster, completed by an smem mbarrier. Arm `bar` with
// `mbar_arrive_expect_tx(bar, bytes)` before issuing; `bytes` and both
// endpoints must be 16-byte aligned.
SGL_DEVICE void cp_async_bulk_1d_load(void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1], %2, [%3];" ::"r"(to_shared(smem_dst)),
      "l"(gmem_src),
      "r"(bytes),
      "r"(to_shared(bar))
      : "memory");
}

// Publish mbarrier initialization from the generic proxy before an async engine
// uses the barrier.
SGL_DEVICE void fence_mbarrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;");
}

// ---- warp / warp-group sync (PTX ISA §9.7.4, §9.7.12.6, §9.7.13) -----------

// Partial-CTA rendezvous. `id` must be in [1, 15]; pull 0 is reserved for
// the full-CTA pull behind __syncthreads().
SGL_DEVICE void named_barrier_sync(uint32_t id, uint32_t num_threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(num_threads) : "memory");
}

// True on exactly one lane of the issuing warp — guards single-issuer sites
// (mbar init, TMA issue, MMA issue, TMEM alloc) without gating on lane_id.
SGL_DEVICE bool elect_one() {
  uint32_t pred;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "elect.sync _|p, 0xffffffff;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t}\n"
      : "=r"(pred));
  return pred != 0;
}

// Runtime warp-group register-budget reallocation: widen the epilogue's
// per-thread budget (so it holds a larger primary array without spilling) by
// narrowing the mainloop warps, which need few registers.
//
// Both forms are `.sync.aligned`: all 128 threads of the issuing warp-group
// must execute the SAME instruction with the SAME N, from a warp-group
// boundary (issuing from only one warp of the group hangs). N in [24, 256],
// multiple of 8, per thread; the CTA total must satisfy
// sum(warp_group_threads * N) <= 64512 (the safe allocatable cap on B100/B300
// after ~1024 reserved regs). Caller owns the budgeting — there is no
// compile-time check, since N per warp-group is orthogonal.
//
// This pays only for ASYMMETRIC budgets that ptxas cannot infer from the
// source. For a symmetric cap, `__launch_bounds__(NUM_THREADS, 1)` is cleaner
// and measured faster on B100/B300.
template <int N>
SGL_DEVICE void setmaxnreg_dec() {
  static_assert(N >= 24 && N <= 256, "setmaxnreg N must be in [24, 256]");
  static_assert((N & 7) == 0, "setmaxnreg N must be a multiple of 8");
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(N));
}

template <int N>
SGL_DEVICE void setmaxnreg_inc() {
  static_assert(N >= 24 && N <= 256, "setmaxnreg N must be in [24, 256]");
  static_assert((N & 7) == 0, "setmaxnreg N must be a multiple of 8");
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(N));
}

// ---- tcgen05 (PTX ISA §9.7.16) ---------------------------------------------
//
// Lifecycle (mandatory order, §9.7.16.7.1): alloc (one warp, n_cols a power of
// 2 in [32, 512], TMEM address written to smem) -> __syncthreads + read taddr
// -> ld/st -> dealloc -> relinquish before kernel exit.
//
// Each warp can only touch its own 32-lane TMEM band (§9.7.16.8.1): warp 0 ->
// lanes 0-31, warp 1 -> 32-63, and so on. Use `tcgen05_wait_st` /
// `tcgen05_wait_ld` before consuming the other side of a store / drain.
SGL_DEVICE void tcgen05_alloc(uint32_t smem_addr_for_taddr, uint32_t n_cols) {
  asm volatile(
      "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_addr_for_taddr), "r"(n_cols));
}

SGL_DEVICE void tcgen05_dealloc(uint32_t taddr, uint32_t n_cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(n_cols));
}

SGL_DEVICE void tcgen05_relinquish() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
}

// .32x32b.x8: 8 b32 per lane = 8 TMEM columns. Per-lane 8 FP32 -> 4 bf16x2
// packs = one int4, the natural fit for a BF16 epilogue moving a column band
// with 16-byte smem accesses.
SGL_DEVICE void tcgen05_ld_32x32b_x8(
    uint32_t taddr,
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    uint32_t& r4,
    uint32_t& r5,
    uint32_t& r6,
    uint32_t& r7) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
      " {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
      : "r"(taddr));
}

SGL_DEVICE void tcgen05_ld_32x32b_x8(uint32_t taddr, uint32_t* dst) {
  tcgen05_ld_32x32b_x8(taddr, dst[0], dst[1], dst[2], dst[3], dst[4], dst[5], dst[6], dst[7]);
}

SGL_DEVICE void tcgen05_st_32x32b_x8(uint32_t taddr, const uint32_t* src) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x8.b32 "
      " [%8], {%0, %1, %2, %3, %4, %5, %6, %7};"
      :
      : "r"(src[0]),
        "r"(src[1]),
        "r"(src[2]),
        "r"(src[3]),
        "r"(src[4]),
        "r"(src[5]),
        "r"(src[6]),
        "r"(src[7]),
        "r"(taddr));
}

SGL_DEVICE void tcgen05_wait_st() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

SGL_DEVICE void tcgen05_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

// Order tcgen05 operations (alloc, ld, st) against the thread syncs that hand
// TMEM between warps (PTX ISA, tcgen05 memory consistency): before_thread_sync on the issuing
// side, after_thread_sync on the side that resumes.
SGL_DEVICE void tcgen05_fence_before_thread_sync() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

SGL_DEVICE void tcgen05_fence_after_thread_sync() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

}  // namespace device::ptx

struct AttnResTMAParams {
  const bf16_t* __restrict__ prefix_sum;  // [T, H]
  const bf16_t* __restrict__ bank;        // [T, NB_total, H]
  const bf16_t* __restrict__ cw;          // [H] score norm * proj weight
  const bf16_t* __restrict__ ow;          // [H] out norm weight
  bf16_t* __restrict__ out;               // [T, H]
  // Fused bank write (nullptr = off): per-token destination of the prefix
  // row snapshot, bank row nvb (strided by stride_bm like the read rows).
  // The kernel never reads row nvb, so the write races with nothing.
  bf16_t* __restrict__ prefix_dst;
  // Optional fused NVLS reduce-scatter source. When input_mc is non-null,
  // the producer warp materializes this rank's reduced token shard plus the
  // local residual into prefix_sum/prefix_out before TMA consumes it.
  const uint8_t* input_mc;
  const bf16_t* residual;
  bf16_t* prefix_out;
  device::distributed::Semaphore* sem_local;
  device::distributed::Semaphore* sem_mc;
  uint8_t* output_mc;
  uint32_t world_size;
  uint32_t rank;
  int64_t stride_bm;  // bank stride along T (in elements)
  float eps;
  uint32_t num_tokens;
  // F2' (SGLANG_K3_SP_AG_MXFP8, default off): multicast base of the swizzled 128x4 E8M0 scale region of the
  // gathered [world * T, kDim] MXFP8 output; output_mc then holds the FP8 data. nullptr on every other path.
  uint8_t* sf_mc;
  // F2' v3: every rank's semaphore array through this process's unicast (IPC / fabric) mapping, [rank] = sem_local.
  // Only the F2' kernel reads it; nullptr on every other path.
  device::distributed::Semaphore* sem_peer[device::distributed::kMaxWorldSize];
  // K31PO_ARFOLD (fold kernels only; trailing, so every other launcher leaves them null): the aggregation point's
  // pending residual add folded into the prefix row. prefix_sum holds one addend and `addend` the other; the kernel
  // scores and mixes prefix = bf16_rn(fp32(prefix_sum) + fp32(addend)), the bytes of the served BF16 torch add, and
  // writes that prefix to fold_prefix_out [T, H].
  const bf16_t* addend;
  bf16_t* fold_prefix_out;
  // K31PF A3FOLD (fold3 kernels only; null on every other path): the second pending addend. The fold3 prefix is
  // bf16_rn(fp32(bf16_rn(fp32(prefix_sum) + fp32(addend))) + fp32(addend2)), the bytes of the served add3(a, b, c)
  // (__hadd2(__hadd2(a, b), c)) for prefix_sum = a, addend = b, addend2 = c.
  const bf16_t* addend2;
  // 1 = barrier before each later chunk's warp_rms / warp_dot write (SGLANG_K3_ATTN_RES_CHUNK_FENCE).
  uint32_t chunk_fence;
#ifdef K31PF_SRC_ATTNRES_AUX
  bf16_t* __restrict__ mix_dst;  // K31PF ATTNRES_AUX: [T, H] pre-norm mixture, row stride stride_mix (elements)
  int64_t stride_mix;
  const float* __restrict__ cw_f32;  // K31PF ATTNRES_AUX L32: fp32 cw read at staging (mixture only); nullptr = bf16 cw
#endif
};

// SGLANG_K3_ATTN_RES_CHUNK_FENCE=1 (default off) orders every consumer warp's read of a chunk's warp sums before any
// warp writes the next chunk's (the exchange buffers are single-buffered). Read once per module.
inline uint32_t attn_res_chunk_fence() {
  static const uint32_t enabled = [] {
    const char* value = std::getenv("SGLANG_K3_ATTN_RES_CHUNK_FENCE");
    const uint32_t on = (value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0) ? 1u : 0u;
    if (on) {
      std::fprintf(stderr, "SGLANG_K3_ATTN_RES_CHUNK_FENCE=1: kimi_k3 attn_res fused_tma chunk-exchange fence engaged\n");
    }
    return on;
  }();
  return enabled;
}

template <
    int64_t kDim_,
    uint32_t kNumBankRows_,
    uint32_t kChunkRows_,
    uint32_t kConsumerRegs_ = 0,
    bool kFold_ = false,
    bool kFold3_ = false>
struct KimiK3AttnResTrait {
 public:
  static constexpr int64_t kDim = kDim_;
  static constexpr int64_t kTile = 1024;               // one warp-group-wide 16B sweep
  static constexpr uint32_t kNumRows = kNumBankRows_;  // bank rows; +1 prefix row
  static constexpr uint32_t kChunkRows = kChunkRows_;  // rows per chunk (one pull pair per chunk)
  // K31PO_ARFOLD: each slot gets one more row for the addend; the chunk holding the prefix row fills it under the
  // same full barrier (expect_tx counts it) and frees it with the same arrive.
  static constexpr bool kFold = kFold_;
  // K31PF A3FOLD: kFold3 adds a second addend row (slot row kChunkRows + 1), filled and freed like the first.
  static constexpr bool kFold3 = kFold3_;
  static_assert(!kFold3 || kFold, "kFold3 extends the fold");
  static constexpr uint32_t kSlotRows = kChunkRows + (kFold ? (kFold3 ? 2 : 1) : 0);
  // Chunk slots in the smem ring. Frozen at 2 (double buffering): 1 stalls
  // the producer behind the consumers (~10% slower), >2 gains nothing and
  // costs smem at small T.
  static constexpr uint32_t kNumStages = 2;
  static constexpr uint32_t kNumChunks = (kNumRows + 1 + kChunkRows - 1) / kChunkRows;
  static constexpr uint32_t kNumConsumerWarps = 8;
  static constexpr uint32_t kConsumerRegs = kConsumerRegs_;
  static constexpr uint32_t kProducerRegs = 40;
  static constexpr uint32_t kNumProducerWarps = kConsumerRegs > 0 ? 4 : 1;
  static constexpr uint32_t kNumWarps = kNumConsumerWarps + kNumProducerWarps;
  static constexpr uint32_t kNumThreads = kNumWarps * device::kWarpThreads;
  static constexpr uint32_t kNumConsumerThreads = kNumConsumerWarps * device::kWarpThreads;
  static_assert(
      kConsumerRegs == 0 || (kConsumerRegs % 8 == 0 && 24 <= kConsumerRegs && kConsumerRegs <= 256 &&
                             2 * kConsumerRegs + kProducerRegs <= 512),
      "consumer register budget exceeds the SM sub-partition file");

  // Consumer tiling (v1 layout): two 128-thread warp groups; group g owns
  // tiles g, g + 2, ... of the row; each thread owns one 16B vector per tile.
  static constexpr uint32_t kNumGroups = 2;
  static constexpr uint32_t kGroupThreads = kNumConsumerThreads / kNumGroups;
  static constexpr uint32_t kVecElems = 16 / sizeof(bf16_t);  // smem ld/st are 16B max
  static constexpr uint32_t kNumTiles = kDim / kTile;
  static constexpr uint32_t kSlicesPerGroup = (kNumTiles + kNumGroups - 1) / kNumGroups;
  static constexpr uint32_t kAccPerThread = kSlicesPerGroup * kVecElems;

  // TMEM: per group, kTmemColsPerGroup columns of cw then of ow.
  static constexpr uint32_t kTmemColsPerGroup = 32;
  static constexpr uint32_t kTmemCols = 2 * kNumGroups * kTmemColsPerGroup;
  static constexpr uint32_t kConsumerBarId = 1;  // pull 0 stays __syncthreads'

  static_assert(kDim % kTile == 0, "kDim must be a whole number of tiles");
  static_assert(kTile == kGroupThreads * kVecElems, "a tile is one group-wide 16B sweep");
  static_assert(kNumTiles <= kNumGroups * kSlicesPerGroup, "slices must cover all tiles");
  static_assert(kSlicesPerGroup * kVecElems <= kTmemColsPerGroup, "weight slices must fit their TMEM columns");
  static_assert(kNumRows >= 1, "need at least one bank row");
  static_assert(kChunkRows >= 1, "need at least one chunk row");

  struct Smem {
    uint64_t bar_full[kNumStages];
    uint64_t bar_free[kNumStages];
    float warp_rms[kNumConsumerWarps][kChunkRows];
    float warp_dot[kNumConsumerWarps][kChunkRows];
    // The out-norm reduction gets its own buffer: it can overlap the next
    // token's first score reduction.
    float warp_ssq[kNumConsumerWarps];
    uint32_t tmem_base;
    alignas(128) bf16_t buf[kNumStages][kSlotRows][kDim];
  };

  // kMx 0 = stock epilogue; 1 = F2' MXFP8 epilogue; 2 / 3 = unit-only mutants (no ceil on the scale / swizzle strides swapped);
  // 4 = K31PF ARMX8: F2''s bytes stored locally (rank 0), no BF16 out.
  template <uint32_t kMx = 0>
  static SGL_DEVICE void forward(const AttnResTMAParams& params, Smem* smem);
};

SGL_DEVICE float2 fma_f32x2(float2 a, float2 b, float2 c) {
  const uint64_t a_bits = reinterpret_cast<const uint64_t&>(a);
  const uint64_t b_bits = reinterpret_cast<const uint64_t&>(b);
  const uint64_t c_bits = reinterpret_cast<const uint64_t&>(c);
  uint64_t result;
  asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(result) : "l"(a_bits), "l"(b_bits), "l"(c_bits));
  return reinterpret_cast<const float2&>(result);
}

// a + b rounded once (RN) with subnormals kept: the FP32 add of torch's BF16 add (built without fast math), whatever
// -ftz this file is built with. The product of the fma is exact (x 1.0).
SGL_DEVICE float2 add_rn_f32x2(float2 a, float2 b) {
  const uint64_t a_bits = reinterpret_cast<const uint64_t&>(a);
  const uint64_t b_bits = reinterpret_cast<const uint64_t&>(b);
  const float2 one = make_float2(1.f, 1.f);
  const uint64_t one_bits = reinterpret_cast<const uint64_t&>(one);
  uint64_t result;
  asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(result) : "l"(a_bits), "l"(one_bits), "l"(b_bits));
  return reinterpret_cast<const float2&>(result);
}

SGL_DEVICE float2 mul_f32x2(float2 a, float2 b) {
  const uint64_t a_bits = reinterpret_cast<const uint64_t&>(a);
  const uint64_t b_bits = reinterpret_cast<const uint64_t&>(b);
  uint64_t result;
  asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(result) : "l"(a_bits), "l"(b_bits));
  return reinterpret_cast<const float2&>(result);
}

// ---- F2' MXFP8 epilogue (wcore 11-30; SGLANG_K3_SP_AG_MXFP8, default off) ----------------------------------------
// Bit-exact with flashinfer 0.7.2 mxfp8_quantize(backend="cute-dsl", 128x4 swizzle, alignment 32) on the BF16 output the stock
// epilogue writes: block amax of |bf16| (max.f32, no ftz), x f32(1/448), UE8M0 by the exact bit rule with ceil, inverse scale built
// from bits, per element mul.f32 + clamp +-448 + cvt.rn.satfinite.e4m3x2 (PTX blocks copied from flashinfer
// quantization_cute_dsl_utils.py float_to_ue8m0_fast / ue8m0_to_inv_scale_fast / bfloat2_to_fp8x2_scaled, Apache-2.0).
// Inline PTX on purpose: this module builds with --use_fast_math, which would turn C++ fmaxf / * into ftz forms.
namespace f2p_mx {
SGL_DEVICE float max_f32(float a, float b) {
  float r;
  asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
SGL_DEVICE float mul_f32(float a, float b) {
  float r;
  asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
template <bool kCeil>
SGL_DEVICE uint32_t ue8m0(float v) {
  uint32_t r;
  if constexpr (kCeil) {
    asm("{\n .reg .pred p_zero, p_has_mant, p_exp_zero, p_tiny_sub, p_ovf;\n .reg .u32 bits, exp_biased, mantissa, bump, result;\n"
        " setp.le.f32 p_zero, %1, 0f00000000;\n mov.b32 bits, %1;\n shr.b32 exp_biased, bits, 23;\n"
        " and.b32 exp_biased, exp_biased, 255;\n and.b32 mantissa, bits, 0x7FFFFF;\n setp.ne.u32 p_has_mant, mantissa, 0;\n"
        " selp.u32 bump, 1, 0, p_has_mant;\n setp.eq.u32 p_exp_zero, exp_biased, 0;\n setp.le.u32 p_tiny_sub, mantissa, 0x400000;\n"
        " and.pred p_tiny_sub, p_exp_zero, p_tiny_sub;\n @p_tiny_sub mov.u32 bump, 0;\n add.u32 result, exp_biased, bump;\n"
        " setp.gt.u32 p_ovf, result, 254;\n selp.u32 result, 254, result, p_ovf;\n selp.u32 %0, 0, result, p_zero;\n}"
        : "=r"(r) : "f"(v));
  } else {  // unit mutant 2: truncate (no ceil bump)
    asm("{\n .reg .pred p_zero, p_ovf;\n .reg .u32 bits, exp_biased, result;\n setp.le.f32 p_zero, %1, 0f00000000;\n"
        " mov.b32 bits, %1;\n shr.b32 exp_biased, bits, 23;\n and.b32 result, exp_biased, 255;\n setp.gt.u32 p_ovf, result, 254;\n"
        " selp.u32 result, 254, result, p_ovf;\n selp.u32 %0, 0, result, p_zero;\n}"
        : "=r"(r) : "f"(v));
  }
  return r;
}
SGL_DEVICE float inv_scale(uint32_t u) {
  float r;
  asm("{\n .reg .s32 new_exp;\n .reg .b32 float_bits;\n .reg .pred p_zero;\n setp.eq.u32 p_zero, %1, 0;\n"
      " sub.s32 new_exp, 254, %1;\n max.s32 new_exp, new_exp, 0;\n shl.b32 float_bits, new_exp, 23;\n mov.b32 %0, float_bits;\n"
      " @p_zero mov.b32 %0, 0;\n}"
      : "=f"(r) : "r"(u));
  return r;
}
SGL_DEVICE uint32_t bf2_to_fp8x2(uint32_t bf2, float inv) {
  uint32_t r;
  asm("{\n .reg .b32 lo, hi;\n .reg .f32 f0, f1;\n .reg .b16 fp8_pair;\n and.b32 lo, %1, 0xFFFF;\n shr.b32 hi, %1, 16;\n"
      " shl.b32 lo, lo, 16;\n shl.b32 hi, hi, 16;\n mov.b32 f0, lo;\n mov.b32 f1, hi;\n mul.f32 f0, f0, %2;\n mul.f32 f1, f1, %2;\n"
      " min.f32 f0, f0, 0f43E00000;\n max.f32 f0, f0, 0fC3E00000;\n min.f32 f1, f1, 0f43E00000;\n max.f32 f1, f1, 0fC3E00000;\n"
      " cvt.rn.satfinite.e4m3x2.f32 fp8_pair, f1, f0;\n cvt.u32.u16 %0, fp8_pair;\n}"
      : "=r"(r) : "r"(bf2), "f"(inv));
  return r;
}
SGL_DEVICE void st_multimem_b32(uint8_t* mc_addr, uint32_t v) {
  asm volatile("multimem.st.weak.global.b32 [%0], %1;" ::"l"(mc_addr), "r"(v) : "memory");
}
}  // namespace f2p_mx

// One 16 B output vector (8 BF16 of one row) per thread; 4 consecutive lanes hold one 32-element MX block, 16 lanes hold
// 4 consecutive blocks = one 4-byte word of the 128x4 scale layout. Called warp-uniformly (all 32 lanes).
template <uint32_t kMx, int64_t kDim, typename Vec>
SGL_DEVICE void f2p_mx_epilogue(const Vec& out_vec, const AttnResTMAParams& params, uint32_t token, uint32_t row_vid) {
  static_assert(sizeof(Vec) == 16 && kDim % 128 == 0, "16 B vectors; whole 4-block scale words");
  constexpr int64_t kSfCols = kDim / 32;
  const uint32_t* w = reinterpret_cast<const uint32_t*>(&out_vec);
  float amax = 0.f;
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    amax = f2p_mx::max_f32(amax, __uint_as_float((w[j] & 0x7FFFu) << 16));
    amax = f2p_mx::max_f32(amax, __uint_as_float(w[j] & 0x7FFF0000u));
  }
  amax = f2p_mx::max_f32(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  amax = f2p_mx::max_f32(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
  const float normalized = f2p_mx::mul_f32(amax, __uint_as_float(0x3B124925u));  // f32(1 / 448)
  const uint32_t s = f2p_mx::ue8m0<kMx != 2>(normalized);
  const float inv = f2p_mx::inv_scale(s);
  const uint32_t lo = f2p_mx::bf2_to_fp8x2(w[0], inv) | (f2p_mx::bf2_to_fp8x2(w[1], inv) << 16);
  const uint32_t hi = f2p_mx::bf2_to_fp8x2(w[2], inv) | (f2p_mx::bf2_to_fp8x2(w[3], inv) << 16);
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t olo = __shfl_xor_sync(0xFFFFFFFFu, lo, 1);
  const uint32_t ohi = __shfl_xor_sync(0xFFFFFFFFu, hi, 1);
  const int64_t m = static_cast<int64_t>(params.rank) * params.num_tokens + token;  // global row
  if ((lane & 1u) == 0) {  // even lane: its 8 FP8 bytes + its odd neighbour's = one 16 B multicast store
    const uint4 v = make_uint4(lo, hi, olo, ohi);
#ifdef K31PF_SRC_ARMX8
    if constexpr (kMx == 4) {  // K31PF ARMX8: output_mc / sf_mc are this GPU's own buffers
      reinterpret_cast<uint4*>(params.output_mc)[m * (kDim / 16) + (row_vid >> 1)] = v;
    } else
#endif
    {
      device::ptx::st_multimem_16B(v, params.output_mc, m * (kDim / 16) + (row_vid >> 1));
    }
  }
  uint32_t word = s << (8u * ((lane >> 2) & 3u));
  word |= __shfl_xor_sync(0xFFFFFFFFu, word, 4);
  word |= __shfl_xor_sync(0xFFFFFFFFu, word, 8);
  if ((lane & 15u) == 0) {
    const int64_t kb4 = static_cast<int64_t>(row_vid >> 4);  // = (first block of the word) / 4
    int64_t off = (m >> 7) * (128 * kSfCols) + kb4 * 512;
    if constexpr (kMx == 3) {  // unit mutant 3: row strides swapped
      off += (m & 31) * 4 + ((m & 127) >> 5) * 16;
    } else {
      off += (m & 31) * 16 + ((m & 127) >> 5) * 4;
    }
#ifdef K31PF_SRC_ARMX8
    if constexpr (kMx == 4) {
      *reinterpret_cast<uint32_t*>(params.sf_mc + off) = word;
    } else
#endif
    {
      f2p_mx::st_multimem_b32(params.sf_mc + off, word);
    }
  }
}

template <int64_t kDim_, uint32_t kNumBankRows_, uint32_t kChunkRows_, uint32_t kConsumerRegs_, bool kFold_, bool kFold3_>
template <uint32_t kMx>
SGL_DEVICE void KimiK3AttnResTrait<kDim_, kNumBankRows_, kChunkRows_, kConsumerRegs_, kFold_, kFold3_>::forward(
    const AttnResTMAParams& params, Smem* smem) {
  using namespace device;
  using row_vec_t = AlignedVector<bf16x2_t, kVecElems / 2>;  // 16 bytes
  const auto tx = threadIdx.x;
  const auto warp_id = tx / kWarpThreads;
  const auto lane_id = tx % kWarpThreads;

  if (warp_id == 0 && lane_id < kNumStages) {
    ptx::mbar_init(&smem->bar_full[lane_id], 1);
    ptx::mbar_init(&smem->bar_free[lane_id], kNumConsumerWarps * kWarpThreads);
    ptx::fence_mbarrier_init();
  } else if (warp_id == 1) {
    ptx::tcgen05_alloc(ptx::to_shared(&smem->tmem_base), kTmemCols);
    ptx::tcgen05_relinquish();
    ptx::tcgen05_fence_before_thread_sync();
  }

  __syncthreads();
  if (warp_id >= kNumConsumerWarps) {  // producer warp (group); first warp works
    if constexpr (kConsumerRegs > 0) ptx::setmaxnreg_dec<kProducerRegs>();
    // TODO: reduce the register usage
    if (warp_id == kNumConsumerWarps && ptx::elect_one()) {
      uint32_t global_chunks = 0;
      constexpr uint32_t kRowBytes = kDim * sizeof(bf16_t);
      for (auto token = blockIdx.x; token < params.num_tokens; token += gridDim.x) {
#pragma unroll
        for (uint32_t ci = 0; ci < kNumChunks; ++ci, ++global_chunks) {
          const uint32_t base_row = ci * kChunkRows;
          const uint32_t an = (kNumRows + 1 - base_row) < kChunkRows ? (kNumRows + 1 - base_row) : kChunkRows;
          const auto slot = global_chunks % kNumStages;
          const auto phase = (global_chunks / kNumStages) & 1;
          if (global_chunks >= kNumStages) {
            ptx::mbar_wait_parity(&smem->bar_free[slot], phase ^ 1);
          }
          // One pull per chunk; each row still gets its own bulk copy. Fold: the chunk holding the prefix row also
          // brings the addend row into slot row kChunkRows, counted in the same expect_tx.
          const bool fold_chunk = kFold && base_row + an == kNumRows + 1;
          // K31PF A3FOLD: kSlotRows - kChunkRows = the addend rows (1 fold, 2 fold3), all under this expect_tx.
          ptx::mbar_arrive_expect_tx(&smem->bar_full[slot], (an + (fold_chunk ? kSlotRows - kChunkRows : 0u)) * kRowBytes);
#pragma unroll
          for (uint32_t r = 0; r < an; ++r) {
            const auto row = base_row + r;
            const auto src = row == kNumRows ? params.prefix_sum + token * kDim  //
                                             : params.bank + token * params.stride_bm + row * kDim;
            // The immediately-preceding kernel may write the bank too (a PP stage's entry copies the inherited rows
            // into it), so wait before this CTA's first load of anything; one wait covers the later tokens.
            if (token == blockIdx.x && row == 0) PDLWaitPrimary<true>();
            ptx::cp_async_bulk_1d_load(&smem->buf[slot][r], src, kRowBytes, &smem->bar_full[slot]);
          }
          if (fold_chunk) {  // after this CTA's PDL wait (row 0 of its first chunk comes first)
            ptx::cp_async_bulk_1d_load(
                &smem->buf[slot][kChunkRows], params.addend + token * kDim, kRowBytes, &smem->bar_full[slot]);
            if constexpr (kFold3) {  // K31PF A3FOLD: the second addend; same barrier, counted in the expect_tx above
              ptx::cp_async_bulk_1d_load(
                  &smem->buf[slot][kChunkRows + 1], params.addend2 + token * kDim, kRowBytes, &smem->bar_full[slot]);
            }
          }
        }
      }
      PDLTriggerSecondary<true>();
    }
  } else {  // 2 consumer warp groups; one chunk per rendezvous
    if constexpr (kConsumerRegs > 0) ptx::setmaxnreg_inc<kConsumerRegs>();
    ptx::tcgen05_fence_after_thread_sync();
    const auto group = warp_id / (kNumConsumerWarps / kNumGroups);
    const auto tid_in_group = tx % kGroupThreads;
    // taddr bits 31-16 name the warp's own lane quadrant; ld/st must use it as the base lane (§9.7.18.8.1).
    const uint32_t tmem_lane = (__shfl_sync(0xffffffffu, warp_id, 0) % 4) * 32 << 16;
    const auto tmem_cw = smem->tmem_base + tmem_lane + group * kTmemColsPerGroup;
    const auto tmem_ow = tmem_cw + kNumGroups * kTmemColsPerGroup;

    // Stage this thread's cw / ow slices into TMEM (read once from gmem).
    {
      float staged[kAccPerThread];
#pragma unroll
      for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
        const auto tile = si * kNumGroups + group;
        if (tile >= kNumTiles) continue;
        const auto h_base = tile * kTile + tid_in_group * kVecElems;
#pragma unroll
        for (uint32_t j = 0; j < kVecElems; ++j) {
#ifdef K31PF_SRC_ATTNRES_AUX
          staged[si * kVecElems + j] = params.cw_f32 != nullptr ? params.cw_f32[h_base + j]  // K31PF ATTNRES_AUX L32
                                                                 : __bfloat162float(params.cw[h_base + j]);
#else
          staged[si * kVecElems + j] = __bfloat162float(params.cw[h_base + j]);
#endif
        }
      }
#pragma unroll
      for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
        ptx::tcgen05_st_32x32b_x8(tmem_cw + si * kVecElems, reinterpret_cast<const uint32_t*>(&staged[si * kVecElems]));
      }
#pragma unroll
      for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
        const auto tile = si * kNumGroups + group;
        if (tile >= kNumTiles) continue;
        const auto h_base = tile * kTile + tid_in_group * kVecElems;
#pragma unroll
        for (uint32_t j = 0; j < kVecElems; ++j) {
          staged[si * kVecElems + j] = __bfloat162float(params.ow[h_base + j]);
        }
      }
#pragma unroll
      for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
        ptx::tcgen05_st_32x32b_x8(tmem_ow + si * kVecElems, reinterpret_cast<const uint32_t*>(&staged[si * kVecElems]));
      }
      ptx::tcgen05_wait_st();
    }

    uint32_t global_chunks = 0;  // mirrors the producer's chunk counter
    for (auto token = blockIdx.x; token < params.num_tokens; token += gridDim.x) {
      float run_max = -FLT_MAX;  // online-softmax state
      float run_sum = 0.f;
      float2 acc[kAccPerThread / 2] = {};  // packed fp32x2 accumulator

#pragma unroll
      for (uint32_t ci = 0; ci < kNumChunks; ++ci, ++global_chunks) {
        const uint32_t base_row = ci * kChunkRows;
        // Active rows of this chunk; folds per unrolled iteration.
        const uint32_t an = (kNumRows + 1 - base_row) < kChunkRows ? (kNumRows + 1 - base_row) : kChunkRows;
        const auto slot = global_chunks % kNumStages;
        const auto phase = (global_chunks / kNumStages) & 1;
        ptx::mbar_wait_parity(&smem->bar_full[slot], phase);

        // Score pass: the cw slice is loaded once and reused across the
        // chunk's rows; each row's 16B slices land in registers. rms/dot
        // accumulate as packed fp32x2 lanes, folded to scalars just before
        // the warp reduction.
        row_vec_t rows[kSlicesPerGroup][kChunkRows];
        float2 acc_rms2[kChunkRows] = {};
        float2 acc_dot2[kChunkRows] = {};
#pragma unroll
        for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
          const auto tile = si * kNumGroups + group;
          if (tile >= kNumTiles) continue;
          float q[kVecElems];
          ptx::tcgen05_ld_32x32b_x8(tmem_cw + si * kVecElems, reinterpret_cast<uint32_t*>(q));
          const auto* q2 = reinterpret_cast<const float2*>(q);
          const auto offset = tile * kTile + tid_in_group * kVecElems;
#pragma unroll
          for (uint32_t r = 0; r < an; ++r) {
            rows[si][r].load(&smem->buf[slot][r][offset]);
          }
#if K31PO_ARFOLD_PLANT == 2
          float2 pre32[kVecElems / 2];
#endif
          if constexpr (kFold) {
            // Fold the pending add into the prefix row before it is scored: the served path scores and mixes the
            // BF16-rounded sum, and so do the rows below.
            if (base_row + an == kNumRows + 1) {
              const uint32_t pr = kNumRows - base_row;
              row_vec_t addv;
              addv.load(&smem->buf[slot][kChunkRows][offset]);
              [[maybe_unused]] row_vec_t addv2;  // K31PF A3FOLD: the second addend (fold3 only)
              if constexpr (kFold3) addv2.load(&smem->buf[slot][kChunkRows + 1][offset]);
#pragma unroll
              for (uint32_t j = 0; j < kVecElems / 2; ++j) {
                [[maybe_unused]] const bf16x2_t a0 = rows[si][pr][j];
                const float2 s = add_rn_f32x2(cast<float2>(rows[si][pr][j]), cast<float2>(addv[j]));
#if K31PO_ARFOLD_PLANT == 2
                pre32[j] = s;
#endif
#if K31PO_ARFOLD_PLANT != 1
                rows[si][pr][j] = cast<bf16x2_t>(s);
#else
                (void)s;
#endif
                if constexpr (kFold3) {  // K31PF A3FOLD: add3's second rounding, bf16(bf16(a + b) + c)
#if K31PF_A3_PLANT == 2
                  rows[si][pr][j] = cast<bf16x2_t>(add_rn_f32x2(
                      cast<float2>(a0), cast<float2>(cast<bf16x2_t>(add_rn_f32x2(cast<float2>(addv[j]), cast<float2>(addv2[j]))))));
#elif K31PF_A3_PLANT != 1
                  rows[si][pr][j] = cast<bf16x2_t>(add_rn_f32x2(cast<float2>(rows[si][pr][j]), cast<float2>(addv2[j])));
#endif
                }
              }
            }
          }
#pragma unroll
          for (uint32_t r = 0; r < an; ++r) {
#pragma unroll
            for (uint32_t j = 0; j < kVecElems / 2; ++j) {
#if K31PO_ARFOLD_PLANT == 2
              const auto f = (kFold && base_row + an == kNumRows + 1 && r == kNumRows - base_row)
                                 ? pre32[j]
                                 : cast<float2>(rows[si][r][j]);
#else
              const auto f = cast<float2>(rows[si][r][j]);
#endif
              acc_rms2[r] = fma_f32x2(f, f, acc_rms2[r]);
              acc_dot2[r] = fma_f32x2(f, q2[j], acc_dot2[r]);
            }
          }
        }
        ptx::mbar_arrive(&smem->bar_free[slot]);

        // Fused bank write: the prefix row (last row of the last chunk) is
        // already in registers; snapshot it to bank row nvb with plain
        // stores — the .write() copy kernel disappears. Placed after the
        // arrive so the slot handoff is not delayed.
        if (params.prefix_dst != nullptr && base_row + an == kNumRows + 1) {
          const uint32_t pr = kNumRows - base_row;
          auto* dst = params.prefix_dst + static_cast<int64_t>(token) * params.stride_bm;
#pragma unroll
          for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
            const auto tile = si * kNumGroups + group;
            if (tile >= kNumTiles) continue;
            rows[si][pr].store(dst, tile * (kTile / kVecElems) + tid_in_group);
          }
        }
        if constexpr (kFold) {  // the folded prefix, for the caller's residual stream
          if (base_row + an == kNumRows + 1) {
            const uint32_t pr = kNumRows - base_row;
            auto* dst = params.fold_prefix_out + static_cast<int64_t>(token) * kDim;
#pragma unroll
            for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
              const auto tile = si * kNumGroups + group;
              if (tile >= kNumTiles) continue;
              rows[si][pr].store(dst, tile * (kTile / kVecElems) + tid_in_group);
            }
          }
        }

        float acc_rms[kChunkRows];
        float acc_dot[kChunkRows];
#pragma unroll
        for (uint32_t r = 0; r < an; ++r) {
          acc_rms[r] = acc_rms2[r].x + acc_rms2[r].y;
          acc_dot[r] = acc_dot2[r].x + acc_dot2[r].y;
        }

#pragma unroll
        for (int n = 0; n < an; n++) {
          acc_rms[n] = warp::reduce_sum(acc_rms[n]);
          acc_dot[n] = warp::reduce_sum(acc_dot[n]);
        }
        // Every consumer warp must finish reading the previous chunk's warp sums before any warp
        // overwrites them (SGLANG_K3_ATTN_RES_CHUNK_FENCE; ci is a compile-time constant after unrolling).
        if (ci > 0 && params.chunk_fence != 0) ptx::named_barrier_sync(kConsumerBarId, kNumConsumerThreads);
        if (lane_id == 0) {
#pragma unroll
          for (uint32_t r = 0; r < an; ++r) {
            smem->warp_rms[warp_id][r] = acc_rms[r];
            smem->warp_dot[warp_id][r] = acc_dot[r];
          }
        }
        ptx::named_barrier_sync(kConsumerBarId, kNumConsumerThreads);
        // Lane r totals row r, then broadcasts: an*16 smem loads per warp
        // instead of per thread.
        float lane_logit = 0.f;
        if (lane_id < an) {
          float total_rms = 0.f;
          float total_dot = 0.f;
#pragma unroll
          for (uint32_t w = 0; w < kNumConsumerWarps; ++w) {
            total_rms += smem->warp_rms[w][lane_id];
            total_dot += smem->warp_dot[w][lane_id];
          }
          constexpr float kScale = 1.f / static_cast<float>(kDim);
          lane_logit = total_dot * rsqrtf(total_rms * kScale + params.eps);
        }
        float logit[kChunkRows];
#pragma unroll
        for (uint32_t r = 0; r < an; ++r) {
          logit[r] = __shfl_sync(0xffffffffu, lane_logit, r);
        }

        // Online-softmax fold of the chunk into the running accumulator.
        float chunk_max = -FLT_MAX;
#pragma unroll
        for (uint32_t r = 0; r < an; ++r) {
          chunk_max = fmaxf(chunk_max, logit[r]);
        }
        const float new_max = fmaxf(run_max, chunk_max);
        const float correction = exp2f((run_max - new_max) * math::log2e);
        float weight[kChunkRows];
        float weight_sum = 0.f;
#pragma unroll
        for (uint32_t r = 0; r < an; ++r) {
          weight[r] = exp2f((logit[r] - new_max) * math::log2e);
          weight_sum += weight[r];
        }
        run_sum = run_sum * correction + weight_sum;
        run_max = new_max;

        // Fold the chunk into the packed accumulator (v1 loop order: scale
        // once, then rows outer / vector lanes inner, all fp32x2 FMAs).
        const float2 correction2 = make_float2(correction, correction);
        float2 weight2[kChunkRows];
#pragma unroll
        for (uint32_t r = 0; r < an; ++r) {
          weight2[r] = make_float2(weight[r], weight[r]);
        }
#pragma unroll
        for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
          const auto tile = si * kNumGroups + group;
          if (tile >= kNumTiles) continue;
          float2 a[kVecElems / 2];
#pragma unroll
          for (uint32_t j = 0; j < kVecElems / 2; ++j) {
            a[j] = mul_f32x2(acc[si * (kVecElems / 2) + j], correction2);
          }
#pragma unroll
          for (uint32_t r = 0; r < an; ++r) {
#pragma unroll
            for (uint32_t j = 0; j < kVecElems / 2; ++j) {
              a[j] = fma_f32x2(weight2[r], cast<float2>(rows[si][r][j]), a[j]);
            }
          }
#pragma unroll
          for (uint32_t j = 0; j < kVecElems / 2; ++j) {
            acc[si * (kVecElems / 2) + j] = a[j];
          }
        }
      }

      // Fused out norm: mixed = acc / run_sum, out = rmsnorm(mixed) * ow.
      const float inv_sum = 1.f / run_sum;
      float2 acc_sq2 = make_float2(0.f, 0.f);
#pragma unroll
      for (uint32_t j = 0; j < kAccPerThread / 2; ++j) {
        acc_sq2 = fma_f32x2(acc[j], acc[j], acc_sq2);
      }
      float acc_sq = warp::reduce_sum(acc_sq2.x + acc_sq2.y);
      if (lane_id == 0) smem->warp_ssq[warp_id] = acc_sq;
      ptx::named_barrier_sync(kConsumerBarId, kNumConsumerThreads);
      float total_sq = 0.f;
#pragma unroll
      for (uint32_t w = 0; w < kNumConsumerWarps; ++w) {
        total_sq += smem->warp_ssq[w];
      }
      const float scale = inv_sum * rsqrtf(total_sq * inv_sum * inv_sum / static_cast<float>(kDim) + params.eps);
      const float2 scale2 = make_float2(scale, scale);

      auto* out_ptr = params.out + static_cast<int64_t>(token) * kDim;
#pragma unroll
      for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
        const auto tile = si * kNumGroups + group;
        if (tile >= kNumTiles) continue;
        float q[kVecElems];
        ptx::tcgen05_ld_32x32b_x8(tmem_ow + si * kVecElems, reinterpret_cast<uint32_t*>(q));
        const auto* q2 = reinterpret_cast<const float2*>(q);
        row_vec_t out_vec;
#pragma unroll
        for (uint32_t j = 0; j < kVecElems / 2; ++j) {
          const auto scaled = mul_f32x2(acc[si * (kVecElems / 2) + j], scale2);
          out_vec[j] = cast<bf16x2_t>(mul_f32x2(scaled, q2[j]));
        }
        const auto row_vid = tile * (kTile / kVecElems) + tid_in_group;
#ifdef K31PF_SRC_ATTNRES_AUX
        if (params.mix_dst != nullptr) {  // K31PF ATTNRES_AUX: mixed = acc * inv_sum, before the out norm
          const float2 inv2 = make_float2(inv_sum, inv_sum);
          row_vec_t mix_vec;
#pragma unroll
          for (uint32_t j = 0; j < kVecElems / 2; ++j) {
            mix_vec[j] = cast<bf16x2_t>(mul_f32x2(acc[si * (kVecElems / 2) + j], inv2));
          }
          mix_vec.store(params.mix_dst + static_cast<int64_t>(token) * params.stride_mix, row_vid);
        }
#endif
        if constexpr (kMx != 0) {
          f2p_mx_epilogue<kMx, kDim>(out_vec, params, token, row_vid);
        } else if (params.output_mc != nullptr) {
          const auto global_token = static_cast<int64_t>(params.rank) * params.num_tokens + token;
          const auto global_vid = global_token * (kDim / kVecElems) + row_vid;
          ptx::st_multimem_16B(out_vec, params.output_mc, global_vid);
        } else {
#ifdef K31PF_SRC_ATTNRES_AUX
          if (params.out != nullptr)  // K31PF ATTNRES_AUX: out == nullptr = mixture only
#endif
          out_vec.store(out_ptr, row_vid);
        }
      }
    }
    ptx::tcgen05_wait_ld();
    ptx::tcgen05_fence_before_thread_sync();
    ptx::named_barrier_sync(kConsumerBarId, kNumConsumerThreads);
    if (warp_id == 1) {
      ptx::tcgen05_fence_after_thread_sync();
      ptx::tcgen05_dealloc(smem->tmem_base, kTmemCols);
    }
  }
}

// kOccupancy > 1 caps the register budget (65536 / (kOccupancy * kNumThreads))
// so that many CTAs actually co-reside; smem must also fit kOccupancy copies.
template <typename Trait, uint32_t kOccupancy>
__global__ void __launch_bounds__(Trait::kNumThreads, kOccupancy)
    attn_res_fused_tma_kernel(const __grid_constant__ AttnResTMAParams params) {
  extern __shared__ char smem_raw[];
  Trait::forward(params, reinterpret_cast<typename Trait::Smem*>(smem_raw));
}
#ifdef K31PF_SRC_ARMX8
// K31PF ARMX8: the local kernel (plain, fold or fold3 trait) with the kMx 4 epilogue.
template <typename Trait, uint32_t kOccupancy>
__global__ void __launch_bounds__(Trait::kNumThreads, kOccupancy)
    k31pf_armx8_mx_kernel(const __grid_constant__ AttnResTMAParams params) {
  extern __shared__ char smem_raw[];
  Trait::template forward<4>(params, reinterpret_cast<typename Trait::Smem*>(smem_raw));
}
#endif

// Fused NVLS pull RS + local residual + attention-residual aggregation.
// The entry/exit barriers make local o_proj writes visible before the
// producer's multimem reduction and preserve the shared pull-semaphore
// protocol used by the neighboring K3 collectives.
template <typename Trait, uint32_t kOccupancy>
__global__ void __launch_bounds__(Trait::kNumThreads, kOccupancy)
    attn_res_fused_pull_rs_kernel(const __grid_constant__ AttnResTMAParams params) {
  // The window base lives in shared memory, not in the barrier object: this
  // kernel's body is register-budgeted (see kConsumerRegs / setmaxnreg), so
  // keeping the object live across Trait::forward would spill.
  __shared__ uint32_t exit_base;
  {
    const auto barrier =
        device::distributed::McBarrier(params.sem_local, params.sem_mc, params.world_size, /*num_arrives=*/2);
    device::PDLWaitPrimary<true>();
    barrier.arrive_relaxed(/*n=*/0);
    if (threadIdx.x == 0) exit_base = barrier.window() + params.world_size;
  }
  __syncthreads();

  // Cooperative NVLS materialization: all TMA producer + consumer threads
  // participate, so the remote reduction exposes hundreds of outstanding
  // 16-byte loads per CTA instead of serializing the row through one warp.
  using pull_vec_t = device::AlignedVector<bf16x2_t, 4>;
  using SumOp = device::ReductionTrait<device::ReductionOp::SUM, bf16x2_t>;
  constexpr uint32_t kRowVecs = Trait::kDim * sizeof(bf16_t) / sizeof(pull_vec_t);
  for (auto token = blockIdx.x; token < params.num_tokens; token += gridDim.x) {
    auto* prefix = params.prefix_out + static_cast<int64_t>(token) * Trait::kDim;
    const auto* input_mc = params.input_mc + static_cast<int64_t>(token) * Trait::kDim * sizeof(bf16_t);
    const auto* residual =
        params.residual == nullptr ? nullptr : params.residual + static_cast<int64_t>(token) * Trait::kDim;
    for (uint32_t vid = threadIdx.x; vid < kRowVecs; vid += blockDim.x) {
      pull_vec_t vec;
      device::ptx::ld_multimem_16B(vec, input_mc, vid);
      if (residual != nullptr) {
        pull_vec_t res;
        res.load(residual, vid);
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          vec[j] = SumOp::reduce(vec[j], res[j]);
        }
      }
      vec.store(prefix, vid);
    }
  }
  __threadfence();
  __syncthreads();

  extern __shared__ char smem_raw[];
  Trait::forward(params, reinterpret_cast<typename Trait::Smem*>(smem_raw));

  __syncthreads();
  device::distributed::McBarrier::arrive_at<true>(params.sem_local, params.sem_mc, params.world_size, exit_base);
}

// Local attention-residual aggregation + direct AG epilogue. The consumer
// threads already hold each normalized 16B output vector in registers, so
// Trait::forward multicast-stores those vectors into every peer's symmetric
// full-token output instead of launching a separate all-gather.
template <typename Trait, uint32_t kOccupancy>
__global__ void __launch_bounds__(Trait::kNumThreads, kOccupancy)
    attn_res_fused_direct_ag_kernel(const __grid_constant__ AttnResTMAParams params) {
  __shared__ uint32_t exit_base;  // see the note in the pull-RS kernel above
  {
    const auto barrier =
        device::distributed::McBarrier(params.sem_local, params.sem_mc, params.world_size, /*num_arrives=*/2);
    barrier.arrive_relaxed(/*n=*/0);
    if (threadIdx.x == 0) exit_base = barrier.window() + params.world_size;
  }
  __syncthreads();

  extern __shared__ char smem_raw[];
  Trait::forward(params, reinterpret_cast<typename Trait::Smem*>(smem_raw));

  __syncthreads();
  device::distributed::McBarrier::arrive_at<true>(params.sem_local, params.sem_mc, params.world_size, exit_base);
}
// F2' v3 barrier words (SGLANG_K3_SP_AG_MXFP8 only). The F2' kernel signals through bytes [64, 72) of each block's 128-byte
// Semaphore slot: word 0 counts arrivals (every rank adds 1 through its unicast mapping), word 1 is this GPU's window base.
// Semaphore's members use bytes [0, 8) and the pull slab is zeroed at allocation (custom_all_reduce_v2), so both words start
// at 0, and no stock multimem.red touches them: a counter written through two virtual aliases is not single-copy atomic in
// the PTX model (ISA 8.6 proxies, 8.7 morally strong condition 2, 8.10.3), so F2' must not share McBarrier's flag word.
namespace f2p_v3 {
SGL_DEVICE uint32_t* flag_word(device::distributed::Semaphore* s) {
  return reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(s) + 64);
}
SGL_DEVICE void red_add_relaxed_sys(uint32_t* p) {
  asm volatile("red.relaxed.sys.global.add.u32 [%0], 1;" ::"l"(p) : "memory");
}
SGL_DEVICE uint32_t ld_relaxed_sys(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
SGL_DEVICE uint32_t ld_acquire_sys(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
}  // namespace f2p_v3

// F2' (SGLANG_K3_SP_AG_MXFP8): the same kernel with the MXFP8 epilogue. The FP8 rows and scales go out through the multicast
// alias (multimem.st) and are read through the unicast alias after the exit barrier. v3 edge (PTX ISA 9.4, fence section,
// its alias producer / consumer example): writer = data stores; __syncthreads; fence.proxy.alias.release.sys; unicast
// red.relaxed.sys on each rank's flag word -> reader thread 0 = ld.acquire.sys poll of its own flag word, then
// fence.proxy.alias.acquire.sys; the next kernel reads the rows. The entry barrier stays relaxed, as in the stock kernel.
template <typename Trait, uint32_t kOccupancy, uint32_t kMx>
__global__ void __launch_bounds__(Trait::kNumThreads, kOccupancy)
    attn_res_fused_direct_ag_mx_kernel(const __grid_constant__ AttnResTMAParams params) {
  __shared__ uint32_t exit_base;
  {
    uint32_t* const local_flag = f2p_v3::flag_word(&params.sem_local[blockIdx.x]);
    uint32_t window = 0;
    if (threadIdx.x == 0) {  // reserve this call's window: 2 arrivals (entry, exit) from each rank
      window = atomicAdd(local_flag + 1, 2u * params.world_size);
      exit_base = window + params.world_size;
    }
    if (threadIdx.x < params.world_size)  // entry: relaxed unicast fan-out, one thread a rank
      f2p_v3::red_add_relaxed_sys(f2p_v3::flag_word(&params.sem_peer[threadIdx.x][blockIdx.x]));
    if (threadIdx.x == 0)
      while (f2p_v3::ld_relaxed_sys(local_flag) - window < params.world_size) {
      }
  }
  __syncthreads();

  extern __shared__ char smem_raw[];
  Trait::template forward<kMx>(params, reinterpret_cast<typename Trait::Smem*>(smem_raw));

  __syncthreads();
  if (threadIdx.x < params.world_size) {  // exit: alias release, then a relaxed unicast arrival on each rank's flag word
    asm volatile("fence.proxy.alias.release.sys;" ::: "memory");
    f2p_v3::red_add_relaxed_sys(f2p_v3::flag_word(&params.sem_peer[threadIdx.x][blockIdx.x]));
  }
  if (threadIdx.x == 0) {  // acquire every rank's arrival, then the alias acquire before the gathered rows are read
    while (f2p_v3::ld_acquire_sys(f2p_v3::flag_word(&params.sem_local[blockIdx.x])) - exit_base < params.world_size) {
    }
    asm volatile("fence.proxy.alias.acquire.sys;" ::: "memory");
  }
}
using host::distributed::CommunicatorRef;

// Host launcher: constexpr kernel table over nvb.

template <int64_t kDim, uint32_t kMaxBankRows, uint32_t kChunkRows, uint32_t kOccupancy, uint32_t kConsumerRegs>
struct AttnResFusedTmaKernel {
  using KernelFn = void (*)(const AttnResTMAParams);
  template <uint32_t kNvb>
  using Trait = KimiK3AttnResTrait<kDim, kNvb, kChunkRows, kConsumerRegs>;
  static constexpr uint32_t kNumThreads = Trait<1>::kNumThreads;
  static constexpr size_t kSmemBytes = sizeof(typename Trait<1>::Smem);
  // kOccupancy copies of the smem ring must fit one SM (228KB on SM100).
  static_assert(kOccupancy >= 1 && kOccupancy * kSmemBytes <= 233472 - 1024, "occupancy exceeds the smem budget");

  template <std::size_t... I>
  static constexpr auto make_table(std::index_sequence<I...>) {
    return std::array<KernelFn, kMaxBankRows + 1>{nullptr, attn_res_fused_tma_kernel<Trait<I + 1>, kOccupancy>...};
  }
  static constexpr auto kTable = make_table(std::make_index_sequence<kMaxBankRows>{});
  template <std::size_t... I>
  static constexpr auto make_pull_table(std::index_sequence<I...>) {
    return std::array<KernelFn, kMaxBankRows + 1>{nullptr, attn_res_fused_pull_rs_kernel<Trait<I + 1>, kOccupancy>...};
  }
  static constexpr auto kPullTable = make_pull_table(std::make_index_sequence<kMaxBankRows>{});
  template <std::size_t... I>
  static constexpr auto make_ag_table(std::index_sequence<I...>) {
    return std::array<KernelFn, kMaxBankRows + 1>{
        nullptr, attn_res_fused_direct_ag_kernel<Trait<I + 1>, kOccupancy>...};
  }
  static constexpr auto kAgTable = make_ag_table(std::make_index_sequence<kMaxBankRows>{});
  template <std::size_t... I>
  static constexpr auto make_ag_mx_table(std::index_sequence<I...>) {
    return std::array<KernelFn, kMaxBankRows + 1>{
        nullptr, attn_res_fused_direct_ag_mx_kernel<Trait<I + 1>, kOccupancy, 1>...};
  }
  static constexpr auto kAgMxTable = make_ag_mx_table(std::make_index_sequence<kMaxBankRows>{});
  // K31PO_ARFOLD: the same kernel with the pending residual add folded in (one more row per slot).
  template <uint32_t kNvb>
  using FoldTrait = KimiK3AttnResTrait<kDim, kNvb, kChunkRows, kConsumerRegs, true>;
  static constexpr size_t kFoldSmemBytes = sizeof(typename FoldTrait<1>::Smem);
  static_assert(kOccupancy * kFoldSmemBytes <= 233472 - 1024, "fold: occupancy exceeds the smem budget");
  template <std::size_t... I>
  static constexpr auto make_fold_table(std::index_sequence<I...>) {
    return std::array<KernelFn, kMaxBankRows + 1>{nullptr, attn_res_fused_tma_kernel<FoldTrait<I + 1>, kOccupancy>...};
  }
  static constexpr auto kFoldTable = make_fold_table(std::make_index_sequence<kMaxBankRows>{});
  // K31PF A3FOLD: the fold with a second pending addend (two more rows per slot).
  template <uint32_t kNvb>
  using Fold3Trait = KimiK3AttnResTrait<kDim, kNvb, kChunkRows, kConsumerRegs, true, true>;
  static constexpr size_t kFold3SmemBytes = sizeof(typename Fold3Trait<1>::Smem);
  static_assert(kOccupancy * kFold3SmemBytes <= 233472 - 1024, "fold3: occupancy exceeds the smem budget");
  template <std::size_t... I>
  static constexpr auto make_fold3_table(std::index_sequence<I...>) {
    return std::array<KernelFn, kMaxBankRows + 1>{nullptr, attn_res_fused_tma_kernel<Fold3Trait<I + 1>, kOccupancy>...};
  }
  static constexpr auto kFold3Table = make_fold3_table(std::make_index_sequence<kMaxBankRows>{});

  static void
  run(const tvm::ffi::TensorView prefix_sum,
      const tvm::ffi::TensorView bank,
      const tvm::ffi::TensorView cw,
      const tvm::ffi::TensorView ow,
      const tvm::ffi::TensorView out,
      int64_t nvb,
      double eps,
      bool write_prefix) {
    using namespace host;

    auto T_ = SymbolicSize{"num_tokens"};
    auto H_ = SymbolicSize{"hidden_size"};
    auto NB_ = SymbolicSize{"num_bank_slots"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({T_, H_}).with_dtype<bf16_t>().with_device(device).verify(prefix_sum).verify(out);
    TensorMatcher({T_, NB_, H_}).with_dtype<bf16_t>().with_device(device).verify(bank);
    TensorMatcher({H_}).with_dtype<bf16_t>().with_device(device).verify(cw).verify(ow);

    const auto num_tokens = static_cast<int64_t>(T_.unwrap());
    const auto H = static_cast<int64_t>(H_.unwrap());
    const auto NB = static_cast<int64_t>(NB_.unwrap());

    RuntimeCheck(H == kDim, "attn_res_fused_tma: H must be ", kDim, ", got ", H);
    RuntimeCheck(
        1 <= nvb && nvb <= kMaxBankRows && nvb <= NB,
        "attn_res_fused_tma: nvb must be in [1, ",
        kMaxBankRows,
        "] and <= NB, got nvb=",
        nvb,
        " NB=",
        NB);
    RuntimeCheck(
        !write_prefix || nvb < NB,
        "attn_res_fused_tma: write_prefix targets bank row nvb, needs nvb < NB, got nvb=",
        nvb,
        " NB=",
        NB);

    if (num_tokens == 0) return;

    [[maybe_unused]] static const bool attrs_set = [] {
      for (uint32_t i = 1; i <= kMaxBankRows; ++i) {
        RuntimeDeviceCheck(cudaFuncSetAttribute(kTable[i], cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
      }
      return true;
    }();

    const auto num_sm = runtime::get_sm_count(device.unwrap().device_id);
    const auto grid = std::min<int64_t>((int64_t)num_sm * kOccupancy, num_tokens);
    const auto params = AttnResTMAParams{
        .prefix_sum = static_cast<const bf16_t*>(prefix_sum.data_ptr()),
        .bank = static_cast<const bf16_t*>(bank.data_ptr()),
        .cw = static_cast<const bf16_t*>(cw.data_ptr()),
        .ow = static_cast<const bf16_t*>(ow.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .prefix_dst = write_prefix ? static_cast<bf16_t*>(bank.data_ptr()) + nvb * H : nullptr,
        .input_mc = nullptr,
        .residual = nullptr,
        .prefix_out = nullptr,
        .sem_local = nullptr,
        .sem_mc = nullptr,
        .output_mc = nullptr,
        .world_size = 0,
        .rank = 0,
        .stride_bm = NB * H,
        .eps = static_cast<float>(eps),
        .num_tokens = static_cast<uint32_t>(num_tokens),
        .chunk_fence = attn_res_chunk_fence(),
    };
    LaunchKernel(grid, kNumThreads, device.unwrap(), kSmemBytes).enable_pdl(true)(kTable[nvb], params);
  }

  // K31PO_ARFOLD: aggregation with the pending residual add folded in. prefix = a + b (BF16, the bytes of torch's
  // add) is scored, mixed and written to prefix_out; out and the optional bank-row snapshot are as in run() on that
  // prefix.
  static void run_fold(
      const tvm::ffi::TensorView prefix_a,
      const tvm::ffi::TensorView prefix_b,
      const tvm::ffi::TensorView bank,
      const tvm::ffi::TensorView cw,
      const tvm::ffi::TensorView ow,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView prefix_out,
      int64_t nvb,
      double eps,
      bool write_prefix) {
    using namespace host;

    auto T_ = SymbolicSize{"num_tokens"};
    auto H_ = SymbolicSize{"hidden_size"};
    auto NB_ = SymbolicSize{"num_bank_slots"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({T_, H_})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(prefix_a)
        .verify(prefix_b)
        .verify(out)
        .verify(prefix_out);
    TensorMatcher({T_, NB_, H_}).with_dtype<bf16_t>().with_device(device).verify(bank);
    TensorMatcher({H_}).with_dtype<bf16_t>().with_device(device).verify(cw).verify(ow);

    const auto num_tokens = static_cast<int64_t>(T_.unwrap());
    const auto H = static_cast<int64_t>(H_.unwrap());
    const auto NB = static_cast<int64_t>(NB_.unwrap());

    RuntimeCheck(H == kDim, "attn_res_fused_tma_fold: H must be ", kDim, ", got ", H);
    RuntimeCheck(
        1 <= nvb && nvb <= kMaxBankRows && nvb <= NB,
        "attn_res_fused_tma_fold: nvb must be in [1, ",
        kMaxBankRows,
        "] and <= NB, got nvb=",
        nvb,
        " NB=",
        NB);
    RuntimeCheck(
        !write_prefix || nvb < NB,
        "attn_res_fused_tma_fold: write_prefix targets bank row nvb, needs nvb < NB, got nvb=",
        nvb,
        " NB=",
        NB);
    const auto pa = reinterpret_cast<uintptr_t>(prefix_a.data_ptr());
    const auto pb = reinterpret_cast<uintptr_t>(prefix_b.data_ptr());
    const auto po = reinterpret_cast<uintptr_t>(prefix_out.data_ptr());
    RuntimeCheck(pa % 16 == 0 && pb % 16 == 0, "attn_res_fused_tma_fold: addends must be 16-byte aligned");
    RuntimeCheck(
        po != pa && po != pb && po != reinterpret_cast<uintptr_t>(out.data_ptr()),
        "attn_res_fused_tma_fold: prefix_out must not alias an addend or out");

    if (num_tokens == 0) return;

    [[maybe_unused]] static const bool attrs_set = [] {
      for (uint32_t i = 1; i <= kMaxBankRows; ++i) {
        RuntimeDeviceCheck(
            cudaFuncSetAttribute(kFoldTable[i], cudaFuncAttributeMaxDynamicSharedMemorySize, kFoldSmemBytes));
      }
      return true;
    }();

    const auto num_sm = runtime::get_sm_count(device.unwrap().device_id);
    const auto grid = std::min<int64_t>((int64_t)num_sm * kOccupancy, num_tokens);
    const auto params = AttnResTMAParams{
        .prefix_sum = static_cast<const bf16_t*>(prefix_a.data_ptr()),
        .bank = static_cast<const bf16_t*>(bank.data_ptr()),
        .cw = static_cast<const bf16_t*>(cw.data_ptr()),
        .ow = static_cast<const bf16_t*>(ow.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .prefix_dst = write_prefix ? static_cast<bf16_t*>(bank.data_ptr()) + nvb * H : nullptr,
        .input_mc = nullptr,
        .residual = nullptr,
        .prefix_out = nullptr,
        .sem_local = nullptr,
        .sem_mc = nullptr,
        .output_mc = nullptr,
        .world_size = 0,
        .rank = 0,
        .stride_bm = NB * H,
        .eps = static_cast<float>(eps),
        .num_tokens = static_cast<uint32_t>(num_tokens),
        .addend = static_cast<const bf16_t*>(prefix_b.data_ptr()),
        .fold_prefix_out = static_cast<bf16_t*>(prefix_out.data_ptr()),
        .chunk_fence = attn_res_chunk_fence(),
    };
    LaunchKernel(grid, kNumThreads, device.unwrap(), kFoldSmemBytes).enable_pdl(true)(kFoldTable[nvb], params);
  }

  // K31PF A3FOLD: run_fold with a second pending addend. prefix = bf16(bf16(a + b) + c) (the bytes of the served
  // add3(a, b, c)) is scored, mixed, normed into out, written to prefix_out and, with write_prefix, snapshotted into
  // bank row nvb.
  static void run_fold3(
      const tvm::ffi::TensorView prefix_a,
      const tvm::ffi::TensorView prefix_b,
      const tvm::ffi::TensorView prefix_c,
      const tvm::ffi::TensorView bank,
      const tvm::ffi::TensorView cw,
      const tvm::ffi::TensorView ow,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView prefix_out,
      int64_t nvb,
      double eps,
      bool write_prefix) {
    using namespace host;

    auto T_ = SymbolicSize{"num_tokens"};
    auto H_ = SymbolicSize{"hidden_size"};
    auto NB_ = SymbolicSize{"num_bank_slots"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({T_, H_})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(prefix_a)
        .verify(prefix_b)
        .verify(prefix_c)
        .verify(out)
        .verify(prefix_out);
    TensorMatcher({T_, NB_, H_}).with_dtype<bf16_t>().with_device(device).verify(bank);
    TensorMatcher({H_}).with_dtype<bf16_t>().with_device(device).verify(cw).verify(ow);

    const auto num_tokens = static_cast<int64_t>(T_.unwrap());
    const auto H = static_cast<int64_t>(H_.unwrap());
    const auto NB = static_cast<int64_t>(NB_.unwrap());

    RuntimeCheck(H == kDim, "attn_res_fused_tma_fold3: H must be ", kDim, ", got ", H);
    RuntimeCheck(
        1 <= nvb && nvb <= kMaxBankRows && nvb <= NB,
        "attn_res_fused_tma_fold3: nvb must be in [1, ",
        kMaxBankRows,
        "] and <= NB, got nvb=",
        nvb,
        " NB=",
        NB);
    RuntimeCheck(
        !write_prefix || nvb < NB,
        "attn_res_fused_tma_fold3: write_prefix targets bank row nvb, needs nvb < NB, got nvb=",
        nvb,
        " NB=",
        NB);
    const auto pa = reinterpret_cast<uintptr_t>(prefix_a.data_ptr());
    const auto pb = reinterpret_cast<uintptr_t>(prefix_b.data_ptr());
    const auto pc = reinterpret_cast<uintptr_t>(prefix_c.data_ptr());
    const auto po = reinterpret_cast<uintptr_t>(prefix_out.data_ptr());
    RuntimeCheck(pa % 16 == 0 && pb % 16 == 0 && pc % 16 == 0, "attn_res_fused_tma_fold3: addends must be 16-byte aligned");
    RuntimeCheck(
        po != pa && po != pb && po != pc && po != reinterpret_cast<uintptr_t>(out.data_ptr()),
        "attn_res_fused_tma_fold3: prefix_out must not alias an addend or out");

    if (num_tokens == 0) return;

    [[maybe_unused]] static const bool attrs_set = [] {
      for (uint32_t i = 1; i <= kMaxBankRows; ++i) {
        RuntimeDeviceCheck(
            cudaFuncSetAttribute(kFold3Table[i], cudaFuncAttributeMaxDynamicSharedMemorySize, kFold3SmemBytes));
      }
      return true;
    }();

    const auto num_sm = runtime::get_sm_count(device.unwrap().device_id);
    const auto grid = std::min<int64_t>((int64_t)num_sm * kOccupancy, num_tokens);
    const auto params = AttnResTMAParams{
        .prefix_sum = static_cast<const bf16_t*>(prefix_a.data_ptr()),
        .bank = static_cast<const bf16_t*>(bank.data_ptr()),
        .cw = static_cast<const bf16_t*>(cw.data_ptr()),
        .ow = static_cast<const bf16_t*>(ow.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .prefix_dst = write_prefix ? static_cast<bf16_t*>(bank.data_ptr()) + nvb * H : nullptr,
        .input_mc = nullptr,
        .residual = nullptr,
        .prefix_out = nullptr,
        .sem_local = nullptr,
        .sem_mc = nullptr,
        .output_mc = nullptr,
        .world_size = 0,
        .rank = 0,
        .stride_bm = NB * H,
        .eps = static_cast<float>(eps),
        .num_tokens = static_cast<uint32_t>(num_tokens),
        .addend = static_cast<const bf16_t*>(prefix_b.data_ptr()),
        .fold_prefix_out = static_cast<bf16_t*>(prefix_out.data_ptr()),
        .addend2 = static_cast<const bf16_t*>(prefix_c.data_ptr()),
        .chunk_fence = attn_res_chunk_fence(),
    };
    LaunchKernel(grid, kNumThreads, device.unwrap(), kFold3SmemBytes).enable_pdl(true)(kFold3Table[nvb], params);
  }

  static void run_pull_rs(
      CommunicatorRef ref,
      const tvm::ffi::TensorView input,
      std::optional<tvm::ffi::TensorView> residual,
      const tvm::ffi::TensorView bank,
      const tvm::ffi::TensorView cw,
      const tvm::ffi::TensorView ow,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView prefix_out,
      int64_t nvb,
      double eps,
      int64_t input_mc_ptr,
      int64_t max_blocks) {
    using namespace host;
    const auto& pull = ref.get()->get_pull_obj();
    auto GT_ = SymbolicSize{"global_tokens"};
    auto T_ = SymbolicSize{"local_tokens"};
    auto H_ = SymbolicSize{"hidden_size"};
    auto NB_ = SymbolicSize{"num_bank_slots"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({GT_, H_}).with_dtype<bf16_t>().with_device(device).verify(input);
    TensorMatcher({T_, H_}).with_dtype<bf16_t>().with_device(device).verify(out).verify(prefix_out);
    if (residual.has_value()) {
      TensorMatcher({T_, H_}).with_dtype<bf16_t>().with_device(device).verify(residual.value());
    }
    TensorMatcher({T_, NB_, H_}).with_dtype<bf16_t>().with_device(device).verify(bank);
    TensorMatcher({H_}).with_dtype<bf16_t>().with_device(device).verify(cw).verify(ow);

    const auto global_tokens = static_cast<int64_t>(GT_.unwrap());
    const auto num_tokens = static_cast<int64_t>(T_.unwrap());
    const auto H = static_cast<int64_t>(H_.unwrap());
    const auto NB = static_cast<int64_t>(NB_.unwrap());
    RuntimeCheck(pull.world_size > 1, "fused pull RS requires world_size > 1");
    RuntimeCheck(global_tokens == num_tokens * pull.world_size, "global tokens must equal local tokens * world size");
    RuntimeCheck(H == kDim, "fused pull RS: H must be ", kDim, ", got ", H);
    RuntimeCheck(1 <= nvb && nvb <= kMaxBankRows && nvb <= NB, "fused pull RS: invalid nvb=", nvb, " NB=", NB);
    RuntimeCheck(input_mc_ptr != 0, "fused pull RS requires multicast input");
    RuntimeCheck(pull.mc_semaphore != nullptr, "fused pull RS requires a multicast-capable pull plane");
    RuntimeCheck(max_blocks > 0, "fused pull RS requires max_blocks > 0");
    if (num_tokens == 0) return;

    [[maybe_unused]] static const bool attrs_set = [] {
      for (uint32_t i = 1; i <= kMaxBankRows; ++i) {
        RuntimeDeviceCheck(
            cudaFuncSetAttribute(kPullTable[i], cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
      }
      return true;
    }();

    const auto num_sm = runtime::get_sm_count(device.unwrap().device_id);
    const auto grid = std::min<int64_t>(
        {static_cast<int64_t>(num_sm) * kOccupancy,
         num_tokens,
         max_blocks,
         static_cast<int64_t>(ref.get()->get_pull_blocks())});
    const auto local_elems = num_tokens * H;
    const auto params = AttnResTMAParams{
        .prefix_sum = static_cast<const bf16_t*>(prefix_out.data_ptr()),
        .bank = static_cast<const bf16_t*>(bank.data_ptr()),
        .cw = static_cast<const bf16_t*>(cw.data_ptr()),
        .ow = static_cast<const bf16_t*>(ow.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .prefix_dst = nullptr,
        .input_mc = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(input_mc_ptr)) +
                    pull.rank * local_elems * sizeof(bf16_t),
        .residual = residual.has_value() ? static_cast<const bf16_t*>(residual.value().data_ptr()) : nullptr,
        .prefix_out = static_cast<bf16_t*>(prefix_out.data_ptr()),
        .sem_local = pull.semaphores[pull.rank],
        .sem_mc = pull.mc_semaphore,
        .output_mc = nullptr,
        .world_size = pull.world_size,
        .rank = pull.rank,
        .stride_bm = NB * H,
        .eps = static_cast<float>(eps),
        .num_tokens = static_cast<uint32_t>(num_tokens),
        .chunk_fence = attn_res_chunk_fence(),
    };
    LaunchKernel(grid, kNumThreads, device.unwrap(), kSmemBytes).enable_pdl(true)(kPullTable[nvb], params);
  }

  static void run_direct_ag(
      CommunicatorRef ref,
      const tvm::ffi::TensorView prefix_sum,
      const tvm::ffi::TensorView bank,
      const tvm::ffi::TensorView cw,
      const tvm::ffi::TensorView ow,
      const tvm::ffi::TensorView out,
      int64_t nvb,
      double eps,
      int64_t output_mc_ptr,
      int64_t max_blocks,
      bool write_prefix) {
    using namespace host;
    const auto& pull = ref.get()->get_pull_obj();
    auto T_ = SymbolicSize{"local_tokens"};
    auto GT_ = SymbolicSize{"global_tokens"};
    auto H_ = SymbolicSize{"hidden_size"};
    auto NB_ = SymbolicSize{"num_bank_slots"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({T_, H_}).with_dtype<bf16_t>().with_device(device).verify(prefix_sum);
    TensorMatcher({T_, NB_, H_}).with_dtype<bf16_t>().with_device(device).verify(bank);
    TensorMatcher({H_}).with_dtype<bf16_t>().with_device(device).verify(cw).verify(ow);
    TensorMatcher({GT_, H_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const auto num_tokens = static_cast<int64_t>(T_.unwrap());
    const auto global_tokens = static_cast<int64_t>(GT_.unwrap());
    const auto H = static_cast<int64_t>(H_.unwrap());
    const auto NB = static_cast<int64_t>(NB_.unwrap());
    RuntimeCheck(pull.world_size > 1, "fused direct AG requires world_size > 1");
    RuntimeCheck(global_tokens == num_tokens * pull.world_size, "global tokens must equal local tokens * world size");
    RuntimeCheck(H == kDim, "fused direct AG: H must be ", kDim, ", got ", H);
    RuntimeCheck(1 <= nvb && nvb <= kMaxBankRows && nvb <= NB, "fused direct AG: invalid nvb=", nvb, " NB=", NB);
    RuntimeCheck(!write_prefix || nvb < NB, "fused direct AG: write_prefix targets bank row nvb, needs nvb < NB");
    RuntimeCheck(output_mc_ptr != 0, "fused direct AG requires multicast output");
    RuntimeCheck(pull.mc_semaphore != nullptr, "fused direct AG requires a multicast-capable pull plane");
    RuntimeCheck(max_blocks > 0, "fused direct AG requires max_blocks > 0");
    if (num_tokens == 0) return;

    [[maybe_unused]] static const bool attrs_set = [] {
      for (uint32_t i = 1; i <= kMaxBankRows; ++i) {
        RuntimeDeviceCheck(cudaFuncSetAttribute(kAgTable[i], cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
      }
      return true;
    }();

    const auto num_sm = runtime::get_sm_count(device.unwrap().device_id);
    const auto grid = std::min<int64_t>(
        {static_cast<int64_t>(num_sm) * kOccupancy,
         num_tokens,
         max_blocks,
         static_cast<int64_t>(ref.get()->get_pull_blocks())});
    const auto params = AttnResTMAParams{
        .prefix_sum = static_cast<const bf16_t*>(prefix_sum.data_ptr()),
        .bank = static_cast<const bf16_t*>(bank.data_ptr()),
        .cw = static_cast<const bf16_t*>(cw.data_ptr()),
        .ow = static_cast<const bf16_t*>(ow.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .prefix_dst = write_prefix ? static_cast<bf16_t*>(bank.data_ptr()) + nvb * H : nullptr,
        .input_mc = nullptr,
        .residual = nullptr,
        .prefix_out = nullptr,
        .sem_local = pull.semaphores[pull.rank],
        .sem_mc = pull.mc_semaphore,
        .output_mc = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(output_mc_ptr)),
        .world_size = pull.world_size,
        .rank = pull.rank,
        .stride_bm = NB * H,
        .eps = static_cast<float>(eps),
        .num_tokens = static_cast<uint32_t>(num_tokens),
        .chunk_fence = attn_res_chunk_fence(),
    };
    LaunchKernel(grid, kNumThreads, device.unwrap(), kSmemBytes).enable_pdl(true)(kAgTable[nvb], params);
  }

  // F2' (SGLANG_K3_SP_AG_MXFP8, default off): run_direct_ag with the MXFP8 epilogue. out_q [GT, kDim] uint8 and out_sf
  // [ceil(GT / 128) * 128 * kDim / 32] uint8 are this rank's views of the symmetric regions whose multicast bases are data_mc_ptr /
  // sf_mc_ptr (scale padding rows are never written). mx_mode 1 serves; 2 / 3 are the bitwise unit's mutants (nvb 4 only).
  static void run_direct_ag_mx(
      CommunicatorRef ref,
      const tvm::ffi::TensorView prefix_sum,
      const tvm::ffi::TensorView bank,
      const tvm::ffi::TensorView cw,
      const tvm::ffi::TensorView ow,
      const tvm::ffi::TensorView out_q,
      const tvm::ffi::TensorView out_sf,
      int64_t nvb,
      double eps,
      int64_t data_mc_ptr,
      int64_t sf_mc_ptr,
      int64_t max_blocks,
      bool write_prefix,
      int64_t mx_mode) {
    using namespace host;
    const auto& pull = ref.get()->get_pull_obj();
    auto T_ = SymbolicSize{"local_tokens"};
    auto GT_ = SymbolicSize{"global_tokens"};
    auto H_ = SymbolicSize{"hidden_size"};
    auto NB_ = SymbolicSize{"num_bank_slots"};
    auto SF_ = SymbolicSize{"scale_bytes"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({T_, H_}).with_dtype<bf16_t>().with_device(device).verify(prefix_sum);
    TensorMatcher({T_, NB_, H_}).with_dtype<bf16_t>().with_device(device).verify(bank);
    TensorMatcher({H_}).with_dtype<bf16_t>().with_device(device).verify(cw).verify(ow);
    TensorMatcher({GT_, H_}).with_dtype<uint8_t>().with_device(device).verify(out_q);
    TensorMatcher({SF_}).with_dtype<uint8_t>().with_device(device).verify(out_sf);

    const auto num_tokens = static_cast<int64_t>(T_.unwrap());
    const auto global_tokens = static_cast<int64_t>(GT_.unwrap());
    const auto H = static_cast<int64_t>(H_.unwrap());
    const auto NB = static_cast<int64_t>(NB_.unwrap());
    RuntimeCheck(pull.world_size > 1, "F2' direct AG requires world_size > 1");
    RuntimeCheck(global_tokens == num_tokens * pull.world_size, "global tokens must equal local tokens * world size");
    RuntimeCheck(H == kDim, "F2' direct AG: H must be ", kDim, ", got ", H);
    RuntimeCheck(static_cast<int64_t>(SF_.unwrap()) == (global_tokens + 127) / 128 * 128 * (kDim / 32),
                 "F2' direct AG: out_sf must hold the padded 128x4 scale layout");
    RuntimeCheck(1 <= nvb && nvb <= kMaxBankRows && nvb <= NB, "F2' direct AG: invalid nvb=", nvb, " NB=", NB);
    RuntimeCheck(!write_prefix || nvb < NB, "F2' direct AG: write_prefix targets bank row nvb, needs nvb < NB");
    RuntimeCheck(data_mc_ptr != 0 && sf_mc_ptr != 0 && data_mc_ptr % 16 == 0 && sf_mc_ptr % 16 == 0,
                 "F2' direct AG requires 16 B aligned multicast data and scale regions");
    RuntimeCheck(pull.mc_semaphore != nullptr, "F2' direct AG requires a multicast-capable pull plane");
    RuntimeCheck(max_blocks > 0, "F2' direct AG requires max_blocks > 0");
    RuntimeCheck(mx_mode == 1 || ((mx_mode == 2 || mx_mode == 3) && nvb == 4), "F2' direct AG: mx_mode 1 (2 / 3 unit mutants, nvb 4)");
    if (num_tokens == 0) return;

    [[maybe_unused]] static const bool attrs_set = [] {
      for (uint32_t i = 1; i <= kMaxBankRows; ++i) {
        RuntimeDeviceCheck(cudaFuncSetAttribute(kAgMxTable[i], cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
      }
      RuntimeDeviceCheck(cudaFuncSetAttribute(attn_res_fused_direct_ag_mx_kernel<Trait<4>, kOccupancy, 2>,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
      RuntimeDeviceCheck(cudaFuncSetAttribute(attn_res_fused_direct_ag_mx_kernel<Trait<4>, kOccupancy, 3>,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
      return true;
    }();

    const auto num_sm = runtime::get_sm_count(device.unwrap().device_id);
    const auto grid = std::min<int64_t>(
        {static_cast<int64_t>(num_sm) * kOccupancy,
         num_tokens,
         max_blocks,
         static_cast<int64_t>(ref.get()->get_pull_blocks())});
    auto params = AttnResTMAParams{
        .prefix_sum = static_cast<const bf16_t*>(prefix_sum.data_ptr()),
        .bank = static_cast<const bf16_t*>(bank.data_ptr()),
        .cw = static_cast<const bf16_t*>(cw.data_ptr()),
        .ow = static_cast<const bf16_t*>(ow.data_ptr()),
        .out = nullptr,
        .prefix_dst = write_prefix ? static_cast<bf16_t*>(bank.data_ptr()) + nvb * H : nullptr,
        .input_mc = nullptr,
        .residual = nullptr,
        .prefix_out = nullptr,
        .sem_local = pull.semaphores[pull.rank],
        .sem_mc = pull.mc_semaphore,
        .output_mc = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(data_mc_ptr)),
        .world_size = pull.world_size,
        .rank = pull.rank,
        .stride_bm = NB * H,
        .eps = static_cast<float>(eps),
        .num_tokens = static_cast<uint32_t>(num_tokens),
        .sf_mc = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(sf_mc_ptr)),
        .chunk_fence = attn_res_chunk_fence(),
    };
    RuntimeCheck(pull.world_size <= device::distributed::kMaxWorldSize, "F2' direct AG: world size above kMaxWorldSize");
    for (uint32_t i = 0; i < pull.world_size; ++i) params.sem_peer[i] = pull.semaphores[i];
    const KernelFn kernel = mx_mode == 1   ? kAgMxTable[nvb]
                            : mx_mode == 2 ? attn_res_fused_direct_ag_mx_kernel<Trait<4>, kOccupancy, 2>
                                           : attn_res_fused_direct_ag_mx_kernel<Trait<4>, kOccupancy, 3>;
    LaunchKernel(grid, kNumThreads, device.unwrap(), kSmemBytes).enable_pdl(true)(kernel, params);
  }
#ifdef K31PF_SRC_ATTNRES_AUX
  // K31PF ATTNRES_AUX: run() plus the pre-norm mixture into mix_ptr ([T, H], row stride stride_mix elements, unit
  // column stride, 16-B aligned rows); out_ptr 0 skips the normed output. The Python caller checks the views.
  static void run_aux(
      const tvm::ffi::TensorView prefix_sum,
      const tvm::ffi::TensorView bank,
      const tvm::ffi::TensorView cw,
      const tvm::ffi::TensorView ow,
      int64_t out_ptr,
      int64_t mix_ptr,
      int64_t stride_mix,
      int64_t nvb,
      double eps,
      bool write_prefix,
      int64_t cw32_ptr) {
    using namespace host;

    auto T_ = SymbolicSize{"num_tokens"};
    auto H_ = SymbolicSize{"hidden_size"};
    auto NB_ = SymbolicSize{"num_bank_slots"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({T_, H_}).with_dtype<bf16_t>().with_device(device).verify(prefix_sum);
    TensorMatcher({T_, NB_, H_}).with_dtype<bf16_t>().with_device(device).verify(bank);
    TensorMatcher({H_}).with_dtype<bf16_t>().with_device(device).verify(cw).verify(ow);

    const auto num_tokens = static_cast<int64_t>(T_.unwrap());
    const auto H = static_cast<int64_t>(H_.unwrap());
    const auto NB = static_cast<int64_t>(NB_.unwrap());

    RuntimeCheck(H == kDim, "attn_res_fused_tma aux: H must be ", kDim, ", got ", H);
    RuntimeCheck(1 <= nvb && nvb <= kMaxBankRows && nvb <= NB, "attn_res_fused_tma aux: invalid nvb=", nvb, " NB=", NB);
    RuntimeCheck(!write_prefix || nvb < NB, "attn_res_fused_tma aux: write_prefix needs nvb < NB");
    RuntimeCheck(
        mix_ptr != 0 && mix_ptr % 16 == 0 && stride_mix >= kDim && stride_mix % 8 == 0,
        "attn_res_fused_tma aux: mix_dst must be non-null, 16-B aligned, row stride >= H and a multiple of 8");
    RuntimeCheck(out_ptr % 16 == 0, "attn_res_fused_tma aux: out must be 16-B aligned");
    RuntimeCheck(cw32_ptr == 0 || (out_ptr == 0 && cw32_ptr % 16 == 0),
                 "attn_res_fused_tma aux: cw_f32 (form L32) is mixture only (out must be null) and 16-B aligned");

    if (num_tokens == 0) return;

    [[maybe_unused]] static const bool attrs_set = [] {
      for (uint32_t i = 1; i <= kMaxBankRows; ++i) {
        RuntimeDeviceCheck(cudaFuncSetAttribute(kTable[i], cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
      }
      return true;
    }();

    const auto num_sm = runtime::get_sm_count(device.unwrap().device_id);
    const auto grid = std::min<int64_t>((int64_t)num_sm * kOccupancy, num_tokens);
    const auto params = AttnResTMAParams{
        .prefix_sum = static_cast<const bf16_t*>(prefix_sum.data_ptr()),
        .bank = static_cast<const bf16_t*>(bank.data_ptr()),
        .cw = static_cast<const bf16_t*>(cw.data_ptr()),
        .ow = static_cast<const bf16_t*>(ow.data_ptr()),
        .out = reinterpret_cast<bf16_t*>(static_cast<uintptr_t>(out_ptr)),
        .prefix_dst = write_prefix ? static_cast<bf16_t*>(bank.data_ptr()) + nvb * H : nullptr,
        .input_mc = nullptr,
        .residual = nullptr,
        .prefix_out = nullptr,
        .sem_local = nullptr,
        .sem_mc = nullptr,
        .output_mc = nullptr,
        .world_size = 0,
        .rank = 0,
        .stride_bm = NB * H,
        .eps = static_cast<float>(eps),
        .num_tokens = static_cast<uint32_t>(num_tokens),
        .sf_mc = nullptr,
        .sem_peer = {},
        .addend = nullptr,
        .fold_prefix_out = nullptr,
        .chunk_fence = attn_res_chunk_fence(),
        .mix_dst = reinterpret_cast<bf16_t*>(static_cast<uintptr_t>(mix_ptr)),
        .stride_mix = stride_mix,
        .cw_f32 = reinterpret_cast<const float*>(static_cast<uintptr_t>(cw32_ptr)),
    };
    LaunchKernel(grid, kNumThreads, device.unwrap(), kSmemBytes).enable_pdl(true)(kTable[nvb], params);
  }
#endif  // K31PF_SRC_ATTNRES_AUX
#ifdef K31PF_SRC_ARMX8
  // K31PF ARMX8: run / run_fold / run_fold3 with the normed output written as MXFP8 instead of BF16: out_q [T, kDim]
  // uint8 (E4M3 bytes) and out_sf [ceil(T / 128) * 128 * kDim / 32] uint8 (E8M0, 128x4 swizzle), the bytes of flashinfer
  // mxfp8_quantize(cute-dsl, alignment 32) on run()'s BF16 output; scale padding rows are not written. addend_ptr /
  // addend2_ptr 0 = plain, addend_ptr only = fold, both = fold3; prefix_out_ptr gets the folded prefix (fold / fold3 only).
  // The Python caller checks the addend and prefix_out views ([T, kDim] BF16, contiguous, 16-B aligned, no aliasing).
  template <std::size_t... I>
  static constexpr auto make_mx_table(std::index_sequence<I...>) {
    return std::array<KernelFn, kMaxBankRows + 1>{nullptr, k31pf_armx8_mx_kernel<Trait<I + 1>, kOccupancy>...};
  }
  static constexpr auto kMxTable = make_mx_table(std::make_index_sequence<kMaxBankRows>{});
  template <std::size_t... I>
  static constexpr auto make_fold_mx_table(std::index_sequence<I...>) {
    return std::array<KernelFn, kMaxBankRows + 1>{nullptr, k31pf_armx8_mx_kernel<FoldTrait<I + 1>, kOccupancy>...};
  }
  static constexpr auto kFoldMxTable = make_fold_mx_table(std::make_index_sequence<kMaxBankRows>{});
  template <std::size_t... I>
  static constexpr auto make_fold3_mx_table(std::index_sequence<I...>) {
    return std::array<KernelFn, kMaxBankRows + 1>{nullptr, k31pf_armx8_mx_kernel<Fold3Trait<I + 1>, kOccupancy>...};
  }
  static constexpr auto kFold3MxTable = make_fold3_mx_table(std::make_index_sequence<kMaxBankRows>{});

  static void run_mx(
      const tvm::ffi::TensorView prefix_sum,
      const tvm::ffi::TensorView bank,
      const tvm::ffi::TensorView cw,
      const tvm::ffi::TensorView ow,
      const tvm::ffi::TensorView out_q,
      const tvm::ffi::TensorView out_sf,
      int64_t addend_ptr,
      int64_t addend2_ptr,
      int64_t prefix_out_ptr,
      int64_t nvb,
      double eps,
      bool write_prefix) {
    using namespace host;

    auto T_ = SymbolicSize{"num_tokens"};
    auto H_ = SymbolicSize{"hidden_size"};
    auto NB_ = SymbolicSize{"num_bank_slots"};
    auto SF_ = SymbolicSize{"scale_bytes"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({T_, H_}).with_dtype<bf16_t>().with_device(device).verify(prefix_sum);
    TensorMatcher({T_, NB_, H_}).with_dtype<bf16_t>().with_device(device).verify(bank);
    TensorMatcher({H_}).with_dtype<bf16_t>().with_device(device).verify(cw).verify(ow);
    TensorMatcher({T_, H_}).with_dtype<uint8_t>().with_device(device).verify(out_q);
    TensorMatcher({SF_}).with_dtype<uint8_t>().with_device(device).verify(out_sf);

    const auto num_tokens = static_cast<int64_t>(T_.unwrap());
    const auto H = static_cast<int64_t>(H_.unwrap());
    const auto NB = static_cast<int64_t>(NB_.unwrap());
    const int fold = addend_ptr == 0 ? 0 : (addend2_ptr == 0 ? 1 : 2);
    RuntimeCheck(H == kDim, "armx8 run_mx: H must be ", kDim, ", got ", H);
    RuntimeCheck(static_cast<int64_t>(SF_.unwrap()) == (num_tokens + 127) / 128 * 128 * (kDim / 32),
                 "armx8 run_mx: out_sf must hold the padded 128x4 scale layout");
    RuntimeCheck(1 <= nvb && nvb <= kMaxBankRows && nvb <= NB, "armx8 run_mx: invalid nvb=", nvb, " NB=", NB);
    RuntimeCheck(!write_prefix || nvb < NB, "armx8 run_mx: write_prefix targets bank row nvb, needs nvb < NB");
    RuntimeCheck(addend_ptr != 0 || addend2_ptr == 0, "armx8 run_mx: addend2 needs addend");
    RuntimeCheck((fold == 0) == (prefix_out_ptr == 0), "armx8 run_mx: prefix_out goes with a fold");
    RuntimeCheck(addend_ptr % 16 == 0 && addend2_ptr % 16 == 0 && prefix_out_ptr % 16 == 0,
                 "armx8 run_mx: addends and prefix_out must be 16-byte aligned");
    RuntimeCheck(reinterpret_cast<uintptr_t>(out_q.data_ptr()) % 16 == 0 &&
                     reinterpret_cast<uintptr_t>(out_sf.data_ptr()) % 16 == 0,
                 "armx8 run_mx: out_q / out_sf must be 16-byte aligned");
    if (num_tokens == 0) return;

    [[maybe_unused]] static const bool attrs_set = [] {
      for (uint32_t i = 1; i <= kMaxBankRows; ++i) {
        RuntimeDeviceCheck(cudaFuncSetAttribute(kMxTable[i], cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
        RuntimeDeviceCheck(
            cudaFuncSetAttribute(kFoldMxTable[i], cudaFuncAttributeMaxDynamicSharedMemorySize, kFoldSmemBytes));
        RuntimeDeviceCheck(
            cudaFuncSetAttribute(kFold3MxTable[i], cudaFuncAttributeMaxDynamicSharedMemorySize, kFold3SmemBytes));
      }
      return true;
    }();

    const auto num_sm = runtime::get_sm_count(device.unwrap().device_id);
    const auto grid = std::min<int64_t>((int64_t)num_sm * kOccupancy, num_tokens);
    const auto params = AttnResTMAParams{
        .prefix_sum = static_cast<const bf16_t*>(prefix_sum.data_ptr()),
        .bank = static_cast<const bf16_t*>(bank.data_ptr()),
        .cw = static_cast<const bf16_t*>(cw.data_ptr()),
        .ow = static_cast<const bf16_t*>(ow.data_ptr()),
        .out = nullptr,
        .prefix_dst = write_prefix ? static_cast<bf16_t*>(bank.data_ptr()) + nvb * H : nullptr,
        .input_mc = nullptr,
        .residual = nullptr,
        .prefix_out = nullptr,
        .sem_local = nullptr,
        .sem_mc = nullptr,
        .output_mc = static_cast<uint8_t*>(out_q.data_ptr()),
        .world_size = 0,
        .rank = 0,
        .stride_bm = NB * H,
        .eps = static_cast<float>(eps),
        .num_tokens = static_cast<uint32_t>(num_tokens),
        .sf_mc = static_cast<uint8_t*>(out_sf.data_ptr()),
        .sem_peer = {},
        .addend = reinterpret_cast<const bf16_t*>(static_cast<uintptr_t>(addend_ptr)),
        .fold_prefix_out = reinterpret_cast<bf16_t*>(static_cast<uintptr_t>(prefix_out_ptr)),
        .addend2 = reinterpret_cast<const bf16_t*>(static_cast<uintptr_t>(addend2_ptr)),
        .chunk_fence = attn_res_chunk_fence(),
    };
    if (fold == 0) {
      LaunchKernel(grid, kNumThreads, device.unwrap(), kSmemBytes).enable_pdl(true)(kMxTable[nvb], params);
    } else if (fold == 1) {
      LaunchKernel(grid, kNumThreads, device.unwrap(), kFoldSmemBytes).enable_pdl(true)(kFoldMxTable[nvb], params);
    } else {
      LaunchKernel(grid, kNumThreads, device.unwrap(), kFold3SmemBytes).enable_pdl(true)(kFold3MxTable[nvb], params);
    }
  }
#endif  // K31PF_SRC_ARMX8
};

}  // namespace sglang
