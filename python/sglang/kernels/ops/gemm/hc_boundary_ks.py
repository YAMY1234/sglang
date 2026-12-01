"""One-launch HyperConnection boundary for decode verify rows, K-sliced (TP1, hc 4, hidden 2560, rank 320).

A write-back (combine + the next read's per-branch norm and gate dots) and the next read's mix run as one launch
of 40 CTAs per 64-row tile (hc_boundary_ks_src). Each CTA combines a 256-column slice of its rows and runs the
mix down of that slice on tcgen05; the inverse RMS, a per-(row, branch) scalar, is applied after the K sum, so no
CTA waits for the norm before its GEMM (the reassociation upstream #40552 and #46881 use for this boundary). The
40 partials of a row tile are reduced in a fixed order through an L2 scratch buffer, then each CTA runs the mix up
and gated mean for 64 hidden columns. The combined streams are hc_combine_extend's bits; the normalized streams,
next gate totals and mixed input are not bitwise to the separate kernels (rounding points and K order differ).
Every CTA must be resident at once: rows <= 320 (200 CTAs), checked against the device at launch.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, cuda_stubs_dir, is_arch_support_pdl, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

HC, HS, LOWRANK = 4, 2560, 320
MIN_ROWS = 33
MAX_ROWS = 320
_ROW_TILE = 64
_SLICES = 40
_MAX_ROW_TILES = MAX_ROWS // _ROW_TILE
_P_BLOCK = _ROW_TILE * (LOWRANK // _SLICES)
_CTR_SIZE = 32
DBG_SLOTS = 24 if int(os.environ.get("SGLANG_HC_BOUNDARY_KS_V4", "0")) else 16
# Kernel flags: 1 drops the consumed scratch lines from L2 (no DRAM write-back); 2 runs the gate sigmoid as
# 0.5 tanh(x / 2) + 0.5 (one MUFU op) in place of Triton's ex2 + div. 4 is the caller's: always write the
# normalized streams (GatedResidual otherwise skips them where only the gate totals are read).
FLAG_DISCARD = 1
FLAG_TANH = 2
FLAG_WRITE_NORMED = 4
FLAGS_DEFAULT = FLAG_DISCARD | FLAG_TANH
_logged = False
# K13: SGLANG_HC_BOUNDARY_KS_V4 = schedule variant bits of hc_boundary_ks4 (2 phase-2 partials by TMA, 8 tanh gate
# sigmoid compiled in, 16 relaxed counter polling); 0 keeps this module's kernel. Outputs are bitwise the same.
_V4 = int(os.environ.get("SGLANG_HC_BOUNDARY_KS_V4", "0"))


_V4_SOURCE = r'''#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#if !SGL_ARCH_BLACKWELL_OR_GREATER
#error "hc_boundary_ks4 requires SM100-class tensor cores"
#endif

namespace sglang {

namespace hcks4 {

constexpr int kHC = 4;
constexpr int kH = 2560;
constexpr int kW = kHC * kH;
constexpr int kL = 320;
constexpr int kThreads = 512;
constexpr int kRT = 64;
constexpr int kKS = 256;
constexpr int kS = kW / kKS;           // 40
constexpr int kSPG = kH / kKS;         // 10
constexpr int kBK = 64;
constexpr int kKB1 = kKS / kBK;        // 4
constexpr int kKB2 = kL / kBK;         // 5
constexpr int kOB = kL / kS;           // 8
constexpr int kCols2 = kH / kS;        // 64
constexpr int kLog2 = kHC * kCols2;    // 256
constexpr int kMaxRT = 5;
constexpr int kMaxRows = kMaxRT * kRT; // 320
constexpr int kNQ = 8;
constexpr int kWBox1 = (kL + kNQ) * 128;
constexpr int kWBox2 = kLog2 * 128;
constexpr int kXBox = kRT * 128;
constexpr int kWBytes = kKB1 * kWBox1;
static_assert(kWBytes >= kKB2 * kWBox2, "the W_up tile reuses the W_down slice's buffer");
constexpr int kXBytes = kKB2 * kXBox;
constexpr int kTmemCols = 512;
constexpr int kPBlock = kRT * kOB;     // 512 floats per (row tile, source slice, output block)
// Phase 2 staging (variant bit 2): the 40 source blocks of this CTA's outputs + the row tile's sums of squares,
// copied into the W buffer by bulk TMA. W_up boxes from kWuEarly on do not overlap it and load right after the
// down MMAs; boxes below it load once the staged partials are consumed.
constexpr int kStageBytes = kS * kPBlock * 4;  // 81920
constexpr int kStageSsBytes = kS * kRT * 4;    // 10240
constexpr int kWuEarly = 3;
static_assert(kStageBytes + kStageSsBytes <= kWuEarly * kWBox2, "staging overlaps the early W_up boxes");

constexpr int kCtrP = 0;
constexpr int kCtrT = 8;
constexpr int kCtrExit = 16;
constexpr int kCtrSize = 32;
constexpr int kDbgSlots = 24;
constexpr int kSmemCap = 232448;

// Variant bits.
constexpr int kVarPipe = 1;   // phase 1: the down MMA of a K box issues as soon as every warp wrote it
constexpr int kVarP2T = 2;    // phase 2: partials staged into shared memory by bulk TMA
constexpr int kVarSwapD = 4;  // down MMA swap-AB: M = 128 W rows (3 tiles), N = 64 token rows
constexpr int kVarTanh = 8;   // gate sigmoid fixed to the tanh form at compile time (caller passes FLAG_TANH)
constexpr int kVarPoll = 16;  // counter waits: relaxed loads with a short backoff, then one acquire fence

struct Params {
  const void* block_output;
  const void* residual;
  const float* partials;
  const void* norm_weight;
  const void* next_inject_weight;
  void* output;
  void* normed_output;
  float* next_partials;
  void* mixed;
  float* ws_p;
  float* ws_ss;
  float* ws_q;
  void* ws_t;
  int* ctr;
  long long* dbg;
  int rows;
  int flags;
  float eps;
};

constexpr int kFlagDiscard = 1;
constexpr int kFlagTanh = 2;

struct alignas(1024) Smem {
  alignas(1024) uint8_t w[kWBytes];
  alignas(1024) uint8_t x[kXBytes];
  float wn2[kHC][kCols2];
  float rs[kRT][kHC];
  alignas(16) bf16_t tb[kRT][kOB];
  uint64_t w_full;
  uint64_t d1_full;
  uint64_t d1b_full;
  uint64_t wu_full;
  uint64_t t_full;
  uint64_t d2_full;
  uint64_t d2b_full;
  uint64_t p_full;
  uint64_t x_full[kKB1];
  uint32_t taddr;
};

// ---------------------------------------------------------------------------------------------- PTX
// TMA and tcgen05 wrappers follow kernels/jit/csrc/deepseek_v4/wo_a_fused.cuh (measured on SM100).
SGL_DEVICE uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

SGL_DEVICE void prefetch_tensormap(const void* tmap) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(tmap) : "memory");
}

SGL_DEVICE void tma_2d(uint32_t dst, const CUtensorMap* tmap, int32_t x, int32_t y, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          dst),
      "l"(tmap),
      "r"(x),
      "r"(y),
      "r"(smem_u32(bar))
      : "memory");
}

SGL_DEVICE void prefetch_l2_2d(const CUtensorMap* tmap, int32_t x, int32_t y) {
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(tmap), "r"(x), "r"(y)
               : "memory");
}

SGL_DEVICE void signal_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

SGL_DEVICE int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

SGL_DEVICE void wait_ge(const int* p, int target) {
  while (ld_acquire(p) < target) {
  }
}

// Drop a consumed scratch line from L2 without writing it back to DRAM.
SGL_DEVICE void discard_l2(const void* p) {
  asm volatile("discard.global.L2 [%0], 128;" ::"l"(p) : "memory");
}

SGL_DEVICE void fence_proxy_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
SGL_DEVICE void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

SGL_DEVICE void tc_alloc(uint32_t smem_dst, uint32_t n_cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_dst), "r"(n_cols));
}
SGL_DEVICE void tc_relinquish() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
}
SGL_DEVICE void tc_dealloc(uint32_t taddr, uint32_t n_cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(n_cols));
}
SGL_DEVICE void tc_commit(uint64_t* bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(smem_u32(bar)));
}
SGL_DEVICE void tc_fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
SGL_DEVICE void tc_fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
SGL_DEVICE void tc_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

SGL_DEVICE void tc_ld_x8(uint32_t taddr, uint32_t* d) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7])
               : "r"(taddr));
}

SGL_DEVICE void tc_ld_x16(uint32_t taddr, uint32_t* d) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
        "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
      : "r"(taddr));
}

SGL_DEVICE void tc_ld_x32(uint32_t taddr, uint32_t* d) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%"
      "28,%29,%30,%31}, [%32];"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
        "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
        "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]),
        "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
      : "r"(taddr));
}

// Dense kind::f16 shapes: M in {64, 128}, N in {8..256 step 8}, K = 16.
SGL_DEVICE void tc_mma(uint32_t d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, uint32_t accumulate) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %4, 0;"
      "  tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }" ::"r"(d),
      "l"(desc_a),
      "l"(desc_b),
      "r"(idesc),
      "r"(accumulate));
}

// K-major, 128B-swizzled operand in 8-row groups of 1024 B (what a 64-column TMA box writes): addr>>4 | SBO
// 1024>>4 at bit 32 | version 1 at bit 46 | layout 2 (128B) at bit 61. A K step of 16 adds 32 B.
SGL_DEVICE uint64_t smem_desc(uint32_t addr) {
  auto enc = [](uint32_t v) -> uint64_t { return uint64_t((v & 0x3FFFFu) >> 4); };
  return enc(addr) | (enc(1024u) << 32) | (uint64_t(1) << 46) | (uint64_t(2) << 61);
}

// kind::f16 instruction descriptor: F32 accumulator, BF16 A and B, both K-major.
constexpr uint32_t idesc_bf16(uint32_t M, uint32_t N) {
  return (1u << 4) | (1u << 7) | (1u << 10) | (((N >> 3) & 0x3Fu) << 17) | (((M >> 4) & 0x1Fu) << 24);
}

SGL_DEVICE long long global_ns() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

SGL_DEVICE void trace(const Params& p, int slot) {
  if (p.dbg != nullptr) p.dbg[static_cast<int64_t>(blockIdx.x) * kDbgSlots + slot] = global_ns();
}

// Triton's tl.sigmoid on fp32 as the up/gate kernel's PTX has it: ex2.approx(x * -log2 e), add, div.full.
SGL_DEVICE float sigmoid_triton(float x) {
  float e, r;
  const float xm = __fmul_rn(x, -1.44269502162933349609375f);
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(xm));
  const float d = __fadd_rn(1.0f, e);
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(1.0f), "f"(d));
  return r;
}

SGL_DEVICE float sigmoid_tanh(float x) {
  float th;
  asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(0.5f * x));
  return __fmaf_rn(0.5f, th, 0.5f);
}

SGL_DEVICE float round_bf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

using Vec8 = device::AlignedVector<packed_t<bf16_t>, 4>;  // 8 bf16, 16 bytes

// ---------------------------------------------------------------------------------------------- v4 PTX
SGL_DEVICE void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(smem_u32(bar))
               : "memory");
}

SGL_DEVICE void tma_3d(uint32_t dst, const CUtensorMap* tmap, int32_t x, int32_t y, int32_t z, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];" ::"r"(
          dst),
      "l"(tmap), "r"(x), "r"(y), "r"(z), "r"(smem_u32(bar))
      : "memory");
}

SGL_DEVICE void wait_ge_relaxed(const int* p, int target) {
  while (true) {
    int v;
    asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    if (v >= target) break;
    __nanosleep(32);
  }
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

SGL_DEVICE bool mbar_test(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
      : "=r"(ok)
      : "r"(smem_u32(bar)), "r"(parity)
      : "memory");
  return ok != 0;
}

SGL_DEVICE void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}

SGL_DEVICE void st_f4(float* p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  *reinterpret_cast<float4*>(p) = make_float4(__uint_as_float(a), __uint_as_float(b), __uint_as_float(c), __uint_as_float(d));
}

// ---------------------------------------------------------------------------------------------- kernel
// hc_boundary_ks's arithmetic and fixed reduction orders (every output is hc_boundary_ks's bits); kVar picks the
// schedule changes (kVarPipe / kVarP2T / kVarSwapD).
template <bool kUsePDL, bool kNextGate, bool kWriteNormed, int kVar>
__global__ __launch_bounds__(kThreads, 1) void hc_boundary_ks4_kernel(
    const __grid_constant__ CUtensorMap wd_map,
    const __grid_constant__ CUtensorMap wu_map,
    const __grid_constant__ CUtensorMap t_map,
    const __grid_constant__ CUtensorMap inj_map,
    const __grid_constant__ CUtensorMap ws_map,
    const Params __grid_constant__ p) {
  using namespace device;
  using Float2 = packed_t<bf16_t>;
  constexpr bool kPipe = (kVar & kVarPipe) != 0;
  constexpr bool kP2T = (kVar & kVarP2T) != 0;
  constexpr bool kSwapD = (kVar & kVarSwapD) != 0;
  constexpr bool kTanhT = (kVar & kVarTanh) != 0;
  constexpr bool kPoll = (kVar & kVarPoll) != 0;
  auto wait_ctr = [&](const int* c, int target) {
    if constexpr (kPoll) {
      wait_ge_relaxed(c, target);
    } else {
      wait_ge(c, target);
    }
  };
  extern __shared__ __align__(1024) uint8_t hcks_smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(hcks_smem_raw + ((1024u - (smem_u32(hcks_smem_raw) & 1023u)) & 1023u));

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int G = gridDim.x;
  const int cta = blockIdx.x;
  const int rt = cta / kS;
  const int s = cta % kS;
  const int branch = s / kSPG;
  const int k0 = s * kKS;
  const int kh0 = k0 - branch * kH;
  const int R = p.rows;
  const int row0 = rt * kRT;
  constexpr uint32_t kW1Bytes = kKB1 * (kNextGate ? kWBox1 : kL * 128);

  if (tid == 0) trace(p, 0);
  if (warp == 0) {
    tc_alloc(smem_u32(&sm.taddr), kTmemCols);
    tc_relinquish();
  } else if (warp == 1 && lane == 0) {
    device::ptx::mbar_init(&sm.w_full, 1);
    device::ptx::mbar_init(&sm.d1_full, 1);
    device::ptx::mbar_init(&sm.d1b_full, 1);
    device::ptx::mbar_init(&sm.wu_full, 1);
    device::ptx::mbar_init(&sm.t_full, 1);
    device::ptx::mbar_init(&sm.d2_full, 1);
    device::ptx::mbar_init(&sm.d2b_full, 1);
    device::ptx::mbar_init(&sm.p_full, 1);
#pragma unroll
    for (int i = 0; i < kKB1; ++i) device::ptx::mbar_init(&sm.x_full[i], kThreads / 32);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    prefetch_tensormap(&wd_map);
    prefetch_tensormap(&wu_map);
    prefetch_tensormap(&t_map);
    if constexpr (kNextGate) prefetch_tensormap(&inj_map);
    if constexpr (kP2T) prefetch_tensormap(&ws_map);
    device::ptx::mbar_arrive_expect_tx(&sm.w_full, kW1Bytes);
    for (int kb = 0; kb < kKB1; ++kb) {
      tma_2d(smem_u32(sm.w + kb * kWBox1), &wd_map, k0 + kb * kBK, 0, &sm.w_full);
      tma_2d(smem_u32(sm.w + kb * kWBox1 + kL * 64), &wd_map, k0 + kb * kBK, kL / 2, &sm.w_full);
      if constexpr (kNextGate) tma_2d(smem_u32(sm.w + kb * kWBox1 + kL * 128), &inj_map, k0 + kb * kBK, 0, &sm.w_full);
    }
    for (int kb = 0; kb < kKB2; ++kb) prefetch_l2_2d(&wu_map, kb * kBK, s * kLog2);
  }
  const bf16_t* nw = static_cast<const bf16_t*>(p.norm_weight);
  if (tid < kHC * kCols2) {
    const int g = tid / kCols2, c = tid % kCols2;
    sm.wn2[g][c] = 1.0f + __bfloat162float(nw[g * kH + s * kCols2 + c]);
  }
  const int prow = tid >> 3;
  const int cg = tid & 7;
  Vec8 w_vec[kKB1];
  {
    const auto wp = reinterpret_cast<const Vec8*>(nw + k0);
#pragma unroll
    for (int i = 0; i < kKB1; ++i) w_vec[i] = wp[cg + 8 * i];
  }
  __syncthreads();
  const uint32_t taddr = sm.taddr;
  device::PDLWaitPrimary<kUsePDL>();
  if (tid == 0) trace(p, 1);

  // Down MMAs of K box kb (thread 0 of warp 0). Per accumulator the K order is hc_boundary_ks's (kb, k ascending).
  auto issue_box = [&](int kb, bool split) {
    const uint64_t dx = smem_desc(smem_u32(sm.x + kb * kXBox));
    if constexpr (kSwapD) {
      constexpr uint32_t idesc = idesc_bf16(128, kRT);
      if (split) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox1 + t * 128 * 128));
#pragma unroll
          for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr + t * kRT, dw + 2 * k, dx + 2 * k, idesc, (kb | k) != 0);
        }
        if (kb == kKB1 - 1) tc_commit(&sm.d1_full);
      }
      {
        const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox1 + 2 * 128 * 128));
#pragma unroll
        for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr + 2 * kRT, dw + 2 * k, dx + 2 * k, idesc, (kb | k) != 0);
      }
      if (kb == kKB1 - 1) tc_commit(&sm.d1b_full);
    } else {
      constexpr uint32_t idesc_a = idesc_bf16(kRT, 256);
      constexpr uint32_t idesc_b = idesc_bf16(kRT, kL - 256 + (kNextGate ? kNQ : 0));
      if (split) {
        const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox1));
#pragma unroll
        for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr, dx + 2 * k, dw + 2 * k, idesc_a, (kb | k) != 0);
        if (kb == kKB1 - 1) tc_commit(&sm.d1_full);
      }
      const uint64_t dw2 = smem_desc(smem_u32(sm.w + kb * kWBox1 + 256 * 128));
#pragma unroll
      for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr + 256, dx + 2 * k, dw2 + 2 * k, idesc_b, (kb | k) != 0);
      if (kb == kKB1 - 1) tc_commit(&sm.d1b_full);
    }
  };
  // The first-accumulator-group-only half of issue_box (non-pipelined order: all of [0,256) first).
  auto issue_box_a = [&](int kb) {
    const uint64_t dx = smem_desc(smem_u32(sm.x + kb * kXBox));
    if constexpr (kSwapD) {
      constexpr uint32_t idesc = idesc_bf16(128, kRT);
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox1 + t * 128 * 128));
#pragma unroll
        for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr + t * kRT, dw + 2 * k, dx + 2 * k, idesc, (kb | k) != 0);
      }
    } else {
      constexpr uint32_t idesc_a = idesc_bf16(kRT, 256);
      const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox1));
#pragma unroll
      for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr, dx + 2 * k, dw + 2 * k, idesc_a, (kb | k) != 0);
    }
  };

  // ---- phase 1: combine, sums of squares, down operand
  {
    constexpr int64_t kHcCount = kHC;
    const int m = row0 + prow;
    const bool valid = m < R;
    Vec8 r_vec[kKB1], y_vec[kKB1];
    float a = 0.0f;
    if (valid) {
      const auto rp =
          reinterpret_cast<const Vec8*>(static_cast<const bf16_t*>(p.residual) + static_cast<int64_t>(m) * kW + k0);
      const auto yp = reinterpret_cast<const Vec8*>(static_cast<const bf16_t*>(p.block_output) +
                                                    static_cast<int64_t>(m) * kH + kh0);
#pragma unroll
      for (int i = 0; i < kKB1; ++i) {
        r_vec[i] = rp[cg + 8 * i];
        y_vec[i] = yp[cg + 8 * i];
      }
      const float total = p.partials[static_cast<int64_t>(m) * kHcCount + branch];
      a = 2.0f / (1.0f + math::exp(-total / kHcCount));
    }
    float ss = 0.0f;
    const auto out_ptr =
        reinterpret_cast<Vec8*>(static_cast<bf16_t*>(p.output) + static_cast<int64_t>(m) * kW + k0);
    int issued = 0;
    bool w_ok = false;
    Vec8 outs[kKB1];
#pragma unroll
    for (int i = 0; i < kKB1; ++i) {
      Vec8 xw_vec;
      if (valid) {
        Vec8& out_vec = outs[i];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const auto [rx, ry] = cast<fp32x2_t>(r_vec[i][e]);
          const auto [yx, yy] = cast<fp32x2_t>(y_vec[i][e]);
          out_vec[e] = cast<Float2>(fp32x2_t{rx + a * yx, ry + a * yy});
        }
        // Pipelined: the combined streams are stored after the K boxes, so no per-box proxy fence waits on them.
        if constexpr (!kPipe) out_ptr[cg + 8 * i] = out_vec;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const auto [x0, x1] = cast<fp32x2_t>(out_vec[e]);
          const auto [w0, w1] = cast<fp32x2_t>(w_vec[i][e]);
          ss = __fmaf_rn(x0, x0, ss);
          ss = __fmaf_rn(x1, x1, ss);
          xw_vec[e] = cast<Float2>(fp32x2_t{__fmul_rn(x0, 1.0f + w0), __fmul_rn(x1, 1.0f + w1)});
        }
      } else {
#pragma unroll
        for (int e = 0; e < 4; ++e) xw_vec[e] = cast<Float2>(fp32x2_t{0.0f, 0.0f});
      }
      *reinterpret_cast<Vec8*>(sm.x + i * kXBox + prow * 128 + ((cg ^ (prow & 7)) << 4)) = xw_vec;
      if constexpr (kPipe) {
        fence_proxy_async_shared();
        __syncwarp();
        if (lane == 0) mbar_arrive1(&sm.x_full[i]);
        if (warp == 0) {
          if (lane == 0) {
            if (!w_ok) w_ok = mbar_test(&sm.w_full, 0);
            while (w_ok && issued <= i && mbar_test(&sm.x_full[issued], 0)) {
              if (issued == 0) trace(p, 3);
              tc_fence_after();
              issue_box(issued, true);
              ++issued;
            }
          }
          __syncwarp();
        }
      }
    }
    if constexpr (kPipe) {
      if (warp == 0 && lane == 0) {
        device::ptx::mbar_wait_parity(&sm.w_full, 0);
        while (issued < kKB1) {
          device::ptx::mbar_wait_parity(&sm.x_full[issued], 0);
          if (issued == 0) trace(p, 3);
          tc_fence_after();
          issue_box(issued, true);
          ++issued;
        }
      }
      __syncwarp();
      if (valid) {
#pragma unroll
        for (int i = 0; i < kKB1; ++i) out_ptr[cg + 8 * i] = outs[i];
      }
    }
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (cg == 0) p.ws_ss[(static_cast<int64_t>(rt) * kS + s) * kRT + prow] = ss;
  }
  if constexpr (!kPipe) fence_proxy_async_shared();
  __syncthreads();
  if (tid == 0) trace(p, 2);

  if (warp == 0) {
    if constexpr (!kPipe) {
      if (lane == 0) {
        device::ptx::mbar_wait_parity(&sm.w_full, 0);
        trace(p, 3);
        tc_fence_after();
        // hc_boundary_ks's issue order: the first accumulator group over every K box, then the rest.
#pragma unroll
        for (int kb = 0; kb < kKB1; ++kb) issue_box_a(kb);
        tc_commit(&sm.d1_full);
#pragma unroll
        for (int kb = 0; kb < kKB1; ++kb) issue_box(kb, false);
      }
    }
    __syncwarp();
  } else if (warp == 1) {
    if (lane == 0) {
      device::ptx::mbar_wait_parity(&sm.d1b_full, 0);
      device::ptx::mbar_arrive_expect_tx(&sm.wu_full, kKB2 * kWBox2);
      for (int kb = kP2T ? kWuEarly : 0; kb < kKB2; ++kb) {
        tma_2d(smem_u32(sm.w + kb * kWBox2), &wu_map, kb * kBK, s * kLog2, &sm.wu_full);
      }
    }
    __syncwarp();
  }

  // ---- drain 1
  if constexpr (kSwapD) {
    // TMEM tile t (columns [64 t, 64 t + 64)), lane = W row 128 t + lane: output o, columns = the tile's 64 rows.
    // Work unit = (tile, 16-row quarter) of one 32-lane band; bands 0-1 hold 3 tiles (12 units), bands 2-3 two.
    const int band = warp & 3;
    const int slot = warp >> 2;
    const uint32_t tl = taddr + ((band * 32) << 16);
    const int per = band < 2 ? 3 : 2;
    float* pbase = p.ws_p + (static_cast<int64_t>(rt) * kS + s) * kS * kPBlock;
    uint32_t v[3][16];
    int units[3];
#pragma unroll
    for (int u = 0; u < 3; ++u) units[u] = slot * per + u;
    // tile 0/1 units first (d1), then tile 2 (d1b)
    device::ptx::mbar_wait_parity(&sm.d1_full, 0);
    if (tid == 128) trace(p, 4);
    if (band < 2 && slot >= 2) device::ptx::mbar_wait_parity(&sm.d1b_full, 0);
    tc_fence_after();
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      if (u < per) {
        const int unit = units[u];
        tc_ld_x16(tl + (unit >> 2) * kRT + (unit & 3) * 16, v[u]);
      }
    }
    uint32_t qv[16];
    if (kNextGate && band == 2) {
      device::ptx::mbar_wait_parity(&sm.d1b_full, 0);
      tc_fence_after();
      tc_ld_x16(tl + 2 * kRT + slot * 16, qv);
    }
    tc_wait_ld();
    if (tid == 128) trace(p, 5);
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      if (u < per) {
        const int unit = units[u];
        const int o = (unit >> 2) * 128 + band * 32 + lane;
        float* dst = pbase + o * kRT + (unit & 3) * 16;
#pragma unroll
        for (int q = 0; q < 4; ++q) st_f4(dst + 4 * q, v[u][4 * q], v[u][4 * q + 1], v[u][4 * q + 2], v[u][4 * q + 3]);
      }
    }
    if (kNextGate && band == 2 && lane < kHC) {
      float* dst = p.ws_q + ((static_cast<int64_t>(rt) * kS + s) * kHC + lane) * kRT + slot * 16;
#pragma unroll
      for (int q = 0; q < 4; ++q) st_f4(dst + 4 * q, qv[4 * q], qv[4 * q + 1], qv[4 * q + 2], qv[4 * q + 3]);
    }
    tc_fence_before();
  } else {
    const int band = warp & 3;
    const int quarter = warp >> 2;
    const int row = band * 16 + lane;
    device::ptx::mbar_wait_parity(quarter == 3 ? &sm.d1b_full : &sm.d1_full, 0);
    if (tid == 128) trace(p, 4);
    tc_fence_after();
    const uint32_t tb = taddr + ((band * 32) << 16);
    uint32_t v[80];
    tc_ld_x32(tb + quarter * 80, v);
    tc_ld_x32(tb + quarter * 80 + 32, v + 32);
    tc_ld_x16(tb + quarter * 80 + 64, v + 64);
    uint32_t qv[8];
    if (kNextGate && quarter == 3) tc_ld_x8(tb + kL, qv);
    tc_wait_ld();
    if (tid == 128) trace(p, 5);
    {
      const int hi = lane >> 4;
      const int srow = band * 16 + (lane & 15);
      float* dst = p.ws_p + ((static_cast<int64_t>(rt) * kS + s) * kS + quarter * 10) * kPBlock + hi * 4 * kRT + srow;
      const bool st_ok = row0 + srow < R;
#pragma unroll
      for (int b = 0; b < 10; ++b) {
#pragma unroll
        for (int o = 0; o < 4; ++o) {
          const uint32_t up = __shfl_sync(0xffffffffu, v[8 * b + 4 + o], lane & 15);
          if (st_ok) dst[b * kPBlock + o * kRT] = __uint_as_float(hi ? up : v[8 * b + o]);
        }
      }
    }
    if (lane < 16 && row0 + row < R) {
      if (kNextGate && quarter == 3) {
        *reinterpret_cast<float4*>(p.ws_q + ((static_cast<int64_t>(rt) * kS + s) * kRT + row) * kHC) =
            make_float4(__uint_as_float(qv[0]), __uint_as_float(qv[1]), __uint_as_float(qv[2]),
                        __uint_as_float(qv[3]));
      }
    }
    tc_fence_before();
  }
  // Partials and sums of squares are read by bulk TMA (async proxy) in other CTAs.
  if constexpr (kP2T) fence_proxy_async_global();
  __syncthreads();
  if (tid == 0) {
    trace(p, 6);
    signal_add(&p.ctr[kCtrP + rt], 1);
    trace(p, 13);
  }

  // ---- phase 2
  if (tid == 0) {
    wait_ctr(&p.ctr[kCtrP + rt], kS);
    if constexpr (kP2T) {
      fence_proxy_async_global();
      device::ptx::mbar_arrive_expect_tx(&sm.p_full, kStageBytes + kStageSsBytes);
      // [half][source j][256 floats]: the 40 source blocks of output block s, two 3D boxes (256, 1, 40).
      tma_3d(smem_u32(sm.w), &ws_map, 0, s, rt * kS, &sm.p_full);
      tma_3d(smem_u32(sm.w + kStageBytes / 2), &ws_map, kPBlock / 2, s, rt * kS, &sm.p_full);
      bulk_g2s(smem_u32(sm.w + kStageBytes), p.ws_ss + static_cast<int64_t>(rt) * kS * kRT, kStageSsBytes, &sm.p_full);
    }
  }
  __syncthreads();
  (void)ld_acquire(&p.ctr[kCtrP + rt]);
  if (tid == 0) trace(p, 7);
  {
    const int row = tid & (kRT - 1);
    const int o8 = tid / kRT;
    float pv[kS];
    float sv[kSPG];
    if constexpr (kP2T) {
      device::ptx::mbar_wait_parity(&sm.p_full, 0);
      const float* stage = reinterpret_cast<const float*>(sm.w);
#pragma unroll
      for (int j = 0; j < kS; ++j) pv[j] = stage[(o8 >> 2) * (kS * kPBlock / 2) + j * (kPBlock / 2) + (o8 & 3) * kRT + row];
      if (o8 < kHC) {
#pragma unroll
        for (int j = 0; j < kSPG; ++j) sv[j] = stage[kS * kPBlock + (o8 * kSPG + j) * kRT + row];
      }
    } else {
      const float* src = p.ws_p + ((static_cast<int64_t>(rt) * kS) * kS + s) * kPBlock + o8 * kRT + row;
      constexpr int64_t kSrcStride = static_cast<int64_t>(kS) * kPBlock;
#pragma unroll
      for (int j = 0; j < kS; ++j) pv[j] = __ldcg(src + j * kSrcStride);
      if (o8 < kHC) {
        const float* ssrc = p.ws_ss + (static_cast<int64_t>(rt) * kS + o8 * kSPG) * kRT + row;
#pragma unroll
        for (int j = 0; j < kSPG; ++j) sv[j] = __ldcg(ssrc + j * kRT);
      }
    }
    if (o8 < kHC) {
      float tot_ss = sv[0];
#pragma unroll
      for (int j = 1; j < kSPG; ++j) tot_ss += sv[j];
      constexpr int64_t kHiddenSize = kH;
      sm.rs[row][o8] = math::rsqrt(tot_ss / kHiddenSize + p.eps);
    }
    // The staged partials are consumed (in registers) before the W_up boxes below kWuEarly land over them.
    if constexpr (kP2T) fence_proxy_async_shared();
    __syncthreads();
    if constexpr (kP2T) {
      if (warp == 1 && lane == 0) {
        for (int kb = 0; kb < kWuEarly; ++kb) {
          tma_2d(smem_u32(sm.w + kb * kWBox2), &wu_map, kb * kBK, s * kLog2, &sm.wu_full);
        }
      }
    }
    float tot = 0.0f;
#pragma unroll
    for (int g = 0; g < kHC; ++g) {
      float gs = pv[g * kSPG];
#pragma unroll
      for (int j = 1; j < kSPG; ++j) gs = __fadd_rn(gs, pv[g * kSPG + j]);
      tot = __fmaf_rn(sm.rs[row][g], gs, tot);
    }
    const float v = __fmul_rn(tot, 0.25f);
    const float sig = __frcp_rn(__fadd_rn(expf(-v), 1.0f));
    sm.tb[row][o8] = __float2bfloat16_rn(__fmul_rn(v, sig));
  }
  __syncthreads();
  if (tid < kRT && row0 + tid < R) {
    *reinterpret_cast<uint4*>(static_cast<bf16_t*>(p.ws_t) + static_cast<int64_t>(row0 + tid) * kL + s * kOB) =
        *reinterpret_cast<const uint4*>(&sm.tb[tid][0]);
  }
  fence_proxy_async_global();
  __syncthreads();
  if (tid == 0) {
    trace(p, 8);
    signal_add(&p.ctr[kCtrT + rt], 1);
    trace(p, 15);
  }
  if constexpr (kNextGate) {
    constexpr int kQPerCta = (kRT * kHC + kS - 1) / kS;
    const int pi = s * kQPerCta + tid;
    if (tid < kQPerCta && pi < kRT * kHC) {
      const int row = pi >> 2;
      const int g2 = pi & 3;
      const int m = row0 + row;
      const float* src = p.ws_q + (static_cast<int64_t>(rt) * kS) * kRT * kHC + (kSwapD ? g2 * kRT + row : row * kHC + g2);
      float qv[kS];
#pragma unroll
      for (int j = 0; j < kS; ++j) qv[j] = __ldcg(src + static_cast<int64_t>(j) * kRT * kHC);
      float tot = 0.0f;
#pragma unroll
      for (int g = 0; g < kHC; ++g) {
        float gs = qv[g * kSPG];
#pragma unroll
        for (int j = 1; j < kSPG; ++j) gs = __fadd_rn(gs, qv[g * kSPG + j]);
        tot = __fmaf_rn(sm.rs[row][g], gs, tot);
      }
      if (m < R) p.next_partials[static_cast<int64_t>(m) * kHC + g2] = tot;
    }
  }
  if (p.flags & kFlagDiscard) {
    const int line = ((tid / kRT) * kRT + (warp & 1) * 32);
    for (int j = lane; j < kS; j += 32) {
      discard_l2(p.ws_p + ((static_cast<int64_t>(rt) * kS + j) * kS + s) * kPBlock + line);
    }
  }
  if (tid == 64) trace(p, 14);
  device::PDLTriggerSecondary<kUsePDL>();

  // ---- phase 3: mix up and gated mean (hc_boundary_ks's)
  if (warp == 2 && lane == 0) {
    wait_ctr(&p.ctr[kCtrT + rt], kS);
    trace(p, 9);
    fence_proxy_async_global();
    device::ptx::mbar_arrive_expect_tx(&sm.t_full, kXBytes);
    for (int kb = 0; kb < kKB2; ++kb) {
      tma_2d(smem_u32(sm.x + kb * kXBox), &t_map, kb * kBK, row0, &sm.t_full);
    }
  } else if (warp == 0 && lane == 0) {
    device::ptx::mbar_wait_parity(&sm.wu_full, 0);
    device::ptx::mbar_wait_parity(&sm.t_full, 0);
    trace(p, 10);
    tc_fence_after();
    constexpr uint32_t idesc = idesc_bf16(kRT, kLog2 / 2);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int kb = 0; kb < kKB2; ++kb) {
        const uint64_t dt = smem_desc(smem_u32(sm.x + kb * kXBox));
        const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox2 + half * (kLog2 / 2) * 128));
#pragma unroll
        for (int k = 0; k < kBK / 16; ++k) {
          tc_mma(taddr + half * (kLog2 / 2), dt + 2 * k, dw + 2 * k, idesc, (kb | k) != 0);
        }
      }
      tc_commit(half == 0 ? &sm.d2_full : &sm.d2b_full);
    }
  }
  __syncwarp();
  {
    const int band = warp & 3;
    const int quarter = warp >> 2;
    const int row = band * 16 + lane;
    const int m = row0 + row;
    const bool live = lane < 16 && m < R;
    const int jc0 = s * kCols2 + quarter * 16;
    const bf16_t* comb = static_cast<const bf16_t*>(p.output);
    uint4 xn[kHC][2];
    if (live) {
#pragma unroll
      for (int g = 0; g < kHC; ++g) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          xn[g][u] = __ldcg(reinterpret_cast<const uint4*>(comb + static_cast<int64_t>(m) * kW + g * kH + jc0 + 8 * u));
        }
      }
#pragma unroll
      for (int g = 0; g < kHC; ++g) {
        const float nf = sm.rs[row][g];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          bf16_t* xb = reinterpret_cast<bf16_t*>(&xn[g][u]);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float ix = __bfloat162float(xb[e]);
            xb[e] = __float2bfloat16_rn(ix * nf * sm.wn2[g][quarter * 16 + 8 * u + e]);
          }
          if constexpr (kWriteNormed) {
            *reinterpret_cast<uint4*>(static_cast<bf16_t*>(p.normed_output) + static_cast<int64_t>(m) * kW + g * kH +
                                      jc0 + 8 * u) = xn[g][u];
          }
        }
      }
    }
    const bool use_tanh = (p.flags & kFlagTanh) != 0;
    if (tid == 128) trace(p, 19);
    device::ptx::mbar_wait_parity(quarter < 2 ? &sm.d2_full : &sm.d2b_full, 0);
    tc_fence_after();
    if (tid == 128) trace(p, 11);
    if (tid == 384) trace(p, 16);
    bf16_t* out = static_cast<bf16_t*>(p.mixed) + static_cast<int64_t>(m) * kH + jc0;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      uint32_t v[32];
      tc_ld_x32(taddr + ((band * 32) << 16) + quarter * 64 + 32 * u, v);
      tc_wait_ld();
      if (live) {
        uint4 o;
        bf16_t* ob = reinterpret_cast<bf16_t*>(&o);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float sg[kHC], x[kHC];
#pragma unroll
          for (int g = 0; g < kHC; ++g) {
            const float logit = round_bf16(__uint_as_float(v[4 * e + g]));
            if constexpr (kTanhT) {
              sg[g] = sigmoid_tanh(logit);
            } else {
              sg[g] = use_tanh ? sigmoid_tanh(logit) : sigmoid_triton(logit);
            }
            x[g] = __bfloat162float(reinterpret_cast<const bf16_t*>(&xn[g][u])[e]);
          }
          float total = __fadd_rn(__fmul_rn(sg[0], x[0]), __fmul_rn(sg[1], x[1]));
          total = __fmaf_rn(sg[2], x[2], total);
          total = __fmaf_rn(sg[3], x[3], total);
          ob[e] = __float2bfloat16_rn(__fmul_rn(total, 0.25f));
        }
        *reinterpret_cast<uint4*>(out + 8 * u) = o;
      }
    }
    if (tid == 128) trace(p, 17);
    if (tid == 384) trace(p, 18);
    tc_fence_before();
  }

  __syncthreads();
  if (tid == 0) trace(p, 12);
  if (warp == 0) {
    tc_fence_after();
    tc_dealloc(taddr, kTmemCols);
  }

  if (tid == 0) {
    __threadfence();
    const int done = atomicAdd(&p.ctr[kCtrExit], 1);
    if (done == G - 1) {
      __threadfence();
      const int n_rt = (R + kRT - 1) / kRT;
      for (int i = 0; i < n_rt; ++i) {
        p.ctr[kCtrP + i] = 0;
        p.ctr[kCtrT + i] = 0;
      }
      p.ctr[kCtrExit] = 0;
      __threadfence();
    }
    trace(p, 20);
  }
}

inline CUtensorMap make_map(const void* base, uint64_t cols, uint64_t rows, uint64_t row_stride_bytes,
                            uint32_t box_cols, uint32_t box_rows) {
  CUtensorMap map{};
  uint64_t dim[2] = {cols, rows};
  uint64_t stride[1] = {row_stride_bytes};
  uint32_t box[2] = {box_cols, box_rows};
  uint32_t elem_stride[2] = {1, 1};
  const CUresult res = cuTensorMapEncodeTiled(
      &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dim, stride, box, elem_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(res == CUDA_SUCCESS, "hc_boundary_ks4: cuTensorMapEncodeTiled failed");
  return map;
}

}  // namespace hcks4

template <bool kUsePDL, bool kNextGate, bool kWriteNormed, int kVar>
struct HcBoundaryKs4Kernel {
  static constexpr auto kernel = hcks4::hc_boundary_ks4_kernel<kUsePDL, kNextGate, kWriteNormed, kVar>;
  static constexpr int kSmem = sizeof(hcks4::Smem) + 1024;
  static_assert(kSmem <= hcks4::kSmemCap, "shared memory");

  static int resident_ctas() {
    static int cached = 0;
    if (cached == 0) {
      host::RuntimeCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) == cudaSuccess,
                         "hc_boundary_ks4: smem attribute");
      int per_sm = 0;
      host::RuntimeCheck(
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, hcks4::kThreads, kSmem) == cudaSuccess,
          "hc_boundary_ks4: occupancy");
      int dev = 0, sms = 0;
      host::RuntimeCheck(cudaGetDevice(&dev) == cudaSuccess, "hc_boundary_ks4: device");
      host::RuntimeCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess,
                         "hc_boundary_ks4: SM count");
      cached = per_sm * sms;
    }
    return cached;
  }

  static int64_t capacity(const tvm::ffi::TensorView probe) {
    (void)probe;
    return static_cast<int64_t>(resident_ctas());
  }

  static void
  run(const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView partials,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView next_inject_weight,
      const tvm::ffi::TensorView w_down,
      const tvm::ffi::TensorView w_up,
      const tvm::ffi::TensorView output,
      const tvm::ffi::TensorView normed_output,
      const tvm::ffi::TensorView next_partials,
      const tvm::ffi::TensorView mixed,
      const tvm::ffi::TensorView ws_p,
      const tvm::ffi::TensorView ws_ss,
      const tvm::ffi::TensorView ws_q,
      const tvm::ffi::TensorView ws_t,
      const tvm::ffi::TensorView ctr,
      const tvm::ffi::TensorView dbg,
      int64_t use_dbg,
      int64_t flags,
      double eps) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, hcks4::kH}).with_dtype<bf16_t>().with_device(device).verify(block_output).verify(mixed);
    TensorMatcher({M, hcks4::kW}).with_dtype<bf16_t>().with_device(device).verify(residual).verify(output);
    if constexpr (kWriteNormed) {
      TensorMatcher({M, hcks4::kW}).with_dtype<bf16_t>().with_device(device).verify(normed_output);
    }
    TensorMatcher({M, hcks4::kHC}).with_dtype<fp32_t>().with_device(device).verify(partials);
    TensorMatcher({hcks4::kW}).with_dtype<bf16_t>().with_device(device).verify(norm_weight);
    if constexpr (kNextGate) {
      TensorMatcher({hcks4::kHC, hcks4::kW}).with_dtype<bf16_t>().with_device(device).verify(next_inject_weight);
      TensorMatcher({M, hcks4::kHC}).with_dtype<fp32_t>().with_device(device).verify(next_partials);
    }
    TensorMatcher({hcks4::kL, hcks4::kW}).with_dtype<bf16_t>().with_device(device).verify(w_down);
    auto LDU = SymbolicSize{"ldu"};
    TensorMatcher({hcks4::kW, LDU}).with_dtype<bf16_t>().with_device(device).verify(w_up);
    TensorMatcher({hcks4::kMaxRT * hcks4::kS * hcks4::kS * hcks4::kPBlock}).with_dtype<fp32_t>().with_device(device).verify(
        ws_p);
    TensorMatcher({hcks4::kMaxRT * hcks4::kS * hcks4::kRT}).with_dtype<fp32_t>().with_device(device).verify(ws_ss);
    TensorMatcher({hcks4::kMaxRT * hcks4::kS * hcks4::kRT * hcks4::kHC}).with_dtype<fp32_t>().with_device(device).verify(
        ws_q);
    TensorMatcher({hcks4::kMaxRows, hcks4::kL}).with_dtype<bf16_t>().with_device(device).verify(ws_t);
    TensorMatcher({hcks4::kCtrSize}).with_dtype<int32_t>().with_device(device).verify(ctr);
    const auto rows = static_cast<int64_t>(M.unwrap());
    const auto ldu = static_cast<int64_t>(LDU.unwrap());
    RuntimeCheck(rows >= 1 && rows <= hcks4::kMaxRows, "hc_boundary_ks4 serves 1..320 rows");
    RuntimeCheck(ldu >= hcks4::kL && ldu % 8 == 0, "w_up must hold >= 320 columns, 16-byte rows");
    const int64_t n_rt = (rows + hcks4::kRT - 1) / hcks4::kRT;
    const int64_t grid = n_rt * hcks4::kS;
    if (use_dbg) {
      auto DN = SymbolicSize{"dbg_numel"};
      TensorMatcher({DN}).with_dtype<int64_t>().with_device(device).verify(dbg);
      RuntimeCheck(static_cast<int64_t>(DN.unwrap()) >= grid * hcks4::kDbgSlots, "trace buffer too small");
    }
    RuntimeCheck(grid <= resident_ctas(), "hc_boundary_ks4: the grid would not be resident at once");
    const auto dev = device.unwrap();

    const auto wd_map = hcks4::make_map(w_down.data_ptr(), hcks4::kW, hcks4::kL, hcks4::kW * 2, hcks4::kBK, hcks4::kL / 2);
    const auto wu_map = hcks4::make_map(w_up.data_ptr(), ldu, hcks4::kW, ldu * 2, hcks4::kBK, hcks4::kLog2);
    const auto t_map = hcks4::make_map(ws_t.data_ptr(), hcks4::kL, rows, hcks4::kL * 2, hcks4::kBK, hcks4::kRT);
    const auto inj_map = hcks4::make_map(kNextGate ? next_inject_weight.data_ptr() : w_down.data_ptr(), hcks4::kW,
                                         hcks4::kHC, hcks4::kW * 2, hcks4::kBK, hcks4::kNQ);
    CUtensorMap ws_map{};
    {
      uint64_t dim[3] = {hcks4::kPBlock, hcks4::kS, hcks4::kMaxRT * hcks4::kS};
      uint64_t stride[2] = {hcks4::kPBlock * 4, uint64_t(hcks4::kS) * hcks4::kPBlock * 4};
      uint32_t box[3] = {hcks4::kPBlock / 2, 1, hcks4::kS};
      uint32_t es[3] = {1, 1, 1};
      const CUresult r3 = cuTensorMapEncodeTiled(&ws_map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 3, ws_p.data_ptr(), dim, stride,
                                                 box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                                 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      RuntimeCheck(r3 == CUDA_SUCCESS, "hc_boundary_ks4: ws_p tensor map");
    }
    const auto params = hcks4::Params{
        .block_output = block_output.data_ptr(),
        .residual = residual.data_ptr(),
        .partials = static_cast<const float*>(partials.data_ptr()),
        .norm_weight = norm_weight.data_ptr(),
        .next_inject_weight = kNextGate ? next_inject_weight.data_ptr() : nullptr,
        .output = output.data_ptr(),
        .normed_output = kWriteNormed ? normed_output.data_ptr() : nullptr,
        .next_partials = kNextGate ? static_cast<float*>(next_partials.data_ptr()) : nullptr,
        .mixed = mixed.data_ptr(),
        .ws_p = static_cast<float*>(ws_p.data_ptr()),
        .ws_ss = static_cast<float*>(ws_ss.data_ptr()),
        .ws_q = static_cast<float*>(ws_q.data_ptr()),
        .ws_t = ws_t.data_ptr(),
        .ctr = static_cast<int*>(ctr.data_ptr()),
        .dbg = use_dbg ? static_cast<long long*>(dbg.data_ptr()) : nullptr,
        .rows = static_cast<int>(rows),
        .flags = static_cast<int>(flags),
        .eps = static_cast<float>(eps),
    };
    LaunchKernel(static_cast<uint32_t>(grid), hcks4::kThreads, dev, kSmem)
        .config({.use_pdl = kUsePDL})(kernel, wd_map, wu_map, t_map, inj_map, ws_map, params);
  }
};

}  // namespace sglang
'''


def _source_path() -> str:
    import hashlib
    import os

    from sglang.kernels.jit.utils.compile.cache import cache_root
    if _V4:
        CUDA_SOURCE = _V4_SOURCE
    else:
        from sglang.kernels.ops.gemm.hc_boundary_ks_src import CUDA_SOURCE

    data = CUDA_SOURCE.encode()
    digest = hashlib.sha256(data).hexdigest()[:16]
    directory = cache_root() / "inline-src"
    path = directory / f"hc_boundary_ks{'4' if _V4 else ''}-{digest}.cuh"
    if not path.is_file() or path.read_bytes() != data:
        directory.mkdir(parents=True, exist_ok=True)
        staged = directory / f".{path.name}.{os.getpid()}.tmp"
        staged.write_bytes(data)
        os.replace(staged, path)
    return str(path)


def _b(x: bool) -> str:
    return "true" if x else "false"


def _name(next_gate: bool, write_normed: bool) -> str:
    return f"run_{'g' if next_gate else 'x'}{'n' if write_normed else 'x'}"


@cache_once
def _jit_module() -> Module:
    pdl = is_arch_support_pdl()
    if _V4:
        wrappers = [
            (_name(g, n), f"HcBoundaryKs4Kernel<{_b(pdl)}, {_b(g)}, {_b(n)}, {_V4}>::run")
            for g in (True, False)
            for n in (True, False)
        ]
        wrappers.append(("capacity", f"HcBoundaryKs4Kernel<{_b(pdl)}, true, true, {_V4}>::capacity"))
    else:
        wrappers = [
            (_name(g, n), f"HcBoundaryKsKernel<{_b(pdl)}, {_b(g)}, {_b(n)}>::run")
            for g in (True, False)
            for n in (True, False)
        ]
        wrappers.append(("capacity", f"HcBoundaryKsKernel<{_b(pdl)}, true, true>::capacity"))
    return load_jit(
        "hc_boundary_ks4_v%d" % _V4 if _V4 else "hc_boundary_ks",
        str(pdl),
        cuda_files=[_source_path()],
        cuda_wrappers=wrappers,
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
    )


_workspaces: dict = {}


def _workspace(device: torch.device):
    key = device.index if device.index is not None else torch.cuda.current_device()
    ws = _workspaces.get(key)
    if ws is None:
        dev = torch.device("cuda", key)
        ws = (
            torch.empty(_MAX_ROW_TILES * _SLICES * _SLICES * _P_BLOCK, dtype=torch.float32, device=dev),
            torch.empty(_MAX_ROW_TILES * _SLICES * _ROW_TILE, dtype=torch.float32, device=dev),
            torch.empty(_MAX_ROW_TILES * _SLICES * _ROW_TILE * HC, dtype=torch.float32, device=dev),
            torch.zeros((MAX_ROWS, LOWRANK), dtype=torch.bfloat16, device=dev),
            torch.zeros(_CTR_SIZE, dtype=torch.int32, device=dev),
        )
        _workspaces[key] = ws
    return ws


def warmup(device: Optional[torch.device] = None) -> None:
    """Compile (or load from the JIT cache) and allocate the scratch before graph capture."""
    _jit_module()
    _workspace(device if device is not None else torch.device("cuda", torch.cuda.current_device()))
    if _C16_MAX_ROWS > 0:
        for _cs, _rgvs in _C16_VARIANTS.items():
            if _cs == 16 or _C16_LANES:
                for _rgv in _rgvs:
                    _c16_jit_module(_rgv, _cs)
        _dw = device if device is not None else torch.device("cuda", torch.cuda.current_device())
        _c16_workspace(_dw)
        _c16_clusters(_dw.index if _dw.index is not None else torch.cuda.current_device())


def grid_for(rows: int) -> int:
    return -(-rows // _ROW_TILE) * _SLICES


@cache_once
def capacity(device_index: int) -> int:
    probe = torch.empty(1, device=f"cuda:{device_index}")
    return int(_jit_module().capacity(probe))


def supported(rows: int, device_index: int) -> bool:
    if _c16_rows(rows, device_index):
        return True
    return MIN_ROWS <= rows <= MAX_ROWS and grid_for(rows) <= capacity(device_index)


def hc_boundary_ks(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    *,
    partials: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    next_inject_weight: Optional[torch.Tensor],
    w_down: torch.Tensor,
    w_up_permuted: torch.Tensor,
    write_normed: bool = True,
    flags: Optional[int] = None,
    trace: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
    """Return ``(combined, normalized, next_partials, mixed)`` for MIN_ROWS..MAX_ROWS rows.

    ``partials`` are this read's [rows, 4] fp32 gate dot totals (the extend boundary's); ``next_partials`` is
    None without ``next_inject_weight`` and ``normalized`` None without ``write_normed``. ``w_up_permuted`` is
    hc_mix_splitk.permute_pad_up_weight's layout (rows j*4 + g, the first 320 columns used).
    """
    global _logged
    rows = residual.shape[0]
    _dev = residual.device.index if residual.device.index is not None else torch.cuda.current_device()
    if _c16_rows(rows, _dev):
        return _hc_boundary_c16(block_output, residual, partials=partials, norm_weight=norm_weight, eps=eps,
                                next_inject_weight=next_inject_weight, w_down=w_down,
                                w_up_permuted=w_up_permuted, write_normed=write_normed, flags=flags, trace=trace)
    device = residual.device
    dev_index = device.index if device.index is not None else torch.cuda.current_device()
    if not supported(rows, dev_index):
        raise ValueError(f"hc_boundary_ks serves {MIN_ROWS}..{MAX_ROWS} rows within the resident grid, got {rows}")
    next_gate = next_inject_weight is not None
    ws_p, ws_ss, ws_q, ws_t, ctr = _workspace(device)
    out = torch.empty_like(residual)
    normed = torch.empty_like(residual) if write_normed else None
    mixed = torch.empty((rows, HS), dtype=residual.dtype, device=device)
    next_partials = torch.empty((rows, HC), dtype=torch.float32, device=device) if next_gate else None
    if not _logged:
        _logged = True
        logger.info(
            "HC boundary KS on: rows %d..%d in one launch (K-sliced combine + tcgen05 down, fixed-order L2 "
            "reduction, tcgen05 up/gate); first rows=%d grid=%d next_gate=%s normed=%s",
            MIN_ROWS, MAX_ROWS, rows, grid_for(rows), next_gate, write_normed,
        )
    if _V4 & 8 and not ((FLAGS_DEFAULT if flags is None else int(flags)) & FLAG_TANH):
        raise ValueError("SGLANG_HC_BOUNDARY_KS_V4 bit 8 compiles in the tanh gate sigmoid; flags must set FLAG_TANH")
    getattr(_jit_module(), _name(next_gate, write_normed))(
        block_output,
        residual,
        partials,
        norm_weight,
        next_inject_weight if next_gate else w_down,
        w_down,
        w_up_permuted,
        out,
        normed if write_normed else out,
        next_partials if next_gate else partials,
        mixed,
        ws_p,
        ws_ss,
        ws_q,
        ws_t,
        ctr,
        trace if trace is not None else ctr,
        int(trace is not None),
        FLAGS_DEFAULT if flags is None else int(flags) & (FLAG_DISCARD | FLAG_TANH),
        float(eps),
    )
    return out, normed, next_partials, mixed


# ------------------------------------------------------------------------------------------------- K27b cluster boundary
# SGLANG_HC_BOUNDARY_C16_MIN_ROWS .. SGLANG_HC_BOUNDARY_C16_MAX_ROWS (0 = off): one HC boundary per 16-CTA cluster on
# the whole GPU, per 8-CTA cluster on a K23 lane (SGLANG_HC_BOUNDARY_C16_LANES=1): K split inside the cluster,
# exchanges through L2, cluster-scope mbarriers only (clusters need not be co-resident). combined is
# hc_combine_extend's bits; mixed / next totals differ from the 40-slice kernel only in the fp32 summation order (Q2).
# K27b: weights stream in commit groups of ~3 boxes with a tight MMA issuer (95-100 GB/s/SM vs K27's 30-40).
_C16_MIN_ROWS = int(os.environ.get("SGLANG_HC_BOUNDARY_C16_MIN_ROWS", "0"))
_C16_MAX_ROWS = min(int(os.environ.get("SGLANG_HC_BOUNDARY_C16_MAX_ROWS", "0")), 1024)
_C16_LANES = os.environ.get("SGLANG_HC_BOUNDARY_C16_LANES", "0") == "1"
_C16_CS = 16
_C16_G = 3
_C16_VARIANTS = {16: (32, 48, 64), 8: (16, 32)}  # cluster size -> compiled rows-per-cluster maxima (the MMA N)
_C16_RG_VARIANTS = _C16_VARIANTS[16]
_C16_NOUT = LOWRANK + HC
_c16_logged = False

HCC_CUDA_SOURCE = r'''#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#if !SGL_ARCH_BLACKWELL_OR_GREATER
#error "hc_boundary_ks requires SM100-class tensor cores"
#endif

namespace sglang {


#ifndef HCC_RG
#define HCC_RG 32
#endif
#ifndef HCC_CS
#define HCC_CS 16
#endif
#ifndef HCC_G
#define HCC_G 4
#endif
#ifndef HCC_FENCE
#define HCC_FENCE 0
#endif
#define HCC_CAT2(a, b) a##b
#define HCC_CAT(a, b) HCC_CAT2(a, b)
// One namespace / struct name per compiled variant: the variants' modules share a process and their template
// symbols would otherwise interpose (one variant's kernel, statics and attributes standing in for another's).
#define HCC_NS HCC_CAT(HCC_CAT(HCC_CAT(hcc_c, HCC_CS), HCC_CAT(_rg, HCC_RG)), HCC_CAT(HCC_CAT(_g, HCC_G), HCC_CAT(_f, HCC_FENCE)))
#define HCC_STRUCT HCC_CAT(HCC_CAT(HCC_CAT(HcBoundaryCluster, HCC_CS), HCC_CAT(Rg, HCC_RG)), HCC_CAT(HCC_CAT(G, HCC_G), HCC_CAT(F, HCC_FENCE)))
namespace HCC_NS {

// K27 cluster boundary: one decode-verify HC site (write-back + next read's mix) with all cross-CTA traffic inside
// one 16-CTA cluster. Cluster c owns token rows [rg c, rg c + rg) (rg <= 32 = the MMA N); CTA rank j owns the K slice
// [640 j, 640 j + 640) (branch j / 4) for the down projection and hidden columns [160 j, 160 j + 160) (x 4 branches)
// for the up projection. Both GEMMs are swap-AB (M = 128 weight rows, N = 32 tokens). The two exchanges (down
// partials, t) go through L2 and synchronise with cluster-scope mbarriers only: no grid-wide wait, so clusters need
// not be co-resident (any SM partition that fits one 16-CTA cluster runs it, in waves if need be).
constexpr int kHC = 4;
constexpr int kH = 2560;
constexpr int kW = kHC * kH;           // 10240
constexpr int kL = 320;
constexpr int kCS = HCC_CS;            // CTAs per cluster (16 or 8)
static_assert(kCS == 16 || kCS == 8, "cluster size");
constexpr int kKC = kW / kCS;          // 640 K columns per CTA
constexpr int kSPB = kH / kKC;         // 4 K slices per branch
constexpr int kNC = kH / kCS;          // 160 hidden columns per CTA in the up projection
constexpr int kNR = kHC * kNC;         // 640 permuted W_up rows per CTA
constexpr int kRG = HCC_RG;            // max token rows per cluster: the MMA N (16..64, % 16)
static_assert(kRG % 16 == 0 && kRG >= 16 && kRG <= 64, "rows per cluster");
constexpr int kBK = 64;                // K per 128B-swizzled box
constexpr int kKB1 = kKC / kBK;        // 10
constexpr int kKB2 = kL / kBK;         // 5
constexpr int kMT1 = 3;                // down M tiles: W_down rows 0-127, 128-255, 256-319 + 4 next gate rows
constexpr int kMT2 = kNR / 128;        // 5 up M tiles
constexpr int kNQ = 16;                // next gate box rows (4 real, 12 zero-filled out of bounds)
constexpr int kNOut = kL + kHC;        // 324 partial features kept per (source, token)
constexpr int kUnits1 = kMT1 * kKB1;   // 30 down (tile, K box) units
constexpr int kUnits = kUnits1 + kMT2 * kKB2;  // + 25 up units
constexpr int kSlotBytes = 128 * 128;  // one 16 KB weight box per ring slot
constexpr int kXBox = kRG * 128;       // one 64-column box of a kRG-row operand
constexpr int kXBytes = kKB1 * kXBox;  // phase-1 x (down B operand); later the R' staging of the epilogue
constexpr int kTBytes = kKB2 * kXBox;  // t (up B operand)
constexpr int kScratch = 16 * 256;     // per worker warp: 16 tokens x 8 mixed columns (bf16) for 16-byte stores
constexpr int kPoolCap = 221184;
// Down ring: every slot outside x (t is loaded only after cl2, when every down MMA is done). Up ring: the slots below
// t. Weight boxes are released in commit groups (one tcgen05.commit per group, not per box): H3d measured ~246 ns of
// MMA-pipe cost per commit + ~102 ns per 16 KB box.
constexpr int kS1Raw = (kPoolCap - kXBytes - kScratch) / kSlotBytes;
constexpr int kS1 = kS1Raw < 12 ? kS1Raw : 12;
constexpr int kTSlots = (kTBytes + kSlotBytes - 1) / kSlotBytes;
constexpr int kS2 = kS1 - kTSlots;
constexpr int kGrp = HCC_G;            // target boxes per commit group (each group has kGrp or kGrp + 1)
constexpr int kOffT = kS2 * kSlotBytes;
constexpr int kOffX = kS1 * kSlotBytes;
constexpr int kOffS = kOffX + kXBytes;
constexpr int kPool = kOffS + kScratch;
constexpr int kNU1 = kUnits1;
constexpr int kNU2 = kUnits - kUnits1;
__host__ __device__ constexpr int seg_groups(int n) { return n / kGrp > 0 ? n / kGrp : 1; }
// Segment of n boxes in k groups: the first k - n % k groups hold n / k boxes, the rest one more (no short tail).
__host__ __device__ constexpr int seg_group(int i, int n) {
  return i < (seg_groups(n) - n % seg_groups(n)) * (n / seg_groups(n))
             ? i / (n / seg_groups(n))
             : (seg_groups(n) - n % seg_groups(n)) +
                   (i - (seg_groups(n) - n % seg_groups(n)) * (n / seg_groups(n))) / (n / seg_groups(n) + 1);
}
constexpr int kNG1 = seg_groups(kNU1);
constexpr int kNG = kNG1 + seg_groups(kNU2);
// Down and up are separate segments: a group spanning both would hold the down drain behind t (deadlock).
__host__ __device__ constexpr int group_of(int v) { return v < kNU1 ? seg_group(v, kNU1) : kNG1 + seg_group(v - kNU1, kNU2); }
__host__ __device__ constexpr int seg_end(int j, int n) {  // one past the last box of group j of a segment
  return j < seg_groups(n) - n % seg_groups(n)
             ? (j + 1) * (n / seg_groups(n))
             : (seg_groups(n) - n % seg_groups(n)) * (n / seg_groups(n)) +
                   (j + 1 - (seg_groups(n) - n % seg_groups(n))) * (n / seg_groups(n) + 1);
}
__host__ __device__ constexpr int group_end(int g) { return g < kNG1 ? seg_end(g, kNU1) : kNU1 + seg_end(g - kNG1, kNU2); }
__host__ __device__ constexpr int group_begin(int g) { return g == 0 ? 0 : group_end(g - 1); }
constexpr int kMaxG1 = kNU1 / kNG1 + (kNU1 % kNG1 ? 1 : 0);
constexpr int kMaxG2 = kNU2 / seg_groups(kNU2) + (kNU2 % seg_groups(kNU2) ? 1 : 0);
static_assert(kMaxG1 < kS1 && kMaxG2 < kS2, "a commit group must fit the ring with room to refill");
static_assert(kS1 <= 32 && kNG <= 64, "ring bookkeeping");
static_assert(kOffT % 1024 == 0 && kOffX % 1024 == 0 && kOffS % 1024 == 0 && kOffT + kTBytes <= kOffX, "regions");
constexpr int kRpCols = 160;                   // R' staging box columns (TMA box dims <= 256)
constexpr int kRpHalves = kNC / kRpCols;       // boxes per branch
constexpr int kRpBytes = kRG * kRpCols * 2;    // one box of the R' staging
static_assert(kHC * kRpHalves * kRpBytes <= kXBytes, "the R' staging fits the x region");
constexpr int kTmemCols = (kMT1 + kMT2) * kRG <= 256 ? 256 : 512;  // down D: 3 x kRG columns at 0; up D after
static_assert((kMT1 + kMT2) * kRG <= 512, "TMEM");
constexpr int kPass = (kRG + 31) / 32;  // 32-row passes of phase 1 / 32-token passes of phase 2
constexpr int kNWork = 512;            // warps 0-15
constexpr int kThreads = kNWork + 64;  // + producer warp 16 + MMA warp 17
constexpr int kWarpProd = 16;
constexpr int kWarpMma = 17;
constexpr int kDbgSlots = 16;
constexpr int kSmemCap = 232448;

struct Params {
  const void* block_output;  // [M, H]
  const void* residual;      // [M, W]
  const float* partials;     // [M, HC] this read's gate dot totals
  const void* norm_weight;   // [W]
  void* output;              // [M, W] combined streams
  void* normed_output;       // [M, W] or nullptr
  float* next_partials;      // [M, HC] (kNextGate)
  void* mixed;               // [M, H]
  float* ws_p;               // [clusters][kCS src][kNOut feature][kRG token] down partials
  float* ws_ss;              // [clusters][kCS src][kRG] sums of squares
  void* ws_t;                // [rows_alloc, kL] bf16 silu'd low-rank activations
  long long* dbg;            // optional [grid, kDbgSlots]
  int rows;
  int rg;                    // token rows per cluster (<= kRG)
  int flags;
  float eps;
};

constexpr int kFlagDiscard = 1;
constexpr int kFlagTanh = 2;

struct alignas(1024) Smem {
  alignas(1024) uint8_t pool[kPool];
  float wn2[kHC][kNC];
  float rs[kRG][kHC];
  uint64_t gf[kNG];     // per commit group, single use: its boxes landed (one arrive_expect_tx per box)
  uint64_t gb[kNG];     // per commit group, single use (parity 0): slot release and tile done
  uint64_t x_full;
  uint64_t t_full;
  uint64_t rp_full;
  uint64_t cl1;
  uint64_t cl2;
  uint32_t taddr;
};
// ---------------------------------------------------------------------------------------------- PTX
// TMA and tcgen05 wrappers follow kernels/jit/csrc/deepseek_v4/wo_a_fused.cuh (measured on SM100).
SGL_DEVICE uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

SGL_DEVICE void prefetch_tensormap(const void* tmap) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(tmap) : "memory");
}

SGL_DEVICE void tma_2d(uint32_t dst, const CUtensorMap* tmap, int32_t x, int32_t y, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          dst),
      "l"(tmap),
      "r"(x),
      "r"(y),
      "r"(smem_u32(bar))
      : "memory");
}

SGL_DEVICE void prefetch_l2_2d(const CUtensorMap* tmap, int32_t x, int32_t y) {
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(tmap), "r"(x), "r"(y)
               : "memory");
}

SGL_DEVICE void signal_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

SGL_DEVICE int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

SGL_DEVICE void wait_ge(const int* p, int target) {
  while (ld_acquire(p) < target) {
  }
}

// Drop a consumed scratch line from L2 without writing it back to DRAM.
SGL_DEVICE void discard_l2(const void* p) {
  asm volatile("discard.global.L2 [%0], 128;" ::"l"(p) : "memory");
}

SGL_DEVICE void fence_proxy_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
SGL_DEVICE void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

SGL_DEVICE void tc_alloc(uint32_t smem_dst, uint32_t n_cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_dst), "r"(n_cols));
}
SGL_DEVICE void tc_relinquish() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
}
SGL_DEVICE void tc_dealloc(uint32_t taddr, uint32_t n_cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(n_cols));
}
SGL_DEVICE void tc_commit(uint64_t* bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(smem_u32(bar)));
}
SGL_DEVICE void tc_fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
SGL_DEVICE void tc_fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
SGL_DEVICE void tc_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

SGL_DEVICE void tc_ld_x8(uint32_t taddr, uint32_t* d) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7])
               : "r"(taddr));
}

SGL_DEVICE void tc_ld_x16(uint32_t taddr, uint32_t* d) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
        "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
      : "r"(taddr));
}

SGL_DEVICE void tc_ld_x32(uint32_t taddr, uint32_t* d) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%"
      "28,%29,%30,%31}, [%32];"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
        "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
        "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]),
        "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
      : "r"(taddr));
}

// Dense kind::f16 shapes: M in {64, 128}, N in {8..256 step 8}, K = 16.
SGL_DEVICE void tc_mma(uint32_t d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, uint32_t accumulate) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %4, 0;"
      "  tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }" ::"r"(d),
      "l"(desc_a),
      "l"(desc_b),
      "r"(idesc),
      "r"(accumulate));
}

// K-major, 128B-swizzled operand in 8-row groups of 1024 B (what a 64-column TMA box writes): addr>>4 | SBO
// 1024>>4 at bit 32 | version 1 at bit 46 | layout 2 (128B) at bit 61. A K step of 16 adds 32 B.
SGL_DEVICE uint64_t smem_desc(uint32_t addr) {
  auto enc = [](uint32_t v) -> uint64_t { return uint64_t((v & 0x3FFFFu) >> 4); };
  return enc(addr) | (enc(1024u) << 32) | (uint64_t(1) << 46) | (uint64_t(2) << 61);
}

// kind::f16 instruction descriptor: F32 accumulator, BF16 A and B, both K-major.
constexpr uint32_t idesc_bf16(uint32_t M, uint32_t N) {
  return (1u << 4) | (1u << 7) | (1u << 10) | (((N >> 3) & 0x3Fu) << 17) | (((M >> 4) & 0x1Fu) << 24);
}

SGL_DEVICE long long global_ns() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

SGL_DEVICE void trace(const Params& p, int slot) {
  if (p.dbg != nullptr) p.dbg[static_cast<int64_t>(blockIdx.x) * kDbgSlots + slot] = global_ns();
}

// Triton's tl.sigmoid on fp32 as the up/gate kernel's PTX has it: ex2.approx(x * -log2 e), add, div.full.
SGL_DEVICE float sigmoid_triton(float x) {
  float e, r;
  const float xm = __fmul_rn(x, -1.44269502162933349609375f);
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(xm));
  const float d = __fadd_rn(1.0f, e);
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(1.0f), "f"(d));
  return r;
}

SGL_DEVICE float sigmoid_tanh(float x) {
  float th;
  asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(0.5f * x));
  return __fmaf_rn(0.5f, th, 0.5f);
}

SGL_DEVICE float round_bf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

using Vec8 = device::AlignedVector<packed_t<bf16_t>, 4>;  // 8 bf16, 16 bytes

// ---------------------------------------------------------------------------------------------- cluster PTX
SGL_DEVICE uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

SGL_DEVICE void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// Arrive (release, cluster scope) on the same-offset mbarrier of CTA `cta` of this cluster.
SGL_DEVICE void arrive_remote(uint64_t* bar, uint32_t cta) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(smem_u32(bar)), "r"(cta));
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(r) : "memory");
}

SGL_DEVICE void wait_cluster(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n"
      "W_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
      " @!p bra W_%=;\n}" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}

SGL_DEVICE void bar_work() {
  asm volatile("bar.sync 1, 512;" ::: "memory");
}

SGL_DEVICE void st_v8(float* p, const uint32_t* v) {
  asm volatile("st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" ::"l"(p), "r"(v[0]), "r"(v[1]),
               "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7])
               : "memory");
}

// ---------------------------------------------------------------------------------------------- kernel
template <bool kUsePDL, bool kNextGate>
__global__ __launch_bounds__(kThreads, 1) void hc_boundary_c16_kernel(
    const __grid_constant__ CUtensorMap wd_map,   // W_down [320, W], box 64 x 64
    const __grid_constant__ CUtensorMap inj_map,  // next inject [4, W], box 64 x 16
    const __grid_constant__ CUtensorMap wu_map,   // permuted W_up [W, ldu], box 64 x 128
    const __grid_constant__ CUtensorMap t_map,    // ws_t [rows_alloc, 320], box 64 x 32
    const __grid_constant__ CUtensorMap rp_map,   // output [M, W], box 160 x 32, no swizzle
    const Params __grid_constant__ p) {
  using namespace device;
  using Float2 = packed_t<bf16_t>;
  extern __shared__ __align__(1024) uint8_t hcc_smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(hcc_smem_raw + ((1024u - (smem_u32(hcc_smem_raw) & 1023u)) & 1023u));

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int rank = static_cast<int>(cluster_rank());
  const int cl = blockIdx.x / kCS;
  const int branch = rank / kSPB;
  const int k0 = rank * kKC;
  const int kh0 = k0 - branch * kH;
  const int R = p.rows;
  const int RG = p.rg;
  const int row0 = cl * RG;
  uint8_t* const pool = sm.pool;

  if (tid == 0) trace(p, 0);
  if (warp == 0) {
    tc_alloc(smem_u32(&sm.taddr), kTmemCols);
    tc_relinquish();
  } else if (warp == 1 && lane == 0) {
    for (int i = 0; i < kNG; ++i) {
      device::ptx::mbar_init(&sm.gf[i], group_end(i) - group_begin(i));
      device::ptx::mbar_init(&sm.gb[i], 1);
    }
    device::ptx::mbar_init(&sm.x_full, 1);
    device::ptx::mbar_init(&sm.t_full, 1);
    device::ptx::mbar_init(&sm.rp_full, 1);
    device::ptx::mbar_init(&sm.cl1, kCS);
    device::ptx::mbar_init(&sm.cl2, kCS);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // Norm weight of the up columns (epilogue) and of the K slice (phase 1): weights, not the producer's output.
  const bf16_t* nw = static_cast<const bf16_t*>(p.norm_weight);
  for (int i = tid; i < kHC * kNC; i += kThreads) {
    const int g = i / kNC, c = i % kNC;
    sm.wn2[g][c] = 1.0f + __bfloat162float(nw[g * kH + rank * kNC + c]);
  }
  __syncthreads();
  cluster_sync_all();  // every CTA's mbarriers exist before any remote arrive
  const uint32_t taddr = sm.taddr;

  if (warp == kWarpProd) {
    // ---- weight ring producer: kUnits1 down boxes (tile-major) in kS1 slots, then the up boxes in the kS2 slots below
    // t; a slot is refilled once the commit group of its previous box is done. No dependence on the producer grid.
    if (lane == 0) {
      prefetch_tensormap(&wd_map);
      prefetch_tensormap(&wu_map);
      if constexpr (kNextGate) prefetch_tensormap(&inj_map);
      int waited = -1;  // last commit group waited for (release groups only grow along the stream)
      for (int u = 0; u < kUnits; ++u) {
        int slot, rel = -1;
        if (u < kUnits1) {
          slot = u % kS1;
          if (u >= kS1) rel = group_of(u - kS1);
        } else {
          const int w = u - kUnits1;
          slot = w % kS2;
          rel = w < kS2 ? kNG1 - 1 : group_of(u - kS2);
        }
        if (rel > waited) {
          device::ptx::mbar_wait_parity(&sm.gb[rel], 0);
          waited = rel;
        }
        uint64_t* const bar = &sm.gf[group_of(u)];
        uint8_t* dst = pool + slot * kSlotBytes;
        if (u < kUnits1) {
          const int tt = (u / kKB1 + cl) % kMT1, kb = u % kKB1;  // tile order rotated per cluster (K order kept)
          const int kx = k0 + kb * kBK;
          if (tt < 2) {
            device::ptx::mbar_arrive_expect_tx(bar, kSlotBytes);
            tma_2d(smem_u32(dst), &wd_map, kx, tt * 128, bar);
            tma_2d(smem_u32(dst + 64 * 128), &wd_map, kx, tt * 128 + 64, bar);
          } else {
            device::ptx::mbar_arrive_expect_tx(bar, (64 + (kNextGate ? kNQ : 0)) * 128);
            tma_2d(smem_u32(dst), &wd_map, kx, 256, bar);
            if constexpr (kNextGate) tma_2d(smem_u32(dst + 64 * 128), &inj_map, kx, 0, bar);
          }
        } else {
          const int v = u - kUnits1;
          const int tt = (v / kKB2 + cl) % kMT2, kb = v % kKB2;
          device::ptx::mbar_arrive_expect_tx(bar, kSlotBytes);
          tma_2d(smem_u32(dst), &wu_map, kb * kBK, rank * kNR + tt * 128, bar);
        }
      }
      trace(p, 12);
    }
    __syncwarp();
  } else if (warp == kWarpMma) {
    // ---- MMA issuer: D[w_row, token] += W[w_row, k] x[token, k] (swap-AB), K boxes in ascending order per tile.
    // One commit per group, to the group's own barrier (slot release for the producer, tile done for drain / epilogue).
    if (lane == 0) {
      constexpr uint32_t idesc = idesc_bf16(128, kRG);
      device::ptx::mbar_wait_parity(&sm.x_full, 0);
      tc_fence_after();
      trace(p, 10);
      // One wait per group (its boxes landed), its MMAs, one commit. The MMA queue is shallow: scalar work between
      // tcgen05.mma issues shows up as tensor-pipe idle time, so the per-box loop only bumps counters and descriptors
      // (H3d: 16 KB units 47 GB/s/SM vs 64 KB units 98; K27b iso_unit / ring_group / ring_tight).
      constexpr uint64_t kSlotD = kSlotBytes >> 4;
      constexpr uint64_t kXBoxD = kXBox >> 4;
      const uint64_t dw0 = smem_desc(smem_u32(pool));
      int u = 0;
#pragma unroll 1
      for (int phase = 0; phase < 2; ++phase) {
        const bool down = phase == 0;
        if (!down) {
          device::ptx::mbar_wait_parity(&sm.t_full, 0);
          tc_fence_after();
          trace(p, 11);
        }
        const int nslot = down ? kS1 : kS2, nkb = down ? kKB1 : kKB2, nmt = down ? kMT1 : kMT2;
        const uint64_t db0 = smem_desc(smem_u32(pool + (down ? kOffX : kOffT)));
        const uint32_t d0 = taddr + (down ? 0 : kMT1 * kRG);
        int slot = 0, kb = 0, tt = cl % nmt;
#pragma unroll 1
        for (int g = down ? 0 : kNG1; g < (down ? kNG1 : kNG); ++g) {
          device::ptx::mbar_wait_parity(&sm.gf[g], 0);
          if constexpr (HCC_FENCE) tc_fence_after();
          const int u1 = group_end(g);
#pragma unroll 1
          for (; u < u1; ++u) {
            const uint64_t dw = dw0 + static_cast<uint64_t>(slot) * kSlotD;
            const uint64_t db = db0 + static_cast<uint64_t>(kb) * kXBoxD;
            const uint32_t d = d0 + tt * kRG;
            tc_mma(d, dw, db, idesc, kb != 0);
            tc_mma(d, dw + 2, db + 2, idesc, 1u);
            tc_mma(d, dw + 4, db + 4, idesc, 1u);
            tc_mma(d, dw + 6, db + 6, idesc, 1u);
            if (++slot == nslot) slot = 0;
            if (++kb == nkb) {
              kb = 0;
              if (++tt == nmt) tt = 0;
            }
          }
          tc_commit(&sm.gb[g]);
        }
      }
    }
    __syncwarp();
  } else {
    // ---------------------------------------------------------------- workers (warps 0-15)
    const int cg = tid & 15;    // phase 1: 16-byte chunks cg + 16 i of the slice
    constexpr int kCh = kKC / 8 / 16;  // 5 (16-CTA) or 10 (8-CTA) chunks per thread, in groups of 5
    constexpr int kG = 5;
    device::PDLWaitPrimary<kUsePDL>();
    if (tid == 0) trace(p, 1);

    // ---- phase 1: combine (hc_combine_extend's bits), sums of squares, down operand x = bf16(c (1 + w))
#pragma unroll 1
    for (int h = 0; h < kPass; ++h) {
      const int prow = (tid >> 4) + 32 * h;  // token row of the cluster (warp-uniform pair of rows)
      if (prow >= kRG) break;
      constexpr int64_t kHcCount = kHC;
      const int m = row0 + prow;
      const bool valid = prow < RG && m < R;
      float a = 0.0f;
      if (valid) {
        const float total = p.partials[static_cast<int64_t>(m) * kHcCount + branch];
        a = 2.0f / (1.0f + math::exp(-total / kHcCount));
      }
      float ss = 0.0f;
      const auto out_ptr =
          reinterpret_cast<Vec8*>(static_cast<bf16_t*>(p.output) + static_cast<int64_t>(m) * kW + k0);
      const auto rp = reinterpret_cast<const Vec8*>(static_cast<const bf16_t*>(p.residual) +
                                                    static_cast<int64_t>(m) * kW + k0);
      const auto yp = reinterpret_cast<const Vec8*>(static_cast<const bf16_t*>(p.block_output) +
                                                    static_cast<int64_t>(m) * kH + kh0);
      const auto wp = reinterpret_cast<const Vec8*>(nw + k0);
#pragma unroll 1
      for (int grp = 0; grp < kCh / kG; ++grp) {
      Vec8 r_vec[kG], y_vec[kG], w_vec[kG];
#pragma unroll
      for (int i = 0; i < kG; ++i) {
        const int c = cg + 16 * (kG * grp + i);
        w_vec[i] = wp[c];
        if (valid) {
          r_vec[i] = rp[c];
          y_vec[i] = yp[c];
        }
      }
#pragma unroll
      for (int i = 0; i < kG; ++i) {
        const int c = cg + 16 * (kG * grp + i);
        Vec8 xw_vec;
        if (valid) {
          Vec8 out_vec;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const auto [rx, ry] = cast<fp32x2_t>(r_vec[i][e]);
            const auto [yx, yy] = cast<fp32x2_t>(y_vec[i][e]);
            out_vec[e] = cast<Float2>(fp32x2_t{rx + a * yx, ry + a * yy});
          }
          out_ptr[c] = out_vec;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const auto [x0, x1] = cast<fp32x2_t>(out_vec[e]);
            const auto [w0, w1] = cast<fp32x2_t>(w_vec[i][e]);
            ss = __fmaf_rn(x0, x0, ss);
            ss = __fmaf_rn(x1, x1, ss);
            xw_vec[e] = cast<Float2>(fp32x2_t{__fmul_rn(x0, 1.0f + w0), __fmul_rn(x1, 1.0f + w1)});
          }
        } else {
#pragma unroll
          for (int e = 0; e < 4; ++e) xw_vec[e] = cast<Float2>(fp32x2_t{0.0f, 0.0f});
        }
        *reinterpret_cast<Vec8*>(pool + kOffX + (c >> 3) * kXBox + prow * 128 + (((c & 7) ^ (prow & 7)) << 4)) =
            xw_vec;
      }
      }
#pragma unroll
      for (int off = 1; off < 16; off <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      if (cg == 0) p.ws_ss[(static_cast<int64_t>(cl) * kCS + rank) * kRG + prow] = ss;
    }
    fence_proxy_async_shared();
    fence_proxy_async_global();  // peers read our R' by TMA (epilogue staging)
    bar_work();
    if (tid == 0) {
      trace(p, 2);
      device::ptx::mbar_arrive(&sm.x_full);
    }

    // ---- drain: warp (tile w / 4, band w % 4): TMEM lane = W_down row 128 tile + 32 band + lane, column = token
    if (warp < 4 * kMT1) {
      const int tt = warp >> 2, band = warp & 3;
      const int f = tt * 128 + band * 32 + lane;
      const int pos = (tt - cl % kMT1 + kMT1) % kMT1;  // tile tt's place in this cluster's rotated order
      device::ptx::mbar_wait_parity(&sm.gb[group_of(pos * kKB1 + kKB1 - 1)], 0);
      tc_fence_after();
      const bool live = tt < 2 || band < 2 || (kNextGate && band == 2);  // warp-uniform
      if (live) {
        float* dst = p.ws_p + ((static_cast<int64_t>(cl) * kCS + rank) * kNOut + f) * kRG;
#pragma unroll
        for (int c0 = 0; c0 < kRG; c0 += 16) {
          uint32_t v[16];
          tc_ld_x16(taddr + ((band * 32) << 16) + tt * kRG + c0, v);
          tc_wait_ld();
          if (f < kNOut) {
            st_v8(dst + c0, v);
            st_v8(dst + c0 + 8, v + 8);
          }
        }
      }
      tc_fence_before();
    }
    bar_work();
    if (tid == 0) trace(p, 3);
    if (tid < kCS) arrive_remote(&sm.cl1, tid);
    wait_cluster(&sm.cl1, 0);
    if (tid == 0) trace(p, 4);
    if (tid == 32) {
      // R' of this CTA's up columns, all 4 branches, into the x region (free once every down MMA is done).
      device::ptx::mbar_wait_parity(&sm.gb[kNG1 - 1], 0);
      fence_proxy_async_global();
      device::ptx::mbar_arrive_expect_tx(&sm.rp_full, kHC * kRpHalves * kRpBytes);
      for (int g = 0; g < kHC; ++g) {
        for (int hh = 0; hh < kRpHalves; ++hh) {
          tma_2d(smem_u32(pool + kOffX + (g * kRpHalves + hh) * kRpBytes), &rp_map, g * kH + rank * kNC + hh * kRpCols,
                 row0, &sm.rp_full);
        }
      }
    }

    // ---- phase 2: owner of 8-feature units rank, rank + 16, rank + 32 (unit 40 = next gate dots): fixed-order sum
    {
      for (int i = tid; i < kRG * kHC; i += kNWork) {
        const int n = i % kRG, g = i / kRG;
        const float* src = p.ws_ss + (static_cast<int64_t>(cl) * kCS + g * kSPB) * kRG + n;
        float tot_ss = __ldcg(src);
#pragma unroll
        for (int j = 1; j < kSPB; ++j) tot_ss += __ldcg(src + j * kRG);
        constexpr int64_t kHiddenSize = kH;
        sm.rs[n][g] = math::rsqrt(tot_ss / kHiddenSize + p.eps);
      }
      bar_work();
      const int n_units = (kL / 8 + (kNextGate ? 1 : 0) - rank + kCS - 1) / kCS;
      for (int pq = warp; pq < n_units * 8 * kPass; pq += 16) {
        const int pi = pq / kPass;
        const int n = lane + 32 * (pq % kPass);
        const int m = row0 + n;
        const bool st_ok = n < RG && m < R;
        const int u = rank + kCS * (pi >> 3);
        const int f = u * 8 + (pi & 7);
        if (f >= kNOut || n >= kRG) continue;
        const float* src = p.ws_p + (static_cast<int64_t>(cl) * kCS * kNOut + f) * kRG + n;
        float pv[kCS];
#pragma unroll
        for (int s = 0; s < kCS; ++s) pv[s] = __ldcg(src + static_cast<int64_t>(s) * kNOut * kRG);
        float tot = 0.0f;
#pragma unroll
        for (int g = 0; g < kHC; ++g) {
          float gs = pv[g * kSPB];
#pragma unroll
          for (int j = 1; j < kSPB; ++j) gs = __fadd_rn(gs, pv[g * kSPB + j]);
          tot = __fmaf_rn(sm.rs[n][g], gs, tot);
        }
        if (f < kL) {
          const float v = __fmul_rn(tot, 0.25f);
          const float sig = __frcp_rn(__fadd_rn(expf(-v), 1.0f));
          if (st_ok) static_cast<bf16_t*>(p.ws_t)[static_cast<int64_t>(m) * kL + f] = __float2bfloat16_rn(__fmul_rn(v, sig));
        } else if constexpr (kNextGate) {
          if (st_ok) p.next_partials[static_cast<int64_t>(m) * kHC + (f - kL)] = tot;
        }
      }
    }
    fence_proxy_async_global();  // peers read t by TMA
    bar_work();
    if (tid == 0) trace(p, 5);
    if (tid < kCS) arrive_remote(&sm.cl2, tid);
    device::PDLTriggerSecondary<kUsePDL>();
    if (tid == 0) {
      wait_cluster(&sm.cl2, 0);
      trace(p, 6);
      fence_proxy_async_global();
      device::ptx::mbar_arrive_expect_tx(&sm.t_full, kKB2 * kXBox);
      for (int kb = 0; kb < kKB2; ++kb) tma_2d(smem_u32(pool + kOffT + kb * kXBox), &t_map, kb * kBK, row0, &sm.t_full);
    }
    if (p.flags & kFlagDiscard) {
      // Drop this CTA's consumed partial lines (its own units, 16 sources) without a DRAM write-back.
      const int n_units = (kL / 8 + (kNextGate ? 1 : 0) - rank + kCS - 1) / kCS;
      for (int i = tid; i < n_units * 8 * kCS; i += kNWork) {
        const int pi = i / kCS, s = i % kCS;
        const int f = (rank + kCS * (pi >> 3)) * 8 + (pi & 7);
        if (f < kNOut) discard_l2(p.ws_p + ((static_cast<int64_t>(cl) * kCS + s) * kNOut + f) * kRG);
      }
    }

    // ---- epilogue: TMEM lane = permuted W_up row (hidden column 4 x + branch), column = token
    device::ptx::mbar_wait_parity(&sm.rp_full, 0);
    const bool use_tanh = (p.flags & kFlagTanh) != 0;
    const bf16_t* rps = reinterpret_cast<const bf16_t*>(pool + kOffX);
    bf16_t* mix_w = reinterpret_cast<bf16_t*>(pool + kOffS + warp * 256);  // [16 tokens][8 columns]
    for (int task = warp; task < kMT2 * 4; task += 16) {
      const int tt = task >> 2, band = task & 3;  // band == warp % 4
      const int pos = (tt - cl % kMT2 + kMT2) % kMT2;
      device::ptx::mbar_wait_parity(&sm.gb[group_of(kUnits1 + pos * kKB2 + kKB2 - 1)], 0);
      tc_fence_after();
      if (tid == 0 && tt == 0) trace(p, 7);
      const int g = lane & 3;
      const int col = tt * 32 + band * 8 + (lane >> 2);
      const float wg = sm.wn2[g][col];
#pragma unroll 1
      for (int c0 = 0; c0 < kRG; c0 += 16) {
      uint32_t v[16];
      tc_ld_x16(taddr + ((band * 32) << 16) + kMT1 * kRG + tt * kRG + c0, v);
      tc_wait_ld();
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int n = c0 + i;
        const float logit = round_bf16(__uint_as_float(v[i]));
        const float sg = use_tanh ? sigmoid_tanh(logit) : sigmoid_triton(logit);
        const float ix = __bfloat162float(rps[((g * kRpHalves + col / kRpCols) * kRG + n) * kRpCols + col % kRpCols]);
        const bf16_t xb = __float2bfloat16_rn(ix * sm.rs[n][g] * wg);
        const float x = __bfloat162float(xb);
        if (p.normed_output != nullptr && n < RG && row0 + n < R) {
          static_cast<bf16_t*>(p.normed_output)[static_cast<int64_t>(row0 + n) * kW + g * kH + rank * kNC + col] = xb;
        }
        const float s1 = __shfl_down_sync(0xffffffffu, sg, 1), x1 = __shfl_down_sync(0xffffffffu, x, 1);
        const float s2 = __shfl_down_sync(0xffffffffu, sg, 2), x2 = __shfl_down_sync(0xffffffffu, x, 2);
        const float s3 = __shfl_down_sync(0xffffffffu, sg, 3), x3 = __shfl_down_sync(0xffffffffu, x, 3);
        if (g == 0) {
          float total = __fadd_rn(__fmul_rn(sg, x), __fmul_rn(s1, x1));
          total = __fmaf_rn(s2, x2, total);
          total = __fmaf_rn(s3, x3, total);
          mix_w[i * 8 + (lane >> 2)] = __float2bfloat16_rn(__fmul_rn(total, 0.25f));
        }
      }
      __syncwarp();
      if (lane < 16 && c0 + lane < RG && row0 + c0 + lane < R) {
        *reinterpret_cast<uint4*>(static_cast<bf16_t*>(p.mixed) + static_cast<int64_t>(row0 + c0 + lane) * kH +
                                  rank * kNC + tt * 32 + band * 8) = *reinterpret_cast<const uint4*>(mix_w + lane * 8);
      }
      __syncwarp();
      }
      tc_fence_before();
    }
    bar_work();
    if (tid == 0) trace(p, 8);
  }

  __syncthreads();
  if (tid == 0) trace(p, 9);
  if (warp == 0) {
    tc_fence_after();
    tc_dealloc(taddr, kTmemCols);
  }
}

// ---------------------------------------------------------------------------------------------- host
inline CUtensorMap make_map(const void* base, uint64_t cols, uint64_t rows, uint64_t row_stride_bytes,
                            uint32_t box_cols, uint32_t box_rows, bool swizzle = true) {
  CUtensorMap map{};
  uint64_t dim[2] = {cols, rows};
  uint64_t stride[1] = {row_stride_bytes};
  uint32_t box[2] = {box_cols, box_rows};
  uint32_t elem_stride[2] = {1, 1};
  const CUresult res = cuTensorMapEncodeTiled(
      &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dim, stride, box, elem_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(res == CUDA_SUCCESS, "hc_boundary_c16: cuTensorMapEncodeTiled failed");
  return map;
}

}  // namespace HCC_NS

template <bool kUsePDL, bool kNextGate>
struct HCC_STRUCT {
  static constexpr auto kernel = HCC_NS::hc_boundary_c16_kernel<kUsePDL, kNextGate>;
  static constexpr int kSmem = sizeof(HCC_NS::Smem) + 1024;
  static_assert(kSmem <= HCC_NS::kSmemCap, "shared memory");

  static void prepare() {
    static bool done = false;
    if (!done) {
      host::RuntimeCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) == cudaSuccess,
                         "hc_boundary_c16: smem attribute");
      host::RuntimeCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess,
                         "hc_boundary_c16: non-portable cluster size");
      done = true;
    }
  }

  // Clusters of 16 resident at once on the current stream's device (SM partition).
  static int64_t max_clusters(const tvm::ffi::TensorView probe, int64_t stream) {
    prepare();
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(HCC_NS::kCS * 64, 1, 1);
    cfg.blockDim = dim3(HCC_NS::kThreads, 1, 1);
    cfg.dynamicSmemBytes = kSmem;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim = {static_cast<unsigned>(HCC_NS::kCS), 1, 1};
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    (void)probe;
    cfg.stream = reinterpret_cast<cudaStream_t>(stream);
    int n = 0;
    const cudaError_t e = cudaOccupancyMaxActiveClusters(&n, kernel, &cfg);
    if (e != cudaSuccess) {
      cudaFuncAttributes fa{};
      cudaFuncGetAttributes(&fa, kernel);
      (void)cudaGetLastError();
      // -1000000 - code; the caller prints the attributes encoded below.
      return -(1000000LL * static_cast<int64_t>(e) + 1000LL * fa.numRegs + fa.maxThreadsPerBlock / 4);
    }
    return n;
  }

  static void
  run(const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView partials,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView next_inject_weight,
      const tvm::ffi::TensorView w_down,
      const tvm::ffi::TensorView w_up,
      const tvm::ffi::TensorView output,
      const tvm::ffi::TensorView normed_output,
      int64_t write_normed,
      const tvm::ffi::TensorView next_partials,
      const tvm::ffi::TensorView mixed,
      const tvm::ffi::TensorView ws_p,
      const tvm::ffi::TensorView ws_ss,
      const tvm::ffi::TensorView ws_t,
      const tvm::ffi::TensorView dbg,
      int64_t use_dbg,
      int64_t rg,
      int64_t flags,
      double eps) {
    using namespace host;
    prepare();
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, HCC_NS::kH}).with_dtype<bf16_t>().with_device(device).verify(block_output).verify(mixed);
    TensorMatcher({M, HCC_NS::kW}).with_dtype<bf16_t>().with_device(device).verify(residual).verify(output);
    TensorMatcher({M, HCC_NS::kHC}).with_dtype<fp32_t>().with_device(device).verify(partials);
    if (write_normed) TensorMatcher({M, HCC_NS::kW}).with_dtype<bf16_t>().with_device(device).verify(normed_output);
    TensorMatcher({HCC_NS::kW}).with_dtype<bf16_t>().with_device(device).verify(norm_weight);
    if constexpr (kNextGate) {
      TensorMatcher({HCC_NS::kHC, HCC_NS::kW}).with_dtype<bf16_t>().with_device(device).verify(next_inject_weight);
      TensorMatcher({M, HCC_NS::kHC}).with_dtype<fp32_t>().with_device(device).verify(next_partials);
    }
    TensorMatcher({HCC_NS::kL, HCC_NS::kW}).with_dtype<bf16_t>().with_device(device).verify(w_down);
    auto LDU = SymbolicSize{"ldu"};
    TensorMatcher({HCC_NS::kW, LDU}).with_dtype<bf16_t>().with_device(device).verify(w_up);
    auto TR = SymbolicSize{"t_rows"};
    TensorMatcher({TR, HCC_NS::kL}).with_dtype<bf16_t>().with_device(device).verify(ws_t);
    auto PN = SymbolicSize{"p_numel"};
    TensorMatcher({PN}).with_dtype<fp32_t>().with_device(device).verify(ws_p);
    auto SN = SymbolicSize{"ss_numel"};
    TensorMatcher({SN}).with_dtype<fp32_t>().with_device(device).verify(ws_ss);
    const auto rows = static_cast<int64_t>(M.unwrap());
    const auto ldu = static_cast<int64_t>(LDU.unwrap());
    RuntimeCheck(rg >= 8 && rg <= HCC_NS::kRG, "hc_boundary_c16: rows per cluster in 8..kRG");
    const int64_t clusters = (rows + rg - 1) / rg;
    RuntimeCheck(static_cast<int64_t>(TR.unwrap()) >= clusters * rg, "hc_boundary_c16: ws_t rows");
    RuntimeCheck(static_cast<int64_t>(PN.unwrap()) >= clusters * HCC_NS::kCS * HCC_NS::kNOut * HCC_NS::kRG, "ws_p too small");
    RuntimeCheck(static_cast<int64_t>(SN.unwrap()) >= clusters * HCC_NS::kCS * HCC_NS::kRG, "ws_ss too small");
    RuntimeCheck(ldu >= HCC_NS::kL && ldu % 8 == 0, "w_up must hold >= 320 columns, 16-byte rows");
    const int64_t grid = clusters * HCC_NS::kCS;
    if (use_dbg) {
      auto DN = SymbolicSize{"dbg_numel"};
      TensorMatcher({DN}).with_dtype<int64_t>().with_device(device).verify(dbg);
      RuntimeCheck(static_cast<int64_t>(DN.unwrap()) >= grid * HCC_NS::kDbgSlots, "trace buffer too small");
    }
    const auto dev = device.unwrap();
    const auto wd_map = HCC_NS::make_map(w_down.data_ptr(), HCC_NS::kW, HCC_NS::kL, HCC_NS::kW * 2, HCC_NS::kBK, 64);
    const auto inj_map = HCC_NS::make_map(kNextGate ? next_inject_weight.data_ptr() : w_down.data_ptr(), HCC_NS::kW,
                                       HCC_NS::kHC, HCC_NS::kW * 2, HCC_NS::kBK, HCC_NS::kNQ);
    const auto wu_map = HCC_NS::make_map(w_up.data_ptr(), ldu, HCC_NS::kW, ldu * 2, HCC_NS::kBK, 128);
    const auto t_map = HCC_NS::make_map(ws_t.data_ptr(), HCC_NS::kL, TR.unwrap(), HCC_NS::kL * 2, HCC_NS::kBK, HCC_NS::kRG);
    const auto rp_map = HCC_NS::make_map(output.data_ptr(), HCC_NS::kW, rows, HCC_NS::kW * 2, HCC_NS::kRpCols, HCC_NS::kRG, false);
    const auto params = HCC_NS::Params{
        .block_output = block_output.data_ptr(),
        .residual = residual.data_ptr(),
        .partials = static_cast<const float*>(partials.data_ptr()),
        .norm_weight = norm_weight.data_ptr(),
        .output = output.data_ptr(),
        .normed_output = write_normed ? normed_output.data_ptr() : nullptr,
        .next_partials = kNextGate ? static_cast<float*>(next_partials.data_ptr()) : nullptr,
        .mixed = mixed.data_ptr(),
        .ws_p = static_cast<float*>(ws_p.data_ptr()),
        .ws_ss = static_cast<float*>(ws_ss.data_ptr()),
        .ws_t = ws_t.data_ptr(),
        .dbg = use_dbg ? static_cast<long long*>(dbg.data_ptr()) : nullptr,
        .rows = static_cast<int>(rows),
        .rg = static_cast<int>(rg),
        .flags = static_cast<int>(flags),
        .eps = static_cast<float>(eps),
    };
    LaunchKernel(static_cast<uint32_t>(grid), HCC_NS::kThreads, dev, kSmem)
        .config({.use_pdl = kUsePDL, .cluster_dim = dim3(HCC_NS::kCS, 1, 1)})(
            kernel, wd_map, inj_map, wu_map, t_map, rp_map, params);
  }
};

}  // namespace sglang
'''


def _c16_source_path(rgv: int, cs: int) -> str:
    import hashlib

    from sglang.kernels.jit.utils.compile.cache import cache_root

    data = (f"#define HCC_RG {rgv}\n#define HCC_CS {cs}\n#define HCC_G {_C16_G}\n#define HCC_FENCE 0\n"
            + HCC_CUDA_SOURCE).encode()
    digest = hashlib.sha256(data).hexdigest()[:16]
    directory = cache_root() / "inline-src"
    path = directory / f"hc_boundary_c{cs}_rg{rgv}_g{_C16_G}-{digest}.cuh"
    if not path.is_file() or path.read_bytes() != data:
        directory.mkdir(parents=True, exist_ok=True)
        staged = directory / f".{path.name}.{os.getpid()}.tmp"
        staged.write_bytes(data)
        os.replace(staged, path)
    return str(path)


@cache_once
def _c16_jit_module(rgv: int, cs: int = 16):
    pdl = is_arch_support_pdl()
    st = f"HcBoundaryCluster{cs}Rg{rgv}G{_C16_G}F0"
    wrappers = [(f"run_{'g' if g else 'x'}", f"{st}<{_b(pdl)}, {_b(g)}>::run") for g in (True, False)]
    wrappers.append(("max_clusters", f"{st}<{_b(pdl)}, true>::max_clusters"))
    return load_jit(
        f"hc_boundary_c{cs}_rg{rgv}_g{_C16_G}",
        str(pdl),
        cuda_files=[_c16_source_path(rgv, cs)],
        cuda_wrappers=wrappers,
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
    )


_c16_workspaces: dict = {}


def _c16_workspace(device: torch.device):
    # per stream: two K23 lanes may run boundaries at once
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (index, torch.cuda.current_stream(index).cuda_stream)
    ws = _c16_workspaces.get(key)
    if ws is None:
        dev = torch.device("cuda", index)
        tok = _C16_MAX_ROWS + _C16_RG_VARIANTS[-1]  # clusters x rg <= rows + rg
        ws = (
            torch.zeros(tok * _C16_CS * _C16_NOUT, dtype=torch.float32, device=dev),
            torch.zeros(tok * _C16_CS, dtype=torch.float32, device=dev),
            torch.zeros((tok, LOWRANK), dtype=torch.bfloat16, device=dev),
        )
        _c16_workspaces[key] = ws
    return ws


_c16_clusters_cache: dict = {}


def _c16_cs() -> int:
    return 8 if _c16_on_lane() else 16


def _c16_clusters(device_index: int) -> int:
    """Clusters resident at once on the current stream (its green context, if any), for this stream's cluster size."""
    stream = torch.cuda.current_stream(device_index).cuda_stream
    cs = _c16_cs()
    key = (device_index, stream, cs)
    n = _c16_clusters_cache.get(key)
    if n is None:
        probe = torch.empty(1, device=f"cuda:{device_index}")
        n = int(_c16_jit_module(_C16_VARIANTS[cs][0], cs).max_clusters(probe, stream))
        _c16_clusters_cache[key] = n
    return n


def _c16_on_lane() -> bool:
    try:
        from sglang.srt.utils.lane_sm import lane_sm_enabled
    except ImportError:
        return False
    return lane_sm_enabled()


def _c16_rows(rows: int, device_index: int) -> bool:
    return (
        _C16_MAX_ROWS > 0
        and max(_C16_MIN_ROWS, 1) <= rows <= _C16_MAX_ROWS
        and (_C16_LANES or not _c16_on_lane())
        and _c16_clusters(device_index) > 0
    )


def _c16_rg(rows: int, device_index: int) -> int:
    per = -(-rows // max(1, _c16_clusters(device_index)))
    per = -(-per // 8) * 8
    return max(8, min(_C16_VARIANTS[_c16_cs()][-1], per))


def _hc_boundary_c16(block_output, residual, *, partials, norm_weight, eps, next_inject_weight, w_down,
                     w_up_permuted, write_normed, flags, trace):
    global _c16_logged
    rows = residual.shape[0]
    device = residual.device
    dev_index = device.index if device.index is not None else torch.cuda.current_device()
    rg = _c16_rg(rows, dev_index)
    next_gate = next_inject_weight is not None
    ws_p, ws_ss, ws_t = _c16_workspace(device)
    out = torch.empty_like(residual)
    normed = torch.empty_like(residual) if write_normed else None
    mixed = torch.empty((rows, HS), dtype=residual.dtype, device=device)
    next_partials = torch.empty((rows, HC), dtype=torch.float32, device=device) if next_gate else None
    if not _c16_logged:
        _c16_logged = True
        logger.info(
            "HC boundary cluster kernel on (K27b): rows %d..%d, %d-CTA clusters (cluster-scope syncs, grouped weight "
            "ring G%d); first rows=%d rg=%d clusters resident=%d next_gate=%s normed=%s",
            max(_C16_MIN_ROWS, 1), _C16_MAX_ROWS, _c16_cs(), _C16_G, rows, rg, _c16_clusters(dev_index), next_gate,
            write_normed,
        )
    cs = _c16_cs()
    rgv = next(v for v in _C16_VARIANTS[cs] if rg <= v)
    getattr(_c16_jit_module(rgv, cs), f"run_{'g' if next_gate else 'x'}")(
        block_output, residual, partials, norm_weight,
        next_inject_weight if next_gate else w_down, w_down, w_up_permuted,
        out, normed if write_normed else out, int(write_normed), next_partials if next_gate else partials, mixed,
        ws_p, ws_ss, ws_t,
        trace if trace is not None else ws_ss, int(trace is not None), int(rg),
        FLAGS_DEFAULT if flags is None else int(flags) & (FLAG_DISCARD | FLAG_TANH),
        float(eps),
    )
    return out, normed, next_partials, mixed
