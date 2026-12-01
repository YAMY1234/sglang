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
    if _KSW_MAX_ROWS:
        ksw_warmup(device)


def grid_for(rows: int) -> int:
    return -(-rows // _ROW_TILE) * _SLICES


@cache_once
def capacity(device_index: int) -> int:
    probe = torch.empty(1, device=f"cuda:{device_index}")
    return int(_jit_module().capacity(probe))


def supported(rows: int, device_index: int) -> bool:
    if rows < _KS_MIN_ROWS and not _lanes():  # whole-GPU threshold; on a lane KS still wins at 128 rows (K23)
        return False
    if _ksw_serves(rows, device_index):
        return True
    return MIN_ROWS <= rows <= MAX_ROWS and grid_for(rows) <= _resident(device_index)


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
    device = residual.device
    dev_index = device.index if device.index is not None else torch.cuda.current_device()
    if _ksw_serves(rows, dev_index):
        return hc_boundary_ksw(
            block_output, residual, partials=partials, norm_weight=norm_weight, eps=eps,
            next_inject_weight=next_inject_weight, w_down=w_down, w_up_permuted=w_up_permuted,
            write_normed=write_normed, flags=flags, trace=trace,
        )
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


# ---------------------------------------------------------------------------------------------- K24: wide boundary
# SGLANG_HC_BOUNDARY_KSW_MAX_ROWS (<= 640; 0 = off): hc_boundary_ksw serves SGLANG_HC_BOUNDARY_KSW_MIN_ROWS (default
# 321) .. this many rows; rows it does not take and the narrow kernel cannot fit (on the current lane) fall back to the
# separate kernels. Same 40 K slices per row tile and the same per-row arithmetic and reduction order as the
# narrow kernel, up to 5 row tiles of up to 128 rows (M = 128 MMAs): every output row is bitwise the narrow kernel's.
_KSW_MAX_ROWS = min(int(os.environ.get("SGLANG_HC_BOUNDARY_KSW_MAX_ROWS", "0")), 640)
# SGLANG_HC_BOUNDARY_KS_MIN_ROWS (default MIN_ROWS = 33): below it the separate kernels serve (faster at few rows on the
# whole GPU; not applied on a lane, where KS still wins at 128 rows).
_KS_MIN_ROWS = max(MIN_ROWS, int(os.environ.get("SGLANG_HC_BOUNDARY_KS_MIN_ROWS", "0")))
_KSW_MIN_ROWS = int(os.environ.get("SGLANG_HC_BOUNDARY_KSW_MIN_ROWS", "0")) or MAX_ROWS + 1
_KSW_RT = 128
_KSW_TILES = 5
_KSW_P_BLOCK = _KSW_RT * (LOWRANK // _SLICES)
_ksw_logged = False

try:  # K23's lane SM count (SGLANG_LANE_SM): grids follow the current stream's green context
    from sglang.srt.utils.lane_sm import device_sm_count as _device_sm_count
    from sglang.srt.utils.lane_sm import lane_key as _lane_key
    from sglang.srt.utils.lane_sm import lane_sm_count as _lane_sm_count
    from sglang.srt.utils.lane_sm import lane_sm_enabled as _lane_sm_enabled
except ImportError:
    _lane_sm_enabled = None


def _lanes() -> bool:
    return _lane_sm_enabled is not None and _lane_sm_enabled()


def _resident(device_index: int) -> int:
    """Narrow-kernel CTAs resident at once on the current stream's lane (the whole device without lanes)."""
    cap = capacity(device_index)
    if _lanes():
        return cap // _device_sm_count(device_index) * _lane_sm_count(device_index)
    return cap


KSW_CUDA_SOURCE = r'''#pragma once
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


namespace hcksw {

// hc_boundary_ks for more rows than 5 x 64 (K24): the same 40 K slices per row tile and the same per-row arithmetic
// and reduction order, but up to 5 row tiles of up to 128 rows each (rows per tile chosen by the host), with M = 128
// MMAs, so the grid stays at <= 200 resident CTAs. Every output row is bitwise what hc_boundary_ks gives that row.
constexpr int kHC = 4;
constexpr int kH = 2560;
constexpr int kW = kHC * kH;
constexpr int kL = 320;
constexpr int kThreads = 512;
constexpr int kRT = 128;               // max token rows per CTA = the MMA M of both GEMMs
constexpr int kKS = 256;               // phase 1: K columns per CTA, inside one branch
constexpr int kS = kW / kKS;           // 40 K slices: CTAs per row tile
constexpr int kSPG = kH / kKS;         // 10 slices per branch
constexpr int kBK = 64;                // K per 128B-swizzled box
constexpr int kKB1 = kKS / kBK;        // 4
constexpr int kKB2 = kL / kBK;         // 5
constexpr int kOB = kL / kS;           // 8 low-rank outputs each CTA reduces
constexpr int kCols2 = kH / kS;        // 64 hidden columns per CTA in phase 3
constexpr int kLog2 = kHC * kCols2;    // 256 permuted up logits: the phase-3 MMA N
constexpr int kMaxRT = 5;
constexpr int kMaxRows = kMaxRT * kRT; // 640
constexpr int kNQ = 16;                // phase-1 MMA rows past the low rank: 4 next gate rows, 12 zero rows (N % 16)
constexpr int kWBox1 = (kL + kNQ) * 128;  // one 64-column box of the W_down slice and the next gate rows (43008)
constexpr int kWSlots1 = 3;            // W_down boxes resident; box 3 reuses slot 0 once box 0's MMAs are done
constexpr int kWBox2 = kLog2 * 128;    // one 64-column box of the W_up tile (32768)
constexpr int kWSlots2 = 4;            // W_up boxes resident; box 4 reuses slot 0 once box 0's MMAs are done
constexpr int kXBox = kRT * 128;       // one 64-column box of a 128-row operand (16384)
constexpr int kOffX = kWSlots1 * kWBox1;               // 129024: phase-1 x, 4 boxes
constexpr int kOffT = kWSlots2 * kWBox2;               // 131072: phase-3 t, 5 boxes
constexpr int kPool = kOffT + kKB2 * kXBox;            // 212992
static_assert(kOffX % 1024 == 0 && kOffT % 1024 == 0 && kWBox1 % 1024 == 0, "1024-byte aligned operand boxes");
static_assert(kOffX + kKB1 * kXBox <= kPool, "phase-1 operands fit the pool");
constexpr int kTmemCols = 512;
constexpr int kPBlock = kRT * kOB;     // floats per (row tile, source slice, output block)

constexpr int kCtrP = 0;
constexpr int kCtrT = 8;
constexpr int kCtrExit = 16;
constexpr int kCtrSize = 32;
constexpr int kDbgSlots = 16;
constexpr int kSmemCap = 232448;

struct Params {
  const void* block_output;        // [M, H]
  const void* residual;            // [M, W]
  const float* partials;           // [M, HC] this read's gate dot totals
  const void* norm_weight;         // [W] the next read's per-branch norm weight
  const void* next_inject_weight;  // [HC, W] (kNextGate)
  void* output;                    // [M, W] combined streams
  void* normed_output;             // [M, W] (kWriteNormed)
  float* next_partials;            // [M, HC] (kNextGate)
  void* mixed;                     // [M, H]
  float* ws_p;                     // [kMaxRT][kS src][kS block][kOB][kRT] down partials
  float* ws_ss;                    // [kMaxRT][kS][kRT] sums of squares
  float* ws_q;                     // [kMaxRT][kS][kRT][kHC] next gate partial dots
  void* ws_t;                      // [kMaxRows, kL] bf16 silu'd low-rank activations
  int* ctr;                        // [kCtrSize]
  long long* dbg;                  // optional [grid, kDbgSlots]
  int rows;
  int rt_rows;                     // rows per tile (<= kRT)
  int flags;
  float eps;
};

constexpr int kFlagDiscard = 1;
constexpr int kFlagTanh = 2;

struct alignas(1024) Smem {
  alignas(1024) uint8_t pool[kPool];
  float wn2[kHC][kCols2];
  float rs[kRT][kHC];
  alignas(16) bf16_t tb[kRT][kOB];
  uint64_t w_full;    // W_down boxes 0-2
  uint64_t w3_full;   // W_down box 3 (slot 0)
  uint64_t w0_free;   // box-0 down MMAs done
  uint64_t d1_full;   // low-rank outputs [0, 256)
  uint64_t d1b_full;  // low-rank outputs [256, 320) and the next gate dots
  uint64_t wu_full;   // W_up boxes 0-3
  uint64_t wu4_full;  // W_up box 4 (slot 0)
  uint64_t u0_free;   // box-0 up MMAs done
  uint64_t t_full;
  uint64_t d2_full;   // logits [0, 128)
  uint64_t d2b_full;  // logits [128, 256)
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

// ---------------------------------------------------------------------------------------------- kernel
// CTA (rt, s): token rows [rt_rows rt, rt_rows (rt + 1)), K slice [256 s, 256 s + 256) inside branch s / 10. Phases as
// hc_boundary_ks (combine + down MMA, fixed-order partial reduction + silu, up MMA + gated mean), with M = 128 MMAs over
// a zero-padded row tile. Every CTA of a row tile must be resident at once (the host checks the grid).
template <bool kUsePDL, bool kNextGate, bool kWriteNormed>
__global__ __launch_bounds__(kThreads, 1) void hc_boundary_ksw_kernel(
    const __grid_constant__ CUtensorMap wd_map,
    const __grid_constant__ CUtensorMap wu_map,
    const __grid_constant__ CUtensorMap t_map,
    const __grid_constant__ CUtensorMap inj_map,
    const Params __grid_constant__ p) {
  using namespace device;
  using Float2 = packed_t<bf16_t>;
  extern __shared__ __align__(1024) uint8_t hcksw_smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(hcksw_smem_raw + ((1024u - (smem_u32(hcksw_smem_raw) & 1023u)) & 1023u));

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
  const int RTR = p.rt_rows;
  const int row0 = rt * RTR;
  constexpr uint32_t kW1Bytes = kNextGate ? kWBox1 : kL * 128;
  uint8_t* const pool = sm.pool;

  if (tid == 0) trace(p, 0);
  if (warp == 0) {
    tc_alloc(smem_u32(&sm.taddr), kTmemCols);
    tc_relinquish();
  } else if (warp == 1 && lane == 0) {
    device::ptx::mbar_init(&sm.w_full, 1);
    device::ptx::mbar_init(&sm.w3_full, 1);
    device::ptx::mbar_init(&sm.w0_free, 1);
    device::ptx::mbar_init(&sm.d1_full, 1);
    device::ptx::mbar_init(&sm.d1b_full, 1);
    device::ptx::mbar_init(&sm.wu_full, 1);
    device::ptx::mbar_init(&sm.wu4_full, 1);
    device::ptx::mbar_init(&sm.u0_free, 1);
    device::ptx::mbar_init(&sm.t_full, 1);
    device::ptx::mbar_init(&sm.d2_full, 1);
    device::ptx::mbar_init(&sm.d2b_full, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    prefetch_tensormap(&wd_map);
    prefetch_tensormap(&wu_map);
    prefetch_tensormap(&t_map);
    if constexpr (kNextGate) prefetch_tensormap(&inj_map);
    // W_down boxes 0-2 now (not the producer's output); box 3 into L2, loaded into slot 0 after box 0's MMAs.
    device::ptx::mbar_arrive_expect_tx(&sm.w_full, kWSlots1 * kW1Bytes);
    for (int kb = 0; kb < kWSlots1; ++kb) {
      uint8_t* w = pool + kb * kWBox1;
      tma_2d(smem_u32(w), &wd_map, k0 + kb * kBK, 0, &sm.w_full);
      tma_2d(smem_u32(w + kL * 64), &wd_map, k0 + kb * kBK, kL / 2, &sm.w_full);
      if constexpr (kNextGate) tma_2d(smem_u32(w + kL * 128), &inj_map, k0 + kb * kBK, 0, &sm.w_full);
    }
    prefetch_l2_2d(&wd_map, k0 + 3 * kBK, 0);
    prefetch_l2_2d(&wd_map, k0 + 3 * kBK, kL / 2);
    for (int kb = 0; kb < kKB2; ++kb) prefetch_l2_2d(&wu_map, kb * kBK, s * kLog2);
  }
  const bf16_t* nw = static_cast<const bf16_t*>(p.norm_weight);
  if (tid < kHC * kCols2) {
    const int g = tid / kCols2, c = tid % kCols2;
    sm.wn2[g][c] = 1.0f + __bfloat162float(nw[g * kH + s * kCols2 + c]);
  }
  const int prow = tid >> 3;  // phase 1: row of the tile (and prow + 64)
  const int cg = tid & 7;     // phase 1: 16-byte chunks cg + 8 i of the slice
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

  // ---- phase 1: combine, sums of squares, down operand (rows prow and prow + 64 of the tile)
  {
    constexpr int64_t kHcCount = kHC;
    Vec8 r_vec[2][kKB1], y_vec[2][kKB1];
    float a[2] = {0.0f, 0.0f};
    bool valid[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int rr = prow + 64 * h;
      const int m = row0 + rr;
      valid[h] = rr < RTR && m < R;
      if (valid[h]) {
        const auto rp = reinterpret_cast<const Vec8*>(static_cast<const bf16_t*>(p.residual) +
                                                      static_cast<int64_t>(m) * kW + k0);
        const auto yp = reinterpret_cast<const Vec8*>(static_cast<const bf16_t*>(p.block_output) +
                                                      static_cast<int64_t>(m) * kH + kh0);
#pragma unroll
        for (int i = 0; i < kKB1; ++i) {
          r_vec[h][i] = rp[cg + 8 * i];
          y_vec[h][i] = yp[cg + 8 * i];
        }
        const float total = p.partials[static_cast<int64_t>(m) * kHcCount + branch];
        a[h] = 2.0f / (1.0f + math::exp(-total / kHcCount));
      }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int rr = prow + 64 * h;
      const int m = row0 + rr;
      float ss = 0.0f;
      const auto out_ptr =
          reinterpret_cast<Vec8*>(static_cast<bf16_t*>(p.output) + static_cast<int64_t>(m) * kW + k0);
#pragma unroll
      for (int i = 0; i < kKB1; ++i) {
        Vec8 xw_vec;
        if (valid[h]) {
          Vec8 out_vec;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const auto [rx, ry] = cast<fp32x2_t>(r_vec[h][i][e]);
            const auto [yx, yy] = cast<fp32x2_t>(y_vec[h][i][e]);
            out_vec[e] = cast<Float2>(fp32x2_t{rx + a[h] * yx, ry + a[h] * yy});
          }
          out_ptr[cg + 8 * i] = out_vec;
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
        *reinterpret_cast<Vec8*>(pool + kOffX + i * kXBox + rr * 128 + ((cg ^ (rr & 7)) << 4)) = xw_vec;
      }
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      if (cg == 0 && rr < RTR) p.ws_ss[(static_cast<int64_t>(rt) * kS + s) * kRT + rr] = ss;
    }
  }
  fence_proxy_async_shared();
  __syncthreads();
  if (tid == 0) trace(p, 2);

  if (warp == 0) {
    if (lane == 0) {
      device::ptx::mbar_wait_parity(&sm.w_full, 0);
      trace(p, 3);
      tc_fence_after();
      constexpr uint32_t idesc_a = idesc_bf16(kRT, 256);
      constexpr uint32_t idesc_b = idesc_bf16(kRT, kL - 256 + (kNextGate ? kNQ : 0));
      // Per output, K boxes 0, 1, 2, 3 in order (hc_boundary_ks' order); outputs [0, 256) and [256, ...) interleaved
      // per box so slot 0 frees after box 0.
#pragma unroll
      for (int kb = 0; kb < kKB1; ++kb) {
        if (kb == kKB1 - 1) {
          device::ptx::mbar_wait_parity(&sm.w3_full, 0);
          tc_fence_after();
        }
        const int slot = kb == kKB1 - 1 ? 0 : kb;
        const uint64_t dx = smem_desc(smem_u32(pool + kOffX + kb * kXBox));
        const uint64_t dw = smem_desc(smem_u32(pool + slot * kWBox1));
        const uint64_t dw2 = smem_desc(smem_u32(pool + slot * kWBox1 + 256 * 128));
#pragma unroll
        for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr, dx + 2 * k, dw + 2 * k, idesc_a, (kb | k) != 0);
        if (kb == kKB1 - 1) tc_commit(&sm.d1_full);
#pragma unroll
        for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr + 256, dx + 2 * k, dw2 + 2 * k, idesc_b, (kb | k) != 0);
        if (kb == 0) tc_commit(&sm.w0_free);
      }
      tc_commit(&sm.d1b_full);
    }
    __syncwarp();
  } else if (warp == 1) {
    if (lane == 0) {
      // Slot 0 is free once box 0's MMAs are done: W_down box 3 into it.
      device::ptx::mbar_wait_parity(&sm.w0_free, 0);
      device::ptx::mbar_arrive_expect_tx(&sm.w3_full, kW1Bytes);
      tma_2d(smem_u32(pool), &wd_map, k0 + 3 * kBK, 0, &sm.w3_full);
      tma_2d(smem_u32(pool + kL * 64), &wd_map, k0 + 3 * kBK, kL / 2, &sm.w3_full);
      if constexpr (kNextGate) tma_2d(smem_u32(pool + kL * 128), &inj_map, k0 + 3 * kBK, 0, &sm.w3_full);
      // The W_down slots and x are free once the down MMAs are done: this CTA's W_up boxes 0-3.
      device::ptx::mbar_wait_parity(&sm.d1b_full, 0);
      device::ptx::mbar_arrive_expect_tx(&sm.wu_full, kWSlots2 * kWBox2);
      for (int kb = 0; kb < kWSlots2; ++kb) {
        tma_2d(smem_u32(pool + kb * kWBox2), &wu_map, kb * kBK, s * kLog2, &sm.wu_full);
      }
    }
    __syncwarp();
  }

  // ---- drain 1: TMEM lane = row of the tile; warp band (warp % 4) holds rows [32 band, +32); quarter warp / 4 takes
  // outputs [80 q, 80 q + 80) to ws_p[rt][s][output block][output % 8][row]; quarter 3 also the next gate dots.
  {
    const int band = warp & 3;
    const int quarter = warp >> 2;
    const int row = band * 32 + lane;
    device::ptx::mbar_wait_parity(quarter == 3 ? &sm.d1b_full : &sm.d1_full, 0);
    if (tid == 128) trace(p, 4);
    tc_fence_after();
    const bool live = band * 32 < RTR;  // warp-uniform: any row of this band in the tile
    const bool st_ok = row < RTR && row0 + row < R;
    if (live) {
      const uint32_t tb = taddr + ((band * 32) << 16);
      uint32_t v[80];
      tc_ld_x32(tb + quarter * 80, v);
      tc_ld_x32(tb + quarter * 80 + 32, v + 32);
      tc_ld_x16(tb + quarter * 80 + 64, v + 64);
      uint32_t qv[8];
      if (kNextGate && quarter == 3) tc_ld_x8(tb + kL, qv);
      tc_wait_ld();
      if (tid == 128) trace(p, 5);
      float* dst = p.ws_p + ((static_cast<int64_t>(rt) * kS + s) * kS + quarter * 10) * kPBlock + row;
      if (st_ok) {
#pragma unroll
        for (int j = 0; j < 80; ++j) dst[(j >> 3) * kPBlock + (j & 7) * kRT] = __uint_as_float(v[j]);
        if (kNextGate && quarter == 3) {
          *reinterpret_cast<float4*>(p.ws_q + ((static_cast<int64_t>(rt) * kS + s) * kRT + row) * kHC) =
              make_float4(__uint_as_float(qv[0]), __uint_as_float(qv[1]), __uint_as_float(qv[2]),
                          __uint_as_float(qv[3]));
        }
      }
    }
    tc_fence_before();
  }
  __syncthreads();
  if (tid == 0) {
    trace(p, 6);
    signal_add(&p.ctr[kCtrP + rt], 1);
  }

  // ---- phase 2: reduce outputs [8 s, 8 s + 8) of the row tile in a fixed order
  if (tid == 0) wait_ge(&p.ctr[kCtrP + rt], kS);
  __syncthreads();
  (void)ld_acquire(&p.ctr[kCtrP + rt]);
  if (tid == 0) trace(p, 7);
  {
    // Inverse RMS: thread = (row tid % 128, branch tid / 128), hc_boundary_ks' order.
    const int row = tid & (kRT - 1);
    const int g = tid >> 7;
    if (row < RTR) {
      float sv[kSPG];
      const float* ssrc = p.ws_ss + (static_cast<int64_t>(rt) * kS + g * kSPG) * kRT + row;
#pragma unroll
      for (int j = 0; j < kSPG; ++j) sv[j] = __ldcg(ssrc + j * kRT);
      float tot_ss = sv[0];
#pragma unroll
      for (int j = 1; j < kSPG; ++j) tot_ss += sv[j];
      constexpr int64_t kHiddenSize = kH;
      sm.rs[row][g] = math::rsqrt(tot_ss / kHiddenSize + p.eps);
    }
  }
  {
    // Thread = (row tid % 128, outputs o8 = tid / 128 and o8 + 4): a warp reads 32 consecutive rows of one plane.
    const int row = tid & (kRT - 1);
    const int o8a = tid >> 7;
    constexpr int64_t kSrcStride = static_cast<int64_t>(kS) * kPBlock;
    float pv[2][kS];
    if (row < RTR) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float* src = p.ws_p + ((static_cast<int64_t>(rt) * kS) * kS + s) * kPBlock + (o8a + 4 * h) * kRT + row;
#pragma unroll
        for (int j = 0; j < kS; ++j) pv[h][j] = __ldcg(src + j * kSrcStride);
      }
    }
    __syncthreads();  // rs
    if (row < RTR) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float tot = 0.0f;
#pragma unroll
        for (int g = 0; g < kHC; ++g) {
          float gs = pv[h][g * kSPG];
#pragma unroll
          for (int j = 1; j < kSPG; ++j) gs = __fadd_rn(gs, pv[h][g * kSPG + j]);
          tot = __fmaf_rn(sm.rs[row][g], gs, tot);
        }
        const float v = __fmul_rn(tot, 0.25f);
        const float sig = __frcp_rn(__fadd_rn(expf(-v), 1.0f));
        sm.tb[row][o8a + 4 * h] = __float2bfloat16_rn(__fmul_rn(v, sig));
      }
    }
  }
  __syncthreads();
  if (tid < RTR && row0 + tid < R) {
    *reinterpret_cast<uint4*>(static_cast<bf16_t*>(p.ws_t) + static_cast<int64_t>(row0 + tid) * kL + s * kOB) =
        *reinterpret_cast<const uint4*>(&sm.tb[tid][0]);
  }
  fence_proxy_async_global();
  __syncthreads();
  if (tid == 0) {
    trace(p, 8);
    signal_add(&p.ctr[kCtrT + rt], 1);
  }
  if constexpr (kNextGate) {
    constexpr int kQPerCta = (kRT * kHC + kS - 1) / kS;  // 13
    const int pi = s * kQPerCta + tid;
    if (tid < kQPerCta && pi < RTR * kHC) {
      const int row = pi >> 2;
      const int g2 = pi & 3;
      const int m = row0 + row;
      const float* src = p.ws_q + (static_cast<int64_t>(rt) * kS) * kRT * kHC + row * kHC + g2;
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
    // Each warp drops the 128-byte runs it read in phase 2 (its 32 rows of planes o8a and o8a + 4, 40 sources).
    const int rbase = (tid & (kRT - 1)) & ~31;
    const int o8a = tid >> 7;
    if (rbase < RTR) {
      for (int j = lane; j < 2 * kS; j += 32) {
        const int h = j / kS, src = j % kS;
        discard_l2(p.ws_p + ((static_cast<int64_t>(rt) * kS + src) * kS + s) * kPBlock + (o8a + 4 * h) * kRT + rbase);
      }
    }
  }
  if (tid == 64) trace(p, 14);
  device::PDLTriggerSecondary<kUsePDL>();

  // ---- phase 3: mix up and gated mean
  if (warp == 2 && lane == 0) {
    wait_ge(&p.ctr[kCtrT + rt], kS);
    trace(p, 9);
    fence_proxy_async_global();
    device::ptx::mbar_arrive_expect_tx(&sm.t_full, kKB2 * RTR * 128);
    for (int kb = 0; kb < kKB2; ++kb) {
      tma_2d(smem_u32(pool + kOffT + kb * kXBox), &t_map, kb * kBK, row0, &sm.t_full);
    }
    // Slot 0 is free once box 0's up MMAs are done: W_up box 4 into it.
    device::ptx::mbar_wait_parity(&sm.u0_free, 0);
    device::ptx::mbar_arrive_expect_tx(&sm.wu4_full, kWBox2);
    tma_2d(smem_u32(pool), &wu_map, 4 * kBK, s * kLog2, &sm.wu4_full);
  } else if (warp == 0 && lane == 0) {
    device::ptx::mbar_wait_parity(&sm.wu_full, 0);
    device::ptx::mbar_wait_parity(&sm.t_full, 0);
    trace(p, 10);
    tc_fence_after();
    constexpr uint32_t idesc = idesc_bf16(kRT, kLog2 / 2);
    // Per logit, K boxes 0..4 in order (hc_boundary_ks' order); the two halves interleaved per box.
#pragma unroll
    for (int kb = 0; kb < kKB2; ++kb) {
      if (kb == kKB2 - 1) {
        device::ptx::mbar_wait_parity(&sm.wu4_full, 0);
        tc_fence_after();
      }
      const int slot = kb == kKB2 - 1 ? 0 : kb;
      const uint64_t dt = smem_desc(smem_u32(pool + kOffT + kb * kXBox));
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const uint64_t dw = smem_desc(smem_u32(pool + slot * kWBox2 + half * (kLog2 / 2) * 128));
#pragma unroll
        for (int k = 0; k < kBK / 16; ++k) {
          tc_mma(taddr + half * (kLog2 / 2), dt + 2 * k, dw + 2 * k, idesc, (kb | k) != 0);
        }
        if (kb == kKB2 - 1) tc_commit(half == 0 ? &sm.d2_full : &sm.d2b_full);
      }
      if (kb == 0) tc_commit(&sm.u0_free);
    }
  }
  __syncwarp();
  {
    // Thread = row 32 band + lane, hidden columns [64 s + 16 q, + 16) of each branch.
    const int band = warp & 3;
    const int quarter = warp >> 2;
    const int row = band * 32 + lane;
    const int m = row0 + row;
    const bool live = row < RTR && m < R;
    const bool band_live = band * 32 < RTR;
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
    device::ptx::mbar_wait_parity(quarter < 2 ? &sm.d2_full : &sm.d2b_full, 0);
    tc_fence_after();
    if (tid == 128) trace(p, 11);
    bf16_t* out = static_cast<bf16_t*>(p.mixed) + static_cast<int64_t>(m) * kH + jc0;
    if (band_live) {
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
              sg[g] = use_tanh ? sigmoid_tanh(logit) : sigmoid_triton(logit);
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
    }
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
      const int n_rt = G / kS;
      for (int i = 0; i < n_rt; ++i) {
        p.ctr[kCtrP + i] = 0;
        p.ctr[kCtrT + i] = 0;
      }
      p.ctr[kCtrExit] = 0;
      __threadfence();
    }
  }
}

// ---------------------------------------------------------------------------------------------- host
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
  host::RuntimeCheck(res == CUDA_SUCCESS, "hc_boundary_ksw: cuTensorMapEncodeTiled failed");
  return map;
}

}  // namespace hcksw

template <bool kUsePDL, bool kNextGate, bool kWriteNormed>
struct HcBoundaryKswKernel {
  static constexpr auto kernel = hcksw::hc_boundary_ksw_kernel<kUsePDL, kNextGate, kWriteNormed>;
  static constexpr int kSmem = sizeof(hcksw::Smem) + 1024;
  static_assert(kSmem <= hcksw::kSmemCap, "shared memory");

  static int resident_ctas() {
    static int cached = 0;
    if (cached == 0) {
      host::RuntimeCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) == cudaSuccess,
                         "hc_boundary_ksw: smem attribute");
      int per_sm = 0;
      host::RuntimeCheck(
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, hcksw::kThreads, kSmem) == cudaSuccess,
          "hc_boundary_ksw: occupancy");
      int dev = 0, sms = 0;
      host::RuntimeCheck(cudaGetDevice(&dev) == cudaSuccess, "hc_boundary_ksw: device");
      host::RuntimeCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess,
                         "hc_boundary_ksw: SM count");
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
      int64_t rt_rows,
      int64_t flags,
      double eps) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, hcksw::kH}).with_dtype<bf16_t>().with_device(device).verify(block_output).verify(mixed);
    TensorMatcher({M, hcksw::kW}).with_dtype<bf16_t>().with_device(device).verify(residual).verify(output);
    if constexpr (kWriteNormed) {
      TensorMatcher({M, hcksw::kW}).with_dtype<bf16_t>().with_device(device).verify(normed_output);
    }
    TensorMatcher({M, hcksw::kHC}).with_dtype<fp32_t>().with_device(device).verify(partials);
    TensorMatcher({hcksw::kW}).with_dtype<bf16_t>().with_device(device).verify(norm_weight);
    if constexpr (kNextGate) {
      TensorMatcher({hcksw::kHC, hcksw::kW}).with_dtype<bf16_t>().with_device(device).verify(next_inject_weight);
      TensorMatcher({M, hcksw::kHC}).with_dtype<fp32_t>().with_device(device).verify(next_partials);
    }
    TensorMatcher({hcksw::kL, hcksw::kW}).with_dtype<bf16_t>().with_device(device).verify(w_down);
    auto LDU = SymbolicSize{"ldu"};
    TensorMatcher({hcksw::kW, LDU}).with_dtype<bf16_t>().with_device(device).verify(w_up);
    TensorMatcher({hcksw::kMaxRT * hcksw::kS * hcksw::kS * hcksw::kPBlock}).with_dtype<fp32_t>().with_device(device).verify(
        ws_p);
    TensorMatcher({hcksw::kMaxRT * hcksw::kS * hcksw::kRT}).with_dtype<fp32_t>().with_device(device).verify(ws_ss);
    TensorMatcher({hcksw::kMaxRT * hcksw::kS * hcksw::kRT * hcksw::kHC}).with_dtype<fp32_t>().with_device(device).verify(
        ws_q);
    TensorMatcher({hcksw::kMaxRows, hcksw::kL}).with_dtype<bf16_t>().with_device(device).verify(ws_t);
    TensorMatcher({hcksw::kCtrSize}).with_dtype<int32_t>().with_device(device).verify(ctr);
    const auto rows = static_cast<int64_t>(M.unwrap());
    const auto ldu = static_cast<int64_t>(LDU.unwrap());
    RuntimeCheck(rt_rows >= 8 && rt_rows <= hcksw::kRT && rt_rows % 8 == 0, "hc_boundary_ksw: rt_rows in 8..128, % 8");
    const int64_t n_rt = (rows + rt_rows - 1) / rt_rows;
    RuntimeCheck(rows >= 1 && n_rt <= hcksw::kMaxRT, "hc_boundary_ksw: at most 5 row tiles");
    RuntimeCheck(ldu >= hcksw::kL && ldu % 8 == 0, "w_up must hold >= 320 columns, 16-byte rows");
    const int64_t grid = n_rt * hcksw::kS;
    if (use_dbg) {
      auto DN = SymbolicSize{"dbg_numel"};
      TensorMatcher({DN}).with_dtype<int64_t>().with_device(device).verify(dbg);
      RuntimeCheck(static_cast<int64_t>(DN.unwrap()) >= grid * hcksw::kDbgSlots, "trace buffer too small");
    }
    RuntimeCheck(grid <= resident_ctas(), "hc_boundary_ksw: the grid would not be resident at once");
    const auto dev = device.unwrap();

    const auto wd_map = hcksw::make_map(w_down.data_ptr(), hcksw::kW, hcksw::kL, hcksw::kW * 2, hcksw::kBK, hcksw::kL / 2);
    const auto wu_map = hcksw::make_map(w_up.data_ptr(), ldu, hcksw::kW, ldu * 2, hcksw::kBK, hcksw::kLog2);
    const auto t_map = hcksw::make_map(ws_t.data_ptr(), hcksw::kL, rows, hcksw::kL * 2, hcksw::kBK,
                                       static_cast<uint32_t>(rt_rows));
    const auto inj_map = hcksw::make_map(kNextGate ? next_inject_weight.data_ptr() : w_down.data_ptr(), hcksw::kW,
                                         hcksw::kHC, hcksw::kW * 2, hcksw::kBK, hcksw::kNQ);
    const auto params = hcksw::Params{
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
        .rt_rows = static_cast<int>(rt_rows),
        .flags = static_cast<int>(flags),
        .eps = static_cast<float>(eps),
    };
    LaunchKernel(static_cast<uint32_t>(grid), hcksw::kThreads, dev, kSmem)
        .config({.use_pdl = kUsePDL})(kernel, wd_map, wu_map, t_map, inj_map, params);
  }
};

}  // namespace sglang
'''


def _ksw_source_path() -> str:
    import hashlib

    from sglang.kernels.jit.utils.compile.cache import cache_root

    data = KSW_CUDA_SOURCE.encode()
    digest = hashlib.sha256(data).hexdigest()[:16]
    directory = cache_root() / "inline-src"
    path = directory / f"hc_boundary_ksw-{digest}.cuh"
    if not path.is_file() or path.read_bytes() != data:
        directory.mkdir(parents=True, exist_ok=True)
        staged = directory / f".{path.name}.{os.getpid()}.tmp"
        staged.write_bytes(data)
        os.replace(staged, path)
    return str(path)


@cache_once
def _ksw_jit_module() -> Module:
    pdl = is_arch_support_pdl()
    wrappers = [
        (_name(g, n), f"HcBoundaryKswKernel<{_b(pdl)}, {_b(g)}, {_b(n)}>::run")
        for g in (True, False)
        for n in (True, False)
    ]
    wrappers.append(("capacity", f"HcBoundaryKswKernel<{_b(pdl)}, true, true>::capacity"))
    return load_jit(
        "hc_boundary_ksw",
        str(pdl),
        cuda_files=[_ksw_source_path()],
        cuda_wrappers=wrappers,
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
    )


_ksw_workspaces: dict = {}


def _ksw_workspace(device: torch.device):
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = _lane_key(index) if _lanes() else index  # two lanes may run boundaries at once
    ws = _ksw_workspaces.get(key)
    if ws is None:
        dev = torch.device("cuda", index)
        ws = (
            torch.empty(_KSW_TILES * _SLICES * _SLICES * _KSW_P_BLOCK, dtype=torch.float32, device=dev),
            torch.empty(_KSW_TILES * _SLICES * _KSW_RT, dtype=torch.float32, device=dev),
            torch.empty(_KSW_TILES * _SLICES * _KSW_RT * HC, dtype=torch.float32, device=dev),
            torch.zeros((_KSW_TILES * _KSW_RT, LOWRANK), dtype=torch.bfloat16, device=dev),
            torch.zeros(_CTR_SIZE, dtype=torch.int32, device=dev),
        )
        _ksw_workspaces[key] = ws
    return ws


@cache_once
def ksw_capacity(device_index: int) -> int:
    probe = torch.empty(1, device=f"cuda:{device_index}")
    return int(_ksw_jit_module().capacity(probe))


def ksw_tile_rows(rows: int, device_index: int) -> int:
    """Rows per tile for one launch on the current lane (a multiple of 8, <= 128), or 0 if the rows do not fit."""
    cap = ksw_capacity(device_index)
    if _lanes():
        cap = cap // _device_sm_count(device_index) * _lane_sm_count(device_index)
    tiles = min(_KSW_TILES, cap // _SLICES)
    if tiles < 1:
        return 0
    per = -(-rows // tiles)
    per = -(-per // 8) * 8
    return per if per <= _KSW_RT else 0


def _ksw_serves(rows: int, device_index: int) -> bool:
    if not (_KSW_MAX_ROWS and max(MIN_ROWS, _KSW_MIN_ROWS) <= rows <= _KSW_MAX_ROWS):
        return False
    return ksw_tile_rows(rows, device_index) > 0


def ksw_warmup(device: Optional[torch.device] = None) -> None:
    _ksw_jit_module()
    _ksw_workspace(device if device is not None else torch.device("cuda", torch.cuda.current_device()))


def hc_boundary_ksw(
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
    """hc_boundary_ks' contract for up to 640 rows in one launch (rows per tile from ksw_tile_rows)."""
    global _ksw_logged
    rows = residual.shape[0]
    device = residual.device
    dev_index = device.index if device.index is not None else torch.cuda.current_device()
    rt_rows = ksw_tile_rows(rows, dev_index)
    if not rt_rows:
        raise ValueError(f"hc_boundary_ksw: {rows} rows do not fit one resident grid")
    next_gate = next_inject_weight is not None
    ws_p, ws_ss, ws_q, ws_t, ctr = _ksw_workspace(device)
    out = torch.empty_like(residual)
    normed = torch.empty_like(residual) if write_normed else None
    mixed = torch.empty((rows, HS), dtype=residual.dtype, device=device)
    next_partials = torch.empty((rows, HC), dtype=torch.float32, device=device) if next_gate else None
    if not _ksw_logged:
        _ksw_logged = True
        logger.info(
            "HC boundary KSW on: rows %d..%d (from %d) in one launch, up to %d tiles of <= %d rows; first rows=%d "
            "rows/tile=%d grid=%d next_gate=%s normed=%s",
            MIN_ROWS, _KSW_MAX_ROWS, _KSW_MIN_ROWS, _KSW_TILES, _KSW_RT, rows, rt_rows,
            -(-rows // rt_rows) * _SLICES, next_gate, write_normed,
        )
    getattr(_ksw_jit_module(), _name(next_gate, write_normed))(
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
        int(rt_rows),
        FLAGS_DEFAULT if flags is None else int(flags) & (FLAG_DISCARD | FLAG_TANH),
        float(eps),
    )
    return out, normed, next_partials, mixed
