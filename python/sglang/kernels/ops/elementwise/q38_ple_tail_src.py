"""CUDA source of the fused PLE verify tail (GLUE9 G8-B, SGLANG_GLUE9_PLE_TAIL).

Kept as a Python string so the module ships with the Python sources; q38_ple_tail
writes it to a content-addressed file under the JIT cache root before compiling.
"""

CUDA_SOURCE = r'''#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/tile.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {

/**
 * \brief The Qwen4 PLE target-verify tail in one kernel, bit-identical to the stock chain
 *
 *   gated  = _qwen4_gate_reduce_kernel(key, query, value)        (Triton, PTX replayed op by op)
 *   x      = grouped_gemma_rmsnorm(gated, conv_norm_w)           (same source arithmetic)
 *   out    = _qwen4_verify_conv_one_kernel(x, gated, conv_w, state, ...)   (+ its intermediate windows)
 *   hidden = residual + out                                      (torch BF16 add)
 *   normed = grouped_gemma_rmsnorm(hidden, hc_norm_w)            (the next read's hc_norm)
 *
 * One 640-thread CTA per (request, branch, verify row); the 4 rows of a (request, branch) form a
 * cluster. Thread t owns columns [4 t, 4 t + 4) of its branch. Every reduction keeps the stock
 * kernel's order: the gate dot as the Triton kernel's f32x2 tree, lanes 16..1 and warps (0 + 2) + (1 + 3);
 * both grouped norms as grouped_gemma_rmsnorm's 160 threads of 16 columns (gathered per 4 threads).
 * Conv taps from earlier rows (dilation 3 < 4 rows) are read from the row CTA's shared memory over
 * DSMEM; each row CTA writes its own intermediate window.
 */
struct Q38PleTailParams {
  const bf16_t* key;          // [T, 4 * 2560]
  const bf16_t* query;        // [T, 4 * 2560]
  const bf16_t* value;        // [T, 2560]
  const bf16_t* residual;     // [T, 4 * 2560]
  const bf16_t* conv_norm_w;  // [4 * 2560]
  const bf16_t* hc_norm_w;    // [4 * 2560]
  const bf16_t* conv_w;       // [4 * 2560, 1, 4] contiguous
  const bf16_t* state;        // [slots, 4 * 2560, 9], [C, 9] rows contiguous
  const void* state_indices;  // [R] int32 / int64
  const uint8_t* valid;       // [T] bool
  bf16_t* intermediate;       // [>= R, >= 4, 4 * 2560, 9] windows, [C, 9] contiguous; nullptr: none
  bf16_t* hidden_out;         // [T, 4 * 2560]
  bf16_t* normed_out;         // [T, 4 * 2560]
  int64_t state_stride0;
  int64_t index_stride;
  int64_t cache_stride0;
  int64_t cache_stride1;
  float conv_eps;
  float hc_eps;
  int32_t index64;
  int32_t probe;  // rig only: != 0 returns right after the PDL wait (launch-chain cost)
};

namespace q38_ple_tail_detail {

constexpr uint32_t kHc = 4;
constexpr int64_t kGroupSize = 2560;
constexpr int64_t kRow = kHc * kGroupSize;
constexpr uint32_t kWidth = 4;
constexpr uint32_t kKsize = 4;
constexpr uint32_t kDil = 3;
constexpr uint32_t kState = (kKsize - 1) * kDil;
constexpr uint32_t kThreads = 640;  // 4 columns per thread
constexpr uint32_t kVThreads = 160;  // grouped_gemma_rmsnorm's threads (16 columns each)
constexpr uint32_t kVWarps = kVThreads / 32;
constexpr uint32_t kGateThreads = 128;
static_assert(kThreads * 4 == kGroupSize, "4 columns per thread cover a branch");
static_assert(kVThreads * 16 == kGroupSize, "the stock norm's 16 columns per thread");

using Float2 = packed_t<bf16_t>;

// sglang.kernels.numerics.round_bf16_to_fp32 (the Triton kernels' explicit BF16 roundings).
SGL_DEVICE float rne(float x) {
  uint32_t bits = __float_as_uint(x);
  bits = (bits + ((bits >> 16) & 1u) + 32767u) & 0xffff0000u;
  return __uint_as_float(bits);
}

SGL_DEVICE float ex2_approx(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

SGL_DEVICE float div_full(float a, float b) {
  float y;
  asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

SGL_DEVICE float sqrt_approx_ftz(float x) {
  float y;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// tl.sigmoid as Triton lowers it here: 1 / (1 + ex2(x * -log2 e)), div.full.
SGL_DEVICE float triton_sigmoid(float x) {
  const float e = ex2_approx(__fmul_rn(x, __uint_as_float(0xBFB8AA3Bu)));
  return div_full(1.0f, __fadd_rn(e, 1.0f));
}

SGL_DEVICE float bf(bf16_t x) { return __bfloat162float(x); }

SGL_DEVICE bf16_t at(const uint32_t* w, uint32_t e) {
  return __ushort_as_bfloat16(static_cast<unsigned short>(w[e >> 1] >> ((e & 1) * 16)));
}

SGL_DEVICE uint32_t pack(bf16_t lo, bf16_t hi) {
  return static_cast<uint32_t>(__bfloat16_as_ushort(lo)) | (static_cast<uint32_t>(__bfloat16_as_ushort(hi)) << 16);
}

SGL_DEVICE uint32_t word(Float2 v) { return pack(v.x, v.y); }

SGL_DEVICE Float2 pair(uint32_t w) { return Float2{at(&w, 0), at(&w, 1)}; }

SGL_DEVICE void load4(const bf16_t* p, Float2 (&v)[2]) {
  const uint2 w = *reinterpret_cast<const uint2*>(p);
  v[0] = pair(w.x);
  v[1] = pair(w.y);
}

SGL_DEVICE void store4(bf16_t* p, const Float2 (&v)[2]) {
  *reinterpret_cast<uint2*>(p) = make_uint2(word(v[0]), word(v[1]));
}

SGL_DEVICE uint2 ld_dsmem_v2(const void* local, uint32_t rank) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(local));
  uint32_t remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(addr), "r"(rank));
  uint2 v;
  asm volatile("ld.shared::cluster.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(remote) : "memory");
  return v;
}

// grouped_gemma_rmsnorm_kernel<2560, true, bf16>'s norm factor. Its thread v (16 columns) is this CTA's threads
// 4v..4v+3: their columns go to lane 4v % 32, which sums them in that kernel's source order; the stock warp and
// cross-warp reductions then run on threads 0..159 exactly as there (same source, same nvcc lowering).
SGL_DEVICE float gemma_norm_factor(const Float2 (&own)[2], float eps, float* vsum, float* wsum) {
  using namespace device;
  const uint32_t tid = threadIdx.x;
  const int base = static_cast<int>(tid & 28u);
  Float2 input_vec[8];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    input_vec[2 * s] = __shfl_sync(0xffffffffu, own[0], base + s);
    input_vec[2 * s + 1] = __shfl_sync(0xffffffffu, own[1], base + s);
  }
  float sum_of_squares = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const auto [x, y] = cast<fp32x2_t>(input_vec[i]);
    sum_of_squares += x * x + y * y;
  }
  if ((tid & 3u) == 0) vsum[tid >> 2] = sum_of_squares;
  __syncthreads();
  if (tid < kVThreads) {
    const float s = warp::reduce_sum(vsum[tid]);
    if ((tid & 31u) == 0) wsum[tid / kWarpThreads] = s;
  }
  __syncthreads();
  if (tid < kWarpThreads) {
    const float local_sum = tid < kVWarps ? wsum[tid] : 0.0f;
    const float total = warp::reduce_sum(local_sum);
    if (tid == 0) wsum[kWarpThreads] = math::rsqrt(total / kGroupSize + eps);
  }
  __syncthreads();
  return wsum[kWarpThreads];
}

SGL_DEVICE void gemma_apply(const Float2 (&in)[2], const Float2 (&w)[2], float norm_factor, Float2 (&out)[2]) {
  using namespace device;
#pragma unroll
  for (uint32_t i = 0; i < 2; ++i) {
    const auto [ix, iy] = cast<fp32x2_t>(in[i]);
    const auto [wx, wy] = cast<fp32x2_t>(w[i]);
    out[i] = cast<Float2>(fp32x2_t{ix * norm_factor * (1.0f + wx), iy * norm_factor * (1.0f + wy)});
  }
}

// One verify row's conv, residual add, next norm and window. kR (the row = cluster rank) is static
// so every tap / window column below is a static register index.
template <uint32_t kR>
SGL_DEVICE void row_tail(
    const Q38PleTailParams& params,
    const Float2 (&gated)[2],
    const Float2 (&x_own)[2],
    const bf16_t* x_smem,
    const Float2 (&residual)[2],
    const Float2 (&hc_w)[2],
    const uint32_t (&conv_w)[8],
    const uint32_t (&st)[2 * kState],
    bool valid,
    int64_t req,
    int64_t token,
    int64_t column0,
    float* vsum,
    float* wsum) {
  using namespace device;
  // x of rows 0..kR (row kR is this CTA's own; earlier rows over DSMEM).
  uint32_t xr[kR + 1][2];
  xr[kR][0] = word(x_own[0]);
  xr[kR][1] = word(x_own[1]);
#pragma unroll
  for (uint32_t r = 0; r < kR; ++r) {
    const uint2 a = ld_dsmem_v2(x_smem + threadIdx.x * 4, r);
    xr[r][0] = a.x;
    xr[r][1] = a.y;
  }
  // Remote reads are done: release this CTA's slot in the closing cluster barrier.
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");

  Float2 hidden[2];
#pragma unroll
  for (uint32_t h = 0; h < 2; ++h) {
    float outs[2];
#pragma unroll
    for (uint32_t e = 0; e < 2; ++e) {
      const uint32_t i = 2 * h + e;
      // FP32 from zero, one fma.rn per tap in tap order (_verify_conv_rows).
      float acc = 0.0f;
#pragma unroll
      for (uint32_t k = 0; k < kKsize; ++k) {
        const uint32_t col = kR + k * kDil;
        const bf16_t tap = col < kState ? at(st, i * kState + col) : at(xr[col >= kState ? col - kState : 0], i);
        acc = __fmaf_rn(bf(at(conv_w, i * kKsize + k)), bf(tap), acc);
      }
      const float conv = bf(__float2bfloat16_rn(acc));
      const float activated = rne(__fmul_rn(triton_sigmoid(conv), conv));
      const float res = bf(e ? gated[h].y : gated[h].x);
      const bf16_t out = valid ? __float2bfloat16_rn(__fadd_rn(activated, res)) : __float2bfloat16_rn(0.0f);
      // torch's BF16 add (opmath FP32, one rounding).
      outs[e] = __fadd_rn(bf(e ? residual[h].y : residual[h].x), bf(out));
    }
    hidden[h] = cast<Float2>(fp32x2_t{outs[0], outs[1]});
  }
  Float2 normed[2];
  gemma_apply(hidden, hc_w, gemma_norm_factor(hidden, params.hc_eps, vsum, wsum), normed);
  store4(params.hidden_out + token * kRow + column0, hidden);
  store4(params.normed_out + token * kRow + column0, normed);

  if (params.intermediate != nullptr) {
    // Window of step kR: column kR + 1 + j of [state (9 columns), x rows 0..3], zeros for an invalid row.
    uint32_t win[2 * kState];
    const bf16_t zero = __float2bfloat16_rn(0.0f);
#pragma unroll
    for (uint32_t q = 0; q < 2 * kState; ++q) {
      bf16_t v2[2];
#pragma unroll
      for (uint32_t e = 0; e < 2; ++e) {
        const uint32_t n = 2 * q + e;
        const uint32_t i = n / kState;
        const uint32_t col = kR + 1 + n % kState;
        v2[e] = valid ? (col < kState ? at(st, i * kState + col) : at(xr[col >= kState ? col - kState : 0], i)) : zero;
      }
      win[q] = pack(v2[0], v2[1]);
    }
    uint2* dst = reinterpret_cast<uint2*>(
        params.intermediate + req * params.cache_stride0 + static_cast<int64_t>(kR) * params.cache_stride1 +
        column0 * kState);
#pragma unroll
    for (uint32_t q = 0; q < kState; ++q) dst[q] = make_uint2(win[2 * q], win[2 * q + 1]);
  }
}

}  // namespace q38_ple_tail_detail

__global__ __launch_bounds__(q38_ple_tail_detail::kThreads, 1) void q38_ple_tail_kernel(
    const Q38PleTailParams __grid_constant__ params) {
  using namespace device;
  using namespace q38_ple_tail_detail;
  uint32_t rank;
  asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const uint32_t cluster = blockIdx.x / kWidth;
  const int64_t req = cluster / kHc;
  const uint32_t branch = cluster % kHc;
  const int64_t token = req * kWidth + rank;
  const uint32_t tid = threadIdx.x;
  const int64_t column0 = static_cast<int64_t>(branch) * kGroupSize + tid * 4;
  __shared__ float gate_part[2][3][kGateThreads];
  __shared__ float gate_sums[4];
  __shared__ float vsum[2][kVThreads];
  __shared__ float wsum[2][kWarpThreads + 1];
  __shared__ __align__(16) bf16_t x_smem[kGroupSize];

  // Constants: independent of the producer, so they load before the wait.
  Float2 conv_norm_w[2], hc_w[2];
  load4(params.conv_norm_w + column0, conv_norm_w);
  load4(params.hc_norm_w + column0, hc_w);
  uint32_t conv_w[8];  // 4 channels x 4 taps
#pragma unroll
  for (uint32_t q = 0; q < 2; ++q) {
    const uint4 v = reinterpret_cast<const uint4*>(params.conv_w + column0 * kKsize)[q];
    conv_w[4 * q] = v.x; conv_w[4 * q + 1] = v.y; conv_w[4 * q + 2] = v.z; conv_w[4 * q + 3] = v.w;
  }

  PDLWaitPrimary<true>();
  PDLTriggerSecondary<true>();
  if (params.probe != 0) return;

  const int64_t row_offset = token * kRow;
  const int64_t slot = params.index64
                           ? static_cast<const int64_t*>(params.state_indices)[req * params.index_stride]
                           : static_cast<const int32_t*>(params.state_indices)[req * params.index_stride];
  const bool valid = params.valid[token] != 0;
  Float2 value[2], residual[2];
  load4(params.value + token * kGroupSize + tid * 4, value);
  load4(params.residual + row_offset + column0, residual);
  uint32_t st[2 * kState];  // 4 channels x 9 state columns
  {
    const uint2* src = reinterpret_cast<const uint2*>(params.state + slot * params.state_stride0 + column0 * kState);
#pragma unroll
    for (uint32_t q = 0; q < kState; ++q) {
      const uint2 v = src[q];
      st[2 * q] = v.x; st[2 * q + 1] = v.y;
    }
  }

  // ---- gate: _qwen4_gate_reduce_kernel's reduction order ----
  // Its thread g (of 128) holds 8 columns at 1024 rep + 8 g for reps 0..3 (rep 2 live for g < 64, rep 3 never);
  // here thread 128 rep + g takes rep rep of thread g and sums its 4 (lo, hi) pairs as that kernel's first two
  // tree levels; threads 0..127 add the rep sums in the tree's order, then lanes 16..1, then warps (0+2)+(1+3).
  if (tid < 3 * kGateThreads) {
    const uint32_t rep = tid / kGateThreads;
    const uint32_t g = tid % kGateThreads;
    uint4 kw = make_uint4(0, 0, 0, 0), qw = make_uint4(0, 0, 0, 0);
    if (rep < 2 || g * 8 < 512) {
      const int64_t off = row_offset + branch * kGroupSize + rep * 1024 + g * 8;
      kw = *reinterpret_cast<const uint4*>(params.key + off);
      qw = *reinterpret_cast<const uint4*>(params.query + off);
    }
    const uint32_t words_k[4] = {kw.x, kw.y, kw.z, kw.w};
    const uint32_t words_q[4] = {qw.x, qw.y, qw.z, qw.w};
    float lo[4], hi[4];
#pragma unroll
    for (uint32_t w = 0; w < 4; ++w) {
      lo[w] = rne(__fmul_rn(bf(at(&words_k[w], 0)), bf(at(&words_q[w], 0))));
      hi[w] = rne(__fmul_rn(bf(at(&words_k[w], 1)), bf(at(&words_q[w], 1))));
    }
    gate_part[0][rep][g] = __fadd_rn(__fadd_rn(lo[0], lo[1]), __fadd_rn(lo[2], lo[3]));
    gate_part[1][rep][g] = __fadd_rn(__fadd_rn(hi[0], hi[1]), __fadd_rn(hi[2], hi[3]));
  }
  __syncthreads();
  if (tid < kGateThreads) {
    // Rep 3 is masked in the Triton kernel: products of zeros, level sums (0 + 0) + (0 + 0) = +0.
    const float rep3 = __fadd_rn(__fadd_rn(0.0f, 0.0f), __fadd_rn(0.0f, 0.0f));
    const float lo = __fadd_rn(__fadd_rn(gate_part[0][0][tid], gate_part[0][1][tid]),
                               __fadd_rn(gate_part[0][2][tid], rep3));
    const float hi = __fadd_rn(__fadd_rn(gate_part[1][0][tid], gate_part[1][1][tid]),
                               __fadd_rn(gate_part[1][2][tid], rep3));
    float s = __fadd_rn(lo, hi);
#pragma unroll
    for (uint32_t m = 16; m >= 1; m >>= 1) {
      s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, m));
    }
    if ((tid & 31) == 0) gate_sums[tid / 32] = s;
  }
  __syncthreads();
  float gate = __fadd_rn(__fadd_rn(gate_sums[0], gate_sums[2]), __fadd_rn(gate_sums[1], gate_sums[3]));
  gate = rne(gate);
  gate = rne(__fmul_rn(gate, __uint_as_float(0x3CA1E89Bu)));  // * 2560 ** -0.5
  const float magnitude = rne(fmaxf(fabsf(gate), __uint_as_float(0x358637BDu)));
  const float root = rne(sqrt_approx_ftz(magnitude));
  const float sign = gate > 0.0f ? 1.0f : (gate < 0.0f ? -1.0f : 0.0f);
  const float activated = rne(triton_sigmoid(rne(__fmul_rn(sign, root))));

  Float2 gated[2];
#pragma unroll
  for (uint32_t i = 0; i < 2; ++i) {
    const auto [vx, vy] = cast<fp32x2_t>(value[i]);
    gated[i] = cast<Float2>(fp32x2_t{__fmul_rn(activated, vx), __fmul_rn(activated, vy)});
  }
  Float2 x[2];
  gemma_apply(gated, conv_norm_w, gemma_norm_factor(gated, params.conv_eps, vsum[0], wsum[0]), x);
  store4(x_smem + tid * 4, x);
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

  switch (rank) {
    case 0:
      row_tail<0>(params, gated, x, x_smem, residual, hc_w, conv_w, st, valid, req, token, column0, vsum[1], wsum[1]);
      break;
    case 1:
      row_tail<1>(params, gated, x, x_smem, residual, hc_w, conv_w, st, valid, req, token, column0, vsum[1], wsum[1]);
      break;
    case 2:
      row_tail<2>(params, gated, x, x_smem, residual, hc_w, conv_w, st, valid, req, token, column0, vsum[1], wsum[1]);
      break;
    default:
      row_tail<3>(params, gated, x, x_smem, residual, hc_w, conv_w, st, valid, req, token, column0, vsum[1], wsum[1]);
      break;
  }
  // No CTA leaves while a later row may still read its x over DSMEM.
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

struct Q38PleTail {
  static void
  run(tvm::ffi::TensorView key,
      tvm::ffi::TensorView query,
      tvm::ffi::TensorView value,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView conv_norm_w,
      tvm::ffi::TensorView hc_norm_w,
      tvm::ffi::TensorView conv_w,
      tvm::ffi::TensorView state,
      tvm::ffi::TensorView state_indices,
      tvm::ffi::TensorView valid,
      tvm::ffi::TensorView intermediate,
      tvm::ffi::TensorView hidden_out,
      tvm::ffi::TensorView normed_out,
      int64_t state_stride0,
      int64_t index_stride,
      int64_t cache_stride0,
      int64_t cache_stride1,
      int64_t has_intermediate,
      int64_t index64,
      int64_t probe,
      float conv_eps,
      float hc_eps) {
    using namespace host;
    using namespace q38_ple_tail_detail;
    SymbolicSize m{"rows"};
    SymbolicDevice dev;
    dev.set_options<kDLCUDA>();
    TensorMatcher({m, kRow}).with_dtype<bf16_t>().with_device(dev).verify(key).verify(query).verify(residual);
    TensorMatcher({m, kRow}).with_dtype<bf16_t>().with_device(dev).verify(hidden_out).verify(normed_out);
    TensorMatcher({m, kGroupSize}).with_dtype<bf16_t>().with_device(dev).verify(value);
    TensorMatcher({kRow}).with_dtype<bf16_t>().with_device(dev).verify(conv_norm_w).verify(hc_norm_w);
    const int64_t rows = m.unwrap();
    CHECK_HOST(rows > 0 && rows % kWidth == 0) << "q38_ple_tail: rows must be a positive multiple of 4, got " << rows;
    const Q38PleTailParams p{
        static_cast<const bf16_t*>(key.data_ptr()),
        static_cast<const bf16_t*>(query.data_ptr()),
        static_cast<const bf16_t*>(value.data_ptr()),
        static_cast<const bf16_t*>(residual.data_ptr()),
        static_cast<const bf16_t*>(conv_norm_w.data_ptr()),
        static_cast<const bf16_t*>(hc_norm_w.data_ptr()),
        static_cast<const bf16_t*>(conv_w.data_ptr()),
        static_cast<const bf16_t*>(state.data_ptr()),
        state_indices.data_ptr(),
        static_cast<const uint8_t*>(valid.data_ptr()),
        has_intermediate ? static_cast<bf16_t*>(intermediate.data_ptr()) : nullptr,
        static_cast<bf16_t*>(hidden_out.data_ptr()),
        static_cast<bf16_t*>(normed_out.data_ptr()),
        state_stride0,
        index_stride,
        cache_stride0,
        cache_stride1,
        conv_eps,
        hc_eps,
        static_cast<int32_t>(index64),
        static_cast<int32_t>(probe)};
    const auto grid = static_cast<uint32_t>(rows / kWidth * kHc * kWidth);
    // probe 1: as served (cluster of 4, PDL); 2: no cluster, PDL; 3: no cluster, no PDL.
    if (probe >= 2) {
      LaunchKernel(grid, kThreads, dev.unwrap()).enable_pdl(probe == 2)(q38_ple_tail_kernel, p);
    } else {
      LaunchKernel(grid, kThreads, dev.unwrap())
          .config({.use_pdl = true, .cluster_dim = dim3(kWidth, 1, 1)})(q38_ple_tail_kernel, p);
    }
  }
};

}  // namespace sglang
'''
