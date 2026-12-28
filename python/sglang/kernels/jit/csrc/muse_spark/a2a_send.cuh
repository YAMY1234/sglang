// Muse Spark BF16 projection -> NVFP4 one-sided fence dispatch.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstdio>

namespace sglang {
namespace device::a2a_send {

struct Params {
  uint8_t* workspace;
  int* scratch;
  const uint4* x;
  const uint4* gamma;
  const int* ids;
  const float* weights;
  float eps;
  int n, rank, ep, capacity;
  int64_t stride, epoch, local_count, send, recv, flags, ranks, slots;
  int64_t data, scales, expert_ids, scores, timeout;
};

struct Destination {
  uint8_t* base;
  int row;
};

SGL_DEVICE float rcp(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

SGL_DEVICE uint32_t pack(const float* x, float scale) {
  uint32_t word;
  asm("{ .reg .b8 a,b,c,d;\n"
      "cvt.rn.satfinite.e2m1x2.f32 a, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 c, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 d, %8, %7;\n"
      "mov.b32 %0, {a,b,c,d}; }"
      : "=r"(word)
      : "f"(x[0] * scale), "f"(x[1] * scale), "f"(x[2] * scale), "f"(x[3] * scale),
        "f"(x[4] * scale), "f"(x[5] * scale), "f"(x[6] * scale), "f"(x[7] * scale));
  return word;
}

SGL_DEVICE float warp_max(float a) {
  float b;
  // volatile: every lane must run it, also where only lane 0 uses the result.
  asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(b) : "f"(a));
  return b;
}

SGL_DEVICE void send_row(const Params& p, uint8_t* local, int row) {
  __shared__ uint4 input[512];
  __shared__ float sums[2], maxima[8];
  __shared__ Destination dest[8];
  const int t = threadIdx.x;
  const auto* src = p.x + row * 512;
  input[t] = src[t];
  input[t + 256] = src[t + 256];
  const uint4 gamma[2] = {p.gamma[t * 2], p.gamma[t * 2 + 1]};
  int id = 0;
  float weight = 0;
  if (t < 8) {
    const int k = row * 8 + t;
    id = p.ids[k];
    weight = p.weights[k];
    const int peer = unsigned(id) < p.ep * 16u ? id / 16 : -1;
    const bool first = __ffs(__match_any_sync(255, peer)) == t + 1 && peer >= 0;
    const int slot = first ? atomicAdd(p.scratch + peer, 1) : -1;
    reinterpret_cast<int*>(local + p.ranks)[k] = first ? peer : -1;
    reinterpret_cast<int*>(local + p.slots)[k] = slot;
    dest[t] = {first ? p.workspace + peer * p.stride : nullptr, p.rank * p.capacity + slot};
  }
  __syncthreads();

  // Torch Quack's BF16 H=4096 reduction has 64 lanes, each walking eight
  // 8-element vectors 512 columns apart. Keep the serial FMA order.
  if (t < 64) {
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint4 v = input[t + j * 64];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint16_t a = reinterpret_cast<const uint16_t*>(&v)[i];
        asm("fma.rn.f32.bf16 %0, %1, %1, %0;" : "+f"(sum) : "h"(a));
      }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d);
    if (t % 32 == 0) sums[t / 32] = sum;
  }
  __syncthreads();
  float inv;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(__fmaf_rn(sums[0] + sums[1], 1.f / 4096, p.eps)));
  float x[16], amax = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float v = __bfloat162float(reinterpret_cast<const bf16_t*>(input)[16 * t + i]);
    const float w = __bfloat162float(reinterpret_cast<const bf16_t*>(gamma)[i]);
    x[i] = __bfloat162float(__float2bfloat16_rn((v * inv) * w));
    amax = fmaxf(amax, fabsf(x[i]));
  }
  const float peak = warp_max(amax);
  if (t % 32 == 0) maxima[t / 32] = peak;
  __syncthreads();
  const float row_max = warp_max(t % 32 < 8 ? maxima[t % 32] : 0.f);
  const float pts = row_max * (1.f / (448 * 6));
  const float encode = row_max == 0 ? FLT_MAX : rcp(pts);
  const float sf = encode * (amax * rcp(6.f));
  uint16_t fp8;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, 0f00000000, %1;" : "=h"(fp8) : "f"(sf));
  uint32_t half2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(half2) : "h"(fp8));
  const float decoded = __half2float(__ushort_as_half(half2));
  const float scale = decoded == 0 ? 0.f : rcp(decoded * rcp(encode));
  const uint2 packed = make_uint2(pack(x, scale), pack(x + 8, scale));
  if (t < 32) fp8 |= ((__float_as_uint(pts) >> t) & 1u) << 7;

#pragma unroll 1
  for (int k = 0; k < 8; ++k) {
    auto [base, r] = dest[k];
    if (!base) continue;
    reinterpret_cast<uint2*>(base + p.data)[r * 256 + t] = packed;
    base[p.scales + r * 256 + t] = fp8;
    if (t < 8) {
      reinterpret_cast<int*>(base + p.expert_ids)[r * 8 + t] = id;
      reinterpret_cast<float*>(base + p.scores)[r * 8 + t] = weight;
    }
  }
}

SGL_DEVICE void finish(const Params& p, uint8_t* local) {
  const int lane = threadIdx.x;
  int count = 0;
  if (lane == 0) {
    // Each CTA joins after its stores. Chain their releases into the final warp.
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;"
                 : "=r"(count) : "l"(p.scratch + p.ep) : "memory");
  }
  if (__shfl_sync(0xffffffff, count, 0) + 1 != gridDim.x) return;
  __syncwarp();
  auto epoch = reinterpret_cast<uint32_t*>(local + p.epoch);
  uint32_t round = 0;
  if (!lane) {
    round = *epoch + 1;
    *epoch = round;
    *reinterpret_cast<int*>(local + p.local_count) = p.n;
    p.scratch[p.ep] = 0;
    // K10 reads the epoch before its wait. Only this thread triggers PDL.
    asm volatile("fence.release.gpu; griddepcontrol.launch_dependents;" ::: "memory");
  }
  round = __shfl_sync(0xffffffff, round, 0);
  const int bank = ((round - 1) >> 1) & 1;
#pragma unroll 1
  for (int q = lane; q < p.ep; q += 32) {
    auto base = p.workspace + q * p.stride;
    const int n = p.scratch[q];
    p.scratch[q] = 0;
    reinterpret_cast<int*>(local + p.send)[q] = n;
    reinterpret_cast<int*>(local + p.recv)[(bank ^ 1) * p.ep + q] = -1;
    reinterpret_cast<int*>(base + p.recv)[bank * p.ep + p.rank] = n;
    asm volatile("fence.proxy.alias; fence.release.sys; st.relaxed.sys.u32 [%0], %1;"
                 :: "l"(base + p.flags + p.rank * 4), "r"(round) : "memory");
  }
#pragma unroll 1
  for (int q = lane; q < p.ep; q += 32) {
    const auto start = clock64();
    uint32_t seen;
    do {
      asm volatile("ld.relaxed.sys.u32 %0, [%1];" : "=r"(seen) : "l"(local + p.flags + q * 4) : "memory");
      if (seen == round) break;
      if (clock64() - start > p.timeout) {
        printf("a2a send: rank %d timed out waiting for rank %d flag=%u expected=%u\n", p.rank, q, seen, round);
        asm volatile("trap;" ::: "memory");
      }
    } while (true);
    asm volatile("fence.acquire.sys;" ::: "memory");
  }
}

}  // namespace device::a2a_send

__global__ void __launch_bounds__(256, 2)
    muse_spark_a2a_send_kernel(const __grid_constant__ device::a2a_send::Params p) {
  using namespace device;
  PDLWaitPrimary<true>();
  auto local = p.workspace + p.rank * p.stride;
  for (int row = blockIdx.x; row < p.n; row += gridDim.x) {
    a2a_send::send_row(p, local, row);
    __syncthreads();
  }
  if (threadIdx.x < 32) a2a_send::finish(p, local);
}

struct MuseSparkA2ASend {
  static void run(tvm::ffi::TensorView workspace, tvm::ffi::TensorView scratch,
                  tvm::ffi::TensorView x, tvm::ffi::TensorView gamma, double eps,
                  tvm::ffi::TensorView ids, tvm::ffi::TensorView weights,
                  int rank, int capacity, int64_t epoch, int64_t local_count,
                  int64_t send, int64_t recv, int64_t flags, int64_t ranks, int64_t slots,
                  int64_t data, int64_t scales, int64_t expert_ids, int64_t scores, int64_t timeout) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    auto E = SymbolicSize{"ep_size"};
    auto N = SymbolicSize{"num_tokens"};
    TensorMatcher({E, -1}).with_strides({-1, 1}).with_dtype<uint8_t>().with_device(dev).verify(workspace);
    TensorMatcher({E.unwrap() + 1}).with_dtype<int>().with_device(dev).verify(scratch);
    TensorMatcher({N, 4096}).with_dtype<bf16_t>().with_device(dev).verify(x);
    TensorMatcher({4096}).with_dtype<bf16_t>().with_device(dev).verify(gamma);
    TensorMatcher({N, 8}).with_strides({-1, 1}).with_dtype<int>().with_device(dev).verify(ids);
    TensorMatcher({N, 8}).with_strides({-1, 1}).with_dtype<float>().with_device(dev).verify(weights);
    const int n = N.unwrap();
    // Torch keeps any row stride on a tensor with fewer than two rows.
    RuntimeCheck(n < 2 || (ids.stride(0) == 8 && weights.stride(0) == 8), "ids and weights must be packed");
    const device::a2a_send::Params p{
        static_cast<uint8_t*>(workspace.data_ptr()), static_cast<int*>(scratch.data_ptr()),
        static_cast<const uint4*>(x.data_ptr()), static_cast<const uint4*>(gamma.data_ptr()),
        static_cast<const int*>(ids.data_ptr()), static_cast<const float*>(weights.data_ptr()),
        static_cast<float>(eps), n, rank, static_cast<int>(E.unwrap()), capacity, workspace.stride(0),
        epoch, local_count, send, recv, flags, ranks, slots, data, scales, expert_ids, scores, timeout};
    LaunchKernel(std::clamp(n, 1, 256), 256, dev.unwrap()).config({.use_pdl = true})(muse_spark_a2a_send_kernel, p);
  }
};

}  // namespace sglang
