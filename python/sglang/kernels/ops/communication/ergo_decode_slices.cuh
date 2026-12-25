// Ergo decode with the residual stream sliced over the attention TP group (SGLANG_ERGO_DECODE_SLICES).
//
//   reduce_norm_gather:
//     partial [world * rows, hidden] BF16 on every rank (a row-parallel projection's TP-partial output)
//       -> this rank's `rows` rows summed over the ranks (plain loads of every rank's rows, FP32 in rank
//          order, rounded to BF16 as an all-reduce output),
//       -> the row-wise epilogue of ergo_norm_residual.py on them (attention / dense FFN: the branch blend;
//          MoE: the shared-expert norm plus the routed rows first), the new FP32 residual rows stored here,
//          (MoE: or the shared rows already summed, `shared_rows`, then only the epilogue and the gather),
//       -> the next sublayer's BF16 input multicast-stored into every rank's gathered [world * rows, hidden].
//     One block per row (block i barriers on pull semaphore i, as sp_collective's pull kernels do).

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/ptx.cuh>

#include <tvm/ffi/extra/stl.h>

#include <cuda_bf16.h>

namespace sglang {

namespace ergo_decode_slices {

struct Params {
  const uint8_t* partial_peers[device::distributed::kMaxWorldSize];
  const bf16_t* routed;
  const bf16_t* shared_rows;
  const float* residual;
  float* residual_out;
  uint8_t* gathered_mc;
  const float* shared_w;
  const float* branch_w;
  const float* branch_c;
  const float* residual_c;
  const float* next_w;
  device::distributed::Semaphore* sem_local;
  device::distributed::Semaphore* sem_mc;
  float eps;
  uint32_t rank;
  uint32_t rows;
};

SGL_DEVICE float round_bf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

SGL_DEVICE void load8(float (&out)[8], const float* ptr) {
  const float4 a = reinterpret_cast<const float4*>(ptr)[0];
  const float4 b = reinterpret_cast<const float4*>(ptr)[1];
  out[0] = a.x, out[1] = a.y, out[2] = a.z, out[3] = a.w;
  out[4] = b.x, out[5] = b.y, out[6] = b.z, out[7] = b.w;
}

SGL_DEVICE void unpack8(float (&out)[8], const uint4& raw) {
  const auto* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 f = __bfloat1622float2(h[k]);
    out[2 * k] = f.x, out[2 * k + 1] = f.y;
  }
}

// One block per row of this rank. Each part rounds as the Triton kernel it replaces
// (ergo_norm_residual.py): BF16 sums, BF16 shared norm output and BF16 MoE output; the
// CTA reduction trees differ from Triton's in the last bit. (Local loads before the entry
// barrier measured 3 us slower: its "memory" clobber waits for them.)
template <uint32_t kWorldSize, uint32_t kHidden, uint32_t kThreads, bool kMoE, bool kUsePDL>
__global__ void __launch_bounds__(kThreads) reduce_norm_gather_kernel(const __grid_constant__ Params p) {
  static_assert(kHidden % (8 * kThreads) == 0);
  constexpr uint32_t kV = kHidden / 8 / kThreads;
  constexpr float kInvHidden = 1.0f / kHidden;
  __shared__ float smem[3][kThreads / device::kWarpThreads];

  const uint32_t row = blockIdx.x;
  const int64_t grow = int64_t(p.rank) * p.rows + row;
  const auto barrier = device::distributed::McBarrier(p.sem_local, p.sem_mc, kWorldSize);
  device::PDLWaitPrimary<kUsePDL>();
  barrier.arrive_relaxed();
  __syncthreads();

  float res[kV][8], routed[kV][8];
#pragma unroll
  for (uint32_t v = 0; v < kV; ++v) {
    const int64_t col = (int64_t(v) * kThreads + threadIdx.x) * 8;
    load8(res[v], p.residual + int64_t(row) * kHidden + col);
    if constexpr (kMoE) {
      uint4 raw;
      device::ptx::ld_global_16B(raw, p.routed + int64_t(row) * kHidden, col / 8);
      unpack8(routed[v], raw);
    }
  }

  float x[kV][8];
  if (p.shared_rows != nullptr) {
    // The sum is already here: reduced on a side stream while MegaMoE ran.
#pragma unroll
    for (uint32_t v = 0; v < kV; ++v) {
      uint4 raw;
      device::ptx::ld_global_16B(raw, p.shared_rows + int64_t(row) * kHidden, v * kThreads + threadIdx.x);
      unpack8(x[v], raw);
    }
  } else {
    uint4 raw[kV][kWorldSize];
#pragma unroll
    for (uint32_t v = 0; v < kV; ++v)
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i)
        device::ptx::ld_global_16B(raw[v][i], p.partial_peers[i], grow * (kHidden / 8) + v * kThreads + threadIdx.x);
#pragma unroll
    for (uint32_t v = 0; v < kV; ++v) {
      float acc[8], part[8];
      unpack8(acc, raw[v][0]);
#pragma unroll
      for (uint32_t i = 1; i < kWorldSize; ++i) {
        unpack8(part, raw[v][i]);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += part[k];
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) x[v][k] = round_bf16(acc[k]);
    }
  }

  float ss = 0.f;
  if constexpr (kMoE) {
#pragma unroll
    for (uint32_t v = 0; v < kV; ++v)
#pragma unroll
      for (int k = 0; k < 8; ++k) ss += x[v][k] * x[v][k];
    const float rms = sqrtf(device::cta::reduce_sum<kThreads>(ss, smem[0]) * kInvHidden + p.eps);
#pragma unroll
    for (uint32_t v = 0; v < kV; ++v) {
      float w[8];
      load8(w, p.shared_w + (int64_t(v) * kThreads + threadIdx.x) * 8);
#pragma unroll
      for (int k = 0; k < 8; ++k) x[v][k] = round_bf16(routed[v][k] + round_bf16(x[v][k] / rms * w[k]));
    }
    ss = 0.f;
  }

#pragma unroll
  for (uint32_t v = 0; v < kV; ++v)
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += x[v][k] * x[v][k];
  const float inv = rsqrtf(device::cta::reduce_sum<kThreads>(ss, smem[1]) * kInvHidden + p.eps);
  float rs = 0.f;
#pragma unroll
  for (uint32_t v = 0; v < kV; ++v) {
    const int64_t col = (int64_t(v) * kThreads + threadIdx.x) * 8;
    const int64_t at = int64_t(row) * kHidden + col;
    float w[8], bc[8], rc[8];
    load8(w, p.branch_w + col);
    load8(bc, p.branch_c + col);
    load8(rc, p.residual_c + col);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      x[v][k] = bc[k] * (x[v][k] * inv * w[k]) + rc[k] * res[v][k];
      rs += x[v][k] * x[v][k];
    }
    reinterpret_cast<float4*>(p.residual_out + at)[0] = make_float4(x[v][0], x[v][1], x[v][2], x[v][3]);
    reinterpret_cast<float4*>(p.residual_out + at)[1] = make_float4(x[v][4], x[v][5], x[v][6], x[v][7]);
  }
  const float inv2 = rsqrtf(device::cta::reduce_sum<kThreads>(rs, smem[2]) * kInvHidden + p.eps);
#pragma unroll
  for (uint32_t v = 0; v < kV; ++v) {
    const int64_t col = (int64_t(v) * kThreads + threadIdx.x) * 8;
    float w[8];
    load8(w, p.next_w + col);
    uint4 out;
    auto* h = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      h[k] = __floats2bfloat162_rn(x[v][2 * k] * inv2 * w[2 * k], x[v][2 * k + 1] * inv2 * w[2 * k + 1]);
    }
    device::ptx::st_multimem_16B(out, p.gathered_mc, grow * (kHidden / 8) + col / 8);
  }

  device::PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  barrier.arrive_rel_acq();
}

}  // namespace ergo_decode_slices

using host::distributed::CommunicatorRef;

template <uint32_t kWorldSize, uint32_t kHidden, uint32_t kThreads, bool kUsePDL>
struct ErgoDecodeSlicesKernel {
  using TensorView = tvm::ffi::TensorView;

  static void reduce_norm_gather(
      CommunicatorRef ref,
      const tvm::ffi::Array<int64_t> partial_peers,
      int64_t gathered_mc,
      std::optional<TensorView> routed,
      std::optional<TensorView> shared_rows,
      TensorView residual,
      TensorView residual_out,
      std::optional<TensorView> shared_w,
      TensorView branch_w,
      TensorView branch_c,
      TensorView residual_c,
      TensorView next_w,
      double eps) {
    using namespace host;
    auto R = SymbolicSize{"rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({R, int64_t{kHidden}}).with_dtype<float>().with_device(device).verify(residual).verify(residual_out);
    TensorMatcher({int64_t{kHidden}})
        .with_dtype<float>()
        .with_device(device)
        .verify(branch_w)
        .verify(branch_c)
        .verify(residual_c)
        .verify(next_w);
    const bool moe = routed.has_value();
    CHECK_HOST(moe == shared_w.has_value());
    if (shared_rows.has_value()) {
      CHECK_HOST(moe) << "reduced shared rows come with the routed rows";
      TensorMatcher({R, int64_t{kHidden}}).with_dtype<bf16_t>().with_device(device).verify(shared_rows.value());
    }
    if (moe) {
      TensorMatcher({R, int64_t{kHidden}}).with_dtype<bf16_t>().with_device(device).verify(routed.value());
      TensorMatcher({int64_t{kHidden}}).with_dtype<float>().with_device(device).verify(shared_w.value());
    }
    const auto& comm = *ref.get();
    CHECK_HOST(comm.get_world_size() == kWorldSize);
    CHECK_HOST(static_cast<int64_t>(partial_peers.size()) == kWorldSize);
    CHECK_HOST(gathered_mc != 0) << "the gathered rows need a multicast mapping";
    const auto& pull = comm.get_pull_obj();
    CHECK_HOST(pull.mc_semaphore != nullptr) << "needs a multicast-capable pull plane";
    const int64_t rows = R.unwrap();
    CHECK_HOST(rows > 0);

    ergo_decode_slices::Params params{};
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      params.partial_peers[i] = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(partial_peers[i]));
    }
    params.routed = moe ? static_cast<const bf16_t*>(routed.value().data_ptr()) : nullptr;
    params.shared_rows = shared_rows.has_value() ? static_cast<const bf16_t*>(shared_rows.value().data_ptr()) : nullptr;
    params.residual = static_cast<const float*>(residual.data_ptr());
    params.residual_out = static_cast<float*>(residual_out.data_ptr());
    params.gathered_mc = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(gathered_mc));
    params.shared_w = moe ? static_cast<const float*>(shared_w.value().data_ptr()) : nullptr;
    params.branch_w = static_cast<const float*>(branch_w.data_ptr());
    params.branch_c = static_cast<const float*>(branch_c.data_ptr());
    params.residual_c = static_cast<const float*>(residual_c.data_ptr());
    params.next_w = static_cast<const float*>(next_w.data_ptr());
    params.sem_local = pull.semaphores[pull.rank];
    params.sem_mc = pull.mc_semaphore;
    params.eps = static_cast<float>(eps);
    params.rank = comm.get_rank();
    params.rows = static_cast<uint32_t>(rows);

    // One block per row; block i barriers on pull semaphore i, so the plane must have one per row.
    CHECK_HOST(rows <= int64_t{comm.get_pull_blocks()}) << "more rows than pull semaphores";
    const int64_t blocks = rows;
    const auto kernel = moe ? ergo_decode_slices::reduce_norm_gather_kernel<kWorldSize, kHidden, kThreads, true, kUsePDL>
                            : ergo_decode_slices::reduce_norm_gather_kernel<kWorldSize, kHidden, kThreads, false, kUsePDL>;
    host::LaunchKernel(blocks, kThreads, residual.device()).enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
