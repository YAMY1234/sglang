// K3 MLA output gate: out = bf16(bf16(x) * bf16(sigmoid(gate))), replacing
// the torch.sigmoid + mul elementwise pair (two launches, two memory passes)
// with one kernel. sigmoid is computed in fp32 and rounded to bf16 before the
// multiply, reproducing the unfused pair's double rounding bit-for-bit.

#include <sgl_kernel/runtime.cuh>  // For runtime::get_sm_count, set_max_dynamic_smem_per_device
#include <sgl_kernel/tensor.h>       // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>        // For RuntimeCheck

#include <sgl_kernel/type.cuh>   // For bf16_t, fp32_t, device::cast
#include <sgl_kernel/utils.cuh>  // For LaunchKernel
#include <sgl_kernel/vec.cuh>    // For AlignedVector

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

struct MlaOutputGateParams {
  const bf16_t* __restrict__ x;     // [N] contiguous (flattened [T, H])
  const bf16_t* __restrict__ gate;  // [N] contiguous
  bf16_t* __restrict__ out;         // [N] contiguous
  uint32_t n_vecs;
};

template <int kThreads, bool kUsePDL>
__global__ void mla_output_gate_kernel(const MlaOutputGateParams __grid_constant__ params) {
  using namespace device;

  constexpr int kVecN = 4;
  using vec_bf16_t = AlignedVector<bf16_t, kVecN>;

  const uint32_t v = blockIdx.x * kThreads + threadIdx.x;
  if (v >= params.n_vecs) return;

  PDLWaitPrimary<kUsePDL>();

  vec_bf16_t xv, gv, ov;
  xv.load(params.x, v);
  gv.load(params.gate, v);
#pragma unroll
  for (int i = 0; i < kVecN; ++i) {
    // Match torch.sigmoid(bf16): fp32 sigmoid, round to bf16, then the bf16
    // multiply upcasts both operands to fp32 and rounds once more.
    const float g = cast<fp32_t>(gv[i]);
    const bf16_t s = cast<bf16_t>(1.0f / (1.0f + expf(-g)));
    ov[i] = cast<bf16_t>(cast<fp32_t>(xv[i]) * cast<fp32_t>(s));
  }
  ov.store(params.out, v);

  PDLTriggerSecondary<kUsePDL>();
}

template <int kThreads, bool kUsePDL>
struct MlaOutputGateKernel {
  static constexpr auto kernel = mla_output_gate_kernel<kThreads, kUsePDL>;

  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView gate, const tvm::ffi::TensorView out) {
    using namespace host;

    auto N_ = SymbolicSize{"numel"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(gate);
    TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const auto N = static_cast<uint32_t>(N_.unwrap());
    RuntimeCheck(N % 8 == 0, "numel must be divisible by 8");
    if (N == 0) return;

    const auto params = MlaOutputGateParams{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .gate = static_cast<const bf16_t*>(gate.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .n_vecs = N / 4,
    };
    const uint32_t n_blocks = (params.n_vecs + kThreads - 1) / kThreads;
    LaunchKernel(n_blocks, kThreads, device.unwrap()).enable_pdl(kUsePDL)(kernel, params);
  }
};


// K31PF_MLAGATE2: the same per-element math as mla_output_gate_kernel with kVecN elements per access
// and kUnroll accesses per thread, all loads issued before the math (the stock kernel's 8-byte accesses
// leave HBM at ~1/5 of its bandwidth at T 16K).
template <int kThreads, int kVecN, int kUnroll, bool kUsePDL>
__global__ void mla_output_gate_wide_kernel(const MlaOutputGateParams __grid_constant__ params) {
  using namespace device;

  using vec_bf16_t = AlignedVector<bf16_t, kVecN>;
  const uint32_t base = blockIdx.x * (kThreads * kUnroll) + threadIdx.x;

  PDLWaitPrimary<kUsePDL>();

  vec_bf16_t xv[kUnroll], gv[kUnroll];
#pragma unroll
  for (int u = 0; u < kUnroll; ++u) {
    const uint32_t v = base + u * kThreads;
    if (v < params.n_vecs) {
      xv[u].load(params.x, v);
      gv[u].load(params.gate, v);
    }
  }
#pragma unroll
  for (int u = 0; u < kUnroll; ++u) {
    const uint32_t v = base + u * kThreads;
    if (v < params.n_vecs) {
      vec_bf16_t ov;
#pragma unroll
      for (int i = 0; i < kVecN; ++i) {
        const float g = cast<fp32_t>(gv[u][i]);
        const bf16_t s = cast<bf16_t>(1.0f / (1.0f + expf(-g)));
        ov[i] = cast<bf16_t>(cast<fp32_t>(xv[u][i]) * cast<fp32_t>(s));
      }
      ov.store(params.out, v);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int kThreads, int kVecN, int kUnroll, bool kUsePDL>
struct MlaOutputGateWideKernel {
  static constexpr auto kernel = mla_output_gate_wide_kernel<kThreads, kVecN, kUnroll, kUsePDL>;

  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView gate, const tvm::ffi::TensorView out) {
    using namespace host;

    auto N_ = SymbolicSize{"numel"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(gate);
    TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const auto N = static_cast<uint32_t>(N_.unwrap());
    RuntimeCheck(N % kVecN == 0, "numel must be divisible by the vector width");
    if (N == 0) return;

    const auto params = MlaOutputGateParams{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .gate = static_cast<const bf16_t*>(gate.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .n_vecs = N / kVecN,
    };
    const uint32_t n_blocks = (params.n_vecs + kThreads * kUnroll - 1) / (kThreads * kUnroll);
    LaunchKernel(n_blocks, kThreads, device.unwrap()).enable_pdl(kUsePDL)(kernel, params);
  }
};

// K31PF_MLAGATE2=2: bf16(sigmoid(g)) depends only on g's 16 bits, so a 65,536-entry table made by
// the stock expression (same file, same flags) replaces the per-element expf and divide, which bound
// the wide kernel. One persistent CTA per SM holds the table in shared memory.
__global__ void mla_output_gate_lut_build_kernel(bf16_t* __restrict__ lut) {
  using namespace device;
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 65536u) return;
  const uint16_t bits = static_cast<uint16_t>(i);
  const float g = cast<fp32_t>(*reinterpret_cast<const bf16_t*>(&bits));
  lut[i] = cast<bf16_t>(1.0f / (1.0f + expf(-g)));
}

template <int kThreads, int kUnroll, bool kUsePDL>
__global__ void __launch_bounds__(kThreads, 1)
    mla_output_gate_lut_kernel(const MlaOutputGateParams __grid_constant__ params, const uint4* __restrict__ lut) {
  using namespace device;
  extern __shared__ uint4 s_lut4[];
  using vec_bf16_t = AlignedVector<bf16_t, 8>;

  for (uint32_t i = threadIdx.x; i < 65536u * 2u / 16u; i += kThreads) s_lut4[i] = lut[i];
  __syncthreads();
  const auto s_lut = reinterpret_cast<const bf16_t*>(s_lut4);

  PDLWaitPrimary<kUsePDL>();

  const uint32_t stride = gridDim.x * kThreads * kUnroll;
  for (uint32_t base = blockIdx.x * kThreads * kUnroll + threadIdx.x; base < params.n_vecs; base += stride) {
    vec_bf16_t xv[kUnroll], gv[kUnroll];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const uint32_t v = base + u * kThreads;
      if (v < params.n_vecs) {
        xv[u].load(params.x, v);
        gv[u].load(params.gate, v);
      }
    }
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const uint32_t v = base + u * kThreads;
      if (v < params.n_vecs) {
        vec_bf16_t ov;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const bf16_t s = s_lut[*reinterpret_cast<const uint16_t*>(&gv[u][i])];
          ov[i] = cast<bf16_t>(cast<fp32_t>(xv[u][i]) * cast<fp32_t>(s));
        }
        ov.store(params.out, v);
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int kThreads, int kUnroll, bool kUsePDL>
struct MlaOutputGateLutKernel {
  static constexpr auto kernel = mla_output_gate_lut_kernel<kThreads, kUnroll, kUsePDL>;
  static constexpr std::size_t kSmem = 65536 * sizeof(bf16_t);

  static void build(const tvm::ffi::TensorView lut) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({65536}).with_dtype<bf16_t>().with_device(device).verify(lut);
    LaunchKernel(256, 256, device.unwrap())(mla_output_gate_lut_build_kernel, static_cast<bf16_t*>(lut.data_ptr()));
  }

  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView gate,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView lut) {
    using namespace host;

    auto N_ = SymbolicSize{"numel"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(gate);
    TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({65536}).with_dtype<bf16_t>().with_device(device).verify(lut);

    const auto N = static_cast<uint32_t>(N_.unwrap());
    RuntimeCheck(N % 8 == 0, "numel must be divisible by 8");
    if (N == 0) return;

    const auto params = MlaOutputGateParams{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .gate = static_cast<const bf16_t*>(gate.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .n_vecs = N / 8,
    };
    const auto dev = device.unwrap();
    runtime::set_max_dynamic_smem_per_device<kernel>(dev, kSmem);
    const uint32_t per_cta = kThreads * kUnroll;
    const uint32_t n_blocks = std::min(runtime::get_sm_count(dev.device_id), (params.n_vecs + per_cta - 1) / per_cta);
    LaunchKernel(n_blocks, kThreads, dev, kSmem)
        .enable_pdl(kUsePDL)(kernel, params, static_cast<const uint4*>(lut.data_ptr()));
  }
};

}  // namespace sglang
