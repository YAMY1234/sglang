/**
 * \brief Combine of the FlashInfer NVLink one-sided fence all-to-all when every expert rank's
 * finalize has pushed its rows into the origin rank's own combine region (MSPARK_A2A_PUSH).
 *
 * workspace: [ep, stride] uint8, the symmetric workspace of NVLinkOneSidedAlltoAll.
 * output: [num_tokens, H] bf16, this rank's tokens.
 * Row p * T + i of this rank's combine region holds peer p's result for the token this rank
 * sent to p as its i-th row; (p, i) per top-k slot are dispatch's topk_target_{ranks,indices}.
 * The flag protocol, the timeout and the reduction are those of moeA2ACombineKernel (FlashInfer
 * 0.7.5.post1 moeAlltoAllKernels.cu), so the output is bit-identical to the pull combine.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cstdio>

namespace sglang {

struct A2APushCombineParams {
  uint8_t* workspace;  // peers write it: no __restrict__
  bf16_t* __restrict__ output;
  int64_t stride;
  int64_t flag_val_offset;
  int64_t flags_offset;
  int64_t ranks_offset;
  int64_t indices_offset;
  int64_t combine_offset;
  int64_t timeout_cycles;
  int tokens_per_rank;
  int num_tokens;
  int rank;
  int ep_size;
  int vecs_per_row;
};

namespace device::a2a_push_combine {

inline constexpr int kThreads = 256;

// Round flags: system-scope relaxed accesses, as publish_round_flag / wait_round_flag.
SGL_DEVICE void publish(uint32_t* address, uint32_t value) {
  asm volatile("st.relaxed.sys.u32 [%0], %1;" ::"l"(address), "r"(value) : "memory");
}

SGL_DEVICE void wait(const uint32_t* address, uint32_t expected, int64_t timeout_cycles, int rank, int peer) {
  const auto start = clock64();
  uint32_t observed;
  do {
    asm volatile("ld.relaxed.sys.u32 %0, [%1];" : "=r"(observed) : "l"(address) : "memory");
    if (observed == expected) return;
  } while (clock64() - start <= timeout_cycles);
  printf("push combine: rank %d timed out waiting for rank %d flag=%u expected=%u\n", rank, peer, observed, expected);
  asm volatile("trap;" ::: "memory");
}

// FlashInfer builds its combine with -use_fast_math: flush-to-zero adds, whatever our flags are.
SGL_DEVICE float add(float a, float b) {
  float c;
  asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
  return c;
}

SGL_DEVICE void load(const uint8_t* row, int vec, float (&v)[8]) {
  const uint4 raw = reinterpret_cast<const uint4*>(row)[vec];
  const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[2 * j] = __uint_as_float(words[j] << 16);
    v[2 * j + 1] = __uint_as_float(words[j] & 0xFFFF0000u);
  }
}

}  // namespace device::a2a_push_combine

// One CTA per local token; a rank without tokens still runs one CTA to take part in the round.
template <int kTopK, bool kUsePDL>
__global__ void __launch_bounds__(device::a2a_push_combine::kThreads)
    muse_spark_a2a_push_combine_kernel(const __grid_constant__ A2APushCombineParams p) {
  using namespace device;
  using namespace device::a2a_push_combine;
  static_assert(kTopK <= 8, "one lane reduces at most eight sources (vectorized_combine_impl, TOP_K <= 8)");
  const auto local = p.workspace + p.rank * p.stride;
  __shared__ const uint8_t* sources[kTopK];
  __shared__ int source_count;

  // Finalize (the primary) has completed and its stores, including those into peers' regions, are
  // performed and visible to this grid.
  PDLWaitPrimary<kUsePDL>();
  if (threadIdx.x < kWarpThreads) {
    const int lane = threadIdx.x;
    const auto flag_val = reinterpret_cast<volatile uint32_t*>(local + p.flag_val_offset);
    // Dispatch leaves flag_val odd (2N + 1); block 0 stores this round's 2N + 2 below. A block that
    // reads either value takes the same round, so no block reads a half-advanced round.
    const uint32_t v = *flag_val;
    const uint32_t round = v + (v & 1u);
    if (blockIdx.x == 0) {
      // Release: every store finalize made into peers' regions before our round flag.
      asm volatile("fence.release.sys;" ::: "memory");
      for (int peer = lane; peer < p.ep_size; peer += kWarpThreads)
        publish(reinterpret_cast<uint32_t*>(p.workspace + peer * p.stride + p.flags_offset) + p.rank, round);
      if (lane == 0) *flag_val = round;
    }
    const auto flags = reinterpret_cast<const uint32_t*>(local + p.flags_offset);
    for (int peer = lane; peer < p.ep_size; peer += kWarpThreads)
      wait(flags + peer, round, p.timeout_cycles, p.rank, peer);
    // Acquire: every peer's pushed rows before the loads below.
    asm volatile("fence.acquire.sys;" ::: "memory");
  }
  __syncthreads();
  if (blockIdx.x >= p.num_tokens) return;

  // Sources in top-k order, as vectorized_combine packs them.
  if (threadIdx.x < kTopK) {
    const int k = threadIdx.x;
    const int index = blockIdx.x * kTopK + k;
    const int target = reinterpret_cast<const int*>(local + p.indices_offset)[index];
    const uint32_t valid = __ballot_sync((1u << kTopK) - 1u, target >= 0);
    if (k == 0) source_count = __popc(valid);
    if (target >= 0) {
      const int peer = reinterpret_cast<const int*>(local + p.ranks_offset)[index];
      const int64_t row = static_cast<int64_t>(peer) * p.tokens_per_rank + target;
      sources[__popc(valid & ((1u << k) - 1u))] = local + p.combine_offset + row * p.vecs_per_row * 16;
    }
  }
  __syncthreads();

  // vectorized_combine_impl<16, bf16, bf16>: two sources add directly, more go through the
  // pairwise tree over eight zero-filled slots; then one round to bf16.
  const int count = source_count;
  const auto out = reinterpret_cast<uint4*>(p.output) + static_cast<int64_t>(blockIdx.x) * p.vecs_per_row;
  for (int vec = threadIdx.x; vec < p.vecs_per_row; vec += kThreads) {
    float value[8];
    if (count <= 2) {
      float left[8] = {}, right[8] = {};
      if (count > 0) load(sources[0], vec, left);
      if (count > 1) load(sources[1], vec, right);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        value[j] = add(left[j], right[j]);
    } else {
      float s[8][8] = {};
#pragma unroll
      for (int k = 0; k < 8; ++k)
        if (k < count) load(sources[k], vec, s[k]);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float p0 = add(s[0][j], s[1][j]);
        const float p1 = add(s[2][j], s[3][j]);
        const float p2 = add(s[4][j], s[5][j]);
        const float p3 = add(s[6][j], s[7][j]);
        value[j] = add(add(p0, p1), add(p2, p3));
      }
    }
    bf16x2_t packed[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      packed[j] = cast<bf16x2_t>(fp32x2_t{value[2 * j], value[2 * j + 1]});
    out[vec] = *reinterpret_cast<const uint4*>(packed);
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <int kTopK, bool kUsePDL>
struct MuseSparkA2APushCombine {
  static void
  run(const tvm::ffi::TensorView workspace,
      const tvm::ffi::TensorView output,
      int64_t rank,
      int64_t tokens_per_rank,
      int64_t flag_val_offset,
      int64_t flags_offset,
      int64_t ranks_offset,
      int64_t indices_offset,
      int64_t combine_offset,
      int64_t timeout_cycles) {
    using namespace host;

    auto E = SymbolicSize{"ep_size"};
    auto M = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({E, -1}).with_strides({-1, 1}).with_dtype<uint8_t>().with_device(device_).verify(workspace);
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(output);
    RuntimeCheck(H.unwrap() % 8 == 0, "hidden_size must be a multiple of 8");

    const auto num_tokens = static_cast<int>(M.unwrap());
    const auto params = A2APushCombineParams{
        .workspace = static_cast<uint8_t*>(workspace.data_ptr()),
        .output = static_cast<bf16_t*>(output.data_ptr()),
        .stride = workspace.stride(0),
        .flag_val_offset = flag_val_offset,
        .flags_offset = flags_offset,
        .ranks_offset = ranks_offset,
        .indices_offset = indices_offset,
        .combine_offset = combine_offset,
        .timeout_cycles = timeout_cycles,
        .tokens_per_rank = static_cast<int>(tokens_per_rank),
        .num_tokens = num_tokens,
        .rank = static_cast<int>(rank),
        .ep_size = static_cast<int>(E.unwrap()),
        .vecs_per_row = static_cast<int>(H.unwrap() / 8),
    };
    LaunchKernel(num_tokens > 0 ? num_tokens : 1, device::a2a_push_combine::kThreads, device_.unwrap())
        .config({.use_pdl = kUsePDL})(muse_spark_a2a_push_combine_kernel<kTopK, kUsePDL>, params);
  }
};

}  // namespace sglang
