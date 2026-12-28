/**
 * \brief Received expert ids -> per-expert row lists for the TRT-LLM gen FP4 MoE, right after the
 * FlashInfer NVLink one-sided fence dispatch (MSPARK_ROUTE_FUSED). One kernel does what
 * moeA2ASanitizeExpertIdsKernel, the scale-bits unpack and routingIndicesClusterKernel did:
 *
 * - waits for each peer's dispatch completion flag (one CTA per peer, so a CTA starts on its peer's
 *   rows as soon as that peer has arrived) and acquires the peer's rows and recv counter;
 * - writes invalid_id into the ids of rows at or past the peer's count (the sanitize);
 * - moves the per-token scale out of the block scales' sign bits (_ptfp4_scale_bits_kernel unpack);
 * - writes the routing metadata of one tile (FlashInfer RoutingMetadataBuffers): the same counts,
 *   CTA maps, padding and sizes as routingPermutation (RoutingKernel.cuh); rows of one expert are
 *   ordered by expanded index, where routingPermutation orders them by shared-memory atomics.
 *
 * workspace: [ep, stride] uint8, the symmetric workspace. ids: [ep * T, top_k] int32 and
 * sf: [ep * T, sf_row] uint8 are this rank's receive views; pts: [ep * T] fp32.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cooperative_groups.h>
#include <cstdint>
#include <cstdio>

namespace sglang {

struct A2ARouteParams {
  uint8_t* workspace;  // peers write it: no __restrict__
  int32_t* ids;
  uint8_t* sf;
  float* __restrict__ pts;
  int32_t* __restrict__ expanded_to_permuted;
  int32_t* __restrict__ permuted_to_token;
  int32_t* __restrict__ tokens_per_expert;
  int32_t* __restrict__ cta_to_batch;
  int32_t* __restrict__ cta_to_mn_limit;
  int32_t* __restrict__ padded_tokens;
  int32_t* __restrict__ live_ctas;
  int64_t stride;
  int64_t flag_val_offset;
  int64_t flags_offset;
  int64_t recv_counters_offset;
  int64_t timeout_cycles;
  int sf_row;
  int tokens_per_rank;
  int rank;
  int ep_size;
  int expert_offset;
  int num_experts;
  int tile;
  int invalid_id;
  int64_t* __restrict__ picks;
};

namespace device::a2a_route {

inline constexpr int kThreads = 256;
inline constexpr int kWarps = kThreads / 32;
inline constexpr int kRowsPerThread = 4;  // T <= 1024
inline constexpr int kLocalExperts = 16;
inline constexpr int kWords = kLocalExperts / 2;  // two 16-bit counters per word

SGL_DEVICE void wait(const uint32_t* address, uint32_t expected, int64_t timeout_cycles, int rank, int peer) {
  const auto start = clock64();
  uint32_t observed;
  do {
    asm volatile("ld.relaxed.sys.u32 %0, [%1];" : "=r"(observed) : "l"(address) : "memory");
    if (observed == expected) return;
  } while (clock64() - start <= timeout_cycles);
  printf("a2a route: rank %d timed out waiting for rank %d flag=%u expected=%u\n", rank, peer, observed, expected);
  asm volatile("trap;" ::: "memory");
}

// Counter x of a packed vector; selects over constant indices keep the vector in registers.
SGL_DEVICE uint32_t lane16(const uint32_t (&v)[kWords], int x) {
  uint32_t w = 0;
#pragma unroll
  for (int j = 0; j < kWords; ++j)
    w = (x >> 1) == j ? v[j] : w;
  return (w >> ((x & 1) * 16)) & 0xFFFFu;
}

SGL_DEVICE void add16(uint32_t (&v)[kWords], int x) {
#pragma unroll
  for (int j = 0; j < kWords; ++j)
    v[j] += (x >> 1) == j ? 1u << ((x & 1) * 16) : 0u;
}

// Exclusive scan of one 16-counter vector per thread over the CTA; `total` gets the CTA sum.
SGL_DEVICE void block_scan(uint32_t (&v)[kWords], uint32_t (&total)[kWords], uint32_t (*warp_sums)[kWords]) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  uint32_t incl[kWords];
#pragma unroll
  for (int j = 0; j < kWords; ++j) {
    incl[j] = v[j];
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      const uint32_t up = __shfl_up_sync(0xffffffffu, incl[j], d);
      if (lane >= d) incl[j] += up;
    }
  }
  if (lane == 31) {
#pragma unroll
    for (int j = 0; j < kWords; ++j)
      warp_sums[warp][j] = incl[j];
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < kWords; ++j) {
    uint32_t before = 0, all = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      before += w < warp ? warp_sums[w][j] : 0u;
      all += warp_sums[w][j];
    }
    v[j] = before + incl[j] - v[j];
    total[j] = all;
  }
  __syncthreads();
}

}  // namespace device::a2a_route

// One CTA per peer in one cluster of ep CTAs.
template <int kTopK, bool kUsePDL, bool kCountPicks, bool kLiveOnly>
__global__ void __launch_bounds__(device::a2a_route::kThreads)
    muse_spark_a2a_route_kernel(const __grid_constant__ A2ARouteParams p) {
  using namespace device;
  using namespace device::a2a_route;
  static_assert(kTopK == 8, "rows are read and written as two int4");
  namespace cg = cooperative_groups;
  auto cluster = cg::this_cluster();

  __shared__ int count_s;
  __shared__ uint32_t warp_sums[kWarps][kWords];
  __shared__ int peer_total[kLocalExperts];
  __shared__ int expert_base[kLocalExperts];
  __shared__ int expert_count[kLocalExperts];
  __shared__ int expert_cta[kLocalExperts + 1];
  __shared__ uint32_t prefix_s[kRowsPerThread * kThreads][kWords];  // per row: earlier rows of the peer, per expert

  const int peer = blockIdx.x;
  const int T = p.tokens_per_rank;
  const auto local = p.workspace + p.rank * p.stride;
  if (threadIdx.x == 0) {
    // flag_val was advanced by prepare-dispatch, which completed before any dispatch CTA passed its
    // griddepcontrol.wait, i.e. before this grid could launch; read it from L2.
    uint32_t v;
    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(v) : "l"(local + p.flag_val_offset) : "memory");
    // Peer's dispatch: payload stores, fence.release.sys, st.relaxed.sys flag. Ours: the relaxed.sys
    // poll that reads it, then fence.acquire.sys, before any load of the peer's rows or counter.
    wait(reinterpret_cast<const uint32_t*>(local + p.flags_offset) + peer, v, p.timeout_cycles, p.rank, peer);
    asm volatile("fence.acquire.sys;" ::: "memory");
    const uint32_t parity = ((v - 1u) >> 1u) & 1u;
    count_s = reinterpret_cast<const int*>(local + p.recv_counters_offset)[parity * p.ep_size + peer];
  }
  __syncthreads();
  const int count = count_s;
  const int lo = p.expert_offset;

  // Sanitize, unpack, and this row's local-expert counts; then rank each row within the peer.
  uint32_t carry[kWords] = {};
#pragma unroll
  for (int i = 0; i < kRowsPerThread; ++i) {
    const int r = threadIdx.x + i * kThreads;
    const int64_t row = static_cast<int64_t>(peer) * T + r;
    uint32_t v[kWords] = {};
    if (r < (kLiveOnly ? count : T)) {
      auto scale = reinterpret_cast<uint4*>(p.sf + row * p.sf_row);
      const uint4 s0 = scale[0], s1 = scale[1];
      const uint32_t w[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
      uint32_t bits = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        // Bit i of the scale is bit 7 of block scale i (byte i of the row).
        const uint32_t m = w[j] & 0x80808080u;
        bits |= (((m >> 7) & 1u) | ((m >> 14) & 2u) | ((m >> 21) & 4u) | ((m >> 28) & 8u)) << (4 * j);
      }
      scale[0] = make_uint4(s0.x & 0x7F7F7F7Fu, s0.y & 0x7F7F7F7Fu, s0.z & 0x7F7F7F7Fu, s0.w & 0x7F7F7F7Fu);
      scale[1] = make_uint4(s1.x & 0x7F7F7F7Fu, s1.y & 0x7F7F7F7Fu, s1.z & 0x7F7F7F7Fu, s1.w & 0x7F7F7F7Fu);
      p.pts[row] = __uint_as_float(bits);
    }
    if (r < T) {
      auto id_row = reinterpret_cast<int4*>(p.ids + row * kTopK);
      if (r < count) {
        const int4 a = id_row[0], b = id_row[1];
        const int e[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
          const int x = e[k] - lo;
          if (x >= 0 && x < kLocalExperts) add16(v, x);
        }
      } else {
        id_row[0] = id_row[1] = make_int4(p.invalid_id, p.invalid_id, p.invalid_id, p.invalid_id);
      }
    }
    if (i * kThreads < (kLiveOnly ? count : T)) {
      uint32_t total[kWords];
      block_scan(v, total, warp_sums);
#pragma unroll
      for (int j = 0; j < kWords; ++j) {
        prefix_s[r][j] = carry[j] + v[j];
        carry[j] += total[j];
      }
    }
  }
  if (threadIdx.x < kLocalExperts) peer_total[threadIdx.x] = lane16(carry, threadIdx.x);

  // Every peer's per-expert totals: barrier.cluster.arrive (release) / wait (acquire) around DSMEM.
  cluster.sync();
  if (threadIdx.x < 32) {
    const int x = threadIdx.x;
    int total = 0, before = 0, ctas = 0;
    if (x < kLocalExperts) {
      for (int q = 0; q < p.ep_size; ++q) {
        const int c = cluster.map_shared_rank(peer_total, q)[x];
        total += c;
        before += q < peer ? c : 0;
      }
      ctas = (total + p.tile - 1) / p.tile;
    }
    int cta_offset = ctas;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      const int up = __shfl_up_sync(0xffffffffu, cta_offset, d);
      if (x >= d) cta_offset += up;
    }
    cta_offset -= ctas;
    if (x < kLocalExperts) {
      expert_base[x] = cta_offset * p.tile + before;
      expert_count[x] = total;
      expert_cta[x] = cta_offset;
    }
    if (x == kLocalExperts - 1) expert_cta[kLocalExperts] = cta_offset + ctas;
  }
  // No DSMEM access after this; the matching wait comes before exit.
  __cluster_barrier_arrive();
  __syncthreads();

  // Sizes, per-expert counts, CTA maps and tile padding, as routingPermutation writes them.
  if (peer == 0) {
    if constexpr (kCountPicks) {
      if (threadIdx.x < kLocalExperts) p.picks[threadIdx.x] += expert_count[threadIdx.x];
    }
    for (int e = threadIdx.x; e < p.num_experts; e += kThreads) {
      const int x = e - lo;
      p.tokens_per_expert[e] = x >= 0 && x < kLocalExperts ? expert_count[x] : 0;
    }
    if (threadIdx.x == 0) {
      p.padded_tokens[0] = expert_cta[kLocalExperts] * p.tile;
      p.live_ctas[0] = expert_cta[kLocalExperts];
    }
  }
  for (int x = peer; x < kLocalExperts; x += p.ep_size) {
    const int first = expert_cta[x], ctas = expert_cta[x + 1] - first;
    const int end = first * p.tile + expert_count[x];
    for (int c = threadIdx.x; c < ctas; c += kThreads) {
      p.cta_to_batch[first + c] = x;
      p.cta_to_mn_limit[first + c] = min((first + c + 1) * p.tile, end);
    }
    for (int j = end + threadIdx.x; j < (first + ctas) * p.tile; j += kThreads)
      p.permuted_to_token[j] = -1;
  }

  // Scatter: rank of (row, expert) within the peer, plus the peer's and the expert's offsets.
#pragma unroll
  for (int i = 0; i < kRowsPerThread; ++i) {
    const int r = threadIdx.x + i * kThreads;
    if (r < T) {
      const int64_t row = static_cast<int64_t>(peer) * T + r;
      // Rows past the count were just set invalid by this thread; the others are re-read (L1).
      const auto id_row = reinterpret_cast<const int4*>(p.ids + row * kTopK);
      const int4 a = r < count ? id_row[0] : make_int4(-1, -1, -1, -1);
      const int4 b = r < count ? id_row[1] : make_int4(-1, -1, -1, -1);
      const int e[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
      int out[8];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        const int x = e[k] - lo;
        out[k] = -1;
        if (r < count && x >= 0 && x < kLocalExperts) {
          // A row may name one expert twice (counted twice above): later slots go after earlier ones.
          int dup = 0;
#pragma unroll
          for (int j = 0; j < k; ++j)
            dup += e[j] == e[k];
          out[k] = expert_base[x] + static_cast<int>((prefix_s[r][x >> 1] >> ((x & 1) * 16)) & 0xFFFFu) + dup;
          p.permuted_to_token[out[k]] = static_cast<int>(row);
        }
      }
      auto dst = reinterpret_cast<int4*>(p.expanded_to_permuted + row * kTopK);
      dst[0] = make_int4(out[0], out[1], out[2], out[3]);
      dst[1] = make_int4(out[4], out[5], out[6], out[7]);
    }
  }

  // Dispatch (the primary) finishes once its last CTA sees the flags we saw; waiting here keeps
  // "this grid complete => dispatch complete" for the kernels after us. Trigger after all writes.
  PDLWaitPrimary<kUsePDL>();
  __syncthreads();
  PDLTriggerSecondary<kUsePDL>();
  __cluster_barrier_wait();
}

template <int kTopK, bool kUsePDL, bool kLiveOnly = false>
struct MuseSparkA2ARoute {
  static void
  run(const tvm::ffi::TensorView workspace,
      const tvm::ffi::TensorView ids,
      const tvm::ffi::TensorView sf,
      const tvm::ffi::TensorView pts,
      const tvm::ffi::TensorView expanded_to_permuted,
      const tvm::ffi::TensorView permuted_to_token,
      const tvm::ffi::TensorView tokens_per_expert,
      const tvm::ffi::TensorView cta_to_batch,
      const tvm::ffi::TensorView cta_to_mn_limit,
      const tvm::ffi::TensorView padded_tokens,
      const tvm::ffi::TensorView live_ctas,
      int64_t rank,
      int64_t tokens_per_rank,
      int64_t flag_val_offset,
      int64_t flags_offset,
      int64_t recv_counters_offset,
      int64_t expert_offset,
      int64_t tile,
      int64_t invalid_id,
      int64_t timeout_cycles,
      const tvm::ffi::Optional<tvm::ffi::TensorView> picks) {
    using namespace host;
    using namespace device::a2a_route;

    auto E = SymbolicSize{"ep_size"};
    auto N = SymbolicSize{"num_rows"};
    auto S = SymbolicSize{"sf_row"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({E, -1}).with_strides({-1, 1}).with_dtype<uint8_t>().with_device(device_).verify(workspace);
    TensorMatcher({N, kTopK}).with_dtype<int32_t>().with_device(device_).verify(ids);
    TensorMatcher({N, S}).with_dtype<uint8_t>().with_device(device_).verify(sf);
    TensorMatcher({N}).with_dtype<float>().with_device(device_).verify(pts);
    if (picks.has_value()) {
      TensorMatcher({kLocalExperts}).with_dtype<int64_t>().with_device(device_).verify(picks.value());
    }
    const auto ep_size = static_cast<int>(E.unwrap());
    const auto T = static_cast<int>(tokens_per_rank);
    RuntimeCheck(N.unwrap() == static_cast<int64_t>(ep_size) * T, "ids rows must be ep_size * tokens_per_rank");
    RuntimeCheck(T <= kThreads * kRowsPerThread, "a2a route handles at most 1024 rows per peer");
    RuntimeCheck(ep_size <= kLocalExperts, "a2a route runs one cluster of at most 16 CTAs");
    RuntimeCheck(
        (reinterpret_cast<uintptr_t>(ids.data_ptr()) | reinterpret_cast<uintptr_t>(sf.data_ptr()) |
         static_cast<uintptr_t>(S.unwrap())) % 16 == 0,
        "ids and scale rows must be 16-byte aligned");

    const auto params = A2ARouteParams{
        .workspace = static_cast<uint8_t*>(workspace.data_ptr()),
        .ids = static_cast<int32_t*>(ids.data_ptr()),
        .sf = static_cast<uint8_t*>(sf.data_ptr()),
        .pts = static_cast<float*>(pts.data_ptr()),
        .expanded_to_permuted = static_cast<int32_t*>(expanded_to_permuted.data_ptr()),
        .permuted_to_token = static_cast<int32_t*>(permuted_to_token.data_ptr()),
        .tokens_per_expert = static_cast<int32_t*>(tokens_per_expert.data_ptr()),
        .cta_to_batch = static_cast<int32_t*>(cta_to_batch.data_ptr()),
        .cta_to_mn_limit = static_cast<int32_t*>(cta_to_mn_limit.data_ptr()),
        .padded_tokens = static_cast<int32_t*>(padded_tokens.data_ptr()),
        .live_ctas = static_cast<int32_t*>(live_ctas.data_ptr()),
        .stride = workspace.stride(0),
        .flag_val_offset = flag_val_offset,
        .flags_offset = flags_offset,
        .recv_counters_offset = recv_counters_offset,
        .timeout_cycles = timeout_cycles,
        .sf_row = static_cast<int>(S.unwrap()),
        .tokens_per_rank = T,
        .rank = static_cast<int>(rank),
        .ep_size = ep_size,
        .expert_offset = static_cast<int>(expert_offset),
        .num_experts = static_cast<int>(tokens_per_expert.size(0)),
        .tile = static_cast<int>(tile),
        .invalid_id = static_cast<int>(invalid_id),
        .picks = picks.has_value() ? static_cast<int64_t*>(picks.value().data_ptr()) : nullptr,
    };
    const auto launch = [&]<bool kCountPicks>() {
      const auto kernel = muse_spark_a2a_route_kernel<kTopK, kUsePDL, kCountPicks, kLiveOnly>;
      static const bool non_portable = [&] {
        CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        return true;
      }();
      (void)non_portable;
      LaunchKernel(ep_size, kThreads, device_.unwrap())
          .config({.use_pdl = kUsePDL, .cluster_dim = dim3(ep_size)})(kernel, params);
    };
    if (picks.has_value()) {
      launch.template operator()<true>();
    } else {
      launch.template operator()<false>();
    }
  }
};

}  // namespace sglang
