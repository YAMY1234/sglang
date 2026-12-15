// Custom all-reduce kernels over the decoupled Communicator storage plane.
//
// Four algorithms are provided behind one entry point:
//   - 1shot_push: lamport-style push of local data to every peer's push
//     workspace, then a local polling reduce (best at small sizes).
//   - 2shot_push: the same lamport push, but each chunk goes only to its
//     owner rank, which reduces it and pushes the sum to every other rank.
//     Same traffic as 2shot_pull, with no barriers and no remote loads.
//   - 1shot_pull: every rank reduces all peers' data (from the symmetric pull
//     workspaces, a CUDA-graph pointer table, or a multicast address).
//   - 2shot_pull: reduce-scatter fused with all-gather; each rank reduces its
//     shard in place so every workspace ends up holding the full result.
//
// Unlike the previous implementation, the kernels carry no storage or IPC
// logic: all pointers arrive via the communication planes (owned by Python)
// and the per-call params. The push and pull families take disjoint params,
// so neither carries the other's pointer table into its grid constants.
//
// The pull family reduces over the pull plane's workspaces, which exist
// because this kernel's callers hand it plain tensors: the host stages the
// input in and copies the result back out. Callers that already allocate
// from symmetric memory (the K3 fused paths) reduce in place instead and
// borrow the plane only to barrier on.
#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include <tvm/ffi/extra/stl.h>
#include <tvm/ffi/object.h>

#include <cstdint>
#include <cstring>
#include <string>

namespace sglang {

using device::distributed::PullWorkSpace, device::distributed::PushWorkSpace;
using host::distributed::CommunicatorRef;

inline constexpr uint32_t kMaxWorldSize = device::distributed::kMaxWorldSize;

template <uint32_t kWorldSize>
struct AllReducePushParams {
  const void* __restrict__ input;
  void* __restrict__ output;
  uint32_t num_vecs;
  uint32_t rank;
  PushWorkSpace<kWorldSize> ws;
};

template <uint32_t kWorldSize>
struct AllReducePullParams {
  void* __restrict__ output;
  uint32_t num_vecs;
  uint32_t rank;
  void* const* __restrict__ graph_params;
  PullWorkSpace<kWorldSize> ws;
};

/// `vec_offset` is a *vector index* and must stay folded into the base pointers
/// here: a typed 32-bit bias becomes one widening multiply-add off a
/// constant-bank base, which ptxas keeps on the uniform datapath, so the whole
/// peer table lives in uniform registers. Biasing `vid` at each access instead,
/// or using a 64-bit byte bias (the uniform datapath has no 64-bit add), makes
/// all `kWorldSize` addresses thread-varying and costs 2shot ~12 registers per
/// thread and ~10% throughput.
template <typename V, uint32_t kWorldSize, bool kUseGraph>
struct LoadStoreImpl {
 public:
  static constexpr uint32_t size() {
    return kWorldSize;
  }
  SGL_DEVICE LoadStoreImpl(const AllReducePullParams<kWorldSize>& params, uint32_t vec_offset = 0) {
    if constexpr (kUseGraph) {
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        m_data[i] = reinterpret_cast<V*>(params.graph_params[i]) + vec_offset;
      }
    } else {
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        m_data[i] = reinterpret_cast<V*>(params.ws.workspaces[i]) + vec_offset;
      }
    }
  }

  SGL_DEVICE void load_reduce(V& vec, uint32_t vid) const {
    V vecs[kWorldSize];
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      vecs[i].load(m_data[i], vid);
    }
    vec = device::reduce_vec(vecs);
  }

  SGL_DEVICE void store_multi(const V& val, uint32_t vid) const {
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      val.store(m_data[i], vid);
    }
  }

 private:
  V* m_data[kWorldSize];
};

template <typename V, uint32_t kWorldSize, bool kUseGraph>
struct MultiCastImpl {
 public:
  static_assert(kUseGraph == false);
  static constexpr uint32_t size() {
    return kWorldSize;
  }

  SGL_DEVICE MultiCastImpl(const AllReducePullParams<kWorldSize>& params, uint32_t vec_offset = 0)
      : m_multicast_ptr(reinterpret_cast<V*>(params.ws.mc_workspace) + vec_offset) {}

  SGL_DEVICE void load_reduce(V& vec, uint32_t vid) const {
    device::ptx::ld_multimem_16B(vec, m_multicast_ptr, vid);
  }

  SGL_DEVICE void store_multi(const V& val, uint32_t vid) const {
    return device::ptx::st_multimem_16B(val, m_multicast_ptr, vid);
  }

 private:
  V* m_multicast_ptr;
};

#define ALL_REDUCE_KERNEL __global__ __launch_bounds__(1024, 1)

template <typename T, uint32_t kWorldSize, bool kUsePDL>
ALL_REDUCE_KERNEL void all_reduce_1shot_push_kernel(const __grid_constant__ AllReducePushParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  using Lamport = distributed::LamportTrait<T, kVecSize * 2, /*kAtom=*/4>;
  const auto r = params.rank;
  const auto num_vecs = params.num_vecs;
  const auto num_threads = blockDim.x * gridDim.x;
  // Round-robin warps to blocks rather than giving each block a contiguous run.
  // The grid is pinned to the counter array, so once `num_vecs` stops filling
  // `gridDim * blockDim` a block-major index leaves the tail CTAs with nothing
  // to do; that happens over a whole 2x band of sizes, between the point where
  // `choose_block_size` gives up on 512 and the point where 1024 threads fill
  // the grid again.
  const auto warp_in_block = threadIdx.x / kWarpThreads;
  const auto lane_id = threadIdx.x % kWarpThreads;
  const auto global_warp_id = blockIdx.x + gridDim.x * warp_in_block;
  const auto global_tid = global_warp_id * kWarpThreads + lane_id;
  PDLWaitPrimary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};

  // push to peer
  void* push_ptrs[kWorldSize];
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    push_ptrs[i] = epoch.slot_ptr(/*dst=*/i, /*src=*/r);
  }

  for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
    vec_t vec;
    vec.load(params.input, vid);
    Lamport::clear_pos_zero(vec.data());
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      ptx::st_relaxed_16B(vec, push_ptrs[i], vid);
    }
  }

  // poll from local
  void* poll_ptrs[kWorldSize];
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    poll_ptrs[i] = epoch.slot_ptr(/*dst=*/r, /*src=*/i);
  }
  vec_t pos_zero_vec;
  Lamport::fill_pos_zero(pos_zero_vec.data());

  for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
    vec_t vec[kWorldSize];
    do {
      bool has_zero = false;
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        ptx::ld_relaxed_16B(vec[i], poll_ptrs[i], vid);
      }
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        has_zero |= Lamport::has_pos_zero(vec[i].data());
      }
      if (!has_zero) break;
    } while (true);
    const auto out_vec = reduce_vec(vec);
    out_vec.store(params.output, vid);
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      ptx::st_global_16B(pos_zero_vec, poll_ptrs[i], vid);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  epoch.flip();
}

/// Chunk c of the flat tensor is owned by rank c. A slot (dst, src) holds two
/// `chunk_vecs` halves: [0, chunk) takes src's partial of chunk dst, and
/// [chunk, 2 * chunk) takes src's reduced chunk src. The (r, r) slot is unused:
/// the owner reads its own partial straight from the input.
template <typename T, uint32_t kWorldSize, bool kUsePDL>
ALL_REDUCE_KERNEL void all_reduce_2shot_push_kernel(const __grid_constant__ AllReducePushParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  constexpr uint32_t kFan = kWorldSize - 1;
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  using Lamport = distributed::LamportTrait<T, kVecSize * 2, /*kAtom=*/4>;
  const auto r = params.rank;
  const auto num_vecs = params.num_vecs;
  const auto chunk_vecs = div_ceil(num_vecs, kWorldSize);
  const auto get_chunk_len = [&](uint32_t c) {  //
    return min(chunk_vecs, num_vecs - min(num_vecs, c * chunk_vecs));
  };
  const auto num_threads = blockDim.x * gridDim.x;
  const auto num_warps = num_threads / kWarpThreads;
  const auto warp_in_block = threadIdx.x / kWarpThreads;
  const auto lane_id = threadIdx.x % kWarpThreads;
  const auto global_warp_id = blockIdx.x + gridDim.x * warp_in_block;
  const auto global_tid = global_warp_id * kWarpThreads + lane_id;

  // peer will cover 0..kWorldSize - 1, except for local rank `r`
  const auto peer = (r + 1 + global_warp_id % kFan) % kWorldSize;
  const auto group_warps = num_warps / kFan + (global_warp_id % kFan < num_warps % kFan ? 1 : 0);
  const auto group_tid = (global_warp_id / kFan) * kWarpThreads + lane_id;
  const auto group_stride = group_warps * kWarpThreads;
  const auto peer_len = get_chunk_len(peer);

  PDLWaitPrimary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};

  // reduce-scatter: my partial of the peer's chunk to its owner
  {
    const auto push_ptr = epoch.slot_ptr(/*dst=*/peer, /*src=*/r);
    for (auto j = group_tid; j < peer_len; j += group_stride) {
      vec_t vec;
      vec.load(params.input, peer * chunk_vecs + j);
      Lamport::clear_pos_zero(vec.data());
      ptx::st_relaxed_16B(vec, push_ptr, j);
    }
  }

  vec_t pos_zero_vec;
  Lamport::fill_pos_zero(pos_zero_vec.data());

  void* poll_ptrs[kWorldSize];
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    poll_ptrs[i] = epoch.slot_ptr(/*dst=*/r, /*src=*/i);
  }

  // reduce my chunk, keep it and fan it out
  const auto my_len = get_chunk_len(r);
  for (auto j = global_tid; j < my_len; j += num_threads) {
    const auto vid = r * chunk_vecs + j;
    vec_t vec[kWorldSize];
    vec_t local_vec;
    local_vec.load(params.input, vid);
    do {
      bool has_zero = false;
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (i != r) ptx::ld_relaxed_16B(vec[i], poll_ptrs[i], j);
      }
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        has_zero |= ((i != r) & Lamport::has_pos_zero(vec[i].data()));
      }
      if (!has_zero) break;
    } while (true);
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      if (i == r) vec[i] = local_vec;
    }
    auto out_vec = reduce_vec(vec);
    // remap before the local store too, so every rank holds identical bits
    Lamport::clear_pos_zero(out_vec.data());
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      if (i != r) ptx::st_relaxed_16B(out_vec, epoch.slot_ptr(/*dst=*/i, /*src=*/r), chunk_vecs + j);
    }
    out_vec.store(params.output, vid);
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      if (i != r) ptx::st_global_16B(pos_zero_vec, poll_ptrs[i], j);
    }
  }

  // all-gather: drain the peer's reduced chunk
  {
    const auto poll_ptr = epoch.slot_ptr(/*dst=*/r, /*src=*/peer);
    for (auto j = group_tid; j < peer_len; j += group_stride) {
      vec_t vec;
      do {
        ptx::ld_relaxed_16B(vec, poll_ptr, chunk_vecs + j);
      } while (Lamport::has_pos_zero(vec.data()));
      vec.store(params.output, peer * chunk_vecs + j);
      ptx::st_global_16B(pos_zero_vec, poll_ptr, chunk_vecs + j);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  epoch.flip();
}

template <typename Impl, typename T, uint32_t kWorldSize, bool kUsePDL>
ALL_REDUCE_KERNEL void all_reduce_1shot_pull_kernel(const __grid_constant__ AllReducePullParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  const auto num_vecs = params.num_vecs;
  const auto impl = Impl{params};
  PDLWaitPrimary<kUsePDL>();
  const auto barrier = distributed::Barrier<kWorldSize>{
      params.ws.semaphores.data(),
      params.rank,
      /*num_arrives=*/2,
  };
  barrier.arrive_relaxed(/*n=*/0);
  __syncthreads();

  const auto num_threads = blockDim.x * gridDim.x;
  const auto global_tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
    vec_t vec;
    impl.load_reduce(vec, vid);
    vec.store(params.output, vid);
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  barrier.arrive_relaxed(/*n=*/1);
}

template <typename Impl, typename T, uint32_t kWorldSize, bool kUsePDL>
ALL_REDUCE_KERNEL void all_reduce_2shot_pull_kernel(const __grid_constant__ AllReducePullParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  const auto num_total_vecs = params.num_vecs;
  const auto avg_vecs = num_total_vecs / kWorldSize;
  const auto rem_vecs = num_total_vecs % kWorldSize;
  const auto num_vecs = avg_vecs + (params.rank < rem_vecs ? 1 : 0);
  const auto vec_offset = params.rank * avg_vecs + min(params.rank, rem_vecs);
  const auto impl = Impl{params, vec_offset};
  PDLWaitPrimary<kUsePDL>();
  const auto barrier = distributed::Barrier<kWorldSize>{
      params.ws.semaphores.data(),
      params.rank,
      /*num_arrives=*/2,
  };
  barrier.arrive_relaxed(/*n=*/0);
  __syncthreads();

  const auto num_threads = blockDim.x * gridDim.x;
  const auto global_tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
    vec_t vec;
    impl.load_reduce(vec, vid);
    impl.store_multi(vec, vid);
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  barrier.arrive_rel_acq(/*n=*/1);
}

template <uint32_t N>
__global__ void memcpy_kernel(void* __restrict__ dst, const void* __restrict__ src, uint32_t num_vecs) {
  static_assert(N % 4 == 0, "at least 4-bytes aligned for uint32_t load/store");
  using vec_t = device::AlignedVector<uint32_t, N / 4>;
  const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();
  if (tid < num_vecs) {
    vec_t vec;
    vec.load(src, tid);
    vec.store(dst, tid);
  }
}

inline auto choose_block_size(uint32_t num_threads) -> uint32_t {
  static const uint32_t kNumSM = [] {
    int device = 0;
    CHECK_CUDA(cudaGetDevice(&device));
    return host::runtime::get_sm_count(device);
  }();
  for (const uint32_t block_size : {128u, 256u, 512u}) {
    if (host::div_ceil(num_threads, block_size) <= kNumSM) return block_size;
  }
  return 1024u;
}

template <typename T, uint32_t kWorldSize, bool kUsePDL>
struct AllReduceKernel {
 private:
  using Tensor = tvm::ffi::Tensor;
  using TensorView = tvm::ffi::TensorView;
  using PushParams = AllReducePushParams<kWorldSize>;
  using PullParams = AllReducePullParams<kWorldSize>;
  using vec_t = device::AlignedVector<packed_t<T>, 16 / (sizeof(T) * 2)>;

 public:
  static Tensor
  run(const CommunicatorRef comm_ref,
      const Tensor in,
      const std::string algo,
      const tvm::ffi::Optional<TensorView> graph_params_opt,
      const bool use_multicast) {
    using namespace host;
    const auto& comm = *comm_ref.get();
    CHECK_HOST(algo == "1shot_pull" || algo == "2shot_pull" || algo == "1shot_push" || algo == "2shot_push") << algo;
    CHECK_HOST(comm.get_world_size() == kWorldSize) << comm.get_world_size();
    CHECK_HOST(in.IsContiguous() && is_type<T>(in.dtype()) && in.device().device_type == kDLCUDA);
    const auto num_elems_int64 = in.numel();
    const auto num_elems = static_cast<uint32_t>(num_elems_int64);
    const auto nbytes = static_cast<int64_t>(num_elems_int64 * sizeof(T));
    CHECK_HOST(static_cast<int64_t>(num_elems) == num_elems_int64) << num_elems_int64;
    CHECK_HOST(reinterpret_cast<intptr_t>(in.data_ptr()) % 16 == 0 && nbytes % 16 == 0);
    const auto num_vecs = static_cast<uint32_t>(num_elems / (16 / sizeof(T)));
    const auto stream = LaunchKernel::resolve_device(in.device());
    const auto use_graph = graph_params_opt.has_value();

    if (algo == "1shot_push" || algo == "2shot_push") {
      CHECK_HOST(!use_graph && !use_multicast);
      const auto& push = comm.get_push_obj();
      const auto two_shot = algo == "2shot_push";
      const auto chunk_vecs = div_ceil(num_vecs, kWorldSize);
      Tensor out = ffi::empty_like(in);
      const auto params = PushParams{
          .input = in.data_ptr(),
          .output = out.data_ptr(),
          .num_vecs = num_vecs,
          .rank = push.rank,
          .ws = push.get_workspace<kWorldSize>(two_shot ? int64_t{2} * chunk_vecs * 16 : nbytes),
      };
      const auto kernel = two_shot ? all_reduce_2shot_push_kernel<T, kWorldSize, kUsePDL>
                                   : all_reduce_1shot_push_kernel<T, kWorldSize, kUsePDL>;
      // the grid is bound to the counter array and must stay constant
      auto block_size = choose_block_size(num_vecs);
      if (two_shot) {
        // at least `kWorldSize - 1` warps in all, 1 for each peer
        block_size = std::max(block_size, 32u * div_ceil(kWorldSize - 1, push.num_blocks));
      }
      LaunchKernel(push.num_blocks, block_size, stream)  //
          .enable_pdl(kUsePDL)(kernel, params);
      return out;
    }

    const auto& pull = comm.get_pull_obj();
    const auto graph_params = use_graph ? graph_params_opt.value().data_ptr() : nullptr;
    // only 2shot pull + graph mode forces inplace implementation
    const auto is_inplace = use_graph && algo == "2shot_pull";
    Tensor out = is_inplace ? in : ffi::empty_like(in);
    const auto params = PullParams{
        .output = out.data_ptr(),
        .num_vecs = num_vecs,
        .rank = pull.rank,
        .graph_params = static_cast<void* const*>(graph_params),
        // Graph mode reduces over the caller's own registered buffers and only
        // barriers on this plane; the eager modes stage the input through it.
        .ws = pull.get_workspace<kWorldSize>(use_graph ? 0 : nbytes),
    };
    const auto& ws = params.ws;
    CHECK_HOST(!use_multicast || ws.mc_workspace != nullptr) << "multicast needs a plane with an mc workspace";

    const auto cuda_memcpy = [&](void* dst, const void* src) {
      if constexpr (SGL_ARCH_HOPPER_OR_GREATER) {  // PDL memcpy is faster
        // based on micro benchmark, only enable when batch size is small + aligned
        constexpr int64_t threshold_MB = SGL_ARCH_BLACKWELL_OR_GREATER ? 1024 : 8;
        if (nbytes % device::kMaxVecBytes == 0 && nbytes <= threshold_MB * 1024 * 1024) {
          const auto copy_kernel = memcpy_kernel<device::kMaxVecBytes>;
          const uint32_t num_copy_vecs = nbytes / device::kMaxVecBytes;
          const uint32_t num_copy_threads = 128u;
          const uint32_t num_copy_blocks = div_ceil(num_copy_vecs, num_copy_threads);
          LaunchKernel(num_copy_blocks, num_copy_threads, stream)
              .enable_pdl(kUsePDL)(copy_kernel, dst, src, num_copy_vecs);
          return;
        }
      }
      // safe fallback to cudaMemcpyAsync for large size or older architecture
      CHECK_CUDA(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToDevice, stream));
    };
    const uint32_t num_blocks = comm.get_pull_blocks();
    const auto local_workspace = ws.workspaces[pull.rank];

    using LS = LoadStoreImpl<vec_t, kWorldSize, /*kUseGraph=*/false>;
    using LS_GRAPH = LoadStoreImpl<vec_t, kWorldSize, /*kUseGraph=*/true>;
    using MC = MultiCastImpl<vec_t, kWorldSize, /*kUseGraph=*/false>;
    if (algo == "1shot_pull") {
      // first copy to the workspace
      CHECK_HOST(!use_multicast);
      if (!use_graph) cuda_memcpy(local_workspace, in.data_ptr());
      const auto kernel = use_graph ? all_reduce_1shot_pull_kernel<LS_GRAPH, T, kWorldSize, kUsePDL>
                                    : all_reduce_1shot_pull_kernel<LS, T, kWorldSize, kUsePDL>;
      // then launch kernel to reduce and write to output
      LaunchKernel(num_blocks, choose_block_size(num_vecs), stream)  //
          .enable_pdl(kUsePDL)(kernel, params);
    } else /* algo == "2shot_pull" */ {
      const uint32_t avg_vecs = div_ceil(num_vecs, kWorldSize);
      // first copy to the workspace
      if (!use_graph) cuda_memcpy(local_workspace, in.data_ptr());

      // then launch kernel to reduce in the workspace
      if (use_multicast) {
        CHECK_HOST(!use_graph);
        const auto kernel = all_reduce_2shot_pull_kernel<MC, T, kWorldSize, kUsePDL>;
        // NOTE: too much traffic will degrade performance in multicast impl
        constexpr uint32_t kMulticastNumThreads = 512u;
        const auto num_blocks = comm.get_pull_multicast_blocks();
        LaunchKernel(num_blocks, kMulticastNumThreads, stream)  //
            .enable_pdl(kUsePDL)(kernel, params);
      } else {
        const auto kernel = use_graph ? all_reduce_2shot_pull_kernel<LS_GRAPH, T, kWorldSize, kUsePDL>
                                      : all_reduce_2shot_pull_kernel<LS, T, kWorldSize, kUsePDL>;
        LaunchKernel(num_blocks, choose_block_size(avg_vecs), stream)  //
            .enable_pdl(kUsePDL)(kernel, params);
      }

      // finally copy from the workspace to output
      if (!use_graph) cuda_memcpy(out.data_ptr(), local_workspace);
    }
    return out;
  }
};

}  // namespace sglang

// K31HT>>> DRAFT_AR_SITE,DRAFT_SITE_EPI (H584: the shipped k31ht_draft_ar_site.cuh, compiled only into the module that passes -DK31HT_SRC_DRAFT_AR_SITE=1;
// a base-verified overlay may change this existing JIT source but not add one. Without K31HT_SRC_DRAFT_AR_SITE this block
// preprocesses away, so the stock translation unit is unchanged.)
#ifdef K31HT_SRC_DRAFT_AR_SITE
// K31HT_DRAFT_AR_SITE (default off): one kernel per DFlash draft-layer site on the HT (Grace-form) drafter,
// replacing the stock chain
//     all_reduce_2shot_push (custom_all_reduce.cuh)  ->  DFlashGroupedConv.finish (Triton, side 1)
//     ->  RMSNorm(x, residual) (sgl_kernel fused_add_rmsnorm = flashinfer CuTe FusedAddRMSNormKernel)
// with the SAME arithmetic, so the outputs (normed rows and the updated residual) are bit-identical to the chain:
//   * reduce: reduce_vec over the world_size partials in rank order (fp32, acc starts at rank 0, one RN round to bf16),
//     with the stock push zero handling: 2shot_push = the stock chunk owner's partial raw, every other rank's partial with the
//     Lamport pos-zero remap, and the remap applied to the reduced vector; 1shot_push = every partial remapped, the sum stored as is
//     (custom_all_reduce.cuh all_reduce_{1,2}shot_push_kernel; the caller names which one the stock dispatch would run);
//   * conv side 1: c_k = f32(base_k) + f32(delta_k); out = fma(c0, y[t], c1 * (y[t-1] or +0)); RN to bf16 (the served Triton
//     PTX: mul.f32x2 c1 * shifted, then fma.rn.f32x2 c0, x, that; P1 conv_triton.ptx l.437-439. The other contraction,
//     fma(c1, y[t-1], c0 * y[t]), differs in rare words (htarsite P14, Hecate 998261: 1 word at 448 x Q8) - it is now a mutant);
//   * add + norm: h = f32(x) + f32(residual); residual <- bf16(h); sum of h*h in flashinfer's thread mapping
//     (128 threads per row, thread k owns columns 8k + v + 1024b) and reduction order; rstd = rsqrt.approx(sum / H + eps);
//     out <- bf16((h * rstd) * w).
// The exact in-thread order / mean / rsqrt / conv forms were pinned by probe P1 (lanes/htarsite, Hecate 996924, VR200, flashinfer 0.7.2:
// 128 threads x 7 vector blocks per row, cluster 1; in-thread fma sequence, butterfly 1..16, div.rn mean, rsqrt.approx; Triton conv
// PTX = fma.rn.f32 form), bit-exact on 12 cells against the served Triton conv + sgl_kernel fused_add_rmsnorm.
//
// Protocol (per call, on the CustomAllReduceV2 push plane, same per-block epoch and grid = push.num_blocks as the stock push
// kernels, so the plane's phase counters stay consistent across stock and site calls):
//   A  reduce-scatter push: rank r sends its partial of owner k's column chunk [k * kColVecs, (k + 1) * kColVecs) of every
//      row (16 B vectors, Lamport pos-zero remap) into slot (dst k, src r), region RS;
//   B  owner reduce + conv: rank r (owner of column chunk r) walks each draft block of Q rows down one 16 B column vector,
//      reduces the world_size partials of each row, convolves (y[t-1] is the previous row of the same walk), and publishes the
//      bf16 conv output (remapped) into slot (dst every rank, src r), region AG: one multimem store, or world_size unicast stores
//      (its own slot included); it re-arms the RS words it consumed;
//   C  add + norm: every rank, one 128-thread group per row (flashinfer's mapping), polls the row's AG words from the 8 owners,
//      re-arms them, adds the residual, reduces, normalizes and stores out / residual.
// Every slot word has one writer and one consumer that re-arms it (as the stock 2shot_push); B depends only on A, C only on B,
// and every CTA runs A before B before C with the whole grid resident (grid = push.num_blocks = num_sm, 1 CTA per SM), as the
// stock push kernels.
//
// Known edge (by construction, not reachable by real drafter data in practice): the stock chain treats the stock chunk owner's
// partial as raw. A received word 0x00008000 (lo -0.0, hi +0.0) from that rank is taken as the remapped +0.0 pair; a genuine
// (-0.0, +0.0) partial pair from the stock owner would differ only in the sign of an exactly-zero sum. Likewise the published
// conv output is remapped (a (+0, +0) pair becomes (-0, +0)); h differs only where that x pair is exactly zero AND the residual
// element is exactly -0.0.
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/ptx.cuh>

#include <tvm/ffi/extra/stl.h>

#include <cstdint>

namespace sglang {

using host::distributed::CommunicatorRef;

namespace k31ht_arsite {

inline constexpr uint32_t kHidden = 7168;
inline constexpr uint32_t kRowVecs = kHidden / 8;  // 896 vectors of 8 bf16
inline constexpr uint32_t kTaps = 2;
inline constexpr uint32_t kGroup = 16;
inline constexpr uint32_t kGroups = kHidden / kGroup;  // 448
inline constexpr uint32_t kNormThreads = 128;           // flashinfer threads_per_row for H 7168 (P1 checks)
inline constexpr uint32_t kNormVecBlocks = kRowVecs / kNormThreads;  // 7
inline constexpr uint32_t kBlockThreads = 512;          // 4 row groups per CTA; 128 regs per thread at 1 CTA per SM
inline constexpr uint32_t kGroupsPerBlock = kBlockThreads / kNormThreads;
inline constexpr uint32_t kPackedNegZero = 0x00008000u;  // LamportTrait<bf16, 8, 4>::kNegZero as the packed word

// Arithmetic switches (pinned by P1; see the header).
// Conv contraction: 2 = the served Triton form fma(c0, y, c1 * p) (default); 1 = fma(c1, p, c0 * y) (mutant; the pre-11-07 23:5x form);
// 0 = c0 * y + c1 * p, no contraction (mutant). K31HT_ARSITE_CONV_FMA=0 (older rigs) still selects 0.
#ifndef K31HT_ARSITE_CONV_FORM
#if defined(K31HT_ARSITE_CONV_FMA) && (K31HT_ARSITE_CONV_FMA == 0)
#define K31HT_ARSITE_CONV_FORM 0
#else
#define K31HT_ARSITE_CONV_FORM 2
#endif
#endif
#ifndef K31HT_ARSITE_ARONLY
#define K31HT_ARSITE_ARONLY 0  // rig-only diagnostic: the site's all-reduce protocol alone (no conv / add / norm; out = reduced rows)
#endif
#ifndef K31HT_ARSITE_SQ_ORDER
#define K31HT_ARSITE_SQ_ORDER 1  // 1 (P1, MEASURED on VR200 flashinfer 0.7.2): sequential fma(h, h, acc), column-in-vector fastest
#endif                           // then vector block; 0 (h*h then add) is the planted mutant (P1: 41 mismatches)

using site_vec_t = device::AlignedVector<bf16x2_t, 4>;
using Lamport = device::distributed::LamportTrait<bf16_t, 8, /*kAtom=*/4>;

template <uint32_t kWorldSize>
struct Params {
  const uint8_t* partial;  // [rows, 7168] bf16, this rank's unreduced projection output
  const uint8_t* delta;    // side-1 conv coefficients [rows, taps, 448] bf16 (row stride d_row, tap stride d_tap, unit inner)
  const uint8_t* base;     // base_kernel[1]: [taps, 7168] bf16 (tap stride b_tap, unit inner)
  uint8_t* residual;       // [rows, 7168] bf16, in / out
  const uint8_t* weight;   // [7168] bf16
  uint8_t* out;            // [rows, 7168] bf16, normed output
  device::distributed::PushWorkSpace<kWorldSize> ws;
  int64_t d_row, d_tap, b_tap;  // in elements
  uint32_t rank;
  uint32_t rows;
  uint32_t block_size;         // Q: draft rows per request block (conv window)
  uint32_t stock_chunk_vecs;   // 2shot_push: div_ceil(rows * 896, world_size), the stock owner chunk; 0: 1shot_push (all remapped)
  float eps;
};

SGL_DEVICE float bf1(const bf16_t v) { return __bfloat162float(v); }

// conv value before the bf16 store: c0 * y[t] + c1 * p (p = y[t-1], or +0 at block position 0) in the served Triton contraction
SGL_DEVICE float conv_pair(const float c0, const float y, const float c1, const float p) {
#if K31HT_ARSITE_CONV_FORM == 2
  return __fmaf_rn(c0, y, __fmul_rn(c1, p));
#elif K31HT_ARSITE_CONV_FORM == 1
  return __fmaf_rn(c1, p, __fmul_rn(c0, y));
#else
  return __fadd_rn(__fmul_rn(c0, y), __fmul_rn(c1, p));
#endif
}

SGL_DEVICE float rsqrt_approx_ftz(float x) {
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

/// Stock-owner zero handling for one received / local vector (see header). `stock_owner_raw`: this vector is the stock chunk
/// owner's partial (raw in the stock kernel); `is_local`: it is my own raw partial (never remapped yet).
SGL_DEVICE void stock_zero_form(site_vec_t& v, bool stock_owner_raw, bool is_local) {
  auto* w = reinterpret_cast<uint32_t*>(v.data());
  if (is_local) {
    if (!stock_owner_raw) Lamport::clear_pos_zero(v.data());
  } else if (stock_owner_raw) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (w[i] == kPackedNegZero) w[i] = 0u;
    }
  }
}

SGL_DEVICE void bar_group(uint32_t id) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(kNormThreads) : "memory");
}

template <uint32_t kWorldSize, bool kUseMc, bool kUsePDL>
__global__ __launch_bounds__(kBlockThreads, 1) void k31ht_draft_ar_site_kernel(const __grid_constant__ Params<kWorldSize> p) {
  using namespace device;
  static_assert(kWorldSize >= 2 && kRowVecs % kWorldSize == 0);
  constexpr uint32_t kColVecs = kRowVecs / kWorldSize;  // 112 at world 8
  constexpr uint32_t kFan = kWorldSize - 1;
  const uint32_t r = p.rank;
  const uint32_t rows = p.rows;
  const uint32_t region = rows * kColVecs;  // vectors per region (RS, then AG) of a slot

  const uint32_t num_threads = blockDim.x * gridDim.x;
  const uint32_t num_warps = num_threads / kWarpThreads;
  const uint32_t lane = threadIdx.x % kWarpThreads;
  const uint32_t global_warp = blockIdx.x + gridDim.x * (threadIdx.x / kWarpThreads);

  PDLWaitPrimary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{p.ws};

  // ---- A: reduce-scatter push (warps dealt round-robin over the world_size - 1 peers, as Push2Groups) ----
  {
    const uint32_t peer = (r + 1 + global_warp % kFan) % kWorldSize;
    const uint32_t group_warps = num_warps / kFan + (global_warp % kFan < num_warps % kFan ? 1 : 0);
    const uint32_t group_tid = (global_warp / kFan) * kWarpThreads + lane;
    const uint32_t group_stride = group_warps * kWarpThreads;
    void* push_ptr = epoch.slot_ptr(/*dst=*/peer, /*src=*/r);
    for (uint32_t idx = group_tid; idx < region; idx += group_stride) {
      const uint32_t t = idx / kColVecs, j = idx % kColVecs;
      site_vec_t v;
      ptx::ld_global_16B(v, p.partial, int64_t(t) * kRowVecs + peer * kColVecs + j);
      Lamport::clear_pos_zero(v.data());
      ptx::st_relaxed_16B(v, push_ptr, idx);
    }
  }

  site_vec_t zero_vec;
  Lamport::fill_pos_zero(zero_vec.data());

  // ---- B: owner reduce + conv. One 8-lane segment per (draft block of Q <= 8 rows, column vector): lane l reduces row
  // blk * Q + l in one round and takes y[t-1] for the conv from lane l - 1 by shuffle (v2; v1 walked the Q rows serially) ----
  {
    const uint32_t q = p.block_size;  // host checks 1 <= q <= 8
    const uint32_t nblk = (rows + q - 1) / q;
    const uint32_t items = nblk * kColVecs;
    const uint32_t seg = lane / 8, l = lane % 8;
    void* poll_ptrs[kWorldSize];
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) poll_ptrs[i] = epoch.slot_ptr(/*dst=*/r, /*src=*/i);
    // warp-uniform trip count (4 items per warp): a warp leaves B together
    for (uint32_t item0 = global_warp * 4; item0 < items; item0 += num_warps * 4) {
      const uint32_t item = item0 + seg;
      const uint32_t blk = item / kColVecs, j = item % kColVecs;
      const uint32_t t = blk * q + l;
      const bool active = item < items && l < q && t < rows;
      const uint32_t slot_idx = t * kColVecs + j;
      site_vec_t y;
#pragma unroll
      for (int e = 0; e < 4; ++e) reinterpret_cast<uint32_t*>(y.data())[e] = 0u;
      if (active) {
        const uint32_t flat_vec = t * kRowVecs + r * kColVecs + j;
        const uint32_t stock_owner = p.stock_chunk_vecs ? flat_vec / p.stock_chunk_vecs : kWorldSize;
        site_vec_t vec[kWorldSize];
        site_vec_t local_vec;
        ptx::ld_global_16B(local_vec, p.partial, flat_vec);
        do {
          bool has_zero = false;
#pragma unroll
          for (uint32_t i = 0; i < kWorldSize; ++i) {
            if (i != r) ptx::ld_relaxed_16B(vec[i], poll_ptrs[i], slot_idx);
          }
#pragma unroll
          for (uint32_t i = 0; i < kWorldSize; ++i) {
            has_zero |= (i != r) & Lamport::has_pos_zero(vec[i].data());
          }
          if (!has_zero) break;
        } while (true);
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          if (i == r) vec[i] = local_vec;
          stock_zero_form(vec[i], i == stock_owner, i == r);
        }
        y = reduce_vec(vec);  // fp32 rank-order sum, one RN round: the stock arithmetic
        if (p.stock_chunk_vecs) Lamport::clear_pos_zero(y.data());  // 2shot_push remaps its output; 1shot_push stores it as summed
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          if (i != r) ptx::st_global_16B(zero_vec, poll_ptrs[i], slot_idx);  // re-arm the consumed RS words
        }
      }
      // y[t-1]: the previous row of the same block sits one lane down in this 8-lane segment
      site_vec_t yp;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        reinterpret_cast<uint32_t*>(yp.data())[e] =
            __shfl_up_sync(0xffffffffu, reinterpret_cast<const uint32_t*>(y.data())[e], 1, 8);
      }
      if (active) {
        const uint32_t col0 = (r * kColVecs + j) * 8;  // first of this vector's 8 columns
        const uint32_t grp = col0 / kGroup;            // 8 columns of a vector share one 16-column group
        site_vec_t bv0, bv1;
        bv0.load(p.base, int64_t(col0) / 8);
        bv1.load(p.base + p.b_tap * 2, int64_t(col0) / 8);
        const bf16_t* dl = reinterpret_cast<const bf16_t*>(p.delta) + int64_t(t) * p.d_row + grp;
        const float d0 = bf1(dl[0]), d1 = bf1(dl[p.d_tap]);
        const bool has_prev = l >= 1;  // = (t % Q) >= 1: blocks start at multiples of Q
        site_vec_t x;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const auto [ya, yb] = cast<fp32x2_t>(y[e]);
          const auto [pa, pb] = cast<fp32x2_t>(yp[e]);
          const auto [ba0, bb0] = cast<fp32x2_t>(bv0[e]);
          const auto [ba1, bb1] = cast<fp32x2_t>(bv1[e]);
          const float yy[2] = {ya, yb}, pp[2] = {pa, pb}, c0s[2] = {ba0, bb0}, c1s[2] = {ba1, bb1};
          float o[2];
#pragma unroll
          for (int h2 = 0; h2 < 2; ++h2) {
            const float c0 = __fadd_rn(c0s[h2], d0);
            const float c1 = __fadd_rn(c1s[h2], d1);
            const float xp = has_prev ? pp[h2] : 0.0f;
            o[h2] = conv_pair(c0, yy[h2], c1, xp);
          }
          x[e] = cast<bf16x2_t>(fp32x2_t{o[0], o[1]});
        }
#if K31HT_ARSITE_ARONLY
        x = y;
#endif
        Lamport::clear_pos_zero(x.data());
        if constexpr (kUseMc) {
          ptx::st_multimem_16B(x, p.ws.mc_workspace + epoch.slot_offset(/*src=*/r) + int64_t(region) * 16, slot_idx);
        } else {
#pragma unroll
          for (uint32_t i = 0; i < kWorldSize; ++i) {
            ptx::st_relaxed_16B(x, static_cast<uint8_t*>(epoch.slot_ptr(/*dst=*/i, /*src=*/r)) + int64_t(region) * 16, slot_idx);
          }
        }
      }
    }
  }

  // ---- C (site v3): add + RMSNorm, one row per block pass. Thread (k = tid % 128, slice c = tid / 128) owns the column vectors
  // k + 128 b for b = c and c + 4 (the epilogue v3 layout); the sum of squares runs in flashinfer's order: thread k (< 128) chains
  // fma over (b, v) from shared memory, then the butterfly / 4-warp reduction (v2 ran one 128-thread group per row) ----
  {
    static_assert(kBlockThreads == kNormThreads * 4, "phase C v3 needs 4 slices of 128 threads");
    __shared__ float shc[kNormVecBlocks * 8][kNormThreads];
    __shared__ float redc[kNormThreads / kWarpThreads];
    __shared__ float rstdc;
    const uint32_t k = threadIdx.x % kNormThreads, c = threadIdx.x / kNormThreads;
    for (uint32_t t = blockIdx.x; t < rows; t += gridDim.x) {
      site_vec_t xv[2];
      uint32_t pending = 0;
#pragma unroll
      for (uint32_t s2 = 0; s2 < 2; ++s2) {
        if (c + 4 * s2 < kNormVecBlocks) pending |= 1u << s2;
      }
      do {
#pragma unroll
        for (uint32_t s2 = 0; s2 < 2; ++s2) {
          if ((pending >> s2) & 1u) {
            const uint32_t cv = k + kNormThreads * (c + 4 * s2);
            const uint8_t* ag = static_cast<const uint8_t*>(epoch.slot_ptr(/*dst=*/r, /*src=*/cv / kColVecs)) + int64_t(region) * 16;
            ptx::ld_relaxed_16B(xv[s2], ag, t * kColVecs + cv % kColVecs);
          }
        }
#pragma unroll
        for (uint32_t s2 = 0; s2 < 2; ++s2) {
          if (((pending >> s2) & 1u) && !Lamport::has_pos_zero(xv[s2].data())) pending &= ~(1u << s2);
        }
      } while (pending);
#if K31HT_ARSITE_ARONLY
#pragma unroll
      for (uint32_t s2 = 0; s2 < 2; ++s2) {
        const uint32_t bb = c + 4 * s2;
        if (bb < kNormVecBlocks) {
          const uint32_t cv = k + kNormThreads * bb;
          uint8_t* ag = static_cast<uint8_t*>(epoch.slot_ptr(/*dst=*/r, /*src=*/cv / kColVecs)) + int64_t(region) * 16;
          ptx::st_global_16B(zero_vec, ag, t * kColVecs + cv % kColVecs);
          xv[s2].store(p.out, int64_t(t) * kRowVecs + cv);
        }
      }
      continue;
#endif
      float h[2][8];
#pragma unroll
      for (uint32_t s2 = 0; s2 < 2; ++s2) {
        const uint32_t bb = c + 4 * s2;
        if (bb < kNormVecBlocks) {
          const uint32_t cv = k + kNormThreads * bb;  // columns 8 cv .. 8 cv + 7 = 8k + v + 1024 bb
          uint8_t* ag = static_cast<uint8_t*>(epoch.slot_ptr(/*dst=*/r, /*src=*/cv / kColVecs)) + int64_t(region) * 16;
          ptx::st_global_16B(zero_vec, ag, t * kColVecs + cv % kColVecs);  // re-arm
          site_vec_t res, hb;
          res.load(p.residual, int64_t(t) * kRowVecs + cv);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const auto [xa, xb] = cast<fp32x2_t>(xv[s2][e]);
            const auto [ra, rb] = cast<fp32x2_t>(res[e]);
            h[s2][2 * e] = __fadd_rn(xa, ra);
            h[s2][2 * e + 1] = __fadd_rn(xb, rb);
            hb[e] = cast<bf16x2_t>(fp32x2_t{h[s2][2 * e], h[s2][2 * e + 1]});
          }
          hb.store(p.residual, int64_t(t) * kRowVecs + cv);
#pragma unroll
          for (int v = 0; v < 8; ++v) shc[bb * 8 + v][k] = h[s2][v];
        }
      }
      __syncthreads();
      if (c == 0) {  // warps 0-3: flashinfer thread k, its warp = k / 32
        const uint32_t wk = k / kWarpThreads;
        float acc = 0.0f;
#if K31HT_ARSITE_SQ_ORDER == 0
#pragma unroll
        for (uint32_t j = 0; j < kNormVecBlocks * 8; ++j) acc = __fadd_rn(acc, __fmul_rn(shc[j][k], shc[j][k]));
#else
#pragma unroll
        for (uint32_t j = 0; j < kNormVecBlocks * 8; ++j) acc = __fmaf_rn(shc[j][k], shc[j][k], acc);
#endif
#pragma unroll
        for (uint32_t off = 1; off < kWarpThreads; off <<= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
        if (lane == 0) redc[wk] = acc;
        asm volatile("bar.sync 1, %0;" ::"r"(kNormThreads) : "memory");
        if (wk == 0) {
          float tot = lane < kNormThreads / kWarpThreads ? redc[lane] : 0.0f;
#pragma unroll
          for (uint32_t off = 1; off < kWarpThreads; off <<= 1) tot = __fadd_rn(tot, __shfl_xor_sync(0xffffffffu, tot, off));
          if (lane == 0) rstdc = rsqrt_approx_ftz(__fadd_rn(__fdiv_rn(tot, float(kHidden)), p.eps));
        }
      }
      __syncthreads();
      const float rstd = rstdc;
#pragma unroll
      for (uint32_t s2 = 0; s2 < 2; ++s2) {
        const uint32_t bb = c + 4 * s2;
        if (bb < kNormVecBlocks) {
          site_vec_t o, wv;
          wv.load(p.weight, k + kNormThreads * bb);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const auto [wa, wb] = cast<fp32x2_t>(wv[e]);
            const float oa = __fmul_rn(__fmul_rn(h[s2][2 * e], rstd), __fadd_rn(wa, 0.0f));
            const float ob = __fmul_rn(__fmul_rn(h[s2][2 * e + 1], rstd), __fadd_rn(wb, 0.0f));
            o[e] = cast<bf16x2_t>(fp32x2_t{oa, ob});
          }
          o.store(p.out, int64_t(t) * kRowVecs + k + kNormThreads * bb);
        }
      }
      __syncthreads();  // shc / rstdc reused by this block's next row
    }
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  epoch.flip();
}

// ---- K31HT_DRAFT_SITE_EPI (default off): the stock all-reduce stays; one kernel replaces DFlashGroupedConv.finish (side 1) +
// fused_add_rmsnorm on the reduced rows y. Per row the elements of flashinfer's thread k are its column vectors k + 128 b, b < 7;
// conv = fma(c0, y[t], c1 * (y[t-1] or +0)) rounded to bf16 (the served Triton form), then the flashinfer add + norm
// arithmetic (P1). Reads y exactly as the stock conv does, so it is bit-identical with no zero-sign edge.
inline constexpr uint32_t kEpiSlices = 4;                          // vector-block slices per row
inline constexpr uint32_t kEpiThreads = kNormThreads * kEpiSlices;  // 512 threads per row; 2 CTAs per SM -> one wave at <= 424 rows

// v3 (GATE8E2: the 896-thread v2 ran 1 CTA per SM, two waves at 336 rows): thread i = (k = i % 128, slice c = i / 128) owns the
// column vectors k + 128 b for b = c and b = c + 4 (b < 7), so a row needs 512 threads and two rows fit an SM; every load of the row
// is still in flight at once. The sum of squares still runs in flashinfer's order: thread k (< 128) chains fma over (b, v) from
// shared memory, then the same butterfly / 4-warp reduction.
template <bool kUsePDL>
__global__ __launch_bounds__(kEpiThreads, 2) void k31ht_draft_site_epi_kernel(
    const bf16_t* __restrict__ y, const bf16_t* __restrict__ delta, const bf16_t* __restrict__ base, bf16_t* __restrict__ residual,
    const bf16_t* __restrict__ weight, bf16_t* __restrict__ out, int64_t d_row, int64_t d_tap, int64_t b_tap, uint32_t q, float eps) {
  using namespace device;
  const uint32_t t = blockIdx.x;
  const uint32_t i = threadIdx.x;
  const uint32_t k = i % kNormThreads, c = i / kNormThreads;
  constexpr uint32_t kPer = 2;
  __shared__ float sh[kNormVecBlocks * 8][kNormThreads];  // h, element (b, v) of flashinfer thread k at sh[b * 8 + v][k]
  __shared__ float red[kNormThreads / kWarpThreads];
  __shared__ float rstd_s;
  const bool has_prev = (t % q) >= 1;
  float h[kPer][8];
  site_vec_t yv[kPer], ypv[kPer], bv0[kPer], bv1[kPer], res[kPer];
#pragma unroll
  for (uint32_t s = 0; s < kPer; ++s) {
    const uint32_t bb = c + kEpiSlices * s;
    if (bb < kNormVecBlocks) {
      const uint32_t cv = k + kNormThreads * bb;
      bv0[s].load(base, cv);  // inputs no earlier kernel writes: before the PDL wait
      bv1[s].load(base + b_tap, cv);
    }
  }
  PDLWaitPrimary<kUsePDL>();
  const bf16_t* dl = delta + int64_t(t) * d_row;
#pragma unroll
  for (uint32_t s = 0; s < kPer; ++s) {
    const uint32_t bb = c + kEpiSlices * s;
    if (bb < kNormVecBlocks) {
      const uint32_t cv = k + kNormThreads * bb;
      yv[s].load(y, int64_t(t) * kRowVecs + cv);
      if (has_prev) {
        ypv[s].load(y, int64_t(t - 1) * kRowVecs + cv);
      } else {
#pragma unroll
        for (int e = 0; e < 4; ++e) reinterpret_cast<uint32_t*>(ypv[s].data())[e] = 0u;  // +0.0 (the masked Triton load)
      }
      res[s].load(residual, int64_t(t) * kRowVecs + cv);
    }
  }
#pragma unroll
  for (uint32_t s = 0; s < kPer; ++s) {
    const uint32_t bb = c + kEpiSlices * s;
    if (bb < kNormVecBlocks) {
      const uint32_t cv = k + kNormThreads * bb;
      const float d0 = bf1(dl[cv / 2]), d1 = bf1(dl[d_tap + cv / 2]);
      site_vec_t hb;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const auto [ya, yb] = cast<fp32x2_t>(yv[s][e]);
        const auto [pa, pb] = cast<fp32x2_t>(ypv[s][e]);
        const auto [ba0, bb0] = cast<fp32x2_t>(bv0[s][e]);
        const auto [ba1, bb1] = cast<fp32x2_t>(bv1[s][e]);
        const auto [ra, rb] = cast<fp32x2_t>(res[s][e]);
        const float oa = conv_pair(__fadd_rn(ba0, d0), ya, __fadd_rn(ba1, d1), pa);
        const float ob = conv_pair(__fadd_rn(bb0, d0), yb, __fadd_rn(bb1, d1), pb);
        const auto [xa, xb] = cast<fp32x2_t>(cast<bf16x2_t>(fp32x2_t{oa, ob}));  // the conv output tensor is bf16
        h[s][2 * e] = __fadd_rn(xa, ra);
        h[s][2 * e + 1] = __fadd_rn(xb, rb);
        hb[e] = cast<bf16x2_t>(fp32x2_t{h[s][2 * e], h[s][2 * e + 1]});
      }
      hb.store(residual, int64_t(t) * kRowVecs + cv);
#pragma unroll
      for (int v = 0; v < 8; ++v) sh[bb * 8 + v][k] = h[s][v];
    }
  }
  __syncthreads();
  if (c == 0) {  // warps 0-3: flashinfer thread k, its warp = k / 32
    const uint32_t lane = k % kWarpThreads, warp = k / kWarpThreads;
    float acc = 0.0f;
#if K31HT_ARSITE_SQ_ORDER == 0
#pragma unroll
    for (uint32_t j = 0; j < kNormVecBlocks * 8; ++j) acc = __fadd_rn(acc, __fmul_rn(sh[j][k], sh[j][k]));
#else
#pragma unroll
    for (uint32_t j = 0; j < kNormVecBlocks * 8; ++j) acc = __fmaf_rn(sh[j][k], sh[j][k], acc);
#endif
#pragma unroll
    for (uint32_t off = 1; off < kWarpThreads; off <<= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
    if (lane == 0) red[warp] = acc;
    asm volatile("bar.sync 1, %0;" ::"r"(kNormThreads) : "memory");
    if (warp == 0) {
      float tot = lane < kNormThreads / kWarpThreads ? red[lane] : 0.0f;
#pragma unroll
      for (uint32_t off = 1; off < kWarpThreads; off <<= 1) tot = __fadd_rn(tot, __shfl_xor_sync(0xffffffffu, tot, off));
      if (lane == 0) rstd_s = rsqrt_approx_ftz(__fadd_rn(__fdiv_rn(tot, float(kHidden)), eps));
    }
  }
  __syncthreads();
  const float rstd = rstd_s;
#pragma unroll
  for (uint32_t s = 0; s < kPer; ++s) {
    const uint32_t bb = c + kEpiSlices * s;
    if (bb < kNormVecBlocks) {
      site_vec_t o, wv;
      wv.load(weight, k + kNormThreads * bb);  // after the reduction: keeps the load phase within 64 registers
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const auto [wa, wb] = cast<fp32x2_t>(wv[e]);
        const float oa = __fmul_rn(__fmul_rn(h[s][2 * e], rstd), __fadd_rn(wa, 0.0f));
        const float ob = __fmul_rn(__fmul_rn(h[s][2 * e + 1], rstd), __fadd_rn(wb, 0.0f));
        o[e] = cast<bf16x2_t>(fp32x2_t{oa, ob});
      }
      o.store(out, int64_t(t) * kRowVecs + k + kNormThreads * bb);
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}

inline constexpr uint32_t kEpi896Threads = kNormThreads * kNormVecBlocks;  // 896: one thread per (flashinfer thread k, vector block b)

// v2 (GATE8E2 ride form; kept for rows > 2 x SMs, where v3's 2-CTA-per-SM wave splits): 896 threads per row, thread i = (k = i % 128, b = i / 128) owns
// column vector k + 128 b, so every load of the row is in flight at once; the sum of squares still runs in flashinfer's order:
// thread k (< 128) chains fma over b = 0..6, v = 0..7 from shared memory, then the same butterfly / 4-warp reduction.
template <bool kUsePDL>
__global__ __launch_bounds__(kEpi896Threads, 1) void k31ht_draft_site_epi896_kernel(
    const bf16_t* __restrict__ y, const bf16_t* __restrict__ delta, const bf16_t* __restrict__ base, bf16_t* __restrict__ residual,
    const bf16_t* __restrict__ weight, bf16_t* __restrict__ out, int64_t d_row, int64_t d_tap, int64_t b_tap, uint32_t q, float eps) {
  using namespace device;
  const uint32_t t = blockIdx.x;
  const uint32_t i = threadIdx.x;
  const uint32_t k = i % kNormThreads, b = i / kNormThreads;
  const uint32_t cv = k + kNormThreads * b;  // columns 8 cv .. 8 cv + 7 (group cv / 2)
  __shared__ float sh[kNormVecBlocks * 8][kNormThreads];  // h, element (b, v) of flashinfer thread k at sh[b * 8 + v][k]
  __shared__ float red[kNormThreads / kWarpThreads];
  __shared__ float rstd_s;
  site_vec_t bv0, bv1, wv;
  bv0.load(base, cv);  // inputs that no earlier kernel writes: before the PDL wait
  bv1.load(base + b_tap, cv);
  wv.load(weight, cv);
  PDLWaitPrimary<kUsePDL>();
  const bool has_prev = (t % q) >= 1;
  const bf16_t* dl = delta + int64_t(t) * d_row;
  site_vec_t yv, ypv, res, hb;
  yv.load(y, int64_t(t) * kRowVecs + cv);
  if (has_prev) {
    ypv.load(y, int64_t(t - 1) * kRowVecs + cv);
  } else {
#pragma unroll
    for (int e = 0; e < 4; ++e) reinterpret_cast<uint32_t*>(ypv.data())[e] = 0u;  // +0.0 (the masked Triton load)
  }
  res.load(residual, int64_t(t) * kRowVecs + cv);
  const float d0 = bf1(dl[cv / 2]), d1 = bf1(dl[d_tap + cv / 2]);
  float h[8];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const auto [ya, yb] = cast<fp32x2_t>(yv[e]);
    const auto [pa, pb] = cast<fp32x2_t>(ypv[e]);
    const auto [ba0, bb0] = cast<fp32x2_t>(bv0[e]);
    const auto [ba1, bb1] = cast<fp32x2_t>(bv1[e]);
    const auto [ra, rb] = cast<fp32x2_t>(res[e]);
    const float oa = conv_pair(__fadd_rn(ba0, d0), ya, __fadd_rn(ba1, d1), pa);
    const float ob = conv_pair(__fadd_rn(bb0, d0), yb, __fadd_rn(bb1, d1), pb);
    const auto [xa, xb] = cast<fp32x2_t>(cast<bf16x2_t>(fp32x2_t{oa, ob}));  // the conv output tensor is bf16
    h[2 * e] = __fadd_rn(xa, ra);
    h[2 * e + 1] = __fadd_rn(xb, rb);
    hb[e] = cast<bf16x2_t>(fp32x2_t{h[2 * e], h[2 * e + 1]});
  }
  hb.store(residual, int64_t(t) * kRowVecs + cv);
#pragma unroll
  for (int v = 0; v < 8; ++v) sh[b * 8 + v][k] = h[v];
  __syncthreads();
  if (b == 0) {  // warps 0-3: flashinfer thread k, its warp = k / 32
    const uint32_t lane = k % kWarpThreads, warp = k / kWarpThreads;
    float acc = 0.0f;
#if K31HT_ARSITE_SQ_ORDER == 0
#pragma unroll
    for (uint32_t j = 0; j < kNormVecBlocks * 8; ++j) acc = __fadd_rn(acc, __fmul_rn(sh[j][k], sh[j][k]));
#else
#pragma unroll
    for (uint32_t j = 0; j < kNormVecBlocks * 8; ++j) acc = __fmaf_rn(sh[j][k], sh[j][k], acc);
#endif
#pragma unroll
    for (uint32_t off = 1; off < kWarpThreads; off <<= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
    if (lane == 0) red[warp] = acc;
    asm volatile("bar.sync 1, %0;" ::"r"(kNormThreads) : "memory");
    if (warp == 0) {
      float tot = lane < kNormThreads / kWarpThreads ? red[lane] : 0.0f;
#pragma unroll
      for (uint32_t off = 1; off < kWarpThreads; off <<= 1) tot = __fadd_rn(tot, __shfl_xor_sync(0xffffffffu, tot, off));
      if (lane == 0) rstd_s = rsqrt_approx_ftz(__fadd_rn(__fdiv_rn(tot, float(kHidden)), eps));
    }
  }
  __syncthreads();
  const float rstd = rstd_s;
  site_vec_t o;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const auto [wa, wb] = cast<fp32x2_t>(wv[e]);
    const float oa = __fmul_rn(__fmul_rn(h[2 * e], rstd), __fadd_rn(wa, 0.0f));
    const float ob = __fmul_rn(__fmul_rn(h[2 * e + 1], rstd), __fadd_rn(wb, 0.0f));
    o[e] = cast<bf16x2_t>(fp32x2_t{oa, ob});
  }
  o.store(out, int64_t(t) * kRowVecs + cv);
  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct DraftSiteEpilogue {
  using Tensor = tvm::ffi::Tensor;

  static void
  run(const Tensor y,
      const Tensor delta,
      const Tensor base,
      const Tensor residual,
      const Tensor weight,
      const Tensor out,
      const double eps,
      const int64_t block_size) {
    using namespace host;
    auto N = SymbolicSize{"rows"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({N, kHidden}).with_strides({kHidden, 1}).with_dtype<bf16_t>().with_device(dev).verify(y);
    TensorMatcher({N, kHidden}).with_strides({kHidden, 1}).with_dtype<bf16_t>().with_device(dev).verify(residual);
    TensorMatcher({N, kHidden}).with_strides({kHidden, 1}).with_dtype<bf16_t>().with_device(dev).verify(out);
    TensorMatcher({N, kTaps, kGroups}).with_strides({-1, -1, 1}).with_dtype<bf16_t>().with_device(dev).verify(delta);
    TensorMatcher({kTaps, kHidden}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(dev).verify(base);
    TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(dev).verify(weight);
    const auto rows = static_cast<uint32_t>(N.unwrap());
    CHECK_HOST(rows > 0 && block_size >= 1);
    CHECK_HOST(base.stride(0) % 8 == 0) << "base tap stride must keep 16 B alignment";
    const auto stream = LaunchKernel::resolve_device(y.device());
    // v4 dispatch (rows-aware): v3 (512 threads, 2 CTAs per SM) while all rows fit one wave, else v2 (896 threads); both are the
    // same arithmetic (GATE8E2 / GATE8E3 bitwise). K31HT_EPI_FORCE_V2 / _V3 (rig builds only) pin one kernel.
    static const uint32_t kSm = [] {
      int dev = 0;
      CHECK_CUDA(cudaGetDevice(&dev));
      return static_cast<uint32_t>(host::runtime::get_sm_count(dev));
    }();
#if defined(K31HT_EPI_FORCE_V2)
    const bool use896 = true;
#elif defined(K31HT_EPI_FORCE_V3)
    const bool use896 = false;
#else
    const bool use896 = rows > 2 * kSm;
#endif
    const auto kern = use896 ? k31ht_draft_site_epi896_kernel<kUsePDL> : k31ht_draft_site_epi_kernel<kUsePDL>;
    LaunchKernel(rows, use896 ? kEpi896Threads : kEpiThreads, stream)
        .enable_pdl(kUsePDL)(
            kern,
            static_cast<const bf16_t*>(y.data_ptr()), static_cast<const bf16_t*>(delta.data_ptr()),
            static_cast<const bf16_t*>(base.data_ptr()), static_cast<bf16_t*>(residual.data_ptr()),
            static_cast<const bf16_t*>(weight.data_ptr()), static_cast<bf16_t*>(out.data_ptr()), delta.stride(0), delta.stride(1),
            base.stride(0), static_cast<uint32_t>(block_size), static_cast<float>(eps));
  }
};

template <uint32_t kWorldSize, bool kUsePDL>
struct DraftArSite {
  using Tensor = tvm::ffi::Tensor;

  static void
  run(const CommunicatorRef comm_ref,
      const Tensor partial,
      const Tensor delta,
      const Tensor base,
      const Tensor residual,
      const Tensor weight,
      const Tensor out,
      const double eps,
      const int64_t block_size,
      const bool use_mc,
      const bool stock_two_shot) {
    using namespace host;
    const auto& comm = *comm_ref.get();
    const auto& push = comm.get_push_obj();
    auto N = SymbolicSize{"rows"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({N, kHidden}).with_strides({kHidden, 1}).with_dtype<bf16_t>().with_device(dev).verify(partial);
    TensorMatcher({N, kHidden}).with_strides({kHidden, 1}).with_dtype<bf16_t>().with_device(dev).verify(residual);
    TensorMatcher({N, kHidden}).with_strides({kHidden, 1}).with_dtype<bf16_t>().with_device(dev).verify(out);
    TensorMatcher({N, kTaps, kGroups}).with_strides({-1, -1, 1}).with_dtype<bf16_t>().with_device(dev).verify(delta);
    TensorMatcher({kTaps, kHidden}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(dev).verify(base);
    TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(dev).verify(weight);
    const auto rows = static_cast<uint32_t>(N.unwrap());
    CHECK_HOST(push.world_size == kWorldSize) << push.world_size;
    CHECK_HOST(rows > 0 && block_size >= 1 && block_size <= 8) << "draft block size " << block_size << " (the site takes 1..8)";
    CHECK_HOST(base.stride(0) % 8 == 0) << "base tap stride must keep 16 B alignment";
    constexpr uint32_t kColVecs = kRowVecs / kWorldSize;
    const int64_t slot_need = int64_t(2) * rows * kColVecs * 16;
    Params<kWorldSize> p{};
    p.partial = static_cast<const uint8_t*>(partial.data_ptr());
    p.delta = static_cast<const uint8_t*>(delta.data_ptr());
    p.base = static_cast<const uint8_t*>(base.data_ptr());
    p.residual = static_cast<uint8_t*>(residual.data_ptr());
    p.weight = static_cast<const uint8_t*>(weight.data_ptr());
    p.out = static_cast<uint8_t*>(out.data_ptr());
    p.ws = push.get_workspace<kWorldSize>(slot_need);
    p.d_row = delta.stride(0);
    p.d_tap = delta.stride(1);
    p.b_tap = base.stride(0);
    p.rank = push.rank;
    p.rows = rows;
    p.block_size = static_cast<uint32_t>(block_size);
    p.stock_chunk_vecs = stock_two_shot ? div_ceil(rows * kRowVecs, kWorldSize) : 0u;
    p.eps = static_cast<float>(eps);
    for (const auto* ptr : {p.partial, p.base, static_cast<const uint8_t*>(p.residual), p.weight,
                            static_cast<const uint8_t*>(p.out)}) {
      CHECK_HOST(reinterpret_cast<uintptr_t>(ptr) % 16 == 0) << "16 B alignment";
    }
    const auto stream = LaunchKernel::resolve_device(partial.device());
    if (use_mc) {
      CHECK_HOST(push.mc_workspace != nullptr) << "multicast fan-out needs a multicast-capable push plane";
      LaunchKernel(push.num_blocks, kBlockThreads, stream)
          .enable_pdl(kUsePDL)(k31ht_draft_ar_site_kernel<kWorldSize, true, kUsePDL>, p);
    } else {
      LaunchKernel(push.num_blocks, kBlockThreads, stream)
          .enable_pdl(kUsePDL)(k31ht_draft_ar_site_kernel<kWorldSize, false, kUsePDL>, p);
    }
  }
};

}  // namespace k31ht_arsite
}  // namespace sglang
#endif  // K31HT_SRC_DRAFT_AR_SITE
// K31HT<<<

// K31HT>>> DRAFT_AR_SITE_CHECK (H584: the shipped k31ht_draft_site_check.cuh, compiled only into the module that passes -DK31HT_SRC_DRAFT_SITE_CHECK=1;
// a base-verified overlay may change this existing JIT source but not add one. Without K31HT_SRC_DRAFT_SITE_CHECK this block
// preprocesses away, so the stock translation unit is unchanged.)
#ifdef K31HT_SRC_DRAFT_SITE_CHECK
// K31HT_DRAFT_AR_SITE_CHECK inside CUDA graphs (untimed check arms only; default off). The served HT drafter replays its
// forwards from CUDA graphs, where a host-side compare cannot run. Captured site calls instead run the stock chain on clones in the
// same graph and then these two kernels:
//   k31ht_site_check_count: counts the bf16 words where the site's normed rows / residual differ from the stock chain's
//     (grid-stride, one atomicAdd per warp into the device accumulator acc[2] / acc[3]);
//   k31ht_site_check_publish (1 thread, stream-ordered after the count): acc[0] += 1 call, acc[1] += rows, acc[4] = max rows, then
//     copies acc[0..7] into a pinned host buffer (st.volatile) that a host logger thread reads without any CUDA call.
// No cross-kernel flag protocol: the two kernels and the accumulator are ordered by the stream (graph edges); the host only reads a
// monotonic counter snapshot for logging. Nothing here touches the site's outputs.
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/extra/stl.h>

#include <algorithm>
#include <cstdint>

namespace sglang {
namespace k31ht_site_check {

inline constexpr uint32_t kThreads = 256;
inline constexpr uint32_t kSlots = 8;  // acc / host layout: calls, rows, bad_out, bad_res, max_rows, 3 spare

__global__ __launch_bounds__(kThreads) void k31ht_site_check_count(
    const uint4* __restrict__ a, const uint4* __restrict__ b, const uint4* __restrict__ c, const uint4* __restrict__ d,
    int64_t n_vec, unsigned long long* __restrict__ acc) {
  uint32_t bad_ab = 0, bad_cd = 0;
  for (int64_t i = int64_t(blockIdx.x) * kThreads + threadIdx.x; i < n_vec; i += int64_t(gridDim.x) * kThreads) {
    const uint4 x = a[i], y = b[i], u = c[i], v = d[i];
    const uint32_t xs[4] = {x.x, x.y, x.z, x.w}, ys[4] = {y.x, y.y, y.z, y.w};
    const uint32_t us[4] = {u.x, u.y, u.z, u.w}, vs[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const uint32_t dx = xs[e] ^ ys[e], du = us[e] ^ vs[e];
      bad_ab += ((dx & 0xffffu) != 0) + ((dx >> 16) != 0);
      bad_cd += ((du & 0xffffu) != 0) + ((du >> 16) != 0);
    }
  }
  bad_ab = __reduce_add_sync(0xffffffffu, bad_ab);
  bad_cd = __reduce_add_sync(0xffffffffu, bad_cd);
  if ((threadIdx.x & 31) == 0) {
    if (bad_ab) atomicAdd(acc + 2, static_cast<unsigned long long>(bad_ab));
    if (bad_cd) atomicAdd(acc + 3, static_cast<unsigned long long>(bad_cd));
  }
}

__global__ void k31ht_site_check_publish(unsigned long long* __restrict__ acc, volatile unsigned long long* host, uint32_t rows) {
  if (threadIdx.x != 0) return;
  acc[0] += 1;
  acc[1] += rows;
  if (acc[4] < rows) acc[4] = rows;
#pragma unroll
  for (uint32_t i = 0; i < kSlots; ++i) host[i] = acc[i];
  __threadfence_system();
}

struct DraftSiteCheck {
  using Tensor = tvm::ffi::Tensor;

  // out / ref_out / res / ref_res: [rows, H] bf16 contiguous on one device; acc: int64 [8] on that device; host_ptr: the device-usable
  // address of a pinned int64 [8] host buffer (from devptr below).
  static void accumulate(const Tensor out, const Tensor ref_out, const Tensor res, const Tensor ref_res, const Tensor acc,
                         const int64_t host_ptr) {
    using namespace host;
    for (const Tensor* t : {&out, &ref_out, &res, &ref_res}) {
      CHECK_HOST(t->IsContiguous() && t->device().device_type == kDLCUDA && t->numel() == out.numel());
      CHECK_HOST(t->ndim() == 2 && t->size(0) == out.size(0) && reinterpret_cast<intptr_t>(t->data_ptr()) % 16 == 0);
      CHECK_HOST(t->dtype().bits == 16);
    }
    CHECK_HOST(acc.IsContiguous() && acc.device().device_type == kDLCUDA && acc.numel() >= kSlots && acc.dtype().bits == 64);
    CHECK_HOST(host_ptr != 0 && (out.numel() * 2) % 16 == 0);
    const int64_t n_vec = out.numel() * 2 / 16;
    const auto stream = LaunchKernel::resolve_device(out.device());
    const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(div_ceil(n_vec, int64_t{kThreads}), 1024));
    auto* accp = static_cast<unsigned long long*>(acc.data_ptr());
    LaunchKernel(blocks, kThreads, stream)(
        k31ht_site_check_count, static_cast<const uint4*>(out.data_ptr()), static_cast<const uint4*>(ref_out.data_ptr()),
        static_cast<const uint4*>(res.data_ptr()), static_cast<const uint4*>(ref_res.data_ptr()), n_vec, accp);
    LaunchKernel(1, 32, stream)(
        k31ht_site_check_publish, accp, reinterpret_cast<volatile unsigned long long*>(host_ptr), static_cast<uint32_t>(out.size(0)));
  }

  // host_buf: pinned CPU tensor; out (CPU int64 [2]): the device pointer that maps it, and the CUDA memory type (1 = host).
  static void devptr(const Tensor host_buf, const Tensor out) {
    using namespace host;
    CHECK_HOST(out.device().device_type == kDLCPU && out.numel() >= 2 && out.dtype().bits == 64);
    cudaPointerAttributes pa;
    CHECK_CUDA(cudaPointerGetAttributes(&pa, host_buf.data_ptr()));
    auto* o = static_cast<int64_t*>(out.data_ptr());
    o[0] = reinterpret_cast<int64_t>(pa.devicePointer);
    o[1] = static_cast<int64_t>(pa.type);
  }
};

}  // namespace k31ht_site_check
}  // namespace sglang
#endif  // K31HT_SRC_DRAFT_SITE_CHECK
// K31HT<<<

// K31HT>>> DRAFT_AR_LEAN (H584: the shipped k31ht_draft_ar_lean.cuh, compiled only into the module that passes -DK31HT_SRC_DRAFT_AR_LEAN=1;
// a base-verified overlay may change this existing JIT source but not add one. Without K31HT_SRC_DRAFT_AR_LEAN this block
// preprocesses away, so the stock translation unit is unchanged.)
#ifdef K31HT_SRC_DRAFT_AR_LEAN
// K31HT_DRAFT_AR_LEAN (default off; HT DFlash drafter, with K31HT_DRAFT_SITE_EPI): the draft-layer all-reduce runs the STOCK
// all_reduce_2shot_push_kernel (custom_all_reduce.cuh, included unmodified) on the group's own CustomAllReduceV2 push plane with fewer
// threads per CTA than the stock launcher picks (1024 at the HT draft sizes). Same kernel, same grid (push.num_blocks: the per-block epoch
// counters stay in step with every stock call on the plane), same per-vector arithmetic: bit-identical outputs. Purpose: a 1024-thread CTA
// of this kernel (63 registers / thread) takes a whole SM's register file, so under the HIPRI draft || fold overlap the draft all-reduce can
// only start on drained SMs; a 256-thread CTA needs a quarter of it (htarsite P10 / P12, Hecate 997943 / 998024).

#include <algorithm>

namespace sglang {
namespace k31ht_arlean {

template <uint32_t kWorldSize, bool kUsePDL>
struct DraftArLean {
  using Tensor = tvm::ffi::Tensor;

  static void run(const CommunicatorRef comm_ref, const Tensor in, const Tensor out, const int64_t block_size) {
    using namespace host;
    using T = bf16_t;
    const auto& comm = *comm_ref.get();
    CHECK_HOST(comm.get_world_size() == kWorldSize) << comm.get_world_size();
    CHECK_HOST(in.IsContiguous() && out.IsContiguous() && is_type<T>(in.dtype()) && is_type<T>(out.dtype()));
    CHECK_HOST(in.numel() == out.numel() && in.device().device_type == kDLCUDA);
    const auto num_elems = static_cast<uint32_t>(in.numel());
    const auto nbytes = static_cast<int64_t>(in.numel()) * static_cast<int64_t>(sizeof(T));
    CHECK_HOST(static_cast<int64_t>(num_elems) == in.numel());
    CHECK_HOST(nbytes % 16 == 0 && reinterpret_cast<intptr_t>(in.data_ptr()) % 16 == 0);
    const auto num_vecs = static_cast<uint32_t>(num_elems / (16 / sizeof(T)));
    const auto stream = LaunchKernel::resolve_device(in.device());
    const auto& push = comm.get_push_obj();
    const auto chunk_vecs = div_ceil(num_vecs, kWorldSize);
    const auto params = AllReducePushParams<kWorldSize>{
        .input = in.data_ptr(),
        .output = out.data_ptr(),
        .num_vecs = num_vecs,
        .rank = push.rank,
        .ws = push.get_workspace<kWorldSize>(int64_t{2} * chunk_vecs * 16),
    };
    auto bs = static_cast<uint32_t>(block_size);
    bs = std::max(bs, 32u * div_ceil(kWorldSize - 1, push.num_blocks));  // the stock floor: >= 1 warp per peer in all
    CHECK_HOST(bs % 32 == 0 && bs >= 32 && bs <= 1024) << bs;
    LaunchKernel(push.num_blocks, bs, stream).enable_pdl(kUsePDL)(all_reduce_2shot_push_kernel<T, kWorldSize, kUsePDL>, params);
  }
};

}  // namespace k31ht_arlean
}  // namespace sglang
#endif  // K31HT_SRC_DRAFT_AR_LEAN
// K31HT<<<
