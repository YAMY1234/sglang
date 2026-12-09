// Target-verify top-512 for the QSA indexer from the scorer's per-row histogram, with
// fast_topk's exact output: the same indices in the same slots for every row.
//
// The fp8 verify scorer (verify_score_k21.py, SGLANG_QI_HIST_TOPK=1) counts every logit it
// writes into hist[row, hist_bin(ordered_key(logit))] (1/32-octave bins, monotone in the key).
// So this kernel knows, before it reads the row, the boundary bin T holding the 512th largest
// key, the count A of keys in higher bins (all winners) and the count of keys in T. One pass
// over the row sets the winner bits of the higher bins and collects bin T's keys; those are
// ranked by (key descending, index ascending), fast_topk's tie rule, and the bitmap is emitted
// by fast_topk's warp / lane / word-round / bit walk (as qsa_prefill_topk.cuh does).
//
// Every row zeroes its histogram row after reading it, so the buffer is all zero again for
// the next layer. Rows of 4096 or fewer keys, rows past one 131072-key tile, rows whose
// histogram does not sum to the row length (not written by the scorer) and rows whose
// boundary bin holds more than kBndCap keys run fast_topk's own device function.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include "deterministic_topk.cuh"

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

namespace sglang {

namespace qsa_hist_topk_detail {

constexpr int kThreads = 1024;  // fast_topk's block size: its emission order is defined in terms of it
constexpr int kWarps = kThreads / 32;
constexpr int kTopK = 512;
constexpr int kTile = 8192 * 16;  // deterministic_topk's single-tile limit
constexpr int kWords = kTile / 32;
constexpr int kWordRounds = kWords / kThreads;
// Histogram: 1/32-octave bins over positive keys in [2^-16, 2^16); zero, negative and smaller
// keys share bin 0, larger keys bin kBins - 1: hist_bin(key) = clamp((key >> kShift) - kBase, 0, kBins - 1).
// Must match verify_score_k21.py's _hist_bin.
constexpr int kBins = 1024;
constexpr int kShift = 18;
constexpr int kBase = int(0x80000000u >> kShift) + (111 << 5);
constexpr int kBndCap = 1024;
static_assert(kBins == kThreads);

struct Smem {
  uint32_t bitmap[kWords];
  uint32_t bnd_keys[kBndCap];
  uint32_t bnd_ids[kBndCap];
};
// fast_topk's 32 KB of bins, which its select reuses on the fallback.
constexpr size_t kSmemBytes = 8 * 1024 * sizeof(uint32_t);
static_assert(sizeof(Smem) <= kSmemBytes);

struct Params {
  const float* __restrict__ input;  // [B, input_stride]
  int32_t* __restrict__ indices;    // [B, kTopK]
  const int32_t* __restrict__ lengths;  // [B]
  int32_t* __restrict__ hist;       // [B, kBins], zeroed here after use
  int64_t input_stride;
};

struct Scratch {
  int warp_sum[kWarps];
  uint32_t warp_sel[kWarps];
  int bin, above, in_bin, total, n_bnd;
};

// Returns false (CTA-uniform, output untouched) when the row needs the stock select.
// kUnroll: float4 loads in flight per thread (4 under a 64-register cap, 2 under 32).
template <int kUnroll>
SGL_DEVICE bool hist_select(const float* __restrict__ input, int32_t* __restrict__ output, int length, int count,
                            uint8_t* smem_raw, Scratch& s) {
  using deterministic_topk_detail::ordered_key;
  using deterministic_topk_detail::warp_exclusive;
  auto& sm = *reinterpret_cast<Smem*>(smem_raw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;

  // Thread t holds bin kBins - 1 - t: its inclusive prefix is the count of keys in that bin or above.
  const int excl = warp_exclusive(count);
  if (lane == 31) s.warp_sum[warp] = excl + count;
  if (tid == 0) s.n_bnd = 0;
  __syncthreads();
  if (tid < 32) {
    const int w = s.warp_sum[lane];
    const int prior = warp_exclusive(w);
    s.warp_sum[lane] = prior;
    if (lane == 31) s.total = prior + w;
  }
  __syncthreads();
  const int incl = s.warp_sum[warp] + excl + count;
  if (incl >= kTopK && incl - count < kTopK) {
    s.bin = kBins - 1 - tid;
    s.above = incl - count;
    s.in_bin = count;
  }
  __syncthreads();
  if (s.total != length || s.in_bin > kBndCap) return false;
  const int T = s.bin;

  const int words = (length + 31) / 32;
  for (int w = tid; w < words; w += kThreads) sm.bitmap[w] = 0u;
  __syncthreads();

  // One pass: keys of higher bins win; bin T's keys go to the boundary list.
  // bin(key) >= T <=> key >= lo; bin(key) > T <=> key >= hi (T < kBins - 1). ~1% of keys pass lo.
  const uint32_t lo = T == 0 ? 0u : uint32_t(T + kBase) << kShift;
  const uint32_t hi = uint32_t(T + 1 + kBase) << kShift;
  const bool has_hi = T < kBins - 1;
  const float4* row4 = reinterpret_cast<const float4*>(input);
  const int n4 = (length + 3) / 4;
  for (int base = 0; base < n4; base += kThreads * kUnroll) {
    float4 v[kUnroll];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const int i = base + u * kThreads + tid;
      v[u] = i < n4 ? row4[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const int i0 = (base + u * kThreads + tid) * 4;
      const float x[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int id = i0 + j;
        const uint32_t key = ordered_key(x[j]);
        if (key >= lo && id < length) {
          if (has_hi && key >= hi) {
            atomicOr(&sm.bitmap[id >> 5], 1u << (id & 31));
          } else {
            const int at = atomicAdd(&s.n_bnd, 1);
            sm.bnd_keys[at] = key;
            sm.bnd_ids[at] = static_cast<uint32_t>(id);
          }
        }
      }
    }
  }
  __syncthreads();

  // Bin T: the (kTopK - above) first keys by (key descending, index ascending).
  const int need = kTopK - s.above, n_bnd = s.n_bnd;
  if (n_bnd <= kThreads / 8) {  // 8 lanes of one warp per key
    const int i = tid >> 3, part = tid & 7;
    uint32_t key = 0, id = 0;
    int rank = 0;
    if (i < n_bnd) {
      key = sm.bnd_keys[i];
      id = sm.bnd_ids[i];
      for (int j = part; j < n_bnd; j += 8) {
        const uint32_t kj = sm.bnd_keys[j];
        rank += (kj > key) || (kj == key && sm.bnd_ids[j] < id);
      }
    }
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    rank += __shfl_xor_sync(0xffffffffu, rank, 2);
    rank += __shfl_xor_sync(0xffffffffu, rank, 4);
    if (i < n_bnd && part == 0 && rank < need) atomicOr(&sm.bitmap[id >> 5], 1u << (id & 31u));
  } else
  for (int i = tid; i < n_bnd; i += kThreads) {
    const uint32_t key = sm.bnd_keys[i], id = sm.bnd_ids[i];
    int rank = 0;
    for (int j = 0; j < n_bnd; ++j) {
      const uint32_t kj = sm.bnd_keys[j];
      rank += (kj > key) || (kj == key && sm.bnd_ids[j] < id);
    }
    if (rank < need) atomicOr(&sm.bitmap[id >> 5], 1u << (id & 31u));
  }
  __syncthreads();

  // fast_topk's emission over the winner bitmap (radix_select_impl's last loop, one tile).
  const int rounds = (words + kThreads - 1) / kThreads;
  uint32_t chosen[kWordRounds];
  uint32_t chosen_count = 0;
#pragma unroll
  for (int r = 0; r < kWordRounds; ++r) {
    const int word = warp * rounds * 32 + r * 32 + lane;
    chosen[r] = (r < rounds && word < words) ? sm.bitmap[word] : 0u;
    chosen_count += __popc(chosen[r]);
  }
  const uint32_t lane_base = warp_exclusive(chosen_count);
  if (lane == 31) s.warp_sel[warp] = lane_base + chosen_count;
  __syncthreads();
  if (tid < 32) {
    const uint32_t c = s.warp_sel[lane];
    s.warp_sel[lane] = warp_exclusive(c);
  }
  __syncthreads();
  uint32_t slot = s.warp_sel[warp] + lane_base;
#pragma unroll
  for (int r = 0; r < kWordRounds; ++r) {
    const int word = warp * rounds * 32 + r * 32 + lane;
    uint32_t bits = chosen[r];
    while (bits) {
      const int bit = __ffs(bits) - 1;
      output[slot++] = word * 32 + bit;
      bits &= bits - 1;
    }
  }
  return true;
}

// kMinBlocks 1: one row per SM (rows <= SMs); 2: two rows per SM.
template <bool kUsePDL, int kMinBlocks>
__global__ __launch_bounds__(kThreads, kMinBlocks) void qsa_hist_topk_kernel(const Params __grid_constant__ params) {
  extern __shared__ __align__(16) uint8_t smem[];
  __shared__ Scratch scratch;
  device::PDLWaitPrimary<kUsePDL>();
  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const int length = params.lengths[bid];
  int32_t* indice = params.indices + bid * kTopK;
  const float* score = params.input + bid * params.input_stride;
  int32_t* hist = params.hist + bid * kBins + (kBins - 1 - threadIdx.x);
  const int count = *hist;
  if (count) *hist = 0;
  if (length <= kTopK) {
    for (int i = threadIdx.x; i < kTopK; i += kThreads) indice[i] = (i < length) ? i : -1;
  } else if (length <= 4096 || length > kTile || !hist_select<kMinBlocks == 1 ? 4 : 2>(score, indice, length, count, smem, scratch)) {
    __syncthreads();
    deterministic_topk_detail::radix_select<kTopK, kThreads, false, true>(score, indice, 0, length);
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace qsa_hist_topk_detail

/**
 * \brief fast_topk<512>'s output (same indices, same slots) for target-verify rows that
 * start at column 0, from the scorer's histogram ``hist`` [B, 1024] int32 (zeroed here).
 */
template <bool kUsePDL, int kMinBlocks>
struct QsaHistTopKKernel {
  static constexpr auto kernel = qsa_hist_topk_detail::qsa_hist_topk_kernel<kUsePDL, kMinBlocks>;

  static void
  run(const tvm::ffi::TensorView score,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView lengths,
      const tvm::ffi::TensorView hist) {
    using namespace host;
    auto B = SymbolicSize{"batch"};
    auto L = SymbolicSize{"length"};
    auto S = SymbolicSize{"input_stride"};
    auto H = SymbolicSize{"hist_rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(score);
    TensorMatcher({B, qsa_hist_topk_detail::kTopK})  // indices
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(indices);
    TensorMatcher({B})  // lengths
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(lengths);
    TensorMatcher({H, qsa_hist_topk_detail::kBins})  // hist
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(hist);
    RuntimeCheck(H.unwrap() >= B.unwrap(), "hist has fewer rows than score");
    RuntimeCheck(S.unwrap() % 4 == 0, "score row stride must be a multiple of 4");

    const auto params = qsa_hist_topk_detail::Params{
        .input = static_cast<const float*>(score.data_ptr()),
        .indices = static_cast<int32_t*>(indices.data_ptr()),
        .lengths = static_cast<const int32_t*>(lengths.data_ptr()),
        .hist = static_cast<int32_t*>(hist.data_ptr()),
        .input_stride = S.unwrap(),
    };
    const auto num_rows = static_cast<uint32_t>(B.unwrap());
    LaunchKernel(num_rows, qsa_hist_topk_detail::kThreads, device.unwrap(), qsa_hist_topk_detail::kSmemBytes)
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
