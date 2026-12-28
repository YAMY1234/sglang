#pragma once

// MSPARK_STEP_TAIL: top-k of a few hundred rows x ~200k columns that reads each row once.
//
// Each element becomes a unique 64-bit key, (ordered value << 32) | ~column, so a larger value
// wins and among equal values the smaller column wins; NaN ranks below -inf. A row is split over
// S CTAs. A CTA keeps the keys at or above a running threshold in shared memory and prunes the
// buffer when it fills; the last CTA of a row (arrival counter, reset by that CTA) merges the S
// lists and writes the k values and int64 ids, sorted descending.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/object.h>

#include <algorithm>
#include <cstdint>

namespace sglang::step_topk {

inline constexpr uint32_t kThreads = 256;
inline constexpr uint32_t kTile = 4096;          // elements one CTA loads per iteration
inline constexpr uint32_t kLimit = 512;          // prune before a tile when more keys are held
inline constexpr uint32_t kCap = kLimit + kTile;  // a whole tile always fits after the check
inline constexpr uint32_t kPerThread = kCap / kThreads;
inline constexpr uint32_t kMaxK = 64;
inline constexpr uint32_t kMaxSplit = 16;

struct Params {
  const void* input;
  void* values;
  int64_t* ids;
  unsigned long long* keys;  // [rows, S, K]
  uint32_t* arrivals;        // [rows], zero between calls
  int64_t input_stride;
  uint32_t num_vecs;
  uint32_t vecs_per_split;
};

SGL_DEVICE unsigned long long make_key(float x, uint32_t col) {
  const uint32_t bits = __float_as_uint(x);
  const uint32_t ord = (x != x) ? 0u : bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u);
  return (static_cast<unsigned long long>(ord) << 32) | static_cast<uint32_t>(~col);
}

SGL_DEVICE float key_value(unsigned long long key) {
  const uint32_t ord = static_cast<uint32_t>(key >> 32);
  return __uint_as_float((ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord);
}

SGL_DEVICE uint32_t key_col(unsigned long long key) {
  return ~static_cast<uint32_t>(key);
}

// Keeps only the keys at or above the K-th largest of the per-thread maxima: at least K keys
// survive, and at most K * ceil(n / kThreads). Key 0 never occurs (the column bits are ~col).
// Returns the new count, the same in every thread.
template <uint32_t K>
SGL_DEVICE uint32_t
prune(unsigned long long* buf, uint32_t& s_cnt, unsigned long long* s_max, unsigned long long& s_thr) {
  const uint32_t tx = threadIdx.x;
  const uint32_t n = s_cnt;
  unsigned long long mine[kPerThread];
  unsigned long long best = 0;
#pragma unroll
  for (uint32_t i = 0; i < kPerThread; ++i) {
    const uint32_t j = tx + i * kThreads;
    mine[i] = j < n ? buf[j] : 0ull;
    best = max(best, mine[i]);
  }
  s_max[tx] = best;
  __syncthreads();
  uint32_t rank = 0;
  for (uint32_t j = 0; j < kThreads; ++j) rank += s_max[j] > best;
  // n > K here, so the maxima of rank < K are distinct real keys and exactly one thread writes.
  if (best != 0 && rank == K - 1) s_thr = max(s_thr, best);
  if (tx == 0) s_cnt = 0;
  __syncthreads();
  const unsigned long long thr = s_thr;
#pragma unroll
  for (uint32_t i = 0; i < kPerThread; ++i) {
    if (mine[i] != 0 && mine[i] >= thr) buf[atomicAdd(&s_cnt, 1u)] = mine[i];
  }
  __syncthreads();
  const uint32_t m = s_cnt;
  __syncthreads();  // read before anyone appends again
  return m;
}

template <typename DType, uint32_t K>
__global__ void __launch_bounds__(kThreads, 3) topk_kernel(const Params p) {
  constexpr uint32_t kVec = device::kMaxVecBytes / sizeof(DType);
  constexpr uint32_t kUnroll = kTile / (kThreads * kVec);
  using vec_t = device::AlignedVector<packed_t<DType>, kVec / 2>;

  __shared__ unsigned long long buf[kCap];
  __shared__ unsigned long long s_max[kThreads];
  __shared__ unsigned long long s_thr;
  __shared__ uint32_t s_cnt;
  __shared__ bool s_last;

  const uint32_t tx = threadIdx.x;
  const uint32_t split = blockIdx.x;
  const uint32_t num_split = gridDim.x;
  const uint32_t row = blockIdx.y;
  const auto* in = static_cast<const DType*>(p.input) + p.input_stride * row;
  const uint32_t v_begin = split * p.vecs_per_split;
  const uint32_t v_end = min(v_begin + p.vecs_per_split, p.num_vecs);
  if (tx == 0) {
    s_cnt = 0;
    s_thr = 0;
  }
  __syncthreads();

  unsigned long long thr = 0;
  uint32_t n = 0;
  for (uint32_t base = v_begin; base < v_end; base += kUnroll * kThreads) {
    vec_t vecs[kUnroll];
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      const uint32_t v = base + u * kThreads + tx;
      if (v < v_end) vecs[u].load(in, v);
    }
    if (base == v_begin) {
      // First threshold: the K-th largest of the per-thread maxima of the first tile.
      unsigned long long best = 0;
#pragma unroll
      for (uint32_t u = 0; u < kUnroll; ++u) {
        const uint32_t v = base + u * kThreads + tx;
        if (v >= v_end) continue;
#pragma unroll
        for (uint32_t i = 0; i < kVec / 2; ++i) {
          const auto [x, y] = device::cast<fp32x2_t>(vecs[u][i]);
          best = max(best, max(make_key(x, v * kVec + 2 * i), make_key(y, v * kVec + 2 * i + 1)));
        }
      }
      s_max[tx] = best;
      __syncthreads();
      uint32_t rank = 0;
      for (uint32_t j = 0; j < kThreads; ++j) rank += s_max[j] > best;
      if (best != 0 && rank == K - 1) s_thr = best;
      __syncthreads();
      thr = s_thr;
    }
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      const uint32_t v = base + u * kThreads + tx;
      if (v >= v_end) continue;
#pragma unroll
      for (uint32_t i = 0; i < kVec / 2; ++i) {
        const auto [x, y] = device::cast<fp32x2_t>(vecs[u][i]);
        const auto kx = make_key(x, v * kVec + 2 * i);
        const auto ky = make_key(y, v * kVec + 2 * i + 1);
        if (kx >= thr) buf[atomicAdd(&s_cnt, 1u)] = kx;
        if (ky >= thr) buf[atomicAdd(&s_cnt, 1u)] = ky;
      }
    }
    __syncthreads();
    n = s_cnt;
    __syncthreads();  // everyone has read s_cnt before the next tile appends
    if (n > kLimit) {
      while (n > kLimit) n = prune<K>(buf, s_cnt, s_max, s_thr);
      thr = s_thr;
    }
  }
  while (n > K) n = prune<K>(buf, s_cnt, s_max, s_thr);

  // This split's list, padded with key 0.
  auto* row_keys = p.keys + static_cast<size_t>(row) * num_split * K;
  if (tx < K) {
    row_keys[split * K + tx] = tx < n ? buf[tx] : 0ull;
    __threadfence();
  }
  __syncthreads();
  if (tx == 0) {
    const uint32_t prev = atomicAdd(p.arrivals + row, 1u);
    s_last = prev == num_split - 1;
    if (s_last) {
      p.arrivals[row] = 0;  // ready for the next call or graph replay
      __threadfence();
    }
    s_cnt = 0;
  }
  __syncthreads();
  if (!s_last) return;

  for (uint32_t j = tx; j < num_split * K; j += kThreads) {
    const unsigned long long key = __ldcg(row_keys + j);
    if (key != 0) buf[atomicAdd(&s_cnt, 1u)] = key;
  }
  __syncthreads();
  n = s_cnt;
  while (n > K) n = prune<K>(buf, s_cnt, s_max, s_thr);
  if (tx < n) {
    const unsigned long long key = buf[tx];
    uint32_t rank = 0;
    for (uint32_t j = 0; j < n; ++j) rank += buf[j] > key;
    static_cast<DType*>(p.values)[static_cast<size_t>(row) * K + rank] = device::cast<DType>(key_value(key));
    p.ids[static_cast<size_t>(row) * K + rank] = key_col(key);
  }
}

template <typename DType, uint32_t K>
struct StepTopK {
  static_assert(K >= 1 && K <= kMaxK);

  static void run(
      tvm::ffi::TensorView input,
      tvm::ffi::TensorView values,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView keys,
      tvm::ffi::TensorView arrivals,
      int64_t num_split) {
    using namespace host;
    auto N = SymbolicSize{"num_rows"};
    auto device_ = SymbolicDevice{};
    TensorMatcher({N, -1})  //
        .with_strides({-1, 1})
        .with_device<kDLCUDA>(device_)
        .with_dtype<DType>()
        .ensure_alignment(device::kMaxVecBytes)
        .verify(input);
    TensorMatcher({N, K}).with_device<kDLCUDA>(device_).with_dtype<DType>().verify(values);
    TensorMatcher({N, K}).with_device<kDLCUDA>(device_).with_dtype<int64_t>().verify(ids);
    TensorMatcher({-1}).with_device<kDLCUDA>(device_).with_dtype<int64_t>().verify(keys);
    TensorMatcher({-1}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(arrivals);

    constexpr uint32_t kVec = device::kMaxVecBytes / sizeof(DType);
    const auto rows = static_cast<uint32_t>(N.unwrap());
    const auto cols = static_cast<uint32_t>(input.size(1));
    if (rows == 0) return;
    CHECK_HOST(rows <= 65535u && cols % kVec == 0 && cols >= K);
    CHECK_HOST(input.stride(0) % kVec == 0);
    const auto device = device_.unwrap();
    // 0: as many CTAs per row as one resident wave holds, each over at least 8 tiles.
    const auto split = num_split > 0 ? static_cast<uint32_t>(num_split) : [&] {
      static const uint32_t blocks_per_sm = runtime::get_blocks_per_sm(topk_kernel<DType, K>, kThreads);
      const auto wave = runtime::get_sm_count(device.device_id) * blocks_per_sm;
      return std::clamp(std::min(wave / rows, cols / (8 * kTile)), 1u, kMaxSplit);
    }();
    CHECK_HOST(split >= 1 && split <= kMaxSplit);
    CHECK_HOST(keys.size(0) >= static_cast<int64_t>(rows) * split * K);
    CHECK_HOST(arrivals.size(0) >= static_cast<int64_t>(rows));
    const auto num_vecs = cols / kVec;
    const auto params = Params{
        .input = input.data_ptr(),
        .values = values.data_ptr(),
        .ids = static_cast<int64_t*>(ids.data_ptr()),
        .keys = static_cast<unsigned long long*>(keys.data_ptr()),
        .arrivals = static_cast<uint32_t*>(arrivals.data_ptr()),
        .input_stride = input.stride(0),
        .num_vecs = num_vecs,
        .vecs_per_split = div_ceil(num_vecs, split),
    };
    const auto stream = LaunchKernel::resolve_device(device);
    LaunchKernel({split, rows}, kThreads, stream)(topk_kernel<DType, K>, params);
  }
};

}  // namespace sglang::step_topk
