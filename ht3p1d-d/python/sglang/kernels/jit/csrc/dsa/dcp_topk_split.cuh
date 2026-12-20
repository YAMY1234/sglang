// Exact DSA decode top-k under DCP4 in two kernels (SGLANG_K31_DCP_TOPK_FUSED=2, 3 select3, 4 select4): a select that
// streams each local row once and never waits, then a merge that holds every row at once, so the two cross-GPU round
// trips cost about once per call. Keys, bins, exchange words and their helpers are those of dcp_topk_fused.cuh, which
// the module includes first.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/distributed/ptx.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <type_traits>
#include <utility>

// SGL_DCP_SPLIT_TRACE=1 (bench only, SGLANG_K31_DCP_TOPK_FUSED_TRACE): per-row globaltimer stamps into Params::trace.
#ifndef SGL_DCP_SPLIT_TRACE
#define SGL_DCP_SPLIT_TRACE 0
#endif

namespace sglang {

namespace dcp_topk_split {

using dcp_topk_fused::hist_add;
using dcp_topk_fused::hits_ge;
using dcp_topk_fused::kBins;
using dcp_topk_fused::kCntMask;
using dcp_topk_fused::kEx1;
using dcp_topk_fused::kEx2;
using dcp_topk_fused::key16;
using dcp_topk_fused::kLow;
using dcp_topk_fused::load8;
using dcp_topk_fused::poll;
using dcp_topk_fused::Vec;

constexpr int kRanks = 4;
constexpr int kTopK = 2048;
constexpr int kSelThreads = 512;                    // select: 2 blocks an SM
constexpr int kMrgThreads = 256;                    // merge: 4 blocks an SM (848 rows held at once on 212 SMs)
constexpr int kRing = 4;                            // vectors in flight a select thread
constexpr int kStageOff = kRanks * (kEx1 + kEx2);  // row slot: exchange words, stage count and floor, stage (16 B aligned)
constexpr int kTraceV = 8;  // trace columns: 8 * version
constexpr uint32_t kFull = 0xFFFFFFFFu;

struct Params {
  uint64_t* __restrict__ buffer;  // this rank's symmetric buffer
  uint64_t* mc;                   // its multicast address
  int64_t* __restrict__ counters;  // [max_rows] calls per row slot
  const bf16_t* __restrict__ logits;
  int64_t logits_stride;
  const int32_t* __restrict__ local_lens;
  const int32_t* __restrict__ global_lens;
  const int32_t* __restrict__ page_table;
  int64_t page_table_stride;
  const int32_t* row_map;  // LPT map ([0] = the row count it was built for, then rows longest first) or nullptr
  int32_t* __restrict__ out;
  int32_t* __restrict__ out_local;
  int32_t* __restrict__ out_lengths;
  int32_t* __restrict__ fallback;
  unsigned long long* __restrict__ stats;
  int32_t* __restrict__ queue;  // [2] select and merge row tickets, 0 between calls
  int64_t* trace;               // SGL_DCP_SPLIT_TRACE: [rows, kTraceV * version]
  int64_t slot;
  int32_t rank;
  int32_t span;
  int32_t max_rows;
  int32_t rows;
  int32_t cap;      // stage entries a row slot holds (even)
  int32_t version;  // 2, 3 (select3; trace [rows, 24]) or 4 (select4; trace [rows, 32])
};

struct SelSmem {
  uint4 ring[kRing][kSelThreads];  // thread t owns column t, so no barrier guards a slot
  int hist[kBins];
  int warp_sum[kSelThreads / 32];
  int warp_aux[kSelThreads / 32];
  int ticket, floor, top, bl, n_stage;
};

struct MrgSmem {
  int buf[2 * kTopK];  // exchange-1 bins until b*; then [0, kTopK) keys above b*, [kTopK, 2 kTopK) keys of b*
  int hist2[kLow];
  int warp_sum[kMrgThreads / 32];
  uint64_t head[kRanks];
  int ticket, b_star, above, n_up, n_in, n_out, low_star, share, tie_taken;
};

template <int kThreads>
SGL_DEVICE int blk_incl(int v, int& total, int* ws) {
  const uint32_t lane = device::get_lane_id();
  const int warp = threadIdx.x / 32;
  const int incl = device::warp::inclusive_sum(v, lane);
  if (lane == 31) ws[warp] = incl;
  __syncthreads();
  int before = 0;
  total = 0;
#pragma unroll
  for (int w = 0; w < kThreads / 32; ++w) {
    before += w < warp ? ws[w] : 0;
    total += ws[w];
  }
  __syncthreads();
  return before + incl;
}

template <int kThreads>
SGL_DEVICE int blk_max(int v, int* wa) {
  v = __reduce_max_sync(kFull, v);
  if (device::get_lane_id() == 0) wa[threadIdx.x / 32] = v;
  __syncthreads();
  int m = wa[0];
#pragma unroll
  for (int w = 1; w < kThreads / 32; ++w)
    m = max(m, wa[w]);
  __syncthreads();
  return m;
}

// this lane's first index of `cnt` items appended at *counter (whole warp)
SGL_DEVICE int warp_reserve(int* counter, int cnt) {
  const uint32_t lane = device::get_lane_id();
  const int incl = device::warp::inclusive_sum(cnt, lane);
  int at = 0;
  if (lane == 31) at = atomicAdd(counter, incl);
  return __shfl_sync(kFull, at, 31) + incl - cnt;
}

// the first `share` tie bits of the block (by *taken) stay set
SGL_DEVICE uint32_t take_ties(uint32_t ties, int share, int* taken) {
  if (!__any_sync(kFull, ties != 0)) return 0;
  int allow = share - warp_reserve(taken, __popc(ties));
  uint32_t keep = 0;
  while (ties && allow > 0) {
    keep |= ties & (~ties + 1);
    ties &= ties - 1;
    --allow;
  }
  return keep;
}

SGL_DEVICE void cp_async16(void* smem, const void* gmem, int src_bytes) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(src_bytes) : "memory");
}

SGL_DEVICE void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kPending>
SGL_DEVICE void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}

SGL_DEVICE void stamp(const Params& p, int row, int k) {
  if constexpr (SGL_DCP_SPLIT_TRACE) {
    if (threadIdx.x == 0) {
      uint64_t now;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
      p.trace[row * kTraceV * p.version + k] = static_cast<int64_t>(now);
    }
  }
}

SGL_DEVICE void note(const Params& p, int row, int k, int64_t v) {
  if constexpr (SGL_DCP_SPLIT_TRACE) {
    if (threadIdx.x == 0) p.trace[row * kTraceV * p.version + k] = v;
  }
}

SGL_DEVICE int64_t where() {
  uint32_t smid;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  return static_cast<int64_t>(smid) | static_cast<int64_t>(gridDim.x) << 32;
}

// every key of the row into the histogram (the floor was above this rank's k-th key); the stage is marked unusable
template <class S>
SGL_DEVICE void recount_row(const Params& p, S& s, const bf16_t* sc, int n) {
  const int tid = threadIdx.x;
  const int nv = (n + 7) / 8;
  for (int i = tid; i < kBins; i += kSelThreads) s.hist[i] = 0;
  if (tid == 0) s.n_stage = p.cap + 1;
  __syncthreads();
  for (int v0 = 0; v0 < nv; v0 += kSelThreads) {
    const int v = v0 + tid;
    Vec x;
    if (v < nv) {
      x = load8(sc, n, v);
    } else {
      x.raw = make_uint4(0, 0, 0, 0);
      x.valid = 0;
    }
    hist_add<false>(s.hist, x, x.valid);
  }
  __syncthreads();
}

// this rank's top bin and the bin bl of its local k-th key (its lowest bin when it has fewer than k keys), then
// exchange 1: header (tag | top + 1 << 8 | bl << 20 | complete << 32), then [bl, top] two counts a word
template <class S>
SGL_DEVICE void publish_row(const Params& p, S& s, int n, uint64_t tag, int64_t base) {
  constexpr int kPerT = kBins / kSelThreads;
  const int tid = threadIdx.x;
  {
    const int hb = kBins - 1 - tid * kPerT;
    int h[kPerT], sum = 0, hi_nz = -1, lo_nz = 0x7FFFFFFF;
#pragma unroll
    for (int i = 0; i < kPerT; ++i) {
      h[i] = s.hist[hb - i];
      sum += h[i];
      if (h[i] && hi_nz < 0) hi_nz = hb - i;
      if (h[i]) lo_nz = hb - i;
    }
    int total;
    const int incl = blk_incl<kSelThreads>(sum, total, s.warp_sum);
    const int top = blk_max<kSelThreads>(hi_nz, s.warp_aux);
    const int lo = -blk_max<kSelThreads>(lo_nz == 0x7FFFFFFF ? -0x7FFFFFFF : -lo_nz, s.warp_aux);
    if (tid == 0) {
      s.top = top;
      if (n < kTopK) s.bl = lo;
    }
    int cum = incl - sum;
    if (n >= kTopK && cum < kTopK && incl >= kTopK) {
#pragma unroll
      for (int i = 0; i < kPerT; ++i) {
        if (cum < kTopK && cum + h[i] >= kTopK) s.bl = hb - i;
        cum += h[i];
      }
    }
    __syncthreads();
  }
  {
    const int top = s.top, bl = s.bl;
    const int nw = top >= 0 ? (top - bl) / 2 + 1 : 0;
    uint64_t* const dst = p.mc + base + p.rank * kEx1;
    for (int w = tid; w < nw; w += kSelThreads) {
      const int b0 = top - 2 * w, b1 = b0 - 1;
      const uint64_t c0 = static_cast<uint32_t>(s.hist[b0]);
      const uint64_t c1 = b1 >= bl ? static_cast<uint32_t>(s.hist[b1]) : 0;
      device::ptx::multimem_store_relaxed(dst + 1 + w, tag | c0 << 8 | c1 << 32);
    }
    if (tid == 0) {
      const uint64_t h = tag | static_cast<uint64_t>(top + 1) << 8 | static_cast<uint64_t>(bl & 0xFFF) << 20 |
                         static_cast<uint64_t>(n < kTopK) << 32;
      device::ptx::multimem_store_relaxed(dst, h);
      p.buffer[base + kStageOff] = static_cast<uint64_t>(s.n_stage);  // read by this rank's merge after its PDL wait
    }
  }
}

// ---- select: this rank's histogram above a floor bin, its keys there staged, exchange 1 out; no wait ----
// trace: 0 start, 1 floor, 2 read, 3 published; 11 staged keys, 12 recount | unusable stage << 1, 13 SM | grid
SGL_DEVICE void select_row(const Params& p, const int row, SelSmem& s) {
  constexpr int kPerT = kBins / kSelThreads;
  const int tid = threadIdx.x;
  if (p.global_lens[row] <= kTopK) return;  // the merge takes every key (every rank decides alike from G)
  const int n = p.local_lens[row];
  const int64_t c = p.counters[row];
  const uint64_t tag = static_cast<uint64_t>(c % 255) + 1;
  const int64_t base = ((c & 1) * p.max_rows + row) * p.slot;
  uint64_t* const stage = p.buffer + base + kStageOff + 2;
  const bf16_t* const sc = p.logits + row * p.logits_stride;
  const int nv = (n + 7) / 8;
  const int steps = (nv + kSelThreads - 1) / kSelThreads;
  stamp(p, row, 0);
  // vector i * kSelThreads + tid into slot i % kRing (zero-filled past n); one group per step, issued or not
  const auto fetch = [&](int i) {
    const int v = i * kSelThreads + tid;
    if (i < steps && v < nv) cp_async16(&s.ring[i % kRing][tid], sc + v * 8, min(n - v * 8, 8) * 2);
    cp_async_commit();
  };
#pragma unroll
  for (int i = 0; i < kRing; ++i) fetch(i);

  for (int i = tid; i < kBins; i += kSelThreads) s.hist[i] = 0;
  if (tid == 0) s.n_stage = 0;
  __syncthreads();
  // floor bin f from a strided sample (as dcp_topk_fused.cuh): only speed depends on it, the count above it is checked
  {
    const int v = tid * (nv <= kSelThreads ? 1 : nv / kSelThreads);
    Vec x;
    if (v < nv) {
      x = load8(sc, n, v);
    } else {
      x.raw = make_uint4(0, 0, 0, 0);
      x.valid = 0;
    }
    hist_add<false>(s.hist, x, x.valid);
  }
  __syncthreads();
  {
    const int hb = kBins - 1 - tid * kPerT;
    int h[kPerT], sum = 0;
#pragma unroll
    for (int i = 0; i < kPerT; ++i) sum += h[i] = s.hist[hb - i];
    int total;
    const int incl = blk_incl<kSelThreads>(sum, total, s.warp_sum);
    const int64_t want = n <= total ? kTopK : (5LL * kTopK * total + 4LL * n - 1) / (4LL * n);
    if (tid == 0) s.floor = 0;
    __syncthreads();
    int cum = incl - sum;
    if (n >= kTopK && cum < want && incl >= want) {
#pragma unroll
      for (int i = 0; i < kPerT; ++i) {
        if (cum < want && cum + h[i] >= want) s.floor = hb - i;
        cum += h[i];
      }
    }
#pragma unroll
    for (int i = 0; i < kPerT; ++i) s.hist[hb - i] = 0;
    __syncthreads();
  }
  const int f = s.floor;
  stamp(p, row, 1);
  // keys at or above f: histogram and stage (key << 32 | local position), one shared atomic per run of same-bin hits
  const uint32_t f2 = static_cast<uint32_t>(f << 5) * 0x00010001u;
  for (int i = 0; i < steps; ++i) {
    cp_async_wait<kRing - 1>();
    const int v = i * kSelThreads + tid;
    Vec x;
    x.raw = s.ring[i % kRing][tid];
    x.valid = v < nv ? (n - v * 8 >= 8 ? 0xFFu : (1u << (n - v * 8)) - 1) : 0u;
    const uint32_t m = hits_ge(x, f2);
    if (__any_sync(kFull, m != 0)) {
      int at = warp_reserve(&s.n_stage, __popc(m));
      int run_bin = -1, run_cnt = 0;
      for (uint32_t mm = m; mm; mm &= mm - 1, ++at) {
        const int j = __ffs(mm) - 1;
        const uint32_t k = x.key(j);
        const int b = static_cast<int>(k >> 5);
        if (b != run_bin) {
          if (run_cnt) atomicAdd(&s.hist[run_bin], run_cnt);
          run_bin = b, run_cnt = 0;
        }
        ++run_cnt;
        if (at < p.cap) stage[at] = static_cast<uint64_t>(k) << 32 | static_cast<uint32_t>(v * 8 + j);
      }
      if (run_cnt) atomicAdd(&s.hist[run_bin], run_cnt);
    }
    fetch(i + kRing);  // after this slot's vector was used from registers
  }
  cp_async_wait<0>();
  __syncthreads();
  int recount = 0;
  {
    int a = 0;
    for (int b = f + tid; b < kBins; b += kSelThreads) a += s.hist[b];
    int total;
    blk_incl<kSelThreads>(a, total, s.warp_sum);
    if (total < min(n, kTopK)) {  // f was above this rank's k-th key: every key counted, the merge reads the row
      recount = 1;
      recount_row(p, s, sc, n);
    }
  }
  stamp(p, row, 2);
  publish_row(p, s, n, tag, base);
  stamp(p, row, 3);
  note(p, row, 11, s.n_stage);
  note(p, row, 12, recount | (s.n_stage > p.cap) << 1);
  note(p, row, 13, where());
  __syncthreads();
}

template <bool kUsePDL, class S, class Row>
SGL_DEVICE void select_rows(const Params& p, S& s, Row row_fn) {
  device::PDLWaitPrimary<kUsePDL>();
  device::PDLTriggerSecondary<kUsePDL>();
  const bool lpt = p.row_map != nullptr && p.row_map[0] == p.rows;
  for (;;) {
    if (threadIdx.x == 0) {
      const int t = atomicAdd(p.queue, 1);
      if (t == p.rows + static_cast<int>(gridDim.x) - 1) atomicExch(p.queue, 0);  // the grid's last ticket: re-arm
      s.ticket = t;
    }
    __syncthreads();
    const int t = s.ticket;
    if (t >= p.rows) return;
    row_fn(lpt ? p.row_map[1 + t] : t);
    __syncthreads();
  }
}

template <bool kUsePDL>
__global__ void __launch_bounds__(kSelThreads, 2) dcp_topk_split_select_kernel(const __grid_constant__ Params p) {
  __shared__ SelSmem s;
  select_rows<kUsePDL>(p, s, [&](int row) { select_row(p, row, s); });
}

// ---- select3 (version 3): two floors from the sample, two vectors a thread a step, a SIMD-within-a-word hit test ----
constexpr int kU = 2;      // vectors a select3 thread takes a step
constexpr int kRing3 = 4;  // steps in flight
constexpr int kU4 = 4;     // select4: four vectors a step, two steps in flight (the same 64 KB ring)
constexpr int kRing4 = 2;

template <int kRing, int kUv>
struct SelRingSmem {
  uint4 ring[kRing][kUv][kSelThreads];  // 64 KB (dynamic shared memory); thread t owns column t
  int hist[kBins];
  int warp_sum[kSelThreads / 32];
  int warp_aux[kSelThreads / 32];
  int ticket, floor_c, floor_s, top, bl, n_stage;
};
using Sel3Smem = SelRingSmem<kRing3, kU>;
using Sel4Smem = SelRingSmem<kRing4, kU4>;

// bits 15 and 31: the halves of w (two BF16 scores) whose order-preserving key is >= the threshold key F, with
// c2 = (kNeg ? 0x7FFF - F : F - 0x8000) in both halves; each half's difference stays in [1, 0xFFFF], so no borrow
template <bool kNeg>
SGL_DEVICE uint32_t ge2(uint32_t w, uint32_t c2) {
  return kNeg ? (((c2 | 0x80008000u) - (w & 0x7FFF7FFFu)) | ~w) & 0x80008000u
              : ((w | 0x80008000u) - c2) & ~w & 0x80008000u;
}

// bit j: key j of the 8-key vector r is >= F (word i holds keys 2 i and 2 i + 1 in its low and high half)
template <bool kNeg>
SGL_DEVICE uint32_t ge8(const uint4& r, uint32_t c2) {
  const auto e = [&](uint32_t w) {
    const uint32_t h = ge2<kNeg>(w, c2);
    return (h >> 15 | h >> 30) & 3u;
  };
  return e(r.x) | e(r.y) << 2 | e(r.z) << 4 | e(r.w) << 6;
}

// the ge2 constant of floor bin f; neg: the threshold key f << 5 is below +0's key 0x8000
SGL_DEVICE uint32_t thr2(int f, bool& neg) {
  const uint32_t F = static_cast<uint32_t>(f) << 5;
  neg = F < 0x8000u;
  return (neg ? 0x7FFFu - F : F - 0x8000u) * 0x00010001u;
}

// As select_row, with the coverage condition split in two floors. The histogram (exchange 1) counts keys >= fc, which
// targets 2 k sampled-scaled keys: the local k-th key must be above it (else the row is recounted). The stage holds
// keys >= fs, which targets k: the merge needs only b* >= fs (b* is about this rank's k/4-th key) and checks it.
// kV4 (select4): a step's hit loop runs as often as the warp's most hits in a lane (about 4.4 a 16-key step for
// iid), so four vectors a step (3.6 per 16 keys) with a branch-light loop body, and the sample loads first.
// trace: as select_row, plus 16 fc | fs << 16 | keys >= fc << 32, 17 stream clocks, 18 steps | hit steps << 32;
// kV4: 20 hit-loop rounds | hit-path clocks << 32 (warp 0)
template <bool kV4, class S>
SGL_DEVICE void select_row3(const Params& p, const int row, S& s) {
  constexpr int kPerT = kBins / kSelThreads;
  constexpr int kUv = kV4 ? kU4 : kU, kRingv = kV4 ? kRing4 : kRing3;
  constexpr int kStep = kUv * kSelThreads;  // vectors a block takes a step
  const int tid = threadIdx.x;
  if (p.global_lens[row] <= kTopK) return;
  const int n = p.local_lens[row];
  const int64_t c = p.counters[row];
  const uint64_t tag = static_cast<uint64_t>(c % 255) + 1;
  const int64_t base = ((c & 1) * p.max_rows + row) * p.slot;
  uint64_t* const stage = p.buffer + base + kStageOff + 2;
  const bf16_t* const sc = p.logits + row * p.logits_stride;
  const int nv = (n + 7) / 8;
  const int steps = (nv + kStep - 1) / kStep;
  stamp(p, row, 0);
  // vectors (i kU + u) kSelThreads + tid into ring[i % kRing3][u] (zero-filled past n); one group a step, issued or not
  const auto fetch = [&](int i) {
#pragma unroll
    for (int u = 0; u < kUv; ++u) {
      const int v = (i * kUv + u) * kSelThreads + tid;
      if (v < nv) cp_async16(&s.ring[i % kRingv][u][tid], sc + v * 8, min(n - v * 8, 8) * 2);
    }
    cp_async_commit();
  };
  const auto sample = [&] {
    const int v = tid * (nv <= kSelThreads ? 1 : nv / kSelThreads);
    Vec x;
    if (v < nv) {
      x = load8(sc, n, v);
    } else {
      x.raw = make_uint4(0, 0, 0, 0);
      x.valid = 0;
    }
    return x;
  };
  Vec xs;
  if constexpr (kV4) xs = sample();
#pragma unroll
  for (int i = 0; i < kRingv; ++i) fetch(i);

  for (int i = tid; i < kBins; i += kSelThreads) s.hist[i] = 0;
  if (tid == 0) s.n_stage = 0;
  __syncthreads();
  if constexpr (!kV4) xs = sample();
  hist_add<false>(s.hist, xs, xs.valid);
  __syncthreads();
  {
    const int hb = kBins - 1 - tid * kPerT;
    int h[kPerT], sum = 0;
#pragma unroll
    for (int i = 0; i < kPerT; ++i) sum += h[i] = s.hist[hb - i];
    int total;
    const int incl = blk_incl<kSelThreads>(sum, total, s.warp_sum);
    const auto want = [&](int64_t keys) { return n <= total ? kTopK : (keys * total + n - 1) / n; };
    const int64_t wc = want(2LL * kTopK), ws = want(kTopK);
    if (tid == 0) s.floor_c = 0, s.floor_s = 0;
    __syncthreads();
    int cum = incl - sum;
    if (n >= kTopK) {
#pragma unroll
      for (int i = 0; i < kPerT; ++i) {
        if (cum < wc && cum + h[i] >= wc) s.floor_c = hb - i;
        if (cum < ws && cum + h[i] >= ws) s.floor_s = hb - i;
        cum += h[i];
      }
    }
#pragma unroll
    for (int i = 0; i < kPerT; ++i) s.hist[hb - i] = 0;
    __syncthreads();
  }
  const int fc = s.floor_c, fs = s.floor_s;
  stamp(p, row, 1);
  bool neg_c, neg_s;
  const uint32_t cc = thr2(fc, neg_c), cs = thr2(fs, neg_s);
  int hit_steps = 0, rounds = 0;
  uint32_t clk_hit = 0;
  const long long clk0 = SGL_DCP_SPLIT_TRACE ? clock64() : 0;
  // keys >= fc into the histogram (one shared atomic a run of same-bin hits), those >= fs also into the stage
  const auto stream = [&](auto neg_c_tag, auto neg_s_tag) {
    constexpr bool kNegC = decltype(neg_c_tag)::value, kNegS = decltype(neg_s_tag)::value;
    for (int i = 0; i < steps; ++i) {
      cp_async_wait<kRingv - 1>();
      const int slot = i % kRingv;
      uint32_t m = 0;
#pragma unroll
      for (int u = 0; u < kUv; ++u) {
        const int rem = n - ((i * kUv + u) * kSelThreads + tid) * 8;
        const uint32_t valid = rem >= 8 ? 0xFFu : rem > 0 ? (1u << rem) - 1 : 0u;
        m |= (ge8<kNegC>(s.ring[slot][u][tid], cc) & valid) << (8 * u);
      }
      if (__any_sync(kFull, m != 0)) {
        if constexpr (SGL_DCP_SPLIT_TRACE) ++hit_steps;
        const uint32_t t_hit = SGL_DCP_SPLIT_TRACE && kV4 ? clock() : 0;
        uint32_t ms = 0;
        if (m) {
#pragma unroll
          for (int u = 0; u < kUv; ++u) ms |= ge8<kNegS>(s.ring[slot][u][tid], cs) << (8 * u);
          ms &= m;
        }
        if constexpr (kV4) {
          // as below, without branches in the body: key j of vector j / 8 from this thread's ring column
          const uint16_t* const rk = reinterpret_cast<const uint16_t*>(&s.ring[slot][0][tid]);
          int at = warp_reserve(&s.n_stage, __popc(ms));
          int run_bin = -1, run_cnt = 0;
          for (uint32_t mm = m; mm; mm &= mm - 1) {
            const int j = __ffs(mm) - 1;
            const uint32_t k = key16(rk[(j >> 3) * (kSelThreads * 8) + (j & 7)]);
            const int b = static_cast<int>(k >> 5);
            const bool flush = b != run_bin;
            if (flush && run_cnt) atomicAdd(&s.hist[run_bin], run_cnt);
            run_cnt = flush ? 1 : run_cnt + 1;
            run_bin = b;
            const bool st = ms >> j & 1;
            const int pos = ((i * kUv + (j >> 3)) * kSelThreads + tid) * 8 + (j & 7);
            if (st && at < p.cap) stage[at] = static_cast<uint64_t>(k) << 32 | static_cast<uint32_t>(pos);
            at += st;
          }
          if (run_cnt) atomicAdd(&s.hist[run_bin], run_cnt);
          if constexpr (SGL_DCP_SPLIT_TRACE) {
            rounds += static_cast<int>(__reduce_max_sync(kFull, __popc(m)));
            clk_hit += static_cast<uint32_t>(clock()) - t_hit;
          }
        } else {
          int at = warp_reserve(&s.n_stage, __popc(ms));
          int run_bin = -1, run_cnt = 0;
          for (uint32_t mm = m; mm; mm &= mm - 1) {
            const int j = __ffs(mm) - 1;
            const uint32_t k = key16(reinterpret_cast<const uint16_t*>(&s.ring[slot][j >> 3][tid])[j & 7]);
            const int b = static_cast<int>(k >> 5);
            if (b != run_bin) {
              if (run_cnt) atomicAdd(&s.hist[run_bin], run_cnt);
              run_bin = b, run_cnt = 0;
            }
            ++run_cnt;
            if (ms >> j & 1) {
              const int pos = ((i * kU + (j >> 3)) * kSelThreads + tid) * 8 + (j & 7);
              if (at < p.cap) stage[at] = static_cast<uint64_t>(k) << 32 | static_cast<uint32_t>(pos);
              ++at;
            }
          }
          if (run_cnt) atomicAdd(&s.hist[run_bin], run_cnt);
        }
      }
      fetch(i + kRingv);  // after this slot's vectors were used
    }
  };
  if (!neg_c) {  // fs >= fc, so a non-negative count threshold has a non-negative stage threshold
    stream(std::false_type{}, std::false_type{});
  } else if (neg_s) {
    stream(std::true_type{}, std::true_type{});
  } else {
    stream(std::true_type{}, std::false_type{});
  }
  const long long clk = SGL_DCP_SPLIT_TRACE ? clock64() - clk0 : 0;
  cp_async_wait<0>();
  __syncthreads();
  int recount = 0, above_c;
  {
    int a = 0;
    for (int b = fc + tid; b < kBins; b += kSelThreads) a += s.hist[b];
    blk_incl<kSelThreads>(a, above_c, s.warp_sum);
    if (above_c < min(n, kTopK)) {  // fc was above this rank's k-th key: every key counted, the merge reads the row
      recount = 1;
      recount_row(p, s, sc, n);
    }
  }
  stamp(p, row, 2);
  publish_row(p, s, n, tag, base);
  if (tid == 0) p.buffer[base + kStageOff + 1] = static_cast<uint64_t>(fs);  // the merge's stage check (bs >= fs)
  stamp(p, row, 3);
  note(p, row, 11, s.n_stage);
  note(p, row, 12, recount | (s.n_stage > p.cap) << 1);
  note(p, row, 13, where());
  note(p, row, 16, fc | fs << 16 | static_cast<int64_t>(above_c) << 32);
  note(p, row, 17, clk);
  note(p, row, 18, steps | static_cast<int64_t>(hit_steps) << 32);
  if constexpr (kV4) {
    note(p, row, 20, rounds | static_cast<int64_t>(clk_hit) << 32);
  }
  __syncthreads();
}

template <bool kUsePDL>
__global__ void __launch_bounds__(kSelThreads, 2) dcp_topk_split_select3_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(16) unsigned char smem3[];
  Sel3Smem& s = *reinterpret_cast<Sel3Smem*>(smem3);
  select_rows<kUsePDL>(p, s, [&](int row) { select_row3<false>(p, row, s); });
}

template <bool kUsePDL>
__global__ void __launch_bounds__(kSelThreads, 2) dcp_topk_split_select4_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(16) unsigned char smem4[];
  Sel4Smem& s = *reinterpret_cast<Sel4Smem*>(smem4);
  select_rows<kUsePDL>(p, s, [&](int row) { select_row3<true>(p, row, s); });
}

// ---- merge: this rank's keys above b* and in b*, exchange 2, t*, emit ----
// this rank's keys of b* go to a shared list (as position << 5 | low bits) and their low bits to hist2; keys above b* to
// the up list (fewer than kTopK: the global count above b* is)
template <int kK, class KeyOf, class PosOf>
SGL_DEVICE void classify(MrgSmem& s, int bs, uint32_t m, KeyOf key_of, PosOf pos_of) {
  uint32_t up = 0, in = 0;
#pragma unroll
  for (int j = 0; j < kK; ++j) {
    const int b = static_cast<int>(key_of(j) >> 5);
    up |= (m >> j & 1) && b > bs ? 1u << j : 0u;
    in |= (m >> j & 1) && b == bs ? 1u << j : 0u;
  }
  if (!__any_sync(kFull, (up | in) != 0)) return;
  int au = warp_reserve(&s.n_up, __popc(up));
  int ai = warp_reserve(&s.n_in, __popc(in));
  int l_first = -1;
  bool lane_one = true;
#pragma unroll
  for (int j = 0; j < kK; ++j) {
    if (up >> j & 1) s.buf[au++] = pos_of(j);
    if (in >> j & 1) {
      const int low = static_cast<int>(key_of(j) & 31);
      if (ai < kTopK) s.buf[kTopK + ai] = pos_of(j) << 5 | low;
      ++ai;
      if (l_first < 0) l_first = low;
      lane_one &= low == l_first;
    }
  }
  // one shared atomic a warp when all of its keys of b* share one low value (ties), else one a lane or a key
  const int tgt = __reduce_max_sync(kFull, l_first);
  if (__all_sync(kFull, !in || (lane_one && l_first == tgt))) {
    const int tot = static_cast<int>(__reduce_add_sync(kFull, static_cast<uint32_t>(__popc(in))));
    if (device::get_lane_id() == 0 && tot) atomicAdd(&s.hist2[tgt], tot);
  } else if (lane_one) {
    if (in) atomicAdd(&s.hist2[l_first], __popc(in));
  } else {
#pragma unroll
    for (int j = 0; j < kK; ++j)
      if (in >> j & 1) atomicAdd(&s.hist2[key_of(j) & 31], 1);
  }
}

// keys of b* (mask m): those above t*'s low bits ls, and this rank's first `share` ties, are written out
template <int kK, class KeyOf, class PosOf, class Put>
SGL_DEVICE void select_b(MrgSmem& s, int ls, int share, uint32_t m, KeyOf key_of, PosOf pos_of, Put put) {
  uint32_t gt = 0, eq = 0;
#pragma unroll
  for (int j = 0; j < kK; ++j) {
    const int low = static_cast<int>(key_of(j) & 31);
    gt |= (m >> j & 1) && low > ls ? 1u << j : 0u;
    eq |= (m >> j & 1) && low == ls ? 1u << j : 0u;
  }
  const uint32_t sel = gt | take_ties(eq, share, &s.tie_taken);
  if (!__any_sync(kFull, sel != 0)) return;
  int at = warp_reserve(&s.n_out, __popc(sel));
#pragma unroll
  for (int j = 0; j < kK; ++j)
    if (sel >> j & 1) put(at++, pos_of(j));
}

// trace: 4 start, 5 exchange 1 in, 6 b*, 7 exchange 2 out, 8 keys above b* out, 9 t*, 10 end; 14 SM | grid, 15 n_up | n_in
// version 3: 19 b* | stage used << 16 | stage overflowed << 17 | b* below the stage floor << 18
SGL_DEVICE void merge_row(const Params& p, const int row, MrgSmem& s) {
  const int tid = threadIdx.x;
  const uint32_t lane = device::get_lane_id();
  const int n = p.local_lens[row];
  const int64_t c = p.counters[row];
  const uint64_t tag = static_cast<uint64_t>(c % 255) + 1;
  const int64_t base = ((c & 1) * p.max_rows + row) * p.slot;
  int32_t* const out = p.out + static_cast<int64_t>(row) * kTopK;
  int32_t* const out_local = p.out_local + static_cast<int64_t>(row) * kTopK;
  const int32_t* const pt = p.page_table + row * p.page_table_stride;
  const auto put = [&](int e, int l) {  // widened KV slot of local position l (global position 4 l + rank)
    const int pos = l * kRanks + p.rank;
    const int slot = pt[pos / p.span] * p.span + pos % p.span;
    out[e] = slot;
    out_local[e] = slot / 4;
  };
  stamp(p, row, 4);
  int n_sel = n;
  if (p.global_lens[row] <= kTopK) {
    for (int l = tid; l < n; l += kMrgThreads) put(l, l);
  } else {
    for (int i = tid; i < kBins; i += kMrgThreads) s.buf[i] = 0;
    if (tid < kLow) s.hist2[tid] = 0;
    if (tid == 0) s.b_star = -1, s.n_up = 0, s.n_in = 0, s.tie_taken = 0;
    if (tid < kRanks) s.head[tid] = poll(p.buffer + base + tid * kEx1, tag);
    __syncthreads();
    if (tid < kRanks) p.buffer[base + tid * kEx1] = 0;
    int tq[kRanks], lq[kRanks], nwq[kRanks];
    int hi = -1, lo_nc = -1, lo_c = 0x7FFFFFFF;
#pragma unroll
    for (int q = 0; q < kRanks; ++q) {
      const uint64_t h = s.head[q];
      tq[q] = static_cast<int>(h >> 8 & 0xFFF) - 1;
      lq[q] = static_cast<int>(h >> 20 & 0xFFF);
      nwq[q] = tq[q] >= 0 ? (tq[q] - lq[q]) / 2 + 1 : 0;
      hi = max(hi, tq[q]);
      if (tq[q] >= 0) {
        if (h >> 32 & 1) lo_c = min(lo_c, lq[q]);
        else lo_nc = max(lo_nc, lq[q]);
      }
    }
    // t* is at or above every rank's local k-th key, so bins below the highest such bl never count
    const int lo = lo_nc >= 0 ? lo_nc : lo_c;
    // every word of every range: polled, its counts from lo up summed, and cleared by its only reader
#pragma unroll
    for (int q = 0; q < kRanks; ++q) {
      for (int w = tid; w < nwq[q]; w += kMrgThreads) {
        uint64_t* const a = p.buffer + base + q * kEx1 + 1 + w;
        const uint64_t x = poll(a, tag);
        const int b0 = tq[q] - 2 * w, b1 = b0 - 1;
        if (b0 >= lo) atomicAdd(&s.buf[b0], static_cast<int>(x >> 8 & kCntMask));
        if (b1 >= lq[q] && b1 >= lo) atomicAdd(&s.buf[b1], static_cast<int>(x >> 32 & kCntMask));
        *a = 0;
      }
    }
    __syncthreads();
    stamp(p, row, 5);
    // b*: the bin of the global k-th key, scanning down from hi
    for (int b_hi = hi, above = 0; b_hi >= lo; b_hi -= kMrgThreads) {
      const int b = b_hi - tid;
      const int g = b >= lo ? s.buf[b] : 0;
      int total;
      const int incl = blk_incl<kMrgThreads>(g, total, s.warp_sum);
      if (above + incl - g < kTopK && above + incl >= kTopK) s.b_star = b, s.above = above + incl - g;
      __syncthreads();
      if (s.b_star >= 0) break;
      above += total;
    }
    const int bs = s.b_star, need = kTopK - s.above;
    stamp(p, row, 6);
    // this rank's candidates: the stage (every key of bin >= its floor <= b*), or the row in L2 when the stage is unusable
    // L2 loads (ld.cg): this SM may hold lines of the same parity slot from two calls ago
    const auto* const sw = reinterpret_cast<const unsigned long long*>(p.buffer + base + kStageOff);
    const int ns = static_cast<int>(__ldcg(sw));
    const int fs = p.version >= 3 ? static_cast<int>(__ldcg(sw + 1)) : 0;  // select3 stages bins >= fs only
    const bool usable = ns <= p.cap && bs >= fs;
    const uint64_t* const stage = p.buffer + base + kStageOff + 2;
    const bf16_t* const sc = p.logits + row * p.logits_stride;
    const int nv = (n + 7) / 8;
    const auto for_source = [&](auto&& visit) {
      if (usable) {
        for (int i0 = 0; i0 < ns; i0 += 8 * kMrgThreads) {
          const int i = i0 + 8 * tid;
          uint64_t e[8];
#pragma unroll
          for (int u = 0; u < 4; ++u) {  // i + 2 u even and < ns <= cap (even): both entries inside the stage
            uint4 w = make_uint4(0, 0, 0, 0);
            if (i + 2 * u < ns) w = __ldcg(reinterpret_cast<const uint4*>(stage + i + 2 * u));
            e[2 * u] = static_cast<uint64_t>(w.y) << 32 | w.x;
            e[2 * u + 1] = static_cast<uint64_t>(w.w) << 32 | w.z;
          }
          const uint32_t m = i >= ns ? 0u : ns - i >= 8 ? 0xFFu : (1u << (ns - i)) - 1;
          visit(
              std::integral_constant<int, 8>{},
              m,
              [&](int j) { return static_cast<uint32_t>(e[j] >> 32); },
              [&](int j) { return static_cast<int>(static_cast<uint32_t>(e[j])); });
        }
      } else {
        for (int v0 = 0; v0 < nv; v0 += 2 * kMrgThreads) {
          Vec x[2];
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int v = v0 + u * kMrgThreads + tid;
            if (v < nv) {
              x[u] = load8(sc, n, v);
            } else {
              x[u].raw = make_uint4(0, 0, 0, 0);
              x[u].valid = 0;
            }
          }
          visit(
              std::integral_constant<int, 16>{},
              x[0].valid | x[1].valid << 8,
              [&](int j) { return x[j >> 3].key(j & 7); },
              [&](int j) { return (v0 + (j >> 3) * kMrgThreads + tid) * 8 + (j & 7); });
        }
      }
    };
    for_source([&](auto kk, uint32_t m, auto key_of, auto pos_of) {
      classify<decltype(kk)::value>(s, bs, m, key_of, pos_of);
    });
    __syncthreads();
    // exchange 2: the 32 low counts of b*
    if (tid < kEx2) {
      device::ptx::multimem_store_relaxed(
          p.mc + base + kRanks * kEx1 + p.rank * kEx2 + tid,
          tag | static_cast<uint64_t>(s.hist2[2 * tid]) << 8 | static_cast<uint64_t>(s.hist2[2 * tid + 1]) << 32);
    }
    const int n_up = s.n_up, n_in = s.n_in;
    if (tid == 0) s.n_out = n_up;
    stamp(p, row, 7);
    for (int i = tid; i < n_up; i += kMrgThreads) put(i, s.buf[i]);  // while exchange 2 is in flight
    stamp(p, row, 8);
    if (tid < 32) {  // warp 0: global low histogram of b*, t*'s low bits, this rank's share of the ties (rank order)
      int gl = 0, before = 0;
#pragma unroll
      for (int q = 0; q < kRanks; ++q) {
        const uint64_t w = poll(p.buffer + base + kRanks * kEx1 + q * kEx2 + (tid >> 1), tag);
        const int cnt = static_cast<int>((tid & 1 ? w >> 32 : w >> 8) & kCntMask);
        gl += cnt;
        before += q < p.rank ? cnt : 0;
      }
      const int g_rev = __shfl_sync(kFull, gl, 31 - tid);           // lane l: the count of low value 31 - l
      const int incl = device::warp::inclusive_sum(g_rev, lane);    // lows >= 31 - lane
      const int first = __ffs(__ballot_sync(kFull, incl >= need)) - 1;
      const int ls = 31 - first;
      const int above2 = __shfl_sync(kFull, incl - g_rev, first);
      const int before_ls = __shfl_sync(kFull, before, ls);
      if (tid == 0) s.low_star = ls, s.share = max(0, min(s.hist2[ls], need - above2 - before_ls));
    }
    __syncthreads();
    if (tid < kRanks * kEx2) p.buffer[base + kRanks * kEx1 + tid] = 0;  // consumed (warp 0's polls are done)
    stamp(p, row, 9);
    const int ls = s.low_star, share = s.share;
    if (n_in <= kTopK) {
      for (int i0 = 0; i0 < n_in; i0 += kMrgThreads) {
        const int i = i0 + tid;
        const int e = i < n_in ? s.buf[kTopK + i] : 0;
        select_b<1>(s, ls, share, i < n_in ? 1u : 0u, [&](int) { return static_cast<uint32_t>(e & 31); },
                    [&](int) { return e >> 5; }, put);
      }
    } else {
      for_source([&](auto kk, uint32_t m, auto key_of, auto pos_of) {
        constexpr int kK = decltype(kk)::value;
        uint32_t inb = 0;
#pragma unroll
        for (int j = 0; j < kK; ++j)
          inb |= (m >> j & 1) && static_cast<int>(key_of(j) >> 5) == bs ? 1u << j : 0u;
        select_b<kK>(s, ls, share, inb, key_of, pos_of, put);
      });
    }
    __syncthreads();
    n_sel = s.n_out;
    note(p, row, 15, static_cast<int64_t>(n_up) | static_cast<int64_t>(n_in) << 32);
    if (p.version >= 3) note(p, row, 19, bs | usable << 16 | (ns > p.cap) << 17 | (bs < fs) << 18);
  }
  for (int e = n_sel + tid; e < kTopK; e += kMrgThreads) out[e] = -1, out_local[e] = -1;
  if (tid == 0) {
    p.out_lengths[row] = n_sel;
    p.fallback[row] = 0;
    if (row == 0) atomicAdd(&p.stats[3], static_cast<unsigned long long>(p.rows));
  }
  __syncthreads();
  stamp(p, row, 10);
  note(p, row, 14, where());
  if (tid == 0) p.counters[row] = c + 1;
}

// Rows come from a ticket queue in row order on every rank. The lowest row unfinished on any rank has been drawn, or is
// drawn next, by a running block on every rank; its exchange 1 comes from select grids that never wait, and its
// exchange 2 from those blocks, so no wait here can block at any row count, residency or dispatch order.
template <bool kUsePDL>
__global__ void __launch_bounds__(kMrgThreads, 4) dcp_topk_split_merge_kernel(const __grid_constant__ Params p) {
  __shared__ MrgSmem s;
  device::PDLWaitPrimary<kUsePDL>();
  for (;;) {
    if (threadIdx.x == 0) {
      const int t = atomicAdd(p.queue + 1, 1);
      if (t == p.rows + static_cast<int>(gridDim.x) - 1) atomicExch(p.queue + 1, 0);
      s.ticket = t;
    }
    __syncthreads();
    const int t = s.ticket;
    if (t >= p.rows) return;
    merge_row(p, t, s);
    __syncthreads();
  }
}

}  // namespace dcp_topk_split

template <int64_t kNumRanks, int64_t kTopK, bool kUsePDL>
struct DcpTopKSplitKernel {
  static_assert(kNumRanks == 4 && kTopK == 2048, "the split DCP top-k is built for DCP4, top-k 2048");
  /// See dcp_topk_merge.py dcp_topk_split.
  static void
  run(tvm::ffi::TensorView logits,
      tvm::ffi::TensorView local_lens,
      tvm::ffi::TensorView global_lens,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView buffer,
      int64_t mc,
      tvm::ffi::TensorView counters,
      tvm::ffi::TensorView out_slots,
      tvm::ffi::TensorView out_local,
      tvm::ffi::TensorView out_lengths,
      tvm::ffi::TensorView out_fallback,
      tvm::ffi::TensorView stats,
      tvm::ffi::TensorView queue,
      tvm::ffi::Optional<tvm::ffi::TensorView> row_map,
      int64_t rank,
      int64_t span,
      int64_t slot,
      int64_t grid,
      int64_t version,
      tvm::ffi::Optional<tvm::ffi::TensorView> trace) {
    using namespace host;
    namespace k = dcp_topk_split;
    auto R = SymbolicSize{"rows"};
    auto M = SymbolicSize{"max_rows"};
    auto S = SymbolicSize{"logits_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({R, -1}).with_strides({S, 1}).with_dtype<bf16_t>().with_device(device_).verify(logits);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(local_lens);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(global_lens);
    TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(page_table);
    TensorMatcher({-1}).with_dtype<int64_t>().with_device(device_).verify(buffer);
    TensorMatcher({M}).with_dtype<int64_t>().with_device(device_).verify(counters);
    TensorMatcher({R, kTopK}).with_strides({kTopK, 1}).with_dtype<int32_t>().with_device(device_).verify(out_slots);
    TensorMatcher({R, kTopK}).with_strides({kTopK, 1}).with_dtype<int32_t>().with_device(device_).verify(out_local);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(out_lengths);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(out_fallback);
    TensorMatcher({4}).with_dtype<int64_t>().with_device(device_).verify(stats);
    TensorMatcher({2}).with_dtype<int32_t>().with_device(device_).verify(queue);
    if (row_map.has_value()) TensorMatcher({-1}).with_dtype<int32_t>().with_device(device_).verify(row_map.value());
    const auto rows = static_cast<int32_t>(R.unwrap());
    const auto max_rows = static_cast<int32_t>(M.unwrap());
    const int64_t cap = slot - k::kStageOff - 2;
    RuntimeCheck(rows <= max_rows, "dcp_topk_split: rows ", rows, " > max_rows ", max_rows);
    RuntimeCheck(S.unwrap() % 8 == 0, "dcp_topk_split: the logits stride must be a multiple of 8 (16-byte loads)");
    RuntimeCheck(logits.size(1) < (1 << 24), "dcp_topk_split: local lengths must fit 24-bit counts");
    RuntimeCheck(slot % 2 == 0 && cap >= kTopK, "dcp_topk_split: row slot ", slot, " too small or odd");
    RuntimeCheck(buffer.size(0) >= 2LL * max_rows * slot, "dcp_topk_split: buffer too small");
    RuntimeCheck(reinterpret_cast<uintptr_t>(buffer.data_ptr()) % 16 == 0, "dcp_topk_split: buffer not 16-byte aligned");
    RuntimeCheck(page_table.size(0) >= rows, "dcp_topk_split: page_table has fewer rows than ", rows);
    RuntimeCheck(mc != 0, "dcp_topk_split: no multicast address");
    RuntimeCheck(!row_map.has_value() || row_map.value().size(0) >= rows + 1, "dcp_topk_split: row map");
    RuntimeCheck(version >= 2 && version <= 4, "dcp_topk_split: version ", version);
    RuntimeCheck(
        !SGL_DCP_SPLIT_TRACE || (trace.has_value() && trace.value().size(0) >= rows &&
                                 trace.value().size(1) == k::kTraceV * version && trace.value().stride(1) == 1),
        "dcp_topk_split: trace");
    RuntimeCheck(reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16 == 0, "dcp_topk_split: logits not 16-byte aligned");
    if (rows == 0) return;
    constexpr auto kSmem3 = sizeof(k::Sel3Smem);
    constexpr auto kSmem4 = sizeof(k::Sel4Smem);
    static const auto resident = [] {  // blocks resident a GPU: select, select3, select4, merge
      int sel = 0, sel3 = 0, sel4 = 0, mrg = 0, dev = 0, sms = 0;
      cudaFuncSetAttribute(
          k::dcp_topk_split_select3_kernel<kUsePDL>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem3));
      cudaFuncSetAttribute(
          k::dcp_topk_split_select4_kernel<kUsePDL>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem4));
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&sel, k::dcp_topk_split_select_kernel<kUsePDL>, k::kSelThreads, 0);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &sel3, k::dcp_topk_split_select3_kernel<kUsePDL>, k::kSelThreads, kSmem3);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &sel4, k::dcp_topk_split_select4_kernel<kUsePDL>, k::kSelThreads, kSmem4);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mrg, k::dcp_topk_split_merge_kernel<kUsePDL>, k::kMrgThreads, 0);
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
      return std::array<int, 4>{sel * sms, sel3 * sms, sel4 * sms, mrg * sms};
    }();
    const int sel_resident = resident[version - 2];
    RuntimeCheck(sel_resident >= 1 && resident[3] >= 1, "dcp_topk_split: no resident block");
    const auto params = k::Params{
        .buffer = static_cast<uint64_t*>(buffer.data_ptr()),
        .mc = reinterpret_cast<uint64_t*>(mc),
        .counters = static_cast<int64_t*>(counters.data_ptr()),
        .logits = static_cast<const bf16_t*>(logits.data_ptr()),
        .logits_stride = S.unwrap(),
        .local_lens = static_cast<const int32_t*>(local_lens.data_ptr()),
        .global_lens = static_cast<const int32_t*>(global_lens.data_ptr()),
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .page_table_stride = page_table.stride(0),
        .row_map = row_map.has_value() ? static_cast<const int32_t*>(row_map.value().data_ptr()) : nullptr,
        .out = static_cast<int32_t*>(out_slots.data_ptr()),
        .out_local = static_cast<int32_t*>(out_local.data_ptr()),
        .out_lengths = static_cast<int32_t*>(out_lengths.data_ptr()),
        .fallback = static_cast<int32_t*>(out_fallback.data_ptr()),
        .stats = static_cast<unsigned long long*>(stats.data_ptr()),
        .queue = static_cast<int32_t*>(queue.data_ptr()),
        .trace = trace.has_value() ? static_cast<int64_t*>(trace.value().data_ptr()) : nullptr,
        .slot = slot,
        .rank = static_cast<int32_t>(rank),
        .span = static_cast<int32_t>(span),
        .max_rows = max_rows,
        .rows = rows,
        .cap = static_cast<int32_t>(cap),
        .version = static_cast<int32_t>(version),
    };
    const int cap_blocks = grid > 0 ? static_cast<int>(grid) : rows;
    const int sel_grid = std::min({rows, sel_resident, cap_blocks});
    if (version == 4) {
      LaunchKernel(sel_grid, k::kSelThreads, device_.unwrap(), kSmem4)
          .enable_pdl(kUsePDL)(k::dcp_topk_split_select4_kernel<kUsePDL>, params);
    } else if (version == 3) {
      LaunchKernel(sel_grid, k::kSelThreads, device_.unwrap(), kSmem3)
          .enable_pdl(kUsePDL)(k::dcp_topk_split_select3_kernel<kUsePDL>, params);
    } else {
      LaunchKernel(sel_grid, k::kSelThreads, device_.unwrap())
          .enable_pdl(kUsePDL)(k::dcp_topk_split_select_kernel<kUsePDL>, params);
    }
    LaunchKernel(std::min({rows, resident[3], cap_blocks}), k::kMrgThreads, device_.unwrap())
        .enable_pdl(kUsePDL)(k::dcp_topk_split_merge_kernel<kUsePDL>, params);
  }
};

}  // namespace sglang
