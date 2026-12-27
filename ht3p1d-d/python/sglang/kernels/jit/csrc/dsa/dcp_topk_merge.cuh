// Exact global top-k merge for DSA decode context parallelism (DCP).
//
// Every rank holds the local top-k candidates of its token shard (the v2
// candidate epilogue: fp32 score bits, global position; position -1 is empty).
// One CTA per row:
//   1. pushes the rank's best kCandK candidates to every rank through NVLink
//      multicast, and keeps its full local top-k for peers' fallback reads;
//   2. polls the kNumRanks x kCandK candidates of the row;
//   3. selects the k-th key t* among them (score descending, then position
//      ascending: a strict total order over 64-bit keys);
//   4. checks the certificate: a rank may hold more of the global top-k only if
//      it sent kCandK candidates, has more keys, and all of them reach t*. Then
//      its full local top-k replaces its candidates and t* is selected again,
//      which is exact because a rank holds at most k global top-k keys;
//   5. writes this rank's keys >= t* as widened KV slots, -1 after them.
//
// Split mode (kSplit, KV replicated): rank q scored the 64-token pages p with
// p % kNumRanks == q, and every rank writes ALL keys >= t* as KV slots.
//
// Exchange: every 64-bit entry carries an 8-bit epoch tag next to its payload
// (score bits << 32 | position << 8 | tag), written with one 64-bit multimem
// store and read with one 64-bit relaxed load, so a reader that sees the tag of
// the current call also sees its payload; no flag or release is needed. Each
// row slot keeps a call counter; the tag is counter % 255 + 1 and two buffers
// alternate by its parity. A rank overwrites a parity buffer only after it has
// read every peer's entries of the call in between, which each peer wrote after
// it had finished reading that buffer.
//
// All ranks see the same candidates, so t* and the certificate agree on every
// rank and the fallback needs no extra communication.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/distributed/ptx.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

namespace dcp_topk_merge {

// vl1 (K31_IDXK4_VARLEN): SGL_TOPK_SCORE_BF16=1 builds the pushed merges for BF16 logits (read on a fallback only, widened exactly);
// SGL_TOPK_S16_MUTANT 3 = the unit's planted bug (a doubled fallback score), never served.
#ifndef SGL_TOPK_SCORE_BF16
#define SGL_TOPK_SCORE_BF16 0
#endif
#ifndef SGL_TOPK_S16_MUTANT
#define SGL_TOPK_S16_MUTANT 0
#endif
// M4m (SGLANG_K31_DCP_SEL_SQUEEZE bit 0, wattn 12-02, default off): SGL_DCP_SEL_SQUEEZE=1 runs the owner merge's select_kth on
// squeezed keys (select_kth_adaptive_sq; BF16 logits only); 2 = the M4 unit's planted bug (one position bit too few, no guard), never
// served. 0 builds the code exactly as before. 3 = M4.1 (select_kth_sq41: the same t*, keys squeezed once into registers, the
// threshold bin compacted into shared memory; wattn 12-02), 4 = the M4.1 unit's planted bug, never served. 11 = M4.4 (select_kth_sq44:
// the same t*, the keys' offsets in one shared array, the threshold bin compacted once; wattn 12-02), 12 = the M4.4 unit's planted
// bug, never served.
#ifndef SGL_DCP_SEL_SQUEEZE
#define SGL_DCP_SEL_SQUEEZE 0
#endif
#if SGL_TOPK_SCORE_BF16
using dcp_logit_t = bf16_t;
SGL_DEVICE float dcp_logit_f(const dcp_logit_t x) {
#if SGL_TOPK_S16_MUTANT == 3
  return 2.0f * __bfloat162float(x);
#else
  return __bfloat162float(x);
#endif
}
#else
using dcp_logit_t = float;
SGL_DEVICE float dcp_logit_f(const dcp_logit_t x) { return x; }
#endif

// One warp per rank (warp q polls rank q's candidates), up to 16 ranks.
constexpr int kMaxWarps = 16;
// Running totals in `stats`: rows whose certificate failed, of them the rows
// this rank published its keys for, of those the rows where it had to select
// among more than kTopK keys, and all merged rows.
enum { kStatFallback, kStatPublished, kStatSelected, kStatRows, kNumStats };
constexpr uint32_t kEmptyPos = 0xFFFFFFu;  // 24-bit position field of an empty entry

struct Smem {
  int hist[2][256];
  int warp_sum[kMaxWarps];
  int digit, above, cnt;
  uint64_t min_key;
  int sent[kMaxWarps], kept[kMaxWarps];
};

SGL_DEVICE uint32_t convert_to_uint32(float x) {
  const uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// (score bits, position) -> 64-bit key, larger is better; 0 for an empty slot
SGL_DEVICE uint64_t make_topk_key(int32_t score_bits, int32_t pos) {
  if (pos < 0) return 0;
  return (static_cast<uint64_t>(convert_to_uint32(__int_as_float(score_bits))) << 32) | ~static_cast<uint32_t>(pos);
}

SGL_DEVICE uint64_t pack_entry(int32_t score_bits, int32_t pos, uint64_t tag) {
  const uint32_t p = pos >= 0 ? static_cast<uint32_t>(pos) : kEmptyPos;
  return (static_cast<uint64_t>(static_cast<uint32_t>(score_bits)) << 32) | (static_cast<uint64_t>(p) << 8) | tag;
}

SGL_DEVICE uint64_t entry_key(uint64_t e) {
  const uint32_t p = static_cast<uint32_t>(e >> 8) & kEmptyPos;
  return p == kEmptyPos ? 0 : make_topk_key(static_cast<int32_t>(e >> 32), static_cast<int32_t>(p));
}

// A visitor over a per-thread key array, in the form select_kth takes.
template <int kN>
SGL_DEVICE auto visit_keys(const uint64_t (&keys)[kN]) {
  return [&keys](auto f) {
#pragma unroll
    for (int i = 0; i < kN; ++i)
      f(keys[i]);
  };
}

// Exclusive prefix sum over the CTA (one value per thread); `total` is the CTA sum.
template <int kWarps>
SGL_DEVICE int block_exclusive_sum(int v, int& total, Smem& s) {
  const uint32_t lane = device::get_lane_id();
  const int warp = threadIdx.x / 32;
  const int incl = device::warp::inclusive_sum(v, lane);
  if (lane == 31) s.warp_sum[warp] = incl;
  __syncthreads();
  int before = 0;
  total = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    before += w < warp ? s.warp_sum[w] : 0;
    total += s.warp_sum[w];
  }
  __syncthreads();
  return before + incl - v;
}

// Writes the CTA's selected entries in thread order to slots [0, n) through
// emit(slot, i), i the entry within its thread, and pad(slot) to [n, kWidth).
template <int kWidth, int kThreads, int kN, class Emit, class Pad>
SGL_DEVICE void compact(const bool (&sel)[kN], Emit emit, Pad pad, Smem& s) {
  int mine = 0;
#pragma unroll
  for (int i = 0; i < kN; ++i)
    mine += sel[i];
  int n;
  int at = block_exclusive_sum<kThreads / 32>(mine, n, s);
#pragma unroll
  for (int i = 0; i < kN; ++i)
    if (sel[i]) emit(at++, i);
  for (int e = n + threadIdx.x; e < kWidth; e += kThreads)
    pad(e);
}

// The rem-th largest key (rem >= 1) among the keys visited by `visit(f)`; every
// thread visits its own share and calls f the same number of times (k = 0 for
// an empty slot). 8-bit radix rounds from the top byte with double-buffered
// histograms and a one-warp scan; stops once the chosen bucket is exactly the
// remaining quota and returns that bucket's smallest key. 0 when rem < 1.
template <class Visit>
SGL_DEVICE uint64_t select_kth(Visit visit, int rem, Smem& s) {
  if (rem < 1) return 0;
  const int tid = threadIdx.x, warp = tid / 32;
  const uint32_t lane = device::get_lane_id();
  for (int i = tid; i < 256; i += blockDim.x) {
    s.hist[0][i] = 0;
    s.hist[1][i] = 0;
  }
  __syncthreads();
  uint64_t prefix = 0;
  int b = 0;
  for (int shift = 56; shift >= 0; shift -= 8, b ^= 1) {
    int* h = s.hist[b];
    visit([&](uint64_t k) {
      if (k && (shift == 56 || (k >> (shift + 8)) == prefix)) atomicAdd(&h[(k >> shift) & 255], 1);
    });
    for (int i = tid; i < 256; i += blockDim.x)
      s.hist[b ^ 1][i] = 0;  // its last reader finished before the previous round's last barrier
    __syncthreads();
    if (warp == 0) {
      int c[8], tot = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        c[i] = h[255 - (lane * 8 + i)];
        tot += c[i];
      }
      int run = device::warp::inclusive_sum(tot, lane) - tot;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int excl = run;
        run += c[i];
        if (run >= rem && excl < rem) {
          s.digit = 255 - (lane * 8 + i);
          s.above = excl;
          s.cnt = c[i];
          s.min_key = ~uint64_t{0};
        }
      }
    }
    __syncthreads();
    rem -= s.above;
    prefix = (prefix << 8) | static_cast<uint64_t>(s.digit);
    if (s.cnt == rem) {
      const uint64_t pre = prefix;
      uint64_t mk = ~uint64_t{0};
      visit([&](uint64_t k) {
        if (k && (k >> shift) == pre) mk = k < mk ? k : mk;
      });
      mk = device::warp::reduce_min(mk);
      if (lane == 0) atomicMin(reinterpret_cast<unsigned long long*>(&s.min_key), mk);
      __syncthreads();
      return s.min_key;
    }
  }
  return prefix;
}

// sel[i] = keys[i] is at least t; nothing is selected when t is 0
template <int kN>
SGL_DEVICE void select_at_least(const uint64_t (&keys)[kN], uint64_t t, bool (&sel)[kN]) {
#pragma unroll
  for (int i = 0; i < kN; ++i)
    sel[i] = t != 0 && keys[i] >= t;
}

// Poll kPer entries (stride `step` from `src`) until all carry `tag`; every
// load of a round is in flight together.
template <int kPer>
SGL_DEVICE void poll_tagged(const uint64_t* src, int step, uint64_t tag, uint64_t (&v)[kPer]) {
  // 64-bit mask: the pushed merge polls kCandK / 32 = 64 entries per lane at 2048 candidates
  static_assert(kPer >= 1 && kPer <= 64);
  uint64_t pending = kPer == 64 ? ~uint64_t{0} : (uint64_t{1} << kPer) - 1;
  while (pending) {
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if (pending >> j & 1) v[j] = device::ptx::load_relaxed_sys(src + j * step);
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if ((v[j] & 255) == tag) pending &= ~(uint64_t{1} << j);
  }
}

struct Params {
  const int2* __restrict__ candidates;    // [rows, kTopK] (score bits, global position)
  uint64_t* __restrict__ buffer;          // this rank's symmetric buffer
  uint64_t* mc_buffer;                    // its multicast address
  const int64_t* __restrict__ peer_ptrs;  // [kNumRanks] symmetric buffer of each rank
  int64_t* __restrict__ counters;         // [max_rows] calls per row slot
  const int32_t* __restrict__ global_lens;
  const int32_t* __restrict__ page_table;
  int64_t page_table_stride;
  int32_t* __restrict__ out;             // [rows, kTopK] widened slots, -1 after
  int32_t* __restrict__ fallback;        // [rows] 1 when the certificate failed
  uint64_t* __restrict__ union_scratch;  // [max_rows, kNumRanks * kTopK] fallback union; global, so smem stays small
  unsigned long long* __restrict__ stats;  // [4] running totals, see kStat*
  int32_t rank;
  int32_t span;  // page_size * kNumRanks
  int32_t max_rows;
};

// Fallback of a row whose certificate failed for the ranks in `fail`: the
// k-th key of the union in union_scratch, where segment q holds rank q's full
// local top-k if it failed (polled over NVLink), else its candidates.
template <int kNumRanks, int kTopK, int kCandK>
SGL_DEVICE uint64_t fallback_kth(
    const Params& p,
    int row,
    unsigned fail,
    int64_t full_off,
    uint64_t tag,
    const uint64_t (&cand)[kCandK / 32],
    Smem& s) {
  constexpr int kThreads = 32 * kNumRanks;
  constexpr int kPerThread = kTopK / kThreads;
  constexpr int kPerLane = kCandK / 32;
  const int tid = threadIdx.x, warp = tid / 32;
  const uint32_t lane = device::get_lane_id();
  uint64_t* const keys = p.union_scratch + static_cast<int64_t>(row) * kNumRanks * kTopK;
#pragma unroll 1
  for (int q = 0; q < kNumRanks; ++q) {
    if (fail >> q & 1) {
      const auto* src = reinterpret_cast<const uint64_t*>(p.peer_ptrs[q]) + full_off;
      uint64_t tmp[kPerThread];
      poll_tagged<kPerThread>(src + tid, kThreads, tag, tmp);
#pragma unroll
      for (int i = 0; i < kPerThread; ++i)
        keys[q * kTopK + tid + i * kThreads] = entry_key(tmp[i]);
    } else if (warp == q) {
#pragma unroll
      for (int i = 0; i < kPerLane; ++i)
        keys[q * kTopK + lane + 32 * i] = cand[i];
      for (int e = kCandK + lane; e < kTopK; e += 32)
        keys[q * kTopK + e] = 0;
    }
  }
  __syncthreads();
  auto visit = [&](auto f) {
#pragma unroll 4
    for (int e = tid; e < kNumRanks * kTopK; e += kThreads)
      f(keys[e]);
  };
  int mine = 0, n;
  visit([&](uint64_t k) { mine += k != 0; });
  block_exclusive_sum<kNumRanks>(mine, n, s);
  return select_kth(visit, min(n, kTopK), s);
}

// fallback_kth for at most two failed ranks without the union scratch
// (SGLANG_K31_DCP_MERGE_STAGED, sgl-project/sglang#49922 / #50040): the failed
// ranks' full local top-k polled into registers and every other rank's candidates.
template <int kNumRanks, int kTopK, int kCandK>
SGL_DEVICE uint64_t fallback_kth_regs(
    const Params& p, unsigned fail, int64_t full_off, uint64_t tag, const uint64_t (&cand)[kCandK / 32], Smem& s) {
  constexpr int kThreads = 32 * kNumRanks;
  constexpr int kPerThread = kTopK / kThreads;
  constexpr int kPerLane = kCandK / 32;
  const int tid = threadIdx.x, warp = tid / 32;
  const int q0 = __ffs(fail) - 1;
  const unsigned rest = fail & (fail - 1);
  const int q1 = rest ? __ffs(rest) - 1 : q0;
  const auto* src0 = reinterpret_cast<const uint64_t*>(p.peer_ptrs[q0]) + full_off + tid;
  const auto* src1 = reinterpret_cast<const uint64_t*>(p.peer_ptrs[q1]) + full_off + tid;
  uint64_t f0[kPerThread], f1[kPerThread];
  unsigned pending = rest ? 0xFFFFFFFFu >> (32 - 2 * kPerThread) : 0xFFFFFFFFu >> (32 - kPerThread);
  while (pending) {
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
      if (pending >> j & 1) f0[j] = device::ptx::load_relaxed_sys(src0 + j * kThreads);
      if (pending >> (kPerThread + j) & 1) f1[j] = device::ptx::load_relaxed_sys(src1 + j * kThreads);
    }
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
      if ((f0[j] & 255) == tag) pending &= ~(1u << j);
      if ((f1[j] & 255) == tag) pending &= ~(1u << (kPerThread + j));
    }
  }
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    f0[j] = entry_key(f0[j]);
    f1[j] = rest ? entry_key(f1[j]) : 0;
  }
  const bool drop = fail >> warp & 1;
  auto visit = [&](auto f) {
#pragma unroll
    for (int i = 0; i < kPerLane; ++i)
      f(drop ? uint64_t{0} : cand[i]);
#pragma unroll
    for (int j = 0; j < kPerThread; ++j)
      f(f0[j]);
#pragma unroll
    for (int j = 0; j < kPerThread; ++j)
      f(f1[j]);
  };
  int mine = 0, n;
  visit([&](uint64_t k) { mine += k != 0; });
  block_exclusive_sum<kNumRanks>(mine, n, s);
  return select_kth(visit, min(n, kTopK), s);
}

// Keys of rank q among the first L positions: token interleave, or (kSplit) its
// 64-token pages q, q + kNumRanks, ... below L.
template <int kNumRanks, bool kSplit>
SGL_DEVICE int local_len(int L, int q) {
  if constexpr (kSplit) {
    const int pages = L / 64;
    const int full = pages - q - 1 >= 0 ? (pages - q - 1) / kNumRanks + 1 : 0;
    return full * 64 + (full * kNumRanks + q == pages ? L % 64 : 0);
  } else {
    return max((L - q + kNumRanks - 1) / kNumRanks, 0);
  }
}

// Buffer layout (uint64_t entries): [2 parities][max_rows][kNumRanks * kCandK + kTopK],
// the candidate block of every rank, then this rank's full local top-k.
// kStaged (SGLANG_K31_DCP_MERGE_STAGED=1, default off; sgl-project/sglang#49922 as in
// #50040): stage the candidate push in smem and store it coalesced, store the own
// full top-k after the push, and take the register fallback for <= 2 failed ranks
// without kSplit. Same keys, same threshold, same output. kMinBlocks: the launch
// bounds' minimum blocks per SM (SGLANG_K31_DCP_MERGE_MIN_BLOCKS, staged only); 1
// caps registers no lower than the bound without it at 256 or 512 threads.
template <int kNumRanks, int kTopK, int kCandK, bool kSplit, bool kStaged = false, int kMinBlocks = 1>
__global__ void __launch_bounds__(32 * kNumRanks, kMinBlocks) merge_kernel(const __grid_constant__ Params p) {
  static_assert(kNumRanks == 8 || kNumRanks == 16, "one warp per rank: 8 or 16 ranks");
  constexpr int kThreads = 32 * kNumRanks;
  static_assert(kCandK % 32 == 0 && kTopK % kThreads == 0 && kCandK <= kTopK);
  constexpr int kPerThread = kTopK / kThreads;  // local top-k entries per thread
  constexpr int kPerLane = kCandK / 32;         // candidates per lane
  constexpr int64_t kSlot = static_cast<int64_t>(kNumRanks) * kCandK + kTopK;
  __shared__ Smem s;

  const int row = blockIdx.x, tid = threadIdx.x, warp = tid / 32;
  const int64_t c = p.counters[row];
  const uint64_t tag = static_cast<uint64_t>(c % 255) + 1;
  const int64_t base = ((c & 1) * p.max_rows + row) * kSlot;
  const int64_t full_off = base + static_cast<int64_t>(kNumRanks) * kCandK;

  // ---- this rank's local top-k, kept tagged for peers' fallback reads ----
  int2 v[kPerThread];
  uint64_t own[kPerThread];
  int n_valid = 0, n_own;
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    v[i] = p.candidates[static_cast<int64_t>(row) * kTopK + tid + i * kThreads];
    own[i] = make_topk_key(v[i].x, v[i].y);
    n_valid += own[i] != 0;
    if constexpr (!kStaged) {
      device::ptx::store_relaxed_sys(p.buffer + full_off + tid + i * kThreads, pack_entry(v[i].x, v[i].y, tag));
    }
  }
  block_exclusive_sum<kNumRanks>(n_valid, n_own, s);

  // ---- push the best kCandK to every rank ----
  bool sel[kPerThread];
  select_at_least(own, select_kth(visit_keys(own), min(n_own, kCandK), s), sel);
  uint64_t* const dst = p.mc_buffer + base + static_cast<int64_t>(p.rank) * kCandK;
  if constexpr (kStaged) {
    __shared__ uint64_t stage[kCandK];  // this rank's candidate block, pushed coalesced
    compact<kCandK, kThreads>(
        sel,
        [&](int e, int i) { stage[e] = pack_entry(v[i].x, v[i].y, tag); },
        [&](int e) { stage[e] = pack_entry(0, -1, tag); },
        s);
    __syncthreads();
    for (int e = tid; e < kCandK; e += kThreads)
      device::ptx::multimem_store_relaxed(dst + e, stage[e]);
#pragma unroll
    for (int i = 0; i < kPerThread; ++i)
      device::ptx::store_relaxed_sys(p.buffer + full_off + tid + i * kThreads, pack_entry(v[i].x, v[i].y, tag));
  } else {
    compact<kCandK, kThreads>(
        sel,
        [&](int e, int i) { device::ptx::multimem_store_relaxed(dst + e, pack_entry(v[i].x, v[i].y, tag)); },
        [&](int e) { device::ptx::multimem_store_relaxed(dst + e, pack_entry(0, -1, tag)); },
        s);
  }

  // widened slots of the own keys while the pushes travel
  int slot[kPerThread];
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int pos = v[i].y;
    const int page = pos >= 0 ? p.page_table[row * p.page_table_stride + pos / p.span] : 0;
    slot[i] = pos >= 0 ? page * p.span + pos % p.span : -1;
  }

  // ---- threshold over the kNumRanks x kCandK candidates ----
  uint64_t cand[kPerLane];
  poll_tagged<kPerLane>(p.buffer + base + warp * kCandK + device::get_lane_id(), 32, tag, cand);
  int sent = 0;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    cand[i] = entry_key(cand[i]);
    sent += __popc(__ballot_sync(0xffffffff, cand[i] != 0));
  }
  if (device::get_lane_id() == 0) s.sent[warp] = sent;
  __syncthreads();
  int n_cand = 0;
#pragma unroll
  for (int q = 0; q < kNumRanks; ++q)
    n_cand += s.sent[q];
  const int want = min(n_cand, kTopK);
  uint64_t t = select_kth(visit_keys(cand), want, s);
  int kept = 0;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i)
    kept += __popc(__ballot_sync(0xffffffff, cand[i] != 0 && cand[i] >= t));
  if (device::get_lane_id() == 0) s.kept[warp] = kept;
  __syncthreads();

  // ---- certificate and exact fallback ----
  const int L = p.global_lens[row];
  unsigned fail = 0;
#pragma unroll
  for (int q = 0; q < kNumRanks; ++q) {
    if (want > 0 && s.kept[q] == s.sent[q] && local_len<kNumRanks, kSplit>(L, q) > s.sent[q]) fail |= 1u << q;
  }
  if (tid == 0) {
    p.fallback[row] = fail != 0;
    if (fail) atomicAdd(&p.stats[kStatFallback], 1ull);
    if (row == 0) atomicAdd(&p.stats[kStatRows], static_cast<unsigned long long>(gridDim.x));
  }
  if (fail) {
    if constexpr (kStaged && !kSplit) {
      t = __popc(fail) <= 2 ? fallback_kth_regs<kNumRanks, kTopK, kCandK>(p, fail, full_off, tag, cand, s)
                            : fallback_kth<kNumRanks, kTopK, kCandK>(p, row, fail, full_off, tag, cand, s);
    } else {
      t = fallback_kth<kNumRanks, kTopK, kCandK>(p, row, fail, full_off, tag, cand, s);
    }
  }

  int32_t* const out = p.out + static_cast<int64_t>(row) * kTopK;
  const auto pad = [&](int e) { out[e] = -1; };
  if constexpr (kSplit) {
    // ---- every key >= t*: in the candidates (each rank sent all its keys >= t*
    // unless it failed), else in the union the fallback gathered ----
    const auto to_slot = [&](uint64_t k) {
      const int pos = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(k));
      return p.page_table[row * p.page_table_stride + pos / p.span] * p.span + pos % p.span;
    };
    if (!fail) {
      bool csel[kPerLane];
#pragma unroll
      for (int i = 0; i < kPerLane; ++i)
        csel[i] = cand[i] != 0 && cand[i] >= t;
      compact<kTopK, kThreads>(csel, [&](int e, int i) { out[e] = to_slot(cand[i]); }, pad, s);
    } else {
      // at most 64 union keys per thread: the selection fits one 64-bit mask
      constexpr int kUnion = kNumRanks * kTopK / kThreads;
      static_assert(kUnion <= 64);
      const uint64_t* const keys = p.union_scratch + static_cast<int64_t>(row) * kNumRanks * kTopK;
      uint64_t mask = 0;
#pragma unroll 8
      for (int j = 0; j < kUnion; ++j) {
        const uint64_t k = keys[tid + j * kThreads];
        mask |= static_cast<uint64_t>(k != 0 && k >= t) << j;
      }
      int n;
      int at = block_exclusive_sum<kNumRanks>(__popcll(mask), n, s);
      for (; mask; mask &= mask - 1)
        out[at++] = to_slot(keys[tid + (__ffsll(mask) - 1) * kThreads]);
      for (int e = n + tid; e < kTopK; e += kThreads)
        pad(e);
    }
  } else {
    // ---- this rank's keys >= t*, compacted ----
    select_at_least(own, t, sel);
    compact<kTopK, kThreads>(sel, [&](int e, int i) { out[e] = slot[i]; }, pad, s);
  }
  __syncthreads();
  if (tid == 0) p.counters[row] = c + 1;
}

// ---------------------------------------------------------------------------
// Merge of pushed candidates. The local top-k kernel selects only the rank's
// best kCandK keys and pushes them into this layout itself
// (topk_v2.cuh, transform_candidates_dcp_push), so no rank selects, stores or
// pushes from its full local top-k here. Token interleave only (no kSplit).
//   1. poll the kNumRanks x kCandK candidates (warp q: rank q);
//   2. t* and the certificate as merge_kernel; the select starts at the highest
//      bit where the candidate keys differ;
//   3. a rank that fails the certificate stores its keys >= t* (or, past kTopK
//      of them, its local top-k), tagged, in its full slot, which every rank
//      polls: the union of those and the other ranks' candidates holds the
//      global top-k, as in merge_kernel's fallback (publish_local_topk);
//   4. this rank's keys >= t* as widened slots and as local KV rows (slot /
//      kNumRanks, what dcp_localize_compact computes), -1 after, and their count.
// Buffer reuse is merge_kernel's argument: the pushes of call c + 2 into a
// parity buffer come after the pusher read every rank's call c + 1 entries,
// written by each rank after its call-c merge finished.
// ---------------------------------------------------------------------------

struct PushSmem : Smem {
  uint64_t hi, lo;
  int n_out;
#if SGL_DCP_SEL_SQUEEZE
  int sq_bad;  // M4m: some key is not of the squeezable form (the select runs on the plain keys)
#endif
};

// After a row slot's kTopK full-slot entries (merge_pushed_kernel): the owner's stamp (call + 1)
// once its full slot holds this call's keys. A full slot is written only when its rank fails, and
// its 8-bit tag repeats every 510 calls, so the tag alone can pass an old failure's keys.
// 16 entries (one used) keep row slots 128-byte aligned, as the candidate blocks were before.
constexpr int kPushExtra = 16;

SGL_DEVICE void fence_acquire_sys() {
  asm volatile("fence.acq_rel.sys;" ::: "memory");
}

SGL_DEVICE uint64_t shr64(uint64_t k, int n) {
  return n >= 64 ? 0 : k >> n;
}

// select_kth with the first round on the highest bits where the keys differ:
// candidate keys share their sign and top exponent bits, and a round there puts
// every key into one or two bins (serialized shared atomics).
template <class Visit>
SGL_DEVICE uint64_t select_kth_adaptive(Visit visit, int rem, PushSmem& s) {
  if (rem < 1) return 0;
  const int tid = threadIdx.x, warp = tid / 32;
  const uint32_t lane = device::get_lane_id();
  uint64_t hi = 0, lo = ~uint64_t{0};
  visit([&](uint64_t k) {
    if (k) {
      hi = k > hi ? k : hi;
      lo = k < lo ? k : lo;
    }
  });
  hi = device::warp::reduce_max(hi);
  lo = device::warp::reduce_min(lo);
  if (tid == 0) {
    s.hi = 0;
    s.lo = ~uint64_t{0};
  }
  for (int i = tid; i < 256; i += blockDim.x) {
    s.hist[0][i] = 0;
    s.hist[1][i] = 0;
  }
  __syncthreads();
  if (lane == 0) {
    atomicMax(reinterpret_cast<unsigned long long*>(&s.hi), hi);
    atomicMin(reinterpret_cast<unsigned long long*>(&s.lo), lo);
  }
  __syncthreads();
  hi = s.hi;
  lo = s.lo;
  if (hi == lo) return hi;  // a single key (keys are unique), so rem == 1
  const int top = 63 - __clzll(static_cast<long long>(hi ^ lo));
  int width = min(top + 1, 8);
  int shift = top + 1 - width;
  uint64_t prefix = shr64(hi, top + 1);  // the bits every key shares
  for (int b = 0;; b ^= 1) {
    int* h = s.hist[b];
    const uint64_t mask = (uint64_t{1} << width) - 1;
    visit([&](uint64_t k) {
      if (k && shr64(k, shift + width) == prefix) atomicAdd(&h[(k >> shift) & mask], 1);
    });
    for (int i = tid; i < 256; i += blockDim.x)
      s.hist[b ^ 1][i] = 0;  // its last reader finished before the previous round's last barrier
    __syncthreads();
    if (warp == 0) {
      int c[8], tot = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        c[i] = h[255 - (lane * 8 + i)];
        tot += c[i];
      }
      int run = device::warp::inclusive_sum(tot, lane) - tot;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int excl = run;
        run += c[i];
        if (run >= rem && excl < rem) {
          s.digit = 255 - (lane * 8 + i);
          s.above = excl;
          s.cnt = c[i];
          s.min_key = ~uint64_t{0};
        }
      }
    }
    __syncthreads();
    rem -= s.above;
    prefix = (prefix << width) | static_cast<uint64_t>(s.digit);
    if (shift == 0) return prefix;  // every bit decided
    if (s.cnt == rem) {
      const uint64_t pre = prefix;
      uint64_t mk = ~uint64_t{0};
      visit([&](uint64_t k) {
        if (k && (k >> shift) == pre) mk = k < mk ? k : mk;
      });
      mk = device::warp::reduce_min(mk);
      if (lane == 0) atomicMin(reinterpret_cast<unsigned long long*>(&s.min_key), mk);
      __syncthreads();
      return s.min_key;
    }
    width = min(shift, 8);
    shift -= width;
  }
}

#if SGL_DCP_SEL_SQUEEZE
// M4m (wattn 12-02, DESIGN_DSACRIT_1202 s7). A BF16 logit widened to FP32 has its low 16 bits 0, so key bits 47:32 are 0x0000 (bit 63
// set: a positive score) or 0xFFFF (a negative one), and for pos < 2^P the ~pos bits 31:P are ones: none of them orders the keys, yet
// select_kth_adaptive spends about 2.8 of its 6.3 rounds a row on them (served BF16 rows, CPU replay). The squeezed key
// k' = (k >> 48) << P | (k & (2^P - 1)) keeps the order of such keys and drops those bits (2.7 rounds a row).
SGL_DEVICE uint64_t sq_key(uint64_t k, int P) {
  return ((k >> 48) << P) | (k & ((uint64_t{1} << P) - 1));
}
SGL_DEVICE uint64_t unsq_key(uint64_t k2, int P) {
  const uint64_t top = k2 >> P;  // key bits 63:48
  const uint64_t mid = (top >> 15) ? uint64_t{0} : uint64_t{0xFFFF};
  return (top << 48) | (mid << 32) | ((uint64_t{0xFFFFFFFF} >> P) << P) | (k2 & ((uint64_t{1} << P) - 1));
}
// k is of the squeezable form: it maps back to itself and does not squeeze to the empty key 0
SGL_DEVICE bool sq_ok(uint64_t k, int P) {
  const uint64_t k2 = sq_key(k, P);
  return k2 != 0 && unsq_key(k2, P) == k;
}

// select_kth_adaptive's radix rounds, from the block-wide max / min key (hi != lo); hist[0] and hist[1] zeroed.
template <class Visit>
SGL_DEVICE uint64_t select_kth_adaptive_from(Visit visit, int rem, PushSmem& s, uint64_t hi, uint64_t lo) {
  const int tid = threadIdx.x, warp = tid / 32;
  const uint32_t lane = device::get_lane_id();
  const int top = 63 - __clzll(static_cast<long long>(hi ^ lo));
  int width = min(top + 1, 8);
  int shift = top + 1 - width;
  uint64_t prefix = shr64(hi, top + 1);  // the bits every key shares
  for (int b = 0;; b ^= 1) {
    int* h = s.hist[b];
    const uint64_t mask = (uint64_t{1} << width) - 1;
    visit([&](uint64_t k) {
      if (k && shr64(k, shift + width) == prefix) atomicAdd(&h[(k >> shift) & mask], 1);
    });
    for (int i = tid; i < 256; i += blockDim.x)
      s.hist[b ^ 1][i] = 0;  // its last reader finished before the previous round's last barrier
    __syncthreads();
    if (warp == 0) {
      int c[8], tot = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        c[i] = h[255 - (lane * 8 + i)];
        tot += c[i];
      }
      int run = device::warp::inclusive_sum(tot, lane) - tot;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int excl = run;
        run += c[i];
        if (run >= rem && excl < rem) {
          s.digit = 255 - (lane * 8 + i);
          s.above = excl;
          s.cnt = c[i];
          s.min_key = ~uint64_t{0};
        }
      }
    }
    __syncthreads();
    rem -= s.above;
    prefix = (prefix << width) | static_cast<uint64_t>(s.digit);
    if (shift == 0) return prefix;  // every bit decided
    if (s.cnt == rem) {
      const uint64_t pre = prefix;
      uint64_t mk = ~uint64_t{0};
      visit([&](uint64_t k) {
        if (k && (k >> shift) == pre) mk = k < mk ? k : mk;
      });
      mk = device::warp::reduce_min(mk);
      if (lane == 0) atomicMin(reinterpret_cast<unsigned long long*>(&s.min_key), mk);
      __syncthreads();
      return s.min_key;
    }
    width = min(shift, 8);
    shift -= width;
  }
}

// select_kth_adaptive on squeezed keys, P = bit length of (global length - 1): the same t* (a key of the plain form). Any key not of
// the squeezable form (a position >= 2^P, FP32 logits, P outside 1..31) makes the whole row select on the plain keys.
template <class Visit>
SGL_DEVICE uint64_t select_kth_adaptive_sq(Visit visit, int rem, PushSmem& s, int P) {
  if (rem < 1) return 0;
  const int tid = threadIdx.x;
  const uint32_t lane = device::get_lane_id();
  uint64_t hi = 0, lo = ~uint64_t{0};
  bool bad = P < 1 || P > 31;
  visit([&](uint64_t k) {
    if (k) {
      hi = k > hi ? k : hi;
      lo = k < lo ? k : lo;
#if SGL_DCP_SEL_SQUEEZE == 1
      bad = bad || !sq_ok(k, P);
#endif
    }
  });
  hi = device::warp::reduce_max(hi);
  lo = device::warp::reduce_min(lo);
  bad = __any_sync(0xFFFFFFFFu, bad);
  if (tid == 0) {
    s.hi = 0;
    s.lo = ~uint64_t{0};
    s.sq_bad = 0;
  }
  for (int i = tid; i < 256; i += blockDim.x) {
    s.hist[0][i] = 0;
    s.hist[1][i] = 0;
  }
  __syncthreads();
  if (lane == 0) {
    atomicMax(reinterpret_cast<unsigned long long*>(&s.hi), hi);
    atomicMin(reinterpret_cast<unsigned long long*>(&s.lo), lo);
    if (bad) atomicOr(&s.sq_bad, 1);
  }
  __syncthreads();
  hi = s.hi;
  lo = s.lo;
  if (hi == lo) return hi;  // a single key (keys are unique), so rem == 1
  if (s.sq_bad) return select_kth_adaptive_from(visit, rem, s, hi, lo);
#if SGL_DCP_SEL_SQUEEZE == 2
  P -= 1;  // the M4 unit's planted bug: one position bit too few
#endif
  const auto visit_sq = [&](auto f) { visit([&](uint64_t k) { f(k ? sq_key(k, P) : uint64_t{0}); }); };
  return unsq_key(select_kth_adaptive_from(visit_sq, rem, s, sq_key(hi, P), sq_key(lo, P)), P);
}

#if SGL_DCP_SEL_SQUEEZE >= 3
// M4.1 (SGL_DCP_SEL_SQUEEZE 3 = SGLANG_K31_DCP_SEL_SQUEEZE 5 / 7; wattn 12-02, DESIGN_DSACRIT_1202 s8, microbench kit/sksel5 H2_sq):
// select_kth_adaptive_sq's t* with (1) the keys squeezed once into registers and the squeezable-form guard fused into the hi / lo pass
// (sq_ok's three conditions: bits 47:32 = 0x0000 / 0xFFFF by bit 63, bits 31:P all ones, squeezed key != 0), and (2) after each round,
// once the threshold bin holds at most kSelCompact keys and its undecided bits fit 32, the bin's keys (their low `shift` bits) go to
// shared memory once and the later rounds walk only them. Same rounds, digits and tie-breaks as select_kth_adaptive_from on the squeezed
// keys (the same served warp-0 scan, two barriers a round), so the same t*. A row with any key not of the squeezable form selects on the
// plain keys with select_kth_adaptive. Block-local: shared memory and __syncthreads only.
// 4 = the M4.1 unit's planted bug (one position bit too few, no form guard), never served.
constexpr int kSelCompact = 2048;
template <int kN>
SGL_DEVICE uint64_t select_kth_sq41(const uint64_t (&cand)[kN], int rem, PushSmem& s, int P) {
  __shared__ uint32_t sel_ck[kSelCompact];  // the compacted threshold bin
  __shared__ int sel_ck_n;
  if (rem < 1) return 0;
  const int tid = threadIdx.x, warp = tid / 32;
  const uint32_t lane = device::get_lane_id();
  const bool pbad = P < 1 || P > 31;
#if SGL_DCP_SEL_SQUEEZE == 4
  const int Pc = pbad ? 1 : P - 1;  // the planted bug: one position bit too few
#else
  const int Pc = pbad ? 1 : P;
#endif
  const uint64_t pmask = (uint64_t{1} << Pc) - 1;
  const uint32_t ones = 0xFFFFFFFFu >> Pc;
  uint64_t sq[kN];
  uint64_t hi = 0, lo = ~uint64_t{0};
  bool bad = pbad;
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    const uint64_t k = cand[i];
    const uint32_t h16 = static_cast<uint32_t>(k >> 48);
    const uint32_t mid = static_cast<uint32_t>(k >> 32) & 0xFFFFu;
    const uint32_t lo32 = static_cast<uint32_t>(k);
    const uint64_t q = (static_cast<uint64_t>(h16) << Pc) | (k & pmask);
    sq[i] = k ? q : 0;
    if (k) {
#if SGL_DCP_SEL_SQUEEZE == 3
      bad = bad || mid != ((h16 >> 15) ? 0u : 0xFFFFu) || (lo32 >> Pc) != ones || q == 0;
#else
      (void)mid;
      (void)lo32;
      (void)ones;
#endif
      hi = q > hi ? q : hi;
      lo = q < lo ? q : lo;
    }
  }
  hi = device::warp::reduce_max(hi);
  lo = device::warp::reduce_min(lo);
  bad = __any_sync(0xFFFFFFFFu, bad);
  if (tid == 0) {
    s.hi = 0;
    s.lo = ~uint64_t{0};
    s.sq_bad = 0;
    sel_ck_n = 0;
  }
  for (int i = tid; i < 256; i += blockDim.x) {
    s.hist[0][i] = 0;
    s.hist[1][i] = 0;
  }
  __syncthreads();
  if (lane == 0) {
    atomicMax(reinterpret_cast<unsigned long long*>(&s.hi), hi);
    atomicMin(reinterpret_cast<unsigned long long*>(&s.lo), lo);
    if (bad) atomicOr(&s.sq_bad, 1);
  }
  __syncthreads();
  if (s.sq_bad) {  // block-uniform; the barrier keeps select_kth_adaptive's re-init after every thread's read of s.sq_bad
    __syncthreads();
    return select_kth_adaptive(visit_keys(cand), rem, s);
  }
  const uint64_t hs = s.hi, ls = s.lo;
  if (hs == ls) return unsq_key(hs, Pc);  // a single key (keys are unique), so rem == 1
  const int top = 63 - __clzll(static_cast<long long>(hs ^ ls));
  int width = min(top + 1, 8);
  int shift = top + 1 - width;
  uint64_t prefix = shr64(hs, top + 1);  // the bits every key shares
  int b = 0, n = 0;
  // rounds on the squeezed registers until the threshold bin fits sel_ck
  for (;; b ^= 1) {
    int* h = s.hist[b];
    const uint64_t mask = (uint64_t{1} << width) - 1;
#pragma unroll
    for (int i = 0; i < kN; ++i) {
      const uint64_t k = sq[i];
      if (k && shr64(k, shift + width) == prefix) atomicAdd(&h[(k >> shift) & mask], 1);
    }
    for (int i = tid; i < 256; i += blockDim.x)
      s.hist[b ^ 1][i] = 0;  // its last reader finished before the previous round's last barrier
    __syncthreads();
    if (warp == 0) {
      int c[8], tot = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        c[i] = h[255 - (lane * 8 + i)];
        tot += c[i];
      }
      int run = device::warp::inclusive_sum(tot, lane) - tot;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int excl = run;
        run += c[i];
        if (run >= rem && excl < rem) {
          s.digit = 255 - (lane * 8 + i);
          s.above = excl;
          s.cnt = c[i];
          s.min_key = ~uint64_t{0};
        }
      }
    }
    __syncthreads();
    rem -= s.above;
    prefix = (prefix << width) | static_cast<uint64_t>(s.digit);
    if (shift == 0) return unsq_key(prefix, Pc);  // every bit decided
    if (s.cnt == rem) {
      const uint64_t pre = prefix;
      uint64_t mk = ~uint64_t{0};
#pragma unroll
      for (int i = 0; i < kN; ++i) {
        const uint64_t k = sq[i];
        if (k && (k >> shift) == pre) mk = k < mk ? k : mk;
      }
      mk = device::warp::reduce_min(mk);
      if (lane == 0) atomicMin(reinterpret_cast<unsigned long long*>(&s.min_key), mk);
      __syncthreads();
      return unsq_key(s.min_key, Pc);
    }
    if (shift <= 32 && s.cnt <= kSelCompact) {  // block-uniform: the bin's keys (k >> shift == prefix) into sel_ck, once
      n = s.cnt;
      uint32_t inb = 0;
#pragma unroll
      for (int i = 0; i < kN; ++i) inb |= (sq[i] && (sq[i] >> shift) == prefix) ? (1u << i) : 0u;
      const int mine = __popc(inb);
      const int incl = device::warp::inclusive_sum(mine, lane);
      const int wtot = __shfl_sync(0xFFFFFFFFu, incl, 31);
      int base = 0;
      if (lane == 0 && wtot) base = atomicAdd(&sel_ck_n, wtot);
      base = __shfl_sync(0xFFFFFFFFu, base, 0) + incl - mine;
      const uint32_t lmask = shift >= 32 ? 0xFFFFFFFFu : ((1u << shift) - 1);
#pragma unroll
      for (int i = 0; i < kN; ++i) {
        if ((inb >> i) & 1u) sel_ck[base++] = static_cast<uint32_t>(sq[i]) & lmask;
      }
      __syncthreads();  // sel_ck complete before any thread walks it
      break;
    }
    width = min(shift, 8);
    shift -= width;
  }
  // rounds on the compacted bin: n keys, each the low s1 bits below the decided prefix hp
  const int s1 = shift;
  const uint64_t hp = prefix;
  uint32_t rp = 0;  // the bits decided below hp
  width = min(s1, 8);
  shift = s1 - width;
  for (b ^= 1;; b ^= 1) {
    int* h = s.hist[b];
    const uint32_t mask = (1u << width) - 1;
    for (int j = tid; j < n; j += blockDim.x) {
      const uint32_t k = sel_ck[j];
      if ((shift + width >= 32 ? 0u : k >> (shift + width)) == rp) atomicAdd(&h[(k >> shift) & mask], 1);
    }
    for (int i = tid; i < 256; i += blockDim.x) s.hist[b ^ 1][i] = 0;
    __syncthreads();
    if (warp == 0) {
      int c[8], tot = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        c[i] = h[255 - (lane * 8 + i)];
        tot += c[i];
      }
      int run = device::warp::inclusive_sum(tot, lane) - tot;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int excl = run;
        run += c[i];
        if (run >= rem && excl < rem) {
          s.digit = 255 - (lane * 8 + i);
          s.above = excl;
          s.cnt = c[i];
          s.min_key = ~uint64_t{0};
        }
      }
    }
    __syncthreads();
    rem -= s.above;
    rp = (rp << width) | static_cast<uint32_t>(s.digit);
    if (shift == 0) return unsq_key((hp << s1) | rp, Pc);
    if (s.cnt == rem) {
      uint64_t mk = ~uint64_t{0};
      for (int j = tid; j < n; j += blockDim.x) {
        const uint32_t k = sel_ck[j];
        if ((k >> shift) == rp) mk = k < mk ? static_cast<uint64_t>(k) : mk;
      }
      mk = device::warp::reduce_min(mk);
      if (lane == 0) atomicMin(reinterpret_cast<unsigned long long*>(&s.min_key), mk);
      __syncthreads();
      return unsq_key((hp << s1) | s.min_key, Pc);
    }
    width = min(shift, 8);
    shift -= width;
  }
}
#endif  // SGL_DCP_SEL_SQUEEZE >= 3
#if SGL_DCP_SEL_SQUEEZE == 11 || SGL_DCP_SEL_SQUEEZE == 12
// M4.4 (SGL_DCP_SEL_SQUEEZE 11 = SGLANG_K31_DCP_SEL_SQUEEZE 21 / 23; wattn 12-02, DESIGN_DSACRIT_1202 s12, probe kit/m46t module 11):
// M4.1's t* (the k-th largest squeezed key of the block, unsqueezed) from a smaller executed code path. One branch-free guard / max /
// min pass over cand[] (M4.1's guard); each key's offset d = q - lo goes to shared memory once as a 32-bit word d >> z, z = max(0,
// bitlen(hi - lo) - 31) (0xFFFFFFFF = no key), and every radix round walks that array in one rolled loop with predicated shared
// reductions (8-bit digits from the top, the served warp-0 scan, two barriers a round, the cnt == rem shortcut). Once the undecided
// low bits of d fit 31 and the threshold bin holds at most half of the entries with at least two rounds left (or the z > 0 row's
// low z bits are next), the bin's keys go from the registers to the front of the same array as their undecided low bits, and every
// later round walks only them. Exact: d is monotone in the squeezed key and keys are unique, so the same t* as M4.1. Rows with a key
// not of the squeezable form select on the plain keys with select_kth_adaptive (as M4.1). Block-local: shared memory and
// __syncthreads only. 12 = the M4.4 unit's planted bug (the compacted keys keep one undecided low bit too few), never served.
template <int kN, int kT>
SGL_DEVICE uint64_t select_kth_sq44(const uint64_t (&cand)[kN], int rem, PushSmem& s, int P) {
  static_assert(kN <= 32, "one bin bit a key");
  constexpr int kKeys = kN * kT;
  __shared__ uint32_t sel44_ks[kKeys];  // phase 0: entry i * kT + tid = thread tid's i-th key as d >> z; compacted: entries 0 .. n-1
  __shared__ int sel44_n;
  if (rem < 1) return 0;
  const int tid = threadIdx.x, warp = tid / 32;
  const uint32_t lane = device::get_lane_id();
  const bool pbad = P < 1 || P > 31;
  const int Pc = pbad ? 1 : P;
  const uint64_t pmask = (uint64_t{1} << Pc) - 1;
  const auto sqk = [&](uint64_t k) -> uint64_t { return ((k >> 48) << Pc) | (k & pmask); };
  uint64_t hi = 0, lo = ~uint64_t{0};
  bool bad = pbad;
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    const uint64_t k = cand[i];
    const uint64_t q = sqk(k);
    const bool nz = k != 0;
    const uint32_t h16 = static_cast<uint32_t>(k >> 48);
    const uint32_t mid = static_cast<uint32_t>(k >> 32) & 0xFFFFu;
    bad |= nz & ((mid != ((h16 >> 15) ? 0u : 0xFFFFu)) | ((static_cast<uint32_t>(k) >> Pc) != (0xFFFFFFFFu >> Pc)) | (q == 0));
    hi = (nz & (q > hi)) ? q : hi;
    lo = (nz & (q < lo)) ? q : lo;
  }
  hi = device::warp::reduce_max(hi);
  lo = device::warp::reduce_min(lo);
  bad = __any_sync(0xFFFFFFFFu, bad);
  if (tid == 0) {
    s.hi = 0;
    s.lo = ~uint64_t{0};
    s.sq_bad = 0;
    sel44_n = 0;
  }
  for (int i = tid; i < 256; i += kT) {
    s.hist[0][i] = 0;
    s.hist[1][i] = 0;
  }
  __syncthreads();
  if (lane == 0) {
    atomicMax(reinterpret_cast<unsigned long long*>(&s.hi), hi);
    atomicMin(reinterpret_cast<unsigned long long*>(&s.lo), lo);
    if (bad) atomicOr(&s.sq_bad, 1);
  }
  __syncthreads();
  if (s.sq_bad) {  // block-uniform; the barrier keeps select_kth_adaptive's re-init after every thread's read of s.sq_bad
    __syncthreads();
    return select_kth_adaptive(visit_keys(cand), rem, s);
  }
  const uint64_t hs = s.hi, ls = s.lo;
  if (hs == ls) {  // a single key (keys are unique), so rem == 1
    return unsq_key(hs, Pc);
  }
  const int dbits = 64 - __clzll(static_cast<long long>(hs - ls));  // 1 .. 47
  const int z = dbits > 31 ? dbits - 31 : 0;
#pragma unroll
  for (int i = 0; i < kN; ++i)
    sel44_ks[i * kT + tid] = cand[i] ? static_cast<uint32_t>((sqk(cand[i]) - ls) >> z) : 0xFFFFFFFFu;
  __syncthreads();
  uint64_t acc = 0;         // the decided high bits of d (zero at bit ab + top + 1 and below)
  int ab = z;               // bit 0 of an entry is bit ab of d
  int top = dbits - z - 1;  // every key entry of this phase is below 2^(top + 1) <= 2^31 (phase 0's empty entries: 0xFFFFFFFF)
  int n = kKeys;            // entries walked
  bool packed = false;      // entries 0 .. n-1 hold exactly the threshold bin's keys
  int b = 0;
  for (;;) {
    int width = min(top + 1, 8);
    int shift = top + 1 - width;
    uint32_t prefix = 0;
    for (;; b ^= 1) {
      int* h = s.hist[b];
      const uint32_t mask = (1u << width) - 1;
      const int sw = shift + width;  // <= 31
      const uint32_t hb = static_cast<uint32_t>(__cvta_generic_to_shared(h));
#pragma unroll 4
      for (int j = tid; j < n; j += kT) {
        const uint32_t k = sel44_ks[j];
        const uint32_t a = hb + (((k >> shift) & mask) << 2);
        asm volatile(
            "{\n\t.reg .pred p;\n\tsetp.eq.u32 p, %1, %2;\n\t@p red.shared.add.u32 [%0], 1;\n\t}" ::"r"(a), "r"(k >> sw), "r"(prefix));
      }
      for (int i = tid; i < 256; i += kT) s.hist[b ^ 1][i] = 0;  // its last reader finished before the previous round's last barrier
      __syncthreads();
      if (warp == 0) {
        int c[8], tot = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          c[i] = h[255 - (lane * 8 + i)];
          tot += c[i];
        }
        int run = device::warp::inclusive_sum(tot, lane) - tot;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int excl = run;
          run += c[i];
          if (run >= rem && excl < rem) {
            s.digit = 255 - (lane * 8 + i);
            s.above = excl;
            s.cnt = c[i];
            s.min_key = ~uint64_t{0};
          }
        }
      }
      __syncthreads();
      rem -= s.above;
      const int cnt = s.cnt;
      prefix = (prefix << width) | static_cast<uint32_t>(s.digit);
      const int r = shift + ab;                                       // the undecided low bits of d
      const uint64_t D = acc | (static_cast<uint64_t>(prefix) << r);  // the decided bits: a bin key has d >> r == D >> r
      if (r == 0) {
        return unsq_key(ls + D, Pc);
      }
      if (cnt == rem) {  // every key of the threshold bin is selected: t* is the bin's smallest key
        uint64_t mk = ~uint64_t{0};
        if (ab > 0) {  // the bin's full offsets, from the registers
          const uint64_t Dh = D >> r;
#pragma unroll
          for (int i = 0; i < kN; ++i) {
            const uint64_t d = sqk(cand[i]) - ls;
            if (cand[i] && (d >> r) == Dh) mk = d < mk ? d : mk;
          }
        } else {
          for (int j = tid; j < n; j += kT) {
            const uint32_t k = sel44_ks[j];
            if ((k >> shift) == prefix) mk = acc + k < mk ? acc + k : mk;
          }
        }
        mk = device::warp::reduce_min(mk);
        if (lane == 0) atomicMin(reinterpret_cast<unsigned long long*>(&s.min_key), mk);
        __syncthreads();
        return unsq_key(ls + s.min_key, Pc);
      }
      if (!packed && r <= 31 && (shift == 0 || (r > 8 && 2 * cnt <= kKeys))) {  // block-uniform: the bin to the array front, once
        const uint64_t Dh = D >> r;
#if SGL_DCP_SEL_SQUEEZE == 12
        const uint64_t lmask = (uint64_t{1} << (r - 1)) - 1;  // the planted bug: one undecided low bit too few
#else
        const uint64_t lmask = (uint64_t{1} << r) - 1;
#endif
        uint32_t inb = 0;
#pragma unroll
        for (int i = 0; i < kN; ++i) inb |= (cand[i] && ((sqk(cand[i]) - ls) >> r) == Dh) ? (1u << i) : 0u;
        const int mine = __popc(inb);
        const int incl = device::warp::inclusive_sum(mine, lane);
        const int wtot = __shfl_sync(0xFFFFFFFFu, incl, 31);
        int base = 0;
        if (lane == 0 && wtot) base = atomicAdd(&sel44_n, wtot);
        base = __shfl_sync(0xFFFFFFFFu, base, 0) + incl - mine;
#pragma unroll
        for (int i = 0; i < kN; ++i) {
          if ((inb >> i) & 1u) sel44_ks[base++] = static_cast<uint32_t>((sqk(cand[i]) - ls) & lmask);
        }
        __syncthreads();  // the compacted bin complete before any thread walks it (this round's walk ended two barriers ago)
        n = cnt;
        acc = D;
        ab = 0;
        top = r - 1;
        packed = true;
        b ^= 1;  // this round's buffer was b; b ^ 1 was zeroed in it
        break;
      }
      width = min(shift, 8);  // shift > 0 here: shift 0 with r > 0 means ab > 0 and not packed, which compacts above
      shift -= width;
    }
  }
}
#endif  // SGL_DCP_SEL_SQUEEZE == 11 || 12
#endif  // SGL_DCP_SEL_SQUEEZE

struct PushedParams {
  uint64_t* __restrict__ buffer;          // this rank's symmetric buffer
  const int64_t* __restrict__ peer_ptrs;  // [kNumRanks] symmetric buffer of each rank
  int64_t* __restrict__ counters;         // [max_rows] calls per row slot
  const dcp_logit_t* __restrict__ logits;       // [rows, logits_stride] this rank's scores, read on a fallback only
  int64_t logits_stride;
  const int32_t* __restrict__ local_lens;
  const int32_t* __restrict__ global_lens;
  const int32_t* __restrict__ page_table;
  int64_t page_table_stride;
  int32_t* __restrict__ out;          // [rows, kTopK] widened slots, -1 after
  int32_t* __restrict__ out_local;    // [rows, kTopK] local KV rows, -1 after
  int32_t* __restrict__ out_lengths;  // [rows]
  int32_t* __restrict__ fallback;     // [rows] 1 when the certificate failed
  unsigned long long* __restrict__ stats;  // [kNumStats] running totals
  int32_t rank;
  int32_t span;  // page_size * kNumRanks
  int32_t max_rows;
  int64_t* trace = nullptr;  // bench only (merge_pushed_wide_traced_kernel): [rows, 8] per CTA
  uint64_t* mc = nullptr;     // owner mode (merge_pushed_owner_kernel): the buffer's multicast address, for t*
  int32_t* queue = nullptr;   // owner queue (merge_pushed_owner_q_kernel): the call's next row ticket, 0 between calls
  int32_t rows = 0;           // owner queue: rows of the call (the persistent grid can be smaller)
};

// This rank failed the certificate: its keys >= t_lo, tagged into its full slot
// (kTopK entries, empty-padded) for every rank to poll after the stamp. t_lo, the
// k-th candidate key, is at most the global k-th key, so these hold every global
// top-k key of this rank, and the other ranks' candidates hold theirs (merge_kernel's
// argument). One pass writes them; on the rare row with more than kTopK of them the
// slot is rewritten with this rank's local top-k, selected among them (readers wait
// for the stamp, written after this returns). Returns whether it had to select.
template <int kNumRanks, int kTopK>
SGL_DEVICE bool
publish_local_topk(const PushedParams& p, int row, int64_t full_off, uint64_t tag, uint64_t t_lo, PushSmem& s) {
  constexpr int kThreads = 32 * kNumRanks;
  constexpr int kTile = 16;  // entries per thread per compaction round
  constexpr int kRound = kThreads * kTile;
  const int tid = threadIdx.x;
  const dcp_logit_t* const scores = p.logits + static_cast<int64_t>(row) * p.logits_stride;
  const int n = p.local_lens[row];
  const auto key_at = [&](int l) { return make_topk_key(__float_as_int(dcp_logit_f(scores[l])), l * kNumRanks + p.rank); };
  const auto load = [&](int l0, int32_t (&bits)[kTile]) {
#pragma unroll
    for (int j = 0; j < kTile; ++j) {
      const int l = l0 + j * kThreads + tid;
      bits[j] = l < n ? __float_as_int(dcp_logit_f(scores[l])) : 0;
    }
  };
  uint64_t* const dst = p.buffer + full_off;
  // this rank's keys >= t into dst in round order, the first kTopK of them; returns their count,
  // or stops once it passes kTopK when `probe`. The next round's loads are issued before this
  // round's compaction (latency bound in one CTA).
  const auto write_at_least = [&](uint64_t t, bool probe) {
    int written = 0;
    int32_t next[kTile];
    load(0, next);
    for (int l0 = 0; l0 < n; l0 += kRound) {
      int32_t bits[kTile];
#pragma unroll
      for (int j = 0; j < kTile; ++j)
        bits[j] = next[j];
      if (l0 + kRound < n) load(l0 + kRound, next);
      bool sel[kTile];
      int cnt = 0;
#pragma unroll
      for (int j = 0; j < kTile; ++j) {
        const int l = l0 + j * kThreads + tid;
        sel[j] = l < n && make_topk_key(bits[j], l * kNumRanks + p.rank) >= t;
        cnt += sel[j];
      }
      int total;
      int at = written + block_exclusive_sum<kNumRanks>(cnt, total, s);
#pragma unroll
      for (int j = 0; j < kTile; ++j) {
        if (sel[j]) {
          if (at < kTopK)
            device::ptx::store_relaxed_sys(dst + at, pack_entry(bits[j], (l0 + j * kThreads + tid) * kNumRanks + p.rank, tag));
          ++at;
        }
      }
      written += total;
      if (probe && written > kTopK) break;  // block-uniform: the select follows
    }
    return written;
  };
  int written = write_at_least(t_lo, true);
  const bool select = written > kTopK;
  if (select) {
    const auto visit = [&](auto f) {
      for (int l = tid; l < n; l += kThreads) {
        const uint64_t k = key_at(l);
        f(k >= t_lo ? k : uint64_t{0});
      }
    };
    written = write_at_least(select_kth_adaptive(visit, kTopK, s), false);
  }
  for (int e = written + tid; e < kTopK; e += kThreads)
    device::ptx::store_relaxed_sys(dst + e, pack_entry(0, -1, tag));
  return select;
}

template <int kNumRanks, int kTopK, int kCandK, bool kUsePDL>
__global__ void __launch_bounds__(32 * kNumRanks, kNumRanks == 8 ? 4 : 1)
    merge_pushed_kernel(const __grid_constant__ PushedParams p) {
  static_assert(kNumRanks == 4 || kNumRanks == 8 || kNumRanks == 16, "one warp per rank: 4, 8 or 16 ranks");
  constexpr int kThreads = 32 * kNumRanks;
  static_assert(kCandK % 32 == 0 && kTopK % kThreads == 0 && kCandK <= kTopK);
  constexpr int kPerThread = kTopK / kThreads;  // full-slot entries per thread
  constexpr int kPerLane = kCandK / 32;         // candidates per lane
  constexpr int64_t kSlot = static_cast<int64_t>(kNumRanks) * kCandK + kTopK + kPushExtra;
  __shared__ PushSmem s;

  const int row = blockIdx.x, tid = threadIdx.x, warp = tid / 32;
  const uint32_t lane = device::get_lane_id();
  // the candidate push of this call, and the previous call's counter update
  device::PDLWaitPrimary<kUsePDL>();
  const int64_t c = p.counters[row];
  const uint64_t tag = static_cast<uint64_t>(c % 255) + 1;
  const int64_t base = ((c & 1) * p.max_rows + row) * kSlot;
  const int64_t full_off = base + static_cast<int64_t>(kNumRanks) * kCandK;

  // ---- threshold over the kNumRanks x kCandK candidates ----
  uint64_t cand[kPerLane];
  poll_tagged<kPerLane>(p.buffer + base + warp * kCandK + lane, 32, tag, cand);
  int sent = 0;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    cand[i] = entry_key(cand[i]);
    sent += __popc(__ballot_sync(0xffffffff, cand[i] != 0));
  }
  if (lane == 0) s.sent[warp] = sent;
  __syncthreads();
  int n_cand = 0;
#pragma unroll
  for (int q = 0; q < kNumRanks; ++q)
    n_cand += s.sent[q];
  const int want = min(n_cand, kTopK);
  uint64_t t = select_kth_adaptive(visit_keys(cand), want, s);
  int kept = 0;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i)
    kept += __popc(__ballot_sync(0xffffffff, cand[i] != 0 && cand[i] >= t));
  if (lane == 0) s.kept[warp] = kept;
  __syncthreads();

  // ---- certificate and exact fallback ----
  const int L = p.global_lens[row];
  unsigned fail = 0;
#pragma unroll
  for (int q = 0; q < kNumRanks; ++q) {
    // kept == kTopK: rank q's candidates are the whole top-k and its unsent keys are below t*,
    // so with kCandK == kTopK the certificate never fails
    if (want > 0 && s.kept[q] == s.sent[q] && s.kept[q] < kTopK && local_len<kNumRanks, false>(L, q) > s.sent[q])
      fail |= 1u << q;
  }
  if (tid == 0) {
    p.fallback[row] = fail != 0;
    if (fail) atomicAdd(&p.stats[kStatFallback], 1ull);
    if (row == 0) atomicAdd(&p.stats[kStatRows], static_cast<unsigned long long>(gridDim.x));
  }
  // kCandK == kTopK never fails (above): no fallback code, and none of its registers
  constexpr bool kCanFail = kCandK < kTopK;
  const auto extra = [&](int q) {  // rank q's stamp after its full slot of this row slot
    return reinterpret_cast<const uint64_t*>(p.peer_ptrs[q]) + full_off + kTopK;
  };
  const uint64_t stamp = static_cast<uint64_t>(c) + 1;
  const bool failed = fail >> p.rank & 1;
  if (kCanFail && fail) {
    if (failed) {
      const bool selected = publish_local_topk<kNumRanks, kTopK>(p, row, full_off, tag, t, s);
      __syncthreads();
      if (tid == 0) {
        device::ptx::fence_release_sys();
        device::ptx::store_relaxed_sys(p.buffer + full_off + kTopK, stamp);
        atomicAdd(&p.stats[kStatPublished], 1ull);
        if (selected) atomicAdd(&p.stats[kStatSelected], 1ull);
      }
    }
    // every thread polls its entries of each failed rank's full slot once (after that rank's
    // stamp) and, for up to two failed ranks, keeps the keys in registers; with more, the
    // rounds below re-read them over NVLink (unchanged until this rank's call c + 1)
    const bool regs = __popc(fail) <= 2;
    const int q0 = __ffs(fail) - 1;
    uint64_t f0[kPerThread] = {}, f1[kPerThread] = {};
#pragma unroll 1
    for (int q = 0; q < kNumRanks; ++q) {
      if (fail >> q & 1) {
        if (tid == 0) {
          while (device::ptx::load_relaxed_sys(extra(q)) != stamp) {
          }
          fence_acquire_sys();
        }
        __syncthreads();
        uint64_t tmp[kPerThread];
        poll_tagged<kPerThread>(reinterpret_cast<const uint64_t*>(p.peer_ptrs[q]) + full_off + tid, kThreads, tag, tmp);
        if (regs) {
#pragma unroll
          for (int j = 0; j < kPerThread; ++j) {
            if (q == q0) f0[j] = entry_key(tmp[j]);
            else f1[j] = entry_key(tmp[j]);
          }
        }
      }
    }
    const bool drop = fail >> warp & 1;
    const auto visit = [&](auto f) {
#pragma unroll
      for (int i = 0; i < kPerLane; ++i)
        f(drop ? uint64_t{0} : cand[i]);
      if (regs) {
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
          f(f0[j]);
          f(f1[j]);
        }
        return;
      }
#pragma unroll 1
      for (int q = 0; q < kNumRanks; ++q) {
        if (fail >> q & 1) {
          const auto* src = reinterpret_cast<const uint64_t*>(p.peer_ptrs[q]) + full_off + tid;
#pragma unroll
          for (int j = 0; j < kPerThread; ++j)
            f(entry_key(device::ptx::load_relaxed_sys(src + j * kThreads)));
        }
      }
    };
    int mine = 0, n_union;
    visit([&](uint64_t k) { mine += k != 0; });
    block_exclusive_sum<kNumRanks>(mine, n_union, s);
    t = select_kth_adaptive(visit, min(n_union, kTopK), s);
  }

  // ---- this rank's keys >= t*, compacted ----
  int32_t* const out = p.out + static_cast<int64_t>(row) * kTopK;
  int32_t* const out_local = p.out_local + static_cast<int64_t>(row) * kTopK;
  const auto to_slot = [&](uint64_t k) {
    const int pos = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(k));
    return p.page_table[row * p.page_table_stride + pos / p.span] * p.span + pos % p.span;
  };
  const auto emit = [&](int e, uint64_t k) {
    const int slot = to_slot(k);
    out[e] = slot;
    out_local[e] = slot / kNumRanks;
  };
  int n;
  if (kCanFail && failed) {
    // its keys >= t* are in its local top-k, in its own full slot
    const uint64_t* const src = p.buffer + full_off + tid;
    bool sel[kPerThread];
    uint64_t k[kPerThread];
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
      k[j] = entry_key(device::ptx::load_relaxed_sys(src + j * kThreads));
      sel[j] = t != 0 && k[j] != 0 && k[j] >= t;
    }
    int mine = 0;
#pragma unroll
    for (int j = 0; j < kPerThread; ++j)
      mine += sel[j];
    int at = block_exclusive_sum<kNumRanks>(mine, n, s);
#pragma unroll
    for (int j = 0; j < kPerThread; ++j)
      if (sel[j]) emit(at++, k[j]);
  } else {
    // its keys >= t* are among its candidates, held by warp `rank`
    if (warp == p.rank) {
      int at = 0;
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        const bool sel = t != 0 && cand[i] != 0 && cand[i] >= t;
        const unsigned m = __ballot_sync(0xffffffff, sel);
        if (sel) emit(at + __popc(m & ((1u << lane) - 1)), cand[i]);
        at += __popc(m);
      }
      if (lane == 0) s.n_out = at;
    }
    __syncthreads();
    n = s.n_out;
  }
  for (int e = n + tid; e < kTopK; e += kThreads) {
    out[e] = -1;
    out_local[e] = -1;
  }
  if (tid == 0) p.out_lengths[row] = n;
  __syncthreads();
  if (tid == 0) p.counters[row] = c + 1;
}


// merge_pushed_kernel for kCandK == kTopK (every rank pushes its whole local top-k, so the
// certificate never fails) with kWarpsPerRank warps per rank instead of one: rank q's
// candidate j sits in thread j % (32 * kWarpsPerRank) of group q, so each thread holds
// kTopK / (32 * kWarpsPerRank) keys and the select's rounds have that many more warps in
// flight. Same buffer protocol, same t*, and this rank's keys >= t* in candidate order, so
// out / out_local / out_lengths equal merge_pushed_kernel's.
#ifndef SGL_DCP_MERGE_WATCHDOG  // 1 (env SGLANG_DCP_MERGE_WATCHDOG, debug builds): owner-mode spins trap after ~1 s
#define SGL_DCP_MERGE_WATCHDOG 0
#endif

// Owner mode: the owner of a row publishes its t* to every rank as one tagged 64-bit word in the row slot's
// kPushExtra entry 1 (entry 0 is the fallback stamp, unused when cand_k == topk). A key's low 32 bits are ~position
// with a 24-bit position, so bits 24-31 are always 0xFF and bits 0-23 never 0: the tag takes bits 24-31, and t* = 0
// (a row without keys) is bits 0-23 == 0. A reader that sees the tag sees the key, as with the candidate entries.
constexpr int kTStarEntry = 1;

SGL_DEVICE uint64_t pack_tstar(uint64_t key, uint64_t tag) {
  return (key & ~uint64_t{0xFF000000}) | (tag << 24);
}

SGL_DEVICE uint64_t unpack_tstar(uint64_t v) {
  return (v & 0xFFFFFF) == 0 ? 0 : (v | uint64_t{0xFF000000});
}

/// SGL_DCP_MERGE_WATCHDOG: trap once a spin has lasted ~1 s, naming what it waited for.
SGL_DEVICE void spin_watchdog(uint64_t& t0, uint32_t& n, int rank, int row, int64_t c, const char* what) {
  if constexpr (SGL_DCP_MERGE_WATCHDOG) {
    if (++n % 1024 != 0) return;
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (t0 == 0) t0 = now;
    if (now - t0 > 1000000000ull) {
      printf("DCP owner merge watchdog: rank %d row %d call %lld parity %lld waited >1 s for %s\n", rank, row,
             static_cast<long long>(c), static_cast<long long>(c & 1), what);
      __trap();
    }
  } else {
    static_cast<void>(t0), static_cast<void>(n), static_cast<void>(rank), static_cast<void>(row),
        static_cast<void>(c), static_cast<void>(what);
  }
}

/// poll_tagged, with the debug watchdog.
template <int kPer>
SGL_DEVICE void poll_tagged_wd(const uint64_t* src, int step, uint64_t tag, uint64_t (&v)[kPer], int rank, int row, int64_t c) {
  static_assert(kPer >= 1 && kPer <= 64);
  uint64_t pending = kPer == 64 ? ~uint64_t{0} : (uint64_t{1} << kPer) - 1;
  uint64_t t0 = 0;
  uint32_t n = 0;
  while (pending) {
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if (pending >> j & 1) v[j] = device::ptx::load_relaxed_sys(src + j * step);
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if ((v[j] & 255) == tag) pending &= ~(uint64_t{1} << j);
    if (pending) spin_watchdog(t0, n, rank, row, c, "candidates");
  }
}

/// Owner merge v2: the same wait without backoff (one thread a block; each try is a full .sys load round trip).
SGL_DEVICE uint64_t poll_tstar_tight(const uint64_t* slot, uint64_t tag, int rank, int row, int64_t c) {
  uint64_t t0 = 0, v;
  uint32_t n = 0;
  while (((v = device::ptx::load_relaxed_sys(slot)) >> 24 & 255) != tag) spin_watchdog(t0, n, rank, row, c, "t*");
  return unpack_tstar(v);
}

/// A non-owner's wait for the row's t*, with backoff (the owner CTAs may share its SM).
SGL_DEVICE uint64_t poll_tstar(const uint64_t* slot, uint64_t tag, int rank, int row, int64_t c) {
  uint64_t t0 = 0, v;
  uint32_t n = 0, ns = 32;
  while (((v = device::ptx::load_relaxed_sys(slot)) >> 24 & 255) != tag) {
    __nanosleep(ns);
    ns = ns < 256 ? ns * 2 : ns;
    spin_watchdog(t0, n, rank, row, c, "t*");
  }
  return unpack_tstar(v);
}

/// kTrace (bench only, merge_pushed_wide_traced_kernel): thread 0 writes p.trace[row] = {start, PDL wait done, every
/// rank's candidates in, t* known, end, row} (globaltimer).
/// kOwner (merge_pushed_owner_kernel): blocks [0, rows this rank owns) run its rows r % kNumRanks == rank: they poll
/// the four candidate blocks, select t* and publish it; the other blocks wait for their row's t* and write this rank's
/// keys >= t* from its own block. Owners never wait on a non-owner. kSkipNonOwner (bench only): non-owner blocks only
/// advance the row counter, to time the owners without them.
/// kV2 (owner merge v2, word SGLANG_DCP4_PUSH_OWNER_MERGE_V2): this rank's page-table slots are gathered into shared
/// memory off the t* critical path (a non-owner block before its t* wait, an owner block right after its t* publish), and
/// the non-owner t* wait polls without backoff. Same wire protocol, same outputs. kMut (bench only, unit-test mutants
/// of the gather): 1 = slots skip the page table, 2 = shared slots written transposed.
/// kV4 (owner merge v4, with kV2; word SGLANG_DCP4_PUSH_OWNER_MERGE_V4): in an owner block the own threads store their
/// candidates' positions in slot_s before the select, and after the t* publish all of the block's threads turn them into
/// slots (one round of kTopK / block-size page-table loads a thread). The non-owner blocks gather as v2. kMut with kV4
/// (the owner gather only): 1 = slots skip the page table, 2 = positions stored transposed.
/// kQueue (owner queue, merge_pushed_owner_q_kernel): ticket `qt`, drawn by the caller after its PDL wait, stands for the
/// block index, and the call has p.rows rows; the caller loops over tickets.
template <int kNumRanks, int kTopK, int kWarpsPerRank, bool kUsePDL, bool kTrace, bool kOwner = false, bool kSkipNonOwner = false,
          bool kV2 = false, int kMut = 0, bool kV4 = false, bool kQueue = false>
SGL_DEVICE void merge_pushed_wide_body(const PushedParams& p, const int qt = 0) {
  constexpr int kRankThreads = 32 * kWarpsPerRank;
  constexpr int kPer = kTopK / kRankThreads;
  constexpr int kWords = kTopK / 32;
  static_assert(kTopK % kRankThreads == 0 && kPer >= 1 && kPer <= 64);
  constexpr int64_t kSlot = static_cast<int64_t>(kNumRanks) * kTopK + kTopK + kPushExtra;
  __shared__ PushSmem s;
  __shared__ uint32_t sel_bits[kWords];
  __shared__ int sel_before[kWords];
  __shared__ int n_cand_smem, n_sel_smem;
  __shared__ int32_t slot_s[kV2 ? kTopK : 1];  // kV2: entry i * kRankThreads + t is thread t's i-th own candidate's slot

  const int tid = threadIdx.x;
  const int n_rows = kQueue ? p.rows : static_cast<int>(gridDim.x);
  const int b = kQueue ? qt : static_cast<int>(blockIdx.x);
  const int n_own = kOwner && n_rows > p.rank ? (n_rows - p.rank + kNumRanks - 1) / kNumRanks : 0;
  const bool owner = !kOwner || b < n_own;
  const int row = [&] {
    if constexpr (!kOwner) return b;
    if (b < n_own) return p.rank + b * kNumRanks;
    const int j = b - n_own, g = j / (kNumRanks - 1), k = j % (kNumRanks - 1);  // the j-th row another rank owns
    return g * kNumRanks + (k < p.rank ? k : k + 1);
  }();
  const int q = tid / kRankThreads, t = tid % kRankThreads;
  const uint32_t lane = device::get_lane_id();
  const auto stamp = [&](int k) {  // straight to global: no register held across the kernel
    if constexpr (kTrace) {
      if (tid == 0) {
        uint64_t now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        p.trace[row * 8 + k] = static_cast<int64_t>(now);
        if (k == 2 || k == 3) p.trace[row * 8 + 4 + k] = static_cast<int64_t>(clock64());  // wattn ost0 (bench only): SM cycles
      }
    }
  };
  stamp(0);
  if (tid == 0) n_cand_smem = 0;
  if constexpr (!kQueue) device::PDLWaitPrimary<kUsePDL>();
  stamp(1);
  const int64_t c = p.counters[row];
  const uint64_t tag = static_cast<uint64_t>(c % 255) + 1;
  const int64_t base = ((c & 1) * p.max_rows + row) * kSlot;

  if constexpr (kSkipNonOwner) {
    if (!owner) {
      if (tid == 0) p.counters[row] = c + 1;
      return;
    }
  }
  uint64_t cand[kPer];
  uint64_t ts;
  // kV2: the page-table slot of each of this thread's own-rank candidates into slot_s, loads issued kChunk at a time (each
  // thread later reads back only its own entries, so no barrier is needed for slot_s).
  constexpr int kMutV2 = kV4 ? 0 : kMut;
  const auto gather = [&]() {
    constexpr int kChunk = kPer < 8 ? kPer : 8;
#pragma unroll
    for (int i0 = 0; i0 < kPer; i0 += kChunk) {
      int32_t v[kChunk];
#pragma unroll
      for (int j = 0; j < kChunk; ++j) {
        const int i = i0 + j;
        v[j] = 0;
        if (i < kPer && cand[i] != 0) {
          const int pos = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(cand[i]));
          if constexpr (kMutV2 == 1) {
            v[j] = pos;
          } else {
            v[j] = p.page_table[row * p.page_table_stride + pos / p.span] * p.span + pos % p.span;
          }
        }
      }
#pragma unroll
      for (int j = 0; j < kChunk; ++j) {
        const int i = i0 + j;
        if (i < kPer) slot_s[kMutV2 == 2 ? t * kPer + i : i * kRankThreads + t] = v[j];
      }
    }
  };
  // kV4, owner blocks. put_positions (own threads, before the select): entry i * kRankThreads + t = thread t's i-th
  // candidate's position, -1 if none (plain shared stores; the __syncthreads before the select orders them before every
  // read below). gather_block (every thread, after the t* publish): entries j * kBlock + tid become slots in place, all
  // kEach loads in one round; the __syncthreads after the ballot orders these stores before the own threads read their
  // entries at the output. kQueue reuses slot_s for the block's next row only after the body's last __syncthreads.
  const auto put_positions = [&]() {
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      slot_s[kMut == 2 ? t * kPer + i : i * kRankThreads + t] =
          cand[i] != 0 ? static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(cand[i])) : -1;
    }
  };
  const auto gather_block = [&]() {
    constexpr int kBlock = kNumRanks * kRankThreads;
    constexpr int kEach = kTopK / kBlock;
    static_assert(kTopK % kBlock == 0 && kEach >= 1 && kEach <= 16);
    int pos[kEach];
    int32_t v[kEach];
#pragma unroll
    for (int j = 0; j < kEach; ++j) {
      pos[j] = slot_s[j * kBlock + tid];
      v[j] = 0;
      if (pos[j] >= 0) {
        if constexpr (kMut == 1) {
          v[j] = pos[j] / p.span;
        } else {
          v[j] = p.page_table[row * p.page_table_stride + pos[j] / p.span];
        }
      }
    }
#pragma unroll
    for (int j = 0; j < kEach; ++j) {
      if (pos[j] >= 0) slot_s[j * kBlock + tid] = v[j] * p.span + pos[j] % p.span;
    }
  };
  if (owner) {
    if constexpr (kOwner) {
      poll_tagged_wd<kPer>(p.buffer + base + q * kTopK + t, kRankThreads, tag, cand, p.rank, row, c);
    } else {
      poll_tagged<kPer>(p.buffer + base + q * kTopK + t, kRankThreads, tag, cand);
    }
    int mine = 0;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      cand[i] = entry_key(cand[i]);
      mine += cand[i] != 0;
    }
    if constexpr (kV4) {
      if (q == p.rank) put_positions();  // before the select's barriers
    }
    mine = device::warp::reduce_sum(mine);
    __syncthreads();  // n_cand_smem zeroed
    stamp(2);
    if (lane == 0) atomicAdd(&n_cand_smem, mine);
    __syncthreads();
    const int want = min(n_cand_smem, kTopK);
#if SGL_DCP_SEL_SQUEEZE
    {  // M4m: squeezed keys, P = bit length of (global length - 1); 0 (length <= 1) selects on the plain keys
      const int glen = p.global_lens[row];
#if SGL_DCP_SEL_SQUEEZE >= 11
      ts = select_kth_sq44<kPer, kNumRanks * kRankThreads>(cand, want, s, glen > 1 ? 32 - __clz(glen - 1) : 0);  // M4.4
#elif SGL_DCP_SEL_SQUEEZE >= 3
      ts = select_kth_sq41(cand, want, s, glen > 1 ? 32 - __clz(glen - 1) : 0);
#else
      ts = select_kth_adaptive_sq(visit_keys(cand), want, s, glen > 1 ? 32 - __clz(glen - 1) : 0);
#endif
    }
#else
    ts = select_kth_adaptive(visit_keys(cand), want, s);
#endif
    stamp(3);
    if constexpr (kOwner) {  // t* to every rank's slot of this row
      if (tid == 0) {
        asm volatile("multimem.st.relaxed.sys.global.b64 [%0], %1;" ::"l"(p.mc + base + kNumRanks * kTopK + kTopK + kTStarEntry),
                     "l"(pack_tstar(ts, tag))
                     : "memory");
      }
    }
    if constexpr (kV4) {
      gather_block();  // after the publish, every thread of the block, one round of loads
    } else if constexpr (kV2) {
      if (q == p.rank) gather();  // after the publish: off the non-owners' path
    }
  } else {  // kOwner, another rank's row: this rank's own block (its top-k wrote it before the PDL wait), then t*
    if (q == p.rank) {
      poll_tagged_wd<kPer>(p.buffer + base + q * kTopK + t, kRankThreads, tag, cand, p.rank, row, c);
#pragma unroll
      for (int i = 0; i < kPer; ++i) cand[i] = entry_key(cand[i]);
      if constexpr (kV2) gather();  // before the t* wait
    }
    stamp(2);
    __shared__ uint64_t ts_smem;
    if (tid == 0) {
      if constexpr (kV2) {
        ts_smem = poll_tstar_tight(p.buffer + base + kNumRanks * kTopK + kTopK + kTStarEntry, tag, p.rank, row, c);
      } else {
        ts_smem = poll_tstar(p.buffer + base + kNumRanks * kTopK + kTopK + kTStarEntry, tag, p.rank, row, c);
      }
    }
    __syncthreads();
    ts = ts_smem;
    stamp(3);
  }
  if (tid == 0) {
    p.fallback[row] = 0;
    if (row == 0) atomicAdd(&p.stats[kStatRows], static_cast<unsigned long long>(n_rows));
  }

  // ---- this rank's keys >= t*, in candidate order: word w of the bitmap is warp w % kWarpsPerRank's ballot at i = w / kWarpsPerRank ----
  const bool own = q == p.rank;
  uint32_t m[kPer];
  if (own) {
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      m[i] = __ballot_sync(0xffffffff, ts != 0 && cand[i] != 0 && cand[i] >= ts);
      if (lane == 0) sel_bits[i * kWarpsPerRank + t / 32] = m[i];
    }
  }
  __syncthreads();
  if (tid < 32) {
    int cnt[(kWords + 31) / 32], tot = 0;
#pragma unroll
    for (int j = 0; j < (kWords + 31) / 32; ++j) {
      const int w = lane * ((kWords + 31) / 32) + j;
      cnt[j] = w < kWords ? __popc(sel_bits[w]) : 0;
      tot += cnt[j];
    }
    int run = device::warp::inclusive_sum(tot, lane) - tot;
#pragma unroll
    for (int j = 0; j < (kWords + 31) / 32; ++j) {
      const int w = lane * ((kWords + 31) / 32) + j;
      if (w < kWords) sel_before[w] = run;
      run += cnt[j];
    }
    if (lane == 31) n_sel_smem = run;
  }
  __syncthreads();
  int32_t* const out = p.out + static_cast<int64_t>(row) * kTopK;
  int32_t* const out_local = p.out_local + static_cast<int64_t>(row) * kTopK;
  if (own) {
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      if (m[i] >> lane & 1) {
        const int e = sel_before[i * kWarpsPerRank + t / 32] + __popc(m[i] & ((1u << lane) - 1));
        int slot;
        if constexpr (kV2) {
          slot = slot_s[i * kRankThreads + t];
        } else {
          const int pos = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(cand[i]));
          slot = p.page_table[row * p.page_table_stride + pos / p.span] * p.span + pos % p.span;
        }
        out[e] = slot;
        out_local[e] = slot / kNumRanks;
      }
    }
  }
  const int n = n_sel_smem;
  for (int e = n + tid; e < kTopK; e += kNumRanks * kRankThreads) {
    out[e] = -1;
    out_local[e] = -1;
  }
  if (tid == 0) p.out_lengths[row] = n;
  __syncthreads();
  if (tid == 0) p.counters[row] = c + 1;
  if constexpr (kTrace) {
    stamp(4);
    if (tid == 0) {  // wattn ost0 (bench only): row | SM id << 32
      uint32_t smid;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
      p.trace[row * 8 + 5] = static_cast<int64_t>(row) | (static_cast<int64_t>(smid) << 32);
    }
  }
}

// M4.5 (wattn WATTNR170.13, 12-02; DESIGN_DSACRIT_1202 s18, probe m49h): a squeeze build (SGL_DCP_SEL_SQUEEZE != 0) holds the
// production wide kernel to 2 CTAs an SM below 1024 threads, the bound the traced / owner kernels already carry. Without it the 4-warp
// build for word 23 takes 128 registers (1 CTA an SM). Squeeze 0 (the served build) keeps the original declaration text.
template <int kNumRanks, int kTopK, int kWarpsPerRank, bool kUsePDL>
#if SGL_DCP_SEL_SQUEEZE
__global__ void __launch_bounds__(32 * kNumRanks * kWarpsPerRank, (32 * kNumRanks * kWarpsPerRank >= 1024 ? 1 : 2))
#else
__global__ void __launch_bounds__(32 * kNumRanks * kWarpsPerRank)
#endif
    merge_pushed_wide_kernel(const __grid_constant__ PushedParams p) {
  merge_pushed_wide_body<kNumRanks, kTopK, kWarpsPerRank, kUsePDL, false>(p);
}

/// Bench only: the body with its stamps, held to the production kernel's 2 CTAs per SM (64 registers).
template <int kNumRanks, int kTopK, int kWarpsPerRank, bool kUsePDL>
__global__ void __launch_bounds__(32 * kNumRanks * kWarpsPerRank, (32 * kNumRanks * kWarpsPerRank >= 1024 ? 1 : 2))
    merge_pushed_wide_traced_kernel(const __grid_constant__ PushedParams p) {
  merge_pushed_wide_body<kNumRanks, kTopK, kWarpsPerRank, kUsePDL, true>(p);
}

/// Owner mode (merge_pushed_wide_body kOwner): the push went only to each row's owner.
template <int kNumRanks, int kTopK, int kWarpsPerRank, bool kUsePDL>
__global__ void __launch_bounds__(32 * kNumRanks * kWarpsPerRank, (32 * kNumRanks * kWarpsPerRank >= 1024 ? 1 : 2))
    merge_pushed_owner_kernel(const __grid_constant__ PushedParams p) {
  merge_pushed_wide_body<kNumRanks, kTopK, kWarpsPerRank, kUsePDL, false, true>(p);
}

/// Bench only: owner mode with stamps; kSkipNonOwner times the owners without the non-owner blocks.
template <int kNumRanks, int kTopK, int kWarpsPerRank, bool kUsePDL, bool kSkipNonOwner>
__global__ void __launch_bounds__(32 * kNumRanks * kWarpsPerRank, (32 * kNumRanks * kWarpsPerRank >= 1024 ? 1 : 2))
    merge_pushed_owner_traced_kernel(const __grid_constant__ PushedParams p) {
  merge_pushed_wide_body<kNumRanks, kTopK, kWarpsPerRank, kUsePDL, true, true, kSkipNonOwner>(p);
}

/// Owner merge v2 (merge_pushed_wide_body kV2; word SGLANG_DCP4_PUSH_OWNER_MERGE_V2). kMut != 0: bench-only unit-test mutants.
template <int kNumRanks, int kTopK, int kWarpsPerRank, bool kUsePDL, int kMut>
__global__ void __launch_bounds__(32 * kNumRanks * kWarpsPerRank, (32 * kNumRanks * kWarpsPerRank >= 1024 ? 1 : 2))
    merge_pushed_owner2_kernel(const __grid_constant__ PushedParams p) {
  merge_pushed_wide_body<kNumRanks, kTopK, kWarpsPerRank, kUsePDL, false, true, false, true, kMut>(p);
}

/// Bench only: owner merge v2 with stamps.
template <int kNumRanks, int kTopK, int kWarpsPerRank, bool kUsePDL, bool kSkipNonOwner>
__global__ void __launch_bounds__(32 * kNumRanks * kWarpsPerRank, (32 * kNumRanks * kWarpsPerRank >= 1024 ? 1 : 2))
    merge_pushed_owner2_traced_kernel(const __grid_constant__ PushedParams p) {
  merge_pushed_wide_body<kNumRanks, kTopK, kWarpsPerRank, kUsePDL, true, true, kSkipNonOwner, true>(p);
}

/// Owner merge v4 (merge_pushed_wide_body kV2 + kV4; word SGLANG_DCP4_PUSH_OWNER_MERGE_V4 on top of V2). kMut != 0: bench-only
/// unit-test mutants of the v4 owner gather.
template <int kNumRanks, int kTopK, int kWarpsPerRank, bool kUsePDL, int kMut>
__global__ void __launch_bounds__(32 * kNumRanks * kWarpsPerRank, (32 * kNumRanks * kWarpsPerRank >= 1024 ? 1 : 2))
    merge_pushed_owner4_kernel(const __grid_constant__ PushedParams p) {
  merge_pushed_wide_body<kNumRanks, kTopK, kWarpsPerRank, kUsePDL, false, true, false, true, kMut, true>(p);
}

/// Bench only: owner merge v4 with stamps.
template <int kNumRanks, int kTopK, int kWarpsPerRank, bool kUsePDL, bool kSkipNonOwner>
__global__ void __launch_bounds__(32 * kNumRanks * kWarpsPerRank, (32 * kNumRanks * kWarpsPerRank >= 1024 ? 1 : 2))
    merge_pushed_owner4_traced_kernel(const __grid_constant__ PushedParams p) {
  merge_pushed_wide_body<kNumRanks, kTopK, kWarpsPerRank, kUsePDL, true, true, kSkipNonOwner, true, 0, true>(p);
}

/// Owner queue (word SGLANG_K31_DCP_OWNER_QUEUE): the owner merge (kV2 / kV4 as the words) on a persistent grid whose
/// blocks draw row tickets from p.queue after the PDL wait, every rank's own rows first (merge_pushed_wide_body's map).
/// A non-owner row is drawn only after this rank's owner rows are all held by running blocks, and an owner never waits
/// on a non-owner, so every t* is published and no wait can last, at any row count and any residency (no slot bound).
/// The block that draws the grid's last ticket (one past the rows per block) re-arms p.queue for the next call.
template <int kNumRanks, int kTopK, int kWarpsPerRank, bool kUsePDL, bool kV2, bool kV4>
__global__ void __launch_bounds__(32 * kNumRanks * kWarpsPerRank, (32 * kNumRanks * kWarpsPerRank >= 1024 ? 1 : 2))
    merge_pushed_owner_q_kernel(const __grid_constant__ PushedParams p) {
  __shared__ int ticket_s;
  device::PDLWaitPrimary<kUsePDL>();
  for (;;) {
    if (threadIdx.x == 0) {
      const int t = atomicAdd(p.queue, 1);
      if (t == p.rows + static_cast<int>(gridDim.x) - 1) atomicExch(p.queue, 0);
      ticket_s = t;
    }
    __syncthreads();
    const int t = ticket_s;  // rewritten only after the body's last __syncthreads
    if (t >= p.rows) return;
    merge_pushed_wide_body<kNumRanks, kTopK, kWarpsPerRank, kUsePDL, false, true, false, kV2, 0, kV4, true>(p, t);
  }
}

}  // namespace dcp_topk_merge

template <int64_t kNumRanks, int64_t kTopK, int64_t kCandK, int64_t kSplit, int64_t kStaged = 0, int64_t kMinBlocks = 1>
struct DcpTopKMergeKernel {
  static constexpr auto kernel =
      dcp_topk_merge::merge_kernel<kNumRanks, kTopK, kCandK, kSplit != 0, kStaged != 0, static_cast<int>(kMinBlocks)>;

  /**
   * \brief Merges one batch of decode rows; every rank of the group calls it
   * with the same rows in the same order. See dcp_topk_merge.py for the
   * tensor contract.
   */
  static void
  run(tvm::ffi::TensorView candidates,
      tvm::ffi::TensorView buffer,
      int64_t mc_buffer,
      tvm::ffi::TensorView peer_ptrs,
      tvm::ffi::TensorView counters,
      tvm::ffi::TensorView global_lens,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView out_slots,
      tvm::ffi::TensorView out_fallback,
      tvm::ffi::TensorView union_scratch,
      tvm::ffi::TensorView stats,
      int64_t rank,
      int64_t span) {
    using namespace host;

    auto R = SymbolicSize{"rows"};
    auto M = SymbolicSize{"max_rows"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({R, kTopK, 2}).with_dtype<int32_t>().with_device(device_).verify(candidates);
    TensorMatcher({-1}).with_dtype<int64_t>().with_device(device_).verify(buffer);
    TensorMatcher({kNumRanks}).with_dtype<int64_t>().with_device(device_).verify(peer_ptrs);
    TensorMatcher({M}).with_dtype<int64_t>().with_device(device_).verify(counters);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(global_lens);
    TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(page_table);
    TensorMatcher({R, kTopK}).with_dtype<int32_t>().with_device(device_).verify(out_slots);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(out_fallback);
    TensorMatcher({M, kNumRanks * kTopK}).with_dtype<int64_t>().with_device(device_).verify(union_scratch);
    TensorMatcher({static_cast<int64_t>(dcp_topk_merge::kNumStats)}).with_dtype<int64_t>().with_device(device_).verify(stats);

    const auto rows = static_cast<int32_t>(R.unwrap());
    const auto max_rows = static_cast<int32_t>(M.unwrap());
    RuntimeCheck(rows <= max_rows, "dcp_topk_merge: rows ", rows, " > max_rows ", max_rows);
    RuntimeCheck(
        page_table.size(0) >= rows, "dcp_topk_merge: page_table has ", page_table.size(0), " rows < rows ", rows);
    const int64_t need = 2LL * max_rows * (kNumRanks * kCandK + kTopK);
    RuntimeCheck(buffer.size(0) >= need, "dcp_topk_merge: buffer numel ", buffer.size(0), " < ", need);
    // an entry carries the position in 24 bits, all ones meaning empty
    const int64_t max_pos = page_table.size(1) * span;
    RuntimeCheck(max_pos <= dcp_topk_merge::kEmptyPos, "dcp_topk_merge: positions up to ", max_pos, " exceed 24 bits");
    if (rows == 0) return;

    const auto params = dcp_topk_merge::Params{
        .candidates = static_cast<const int2*>(candidates.data_ptr()),
        .buffer = static_cast<uint64_t*>(buffer.data_ptr()),
        .mc_buffer = reinterpret_cast<uint64_t*>(mc_buffer),
        .peer_ptrs = static_cast<const int64_t*>(peer_ptrs.data_ptr()),
        .counters = static_cast<int64_t*>(counters.data_ptr()),
        .global_lens = static_cast<const int32_t*>(global_lens.data_ptr()),
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .page_table_stride = page_table.stride(0),
        .out = static_cast<int32_t*>(out_slots.data_ptr()),
        .fallback = static_cast<int32_t*>(out_fallback.data_ptr()),
        .union_scratch = static_cast<uint64_t*>(union_scratch.data_ptr()),
        .stats = static_cast<unsigned long long*>(stats.data_ptr()),
        .rank = static_cast<int32_t>(rank),
        .span = static_cast<int32_t>(span),
        .max_rows = max_rows,
    };
    LaunchKernel(rows, static_cast<int>(32 * kNumRanks), device_.unwrap())(kernel, params);
  }
};

template <int64_t kNumRanks, int64_t kTopK, int64_t kCandK, bool kUsePDL>
struct DcpTopKMergePushedKernel {
  static constexpr auto kernel = dcp_topk_merge::merge_pushed_kernel<kNumRanks, kTopK, kCandK, kUsePDL>;

  /**
   * \brief Merges one batch of decode rows whose candidates the local top-k
   * pushed (transform_candidates_dcp_push); every rank of the group calls it
   * with the same rows in the same order. See dcp_topk_merge.py.
   */
  static void
  run(tvm::ffi::TensorView logits,
      tvm::ffi::TensorView local_lens,
      tvm::ffi::TensorView buffer,
      tvm::ffi::TensorView peer_ptrs,
      tvm::ffi::TensorView counters,
      tvm::ffi::TensorView global_lens,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView out_slots,
      tvm::ffi::TensorView out_local,
      tvm::ffi::TensorView out_lengths,
      tvm::ffi::TensorView out_fallback,
      tvm::ffi::TensorView stats,
      int64_t rank,
      int64_t span) {
    using namespace host;

    auto R = SymbolicSize{"rows"};
    auto M = SymbolicSize{"max_rows"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({R, -1}).with_strides({-1, 1}).with_dtype<::sglang::dcp_topk_merge::dcp_logit_t>().with_device(device_).verify(logits);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(local_lens);
    TensorMatcher({-1}).with_dtype<int64_t>().with_device(device_).verify(buffer);
    TensorMatcher({kNumRanks}).with_dtype<int64_t>().with_device(device_).verify(peer_ptrs);
    TensorMatcher({M}).with_dtype<int64_t>().with_device(device_).verify(counters);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(global_lens);
    TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(page_table);
    TensorMatcher({R, kTopK}).with_strides({kTopK, 1}).with_dtype<int32_t>().with_device(device_).verify(out_slots);
    TensorMatcher({R, kTopK}).with_strides({kTopK, 1}).with_dtype<int32_t>().with_device(device_).verify(out_local);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(out_lengths);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(out_fallback);
    TensorMatcher({static_cast<int64_t>(dcp_topk_merge::kNumStats)}).with_dtype<int64_t>().with_device(device_).verify(stats);

    const auto rows = static_cast<int32_t>(R.unwrap());
    const auto max_rows = static_cast<int32_t>(M.unwrap());
    RuntimeCheck(rows <= max_rows, "dcp_topk_merge_pushed: rows ", rows, " > max_rows ", max_rows);
    RuntimeCheck(page_table.size(0) >= rows, "dcp_topk_merge_pushed: page_table has fewer rows than ", rows);
    const int64_t need = 2LL * max_rows * (kNumRanks * kCandK + kTopK + dcp_topk_merge::kPushExtra);
    RuntimeCheck(buffer.size(0) >= need, "dcp_topk_merge_pushed: buffer numel ", buffer.size(0), " < ", need);
    const int64_t max_pos = page_table.size(1) * span;
    RuntimeCheck(max_pos <= dcp_topk_merge::kEmptyPos, "dcp_topk_merge_pushed: positions exceed 24 bits");
    if (rows == 0) return;

    const auto params = dcp_topk_merge::PushedParams{
        .buffer = static_cast<uint64_t*>(buffer.data_ptr()),
        .peer_ptrs = static_cast<const int64_t*>(peer_ptrs.data_ptr()),
        .counters = static_cast<int64_t*>(counters.data_ptr()),
        .logits = static_cast<const ::sglang::dcp_topk_merge::dcp_logit_t*>(logits.data_ptr()),
        .logits_stride = logits.stride(0),
        .local_lens = static_cast<const int32_t*>(local_lens.data_ptr()),
        .global_lens = static_cast<const int32_t*>(global_lens.data_ptr()),
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .page_table_stride = page_table.stride(0),
        .out = static_cast<int32_t*>(out_slots.data_ptr()),
        .out_local = static_cast<int32_t*>(out_local.data_ptr()),
        .out_lengths = static_cast<int32_t*>(out_lengths.data_ptr()),
        .fallback = static_cast<int32_t*>(out_fallback.data_ptr()),
        .stats = static_cast<unsigned long long*>(stats.data_ptr()),
        .rank = static_cast<int32_t>(rank),
        .span = static_cast<int32_t>(span),
        .max_rows = max_rows,
    };
    LaunchKernel(rows, static_cast<int>(32 * kNumRanks), device_.unwrap()).enable_pdl(kUsePDL)(kernel, params);
  }
};


template <int64_t kNumRanks, int64_t kTopK, int64_t kWarpsPerRank, bool kUsePDL>
struct DcpTopKMergePushedWideKernel {
  static constexpr auto kernel = dcp_topk_merge::merge_pushed_wide_kernel<kNumRanks, kTopK, kWarpsPerRank, kUsePDL>;

  /**
   * \brief DcpTopKMergePushedKernel with cand_k == topk and kWarpsPerRank warps per rank;
   * same arguments and outputs. See dcp_topk_merge.py.
   */
  static void
  run(tvm::ffi::TensorView logits,
      tvm::ffi::TensorView local_lens,
      tvm::ffi::TensorView buffer,
      tvm::ffi::TensorView peer_ptrs,
      tvm::ffi::TensorView counters,
      tvm::ffi::TensorView global_lens,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView out_slots,
      tvm::ffi::TensorView out_local,
      tvm::ffi::TensorView out_lengths,
      tvm::ffi::TensorView out_fallback,
      tvm::ffi::TensorView stats,
      int64_t rank,
      int64_t span) {
    run_impl<0>(logits, local_lens, buffer, peer_ptrs, counters, global_lens, page_table, out_slots, out_local, out_lengths, out_fallback, stats, rank, span, 0, nullptr);
  }

  /// Owner mode: the push went only to each row's owner (topk_transform_candidates_dcp_push owner_peers); `mc` is
  /// the buffer's multicast address, for the owners' t*. Same outputs as `run`.
  static void
  run_owner(tvm::ffi::TensorView logits,
      tvm::ffi::TensorView local_lens,
      tvm::ffi::TensorView buffer,
      tvm::ffi::TensorView peer_ptrs,
      tvm::ffi::TensorView counters,
      tvm::ffi::TensorView global_lens,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView out_slots,
      tvm::ffi::TensorView out_local,
      tvm::ffi::TensorView out_lengths,
      tvm::ffi::TensorView out_fallback,
      tvm::ffi::TensorView stats,
      int64_t rank,
      int64_t span,
      int64_t mc) {
    run_impl<1>(logits, local_lens, buffer, peer_ptrs, counters, global_lens, page_table, out_slots, out_local, out_lengths, out_fallback, stats, rank, span, mc, nullptr);
  }

  /// Bench only: run_owner with the trace; skip_non_owner: the non-owner blocks only advance the counters.
  static void
  run_owner_traced(tvm::ffi::TensorView logits,
      tvm::ffi::TensorView local_lens,
      tvm::ffi::TensorView buffer,
      tvm::ffi::TensorView peer_ptrs,
      tvm::ffi::TensorView counters,
      tvm::ffi::TensorView global_lens,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView out_slots,
      tvm::ffi::TensorView out_local,
      tvm::ffi::TensorView out_lengths,
      tvm::ffi::TensorView out_fallback,
      tvm::ffi::TensorView stats,
      int64_t rank,
      int64_t span,
      int64_t mc,
      tvm::ffi::TensorView trace,
      bool skip_non_owner) {
    if (skip_non_owner) return run_impl<3>(logits, local_lens, buffer, peer_ptrs, counters, global_lens, page_table, out_slots, out_local, out_lengths, out_fallback, stats, rank, span, mc, &trace);
    run_impl<2>(logits, local_lens, buffer, peer_ptrs, counters, global_lens, page_table, out_slots, out_local, out_lengths, out_fallback, stats, rank, span, mc, &trace);
  }

  /// Owner merge v2 (word SGLANG_DCP4_PUSH_OWNER_MERGE_V2): run_owner with the early page-table gather and the tight t*
  /// poll. Same outputs as `run_owner`.
  static void
  run_owner2(tvm::ffi::TensorView logits,
      tvm::ffi::TensorView local_lens,
      tvm::ffi::TensorView buffer,
      tvm::ffi::TensorView peer_ptrs,
      tvm::ffi::TensorView counters,
      tvm::ffi::TensorView global_lens,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView out_slots,
      tvm::ffi::TensorView out_local,
      tvm::ffi::TensorView out_lengths,
      tvm::ffi::TensorView out_fallback,
      tvm::ffi::TensorView stats,
      int64_t rank,
      int64_t span,
      int64_t mc) {
    run_impl<4>(logits, local_lens, buffer, peer_ptrs, counters, global_lens, page_table, out_slots, out_local, out_lengths, out_fallback, stats, rank, span, mc, nullptr);
  }

  /// Bench only: run_owner2 with the trace; skip_non_owner as run_owner_traced.
  static void
  run_owner2_traced(tvm::ffi::TensorView logits,
      tvm::ffi::TensorView local_lens,
      tvm::ffi::TensorView buffer,
      tvm::ffi::TensorView peer_ptrs,
      tvm::ffi::TensorView counters,
      tvm::ffi::TensorView global_lens,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView out_slots,
      tvm::ffi::TensorView out_local,
      tvm::ffi::TensorView out_lengths,
      tvm::ffi::TensorView out_fallback,
      tvm::ffi::TensorView stats,
      int64_t rank,
      int64_t span,
      int64_t mc,
      tvm::ffi::TensorView trace,
      bool skip_non_owner) {
    if (skip_non_owner) return run_impl<6>(logits, local_lens, buffer, peer_ptrs, counters, global_lens, page_table, out_slots, out_local, out_lengths, out_fallback, stats, rank, span, mc, &trace);
    run_impl<5>(logits, local_lens, buffer, peer_ptrs, counters, global_lens, page_table, out_slots, out_local, out_lengths, out_fallback, stats, rank, span, mc, &trace);
  }

  /// Bench only (unit-test mutants of the v2 gather): mutant 1 = slots skip the page table, 2 = shared slots transposed.
  static void
  run_owner2_mutant(tvm::ffi::TensorView logits,
      tvm::ffi::TensorView local_lens,
      tvm::ffi::TensorView buffer,
      tvm::ffi::TensorView peer_ptrs,
      tvm::ffi::TensorView counters,
      tvm::ffi::TensorView global_lens,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView out_slots,
      tvm::ffi::TensorView out_local,
      tvm::ffi::TensorView out_lengths,
      tvm::ffi::TensorView out_fallback,
      tvm::ffi::TensorView stats,
      int64_t rank,
      int64_t span,
      int64_t mc,
      int64_t mutant) {
    if (mutant == 1) return run_impl<7>(logits, local_lens, buffer, peer_ptrs, counters, global_lens, page_table, out_slots, out_local, out_lengths, out_fallback, stats, rank, span, mc, nullptr);
    run_impl<8>(logits, local_lens, buffer, peer_ptrs, counters, global_lens, page_table, out_slots, out_local, out_lengths, out_fallback, stats, rank, span, mc, nullptr);
  }

  /// Owner merge v4 (word SGLANG_DCP4_PUSH_OWNER_MERGE_V4 on top of V2): run_owner2 with the owner block's gather shared by
  /// all of its threads after the t* publish. Same outputs as `run_owner`.
  static void
  run_owner4(tvm::ffi::TensorView logits,
      tvm::ffi::TensorView local_lens,
      tvm::ffi::TensorView buffer,
      tvm::ffi::TensorView peer_ptrs,
      tvm::ffi::TensorView counters,
      tvm::ffi::TensorView global_lens,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView out_slots,
      tvm::ffi::TensorView out_local,
      tvm::ffi::TensorView out_lengths,
      tvm::ffi::TensorView out_fallback,
      tvm::ffi::TensorView stats,
      int64_t rank,
      int64_t span,
      int64_t mc) {
    run_impl<9>(logits, local_lens, buffer, peer_ptrs, counters, global_lens, page_table, out_slots, out_local, out_lengths, out_fallback, stats, rank, span, mc, nullptr);
  }

  /// Bench only: run_owner4 with the trace; skip_non_owner as run_owner_traced.
  static void
  run_owner4_traced(tvm::ffi::TensorView logits,
      tvm::ffi::TensorView local_lens,
      tvm::ffi::TensorView buffer,
      tvm::ffi::TensorView peer_ptrs,
      tvm::ffi::TensorView counters,
      tvm::ffi::TensorView global_lens,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView out_slots,
      tvm::ffi::TensorView out_local,
      tvm::ffi::TensorView out_lengths,
      tvm::ffi::TensorView out_fallback,
      tvm::ffi::TensorView stats,
      int64_t rank,
      int64_t span,
      int64_t mc,
      tvm::ffi::TensorView trace,
      bool skip_non_owner) {
    if (skip_non_owner) return run_impl<11>(logits, local_lens, buffer, peer_ptrs, counters, global_lens, page_table, out_slots, out_local, out_lengths, out_fallback, stats, rank, span, mc, &trace);
    run_impl<10>(logits, local_lens, buffer, peer_ptrs, counters, global_lens, page_table, out_slots, out_local, out_lengths, out_fallback, stats, rank, span, mc, &trace);
  }

  /// Bench only (unit-test mutants of the v4 owner gather): mutant 1 = slots skip the page table, 2 = positions transposed.
  static void
  run_owner4_mutant(tvm::ffi::TensorView logits,
      tvm::ffi::TensorView local_lens,
      tvm::ffi::TensorView buffer,
      tvm::ffi::TensorView peer_ptrs,
      tvm::ffi::TensorView counters,
      tvm::ffi::TensorView global_lens,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView out_slots,
      tvm::ffi::TensorView out_local,
      tvm::ffi::TensorView out_lengths,
      tvm::ffi::TensorView out_fallback,
      tvm::ffi::TensorView stats,
      int64_t rank,
      int64_t span,
      int64_t mc,
      int64_t mutant) {
    if (mutant == 1) return run_impl<12>(logits, local_lens, buffer, peer_ptrs, counters, global_lens, page_table, out_slots, out_local, out_lengths, out_fallback, stats, rank, span, mc, nullptr);
    run_impl<13>(logits, local_lens, buffer, peer_ptrs, counters, global_lens, page_table, out_slots, out_local, out_lengths, out_fallback, stats, rank, span, mc, nullptr);
  }

  /// Bench only: `run`, plus each CTA's {start, PDL wait done, candidates in, t* known, end, row} into trace [rows, 8].
  static void
  run_traced(tvm::ffi::TensorView logits,
      tvm::ffi::TensorView local_lens,
      tvm::ffi::TensorView buffer,
      tvm::ffi::TensorView peer_ptrs,
      tvm::ffi::TensorView counters,
      tvm::ffi::TensorView global_lens,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView out_slots,
      tvm::ffi::TensorView out_local,
      tvm::ffi::TensorView out_lengths,
      tvm::ffi::TensorView out_fallback,
      tvm::ffi::TensorView stats,
      int64_t rank,
      int64_t span,
      tvm::ffi::TensorView trace) {
    run_impl<-1>(logits, local_lens, buffer, peer_ptrs, counters, global_lens, page_table, out_slots, out_local, out_lengths, out_fallback, stats, rank, span, 0, &trace);
  }

  /// Owner queue (word SGLANG_K31_DCP_OWNER_QUEUE): run_owner / run_owner2 / run_owner4 (variant 1 / 2 / 4) on a persistent
  /// grid of at most `grid` blocks (0: every resident block) that draw rows from `queue` (int32 [1], zero before the first
  /// call; each call leaves it zero). Same outputs.
  static void
  run_owner_q(tvm::ffi::TensorView logits,
      tvm::ffi::TensorView local_lens,
      tvm::ffi::TensorView buffer,
      tvm::ffi::TensorView peer_ptrs,
      tvm::ffi::TensorView counters,
      tvm::ffi::TensorView global_lens,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView out_slots,
      tvm::ffi::TensorView out_local,
      tvm::ffi::TensorView out_lengths,
      tvm::ffi::TensorView out_fallback,
      tvm::ffi::TensorView stats,
      int64_t rank,
      int64_t span,
      int64_t mc,
      tvm::ffi::TensorView queue,
      int64_t variant,
      int64_t grid) {
    using namespace host;
    TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLCUDA>().verify(queue);
    RuntimeCheck(variant == 1 || variant == 2 || variant == 4, "dcp_topk_merge_pushed_owner_q: variant ", variant);
    const auto qd = QueueLaunch{static_cast<int32_t*>(queue.data_ptr()), static_cast<int32_t>(grid)};
    if (variant == 4) return run_impl<22>(logits, local_lens, buffer, peer_ptrs, counters, global_lens, page_table, out_slots, out_local, out_lengths, out_fallback, stats, rank, span, mc, nullptr, &qd);
    if (variant == 2) return run_impl<21>(logits, local_lens, buffer, peer_ptrs, counters, global_lens, page_table, out_slots, out_local, out_lengths, out_fallback, stats, rank, span, mc, nullptr, &qd);
    run_impl<20>(logits, local_lens, buffer, peer_ptrs, counters, global_lens, page_table, out_slots, out_local, out_lengths, out_fallback, stats, rank, span, mc, nullptr, &qd);
  }

  struct QueueLaunch {
    int32_t* queue;
    int32_t grid;
  };

  /// kMode: 0 wide, -1 wide traced, 1 owner, 2 owner traced, 3 owner traced without the non-owner blocks,
  /// 4 owner v2, 5 owner v2 traced, 6 owner v2 traced without the non-owner blocks, 7 / 8 owner v2 mutant 1 / 2,
  /// 9 owner v4, 10 owner v4 traced, 11 owner v4 traced without the non-owner blocks, 12 / 13 owner v4 mutant 1 / 2,
  /// 20 / 21 / 22 owner queue (owner, v2, v4).
  template <int kMode>
  static void
  run_impl(tvm::ffi::TensorView logits,
      tvm::ffi::TensorView local_lens,
      tvm::ffi::TensorView buffer,
      tvm::ffi::TensorView peer_ptrs,
      tvm::ffi::TensorView counters,
      tvm::ffi::TensorView global_lens,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView out_slots,
      tvm::ffi::TensorView out_local,
      tvm::ffi::TensorView out_lengths,
      tvm::ffi::TensorView out_fallback,
      tvm::ffi::TensorView stats,
      int64_t rank,
      int64_t span,
      int64_t mc,
      const tvm::ffi::TensorView* trace,
      const QueueLaunch* qd = nullptr) {
    constexpr bool kTrace = kMode == -1 || kMode == 2 || kMode == 3 || kMode == 5 || kMode == 6 || kMode == 10 || kMode == 11;
    using namespace host;

    auto R = SymbolicSize{"rows"};
    auto M = SymbolicSize{"max_rows"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({R, -1}).with_strides({-1, 1}).with_dtype<::sglang::dcp_topk_merge::dcp_logit_t>().with_device(device_).verify(logits);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(local_lens);
    TensorMatcher({-1}).with_dtype<int64_t>().with_device(device_).verify(buffer);
    TensorMatcher({kNumRanks}).with_dtype<int64_t>().with_device(device_).verify(peer_ptrs);
    TensorMatcher({M}).with_dtype<int64_t>().with_device(device_).verify(counters);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(global_lens);
    TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(page_table);
    TensorMatcher({R, kTopK}).with_strides({kTopK, 1}).with_dtype<int32_t>().with_device(device_).verify(out_slots);
    TensorMatcher({R, kTopK}).with_strides({kTopK, 1}).with_dtype<int32_t>().with_device(device_).verify(out_local);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(out_lengths);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(out_fallback);
    TensorMatcher({static_cast<int64_t>(dcp_topk_merge::kNumStats)}).with_dtype<int64_t>().with_device(device_).verify(stats);

    const auto rows = static_cast<int32_t>(R.unwrap());
    const auto max_rows = static_cast<int32_t>(M.unwrap());
    RuntimeCheck(rows <= max_rows, "dcp_topk_merge_pushed_wide: rows ", rows, " > max_rows ", max_rows);
    RuntimeCheck(page_table.size(0) >= rows, "dcp_topk_merge_pushed_wide: page_table has fewer rows than ", rows);
    const int64_t need = 2LL * max_rows * (kNumRanks * kTopK + kTopK + dcp_topk_merge::kPushExtra);
    RuntimeCheck(buffer.size(0) >= need, "dcp_topk_merge_pushed_wide: buffer numel ", buffer.size(0), " < ", need);
    const int64_t max_pos = page_table.size(1) * span;
    RuntimeCheck(max_pos <= dcp_topk_merge::kEmptyPos, "dcp_topk_merge_pushed_wide: positions exceed 24 bits");
    if (rows == 0) return;

    const auto params = dcp_topk_merge::PushedParams{
        .buffer = static_cast<uint64_t*>(buffer.data_ptr()),
        .peer_ptrs = static_cast<const int64_t*>(peer_ptrs.data_ptr()),
        .counters = static_cast<int64_t*>(counters.data_ptr()),
        .logits = static_cast<const ::sglang::dcp_topk_merge::dcp_logit_t*>(logits.data_ptr()),
        .logits_stride = logits.stride(0),
        .local_lens = static_cast<const int32_t*>(local_lens.data_ptr()),
        .global_lens = static_cast<const int32_t*>(global_lens.data_ptr()),
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .page_table_stride = page_table.stride(0),
        .out = static_cast<int32_t*>(out_slots.data_ptr()),
        .out_local = static_cast<int32_t*>(out_local.data_ptr()),
        .out_lengths = static_cast<int32_t*>(out_lengths.data_ptr()),
        .fallback = static_cast<int32_t*>(out_fallback.data_ptr()),
        .stats = static_cast<unsigned long long*>(stats.data_ptr()),
        .rank = static_cast<int32_t>(rank),
        .span = static_cast<int32_t>(span),
        .max_rows = max_rows,
    };
    auto q = params;
    if constexpr (kTrace) {
      TensorMatcher({R, 8}).with_strides({8, 1}).with_dtype<int64_t>().with_device(device_).verify(*trace);
      q.trace = static_cast<int64_t*>(trace->data_ptr());
    }
    if constexpr (kMode >= 1) {
      RuntimeCheck(mc != 0, "dcp_topk_merge_pushed_owner: no multicast address");
      q.mc = reinterpret_cast<uint64_t*>(mc);
    }
    int blocks = rows;
    if constexpr (kMode >= 20) {  // owner queue: a persistent grid of at most the resident blocks, rows by ticket
      static const int resident = [] {
        int n = 0, dev = 0, sms = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &n, dcp_topk_merge::merge_pushed_owner_q_kernel<kNumRanks, kTopK, kWarpsPerRank, kUsePDL, kMode >= 21, kMode == 22>,
            static_cast<int>(32 * kNumRanks * kWarpsPerRank), 0);
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        return n * sms;
      }();
      RuntimeCheck(resident >= 1, "dcp_topk_merge_pushed_owner_q: no resident block");
      q.queue = qd->queue;
      q.rows = rows;
      blocks = std::min({rows, resident, qd->grid > 0 ? qd->grid : rows});
    } else if constexpr (kMode >= 4) {  // owner merge v2: its larger static shared memory must keep the 2 blocks an SM owner mode needs
      static const int occ = [] {
        int n = 0;
        if constexpr (kMode >= 9) {
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              &n, dcp_topk_merge::merge_pushed_owner4_kernel<kNumRanks, kTopK, kWarpsPerRank, kUsePDL, 0>,
              static_cast<int>(32 * kNumRanks * kWarpsPerRank), 0);
        } else {
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              &n, dcp_topk_merge::merge_pushed_owner2_kernel<kNumRanks, kTopK, kWarpsPerRank, kUsePDL, 0>,
              static_cast<int>(32 * kNumRanks * kWarpsPerRank), 0);
        }
        return n;
      }();
      RuntimeCheck(occ >= (32 * kNumRanks * kWarpsPerRank >= 1024 ? 1 : 2), "dcp_topk_merge_pushed_owner2: ", occ,
                   " blocks an SM, owner mode needs 2 (1 at 1024 threads: wattn osp1 bench probe)");
    }
    LaunchKernel launch(blocks, static_cast<int>(32 * kNumRanks * kWarpsPerRank), device_.unwrap());
    if constexpr (kMode == 0) {
      launch.enable_pdl(kUsePDL)(kernel, q);
    } else if constexpr (kMode == -1) {
      launch.enable_pdl(kUsePDL)(dcp_topk_merge::merge_pushed_wide_traced_kernel<kNumRanks, kTopK, kWarpsPerRank, kUsePDL>, q);
    } else if constexpr (kMode == 1) {
      launch.enable_pdl(kUsePDL)(dcp_topk_merge::merge_pushed_owner_kernel<kNumRanks, kTopK, kWarpsPerRank, kUsePDL>, q);
    } else if constexpr (kMode == 2 || kMode == 3) {
      launch.enable_pdl(kUsePDL)(
          dcp_topk_merge::merge_pushed_owner_traced_kernel<kNumRanks, kTopK, kWarpsPerRank, kUsePDL, kMode == 3>, q);
    } else if constexpr (kMode == 4) {
      launch.enable_pdl(kUsePDL)(dcp_topk_merge::merge_pushed_owner2_kernel<kNumRanks, kTopK, kWarpsPerRank, kUsePDL, 0>, q);
    } else if constexpr (kMode == 5 || kMode == 6) {
      launch.enable_pdl(kUsePDL)(
          dcp_topk_merge::merge_pushed_owner2_traced_kernel<kNumRanks, kTopK, kWarpsPerRank, kUsePDL, kMode == 6>, q);
    } else if constexpr (kMode == 7 || kMode == 8) {
      launch.enable_pdl(kUsePDL)(dcp_topk_merge::merge_pushed_owner2_kernel<kNumRanks, kTopK, kWarpsPerRank, kUsePDL, kMode - 6>, q);
    } else if constexpr (kMode == 9) {
      launch.enable_pdl(kUsePDL)(dcp_topk_merge::merge_pushed_owner4_kernel<kNumRanks, kTopK, kWarpsPerRank, kUsePDL, 0>, q);
    } else if constexpr (kMode == 10 || kMode == 11) {
      launch.enable_pdl(kUsePDL)(
          dcp_topk_merge::merge_pushed_owner4_traced_kernel<kNumRanks, kTopK, kWarpsPerRank, kUsePDL, kMode == 11>, q);
    } else if constexpr (kMode >= 20) {
      launch.enable_pdl(kUsePDL)(
          dcp_topk_merge::merge_pushed_owner_q_kernel<kNumRanks, kTopK, kWarpsPerRank, kUsePDL, kMode >= 21, kMode == 22>, q);
    } else {
      static_assert(kMode == 12 || kMode == 13, "unknown merge mode");
      launch.enable_pdl(kUsePDL)(dcp_topk_merge::merge_pushed_owner4_kernel<kNumRanks, kTopK, kWarpsPerRank, kUsePDL, kMode - 11>, q);
    }
  }
};

}  // namespace sglang
