// Exact DSA decode top-k under DCP in one kernel (SGLANG_K31_DCP_TOPK_FUSED): the ranks exchange per-row histograms of
// their local keys instead of candidates, and each rank writes only its own selected keys.
//
// A key is the order-preserving 16-bit form of a BF16 score (bins: its high 11 bits; low: its low 5 bits). Per row:
//   1. pass 1 over the local scores (one read): the 2048-bin histogram of the keys at or above a floor bin f set from a
//      strided sample (re-counted in full if fewer than k keys lie above f), those keys staged in shared memory; this
//      rank's highest bin `top` and the bin `bl` of its local k-th key (t* >= that key, so no bin below bl matters; a
//      rank with fewer than k keys sends them all);
//   2. exchange 1: bins [bl, top] (two 24-bit counts a word), multicast to every rank; every rank sums the four ranges in
//      the same order and finds the same bin b* of the global k-th key and the count `need` still taken from b*;
//   3. pass 2 (from the stage, or the row in L2 when it overflowed): keys above b* are written out; keys in b* add to a
//      32-bin histogram of their low bits (and, read from the row, are staged when at most kStage);
//   4. exchange 2: the 32 counts; every rank finds the same exact 16-bit t* and the ties still needed, and rank r takes
//      min(its ties, needed - ties of ranks < r) of its keys equal to t* (any of them: the selected set is value-exact);
//   5. this rank's keys of b* above t* and its ties are written out (from the stage, or pass 3 over L2 with an early
//      stop when more than kStage of its keys sit in b*).
// A row with global length <= k takes every key with no exchange. No path depends on the score distribution's ties.
//
// Rows are taken from a ticket queue in row order on every rank (persistent grid): the lowest row unfinished on any
// rank is held, or taken next, by a running block on every rank, so its exchanges complete; no wait can block at any
// row count or residency.
//
// Exchange words carry an 8-bit call tag (counter % 255 + 1) as the pushed merge's entries do. The reader clears every
// word it consumed in its own buffer, so a word of an older call is never mistaken for this call's (ranges vary per
// call). A rank writes a row's words of call c + 2 only after every rank finished call c + 1 of that row, which each
// began after its clear of call c.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/distributed/ptx.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

// SGL_DCP_FUSED_TRACE=1 (bench only, SGLANG_K31_DCP_TOPK_FUSED_TRACE): per-row globaltimer stamps into Params::trace.
#ifndef SGL_DCP_FUSED_TRACE
#define SGL_DCP_FUSED_TRACE 0
#endif

namespace sglang {

namespace dcp_topk_fused {

constexpr int kBins = 2048;           // high 11 bits of the 16-bit key
constexpr int kLow = 32;              // low 5 bits
constexpr int kEx1 = 1 + kBins / 2;   // exchange 1 per source rank: header, then two bins a word
constexpr int kEx2 = kLow / 2;        // exchange 2 per source rank: two counts a word
constexpr int kStage = 4096;          // keys of b* a block stages in shared memory
constexpr uint32_t kCntMask = 0xFFFFFFu;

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
  int32_t* __restrict__ out;          // [rows, kTopK] widened slots, -1 after
  int32_t* __restrict__ out_local;    // [rows, kTopK] local KV rows, -1 after
  int32_t* __restrict__ out_lengths;  // [rows]
  int32_t* __restrict__ fallback;     // [rows] always 0
  unsigned long long* __restrict__ stats;
  int32_t* __restrict__ queue;  // next row ticket, 0 between calls
  int64_t* trace;               // SGL_DCP_FUSED_TRACE: [rows, 8] stamps
  int64_t slot;                 // int64 entries per row slot
  int32_t rank;
  int32_t span;
  int32_t max_rows;
  int32_t rows;
};

struct Smem {
  int hist[kBins];
  int hist2[kLow];
  int st_pos[kStage];        // staged keys: local position (pass 2 from the row: position << 5 | low bits of b* keys)
  uint16_t st_key[kStage];   // staged keys: the 16-bit key
  int warp_sum[32];
  int warp_aux[32];
  uint64_t head[4];
  int ticket, n_out, n_stage, tie_taken, floor;
  int top, bl, complete, b_star, above, a_r, n_b, low_star, share, a2;
};

SGL_DEVICE uint32_t key16(uint32_t b) {
  return (b & 0x8000u) ? (~b & 0xFFFFu) : (b | 0x8000u);
}

// Row scores as 8-key vectors (one 16-byte load): v-th vector = BF16 scores [8 v, 8 v + 8), `valid` = in [0, n).
struct Vec {
  uint4 raw;
  uint32_t valid;
  SGL_DEVICE uint32_t key(int j) const {
    const uint32_t w = j < 2 ? raw.x : j < 4 ? raw.y : j < 6 ? raw.z : raw.w;
    return key16(j & 1 ? w >> 16 : w & 0xFFFFu);
  }
};

SGL_DEVICE Vec load8(const bf16_t* row, int n, int v) {
  const int l0 = v * 8;
  Vec x;
  if (l0 + 8 <= n) {
    x.raw = *reinterpret_cast<const uint4*>(row + l0);
    x.valid = 0xFFu;
    return x;
  }
  const uint16_t* r16 = reinterpret_cast<const uint16_t*>(row);
  uint32_t w[4] = {0, 0, 0, 0};
  x.valid = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (l0 + j < n) {
      w[j / 2] |= static_cast<uint32_t>(r16[l0 + j]) << (16 * (j & 1));
      x.valid |= 1u << j;
    }
  }
  x.raw = make_uint4(w[0], w[1], w[2], w[3]);
  return x;
}

// Bits j of the valid keys >= f2's (both halves hold one 16-bit key): two keys a word, sign-flipped in one xor.
SGL_DEVICE uint32_t hits_ge(const Vec& x, uint32_t f2) {
  const auto h2 = [&](uint32_t w) {
    const uint32_t r = __vcmpgeu2(w ^ 0x80008000u ^ ((w >> 15 & 0x00010001u) * 0x7FFFu), f2);
    return (r & 1u) | (r >> 15 & 2u);
  };
  return (h2(x.raw.x) | h2(x.raw.y) << 2 | h2(x.raw.z) << 4 | h2(x.raw.w) << 6) & x.valid;
}

// h[bin(key j)] += 1 for the keys in mask m (bin: the high 11 bits, or the low 5 when kLowBits). A warp whose keys all
// share one bin (ties) adds once, a lane whose keys share one bin adds once; otherwise one shared atomic a key.
template <bool kLowBits>
SGL_DEVICE void hist_add(int* h, const Vec& x, uint32_t m) {
  const auto bin = [&](int j) { return kLowBits ? static_cast<int>(x.key(j) & 31) : static_cast<int>(x.key(j) >> 5); };
  const uint32_t lane = device::get_lane_id();
  const int b_first = m ? bin(__ffs(m) - 1) : -1;
  bool lane_one = true;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    lane_one &= !(m >> j & 1) || bin(j) == b_first;
  const int tgt = __reduce_max_sync(0xFFFFFFFFu, b_first);
  if (tgt >= 0 && __all_sync(0xFFFFFFFFu, !m || (lane_one && b_first == tgt))) {
    const int tot = static_cast<int>(__reduce_add_sync(0xFFFFFFFFu, static_cast<uint32_t>(__popc(m))));
    if (lane == 0) atomicAdd(&h[tgt], tot);
    return;
  }
  if (!m) return;
  if (lane_one) {
    atomicAdd(&h[b_first], __popc(m));
    return;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j)
    if (m >> j & 1) atomicAdd(&h[bin(j)], 1);
}

// Warp-aggregated: `sel` bits of this lane's vector v go to out slots [n_out, ...) as widened KV slots.
SGL_DEVICE void emit(const Params& p, int row, int v, uint32_t sel, Smem& s) {
  const uint32_t lane = device::get_lane_id();
  if (!__any_sync(0xFFFFFFFFu, sel != 0)) return;
  const int cnt = __popc(sel);
  const int incl = device::warp::inclusive_sum(cnt, lane);
  int base = 0;
  if (lane == 31) base = atomicAdd(&s.n_out, incl);
  base = __shfl_sync(0xFFFFFFFFu, base, 31);
  int e = base + incl - cnt;
  int32_t* const out = p.out + static_cast<int64_t>(row) * 2048;
  int32_t* const out_local = p.out_local + static_cast<int64_t>(row) * 2048;
  const int32_t* const pt = p.page_table + row * p.page_table_stride;
  while (sel) {
    const int j = __ffs(sel) - 1;
    sel &= sel - 1;
    const int pos = (v * 8 + j) * 4 + p.rank;
    const int slot = pt[pos / p.span] * p.span + pos % p.span;
    out[e] = slot;
    out_local[e] = slot / 4;
    ++e;
  }
}

// Warp-aggregated: the first `share` of all lanes' tie bits (across the block, by tie_taken) stay set.
SGL_DEVICE uint32_t take_ties(uint32_t ties, int share, Smem& s) {
  const uint32_t lane = device::get_lane_id();
  if (!__any_sync(0xFFFFFFFFu, ties != 0)) return 0;
  const int cnt = __popc(ties);
  const int incl = device::warp::inclusive_sum(cnt, lane);
  int base = 0;
  if (lane == 31) base = atomicAdd(&s.tie_taken, incl);
  base = __shfl_sync(0xFFFFFFFFu, base, 31);
  int allow = share - (base + incl - cnt);
  uint32_t keep = 0;
  while (ties && allow > 0) {
    const uint32_t bit = ties & (~ties + 1);
    keep |= bit;
    ties &= ties - 1;
    --allow;
  }
  return keep;
}

// Block inclusive scan of one int a thread; returns (inclusive, total).
template <int kThreads>
SGL_DEVICE int block_incl(int v, int& total, Smem& s) {
  constexpr int kWarps = kThreads / 32;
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
  return before + incl;
}

template <int kThreads>
SGL_DEVICE int block_max(int v, Smem& s) {
  constexpr int kWarps = kThreads / 32;
  const uint32_t lane = device::get_lane_id();
  const int warp = threadIdx.x / 32;
  v = __reduce_max_sync(0xFFFFFFFFu, v);
  if (lane == 0) s.warp_aux[warp] = v;
  __syncthreads();
  int m = s.warp_aux[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w)
    m = max(m, s.warp_aux[w]);
  __syncthreads();
  return m;
}

SGL_DEVICE uint64_t poll(const uint64_t* a, uint64_t tag) {
  uint64_t v;
  while (((v = device::ptx::load_relaxed_sys(a)) & 255) != tag) {
  }
  return v;
}

template <int kNumRanks, int kTopK, int kThreads, bool kUsePDL>
SGL_DEVICE void fused_row(const Params& p, const int row, Smem& s) {
  static_assert(kNumRanks == 4 && kTopK == 2048, "the fused DCP top-k is built for DCP4, top-k 2048");
  constexpr int kPerT = kBins / kThreads;  // bins a thread scans, highest first
  constexpr int kU = 4;                    // vectors in flight a thread
  constexpr int kChunk = kThreads * kU;    // vectors a block reads a step
  const int tid = threadIdx.x;
  const uint32_t lane = device::get_lane_id();
  const int n = p.local_lens[row];
  const int G = p.global_lens[row];
  const int64_t c = p.counters[row];
  const uint64_t tag = static_cast<uint64_t>(c % 255) + 1;
  const int64_t base = ((c & 1) * p.max_rows + row) * p.slot;
  const bf16_t* const sc = p.logits + row * p.logits_stride;
  const int nv = (n + 7) / 8;
  const auto stamp = [&](int k) {  // SGL_DCP_FUSED_TRACE: 0 start, 1 pass 1, 2 headers in, 3 b*, 4 pass 2, 5 t*, 6 end
    if constexpr (SGL_DCP_FUSED_TRACE) {
      if (tid == 0) {
        uint64_t now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        p.trace[row * 8 + k] = static_cast<int64_t>(now);
        if (k == 0) {
          uint32_t smid;
          asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
          p.trace[row * 8 + 7] = static_cast<int64_t>(smid) | static_cast<int64_t>(gridDim.x) << 32;
        }
      }
    }
  };
  stamp(0);
  // vectors [v_begin, nv) with a block-uniform trip count (lanes past the end see valid == 0); f returning false stops
  // its warp (f must keep that warp-uniform)
  const auto for_vectors = [&](int v_begin, auto&& f) {
    for (int v0 = v_begin; v0 < nv; v0 += kChunk) {
      Vec x[kU];
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        const int v = v0 + u * kThreads + tid;
        if (v < nv) {
          x[u] = load8(sc, n, v);
        } else {
          x[u].raw = make_uint4(0, 0, 0, 0);
          x[u].valid = 0;
        }
      }
#pragma unroll
      for (int u = 0; u < kU; ++u)
        if (!f(v0 + u * kThreads + tid, x[u])) return;
    }
  };
  const auto emit_pos = [&](int l, bool sel) {  // one key a lane at local position l
    emit(p, row, l >> 3, sel ? 1u << (l & 7) : 0u, s);
  };

  for (int i = tid; i < kBins; i += kThreads) s.hist[i] = 0;
  if (tid < kLow) s.hist2[tid] = 0;
  if (tid == 0) s.n_out = 0, s.n_stage = 0, s.tie_taken = 0;
  __syncthreads();

  if (G <= kTopK) {  // every key of the row: no exchange (every rank decides alike from the global length)
    for_vectors(0, [&](int v, const Vec& x) {
      emit(p, row, v, x.valid, s);
      return true;
    });
  } else {
    // ---- pass 1. A strided sample, one vector a thread, sets the floor bin f: the highest bin whose sample count from
    // the top, scaled to the row, reaches 1.25 k (k exactly when the sample is the whole row; bin 0 when this rank has
    // fewer than k keys). Only speed depends on f: keys below it are not counted, and the count above it is checked.
    {
      const int v = tid * (nv <= kThreads ? 1 : nv / kThreads);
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
      const int incl = block_incl<kThreads>(sum, total, s);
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
    // every key at or above f into the histogram and the stage: one stage reservation a lane per kU vectors, one shared
    // atomic per run of same-bin hits
    const uint32_t f2 = static_cast<uint32_t>(f << 5) * 0x00010001u;
    for (int v0 = 0; v0 < nv; v0 += kChunk) {
      Vec x[kU];
      uint32_t m[kU];
      int cnt = 0;
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        const int v = v0 + u * kThreads + tid;
        if (v < nv) {
          x[u] = load8(sc, n, v);
        } else {
          x[u].raw = make_uint4(0, 0, 0, 0);
          x[u].valid = 0;
        }
      }
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        m[u] = hits_ge(x[u], f2);
        cnt += __popc(m[u]);
      }
      if (!__any_sync(0xFFFFFFFFu, cnt != 0)) continue;
      const int incl = device::warp::inclusive_sum(cnt, lane);
      int at = 0;
      if (lane == 31) at = atomicAdd(&s.n_stage, incl);
      at = __shfl_sync(0xFFFFFFFFu, at, 31) + incl - cnt;
      int run_bin = -1, run_cnt = 0;
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        for (uint32_t mm = m[u]; mm; mm &= mm - 1, ++at) {
          const int j = __ffs(mm) - 1;
          const uint32_t k = x[u].key(j);
          const int b = static_cast<int>(k >> 5);
          if (b != run_bin) {
            if (run_cnt) atomicAdd(&s.hist[run_bin], run_cnt);
            run_bin = b, run_cnt = 0;
          }
          ++run_cnt;
          if (at < kStage) s.st_pos[at] = (v0 + u * kThreads + tid) * 8 + j, s.st_key[at] = static_cast<uint16_t>(k);
        }
      }
      if (run_cnt) atomicAdd(&s.hist[run_bin], run_cnt);
    }
    __syncthreads();
    // f was valid if this rank has k keys at or above it (or fewer than k keys, all counted); else count every key
    {
      int a = 0;
      for (int b = f + tid; b < kBins; b += kThreads) a += s.hist[b];
      int total;
      block_incl<kThreads>(a, total, s);
      if (total < min(n, kTopK)) {
        for (int i = tid; i < kBins; i += kThreads) s.hist[i] = 0;
        if (tid == 0) s.n_stage = kStage + 1;  // nothing staged: pass 2 reads the row
        __syncthreads();
        for_vectors(0, [&](int, const Vec& x) {
          hist_add<false>(s.hist, x, x.valid);
          return true;
        });
        __syncthreads();
      }
    }
    const bool fast = s.n_stage <= kStage;  // every key at or above f (so every key at or above b*) is staged
    stamp(1);
    // ---- this rank's top bin and the bin of its local k-th key (or its lowest bin when it has fewer keys) ----
    {
      const int hb = kBins - 1 - tid * kPerT;  // this thread's bins hb, hb - 1, ..., hb - kPerT + 1
      int h[kPerT], sum = 0, hi_nz = -1, lo_nz = 0x7FFFFFFF;
#pragma unroll
      for (int i = 0; i < kPerT; ++i) {
        h[i] = s.hist[hb - i];
        sum += h[i];
        if (h[i] && hi_nz < 0) hi_nz = hb - i;
        if (h[i]) lo_nz = hb - i;
      }
      int total;
      const int incl = block_incl<kThreads>(sum, total, s);
      const int top = block_max<kThreads>(hi_nz, s);
      const int lo = -block_max<kThreads>(lo_nz == 0x7FFFFFFF ? -0x7FFFFFFF : -lo_nz, s);
      if (tid == 0) {
        s.top = top;
        s.complete = n < kTopK;
        if (n < kTopK) s.bl = lo;  // all of its keys; else the thread holding the k-th key's bin writes it below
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
    // ---- exchange 1: header (tag | top + 1 << 8 | bl << 20 | complete << 32), then [bl, top] two counts a word ----
    {
      const int top = s.top, bl = s.bl;
      const int nw = top >= 0 ? (top - bl) / 2 + 1 : 0;
      uint64_t* const dst = p.mc + base + p.rank * kEx1;
      for (int w = tid; w < nw; w += kThreads) {
        const int b0 = top - 2 * w, b1 = b0 - 1;
        const uint64_t c0 = static_cast<uint32_t>(s.hist[b0]);
        const uint64_t c1 = b1 >= bl ? static_cast<uint32_t>(s.hist[b1]) : 0;
        device::ptx::multimem_store_relaxed(dst + 1 + w, tag | c0 << 8 | c1 << 32);
      }
      if (tid == 0) {
        const uint64_t h = tag | static_cast<uint64_t>(top + 1) << 8 | static_cast<uint64_t>(bl & 0xFFF) << 20 |
                           static_cast<uint64_t>(s.complete) << 32;
        device::ptx::multimem_store_relaxed(dst, h);
      }
    }
    if (tid < kNumRanks) s.head[tid] = poll(p.buffer + base + tid * kEx1, tag);
    __syncthreads();
    stamp(2);
    int tq[kNumRanks], lq[kNumRanks], cq[kNumRanks], nwq[kNumRanks];
    int hi = -1, lo_nc = -1, lo_c = 0x7FFFFFFF;
#pragma unroll
    for (int q = 0; q < kNumRanks; ++q) {
      const uint64_t h = s.head[q];
      tq[q] = static_cast<int>(h >> 8 & 0xFFF) - 1;
      lq[q] = static_cast<int>(h >> 20 & 0xFFF);
      cq[q] = static_cast<int>(h >> 32 & 1);
      nwq[q] = tq[q] >= 0 ? (tq[q] - lq[q]) / 2 + 1 : 0;
      hi = max(hi, tq[q]);
      if (tq[q] >= 0) {
        if (cq[q]) lo_c = min(lo_c, lq[q]);
        else lo_nc = max(lo_nc, lq[q]);
      }
    }
    const int lo = lo_nc >= 0 ? lo_nc : lo_c;
    // every word of every range has arrived (they are all cleared below)
#pragma unroll
    for (int q = 0; q < kNumRanks; ++q)
      for (int w = tid; w < nwq[q]; w += kThreads) poll(p.buffer + base + q * kEx1 + 1 + w, tag);
    __syncthreads();
    // ---- b*: scan G(b) from hi down, kThreads bins a round ----
    if (tid == 0) s.b_star = -1;
    for (int b_hi = hi, above = 0; b_hi >= lo; b_hi -= kThreads) {
      const int b = b_hi - tid;
      int g = 0;
      if (b >= lo) {
#pragma unroll
        for (int q = 0; q < kNumRanks; ++q) {
          if (b <= tq[q] && b >= lq[q]) {
            const uint64_t w = device::ptx::load_relaxed_sys(p.buffer + base + q * kEx1 + 1 + ((tq[q] - b) >> 1));
            g += static_cast<int>(((tq[q] - b) & 1 ? w >> 32 : w >> 8) & kCntMask);
          }
        }
      }
      int total;
      const int incl = block_incl<kThreads>(g, total, s);
      if (above + incl - g < kTopK && above + incl >= kTopK) s.b_star = b, s.above = above + incl - g;
      __syncthreads();
      if (s.b_star >= 0) break;
      above += total;
    }
    // clear what this rank consumed (after the scan's reads: its last __syncthreads)
#pragma unroll
    for (int q = 0; q < kNumRanks; ++q)
      for (int w = tid; w <= nwq[q]; w += kThreads) p.buffer[base + q * kEx1 + w] = 0;
    const int bs = s.b_star;
    stamp(3);
    // ---- this rank's count above b* and in b* ----
    {
      int a = 0;
      for (int b = bs + 1 + tid; b < kBins; b += kThreads) a += s.hist[b];
      int total;
      block_incl<kThreads>(a, total, s);
      if (tid == 0) s.a_r = total, s.n_b = s.hist[bs];
      __syncthreads();
    }
    const bool staged = fast || s.n_b <= kStage;  // b*'s keys in the stage (slow: re-staged from the row below)
    if (fast) {  // ---- pass 2 from the stage: keys above b* out, keys in b* to the low histogram ----
      const int ns = s.n_stage;
      for (int i0 = 0; i0 < ns; i0 += kThreads) {
        const int i = i0 + tid;
        const int k = i < ns ? s.st_key[i] : 0;
        emit_pos(i < ns ? s.st_pos[i] : 0, i < ns && (k >> 5) > bs);
        if (i < ns && (k >> 5) == bs) atomicAdd(&s.hist2[k & 31], 1);
      }
    } else {  // ---- pass 2 from the row (L2) ----
      if (tid == 0) s.n_stage = 0;
      __syncthreads();
      const bool stage_b = s.n_b <= kStage;
    // ---- pass 2: keys above b* out, keys in b* to the low histogram (and the stage) ----
      for_vectors(0, [&](int v, const Vec& x) {
        uint32_t up = 0, in = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int b = static_cast<int>(x.key(j) >> 5);
          up |= (x.valid >> j & 1) && b > bs ? 1u << j : 0u;
          in |= (x.valid >> j & 1) && b == bs ? 1u << j : 0u;
        }
        emit(p, row, v, up, s);
        hist_add<true>(s.hist2, x, in);
        if (stage_b && __any_sync(0xFFFFFFFFu, in != 0)) {
          const int cnt = __popc(in);
          const int incl = device::warp::inclusive_sum(cnt, lane);
          int at = 0;
          if (lane == 31) at = atomicAdd(&s.n_stage, incl);
          at = __shfl_sync(0xFFFFFFFFu, at, 31) + incl - cnt;
          for (uint32_t m = in; m; m &= m - 1) {
            const int j = __ffs(m) - 1;
            s.st_pos[at++] = (v * 8 + j) << 5 | static_cast<int>(x.key(j) & 31);
          }
        }
        return true;
      });
    }
    __syncthreads();
    stamp(4);
    // ---- exchange 2: the 32 low counts of b* ----
    uint64_t* const ex2 = p.mc + base + kNumRanks * kEx1 + p.rank * kEx2;
    if (tid < kEx2) {
      device::ptx::multimem_store_relaxed(
          ex2 + tid, tag | static_cast<uint64_t>(s.hist2[2 * tid]) << 8 | static_cast<uint64_t>(s.hist2[2 * tid + 1]) << 32);
    }
    if (tid < 32) {  // warp 0: global low histogram, t*, this rank's share of the ties
      const int need = kTopK - s.above;
      int gl = 0, before = 0;
#pragma unroll
      for (int q = 0; q < kNumRanks; ++q) {
        const uint64_t* a = p.buffer + base + kNumRanks * kEx1 + q * kEx2 + (tid >> 1);
        const uint64_t w = poll(a, tag);
        const int cnt = static_cast<int>((tid & 1 ? w >> 32 : w >> 8) & kCntMask);
        gl += cnt;
        before += q < p.rank ? cnt : 0;
      }
      // suffix sum from low 31 down: lane l holds the count of lows >= 31 - l... use reversed lanes
      const int rl = 31 - tid;  // lane tid holds low value tid; scan in descending low order
      const int g_rev = __shfl_sync(0xFFFFFFFFu, gl, rl);
      const int incl = device::warp::inclusive_sum(g_rev, lane);  // lows >= 31 - lane
      const uint32_t hit = __ballot_sync(0xFFFFFFFFu, incl >= need);
      const int first = __ffs(hit) - 1;  // lane index in reversed order
      const int low_star = 31 - first;
      const int above2 = __shfl_sync(0xFFFFFFFFu, incl - g_rev, first);
      const int ties_needed = need - above2;
      const int before_ls = __shfl_sync(0xFFFFFFFFu, before, low_star);
      if (tid == 0) {
        const int mine = s.hist2[low_star];
        s.low_star = low_star;
        s.share = max(0, min(mine, ties_needed - before_ls));
      }
      int a2 = 0;
      if (tid > low_star) a2 = s.hist2[tid];
      a2 = __reduce_add_sync(0xFFFFFFFFu, a2);
      if (tid == 0) s.a2 = a2;
    }
    __syncthreads();
    if (tid < kNumRanks * kEx2) p.buffer[base + kNumRanks * kEx1 + tid] = 0;  // consumed (warp 0's polls are done)
    const int ls = s.low_star, share = s.share, want = s.a2 + share;
    stamp(5);
    // ---- this rank's keys of b* above t*, and its ties ----
    if (want > 0) {
      if (fast) {
        const int ns = s.n_stage;
        for (int i0 = 0; i0 < ns; i0 += kThreads) {
          const int i = i0 + tid;
          const int k = i < ns ? s.st_key[i] : 0;
          const bool inb = i < ns && (k >> 5) == bs;
          const uint32_t t = take_ties(inb && (k & 31) == ls ? 1u : 0u, share, s);
          emit_pos(i < ns ? s.st_pos[i] : 0, (inb && (k & 31) > ls) || t);
        }
      } else if (staged) {
        const int ns = s.n_stage;
        for (int i0 = 0; i0 < ns; i0 += kThreads) {
          const int i = i0 + tid;
          const int e = i < ns ? s.st_pos[i] : 0;
          const int lw = e & 31;
          const uint32_t t = take_ties(i < ns && lw == ls ? 1u : 0u, share, s);
          emit_pos(e >> 5, (i < ns && lw > ls) || t);
        }
      } else {
        const int goal = s.a_r + want;  // n_out when this rank's selection is complete
        for_vectors(0, [&](int v, const Vec& x) {
          uint32_t up = 0, eq = 0;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const uint32_t k = x.key(j);
            const bool inb = (x.valid >> j & 1) && static_cast<int>(k >> 5) == bs;
            up |= inb && static_cast<int>(k & 31) > ls ? 1u << j : 0u;
            eq |= inb && static_cast<int>(k & 31) == ls ? 1u << j : 0u;
          }
          emit(p, row, v, up | take_ties(eq, share, s), s);
          // early stop once every wanted key is out (a stale read only delays it)
          const int done = __shfl_sync(0xFFFFFFFFu, *static_cast<volatile int*>(&s.n_out) >= goal ? 1 : 0, 0);
          return !done;
        });
      }
    }
  }
  __syncthreads();
  const int n_sel = s.n_out;
  int32_t* const out = p.out + static_cast<int64_t>(row) * kTopK;
  int32_t* const out_local = p.out_local + static_cast<int64_t>(row) * kTopK;
  for (int e = n_sel + tid; e < kTopK; e += kThreads) out[e] = -1, out_local[e] = -1;
  if (tid == 0) {
    p.out_lengths[row] = n_sel;
    p.fallback[row] = 0;
    if (row == 0) atomicAdd(&p.stats[3], static_cast<unsigned long long>(p.rows));
  }
  __syncthreads();
  stamp(6);
  if (tid == 0) p.counters[row] = c + 1;
}

template <int kNumRanks, int kTopK, int kThreads, bool kUsePDL>
__global__ void __launch_bounds__(kThreads, 1024 / kThreads) dcp_topk_fused_merge_kernel(const __grid_constant__ Params p) {
  __shared__ Smem s;
  device::PDLWaitPrimary<kUsePDL>();
  for (;;) {
    if (threadIdx.x == 0) {
      const int t = atomicAdd(p.queue, 1);
      if (t == p.rows + static_cast<int>(gridDim.x) - 1) atomicExch(p.queue, 0);  // the grid's last ticket: re-arm
      s.ticket = t;
    }
    __syncthreads();
    const int t = s.ticket;  // rewritten only after fused_row's last __syncthreads
    if (t >= p.rows) return;
    fused_row<kNumRanks, kTopK, kThreads, kUsePDL>(p, t, s);
  }
}

}  // namespace dcp_topk_fused

template <int64_t kNumRanks, int64_t kTopK, int64_t kThreads, bool kUsePDL>
struct DcpTopKFusedKernel {
  /// See dcp_topk_merge.py dcp_topk_fused.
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
      int64_t rank,
      int64_t span,
      int64_t slot,
      int64_t grid,
      tvm::ffi::Optional<tvm::ffi::TensorView> trace) {
    using namespace host;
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
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(queue);
    const auto rows = static_cast<int32_t>(R.unwrap());
    const auto max_rows = static_cast<int32_t>(M.unwrap());
    RuntimeCheck(rows <= max_rows, "dcp_topk_fused: rows ", rows, " > max_rows ", max_rows);
    RuntimeCheck(S.unwrap() % 8 == 0, "dcp_topk_fused: the logits stride must be a multiple of 8 (16-byte loads)");
    RuntimeCheck(logits.size(1) < (1 << 24), "dcp_topk_fused: local lengths must fit 24-bit counts");
    RuntimeCheck(slot >= kNumRanks * (dcp_topk_fused::kEx1 + dcp_topk_fused::kEx2), "dcp_topk_fused: row slot too small");
    RuntimeCheck(buffer.size(0) >= 2LL * max_rows * slot, "dcp_topk_fused: buffer too small");
    RuntimeCheck(page_table.size(0) >= rows, "dcp_topk_fused: page_table has fewer rows than ", rows);
    RuntimeCheck(mc != 0, "dcp_topk_fused: no multicast address");
    RuntimeCheck(!SGL_DCP_FUSED_TRACE || (trace.has_value() && trace.value().size(0) >= rows), "dcp_topk_fused: trace");
    RuntimeCheck(reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16 == 0, "dcp_topk_fused: logits not 16-byte aligned");
    if (rows == 0) return;
    static const int resident = [] {
      int nb = 0, dev = 0, sms = 0;
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &nb, dcp_topk_fused::dcp_topk_fused_merge_kernel<kNumRanks, kTopK, kThreads, kUsePDL>, static_cast<int>(kThreads), 0);
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
      return nb * sms;
    }();
    RuntimeCheck(resident >= 1, "dcp_topk_fused: no resident block");
    const auto params = dcp_topk_fused::Params{
        .buffer = static_cast<uint64_t*>(buffer.data_ptr()),
        .mc = reinterpret_cast<uint64_t*>(mc),
        .counters = static_cast<int64_t*>(counters.data_ptr()),
        .logits = static_cast<const bf16_t*>(logits.data_ptr()),
        .logits_stride = S.unwrap(),
        .local_lens = static_cast<const int32_t*>(local_lens.data_ptr()),
        .global_lens = static_cast<const int32_t*>(global_lens.data_ptr()),
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .page_table_stride = page_table.stride(0),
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
    };
    const int blocks = std::min({rows, resident, grid > 0 ? static_cast<int>(grid) : rows});
    LaunchKernel(blocks, static_cast<int>(kThreads), device_.unwrap())
        .enable_pdl(kUsePDL)(dcp_topk_fused::dcp_topk_fused_merge_kernel<kNumRanks, kTopK, kThreads, kUsePDL>, params);
  }
};

}  // namespace sglang
