/*
 * H28 prefill slot compaction kernels (micro candidates).
 *   A: mark / scatter_remap  (same outputs as compact_selected_slots_device: ascending distinct slots, padding marks slot 0)
 *   B: fill_table / remap    (slot -> stage-row table from the requests' own page tables; no mark, no scan)
 * int32 only; indices are read as int4 (n % 4 == 0 and 16-byte aligned, checked on the host).
 */
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang {
namespace slot_compact {

constexpr int kThreads = 256;

__device__ __forceinline__ int32_t remap_one(int32_t idx, const int32_t* table, int32_t bias) {
  return idx < 0 ? -1 : __ldcg(table + idx) + bias;   // .cg: fetch the 32-B sector, not a 128-B L1 line (L1 hit rate is ~1%)
}

// ---- A1: marks[slot] = 1 (padding marks slot 0) -------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void mark_kernel(const int4* __restrict__ idx4, int32_t* __restrict__ marks, int64_t n4) {
  for (int64_t i = int64_t(blockIdx.x) * kThreads + threadIdx.x; i < n4; i += int64_t(gridDim.x) * kThreads) {
    int4 v = idx4[i];
    marks[v.x < 0 ? 0 : v.x] = 1;
    marks[v.y < 0 ? 0 : v.y] = 1;
    marks[v.z < 0 ? 0 : v.z] = 1;
    marks[v.w < 0 ? 0 : v.w] = 1;
  }
}

// ---- A3: grid.y == 0: slot domain (unique[rank] = slot); grid.y == 1: index domain (out = idx < 0 ? -1 : inclusive[idx] - 1) --
__global__ __launch_bounds__(kThreads) void scatter_remap_kernel(
    const int4* __restrict__ idx4, int4* __restrict__ out4, const int32_t* __restrict__ marks,
    const int32_t* __restrict__ inclusive, int32_t* __restrict__ unique, int64_t n4, int64_t num_slots, int64_t capacity) {
  if (blockIdx.y == 0) {
    for (int64_t s = int64_t(blockIdx.x) * kThreads + threadIdx.x; s < num_slots; s += int64_t(gridDim.x) * kThreads) {
      if (marks[s] != 0) {
        int64_t rank = int64_t(inclusive[s]) - 1;
        if (rank < capacity) unique[rank] = static_cast<int32_t>(s);
      }
    }
  } else {
    for (int64_t i = int64_t(blockIdx.x) * kThreads + threadIdx.x; i < n4; i += int64_t(gridDim.x) * kThreads) {
      int4 v = idx4[i], o;
      o.x = remap_one(v.x, inclusive, -1);
      o.y = remap_one(v.y, inclusive, -1);
      o.z = remap_one(v.z, inclusive, -1);
      o.w = remap_one(v.w, inclusive, -1);
      out4[i] = o;
    }
  }
}

// ---- B1: table[slot(req, pos)] = stage_row, rows[stage_row] = slot, stage_row = cu[req] + pos --------------------------
__global__ __launch_bounds__(kThreads) void fill_table_kernel(
    const int32_t* __restrict__ page_table, int64_t pt_stride, const int32_t* __restrict__ cu, int bs,
    int32_t* __restrict__ table, int32_t* __restrict__ rows, int64_t total) {
  for (int64_t t = int64_t(blockIdx.x) * kThreads + threadIdx.x; t < total; t += int64_t(gridDim.x) * kThreads) {
    int lo = 0, hi = bs;                       // largest r with cu[r] <= t
    while (lo + 1 < hi) {
      int mid = (lo + hi) >> 1;
      if (cu[mid] <= t) lo = mid; else hi = mid;
    }
    int32_t slot = page_table[int64_t(lo) * pt_stride + (t - cu[lo])];
    table[slot] = static_cast<int32_t>(t);
    rows[t] = slot;
  }
}

// ---- B3: out = idx < 0 ? -1 : table[idx] ---------------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void remap_kernel(const int4* __restrict__ idx4, int4* __restrict__ out4, const int32_t* __restrict__ table, int64_t n4) {
  for (int64_t i = int64_t(blockIdx.x) * kThreads + threadIdx.x; i < n4; i += int64_t(gridDim.x) * kThreads) {
    int4 v = idx4[i], o;
    o.x = remap_one(v.x, table, 0);
    o.y = remap_one(v.y, table, 0);
    o.z = remap_one(v.z, table, 0);
    o.w = remap_one(v.w, table, 0);
    out4[i] = o;
  }
}


// ======================= bitmap variant (A v2): 1.5 MB working set instead of a 47 MB int32 array ========================
// bits: uint32[W], W = ceil(num_slots / 32); incl = inclusive prefix of popc(bits[w]). rank(s) = #marked slots < s = incl[w] - popc(bits[w] >> (s & 31)).
__global__ __launch_bounds__(kThreads) void mark_bits_kernel(const int4* __restrict__ idx4, uint32_t* __restrict__ bits, int64_t n4) {
  for (int64_t i = int64_t(blockIdx.x) * kThreads + threadIdx.x; i < n4; i += int64_t(gridDim.x) * kThreads) {
    int4 v = idx4[i];
    int32_t a[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int32_t s = a[j] < 0 ? 0 : a[j];
      uint32_t m = 1u << (s & 31);
      if (!(__ldcg(reinterpret_cast<const int32_t*>(&bits[s >> 5])) & static_cast<int32_t>(m))) atomicOr(&bits[s >> 5], m);  // load first: duplicates (~40x here) skip the atomic
    }
  }
}

__global__ __launch_bounds__(kThreads) void popc_kernel(const uint32_t* __restrict__ bits, int32_t* __restrict__ counts, int64_t words) {
  for (int64_t w = int64_t(blockIdx.x) * kThreads + threadIdx.x; w < words; w += int64_t(gridDim.x) * kThreads) counts[w] = __popc(bits[w]);
}

__global__ __launch_bounds__(kThreads) void scatter_remap_bits_kernel(
    const int4* __restrict__ idx4, int4* __restrict__ out4, const uint32_t* __restrict__ bits, const int32_t* __restrict__ incl,
    int32_t* __restrict__ unique, int64_t n4, int64_t words, int64_t capacity) {
  if (blockIdx.y == 0) {
    for (int64_t w = int64_t(blockIdx.x) * kThreads + threadIdx.x; w < words; w += int64_t(gridDim.x) * kThreads) {
      uint32_t b = bits[w];
      int64_t rank = int64_t(incl[w]) - __popc(b);
      while (b) {
        int bit = __ffs(b) - 1;
        b &= b - 1;
        if (rank < capacity) unique[rank] = static_cast<int32_t>((w << 5) + bit);
        ++rank;
      }
    }
  } else {
    for (int64_t i = int64_t(blockIdx.x) * kThreads + threadIdx.x; i < n4; i += int64_t(gridDim.x) * kThreads) {
      int4 v = idx4[i], o;
      int32_t a[4] = {v.x, v.y, v.z, v.w}, r[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int32_t s = a[j];
        r[j] = s < 0 ? -1 : incl[s >> 5] - __popc(bits[s >> 5] >> (s & 31));
      }
      o.x = r[0]; o.y = r[1]; o.z = r[2]; o.w = r[3];
      out4[i] = o;
    }
  }
}

// packed entry per 32-slot word: {bits, inclusive count}; one 8-byte sector load per index in the remap
__global__ __launch_bounds__(kThreads) void pack_kernel(const uint32_t* __restrict__ bits, const int32_t* __restrict__ incl, uint2* __restrict__ table, int64_t words) {
  for (int64_t w = int64_t(blockIdx.x) * kThreads + threadIdx.x; w < words; w += int64_t(gridDim.x) * kThreads) table[w] = make_uint2(bits[w], static_cast<uint32_t>(incl[w]));
}

__global__ __launch_bounds__(kThreads) void scatter_remap_packed_kernel(
    const int4* __restrict__ idx4, int4* __restrict__ out4, const uint2* __restrict__ table, int32_t* __restrict__ unique,
    int64_t n4, int64_t words, int64_t capacity) {
  if (blockIdx.y == 0) {
    for (int64_t w = int64_t(blockIdx.x) * kThreads + threadIdx.x; w < words; w += int64_t(gridDim.x) * kThreads) {
      uint2 e = table[w];
      uint32_t b = e.x;
      int64_t rank = int64_t(e.y) - __popc(b);
      while (b) {
        int bit = __ffs(b) - 1;
        b &= b - 1;
        if (rank < capacity) unique[rank] = static_cast<int32_t>((w << 5) + bit);
        ++rank;
      }
    }
  } else {
    for (int64_t i = int64_t(blockIdx.x) * kThreads + threadIdx.x; i < n4; i += int64_t(gridDim.x) * kThreads) {
      int4 v = idx4[i], o;
      int32_t a[4] = {v.x, v.y, v.z, v.w}, r[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int32_t s = a[j];
        if (s < 0) { r[j] = -1; continue; }
        uint2 e = __ldcg(table + (s >> 5));
        r[j] = static_cast<int32_t>(e.y) - __popc(e.x >> (s & 31));
      }
      o.x = r[0]; o.y = r[1]; o.z = r[2]; o.w = r[3];
      out4[i] = o;
    }
  }
}

struct SlotCompact {
  static uint32_t blocks_for(int64_t work, uint32_t sm_count, int per_sm) {
    return static_cast<uint32_t>(std::max<int64_t>(1, std::min<int64_t>((work + kThreads - 1) / kThreads, int64_t(sm_count) * per_sm)));
  }
  static void check_idx(const tvm::ffi::TensorView& t, const char* what) {
    host::RuntimeCheck(t.numel() % 4 == 0 && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, what);
  }



  static void pack(tvm::ffi::TensorView bits, tvm::ffi::TensorView incl, tvm::ffi::TensorView table) {
    using namespace host;
    auto device = SymbolicDevice{}; device.set_options<kDLCUDA>();
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(bits);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(incl);
    RuntimeCheck(table.numel() >= 2 * bits.numel() && reinterpret_cast<uintptr_t>(table.data_ptr()) % 8 == 0, "slot_compact: pack table");
    static const uint32_t sm = runtime::get_sm_count(device.unwrap().device_id);
    int64_t words = bits.numel();
    LaunchKernel(blocks_for(words, sm, 4), kThreads, device.unwrap())(
        pack_kernel, reinterpret_cast<const uint32_t*>(bits.data_ptr()), static_cast<const int32_t*>(incl.data_ptr()),
        static_cast<uint2*>(table.data_ptr()), words);
  }

  static void scatter_remap_packed(tvm::ffi::TensorView idx, tvm::ffi::TensorView out, tvm::ffi::TensorView table,
                                   tvm::ffi::TensorView unique, int64_t capacity) {
    using namespace host;
    auto device = SymbolicDevice{}; device.set_options<kDLCUDA>();
    TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(idx);
    TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(out);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(unique);
    check_idx(idx, "slot_compact: indices must be 16-byte aligned, numel % 4 == 0");
    static const uint32_t sm = runtime::get_sm_count(device.unwrap().device_id);
    int64_t n4 = idx.numel() / 4, words = table.numel() / 2;
    uint32_t bx = blocks_for(std::max<int64_t>(n4, words), sm, 16);
    LaunchKernel(dim3(bx, 2), kThreads, device.unwrap())(
        scatter_remap_packed_kernel, static_cast<const int4*>(idx.data_ptr()), static_cast<int4*>(out.data_ptr()),
        static_cast<const uint2*>(table.data_ptr()), static_cast<int32_t*>(unique.data_ptr()), n4, words, capacity);
  }

  static void mark_bits(tvm::ffi::TensorView idx, tvm::ffi::TensorView bits) {
    using namespace host;
    auto device = SymbolicDevice{}; device.set_options<kDLCUDA>();
    TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(idx);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(bits);
    check_idx(idx, "slot_compact: indices must be 16-byte aligned, numel % 4 == 0");
    static const uint32_t sm = runtime::get_sm_count(device.unwrap().device_id);
    int64_t n4 = idx.numel() / 4;
    LaunchKernel(blocks_for(n4, sm, 16), kThreads, device.unwrap())(
        mark_bits_kernel, static_cast<const int4*>(idx.data_ptr()), reinterpret_cast<uint32_t*>(bits.data_ptr()), n4);
  }

  static void popc(tvm::ffi::TensorView bits, tvm::ffi::TensorView counts) {
    using namespace host;
    auto device = SymbolicDevice{}; device.set_options<kDLCUDA>();
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(bits);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(counts);
    static const uint32_t sm = runtime::get_sm_count(device.unwrap().device_id);
    int64_t words = bits.numel();
    LaunchKernel(blocks_for(words, sm, 4), kThreads, device.unwrap())(
        popc_kernel, reinterpret_cast<const uint32_t*>(bits.data_ptr()), static_cast<int32_t*>(counts.data_ptr()), words);
  }

  static void scatter_remap_bits(tvm::ffi::TensorView idx, tvm::ffi::TensorView out, tvm::ffi::TensorView bits,
                                 tvm::ffi::TensorView incl, tvm::ffi::TensorView unique, int64_t capacity) {
    using namespace host;
    auto device = SymbolicDevice{}; device.set_options<kDLCUDA>();
    TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(idx);
    TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(out);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(bits);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(incl);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(unique);
    check_idx(idx, "slot_compact: indices must be 16-byte aligned, numel % 4 == 0");
    static const uint32_t sm = runtime::get_sm_count(device.unwrap().device_id);
    int64_t n4 = idx.numel() / 4, words = bits.numel();
    uint32_t bx = blocks_for(std::max<int64_t>(n4, words), sm, 16);
    LaunchKernel(dim3(bx, 2), kThreads, device.unwrap())(
        scatter_remap_bits_kernel, static_cast<const int4*>(idx.data_ptr()), static_cast<int4*>(out.data_ptr()),
        reinterpret_cast<const uint32_t*>(bits.data_ptr()), static_cast<const int32_t*>(incl.data_ptr()),
        static_cast<int32_t*>(unique.data_ptr()), n4, words, capacity);
  }

  static void mark(tvm::ffi::TensorView idx, tvm::ffi::TensorView marks) {
    using namespace host;
    auto device = SymbolicDevice{}; device.set_options<kDLCUDA>();
    TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(idx);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(marks);
    check_idx(idx, "slot_compact: indices must be 16-byte aligned, numel % 4 == 0");
    static const uint32_t sm = runtime::get_sm_count(device.unwrap().device_id);
    int64_t n4 = idx.numel() / 4;
    LaunchKernel(blocks_for(n4, sm, 16), kThreads, device.unwrap())(
        mark_kernel, static_cast<const int4*>(idx.data_ptr()), static_cast<int32_t*>(marks.data_ptr()), n4);
  }

  static void scatter_remap(tvm::ffi::TensorView idx, tvm::ffi::TensorView out, tvm::ffi::TensorView marks,
                            tvm::ffi::TensorView inclusive, tvm::ffi::TensorView unique, int64_t capacity) {
    using namespace host;
    auto device = SymbolicDevice{}; device.set_options<kDLCUDA>();
    TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(idx);
    TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(out);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(marks);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(inclusive);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(unique);
    check_idx(idx, "slot_compact: indices must be 16-byte aligned, numel % 4 == 0");
    static const uint32_t sm = runtime::get_sm_count(device.unwrap().device_id);
    int64_t n4 = idx.numel() / 4, num_slots = marks.numel();
    uint32_t bx = blocks_for(std::max<int64_t>(n4, num_slots), sm, 16);
    LaunchKernel(dim3(bx, 2), kThreads, device.unwrap())(
        scatter_remap_kernel, static_cast<const int4*>(idx.data_ptr()), static_cast<int4*>(out.data_ptr()),
        static_cast<const int32_t*>(marks.data_ptr()), static_cast<const int32_t*>(inclusive.data_ptr()),
        static_cast<int32_t*>(unique.data_ptr()), n4, num_slots, capacity);
  }

  static void fill_table(tvm::ffi::TensorView page_table, tvm::ffi::TensorView cu, tvm::ffi::TensorView table,
                         tvm::ffi::TensorView rows, int64_t total) {
    using namespace host;
    auto device = SymbolicDevice{}; device.set_options<kDLCUDA>();
    auto bs = SymbolicSize{"bs"}; auto stride = SymbolicSize{"stride"};
    TensorMatcher({bs, -1}).with_strides({stride, 1}).with_dtype<int32_t>().with_device(device).verify(page_table);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(cu);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(table);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(rows);
    RuntimeCheck(cu.numel() == bs.unwrap() + 1 && rows.numel() >= total, "slot_compact: fill_table shapes");
    static const uint32_t sm = runtime::get_sm_count(device.unwrap().device_id);
    LaunchKernel(blocks_for(total, sm, 16), kThreads, device.unwrap())(
        fill_table_kernel, static_cast<const int32_t*>(page_table.data_ptr()), stride.unwrap(),
        static_cast<const int32_t*>(cu.data_ptr()), static_cast<int>(bs.unwrap()), static_cast<int32_t*>(table.data_ptr()),
        static_cast<int32_t*>(rows.data_ptr()), total);
  }

  static void remap(tvm::ffi::TensorView idx, tvm::ffi::TensorView out, tvm::ffi::TensorView table) {
    using namespace host;
    auto device = SymbolicDevice{}; device.set_options<kDLCUDA>();
    TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(idx);
    TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(out);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(table);
    check_idx(idx, "slot_compact: indices must be 16-byte aligned, numel % 4 == 0");
    static const uint32_t sm = runtime::get_sm_count(device.unwrap().device_id);
    int64_t n4 = idx.numel() / 4;
    LaunchKernel(blocks_for(n4, sm, 16), kThreads, device.unwrap())(
        remap_kernel, static_cast<const int4*>(idx.data_ptr()), static_cast<int4*>(out.data_ptr()),
        static_cast<const int32_t*>(table.data_ptr()), n4);
  }
};

}  // namespace slot_compact
}  // namespace sglang
