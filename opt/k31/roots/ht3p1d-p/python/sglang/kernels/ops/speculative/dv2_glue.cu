// dv2 D3e: the v2 corrector's window glue as single kernels (lane dv2, 11-23; VR200 internal). Each kernel moves or computes exactly the
// values of the torch chain it replaces (bitwise class: integer index math, BF16 row copies, zero fill), so its unit compares bytes.
//
//   cwin_gather : CorrectorContext.gather (13 torch kernels, ~24 us on the c1 critical path, TP-0 trace): for request b and
//                 window row w, pos = anchor_b - W + w, valid = pos >= min_pos[req_b], row = 1 + req_b * W + (pos mod W) (non-negative
//                 remainder, as torch.remainder), ctx[b, w] = valid ? kv[row] : 0, valid[b, w] = valid.
//   cwin_vlocs  : CorrectorContext.verify_locs (11 torch kernels): keep = (s < end_b) & (s >= end_b - span), out = keep ? row(pos) : 0.
//   cwin_store  : CorrectorContext.write after project_context (torch.stack + index_put): kv[loc_n, j] = src_j[n] for loc_n != 0. Row 0
//                 is the ring's dummy row (every gathered row is >= 1); the torch write sends every dropped position there, this kernel
//                 skips them (row 0 is never read).
// Window rings only with dcp 1 and rows_per_req == W (the corrector window ring); the module declines anything else.

#include <cstdint>
#include <cuda_runtime.h>

// Unit-only planted mutants (the unit builds them with -DDV2_GLUE_MUT=k; no served build defines it): 1 gather validity '>' for '>=',
// 2 verify keep bound '>' for '>=', 3 store writes block j from source nblk - 1 - j.
#ifndef DV2_GLUE_MUT
#define DV2_GLUE_MUT 0
#endif

namespace {

__device__ __forceinline__ int64_t ld_idx(const void* p, int is64, int64_t i) {
  return is64 ? reinterpret_cast<const int64_t*>(p)[i] : (int64_t)reinterpret_cast<const int32_t*>(p)[i];
}

__device__ __forceinline__ int64_t ring_row(int64_t req, int64_t pos, int W) {
  int64_t m = pos % W;
  if (m < 0) m += W;
  return 1 + req * W + m;
}

// one thread a 16 B chunk of a context row; vpr = row bytes / 16 (row = NBLK x 2D BF16)
__global__ void cwin_gather_k(const uint4* __restrict__ kv, int vpr, const int32_t* __restrict__ min_pos, const void* req, int req64,
                              const void* pos, int pos64, long long pos_stride, int W, int B, uint4* __restrict__ ctx,
                              uint8_t* __restrict__ valid) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)B * W * vpr) return;
  const int v = (int)(i % vpr);
  const long long rw = i / vpr;
  const int w = (int)(rw % W), b = (int)(rw / W);
  const int64_t r = ld_idx(req, req64, b);
  const int64_t p = ld_idx(pos, pos64, (int64_t)b * pos_stride) - W + w;
  const bool ok = (DV2_GLUE_MUT == 1) ? (p > (int64_t)min_pos[r]) : (p >= (int64_t)min_pos[r]);
  if (v == 0) valid[rw] = ok ? 1 : 0;
  uint4 val = make_uint4(0u, 0u, 0u, 0u);
  if (ok) val = __ldg(kv + ring_row(r, p, W) * vpr + v);
  ctx[i] = val;
}

__global__ void cwin_vlocs_k(const void* req, int req64, const void* pos, int pos64, const void* commit, int commit64, int B, int L,
                             int W, int span, int64_t* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= B * L) return;
  const int b = i / L, s = i % L;
  const int64_t end = ld_idx(commit, commit64, b);
  const bool keep = ((int64_t)s < end) && ((DV2_GLUE_MUT == 2) ? ((int64_t)s > end - span) : ((int64_t)s >= end - span));
  out[i] = keep ? ring_row(ld_idx(req, req64, b), ld_idx(pos, pos64, i), W) : 0;
}

struct Srcs {
  const uint4* p[4];
};

// one thread a 16 B chunk of (row n, block j); vpb = 2D BF16 / 16 B; src_vstride = a source row's stride in 16 B units
__global__ void cwin_store_k(uint4* __restrict__ kv, int vpb, int nblk, const int64_t* __restrict__ locs, int N, Srcs srcs,
                             long long src_vstride) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)N * nblk * vpb) return;
  const int v = (int)(i % vpb);
  const int j = (int)((i / vpb) % nblk);
  const int n = (int)(i / ((long long)vpb * nblk));
  const int64_t loc = locs[n];
  if (loc == 0) return;
  const int js = (DV2_GLUE_MUT == 3) ? nblk - 1 - j : j;
  kv[(loc * nblk + j) * vpb + v] = __ldg(srcs.p[js] + (long long)n * src_vstride + v);
}

inline int blocks_for(long long n, int t) { return (int)((n + t - 1) / t); }

}  // namespace

extern "C" {

int dv2_glue_version() { return 1; }
int dv2_glue_mut() { return DV2_GLUE_MUT; }

int cwin_gather(const void* kv, int row_bytes, const void* min_pos, const void* req, int req64, const void* pos, int pos64,
                long long pos_stride, int W, int B, void* ctx, void* valid, void* stream) {
  if (row_bytes % 16 || B <= 0 || W <= 0) return 1;
  const int vpr = row_bytes / 16;
  const long long n = (long long)B * W * vpr;
  cwin_gather_k<<<blocks_for(n, 256), 256, 0, (cudaStream_t)stream>>>(
      (const uint4*)kv, vpr, (const int32_t*)min_pos, req, req64, pos, pos64, pos_stride, W, B, (uint4*)ctx, (uint8_t*)valid);
  return (int)cudaGetLastError();
}

int cwin_vlocs(const void* req, int req64, const void* pos, int pos64, const void* commit, int commit64, int B, int L, int W,
               int span, void* out, void* stream) {
  if (B <= 0 || L <= 0) return 1;
  cwin_vlocs_k<<<blocks_for((long long)B * L, 128), 128, 0, (cudaStream_t)stream>>>(req, req64, pos, pos64, commit, commit64, B, L, W,
                                                                                      span, (int64_t*)out);
  return (int)cudaGetLastError();
}

int cwin_store(void* kv, int blk_bytes, int nblk, const void* locs, int N, const void* s0, const void* s1, const void* s2,
               const void* s3, long long src_row_bytes, void* stream) {
  if (blk_bytes % 16 || src_row_bytes % 16 || nblk < 1 || nblk > 4 || N <= 0) return 1;
  Srcs s;
  s.p[0] = (const uint4*)s0; s.p[1] = (const uint4*)s1; s.p[2] = (const uint4*)s2; s.p[3] = (const uint4*)s3;
  const int vpb = blk_bytes / 16;
  const long long n = (long long)N * nblk * vpb;
  cwin_store_k<<<blocks_for(n, 256), 256, 0, (cudaStream_t)stream>>>((uint4*)kv, vpb, nblk, (const int64_t*)locs, N, s,
                                                                      src_row_bytes / 16);
  return (int)cudaGetLastError();
}

}  // extern "C"
