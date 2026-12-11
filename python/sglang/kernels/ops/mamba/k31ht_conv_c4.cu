// K31HT_CONV_C4 v1.1 kernel (plain ASCII). The KDA conv accept-rollback (fused_conv_window_scatter_with_mask) as one CUDA copy kernel.
// dst conv_states [layers][slots][3][CONV] BF16 (entry contiguous), src dense intermediate windows [layers][rows][D][3][CONV] BF16 (entry
// contiguous). Per (request, layer) it copies src[l][src_idx][step] (3 x CONV) to dst[l][dst_idx], skipping step < 0 and out-of-range rows
// exactly as the Triton kernel (dst_idx >= 0 && dst_idx < dst_req_size && src_idx < src_req_size && step < src_step_size).
// Entries: c4_384 = 384 threads x 9 x 16 B = 55,296 B (CONV 9216, 24 heads a rank); c4_192 = 192 x 9 x 16 B = 27,648 B (CONV 4608, 12 heads).
// Pure copy, no synchronization: one CTA a (request, layer), all loads issued before the stores. ld.global.nc: src is written only by
// earlier grids on the stream (no PDL launch here) and never aliases dst. The *_mut entries copy the window of step + 1 (test plants only;
// k31ht_conv_c4.py never launches them).
typedef unsigned int u32;
struct __align__(16) v4 { u32 a, b, c, d; };
__device__ __forceinline__ v4 ldnc(const v4* p) {
  v4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.a), "=r"(r.b), "=r"(r.c), "=r"(r.d) : "l"(p) : "memory");  // memory: keep every load ahead of the stores (V x 16 B in flight)
  return r;
}
template <int NT, int V, int MUT, bool MAP, bool PUBLISH>
__device__ __forceinline__ void c4_body(const v4* __restrict__ src, v4* __restrict__ dst, const int* __restrict__ dst_idx, const int* __restrict__ step_idx,
                                        const int* __restrict__ src_idx, long long s_layer, long long s_req, long long s_step, long long d_layer, long long d_req,
                                        int src_req_size, int src_step_size, int dst_req_size,
                                        const long long* dst_map, long long* read_map, const int* logical_idx) {
  // strides in 16 B units; entry = NT * V vectors
  const int r = blockIdx.x;
  const long long l = blockIdx.y;
  long long st = step_idx[r];
  if (st < 0) return;
  const long long logical = dst_idx[r], si = src_idx[r];
  if (MAP && logical < 0) return;
  const long long di = MAP ? dst_map[logical] : dst_idx[r];
  if (!(di >= 0 && di < dst_req_size && si < src_req_size && st < src_step_size)) return;
  if (MUT && st + 1 < src_step_size) st += 1;  // MUTANT: the window of the next step (must FAIL the bitwise check)
  const v4* s = src + l * s_layer + si * s_req + st * s_step + threadIdx.x;
  v4* d = dst + l * d_layer + di * d_req + threadIdx.x;
  v4 x[V];
#pragma unroll
  for (int k = 0; k < V; k++) x[k] = ldnc(s + k * NT);
#pragma unroll
  for (int k = 0; k < V; k++) d[k * NT] = x[k];
  if constexpr (MAP || PUBLISH) {
    // The next forward follows this whole grid on the native stream.
    if (read_map != nullptr && l == 0 && threadIdx.x == 0) {
      const long long publish_slot = PUBLISH ? logical_idx[r] : logical;
      if (publish_slot > 0) read_map[publish_slot] = di;
    }
  }
}
#define C4ENT(name, NT, V, MUT, MAP, PUBLISH)                                                                                                                       \
  extern "C" __global__ void __launch_bounds__(NT) name(const v4* src, v4* dst, const int* dst_idx, const int* step_idx, const int* src_idx,      \
                                                        long long s_layer, long long s_req, long long s_step, long long d_layer, long long d_req,  \
                                                        int src_req_size, int src_step_size, int dst_req_size, const long long* dst_map, long long* read_map, const int* logical_idx) {                                   \
    c4_body<NT, V, MUT, MAP, PUBLISH>(src, dst, dst_idx, step_idx, src_idx, s_layer, s_req, s_step, d_layer, d_req, src_req_size, src_step_size, dst_req_size, dst_map, read_map, logical_idx); \
  }
C4ENT(c4_384, 384, 9, 0, false, false)
C4ENT(c4_384_mut, 384, 9, 1, false, false)
C4ENT(c4_192, 192, 9, 0, false, false)
C4ENT(c4_192_mut, 192, 9, 1, false, false)
C4ENT(c4_384_map, 384, 9, 0, true, false)
C4ENT(c4_192_map, 192, 9, 0, true, false)
C4ENT(c4_384_publish, 384, 9, 0, false, true)
C4ENT(c4_192_publish, 192, 9, 0, false, true)
