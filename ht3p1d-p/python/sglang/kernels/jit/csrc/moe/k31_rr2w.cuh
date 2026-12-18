// k31_rr2w.cuh v0.1 (prefill-k PFKG336.8, 12-05 PST, Claude Code; plain ASCII; VR200 internal; RIG ONLY until booked). K31PF RR2: a
// warp-a-row MoE router for the K3.1 served shape (896 experts, top-16, fp32 scores, sorted=False), returning the same bytes as the served
// route_radix_kernel<kUsePDL, float> (moe/route_radix.cuh 05dc3969): winners = top-16 by (biased key desc, id asc) in expert-id order,
// weight = raw sigmoid of the winner renormalized by the sequential fp32 sum in that order. Kernel = rr2w v0.4 (kit/rr2m3/rr2w.cu
// 6fc7ce60), variant fixed by the K31_RR2_* defines below (chosen by rr2m2 / rr2m3, GPU-only timing vs the served kernel, byte-exact on
// 616 cells x 11 input kinds). Default OFF: only k31_pf_rr2.py loads it, and only when K31PF_RR2=1 (patched moe_route_radix.route_radix).
// PDL as served: PDLWaitPrimary before the first global load, PDLTriggerSecondary after the row loop.
// K31_RR2_PLANT (unit only, never set in a served build; k31_pf_rr2.module_planted builds a separately named module): 1 radix-path
// tie-break takes the largest ids; 2 renorm sum in reverse slot order (both paths); 3 fast-path tie-break takes the largest ids.
#pragma once

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck
#include <sgl_kernel/type.cuh>   // For fp32_t
#include <sgl_kernel/utils.cuh>  // For LaunchKernel, PDL helpers

#include <tvm/ffi/container/tensor.h>

#include <cuda_runtime.h>
#include <cstdint>

#ifndef K31_RR2_PLANT
#define K31_RR2_PLANT 0
#endif

// Variant (fixed): cfpfb2 = candidate filter + next-row register prefetch, __launch_bounds__(256, 2). rr2m2 / rr2m3 (M, GPU-only, same GPU):
// 16K rows 18.9-19.0 us vs served 40.1; out-of-line fallback and L2 prefetch variants were not faster (rr2m3). OOL / L2PF compile out.
#define RR2_CF 1
#define RR2_PF 1
#define RR2_OOL 0
#define RR2_L2PF 0
#define RR2_MINB 2
#if RR2_MINB > 0
#define RR2_LB __launch_bounds__(256, RR2_MINB)
#else
#define RR2_LB __launch_bounds__(256)
#endif


namespace sglang {

namespace k31_rr2 {
constexpr int kJ = 7;
constexpr unsigned kFull = 0xFFFFFFFFu;
constexpr uint32_t kCMax = 64u;

__device__ __forceinline__ float sigmoid_match(float x) { return __fdividef(1.0f, 1.0f + __expf(-x)); }
__device__ __forceinline__ float nan_floor(float x) { return (x == x) ? x : -1e30f; }
__device__ __forceinline__ uint32_t biased_to_key(float biased) {
    if (biased == 0.0f) biased = 0.0f;
    uint32_t u = __float_as_uint(biased);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ unsigned lanemask_lt() {
    unsigned m;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
    return m;
}
__device__ __forceinline__ float comp(const float4& v, int c) { return c == 0 ? v.x : (c == 1 ? v.y : (c == 2 ? v.z : v.w)); }

// v0.2 radix path for one row (unchanged text; body indented as in v0.3). key = the row's keys, src = the row (float4), outputs row-offset.
__device__ __forceinline__ void radix_body(const uint32_t (&key)[kJ][4], const float4* src, float* __restrict__ ow, int* __restrict__ oi,
                                           uint32_t* hist, int* wid, float* wact, int lane, unsigned lt, float scale, int renorm,
                                           int apply, int mut) {
    {
        // ---- v0.2 radix path (unchanged) ----
        uint32_t onm = (1u << 28) - 1u;  // bit 4 * j + c: still active
        uint32_t a = kFull, o = 0u;
#pragma unroll
        for (int j = 0; j < kJ; ++j) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                a &= key[j][c];
                o |= key[j][c];
            }
        }
        a = __reduce_and_sync(kFull, a);
        o = __reduce_or_sync(kFull, o);
        const uint32_t diff = a ^ o;
        uint32_t threshold, emask;
        uint32_t topk = 16u, total = 896u;
        bool take_all = false;
        if (diff == 0u) {
            threshold = a;
            emask = kFull;
        } else {
            const int p = 31 - __clz(diff);
            const uint32_t hm = ~((2u << p) - 1u);  // bits above p (p = 31: 0)
            threshold = a & hm;
            emask = hm;
            int top = p;
#pragma unroll 1
            while (top >= 0) {
                const int w = top >= 7 ? 8 : top + 1;
                const int sh = top - w + 1;
                const uint32_t dm = (1u << w) - 1u;
                uint4* h4 = reinterpret_cast<uint4*>(hist);
                h4[(31 - lane) * 2] = make_uint4(0u, 0u, 0u, 0u);
                h4[(31 - lane) * 2 + 1] = make_uint4(0u, 0u, 0u, 0u);
                __syncwarp();
#pragma unroll
                for (int j = 0; j < kJ; ++j) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if ((onm >> (4 * j + c)) & 1u) atomicAdd(&hist[(key[j][c] >> sh) & dm], 1u);
                    }
                }
                __syncwarp();
                // lane l owns bins [8 * (31 - l), 8 * (31 - l) + 8): lane 0 holds the highest bins
                const uint4 g0 = h4[(31 - lane) * 2];
                const uint4 g1 = h4[(31 - lane) * 2 + 1];
                const uint32_t hb[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
                uint32_t loc = 0u;
#pragma unroll
                for (int b = 0; b < 8; ++b) loc += hb[b];
                uint32_t inc = loc;
#pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    const uint32_t t = __shfl_up_sync(kFull, inc, d);
                    if (lane >= d) inc += t;
                }
                uint32_t above = inc - loc;  // active keys in bins above my group
                int found = -1;
                uint32_t f_above = 0u, f_eq = 0u;
#pragma unroll
                for (int b = 7; b >= 0; --b) {
                    const uint32_t h = hb[b];
                    if (found < 0 && above < topk && above + h >= topk) {
                        found = b;
                        f_above = above;
                        f_eq = h;
                    }
                    above += h;
                }
                const unsigned bal = __ballot_sync(kFull, found >= 0);
                const int srcl = __ffs(bal) - 1;
                const uint32_t split = __shfl_sync(kFull, static_cast<uint32_t>(8 * (31 - lane) + found), srcl);
                f_above = __shfl_sync(kFull, f_above, srcl);
                f_eq = __shfl_sync(kFull, f_eq, srcl);
                threshold |= split << sh;
                emask |= dm << sh;
#pragma unroll
                for (int j = 0; j < kJ; ++j) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (((key[j][c] >> sh) & dm) != split) onm &= ~(1u << (4 * j + c));
                    }
                }
                total = f_eq;
                topk -= f_above;
                if (topk == total) {
                    take_all = true;
                    break;
                }
                top = sh - 1;
            }
        }
        // selection: strict winners (examined bits above the prefix) + the equal set (all, or the topk smallest ids)
        uint32_t selm = 0u;  // bit 4 * j + c: selected
        if (take_all) {
#pragma unroll
            for (int j = 0; j < kJ; ++j) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (((onm >> (4 * j + c)) & 1u) || ((key[j][c] & emask) > threshold)) selm |= 1u << (4 * j + c);
                }
            }
        } else {
            uint32_t base = 0u;
#pragma unroll
            for (int j = 0; j < kJ; ++j) {
                unsigned bj[4];
                uint32_t below = 0u, tot = 0u;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    bj[c] = __ballot_sync(kFull, (onm >> (4 * j + c)) & 1u);
                    below += __popc(bj[c] & lt);
                    tot += __popc(bj[c]);
                }
                uint32_t own = 0u;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t r = base + below + own;
                    const bool onb = (onm >> (4 * j + c)) & 1u;
                    const bool eq = onb && (mut == 1 ? (r >= total - topk) : (r < topk));
                    if (onb) ++own;
                    if (eq || ((key[j][c] & emask) > threshold)) selm |= 1u << (4 * j + c);
                }
                base += tot;
            }
        }
        // compaction in expert-id order
        {
            uint32_t base = 0u;
#pragma unroll
            for (int j = 0; j < kJ; ++j) {
                unsigned bj[4];
                uint32_t below = 0u, tot = 0u;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    bj[c] = __ballot_sync(kFull, (selm >> (4 * j + c)) & 1u);
                    below += __popc(bj[c] & lt);
                    tot += __popc(bj[c]);
                }
                uint32_t own = 0u;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if ((selm >> (4 * j + c)) & 1u) {
                        const uint32_t slot = base + below + own;
                        if (slot < 16u) {
                            wid[slot] = 4 * (j * 32 + lane) + c;
                            wact[slot] = sigmoid_match(comp(src[j * 32 + lane], c));  // same op on the same input: the served act bits
                        }
                        ++own;
                    }
                }
                base += tot;
            }
        }
        __syncwarp();
        if (lane < 16) {
            float sum = 0.f;
            if (mut == 2) {
#pragma unroll
                for (int i = 15; i >= 0; --i) sum += wact[i];
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) sum += wact[i];
            }
            float w = wact[lane];
            const float norm = (sum > 0.0f) ? sum : 1.0f;
            if (renorm) w = w / norm;
            if (apply) w = w * scale;
            ow[lane] = w;
            oi[lane] = wid[lane];
        }
        __syncwarp();
    }
}

#if RR2_OOL
__device__ __noinline__ void radix_ool(const float* __restrict__ rowp, const float* __restrict__ bias, float* __restrict__ ow,
                                       int* __restrict__ oi, uint32_t* hist, int* wid, float* wact, int lane, unsigned lt, float scale,
                                       int renorm, int apply, int mut) {
    const float4* src = reinterpret_cast<const float4*>(rowp);
    uint32_t key[kJ][4];
#pragma unroll
    for (int j = 0; j < kJ; ++j) {
        const float4 xj = src[j * 32 + lane];
        const float4 bv = __ldg(reinterpret_cast<const float4*>(bias) + j * 32 + lane);
#pragma unroll
        for (int c = 0; c < 4; ++c) key[j][c] = biased_to_key(nan_floor(sigmoid_match(comp(xj, c)) + comp(bv, c)));
    }
    radix_body(key, src, ow, oi, hist, wid, wact, lane, lt, scale, renorm, apply, mut);
}
#endif

struct Rr2wParams {
    const float* __restrict__ scores;
    const float* __restrict__ bias;
    float* __restrict__ out_w;
    int* __restrict__ out_i;
    int M;
    long long s_stride;
    long long w_stride;
    long long i_stride;
    float scale;
    int renorm;
    int apply;
};

template <bool kUsePDL>
__global__ void RR2_LB k31_rr2w_kernel(const __grid_constant__ Rr2wParams prm) {
    using namespace device;
    const float* __restrict__ scores = prm.scores;
    const float* __restrict__ bias = prm.bias;
    float* __restrict__ out_w = prm.out_w;
    int* __restrict__ out_i = prm.out_i;
    const int M = prm.M;
    const long long s_stride = prm.s_stride, w_stride = prm.w_stride, i_stride = prm.i_stride;
    const float scale = prm.scale;
    const int renorm = prm.renorm, apply = prm.apply;
    constexpr int mut = K31_RR2_PLANT;  // 0 in every served build (see the header)
    // Scores and bias may come from the kernels just before this one: wait before the first global load (as the served kernel).
    PDLWaitPrimary<kUsePDL>();
    __shared__ __align__(16) uint32_t hist_all[8][256];
    __shared__ int wid_all[8][16];
    __shared__ float wact_all[8][16];
#if RR2_CF
    __shared__ unsigned long long cand_all[8][kCMax];
    __shared__ int sid_all[8][16];
#endif
    const int lane = threadIdx.x & 31;
    const int wv = threadIdx.x >> 5;
    uint32_t* hist = hist_all[wv];
    int* wid = wid_all[wv];
    float* wact = wact_all[wv];
    const int warps_total = gridDim.x * 8;
    const unsigned lt = lanemask_lt();

    int row = blockIdx.x * 8 + wv;
#if RR2_PF
    float4 xv[kJ];
    if (row < M) {
        const float4* src0 = reinterpret_cast<const float4*>(scores + static_cast<long long>(row) * s_stride);
#pragma unroll
        for (int j = 0; j < kJ; ++j) xv[j] = src0[j * 32 + lane];
    }
#endif
    for (; row < M; row += warps_total) {
        const float* rowp = scores + static_cast<long long>(row) * s_stride;
        const float4* src = reinterpret_cast<const float4*>(rowp);
#if !RR2_PF
        float4 xv[kJ];
#pragma unroll
        for (int j = 0; j < kJ; ++j) xv[j] = src[j * 32 + lane];
#endif
        uint32_t key[kJ][4];
#pragma unroll
        for (int j = 0; j < kJ; ++j) {
            const float4 bv = __ldg(reinterpret_cast<const float4*>(bias) + j * 32 + lane);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float s = sigmoid_match(comp(xv[j], c));
                key[j][c] = biased_to_key(nan_floor(s + comp(bv, c)));
            }
        }
#if RR2_PF
        {
            const int nrow = row + warps_total;
            if (nrow < M) {
                const float4* nsrc = reinterpret_cast<const float4*>(scores + static_cast<long long>(nrow) * s_stride);
#pragma unroll
                for (int j = 0; j < kJ; ++j) xv[j] = nsrc[j * 32 + lane];
            }
        }
#endif
#if RR2_L2PF
        if (lane < 28) {
            const int r2 = row + 2 * warps_total;
            if (r2 < M) asm volatile("prefetch.global.L2 [%0];" ::"l"(scores + static_cast<long long>(r2) * s_stride + lane * 32));
        }
#endif
        bool done = false;
#if RR2_CF
        {
            uint32_t lmax = 0u;
#pragma unroll
            for (int j = 0; j < kJ; ++j) {
#pragma unroll
                for (int c = 0; c < 4; ++c) lmax = max(lmax, key[j][c]);
            }
            // bitonic sort (ascending across lanes) of the 32 lane maxima: lane 31 the largest, lane 16 the 16th largest
            uint32_t v = lmax;
#pragma unroll
            for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
                for (int jj = k >> 1; jj > 0; jj >>= 1) {
                    const uint32_t pv = __shfl_xor_sync(kFull, v, jj);
                    const bool up = (lane & k) == 0;
                    const bool lower = (lane & jj) == 0;
                    v = (lower == up) ? min(v, pv) : max(v, pv);
                }
            }
            const uint32_t t0 = __shfl_sync(kFull, v, 16);
            uint32_t cm = 0u;
#pragma unroll
            for (int j = 0; j < kJ; ++j) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (key[j][c] >= t0) cm |= 1u << (4 * j + c);
                }
            }
            const uint32_t nl = __popc(cm);
            uint32_t inc = nl;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const uint32_t t = __shfl_up_sync(kFull, inc, d);
                if (lane >= d) inc += t;
            }
            const uint32_t C = __shfl_sync(kFull, inc, 31);
            if (C >= 16u && C <= kCMax) {  // warp-uniform
                unsigned long long* cand = cand_all[wv];
                int* sid = sid_all[wv];
                uint32_t pos = inc - nl;
#pragma unroll
                for (int j = 0; j < kJ; ++j) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if ((cm >> (4 * j + c)) & 1u) {
                            const uint32_t id = static_cast<uint32_t>(4 * (j * 32 + lane) + c);
                            cand[pos] = (static_cast<unsigned long long>(key[j][c]) << 32) | (mut == 3 ? id : (1023u - id));
                            ++pos;
                        }
                    }
                }
                __syncwarp();
                const uint32_t ul = static_cast<uint32_t>(lane);
                const unsigned long long e0 = (ul < C) ? cand[ul] : 0ull;
                const unsigned long long e1 = (ul + 32u < C) ? cand[ul + 32u] : 0ull;
                uint32_t r0 = 0u, r1 = 0u;
                if (C <= 32u) {
#pragma unroll 4
                    for (uint32_t q = 0; q < C; ++q) r0 += (cand[q] > e0) ? 1u : 0u;
                } else {
#pragma unroll 4
                    for (uint32_t q = 0; q < C; ++q) {
                        const unsigned long long cq = cand[q];
                        r0 += (cq > e0) ? 1u : 0u;
                        r1 += (cq > e1) ? 1u : 0u;
                    }
                }
                const uint32_t lo0 = static_cast<uint32_t>(e0), lo1 = static_cast<uint32_t>(e1);
                if (ul < C && r0 < 16u) wid[r0] = static_cast<int>(mut == 3 ? lo0 : 1023u - lo0);
                if (ul + 32u < C && r1 < 16u) wid[r1] = static_cast<int>(mut == 3 ? lo1 : 1023u - lo1);
                __syncwarp();
                const int myid = wid[lane & 15];
                int p2 = 0;
#pragma unroll
                for (int q = 0; q < 16; ++q) p2 += (wid[q] < myid) ? 1 : 0;
                if (lane < 16) sid[p2] = myid;
                __syncwarp();
                const int oid = sid[lane & 15];
                const float act = sigmoid_match(rowp[oid]);  // same op on the same input: the served act bits
                float sum = 0.f;
                if (mut == 2) {
#pragma unroll
                    for (int q = 15; q >= 0; --q) sum += __shfl_sync(kFull, act, q);
                } else {
#pragma unroll
                    for (int q = 0; q < 16; ++q) sum += __shfl_sync(kFull, act, q);
                }
                float w = act;
                const float norm = (sum > 0.0f) ? sum : 1.0f;
                if (renorm) w = w / norm;
                if (apply) w = w * scale;
                if (lane < 16) {
                    out_w[static_cast<long long>(row) * w_stride + lane] = w;
                    out_i[static_cast<long long>(row) * i_stride + lane] = oid;
                }
                __syncwarp();
                done = true;
            }
        }
#endif
        if (done) continue;
        // ---- radix fallback (v0.2 path) ----
#if RR2_OOL
        radix_ool(rowp, bias, out_w + static_cast<long long>(row) * w_stride, out_i + static_cast<long long>(row) * i_stride, hist, wid,
                  wact, lane, lt, scale, renorm, apply, mut);
#else
        radix_body(key, src, out_w + static_cast<long long>(row) * w_stride, out_i + static_cast<long long>(row) * i_stride, hist, wid,
                   wact, lane, lt, scale, renorm, apply, mut);
#endif
    }
    PDLTriggerSecondary<kUsePDL>();
}

}  // namespace k31_rr2

template <bool kUsePDL>
struct K31Rr2wKernel {
    static void run(const tvm::ffi::TensorView scores, const tvm::ffi::TensorView bias, const tvm::ffi::TensorView out_w,
                    const tvm::ffi::TensorView out_i, int64_t topk, double routed_scaling_factor, bool renormalize, bool apply_scale) {
        using namespace host;
        auto M_ = SymbolicSize{"num_tokens"};
        auto N_ = SymbolicSize{"num_experts"};
        auto K_ = SymbolicSize{"topk"};
        auto device = SymbolicDevice{};
        device.set_options<kDLCUDA>();
        TensorMatcher({M_, N_}).with_dtype<fp32_t>().with_device(device).with_strides({-1, 1}).verify(scores);
        TensorMatcher({N_}).with_dtype<fp32_t>().with_device(device).verify(bias);
        TensorMatcher({M_, K_}).with_dtype<fp32_t>().with_device(device).verify(out_w);
        TensorMatcher({M_, K_}).with_dtype<int32_t>().with_device(device).verify(out_i);
        RuntimeCheck(N_.unwrap() == 896 && K_.unwrap() == 16 && topk == 16, "k31_rr2w is specialized for N=896, K=16");
        RuntimeCheck(scores.stride(0) % 4 == 0, "k31_rr2w: scores row stride must be a multiple of 4");
        RuntimeCheck(out_w.stride(1) == 1 && out_i.stride(1) == 1, "k31_rr2w: outputs must be row-contiguous");
        const auto M = static_cast<int>(M_.unwrap());
        if (M == 0) return;
        const auto dev = device.unwrap();
        static int cap[64] = {0};  // resident CTAs on the whole GPU (occupancy x SMs), per device id
        const int di = static_cast<int>(dev.device_id);
        RuntimeCheck(di >= 0 && di < 64, "k31_rr2w: device id out of range");
        if (cap[di] == 0) {
            int sms = 0, nb = 0;
            RuntimeCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, di) == cudaSuccess, "k31_rr2w: SM count");
            RuntimeCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k31_rr2::k31_rr2w_kernel<kUsePDL>, 256, 0) == cudaSuccess,
                         "k31_rr2w: occupancy");
            cap[di] = (nb > 0 ? nb : 1) * sms;
        }
        const int rows_grid = (M + 7) / 8;
        const int grid = rows_grid < cap[di] ? rows_grid : cap[di];
        const auto prm = k31_rr2::Rr2wParams{static_cast<const float*>(scores.data_ptr()),
                                             static_cast<const float*>(bias.data_ptr()),
                                             static_cast<float*>(out_w.data_ptr()),
                                             static_cast<int*>(out_i.data_ptr()),
                                             M,
                                             static_cast<long long>(scores.stride(0)),
                                             static_cast<long long>(out_w.stride(0)),
                                             static_cast<long long>(out_i.stride(0)),
                                             static_cast<float>(routed_scaling_factor),
                                             renormalize ? 1 : 0,
                                             apply_scale ? 1 : 0};
        LaunchKernel(static_cast<uint32_t>(grid), 256, dev).enable_pdl(kUsePDL)(k31_rr2::k31_rr2w_kernel<kUsePDL>, prm);
    }
};

}  // namespace sglang
