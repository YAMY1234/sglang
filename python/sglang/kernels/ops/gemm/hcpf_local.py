"""DEP1 (SGLANG_Q38_DEP1): the decode MoE finalize + gated shared add of a MoE whose experts are all local (the EP1
draft MoE, srt/layers/moe/q38_dep1.py), with or without LLHC2's HC write-back fold, and no exchange.

It is hcpf_kern's hcpf_finalize_kernel at one rank: the same rank-local finalize (all_reduce_fusion.cuh finalize_vec,
kHasShared + kGatedShared: fp32 top-k sum, bf16 round, fma with the gated shared row, bf16 round) and, with the fold,
the same write-back epilogue (gate, combined, y_w, per-warp sums of squares in the [rows, 10, 4] layout), without the
push / poll / reduce of the TP4 all-reduce: y is the rank-local row itself. Against the TP4 kernel this is the Q2 class
(the routed sum and the shared expert's K are summed whole instead of as 4 bf16-rounded rank partials).

CUDA C++ (AGENT-COMMON kernel-language exception, DEP1): a one-rank instantiation of the served CUDA kernel, so the
finalize and epilogue arithmetic stay the served code's (same helpers, same contraction).
"""
from __future__ import annotations

import hashlib
import os

import torch

H = 2560
HC = 4
NPP = 10  # ss slots: 5 blocks x 2 warps of 64-thread blocks (hcpf_kern.NPP)

_CUDA = r"""
namespace sglang {

template <typename WeightT>
struct Dep1FinParams {
  bf16_t* out;                // [T, H] y
  const bf16_t* gemm2;        // [P, H] permuted FC2 rows (or the finalized y at top-k 1)
  const int32_t* idx;         // [T * kTopK], -1 = dropped slot
  const WeightT* weights;     // [T, kTopK]
  const bf16_t* shared;       // [T, H] the shared expert's whole output (TP1)
  const float* shared_gate;   // [T] fp32 sigmoid
  uint32_t num_tokens;
  const bf16_t* residual;     // kFold: [T, 4 * H] the streams the write-back adds to
  const float* part;          // kFold: [T, kNpin, 4] gate partials of the read this write-back closes
  const bf16_t* norm_weight;  // kFold: [4 * H] the next read's hc_norm
  bf16_t* combined;           // kFold: [T, 4 * H]
  bf16_t* yw;                 // kFold: [T, 4 * H] bf16(combined * (1 + w))
  float* ss;                  // kFold: [T, kNpp, 4] per-warp sums of combined^2
};

// all_reduce_fusion.cuh finalize_vec<kHasShared = true, kGatedShared = true> (the caller has waited on PDL).
template <uint32_t kHiddenDim, uint32_t kTopK, typename WeightT>
SGL_DEVICE StageVec dep1_finalize_vec(const Dep1FinParams<WeightT>& params, uint32_t token, uint32_t hvec) {
  using namespace device;
  const auto* idx = params.idx + static_cast<int64_t>(token) * kTopK;
  const auto* weights = params.weights + static_cast<int64_t>(token) * kTopK;
  int32_t rows[kTopK];
  WeightT w[kTopK];
#pragma unroll
  for (uint32_t k = 0; k < kTopK; ++k) {
    rows[k] = idx[k];
    w[k] = weights[k];
  }

  StageVec shared_in;
  shared_in.load(params.shared + static_cast<int64_t>(token) * kHiddenDim, hvec);

  StageVec in[kTopK];
#pragma unroll
  for (uint32_t k = 0; k < kTopK; ++k) {
    if (rows[k] >= 0) in[k].load(params.gemm2 + static_cast<int64_t>(rows[k]) * kHiddenDim, hvec);
  }

  fp32x2_t acc[4];
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    acc[j] = fp32x2_t{0.0f, 0.0f};
  }

#pragma unroll
  for (uint32_t k = 0; k < kTopK; ++k) {
    if (rows[k] < 0) continue;
#if SGL_ARCH_BLACKWELL_OR_GREATER
    if constexpr (std::is_same_v<WeightT, bf16_t>) {
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        acc[j].x = math::fma_f32_bf16(in[k][j].x, w[k], acc[j].x);
        acc[j].y = math::fma_f32_bf16(in[k][j].y, w[k], acc[j].y);
      }
    } else
#endif
    {
      const auto w_fp32 = cast<fp32_t>(w[k]);
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const auto [x, y] = cast<fp32x2_t>(in[k][j]);
        acc[j].x = fmaf(x, w_fp32, acc[j].x);
        acc[j].y = fmaf(y, w_fp32, acc[j].y);
      }
    }
  }
  StageVec out;
  const float gate = params.shared_gate[token];
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    const auto routed = cast<fp32x2_t>(cast<bf16x2_t>(acc[j]));
    const auto sh = cast<fp32x2_t>(shared_in[j]);
    out[j] = cast<bf16x2_t>(fp32x2_t{fmaf(gate, sh.x, routed.x), fmaf(gate, sh.y, routed.y)});
  }
  return out;
}

// hcpf_finalize_kernel at one rank: no push, poll or reduce; y = the rank-local finalize row.
template <uint32_t kHiddenDim, uint32_t kTopK, uint32_t kClusterSize, bool kUsePDL, typename WeightT, uint32_t kNpin,
          bool kFold>
__global__ __launch_bounds__(RowClusterTrait<kHiddenDim, kClusterSize>::kBlockSize) void dep1_fin_kernel(
    const __grid_constant__ Dep1FinParams<WeightT> p) {
  using namespace device;
  using Tr = RowClusterTrait<kHiddenDim, kClusterSize>;
  constexpr uint32_t kRowVecs = Tr::kRowVecs;
  constexpr uint32_t kBlockSize = Tr::kBlockSize;
  constexpr uint32_t kNumWarps = Tr::kNumWarps;
  constexpr uint32_t kHc = 4;
  constexpr uint32_t kNpp = kClusterSize * kNumWarps;
  const auto tx = threadIdx.x;
  const auto row_idx = blockIdx.x;
  const auto cluster_rank = blockIdx.y;
  const auto hvec = cluster_rank * kBlockSize + tx;

  float w1[kHc][8];
  if constexpr (kFold) {
#pragma unroll
    for (uint32_t b = 0; b < kHc; ++b) {
      StageVec w;
      w.load(p.norm_weight + b * kHiddenDim, hvec);
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const auto [lo, hi] = cast<fp32x2_t>(w[j]);
        w1[b][2 * j] = 1.0f + lo;
        w1[b][2 * j + 1] = 1.0f + hi;
      }
    }
  }

  PDLWaitPrimary<kUsePDL>();

  const uint32_t vid = row_idx * kRowVecs + hvec;
  StageVec res[kHc];
  fp32x4_t pin[kNpin];
  if constexpr (kFold) {
#pragma unroll
    for (uint32_t b = 0; b < kHc; ++b) {
      res[b].load(p.residual + (static_cast<int64_t>(row_idx) * kHc + b) * kHiddenDim, hvec);
    }
#pragma unroll
    for (uint32_t s = 0; s < kNpin; ++s) {
      pin[s] = reinterpret_cast<const fp32x4_t*>(p.part)[row_idx * kNpin + s];
    }
  }

  StageVec red = dep1_finalize_vec<kHiddenDim, kTopK, WeightT>(p, row_idx, hvec);
  PDLTriggerSecondary<kUsePDL>();
  ptx::st_global_16B(red, p.out, vid);

  if constexpr (kFold) {
    // The served hc_combine_norm_gate's gate and combine arithmetic (hcpf_finalize_kernel's epilogue).
    float total[kHc];
#pragma unroll
    for (uint32_t b = 0; b < kHc; ++b) total[b] = 0.0f;
#pragma unroll
    for (uint32_t s = 0; s < kNpin; ++s) {
      total[0] += pin[s].x;
      total[1] += pin[s].y;
      total[2] += pin[s].z;
      total[3] += pin[s].w;
    }
    float sq[kHc];
#pragma unroll
    for (uint32_t b = 0; b < kHc; ++b) {
      const float gate = 2.0f / (1.0f + math::exp(-total[b] / kHc));
      StageVec comb, ywv;
      float acc = 0.0f;
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const auto [rx, ry] = cast<fp32x2_t>(res[b][j]);
        const auto [yx, yy] = cast<fp32x2_t>(red[j]);
        comb[j] = cast<bf16x2_t>(fp32x2_t{rx + gate * yx, ry + gate * yy});
        const auto [cx, cy] = cast<fp32x2_t>(comb[j]);
        acc = fmaf(cx, cx, acc);
        acc = fmaf(cy, cy, acc);
        ywv[j] = cast<bf16x2_t>(fp32x2_t{__fmul_rn(cx, w1[b][2 * j]), __fmul_rn(cy, w1[b][2 * j + 1])});
      }
      comb.store(p.combined + (static_cast<int64_t>(row_idx) * kHc + b) * kHiddenDim, hvec);
      ywv.store(p.yw + (static_cast<int64_t>(row_idx) * kHc + b) * kHiddenDim, hvec);
      sq[b] = warp::reduce_sum(acc);
    }
    if (tx % kWarpThreads == 0) {
      reinterpret_cast<fp32x4_t*>(p.ss)[row_idx * kNpp + cluster_rank * kNumWarps + tx / kWarpThreads] =
          fp32x4_t{sq[0], sq[1], sq[2], sq[3]};
    }
  }
}

template <uint32_t kHiddenDim, uint32_t kTopK, uint32_t kClusterSize, bool kUsePDL, typename WeightT, uint32_t kNpin,
          bool kFold>
struct Dep1Fin {
  using TensorView = tvm::ffi::TensorView;
  using Trait = RowClusterTrait<kHiddenDim, kClusterSize>;
  static constexpr uint32_t kNpp = kClusterSize * Trait::kNumWarps;

  static void
  run(TensorView out,
      TensorView gemm2_out,
      TensorView permuted_idx,
      TensorView expert_weights,
      TensorView shared_output,
      TensorView shared_gate,
      TensorView residual,
      TensorView part,
      TensorView norm_weight,
      TensorView combined,
      TensorView yw,
      TensorView ss) {
    using namespace host;
    auto T = SymbolicSize{"num_tokens"};
    auto P = SymbolicSize{"num_permuted_rows"};
    auto TK = SymbolicSize{"num_expanded"};
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    TensorMatcher({T, kHiddenDim}).with_strides({kHiddenDim, 1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device)
        .verify(out).verify(shared_output);
    TensorMatcher({P, kHiddenDim}).with_strides({kHiddenDim, 1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device)
        .verify(gemm2_out);
    TensorMatcher({T, kTopK}).with_strides({kTopK, 1}).with_dtype<WeightT>().template with_device<kDLCUDA>(device)
        .verify(expert_weights);
    TK.set_value(T.unwrap() * kTopK);
    TensorMatcher({TK}).with_strides({1}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(permuted_idx);
    TensorMatcher({T}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(shared_gate);
    if constexpr (kFold) {
      TensorMatcher({T, 4 * kHiddenDim}).with_strides({4 * kHiddenDim, 1}).with_dtype<bf16_t>()
          .with_device<kDLCUDA>(device).verify(residual).verify(combined).verify(yw);
      TensorMatcher({T, kNpin * 4}).with_strides({kNpin * 4, 1}).with_dtype<fp32_t>().with_device<kDLCUDA>(device)
          .verify(part);
      TensorMatcher({T, kNpp * 4}).with_strides({kNpp * 4, 1}).with_dtype<fp32_t>().with_device<kDLCUDA>(device)
          .verify(ss);
      TensorMatcher({4 * kHiddenDim}).with_strides({1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device)
          .verify(norm_weight);
    }
    const auto num_tokens = static_cast<uint32_t>(T.unwrap());
    CHECK_HOST(num_tokens > 0);
    const Dep1FinParams<WeightT> p{
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .gemm2 = static_cast<const bf16_t*>(gemm2_out.data_ptr()),
        .idx = static_cast<const int32_t*>(permuted_idx.data_ptr()),
        .weights = static_cast<const WeightT*>(expert_weights.data_ptr()),
        .shared = static_cast<const bf16_t*>(shared_output.data_ptr()),
        .shared_gate = static_cast<const float*>(shared_gate.data_ptr()),
        .num_tokens = num_tokens,
        .residual = kFold ? static_cast<const bf16_t*>(residual.data_ptr()) : nullptr,
        .part = kFold ? static_cast<const float*>(part.data_ptr()) : nullptr,
        .norm_weight = kFold ? static_cast<const bf16_t*>(norm_weight.data_ptr()) : nullptr,
        .combined = kFold ? static_cast<bf16_t*>(combined.data_ptr()) : nullptr,
        .yw = kFold ? static_cast<bf16_t*>(yw.data_ptr()) : nullptr,
        .ss = kFold ? static_cast<float*>(ss.data_ptr()) : nullptr,
    };
    LaunchKernel(dim3(num_tokens, kClusterSize), Trait::kBlockSize, out.device())
        .enable_pdl(kUsePDL)(dep1_fin_kernel<kHiddenDim, kTopK, kClusterSize, kUsePDL, WeightT, kNpin, kFold>, p);
  }
};

}  // namespace sglang
"""


def _source_path() -> str:
    from sglang.kernels.jit.utils.compile.cache import cache_root
    from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH

    hdr = KERNEL_PATH / "csrc" / "distributed" / "all_reduce_fusion.cuh"
    data = (f'#include "{hdr}"\n' + _CUDA).encode()
    digest = hashlib.sha256(data).hexdigest()[:16]
    directory = cache_root() / "inline-src"
    path = directory / f"dep1_fin-{digest}.cuh"
    if not path.is_file() or path.read_bytes() != data:
        directory.mkdir(parents=True, exist_ok=True)
        staged = directory / f".{path.name}.{os.getpid()}.tmp"
        staged.write_bytes(data)
        os.replace(staged, path)
    return str(path)


_MOD: dict = {}


def _module(top_k: int, wdtype: torch.dtype, npin: int, fold: bool):
    key = (top_k, wdtype, npin, fold)
    mod = _MOD.get(key)
    if mod is None:
        from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args
        from sglang.kernels.ops.communication.all_reduce_fusion import default_cluster_size

        cluster = default_cluster_size(H)
        assert cluster * 2 == NPP, cluster  # 64-thread blocks: 2 warps a block (the fold's ss layout)
        args = make_cpp_args(H, top_k, cluster, is_arch_support_pdl(), wdtype, npin, fold)
        mod = load_jit("dep1_fin", *args, cuda_files=[_source_path()], cuda_wrappers=[("run", f"Dep1Fin<{args}>::run")])
        _MOD[key] = mod
    return mod


def finalize(gemm2_out, idx, weights, shared, gate):
    """The rank-local finalize + gated shared add of an all-local MoE: y [rows, H]."""
    y = torch.empty_like(shared)
    _module(weights.shape[1], weights.dtype, 8, False).run(
        y, gemm2_out, idx, weights, shared, gate, y, y, y, y, y, y)
    return y


def finalize_fold(gemm2_out, idx, weights, shared, gate, res, part, normw):
    """finalize() + LLHC2's HC write-back fold (hcpf_kern.finalize_fold at one rank). Returns (y, combined, yw, ss)."""
    rows = shared.shape[0]
    y = torch.empty_like(shared)
    comb = torch.empty((rows, HC * H), dtype=torch.bfloat16, device=shared.device)
    yw = torch.empty_like(comb)
    ss = torch.empty((rows, NPP * HC), dtype=torch.float32, device=shared.device)
    _module(weights.shape[1], weights.dtype, part.shape[1] // HC, True).run(
        y, gemm2_out, idx, weights, shared, gate, res, part, normw, comb, yw, ss)
    return y, comb, yw, ss


def reference(gemm2_out, idx, weights, shared, gate):
    """torch reference of finalize() (fp32 sums; not bitwise: torch does not fuse the multiply-adds)."""
    rows, top_k = weights.shape
    idx = idx.view(rows, top_k).long()
    acc = torch.zeros((rows, H), dtype=torch.float32, device=shared.device)
    for k in range(top_k):
        ok = idx[:, k] >= 0
        row = gemm2_out[idx[:, k].clamp(min=0)].float() * weights[:, k : k + 1].float()
        acc += torch.where(ok[:, None], row, torch.zeros_like(row))
    routed = acc.to(torch.bfloat16).float()
    return (routed + gate.view(rows, 1).float() * shared.float()).to(torch.bfloat16)


def _ulp_ok(a, b) -> bool:
    """a within one bf16 ulp of b (the torch reference rounds the same fp32 values, but without fused multiply-adds)."""
    return bool(((a.float() - b.float()).abs() <= b.float().abs() * 2.0**-7 + 1e-3).all())


def q38_preflight():
    """ovlpre hook: compile both forms at top-k 10 and 1 and check them against the torch reference and each other
    (y equal between the forms; combined / y_w against torch from the kernel's own y)."""
    dev = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=dev).manual_seed(7)
    for rows, top_k in ((1, 10), (4, 10), (1, 1)):
        P = rows * top_k + 7
        g2 = (torch.randn((P, H), device=dev, generator=g) * 0.5).to(torch.bfloat16)
        idx = torch.randperm(P, device=dev, generator=g)[: rows * top_k].to(torch.int32)
        if top_k > 1:
            idx[3] = -1
        w = torch.rand((rows, top_k), device=dev, generator=g).to(torch.bfloat16)
        sh = (torch.randn((rows, H), device=dev, generator=g) * 0.5).to(torch.bfloat16)
        gate = torch.rand((rows,), device=dev, generator=g, dtype=torch.float32)
        y = finalize(g2, idx, w, sh, gate)
        ref = reference(g2, idx, w, sh, gate)
        assert (y.float() - ref.float()).abs().max().item() <= 0.02 * ref.float().abs().max().item() + 1e-2, "DEP1 fin"
        for npin in (8, 16):
            res = (torch.randn((rows, HC * H), device=dev, generator=g)).to(torch.bfloat16)
            part = torch.randn((rows, npin * HC), device=dev, generator=g, dtype=torch.float32)
            nw = (torch.randn((HC * H,), device=dev, generator=g) * 0.1).to(torch.bfloat16)
            y2, comb, yw, ss = finalize_fold(g2, idx, w, sh, gate, res, part, nw)
            torch.cuda.synchronize()
            assert torch.equal(y2, y), "DEP1 fold: y differs from the plain form"
            tot = part.view(rows, npin, HC).sum(1)
            gt = 2.0 / (1.0 + torch.exp(-tot / HC))
            cref = (res.float().view(rows, HC, H) + gt[:, :, None] * y.float()[:, None, :]).to(torch.bfloat16)
            assert _ulp_ok(comb.view(rows, HC, H), cref), "DEP1 fold: combined"
            ywr = (comb.float().view(rows, HC, H) * (1.0 + nw.float().view(HC, H))).to(torch.bfloat16)
            assert _ulp_ok(yw.view(rows, HC, H), ywr), "DEP1 fold: y_w"
            ssr = comb.float().view(rows, HC, H).pow(2).sum(-1)
            assert torch.allclose(ss.view(rows, NPP, HC).sum(1), ssr, rtol=1e-3), "DEP1 fold: ss"
