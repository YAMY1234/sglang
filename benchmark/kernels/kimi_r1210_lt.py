# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""R1210 cuBLASLt candidate access, adapted from vLLM gemm_tactics.py.
Source: weizha record overlay dh-43e3b7ef61, specialized_prefill/gemm_tactics.py.
The descriptor checks/run implementation is retained; candidate enumeration is new.
Build only on a claimed compute node; cache follows TORCH_EXTENSIONS_DIR.
"""
import hashlib
import os
import torch
from functools import lru_cache

_CPP_SRC = r"""
#include <torch/extension.h>
int64_t lt_version();
int64_t lt_plan(int64_t n, int64_t k, bool mx, const std::string& hex);
std::vector<int64_t> lt_info(int64_t id, int64_t rows);
void lt_run(int64_t id, const torch::Tensor& w, const torch::Tensor& x, torch::Tensor& out,
            const c10::optional<torch::Tensor>& wsf, const c10::optional<torch::Tensor>& xsf);

std::vector<std::string> lt_candidates(int64_t n, int64_t k, int64_t m, bool mx, int64_t count, bool vary);
"""
_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cublasLt.h>
#include <map>
#include <sstream>
#include <iomanip>
#include <set>
#include <mutex>
#include <vector>

#define LTCHECK(x) do { cublasStatus_t s_ = (x); TORCH_CHECK(s_ == CUBLAS_STATUS_SUCCESS, \
    "gemm_tactics: " #x " failed: ", (int)s_); } while (0)

namespace {
struct Rows {
  cublasLtMatrixLayout_t b, d;
};
struct Plan {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t a;
  cublasLtMatmulAlgo_t algo;
  bool mx;
  int64_t n, k;
  std::map<int64_t, Rows> rows;
};
std::vector<Plan> g_plans;
std::mutex g_mu;
cublasLtHandle_t g_handles[64] = {};
cublasLtHandle_t handle_for(int device) {
  TORCH_CHECK(device >= 0 && device < 64, "gemm_tactics: device ", device);
  if (!g_handles[device]) LTCHECK(cublasLtCreate(&g_handles[device]));
  return g_handles[device];
}
void* placeholder() {
  static void* p = nullptr;
  if (!p) C10_CUDA_CHECK(cudaMalloc(&p, 4096));
  return p;
}
int32_t cfg_attr(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoConfigAttributes_t at, int bytes) {
  uint64_t v = 0; size_t w = 0;
  if (cublasLtMatmulAlgoConfigGetAttribute(&a, at, &v, bytes, &w) != CUBLAS_STATUS_SUCCESS) return -999;
  return (int32_t)(bytes == 2 ? (uint16_t)v : (uint32_t)v);
}
// The B / D layouts of `rows` rows, checked against the pinned algorithm once.
Rows& rows_for(Plan& p, int64_t rows) {
  auto it = p.rows.find(rows);
  if (it != p.rows.end()) return it->second;
  Rows r{};
  cudaDataType_t ta = p.mx ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
  LTCHECK(cublasLtMatrixLayoutCreate(&r.b, ta, p.k, rows, p.k));
  LTCHECK(cublasLtMatrixLayoutCreate(&r.d, CUDA_R_16BF, p.n, rows, p.n));
  if (p.mx) {  // AlgoCheck validates block-scaled descriptors with scale pointers set
    const void* ph = placeholder();
    LTCHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ph, sizeof ph));
    LTCHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &ph, sizeof ph));
  }
  int device = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  cublasLtMatmulHeuristicResult_t h{};
  cublasStatus_t st = cublasLtMatmulAlgoCheck(handle_for(device), p.op, p.a, r.b, r.d, r.d, &p.algo, &h);
  if (st != CUBLAS_STATUS_SUCCESS || h.state != CUBLAS_STATUS_SUCCESS) {
    cublasLtMatrixLayoutDestroy(r.b); cublasLtMatrixLayoutDestroy(r.d);
    TORCH_CHECK(false, "gemm_tactics: cublasLtMatmulAlgoCheck rejected the pinned algorithm for [",
                p.n, ", ", p.k, "] x ", rows, " rows (status ", (int)st, ")");
  }
  // Pins run without workspace: calls on concurrent streams share nothing.
  if (h.workspaceSize) {
    cublasLtMatrixLayoutDestroy(r.b); cublasLtMatrixLayoutDestroy(r.d);
    TORCH_CHECK(false, "gemm_tactics: the pinned algorithm for [", p.n, ", ", p.k, "] x ", rows,
                " rows needs ", h.workspaceSize, " workspace bytes; pins must need none");
  }
  return p.rows.emplace(rows, r).first->second;
}
}  // namespace

int64_t lt_version() { return (int64_t)cublasLtGetVersion(); }

int64_t lt_plan(int64_t n, int64_t k, bool mx, const std::string& hex) {
  TORCH_CHECK(hex.size() == 128, "gemm_tactics: descriptor hex must be 128 characters");
  std::lock_guard<std::mutex> lock(g_mu);
  Plan p{};
  for (int i = 0; i < 8; ++i) p.algo.data[i] = std::stoull(hex.substr(16 * i, 16), nullptr, 16);
  LTCHECK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t T = CUBLAS_OP_T, N = CUBLAS_OP_N;
  LTCHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof T));
  LTCHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &N, sizeof N));
  if (mx) {
    int32_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    LTCHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof mode));
    LTCHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof mode));
  }
  LTCHECK(cublasLtMatrixLayoutCreate(&p.a, mx ? CUDA_R_8F_E4M3 : CUDA_R_16BF, k, n, k));
  p.mx = mx; p.n = n; p.k = k;
  g_plans.push_back(std::move(p));
  return (int64_t)g_plans.size() - 1;
}

// [algo id, tile, stages, split-K, cluster shape] (checked at `rows` rows).
std::vector<int64_t> lt_info(int64_t id, int64_t rows) {
  std::lock_guard<std::mutex> lock(g_mu);
  TORCH_CHECK(id >= 0 && id < (int64_t)g_plans.size(), "gemm_tactics: no plan ", id);
  Plan& p = g_plans[id];
  rows_for(p, rows);
  return {cfg_attr(p.algo, CUBLASLT_ALGO_CONFIG_ID, 4),
          cfg_attr(p.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, 4),
          cfg_attr(p.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, 4),
          cfg_attr(p.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, 4),
          cfg_attr(p.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, 2)};
}

void lt_run(int64_t id, const torch::Tensor& w, const torch::Tensor& x, torch::Tensor& out,
            const c10::optional<torch::Tensor>& wsf, const c10::optional<torch::Tensor>& xsf) {
  std::lock_guard<std::mutex> lock(g_mu);
  TORCH_CHECK(id >= 0 && id < (int64_t)g_plans.size(), "gemm_tactics: no plan ", id);
  Plan& p = g_plans[id];
  const int64_t rows = x.size(0);
  TORCH_CHECK(w.dim() == 2 && w.size(0) == p.n && w.size(1) == p.k && w.stride(1) == 1 &&
              w.stride(0) == p.k, "gemm_tactics: weight must be packed [N, K]");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == p.k && x.stride(1) == 1 && x.stride(0) == p.k,
              "gemm_tactics: x must be packed [rows, K]");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == rows && out.size(1) == p.n && out.is_contiguous() &&
              out.scalar_type() == at::kBFloat16, "gemm_tactics: out must be packed BF16 [rows, N]");
  TORCH_CHECK(w.scalar_type() == x.scalar_type() &&
              w.scalar_type() == (p.mx ? at::kFloat8_e4m3fn : at::kBFloat16), "gemm_tactics: operand dtype");
  Rows& r = rows_for(p, rows);
  if (p.mx) {
    TORCH_CHECK(wsf.has_value() && xsf.has_value(), "gemm_tactics: MXFP8 needs both scale tensors");
    const void* a = wsf->data_ptr(); const void* b = xsf->data_ptr();
    LTCHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a, sizeof a));
    LTCHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b, sizeof b));
  }
  const c10::cuda::CUDAGuard guard(out.device());
  float alpha = 1.f, beta = 0.f;
  LTCHECK(cublasLtMatmul(handle_for(out.get_device()), p.op, &alpha, w.data_ptr(), p.a, x.data_ptr(), r.b,
                         &beta, out.data_ptr(), r.d, out.data_ptr(), r.d, &p.algo, nullptr, 0,
                         c10::cuda::getCurrentCUDAStream()));
}

std::string algo_hex(const cublasLtMatmulAlgo_t& algo) {
  std::ostringstream ss;
  for (int i=0;i<8;++i) ss << std::hex << std::setfill('0') << std::setw(16) << algo.data[i];
  return ss.str();
}
std::vector<std::string> lt_candidates(int64_t n, int64_t k, int64_t m, bool mx, int64_t count, bool vary) {
  cublasLtMatmulDesc_t op;
  LTCHECK(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
  cublasOperation_t t=CUBLAS_OP_T, no=CUBLAS_OP_N;
  LTCHECK(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&t,sizeof t));
  LTCHECK(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSB,&no,sizeof no));
  if(mx) {
    int32_t mode=CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    const void* ph=placeholder();
    LTCHECK(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_A_SCALE_MODE,&mode,sizeof mode));
    LTCHECK(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_B_SCALE_MODE,&mode,sizeof mode));
    LTCHECK(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&ph,sizeof ph));
    LTCHECK(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&ph,sizeof ph));
  }
  cublasLtMatrixLayout_t a,b,d;
  auto dtype=mx?CUDA_R_8F_E4M3:CUDA_R_16BF;
  LTCHECK(cublasLtMatrixLayoutCreate(&a,dtype,k,n,k));
  LTCHECK(cublasLtMatrixLayoutCreate(&b,dtype,k,m,k));
  LTCHECK(cublasLtMatrixLayoutCreate(&d,CUDA_R_16BF,n,m,n));
  cublasLtMatmulPreference_t pref;
  LTCHECK(cublasLtMatmulPreferenceCreate(&pref));
  uint64_t ws=0;
  LTCHECK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&ws,sizeof ws));
  int dev=0,got=0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  std::vector<cublasLtMatmulHeuristicResult_t> hs(count);
  LTCHECK(cublasLtMatmulAlgoGetHeuristic(handle_for(dev),op,a,b,d,d,pref,count,hs.data(),&got));
  std::vector<std::string> out;
  std::set<std::string> seen;
  auto add=[&](cublasLtMatmulAlgo_t alg) {
    cublasLtMatmulHeuristicResult_t chk{};
    if(cublasLtMatmulAlgoCheck(handle_for(dev),op,a,b,d,d,&alg,&chk)==CUBLAS_STATUS_SUCCESS && chk.state==CUBLAS_STATUS_SUCCESS && chk.workspaceSize==0) {
      auto s=algo_hex(alg);
      if(seen.insert(s).second) out.push_back(s);
    }
  };
  for(int i=0;i<got;++i) if(hs[i].state==CUBLAS_STATUS_SUCCESS) add(hs[i].algo);
  if(vary) for(int i=0;i<got;++i) if(hs[i].state==CUBLAS_STATUS_SUCCESS) {
    // Explicitly explore cluster and CTA swizzle/raster alternatives at each heuristic tile.
    for(uint16_t cluster=0;cluster<=16;++cluster) for(uint32_t swizzle=0;swizzle<=1;++swizzle) {
      auto alg=hs[i].algo;
      if(cublasLtMatmulAlgoConfigSetAttribute(&alg,CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID,&cluster,sizeof cluster)!=CUBLAS_STATUS_SUCCESS) continue;
      if(cublasLtMatmulAlgoConfigSetAttribute(&alg,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,&swizzle,sizeof swizzle)!=CUBLAS_STATUS_SUCCESS) continue;
      add(alg);
    }
  }
  cublasLtMatmulPreferenceDestroy(pref); cublasLtMatrixLayoutDestroy(a); cublasLtMatrixLayoutDestroy(b); cublasLtMatrixLayoutDestroy(d); cublasLtMatmulDescDestroy(op);
  return out;
}
"""

@lru_cache(maxsize=1)
def module():
    from torch.utils.cpp_extension import load_inline
    tag=hashlib.sha256((_CPP_SRC+_CUDA_SRC+torch.__version__).encode()).hexdigest()[:16]
    return load_inline(name="r1210_lt_"+tag, cpp_sources=_CPP_SRC, cuda_sources=_CUDA_SRC,
        functions=["lt_version","lt_plan","lt_info","lt_run","lt_candidates"],
        extra_cuda_cflags=["-O3"], extra_ldflags=["-lcublasLt"], verbose=False)

def make_call(x, w, descriptor, sx=None, sw=None):
    mod=module()
    pid=mod.lt_plan(w.shape[0],w.shape[1],sx is not None,descriptor)
    info=mod.lt_info(pid,x.shape[0])
    out=torch.empty((x.shape[0],w.shape[0]),device=x.device,dtype=torch.bfloat16)
    def run():
        mod.lt_run(pid,w,x,out,sw,sx)
        return out
    run.info=info
    run.plan_id=pid
    return run

if __name__=="__main__":
    print("CUBLASLT_VERSION",module().lt_version(),flush=True)
