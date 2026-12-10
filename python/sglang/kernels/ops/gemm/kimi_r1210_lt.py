# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-workspace BF16/MXFP8 cuBLASLt pins for opt-in Kimi r1210 tactics.

Descriptor execution is adapted from weizha's record overlay dh-43e3b7ef61,
vllm/models/kimi_k3/nvidia/specialized_prefill/gemm_tactics.py. The r1210
standalone scanner measured the descriptors; this runtime helper never tunes.
Each device owns its handles/plans. Outputs are caller-owned, and no workspace
is shared between streams. Initialize before CUDA graph capture.
"""

import hashlib
from functools import lru_cache

import torch

_CPP = r"""
#include <torch/extension.h>
int64_t lt_version();
int64_t gemm_plan(const torch::Tensor& weight, const torch::Tensor& x,
                const c10::optional<torch::Tensor>& weight_scale,
                const c10::optional<torch::Tensor>& input_scale,
                const std::string& descriptor, bool fp32_output);
void gemm_run(int64_t id, const torch::Tensor& weight, const torch::Tensor& x,
            const c10::optional<torch::Tensor>& weight_scale,
            const c10::optional<torch::Tensor>& input_scale,
            torch::Tensor& output);
"""

_CUDA = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cublasLt.h>
#include <map>
#include <mutex>
#include <vector>

#define LTCHECK(expr) do { auto status = (expr); TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, \
    "Kimi r1210 cuBLASLt: " #expr " failed: ", (int)status); } while (0)

namespace {
struct Plan {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t a, b, c;
  cublasLtMatmulAlgo_t algo;
  int64_t m, n, k;
  int device;
  bool mx, fp32_output;
};
std::mutex mutex;
std::vector<Plan> plans;
std::map<int, cublasLtHandle_t> handles;
cublasLtHandle_t handle(int device) {
  auto found = handles.find(device);
  if (found != handles.end()) return found->second;
  cublasLtHandle_t value;
  LTCHECK(cublasLtCreate(&value));
  handles.emplace(device, value);
  return value;
}
void scales(Plan& p, const torch::Tensor& ws, const torch::Tensor& xs) {
  const void* a = ws.data_ptr();
  const void* b = xs.data_ptr();
  LTCHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a, sizeof a));
  LTCHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b, sizeof b));
}
void check(const torch::Tensor& w, const torch::Tensor& x,
           const c10::optional<torch::Tensor>& ws, const c10::optional<torch::Tensor>& xs) {
  TORCH_CHECK(w.is_cuda() && x.is_cuda() && w.device() == x.device(), "same-device CUDA operands required");
  TORCH_CHECK(w.dim() == 2 && x.dim() == 2 && w.is_contiguous() && x.is_contiguous(),
              "packed [N,K] weights and [M,K] activations required");
  TORCH_CHECK(w.size(1) == x.size(1) && x.size(0) == 16384, "unexpected GEMM shape");
  TORCH_CHECK(w.scalar_type() == x.scalar_type() &&
              (w.scalar_type() == at::kFloat8_e4m3fn || w.scalar_type() == at::kBFloat16),
              "matching E4M3 or BF16 operands required");
  if (w.scalar_type() == at::kFloat8_e4m3fn) {
    TORCH_CHECK(ws.has_value() && xs.has_value(), "MXFP8 requires scales");
    TORCH_CHECK(ws->device() == x.device() && xs->device() == x.device(), "scales must match operand device");
    TORCH_CHECK(ws->is_contiguous() && xs->is_contiguous() && ws->element_size() == 1 && xs->element_size() == 1,
                "contiguous UE8M0 scale bytes required");
    TORCH_CHECK(ws->numel() == w.numel()/32 && xs->numel() == x.numel()/32, "unexpected scale size");
  } else {
    TORCH_CHECK(!ws.has_value() && !xs.has_value(), "BF16 must not have scales");
  }
}
}  // namespace

int64_t lt_version() { return (int64_t)cublasLtGetVersion(); }

int64_t gemm_plan(const torch::Tensor& w, const torch::Tensor& x,
                const c10::optional<torch::Tensor>& ws, const c10::optional<torch::Tensor>& xs,
                const std::string& descriptor, bool fp32_output) {
  check(w, x, ws, xs);
  const c10::cuda::CUDAGuard guard(x.device());
  std::lock_guard<std::mutex> lock(mutex);
  TORCH_CHECK(cublasLtGetVersion()/100 == 1308, "pins require cuBLASLt 13.8");
  TORCH_CHECK(descriptor.size() == 128, "descriptor must contain 128 hex characters");
  Plan p{};
  p.m=x.size(0); p.n=w.size(0); p.k=w.size(1); p.device=x.get_device();
  p.mx=w.scalar_type() == at::kFloat8_e4m3fn;
  p.fp32_output=fp32_output;
  TORCH_CHECK(!p.mx || !fp32_output, "FP32 output is only used by BF16 router pins");
  for (int i=0; i<8; ++i) p.algo.data[i]=std::stoull(descriptor.substr(i*16,16), nullptr,16);
  LTCHECK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t transpose=CUBLAS_OP_T, no_transpose=CUBLAS_OP_N;
  LTCHECK(cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_TRANSA,&transpose,sizeof transpose));
  LTCHECK(cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_TRANSB,&no_transpose,sizeof no_transpose));
  if (p.mx) {
    int32_t scale_mode=CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    LTCHECK(cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_A_SCALE_MODE,&scale_mode,sizeof scale_mode));
    LTCHECK(cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_B_SCALE_MODE,&scale_mode,sizeof scale_mode));
  }
  const auto dtype=p.mx ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
  LTCHECK(cublasLtMatrixLayoutCreate(&p.a,dtype,p.k,p.n,p.k));
  LTCHECK(cublasLtMatrixLayoutCreate(&p.b,dtype,p.k,p.m,p.k));
  LTCHECK(cublasLtMatrixLayoutCreate(&p.c,p.fp32_output ? CUDA_R_32F : CUDA_R_16BF,p.n,p.m,p.n));
  if (p.mx) scales(p,*ws,*xs);
  cublasLtMatmulHeuristicResult_t checked{};
  LTCHECK(cublasLtMatmulAlgoCheck(handle(p.device),p.op,p.a,p.b,p.c,p.c,&p.algo,&checked));
  TORCH_CHECK(checked.state == CUBLAS_STATUS_SUCCESS && checked.workspaceSize == 0,
              "descriptor rejected or requires workspace");
  plans.push_back(p);
  return (int64_t)plans.size()-1;
}

void gemm_run(int64_t id, const torch::Tensor& w, const torch::Tensor& x,
            const c10::optional<torch::Tensor>& ws, const c10::optional<torch::Tensor>& xs, torch::Tensor& out) {
  const c10::cuda::CUDAGuard guard(x.device());
  std::lock_guard<std::mutex> lock(mutex);
  TORCH_CHECK(id >= 0 && id < (int64_t)plans.size(), "unknown plan");
  Plan& p=plans[id];
  check(w,x,ws,xs);
  TORCH_CHECK(x.get_device() == p.device && x.size(0) == p.m && w.size(0) == p.n && w.size(1) == p.k,
              "plan shape or device mismatch");
  TORCH_CHECK(p.mx == (w.scalar_type() == at::kFloat8_e4m3fn), "plan dtype mismatch");
  TORCH_CHECK(out.device() == x.device() && out.is_contiguous() && out.dim() == 2 &&
              out.size(0) == p.m && out.size(1) == p.n &&
              out.scalar_type() == (p.fp32_output ? at::kFloat : at::kBFloat16),
              "output must be packed [M,N] with the plan dtype");
  if (p.mx) scales(p,*ws,*xs);
  float alpha=1.f,beta=0.f;
  LTCHECK(cublasLtMatmul(handle(p.device),p.op,&alpha,w.data_ptr(),p.a,x.data_ptr(),p.b,
          &beta,out.data_ptr(),p.c,out.data_ptr(),p.c,&p.algo,nullptr,0,c10::cuda::getCurrentCUDAStream()));
}
"""


@lru_cache(maxsize=1)
def module():
    from torch.utils.cpp_extension import load_inline

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Kimi r1210 GEMM extension must be warmed before graph capture")
    tag = hashlib.sha256((_CPP + _CUDA + torch.__version__).encode()).hexdigest()[:16]
    return load_inline(
        name="kimi_r1210_lt_" + tag,
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=["lt_version", "gemm_plan", "gemm_run"],
        extra_cuda_cflags=["-O3"],
        extra_ldflags=["-lcublasLt"],
        verbose=False,
    )


_PLANS = {}


def _gemm(x, weight, input_scale, weight_scale, descriptor, output_dtype=torch.bfloat16):
    library = module()
    key = (x.device.index, x.dtype, output_dtype, x.shape[0], *weight.shape, descriptor)
    plan = _PLANS.get(key)
    if plan is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Kimi r1210 GEMM must be warmed before graph capture")
        plan = library.gemm_plan(
            weight, x, weight_scale, input_scale, descriptor, output_dtype == torch.float32
        )
        _PLANS[key] = plan
    output = torch.empty((x.shape[0], weight.shape[0]), dtype=output_dtype, device=x.device)
    library.gemm_run(plan, weight, x, weight_scale, input_scale, output)
    return output


def mxfp8_mm(x, weight, input_scale, weight_scale, descriptor):
    return _gemm(x, weight, input_scale, weight_scale, descriptor)


def bf16_mm(x, weight, descriptor, output_dtype=torch.bfloat16):
    return _gemm(x, weight, None, None, descriptor, output_dtype)
