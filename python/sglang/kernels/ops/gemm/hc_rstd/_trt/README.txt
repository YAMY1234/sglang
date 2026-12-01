Vendored from NVIDIA/TensorRT-LLM main fe3b5ddcbb48a786a51e1ff11121c9abe12c779c (Apache-2.0):
  tensorrt_llm/_torch/kernels/blackwell/{custom_pipeline,utils}.py
  tensorrt_llm/_torch/modules/fla/op.py
  tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/{archs.py,ops/jit_variants.py}
  tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/hc/qwen4_exp_hc_{inject_norm,inject_rstd,first_rescale_tc,up_gate_mean,up_gate_mean_rstd,lowrank_act}.py
Imports rewritten from tensorrt_llm._torch to sglang.kernels.ops.gemm.hc_rstd._trt. Stubs (not TRT-LLM code):
  flashinfer_utils.py, modules/fla/utils.py, modeling_v2/catalog/_op.py, modeling_v2/catalog/quantization/fp4_quantize.py.
Local change: qwen4_exp_hc_first_rescale_tc returns the next gate as fp32 dot totals (SGLang's [rows, hc] partials)
instead of bf16 2 sigmoid(total / hc) (see hc_rstd/__init__.py).
