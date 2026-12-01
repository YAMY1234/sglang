# K4 stub of sglang.kernels.ops.gemm.hc_rstd._trt.flashinfer_utils (only get_env_enable_pdl is used by the vendored HC kernels).
import os


def get_env_enable_pdl() -> bool:
    return os.environ.get("TRTLLM_ENABLE_PDL", "1") == "1"
