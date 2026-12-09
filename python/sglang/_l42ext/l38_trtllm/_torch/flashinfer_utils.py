import os
def get_env_enable_pdl() -> bool:  # L38 stub: same rule as TRT-LLM's, without its logger / flashinfer side effects
    return os.environ.get("TRTLLM_ENABLE_PDL", "1") == "1"
