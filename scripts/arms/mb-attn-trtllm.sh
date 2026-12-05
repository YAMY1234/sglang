# 微基准用：B0 + attention 后端 trtllm_mha，KV 保持 bf16。
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--attention-backend trtllm_mha)
