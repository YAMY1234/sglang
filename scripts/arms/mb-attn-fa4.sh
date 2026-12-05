# 微基准用：B0 + attention 后端 fa4（flash_attn.cute；SM90 上支持 paged KV），KV 保持 bf16。
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--attention-backend fa4)
