# 微基准用：B0 + attention 后端 fa4 + KV fp8（SM90 上 FA4 在 head_dim 256 时 kernel 内部把 fp8 的 K/V 转成 bf16，Q 不量化）。
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--attention-backend fa4 --kv-cache-dtype fp8_e4m3)
