# 微基准用：B0 + full attention 后端 flashinfer + KV fp8（cookbook 的后端组合，不带它的 chunk / mem 设置）。
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--attention-backend flashinfer --kv-cache-dtype fp8_e4m3)
