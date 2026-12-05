# B0 + KV cache 用 FP8（容量约翻倍；改了数据通路，要并行跑精度）
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--kv-cache-dtype fp8_e4m3)
ENVS+=()
