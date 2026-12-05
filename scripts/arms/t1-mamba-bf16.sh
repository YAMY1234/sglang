# B0 + GDN 状态缓存用 BF16（槽数约翻倍；改了数据通路，要并行跑精度）
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--mamba-ssm-dtype bfloat16)
ENVS+=()
