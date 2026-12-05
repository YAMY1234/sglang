# 主机层分开调的第二轮（64 棵）：KV 主机池 ratio 4 + 状态池 ratio 10；约 218 GiB（每卡 256 GiB 里放得下的上限附近）。
source $S/arms/o7-x5-hicr4.sh
SRC=$W/src/opt4
ENVS+=(SGLANG_HICACHE_MAMBA_HOST_RATIO=10)
