# 主机层分开调（64 棵）：KV 主机池 ratio 7 + 状态池 ratio 4。约 240 GB（224 GiB），每卡 256 GiB 里的上限附近。
source $S/arms/o5-x5.sh
SRC=$W/src/opt4
FLAGS+=(--hicache-ratio 7)
ENVS+=(SGLANG_HICACHE_MAMBA_HOST_RATIO=4)
