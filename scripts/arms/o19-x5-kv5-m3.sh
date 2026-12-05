# 主机层分开调（64 棵）：KV 主机池 ratio 5 + 状态池 ratio 3。约 174 GB（162 GiB）。看状态池能不能比 KV 的倍数给得少（省内存）。
source $S/arms/o5-x5.sh
SRC=$W/src/opt4
FLAGS+=(--hicache-ratio 5)
ENVS+=(SGLANG_HICACHE_MAMBA_HOST_RATIO=3)
