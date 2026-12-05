# 主机层分开调的第二轮（64 棵）：KV 主机池 ratio 2 + 状态池 ratio 10（1,601 槽，约 126 GB）；约 168 GiB。看状态池加到多大还有用。
source $S/arms/o5-x5.sh
SRC=$W/src/opt4
ENVS+=(SGLANG_HICACHE_MAMBA_HOST_RATIO=10)
