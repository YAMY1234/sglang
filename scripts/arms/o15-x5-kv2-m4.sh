# 主机层分开调的第二轮（64 棵）：KV 主机池 ratio 2 不动，状态池 ratio 4（641 槽）。和 o7（KV 4 / 状态 4）比 = 只看 KV 池从 2 到 4 值多少；约 97 GiB。
source $S/arms/o5-x5.sh
SRC=$W/src/opt4
ENVS+=(SGLANG_HICACHE_MAMBA_HOST_RATIO=4)
