# 主机层分开调（64 棵）：KV 主机池 ratio 6 + 状态池 ratio 4。约 213 GB（198 GiB），和 ratio 5 / 5 同一档内存，但偏 KV。
# 依据：o13（KV 2 + 状态 6）命中和 ratio 2 一样，o12（KV 4 + 状态 7）只比 4 / 4 多 0.3 个点 → 起作用的是 KV 池。
source $S/arms/o5-x5.sh
SRC=$W/src/opt4
FLAGS+=(--hicache-ratio 6)
ENVS+=(SGLANG_HICACHE_MAMBA_HOST_RATIO=4)
