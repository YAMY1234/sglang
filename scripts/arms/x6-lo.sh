# x6-lo = 最终配置的低并发变体（1–16 棵树）= x6 的开关 + MLP / GDN 投影的 NVFP4 副本（同 o6）+ 主机层 ratio 4（同 o9；GPU KV 池减半，ratio 4 的主机 KV 约等于 x6 的 ratio 2）。
# 源码树 opt5。和 o9-x5-abcd-hicr4 的差别只有：源码树 opt3 → opt5、多 FA3 verify 的开关。
source $S/arms/o6-x5-abcd.sh
SRC=$W/src/opt5
FLAGS+=(--hicache-ratio 4)
ENVS+=(SGLANG_OPT_DECODE_SPLIT_KV=1 SGLANG_OPT_DECODE_SPLIT_KV_IMPL=fa3 SGLANG_OPT_DECODE_SPLIT_KV_MAX_BS=1)
