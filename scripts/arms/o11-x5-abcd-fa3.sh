# 低并发变体 o6（x5 + MLP / GDN 投影的 NVFP4 副本）+ B=1 的 verify attention 走 FA3 FP8（子 agent B 的补丁，源码树 $W/src/skv = opt3 + 两个文件）。
# 预期：单路每轮再 −0.5 ms（约 −3%），1 棵树 1/TPOT p50 308 → 约 318。两条路径互不相干（attention 后端 / 线性层）。
source $S/arms/o6-x5-abcd.sh
SRC=$W/src/skv
ENVS+=(SGLANG_OPT_DECODE_SPLIT_KV=1 SGLANG_OPT_DECODE_SPLIT_KV_IMPL=fa3 SGLANG_OPT_DECODE_SPLIT_KV_MAX_BS=1)
