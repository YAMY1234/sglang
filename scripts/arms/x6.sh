# x6 = 最终配置（12-05 05:50 定）= x5 + HiCache 主机层 ratio 5（约 193 GiB / 卡）+ B=1 的 verify attention 走 FA3 FP8。
# 源码树 opt5 = 集成分支 h100/q38-27b-opt 的 77e04fac18（opt3 + mamba 主机池倍数的环境变量 + FA3 verify）。
# 和 o8-x5-hicr5 的差别只有：源码树 opt3 → opt5、多一个 SGLANG_OPT_DECODE_SPLIT_KV=1（IMPL / MAX_BS 写的是默认值）。
source $S/arms/o5-x5.sh
SRC=$W/src/opt5
FLAGS+=(--hicache-ratio 5)
ENVS+=(SGLANG_OPT_DECODE_SPLIT_KV=1 SGLANG_OPT_DECODE_SPLIT_KV_IMPL=fa3 SGLANG_OPT_DECODE_SPLIT_KV_MAX_BS=1)
