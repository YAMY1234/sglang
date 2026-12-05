# 低并发变体 o3 + norm 融合：确认 norm 融合（只在 extend 走）和 MLP / GDN 的 NVFP4 副本（只在 decode / verify 走）不会同时作用在同一次前向上。
source $S/arms/o3-x3-abcd.sh
SRC=$W/src/opt3
ENVS+=(SGLANG_OPT_PREFILL_NORM_FP8_QUANT=1)
