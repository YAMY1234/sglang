# x5 = x4 + prefill 的 Gemma norm + FP8 量化融合（逐位一致，微基准 prefill +1.07%）。源码树 opt3（本地分支 h100/q38-27b-opt 的 c94c1ef18b）。
source $S/arms/o2-x3-full.sh
SRC=$W/src/opt3
ENVS+=(SGLANG_OPT_PREFILL_NORM_FP8_QUANT=1)
