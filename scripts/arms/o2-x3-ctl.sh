# 集成源码树 opt2（main + 混合量化 + prefill 融合，本地分支 h100/q38-27b-opt）上的 x3，两个新开关都关；和 o2-x3-full 成对。NVFP4 权重只在 h100-node-523 本地盘，只能放 slot 6-9。
source $S/arms/x3-spf-rssm.sh
SRC=$W/src/opt2
ENVS+=(SGLANG_DG_CACHE_DIR=/root/.cache/sglang/dg-hybrid)
