# hybrid 源码树（main + FP8 prefill / NVFP4 decode 的改动）上的 x2，开关关着；和 hy-x2-abc 成对。NVFP4 权重只在 h100-node-523 的本地盘上，只能放 slot 6-9。
source $S/arms/x2-s7-bf16-ckpt3.sh
SRC=$W/src/hybrid-fp8fp4
ENVS+=(SGLANG_DG_CACHE_DIR=/root/.cache/sglang/dg-hybrid)
