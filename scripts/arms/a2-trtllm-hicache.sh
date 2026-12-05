# MTP + trtllm_mha + 容量两项（a1-trtllm-cap）再开 HiCache + host-only checkpoint：和 s6（DFlash2 + HiCache）在高并发上比哪个吞吐高。
source $S/arms/a1-trtllm-cap.sh
FLAGS+=(--enable-hierarchical-cache)
ENVS+=(SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1)
