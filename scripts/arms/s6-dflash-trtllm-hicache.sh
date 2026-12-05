# 最优配置 s3（DFlash2 + trtllm_mha + KV fp8 + 0.90 + track interval）再开 HiCache：KV 和 GDN 状态 checkpoint 下沉到 host 内存。
# host 池用默认的 --hicache-ratio 2（device 池的 2 倍）；SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 让命中的前缀和捐出的 checkpoint 不占 GPU 状态槽（并发 16 的瓶颈）。
source $S/arms/s3-dflash-trtllm-cap.sh
FLAGS+=(--enable-hierarchical-cache)
ENVS+=(SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1)
