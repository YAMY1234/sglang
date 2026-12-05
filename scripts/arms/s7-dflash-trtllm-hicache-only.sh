# 归因臂：s3 + HiCache，但不开 SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT（看 s6 的收益来自 KV 主机层还是 checkpoint 不占 GPU 状态槽）。
source $S/arms/s3-dflash-trtllm-cap.sh
FLAGS+=(--enable-hierarchical-cache)
