# 归因：只加 level 3，不改 GDN 状态精度（fp32，自动槽数），看 x2 的增益是不是全来自 level 3、bf16 状态是不是必需。
source $S/arms/s7-dflash-trtllm-hicache-only.sh
FLAGS+=(--hybrid-cache-checkpoints-level 3)
