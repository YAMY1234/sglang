# DFlash2 + trtllm 的 draft 块大小探索：每轮 draft 12 个 token（默认 8）。后写的同名参数覆盖前面的。
source $S/arms/s3-dflash-trtllm-cap.sh
FLAGS+=(--speculative-num-draft-tokens 12)
