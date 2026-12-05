# 修「缓存滞后一轮」的现成开关 2：每个 prefill chunk 末尾都发布状态 checkpoint（main 默认是 level 2）。
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--hybrid-cache-checkpoints-level 3)
