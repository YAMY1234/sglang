# 修「缓存滞后一轮」的现成开关 1：decode 不再跨 track 点，请求结束时发布的是 prompt 末尾的 floor64(ISL)（见 notes/gdn-prefix-cache-lag.md）。
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--mamba-track-interval 1048576)
