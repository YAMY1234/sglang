# 缓存位置修复（track interval）+ 容量两项（KV fp8、mem fraction 0.90）。
source $S/arms/t1-cap.sh
FLAGS+=(--mamba-track-interval 1048576)
