# 并发 16 的状态槽：划分调到 2.0（状态占 67%）+ 显存占比 0.95（0.90 时运行中还剩约 6.5 GB）。
source $S/arms/t2-track-inf-cap.sh
FLAGS+=(--mamba-full-memory-ratio 2.0 --mem-fraction-static 0.95)
