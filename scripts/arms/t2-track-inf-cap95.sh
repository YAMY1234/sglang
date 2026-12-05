# t2-track-inf-cap 把显存占比再提到 0.95（0.90 时启动后还剩 7.9 GB 没用）。
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.95 --mamba-track-interval 1048576)
