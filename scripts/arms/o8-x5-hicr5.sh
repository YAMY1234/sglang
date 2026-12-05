# x5 + HiCache 主机层 ratio 5（约 193 GiB / 卡）。只放在 1000 GiB 的作业里。
source $S/arms/o5-x5.sh
FLAGS+=(--hicache-ratio 5)
