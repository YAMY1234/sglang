# x5 + HiCache 主机层 ratio 4（154 GiB / 卡）。一个 480 GiB 的作业里同时只放一个。
source $S/arms/o5-x5.sh
FLAGS+=(--hicache-ratio 4)
