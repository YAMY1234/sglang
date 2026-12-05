# x5 + HiCache 主机层 ratio 6（KV 和状态池同倍数）。约 238 GB（222 GiB）；每卡 256 GiB 里再往上就放不下了。看 ratio 5 之后还有没有。
source $S/arms/o5-x5.sh
SRC=$W/src/opt4
FLAGS+=(--hicache-ratio 6)
