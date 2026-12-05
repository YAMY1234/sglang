# x1 加 --max-running-requests 24：并发 24 以上用，避开 s6 并发 32 时 25 个在跑请求撞上的显存余量问题。
source $S/arms/x1-s6-bf16state.sh
FLAGS+=(--max-running-requests 24)
