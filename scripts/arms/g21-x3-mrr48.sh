# x3 + 服务端同时在跑的请求数上限 48（128 棵树时 x3 实测同时在跑约 81 个）。预期：decode 批变小，1/TPOT 上升；排队的时间算进 TTFT；吞吐大致不变。
source $S/arms/x3-spf-rssm.sh
FLAGS+=(--max-running-requests 48)
