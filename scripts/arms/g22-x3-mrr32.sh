# x3 + 服务端同时在跑的请求数上限 32（对照方最终配置用的值）。和 g21 一起看这个上限把 128 棵树的点往哪边推。
source $S/arms/x3-spf-rssm.sh
FLAGS+=(--max-running-requests 32)
