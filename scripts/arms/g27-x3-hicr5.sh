# 容量：x3 + HiCache 主机层 ratio 2 → 5（约 193 GiB / 卡；8 卡 2 TB 的节点上每卡能给到的上限档）。
# 依据：ratio 4 在 64 棵命中 0.697 → 0.711、1/TPOT p50 +6%–15%，而且主机 KV 池（252 万 token）和 GDN 状态池（641 槽）仍然是满的；32 棵时 ratio 2 的主机池也是满的。128 棵（深度过载）ratio 4 只多 0.4 个点，不在那一档测。
source $S/arms/x3-spf-rssm.sh
FLAGS+=(--hicache-ratio 5)
