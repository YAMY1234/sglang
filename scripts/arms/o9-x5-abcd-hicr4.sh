# 低并发变体 + norm 融合 + HiCache 主机层 ratio 4。依据：o3 的 KV 池只有约 33 万 token，主机层按 GPU 池的倍数给，ratio 2 时主机 KV 也只有约 66 万；
# 16 棵时命中 0.747 对 x4 的 0.764，差的 1.7 个点全在「整段长前缀没命中」那一类（x3 / x4 在 16 棵这一类是 0.2–0.6）。ratio 4 把主机 KV 补回约 132 万。
source $S/arms/o6-x5-abcd.sh
FLAGS+=(--hicache-ratio 4)
