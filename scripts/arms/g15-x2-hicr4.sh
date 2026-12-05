# 容量（128 棵树）：x2 + HiCache 主机层放大一倍（ratio 2 → 4：主机上的 KV 和 GDN 状态槽都翻倍，状态槽 321 → 641）。看主机层大小是不是 128 棵树命中掉下来的原因。
source $S/arms/x2-s7-bf16-ckpt3.sh
FLAGS+=(--hicache-ratio 4)
