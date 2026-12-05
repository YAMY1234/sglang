# 容量（128 棵树）：x3 + HiCache 主机层 ratio 2 → 3（主机池 77 → 116 GiB：KV 126 万 → 190 万 token，GDN 状态槽 321 → 481）。
# 依据：x3 在 128 棵树时命中 0.689、理想 0.724，差的 3.5 个点里 3.7 个点来自 59 个整条没命中的长请求；结束时主机 KV 池是满的（126.2 万 / 126.3 万）。
source $S/arms/x3-spf-rssm.sh
FLAGS+=(--hicache-ratio 3)
