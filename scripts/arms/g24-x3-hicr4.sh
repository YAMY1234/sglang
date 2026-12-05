# 容量（128 棵树）：x3 + HiCache 主机层 ratio 2 → 4（主机池 77 → 154 GiB）。和 g23 一起量主机层大小对命中的弹性。一个作业（480 GiB 内存上限）里同时只放一个这样的服务。
source $S/arms/x3-spf-rssm.sh
FLAGS+=(--hicache-ratio 4)
