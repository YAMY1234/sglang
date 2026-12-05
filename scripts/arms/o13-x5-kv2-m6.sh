# KV 主机池不加（默认 ratio 2，41.4 GB），只把 GDN 状态池加到 ratio 6（961 槽，约 75 GB）。主机内存合计约 127 GiB（ratio 3 是 116，ratio 4 是 154）。
# 用来分清 ratio 2 → 4 的收益来自 KV 池还是状态池：命中接近 o7（0.710）就说明主要是状态池。
source $S/arms/o5-x5.sh
SRC=$W/src/opt4
ENVS+=(SGLANG_HICACHE_MAMBA_HOST_RATIO=6)
