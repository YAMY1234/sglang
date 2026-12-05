# 主机层里 GDN 状态池单独加大：KV 仍是 ratio 4（82.7 GB），状态池 ratio 7（1,121 槽，约 88 GB）。主机内存合计约 192 GiB，和 ratio 5（o8，193 GiB）同价。
# 依据（子 agent C，12-05 04:58）：64 棵、ratio 4 时主机层状态池是满的（641 / 641）；状态被淘汰后对应的 KV 前缀用不上（>16K 整段没命中那一类）。
# 需要 $W/src/opt4（opt3 + 34ed6eb095：SGLANG_HICACHE_MAMBA_HOST_RATIO 不再限定平台）。
source $S/arms/o7-x5-hicr4.sh
SRC=$W/src/opt4
ENVS+=(SGLANG_HICACHE_MAMBA_HOST_RATIO=7)
