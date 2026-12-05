# o7（x5 + 主机层 ratio 4）+ 每条路径最多留 2 个 GDN 状态（level 3 默认不限）。有上限时主机层的副本也计入上限，尾部、分叉点、被锁的节点不删。
# 预期：每条路径占的状态槽变少，同样的池子能留住更多会话（>16K 那一类变小）；代价是 prompt 中间的 checkpoint 变少（513–16K 那一类变大）。不改代码。
source $S/arms/o7-x5-hicr4.sh
FLAGS+=(--mamba-max-states-per-path 2)
