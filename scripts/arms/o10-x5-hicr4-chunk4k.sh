# o7（x5 + 主机层 ratio 4）+ prefill chunk 4096：level 3 下每个 chunk 末尾发一个 GDN checkpoint，chunk 减半 = checkpoint 网格加密一倍。
# 依据（子 agent C，12-05 04:15）：513–16K 那类命中差里 0.66–0.99 个点是子 agent 第一次分叉，公共前缀停在来源请求的 prompt 中间，
# 只能从上一个 8192 边界的 checkpoint 起算（平均差约 4K）。预期这一类减半（命中 +0.3–0.5 个点）；代价是每条路径的状态数翻倍，要看状态池压力。
source $S/arms/o7-x5-hicr4.sh
FLAGS+=(--chunked-prefill-size 4096)
