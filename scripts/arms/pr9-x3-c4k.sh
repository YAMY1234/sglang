# 切分判别：x3 + --chunked-prefill-size 4096，其他和 pr8 完全相同（同一个私有 DeepGEMM 缓存目录）。
source $S/arms/pr8-x3-c8k.sh
FLAGS+=(--chunked-prefill-size 4096)
