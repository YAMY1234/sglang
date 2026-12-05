# 切分判别（lead 07:1x 交办）：x3 原样（chunk 默认 8192），只加私有 DeepGEMM 缓存目录（只改缓存位置，不改数值）。
source $S/arms/x3-spf-rssm.sh
ENVS+=(SGLANG_DG_CACHE_DIR=/root/.cache/sglang/dg-pr37)
