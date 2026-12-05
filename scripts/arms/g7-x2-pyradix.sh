# 只差开关 #7：x2 + Python 版 radix tree core（GB300 397B 上高并发吞吐 +4%，低并发不变）。
source $S/arms/x2-s7-bf16-ckpt3.sh
ENVS+=(SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python)
