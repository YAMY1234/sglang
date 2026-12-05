# 并发 16 的状态槽 / KV 容量：两项一起 + HiCache（host 内存做第二级，默认 write_through、host 池 = 2 倍设备池）
# + SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1（缓存下来的 GDN checkpoint 只放 host 池，不占 GPU 状态槽）。
source $S/arms/t2-track-inf-cap.sh
FLAGS+=(--enable-hierarchical-cache)
ENVS+=(SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1)
