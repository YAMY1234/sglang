# 并发 16 的状态槽：两项一起 + 每个在跑的请求少占状态槽。
# SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1：decode 期间不锁住命中的前缀 checkpoint（已经拷到请求自己的槽里），每个请求少占 1 个常驻槽；
# --mamba-radix-cache-strategy extra_buffer_lazy：ping-pong 槽从 2 个减到先分 1 个。
source $S/arms/t2-track-inf-cap.sh
FLAGS+=(--mamba-radix-cache-strategy extra_buffer_lazy)
ENVS+=(SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1)
