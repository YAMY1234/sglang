# 容量（128 棵树）：x2 + lazy 策略 + decode 不锁命中的 checkpoint。每个在跑请求占的状态槽从 5 个降到 3 个（main `state_policy.slots_per_request`），不改代码。
source $S/arms/x2-s7-bf16-ckpt3.sh
FLAGS+=(--mamba-radix-cache-strategy extra_buffer_lazy)
ENVS+=(SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1)
