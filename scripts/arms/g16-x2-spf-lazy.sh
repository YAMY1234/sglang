# 容量（128 棵树）：x2 + 短 prefill 优先 + lazy 策略 + decode 不锁（都在 main 上，不改代码）。过载时让缓存还热的请求先跑，同时每请求少占状态槽。
source $S/arms/x2-s7-bf16-ckpt3.sh
FLAGS+=(--schedule-policy shortest-prefill-first --mamba-radix-cache-strategy extra_buffer_lazy)
ENVS+=(SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1)
