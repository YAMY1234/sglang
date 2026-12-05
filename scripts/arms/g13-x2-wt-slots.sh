# 容量（128 棵树）：zb-x2-wt-skipins（worktrial 分支代码 + prefill-only 状态缓存）再加 lazy + decode 不锁，即对照方那套「每请求少占状态槽」的做法叠在我们的配置上。
source $S/arms/zb-x2-wt-skipins.sh
FLAGS+=(--mamba-radix-cache-strategy extra_buffer_lazy)
ENVS+=(SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1)
