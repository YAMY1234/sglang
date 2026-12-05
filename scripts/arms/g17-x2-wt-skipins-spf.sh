# 容量（128 棵树）：g13（worktrial 分支代码 + prefill-only 状态缓存 + lazy + decode 不锁）再加短 prefill 优先，即对照方的容量和调度做法全部叠在我们的配置上。
source $S/arms/g13-x2-wt-slots.sh
FLAGS+=(--schedule-policy shortest-prefill-first)
