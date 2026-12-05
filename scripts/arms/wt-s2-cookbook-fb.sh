# worktrial s2-cookbook 的回退 B（回退 A 也 OOM 时用）：chunk 和 max-prefill 都降到 16384，不带 --cuda-graph-max-bs-prefill。
source $S/arms/wt-s2-cookbook.sh
FLAGS+=(--chunked-prefill-size 16384 --max-prefill-tokens 16384)
