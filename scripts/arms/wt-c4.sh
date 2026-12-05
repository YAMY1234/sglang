# worktrial launch.sh 的 c4 预设（逐字照抄，见 wt-common.sh）。
source $S/arms/wt-common.sh
FLAGS+=(--max-running-requests 8 --max-mamba-cache-size 64 --hybrid-cache-checkpoints-level 3)
