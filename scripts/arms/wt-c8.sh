# worktrial launch.sh 的 c8 预设（逐字照抄，见 wt-common.sh）。
source $S/arms/wt-common.sh
FLAGS+=(--max-running-requests 12 --max-mamba-cache-size 80 --hybrid-cache-checkpoints-level 3)
