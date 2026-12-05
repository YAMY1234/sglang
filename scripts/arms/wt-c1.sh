# worktrial launch.sh 的 c1 预设（逐字照抄，见 wt-common.sh）。
source $S/arms/wt-common.sh
FLAGS+=(--max-running-requests 4 --max-mamba-cache-size 48 --hybrid-cache-checkpoints-level 3)
