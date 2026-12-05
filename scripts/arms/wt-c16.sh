# worktrial launch.sh 的 c16 预设（逐字照抄，见 wt-common.sh）。
source $S/arms/wt-common.sh
FLAGS+=(--max-running-requests 16 --max-mamba-cache-size 96 --hybrid-cache-checkpoints-level 3 --schedule-policy shortest-prefill-first "${WT_HIC[@]}" --hicache-ratio 2)
