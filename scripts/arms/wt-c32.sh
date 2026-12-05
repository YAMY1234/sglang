# worktrial launch.sh 的 c32 预设（逐字照抄，见 wt-common.sh）。
source $S/arms/wt-common.sh
FLAGS+=(--kv-cache-dtype fp8_e4m3 --max-running-requests 32 --max-mamba-cache-size 160 --hybrid-cache-checkpoints-level 3 --schedule-policy shortest-prefill-first "${WT_HIC[@]}" --hicache-size 40)
