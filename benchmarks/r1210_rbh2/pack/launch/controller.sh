#!/bin/bash
# This single step runs on the dedicated CPU head. The native harness launches the workers.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
export SLURM_NODELIST=$RB9_NODES SLURM_JOB_NODELIST=$RB9_NODES
export SLURM_JOB_NUM_NODES=9 SLURM_NNODES=9
export SRTCTL_ITERATION_OUTPUT_ID="$SLURM_JOB_ID.$SLURM_STEP_ID"
export SRTCTL_OUTPUT_DIR="$RB9_RUN/output/$SRTCTL_ITERATION_OUTPUT_ID"
export ARIA_HOLDER_LOADER=recipe
if [[ ${RB9_PRINT_ONLY:-0} == 1 ]]; then
    mode=dry
else
    mode=live
    # S21R retained a 150-minute client envelope despite a longer scored holder.
    # The official client uses it for result drain; DURATION independently stays 3600.
    start=$(date +%s)
    export RB9_CONTROLLER_START=$start
    original_end=$((start + 9000))
    export ARIA_ITERATION_END_TIME=$((original_end < RB9_HOLDER_SAFE_END ? original_end : RB9_HOLDER_SAFE_END))
fi
python3 -I -B "$here/entered.py" "$RB9_RUN" "$mode"
if [[ $mode == dry ]]; then
    exec bash "$RB9_RUN/dry-sweep.sh"
fi
exec bash "$RB9_RUN/sweep.sh"
