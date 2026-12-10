#!/bin/bash
set -euo pipefail
root=$1
atrium=$2
revision=$3
out=$4
export CUDA_VISIBLE_DEVICES=$GPOOL_GPUS OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
printf '%s.%s\n' "$SLURM_JOB_ID" "$SLURM_STEP_ID" > "$out/STEP"
nvidia-smi --query-gpu=name,uuid,clocks.sm,power.draw,power.limit --format=csv > "$out/gpu-before.csv"
set +e
python3 -I -B "$root/pd_check.py" --root "$root" --atrium "$atrium" --engine-revision "$revision" --out "$out"
rc=$?
printf '%s\n' "$rc" > "$out/RC"
set -e
nvidia-smi --query-gpu=name,uuid,clocks.sm,power.draw,power.limit --format=csv > "$out/gpu-after.csv"
exit "$rc"
