#!/bin/bash
set -euo pipefail
HA=/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op
root=$HA/r1210/m1-1boot/functional
name=$1
atrium=$2
revision=$3
claim=$4
job=$5
host=$6
export GPOOL_GPUS=$7
out=$root/$name
mkdir "$out"
setsid nohup srun -A coreai_comparch_inferencex --jobid="$job" --overlap -N1 -n1 -w "$host" --cpu-bind=none -t 30 -J m1-1boot-pd --comment='lead=kimi31pro-atrium-maxtput;task=m1-1boot' --export=ALL,GPOOL_CLAIM="$claim",GPOOL_GPUS --container-image="$HA/image-cache/lmsysorg+sglang+dev-kimi-k31-pro-cu134-a42079a8d129.sqsh" --no-container-entrypoint --no-container-mount-home --container-mounts="$HA:$HA,$atrium:$atrium:ro" --input=none bash "$root/pd-in-container.sh" "$root" "$atrium" "$revision" "$out" > "$out/srun.out" 2> "$out/srun.err" < /dev/null &
printf '%s\n' "$!" > "$out/srun.pid"
printf '%s\n' "$out"
