#!/bin/bash
set -u
HA=/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op
R=$HA/r1210/v2acc-b
export GPOOL_GPUS=0,1,2,3 OMP_NUM_THREADS=4
mkdir -p "$R/step1-gb300"
srun --jobid=1132424 --overlap -A coreai_comparch_inferencex -N1 -n1 -w nvl72d034-t06 --cpu-bind=none -t 25 --comment='lead=kimi31pro-atrium-maxtput;task=v2acc-b' --job-name=v2acc-b-gb300 --export=ALL,GPOOL_CLAIM=a125678b,GPOOL_GPUS --input=none --container-image="$HA/image-cache/lmsysorg+sglang+dev-kimi-k31-pro-cu134-a42079a8d129.sqsh" --no-container-entrypoint --no-container-mount-home --container-mounts="$HA:$HA,$HA/atrium-port-gb300/packages/sgl-deep-gemm-0.2.8-eae77ab8b7e1/deep_gemm:/opt/sglang/lib/python3.12/site-packages/deep_gemm:ro" bash "$R/node_gb300.sh" > "$R/step1-gb300/stdout" 2> "$R/step1-gb300/stderr"
rc=$?
printf '%s\n' "$rc" > "$R/step1-gb300/RC"
exit "$rc"
