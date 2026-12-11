#!/bin/bash
set -u
X=/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op
R=$X/r1210/v2acc-b
mkdir -p "$R/step1-rubin"
ACCOUNT=$(squeue -h -j 284138 -o %a)
srun --jobid=284138 --overlap -A "$ACCOUNT" -N1 -n1 -w rhea0046 --cpu-bind=none -t 25 --comment='lead=kimi31pro-atrium-maxtput;task=v2acc-b' --job-name=v2acc-b-rubin --export=ALL,GPOOL_CLAIM=2e8581f8,GPOOL_GPUS=2 --input=none --container-image="$X/image-cache/lmsysorg+sglang+dev-kimi-k31-pro-cu134-a42079a8d129.sqsh" --no-container-entrypoint --no-container-mount-home --container-mounts="$X:$X,$X/packages/sgl-deep-gemm-0.2.8-eae77ab8b7e1/deep_gemm:/opt/sglang/lib/python3.12/site-packages/deep_gemm:ro" bash "$R/node_rubin.sh" "$@" > "$R/step1-rubin/stdout" 2> "$R/step1-rubin/stderr"
rc=$?
printf '%s\n' "$rc" > "$R/step1-rubin/RC"
exit "$rc"
