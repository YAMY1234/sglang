#!/bin/bash
set -u
X=/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op
ROOT=$X/r1210/n9prep
mkdir -p "$ROOT/runtime-smoke"
ACCOUNT=$(squeue -h -j 281711 -o %a)
srun --jobid=281711 --overlap -A "$ACCOUNT" -N1 -n1 -w rhea0025 --cpu-bind=none -t 25 \
  --comment='lead=kimi31pro-atrium-maxtput;task=n9prep;expect=runtime-H8-off-on-off-equals-static' --job-name=n9prep-smoke \
  --export=ALL,GPOOL_CLAIM=02d81ced,GPOOL_GPUS=1 \
  --container-image="$X/image-cache/lmsysorg+sglang+dev-kimi-k31-pro-cu134-a42079a8d129.sqsh" \
  --no-container-entrypoint --no-container-mount-home \
  --container-mounts="$X:$X,$X/packages/sgl-deep-gemm-0.2.8-eae77ab8b7e1/deep_gemm:/opt/sglang/lib/python3.12/site-packages/deep_gemm:ro" \
  bash "$ROOT/runtime/smoke_node.sh" > "$ROOT/runtime-smoke/srun.out" 2> "$ROOT/runtime-smoke/srun.err" < /dev/null
rc=$?
printf '%s\n' "$rc" > "$ROOT/runtime-smoke/RC"
exit "$rc"
