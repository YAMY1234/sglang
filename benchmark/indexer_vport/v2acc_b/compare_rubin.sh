#!/bin/bash
set -u
X=/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op
R=$X/r1210/v2acc-b
mkdir -p "$R/step1"
for i in $(seq 1 120); do
  test ! -f "$R/step1-rubin/RC" || break
  sleep 5
done
if test "$(cat "$R/step1-rubin/RC" 2>/dev/null)" != 0; then
  echo 'Rubin export missing or failed' > "$R/step1/compare.stderr"
  echo 1 > "$R/step1/compare.RC"
  exit 1
fi
ACCOUNT=$(squeue -h -j 284138 -o %a)
srun --jobid=284138 --overlap -A "$ACCOUNT" -N1 -n1 -w rhea0046 --cpu-bind=none -t 5 --comment='lead=kimi31pro-atrium-maxtput;task=v2acc-b' --job-name=v2acc-b-compare --export=ALL,GPOOL_CLAIM=2e8581f8,GPOOL_GPUS=2 --input=none --container-image="$X/image-cache/lmsysorg+sglang+dev-kimi-k31-pro-cu134-a42079a8d129.sqsh" --no-container-entrypoint --no-container-mount-home --container-mounts="$X:$X" env OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=2 python3 "$R/checker/verify_v2_cross_gpu.py" compare --rubin "$R/step1-rubin/data" --gb300 "$R/step1-gb300/data" --out "$R/step1/compare.json" > "$R/step1/compare.stdout" 2> "$R/step1/compare.stderr"
rc=$?
printf '%s\n' "$rc" > "$R/step1/compare.RC"
exit "$rc"
