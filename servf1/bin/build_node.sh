#!/bin/bash
# SERVF1 (12-17): run build_core.sh SHA MODE as a CPU-only container step (no GPU: --gres=none, NVIDIA_VISIBLE_DEVICES=void)
# of holder JOB on NODE, in the served image. Started on the node by hec1/bin/onnode.sh (BACKFILL item servf1-build via
# servf1/bin/buildgo.py). usage: [SERVF1_JOBS=32] build_node.sh JOB NODE SHA build|test
J=$1; N=$2; SHA=$3; MODE=$4
[ -n "$J" ] && [ -n "$N" ] && [ -n "$SHA" ] && [ -n "$MODE" ] || { echo "usage: build_node.sh JOB NODE SHA build|test"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
IMG=$L/q38fn-solis/img/sglang-f13-rubin-acafb9e.sqsh
[ -e $IMG ] || { echo "MISSING $IMG"; exit 5; }
[ "$(hostname -s)" = "$N" ] || { echo "WRONG-NODE $(hostname -s) want $N"; exit 2; }
CM="lead=q38fn-rubin-solis;task=SERVF1-$MODE"
cd /tmp
srun --jobid=$J --overlap -N1 -n1 -w $N --cpu-bind=none --gres=none --job-name=servf1-$MODE --comment "$CM" \
  --export=ALL,NVIDIA_VISIBLE_DEVICES=void,CUDA_VISIBLE_DEVICES=,SERVF1_JOBS=${SERVF1_JOBS:-32} \
  --container-image=$IMG --container-mounts=$L:$L --container-workdir=/tmp --no-container-mount-home \
  timeout -k 10 $([ "$MODE" = build ] && echo 3000 || echo 1740) nice -n 19 bash $Y/servf1/bin/build_core.sh $SHA $MODE < /dev/null
rc=$?
echo "ended servf1-$MODE job $J node $N rc $rc"
exit $rc
