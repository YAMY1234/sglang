#!/bin/bash
# DEP1 copy of topx/bin/m15mb.sh (12-17 13:5x): own dir $Y/dep1 (bench/, results/TAG.json, logs/TAG.log),
# task DEP1-TAG, M12 image (fff414d) default (the M15 base image), default bench dep1_rig.py. One GPU of holder JOB / NODE, image + overlay OVL (FILES list), bench args after TAG.
# usage (Hecate login node): OVL=<dir> bash mb.sh JOB NODE GPU TAG [bench args...]
J=$1; N=$2; GP=$3; TAG=$4; shift 4
[ -z "$TAG" ] && { echo "usage: mb.sh JOB NODE GPU TAG [args]"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
O=$Y/dep1
OVL=${OVL:?set OVL}
IMG=${IMG:-$L/q38fn-solis/img/sglang-f13-rubin-fff414d.sqsh}
[ -f "$IMG" ] || { echo "mb.sh: no image $IMG"; exit 3; }
OVM=$(grep '^python/' $OVL/FILES | sed "s#.*#$OVL/&:/sgl-workspace/sglang/&:ro#" | paste -sd, -)
mkdir -p $O/logs $O/results
# Hecate (12-17): srun from the login node fails (Slurm 26.05 vs slurmd 25.11): start the step from the node itself.
A=(srun --jobid=$J --overlap -N1 -n1 -w $N --cpu-bind=none --job-name=dep1-$TAG
  "--comment=lead=q38fn-rubin-solis;task=DEP1-$TAG"
  --export=ALL,CUDA_VISIBLE_DEVICES=$GP,PYTHONDONTWRITEBYTECODE=1,TORCH_EXTENSIONS_DIR=/tmp/dep1-ext-$GP,SGLANG_JIT_CACHE_DIR=/tmp/dep1-jit-$GP,CUTE_DSL_CACHE_DIR=/tmp/dep1-cute-$GP,TRITON_CACHE_DIR=/tmp/dep1-triton-$GP
  --container-image=$IMG --container-mounts=$L:$L,$OVM --no-container-mount-home --container-workdir=/tmp
  timeout -k 10 ${TMO:-900} ${PRE} python3 $O/bench/${PY:-dep1_rig.py} --out $O/results/$TAG.json "$@")
cd /tmp
ssh -o BatchMode=yes -o StrictHostKeyChecking=no $N "cd /tmp && $(printf '%q ' "${A[@]}")" > $O/logs/$TAG.log 2>&1 < /dev/null
rc=$?
echo "ended dep1 $TAG: job $J node $N gpu $GP rc $rc log $O/logs/$TAG.log"
