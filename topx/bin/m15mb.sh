#!/bin/bash
# TOPX12 copy of mtpeng2/bin/mb.sh (12-17 11:3x): own dir $Y/topx (bench/, results/m15-TAG.json, logs/m15-TAG.log),
# task TOPX12-TAG, M12 image (fff414d) default, default bench d2a_rt.py (M15 follow-up runtime-build gate). One GPU of holder JOB / NODE, image + overlay OVL (FILES list), bench args after TAG.
# usage (Hecate login node): OVL=<dir> bash mb.sh JOB NODE GPU TAG [bench args...]
J=$1; N=$2; GP=$3; TAG=$4; shift 4
[ -z "$TAG" ] && { echo "usage: mb.sh JOB NODE GPU TAG [args]"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
O=$Y/topx
OVL=${OVL:?set OVL}
IMG=${IMG:-$L/q38fn-solis/img/sglang-f13-rubin-fff414d.sqsh}
[ -f "$IMG" ] || { echo "mb.sh: no image $IMG"; exit 3; }
OVM=$(grep '^python/' $OVL/FILES | sed "s#.*#$OVL/&:/sgl-workspace/sglang/&:ro#" | paste -sd, -)
mkdir -p $O/logs $O/results
# Hecate (12-17): srun from the login node fails (Slurm 26.05 vs slurmd 25.11): start the step from the node itself.
A=(srun --jobid=$J --overlap -N1 -n1 -w $N --cpu-bind=none --job-name=topx-m15-$TAG
  "--comment=lead=q38fn-rubin-solis;task=TOPX12-$TAG"
  --export=ALL,CUDA_VISIBLE_DEVICES=$GP,PYTHONDONTWRITEBYTECODE=1,TORCH_EXTENSIONS_DIR=/tmp/m15-ext-$GP,SGLANG_JIT_CACHE_DIR=/tmp/m15-jit-$GP,CUTE_DSL_CACHE_DIR=/tmp/m15-cute-$GP,TRITON_CACHE_DIR=/tmp/m15-triton-$GP
  --container-image=$IMG --container-mounts=$L:$L,$OVM --no-container-mount-home --container-workdir=/tmp
  timeout -k 10 ${TMO:-900} ${PRE} python3 $O/bench/${PY:-d2a_rt.py} --out $O/results/m15-$TAG.json "$@")
cd /tmp
ssh -o BatchMode=yes -o StrictHostKeyChecking=no $N "cd /tmp && $(printf '%q ' "${A[@]}")" > $O/logs/m15-$TAG.log 2>&1 < /dev/null
rc=$?
echo "ended topx-m15 $TAG: job $J node $N gpu $GP rc $rc log $O/logs/m15-$TAG.log"
