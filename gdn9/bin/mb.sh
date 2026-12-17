#!/bin/bash
# GDN9 rig step (copy of gdn8/bin/mb.sh): one GPU of holder JOB / NODE, M12 sqsh fff414d + overlay OVL (image-base form), bench args after TAG.
# usage (Hecate login node, inside gpool-ssh): OVL=<dir> bash mb.sh JOB NODE GPU TAG [bench args...]
J=$1; N=$2; GP=$3; TAG=$4; shift 4
[ -z "$TAG" ] && { echo "usage: mb.sh JOB NODE GPU TAG [args]"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
O=$Y/gdn9
OVL=${OVL:?set OVL}
IMG=${IMG:-$L/q38fn-solis/img/sglang-f13-rubin-fff414d.sqsh}
[ -f "$IMG" ] || { echo "mb.sh: no image $IMG"; exit 3; }
OVM=$(grep '^python/' $OVL/FILES | sed "s#.*#$OVL/&:/sgl-workspace/sglang/&:ro#" | paste -sd, -)
mkdir -p $O/logs $O/results
# Hecate: srun from the login node fails (Slurm version skew), so the step starts from the node (ssh hop inside gpool-ssh).
A=(srun --jobid=$J --overlap -N1 -n1 -w $N --cpu-bind=none --job-name=gdn9-$TAG
  "--comment=lead=q38fn-rubin-solis;task=GDN9-$TAG"
  --export=ALL,CUDA_VISIBLE_DEVICES=$GP,PYTHONDONTWRITEBYTECODE=1,TORCH_EXTENSIONS_DIR=/tmp/g9-ext-$GP,SGLANG_JIT_CACHE_DIR=/tmp/g9-jit-$GP,CUTE_DSL_CACHE_DIR=/tmp/g9-cute-$GP,TRITON_CACHE_DIR=/tmp/g9-triton-$GP
  --container-image=$IMG --container-mounts=$L:$L,$OVM --no-container-mount-home --container-workdir=/tmp
  timeout -k 10 ${TMO:-900} ${PRE} python3 $O/mb/${PY:-gdn9_mb.py} --out $O/results/$TAG.json "$@")
cd /tmp
ssh -o BatchMode=yes -o StrictHostKeyChecking=no $N "cd /tmp && $(printf '%q ' "${A[@]}")" > $O/logs/$TAG.log 2>&1 < /dev/null
rc=$?
echo "ended gdn9 $TAG: job $J node $N gpu $GP rc $rc log $O/logs/$TAG.log"
