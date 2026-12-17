#!/bin/bash
# D2B1 copy of mtpeng1/bin/mb.sh (12-17 10:5x): own dir $Y/d2b1, task D2B1-TAG, default bench d2b_chain.py.
# MTPENG1 copy of moec14/bin/mb.sh (12-17 08:1x).
# MOEC10 microbench (copy of shx2/bin/mb.sh 12-17 05:xx). SHX2: copy of shx1/bin/mb.sh; SHX1: copy of moec6/bin/mb.sh). MOEC6 microbench (cluster-portable since 12-17: Rhea or Hecate login node) (from moec4/bin/mb.sh) step: one GPU of holder JOB / NODE, V6f image + overlay OVL (default m2b), bench args after TAG. PRE: optional command prefix (e.g. compute-sanitizer).
# usage (Rhea or Hecate login node): OVL=<dir> bash mb.sh JOB NODE GPU TAG [bench args...]
J=$1; N=$2; GP=$3; TAG=$4; shift 4
[ -z "$TAG" ] && { echo "usage: mb.sh JOB NODE GPU TAG [args]"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
O=$Y/d2b1
OVL=${OVL:?set OVL}
# V6f image: Rhea has sglang-v6f-rubin-2778443.sqsh, Hecate the same bytes as ...-reg.sqsh (13521498112 B)
IMG=${IMG:-$(ls $L/q38fn-solis/img/sglang-v6f-rubin-2778443.sqsh $L/q38fn-solis/img/sglang-v6f-rubin-2778443-reg.sqsh 2>/dev/null | head -1)}
[ -z "$IMG" ] && { echo "mb.sh: no V6f image on this cluster"; exit 3; }
OVM=$(grep '^python/' $OVL/FILES | sed "s#.*#$OVL/&:/sgl-workspace/sglang/&:ro#" | paste -sd, -)
mkdir -p $O/logs $O/results
# Hecate (12-17): login Slurm 26.05 vs slurmd 25.11 -> srun from the login node fails ("Insane message length"), so the
# step is started from the node itself (ssh hop inside gpool-ssh; pam lets us in while the holder runs there).
A=(srun --jobid=$J --overlap -N1 -n1 -w $N --cpu-bind=none --job-name=d2b1-$TAG
  "--comment=lead=q38fn-rubin-solis;task=D2B1-$TAG"
  --export=ALL,CUDA_VISIBLE_DEVICES=$GP,PYTHONDONTWRITEBYTECODE=1,TORCH_EXTENSIONS_DIR=/tmp/d2b1-ext-$GP,SGLANG_JIT_CACHE_DIR=/tmp/d2b1-jit-$GP,CUTE_DSL_CACHE_DIR=/tmp/d2b1-cute-$GP,TRITON_CACHE_DIR=/tmp/d2b1-triton-$GP
  --container-image=$IMG --container-mounts=$L:$L,$OVM --no-container-mount-home --container-workdir=/tmp
  timeout -k 10 ${TMO:-900} ${PRE} python3 $O/bench/${PY:-d2b_chain.py} --out $O/results/$TAG.json "$@")
cd /tmp
ssh -o BatchMode=yes -o StrictHostKeyChecking=no $N "cd /tmp && $(printf '%q ' "${A[@]}")" > $O/logs/$TAG.log 2>&1 < /dev/null
rc=$?
echo "ended d2b1 $TAG: job $J node $N gpu $GP rc $rc log $O/logs/$TAG.log"
