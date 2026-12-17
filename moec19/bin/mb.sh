#!/bin/bash
# MOEC19 one-GPU step (copy of d2b1/bin/mb.sh 12-17 12:5x): own dir $Y/moec19, task MOEC19-TAG, default bench fc1bw.py,
# overlay optional (fc1bw imports no sglang). Step started from the node (Hecate login srun is refused).
# usage (Rhea or Hecate login node): [OVL=<dir>] [PY=x.py] [TMO=s] bash mb.sh JOB NODE GPU TAG [bench args...]
J=$1; N=$2; GP=$3; TAG=$4; shift 4
[ -z "$TAG" ] && { echo "usage: mb.sh JOB NODE GPU TAG [args]"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
O=$Y/moec19
IMG=${IMG:-$(ls $L/q38fn-solis/img/sglang-v6f-rubin-2778443.sqsh $L/q38fn-solis/img/sglang-v6f-rubin-2778443-reg.sqsh 2>/dev/null | head -1)}
[ -z "$IMG" ] && { echo "mb.sh: no V6f image on this cluster"; exit 3; }
MNT=$L:$L
if [ -n "$OVL" ]; then
  MNT=$MNT,$(grep '^python/' $OVL/FILES | sed "s#.*#$OVL/&:/sgl-workspace/sglang/&:ro#" | paste -sd, -)
fi
mkdir -p $O/logs $O/results
A=(srun --jobid=$J --overlap -N1 -n1 -w $N --cpu-bind=none --job-name=moec19-$TAG
  "--comment=lead=q38fn-rubin-solis;task=MOEC19-$TAG"
  --export=ALL,CUDA_VISIBLE_DEVICES=$GP,PYTHONDONTWRITEBYTECODE=1,CUTE_DSL_CACHE_DIR=/tmp/moec19-cute-$GP,TRITON_CACHE_DIR=/tmp/moec19-triton-$GP
  --container-image=$IMG --container-mounts=$MNT --no-container-mount-home --container-workdir=/tmp
  timeout -k 10 ${TMO:-600} python3 $O/bench/${PY:-fc1bw.py} --out $O/results/$TAG.json "$@")
cd /tmp
ssh -o BatchMode=yes -o StrictHostKeyChecking=no $N "cd /tmp && $(printf '%q ' "${A[@]}")" > $O/logs/$TAG.log 2>&1 < /dev/null
rc=$?
echo "ended moec19 $TAG: job $J node $N gpu $GP rc $rc log $O/logs/$TAG.log"
exit $rc
