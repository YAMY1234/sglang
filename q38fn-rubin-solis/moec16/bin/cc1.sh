#!/bin/bash
# MOEC16 compile check (1 GPU, no kernel launch): cc16.py in the V6f image on node N of holder J (srun started from the
# node, Hecate hop). usage (via gpool-ssh to the login node): bash cc1.sh JOB NODE CVD TAG BASE_OVL NEW_OVL
J=$1; N=$2; GP=$3; TAG=$4; BO=$5; NO=$6
[ -z "$NO" ] && { echo "usage: cc1.sh JOB NODE CVD TAG BASE_OVL NEW_OVL"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
O=$Y/moec16
IMG=${IMG:-$(ls $L/q38fn-solis/img/sglang-v6f-rubin-2778443.sqsh $L/q38fn-solis/img/sglang-v6f-rubin-2778443-reg.sqsh 2>/dev/null | head -1)}
[ -z "$IMG" ] && { echo "cc1.sh: no V6f image on this cluster"; exit 3; }
mkdir -p $O/logs $O/cc
A=(srun --jobid=$J --overlap -N1 -n1 -c 8 -w $N --cpu-bind=none --job-name=moec16-$TAG
  "--comment=lead=q38fn-rubin-solis;task=MOEC16-$TAG"
  --export=ALL,PYTHONDONTWRITEBYTECODE=1,OMP_NUM_THREADS=1
  --container-image=$IMG --container-mounts=$L:$L --no-container-mount-home --container-workdir=/tmp
  env CUDA_VISIBLE_DEVICES=$GP timeout -k 10 1500 python3 $O/bench/cc16.py $BO $NO $O/cc/$TAG)
cd /tmp
ssh -o BatchMode=yes -o StrictHostKeyChecking=no $N "cd /tmp && $(printf '%q ' "${A[@]}")" > $O/logs/$TAG.log 2>&1 < /dev/null
rc=$?
echo "ended moec16 $TAG: job $J node $N cvd $GP rc $rc log $O/logs/$TAG.log"
