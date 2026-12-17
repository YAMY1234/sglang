#!/bin/bash
# MOEC20 copy (12-17 15:0x): O = $Y/moec20 (bench pr4.py with bdl tokens b<p><k|h>, --reps-t).
# SX1 copy (12-17 13:5x): O = $Y/sx1 (bench pr4.py with arm token sx).
# MOEC19 copy (12-17 12:5x): O = $Y/moec19 (bench pr4.py with arm token hs).
# MOEC15 copy of MOEC14 4-rank rig step (12-17): torchrun --nproc_per_node 4 on one Hecate node of holder JOB, CVD = 4 local GPUs,
# V6f image + overlay OVL, bench $PY (default pr4.py), args after TAG. Copy of mb.sh (srun started from the node).
# CVD is set with env inside the step: srun --export splits on commas, so a list there exposes only the first GPU.
# usage (via gpool-ssh to the login node): OVL=<dir> bash mb4.sh JOB NODE CVD TAG [bench args...]
J=$1; N=$2; GP=$3; TAG=$4; shift 4
[ -z "$TAG" ] && { echo "usage: mb4.sh JOB NODE CVD TAG [args]"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
O=$Y/moec20
OVL=${OVL:?set OVL}
IMG=${IMG:-$(ls $L/q38fn-solis/img/sglang-v6f-rubin-2778443.sqsh $L/q38fn-solis/img/sglang-v6f-rubin-2778443-reg.sqsh 2>/dev/null | head -1)}
[ -z "$IMG" ] && { echo "mb4.sh: no V6f image on this cluster"; exit 3; }
OVM=$(grep '^python/' $OVL/FILES | sed "s#.*#$OVL/&:/sgl-workspace/sglang/&:ro#" | paste -sd, -)
MP=${MP:-$((29600 + RANDOM % 300))}
mkdir -p $O/logs $O/results
A=(srun --jobid=$J --overlap -N1 -n1 -w $N --cpu-bind=none --job-name=moec20-$TAG
  "--comment=lead=q38fn-rubin-solis;task=MOEC20-$TAG"
  --export=ALL,PYTHONDONTWRITEBYTECODE=1,TORCH_EXTENSIONS_DIR=/tmp/moec20p4-ext,SGLANG_JIT_CACHE_DIR=/tmp/moec20p4-jit,CUTE_DSL_CACHE_DIR=/tmp/moec20p4-cute,TRITON_CACHE_DIR=/tmp/moec20p4-triton,OMP_NUM_THREADS=4
  --container-image=$IMG --container-mounts=$L:$L,$OVM --no-container-mount-home --container-workdir=/tmp
  env CUDA_VISIBLE_DEVICES=$GP timeout -k 10 ${TMO:-1500} python3 -m torch.distributed.run --nproc_per_node 4 --master_port $MP
  $O/bench/${PY:-pr4.py} --out $O/results/$TAG.json "$@")
cd /tmp
ssh -o BatchMode=yes -o StrictHostKeyChecking=no $N "cd /tmp && $(printf '%q ' "${A[@]}")" > $O/logs/$TAG.log 2>&1 < /dev/null
rc=$?
echo "ended moec20 $TAG: job $J node $N cvd $GP rc $rc log $O/logs/$TAG.log"
