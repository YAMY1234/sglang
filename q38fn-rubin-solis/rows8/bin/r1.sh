#!/bin/bash
# ROWS8 r1 (12-17): one Hecate node of holder JOB, served M13 image (IMG) + overlay OVL:
#  (a) cc_all.py on GPU 0 (image tree vs tree + OVL: rows 4-6 FceFront PTX identical, rows 8 forms compile)
#  (b) pr4r8.py 4-rank rig at --rows 4, then --rows 8 (bench args after TAG), CVD set with env inside the step.
# OVL2 / BOVL2 / IMG2 (optional): the same cc on another line (base = IMG2 + BOVL2, new = + OVL2 kernels files).
# Copy of mb4.sh's step form (srun started from the node). usage (gpool-ssh to the login node): OVL=<dir> bash r1.sh JOB NODE TAG [args]
J=$1; N=$2; TAG=$3; shift 3
[ -z "$TAG" ] && { echo "usage: r1.sh JOB NODE TAG [args]"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
O=$Y/rows8
OVL=${OVL:?set OVL}
IMG=${IMG:-$L/q38fn-solis/img/sglang-f13-rubin-a1b5081.sqsh}
OVM=$(grep '^python/' $OVL/FILES | sed "s#.*#$OVL/&:/sgl-workspace/sglang/&:ro#" | paste -sd, -)
mkdir -p $O/logs $O/results
EXP=ALL,PYTHONDONTWRITEBYTECODE=1,TORCH_EXTENSIONS_DIR=/tmp/r8p4-ext,SGLANG_JIT_CACHE_DIR=/tmp/r8p4-jit,CUTE_DSL_CACHE_DIR=/tmp/r8p4-cute,TRITON_CACHE_DIR=/tmp/r8p4-triton,OMP_NUM_THREADS=4
step() {  # step NAME MOUNTS CMD...
  local nm=$1 mnt=$2; shift 2
  local A=(srun --jobid=$J --overlap -N1 -n1 -w $N --cpu-bind=none --job-name=rows8-$TAG-$nm
    "--comment=lead=q38fn-rubin-solis;task=ROWS8-$TAG" --export=$EXP
    --container-image=$IMG --container-mounts=$mnt --no-container-mount-home --container-workdir=/tmp "$@")
  ssh -o BatchMode=yes -o StrictHostKeyChecking=no $N "cd /tmp && $(printf '%q ' "${A[@]}")" < /dev/null
}
cd /tmp
{
  echo "r1 $TAG job $J node $N img $(basename $IMG) ovl $OVL start $(date -u +%FT%TZ)"
  step cc "$L:$L" env CUDA_VISIBLE_DEVICES=0 timeout -k 10 1200 python3 $O/bench/cc_all.py $OVL $O/results/$TAG-cc
  echo "cc rc $?"
  if [ -n "$OVL2" ]; then  # the C1 line: base = IMG2 + BOVL2 mounted, new = that + OVL2's kernels files
    BM2=$(grep '^python/' $BOVL2/FILES | sed "s#.*#$BOVL2/&:/sgl-workspace/sglang/&:ro#" | paste -sd, -)
    IMG0=$IMG; IMG=$IMG2
    step cc2 "$L:$L,$BM2" env CUDA_VISIBLE_DEVICES=0 timeout -k 10 1200 python3 $O/bench/cc_all.py $OVL2 $O/results/$TAG-cc2
    echo "cc2 rc $?"
    IMG=$IMG0
  fi
  for R in 4 8; do
    MP=$((29600 + RANDOM % 300))
    step r$R "$L:$L,$OVM" env CUDA_VISIBLE_DEVICES=0,1,2,3 timeout -k 10 ${TMO:-1500} python3 -m torch.distributed.run \
      --nproc_per_node 4 --master_port $MP $O/bench/pr4r8.py --rows $R --out $O/results/$TAG-r$R.json "$@"
    echo "rig rows $R rc $?"
  done
  echo "r1 $TAG end $(date -u +%FT%TZ)"
} > $O/logs/$TAG.log 2>&1
echo "ended rows8 $TAG: job $J node $N log $O/logs/$TAG.log"
