#!/bin/bash
# Q10B1 1-GPU rig step (copy of mtpeng1/bin/mb.sh 12-17): one GPU of holder JOB / NODE, M12 image (MB_IMG of the C1
# line) + overlay OVL, python3 $Y/q10b1/rig/${PY:-sdsrig.py} --out $Y/q10b1/results/TAG.json [args].
# SAN=1 (Q10B2): first a compute-sanitizer memcheck pass of bar (a) + the sampled-row forms (--upto a,
# --served-check 0; log TAG-san.log, json TAG-san.json); a memcheck error (rc 86) or any failure stops before the
# full run, so a fault reports its address instead of a sticky error at the next launch.
# usage (Hecate login node): [SAN=1] OVL=<dir> bash mb.sh JOB NODE GPU TAG [args...]
J=$1; N=$2; GP=$3; TAG=$4; shift 4
[ -z "$TAG" ] && { echo "usage: mb.sh JOB NODE GPU TAG [args]"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
O=$Y/q10b1
OVL=${OVL:?set OVL}
IMG=${IMG:-$L/q38fn-solis/img/sglang-f13-rubin-fff414d.sqsh}
CSAN=${CSAN:-/usr/local/cuda-13.4/bin/compute-sanitizer}
[ -f "$IMG" ] || { echo "mb.sh: no image $IMG"; exit 3; }
OVM=$(grep '^python/' $OVL/FILES | sed "s#.*#$OVL/&:/sgl-workspace/sglang/&:ro#" | paste -sd, -)
mkdir -p $O/logs $O/results
# Hecate: srun from the node itself (login Slurm 26.05 vs slurmd 25.11)
SR=(srun --jobid=$J --overlap -N1 -n1 -w $N --cpu-bind=none --job-name=q10b1-$TAG
  "--comment=lead=q38fn-rubin-solis;task=q10b1-$TAG"
  --export=ALL,CUDA_VISIBLE_DEVICES=$GP,PYTHONDONTWRITEBYTECODE=1,TRITON_CACHE_DIR=/tmp/q10b1-triton-$GP
  --container-image=$IMG --container-mounts=$L:$L,$OVM --no-container-mount-home --container-workdir=/tmp)
PYC=(python3 $O/rig/${PY:-sdsrig.py})
A=("${SR[@]}" timeout -k 10 ${TMO:-1200} "${PYC[@]}" --out $O/results/$TAG.json "$@")
S=("${SR[@]}" timeout -k 10 ${TMO_SAN:-900} $CSAN --tool memcheck --error-exitcode 86 --print-limit 32
  "${PYC[@]}" --out $O/results/$TAG-san.json --upto a --served-check 0)
if [ "${DRY:-0}" = 1 ]; then  # preflight: print the step(s), check its inputs, run nothing
  [ "${SAN:-0}" = 1 ] && echo "DRY SAN ssh $N: $(printf '%q ' "${S[@]}" | cut -c1-700)"
  echo "DRY ssh $N: $(printf '%q ' "${A[@]}" | cut -c1-600)"
  ls -la $O/rig/${PY:-sdsrig.py} $IMG | cut -c1-200
  echo "mounts $(echo $OVM | tr ',' '\n' | wc -l) overlay files; missing: $(for f in $(grep '^python/' $OVL/FILES); do [ -f $OVL/$f ] || echo $f; done)"
  exit 0
fi
cd /tmp
if [ "${SAN:-0}" = 1 ]; then
  ssh -o BatchMode=yes -o StrictHostKeyChecking=no $N "cd /tmp && $(printf '%q ' "${S[@]}")" > $O/logs/$TAG-san.log 2>&1 < /dev/null
  rc=$?
  echo "ended q10b1 $TAG SAN pass: rc $rc log $O/logs/$TAG-san.log"
  grep -E "^(FORM|BAR_A|SAN_EXTRA|SDSRIG)|ERROR SUMMARY|Invalid|Address|Error" $O/logs/$TAG-san.log | head -20 | cut -c1-400
  [ $rc = 0 ] || exit $rc
fi
ssh -o BatchMode=yes -o StrictHostKeyChecking=no $N "cd /tmp && $(printf '%q ' "${A[@]}")" > $O/logs/$TAG.log 2>&1 < /dev/null
rc=$?
echo "ended q10b1 $TAG: job $J node $N gpu $GP rc $rc log $O/logs/$TAG.log"
grep -E "^(RIG_SERVED|FORM|LOGITS|BAR_|STOCK_US|SDSRIG)" $O/logs/$TAG.log | cut -c1-400
exit $rc
