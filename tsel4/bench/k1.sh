#!/bin/bash
# TSEL4 k1rig step (D1 re-aim item 3, K1 slim Triton stage): one GPU of holder JOB / NODE, M12 image, no overlay (k1rig.py defines its K1 variants).
# usage: bash k1.sh JOB NODE GPU TAG   (DRY=1: print and exit)
J=$1; N=$2; GP=$3; TAG=$4
[ -z "$TAG" ] && { echo "usage: k1.sh JOB NODE GPU TAG"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
T=$L/q38fn-rubin-solis/tsel4
IMG=$L/q38fn-solis/img/sglang-f13-rubin-fff414d.sqsh
mkdir -p $T/logs $T/results
if [ -n "$DRY" ]; then echo "DRY img=$IMG tag=$TAG"; ls -la $IMG $T/bench/k1rig.py; exit 0; fi
SR=/usr/bin/srun; case "$(hostname -s)" in login*) SR=$L/q38fn-rubin-solis/hec1/bin/hsrun ;; esac
cd /tmp
$SR --jobid=$J --overlap -N1 -n1 -w $N --cpu-bind=none --job-name=tsel4-$TAG \
  --comment "lead=q38fn-rubin-solis;task=tsel4-k1rig" \
  --export=ALL,CUDA_VISIBLE_DEVICES=$GP,PYTHONDONTWRITEBYTECODE=1 \
  --container-image=$IMG --container-mounts=$L:$L --no-container-mount-home --container-workdir=/tmp \
  timeout -k 10 ${TMO:-600} bash -c "P=/opt/sglang/bin/python3; [ -x \$P ] || P=python3; \$P $T/bench/k1rig.py $T/results/$TAG.json" > $T/logs/$TAG.log 2>&1 < /dev/null
rc=$?
echo "ended tsel4 $TAG: job $J node $N gpu $GP rc $rc log $T/logs/$TAG.log"
grep -h "K1RIG\|Error\|error" $T/logs/$TAG.log | tail -14
exit $rc
