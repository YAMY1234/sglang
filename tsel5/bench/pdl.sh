#!/bin/bash
# TSEL5 pdlrig step: one GPU of holder JOB / NODE, M12 image fff414d + overlay tsel4k1-265912e1 (FS + K1 slim). Backfill.
# usage: bash pdl.sh JOB NODE GPU TAG [parts]   (DRY=1: print and exit)
J=$1; N=$2; GP=$3; TAG=$4; PARTS=${5:-et}
[ -z "$TAG" ] && { echo "usage: pdl.sh JOB NODE GPU TAG [parts]"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
T=$L/q38fn-rubin-solis/tsel5
OVL=$L/q38fn-rubin-solis/topx/ovl/tsel4k1-265912e1
IMG=$L/q38fn-solis/img/sglang-f13-rubin-fff414d.sqsh
mkdir -p $T/logs $T/results
OVM=$(grep '^python/' $OVL/FILES | sed "s#.*#$OVL/&:/sgl-workspace/sglang/&:ro#" | paste -sd, -)
if [ -n "$DRY" ]; then echo "DRY img=$IMG ovl=$OVL mounts=$(echo $OVM | tr ',' '\n' | wc -l) parts=$PARTS"; ls -la $IMG $T/bench/pdlrig.py; exit 0; fi
SR=/usr/bin/srun; case "$(hostname -s)" in login*) SR=$L/q38fn-rubin-solis/hec1/bin/hsrun ;; esac
cd /tmp
$SR --jobid=$J --overlap -N1 -n1 -w $N --cpu-bind=none --job-name=tsel5-$TAG \
  --comment "lead=q38fn-rubin-solis;task=tsel5-pdlrig" \
  --export=ALL,CUDA_VISIBLE_DEVICES=$GP,PYTHONDONTWRITEBYTECODE=1,TRITON_CACHE_DIR=/tmp/tsel5-triton-$GP \
  --container-image=$IMG --container-mounts=$L:$L,$OVM --no-container-mount-home --container-workdir=/tmp \
  timeout -k 10 ${TMO:-900} bash -c "P=/opt/sglang/bin/python3; [ -x \$P ] || P=python3; \$P $T/bench/pdlrig.py $T/results/$TAG.json $PARTS" > $T/logs/$TAG.log 2>&1 < /dev/null
rc=$?
echo "ended tsel5 $TAG: job $J node $N gpu $GP rc $rc log $T/logs/$TAG.log"
grep -h "PDLRIG\|RIG_SERVED\|Error\|error:" $T/logs/$TAG.log | tail -12
exit $rc
