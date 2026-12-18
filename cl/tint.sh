#!/bin/bash
# CURVE-INT (12-18) copy of rel3/bin/imgacc.sh: one 1-GPU T-form server on the e4ecc50 sqsh, with the CURVE-INT overlay
# OVLTAG mounted read-only (or none), harness fp8g1/bin/g1mb.py (md5 9a81337b) with curve/int/cl/tint.env.
# usage (on NODE via hec1/bin/onnode.sh or srun): bash tint.sh JOB NODE GPU NAME MINUTES OVLTAG|none
J=$1; N=$2; G=$3; NAME=$4; MIN=$5; OT=$6
[ -z "$OT" ] && { echo "usage: tint.sh JOB NODE GPU NAME MINUTES OVLTAG|none"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
IMG=$L/q38fn-solis/img/sglang-f13-rubin-e4ecc50.sqsh
M=$L/q38c-rubin/rhea-smoke/models/Qwen3.8-Flash-Next-NVFP4-fc694b54
JK=cf4daa7f7dba-curveint
EF=$Y/curve/int/cl/tint.env
RD=$Y/curve/int/runs/$NAME-$N-g$G
mkdir -p $RD
[ -s $IMG ] || { echo "TINT no sqsh $IMG"; exit 3; }
OVM=""
if [ "$OT" != none ]; then
  FOV=$Y/curve/int/ovl/$OT
  (cd $FOV && sha256sum -c --quiet SHA256SUMS) || { echo "TINT overlay sha256 mismatch $FOV"; exit 3; }
  OVM=,$(grep '^python/' $FOV/FILES | sed "s#.*#$FOV/&:/sgl-workspace/sglang/&:ro#" | paste -sd, -)
fi
DL=$(( $(date +%s) + MIN * 60 - 45 ))
SR="/usr/bin/srun --jobid=$J --overlap --cpu-bind=none -N1 -n1 -w $N"
CM="--comment=lead=q38fn-rubin-solis;task=curve-int-tint"
JENV=$(python3 -I $Y/bin/q38jit.py env | tr '\n' ' ')
cd /tmp
echo "TINT start $J $N g$G $NAME ovl $OT mounts $(echo $OVM | tr ',' '\n' | grep -c .) $(date -u +%FT%TZ)" | tee $RD/launch.log
$SR "$CM" --gres=none --job-name=curveint-$NAME-prep bash -c "python3 -I $Y/boot/bin/prefetch.py --model $M & \
  Q38JIT_AUTOTUNE=0 python3 -I $Y/bin/q38jit.py node-prep --img $JK; wait" > $RD/prep.log 2>&1 < /dev/null
echo "TINT prep rc=$? $(date -u +%FT%TZ)" | tee -a $RD/launch.log
$SR "$CM" --job-name=curveint-$NAME --container-image=$IMG \
  --container-mounts=$M:/model:ro,$L:$L,/raid/scratch/yangminl-jitslot/$JK:/q38jit$OVM --no-container-mount-home \
  --container-remap-root --container-workdir=/tmp \
  bash -c "set -a; . $EF; $JENV MB_SLOT=$G; MB_GPUS=$G; MB_DEADLINE=$DL; set +a; \
    echo TINT BUILD_COMMIT=\$SGLANG_BUILD_COMMIT; \
    python3 -c 'import hashlib; p=\"/sgl-workspace/sglang/python/sglang/srt/arg_groups/qwen4_exp_gb300_hook.py\"; print(\"TINT in-container hook sha1\", hashlib.sha1(open(p,\"rb\").read()).hexdigest())'; \
    python3 $Y/fp8g1/bin/g1mb.py $RD" \
  > $RD/step.log 2>&1 < /dev/null
rc=$?
echo "TINT ended $NAME rc=$rc run $RD $(date -u +%FT%TZ)" | tee -a $RD/launch.log
