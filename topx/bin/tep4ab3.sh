#!/bin/bash
# TOPX3 copy (17:2x 12-16): Slurm comment task=topx3-NAME. Otherwise identical to tep4ab.sh md5 0047b74f.
# TOPX1 TEP4 B1 separate-boot A/B (Rhea login node; BACKFILL launches it through gpool-ssh --timeout): one tp4mb.py step
# on GPUs 0-3 of NODE, arms/env from ENVF (one boot per arm, Kineto window last in each boot), overlay = the 65 files of
# (MB_PY in ENVF picks the harness: tp4mb.py default, tp4g1.py for G1c drift)
# llc1/ovl/m1-afdc503 plus EXTRA ('src:dst,src:dst', may be empty), q38jit slot 125d8428c9d4-topx.
# usage: bash tep4ab.sh JOB NODE NAME ENVF MINUTES [EXTRA]
J=$1; N=$2; NAME=$3; ENVF=$4; MIN=$5; EXTRA=$6
[ -z "$MIN" ] && { echo "usage: tep4ab.sh JOB NODE NAME ENVF MINUTES [EXTRA]"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
IMG=$L/q38fn-solis/img/sglang-v6f-rubin-2778443.sqsh
M=$L/q38c-rubin/rhea-smoke/models/Qwen3.8-Flash-Next-NVFP4-fc694b54
JK=125d8428c9d4-topx
RD=$Y/topx/runs/$NAME-$N
mkdir -p $RD
SR="srun --jobid=$J --overlap --cpu-bind=none -N1 -n1 -w $N"
CM="--comment=lead=q38fn-rubin-solis;task=topx3-$NAME"
JENV=$(python3 -I $Y/bin/q38jit.py env | tr '\n' ' ')
# base overlay: MB_FOV in ENVF (default llc1/ovl/m1-afdc503; C1 base from 14:3x: topx/ovl/c1base-dd2323b8 = dc30685)
FOV=$(sed -n "s/^MB_FOV='\{0,1\}\([^']*\)'\{0,1\}$/\1/p" $ENVF | tail -1)
FOV=${FOV:-$Y/llc1/ovl/m1-afdc503}
# EXTRA files replace the m1 file with the same destination (no duplicate mount targets)
XD=$(echo "$EXTRA" | tr ',' '\n' | sed -n 's#^[^:]*:/sgl-workspace/sglang/##p')
OVM=$(grep '^python/' $FOV/FILES | grep -vxF "${XD:-@none@}" | sed "s#.*#$FOV/&:/sgl-workspace/sglang/&:ro#" | paste -sd, -)
[ -n "$EXTRA" ] && OVM="$OVM,$(echo $EXTRA | sed 's#,#:ro,#g'):ro"
BASEM=$M:/model:ro,$L:$L,/raid/scratch/yangminl-jitslot/$JK:/q38jit
echo "tep4ab $NAME job $J node $N envf $ENVF fov $FOV start $(date -u +%FT%TZ) mounts $(echo $OVM | tr ',' '\n' | wc -l) extra [$EXTRA]" > $RD/run.log
cd /tmp
$SR "$CM" --job-name=topx-$NAME-prep bash -c "python3 -I $Y/boot/bin/prefetch.py --model $M & \
  Q38JIT_AUTOTUNE=0 python3 -I $Y/bin/q38jit.py node-prep --img $JK --from 125d8428c9d4; wait" > $RD/prep.log 2>&1 < /dev/null
# TOOLS13 (AUDIT25 F10): the tep4 step first runs bin/ovlpre.py in its own container on GPU 0 (~14 s: mounts, imports,
# compile hooks q38_preflight() / MB_PREFLIGHT, env keys). FAIL (preflight.json ok=false) -> no server boot: OVL-FAILED
# in step.log, rc 4, BACKFILL frees the GPUs. MB_OVLPRE='0' in ENVF skips it; a preflight that can't finish only warns.
rm -f $RD/preflight.json
DL=$(( $(date +%s) + MIN * 60 - 120 ))
$SR "$CM" --job-name=topx-$NAME-tep4 --container-image=$IMG --container-mounts=$BASEM,$OVM --no-container-mount-home \
  --container-remap-root --container-workdir=/tmp \
  bash -c "set -a; . $ENVF; $JENV MB_GPUS=0,1,2,3; MB_DEADLINE=$DL; set +a; P=/opt/sglang/bin/python3; [ -x \$P ] || P=python3; \
    if [ \"\${MB_OVLPRE:-1}\" != 0 ]; then CUDA_VISIBLE_DEVICES=0 timeout -k 10 240 \$P $Y/bin/ovlpre.py $RD $FOV '$EXTRA' \
    > $RD/preflight.out 2>&1; grep -q '\"ok\": false' $RD/preflight.json 2>/dev/null && exit 4; fi; \
    python3 $Y/topx/bin/\${MB_PY:-tp4mb.py} $RD" > $RD/step.log 2>&1 < /dev/null
TR=$?
echo "tep4 rc=$TR end $(date -u +%FT%TZ)" >> $RD/run.log
if [ $TR = 4 ] && grep -q '"ok": false' $RD/preflight.json 2>/dev/null; then
  echo "$(date -u +%H:%M:%SZ) OVL-FAILED $(tail -n 1 $RD/preflight.log | cut -c1-500)" | tee $RD/step.log >> $RD/run.log
  echo "ended topx $NAME: OVL-FAILED before the 4-GPU boot ($RD/preflight.log): job $J node $N run $RD"
  exit 4
fi
$SR "$CM" --job-name=topx-$NAME-harv python3 -I $Y/bin/q38jit.py harvest --img $JK --tag topx >> $RD/prep.log 2>&1 < /dev/null
# TOOLS19 (lead 06:4x 12-17): per-arm, per-rank *_ENGAGED counts (hec1/bin/engaged.py, text only) into engaged.txt and step.log
python3 -I $Y/hec1/bin/engaged.py $RD > $RD/engaged.txt 2>&1; python3 -I $Y/hec1/bin/engaged.py $RD --short 2>&1 | cut -c1-400 | tee -a $RD/step.log
echo "ended topx $NAME: job $J node $N run $RD"
