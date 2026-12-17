#!/bin/bash
# TOPX14 copy of topx/m15/bin/tep4ab_off.sh: only the Slurm comment differs (task=TOPX14-RELB1).
# TOPX12 M15 copy of f13j/bin/tep4ab_off.sh (task=TOPX12-M15). F13J copy of F13F/F13D tep4ab_off.sh (task=F13J-M14; + TOOLS19 engaged.py summary after harvest); F13C copy (12-17) of topx/bin/tep4ab5.sh md5 b2f0789d: Slurm comment task=F13C-NAME and an empty overlay (MB_FOV with an
# empty FILES, for the official-image boot) mounts nothing instead of a trailing comma. Otherwise identical.
# TOPX1 TEP4 B1 separate-boot A/B (Rhea login node; BACKFILL launches it through gpool-ssh --timeout): one tp4mb.py step
# on GPUs 0-3 of NODE, arms/env from ENVF (one boot per arm, Kineto window last in each boot), overlay = the 65 files of
# (MB_PY in ENVF picks the harness: tp4mb.py default, tp4g1.py for G1c drift)
# llc1/ovl/m1-afdc503 plus EXTRA ('src:dst,src:dst', may be empty), q38jit slot 125d8428c9d4-topx.
# TOOLS15 (12-16): the prep step runs beside the tep4 step's container start (tp4mb waits for RD/prep.rc before its first
# boot; a container that cannot start because the node has no JIT slot dir yet is retried once after prep), and for
# tp4mb*.py harnesses ovlpre runs beside the first boot (tp4mb ends rc 4 once it FAILs, before any rep). Other MB_PY
# harnesses keep ovlpre serial. MB_SERIAL=1 in ENVF restores the serial order.
# usage: bash tep4ab.sh JOB NODE NAME ENVF MINUTES [EXTRA]
J=$1; N=$2; NAME=$3; ENVF=$4; MIN=$5; EXTRA=$6
[ -z "$MIN" ] && { echo "usage: tep4ab.sh JOB NODE NAME ENVF MINUTES [EXTRA]"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
ev() { sed -n "s/^$1='\{0,1\}\([^']*\)'\{0,1\}$/\1/p" $ENVF | tail -1; }
# TOPX5 (as MOEC8b): image / model / JIT key from the ENVF (MB_IMG, MB_MODEL, MB_JK) so the same script runs on Hecate
IMG=$(ev MB_IMG); IMG=${IMG:-$L/q38fn-solis/img/sglang-v6f-rubin-2778443.sqsh}
M=$(ev MB_MODEL); M=${M:-$L/q38c-rubin/rhea-smoke/models/Qwen3.8-Flash-Next-NVFP4-fc694b54}
JK=$(ev MB_JK); JK=${JK:-125d8428c9d4-topx}
RD=$Y/topx/runs/$NAME-$N
mkdir -p $RD
SR="srun --jobid=$J --overlap --cpu-bind=none -N1 -n1 -w $N"
CM="--comment=lead=q38fn-rubin-solis;task=TOPX14-RELB1"
JENV=$(python3 -I $Y/bin/q38jit.py env | tr '\n' ' ')
# TOOLS23 (12-17): exact-keyed FlashInfer module seeds (bin/fiseed.py; tools23/README.md). The prep step's guard keeps a
# managed module (MTPENG2 fused_moe_trtllm_sm107_me2, 214 s cold) in the slot only if its seed key verifies for $IMG (every
# compiler input hashed from the sqsh), else removes it (the boot rebuilds: src=build), and installs a verified seed on a
# fresh node; publish after the run seeds Lustre with a module this boot built. MB_FISEED='0' in ENVF turns both off.
FIS=""; FISM=on
[ "$(sed -n "s/^MB_FISEED='\{0,1\}\([^']*\)'\{0,1\}$/\1/p" $ENVF | tail -1)" = 0 ] && { FIS="FISEED=0"; FISM=off; }
# base overlay: MB_FOV in ENVF (default llc1/ovl/m1-afdc503; C1 base from 14:3x: topx/ovl/c1base-dd2323b8 = dc30685)
FOV=$(sed -n "s/^MB_FOV='\{0,1\}\([^']*\)'\{0,1\}$/\1/p" $ENVF | tail -1)
FOV=${FOV:-$Y/llc1/ovl/m1-afdc503}
MPY=$(sed -n "s/^MB_PY='\{0,1\}\([^']*\)'\{0,1\}$/\1/p" $ENVF | tail -1)
MPY=${MPY:-tp4mb.py}
SERIAL=$(sed -n "s/^MB_SERIAL='\{0,1\}\([^']*\)'\{0,1\}$/\1/p" $ENVF | tail -1)
case "$MPY" in tp4mb*.py) [ "$SERIAL" = 1 ] || BG=1 ;; esac
# EXTRA files replace the m1 file with the same destination (no duplicate mount targets)
XD=$(echo "$EXTRA" | tr ',' '\n' | sed -n 's#^[^:]*:/sgl-workspace/sglang/##p')
OVM=$(grep '^python/' $FOV/FILES | grep -vxF "${XD:-@none@}" | sed "s#.*#$FOV/&:/sgl-workspace/sglang/&:ro#" | paste -sd, -)
[ -n "$EXTRA" ] && OVM="$OVM,$(echo $EXTRA | sed 's#,#:ro,#g'):ro"
BASEM=$M:/model:ro,$L:$L,/raid/scratch/yangminl-jitslot/$JK:/q38jit
echo "tep4ab $NAME job $J node $N envf $ENVF fov $FOV start $(date -u +%FT%TZ) mounts $(echo $OVM | tr ',' '\n' | wc -l) extra [$EXTRA] tools15 bg=${BG:-0} tools23 fiseed=$FISM" > $RD/run.log
cd /tmp
rm -f $RD/preflight.json $RD/prep.rc $RD/ovlpre.rc $RD/tp4.started
prep() {
  $SR "$CM" --job-name=topx-$NAME-prep bash -c "python3 -I $Y/boot/bin/prefetch.py --model $M & \
    Q38JIT_AUTOTUNE=0 python3 -I $Y/bin/q38jit.py node-prep --img $JK --from 125d8428c9d4; \
    $FIS python3 -I $Y/bin/fiseed.py guard --slot /raid/scratch/yangminl-jitslot/$JK --sqsh $IMG; wait" > $RD/prep.log 2>&1 < /dev/null
  echo "$? $(date -u +%FT%TZ)" > $RD/prep.rc
}
if [ -n "$BG" ]; then
  prep &
  PREP=$!
  PRC="MB_PREP_RC=$RD/prep.rc;"
else
  prep
  PRC=""
fi
# TOOLS13 (AUDIT25 F10): bin/ovlpre.py in the tep4 container on GPU 0 (~14 s: mounts, imports, compile hooks
# q38_preflight() / MB_PREFLIGHT, env keys). FAIL (preflight.json ok=false) -> rc 4, OVL-FAILED in step.log, BACKFILL frees
# the GPUs. TOOLS15: beside the first boot for tp4mb*.py (MB_OVLPRE_RC), serial before the boot otherwise. MB_OVLPRE='0'
# in ENVF skips it; a preflight that can't finish only warns.
DL=$(( $(date +%s) + MIN * 60 - 120 ))
if [ -n "$BG" ]; then
  OVL="if [ \"\${MB_OVLPRE:-1}\" != 0 ]; then (CUDA_VISIBLE_DEVICES=0 timeout -k 10 240 \$P $Y/bin/ovlpre.py $RD $FOV '$EXTRA' \
    > $RD/preflight.out 2>&1; echo \$? > $RD/ovlpre.rc) & export MB_OVLPRE_RC=$RD/ovlpre.rc; fi;"
else
  OVL="if [ \"\${MB_OVLPRE:-1}\" != 0 ]; then CUDA_VISIBLE_DEVICES=0 timeout -k 10 240 \$P $Y/bin/ovlpre.py $RD $FOV '$EXTRA' \
    > $RD/preflight.out 2>&1; grep -q '\"ok\": false' $RD/preflight.json 2>/dev/null && exit 4; fi;"
fi
tep4() {
  $SR "$CM" --job-name=topx-$NAME-tep4 --container-image=$IMG --container-mounts=$BASEM${OVM:+,$OVM} --no-container-mount-home \
    --container-remap-root --container-workdir=/tmp \
    bash -c "touch $RD/tp4.started; set -a; . $ENVF; $JENV MB_GPUS=0,1,2,3; MB_DEADLINE=$DL; $1 set +a; \
      P=/opt/sglang/bin/python3; [ -x \$P ] || P=python3; $OVL \
      python3 $Y/topx/bin/\${MB_PY:-tp4mb.py} $RD; R=\$?; wait; exit \$R" >> $RD/step.log 2>&1 < /dev/null
}
: > $RD/step.log
tep4 "$PRC"
TR=$?
if [ -n "$BG" ] && [ ! -e $RD/tp4.started ]; then
  # container never ran our command (e.g. no JIT slot dir on a fresh node before prep made it): retry after prep
  wait $PREP
  echo "$(date -u +%H:%M:%SZ) TOOLS15 tep4 container did not start (rc $TR); retry after prep $(cat $RD/prep.rc 2>/dev/null)" >> $RD/run.log
  tep4 ""
  TR=$?
fi
[ -n "$BG" ] && wait $PREP
echo "tep4 rc=$TR end $(date -u +%FT%TZ)" >> $RD/run.log
if [ $TR = 4 ] && grep -q '"ok": false' $RD/preflight.json 2>/dev/null; then
  echo "$(date -u +%H:%M:%SZ) OVL-FAILED $(tail -n 1 $RD/preflight.log | cut -c1-500)" | tee $RD/step.log >> $RD/run.log
  echo "ended topx $NAME: OVL-FAILED before the 4-GPU boot ($RD/preflight.log): job $J node $N run $RD"
  exit 4
fi
$SR "$CM" --job-name=topx-$NAME-harv bash -c "$FIS python3 -I $Y/bin/fiseed.py publish --slot /raid/scratch/yangminl-jitslot/$JK --sqsh $IMG; \
  python3 -I $Y/bin/q38jit.py harvest --img $JK --tag topx" >> $RD/prep.log 2>&1 < /dev/null
# TOOLS19 (lead 06:4x 12-17): per-arm, per-rank *_ENGAGED counts (hec1/bin/engaged.py, text only) into engaged.txt and step.log
python3 -I $Y/hec1/bin/engaged.py $RD > $RD/engaged.txt 2>&1; python3 -I $Y/hec1/bin/engaged.py $RD --short 2>&1 | cut -c1-400 | tee -a $RD/step.log
echo "ended topx $NAME: job $J node $N run $RD"
