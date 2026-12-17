#!/bin/bash
# MIDX2 TP1 1-GPU copy of topx/m16/bin/tep4ab_rel.sh (official image, no source mounts). Differences:
#  - GPU argument: the tp4mb.py step runs on one GPU (MB_GPUS=$G), with tensor-parallel-size 1 from the MB_CFG_<tag> yaml;
#  - its own JIT slot (125d8428c9d4-midx2tp1, seeded from the topx and srtctl tars) so it never guards a slot another
#    item on the node is using; ovlpre off (no overlay); Slurm comment task from TEP4_TASK (default MIDX2-tp1m16b);
#  - after harvest: midx2/bin/tp1read.py (server-side step per B from 'Decode batch' lines, client step, served-path
#    line templates vs the M16 TEP4 B1 boot log, Kineto top kernels) into RUN/tp1read.txt, short form into step.log.
# usage: bash tp1ab.sh JOB NODE NAME ENVF MINUTES GPU
J=$1; N=$2; NAME=$3; ENVF=$4; MIN=$5; G=$6
[ -z "$G" ] && { echo "usage: tp1ab.sh JOB NODE NAME ENVF MINUTES GPU"; exit 2; }
case "$G" in [0-3]) ;; *) echo "tp1ab: GPU must be one index 0-3, got '$G'"; exit 2 ;; esac
HL=/lustre/fsw/coreai_comparch_inferencex/yangminl
# TOOLS25 R37 profile form (tools25/r37/profile.env), as topx/bin/tep4ab.sh: Q38_L = this cluster's copy of HL, hp maps
# an HL path to it on the host, Q38_ALIAS mounts Q38_L at HL in the container. All Q38_* unset = Hecate, unchanged.
L=${Q38_L:-$HL}
hp() { case "$1" in "$HL"/*) echo "$L${1#$HL}" ;; *) echo "$1" ;; esac; }
JS=${Q38_JITSLOT:-/raid/scratch/yangminl-jitslot}
ENVF=$(hp "$ENVF")
Y=$L/q38fn-rubin-solis
ev() { sed -n "s/^$1='\{0,1\}\([^']*\)'\{0,1\}$/\1/p" $ENVF | tail -1; }
IMG=$(hp "$(ev MB_IMG)"); [ -s "$IMG" ] || { echo "tp1ab: no image sqsh '$IMG'"; exit 3; }
M=$(ev MB_MODEL); M=${M:-$HL/q38c-rubin/rhea-smoke/models/Qwen3.8-Flash-Next-NVFP4-fc694b54}
[ "$M" = "$HL/q38c-rubin/rhea-smoke/models/Qwen3.8-Flash-Next-NVFP4-fc694b54" ] && M=${Q38_MODEL:-$M}
M=$(hp "$M")
JK=$(ev MB_JK); JK=${JK:-125d8428c9d4-midx2tp1}
REF=$(hp "$(ev MB_REFLOG)")
RD=$Y/midx2/runs/$NAME-$N-g$G
mkdir -p $RD
SR="srun --jobid=$J --overlap --cpu-bind=none -N1 -n1 -w $N"
CM="--comment=lead=q38fn-rubin-solis;task=${TEP4_TASK:-MIDX2-tp1m16b}"
JENV=$(python3 -I $Y/bin/q38jit.py env | tr '\n' ' ')
FIS=""; FISM=on
[ "$(ev MB_FISEED)" = 0 ] && { FIS="FISEED=0"; FISM=off; }
BASEM=$M:/model:ro,$L:$L,$JS/$JK:/q38jit
[ -n "$Q38_ALIAS" ] && [ "$Q38_ALIAS" != "$L" ] && BASEM="$BASEM,$L:$Q38_ALIAS"
echo "tp1ab $NAME job $J node $N gpu $G envf $ENVF img $IMG jk $JK start $(date -u +%FT%TZ) fiseed=$FISM" > $RD/run.log
cd /tmp
rm -f $RD/prep.rc $RD/tp4.started
# prep (no GPU): weight prefetch, JIT slot seed, FlashInfer module seed guard for this image
$SR "$CM" --gres=none --job-name=midx2-$NAME-g$G-prep bash -c "python3 -I $Y/boot/bin/prefetch.py --model $M & \
  Q38JIT_AUTOTUNE=0 python3 -I $Y/bin/q38jit.py node-prep --img $JK --from 125d8428c9d4-topx,125d8428c9d4; \
  $FIS python3 -I $Y/bin/fiseed.py guard --slot $JS/$JK --sqsh $IMG; wait" > $RD/prep.log 2>&1 < /dev/null
echo "$? $(date -u +%FT%TZ)" > $RD/prep.rc
DL=$(( $(date +%s) + MIN * 60 - 120 ))
: > $RD/step.log
$SR "$CM" --job-name=midx2-$NAME-g$G --container-image=$IMG --container-mounts=$BASEM --no-container-mount-home \
  --container-remap-root --container-workdir=/tmp \
  bash -c "touch $RD/tp4.started; set -a; . $ENVF; $JENV MB_GPUS=$G; MB_DEADLINE=$DL; MB_OVLPRE=0; set +a; \
    python3 $Y/topx/bin/\${MB_PY:-tp4mb.py} $RD" >> $RD/step.log 2>&1 < /dev/null
TR=$?
echo "tp1 rc=$TR end $(date -u +%FT%TZ)" >> $RD/run.log
$SR "$CM" --gres=none --job-name=midx2-$NAME-g$G-harv bash -c "$FIS python3 -I $Y/bin/fiseed.py publish --slot $JS/$JK --sqsh $IMG; \
  python3 -I $Y/bin/q38jit.py harvest --img $JK --tag midx2" >> $RD/prep.log 2>&1 < /dev/null
python3 -I $Y/hec1/bin/engaged.py $RD > $RD/engaged.txt 2>&1
python3 -I $Y/midx2/bin/tp1read.py $RD ${REF:+--ref $REF} > $RD/tp1read.txt 2>&1
grep -E '^(SRV|CLI|ENG|VERDICT|KIN)' $RD/tp1read.txt | cut -c1-300 | tee -a $RD/step.log
echo "ended midx2 $NAME: job $J node $N gpu $G run $RD rc $TR"
exit $TR
