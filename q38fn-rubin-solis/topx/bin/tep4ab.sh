#!/bin/bash
# TOPX1 TEP4 B1 separate-boot A/B (Rhea login node; BACKFILL launches it through gpool-ssh --timeout): one tp4mb.py step
# on GPUs 0-3 of NODE, arms/env from ENVF (one boot per arm, Kineto window last in each boot), overlay = the 65 files of
# (MB_PY in ENVF picks the harness: tp4mb.py default, tp4g1.py for G1c drift)
# llc1/ovl/m1-afdc503 plus EXTRA ('src:dst,src:dst', may be empty), q38jit slot 125d8428c9d4-topx.
# TOOLS15 (12-16): the prep step runs beside the tep4 step's container start (tp4mb waits for RD/prep.rc before its first
# boot; a container that cannot start because the node has no JIT slot dir yet is retried once after prep), and for
# tp4mb*.py harnesses ovlpre runs beside the first boot (tp4mb ends rc 4 once it FAILs, before any rep). Other MB_PY
# harnesses keep ovlpre serial. MB_SERIAL=1 in ENVF restores the serial order.
# TOOLS16 (12-16): CuTe DSL compile cache (BOOT2 dslcc2 mounts over the image's base_dsl compiler.py / dsl.py; tp4mb*.py
# turns it on with CUTE_DSL_Q38_COMPILE_CACHE=1 under /q38jit/cute-dsl-t16/<tool key>; MB_DSLCC=0 in ENVF: no mounts),
# MB_IMG / MB_MOUNTS for tp4mb's cache keys; keyed autotune entries (/q38jit/atk/<key>) don't match q38jit's AUTOTUNE
# pattern, so node-prep's Q38JIT_AUTOTUNE=0 keeps them.
# usage: bash tep4ab.sh JOB NODE NAME ENVF MINUTES [EXTRA]
J=$1; N=$2; NAME=$3; ENVF=$4; MIN=$5; EXTRA=$6
[ -z "$MIN" ] && { echo "usage: tep4ab.sh JOB NODE NAME ENVF MINUTES [EXTRA]"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
# TOOLS20 (12-17): image / model / JIT key from the ENVF (MB_IMG, MB_MODEL, MB_JK, as tep4ab5/8.sh), so image-base
# items (e.g. sglang-f13-rubin-b390a5f.sqsh + an stk*i overlay) get F2 and the DSL cache too; unset = V6f as before.
ev() { sed -n "s/^$1='\{0,1\}\([^']*\)'\{0,1\}$/\1/p" $ENVF | tail -1; }
IMG=$(ev MB_IMG); IMG=${IMG:-$L/q38fn-solis/img/sglang-v6f-rubin-2778443.sqsh}
M=$(ev MB_MODEL); M=${M:-$L/q38c-rubin/rhea-smoke/models/Qwen3.8-Flash-Next-NVFP4-fc694b54}
JK=$(ev MB_JK); JK=${JK:-125d8428c9d4-topx}
RD=$Y/topx/runs/$NAME-$N
mkdir -p $RD
# TOOLS17: TEP4_SRUN overrides the srun command (path and/or flags), e.g. for Hecate after its Slurm update
# ("Insane message length" from a mismatched client); default plain srun.
SR="${TEP4_SRUN:-srun} --jobid=$J --overlap --cpu-bind=none -N1 -n1 -w $N"
CM="--comment=lead=q38fn-rubin-solis;task=${TEP4_TASK:-TOPX1}"
# TOOLS18 (12-17): TEP4_STEP_PREFIX names the steps (default topx-); BACKFILL standing fillers use bf_fl- so any real item
# preempts them: it touches RD/PREEMPTED and scancels the bf_fl-NAME-* step ids; no retry or harvest runs after that.
SP=${TEP4_STEP_PREFIX:-topx-}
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
DSLCC=$(sed -n "s/^MB_DSLCC='\{0,1\}\([^']*\)'\{0,1\}$/\1/p" $ENVF | tail -1)
SERIAL=$(sed -n "s/^MB_SERIAL='\{0,1\}\([^']*\)'\{0,1\}$/\1/p" $ENVF | tail -1)
case "$MPY" in tp4mb*.py) [ "$SERIAL" = 1 ] || BG=1 ;; esac
# TOOLS17 (lead 03:5x 12-17): F2 fast weight loader on by default for tp4mb*.py in-server A/B and rig items (tools17-f2aa
# A/A: greedy ids + logprobs bit-identical, load -30 s/boot, step_ms +0.0002 ms); MB_F2='0' in ENVF turns it off. Off when
# the overlay or EXTRA brings its own weight_utils.py (F2 was validated only with BOOTHP's). Never in scored renders.
F2=$(sed -n "s/^MB_F2='\{0,1\}\([^']*\)'\{0,1\}$/\1/p" $ENVF | tail -1)
F2W=/sgl-workspace/sglang/python/sglang/srt/model_loader/weight_utils.py
F2M=off F2ENV=""
case "$MPY" in tp4mb*.py) if [ "${F2:-1}" != 0 ]; then
  if grep -qx 'python/sglang/srt/model_loader/weight_utils.py' $FOV/FILES || echo ",$EXTRA" | grep -q ":$F2W"; then
    F2M=off-own-weight_utils
  else
    EXTRA="${EXTRA:+$EXTRA,}$Y/boothp/ovl/4b5c00bafe0/sglang/srt/model_loader/weight_utils.py:$F2W"
    F2ENV="SGLANG_Q38_LOAD_FAST=1; SGLANG_Q38_LOAD_KEY_FILTER=1; SGLANG_Q38_LOAD_SLAB=1; SGLANG_LOAD_POPULATE=1;"
    F2M=on
  fi
fi ;; esac
# TOOLS22 (12-17): MB_SNAP='1' in ENVF = per-rank /raid load snapshot (tools22/README.md), unofficial boots only. Needs F2
# on and no slab_loader.py of the overlay's own: tools22's weight_utils.py (BOOTHP's + the snapshot hook) replaces
# BOOTHP's, its slab_loader.py and q38_load_snap.py are mounted, /raid/scratch is mounted rw at /q38raid. Arms turn it on
# with SGLANG_Q38_LOAD_SNAP=1 (SGLANG_Q38_LOAD_SNAP_MODE=rw|ro|wo) in MB_ENV_<tag>.
# TOOLS26 (lead 16:0x 12-17): keep MB_SNAP unset until the CLOSED.md section B row for the TOOLS22 /raid load snapshot is
# reopened (tools22-snap1 arm A with SNAP=0 hit OOM at MaxRSS 1.14 TB on Rhea 15:47; other tep4ab boots peak 150-336 GB).
SNM=off
if [ "$(ev MB_SNAP)" = 1 ]; then
  SLW=/sgl-workspace/sglang/python/sglang/srt/model_loader/slab_loader.py
  S1=$Y/tools22/ovl/snap1
  if [ "$F2M" != on ]; then
    SNM=off-f2-$F2M
  elif grep -qx 'python/sglang/srt/model_loader/slab_loader.py' $FOV/FILES || echo ",$EXTRA" | grep -q ":$SLW"; then
    SNM=off-own-slab_loader
  else
    EXTRA=$(echo "$EXTRA" | sed "s#$Y/boothp/ovl/4b5c00bafe0/sglang/srt/model_loader/weight_utils.py:#$S1/weight_utils.py:#")
    EXTRA="$EXTRA,$S1/slab_loader.py:$SLW,$S1/q38_load_snap.py:/sgl-workspace/sglang/python/sglang/srt/model_loader/q38_load_snap.py"
    F2ENV="$F2ENV SGLANG_Q38_LOAD_SNAP_DIR=/q38raid/yangminl-q38snap; SGLANG_Q38_LOAD_SNAP_IMG=$(basename $IMG):$(stat -c %s-%Y $IMG);"
    SNM=on
  fi
fi
# TOOLS20 (12-17, lead 08:4x): NCCL 2.30.7 rebuilt from the same source tag with sm_107 SASS (the pip build has none:
# init 'kernels' 19.4 s -> 0.6 s per boot) is mounted over the image's pip libnccl when the image's pip NCCL is listed in
# tools20/nccl/images.tsv (same version, bitwise-checked: tools20/README.md §2). MB_NCCL107='0' in ENVF turns it off.
NCL=$Y/tools20/nccl/v2.30.7-1-sm107/libnccl.so.2
NCW=/opt/sglang/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2
NCM=off
if [ "$(ev MB_NCCL107)" != 0 ] && [ -s $NCL ] && grep -q "^$(basename $IMG)	" $Y/tools20/nccl/images.tsv 2>/dev/null; then
  EXTRA="${EXTRA:+$EXTRA,}$NCL:$NCW"
  NCM=on
fi
# EXTRA files replace the m1 file with the same destination (no duplicate mount targets)
XD=$(echo "$EXTRA" | tr ',' '\n' | sed -n 's#^[^:]*:/sgl-workspace/sglang/##p')
OVM=$(grep '^python/' $FOV/FILES | grep -vxF "${XD:-@none@}" | sed "s#.*#$FOV/&:/sgl-workspace/sglang/&:ro#" | paste -sd, -)
[ -n "$EXTRA" ] && OVM="${OVM:+$OVM,}$(echo $EXTRA | sed 's#,#:ro,#g'):ro"
BASEM=$M:/model:ro,$L:$L,/raid/scratch/yangminl-jitslot/$JK:/q38jit
[ "$SNM" = on ] && BASEM="$BASEM,/raid/scratch:/q38raid"
DSLM=0
case "$MPY" in tp4mb*.py) if [ "$DSLCC" != 0 ]; then
  DSL=/opt/sglang/lib/python3.12/site-packages/nvidia_cutlass_dsl/dsl_packages/cutlass/base_dsl
  BASEM="$BASEM,$Y/boot2/ovl/dslcc2/compiler.py:$DSL/compiler.py:ro,$Y/boot2/ovl/dslcc2/dsl.py:$DSL/dsl.py:ro"
  DSLM=1
fi ;; esac
echo "tep4ab $NAME job $J node $N envf $ENVF fov $FOV start $(date -u +%FT%TZ) mounts $(echo $OVM | tr ',' '\n' | wc -l) extra [$EXTRA] tools15 bg=${BG:-0} tools16 dslcc=$DSLM tools17 f2=$F2M tools20 img=$(basename $IMG) nccl107=$NCM tools22 snap=$SNM tools23 fiseed=$FISM" > $RD/run.log
cd /tmp
rm -f $RD/preflight.json $RD/prep.rc $RD/ovlpre.rc $RD/tp4.started $RD/PREEMPTED
prep() {
  $SR "$CM" --job-name=$SP$NAME-prep bash -c "python3 -I $Y/boot/bin/prefetch.py --model $M & \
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
  [ -e $RD/PREEMPTED ] && return 9
  $SR "$CM" --job-name=$SP$NAME-tep4 --container-image=$IMG --container-mounts=$BASEM${OVM:+,$OVM} --no-container-mount-home \
    --container-remap-root --container-workdir=/tmp \
    bash -c "touch $RD/tp4.started; set -a; . $ENVF; $JENV MB_GPUS=0,1,2,3; MB_DEADLINE=$DL; MB_IMG=$IMG; MB_DSLCC_MOUNTED=$DSLM; MB_MOUNTS=$BASEM${OVM:+,$OVM}; $F2ENV $1 set +a; \
      P=/opt/sglang/bin/python3; [ -x \$P ] || P=python3; $OVL \
      python3 $Y/topx/bin/\${MB_PY:-tp4mb.py} $RD; R=\$?; wait; exit \$R" >> $RD/step.log 2>&1 < /dev/null
}
: > $RD/step.log
tep4 "$PRC"
TR=$?
if [ -n "$BG" ] && [ ! -e $RD/tp4.started ] && [ ! -e $RD/PREEMPTED ]; then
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
[ -e $RD/PREEMPTED ] && { echo "ended topx $NAME: PREEMPTED by BACKFILL (no harvest): job $J node $N run $RD"; exit 9; }
$SR "$CM" --job-name=$SP$NAME-harv bash -c "$FIS python3 -I $Y/bin/fiseed.py publish --slot /raid/scratch/yangminl-jitslot/$JK --sqsh $IMG; \
  python3 -I $Y/bin/q38jit.py harvest --img $JK --tag topx" >> $RD/prep.log 2>&1 < /dev/null
# TOOLS19 (lead 06:4x 12-17): per-arm, per-rank *_ENGAGED counts (hec1/bin/engaged.py, text only) into engaged.txt and step.log
python3 -I $Y/hec1/bin/engaged.py $RD > $RD/engaged.txt 2>&1; python3 -I $Y/hec1/bin/engaged.py $RD --short 2>&1 | cut -c1-400 | tee -a $RD/step.log
echo "ended topx $NAME: job $J node $N run $RD"
