#!/bin/bash
# QSA17 copy of qsa15/bin/tkq15.sh (run dir $Y/qsa17/runs, comment task=QSA17-TAG; the script gets --out RUNDIR).
# 1-GPU rig step: run one rig script on GPU GP of holder JOB / NODE in MB_IMG (default f13 fff414d) + base overlay FOV,
# with the QSA17 tree $Y/qsa17/src/sg mounted over both (FILES: M15 cde51381 qsa_topk_fast / cluster_topk / fold_score /
# fold_score_fg, the overlay's copies of those are dropped; new fsel_s4 / fan_s4).
# usage (compute node via hec1/bin/onnode.sh): [MB_IMG=<sqsh>] [TMO=s] bash tkq17.sh JOB NODE GP TAG SCRIPT FOV [args...]
J=$1; N=$2; GP=$3; TAG=$4; SCRIPT=$5; FOV=$6
[ -z "$FOV" ] && { echo "usage: tkq17.sh JOB NODE GP TAG SCRIPT FOV [args]"; exit 2; }
shift 6
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
O=$Y/qsa17
T=$O/src/sg
IMG=${MB_IMG:-$L/q38fn-solis/img/sglang-f13-rubin-fff414d.sqsh}
M=${MB_MODEL:-$L/q38c-rubin/rhea-smoke/models/Qwen3.8-Flash-Next-NVFP4-fc694b54}
for f in $IMG $FOV/FILES $T/FILES $SCRIPT $M/config.json; do [ -e $f ] || { echo "MISSING $f"; exit 5; }; done
for f in $(cat $T/FILES); do [ -e $T/$f ] || { echo "MISSING $T/$f"; exit 5; }; done
OVM=$(grep '^python/' $FOV/FILES | grep -vxF -f $T/FILES | sed "s#.*#$FOV/&:/sgl-workspace/sglang/&:ro#" | paste -sd, -)
QM=$(sed "s#.*#$T/&:/sgl-workspace/sglang/&:ro#" $T/FILES | paste -sd, -)
JS=/tmp/yangminl-qsa17-jit-$GP
RD=$O/runs/$TAG
mkdir -p $RD
CM="lead=q38fn-rubin-solis;task=QSA17-$TAG"
echo "tkq17 $TAG host $(hostname) job $J node $N gpu $GP script $SCRIPT fov $FOV tree $T img $IMG start $(date -u +%FT%TZ)" > $RD/step.log
(cd $T && md5sum $(cat FILES)) >> $RD/step.log
cd /tmp
srun --jobid=$J --overlap -N1 -n1 -w $N --cpu-bind=none --job-name=qsa17-$TAG-prep --comment "$CM" \
  mkdir -p $JS > /dev/null 2>&1 < /dev/null
srun --jobid=$J --overlap -N1 -n1 -w $N --cpu-bind=none --job-name=qsa17-$TAG --comment "$CM" \
  --export=ALL,CUDA_VISIBLE_DEVICES=$GP,PYTHONDONTWRITEBYTECODE=1,SGLANG_JIT_CACHE_DIR=/jit/sgl,CUTE_DSL_CACHE_DIR=/jit/cute,TRITON_CACHE_DIR=/jit/triton,TVM_FFI_CACHE_DIR=/jit/tvm,TORCH_EXTENSIONS_DIR=/jit/ext,SGLANG_QSA_QPF_SRC_DIR=/jit/qpf \
  --container-image=$IMG --container-mounts=$L:$L,$JS:/jit,$M:/model:ro,$OVM,$QM \
  --container-workdir=/tmp --no-container-mount-home --container-remap-root \
  timeout -k 10 ${TMO:-900} python3 $SCRIPT --out $RD "$@" >> $RD/step.log 2>&1 < /dev/null
rc=$?
echo "ended qsa17 $TAG: job $J node $N gpu $GP rc $rc" >> $RD/step.log
echo "ended qsa17 $TAG: job $J node $N gpu $GP rc $rc"
touch $RD/DONE
exit $rc
