#!/bin/bash
# QSA15 copy of qsa14/bin/tkq14.sh (run dir $Y/qsa15/runs, comment task=QSA15-TAG; the script gets --out RUNDIR).
# 1-GPU rig step, cluster-portable (Rhea or Hecate: same /lustre layout, node-local /tmp caches): run one rig script on
# GPU GP of holder JOB / NODE in the V6f image + base overlay FOV + EXTRA mounts.
# usage (compute node via hec1/bin/onnode.sh on Hecate): [MB_IMG=<sqsh>] [TMO=s] bash tkq11.sh JOB NODE GP TAG SCRIPT FOV EXTRA ('src:dst,...' or -) [args...]
J=$1; N=$2; GP=$3; TAG=$4; SCRIPT=$5; FOV=$6; EXTRA=$7
[ -z "$EXTRA" ] && { echo "usage: tkq15.sh JOB NODE GP TAG SCRIPT FOV EXTRA [args]"; exit 2; }
shift 7
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
O=$Y/qsa15
IMG=${MB_IMG:-$L/q38fn-solis/img/sglang-v6f-rubin-2778443.sqsh}
M=${MB_MODEL:-$L/q38c-rubin/rhea-smoke/models/Qwen3.8-Flash-Next-NVFP4-fc694b54}
for f in $IMG $FOV/FILES $SCRIPT $M/config.json; do [ -e $f ] || { echo "MISSING $f"; exit 5; }; done
XD=$(echo "$EXTRA" | tr ',' '\n' | sed -n 's#^[^:]*:/sgl-workspace/sglang/##p')
OVM=$(grep '^python/' $FOV/FILES | grep -vxF "${XD:-@none@}" | sed "s#.*#$FOV/&:/sgl-workspace/sglang/&:ro#" | paste -sd, -)
[ "$EXTRA" != "-" ] && OVM="$OVM,$(echo $EXTRA | sed 's#,#:ro,#g'):ro"
JS=/tmp/yangminl-qsa15-jit-$GP
RD=$O/runs/$TAG
mkdir -p $RD
CM="lead=q38fn-rubin-solis;task=QSA15-$TAG"
echo "tkq15 $TAG host $(hostname) job $J node $N gpu $GP script $SCRIPT fov $FOV extra [$EXTRA] img $IMG start $(date -u +%FT%TZ)" > $RD/step.log
cd /tmp
srun --jobid=$J --overlap -N1 -n1 -w $N --cpu-bind=none --job-name=qsa15-$TAG-prep --comment "$CM" \
  mkdir -p $JS > /dev/null 2>&1 < /dev/null
srun --jobid=$J --overlap -N1 -n1 -w $N --cpu-bind=none --job-name=qsa15-$TAG --comment "$CM" \
  --export=ALL,CUDA_VISIBLE_DEVICES=$GP,PYTHONDONTWRITEBYTECODE=1,SGLANG_JIT_CACHE_DIR=/jit/sgl,CUTE_DSL_CACHE_DIR=/jit/cute,TRITON_CACHE_DIR=/jit/triton,TVM_FFI_CACHE_DIR=/jit/tvm,TORCH_EXTENSIONS_DIR=/jit/ext,SGLANG_QSA_QPF_SRC_DIR=/jit/qpf \
  --container-image=$IMG --container-mounts=$L:$L,$JS:/jit,$M:/model:ro,$OVM \
  --container-workdir=/tmp --no-container-mount-home --container-remap-root \
  timeout -k 10 ${TMO:-900} python3 $SCRIPT --out $RD "$@" >> $RD/step.log 2>&1 < /dev/null
rc=$?
echo "ended qsa15 $TAG: job $J node $N gpu $GP rc $rc" >> $RD/step.log
echo "ended qsa15 $TAG: job $J node $N gpu $GP rc $rc"
touch $RD/DONE
exit $rc
