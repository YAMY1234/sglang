#!/bin/bash
# D1E pipeclean step for D1K's 2N job queue (d1/k/d1hold.sbatch: J, NODES, CM exported; runs on the batch host).
#   MODE=d1  : B = D1 2N boot (SGLANG_Q38_D1_HELPER=1, tp 8 over both nodes, switch-off, real verify); node 0 serves
#              and runs the probes (bin/pc_run.py --client), node 1 follows until SD/END.
#   MODE=tep4: A = two 1N TEP4 references in parallel: node 0 = the D1E overlay with the key unset, node 1 = plain M20.
# Full server logs stay node-local (LD); small files (probes, key lines, .out) go to SD on /home.
# usage (queue file): TAG=b1 MODE=d1 bash $RY/d1/e/bin/pcstep.sh
# Defaults are R37's; for Hecate / Rhea 2N (one job, one NVL72 block) set
#   RY=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis NR=/raid/scratch/yangminl
#   IMG=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-solis/img/sglang-f13-rubin-55aa6ae.sqsh
#   M=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38c-rubin/rhea-smoke/models/Qwen3.8-Flash-Next-NVFP4-fc694b54
#   CM="--comment=lead=q38fn-rubin-solis;task=d1e-pc" J=<job> NODES=<n0,n1>
RY=${RY:-/home/yangminl/q38fn-rubin-solis/q38fn-rubin-solis}
NR=${NR:-/raid/users/yangminl}
E=$RY/d1/e
OV=${OV:-$E/ovl/d1e-c9c80d98}
TAG=${TAG:-b1}; MODE=${MODE:-d1}; TMO=${TMO:-35}
IMG=${IMG:-/raid/users/yangminl/img/sglang-f13-rubin-55aa6ae.sqsh}
M=${M:-/raid/common-models/qwen3.8-flash-next-nvfp4}
SD=$E/runs/$J-pc
LD=$NR/d1e/$J
N0=$(echo "$NODES" | tr , '\n' | sort | head -1); N1=$(echo "$NODES" | tr , '\n' | sort | tail -1)
pt() { TZ=America/Los_Angeles date +%H:%M:%S; }
mkdir -p "$SD"
echo "PCSTEP $TAG mode $MODE start $(pt)PT job $J n0 $N0 n1 $N1 ov $OV img $IMG"
(cd "$OV" && sha1sum -c --quiet SHA1SUMS) || { echo "PCSTEP overlay sha1 mismatch"; exit 6; }
SR="srun --jobid=$J --overlap --cpu-bind=none"
$SR -N2 -n2 --ntasks-per-node=1 -w "$N0,$N1" "$CM" --job-name=d1e-prep bash -c \
  "mkdir -p $NR/d1e-jit $LD && ls $M/config.json $IMG > /dev/null && nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ' && echo PREP_OK \$(hostname -s)" < /dev/null
OVM=$(grep '^python/' "$OV/FILES" | sed "s#.*#$OV/&:/sgl-workspace/sglang/&:ro#" | paste -sd, -)
BASEM="$M:/model:ro,$RY:$RY,$NR:$NR,$NR/d1e-jit:/q38jit"
CTO="--container-image=$IMG --container-mounts=$BASEM,$OVM --no-container-mount-home --container-remap-root --container-workdir=/tmp"
CTP="--container-image=$IMG --container-mounts=$BASEM --no-container-mount-home --container-remap-root --container-workdir=/tmp"
PY='P=/opt/sglang/bin/python3; [ -x $P ] || P=python3; $P'
RUN="$E/bin/pc_run.py --rd $LD --sd $SD --timeout-min $TMO"
KT=$((TMO * 60 + 180))
if [ "$MODE" = d1 ]; then
  rm -f "$SD/END" "$SD/PEER_DEAD"
  $SR -N1 -n1 -w "$N1" "$CM" --job-name=d1e-$TAG-n1 $CTO --export=ALL,NCCL_IB_DISABLE=1 \
    timeout -k 20 $KT bash -c "$PY $RUN --tag $TAG-n1 --mode d1 --node-rank 1 --n0 $N0 --follow" \
    > "$SD/$TAG-n1.out" 2>&1 < /dev/null &
  FPID=$!
  $SR -N1 -n1 -w "$N0" "$CM" --job-name=d1e-$TAG-n0 $CTO --export=ALL,NCCL_IB_DISABLE=1 \
    timeout -k 20 $KT bash -c "$PY $RUN --tag $TAG-n0 --mode d1 --node-rank 0 --n0 $N0 --client" \
    > "$SD/$TAG-n0.out" 2>&1 < /dev/null
  RC=$?
  touch "$SD/END"
  wait $FPID; FRC=$?
  echo "PCSTEP $TAG n0 rc $RC n1 rc $FRC end $(pt)PT"
else
  $SR -N1 -n1 -w "$N0" "$CM" --job-name=d1e-$TAG-ovl $CTO \
    timeout -k 20 $KT bash -c "$PY $RUN --tag $TAG-ovl --mode tep4 --client" > "$SD/$TAG-ovl.out" 2>&1 < /dev/null &
  P0=$!
  $SR -N1 -n1 -w "$N1" "$CM" --job-name=d1e-$TAG-m20 $CTP \
    timeout -k 20 $KT bash -c "$PY $RUN --tag $TAG-m20 --mode tep4 --client" > "$SD/$TAG-m20.out" 2>&1 < /dev/null
  RC1=$?
  wait $P0; RC=$?
  echo "PCSTEP $TAG ovl rc $RC m20 rc $RC1 end $(pt)PT"
  RC=$((RC + RC1))
fi
grep -h "D1_HELPER_ENGAGED\|EDGE hier\|Traceback\|Error" "$SD"/$TAG-*keylines.txt 2> /dev/null | sort | uniq -c | sort -rn | head -40
exit $RC
