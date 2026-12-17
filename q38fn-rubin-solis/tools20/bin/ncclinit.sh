#!/bin/bash
# TOOLS20 (12-17): NCCL first-init microbench (tools20/bin/ncclinit.py) in the V6f container on GPUs 0-3 of NODE, no
# server. Run on the node (onnode.sh), so srun uses the compute node's Slurm client.
# usage: bash ncclinit.sh JOB NODE NAME [ARMS]
J=$1; N=$2; NAME=$3; ARMS=$4
[ -z "$NAME" ] && { echo "usage: ncclinit.sh JOB NODE NAME [ARMS]"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
IMG=$L/q38fn-solis/img/sglang-v6f-rubin-2778443.sqsh
RD=$Y/tools20/runs/$NAME-$N
mkdir -p $RD
echo "ncclinit $NAME job $J node $N start $(date -u +%FT%TZ)" > $RD/run.log
srun --jobid=$J --overlap --cpu-bind=none -N1 -n1 -w $N "--comment=lead=q38fn-rubin-solis;task=TOOLS20-$NAME" \
  --job-name=tools20-$NAME --container-image=$IMG --container-mounts=$L:$L --no-container-mount-home \
  --container-remap-root --container-workdir=/tmp \
  bash -c "export CUDA_VISIBLE_DEVICES=0,1,2,3 T20_LAT=${T20_LAT:-0}; /opt/sglang/bin/python3 $Y/tools20/bin/ncclinit.py $RD $ARMS" \
  > $RD/step.log 2>&1 < /dev/null
R=$?
echo "rc=$R end $(date -u +%FT%TZ)" >> $RD/run.log
echo "ended tools20 $NAME: rc $R run $RD"
exit $R
