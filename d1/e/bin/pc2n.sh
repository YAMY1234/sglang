#!/bin/bash
# D1E 2N pipeclean on Hecate / Rhea (BACKFILL 2N item, one claim, one NVL72 block), run from the login node via
# gpool-ssh. On node 0 it runs bin/pcstep.sh twice: MODE=d1 (the D1 2N boot, probes on node 0) and then MODE=tep4 (two
# 1N TEP4 references: overlay with the key unset on node 0, plain M20 on node 1).
# usage: bash pc2n.sh JOB N0,N1 TAG OVDIR
J=$1; NODES=$2; TAG=$3; OV=$4
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
N0=$(echo $NODES | tr , '\n' | sort | head -1)
ENVS="J=$J NODES=$NODES RY=$Y NR=/tmp/yangminl-d1e OV=$OV IMG=$L/q38fn-solis/img/sglang-f13-rubin-55aa6ae.sqsh \
M=$L/q38c-rubin/rhea-smoke/models/Qwen3.8-Flash-Next-NVFP4-fc694b54 CM=--comment=lead=q38fn-rubin-solis\;task=D1E-$TAG"
mkdir -p $Y/d1/e/runs/$J-pc
cd /tmp
echo "pc2n $TAG job $J nodes $NODES ov $OV start $(TZ=America/Los_Angeles date +%H:%M:%S)PT"
ssh -o BatchMode=yes -o StrictHostKeyChecking=no $N0 "cd /tmp && $ENVS TAG=$TAG-d1 MODE=d1 TMO=30 bash $Y/d1/e/bin/pcstep.sh; \
  $ENVS TAG=$TAG-ref MODE=tep4 TMO=25 bash $Y/d1/e/bin/pcstep.sh" > $Y/d1/e/runs/$J-pc/$TAG-step.log 2>&1 < /dev/null
rc=$?
echo "ended d1e $TAG: job $J nodes $NODES rc $rc end $(TZ=America/Los_Angeles date +%H:%M:%S)PT dir $Y/d1/e/runs/$J-pc"
grep -h "PCSTEP\|D1_HELPER_ENGAGED\|EDGE hier\|Traceback" $Y/d1/e/runs/$J-pc/$TAG-step.log | head -30
R=$Y/d1/e/runs/$J-pc
[ -s $R/$TAG-ref-ovl-probes.json ] && python3 $Y/d1/e/bin/pc_cmp.py $R/$TAG-ref-ovl-probes.json $R/$TAG-d1-n0-probes.json $R/$TAG-ref-m20-probes.json
exit $rc
