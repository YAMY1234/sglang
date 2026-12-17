#!/bin/bash
# MOEC16: one node item = cc16 compile check (1 srun step, CPU only, GPU 0 visible) beside the pr4 rig (4 ranks).
# usage (via gpool-ssh to the login node): OVL=<new ovl> BASE_OVL=<base ovl> bash both.sh JOB NODE CVD TAG [pr4 args...]
J=$1; N=$2; GP=$3; TAG=$4; shift 4
Y=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis
bash $Y/moec16/bin/cc1.sh $J $N 0 $TAG-cc ${BASE_OVL:?set BASE_OVL} ${OVL:?set OVL} &
bash $Y/moec16/bin/mb4.sh $J $N $GP $TAG "$@"
wait
grep -h "CCSUM\|CCCMP\|CC-FAIL" $Y/moec16/logs/$TAG-cc.log
