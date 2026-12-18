#!/bin/bash
# D1E one-node smoke form of the D1 helper mode (Hecate / Rhea, BACKFILL 1N item, 4 GPUs), run from the login node via
# gpool-ssh like d1k/bin/h8r.sh. One container step, in order:
#   1. mini: tp 4 = attn_cp 2 x moe_dp 2, ep 2, SGLANG_Q38_D1_HELPER=1 (mains 0-1 run the layers, helpers 2-3 hold
#      lm_head vocab/4): boot, 8 greedy + 8 seeded T 0.7 probes (bin/pc_run.py)
#   2. ref: plain tp 2 ep 2 on GPUs 0-1, same probes (greedy tokens must be bitwise; layer math is the same TP2 EP2)
# usage: bash pcmini2.sh JOB NODE CVD TAG OVDIR (v2: JIT dir made inside the job's /tmp)
J=$1; N=$2; GP=$3; TAG=$4; OV=$5
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
E=$Y/d1/e
IMG=$L/q38fn-solis/img/sglang-f13-rubin-55aa6ae.sqsh
M=$L/q38c-rubin/rhea-smoke/models/Qwen3.8-Flash-Next-NVFP4-fc694b54
SD=$E/runs/$TAG
mkdir -p $SD
(cd $OV && sha1sum -c --quiet SHA1SUMS) || { echo "pcmini: overlay sha1 mismatch $OV"; exit 6; }
OVM=$(grep '^python/' $OV/FILES | sed "s#.*#$OV/&:/sgl-workspace/sglang/&:ro#" | paste -sd, -)
G2=$(echo $GP | cut -d, -f1-2)
P0=$((30100 + RANDOM % 800))
RUN="\$P $E/bin/pc_run.py --rd $SD --sd $SD --timeout-min ${TMO:-25}"
INNER="P=/opt/sglang/bin/python3; [ -x \$P ] || P=python3; mkdir -p /q38jit; \
CUDA_VISIBLE_DEVICES=$GP $RUN --tag mini --mode d1mini --client --port $P0; R1=\$?; \
CUDA_VISIBLE_DEVICES=$G2 $RUN --tag tp2 --mode tp2 --client --port $((P0 + 1)); R2=\$?; \
echo PCMINI_RC mini \$R1 tp2 \$R2; exit \$((R1 + R2))"
A=(srun --jobid=$J --overlap -N1 -n1 -w $N --cpu-bind=none --job-name=d1e-$TAG
  "--comment=lead=q38fn-rubin-solis;task=D1E-$TAG"
  --export=ALL,PYTHONDONTWRITEBYTECODE=1
  --container-image=$IMG --container-mounts=$M:/model:ro,$L:$L,/tmp/yangminl-d1e-jit:/q38jit,$OVM
  --no-container-mount-home --container-remap-root --container-workdir=/tmp
  timeout -k 20 $(( ${TMO:-25} * 120 + 300 )) bash -c "$INNER")
cd /tmp
echo "pcmini $TAG job $J node $N cvd $GP ov $OV start $(TZ=America/Los_Angeles date +%H:%M:%S)PT"
# the job has its own /tmp: create the JIT dir from a host step of the job, then the container step
PREP=(srun --jobid=$J --overlap -N1 -n1 -w $N --cpu-bind=none --job-name=d1e-$TAG-prep
  "--comment=lead=q38fn-rubin-solis;task=D1E-$TAG" mkdir -p /tmp/yangminl-d1e-jit)
ssh -o BatchMode=yes -o StrictHostKeyChecking=no $N "cd /tmp && $(printf '%q ' "${PREP[@]}") && $(printf '%q ' "${A[@]}")" \
  > $SD/step.log 2>&1 < /dev/null
rc=$?
echo "ended d1e $TAG: job $J node $N rc $rc end $(TZ=America/Los_Angeles date +%H:%M:%S)PT dir $SD"
grep -h "PC_\|PCMINI_RC" $SD/step.log | cut -c1-200
grep -h "D1_HELPER_ENGAGED\|Traceback\|Error" $SD/*keylines.txt 2> /dev/null | grep -v monokernels | sort | uniq -c | sort -rn | head -20
[ -s $SD/mini-probes.json ] && [ -s $SD/tp2-probes.json ] && python3 $E/bin/pc_cmp.py $SD/tp2-probes.json $SD/mini-probes.json
exit $rc
