#!/bin/bash
# PUB1 pub1-p1 on-node driver (runs on the Hecate compute node through hec1/bin/onnode.sh): first the r1 store/poll
# form rig (pub1/bin/r1run.sh in the v6f image), then one tep4ab.sh boot of pub1/items/p1.env with the probe's 2 files
# mounted, then the readout pub1/an/pub1read.py on the stamp dumps.
# usage: p1run.sh JOB NODE      (raw dumps stay in $Y/pub1/runs/p1-stamps until reviewed; delete them after)
Y=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis
J=$1; N=$2
[ -n "$J" ] && [ -n "$N" ] || { echo "usage: p1run.sh JOB NODE"; exit 2; }
SD=$Y/pub1/runs/p1-stamps
O=$Y/pub1/ovl/p1-1848905c/python/sglang
D=/sgl-workspace/sglang/python/sglang
LU=/lustre/fsw/coreai_comparch_inferencex/yangminl
# PUB1 r1 first (lead 14:2x: same window): the store/poll-form rig pubrig.cu, v6f image (nvcc), 4 GPUs, ~3 min
RIMG=$LU/q38fn-solis/img/sglang-v6f-rubin-2778443.sqsh
RO=$Y/pub1/runs/r1
if [ -d "$RO" ]; then mv "$RO" "$RO.prev-$(date +%H%M%S)"; fi
mkdir -p "$RO"
timeout 900 srun --jobid=$J --overlap --cpu-bind=none -N1 -n1 -w $N "--comment=lead=q38fn-rubin-solis;task=PUB1-r1" \
  --job-name=pub1r1 --container-image=$RIMG --container-mounts=$LU:$LU --no-container-mount-home --container-remap-root \
  --container-workdir=/tmp bash $Y/pub1/bin/r1run.sh "$RO" 40 > $RO/step.log 2>&1 < /dev/null
echo "PUB1-R1 rc=$? $(grep -c '^ARM' $RO/pubrig.txt 2>/dev/null) arm lines $(TZ=America/Los_Angeles date +%H:%M)"
if [ -d "$SD" ] && [ -n "$(ls -A "$SD")" ]; then mv "$SD" "$SD.prev-$(date +%H%M%S)"; fi
mkdir -p "$SD"
bash $Y/topx/bin/tep4ab.sh "$J" "$N" pub1p1 $Y/pub1/items/p1.env 16 \
  "$O/kernels/ops/gemm/dense_bf16_gemm_sm100_splitk_pub.py:$D/kernels/ops/gemm/dense_bf16_gemm_sm100_splitk_pub.py,$O/srt/layers/q38_hcpf.py:$D/srt/layers/q38_hcpf.py"
RC=$?
# readout in the run's image (the node is aarch64; numpy there), one CPU step in the same holder
IMG=$LU/q38fn-solis/img/sglang-f13-rubin-fff414d.sqsh
srun --jobid=$J --overlap --cpu-bind=none -N1 -n1 -w $N "--comment=lead=q38fn-rubin-solis;task=PUB1-p1" \
  --job-name=pub1p1-read --container-image=$IMG --container-mounts=$LU:$LU --no-container-mount-home \
  --container-workdir=/tmp bash -c "P=/opt/sglang/bin/python3; [ -x \$P ] || P=python3; \
  \$P -I $Y/pub1/an/pub1read.py $SD $Y/pub1/runs/p1read" > $Y/pub1/runs/p1read.out 2>&1 < /dev/null
echo "PUB1-P1 tep4ab rc=$RC read rc=$? dumps $(ls "$SD" | wc -l) $(TZ=America/Los_Angeles date +%H:%M)"
exit $RC
