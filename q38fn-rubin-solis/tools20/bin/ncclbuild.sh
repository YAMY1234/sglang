#!/bin/bash
# TOOLS20 (12-17): build NCCL v2.30.7-1 (the pip version the server loads) with sm_107 SASS, in the V6f container on
# NODE, in node-local /tmp; copy libnccl.so.2 to $Y/tools20/nccl/v2.30.7-1-sm107/. CPU only (1 GPU slot, nice 19, -j 24).
# usage (on the node, via onnode.sh): bash ncclbuild.sh JOB NODE NAME
J=$1; N=$2; NAME=$3
[ -z "$NAME" ] && { echo "usage: ncclbuild.sh JOB NODE NAME"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
IMG=$L/q38fn-solis/img/sglang-v6f-rubin-2778443.sqsh
RD=$Y/tools20/runs/$NAME-$N
OUT=$Y/tools20/nccl/v2.30.7-1-sm107
mkdir -p $RD
echo "ncclbuild $NAME job $J node $N start $(date -u +%FT%TZ)" > $RD/run.log
srun --jobid=$J --overlap --cpu-bind=none -N1 -n1 -w $N "--comment=lead=q38fn-rubin-solis;task=TOOLS20-$NAME" \
  --job-name=tools20-$NAME --container-image=$IMG --container-mounts=$L:$L --no-container-mount-home \
  --container-remap-root --container-workdir=/tmp \
  bash -c "set -e; B=/tmp/t20-ncclbuild-\$\$; rm -rf \$B; cp -r $Y/tools20/nccl/src \$B; cd \$B; \
    export PATH=/usr/local/cuda/bin:\$PATH:/opt/sglang/bin; nvcc --version | tail -2; echo ARCHS \$(nvcc --list-gpu-arch | tr '\n' ' '); \
    t0=\$(date +%s); nice -n 19 make -j 24 src.build CUDA_HOME=/usr/local/cuda \
      NVCC_GENCODE='-gencode=arch=compute_107,code=sm_107' > build.log 2>&1 || { tail -40 build.log; exit 1; }; \
    echo BUILD_S \$((\$(date +%s)-t0)); ls -l build/lib; mkdir -p $OUT.tmp; cp build/lib/libnccl.so.2.30.7 $OUT.tmp/libnccl.so.2; \
    cp build.log $OUT.tmp/build.log; md5sum $OUT.tmp/libnccl.so.2; rm -rf $OUT; mv $OUT.tmp $OUT; cd /tmp; rm -rf \$B" \
  > $RD/step.log 2>&1 < /dev/null
R=$?
# which pip NCCL each harness image ships (the built lib replaces it only if the version matches)
P=/opt/sglang/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2
for I in $IMG $L/q38fn-solis/img/sglang-f13-rubin-b390a5f.sqsh; do
  srun --jobid=$J --overlap --cpu-bind=none -N1 -n1 -w $N "--comment=lead=q38fn-rubin-solis;task=TOOLS20-$NAME" \
    --job-name=tools20-$NAME-v --container-image=$I --no-container-mount-home --container-remap-root \
    bash -c "echo IMG $(basename $I) \$(md5sum $P | cut -c1-12) \$(strings $P | grep -m1 -o 'NCCL version [^ ]*'); \
      env | grep -E '^LD_PRELOAD|^LD_LIBRARY_PATH' | cut -c1-200" >> $RD/step.log 2>&1 < /dev/null
done
echo "rc=$R end $(date -u +%FT%TZ)" >> $RD/run.log
echo "ended tools20 $NAME: rc $R run $RD"
exit $R
