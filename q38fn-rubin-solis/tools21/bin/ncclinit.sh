#!/bin/bash
# TOOLS21 (12-17): tools20/bin/ncclinit.sh with two watchdogs, so a hang cannot burn a node (tools21/README.md §1).
# Runs tools21/bin/ncclinit.py (NCCL init / bitwise / small-collective latency microbench, no server) in the V6f
# container on GPUs 0-3 of NODE. Run it on the node (onnode.sh), so srun uses the compute node's Slurm client.
# usage: bash ncclinit.sh JOB NODE NAME [ARMS]
# env:  T20_LAT=1          time small collectives (eager + CUDA graph)
#       T21_STEP=<name>    srun step name (BACKFILL passes {step}); default tools21-NAME-NODE
#       T21_CAP_MIN=<m>    hard cap for the step (default 9): srun --time (Slurm ends the step), and this script
#                          scancels exactly its own step id (JOB.STEP, found by its unique name) 90 s after the cap
#       T21_ARM_S=<s>      per-arm deadline inside the container (default 150); T21_CONTINUE=1 runs arms after a hang
#       T21_IMG=<sqsh>     image (default V6f); TOOLS23 12-17
#       T21_RD / T21_GRACE_S: run dir / grace override (desktop shim test only)
# rc:   0 all arms ok | 5 an arm hung (its 4 worker PIDs were killed, later arms skipped) | 6 an arm failed |
#       124 step hit the cap (Slurm time limit or this script's scancel) | 2 usage | other = srun rc
J=$1; N=$2; NAME=$3; ARMS=$4
[ -z "$NAME" ] && { echo "usage: ncclinit.sh JOB NODE NAME [ARMS]"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
IMG=${T21_IMG:-$L/q38fn-solis/img/sglang-v6f-rubin-2778443.sqsh}  # TOOLS23: T21_IMG=<sqsh> runs another image
RD=${T21_RD:-$Y/tools21/runs/$NAME-$N}
SN=${T21_STEP:-tools21-$NAME-$N}
CAP=${T21_CAP_MIN:-9}
ARM_S=${T21_ARM_S:-150}
GRACE=${T21_GRACE_S:-90}
mkdir -p $RD
echo "ncclinit $NAME job $J node $N step $SN cap ${CAP}m arm_s $ARM_S start $(date -u +%FT%TZ)" > $RD/run.log
if squeue -h -s -j $J -o '%j' 2>/dev/null | grep -qx -- "$SN"; then
  echo "REFUSED: a step named $SN already runs in job $J" | tee -a $RD/run.log; exit 2
fi
srun --jobid=$J --overlap --time=$CAP --cpu-bind=none -N1 -n1 -w $N "--comment=lead=q38fn-rubin-solis;task=TOOLS21-$NAME" \
  --job-name=$SN --container-image=$IMG --container-mounts=$L:$L --no-container-mount-home \
  --container-remap-root --container-workdir=/tmp \
  bash -c "export CUDA_VISIBLE_DEVICES=0,1,2,3 T20_LAT=${T20_LAT:-0} T21_ARM_S=$ARM_S T21_CONTINUE=${T21_CONTINUE:-0}; /opt/sglang/bin/python3 $Y/tools21/bin/ncclinit.py $RD $ARMS" \
  > $RD/step.log 2>&1 < /dev/null &
SP=$!
SID=""; WD=""
END=$(( $(date +%s) + CAP * 60 + GRACE ))
while kill -0 $SP 2>/dev/null; do
  if [ -z "$SID" ]; then
    S=$(squeue -h -s -j $J -o '%i %j' 2>/dev/null | awk -v n="$SN" '$2 == n {print $1}')
    if [ "$(printf '%s\n' "$S" | grep -cE "^$J\.[0-9]+$")" = 1 ]; then SID=$S; echo "step id $SID" >> $RD/run.log; fi
  fi
  if [ $(date +%s) -gt $END ]; then
    WD=1
    if [ -n "$SID" ]; then
      echo "WATCHDOG $(date -u +%FT%TZ): cap ${CAP}m + ${GRACE} s passed, scancel $SID (own step only)" >> $RD/run.log
      scancel $SID
    else
      echo "WATCHDOG $(date -u +%FT%TZ): cap passed and own step id never resolved; SIGTERM own srun client pid $SP" >> $RD/run.log
      kill $SP
    fi
    break
  fi
  sleep 5
done
if [ -n "$WD" ]; then  # bounded: the cancelled step's srun should exit within seconds
  for i in $(seq 36); do kill -0 $SP 2>/dev/null || break; sleep 5; done
  kill -0 $SP 2>/dev/null && { echo "WATCHDOG: own srun client $SP still up 180 s after cancel; SIGKILL it" >> $RD/run.log; kill -9 $SP; }
fi
wait $SP
R=$?
grep -q "DUE TO TIME LIMIT" $RD/step.log && WD=1
[ -n "$WD" ] && R=124
echo "rc=$R end $(date -u +%FT%TZ)" >> $RD/run.log
grep -E "^ARM .* (HUNG|FAILED)|^WATCHDOG|^DONE" $RD/summary.txt 2>/dev/null | cut -c1-400
echo "ended tools21 $NAME: rc $R run $RD"
exit $R
