#!/bin/bash
# SERV4 (12-17) s4seq.sh CLAIM JOB NODE ITEM V1,V2,...: hour-vs-bench remainder / tail test, run ON the node (started by
# hec1/bin/onnode.sh --wait). Boots the staged renders w4/render/Vi one after another through w4/bin/w4_launch.sh (same
# srun form as midx1/bin/mxrun.sh); each render's terminal service serv4/bin/fixdrv.py drives fixed prompts and ends the
# job script. After each boot: worker log -> the driver's run dir, serv4/bin/remread.py -> readout.txt. At the end the
# pooled readout -> $Y/serv4/rem/ITEM-CLAIM/summary.txt. Kills nothing (w4_launch's own step ends with its job script).
# Exit: 0 all boots read, 2 wrong node, 3 links / GPUs busy / dry run refused, 5 a boot left no driver dir.
set -u
C=$1 J=$2 N=$3 IT=$4 VS=$5
Y=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis
W=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-solis/w4
OUT=$Y/serv4/rem/$IT-$C
mkdir -p "$OUT"
log() { echo "S4SEQ $* $(TZ=America/Los_Angeles date +%H:%M:%S)PT" | tee -a "$OUT/s4seq.log"; }
[ "$(hostname -s)" = "$N" ] || { log "WRONG-NODE $(hostname -s) want $N"; exit 2; }
CM="--comment=lead=q38fn-rubin-solis;task=SERV4-$IT"
SR="/usr/bin/srun --jobid=$J --overlap --cpu-bind=none -N1 -n1 -w $N"
log "start claim=$C job=$J node=$N item=$IT boots=$VS"
$SR --gres=none "$CM" --job-name=s4-links bash $Y/topx/bin/links5.sh > "$OUT/links.log" 2>&1 < /dev/null
grep -q LINKS_OK "$OUT/links.log" || { log "LINKS FAILED: $(tail -2 "$OUT/links.log" | tr '\n' ' ')"; exit 3; }
DIRS=""
for V in $(echo "$VS" | tr , ' '); do
  for i in $(seq 1 60); do
    [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2> /dev/null | grep -c .)" = 0 ] && break
    sleep 5
  done
  [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2> /dev/null | grep -c .)" = 0 ] || { log "GPUS-BUSY before $V"; exit 3; }
  $SR "$CM" --export=ALL,GPOOL_CLAIM=$C --job-name=s4-dry-$V bash $W/bin/w4_launch.sh $V $C $J --dry-run > "$OUT/dry-$V.log" 2>&1 < /dev/null
  grep -q W4_LAUNCH_DRY_RUN "$OUT/dry-$V.log" || { log "DRY REFUSED $V: $(grep -h REFUSED "$OUT/dry-$V.log" | tail -1)"; exit 3; }
  rm -f "$Y/serv4/rem/latest-$V"
  log "BOOT $V"
  timeout -s TERM 2400 $SR "$CM" --export=ALL,GPOOL_CLAIM=$C --job-name=s4-$V bash $W/bin/w4_launch.sh $V $C $J > "$OUT/launch-$V.log" 2>&1 < /dev/null
  RC=$?
  D=$(cat "$Y/serv4/rem/latest-$V" 2> /dev/null)
  [ -n "$D" ] && [ -d "$D" ] || { log "NO-DRIVER-DIR $V rc=$RC (see $OUT/launch-$V.log, $W/runs/$V-$C/sweep.log)"; exit 5; }
  LG=$W/srt-slurm/outputs-$V/$J/logs
  cp -p "$LG/${N}_agg_w0.out" "$D/worker.log" 2>> "$OUT/s4seq.log"
  printf 'logs %s\nsweep %s\n' "$LG" "$W/runs/$V-$C/sweep.log" > "$D/paths.txt"
  python3 -I $Y/serv4/bin/remread.py "$D" > "$D/readout.txt" 2>&1
  log "DONE $V rc=$RC $(sed -n 2p "$D/readout.txt" | cut -c1-200)"
  DIRS="$DIRS $D"
done
python3 -I $Y/serv4/bin/remread.py $DIRS > "$OUT/summary.txt" 2>&1
log "SUMMARY $(grep -h -E '^(ARM|H-P|H-N)' "$OUT/summary.txt" | tr '\n' ' ' | cut -c1-300)"
exit 0
