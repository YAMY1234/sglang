#!/bin/bash
# SERVF1 (12-17) sf1seq.sh CLAIM JOB NODE ITEM V1,V2,...: Dynamo stream-end fix A/B, run ON the node (started by
# hec1/bin/onnode.sh --wait); serv4/bin/s4seq.sh form. Refuses unless the rebuilt runtime SO exists, matches its
# SHA256SUMS and its build log says SURFACE same + DONE. Boots the staged renders w4/render/Vi (servf1/stage_sf1.py) one
# after another through w4/bin/w4_launch.sh; each render's terminal service servf1/bin/sf1drv.py drives the requests and
# ends the job script. After each boot: worker log -> the driver's run dir, frontend log counts (ENGAGED line, late engine
# errors, NUMA warning) -> engaged.txt, servf1/bin/sf1read.py -> readout.txt. At the end the pooled readout ->
# $Y/servf1/ab/ITEM-CLAIM/summary.txt. Kills nothing (w4_launch's own step ends with its job script).
# Exit: 0 all boots read, 2 wrong node, 3 links / GPUs busy / dry run refused, 4 no verified SO, 5 a boot left no driver dir.
set -u
C=$1 J=$2 N=$3 IT=$4 VS=$5
Y=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis
W=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-solis/w4
SO=$Y/servf1/so/ec23e159b9be
OUT=$Y/servf1/ab/$IT-$C
mkdir -p "$OUT"
log() { echo "SF1SEQ $* $(TZ=America/Los_Angeles date +%H:%M:%S)PT" | tee -a "$OUT/sf1seq.log"; }
[ "$(hostname -s)" = "$N" ] || { log "WRONG-NODE $(hostname -s) want $N"; exit 2; }
if ! { [ -s "$SO/SHA256SUMS" ] && (cd "$SO" && sha256sum -c --quiet SHA256SUMS) && grep -q 'SURFACE same' "$SO/build.log" && grep -q ' DONE$' "$SO/build.log"; }; then
  log "NO-SO: $SO not built and verified (build.log: $(tail -1 "$SO/build.log" 2> /dev/null))"
  exit 4
fi
CM="--comment=lead=q38fn-rubin-solis;task=SERVF1-$IT"
SR="/usr/bin/srun --jobid=$J --overlap --cpu-bind=none -N1 -n1 -w $N"
log "start claim=$C job=$J node=$N item=$IT boots=$VS so=$(cut -c1-16 "$SO/SHA256SUMS")"
$SR --gres=none "$CM" --job-name=sf1-links bash $Y/topx/bin/links5.sh > "$OUT/links.log" 2>&1 < /dev/null
grep -q LINKS_OK "$OUT/links.log" || { log "LINKS FAILED: $(tail -2 "$OUT/links.log" | tr '\n' ' ')"; exit 3; }
DIRS=""
for V in $(echo "$VS" | tr , ' '); do
  for i in $(seq 1 60); do
    [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2> /dev/null | grep -c .)" = 0 ] && break
    sleep 5
  done
  [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2> /dev/null | grep -c .)" = 0 ] || { log "GPUS-BUSY before $V"; exit 3; }
  $SR "$CM" --export=ALL,GPOOL_CLAIM=$C --job-name=sf1-dry-$V bash $W/bin/w4_launch.sh $V $C $J --dry-run > "$OUT/dry-$V.log" 2>&1 < /dev/null
  grep -q W4_LAUNCH_DRY_RUN "$OUT/dry-$V.log" || { log "DRY REFUSED $V: $(grep -h REFUSED "$OUT/dry-$V.log" | tail -1)"; exit 3; }
  rm -f "$Y/servf1/ab/latest-$V"
  log "BOOT $V"
  timeout -s TERM 2400 $SR "$CM" --export=ALL,GPOOL_CLAIM=$C --job-name=sf1-$V bash $W/bin/w4_launch.sh $V $C $J > "$OUT/launch-$V.log" 2>&1 < /dev/null
  RC=$?
  D=$(cat "$Y/servf1/ab/latest-$V" 2> /dev/null)
  [ -n "$D" ] && [ -d "$D" ] || { log "NO-DRIVER-DIR $V rc=$RC (see $OUT/launch-$V.log, $W/runs/$V-$C/sweep.log)"; exit 5; }
  LG=$W/srt-slurm/outputs-$V/$J/logs
  cp -p "$LG/${N}_agg_w0.out" "$D/worker.log" 2>> "$OUT/sf1seq.log"
  F=$(ls "$LG"/*frontend*.out 2> /dev/null | head -1)
  {
    echo "frontend_log ${F:-none}"
    echo "engaged $(grep -c 'ENGAGED DYN_ENABLE_STREAM_END_ON_FINISH' "$F" 2> /dev/null)"
    echo "late_errors $(grep -c 'engine error after every choice had finished' "$F" 2> /dev/null)"
    echo "numa_warn $(grep -c 'spans multiple NUMA' "$F" 2> /dev/null)"
  } > "$D/engaged.txt"
  printf 'logs %s\nsweep %s\n' "$LG" "$W/runs/$V-$C/sweep.log" > "$D/paths.txt"
  python3 -I $Y/servf1/bin/sf1read.py "$D" > "$D/readout.txt" 2>&1
  log "DONE $V rc=$RC $(grep -h '^BOOT' "$D/readout.txt" | cut -c1-220)"
  DIRS="$DIRS $D"
done
python3 -I $Y/servf1/bin/sf1read.py $DIRS > "$OUT/summary.txt" 2>&1
log "SUMMARY $(grep -h -E '^(ARM|DECISION)' "$OUT/summary.txt" | tr '\n' ' ' | cut -c1-400)"
exit 0
