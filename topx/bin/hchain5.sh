#!/bin/bash
# TOPX5 (12-17) node-side chain on hecate0342 / holder 1649053: wait for HEC1's v3reg21r to end (its onnode.rc),
# then the RTAIL3 am3 rerun (rt3seq, arms a m, out rtail3/runs/s3am2), then acc13 (tep4ab5.sh). touch topx/hchain5.stop to end between items.
set -u
Y=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis
J=1649053 N=hecate0342
WAITRC=${WAITRC:-$Y/hec1/runs/v3reg21r/onnode.rc} WAITLOG=$Y/topx/runs/v3reg21r-hecate0342/run.log
STOP=$Y/topx/hchain5.stop
DL=$(( $(date +%s) + 3 * 3600 ))
log() { echo "HCHAIN5 $* $(date -u +%FT%TZ)"; }
log "wait for $WAITRC or 'tep4 rc=' in $WAITLOG"
while [ ! -e "$WAITRC" ] && ! grep -q '^tep4 rc=' "$WAITLOG" 2>/dev/null; do
  [ "$(date +%s)" -gt "$DL" ] && { log "DEADLINE no $WAITRC after 3 h"; exit 4; }
  sleep 20
done
log "v3reg21r ended: $(cat "$WAITRC" 2>/dev/null) $(grep '^tep4 rc=' "$WAITLOG" 2>/dev/null | tail -n 1)"
[ -e "$STOP" ] && { log "STOP before am3"; exit 0; }
OUT=$Y/rtail3/runs/s3am2
mkdir -p "$OUT"
/usr/bin/srun --jobid=$J --overlap --cpu-bind=none -N1 -n1 -w $N --comment='lead=q38fn-rubin-solis;task=TOPX5-rtail3-am3' \
  --export=ALL,GPOOL_CLAIM=topx5am3 --job-name=rtail3-am3-seq \
  bash $Y/rtail3/bin/rt3seq-c8ff2a7e.sh topx5am3 $J s3 'a m' "$OUT" > "$OUT/seq.log" 2>&1
log "am3 rc=$?"
[ -e "$STOP" ] && { log "STOP before acc13"; exit 0; }
bash $Y/topx/bin/tep4ab5.sh $J $N acc13 $Y/topx/items/acc13.env 42
log "acc13 rc=$?"
