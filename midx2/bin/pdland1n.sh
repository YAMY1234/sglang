#!/bin/bash
# MIDX2 (12-17) pdland1n.sh V CLAIM JOB NODE CONC [--dry-run]: copy of serv4/bin/pdland4.sh for the 1-node TP1 PD renders of
# midx2/bin/stage_pd1n.py (m2pd*: P GPU 0 + 3 colocated TP1 D, M16 image 9b90ab1). Changes: out dir $Y/midx2/runs/V-CLAIM,
# task MIDX2-V, layout must be 4 GPUs, readout TAG midx2-V9b90ab1, + midx2/bin/pdstep.py (per-D server step by B).
# Lands the staged PD render w4/render/port-V on Hecate.
# Runs ON the P node (NODES[0] = render node 0: frontend + client), started by hec1/bin/onnode.sh --wait. Hecate port of
# pdrun/land.py, which is Rhea-only (gpool-ssh rhea, srun from the login node; a Hecate login-node srun fails with
# "Insane message length", AGENT-COMMON 03:0x). Steps:
#   1 preflight --srt --scored --place JOB:NODES --imex (FAIL -> exit 2)
#   2 gpool pyxis links on every node (topx/bin/links5.sh; port_launch.sh needs >= 1024 per node)
#   3 PLE shm cleanup on the P node (our c2040r-ple-* only, skipped if its GPUs carry a process)
#   4 port2040/bin/port_launch.sh as step V-launch on the P node (PDM2_OUT_BASE=outputs-port-V)
#   5 smoke1 at server_ready.json; a smoke failure stops the run (exit 5)
#   6 on-node KV watch every 30 s: first KVTransferError / cuMemImportFromShareableHandle failed line -> cancel the
#     launcher step, then this run's later steps on NODES (id > launcher, name not gpool*) (exit 4)
#   7 wait for the launcher; copy result json + profile export; readout_pd.py -> $Y/midx2/runs/V-CLAIM/readout.txt, pdstep.py -> pdstep.txt
# Exit: launcher rc; 2 preflight FAIL; 3 links / launch refused; 4 KV error stop; 5 smoke fail stop; 6 wrong node.
# --dry-run (any host): preflight --scored without --place, file checks, prints the commands; starts nothing.
set -u
V=$1 C=$2 J=$3 NODES=$4 K=$5 DRY=${6:-}
# TOOLS25 (12-17): Q38_Y / Q38_W / Q38_SRUN / Q38_NO_LINKS / Q38_PORT_LAUNCH / Q38_PD_PFARGS from a cluster profile
# (tools25/r37/profile.env, sourced by tools25/r37/sbatch/pd2n.sbatch); all unset = Hecate, unchanged.
Y=${Q38_Y:-/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis}
W=${Q38_W:-/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-solis/w4}
PL=${Q38_PORT_LAUNCH:-$Y/port2040/bin/port_launch.sh}
case $PL in *.py) PLR="python3 -I $PL" ;; *) PLR="bash $PL" ;; esac
S=$W/srt-slurm
P=${NODES%%,*}
NN=$(echo "$NODES" | tr , '\n' | grep -c .)
OUT=$Y/midx2/runs/$V-$C
LOGS=$S/outputs-port-$V/$J/logs
CM="--comment=lead=q38fn-rubin-solis;task=MIDX2-$V"
SR="${Q38_SRUN:-/usr/bin/srun} --jobid=$J --overlap --cpu-bind=none"
RF=$(sed -n 's/^export RESULT_FILENAME="\(.*\)"$/\1/p' "$W/gen/port-$V.env")
RES=$W/repo/inferencex-e2e/${RF}_conc${K}.json
PROF=$LOGS/agentic/conc_$K/aiperf_artifacts/profile_export.jsonl
mkdir -p "$OUT"
log() { echo "PDLAND $* $(TZ=America/Los_Angeles date +%H:%M:%S)PT" | tee -a "$OUT/pdland.log"; }
log "start V=$V claim=$C job=$J nodes=$NODES conc=$K host=$(hostname -s) dry=${DRY:-no}"
for f in "$W/render/port-$V/sbatch_script.sh" "$W/gen/port-$V.env" "$PL" \
         "$Y/topx/bin/links5.sh" "$Y/midx2/bin/pdstep.py" "$Y/bin/preflight.py" "$Y/bin/smoke1.py" "$Y/serv3/bin/readout_pd.py"; do
  [ -f "$f" ] || { log "MISSING $f"; exit 3; }
done
[ -n "$RF" ] || { log "no RESULT_FILENAME in gen/port-$V.env"; exit 3; }
NG=$(awk -F"'" '/^    (PREFILL|DECODE)_(NUM_WORKERS|GPUS_PER_WORKER):/ {k=$1; gsub(/[ :]/, "", k); v[k]=$2} END {print v["PREFILL_NUM_WORKERS"] * v["PREFILL_GPUS_PER_WORKER"] + v["DECODE_NUM_WORKERS"] * v["DECODE_GPUS_PER_WORKER"]}' "$W/render/port-$V/config.yaml")
[ "$NG" = 4 ] || { log "LAYOUT-GPUS $NG != 4 in render/port-$V (want 1P+3D TP1)"; exit 3; }
if [ "$DRY" = --dry-run ]; then
  $S/.venv/bin/python -I $Y/bin/preflight.py --srt $W/render/port-$V --scored > "$OUT/preflight-dry.txt" 2>&1
  log "DRY preflight: $(grep -h '^PREFLIGHT ' "$OUT/preflight-dry.txt" | head -1)"
  log "DRY would run on $P: preflight --place $J:$NODES --imex | $SR -N$NN -n$NN -w $NODES --gres=none links5.sh |"
  log "DRY  $SR -N1 -n1 -w $P --job-name=$V-launch bash port_launch.sh port-$V $C $J $NODES | smoke1 127.0.0.1:8000 |"
  log "DRY  kvwatch on $LOGS | readout_pd.py $S/outputs-port-$V/$J $K $NG midx2-${V}9b90ab1 -> $OUT/readout.txt + pdstep.py | result $RES"
  exit 0
fi
[ "$(hostname -s)" = "$P" ] || { log "WRONG-NODE $(hostname -s), want $P"; exit 6; }
PY=$S/.venv-compute/bin/python
"$PY" -c 'import yaml' 2> /dev/null || PY=python3
# 1 preflight on the node (its srun is the compute-node client, so --imex works here)
"$PY" -I $Y/bin/preflight.py --srt $W/render/port-$V --scored ${Q38_PD_PFARGS---place $J:$NODES --imex} > "$OUT/preflight.txt" 2>&1
if grep -q -E 'PREFLIGHT FAIL|^FAIL' "$OUT/preflight.txt" || ! grep -q '^PREFLIGHT ' "$OUT/preflight.txt"; then
  log "PREFLIGHT-FAIL $(grep -h -E 'PREFLIGHT|^FAIL' "$OUT/preflight.txt" | head -3 | tr '\n' ' ')"; exit 2
fi
log "PREFLIGHT $(grep -h '^PREFLIGHT ' "$OUT/preflight.txt" | head -1)"
# 2 pyxis links on every node
if [ -n "${Q38_NO_LINKS:-}" ]; then  # TOOLS25: pyxis unpacks on node disk there (no gpool links)
  for n in $(echo "$NODES" | tr , ' '); do echo "LINKS_OK $n skipped (Q38_NO_LINKS)"; done > "$OUT/links.log"
else
  $SR -N$NN -n$NN -w $NODES --gres=none "$CM" --job-name=$V-links bash $Y/topx/bin/links5.sh > "$OUT/links.log" 2>&1 < /dev/null
fi
[ "$(grep -c LINKS_OK "$OUT/links.log")" = "$NN" ] || { log "LINKS FAILED $(tail -2 "$OUT/links.log" | tr '\n' ' ')"; exit 3; }
log "LINKS_OK x$NN"
# 3 PLE shm cleanup on the P node (land.py form)
$SR -N1 -n1 -c1 --mem=1G -w $P "$CM" --job-name=$V-ple bash -c 'if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; then echo "$(hostname -s) ple: GPUs busy, cleanup skipped"; exit 0; fi; F=$(find /dev/shm -maxdepth 1 -user $(id -u) -name "c2040r-ple-*" 2>/dev/null); echo "$(hostname -s) ple: $(echo $F | wc -w) files"; if [ -n "$F" ]; then rm -rf -- $F; fi' >> "$OUT/pdland.log" 2>&1 < /dev/null
# 4 launcher step
SL=$OUT/steplog.txt
[ -e "$SL" ] && { log "LOG_EXISTS $SL (claim already used for this render?)"; exit 3; }
$SR -N1 -n1 -w $P "$CM" --export=ALL,GPOOL_CLAIM=$C,PDM2_OUT_BASE=outputs-port-$V --job-name=$V-launch \
  $PLR port-$V $C $J $NODES > "$SL" 2>&1 < /dev/null &
LPID=$!
LSTEP=""
for i in $(seq 1 48); do
  sleep 5
  grep -q PDM2_LAUNCH_REFUSED "$SL" && { log "LAUNCH-REFUSED $(grep -h PDM2_LAUNCH_REFUSED "$SL")"; wait $LPID; exit 3; }
  if grep -q PDM2_LAUNCHED "$SL"; then
    LSTEP=$(squeue -h -s -j $J -o '%i %j' | awk -v n="$V-launch" '$2 == n {print $1}' | head -1); break
  fi
done
[ -n "$LSTEP" ] || { log "NO-LAUNCHED after 4 min (see $SL)"; exit 3; }
log "LAUNCHED step $LSTEP"
stoprun() {  # $1 = reason; cancels only the launcher step and later steps of this run on NODES
  echo "$1" > "$OUT/STOP"
  log "STOP $1: scancel $LSTEP"; scancel "$LSTEP"; sleep 2
  LID=${LSTEP#*.}
  for s in $(squeue -h -s -j $J -o '%i|%j|%N' | awk -F'|' -v lid="$LID" -v nodes=",$NODES," '{split($1, a, "."); if (a[2] + 0 > lid + 0 && $2 !~ /^gpool/) {n = split($3, h, ","); ok = 1; for (i = 1; i <= n; i++) if (index(nodes, "," h[i] ",") == 0) ok = 0; if (ok) print $1}}'); do
    log "STOP scancel $s"; scancel "$s"
  done
}
# 5 smoke and 6 KV watch, both in the background on this node
( for i in $(seq 1 240); do [ -f "$LOGS/server_ready.json" ] && break; [ -e "$OUT/STOP" ] && exit 0; sleep 15; done
  python3 -I $Y/bin/smoke1.py 127.0.0.1:8000 --timeout 180 > "$OUT/smoke.log" 2>&1; R=$?
  log "SMOKE rc=$R"; [ $R = 0 ] || stoprun "smoke-rc$R" ) &
SPID=$!
( while kill -0 $LPID 2> /dev/null; do
    H=$(grep -s -h -m1 -E 'KVTransferError|cuMemImportFromShareableHandle failed' "$LOGS"/*.out | head -1)
    [ -n "$H" ] && { echo "$H" | cut -c1-300 > "$OUT/kverror.txt"; stoprun kv; exit 0; }
    sleep 30
  done ) &
KPID=$!
wait $LPID; RC=$?
log "LAUNCHER rc=$RC $(cat $W/runs/port-$V-$C/PDM2-DONE 2> /dev/null)"
kill $SPID $KPID 2> /dev/null
# 7 readout
cp -p "$RES" "$PROF" "$OUT/" 2>> "$OUT/pdland.log"
python3 -I $Y/serv3/bin/readout_pd.py $S/outputs-port-$V/$J $K $NG "midx2-${V}9b90ab1" > "$OUT/readout.txt" 2>&1
python3 -I $Y/midx2/bin/pdstep.py "$LOGS" > "$OUT/pdstep.txt" 2>&1
(cd "$OUT" && sha1sum "$(basename "$RES")" profile_export.jsonl > SHA1SUMS 2> /dev/null)
[ -e "$OUT/STOP" ] && { log "STOPPED $(cat "$OUT/STOP")"; case "$(cat "$OUT/STOP")" in kv) exit 4 ;; *) exit 5 ;; esac; }
log "DONE rc=$RC readout $(head -c 300 "$OUT/readout.txt" | tr '\n' ' ') $(grep -h '^PDSTEP .* B=1 ' "$OUT/pdstep.txt" | cut -d' ' -f2-5 | tr '\n' ' ')"
exit $RC
