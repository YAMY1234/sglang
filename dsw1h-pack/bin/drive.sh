#!/bin/bash
# dsw1h driver (Hecate port of dsw1): runs ON the claim's head node (started by launch.sh, one ssh hop; nothing on the login node).
# Per arm in ARMS (default "A B C"): 16-GPU free gate -> boot (node.sh, 4 nodes, container) -> client check + load (head node,
# host python) -> DONE -> stop -> next arm. An arm starts only with >= ARMMIN min before CUTOFF (claim end - 5 min).
# Hecate host setup as HA-ES's render: HBM clock locked at 4752 MHz (sudo -n nvidia-smi -lmc) before the first arm, reset (-rmc) at the end.
# Never releases or cancels anything; stops only its own srun steps (exact PIDs it started).
# usage: drive.sh PACKDIR RUNDIR JOB CLAIM NODES CUTOFF_EPOCH PARTITION [ARMS]    (DSW1_DRY=1: srun printed, not run)
set -u
PK=$1 RD=$2 JOB=$3 CLAIM=$4 NODES=$5 CUT=$6 PART=$7 ARMS=${8:-A B C}
ARMMIN=${DSW1_ARMMIN:-30} BOOTW=${DSW1_BOOTWAIT:-1800}
CM="lead=kimi31pro-atrium-maxtput;task=dsw1"
AS=$PK/arms/$PART
mkdir -p "$RD"; S=$RD/drive.log
log() { echo "$(date -u +%FT%TZ) $*" >> "$S"; }
case "$PART" in batch-xdr|batch-spx) ;; *) log "REFUSED: partition '$PART' has no arms (batch-xdr / batch-spx)"; echo partition > "$RD/DRIVE_DONE"; exit 3;; esac
[ -s "$AS/manifest.json" ] && [ -s "$AS/mounts.txt" ] || { log "REFUSED: $AS incomplete"; echo arms > "$RD/DRIVE_DONE"; exit 3; }
IMG=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["image"])' "$AS/manifest.json")
MNT=$(cat "$AS/mounts.txt")
if [ -n "${DSW1_DRY:-}" ]; then HS=(${NODES//,/ }); else mapfile -t HS < <(scontrol show hostnames "$NODES"); fi
[ "${#HS[@]}" = 4 ] || { log "REFUSED: ${#HS[@]} hosts, not 4 ($NODES)"; echo hosts > "$RD/DRIVE_DONE"; exit 3; }
DN=$(IFS=,; echo "${HS[*]}")
SR=(srun --jobid="$JOB" --overlap --ntasks-per-node=1 --cpu-bind=none --export="ALL,GPOOL_CLAIM=$CLAIM")
run() { if [ -n "${DSW1_DRY:-}" ]; then echo "DRY_SRUN $*" >> "$RD/dry-srun.txt"; return 0; fi; "$@"; }
gpuread() { run "${SR[@]}" -N4 -w "$DN" -t 2 --comment="$CM;expect=gpus-free-read" --job-name=dsw1-gfree bash -c \
  'h=$(hostname -s); nvidia-smi --query-gpu=index,memory.used,clocks.mem --format=csv,noheader,nounits | sed "s/^/GPUMEM $h /"; nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed "s/^/GPUAPP $h /"' > "$1" 2>&1 < /dev/null; }
gpufree() { local k f ng nb na; for k in $(seq 1 30); do f=$RD/gpufree-$1-$k.txt; gpuread "$f"
    [ -n "${DSW1_DRY:-}" ] && return 0
    ng=$(grep -c '^GPUMEM ' "$f"); nb=$(grep '^GPUMEM ' "$f" | tr -d ',' | awk '$4 + 0 > 4096' | grep -c .); na=$(grep -c '^GPUAPP ' "$f")
    log "GPUFREE $1 try $k gpus=$ng over_4096MiB=$nb procs=$na hbm_clock=$(grep '^GPUMEM ' "$f" | tr -d ',' | awk '{print $5}' | sort -u | tr '\n' ' ')"
    [ "$ng" = 16 ] && [ "$nb" = 0 ] && [ "$na" = 0 ] && return 0; sleep 20; done; return 1; }
alive() { [ -n "$1" ] && kill -0 "$1" 2>/dev/null && echo 1 || echo 0; }
rmc() { run "${SR[@]}" -N4 -w "$DN" -t 2 --comment="$CM;expect=hbm-clock-reset" --job-name=dsw1-rmc bash -c \
  'echo "RMC $(hostname -s) $(sudo -n nvidia-smi -rmc > /dev/null 2>&1 && echo ok || echo fail)"' > "$RD/rmc.txt" 2>&1 < /dev/null
  log "HBM clock reset: $(tr '\n' ' ' < "$RD/rmc.txt")"; }
log "start job=$JOB claim=$CLAIM partition=$PART nodes=$DN arms='$ARMS' cutoff=$(date -u -d "@$CUT" +%FT%TZ) head=$(hostname -s) python=$(python3 -V 2>&1)"
[ "$(hostname -s)" = "${HS[0]}" ] || [ -n "${DSW1_DRY:-}" ] || log "WARN: driver host $(hostname -s) is not node 0 ${HS[0]} (client URL still node 0)"
run "${SR[@]}" -N4 -w "$DN" -t 2 --comment="$CM;expect=host-cache-dir+hbm-clock-lock" --job-name=dsw1-prep bash -c \
  'h=$(hostname -s); sudo -n nvidia-smi -lmc 4752,4752 > /dev/null 2>&1 && l=ok || l=fail
   echo "LMC $h $l mem_clocks=$(nvidia-smi --query-gpu=clocks.mem --format=csv,noheader,nounits | sort -u | tr "\n" " ")"
   mkdir -p /tmp/aria-h1861-cache && echo "PREP $h ok"' > "$RD/prep.txt" 2>&1 < /dev/null   # host side of the cache mount; HA-ES Hecate host_setup clock lock
log "PREP $(grep -c '^PREP .* ok$' "$RD/prep.txt")/4 $(grep '^LMC ' "$RD/prep.txt" | tr '\n' ' ')"
[ -n "${DSW1_DRY:-}" ] || [ "$(grep -c '^PREP .* ok$' "$RD/prep.txt")" = 4 ] || { log "NOTHING STARTED: cache dir prep ok on $(grep -c '^PREP .* ok$' "$RD/prep.txt") of 4"; rmc; echo prep > "$RD/DRIVE_DONE"; exit 4; }
for ARM in $ARMS; do
  [ -s "$AS/$ARM.env" ] || { log "arm $ARM: no env file in $AS, skipped"; continue; }
  left=$(( CUT - $(date -u +%s) ))
  [ "$left" -ge $(( ARMMIN * 60 )) ] || { log "ARM $ARM NOT STARTED: $(( left / 60 )) min to cutoff < $ARMMIN"; break; }
  gpufree "pre-$ARM" || { log "ARM $ARM NOT STARTED: GPUs not free"; break; }
  AD=$RD/$ARM; mkdir -p "$AD/arm" "$AD/client"
  run "${SR[@]}" -N4 -w "$DN" -t $(( left / 60 )) --comment="$CM;expect=$ARM-decode-step-96-112" --container-image="$IMG" \
    --no-container-mount-home --container-workdir=/tmp --container-mounts="$MNT" --job-name="dsw1-$ARM" \
    bash "$PK/bin/node.sh" "$AS" "$ARM" "$AD/arm" > "$AD/srun.log" 2>&1 < /dev/null &
  SP=$!; t0=$(date -u +%s); ok=0
  [ -n "${DSW1_DRY:-}" ] && { wait "$SP"; printf 'boot_s\t0\turl=http://%s:30000\n' "${HS[0]}" > "$AD/arm/READY"; }
  while [ $(( $(date -u +%s) - t0 )) -lt "$BOOTW" ] && [ "$(date -u +%s)" -lt "$CUT" ]; do
    [ -f "$AD/arm/READY" ] && { ok=1; log "$ARM READY $(tr '\t' ' ' < "$AD/arm/READY")"; break; }
    [ -f "$AD/arm/BOOTFAIL" ] && { log "$ARM BOOTFAIL $(cat "$AD/arm/BOOTFAIL")"; break; }
    [ "$(alive "$SP")" = 1 ] || { log "$ARM server step ended before READY"; break; }
    sleep 10
  done
  if [ "$ok" = 1 ]; then
    url=$(grep -o 'url=[^ ]*' "$AD/arm/READY" | cut -d= -f2)
    python3 -I -B "$PK/bin/client.py" "$url" "$AD/client" "$PK/render/lens-R116.txt" --deadline $(( CUT - 60 )) \
      ${DSW1_DRY:+--dry} ${DSW1_POINTS:+--points $DSW1_POINTS} > "$AD/client/client.out" 2>&1 < /dev/null
    log "$ARM client rc=$? $(tail -c 300 "$AD/client/client.out" | tr '\n' ' ')"
  fi
  touch "$AD/arm/DONE"
  for i in $(seq 1 24); do [ "$(alive "$SP")" = 1 ] || break; sleep 5; done
  [ "$(alive "$SP")" = 1 ] && { log "$ARM server step up 120 s after DONE: TERM its srun pid $SP"; kill -TERM "$SP"; sleep 20; }
  log "$ARM stopped (srun alive=$(alive "$SP")) oom=$(cat "$AD"/arm/server-*.log 2>/dev/null | grep -c -E 'OutOfMemoryError|CUDA out of memory')"
done
rmc
python3 -I -B "$PK/bin/reduce.py" "$RD" > "$RD/reduce.out" 2>&1; log "reduce rc=$?"
log "DRIVE_DONE"; echo done > "$RD/DRIVE_DONE"
