#!/bin/bash
# dsw1h node script (Hecate port of dsw1), one per node inside the a42079a8 container (srun -N4 --ntasks-per-node=1, started by drive.sh).
# Decode ONLY (dgrace2 node-oomr.sh pattern): HA-ES decode env + args (ARMS/<ARM>.env, ARMS/decode.args; ARMS = arms/batch-<part>) on sglang.launch_server
# behind HA-ES's ARIA_WORKER_LAUNCHER; requests carry bootstrap_host 2.2.2.2 = fake KV transfer (no prefill).
# Node 0 writes ARMDIR/ADDR, then READY (url) or BOOTFAIL; every node serves until ARMDIR/DONE or its server dies.
# usage: node.sh ARMS ARM ARMDIR        (ARMS = <pack>/arms/batch-xdr|batch-spx; DSW1_DRY=1: print the launch line instead of starting it)
set -u
AS=$1 ARM=$2 AD=$3
NODE=${SLURM_NODEID:-0} H=$(hostname -s) PORT=30000 DPORT=5762 BOOTCAP=${DSW1_BOOTCAP:-1800}
mkdir -p "$AD"
log() { echo "[$(date -u +%FT%TZ) $H $ARM] $*" >> "$AD/node-$H.log"; }
ENVF=$AS/$ARM.env ARGF=$AS/decode.args
[ -s "$ENVF" ] && [ -s "$ARGF" ] || { log "missing $ENVF or $ARGF"; [ "$NODE" = 0 ] && echo missing-arm-files > "$AD/BOOTFAIL"; exit 6; }
if [ "$NODE" = 0 ]; then
  echo "${DSW1_IP:-$(python3 -I -c 'import socket; print(socket.gethostbyname(socket.gethostname()))')}:$DPORT" > "$AD/ADDR"
else
  for _ in $(seq 1 240); do [ -s "$AD/ADDR" ] && break; sleep 5; done
fi
ADDR=$(cat "$AD/ADDR" 2>/dev/null)
case "${ADDR%:*}" in ""|127.*|localhost) log "REFUSED dist-init-addr '$ADDR'"; exit 8;; esac
(
  set -a; source "$ENVF"; set +a
  export CUDA_VISIBLE_DEVICES=0,1,2,3 TZ=UTC   # srun --overlap resets CUDA_VISIBLE_DEVICES; UTC log stamps for the reducer
  mkdir -p /tmp/aria-h1861-cache 2>/dev/null
  eval "set -- $(cat "$ARGF")"
  LA=($ARIA_WORKER_LAUNCHER)   # 'python3 -B /aria-launch/aria_worker_launch.py --' (HA-ES decode env)
  CMD=("${LA[@]}" python3 -m sglang.launch_server --model-path /model --host 0.0.0.0 --port "$PORT"
       --dist-init-addr "$ADDR" --nnodes 4 --node-rank "$NODE" "$@")
  printf '%q ' "${CMD[@]}" > "$AD/cmd-$H.txt"; echo >> "$AD/cmd-$H.txt"
  env | sort | sha256sum | cut -c1-16 > "$AD/envsha-$H.txt"
  [ -n "${DSW1_DRY:-}" ] && { echo "DRY node=$NODE argc=${#CMD[@]}"; exit 0; }
  exec setsid "${CMD[@]}"
) > "$AD/server-$H.log" 2>&1 < /dev/null &
SPID=$!; echo "$SPID" > "$AD/spid-$H"
[ -n "${DSW1_DRY:-}" ] && { wait "$SPID"; cat "$AD/server-$H.log"; exit 0; }
stop_server() { kill -TERM -- "-$SPID" 2>/dev/null; for _ in $(seq 1 60); do kill -0 "$SPID" 2>/dev/null || break; sleep 1; done; kill -KILL -- "-$SPID" 2>/dev/null; }
trap 'stop_server; exit 1' TERM INT
log "server pid=$SPID addr=$ADDR env=$ENVF"
if [ "$NODE" = 0 ]; then
  t0=$(date -u +%s); ok=0
  while [ $(( $(date -u +%s) - t0 )) -lt "$BOOTCAP" ]; do
    curl -sf -m 5 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1 && { ok=1; break; }
    kill -0 "$SPID" 2>/dev/null || break; [ -f "$AD/DONE" ] && break; sleep 8
  done
  if [ "$ok" = 1 ]; then printf 'boot_s\t%s\turl=http://%s:%s\n' $(( $(date -u +%s) - t0 )) "${ADDR%:*}" "$PORT" > "$AD/READY"
  else echo "boot failed after $(( $(date -u +%s) - t0 )) s (server alive: $(kill -0 "$SPID" 2>/dev/null && echo yes || echo no))" > "$AD/BOOTFAIL"; fi
fi
while [ ! -f "$AD/DONE" ] && [ ! -f "$AD/BOOTFAIL" ] && kill -0 "$SPID" 2>/dev/null; do sleep 5; done
log "stopping (done=$([ -f "$AD/DONE" ] && echo 1 || echo 0) bootfail=$([ -f "$AD/BOOTFAIL" ] && echo 1 || echo 0) alive=$(kill -0 "$SPID" 2>/dev/null && echo 1 || echo 0))"
stop_server; echo 0 > "$AD/EXIT-$H"
