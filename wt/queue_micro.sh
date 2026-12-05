#!/usr/bin/env bash
# Run a batch of micro-benchmark cells on Modal H100s in parallel.  Usage (from wt/):
#   bash queue_micro.sh exp/<batch>.tsv [max_parallel]
# Each non-comment line of the TSV: label <TAB> image <TAB> server args <TAB> env (comma list) <TAB> micro parts <TAB> accuracy (0/1)
set -u
SPEC=${1:?spec tsv}; P=${2:-6}
export PATH=$HOME/.local/bin:$PATH MODAL_PROFILE=ac-worktrials MODAL_ENVIRONMENT=worktrial-yangmin WT_NAME=wt-yangmin
LOGS=${LOGS:-/tmp/wt-queue-logs}; mkdir -p "$LOGS"
run() { local label=$1 image=$2 args=$3 env=$4 parts=$5 acc=$6
  local flag=(); [ "$acc" = 1 ] && flag=(--accuracy)
  echo "=== $(date +%H:%M:%S) start $label"
  modal run modal_bench.py::bench --label "$label" --image "$image" --server-args "$args" --env "$env" \
    --levels "" --no-correctness --no-probe --micro-parts "$parts" ${flag[@]+"${flag[@]}"} >"$LOGS/$label.log" 2>&1
  echo "=== $(date +%H:%M:%S) end $label (exit $?)"; grep -E "\[micro\]|\[acc|ERROR|rror:" "$LOGS/$label.log" | tail -25
}
while IFS=$'\t' read -r label image args env parts acc; do
  case "$label" in ''|\#*) continue ;; esac
  while [ "$(jobs -rp | wc -l)" -ge "$P" ]; do sleep 10; done
  run "$label" "$image" "$args" "$env" "$parts" "$acc" &
  sleep 5
done < "$SPEC"
wait
