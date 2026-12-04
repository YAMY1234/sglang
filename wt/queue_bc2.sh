#!/usr/bin/env bash
# After queue_bc.sh: C replayed AgentX-style (stub history) and C with HiCache (host-memory tier).
# Run from wt/:  bash queue_bc2.sh <queue_bc output file>
set -u
export PATH=$HOME/.local/bin:$PATH MODAL_PROFILE=ac-worktrials MODAL_ENVIRONMENT=worktrial-yangmin WT_NAME=wt-yangmin
until grep -q "^=== queue done" "$1" 2>/dev/null; do sleep 60; done  # one H100 at a time
WC=/results/workloads/wC_agentic_s32_s0.json
L3="--hybrid-cache-checkpoints-level 3 --mem-fraction-static 0.90 --mamba-radix-cache-strategy extra_buffer_lazy"
SK="SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1"
HIC="--enable-hierarchical-cache --hicache-size 40 --hicache-write-policy write_back --hicache-io-backend kernel --hicache-mem-layout page_first"
run() {
  local label=$1; shift
  echo "=== $(date +%H:%M:%S) start $label"
  modal run modal_bench.py::bench --label "$label" "$@" 2>&1 | grep -E "^\[|ERROR|Error|rror:" | tail -12
  echo "=== $(date +%H:%M:%S) end $label"
}
run c-e5a-stub --workload $WC --feed stub --server-args "$L3" --env "$SK"
run c-e5a-hicache --image main-bigmem --workload $WC --server-args "$L3 $HIC" --env "$SK"
echo "=== queue done"
