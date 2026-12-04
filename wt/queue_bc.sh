#!/usr/bin/env bash
# Workload variants B (fixed-boundary prefixes) and C (multi-turn agentic), after queue_e5d.sh.
# See notes/workload_realism.md §8.2. Run from wt/:  bash queue_bc.sh <queue_e5d output file>
set -u
export PATH=$HOME/.local/bin:$PATH MODAL_PROFILE=ac-worktrials MODAL_ENVIRONMENT=worktrial-yangmin WT_NAME=wt-yangmin
until grep -q "^=== queue done" "$1" 2>/dev/null; do sleep 60; done  # one H100 at a time
WB=/results/workloads/wB_fixedprefix_n256_k6_s0.json
WC=/results/workloads/wC_agentic_s32_s0.json
BASE="--mem-fraction-static 0.90 --mamba-radix-cache-strategy extra_buffer_lazy"   # E5a without level 3
L3="--hybrid-cache-checkpoints-level 3 $BASE"                                      # E5a
SK="SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1"
run() {
  local label=$1; shift
  echo "=== $(date +%H:%M:%S) start $label"
  modal run modal_bench.py::bench --label "$label" "$@" 2>&1 | grep -E "^\[|ERROR|Error|rror:" | tail -12
  echo "=== $(date +%H:%M:%S) end $label"
}
run c-e5b-live --image skipins --workload $WC --server-args "$L3 --radix-cache-skip-decode-insert" --env "$SK"
run c-e5a-live --workload $WC --server-args "$L3" --env "$SK"
run c-e5a-l2 --workload $WC --server-args "$BASE" --env "$SK"
run b-e5b --image skipins --workload $WB --server-args "$L3 --radix-cache-skip-decode-insert" --env "$SK"
run b-e5a-l2 --workload $WB --server-args "$BASE" --env "$SK"
echo "=== queue done"
