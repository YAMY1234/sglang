#!/usr/bin/env bash
# Kernel profiles (the first try got 403 from the admin-only profiler endpoints), after queue_e5c.sh.
# Run from wt/:  bash queue_e5d.sh <queue_e5c output file>
set -u
export PATH=$HOME/.local/bin:$PATH MODAL_PROFILE=ac-worktrials MODAL_ENVIRONMENT=worktrial-yangmin WT_NAME=wt-yangmin
until grep -q "end; queue done" "$1" 2>/dev/null; do sleep 60; done  # one H100 at a time
E3="--hybrid-cache-checkpoints-level 3 --mem-fraction-static 0.90"
LAZY="--mamba-radix-cache-strategy extra_buffer_lazy"
PROFILE=(--levels "" --no-correctness --no-probe --prefill-profile)
run() {
  local label=$1; shift
  echo "=== $(date +%H:%M:%S) start $label"
  modal run modal_bench.py::bench --label "$label" "$@" 2>&1 | grep -E "^\[|ERROR|Error|rror:" | tail -12
  echo "=== $(date +%H:%M:%S) end $label"
}
run prof-e3-l3-mem090 --server-args "$E3" "${PROFILE[@]}"
run prof-e5a-l3-mem090-lazy-skiplock --server-args "$E3 $LAZY" --env "SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1" "${PROFILE[@]}"
echo "=== queue done"
