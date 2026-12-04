#!/usr/bin/env bash
# E5 follow-ups, one H100 at a time (each `modal run` exits before the next starts).
# Run from wt/:  bash queue_e5.sh
set -u
export PATH=$HOME/.local/bin:$PATH MODAL_PROFILE=ac-worktrials MODAL_ENVIRONMENT=worktrial-yangmin WT_NAME=wt-yangmin
E3="--hybrid-cache-checkpoints-level 3 --mem-fraction-static 0.90"
LAZY="--mamba-radix-cache-strategy extra_buffer_lazy"
SKIPLOCK="SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1"
PROFILE=(--levels "" --no-correctness --no-probe --prefill-profile)

run() {  # label, then modal args
  local label=$1; shift
  echo "=== $(date +%H:%M:%S) start $label"
  modal run modal_bench.py::bench --label "$label" "$@" 2>&1 | grep -E "^\[|ERROR|Error|rror:" | tail -12
  echo "=== $(date +%H:%M:%S) end $label"
}

# 1. ported skip-decode-insert on top of the best main config (E5a)
run e5b-l3-mem090-lazy-skiplock-skipins --image skipins --server-args "$E3 $LAZY --radix-cache-skip-decode-insert" --env "$SKIPLOCK"
# 2-3. where time goes: cold/warm prefill + bs=1 decode, best config vs E3 (non-lazy decode)
run prof-e5a-l3-mem090-lazy-skiplock --server-args "$E3 $LAZY" --env "$SKIPLOCK" "${PROFILE[@]}"
run prof-e3-l3-mem090 --server-args "$E3" "${PROFILE[@]}"
# 4-5. attribute E5a: each switch alone
run e5a1-l3-mem090-lazy --server-args "$E3 $LAZY"
run e5a2-l3-mem090-skiplock --server-args "$E3" --env "$SKIPLOCK"
echo "=== queue done"
