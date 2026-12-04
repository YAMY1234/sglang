#!/usr/bin/env bash
# Re-run E5a on a pinned H100 (its first run landed on an H200), after queue_e5.sh has finished.
# Run from wt/:  bash queue_e5c.sh <queue_e5 output file>
set -u
export PATH=$HOME/.local/bin:$PATH MODAL_PROFILE=ac-worktrials MODAL_ENVIRONMENT=worktrial-yangmin WT_NAME=wt-yangmin
until grep -q "=== queue done" "$1" 2>/dev/null; do sleep 60; done  # one H100 at a time
E3="--hybrid-cache-checkpoints-level 3 --mem-fraction-static 0.90"
LAZY="--mamba-radix-cache-strategy extra_buffer_lazy"
echo "=== $(date +%H:%M:%S) start e5a-l3-mem090-skiplock-lazy (H100!)"
modal run modal_bench.py::bench --label e5a-l3-mem090-skiplock-lazy --server-args "$E3 $LAZY" \
  --env "SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1" 2>&1 | grep -E "^\[|ERROR|Error|rror:" | tail -12
echo "=== $(date +%H:%M:%S) end; queue done"
