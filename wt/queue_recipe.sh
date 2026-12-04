#!/usr/bin/env bash
# Runs taken from the InferenceX low-latency recipe (PR #5233, override_2p_pp2_1d_tp8_c1b1), on E5b + one change.
# (the serving target is one H100), so running them side by side costs the same per run and only
# shortens the wall clock. Each run starts from E5b and changes one thing, so each delta is attributable.
# --micro adds the server-level prefill/decode sweeps. Run from wt/:  MAXPAR=8 bash queue_recipe.sh
set -u
export PATH=$HOME/.local/bin:$PATH MODAL_PROFILE=ac-worktrials MODAL_ENVIRONMENT=worktrial-yangmin WT_NAME=wt-yangmin
MAXPAR=${MAXPAR:-4}
LOGS=${LOGS:-/tmp/wt-queue-logs}; mkdir -p "$LOGS"
E5B="--hybrid-cache-checkpoints-level 3 --mem-fraction-static 0.90 --mamba-radix-cache-strategy extra_buffer_lazy --radix-cache-skip-decode-insert"
E5A="--hybrid-cache-checkpoints-level 3 --mem-fraction-static 0.90 --mamba-radix-cache-strategy extra_buffer_lazy"
SKIPLOCK="SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1"
FP8=/models/Qwen/Qwen3.8-27B-FP8

running() { pgrep -f "modal run modal_bench.py::bench" | wc -l | tr -d ' '; }
launch() {  # label, then modal args; returns at once, the run goes on in the background
  local label=$1; shift
  case " ${SKIP:-} " in *" $label "*) echo "=== skip $label (SKIP)"; return;; esac
  if [ ! -f "../results/raw/$label.json" ] && modal volume ls wt-yangmin-results runs 2>/dev/null | grep -q "$label.json"; then
    # a run whose local client died but whose container finished: take its result from the volume
    modal volume get --force wt-yangmin-results "runs/$label.json" "../results/raw/$label.json" >/dev/null 2>&1
  fi
  if [ -f "../results/raw/$label.json" ] && ! grep -q '"error"' "../results/raw/$label.json"; then
    echo "=== skip $label (done)"; return
  fi
  if pgrep -f -- "--label $label " >/dev/null; then echo "=== skip $label (already running)"; return; fi
  while [ "$(running)" -ge "$MAXPAR" ]; do sleep 15; done
  echo "=== $(date +%H:%M:%S) start $label"
  ( modal run modal_bench.py::bench --label "$label" "$@" >"$LOGS/$label.log" 2>&1
    echo "=== $(date +%H:%M:%S) end $label (exit $?)"; grep -E "^\[bench\]|ERROR|rror:" "$LOGS/$label.log" | tail -5 ) &
  sleep 20  # let the CLI start before the next count
}

# O4h: prefill chunk 32768 with the breakable prefill graph captured up to 32768 (the recipe's prefill worker).
# (O4 already had its graph auto-raised to 16384, so 16k chunks ran in the graph; this extends the curve 8k/16k/32k.)
launch o4h-e5b-chunk32k --image skipins --server-args "$E5B --chunked-prefill-size 32768 --max-prefill-tokens 32768 --cuda-graph-max-bs-prefill 32768" --env "$SKIPLOCK" --micro
# O6b: shortest-prefill-first scheduling, against O0 (fcfs) and O6 (lpm)
launch o6b-e5b-spf --image skipins --server-args "$E5B --schedule-policy shortest-prefill-first" --env "$SKIPLOCK"
# O10: no decode-time state tracking (with skip-decode-insert those states never reach the radix tree) and at most
# 3 cached states per radix path, as in the recipe; may free state slots that the admission check counts
launch o10-e5b-nodecodetrack --image skipins --server-args "$E5B --disable-mamba-decode-tracking --mamba-max-states-per-path 3" --env "$SKIPLOCK" --micro
wait
echo "=== recipe queue done"
