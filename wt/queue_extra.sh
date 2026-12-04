#!/usr/bin/env bash
# Follow-up runs found by the first parallel sweep and the kernel microbenchmarks (same launch rules as queue_par.sh).
# (the serving target is one H100), so running them side by side costs the same per run and only
# shortens the wall clock. Each run starts from E5b and changes one thing, so each delta is attributable.
# --micro adds the server-level prefill/decode sweeps. Run from wt/:  MAXPAR=4 [SKIP="label ..."] bash queue_par.sh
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

# O1b: bf16 SSM state, but GDN prefill on FlashInfer (SGLang picks Triton for bf16 state; FlashInfer is 2.5x faster on H100)
launch o1b-e5b-ssmbf16-fiprefill --image skipins --server-args "$E5B --mamba-ssm-dtype bfloat16 --linear-attn-prefill-backend flashinfer" --env "$SKIPLOCK" --micro
# O2b/O2c: O2 ran out of memory at start-up (the int8 checkpoint pool, 2x the state slots, sits outside --mem-fraction-static):
# cap the int8 pool at 64 slots, or leave it at the default and give the static pools less
launch o2b-e5b-int8ckpt64 --image skipins --server-args "$E5B --enable-int8-mamba-checkpoint --int8-mamba-ckpt-size 64" --env "$SKIPLOCK"
launch o2c-e5b-int8ckpt-mem086 --image skipins --server-args "$E5B --enable-int8-mamba-checkpoint --mem-fraction-static 0.86" --env "$SKIPLOCK"
# O7b: MTP with ReplaySSM (per-request draft states replayed from a ring instead of kept, ~604 MB less per running request)
launch o7b-e5a-mtp-replayssm --image main --server-args "$E5A --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --enable-linear-replayssm-spec" --env "$SKIPLOCK" --micro
wait
echo "=== extra queue done"
