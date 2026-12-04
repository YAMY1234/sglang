#!/usr/bin/env bash
# Stacking stage on workload A: the FP8-sweep winners combined (online FP8 [O3b], MTP [F7/F7b], FlashInfer
# decode attention [F5], bf16 SSM state + FlashInfer GDN prefill [F1], shortest-prefill-first [F6]), plus the
# stage accuracy check on the reference and the final candidates. Runs are independent one-GPU jobs (the
# serving target is one H100); running them side by side only shortens the wall clock.
# --micro adds the server-level prefill/decode sweeps. Run from wt/:  MAXPAR=7 bash queue_stack.sh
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

F8="$E5B --quantization fp8"
F8A="$E5A --quantization fp8"
MTP3="--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4"
MTP6="--speculative-algorithm NEXTN --speculative-num-steps 6 --speculative-eagle-topk 1 --speculative-num-draft-tokens 7"
FIDEC="--decode-attention-backend flashinfer"
SSMBF="--mamba-ssm-dtype bfloat16 --linear-attn-prefill-backend flashinfer"
SPF="--schedule-policy shortest-prefill-first"
# S0: stage accuracy reference: the starting config (E5b, bf16 weights), accuracy only (no sweep)
launch s0-e5b-acc --image skipins --server-args "$E5B" --env "$SKIPLOCK" --levels "" --accuracy
# S1: FP8 + MTP 3/4 (F7) + FlashInfer decode attention (F5). E5a: the skip-insert port predates spec decode
launch s1-fp8-mtp3-fidec --image main --server-args "$F8A $MTP3 $FIDEC" --env "$SKIPLOCK" --micro
# S2: S1 + bf16 SSM state with FlashInfer GDN prefill (F1): MTP halves the state slots, bf16 state doubles them
launch s2-fp8-mtp3-fidec-ssmbf16 --image main --server-args "$F8A $MTP3 $FIDEC $SSMBF" --env "$SKIPLOCK" --micro --accuracy
# S3: S2 + shortest-prefill-first (F6: TTFT tail)
launch s3-s2-spf --image main --server-args "$F8A $MTP3 $FIDEC $SSMBF $SPF" --env "$SKIPLOCK"
# S4: S2 with MTP 6/7 (F7b: longer acceptance, better at c<=4)
launch s4-s2-mtp6 --image main --server-args "$F8A $MTP6 $FIDEC $SSMBF" --env "$SKIPLOCK" --micro
# S5: the best stack without speculative decoding, on E5b (skip-insert keeps the hit rate up); stage accuracy too
launch s5-fp8-fidec-ssmbf16 --image skipins --server-args "$F8 $FIDEC $SSMBF" --env "$SKIPLOCK" --micro --accuracy
# S6: S2 on the official FP8 checkpoint (O3: 1.7 GB smaller weights -> more KV) instead of online FP8
launch s6-s2-fp8ckpt --image main --model "$FP8" --server-args "$E5A $MTP3 $FIDEC $SSMBF" --env "$SKIPLOCK" --micro --accuracy
wait
echo "=== stack queue done"
