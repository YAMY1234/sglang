#!/usr/bin/env bash
# Second single-change sweep on workload A, on the online-FP8 base (O3b = E5b + --quantization fp8), where the
# optimizations will be stacked: main/branch knobs not yet tested, plus O1b and MTP re-measured on FP8.
# (the serving target is one H100), so running them side by side costs the same per run and only
# shortens the wall clock. Each run starts from E5b and changes one thing, so each delta is attributable.
# --micro adds the server-level prefill/decode sweeps. Run from wt/:  MAXPAR=8 bash queue_fp8.sh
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
# F1: O1b on FP8: bf16 SSM state (2x state slots) with GDN prefill on FlashInfer; on bf16 weights the KV pool hid it
launch f1-fp8-ssmbf16-fi --image skipins --server-args "$F8 --mamba-ssm-dtype bfloat16 --linear-attn-prefill-backend flashinfer" --env "$SKIPLOCK" --micro
# F2: mixed chunks: decode steps ride along with prefill chunks instead of waiting behind them (the c=16 TPOT gap)
launch f2-fp8-mixedchunk --image skipins --server-args "$F8 --enable-mixed-chunk" --env "$SKIPLOCK"
# F3: torch.compile for the decode graphs (bs <= 32)
launch f3-fp8-compile --image skipins --server-args "$F8 --enable-torch-compile" --env "$SKIPLOCK" --micro
# F4: GDN decode kernel on FlashInfer instead of Triton
launch f4-fp8-gdndecode-fi --image skipins --server-args "$F8 --linear-attn-decode-backend flashinfer" --env "$SKIPLOCK" --micro
# F5: full-attention decode on FlashInfer instead of FA3 (16 layers, up to 40k context)
launch f5-fp8-decattn-fi --image skipins --server-args "$F8 --decode-attention-backend flashinfer" --env "$SKIPLOCK" --micro
# F6: shortest-prefill-first (O6b) on FP8
launch f6-fp8-spf --image skipins --server-args "$F8 --schedule-policy shortest-prefill-first" --env "$SKIPLOCK"
# F7 / F7b: MTP on FP8 (E5a: the skip-insert port predates spec decode); 3 steps / 4 drafts (O7) and the InferenceX 6 / 7
launch f7-fp8-mtp3 --image main --server-args "$F8A $MTP3" --env "$SKIPLOCK" --micro
launch f7b-fp8-mtp6 --image main --server-args "$F8A $MTP6" --env "$SKIPLOCK" --micro
wait
echo "=== fp8 queue done"
