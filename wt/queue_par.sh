#!/usr/bin/env bash
# Optimization sweep on workload A, several H100s at once: every run is its own 1-GPU Modal container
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

# O0: E5b again with the micro sweeps: the reference for everything below
launch o0-e5b-micro --image skipins --server-args "$E5B" --env "$SKIPLOCK" --micro
# O1: half-size SSM state (fp32 -> bf16): ~2x Mamba slots at the same memory, half the state traffic in decode
launch o1-e5b-ssmbf16 --image skipins --server-args "$E5B --mamba-ssm-dtype bfloat16" --env "$SKIPLOCK" --micro
# O2: radix-cached states stored as int8 in their own pool (~2x cached-prefix capacity)
launch o2-e5b-int8ckpt --image skipins --server-args "$E5B --enable-int8-mamba-checkpoint" --env "$SKIPLOCK"
# O4: bigger prefill chunks (8192 -> 16384, as in the InferenceX recipe)
launch o4-e5b-chunk16k --image skipins --server-args "$E5B --chunked-prefill-size 16384 --max-prefill-tokens 16384" --env "$SKIPLOCK" --micro
# O3b: online FP8 (per-tensor W8A8 quantized at load from the bf16 checkpoint); needs no download
launch o3b-e5b-fp8online --image skipins --server-args "$E5B --quantization fp8" --env "$SKIPLOCK" --micro
# O5: FP8 KV cache (16 full-attention layers)
launch o5-e5b-kvfp8 --image skipins --server-args "$E5B --kv-cache-dtype fp8_e4m3" --env "$SKIPLOCK"
# O6: longest-prefix-match scheduling (in-batch prefix dedupe)
launch o6-e5b-lpm --image skipins --server-args "$E5B --schedule-policy lpm" --env "$SKIPLOCK"
# O8: fused q/k-norm + RoPE kernel (the qwen38-fn-rubin fusion, on main as a flag)
launch o8-e5b-qknormrope --image skipins --server-args "$E5B --enable-fused-qk-norm-rope" --env "$SKIPLOCK"
# O9: GDN prefill inside the breakable prefill CUDA graph (main env flag)
launch o9-e5b-gdngraph --image skipins --server-args "$E5B" --env "$SKIPLOCK,SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND=1"
# O7: MTP speculative decoding (the checkpoint ships one MTP layer); on E5a, since the skip-insert port predates spec decode
launch o7-e5a-mtp --image main --server-args "$E5A --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4" --env "$SKIPLOCK" --micro
# O3: official block-FP8 checkpoint (W8A8, 128x128 blocks), once its download (unauthenticated HF, slow) is done
while pgrep -f "download.py --repo Qwen/Qwen3.8-27B-FP8" >/dev/null; do sleep 30; done
launch o3-e5b-fp8 --image skipins --server-args "$E5B" --env "$SKIPLOCK" --model "$FP8" --micro
wait
echo "=== queue done"
