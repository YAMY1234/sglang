#!/usr/bin/env bash
# Optimization sweep on workload A (static PDF shape), one H100 at a time.
# Every run starts from E5b (level-3 checkpoints, mem 0.90, lazy extra buffer, skip-decode-insert port)
# and changes one thing, so each delta is attributable. --micro adds the server-level prefill/decode sweeps.
# Run from wt/:  bash queue_opt.sh
set -u
export PATH=$HOME/.local/bin:$PATH MODAL_PROFILE=ac-worktrials MODAL_ENVIRONMENT=worktrial-yangmin WT_NAME=wt-yangmin
E5B="--hybrid-cache-checkpoints-level 3 --mem-fraction-static 0.90 --mamba-radix-cache-strategy extra_buffer_lazy --radix-cache-skip-decode-insert"
E5A="--hybrid-cache-checkpoints-level 3 --mem-fraction-static 0.90 --mamba-radix-cache-strategy extra_buffer_lazy"
SKIPLOCK="SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1"
FP8=/models/Qwen/Qwen3.8-27B-FP8

run() {  # label, then modal args
  local label=$1; shift
  if [ -f "../results/raw/$label.json" ] && ! grep -q '"error"' "../results/raw/$label.json"; then
    echo "=== skip $label (done)"; return
  fi
  echo "=== $(date +%H:%M:%S) start $label"
  modal run modal_bench.py::bench --label "$label" "$@" 2>&1 | grep -E "^\[|ERROR|Error|rror:" | tail -60
  echo "=== $(date +%H:%M:%S) end $label"
}

# O0: E5b again with the micro sweeps: the reference curves for everything below
run o0-e5b-micro --image skipins --server-args "$E5B" --env "$SKIPLOCK" --micro
# O1: half-size SSM state (fp32 -> bf16): ~2x Mamba slots at the same memory, half the state traffic in decode
run o1-e5b-ssmbf16 --image skipins --server-args "$E5B --mamba-ssm-dtype bfloat16" --env "$SKIPLOCK" --micro
# O2: radix-cached states stored as int8 in their own pool (~2x cached-prefix capacity)
run o2-e5b-int8ckpt --image skipins --server-args "$E5B --enable-int8-mamba-checkpoint" --env "$SKIPLOCK"
while pgrep -f "download.py --repo Qwen/Qwen3.8-27B-FP8" >/dev/null; do sleep 30; done  # checkpoint still downloading
# O3: official block-FP8 checkpoint (W8A8, 128x128 blocks): faster GEMMs, ~20 GB freed for KV and states
run o3-e5b-fp8 --image skipins --server-args "$E5B" --env "$SKIPLOCK" --model "$FP8" --micro
# O4: bigger prefill chunks (8192 -> 16384, as in the InferenceX recipe)
run o4-e5b-chunk16k --image skipins --server-args "$E5B --chunked-prefill-size 16384 --max-prefill-tokens 16384" --env "$SKIPLOCK" --micro
# O5: FP8 KV cache (16 full-attention layers)
run o5-e5b-kvfp8 --image skipins --server-args "$E5B --kv-cache-dtype fp8_e4m3" --env "$SKIPLOCK"
# O6: longest-prefix-match scheduling (in-batch prefix dedupe)
run o6-e5b-lpm --image skipins --server-args "$E5B --schedule-policy lpm" --env "$SKIPLOCK"
# O7: MTP speculative decoding (the checkpoint ships one MTP layer); on E5a, since the skip-insert port predates spec decode
run o7-e5a-mtp --image main --server-args "$E5A --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4" --env "$SKIPLOCK" --micro
# O8: fused q/k-norm + RoPE kernel (the qwen38-fn-rubin fusion, on main as a flag)
run o8-e5b-qknormrope --image skipins --server-args "$E5B --enable-fused-qk-norm-rope" --env "$SKIPLOCK"
# O9: GDN prefill inside the breakable prefill CUDA graph (main env flag)
run o9-e5b-gdngraph --image skipins --server-args "$E5B" --env "$SKIPLOCK,SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND=1"
echo "=== queue done"
