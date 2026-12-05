#!/usr/bin/env bash
# Residency check of the memory-split calculation: S4 as it is vs the computed setting (FP8 KV, level 2 =
# one checkpoint per path, 32 running, 160 state slots, mem-fraction 0.94). Each server runs the residency
# curve with the generated output fed back (K = 16, 32, 48; a real agent loop), then a K = 16 probe
# without feedback (the trace replay's semantics). A third server adds HiCache (host-memory tier, write-back,
# as in the InferenceX Qwen3.5 recipe) to the computed setting; it needs the 128 GiB container.
# Run from wt/:  bash queue_check.sh
set -u
export PATH=$HOME/.local/bin:$PATH MODAL_PROFILE=ac-worktrials MODAL_ENVIRONMENT=worktrial-yangmin WT_NAME=wt-yangmin
LOGS=${LOGS:-/tmp/wt-queue-logs}; mkdir -p "$LOGS"
BASE="--mamba-radix-cache-strategy extra_buffer_lazy --quantization fp8 --decode-attention-backend flashinfer --mamba-ssm-dtype bfloat16 --linear-attn-prefill-backend flashinfer"
MTP6="--speculative-algorithm NEXTN --speculative-num-steps 6 --speculative-eagle-topk 1 --speculative-num-draft-tokens 7"
S4="--hybrid-cache-checkpoints-level 3 --mem-fraction-static 0.90 $BASE $MTP6"
K3="--mem-fraction-static 0.94 --kv-cache-dtype fp8_e4m3 --max-running-requests 32 --max-mamba-cache-size 160 $BASE $MTP6"
HIC="--enable-hierarchical-cache --hicache-size 40 --hicache-write-policy write_back --hicache-io-backend kernel --hicache-mem-layout page_first"
COMMON=(--env SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1 --levels "" --no-correctness --no-probe --micro-parts residency_feed,residency_probe)
run() { local label=$1 image=$2; shift 2
  echo "=== $(date +%H:%M:%S) start $label"
  modal run modal_bench.py::bench --label "$label" --image "$image" --server-args "$1" "${COMMON[@]}" >"$LOGS/$label.log" 2>&1
  echo "=== $(date +%H:%M:%S) end $label (exit $?)"; grep -E "\[micro\]|ERROR|rror:" "$LOGS/$label.log" | tail -12
}
run v0-s4-resid main "$S4" &
sleep 5
run v1-k3-resid main "$K3" &
sleep 5
run v2-k3-hicache-resid main-bigmem "$K3 $HIC" &
wait
