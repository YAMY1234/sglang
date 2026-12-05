#!/usr/bin/env bash
# Qwen3.8-27B on one H100 80GB: theoretical best server args per concurrency (session trees in flight),
# for the agentic trace workload (cc-traces-weka 256k, inputs <= 41k, token-weighted shared ~80%, outputs 250/500/600).
# Sizing and reasoning: README.md in this directory.  Usage:  bash launch.sh c16 [extra args...]
set -euo pipefail
PRESET=${1:?usage: launch.sh c1|c4|c8|c16|c32|c64 [extra server args]}; shift || true
MODEL=${MODEL:-Qwen/Qwen3.8-27B}

# Measured on H100 (results/raw s4-s2-mtp6 and the O series): FP8 weights, BF16 SSM state, FlashInfer GDN prefill and
# decode attention, extra_buffer_lazy, skip-decode-lock, NEXTN MTP 6 steps / 7 draft tokens, 8k prefill chunks.
COMMON=(--model-path "$MODEL" --quantization fp8 --mamba-ssm-dtype bfloat16
  --linear-attn-prefill-backend flashinfer --decode-attention-backend flashinfer
  --mamba-radix-cache-strategy extra_buffer_lazy
  --speculative-algorithm NEXTN --speculative-num-steps 6 --speculative-eagle-topk 1 --speculative-num-draft-tokens 7
  --chunked-prefill-size 8192 --mem-fraction-static 0.94 --enable-cache-report)
export SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1

# HiCache as in the GB300 Qwen3.5 AgentX recipe (write_back + kernel io); page_first because we have no L3 store.
# Optional, not yet measured: SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 keeps checkpoints on host only, then
# --max-mamba-cache-size can drop to 3 x running + 8 (104 at 32 running) and the freed ~4 GiB goes to KV.
HIC=(--enable-hierarchical-cache --hicache-write-policy write_back --hicache-io-backend kernel --hicache-mem-layout page_first)

case "$PRESET" in
  # Working set fits in device BF16 KV: no HiCache. Level 3 without a per-path cap: in the residency check
  # (results/raw v0/v1, 2026-12-04) level 2 got 0% hits when generated outputs are not fed back (trace replay),
  # level 3 got 94% (ideal 94%); O4 showed a coarser checkpoint grid also costs hits at c=1.
  c1)  ARGS=(--max-running-requests 4  --max-mamba-cache-size 48  --hybrid-cache-checkpoints-level 3) ;;
  c4)  ARGS=(--max-running-requests 8  --max-mamba-cache-size 64  --hybrid-cache-checkpoints-level 3) ;;
  c8)  ARGS=(--max-running-requests 12 --max-mamba-cache-size 80  --hybrid-cache-checkpoints-level 3) ;;
  # Peak demand 183k tokens still fits device BF16 KV (S4 held K=16 sessions at ideal hit); HiCache as insurance.
  # shortest-prefill-first: S3 +1% throughput and TTFT P90 5.3 -> 4.6 s at c=16 on the full stack.
  c16) ARGS=(--max-running-requests 16 --max-mamba-cache-size 96  --hybrid-cache-checkpoints-level 3
             --schedule-policy shortest-prefill-first "${HIC[@]}" --hicache-ratio 2) ;;
  # From c=32 on the device alone no longer holds the working set: S4 (BF16 KV, device only) fell to 11% hit at
  # K=32, K3 (FP8 KV) to 20% at K=48, K3 + HiCache 40 GB stayed at ideal (95%) up to K=48 / 1.08M tokens.
  # FP8 KV halves both tiers; level 3 keeps replay hits; evicted checkpoints are backed up on host, so no cap.
  c32) ARGS=(--kv-cache-dtype fp8_e4m3 --max-running-requests 32 --max-mamba-cache-size 160
             --hybrid-cache-checkpoints-level 3 --schedule-policy shortest-prefill-first "${HIC[@]}" --hicache-size 40) ;;
  # Peak 1.06M tokens (36 GiB FP8) + up to 230 level-3 checkpoints (17.6 GiB): host 64 GB, container >= 128 GiB.
  # More running requests do not help a prefill-bound GPU, so admission stays at 32.
  c64) ARGS=(--kv-cache-dtype fp8_e4m3 --max-running-requests 32 --max-mamba-cache-size 160
             --hybrid-cache-checkpoints-level 3 --schedule-policy shortest-prefill-first "${HIC[@]}" --hicache-size 64) ;;
  *) echo "unknown preset $PRESET" >&2; exit 2 ;;
esac

exec python3 -m sglang.launch_server "${COMMON[@]}" "${ARGS[@]}" "$@"
