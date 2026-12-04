# InferenceX Qwen3.5 reference (read 2026-12-04)

Source: https://inferencex.semianalysis.com/infx/inference/qwen-3-5 (Table view, "Reproduce" dialog).

- The page only covers **Qwen3.5 397B-A17B (MoE)**; there is no 27B dense entry, and no H100/H200 entry.
- Agentic scenario, SGLang rows are B300 only (no GB300 SGLang point for Qwen3.5 on this page).
- Lowest P90 latency SGLang point: B300, FP4, conc 4, run #448088 (2026-11-12), image
  `lmsysorg/sglang:nightly-dev-20261013-7224fce1`, TP4, recipe `qwen3.5-fp4-b300-sglang-agentic-pareto_tp4_ep1_c4_cap1_arf`.
  Relevant flags:
  `--speculative-algorithm NEXTN --speculative-num-steps 6 --speculative-num-draft-tokens 7 --speculative-eagle-topk 1`
  `--mamba-ssm-dtype bfloat16 --kv-cache-dtype fp8_e4m3 --attention-backend trtllm_mha`
  `--chunked-prefill-size 16384 --max-prefill-tokens 16384 --max-running-requests 1 --cuda-graph-max-bs-decode 1`
  `--stream-interval 50 --mem-fraction-static 0.8 --enable-cache-report`
  **Caveat:** env `SGLANG_SIMULATE_ACC_LEN=4.8 SGLANG_SIMULATE_ACC_METHOD=match-expected` -> MTP acceptance length was
  *simulated* at 4.8, not measured. Real acceptance on our data must be measured.
- No megakernel / sgl-nvidia-mega flag appears in this recipe.
