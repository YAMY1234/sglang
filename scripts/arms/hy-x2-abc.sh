# 混合量化：prefill 走 FP8，decode / verify 在行数 ≤ 32（B ≤ 4）时走 NVFP4 副本（lm_head + 64 层 MLP + 38 层 GDN 投影）。KV 池 637,696 → 331,328。
source $S/arms/hy-x2-fp8.sh
ENVS+=(SGLANG_HYBRID_FP4_PATH=$L/models/Qwen3.8-27B-NVFP4-QAD SGLANG_HYBRID_FP4_PARTS=lm_head,mlp,gdn)
