# x4 = x3 + prefill 的 SiLU×up 融合 FP8 量化（逐位一致）+ lm_head 和 DFLASH draft 头的 NVFP4 副本（0.75 GB，decode 行数 ≤ 32 时用）。代码在 opt2。
source $S/arms/o2-x3-ctl.sh
ENVS+=(SGLANG_OPT_PREFILL_SILU_FP8_QUANT=1 SGLANG_HYBRID_FP4_PATH=$L/models/Qwen3.8-27B-NVFP4-QAD SGLANG_HYBRID_FP4_PARTS=lm_head,draft_head)
