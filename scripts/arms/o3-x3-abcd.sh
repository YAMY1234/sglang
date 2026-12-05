# 低并发变体：x4 再把 64 层 MLP 和 GDN 投影也配上 NVFP4 副本（decode / verify 行数 ≤ 32，即同时 decode ≤ 3 路时用；prefill 仍走 FP8）。
# 代价：副本占 13 GB 显存，KV 池 63 万 → 约 33 万 token，只适合 1–16 棵树。依据：微基准单路每轮 13.89 ms 对 x4 的 15.96 ms（−13%）；
# 端到端同卡配对 hy-x2-abc 对 hy-x2-fp8：1 棵 1/TPOT p50 +9.4%，8 棵 +11.5%；GSM8K 0.946 对 0.947。
source $S/arms/o2-x3-ctl.sh
ENVS+=(SGLANG_OPT_PREFILL_SILU_FP8_QUANT=1 SGLANG_HYBRID_FP4_PATH=$L/models/Qwen3.8-27B-NVFP4-QAD SGLANG_HYBRID_FP4_PARTS=lm_head,draft_head,mlp,gdn)
