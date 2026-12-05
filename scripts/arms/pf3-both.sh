# 同 pf3-ctl，SiLU 融合和 Gemma norm + FP8 量化融合都开。预期：两项各自 +1.9% / +1.07%，作用在不同的 kernel 上，叠加约 +3%。
source $S/arms/pf3-ctl.sh
ENVS+=(SGLANG_OPT_PREFILL_SILU_FP8_QUANT=1 SGLANG_OPT_PREFILL_NORM_FP8_QUANT=1)
