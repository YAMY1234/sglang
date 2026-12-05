# 同 pf3-ctl，只开 MLP 的 SiLU×up + FP8 量化融合。
source $S/arms/pf3-ctl.sh
ENVS+=(SGLANG_OPT_PREFILL_SILU_FP8_QUANT=1)
