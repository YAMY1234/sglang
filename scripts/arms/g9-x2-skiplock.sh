# 只差开关 #9：x2 + decode 期间不锁命中的前缀 checkpoint（每个在跑请求少占一个状态槽）。h1-skiplock-lazy 是和 lazy 策略合开的，这里单独测。
source $S/arms/x2-s7-bf16-ckpt3.sh
ENVS+=(SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1)
