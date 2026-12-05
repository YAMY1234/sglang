# x6 + 每 512 个 prefill token 欠 decode 一轮，最多连跑 16 轮。decode 份额下限约 31%（接近 64 棵时的平均份额 29%）。
source $S/arms/x6.sh
SRC=$W/src/opt6
FLAGS+=(--prefill-decode-interval 16)
ENVS+=(SGLANG_OPT_PREFILL_DECODE_TOKENS_PER_ROUND=512)
