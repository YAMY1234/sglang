# x6 + 每 2048 个 prefill token 欠 decode 一轮，最多连跑 4 轮。decode 份额下限约 10%。
source $S/arms/x6.sh
SRC=$W/src/opt6
FLAGS+=(--prefill-decode-interval 4)
ENVS+=(SGLANG_OPT_PREFILL_DECODE_TOKENS_PER_ROUND=2048)
