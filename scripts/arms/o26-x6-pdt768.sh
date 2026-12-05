# x6 + 每 768 个 prefill token 欠 decode 一轮，最多连跑 11 轮（8192 / 768 向上取整）。decode 份额下限约 23%，在 T=1024（18%）和 T=512（31%）之间。
source $S/arms/x6.sh
SRC=$W/src/opt6
FLAGS+=(--prefill-decode-interval 11)
ENVS+=(SGLANG_OPT_PREFILL_DECODE_TOKENS_PER_ROUND=768)
