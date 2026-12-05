# x6 + prefill 连续跑时给 decode 留份额：每 1024 个 prefill token 欠 decode 一轮，每个 prefill 批之后最多连跑 8 轮（chunk 8192 正好 8 轮）。
# 源码树 opt6 = opt5 + scheduler.py / environ.py 两个文件（SGLANG_OPT_PREFILL_DECODE_TOKENS_PER_ROUND）。decode 份额下限约 18%。
source $S/arms/x6.sh
SRC=$W/src/opt6
FLAGS+=(--prefill-decode-interval 8)
ENVS+=(SGLANG_OPT_PREFILL_DECODE_TOKENS_PER_ROUND=1024)
