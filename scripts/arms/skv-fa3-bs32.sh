# 只用于精度验证：skv-fa3 但 MAX_BS=32，让所有 batch 的 verify attention 都走 FA3 FP8（GSM8K 并发 64、长输出并发 8 时 B>1，默认 MAX_BS=1 测不到这条路径）。
source $S/arms/skv-ctl.sh
ENVS+=(SGLANG_OPT_DECODE_SPLIT_KV=1 SGLANG_OPT_DECODE_SPLIT_KV_IMPL=fa3 SGLANG_OPT_DECODE_SPLIT_KV_MAX_BS=32)
