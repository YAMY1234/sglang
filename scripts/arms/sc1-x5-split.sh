# x5 + 分叉点切 chunk（单 chunk 的 prefill 在 mamba 分叉点处切开，分叉点和 prompt 末尾两个 checkpoint 都留）。
source $S/arms/sc0-x5-ctl.sh
ENVS+=(SGLANG_OPT_SPLIT_PREFILL_AT_BRANCH=1)
