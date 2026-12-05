# rubin 分支 + trtllm_mha：看分支在 FA3 上比 main 快的那部分（同卡微基准：prefill +15%、8 路 decode 每轮 −4.5%）换了注意力后端后还在不在。
source $S/arms/rb-default.sh
FLAGS+=(--attention-backend trtllm_mha)
