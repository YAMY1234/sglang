# 微基准用：B0 + prefill chunk 32768（cookbook 的 H200 设置），其余默认。
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--chunked-prefill-size 32768 --max-prefill-tokens 32768)
