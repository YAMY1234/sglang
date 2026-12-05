# B0 + prefill 分块 2048（prefill 和 decode 交替更细，TTFT 换 ITL）
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--chunked-prefill-size 2048)
ENVS+=()
