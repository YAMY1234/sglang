# B0 + 每个 prefill 批之后先跑 4 轮 decode
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--prefill-decode-interval 4)
ENVS+=()
