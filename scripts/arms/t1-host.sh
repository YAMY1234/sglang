# B0 + host 侧开销参数（公开 H200 配方里的取值）
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--stream-interval 50 --scheduler-recv-interval 10 --tokenizer-worker-num 6)
ENVS+=()
