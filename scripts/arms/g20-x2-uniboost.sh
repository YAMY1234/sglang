# 容量 / 调度：x2 + uniboost 调度（gamma 默认 10；介于先到先服务和最短作业优先之间）。main，不改代码。
source $S/arms/x2-s7-bf16-ckpt3.sh
FLAGS+=(--schedule-policy uniboost)
