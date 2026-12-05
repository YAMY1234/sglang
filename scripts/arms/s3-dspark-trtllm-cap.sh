# DSpark draft + 缓存位置修复 + 容量两项 + TRT-LLM 注意力后端。
source $S/arms/s2-dspark-track-cap.sh
FLAGS+=(--attention-backend trtllm_mha)
