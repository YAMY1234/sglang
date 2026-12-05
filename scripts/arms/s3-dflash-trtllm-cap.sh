# DFlash2 draft + 缓存位置修复 + 容量两项 + TRT-LLM 注意力后端（mbA 微基准里 trtllm_mha + FP8 KV 的 prefill 和 decode 都最快）。
source $S/arms/s2-dflash-track-cap.sh
FLAGS+=(--attention-backend trtllm_mha)
