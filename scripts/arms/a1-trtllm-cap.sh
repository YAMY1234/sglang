# 最优配置 + full attention 后端换成 trtllm_mha（InferenceX Qwen3.5 GB300 配方用的后端；SM90 上是 XQA，原生读 FP8 KV）。
# 微基准（mbA，对 FA3 + FP8 KV）：prefill 13.9K → 16.1K tok/s，8 路 decode 每轮 24.5 → 21.6 ms。
source $S/arms/t2-track-inf-cap.sh
FLAGS+=(--attention-backend trtllm_mha)
