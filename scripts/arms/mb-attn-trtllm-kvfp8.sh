# 微基准用：B0 + KV fp8 + attention 后端 trtllm_mha（megakernel 的 Qwen3.5 配方用的后端；main 的 attention_hook 允许它在 SM90 上跑）。
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--kv-cache-dtype fp8_e4m3 --attention-backend trtllm_mha)
