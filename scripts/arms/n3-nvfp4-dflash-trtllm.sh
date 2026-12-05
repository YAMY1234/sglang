# 低延迟端探索：NVFP4 权重（decode 读的字节减半）+ DFlash2 draft + trtllm_mha + KV fp8。prefill 仍是 NVFP4 的慢路径，只用于并发 1 附近。
source $S/arms/s3-dflash-trtllm-cap.sh
MODEL_DIR=$L/models/Qwen3.8-27B-NVFP4-QAD
