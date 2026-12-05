# s3（DFlash2 + trtllm_mha + KV fp8 + 0.90 + track interval）再开 megakernel 的 runtime 优化总开关（不带插件；mbA 里 FA3 上每轮少 2%–2.6%）
source $S/arms/s3-dflash-trtllm-cap.sh
ENVS+=(SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=1)
