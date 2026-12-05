# 微基准用：B0 + KV fp8 + megakernel 配套的 SGLang 侧运行时子开关（不依赖插件）。
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--kv-cache-dtype fp8_e4m3)
ENVS+=(SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=1)
