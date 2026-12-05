# 只差开关 #3：x2 + forward / schedule / D2H 流优先级 -1（main 上 CUDA graph capture 流不受它管）。预期：HiCache 拷贝和 decode 并发时 decode 少被打断。
source $S/arms/x2-s7-bf16-ckpt3.sh
ENVS+=(SGLANG_PLB_STREAM_PRIORITY=-1)
