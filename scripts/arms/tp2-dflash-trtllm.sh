# TP2 低延迟臂：DFlash2 draft + trtllm_mha + KV fp8 + 显存 0.90 + 缓存位置修复，两张相邻的卡跑一份模型。只能发在 slot 4（用 GPU 4+5）。
source $S/arms/s3-dflash-trtllm-cap.sh
NGPU=2
FLAGS+=(--tensor-parallel-size 2)
FLAGS+=(--enable-symm-mem)   # mbT：TP2 下 symm-mem 让单路 decode 每轮 10.91 → 10.50 ms（prefill 慢约 2%），低延迟臂取 decode
