# TP2 低延迟臂：DFlash2 + trtllm_mha + KV fp8 + track interval，两张相邻的卡跑一份模型，all-reduce 融合（mbT2：每轮 −3%，不掉 prefill）。
# 显存占比降到 0.80：tp2-dflash-trtllm（0.90 + symm-mem）在 CUDA graph 捕获收尾时 OOM（每卡只剩 2.3 GB，要再分 4 GB）。
source $S/arms/s3-dflash-trtllm-cap.sh
NGPU=2
FLAGS+=(--tensor-parallel-size 2 --flashinfer-allreduce-fusion-backend trtllm --mem-fraction-static 0.80)
