# cookbook 的 H200（SM90）FP8 格子去掉 --chunked-prefill-size 32768 --max-prefill-tokens 32768（chunk 用 main 默认的 8192）。
# 原因：整格在 H100 上 25 分钟内起不来（r8/t1-cookbook-c8：prefill CUDA graph 要 capture 106 个 shape，第一个 32768 的 shape 连同 DeepGEMM 预热用了 22.5 分钟）。
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.85 --attention-backend flashinfer)
