# TP2 + FlashInfer 的 all-reduce 融合（all-reduce + residual + RMSNorm 一个 kernel；SM90 上是 opt-in，main 默认不开）。megakernel 路线里跨卡通信融合这一项在 H100 上的现成对应物。
source $S/arms/tp2-b0.sh
FLAGS+=(--flashinfer-allreduce-fusion-backend trtllm)
