# main cookbook 的 DSPARK draft（RadixArk/Qwen3.8-27B-DSpark @ b9a5dbdf03bc，5 层 draft，block 7）代替 MTP。不带 --trust-remote-code，走 SGLang 自带实现。
source $S/arms/b0-main-fp8-nomtp.sh
FLAGS+=(--speculative-algorithm DSPARK --speculative-draft-model-path $L/models/Qwen3.8-27B-DSpark --speculative-draft-attention-backend flashinfer)
