# B0 + 线性注意力 decode / verify 后端换 FlashInfer
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--linear-attn-decode-backend flashinfer)
ENVS+=()
