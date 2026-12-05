# 微基准用：B0 + full attention 后端换 flashinfer（默认 fa3）。
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--attention-backend flashinfer)
