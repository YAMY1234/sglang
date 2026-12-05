# 最优配置 s6 加 --max-running-requests 20：并发 32 时 s6（自动上限 36）在 25 个在跑请求、KV 池 0.96 时 DFlash draft 的投影层 cuBLAS 报错崩掉（r9 重跑，20:50），显存余量只有 1.77 GB。
source $S/arms/s6-dflash-trtllm-hicache.sh
FLAGS+=(--max-running-requests 20)
