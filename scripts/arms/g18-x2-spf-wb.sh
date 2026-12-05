# 容量（128 棵树）：x2 + 短 prefill 优先 + 对照方的 HiCache 选项（只在驱逐时写主机、kernel 后端、page_first 布局）。main，不改代码。
source $S/arms/x2-s7-bf16-ckpt3.sh
FLAGS+=(--schedule-policy shortest-prefill-first --hicache-write-policy write_back --hicache-io-backend kernel --hicache-mem-layout page_first)
