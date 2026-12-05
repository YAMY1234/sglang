# x2 + worktrial 预设里的 HiCache 三个选项（它照抄 GB300 Qwen3.5 配方，没单独对照过）：只在驱逐时写主机、kernel 拷贝、按页布局。
source $S/arms/x2-s7-bf16-ckpt3.sh
FLAGS+=(--hicache-write-policy write_back --hicache-io-backend kernel --hicache-mem-layout page_first)
