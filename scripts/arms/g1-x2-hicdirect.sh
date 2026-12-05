# GB300 配方的 HiCache 选项（只差开关 #1）：x2 + 只在驱逐时写主机 + page_first_direct 布局。z1（write_back + page_first）在分窗口回放上没有增益，这里测配方原样的 direct 布局。
source $S/arms/x2-s7-bf16-ckpt3.sh
FLAGS+=(--hicache-write-policy write_back --hicache-mem-layout page_first_direct)
