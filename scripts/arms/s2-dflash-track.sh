# DFlash2 draft + 缓存位置修复，KV 保持 bf16、显存占比默认（低并发用；与 t2-track-inf 成对）。
source $S/arms/s1-dflash.sh
FLAGS+=(--mamba-track-interval 1048576)
