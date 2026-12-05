# 缓存位置修复（track interval）+ 只提高显存占比到 0.90，KV 保持 bf16（把「KV 改 FP8」的代价和容量收益分开看）。
source $S/arms/t2-track-inf.sh
FLAGS+=(--mem-fraction-static 0.90)
