# TP2 + 缓存位置修复（KV 保持 bf16：每张卡只放一半权重，显存够）。AgentX 低延迟点用。
source $S/arms/tp2-b0.sh
FLAGS+=(--mamba-track-interval 1048576)
