# 并发 16 的状态槽：把显存在 GDN 状态池和 KV 池之间的划分从 0.9（状态占 47%）调到 1.5（状态占 60%）。
# 依据：r4 并发 16 时状态槽用满（105 个），KV 池占用均值只有 0.48。不改精度。
source $S/arms/t2-track-inf-cap.sh
FLAGS+=(--mamba-full-memory-ratio 1.5)
