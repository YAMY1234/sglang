# 混合：我们的最优 s6 + worktrial 预设里的 bf16 GDN 状态（状态池显存减半，省下的给 KV 池）。
# 槽数显式钉在 108（s6 自动算出的值），否则 bf16 会把槽数翻倍而不是把显存让给 KV；bf16 状态要强制 FlashInfer GDN prefill（worktrial 的 kernel 测量：Triton 45 ms 对 FlashInfer 18 ms / 8k 块）。
source $S/arms/s6-dflash-trtllm-hicache.sh
FLAGS+=(--mamba-ssm-dtype bfloat16 --linear-attn-prefill-backend flashinfer --max-mamba-cache-size 108)
