# 混合 2：x1 再加 worktrial 预设里的 --hybrid-cache-checkpoints-level 3（每个 prefill chunk 末尾都发布 checkpoint，前缀只重合一部分的请求也能命中）。
# 依据：它的预设在并发 1 / 4 的缓存命中是 0.75，我们是 0.70 / 0.72（语料上限 0.76）。level 3 每条对话多存几份状态，槽数给到 160（bf16，11.3 GB）。
# 不带 SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT（从 s7 起）：worktrial 测到它和 level 3 一起在高会话数下命中崩到 0.011；s7 对 s6 说明这个环境变量本来就不需要。
source $S/arms/s7-dflash-trtllm-hicache-only.sh
FLAGS+=(--mamba-ssm-dtype bfloat16 --linear-attn-prefill-backend flashinfer --max-mamba-cache-size 160 --hybrid-cache-checkpoints-level 3)
