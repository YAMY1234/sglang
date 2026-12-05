# x3 = x2 + 短 prefill 优先调度 + ReplaySSM（verify 时只存每步输入、接受后重放，不再给每个 draft 位置存整份 GDN 状态）。main，不改代码。
# 依据：128 棵树 g2（只加 SPF）完成请求数比 x2 多约 25%；mbG 里 g6（ReplaySSM）8 路每轮 −8%，64 棵树 1/TPOT p50 48.5 对 39.9。
source $S/arms/x2-s7-bf16-ckpt3.sh
FLAGS+=(--schedule-policy shortest-prefill-first --enable-linear-replayssm-spec)
