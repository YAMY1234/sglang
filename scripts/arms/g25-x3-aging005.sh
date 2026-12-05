# x3 + SPF aging 0.05：请求每等过 100 万个 prefill token，排序值减 5 万，一个要新算 4 万 token 的冷请求最多等约 80 万 token（128 棵树时约 60 s）。
# 依据：纯 SPF 在 128 棵树时 TTFT p50 1.6 s / p90 13 s，但 p99 595 s（127 个请求等了超过 120 s）；g19 的 0.25 太大，退化成先到先服务。
source $S/arms/x3-spf-rssm.sh
FLAGS+=(--shortest-prefill-aging-factor 0.05)
