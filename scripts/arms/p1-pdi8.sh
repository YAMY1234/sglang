# p90 调度臂：最优配置 + 每个 prefill batch 之后先跑 8 轮 decode 再接下一个 prefill（main 默认是 prefill 优先、连着跑完）。
source $S/arms/t2-track-inf-cap.sh
FLAGS+=(--prefill-decode-interval 8)
