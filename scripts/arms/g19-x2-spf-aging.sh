# 容量 / 调度：x2 + 短 prefill 优先 + aging 0.25（等待期间每处理 1 个 prefill token，名次前移 0.25 个 token；长 prefill 的等待有上界，压 TTFT 尾部）。main，不改代码。
source $S/arms/x2-s7-bf16-ckpt3.sh
FLAGS+=(--schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.25)
