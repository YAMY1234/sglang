# 只差开关 #2：x2 + 短 prefill 优先调度。预期：突发时 TTFT p90 下降；吞吐不变（AgentX 上 p1-spf 测过吞吐并列）。
source $S/arms/x2-s7-bf16-ckpt3.sh
FLAGS+=(--schedule-policy shortest-prefill-first)
