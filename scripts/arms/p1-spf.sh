# p90 调度臂：短 prefill 优先（续轮只有几千个未缓存 token，先于冷的首轮）。
source $S/arms/t2-track-inf-cap.sh
FLAGS+=(--schedule-policy shortest-prefill-first)
