# p90 调度臂对照：只把 prefill chunk 改成 4096。
source $S/arms/t2-track-inf-cap.sh
FLAGS+=(--chunked-prefill-size 4096)
