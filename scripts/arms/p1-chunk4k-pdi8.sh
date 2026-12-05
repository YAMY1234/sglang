# p90 调度臂：prefill chunk 8192 → 4096（单次 decode 停顿约 0.26 s）+ 每个 chunk 后 8 轮 decode（约 0.2 s）。
source $S/arms/t2-track-inf-cap.sh
FLAGS+=(--chunked-prefill-size 4096 --prefill-decode-interval 8)
