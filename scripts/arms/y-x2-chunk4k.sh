source $S/arms/x2-s7-bf16-ckpt3.sh
# level 3 只在 prefill chunk 结束处发布检查点，chunk 越小，部分前缀命中越接近真实共享长度
FLAGS+=(--chunked-prefill-size 4096)
