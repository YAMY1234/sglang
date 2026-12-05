source $S/arms/x2-s7-bf16-ckpt3.sh
# chunk 2048 时 level 3 的检查点是 8192 的 4 倍，并发 32 命中从 0.774 掉到 0.751；多给状态槽看能不能补回来（KV 池相应变小）
FLAGS+=(--chunked-prefill-size 2048 --max-mamba-cache-size 240)
