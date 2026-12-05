# DSpark draft 模型（RadixArk/Qwen3.8-27B-DSpark，block 7）+ 缓存位置修复 + 容量两项；与 t2-track-inf-cap（MTP）成对比较。
source $S/arms/s1-dspark.sh
FLAGS+=(--kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.90 --mamba-track-interval 1048576)
