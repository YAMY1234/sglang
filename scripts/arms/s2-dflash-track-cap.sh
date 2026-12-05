# DFlash2 draft 模型（incoai/Qwen3.8-27B-DFlash2，block 8）+ 缓存位置修复 + 容量两项；与 t2-track-inf-cap（MTP）成对比较。
source $S/arms/s1-dflash.sh
FLAGS+=(--kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.90 --mamba-track-interval 1048576)
