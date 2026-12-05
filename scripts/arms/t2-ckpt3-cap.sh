# 缓存位置修复的另一个现成开关（checkpoint level 3）+ 容量两项（KV fp8、mem fraction 0.90）；与 t2-track-inf-cap 成对比较两种修法。
source $S/arms/t1-cap.sh
FLAGS+=(--hybrid-cache-checkpoints-level 3)
