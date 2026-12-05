# 只差开关 #5：x2 + --gc-threshold 50000 50 1000。预期：少一些 Python GC 停顿，影响 p90 尾部。
source $S/arms/x2-s7-bf16-ckpt3.sh
FLAGS+=(--gc-threshold 50000 50 1000)
