# TP2 + --enable-symm-mem（all-reduce 走 torch symmetric memory / NVLink multimem）。
source $S/arms/tp2-b0.sh
FLAGS+=(--enable-symm-mem)
