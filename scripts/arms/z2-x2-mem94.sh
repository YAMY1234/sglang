# x2 把显存占比从 0.90 提到 0.94（worktrial 的值；我们带 DFlash2 draft，能不能起、够不够 prefill 的临时显存要实测）。
source $S/arms/x2-s7-bf16-ckpt3.sh
FLAGS+=(--mem-fraction-static 0.94)
