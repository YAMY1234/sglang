# 只差开关 #6：x2 + ReplaySSM spec-verify。和 DFLASH 一起能不能起服没确认；先看起服和每轮耗时，再做精度。
source $S/arms/x2-s7-bf16-ckpt3.sh
FLAGS+=(--enable-linear-replayssm-spec)
