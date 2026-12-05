# B0 + 静态显存占比从自动的 0.77 提到 0.90
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--mem-fraction-static 0.90)
ENVS+=()
