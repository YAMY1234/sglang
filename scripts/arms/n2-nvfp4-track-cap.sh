# NVFP4（Marlin W4A16）+ 和 FP8 最优臂 t2-track-inf-cap 相同的两项：mem fraction 0.90、track interval。KV 由 checkpoint 声明自动取 fp8_e4m3。
source $S/arms/n1-nvfp4-mtp.sh
FLAGS+=(--mem-fraction-static 0.90 --mamba-track-interval 1048576)
