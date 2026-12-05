# 只差开关 #8：x2 + PYTHONOPTIMIZE=1（去掉 assert）。预期 host 侧很小。
source $S/arms/x2-s7-bf16-ckpt3.sh
ENVS+=(PYTHONOPTIMIZE=1)
