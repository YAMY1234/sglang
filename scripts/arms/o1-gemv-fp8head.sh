# O1-gemv-fp8head：补丁 0001 + 0002 一起开。
source $S/arms/o1-fp8head.sh
ENVS+=(SGLANG_SM90_BF16_TINY_GEMV=1)
