# O1-gemv：B0 + 补丁 0001（SM90 小 N bf16 GEMV，GDN in_proj_ba 在 M<=4 时走 hopper_bf16_tiny_gemv）。源码树 opt1 = bba82113 + patches/0001,0002。
source $S/arms/b0-main-fp8-mtp.sh
SRC=$W/src/opt1
ENVS+=(SGLANG_SM90_BF16_TINY_GEMV=1)
