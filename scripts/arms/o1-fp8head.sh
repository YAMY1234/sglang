# O1-fp8head：B0 + 补丁 0002（draft 步的 lm_head 换成 128x128 block FP8 副本；verify 的 lm_head 不变）。动了 draft 精度，只做非计分实验。
source $S/arms/b0-main-fp8-mtp.sh
SRC=$W/src/opt1
ENVS+=(SGLANG_SPEC_DRAFT_FP8_LM_HEAD=1)
FLAGS+=(--mem-fraction-static 0.74)
