# TP2 低延迟对照：B0 + 2 张卡做 tensor parallel（SM90 上 main 默认用 custom all-reduce + fused add-RMSNorm）。
# NGPU=2 让 serve.sh 用 slot 的卡和它后面那一张；只能发在 slot 4（作业 <id> 的 GPU 0,1），发之前确认 slot 5 空着。
source $S/arms/b0-main-fp8-mtp.sh
NGPU=2
FLAGS+=(--tensor-parallel-size 2)
