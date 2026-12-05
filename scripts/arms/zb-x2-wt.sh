# 对照臂：x2 的参数原样放到 worktrial 的分支代码上（main@9c511c63 + 移植提交），不开它的任何新开关。和 zb-x2-wt-skipins 成对。
source $S/arms/x2-s7-bf16-ckpt3.sh
SRC=${WT_SRC:-$W/src/worktrial-0f4f0f64}
