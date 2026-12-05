# 定位：x3 去掉 --mamba-ssm-dtype bfloat16（默认状态 dtype）。
source $S/arms/x3-spf-rssm.sh
source $S/arms/pr-lib.sh
drop_flag --mamba-ssm-dtype
