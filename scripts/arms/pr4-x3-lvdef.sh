# 定位：x3 去掉 --hybrid-cache-checkpoints-level 3（默认 level）。
source $S/arms/x3-spf-rssm.sh
source $S/arms/pr-lib.sh
drop_flag --hybrid-cache-checkpoints-level
