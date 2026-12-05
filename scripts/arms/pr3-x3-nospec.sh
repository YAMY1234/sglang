# 定位：x3 去掉 DFLASH（三个 --speculative-* 开关），ReplaySSM 依赖 spec 一并去掉。
source $S/arms/x3-spf-rssm.sh
source $S/arms/pr-lib.sh
drop_flag --speculative-algorithm; drop_flag --speculative-draft-model-path; drop_flag --speculative-num-draft-tokens; drop_flag --enable-linear-replayssm-spec 0
