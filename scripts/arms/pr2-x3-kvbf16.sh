# 定位：x3 去掉 --kv-cache-dtype fp8_e4m3（KV 用 bf16）。
source $S/arms/x3-spf-rssm.sh
source $S/arms/pr-lib.sh
drop_flag --kv-cache-dtype
