# 定位：x3 去掉 --linear-attn-prefill-backend flashinfer（默认 GDN prefill 后端）。
source $S/arms/x3-spf-rssm.sh
source $S/arms/pr-lib.sh
drop_flag --linear-attn-prefill-backend
