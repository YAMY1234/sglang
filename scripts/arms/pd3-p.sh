# PD 1P+1D 的 prefill 侧，最优单卡配置 s3（DFlash2 + trtllm_mha + KV fp8 + 0.90 + track interval）加 PD 参数。两侧 spec 配置必须一致。
source $S/arms/s3-dflash-trtllm-cap.sh
PD_ROLE=prefill; source $S/arms/pd1-xfer.sh
