# PD 1P+1D 的 prefill 侧，和 agg 的 a1-trtllm-cap 成对：t2-track-inf-cap + trtllm_mha，再加 page 64 + Mooncake 同机 NVLink。
source $S/arms/a1-trtllm-cap.sh
PD_ROLE=prefill; source $S/arms/pd1-xfer.sh
