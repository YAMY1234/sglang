# PD 1P+1D 的 prefill 侧：t2-track-inf-cap（FP8、MTP 3 步、KV fp8、mem 0.90、track interval 2^20）+ page 64 + Mooncake 同机 NVLink。
source $S/arms/t2-track-inf-cap.sh
PD_ROLE=prefill; source $S/arms/pd1-xfer.sh
