# PD 1P+1D 的 decode 侧，参数同 pd3-p。
source $S/arms/s3-dflash-trtllm-cap.sh
PD_ROLE=decode; source $S/arms/pd1-xfer.sh
