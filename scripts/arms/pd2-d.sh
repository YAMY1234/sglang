# PD 1P+1D 的 decode 侧，参数同 pd2-p（两侧模型、spec、KV dtype、page size 必须一致）。
source $S/arms/a1-trtllm-cap.sh
PD_ROLE=decode; source $S/arms/pd1-xfer.sh
