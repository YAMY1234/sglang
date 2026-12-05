# PD 1P+1D 的 decode 侧：参数同 prefill（两侧模型、spec、KV dtype、page size 必须一致）；decode 默认不开 radix，每轮收整段 KV。
source $S/arms/t2-track-inf-cap.sh
PD_ROLE=decode; source $S/arms/pd1-xfer.sh
