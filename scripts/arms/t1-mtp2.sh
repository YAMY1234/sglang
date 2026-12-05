# B0 但 MTP 步数 2（draft 3 个 token）
source $S/arms/b0-main-fp8-nomtp.sh
FLAGS+=(--speculative-algorithm NEXTN --speculative-num-steps 2 --speculative-eagle-topk 1 --speculative-num-draft-tokens 3)
