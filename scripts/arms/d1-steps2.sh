# 低延迟端：MTP 深度 2 步（draft token = 步数 + 1），其余同 t2-track-inf。
source $S/arms/t2-track-inf.sh
FLAGS+=(--speculative-num-steps 2 --speculative-num-draft-tokens 3)
