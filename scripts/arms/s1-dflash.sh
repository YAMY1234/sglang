# main cookbook 的 DFLASH2 draft（incoai/Qwen3.8-27B-DFlash2 @ 015e795645c7，block 8）代替 MTP。cookbook 标注 H200 上「in-progress」（未验证）。
source $S/arms/b0-main-fp8-nomtp.sh
FLAGS+=(--speculative-algorithm DFLASH --speculative-draft-model-path $L/models/Qwen3.8-27B-DFlash2 --speculative-num-draft-tokens 8)
