# B0：SGLang main head，官方 FP8 权重，默认参数 + Qwen 系标准 MTP（NEXTN 3 步）
SRC=$W/src/main-bba82113
MODEL_DIR=$L/models/Qwen3.8-27B-FP8
SERVED=Qwen/Qwen3.8-27B-FP8
FLAGS=(--tensor-parallel-size 1 --reasoning-parser qwen3
       --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
       --enable-metrics --enable-cache-report)
