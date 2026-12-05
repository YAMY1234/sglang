# B0n：同 B0，不开 MTP
SRC=$W/src/main-bba82113
MODEL_DIR=$L/models/Qwen3.8-27B-FP8
SERVED=Qwen/Qwen3.8-27B-FP8
FLAGS=(--tensor-parallel-size 1 --reasoning-parser qwen3 --enable-metrics --enable-cache-report)
