# worktrial 自己的基线 e0（results/raw/e0-baseline-main.json 的 cmd：launch_server --model-path Qwen/Qwen3.8-27B，不带任何参数）：
# main 镜像，BF16 checkpoint，全默认（不带 MTP、不量化、显存占比默认）。和它原文的差别：加了我们 harness 要的 --reasoning-parser qwen3 --enable-metrics。
SRC=$W/src/main-bba82113
MODEL_DIR=$L/models/Qwen3.8-27B
SERVED=Qwen/Qwen3.8-27B
FLAGS=(--tensor-parallel-size 1 --reasoning-parser qwen3 --enable-metrics --enable-cache-report)
