# nvidia/Qwen3.8-27B-NVFP4-QAD（HF PR #3 revision，带完整 MTP head）；H100 上 MLP 走 Marlin W4A16。
# served name 沿用 FP8 的名字：只是标签，保证 AgentX 数据集缓存 key 和 FP8 臂相同（同一 replay 窗口）。
source $S/arms/b0-main-fp8-mtp.sh
MODEL_DIR=$L/models/Qwen3.8-27B-NVFP4-QAD
