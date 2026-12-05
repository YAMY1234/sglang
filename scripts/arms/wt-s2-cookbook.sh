# worktrial session2_base.json 的 s2-cookbook（它基于 Cookbook 的基线）：main，BF16 checkpoint，Cookbook H200 BF16 格子的默认选项
# （不带 MTP、fp32 状态、extra_buffer、KV fp8、flashinfer attention、checkpoint level 默认 2）+ 页面计算器给的 --mamba-full-memory-ratio 1.19。
# 和它原文的差别：去掉 --trust-remote-code（模型是 SGLang 原生支持的）；加我们 harness 要的 --enable-metrics --enable-cache-report；
# DeepGEMM 缓存用私有目录（同 t1-cookbook，避免预热锁卡住同节点其它服务）。
SRC=$W/src/main-bba82113
MODEL_DIR=$L/models/Qwen3.8-27B
SERVED=Qwen/Qwen3.8-27B
FLAGS=(--tensor-parallel-size 1 --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.85 --attention-backend flashinfer --chunked-prefill-size 32768 --max-prefill-tokens 32768
       --reasoning-parser qwen3 --tool-call-parser qwen3_coder --mamba-full-memory-ratio 1.19 --mamba-radix-cache-strategy extra_buffer --mamba-ssm-dtype float32
       --enable-metrics --enable-cache-report)
ENVS=(SGLANG_DG_CACHE_DIR=/root/.cache/sglang/dg-cookbook)
