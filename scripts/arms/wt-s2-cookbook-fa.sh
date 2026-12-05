# worktrial s2-cookbook 的回退 A（它的 session2_base.json 里写明：只在 CUDA OOM 时用）：prefill CUDA graph 最大只捕获到 16384 token，缓存池大小不变。
# 原参数在 H100 80 GB 上起服时 OOM（12-04 23:57，prefill graph 捕获 32768 token 那一档，见 runs/wE1/wt-s2-cookbook-c8/server.log）。
source $S/arms/wt-s2-cookbook.sh
FLAGS+=(--cuda-graph-max-bs-prefill 16384)
