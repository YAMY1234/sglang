# Qwen3.8-27B 单卡 H100：SGLang 上的 agentic serving 优化（结果、数据、PPT）

这个分支只放结果、数据、图、PPT 和配置定义，不含 SGLang 源码。代码在同一个仓库的分支 [`h100/q38-27b-opt`](https://github.com/YAMY1234/sglang/tree/h100/q38-27b-opt)（SGLang main `bba821131e51` 加几个默认关的开关）。

- 硬件和软件：1 张 H100 SXM 80 GB；SGLang；官方 FP8 权重 `Qwen/Qwen3.8-27B-FP8`；镜像 `nightly-dev-cu13-20261204-9c511c63`。
- 负载：把录制的 agent 会话整棵回放（数据来源 `semianalysisai/cc-traces-weka-062126-256k`，只留输入不超过 40K token 的请求；输入长度均值 19.8K、中位数 24.5K、p90 38.0K）。负载档位是「同时活着的会话树数」。
- 测法：每个点新起服务，预热 5 分钟，计分 15 分钟。多数点 1–3 次，表里是均值。
- 日期：2026-12-05。

## 结果

![Pareto](plots/pareto-wtE.png)

图的读法：纵轴是每张卡的吞吐（输入 + 输出 token/s），横轴是每用户速度 Interactivity = 1 / TPOT（左图中位数，右图最慢 10%），每个点是一档会话树数，越靠右上越好。

每格是「吞吐 tok/s · Interactivity p50 / p90 · 首 token 等待 p90」（数据：`plots/pareto_points_wtE.json`）：

| 会话树数 | 基线（main + FP8 + MTP） | 另一组的最终配置 | x6 | x7 |
|---|---|---|---|---|
| 1 | 2,866 · 191 / 145 · 1.3 s | 2,937 · 217 / 148 · 0.7 s | 3,035 · 284 / 158 · 0.7 s | 3,040 · 284 / 160 · 0.8 s |
| 16 | 9,373 · 155 / 48 · 2.2 s | 9,836 · 159 / 69 · 1.4 s | 10,187 · 189 / 82 · 1.1 s | 9,854 · 178 / 81 · 1.3 s |
| 32 | 14,393 · 22 / 12 · 22.8 s | 16,948 · 124 / 34 · 1.9 s | 17,803 · 152 / 39 · 1.4 s | 18,157 · 145 / 42 · 1.7 s |
| 64 | 14,281 · 18 / 12 · 129.6 s | 31,051 · 19 / 10 · 5.0 s | 33,274 · 51 / 13 · 2.5 s | 33,244 · 68 / 31 · 3.6 s |
| 96 | — | 31,965 · 18 / 9 · 13.6 s | 40,072 · 22 / 11 · 6.3 s | 36,757 · 52 / 29 · 8.0 s |
| 128 | — | 36,016 · 17 / 10 · 44.8 s | 45,746 · 22 / 11 · 11.5 s | 42,834 · 47 / 27 · 32.1 s |

- 饱和吞吐：基线 14.4K，x6 45.7K（128 棵）。
- 按「一半用户不低于 50 token/s」算能带的负载：基线 16 棵，另一组的配置 48 棵，x6 64 棵，x7 96 棵。
- x6 偏吞吐和首 token；x7 给 decode 留时间份额，偏每用户速度，代价是首 token 的长尾。
- 低并发变体 x6-lo 只用于 1–16 棵：每用户速度中位数比 x6 再高 11%–15%。
- 精度（GSM8K 1319 题，标准误约 0.6 个点）：基线 0.951，x6 0.946，x6-lo 0.945。
- 离硬件上限（模拟，不是实测）：饱和吞吐实测 45.7K；把每类算子换成 Roofline 的时间再回放同一批会话树，是 86.4K（按功耗墙下的实测频率折算）/ 106.9K（数据手册算力）。

「另一组的最终配置」是同一个仓库里分支 `h100/qwen38-27b-harness` 的预设，回放 harness 也来自那个分支。

## 最终配置

```bash
# x6
export SGLANG_OPT_PREFILL_SILU_FP8_QUANT=1 SGLANG_OPT_PREFILL_NORM_FP8_QUANT=1 \
  SGLANG_HYBRID_FP4_PATH=<nvidia/Qwen3.8-27B-NVFP4-QAD，HF PR #3 revision 349d3ec9> SGLANG_HYBRID_FP4_PARTS=lm_head,draft_head \
  SGLANG_OPT_DECODE_SPLIT_KV=1 SGLANG_OPT_DECODE_SPLIT_KV_IMPL=fa3 SGLANG_OPT_DECODE_SPLIT_KV_MAX_BS=1 \
  SGLANG_DG_CACHE_DIR=<这个服务私有的 DeepGEMM 缓存目录>
python3 -m sglang.launch_server --model-path <Qwen/Qwen3.8-27B-FP8 @ c3a462cc3d38> --served-model-name Qwen/Qwen3.8-27B-FP8 \
  --tensor-parallel-size 1 --reasoning-parser qwen3 --enable-metrics --enable-cache-report \
  --speculative-algorithm DFLASH --speculative-draft-model-path <incoai/Qwen3.8-27B-DFlash2 @ 015e795645c7> --speculative-num-draft-tokens 8 \
  --attention-backend trtllm_mha --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.90 \
  --mamba-track-interval 1048576 --hybrid-cache-checkpoints-level 3 --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 160 \
  --linear-attn-prefill-backend flashinfer --enable-hierarchical-cache --hicache-ratio 5 \
  --schedule-policy shortest-prefill-first --enable-linear-replayssm-spec

# x7 = x6 + 给 decode 留份额
#   多一个环境变量 SGLANG_OPT_PREFILL_DECODE_TOKENS_PER_ROUND=1024，多一个参数 --prefill-decode-interval 8

# x6-lo（只用于 1–16 棵）= x6，改两处
#   SGLANG_HYBRID_FP4_PARTS=lm_head,draft_head,mlp,gdn（多占 13 GB 显存，GPU 上的 KV 池约减半）
#   --hicache-ratio 4
```

- x6 用分支 `h100/q38-27b-opt` 的 `77e04fac18`，x7 用 `7ed1c26d6e`。
- 不改代码也能用的版本：上面的命令去掉全部环境变量和 `--hicache-ratio 5`，源码用 main。
- 每个配置的参数在 `scripts/arms/` 里一层层 source 拼出来（x6 是 `x6.sh`，x7 是 `o23-x6-pdt1k.sh`，基线是 `b0-main-fp8-mtp.sh`）。

## 目录

- `slides/q38-27b-h100-overview.pptx`、`.pdf`：讲解 PPT（20 页）。`slides/build_lean.js` 是生成脚本。
- `plots/`：Pareto 图和它们的数据（`pareto_points_*.json`）。主图是 `pareto-wtE.png`，首 token 等待的图是 `pareto-wtE-ttft.png`，模拟和 Roofline 的图是 `pareto-sim.png`。
- `results/wtE-json/`：端到端回放每个点的原始结果（每个请求的时间和 token 数，不含文本）。
- `results/wtE-means.json`：各配置各档的均值。`results/wtE-acct-*.txt`：服务端指标的 GPU 时间账。`results/wtE-tail-*.txt`：首 token 长尾和缓存命中差的拆分。
- `results/kbench/`：单个 kernel 的微基准。
- `results/q38sim*.json`：Roofline 和调度模拟的输出。`results/q38sim-capsweep.json` + `plots/pareto-capsweep.png`：模拟里把「服务端同时在跑的请求数上限」从 16 放到不限的扫描（128 棵时吞吐基本不动，每用户速度一路下降）。`results/wtR-workload/`：模拟用的会话树结构（只有长度和依赖关系）。
- `analysis/`：从结果算均值、画图、跑模拟的脚本。
- `scripts/arms/`：每个配置的启动参数定义。

## 重新生成

```bash
python3 analysis/pareto_chart.py plots/pareto_points_wtE.json plots/pareto-wtE.png   # Pareto 图（需要 headless Chrome）
python3 analysis/q38sim.py ops                                                       # 每类算子的时间和 Roofline
NODE_PATH=<含 pptxgenjs 的 node_modules> node slides/build_lean.js                    # PPT
```

## 没放进来的

集群上的启动和排队脚本、工作日志和调研笔记没有放进这个分支。结果文件里的集群路径和节点名换成了占位符（`$W`、`h100-node-*`）。
