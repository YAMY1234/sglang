# Qwen3.8-27B · 1×H100 80GB · 按并发的理论最佳配置

分支 `h100/qwen38-27b-integrated` = SGLang main@9c511c63 + 下面列出的移植提交。启动：`bash launch.sh c16`。

负载：cc-traces-weka 256k 构造的 agentic 轨迹。输入 ≤41k，p50/p90/p99 = 25k/38k/40k；token 加权共享 ≈80%；输出 250/500/600。
并发 = 同时在跑的会话树数。最终测量用 trace replay，即模型输出不接回下一轮（AgentX 的 stub 语义）。

## 1. 结论表

所有档位共用：FP8 权重、BF16 SSM state、FlashInfer GDN prefill 和 decode attention、`extra_buffer_lazy`、
`SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1`、NEXTN MTP 6 步 / 7 个 draft token、8k prefill 分块、`--mem-fraction-static 0.94`。

| 并发 | KV dtype | HiCache 主机层 | checkpoint | per-path cap | max-running | max-mamba-cache-size | 调度 |
|---|---|---|---|---|---|---|---|
| 1 | BF16 | 不开 | level 3 | 不设 | 4 | 48 | fcfs |
| 4 | BF16 | 不开 | level 3 | 不设 | 8 | 64 | fcfs |
| 8 | BF16 | 不开 | level 3 | 不设 | 12 | 80 | fcfs |
| 16 | BF16 | ratio 2（保险） | level 3 | 不设 | 16 | 96 | shortest-prefill-first |
| 32 | FP8 | 40 GB，write_back | level 3 | 不设 | 32 | 160 | shortest-prefill-first |
| 64 | FP8 | 64 GB，write_back，容器 ≥128 GiB | level 3 | 不设 | 32 | 160 | shortest-prefill-first |

## 2. 依据

### 2.1 checkpoint 和 per-path cap（待 i2 实测定稿）
- 2026-12-04 驻留检查（`results/raw/v0..v2`），K=16 个会话、模型输出**不接回**下一轮（trace replay 的语义）：
  - level 3（S4）命中 0.941，理想值 0.943。
  - level 2 **且没开** `--radix-cache-skip-decode-insert`（K3、K3+HiCache）命中 0.000。原因是请求结束时 checkpoint 落在 prompt+output 结尾，
    下一轮 replay 的 prompt 只和上一轮 prompt 共享前缀，那里没有 state。
- 这不是 level 2 本身的问题。qwen38-fn-rubin 的 agg 配置会同时开 `--radix-cache-skip-decode-insert`（本分支 7766c15f96 已移植，包括 MTP 路径）：
  - prefill 结束就在 prompt 结尾发布 checkpoint。输出超过 1 个 token 的请求结束时不再存 decode 结尾的 state，decode 也不往 radix tree 插入。
  - 每个运行中的请求只要 2 个 state slot（我们之前是 3 个）。
  - per-path cap 用 1：fn-rubin 的 Rust TreeCore 默认 `mamba_max_states_per_path = 1`，max-throughput 点（c120）的 HiCache 主机池也按 per-path 1 来分。
- 正在测（`exp/v2_l2skip.tsv`）：level 2 + skip-decode-insert + cap 1，对比 level 3（i1-*），c16 和 c32 两档，各测接回和不接回两种语义。
- O10b 的教训（level 3 加 cap 3 命中率 67% → 47%）来自随机边界的静态负载 A，和 append-only 的会话负载不同，要以 i2 的结果为准。

### 2.2 KV dtype 和 HiCache：c ≤ 16 只用显存，c ≥ 32 用 FP8 + HiCache

驻留检查，输出接回，命中率（理想 ≈0.95）：

| 会话数 K（需求 token） | S4：BF16，只用显存 | K3：FP8，只用显存 | K3 + HiCache 40 GB |
|---|---|---|---|
| 16（30 万） | 0.938 | 0.938 | 0.938 |
| 32（66 万） | **0.106** | 0.946 | 0.946 |
| 48（108 万） | 0.000 | **0.202**（测量 123 s） | **0.948**（测量 27 s） |

- c ≤ 16：数据集峰值需求 18.3 万 token，BF16 显存 KV 约 39–45 万（S4 实测 38.7 万），放得下。BF16 的 attention 比 FP8 快（O5），所以用 BF16。
- c ≥ 32：显存放不下，主机层是必需的。FP8 让显存和主机两层都减半。

### 2.3 HiCache 主机层多大（"HiCache ratio"）

`--hicache-ratio` 是主机 KV 池和显存 KV 池的比值（默认 2）；`--hicache-size` 直接给 GB，优先级更高。

理论上主机层应该装下该并发下的峰值工作集 W(c)，即 KV 加 checkpoint。按主机保留一份完整副本（inclusive）的保守假设估算，再大也没有收益。

| 并发 | 峰值 KV token（数据集，树内去重） | W(c)，FP8 KV | W(c)，BF16 KV | 建议 `--hicache-size` | 主机 / 显存 KV |
|---|---|---|---|---|---|
| 16 | 18.3 万 | 6.3 + 2.2 = 8.5 GiB | 11.9 + 2.2 = 14.1 GiB | 不需要（ratio 2 保险） | — |
| 32 | 42.5 万 | 14.6 + 6.8 = 21.4 GiB | 27.6 + 6.8 = 34.4 GiB | 40（FP8，已实测） | ≈1.3 |
| 64 | 106 万 | 36.4 + 17.6 = 54 GiB | 68.7 + 17.6 = 86 GiB | 64（FP8）/ 96（BF16） | ≈2.0（FP8）/ ≈3.0（BF16） |

checkpoint 按 level 3 不设 cap 的 p90 个数计：c=16 29 个，c=32 89 个，c=64 230 个，每个 0.0764 GiB。
显存 KV（0.94，160 个 state slot）实测：FP8 85.2 万 token（约 29 GiB，v1/v2 的 server_info）；BF16 约 45 万 token。
实测佐证：K3 + HiCache 40 GB 在 K=48（108 万 token）时测量耗时 27 s，和 K=32 的 16 s 按请求数线性增长，说明从主机搬回的开销可以忽略。

PCIe 不是瓶颈：
- 一次显存未命中的加载：2 万 token FP8 = 0.69 GiB，PCIe Gen5（25–50 GB/s）约 15–30 ms。重算同样的 2 万 token 约 1.5 s（O0：32k 前缀 + 5k 新 token 0.55 s，整段冷算 3.4 s）。
- prefill 受算力限制，每秒约 3 个请求，最多 2–4 GB/s，远低于链路带宽。
- 所以"极致性能"的 ratio 只由容量决定：主机层 ≥ W(c)。write_back（参考配方的选择）只在驱逐时写主机，D2H 流量最少。

### 2.4 Mamba 和 KV 的显存比例
- 每个 state slot 0.0764 GiB（BF16 SSM state），Replay SSM ring 固定 0.757 GiB。每个运行中的请求占 3 个 slot（lazy + skip-decode-lock）。
- `--max-mamba-cache-size` = 3 × max-running + 预留给 checkpoint 的 slot：c=1 48、c=16 96、c=32/64 160。
- 显存池约 40 GiB，Mamba 占比 = (slot 数 × 0.0764 + 0.757) / 40：c=1 11%，c=16 20%，c=32/64 32%。
- 可选（未实测）：`SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1`（需要 HiCache）把 checkpoint 只放主机。
  这时 slot 只需 3 × 32 + 8 = 104，Mamba 占比降到 22%，多出约 4 GiB 给 KV。

### 2.5 其余参数
- MTP 6/7：S4 在 c ≤ 16 都优于 3/4（c=16 总吞吐 38.8k vs 37.6k，接受长度 4.2）。c ≥ 32 还没测，3 步可能更好。
- max-running 32 封顶：GPU 受 prefill 算力限制，更多运行中的请求只会在 prefill 前排队，还要多占显存 KV。
- shortest-prefill-first：S3 在 c=16 总吞吐 +1%、TTFT P90 5.3 → 4.6 s；c=4 略差，所以只在 c ≥ 16 开。
- chunk 8192：O4（16k）只快约 1%，c=1 命中率 67% → 55%；O4h（32k）启动时 OOM。

## 3. 还没实测（按优先级）
1. 用数据集 replay 端到端跑 c32/c64 预设：HiCache + level 3 + FP8 KV。
2. host-only checkpoint（第 2.4 节）。
3. c ≥ 32 时 MTP 3 步 vs 6 步。
4. BF16 KV + 大主机层 vs FP8 KV（c=64）。
5. 分支里移植的参考优化：都默认关闭，开关见下面的移植表。
