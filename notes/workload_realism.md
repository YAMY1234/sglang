# Workload 真实性：真实负载的前缀共享结构，以及变体 B / C

> 2026-12-04。这一节只做了 CPU 分析，没有跑 GPU。
> 文中的"理论可命中比例"一律假设**无限缓存**：不驱逐，请求按顺序一个一个处理。它是上限，不是预测。
> 实测命中率和这个上限之间的差距，就是容量（KV 池、状态槽）造成的损失。

## 0. 结论速览

1. **真实负载的共享几乎都发生在同一个会话内部，而且是只追加（append-only）的前缀。**
   - 第 N 轮的 prompt = 第 N−1 轮的完整 prompt + 回复 + 工具结果。共享边界随轮次往后推，每轮只新增约 1–3k token。
   - 跨会话共享的只有 system prompt 和工具定义，大小从几 k 到约 28k token 不等。
   - compaction 或截断会让前缀断开。cc-traces 里，主 agent 约 8% 的轮次属于这种情况。
2. **"80% shared" 最站得住的解读：平均每个请求有 80% 的输入 token，是某个更早的请求已经发过的前缀。** 这也就是无限缓存下的理想前缀命中率。
   - **更新：用户的解读不同**，见 §10。用户认为 80% 是和**其他用户**共享的（system prompt、工具定义、共享上下文），会话内的复用另外叠加在上面。按这个解读做了变体 D。
   - 在 AgentX 的 cc-traces 中，只看输入 ≤41k 的请求，理想命中率是 **80.4%**，输入 p90/p99 为 37.9k/40.6k，和 PDF 吻合。
   - PDF 的输入分位数恰好等于 Uniform(8.75k, 41.25k)，像是"上下文线性增长到约 40k，然后 compaction"这样一个锯齿过程。
3. **A（随机边界）对 GDN 是最不友好的结构。** "level 3 是关键"这个结论主要建立在 A 上。
   - 在 B（固定前缀）和 C（多轮 agentic）上，level 2 ≈ level 3 ≈ 理想值。
   - 唯一例外是 C 在 D× 模式下（定义见 §4.1），level 2 每次会少命中一整轮。
   - 字面意义上的"8192 网格"在三个变体上都只能拿到 0.63–0.65。main 的 level 3 之所以接近理想值，靠的是 prompt 末尾、分叉点和 decode 每 256 token 各保存一个状态。
4. **到了 C，瓶颈变成了容量。**
   - 每个会话独占自己的上下文（各 lane 最长上下文平均约 30k），c 个会话的工作集 ≈ c × 30k token。
   - mem 0.90 时 KV 池只有 16.9 万 token，只装得下约 5–6 个会话。C 的测量计划里，c=8 的工作集约 26 万 token，c=16 约 48 万。
   - 所以在 C 上，c≥8 时 HiCache 或更大的 KV 池比 checkpoint 放在哪里更重要。SGLang 文档中 AgentX 的 Qwen3.x 配方普遍开启 HiCache，这一点和我们的结论一致。
5. **`--radix-cache-skip-decode-insert` 在三个变体上的理论代价都约等于 0。**
   - C 上的 level 3：D+ 为 0.7906，D− 为 0.7892，只差 0.14pp，详见 §6。
   - 它省下的状态槽（每个运行中的请求从 3 个降到 2 个）是净收益。
6. **变体 D（按用户的解读，§10）**：跨用户共享 0.80，加上会话内复用后理论命中约 0.93（level 3）。
   - 工作集在 c≤8 时都装得下 KV 池，c=16 时超出 26%。
7. **注意不要拿 H200 的结果比较。** "E5a 在 c=16 时命中 76%"来自那次意外跑在 **H200** 上的结果（243 个状态槽），它与模拟器算出的无限缓存上限 0.756 吻合。不能拿它和 H100 上的 E5b（0.670）比较，也不能据此认为 E5b 的移植有问题。H100 上的 E5a 还没有结果。

## 1. 来源对比

| 来源（许可） | 共享结构 | 输入 p50/p90/p99；输出 p50/p90 | token 级数据 | 理想命中 / 8192 网格 |
|---|---|---|---|---|
| **cc-traces-weka-062126-256k**（HF `semianalysisai/…`，Apache-2.0）：AgentX 的数据集，393 个 Claude Code 会话，68,266 个请求 | 会话内 append-only，主 agent 和 subagent 是两棵树；subagent 首个请求和主 agent 共享 system+tools（p50 27.7k，按 token 加权 77%）；compaction 断开 | 主 agent 135k/227k/252k，subagent p50 61k；主 agent 输出 483/2,835 | 没有文本；每 64 token 一个 hash_id，**只在会话内有效**；有时间戳 | 96.2% / 92.6%（level 3 为 96.0%） |
| 同上，只看输入 ≤41k 的请求（占 20.3%，90% 是 subagent） | 同上 | **17.0k/37.9k/40.6k；403/1,332** | 同上 | **80.4%** / 69.0%（level 3 为 77.2%，level 2 为 77.1%） |
| agentx-harness / InferenceX 回放客户端（GitHub，Apache-2.0） | 用会话内的 hash_id 合成 prompt；强制 cache-bust `first_turn_prefix`，所以**跨会话不会复用**；回复用录制内容合成后放进下一轮，**服务器生成的 decode token 永远不会被复用**（D×） | 和 trace 一样 | — | — |
| SGLang `docs/src/snippets/agentx/Qwen/*`（Apache-2.0） | 这是服务端配方，不是数据：普遍开启 `--enable-hierarchical-cache`、`extra_buffer_lazy`，`--mamba-track-interval` 设为 262144/1048576（等于关掉 decode 追踪）或 256，`--mamba-max-states-per-path 2/3`，以及 `--strip-thinking-cache` | — | — | — |
| **Mooncake FAST'25**（GitHub `kvcache-ai/Mooncake`，Apache-2.0）：Kimi 的线上流量，各 1 小时 | 512 token 一个全局 hash 块。conversation 只有 1 个根块；toolagent 有 3 个根块，各覆盖 46%、39%、15% 的请求 | conversation 6.9k/27.4k/85k，350/597；toolagent 6.3k/16.8k/61.7k，30/507 | 只有 hash 和时间戳 | conversation 37.4% / 24.0%；toolagent 57.1% / 15.8%（按请求看，命中比例的中位数是 82%）；synthetic 65.1% / 54.1% |
| **Qwen-Bailian**（GitHub `alibaba-edu/qwen-bailian-usagetraces-anon`，Apache-2.0）：阿里云百炼，2 小时 | 16 token 一块，带 parent 链接。coder trace 中 38.6% 是后续轮次，子请求**总是包含完整的父 prompt**；README Q1 说明应用会去掉 `<think>`（D×） | coder 4.5k/12.8k/14.4k，469/1,789 | 只有 hash 和时间戳 | coder 66.5% / 32.1%；traceB 53.8% / 0.4% |
| SGLang `bench_serving --dataset-name generated-shared-prefix`（Apache-2.0） | 每组一个固定 system prompt 加一个问题，也就是 B 的结构。默认 64 组 × 16 个请求，system 2048、问题 128、输出 256；`--gsp-num-turns` 可以做多轮 | 配置决定 | 合成数据 | 默认约 94% |

补充：

- **到达模式**：
  - cc-traces 两轮之间的思考时间 p50 2.4 s，p90 107 s；单次 API 时间 p50 7 s；一个会话内同时在跑的请求数 p50/p90/p99 = 2/6/16。
  - Mooncake 按时间戳开环到达，3.4–6.7 req/s。
  - Bailian coder 两轮间隔 p50 118 s。
  - AgentX 的并发数等于同时存活的会话树数；思考时间按录制的结束到开始间隔重放，全局空闲上限 10 s、trace 空闲上限 300 s；从轨迹的 25–75% 位置开始，每条 lane 先预热；测 30–60 分钟，`ignore_eos`。
- **数据下载**：所有原始数据都只放在 scratchpad 的 `datasets/` 目录，没有执行其中的任何代码。cc-traces 的 `traces.jsonl` 有 569 MB。
- **分析脚本**：`scratchpad/scripts/analyze_{cc,cc2,mooncake,bailian}.py`。

## 2. "80% shared" 怎么解读

| 解读 | 对应变体 | 每个请求的共享比例 | 依据 |
|---|---|---|---|
| R1：每个请求 = 某个 family 文档的前 80% + 20% 独有内容，边界随机 | A | 每个请求都正好是 0.8 | 字面理解，没有真实来源支持 |
| R2：固定前缀（system + 文档）+ 长度不一的独有后缀 | B | 每个请求不同，p10/p50/p90 = 0.72/0.80/0.87 | RAG、长文档问答、gsp |
| **R3：多轮 append-only，"共享" = 本请求重发的、之前已经发过的上下文** | C | 多数轮次约 0.95，会话开头和独立调用为 0–0.5，平均 0.80 | cc-traces 的 ≤41k 切片正好是 80.4%；Uniform 拟合；所有真实 trace 的主要共享都来自会话内 |

**推荐以 R3 为主，A/B 作为对照。** 三个变体都满足 Σshared/Σinput = 0.80，也都满足 PDF 的长度分位数（容差约 6%，见 §3）。区别在于共享边界的位置，以及共享发生在请求之间（A、B）还是会话内部（C）。

## 3. 三个变体

| | A（现状） | B（固定前缀） | C（多轮 agentic） |
|---|---|---|---|
| volume 路径 | `/results/workloads/w256_f4_s0.json`（未改动） | `/results/workloads/wB_fixedprefix_n256_k6_s0.json` | `/results/workloads/wC_agentic_s32_s0.json` |
| 结构 | `doc_f[:0.8L] + unique`，4 个 family | 6 个 family；`docs[f] = sys(4096) + doc_f`，前缀长度 S_f 固定；请求 = docs[f] + 独有后缀（≥1024） | 32 个会话，见下文 |
| 到达模式 | 闭环，c=1/4/8/16，按 rid 顺序，无思考时间 | 同 A，用的是同一个 `bench_client` | 闭环：每条 lane 是一个会话窗口，前一轮结束后立刻发下一轮；可选 `think_time`；并发数 = 会话数 |
| 每档测量的请求数 | 8/16/32/64 | 8/16/32/64 | 12/32/64/96（1×12、4×8、8×8、16×6） |
| 输入 p50/p90/p99 | 23,749 / 37,171 / 39,544 | 26,111 / 38,219 / 39,961 | 24,549 / 36,886 / 39,849 |
| 输出 p50/p90/p99 | 241 / 521 / 628 | 252 / 506 / 598 | 257 / 493 / 597 |
| 共享比例 | 0.800 | 0.800 | 0.800（D+）；只算 prompt 时为 0.790（D−） |

**B 的构造**（`make_requests_b`、`build_b`）：

- 先按 PDF 分位数抽出所有 L 和 O。
- family 前缀长度 S_f = scale × 输入分位数区间的中点。scale 从 0.50–1.30 中扫描，选让共享比例最接近 0.80 的值。
- 每个请求分配给满足 S_f ≤ L − 1024 的 family 中，S_f 最接近 0.8L 的那个。
- K=4 时共享比例最高只能到 0.785，所以用 K=6。
- 6 个 family 的前缀长度分别为 9,010 / 14,385 / 18,495 / 22,775 / 27,228 / 31,540。去掉重复的 sys 后，总共约 10.3 万个不同的 token（A 约 12.8 万）。
- 每个请求的共享比例 p10/p50/p90 = 0.72 / 0.80 / 0.87。

**C 的构造**（`make_sessions_c`、`build_c`）：

- **会话**：从 `start` 开始，后面接若干 `turn`。
  - `start` = sys（6144 token，所有会话共用）+ 任务描述或 compaction 摘要（3–6k，均匀分布）。
  - `turn` = 上一个带上下文的请求的 prompt + 它的输出 + 工具结果。工具结果服从 lognormal 分布，中位数 900，σ=1，上限 8192。
  - 上下文超过 cap（38.5k–41k，均匀分布）时触发 compaction，开始一个新的 `start` 段。
  - 每个会话在第 40 项之后的第一次 compaction 处结束。
- **`cold`** 是独立的一次性调用，没有共享前缀，长度按 PDF 分位数抽取。用二分加细扫描校准它的比例，使总共享比例 = 0.80。
- **对话模板**：轮次之间用 Qwen3.8 chat template 的 glue 连接，例如 `<|im_end|>\n<|im_start|>user\n<tool_response>\n…`，构建时会做 tokenize。
- **输出的处理**：
  - workload 文件里每一项都存了一段长度等于 output_len 的 stub 输出。
  - `bench_agentic` 默认用 `feed="live"`，把服务器**实际生成的 output_ids** 原样放进下一轮（token 完全一致，D+）。
  - `feed="stub"` 则用 stub 输出，对应 AgentX 的回放语义（D×）。
- **测量计划**（`w["plan"]`）：每个并发档用不同的会话，互不共享。窗口从会话中随机的一项开始。
  - 如果窗口的第一项是一个 `turn`，会先不计时地重放它所依赖的那一轮，用来重建上下文，类似 AgentX 的预热。
  - 每档只测 12–96 个请求，随机抽一次可能偏得很远：第一版的 c=1 切片共享比例是 0.957，c=16 是 0.740。
  - 所以现在每档从 400 次带种子的抽样中，选共享比例和平均输入最接近 0.80 / 25k 的那一次。结果四档的共享比例都是 0.800，平均输入 24.4k–25.2k（`summary["plan_stats"]`）。
- **结构统计**（真实 tokenizer）：
  - 共 1,551 个请求：`start` 73 个（占 token 的 2.1%），`turn` 1,257 个（83.1%），`cold` 221 个（14.8%，p_cold = 0.184）。
  - 每段平均 18.2 个 turn；每个 turn 新增 1,317 token（不含上一轮的输出）。
  - glue 长度分别为 3/7/7/9 token。
  - 每个请求的共享比例 p10/p25/p50/p90 = 0 / 0.86 / 0.95 / 0.99，和 cc-traces 的形状一致（p50 0.98，10.8% 的请求完全不命中）。

## 4. 理论可命中比例

### 4.1 定义

用模拟器 `workload.HitSim` 按块哈希逐个回放请求。

**命中策略**：

- (i) **ideal**：可以在任意 token 边界命中，相当于纯 attention 模型。
- (ii) **grid**：只能在 8192 的绝对倍数处命中，即"level 3 = 8192 网格"这种理解。
- (iii) **l3** 和 **l2**：按 main @9c511c6361 的代码规则模拟。
  - **l3**：
    - 每个 prefill chunk 存一个状态，网格从本请求自己的命中点开始算。
    - prompt 末尾存一个状态（对齐到 64）。
    - 分叉点（KV 命中但状态没命中的位置，`branching_checkpoint_depth`）存一个状态，并**替换**它所在 chunk 的那个 checkpoint。
    - decode 期间每 256 token 存一个状态（`mamba_track_interval`）。
  - **l2**：prefill 时只在分叉点存状态；请求结束时插入最后一个被追踪到的状态，最多 1 个（`_select_finished_checkpoint`）。
  - 命中长度等于 SGLang 报告的 `cached_tokens`（KV 会被截断到状态命中的位置）。

**decode token 的三种模式**：

- **D+**：decode token 被插入缓存，下一轮也原样重发（live 客户端，chat 模板保留 thinking，即 `preserve_thinking` 默认为 true）。
- **D−**：开了 `--radix-cache-skip-decode-insert`。prompt 末尾的状态在 prefill 结束时发布，decode token 不进缓存。
- **D×**：decode token 被插入缓存，但下一轮没有原样重发。对应 AgentX 回放、chat 重新渲染（tool call 由解析后的参数重新生成），以及百炼应用去掉 `<think>` 的情况。

**预热**：A/B 先预热每个 family 最长的共享前缀，和 `bench_client.warmup` 一致；C 只预热 sys。"冷"表示不预热。

### 4.2 结果（全部请求，无限缓存）

| 变体 | ideal（D+/D−） | grid 8192 | l3 D+ / D− / D× | l2 D+ / D− / D× |
|---|---|---|---|---|
| A 预热 | 0.800 | 0.642 | 0.753 / 0.753 / 0.753 | 0.712 / 0.712 / 0.712 |
| A 冷 | 0.780 | 0.625 | 0.734（三种模式相同） | 0.704（三种模式相同） |
| B 预热 | 0.800 | 0.632 | 0.798（三种模式相同） | 0.798（三种模式相同） |
| B 冷 | 0.785 | 0.617 | 0.779（三种模式相同） | 0.767（三种模式相同） |
| **C 预热** | **0.800 / 0.790** | 0.655 / 0.645 | **0.791 / 0.789 / 0.789** | **0.791 / 0.789 / 0.734** |
| C 冷 | 0.799 / 0.790 | 0.655 / 0.645 | 0.790 / 0.789 / 0.789 | 0.790 / 0.789 / 0.733 |

A 和 B 是单轮请求，下一个请求不会包含上一个请求的输出，所以 D+ = D− = D×。

**要点**：

- **A**：l3 比 l2 高 4pp，比 grid 高 11pp。在逐档实测中，c=1 时 l2 只有 0.196，l3 是 0.668，见 §5。
- **B**：l2 = l3 ≈ ideal。前缀边界固定，第一次遇到时就在分叉点存了状态。grid 只有 0.632。
- **C**：在 D+ 和 D− 下，l2 = l3，都接近 ideal。
  - D− 下只差 0.1pp，来自 64 对齐。
  - D+ 下差 0.89pp，有两个原因：输出末尾不足 256 的那一段没有状态；§6 讲的分叉点替换问题。
  - D− 本来就不缓存输出，所以它的 ideal 本身比 D+ 低 0.93pp。
  - D× 时 l2 会掉到 0.734：l2 在请求结束时保存的是最后一个 decode 追踪状态，而它落在下一轮不会重发的 token 里。于是下一轮只能命中分叉点，也就是上上轮末尾，每次少命中一整轮。
  - 把 `--mamba-track-interval` 设成很大的值（AgentX 配方里用的 262144），请求结束时保存的就是 prompt 末尾的状态，l2 D× 会回到与 l2 D− 相同的 0.789。这是从模拟器规则推出来的，需要在 GPU 上验证。
- 字面意义上的 8192 网格在三个变体上都只有 0.63–0.65。
- C 每个并发档切片的理论值（`summary["plan_theory_warm"]`）：

| c | ideal D+ / D− | grid | l3 D+ / D− | l2 D× |
|---|---|---|---|---|
| 1 | 0.800 / 0.787 | 0.651 | 0.796 / 0.786 | 0.708 |
| 4 | 0.800 / 0.790 | 0.660 | 0.789 / 0.789 | 0.727 |
| 8 | 0.800 / 0.790 | 0.655 | 0.791 / 0.789 | 0.741 |
| 16 | 0.800 / 0.791 | 0.642 | 0.790 / 0.790 | 0.742 |

## 5. 模拟器验证（A，逐档切片，累计缓存）

切片和 `modal_bench` 完全一致：先预热，然后 c=1/4/8/16 依次取 rid 0–7、8–23、24–55、56–119，缓存在各档之间保留。

| c | 模拟 l3 | E3（H100，63 个状态槽） | E5b（H100） | E5a（**H200**，243 个状态槽） | 模拟 l2 | E2（l2，H100） | 模拟 l3，chunk 4096 | E4 |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.668 | 0.668 | 0.668 | 0.668 | 0.196 | 0.196 | 0.728 | 0.728 |
| 4 | 0.641 | 0.652 | 0.652 | 0.652 | 0.488 | 0.374 | 0.724 | 0.673 |
| 8 | 0.732 | 0.619 | 0.669 | 0.737 | 0.667 | 0.433 | 0.756 | 0.596 |
| 16 | 0.756 | 0.599 | 0.670 | 0.760 | 0.736 | 0.150 | 0.765 | 0.511 |

- c=1 时，四个配置全部和模拟值**完全一致**。
- 容量不受限的 H200 在每一档都和模拟值吻合，误差在 ±0.011 以内（c=4 时实测略高，因为并发下 chunk 的起点不同）。
- 所以 H100 上的差距就是容量损失：c=16 时 E3 损失 0.157，E5b 损失 0.086，E4 损失 0.254。这和 E4 的结论"状态槽才是真正的瓶颈"一致。

## 6. `--radix-cache-skip-decode-insert` 的权衡

- **收益（实测）**：每个运行中的请求占的状态槽从 3 个降到 2 个（E3 是 5 个）。
  - c=16 时，E5b 比 E3 的命中率高 0.599 → 0.670，吞吐高 0.562 → 0.630 req/s。
  - H100 上 E5a 和 E5b 的直接对比还没有，E5a 正在 H100 上重跑。
- **代价（理论，无限缓存）**：
  - A 和 B：**0**。都是单轮请求，下一个请求从来不重发上一个请求的输出。
  - C：ideal 下 D+ 比 D− 高 0.93pp（0.7995 vs 0.7902），这部分就是输出 token，约占 prompt token 的 1%。
  - 但在 main 的 l3 下，D+ 和 D− 实际几乎打平（l3 D+ 0.7906 vs D− 0.7892）。原因：D+ 时上一轮的 decode token 也在 KV 里，于是分叉点落在本轮 prefill 的最后一个 chunk 里，**替换掉了本轮 prompt 末尾的 checkpoint**；如果本轮输出又没有跨过 256 的边界，下一轮就会少命中一整轮。
  - 在真实 tokenizer 构建的 C 上逐个请求比较：D+ 在 994 个请求上多命中，在 182 个请求上少命中，合计多 56,192 token，占全部 3,831 万 prompt token 的 0.15pp。
  - D× 时 decode token 本来就用不上，所以代价也是 0。
- **可以改进 SGLang 的地方**：在 level 3 下，分叉点和 prompt 末尾**两个都保存**，不再互相替换。按模拟，这样 C 上 l3 D+ 能从 0.7906 提到 0.7955，ideal D+ 是 0.7995（`scratchpad/scripts/real_extra.py`）。代价是每条路径多存一个状态。
- **结论**：在 1×H100 状态槽这么紧的情况下，skip-decode-insert 是净收益，在 C 上也是。真正需要 decode token 的情况是"输出很长（几千 token）而且下一轮原样重发"，比如 cc-traces 的主 agent（输出 p90 2,835）。PDF 的输出最多 600，不属于这种情况。
- **需要留意**：main 的 level 2 有 `_defers_checkpoint`，prompt 末尾的状态可能根本不会被发布。所以 skip-decode-insert 只应该和 level 3 一起用；和 level 2 组合时要先验证。

## 7. 对当前分析和优化的影响

1. **"level 3 是关键"只对 A 成立。** 在 B 和 C 上，level 2 已经能达到理论值（C 在 D× 下除外）。所以"放置问题（H2）"的重要性取决于 workload，结论里应该写明是基于 A 得出的。
2. **"8192 网格"这个心智模型不对。** main 的 level 3 还会在 prompt 末尾、分叉点和 decode 每 256 token 处存状态，所以 A 的 level 3 是 0.753，比 grid 的 0.642 高。E4 把 chunk 缩到 4096 的收益只在 A 上存在。
3. **mem fraction 和容量**：
   - A 和 B 的共享集合是常数（约 10–13 万 token）。增大 KV 池和状态池时，收益会在共享集合装下之后饱和。
   - C 的共享集合随并发线性增长：c 个会话约 30k×c 个 token（按各 lane 最长上下文相加），还要再加 c 个"会话末尾状态"。
     - c=4 时 13.0 万 token，装得下。
     - c=8 时 26.2 万 token，超过 16.9 万的 KV 池。
     - c=16 时 48.1 万 token，而且还要 16 个缓存状态 + 32–48 个运行中请求的状态，超过 63 个槽。
   - 所以在 C 上，c≥8 的命中率会离 0.79 的上限很远，主要的杠杆会是 HiCache（主机内存）、更大或 FP8 的 KV 池，以及每个请求占更少的槽（skip-decode-insert、lazy、skip-lock）。
   - 另外，A 在 c=16 时 16 个请求共享 4 个前缀，KV 的实际占用远小于 C，所以 **A 在 c=16 的吞吐会高估真实负载**。
4. **skip-decode-insert**：见 §6。建议保留，并在 C 上实测验证。
5. **`--mamba-track-interval`**：
   - 在 D+ 下，decode 追踪能带来的收益很小（D+ 和 D− 在 l3 下打平），但每条路径要多占状态。
   - 在 D× 下它对 l2 是有害的（见 §4.2）。
   - AgentX 的配方把它设成 262144 或 1048576，原因很可能就是这个。值得在 C 上试一下。
6. **E5b 在 c=16 时停在 0.670**，是因为 63 个状态槽不够用（模拟上限是 0.756），不是移植出错。见 §0 第 6 条。

## 8. GPU 运行计划（交给主会话执行）

### 8.1 需要的 `modal_bench.py` 改动

B 只需要把 workload 路径做成参数；C 还需要换客户端。

```python
# 1) sglang_image(): .add_local_python_source("workload", "bench_client", "profile_client", "bench_agentic")
# 2) _bench(..., workload: str = WORKLOAD, feed: str = "live"); bench_main / bench_skipins / bench pass them through
#    (local entrypoint: --workload /results/workloads/<name>.json --feed live|stub)
with open(workload) as fh:
    w = json.load(fh)
agentic = w.get("spec", {}).get("variant") == "C"
if any(x for x in levels.split(",")):
    out["warmup"] = asyncio.run((bench_agentic if agentic else bench_client).warmup(url, w))
for c in [int(x) for x in levels.split(",") if x]:
    if agentic:   # one session window per lane, from w["plan"][str(c)]; c must be in {1, 4, 8, 16}
        lvl = asyncio.run(bench_agentic.run_level(url, w, bench_agentic.level_requests(w, c), c, feed=feed))
    else:
        n = LEVELS.get(c, 4 * c)
        lvl = asyncio.run(bench_client.run_level(url, w, reqs[off : off + n], c))
        off += n
    ...
if probe and not agentic:  # prefix_probe uses prompt_ids(); B is fine, C has no flat prompts
    ...
```

- `bench_agentic.run_level` 返回的键和 `bench_client.run_level` 相同，`summary` 也是由 `bench_client.summarize` 生成的，所以 `analyze.py` 和 dashboard 不需要改。另外多了两个键：`feed` 和 `warmup`。
- C 的请求里 `ideal_cache_hit_rate` 的计算方式：live 模式用 `shared_len`（D+），stub 模式用 `shared_len_prompt`。按现在的计划，每档的这个值是 0.80（live）或约 0.79（stub）。
- volume 上的 C 文件已经用 `replan` 更新过每档的计划，主会话直接用即可。
- HiCache 那一组需要更多主机内存：`GPU_KW` 里的 `memory=65536` 要调大，例如 `--hicache-size 40` 时要调到 131072。

### 8.2 建议的运行（按优先级；每次约 $1，H100 一次只跑一个）

先设好 `L3="--hybrid-cache-checkpoints-level 3 --mem-fraction-static 0.90 --mamba-radix-cache-strategy extra_buffer_lazy"` 和 `SK="SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1"`。

| # | label | workload | 命令要点 | 要回答的问题 |
|---|---|---|---|---|
| 1 | `c-e5b-live` | C | `--image skipins --server-args "$L3 --radix-cache-skip-decode-insert" --env "$SK"` | 当前最好的配置在真实负载上表现如何 |
| 2 | `c-e5a-live` | C | `--server-args "$L3" --env "$SK"` | 和 #1 对比，看多轮场景下 skip-decode-insert 的真实代价 |
| 3 | `c-e5a-l2` | C | 去掉 `$L3` 中的 `--hybrid-cache-checkpoints-level 3`（默认就是 level 2，和 E2 一样） | 在 C 上 level 2 是否 ≈ level 3（理论上是） |
| 4 | `b-e5b` | B | 和 #1 同样的参数 | 固定前缀下的表现 |
| 5 | `b-e5a-l2` | B | 和 #3 同样的参数 | 在 B 上 level 2 ≈ level 3 |
| 6 | `c-e5a-hicache` | C | #2 再加 `--enable-hierarchical-cache --hicache-size 40 --hicache-write-policy write_back --hicache-io-backend kernel --hicache-mem-layout page_first`（参照 AgentX 的 qwen3.8-flash-next 配方），需要先调大容器内存 | c≥8 时容量是不是瓶颈 |
| 7（可选） | `c-e5a-stub` | C | #2 再加 `--feed stub`，同时用和不用 `--mamba-track-interval 262144` 各跑一次 | AgentX 语义（D×），以及 §4.2 中关于 track interval 的推断 |
| 8（可选） | `c-e0` | C | 默认参数 | C 上的 baseline |

命令示例：

```
cd wt && modal run modal_bench.py::bench --label c-e5b-live --image skipins \
  --workload /results/workloads/wC_agentic_s32_s0.json \
  --server-args "--hybrid-cache-checkpoints-level 3 --mem-fraction-static 0.90 --mamba-radix-cache-strategy extra_buffer_lazy --radix-cache-skip-decode-insert" \
  --env "SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1"
```

**预期**：

- C 在 c=1 和 c=4 时命中率应该接近理论值 0.79。
- c=8/16 时会因为 KV 不够而明显下降，#6 应该能把它拉回来。
- B 在各档都应该接近 0.80。

**花费**：前 5 项约 $5–6，全部 8 项约 $8–10。

## 9. 待确认的问题

下面四个问题已经有了答复：

1. "80% shared" 是什么意思？
   - **答复**：是和其他用户共享的部分，会话内的复用另外叠加，所以理论命中高于 80%。用户也承认确切含义仍不清楚。
   - 据此做了变体 D（§10），假设都写在那一节里。
2. 客户端是 live 还是 stub？
   - **答复**：两种都测。主会话已经排了 `c-e5a-stub`。
3. 要不要模拟思考时间？
   - **答复**：暂时不模拟。
4. HiCache 在不在优化范围内？
   - **答复**：在。主会话已经排了 `c-e5a-hicache`。

## 10. 变体 D：按用户的解读，80% 是跨用户共享

### 10.1 解读与假设

**用户的解读**（问过其他人，但用户也承认确切含义仍不清楚）：

- 每个请求平均有 80% 的输入 token 是和**其他用户**的请求共享的，比如共同的 system prompt、工具定义、共享上下文。
- 在这之后，每个用户的 agent 各自发散。
- 用户自己会话内的早先轮次还能在此之上复用，所以理论命中率高于 80%。

**D 采用的明确假设**：

1. **"跨用户共享"的定义**：每个请求都以 K=4 个跨用户前缀之一开头，前缀 = 全局 sys（2048 token）+ 该 agent 的 body（工具定义和共享上下文）。
   - 请求的 `xshared_len` 就是这个前缀的长度。
   - 指标为 Σxshared_len / Σinput_len（按 token 加权，与 A/B/C 的口径一致），要求**每个并发档实际测量的请求**和整个文件都约等于 0.80。同时也报告按请求平均的值。
2. **会话的组成**：一个会话是一个用户的一串 agent 任务。
   - 每个任务段从 sys + body_k + 一段较短的独有任务消息（0.5–2.5k）开始。
   - 之后像 C 一样只追加：每轮加上输出和工具结果，工具结果服从 lognormal 分布，中位数 900。
3. **任务段的两种结束方式**：
   - 任务完成：每轮以概率 q_end 结束，下一个任务随机换一个 agent 前缀。
   - compaction：上下文将超过约 40k（38.5–41k）时触发，同一个 agent 接着用一段独有摘要（2–4k）重新开始。
4. **前缀长度和校准**：
   - 前缀长度 = PDF 输入分位数在 (k+0.5)/K 处的值减去 δ。
   - (δ, q_end) 在固定网格上联合校准，目标是跨用户共享 0.80 加上输入分位数。校准在构建时完成，可以复现。
5. **其他**：没有 cold 请求；输出分布和 PDF 一致。
6. **预热**：除了 sys，还会预热 4 个 agent 前缀。理由是它们被很多用户共享，在生产中一直是热的，这和 A/B 预热 family 前缀是同一个道理。
   - `bench_agentic.warmup` 遇到 D 时会自动这样做，这是对它唯一的改动，C 的路径不受影响。
   - 不预热的话，c=1 和 c=4 会混进冷启动：理论 ideal 只有 0.88，而不是 0.92–0.93。

### 10.2 张力和取舍

- 一个任务越长，跨用户共享的比例越低，因为它等于 S/(S+U)。
- 平均输入 25k、跨用户共享 80%，意味着每个请求平均只有约 5k 独有 token。按 C 的每轮增长（约 1.8k）算，一个任务平均只能跑约 3 个请求（q_end ≈ 0.28）。
- **如果任务段只靠 40k compaction 来结束**（即 q_end=0），只有两种选择（`scratchpad/scripts/d_tradeoff.py`）：
  - 保持 PDF 分位数（误差 ≤6%）：跨用户共享最多只能到 **0.49**。
  - 让共享达到 ≥0.78：p50 会变成 **33.9k**，比 PDF 高 36%。
- **D 的选择**：把"任务完成"作为任务段的主要结束方式，compaction 仍然保留在约 40k 处，只有最长的前缀会碰到它。
- **代价**：任务很短，每段约 3.1 个请求。作为对比，cc-traces 里一个 subagent 组平均有 23 个请求。
  - 不过 cc-traces 中输入 ≤41k 的请求，大多正是 subagent 轨迹的前几轮：subagent 首个请求输入 p50 为 33k，其中 77% 是 system+tools。这和 D 的形状一致。

### 10.3 统计（真实 tokenizer，`/results/workloads/wD_xshared_k4_s32_s0.json`）

| 项目 | 值 |
|---|---|
| volume 路径 | `/results/workloads/wD_xshared_k4_s32_s0.json`（31.5 MB，紧凑 JSON），摘要在同目录的 `.summary.json` |
| 结构 | 32 个会话（用户），847 个请求 |
| 跨用户前缀 | 4 个，长度 9,500 / 17,000 / 24,812 / 32,938 token（都包含共用的 sys 2,048）；每个前缀被 28–30 个会话用到 |
| 校准结果 | δ = 4250，q_end = 0.28 |
| 请求构成 | 任务开头 249 个（占 token 的 26.3%）；compaction 后重开 24 个（3.7%）；turn 574 个（70.0%） |
| 任务段 | 每段平均 3.1 个请求；每个 turn 新增 1,376 token |
| 输入 p50/p90/p99 | 25,347 / 36,360 / 39,433（p90 比 PDF 低 4.3%） |
| 输出 p50/p90/p99 | 258 / 496 / 594 |
| **跨用户共享（按 token 加权）** | 整个文件 **0.798**；c=1/4/8/16 各档分别为 **0.803 / 0.798 / 0.800 / 0.801** |
| 跨用户共享（按请求平均） | 0.792；每个请求的 p10/p50/p90 = 0.54 / 0.85 / 0.95 |
| 加上会话内复用后的共享（= ideal D+） | 0.940 |

**理论命中**（无限缓存）：

- 整个文件那一行只预热 sys。
- 各档那几行模拟的是 bench 实际发送的顺序（`bench_sequence_theory`）：先预热 sys 和 4 个前缀，缓存在各档之间保留。
- D× 的 ideal 和 D− 相同。

| | ideal D+ / D− | grid 8192 D+ / D− | l3 D+ / D− / D× | l2 D+ / D− / D× |
|---|---|---|---|---|
| 整个文件 | 0.937 / 0.929 | 0.829 / 0.825 | 0.929 / 0.926 / 0.926 | 0.927 / 0.924 / **0.881** |
| c=1 | 0.932 / 0.924 | 0.812 / 0.812 | 0.925 / 0.923 / 0.923 | 0.925 / 0.923 / 0.894 |
| c=4 | 0.920 / 0.911 | 0.824 / 0.824 | 0.916 / 0.909 / 0.909 | 0.916 / 0.909 / 0.852 |
| c=8 | 0.943 / 0.935 | 0.843 / 0.837 | 0.937 / 0.934 / 0.934 | 0.937 / 0.934 / 0.894 |
| c=16 | 0.947 / 0.940 | 0.840 / 0.830 | 0.942 / 0.938 / 0.938 | 0.942 / 0.938 / 0.890 |

**工作集与 KV 池（mem 0.90 时 16.9 万 token）**：

- 工作集 = 该档用到的不同前缀（sys 只算一次）+ 每条 lane 窗口内最大的独有上下文（prompt + 输出 − 前缀）之和。
- 用 `d_working_set` 计算。

| c | 用到的前缀 | 前缀 token | 各 lane 独有上下文之和 | 合计 | 占 KV 池 | 对比：C 的工作集 |
|---|---|---|---|---|---|---|
| 1 | 2 | 39,764 | 10,631 | 50,395 | 30% | 38,538 |
| 4 | 4 | 78,106 | 54,052 | 132,158 | 78% | 129,609 |
| 8 | 4 | 78,106 | 72,786 | 150,892 | 89% | 261,703 |
| 16 | 4 | 78,106 | 134,312 | **212,418** | **126%** | 481,059 |

### 10.4 对分析和优化的影响

1. **D 的理论命中约 0.93**（level 3），比 A（0.753）和 C（0.79）都高，因为会话内复用叠加在 80% 的跨用户共享之上。实测能到多少，主要取决于容量。
   - **KV 池**：c≤8 时工作集不超过 15.1 万，装得下 16.9 万的 KV 池；c=16 时为 21.2 万，超出 26%。C 在 c=16 时要 48.1 万。
   - **状态槽**：c=16 时需要 16 个会话末尾状态 + 4 个前缀末尾状态 + 32–48 个运行中请求的状态，共 52–68 个，而状态槽只有 63 个，偏紧。
   - 所以在 D 上，skip-decode-insert（每个请求占 2 个槽）和 lazy / skip-lock 依然重要。HiCache 的作用比在 C 上小，主要体现在 c=16。
2. **level 2 和 level 3**：在 D+ 和 D− 下两者基本相等。D× 下 level 2 低 3–6pp：每个任务段从第三个请求起，每次都少命中一整轮。这和 C 的情况相同，所以 stub 跑法对 level 2 不利。
3. **8192 网格只有 0.83**：前缀长度 9.5k–33k，不落在 8192 的倍数上，损失约 10pp。main 的 level 3 能拿回大部分。
4. **skip-decode-insert 的代价**：ideal 下 D+ 比 D− 高 0.8pp，level 3 下高 0.3pp（整个文件）。
5. **bench 结果怎么读**：
   - `modal_bench` 汇总里的 `ideal_cache_hit_rate`，对 D 来说是**包含会话内复用**的值：live 模式下各档为 0.93 / 0.92 / 0.94 / 0.95，stub 模式下为 0.92 / 0.91 / 0.94 / 0.94。
   - 跨用户共享 0.80 不在 bench 的汇总里，需要用 workload 文件里的 `xshared_len` 按 rid 计算。
6. **预热**：`bench_agentic.warmup` 遇到 D 时会预热 4 个前缀（多做约 8.4 万 token 的 prefill）。如果不预热，c=1 和 c=4 的理论 ideal 会降到 0.88，因为前缀第一次出现时是冷的。

**GPU 命令示例**（E5a 配置，live 模式；加 `--feed stub` 即为 D× 语义）：

```
cd wt && modal run modal_bench.py::bench --label d-e5a-live \
  --workload /results/workloads/wD_xshared_k4_s32_s0.json \
  --server-args "--hybrid-cache-checkpoints-level 3 --mem-fraction-static 0.90 --mamba-radix-cache-strategy extra_buffer_lazy" \
  --env "SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1"
```

**还没解决的问题**：

- "80%" 的确切含义仍待确认。
- D 里 K=4、任务段平均 3.1 个请求、"任务完成"作为主要的段结束方式，这些都是假设，不是从数据里测出来的。

## 11. 变体 D2：用户澄清后的定义（2026-12-04）

### 11.1 定义

用户澄清了 "80% shared" 的含义：

- 数字来自真实的 agentic trace，对**所有请求**取平均：每个请求输入里能和别的请求共享的比例，平均是 80%。
- 共享有两部分：
  - 所有对话共用的系统提示（含工具定义），单这一部分约占一个请求的 60%–70%；
  - 同一对话里更早的轮次。
- 所以 80% 不是"全部来自系统提示"，而是两者合计后的平均。

D2 按这个定义构造，复用 D 的会话生成器（`make_sessions_d`），只换校准目标：

| 项目 | D（旧解读） | D2（本次） |
|---|---|---|
| 80% 指什么 | 跨用户共享（按 token 加权） | 系统提示 + 自己的历史，**按请求平均** |
| 共享前缀个数 | 4 个 agent 前缀 | **1 个系统提示**，所有对话共用 |
| 系统提示占比 | 约 80% | 60% / **65%** / 70% 三档 |
| 包含会话内复用后的共享 | 约 0.94 | **0.80**（就是校准目标） |

- 每个请求的"共享"按 D+ 计：系统提示 + 上一轮完整 prompt + 上一轮输出（原样回传时）。D− 把上一轮输出算作新内容，差别不到 1 个百分点，因为输出只有 250–600 token。
- 校准在构建时完成，网格搜索 4 个旋钮：系统提示长度、每轮"任务完成"的概率 q_end、工具结果大小（lognormal，σ=1，上限 16k，调中位数）、任务消息长度。目标是按请求平均的系统提示占比 = 目标档、总共享 = 0.80，并保持 PDF 的输入分位数。
- 每档并发实际测量的那批请求，也单独挑过窗口，让它们的按请求平均共享同样在 0.80 附近。
- 到达方式和 C/D 相同：闭环，`concurrency` 条 lane，每条 lane 按顺序重放一个会话窗口，没有思考时间。预热时把系统提示整段先算一遍（生产里它一直是热的）。

**这个定义带来的必然结果**：平均输入约 25k、平均 20% 是新内容，意味着每个请求平均要带约 5k 新 token。所以工具结果很大（每轮新增约 6.7k），一个任务段只能跑约 2.5 个请求就碰到 4 万上限，然后压缩上下文重开。这是 PDF 的数字和"系统提示占 60%–70%"这两个条件放在一起后算出来的，不是另加的假设。

### 11.2 统计（真实 tokenizer）

| 项目 | sys60 | **sys65（主用）** | sys70 |
|---|---|---|---|
| 文件 | `wD2_sys60_s32_s0.json` | `wD2_sys65_s32_s0.json` | `wD2_sys70_s32_s0.json` |
| 系统提示长度 | 14,500 | 16,500 | 18,000 |
| 校准结果（q_end / 工具中位数 / 任务消息） | 0.06 / 6000 / 2–8k | 0.14 / 6500 / 2–8k | 0.10 / 9000 / 1–4k |
| 请求数（32 个会话） | 826 | 800 | 787 |
| 输入 p50 / p90 / p99 | 25,022 / 37,162 / 39,491 | 24,812 / 37,175 / 40,129 | 25,096 / 37,643 / 39,589 |
| 输出 p50 / p90 / p99 | 256 / 494 / 604 | 261 / 492 / 592 | 247 / 511 / 605 |
| **总共享，按请求平均（D+）** | **0.799** | **0.799** | **0.799** |
| 系统提示占比，按请求平均 | 0.601 | 0.652 | 0.701 |
| 总共享，按 token 加权（D+ / D−） | 0.793 / 0.785 | 0.790 / 0.783 | 0.778 / 0.772 |
| 系统提示占比，按 token 加权 | 0.555 | 0.614 | 0.662 |
| 每段请求数 / 每轮新增 token | 3.19 / 6,143 | 2.55 / 6,692 | 2.36 / 8,387 |

各档并发测量的那批请求（sys65）：按请求平均的总共享为 0.799 / 0.801 / 0.799 / 0.798（c=1/4/8/16），系统提示占比都是 0.652 左右。

**按 token 加权反而略低于按请求平均**（0.79 对 0.80）。之前我猜按 token 算会更高，在这个构造里不成立：长请求之所以长，往往是因为刚带进来一大段工具结果，新内容多，共享比例反而低。所以这里的理想命中上限约为 0.79（按 token 计，服务端统计的就是这个口径）。

### 11.3 理论命中（无限缓存，按 bench 实际发送顺序，sys65）

| c | ideal D+ | level 3 D+ | level 3 D−（=stub） | 8192 网格 D+ | level 2 stub |
|---|---|---|---|---|---|
| 1 | 0.783 | 0.780 | 0.777 | 0.659 | 0.708 |
| 4 | 0.798 | 0.795 | 0.789 | 0.703 | 0.677 |
| 8 | 0.792 | 0.784 | 0.784 | 0.699 | 0.692 |
| 16 | 0.790 | 0.783 | 0.782 | 0.695 | 0.687 |

- level 3 几乎拿满理论上限（差不到 1 个百分点）；只有 8192 网格的状态存档会少约 9 个百分点，因为系统提示 16,500 不在 8192 的整数倍上。
- stub 回传（D−）在 level 3 下和 live 几乎一样；level 2 下少约 10 个百分点，和 C/D 的结论一致。

### 11.4 工作集与显存

工作集 = 系统提示（只存一份）+ 每条 lane 窗口内最大的独有上下文之和：

| c | sys60 | sys65 | sys70 | 对比：bf16 权重 KV 池 16.9 万 | 对比：FP8 权重 KV 池 35.0 万 |
|---|---|---|---|---|---|
| 1 | 38,625 | 38,606 | 38,102 | 23% | 11% |
| 4 | 108,257 | 95,249 | 97,951 | 56% | 27% |
| 8 | 186,547 | 172,004 | 179,916 | **102%** | 49% |
| 16 | 367,784 | 333,281 | 324,683 | **198%** | **95%** |

- bf16 权重下，c=8 就开始装不下，c=16 需要两倍的 KV 池；这和 C 上实测 c=8/16 命中率塌掉的现象一致。
- FP8 权重（O3b）下 c=16 刚好装得下（95%），没有余量；再加 FP8 KV 或主机内存扩展（HiCache）才有余量。
- 所以在 D2 上，容量类优化（FP8 权重、FP8 KV、HiCache、更小的状态）的价值会比在 A 上大得多，需要在 D2 上重新评估。

### 11.5 复现

```
cd wt
modal run build_workloads.py --variants D2                       # sys65
modal run build_workloads.py --variants D2 --sys-share 0.60      # sys60
modal run build_workloads.py --variants D2 --sys-share 0.70      # sys70
# 跑 bench（还没跑）：
modal run modal_bench.py::bench --label d2-<config>-live --workload /results/workloads/wD2_sys65_s32_s0.json \
  --server-args "..." [--feed stub]
```

- 新增函数：`d2_stats`、`calibrate_d2`、`d2_level_plan`、`build_d2`、`summarize_variant_d2`；`make_sessions_d` 新增了任务、摘要、工具三个参数（默认值不变），`build_d` 的 token 生成提取成 `_materialize_d`。D 的构建结果逐字节不变（用假 tokenizer 对比了 sha256）。
- `modal_bench` 把 D2 当作多轮负载；`bench_agentic.warmup` 对 D2 预热整段系统提示。
- 单元测试新增 3 项（共 19 项）：校准目标、所有请求共用同一段系统提示且逐轮追加、用假服务器跑通客户端和预热。
- 摘要（含上面所有统计）：`results/workloads/wD2_sys{60,65,70}_s32_s0.summary.json`；完整负载文件在 volume `wt-yangmin-results` 的 `workloads/` 下（37–48 MB）。

## 12. 变体 R：直接回放真实 Claude Code 轨迹（2026-12-04）

**来由。** 另一个会话转达了用户的决定：最终的基线和优化组合，用评测数据集 `semianalysisai/cc-traces-weka-062126-256k` 里的真实轨迹回放来测，不再只拟合分布（"方案二"）；"80%" 按定义"甲"理解，即**按 token 加权**、只要前缀被更早的请求发过就算共享（包括自己的历史）。这和用户直接告诉我的"按请求平均"（D2 用的定义）不同，**还需要用户确认**。R 先按"甲"构建，只用 CPU，还没上 GPU。

### 12.1 数据和回放语义

- 393 条轨迹，68,266 个模型请求（主代理 28,444，子代理 39,822）。每个请求给出 `in`、`out` 和提示的 64-token 块哈希 `hash_ids`。
- 哈希是**链式**的：同一位置的哈希相同，就说明前缀完全相同。在 1 万多个请求上验证过：一旦出现第一个没见过的块，后面不会再有见过的块。所以"已经被更早的请求发过的前导块数 × 64"，正好就是无限大 radix 缓存的命中量。
- 哈希的作用域是单条轨迹（`hash_id_scope: local`），不同用户之间没有共享。AgentX/aiperf 也是这么处理的。
- 还原提示时，每个哈希对应语料池里固定的 64 个真实文本 token（偏移 = blake2b(种子, 轨迹 id, 哈希) mod 池长），拼起来后截到 `in`。和 aiperf 的 weka 语义一样，服务器看到的前缀结构与原轨迹完全一致。
- 回放用存根语义：下一个请求里的"上一轮输出"是轨迹记录的块（缩短到映射后的输出长度，见 12.2），服务器自己生成的 token 不会回填。轨迹给的是块哈希，不是文本，所以做不了 live 模式。

### 12.2 选样（`workload.r_select`，按种子确定）

1. **输出长度按排名映射**：每个请求在真实输出分布里的位置保持不变，换成 PDF 输出分布（50 / 250 / 500 / 600 / 640）在同一位置的值。排名在所有输入 ≤41k 的请求中计算；轨迹自己的输出是 p10/p50/p90/p99 = 101 / 403 / 1332 / 2413。发请求时用 `ignore_eos`，长度精确。
2. **历史回复同步缩短**（2026-12-04 按用户确认的方向）：
   - 如果请求 r 紧接在请求 p 的提示之后（r 的已见前导块恰好到 p 的最后一个完整块为止，r 的提示 = p 的提示 + p 的回复 + 新内容），就把 p 的回复里超出映射长度的部分从 r 的提示中删掉，即 `[p.in + 映射输出, p.in + min(p.out, r.in − p.in))`。
   - 这次删除以"删除起点所在块的链式哈希"为键。之后凡是含有同一块的提示（同一段历史），都删掉同一段，所以共享的内容缩短得完全一致。
   - 数据里 88% 的相邻请求满足 `r.in ≥ p.in + p.out`，说明回复是原样放进下一轮的；另外 12% 回复只放进去一部分（推理内容被去掉），就只删放进去的那部分。
3. **只保留缩短后输入 ≤ 41,000 的请求**，这是服务的上下文预算。
4. **按缩短后的长度分段抽稀**，让分位数对上 PDF：[0, 25k) 占 50%，[25k, 38k) 占 40%，[38k, 40k) 占 9%，[40k, 41k] 占 1%。段内保持轨迹自己的长度形状，保留概率分别为 0.72 / 0.90 / 1.00 / 0.27。
5. **`shared_len` 只对保留下来的请求、在缩短后的提示上计算**，也就是服务器真正收到的内容。

共享率没有做任何拟合，按 token 加权约 0.80 是数据自己给出的。

| 保留集（11,259 个请求，352 条轨迹） | 值 |
|---|---|
| 输入 p10 / p50 / p90 / p99 | 2.4k / 24.5k / 38.0k / 40.0k |
| 输出 p50 / p90 / p99 | 245 / 497 / 602 |
| 理想命中，按 token 加权 | **0.814** |
| 理想命中，按请求平均 | 0.510 |
| 一个 token 都不共享的请求 | 45.1% |
| 每个请求的新 token 平均数 | 3.7k |
| 子代理请求占比 | 90.6% |

按请求平均只有 0.51，原因是近一半请求是短的旁路调用或新开的子代理，什么也不共享。这些请求很短，所以按 token 加权仍然是 0.81。

### 12.3 每档并发的计划（`workload.r_level_plan`）

- 每条 lane 回放一条轨迹里连续的若干个保留请求：并发 1 是 12 个，4/8 是 8 个，16 是 6 个。主代理和子代理按轨迹时间顺序串行发出，think time 为 0。
- 同一档内各 lane 用不同的轨迹，不同档之间也不重复用轨迹，避免后一档命中前一档留下的缓存。
- 开始计时前，先把每个窗口的"提供者"预填一遍，不计入测量，每次只生成 1 个 token。提供者是指窗口里请求本该命中的、窗口开始之前的那些请求，每个窗口最多 4 个。
  - 验证过：在这种预热下，窗口内每个请求的理想命中和在整条轨迹历史下的理想命中完全相等。
- 选窗口时，并发 1 穷举所有窗口，其余各档从 2000 次随机抽样里选，都取最接近 PDF 的一组（理想命中按 token 加权 0.80、输入 p50 25k / p90 38k、输出 p50 250 / p90 500）。

| 并发 | 请求数 | 理想命中（加权 / 按请求） | 输入 p50 / p90 / p99 | 输出 p50 / p90 | 新 token 平均 | 预热请求 | 工作集（token） |
|---|---|---|---|---|---|---|---|
| 1 | 12 | 0.804 / 0.62 | 26.7k / 34.9k / 35.4k | 252 / 374 | 4.5k | 4 | 11.8 万 |
| 4 | 32 | 0.800 / 0.61 | 25.0k / 37.8k / 38.6k | 238 / 461 | 4.2k | 5 | 21.5 万 |
| 8 | 64 | 0.801 / 0.58 | 24.8k / 37.9k / 40.2k | 243 / 553 | 4.2k | 8 | 49.3 万 |
| 16 | 96 | 0.796 / 0.48 | 24.4k / 38.5k / 40.2k | 241 / 500 | 3.9k | 17 | 76.6 万 |

工作集是一档用到的所有不同提示块（预热加窗口）。并发 16 时有 77 万 token，是八位权重下键值缓存（35 万）的 2.2 倍、bf16 权重下（16.9 万）的 4.5 倍，所以实测命中率会明显低于理想值，这正是要测的东西。

### 12.4 局限

- 41k 的上限会把主代理的大部分请求筛掉：它的上下文通常远超 41k，保留下来的主代理请求只有约 1,400 个，所以 R 以子代理为主。要回放长上下文的主代理，只能截断（会破坏前缀结构）或者放宽上限（偏离 PDF）。
- 子代理在真实轨迹里是并行跑的，在一条 lane 里被串行化了。
- 哈希只在单条轨迹内有效。不同用户共用的系统提示（同一版本的 Claude Code）在生产中可以跨用户命中，R 里算不到，因此 R 偏保守。需要时可以加一个开关，把各条轨迹的公共根块映射到同一段文本。

### 12.5 复现

```
cd wt
# 1) 本地 CPU，不需要 tokenizer：选样和计划
uv run --no-project python make_trace_plan.py <traces.jsonl>      # -> results/workloads/wR_cc256k_s0.plan.json（455 KB）
# 2) Modal CPU：用模型 tokenizer 生成语料池（100 万 token），写成完整负载
modal run build_workloads.py --variants R --trace-plan ../results/workloads/wR_cc256k_s0.plan.json --out-dir ../results/workloads
# 3) GPU（还没跑，等用户看过统计再说）
modal run modal_bench.py::bench --label r-<config> --workload /results/workloads/wR_cc256k_s0.json --server-args "..."
```

- 新增函数：`r_flatten`、`r_load`、`r_out_map`、`r_cuts`、`r_select`、`r_window`、`r_stats`、`r_level_plan`、`r_trace_plan`、`build_r`、`r_prompt`、`r_level_stats`、`summarize_variant_r`。
- 客户端：`bench_agentic.level_requests_r` / `run_level_r`；`modal_bench` 遇到 R 时走这条路径，feed 固定为 stub。
- 单元测试新增 5 项（共 24 项），用合成的 weka 格式轨迹：
  - 历史回复缩短：删掉的区间正确，之后含同一段历史的提示也删同一段；
  - 选样后的命中等于前导已见块数（换算到缩短后的提示），提供者确实持有这段前缀；
  - 还原出的提示在哈希相同处（缩短后）逐 token 相同，在第一个不同处不同；
  - 计划中的命中等于全历史下的命中，各档不重复使用轨迹；
  - 用假服务器跑通客户端：预热数、测量数、lane 内顺序都正确。
- 完整负载文件在 volume `wt-yangmin-results` 的 `workloads/wR_cc256k_s0.json`（5.1 MB）；摘要在 `results/workloads/wR_cc256k_s0.summary.json`。

## 附：文件与复现

- `wt/workload.py`：只**新增**了以下函数和类：`make_requests_b`、`build_b`、`make_sessions_c`、`calibrate_c`、`c_level_plan`、`c_plan_stats`、`build_c`、`c_prompt`、`c_stub_output`、`HitSim`、`theoretical_hits`、`c_level_theory`、`summarize_variant`。A 的输出没有变化，单元测试会检查它的 sha256 指纹。
- `wt/build_workloads.py`：只用 CPU 的 Modal app `wt-yangmin-workloads`。
  - `modal run build_workloads.py` 构建 B 和 C。
  - `--analyze-name w256_f4_s0` 只读，对 A 计算理论值。
  - `--replan-name wC_agentic_s32_s0` 重新计算 C 每档的计划。
  - 拒绝覆盖 A；除非加 `--force`，也不会覆盖已有的文件。
- `wt/bench_agentic.py`：C 和 D 用的客户端，会把多轮请求串成会话。
  - `level_requests` 和 `run_level` 对 D 不需要任何改动。
  - `warmup` 对 D 会额外预热 4 个前缀，C 的路径不变。
- `wt/test_workload_variants.py`：`uv run --no-project --with aiohttp python -m unittest test_workload_variants`，共 16 项。
  - 包括 A/B/C 的指纹检查，确认它们逐字节不变。
  - D 的约束、前缀结构，以及用假服务器跑通客户端（含预热）。
- 变体 D 新增的函数：`d_prefix_lens`、`make_sessions_d`、`d_stats`、`calibrate_d`、`d_level_plan`、`build_d`、`d_working_set`、`d_prefix_ids`、`bench_sequence_theory`、`summarize_variant_d`。
  - 构建命令：`modal run build_workloads.py --variants D`。
  - 取舍分析脚本：`scratchpad/scripts/d_tradeoff.py`。
