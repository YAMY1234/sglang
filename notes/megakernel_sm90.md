# sgl-nvidia-mega 的 Qwen3.5 megakernel 能否移植到 H100（sm_90a）跑 Qwen3.8-27B？

调研日期 2026-12-04。代码版本：sgl-nvidia-mega @ 6f8c8d9，sglang main @ 882eeba341。没有用 GPU，只读了代码、profile 和公开资料。
这份笔记接着 `notes/megakernel_qwen35.md` 往下做；那份笔记只列了阻碍，这里说明阻碍背后的原因。

## 结论

1. **原理上能移植。** 架构限制大多是声明出来的，不是硬件做不到。
   - 内核在运行时按本机架构用 NVRTC 编译（`f"sm_{major}{minor}a"`，见 `qwen3_5/sm103/gdn/core.py:116` 等 16 处），发射时带 PDL 属性（`common/jit.py:179`）。
   - 当初支持 GB200 只改了一行 `isas`（commit 5a27a6d，`spec.py:86`）。
   - GDN、attention 前后段、low-M 投影、hop 这几族内核只用到 `mma.sync`（含 e4m3 m16n8k32）、TMA/`cp.async.bulk`、`mbarrier`、cluster/DSMEM（`mapa`、`st.async`）、`griddepcontrol`、`multimem`。这些 sm_90 都有。
   - 真正只有 Blackwell 才有的部分，恰好是我们用不到的：NVFP4 MoE 引擎（tcgen05 + TMEM + `kind::mxf4nvf4`）、tcgen05 FP8 attention 核心、NVFP4 量化（`e2m1`）。
2. **但现成代码对我们几乎没有可复用的内核。**
   - 我们的权重字节里有 67% 属于 dense MLP，而 megakernel 完全没有覆盖 dense MLP：它的 FFN 只有 MoE。
   - GDN 和 attention 内核都按 397B 在 TP8 下每卡的切片形状写死。
   - 它只覆盖 MTP 的 target-verify 步（`runtime/executor.py:166`），普通 decode 步不覆盖；decode 只接受 TP 2/4/8（`spec.py:252`）。
3. **收益很小，因为两边的瓶颈不同。**
   - GB300 TP8 397B 的 verify 步每步约 2.1–2.9 ms，是每卡读权重下限（约 0.6 ms）的 3–4 倍。时间主要耗在开销上，所以 megakernel 有用武之地。
   - 我们在 H100 TP1 上的 27B dense，bs=1 decode 每步 20.3 ms，只是读完全部字节的光速下限（15.9 ms）的 1.28 倍。
   - 每步 GPU 时间里 91% 是读权重的 GEMV，kernel 之间几乎没有空闲。
   - SGLang 现在的带宽利用率是 78%，已经等于 Hazy Research 的 H100 megakernel 在 Llama-1B 上的 78%。
4. **收益估计。** 做得很好的 Hopper megakernel 能把 bs=1 TPOT 从 20.3 ms 降到约 18–19 ms（−7% 到 −12%），理论上限约 17.5 ms（−14%）。bs 8–32 时只有 −3% 到 −8%。
   - 对比：MTP 约 2 倍，FP8 权重约 1.3–1.5 倍，两者都几乎不用写代码。
5. **建议：现在不移植。**
   - 先跑 O7（MTP，加上 `--enable-linear-replayssm-spec`）和 O3（FP8）。
   - 如果 MTP 和 FP8 都上线后（固定开销占比上升）还想压 TPOT，只移植思路，不移植代码：用 PDL 预取权重，做带融合 prologue/epilogue 的流式 low-M GEMV。估计 20–35 人日，收益 −10% 到 −17%。
   - 最便宜的检验实验见 §7：一个不依赖 SGLang 的 GEMV 链光速基准，写 1 天，在 H100 上跑约 15 分钟。

---

## 1. 这个 "megakernel" 到底是什么

- **不是一个常驻的大 kernel。** 按 README 的说法，它是 "chains of fused kernels that hand their outputs to each other through mailboxes and programmatic dependent launch"（`README.md:5-6`）。
  - Python executor 接管 SGLang 的模型 forward，每层依次调用 `boundary.pre → gdn.step / attention.step → boundary.post_attn → moe.step → exit.finish`（`qwen3_5/runtime/executor.py:18-22`）。
  - 这些调用都录在 SGLang 自己的 CUDA graph 里。
  - 仓库里没有 on-GPU 指令解释器，也没有 Hazy 那种持久化调度器。`clusterlaunchcontrol` 的使用次数是 0。
- **覆盖范围。**
  - `plan()` 只有在 `forward_mode.is_target_verify()` 时才接管（`executor.py:166-169`），也就是只覆盖 MTP 的 verify 步（每请求 7 行），普通 decode 步不接管。
  - 必须满足的条件（`spec.py:85-120`）：EAGLE/NEXTN topk=1、FP8 KV、`trtllm_mha`、`mamba_ssm_dtype=bfloat16`、ReplaySSM ring，decode 只能用 TP 2/4/8（`spec.py:248-260`）。
- **默认打开的 slot**（`runtime/__init__.py:18-32`）只有 MoE 引擎（`route_topk`、`mkm_m32..m512`）、TP8 all-reduce hop（`hop`、`hop_fp8`）和 draft 入口。GDN、attention、lowm 相关的 slot 都要手动打开（opt-in），而且是 numeric 类（数值有容差，不是逐位一致）。
- **它服务的工况。** commit d86aff9 记录的 GB300 TP8 B1 数据：`route_lin` 把整步从 2996 µs 降到 2850 µs，verify 部分是 2118 µs。
  - 按每卡读的字节估算（7 行 × top-10 约命中 66 个专家，NVFP4 约 3.5 GB/卡；非专家 FP8 约 0.9 GB/卡），读权重下限只有约 0.6–0.7 ms。
  - 每步要跨 tray 做约 120 次 all-reduce，开销占了大头。同一仓库里 DeepSeek-V4.1 在 GB300 TP8 上从 4717 降到 2788 µs/step（1.69 倍），也是这种开销主导的工况。

## 2. 逐组件看架构：哪些只有 Blackwell 有、sm_90 用什么替代、哪些能直接复用

我用脚本提取了 `qwen3_5/sm103/**/*.cu` 里全部内联 PTX 的 opcode。

| 组件（397B） | 文件 | 只有 Blackwell 才有的特性 | sm_90a 的替代 | 对 27B 是否有用 |
|---|---|---|---|---|
| MoE 路由专家引擎 `mkm_*` | `sm103/moe/src/mkm_moe*.cu`，7 个文件约 8.9k 行 | `tcgen05.alloc/dealloc/relinquish`（`mkm_moe.cu:88-96`）；`tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16`（`:118`）；`tcgen05.cp` 写 TMEM scale（`:111`）；`tcgen05.ld/st`；`cvt.rn.satfinite.e2m1x2.f32`（`:379-383`）。每个专家用 2-CTA cluster（`moe/mkm.py:8`），走的是普通 cluster，不是 `cta_group::2` | Hopper 没有 FP4 tensor core。只能把 FP4 留在 HBM，在片上反量化成 FP8/bf16 再算（Marlin 一类做法）。累加器放寄存器，用 `wgmma` 或 `mma.sync` | **无用**，我们是 dense 模型 |
| Router front（`route`、`route_topk`、`route_big`） | `sm103/moe/src/router_front.cu` 等 | GEMM 本身用 `mma.sync`，但有 NVFP4 输入量化（`e2m1`，`router_front.cu:206-213`）和 256-bit 读 `ld.global.v8.b32`（`:139`，sm_100+） | 读拆成 2 次 128-bit；FP4 量化改成软件打包 | 无用 |
| Attention 核心 `skv2`、CP-lite partial、draft `q1` | `sm103/attention/skv2.py:154`、`q35_cp_partial_attn.py`、`draft/q1_kernel.py:151` | CuTe DSL 的 `tcgen05.MmaFP8Op` 加 TMEM copy。`attention/split_kv.py:126` 直接要求 `capability[0] == 10` | FA3（wgmma）/ FlashInfer 的 Hopper decode。我们 H100 上 FA3 decode 已经是 0.77 ms/步，KV 读取下限约 0.54 ms | 收益不超过 0.2 ms |
| Attention 前后段 `mka`（qkv GEMM、q/k norm、RoPE、写 FP8 KV、gate、o_proj） | `sm103/attention/src/mka.cu` | 没有。注释写着 SM100+（`:7`），但实际只用了 `mma.sync` e4m3/bf16（`:109,878`）、`st.async`+`mapa`（`:48-72`）、cluster barrier、`multimem.st`、`griddepcontrol` | sm_90 上可以直接编译 | 形状写死：每卡 1 个 KV head、8-CTA cluster 各 256 行（`:30-32`）、M ≤ 8。我们 TP1 有 4 个 KV head，需要改写 |
| GDN front（in_proj_qkvz + ba + conv + L2 预取） | `sm103/gdn/src/front.cu` | 没有：`mma.sync`（`:93,258`）、`st.async`（`:76`）、`cp.async.bulk.prefetch.L2`、cluster | 可以直接编译 | 写死为 "grid 88 (11 clusters of 8)、7 行"（`:580`），对应 397B TP8 的切片，每层权重小到能放进寄存器或 smem。我们每层 168 MB，放不下 |
| GDN core（ReplaySSM verify + gated norm + FP8 输出） | `sm103/gdn/src/core.cu` | 没有：`mma.sync` bf16（`:10,126`）、`griddepcontrol` | 可以直接编译 | 最接近能复用的一块。`HK/HV` 是编译期宏，可以改成 16/48。但它只做 verify（`RING 16`，`:31-33`），状态必须是 bf16，必须开 ReplaySSM ring |
| low-M 投影 `lowm`（M ≤ 64，weight 在 PDL wait 之前预取进寄存器） | `sm103/lowm/src/lowm.cu:1-18` | 没有：`mma.sync`、`mapa`、cluster | 可以直接编译 | 思路可以用，但它假设每卡的权重切片能放进寄存器。我们单个 gate_up 就有 357 MB（H100 寄存器堆加 smem 共约 64 MB），只能改成流式 |
| hop（all-reduce + residual + RMSNorm，NVLS） | `sm103/hop/src/q35_hop.cuh`、`hop.cu` | 没有（`multimem.st` 在 sm_90 加 NVSwitch 上可用）。`rlin.cu:320` 有 e2m1 | 可以编译 | TP1 没有 all-reduce，**无用** |
| MTP draft 的那组内核 | `sm103/draft/src/*` | `draft_moe.cu:133` 用了 `redux.sync.max.f32`（sm_100a）；`q1` 用 tcgen05 | shuffle 归约 | draft 层是 MoE，我们的 MTP 层是 dense，无用 |
| 运行时：executor、plan、topology、slot 策略、NVRTC 编译缓存、PDL 发射、parity 工具、spec-step graph | `qwen3_5/runtime/*`、`plan.py`、`common/jit.py`、`spec_step/*` | 没有（Python + CUDA driver） | 可以直接用 | 框架能复用，但 executor 绑死在 MoE、只做 verify 的 forward 上（`executor.py:166`；`moe/__init__.py:5` 包的是 `Qwen2MoeSparseMoeBlock`） |

补充：
- `spec_step/` 的 "一个 decode 步录成一个 CUDA graph"（draft、verify、extend 合在一起，bs 1–8，`docs/spec_step.md:7`）和架构无关。它通过插件的 general hook 安装（`plugin.py:103-106`），不需要 `--enable-nvidia-megakernel`。开了 MTP 之后可以在 H100 上试，但没有验证过。
- Hopper 跟 Blackwell 真正的结构差异：Hopper 的 wgmma 累加器在寄存器里。Together 的报告：H100 megakernel 用 20 个 warp，强行塞进去的 GEMM 慢 1.2–1.5 倍，最佳是 12 个 warp。
  - 这只在大 tile（prefill、大 batch）时有影响。bs ≤ 32 的 GEMV，一个 128×8 或 64×32 的累加 tile 每线程只需要 8–16 个寄存器，`mma.sync` 就够用。
  - 这也说明 sgl-nvidia-mega 自己做小 M 时用的也是 `mma.sync`，不是 tcgen05。

## 3. 模型覆盖：GDN 有，dense MLP 没有

- **`TEXT_CONFIG` 与我们的配置**（`qwen3_5/__init__.py:11-31`）：

  | 字段 | 397B（内核按它写） | 我们的 27B |
  |---|---|---|
  | model_type | `qwen3_5_moe_text` | `qwen3_5_text` |
  | hidden_size | 4096 | 5120 |
  | 层数 | 60 | 64 |
  | attention heads / KV heads | 32 / 2 | 24 / 4 |
  | GDN value heads | 64 | 48 |
  | FFN | `num_experts=512`、`num_experts_per_tok=10` | dense，`intermediate_size=17408` |
  | SSM 状态 dtype | bf16（spec 要求） | 配置是 `mamba_ssm_dtype=float32` |

  另外 `hf_config.model_type` 必须是 `qwen3_5_moe`（`spec.py:119`）。只注册了 `Qwen3_5MoeForConditionalGeneration` 和它的 MTP（`plugin.py:22-24`）。
- **GDN 有覆盖，但只覆盖 verify**：`gdn/`、`sm103/gdn/`，ReplaySSM ring，TP8 形状。
- **dense MLP 完全没有覆盖。** FFN 只有 `moe.step`。397B 的 shared expert 是个 4096×1024 的小 SwiGLU，走 `lowm_se`，按寄存器装得下的规模设计。
- **支持 27B 需要新写的东西：**
  1. dense SwiGLU MLP：流式 gate_up（5120×34816）和 down（17408×5120），带 SwiGLU epilogue 和 residual/norm 融合。
  2. 把 GDN front、core 改到 TP1 形状（16 个 key head、48 个 value head、in_proj 宽 16384+96），并补一个普通 decode（M=1）路径。
  3. attention 前后段改到 4 个 KV head、24 个 q head，接 FA3 decode。
  4. 新的 executor：`Qwen3_5ForConditionalGeneration` 的 dense 层、普通 decode 模式、TP1，去掉 hop 和 MoE。
  5. 数值对齐测试和 CUDA graph 接入。

  这已经不叫移植，而是在它的框架里重写全部内核。

## 4. H100 decode profile 分解（bs=1，约 24.5k 上下文）

数据来源：`results/raw/prof-e5a-l3-mem090-lazy-skiplock.json` 的 `prefill_profile[tag=decode]`；`prof-e3-l3-mem090.json` 的结果相同，差别在 0.1% 以内。

- 这个窗口包含一次 4915 token 的 prefill 和 63 个 decode 步：decode GEMM 的调用次数 4032 = 63 × 64。
- 窗口统计：`gpu_busy_ms=1939`，`gpu_span_ms=1765`，共 56954 个 kernel。扣掉 prefill（约 2269 个 kernel），每个 decode 步约 **868 个 kernel**。
- **busy 大于 span 的原因**：`in_proj_ba` 在 alt stream 上和 `in_proj_qkvz` 并行（`sglang/srt/models/qwen3_5.py:923-934`），而且 nvjet 的 PDL 提前启动会让相邻 kernel 的时间段重叠。

每个 decode 步的时间（单位 ms；prefill 部分已按 warm profile 的 token 比例扣除）：

| 类别 | 每步时间 | 说明 |
|---|---|---|
| gate_up（nvjet 384x8，64 次） | 8.13 | 357 MB/次，2.81 TB/s |
| down（128x8 splitK，64 次）+ splitK reduce | 4.14 + 0.40 | 178 MB/次，2.76 TB/s |
| GDN in_proj_qkvz（128x8，48 次） | 2.88 | 168 MB/次，2.79 TB/s |
| out_proj 和 o_proj（64x8，64 次） | 1.63 | 63 MB/次，2.48 TB/s |
| attention qkv（16 次） | 0.82 | 147 MB/次，2.86 TB/s |
| lm_head（1 次） | 0.88 | 2.54 GB，2.88 TB/s |
| **主流 GEMM 合计** | **18.88（约 91%）** | 读 51.2 GB，平均 2.71 TB/s，即峰值的 81% |
| in_proj_ba（alt stream，48 次） | （2.69，和 qkvz 重叠） | 1 MB 的 GEMM 每次 56 µs，异常；见 §6 的小优化 |
| FA3 decode 加 combine | 0.77 | KV 1.6 GB，下限约 0.54 |
| fused add-RMSNorm（128 次） | 0.36 | |
| GDN 递归 decode（48 次） | 0.25 | fp32 状态读写 0.3 GB，下限约 0.1 |
| conv、gated norm、qk-norm-rope、act、拷贝等 | 约 0.5 | |
| **非 GEMM 合计** | **约 1.9（约 9%）** | |
| 每步 kernel 时间合计 | 约 20.8 | span 推算约 20.6 ms/步，基准测得 TPOT p50 为 20.3 ms |

由上表可知：
- **kernel 之间的空闲几乎为 0。** 主流上 kernel 时间之和约等于 span，CUDA graph 加 PDL 已经消掉了 launch 空泡。
- **其余的低效分散在约 870 个 kernel 内部**：每个 kernel 的爬坡和收尾，以及小 kernel 的延迟。

**用 H100 和 H200 两点回归拆开固定开销和带宽部分。** 这两次配置相同：E5a 在 H100 上 TPOT 20.28 ms，在 H200 上 14.69 ms（Modal 当时错配给了 H200，见 `results/raw/h200-*.json`）。H200 是同一颗 GH100 芯片，SM 数和频率一样，只有带宽不同（4.8 对 3.35 TB/s）。拟合 `TPOT = a + B/BW`，得到：
- `a ≈ 1.8 ms`：不随带宽变化的部分，包括 kernel 边界、延迟受限的小 kernel、同步。
- `B ≈ 62 GB`：等效字节数。实际每步读 53.1 GB（权重 51.2 + KV 1.6 + GDN 状态 0.3），对应带宽效率约 86%。

**和光速下限的距离：**
- 按 3.35 TB/s 峰值，读 53.1 GB 需要 15.9 ms，现在是它的 **78%**。
- 按 H100 实测 STREAM Triad 3.13 TB/s，下限是 17.0 ms，现在是它的 84%。
- 公开的 H100 megakernel：Hazy 在 Llama-1B 上 78%，Cohere 在 30B-A3B MoE 上 62%。

## 5. 一个做得好的 Hopper megakernel 能带来多少

### bs=1（bf16 权重）

megakernel 只能减两样东西：
1. 固定开销 a（约 1.8 ms），乐观估计能减到约 0.3 ms；
2. 流式读取效率，从 86% 提到 STREAM 级别的 91–93%。

它**减少不了字节数**。

- **上限：** 53.1 GB ÷ (3.35 × 0.92) + 0.3 ≈ **17.5 ms（−14%）**。
- **现实估计：** 18–19 ms（**−7% 到 −12%**）。
- **下限：** 如果只做到 Hazy 或 Cohere 的 62–78% 带宽，就是 0 收益甚至变慢。

佐证：Together 把 Hazy 的 megakernel 做成产品时发现，在 H100 上只用 "Inductor kernels + CUDA graphs + fine-grained PDL" 就达到了 megakernel 的 98%（975 对 990 TPS，Llama-1B）。SGLang 在我们模型上已经是 CUDA graph 加 nvjet PDL。而 Llama-1B 每个 GEMV 只有 4–16 MB，开销占比远高于我们每个 63–357 MB 的 GEMV。

### bs 8–32

- 每步字节数约为 51.2 GB + B × 1.6 GB（bf16 KV，约 25k 上下文）+ B × 6 MB（状态）：
  - bs=8 约 64 GB，约 24 ms；
  - bs=16 约 77 GB，约 28 ms；
  - bs=32 约 102 GB，约 38 ms。
- 固定开销大致不变，所以 megakernel 的相对收益降到 **bs=8 时 −5% 到 −8%，bs 16–32 时 −3% 到 −5%**。M ≥ 16 以后，Hopper 寄存器累加器的 warp 数限制开始起作用。
- **实际可达的 batch 有限。** H100 bf16 的 KV 池只有 16.9 万 token，25k 上下文最多同时跑约 6 个请求，bs ≥ 8 要先上 FP8 KV 或 FP8 权重。
- **c ≥ 4 时 TPOT 主要由 prefill 穿插决定**：E3 的 TPOT 在 c=4 是 27.5 ms，c=8 是 42.5 ms，纯 decode 只有约 21–25 ms。所以 megakernel 对 Pareto 图上 c ≥ 4 那些点的 TPOT 影响不超过 5%。

### 与其他方案对比（c=1 TPOT）

| 方案 | 代码量 | c=1 TPOT 估计 | 依据 |
|---|---|---|---|
| 现状 | — | 20.3 ms | E3、E5a |
| MTP（NEXTN 3 步、4 个 draft、topk 1）+ `--enable-linear-replayssm-spec` | 只改参数（O7） | **约 9–10.5 ms（−50% 左右）** | verify（M=4，仍受带宽限制）约 21.5 ms；3 个 draft 步每步约 1.3 ms（MTP 层 0.75 GB + lm_head 2.54 GB）；draft extend 约 1.3 ms；每周期约 27 ms，产出约 2.8 个 token。外部数据：gurubase 在 H200 上测 Qwen3.8-27B-FP8，vLLM MTP=3 从 104 到 219 tok/s（2.1 倍），接受长度 2.64–3.34；SGLang 是 184 tok/s |
| FP8 权重（官方 128×128 分块检查点） | 只改参数（O3，需要测精度） | **约 13.5–15 ms（−25% 到 −35%）** | 31 GB，2.3–2.7 TB/s，加 1.9 ms 非 GEMM。小 M 的分块 FP8 GEMM 效率要实测 |
| MTP + FP8 | 只改参数 | 约 6–7 ms | |
| spec-step graph（sgl-nvidia-mega，和架构无关） | 装包、开环境变量 | MTP 周期之间的 CPU 空隙，估计省 0.3–1 ms | 没在 sm_90 上测过 |
| Hopper megakernel-lite（只移植思路） | 20–35 人日 | bf16：18–19 ms；配合 FP8 和 MTP：−10% 到 −17% | 见 §5、§7 |
| 完整持久化 megakernel（Hazy/MPK 式，含 GDN） | 40–80 人日 | 上限 −14%（bf16），配合 FP8 约 −17% | 没有现成的 GDN 支持 |

注：
- 开 MTP 时如果不加 `--enable-linear-replayssm-spec`，SGLang 会给每个运行中的请求分配 `intermediate_ssm_state_cache`：48 层 × 4 个 draft × 48×128×128 × fp32，约 **604 MB/请求**（`sglang/srt/mem_cache/memory_pool.py:1065-1077`）。这会直接挤占已经很紧张的状态池。
- ReplaySSM 是 Triton 实现，sm_90 上可以用。main 的 GLM-5-Next 参数钩子里有一条注释 "SM90: measured end-to-end win with the ReplaySSM ring"（`sglang/srt/arg_groups/glm5_next_hook.py:25-26`），但那是另一个模型；我们的模型在 H100 上的效果要靠 O7 实测。
- FP8 之后带宽部分减半，固定开销约 1.8 ms 的占比从 9% 升到约 14%。megakernel 的相对收益在 FP8 加 MTP 之后才会变大：上限约从 13.2 降到 11.0 ms（−17%）。

## 6. 外部的 Hopper megakernel 工作（都不支持 GDN）

- **Hazy Research，"Look Ma, No Bubbles"**（https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles）
  - Llama-3.2-1B，bs=1，H100 上用到 78% 带宽，比 SGLang 快 1.5 倍以上。
  - H100 上 CUDA graph 的 launch 开销约 1.3 µs，PDL 的同步粒度太粗。
  - 仓库 `HazyResearch/Megakernels` 只有 `low-latency-llama` 这个演示。
  - 70B 的 TP8 吞吐版本（https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main）比 SGLang 高 22%，作者自称是 research code。
- **Together，road-to-together-compiler**（https://www.together.ai/blog/road-to-together-compiler）
  - H100 上 CUDA graph 加细粒度 PDL 达到 megakernel 的 98%（975 对 990 TPS）。
  - wgmma 累加器在寄存器里，限制了 warp 数，20 个 warp 时 GEMM 慢 1.2–1.5 倍。
  - 结论是 "megakernels were the wrong objective"，应该挑对要合在一起的算子组，单独调优。
- **Cohere**（https://cohere.com/blog/megakernels）
  - H100，30B-A3.3B MoE，bf16。bs=1 是 292 tok/s（光速的 62%），vLLM 是 185（39%），快 1.58 倍；bs=8 快 1.32 倍。
  - 只做 decode，bs ≤ 8，不支持 prefill 和 decode 混跑。bs=1 时 wgmma 略快于 CUDA core。
- **MPK / Mirage Persistent Kernel**（arXiv 2512.22219，https://arxiv.org/html/2512.22219v1）
  - 支持 A100、H100、B200。模型有 Qwen3-1.7B、8B、30B-A3B，没有 linear attention、Mamba 或 GDN。
  - bs=1 比 SGLang/vLLM 快 1.0–1.7 倍。
  - 正文中 Qwen3-8B 在 A100 上从 14.5 ms 降到 12.5 ms，下限约 10 ms。
- **sgl-nvidia-mega 本身**：只支持 Blackwell（GB300/GB200/B300/B200/Rubin），Qwen3.5 的文档页没有给性能数字。
- **带 GDN 的 megakernel**：只在 AMD（`sgl-amd-mono` 在 MI355X 上做 MTP verify/draft）和消费级卡上见到。另有 SamuelReeder/megakernels 声称 27B GDN 模型在 MI300X 上做 MXFP4；这条只是子代理检索到的，我没核实。
- **FlashInfer 的 `gated_delta_rule_decode`** 要求 SM90，但它是单个 kernel，不是 megakernel。

## 7. 建议、工作量和最便宜的实验

**建议：不整体移植；思路以后可以部分移植；现在先做 O7 和 O3。**

- **整体移植 sm103 代码：不建议。** 它只有在 Blackwell 上才有意义的部分（NVFP4 MoE 和 tcgen05 attention）我们用不上，我们需要的部分（dense MLP、TP1 形状、普通 decode）它又没有。所谓移植等于在它的框架里重写全部内核，估计 60 人日以上，收益和下一项一样。
- **移植思路（megakernel-lite）：放到 MTP 和 FP8 上线之后再考虑。**
  - 估计 20–35 人日（一位熟悉 CUDA/CUTLASS 的工程师），bf16 下 −7% 到 −12%，FP8 加 MTP 下 −10% 到 −17%。
  - 可复用的设计：
    - `lowm.cu` 和 `mka.cu` 的做法：在 PDL wait 之前预取权重，在 wait 之后才读激活，`TRIGGER` 尽早放行下一个 kernel。
    - 在 cluster 内用 DSMEM 和 `st.async` 做 split-K 归约（`gdn/src/front.cu`）。
    - `gdn/src/core.cu` 的 ReplaySSM、gated norm、FP8 输出合在一次 launch 里（HV/HK 是宏）。
    - NVRTC 加 PDL 的发射框架（`common/jit.py`）和 slot、parity 机制。
  - 需要新写：能流式读完 63–357 MB 权重的 low-M GEMV（TMA 多级流水线，融合 RMSNorm 或 FP8 量化 prologue 和 SwiGLU/residual epilogue），用一族内核覆盖 qkvz+ba、out_proj、qkv、o_proj、gate_up、down、lm_head，再加 TP1 dense 的 executor。
- **几乎零成本的小项：** 在 CUDA 上打开 SGLang 已有的 qkvz+ba 合并 GEMM。
  - `finalize_fused_in_proj` 目前只在 ROCm 上调用（`qwen3_5.py:1876-1889`），但 CUDA 的 forward 已经支持（`:897-911`）。
  - 打开后每步少 48 个 alt-stream GEMM、48 个 splitK reduce 和 48 次跨流同步。因为原本有重叠，预计只省 0.1–0.3 ms，可以顺带测。

**最便宜的检验实验**（写约 1 天，H100 跑约 15 分钟，等队列空出来再跑；现在不占 GPU）：

写一个不依赖 SGLang 的单文件基准，按真实形状分配 64 层 decode 权重（bf16 51.2 GB；另做一个 FP8 版），在同一个 CUDA graph 里测三种情况：
- **(A)** 用 `F.linear` 按 SGLang 的顺序跑 GEMV 链，M = 1、4、8。应能复现约 18.9 ms，用来校准。
- **(B)** 用带宽最优的纯读 kernel 读同样多的字节，例如大 tile 的 Triton split-K GEMV 或按块求和。这是 GEMV 侧的实测下限。
- **(C)** 把 (B) 改成单个持久 kernel，顺序读完全部权重，中间用 grid barrier，作为 megakernel 的代理。

A 与 C 的差，就是 megakernel 在 GEMV 侧（占每步 91%）能省的上限。判断规则：
- 差 ≤ 1.5 ms（≤ 7%）：直接结题，资源全部给 MTP、FP8 和缓存容量。
- 差 ≥ 2.5 ms：再做一个单层 GDN 融合原型（RMSNorm、qkvz+ba、conv、递归、gated norm、out_proj，加 residual），和 SGLang 每层约 300 µs 对比（理想值约 256 µs）。

同样一组数据，换成 M=4 就能告诉我们开 MTP 后 verify 步的固定开销有多大。

## 附：关键证据索引

**sgl-nvidia-mega**
- 架构白名单：`qwen3_5/spec.py:86`；SGLang 侧检查在 `sglang/kernels/plugin_kernels/nvidia/spec.py:448`；单测断言 sm_90 被拒在 `test/unit/test_qwen3_5_spec.py:150`；支持 SM100 时只改了一行（commit 5a27a6d）。
- 按本机架构编译：`qwen3_5/sm103/gdn/core.py:116`、`gdn/front.py:127`、`lowm/__init__.py:114`、`attention/mka.py:98`、`hop/__init__.py:166`；PDL 发射：`common/jit.py:179`。
- 只有 Blackwell 才有的指令：
  - `sm103/moe/src/mkm_moe.cu:88,111,118,379`
  - `sm103/attention/skv2.py:154`
  - `sm103/draft/q1_kernel.py:151`
  - `sm103/hop/src/rlin.cu:320`
  - `sm103/moe/src/router_front.cu:139,210`
  - `sm103/draft/src/draft_moe.cu:133`
  - `attention/split_kv.py:126`
- sm_90 能编译的指令：
  - `sm103/gdn/src/core.cu:126`
  - `sm103/gdn/src/front.cu:76,93,258`
  - `sm103/lowm/src/lowm.cu:114,122,195`
  - `sm103/attention/src/mka.cu:72,109`
  - `sm103/hop/src/q35_hop.cuh:91,309`
- 覆盖范围：
  - 只覆盖 verify：`runtime/executor.py:166-169`
  - FFN 只有 MoE：`executor.py:18-22`、`moe/__init__.py:5`
  - 模型形状：`qwen3_5/__init__.py:11-31`
  - 默认 slot：`runtime/__init__.py:18-32`
  - decode 的 TP 限制：`spec.py:252`
  - 写死的形状：`front.cu:580`、`mka.cu:30-32`、`core.cu:31-33`

**SGLang main**
- `in_proj_ba` 走 alt stream：`srt/models/qwen3_5.py:923-934`
- 合并 in_proj 只在 ROCm 上打开：`:1876-1889`
- MTP 中间状态的分配：`srt/mem_cache/memory_pool.py:1065-1077`
- ReplaySSM 在 SM90 上的说明（GLM-5-Next 的钩子注释）：`srt/arg_groups/glm5_next_hook.py:25-26`

**数据**
- `results/raw/prof-e5a-l3-mem090-lazy-skiplock.json`、`prof-e3-l3-mem090.json`（decode 窗口）
- `results/raw/h200-e5a-l3-mem090-skiplock-lazy.json`（H200 的 TPOT 14.69 ms）
- `results/summary.md`（H100 的 TPOT）
