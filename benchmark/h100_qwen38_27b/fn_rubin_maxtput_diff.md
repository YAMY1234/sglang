# qwen38-fn-rubin max-throughput 配置 vs 本分支（1×H100，Qwen3.8-27B）

来源：用户提供的 qwen38-fn-rubin max-throughput 配置（Qwen3.8-Flash-Next NVFP4，单卡 VR200，agg，max-running 128）。
对照：`origin/qwen38-fn-rubin` c2f1df56ee、main@9c511c6361、本分支 `h100/qwen38-27b-integrated`。
存在性用 `git grep` 核对（2026-12-04）。

分类：
- **已用**：我们已经在用。
- **main 有**：main 上已有，只差开关。
- **已移植**：本分支已移植，默认关闭。
- **可改未做**：能改到 SM90，还没做。
- **不能用**：依赖 SM100+ 硬件（FP4、tcgen05/TMEM、trtllm-gen cubin）。
- **用不上**：模型没有这个结构（QSA、PLE、HC、MoE），或部署形态不同（PD、多机）。

## 1. Server 参数

| 参数 | fn-rubin | 本分支 | 分类 | 说明 / H100 实测 |
|---|---|---|---|---|
| `--quantization modelopt_mixed`（NVFP4） | NVFP4 | `fp8` | 不能用 | SM90 没有 FP4 tensor core。`--fp4-gemm-backend marlin` 能跑（W4A16，用 BF16 计算），但 prefill 受算力限制，会更慢。Cookbook 的 H200 部分也只给 BF16 和 FP8。 |
| `--attention-backend trtllm_mha` | trtllm_mha | prefill fa3，decode flashinfer | 不能用 | trtllm-gen cubin 只支持 SM100+。 |
| `--linear-attn-prefill-backend flashinfer` | flashinfer | flashinfer | 已用 | |
| `--linear-attn-decode-backend flashinfer` | flashinfer | triton（默认） | 用不上 | 开 MTP 后 GDN 走 verify kernel，decode kernel 只在不开 spec 时用。 |
| `--linear-attn-verify-backend triton` | triton | triton（跟随 decode） | 已用 | 两边相同。 |
| `--mamba-ssm-dtype float16` | float16 | bfloat16 | main 有 | 和 BF16 一样大。rubin 用 fp16 是为了配合 u-cache kernel（FP16 key ring）。H100 未测，需要测精度。 |
| `--mamba-radix-cache-strategy extra_buffer_lazy` | 是 | 是 | 已用 | |
| `--mamba-track-interval 262144` | 262144 | 256（默认） | main 有 | 等于不在 decode 中存 state。i3-cap1-trk 在测。 |
| `--mamba-max-states-per-path 1` | 1 | 不设 | main 有 | i3-cap1 在测。rubin 没有 checkpoints-level 参数，行为相当于 main 的 level 3，靠 cap 1 剪枝。 |
| `--mem-fraction-static 0.89` | 0.89 | 0.94 | 不照搬 | rubin 要给 PLE offload 和 megakernel 留显存；0.94 在 H100 上实测可用。 |
| `--max-running-requests 128` | 128 | 32 | 不照搬 | H100 受 prefill 算力限制，在跑请求再多只会排队。 |
| `--page-size 64` | 64 | 1（默认） | main 有 | i3-p64 在测（HiCache 每次搬运的块更大，radix 匹配粒度变成 64）。 |
| `--chunked-prefill-size 16384` / `--max-prefill-tokens 16384` | 16384 | 8192 / 16384 | main 有 | O4：16k 快约 1%，c=1 命中率 67% → 55%（静态负载 A）。分叉点要靠 chunk checkpoint，先保留 8k。 |
| `--schedule-policy shortest-prefill-first` | 是 | c ≥ 16 | 已用 | |
| NEXTN 3 步 / topk 1 / 4 draft | 3/1/4 | 6/1/7 | main 有 | S4：c ≤ 16 时 6 步更好。c32 要用真实数据的 e2e 定（随机 token 的接受长度不代表真实情况）。 |
| `--enable-gdn-replayssm-ucache` | 是 | 否 | 不能用 | u-cache kernel 只编了 sm_100a/103a/107a，而且和 HiCache 互斥。H100 上对应的是 main 的 `--enable-linear-replayssm-spec`（Triton）：O7b 只在 c=1、FP32 state 下测过，持平；BF16 的 SSM state、c32 还没测。 |
| `--cuda-graph-backend-prefill breakable` | 是 | main 默认 | 已用 | |
| `--cuda-graph-backend-decode full`，bs 到 128 | 是 | main 默认 full，bs 到 32 | 已用 | |
| `--kv-cache-dtype fp8_e4m3` | 是 | c ≥ 32 | 已用，待改 | i1：H100 上 FP8 KV 比 BF16 KV decode 慢约 17%，cached prefill 慢约 19%。只在容量不够时用，i3 在测 BF16 KV + HiCache。 |
| `--speculative-draft-kv-cache-dtype fp8_e4m3` | 是 | 跟随 KV dtype | main 有 | draft 只有 1 层，省得很少。 |
| HiCache：`--enable-hierarchical-cache`、`--hicache-size 289`、kernel、page_first、write_back | 是 | c ≥ 16 已开 | 已用 | 主机层大小按我们的工作集算，见 README 2.3。 |
| `--ple-offload-*`、`--qsa-indexer-dtype`、`--moe-runner-backend`、`--speculative-moe-runner-backend`、`--disable-shared-experts-fusion` | | | 用不上 | dense 27B 没有 PLE、QSA、MoE。 |
| `--reasoning-parser auto` + `--strip-thinking-cache` | 是 | 否 | main 有 | 结束时只把 prompt 放进 radix tree，丢掉 reasoning 输出；只在输出里有 reasoning token 时才生效。我们用 `--radix-cache-skip-decode-insert` 达到同样效果，而且不依赖 parser。 |
| `--stream-interval 20` | 20 | 1 | main 有 | 减少流式输出开销，但会改变 TTFT/TPOT 的测量粒度，放到 e2e 再定。 |
| `--max-mamba-cache-size 320` | 320 | 按档位 | 已用 | |
| `--prefill-decode-interval 15`，`--prefill-decode-interval-min-bs 44` | 是 | 否 | 用不上 | min-bs 44 大于我们的 max-running 32，永远不会触发。 |

## 2. 环境变量（171 个，按类）

### 已移植到本分支（默认关闭，i4 在测，每格都测精度）
| env | 来源 | 内容 |
|---|---|---|
| `SGLANG_Q38C_EXTEND_FASTPATH`、`SGLANG_GDN_PREFILL_ALPHA_FUSED` | rubin b72221178d / e1fdb1a776 | GDN gating 2D launch、exp(g) 融合进 gating、l2norm 大行配置 |
| `SGLANG_FUSED_QK_NORM_ROPE_ROWS` | rubin e1fdb1a776 | 按行分块的 QK-norm + RoPE + gate（Gluon，SM90 可用） |
| `SGLANG_SPEC_ROW_ARGMAX` | rubin e1fdb1a776 | MTP draft-extend 的 top-1 改用 split-vocab argmax |
| `SGLANG_HICACHE_WRITE_BACK_RELEASE_FENCE` | rubin f2071dfccf | write-back 的 release fence |
| `SGLANG_HICACHE_MAMBA_SIZE_GB` | rubin e1fdb1a776 | 单独指定主机上 Mamba 池的大小 |
| `SGLANG_ENABLE_MROPE_TEXT_DEVICE_POSITIONS` | gb300-sub bfb2e51911 | 本分支默认开（纯文本 extend 的 MRoPE 位置在 GPU 上构造） |
| （gb300-sub）`SGLANG_OPT_LINEAR_ATTN_PREFILL_LAUNCH`、capture stream 优先级 | gb300-sub 76cfa683bd / da9629cbf3 | 门控从 SM100 放宽到 SM90；修了一个 fp32→bf16 的 Triton 编译错误 |

### main 上已有，只差开关
| env | 状态 |
|---|---|
| `SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH`、`SGLANG_PLB_STREAM_PRIORITY=-1` | i3-pvg、i4-spec 在测 |
| `SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT` | 测过（i1-c32-hostonly）：K=48 时命中率降到 0.68（接回）/ 0.01（不接回）。rubin 还配了 concurrent fetch 和 snapshot D2H，main 没有这些，所以不用 |
| `SGLANG_HICACHE_BLOCK_QUOTA` | 未测 |
| `SGLANG_Q35MF_EDGE_SPARSE_VERIFY_SAMPLING` | 只影响 temperature > 0 的 verify |
| `SGLANG_OPT_HICACHE_PINNED_INDEX_H2D` | main 默认行为 |
| `SGLANG_PERFPF_SPF_*=0` | rubin 用它关掉 SPF 的 aging；main 的 SPF 本来就没有 aging，两边等价 |
| `SGLANG_TIMEOUT_KEEP_ALIVE`、`SGLANG_NUMA_BIND_V2=0` | 服务配置，和性能无关 |

### 能改到 SM90，还没做（预计收益来自 workflow 的代码审查，未实测）
| env | 内容 | 预计 | 工作量 |
|---|---|---|---|
| `SGLANG_CAUSAL_CONV1D_FWD_CONFIG` + split-qkv conv | conv 直接输出 q/k/v | prefill 1–2% | 约 0.5 天 |
| `SGLANG_GDN_PREFILL_CONV_RETILE` / `_CONV_V2=l2` | 手写 CUDA conv；v2 要把 f32x2 packed 指令换成标量 | prefill 1–2%（和上一项有重叠） | 约 1 天 |
| `SGLANG_GDN_PREFILL_GNORM_CUDA` | gated RMSNorm CUDA 版，要改成 SiLU gate | < 0.5% | 约 0.5 天 |
| `SGLANG_ENABLE_GDN_PREFILL_FUSED_STATE_COPY` / `_FUSED_TRACK` | state 拷贝和 track 拷贝合成一次 launch（gb300-sub 的 one-launch copies 已覆盖一部分） | cached prefill 1–2% | 约 0.5 天 |
| `SGLANG_GDN_PREFILL_SYNC_FREE_METADATA` | 构造 metadata 时去掉 host sync | TTFT 1–3%（待测） | 约 0.5 天 |
| `SGLANG_ENABLE_GDN_PREFILL_CP_SPLIT` | 最长序列走 CP kernel；要拟合 H100 的成本表 | 不确定 | 约 1 天 |
| `Q38_GDN_FRONT`、`Q38_GDN_PDL`、`SGLANG_ENABLE_GDN_VERIFY_CONV_RETILE` / `_NORM_RETILE` | GDN 前端融合和 verify glue | decode 少量 | 1 天以上 |
| `SGLANG_ENABLE_POST_VERIFY_LATE_JOIN`、`SGLANG_POST_VERIFY_MAX_GRAPH_KEYS` | mamba commit 和 draft extend 重叠 | decode 少量 | 约 1 天 |
| HiCache：`_WRITE_BACK_BATCHED_EVICTION`、`_SUBAGENT_HOST_EVICT_FIRST`、`_LOAD_BLOCK_QUOTA`、`_MAMBA_LOAD_BLOCK_QUOTA`、`_MAMBA_SLOT_STATE_ASYNC`、`_GROUPED_DEVICE_FREES`、`_BATCH_COPY_THRESHOLD`、`_WRITE_BACK_DEVICE_ORDERED`、`_LOAD_BACK_DEVICE_ORDERED`、`S11_WRITE_BACK_INDEX_STREAM`、`S8_MAMBA_SNAPSHOT_*`、`OPT_MAMBA_HOST_ONLY_CONCURRENT_FETCH`、`_COMPRESS*`、`_HOST_MEMORY_*`、`S6/S12_SUBAGENT_*` | 依赖 rubin 的 Rust TreeCore（aarch64 .so，需要重编 x86）和 unified cache 组件 | 驻留检查里 HiCache 已经接近理想命中率，搬运开销可以忽略，收益空间小 | 大 |
| `SGLANG_BF16_GEMM_PIN_FILE` | cuBLASLt 算法 pin，需要按 H100 重新搜 | 小 | 中 |
| `SGLANG_S8_CHUNK_PAGE_ALIGN` | page 64 时 chunk 按页对齐 | 只在 page 64 时有用 | 小 |

### 不能用（SM100+ 专用）
`SGLANG_ENABLE_GDN_UCACHE_*`、`SGLANG_GDN_TILED_COMMIT`（u-cache）、`SGLANG_GDN_PREFILL_SM107`、`SGLANG_GDN_CP_K9`、
`SGLANG_ENABLE_GDN_PREFILL_SPARSE_CHECKPOINTS`（FlashInfer Blackwell kernel）、`SGLANG_K46_MTP_FP8_TACTIC`（trtllm MoE tactic）。

### 用不上（模型没有这个结构 / 部署形态不同）
- QSA：`SGLANG_QSA_*`、`SGLANG_ENABLE_QSA_*`、`SGLANG_Q38C_MK_QSA`、`SGLANG_Q38C_LOOKUP_NATIVE`、`SGLANG_K14_*`、`SGLANG_K46_EXPAND`、`SGLANG_K46_QSA_ROPE_NOSYNC`
- PLE：`SGLANG_PLE_*`、`SGLANG_K46_PLE_TAIL`、`SGLANG_ENABLE_Q38_PLE_VERIFY_PREPARE_BATCHED`
- HC：`SGLANG_HC_*`、`SGLANG_X_HC_*`
- MoE：`SGLANG_QWEN_MOE_*`、`SGLANG_Q38C_ROUTER_*`、`SGLANG_ENABLE_Q38_FUSED_ROUTING`、`SGLANG_Q38_*ROUTING*`、`SGLANG_K39_MOE_DIE_LOCAL`、`SGLANG_FLASHINFER_TACTIC_PIN_FILE`、`FLASHINFER_ROUTING_FORCE_BLOCK_PER_TOKEN`、`SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE`
- PD / 多机：`SGLANG_DISAGGREGATION_*`、`MC_FORCE_MNNVL`
- `FLASHINFER_TOPK_ALGO`：FlashInfer 采样 top-k；我们用 topk 1
- `SGLANG_FORWARD_HELPER_STREAM_PRIORITY`：作用是 HC gate、PLE prefetch 和 capture stream 的优先级；capture stream 那部分已由 gb300-sub 的 `SGLANG_PLB_STREAM_PRIORITY` 移植覆盖

## 3. 对预设的影响（定稿前）
- checkpoint：rubin 的设置（state 按 chunk 存 + cap 1 + 不在 decode 中存 + 输出不进树），在 main 上对应 level 3 + `--radix-cache-skip-decode-insert` + `--mamba-max-states-per-path 1` + `--mamba-track-interval 262144`。
  不能写成 level 2：main 的 level 2 在 prefill 结束时不存 state，再加上 skip-decode-insert 就一个 state 都不剩，i2 实测命中率为 0。
- KV dtype：H100 上 BF16 KV 更快，c32 改用 BF16 KV + HiCache 主机层（i3 在测）。
- 其余见上表"main 有"和"已移植"两类，i3、i4 出结果后定稿。
