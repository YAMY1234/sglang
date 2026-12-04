"""Build the tracker dashboard's data files from results/raw/*.json, the experiment log and Modal billing.

    uv run --no-project python wt/dashboard_data.py      # needs MODAL_PROFILE / MODAL_ENVIRONMENT set

Writes results/dashboard/{runs,experiments,optimizations,cost}.csv. Only this environment's
billing rows are kept (the workspace report also lists other people's environments).
"""
from __future__ import annotations

import csv
import datetime as dt
import glob
import json
import os
import subprocess

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results", "dashboard")
ENV = os.environ.get("MODAL_ENVIRONMENT", "worktrial-yangmin")

# One row per experiment: what we changed, why, and what we learned (text in Chinese for the tracker).
EXPERIMENTS = [
    # id, label in results/raw, flags, hypothesis, finding
    ("E0", "e0-baseline-main", "（默认参数）",
     "参照组：sglang main @9c511c63，bf16，全部默认参数。",
     "受 prefill 限制，约 0.24 req/s；缓存命中率 0–10%，理想值是 80%。KV 池只有 8 万 token、28 个 mamba 状态槽，还有 15.8 GB 显存闲置。"),
    ("E1", "e1-ckpt-level3", "--hybrid-cache-checkpoints-level 3",
     "H2 放置问题：level 2 不会在后续请求的共享边界处保存 GDN 状态。",
     "命中率 0% → 32–42%，req/s 提升 6–25%。说明保存位置确实是关键；但仍远低于 80% 的理想值，原因是缓存被驱逐。"),
    ("E2", "e2-l2-mem090", "--mem-fraction-static 0.90",
     "H1 容量问题：KV 池和状态池太小，留不住共享前缀。",
     "KV 8 万 → 16.9 万 token，状态槽 28 → 63。c≤8 时有效（+79%），但 c=16 时命中率又跌回 15%：每个运行中的请求占 5 个状态槽，把缓存的状态挤掉了。"),
    ("E3", "e3-l3-mem090", "--hybrid-cache-checkpoints-level 3 --mem-fraction-static 0.90",
     "H1 和 H2 一起修。",
     "效果大于两者之和：c=8/16 时 req/s 提升 124–135%，c=8 的 TTFT p50 从 21.7 s 降到 1.1 s，命中率约 60–67%。c=16 时受状态槽限制：每个运行中的请求占 5 个槽，63 个槽只够 12 个请求同时运行，几乎不剩槽位给缓存。"
     "代价：c=16 的 TPOT 从 30 ms 升到 59 ms（同时运行的请求更多，prefill 分块和 decode 交错执行）。"),
    ("E4", "e4-l3-mem090-chunk4096", "E3 + --chunked-prefill-size 4096",
     "更细的 checkpoint 网格能把命中上限从 0.65 提到 0.73。",
     "c=1 更好（命中 0.73），c=16 反而更差（0.499 vs 0.562 req/s，64 个请求里 14 个完全没命中）：每条路径的状态数翻倍，63 个槽位来回挤占。状态槽才是真正的瓶颈。"),
    ("E0r", "e0r-no-radix-cache", "--disable-radix-cache --mem-fraction-static 0.90",
     "完全不复用前缀时的下限；同时作为前缀探针的正确性参照。",
     "c=16 时 0.291 req/s，已经高于 E0（0.239）：即使不复用，更大的池也能同时接纳更多请求。E3 是这个下限的 1.93 倍，"
     "所以 E3 的提升来自前缀复用，不只是多给了显存。默认配置下的 radix cache 反而不如在 0.90 显存下直接关掉缓存。"),
    ("P3", "e3p-probe-l3-mem090", "E3 的参数，只跑探针",
     "复用缓存的 GDN 状态和 KV，贪心解码的输出应该和重新计算（E0r）一致。",
     "8/8 个请求的 token 完全一致，logprob 逐位相同（最大差 0.0），包括复用了 8192–24576 个缓存 token 的请求。"
     "原因：checkpoint 网格和 8192 的 prefill 分块对齐，恢复状态后剩下的计算与不用缓存时完全相同。E3 的加速没有牺牲正确性。"),
    ("E5a", "e5a-l3-mem090-skiplock-lazy",
     "E3 + SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1 + --mamba-radix-cache-strategy extra_buffer_lazy",
     "用 main 自带的两个开关（来自 Qwen3.8-Flash-Next 单卡推荐配置）把每个运行中请求占的状态槽从 5 降到 3，缓存的状态不再被挤掉，c=16 的命中率和吞吐应该上升。",
     "第一次运行的结果作废：Modal 把 gpu=\"H100\" 自动换成了 H200（141 GB 显存、4.8 TB/s 带宽），日志里加载前可用显存 139 GB，"
     "状态槽 243 个、KV 64 万 token（H100 上是 63 个和 16.9 万）。之前看到的 c=1 TPOT 20.3 → 14.7 ms 正好等于两者带宽之比，decode 的 logprob 差也来自换了硬件。"
     "现在 bench 脚本用 gpu=\"H100!\" 锁定型号，启动前用 nvidia-smi 检查。H100 上重跑的结果：c=16 总吞吐 15.3k token/s，只比 E3 高 6%，"
     "命中率 60% → 62%；c=1 的 TPOT 20.3 ms 与 E3 相同；前缀探针 8/8 逐位一致。拆分见 E5a1/E5a2：增益全部来自 lazy，skip-lock 单独不起作用。"),
    ("E5a-H200", "h200-e5a-l3-mem090-skiplock-lazy", "E5a 的参数，但 Modal 实际分配了 H200",
     "（意外）同样的参数在 141 GB、4.8 TB/s 的 H200 上会怎样？",
     "不和 H100 的结果比较，也不画进图里，只作为参照：c=16 总吞吐 23.6k token/s、命中率 76%。显存够大时状态槽（243 个）和 KV（64 万 token）都不再是瓶颈，"
     "说明 H100 上剩下的差距主要是显存容量问题。"),
    ("E5a1", "e5a1-l3-mem090-lazy", "E3 + --mamba-radix-cache-strategy extra_buffer_lazy",
     "拆分 E5a：只开 lazy（每请求 5 → 4 个槽）。",
     "c=16 总吞吐 15.5k token/s（E3 的 1.07 倍），命中率 62%；c=1 的 TPOT 19.5 ms，与 E3 相同，也证实之前 14.7 ms 的 decode 加速来自 H200。"),
    ("E5a2", "e5a2-l3-mem090-skiplock", "E3 + SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1",
     "拆分 E5a：只开 skip-lock（每请求 5 → 4 个槽）。",
     "c=16 总吞吐 14.45k token/s，与 E3 完全相同，命中率 59%：单独开 skip-lock 没有效果。几个减少每请求槽位的开关都受同一个上限约束："
     "状态池只有 63 个槽，真正的杠杆是扩大状态池。"),
    ("E5b", "e5b-l3-mem090-lazy-skiplock-skipins", "E5a + --radix-cache-skip-decode-insert（移植的 patch）",
     "在 E5a 基础上加移植的 prefill-only 缓存：每请求 3 → 2 个槽；代价是 decode 输出不进缓存（多轮对话场景可能受影响）。",
     "c=16：总吞吐 16.2k token/s，是 E3 的 1.12 倍；命中率 60% → 67%，TTFT p50 9.35 → 7.41 s。c=1 与 E3 相同。前缀探针 8/8 逐位一致。"
     "同时运行的上限从 12 提到 29，但状态池仍只有 63 个槽，c=16 时 16×2=32 个给运行中的请求，缓存只剩约 31 个，所以命中率离 80% 还有距离。"
     "下一步要扩大状态池本身（bf16 SSM 状态或调整显存分配）。"),
    ("C-E5b", "c-e5b-live", "负载 C（多轮 agentic，历史原样重发）+ E5b 的参数",
     "当前最好的 H100 配置在更真实的多轮负载上表现如何；理论命中率（level 3）约 0.79。",
     "命中率随并发急剧下降：c=1 0.79、c=4 0.77、c=8 0.55、c=16 0.22。总吞吐在 c=8 最高（11.6k token/s），c=16 反而降到 8.8k，"
     "TTFT p50 从 2.1 s 涨到 26.7 s。原因是 c=16 时 C 的工作集约 48 万 token，是 16.9 万 KV 池的近 3 倍，缓存被反复驱逐。"
     "说明在多轮负载上，扩大缓存容量（FP8、bf16 状态、HiCache）比调度更关键。"),
    ("C-E5a", "c-e5a-live", "负载 C + E5a 的参数",
     "和 C-E5b 对比：多轮场景下 skip-decode-insert（decode 输出不进缓存）的真实代价，理论上只差 0.14 个百分点。", ""),
    ("C-L2", "c-e5a-l2", "负载 C + E5a 但 checkpoint 用 level 2",
     "负载 A 上 level 3 是关键（E1/E3）；在会话前缀只追加的 C 上，level 2 理论上应该和 level 3 一样好。", ""),
    ("B-E5b", "b-e5b", "负载 B（固定前缀边界）+ E5b 的参数", "共享边界固定时各档命中率应接近 0.80。", ""),
    ("B-L2", "b-e5a-l2", "负载 B + E5a 但 checkpoint 用 level 2", "边界固定时 level 2 应该 ≈ level 3。", ""),
    ("C-stub", "c-e5a-stub", "负载 C，历史按 stub 重发（AgentX 回放语义）+ E5a 的参数",
     "服务器生成的 decode token 不会被下一轮复用时，命中率和吞吐差多少。", ""),
    ("C-HiCache", "c-e5a-hicache", "负载 C + E5a + HiCache（主机内存 40 GB，容器 128 GiB）",
     "c≥8 时 C 的工作集超过 KV 池；把缓存扩展到主机内存能否把命中率拉回理论值。", ""),
    # Optimization sweep on workload A: each run is E5b plus exactly one change (queue_par.sh, several H100s at once).
    ("O0", "o0-e5b-micro", "E5b + microbenchmark",
     "重跑 E5b 作为这一轮的参照，同时测 prefill 随输入长度、decode 随 batch 和上下文长度的扩展曲线。",
     "端到端和 E5b 相差 2–4%（并发 16 总吞吐 16.5k 对 16.2k），这就是同一配置两次运行的噪声。冷 prefill 在 2k–40k 上稳定在约 600 TFLOPS（bf16 峰值的 61%），40k 输入首 token 3.7 秒。"
     "前缀命中很值：32k 前缀后接 5k 新 token 只要 0.55 秒，整段冷算约 3.4 秒。Decode 单请求每 token 19.5 毫秒，是只读权重下限 15.2 毫秒的 1.28 倍；批 12 时 25.7 毫秒。"
     "批 ≥16 测不出来：服务器同时最多只跑 15 个请求，第 16 个一直排队，而 KV 只用了 14%、状态槽只用了 24%，原因在查。"),
    ("O1", "o1-e5b-ssmbf16", "E5b + --mamba-ssm-dtype bfloat16",
     "SSM 状态 fp32 → bf16：每个状态槽 148 → 约 74 MB，同样显存下槽位约翻倍（63 → 约 126），直接扩大实测的瓶颈；decode 时读写状态的流量也减半。",
     "槽位确实翻倍（63 → 125），同时运行上限 29 → 60；但端到端几乎不变：并发 16 总吞吐 16.6k 对 16.5k，TTFT P50 7.4 秒，命中率 67% → 68%。"
     "说明 bf16 权重下并发 16 先满的是 KV 池（16.8 万 token），不是状态槽。冷 prefill 慢 3–5%（GDN prefill 退回 Triton，O1b 修正）；"
     "decode 批 1 不变（19.5 毫秒），批 16 为 24.2 毫秒，比 fp32 状态（O4 测得 24.9）略快。等 FP8 权重把 KV 池翻倍后再叠加看。"),
    ("O2", "o2-e5b-int8ckpt", "E5b + --enable-int8-mamba-checkpoint",
     "缓存里的状态单独用 int8 存（运行中的状态不变），缓存的前缀数量约翻倍，运行中的请求不受影响。",
     "启动时显存不够（OOM）：int8 checkpoint 池默认是状态槽数的 2 倍（约 4.7 GB），不在 --mem-fraction-static 之内。改成 O2b / O2c 重跑。"),
    ("O3", "o3-e5b-fp8", "E5b + 官方 FP8 检查点（Qwen3.8-27B-FP8，128×128 分块）",
     "prefill 受 GEMM 算力限制（79%）：FP8 GEMM 理论算力翻倍；权重 51 → 31 GB，腾出约 20 GB 给 KV 和状态池；decode 读权重的下限 15 → 9 ms。", "和在线量化（O3b）几乎一样，略好：权重 28.5 GB（少 1.7 GB），KV 36.5 万 token、状态槽 137；并发 16 总吞吐 28.8k（O3b 28.2k，+2%），并发 1 每 token 12.1 毫秒。分块 scale 和逐张量 scale 速度没有差别，省下的显存给了 KV。"),
    ("O3b", "o3b-e5b-fp8online", "E5b + --quantization fp8（加载时把 bf16 权重在线量化成 FP8）",
     "不用等官方 FP8 检查点下载：权重按张量量化成 FP8、激活动态量化。和 O3 比，看分块 scale 与逐张量 scale 在速度上有没有差别。", "目前最大的一步。权重 51 → 30 GB，腾出的显存让 KV 从 16.9 万涨到 35 万 token、状态槽从 63 涨到 132。并发 16：总吞吐 16.5k → 28.2k（+71%），输出 177 → 304 token/s，TTFT P50 7.4 → 0.6 秒，E2E P99 47 → 32 秒，命中率 67% → 76%（理想 80%）。并发 1 的 TPOT 19.6 → 12.4 毫秒（读 FP8 权重的下限 9.2）。Microbenchmark：冷 prefill 快 1.4 倍（约 880 TFLOPS 等效），decode 批 16 为 17.5 毫秒。并发 16 下 TPOT P50 仍有 45 毫秒，主要是别的请求的 prefill 块插在 decode 之间。"),
    ("O4", "o4-e5b-chunk16k", "E5b + --chunked-prefill-size 16384",
     "更大的 prefill 分块（InferenceX 配方用 16384）：每块的固定开销摊得更薄；代价是 level 3 的 checkpoint 网格变粗。",
     "不划算。冷 prefill 只快约 1%（612–623 对 602–617 TFLOPS），说明 8k 分块的固定开销本来就很小。端到端并发 16 总吞吐持平（16.4k 对 16.5k），"
     "TTFT P50 7.4 → 8.5 秒；低并发时命中率明显下降（并发 1：67% → 55%），因为 checkpoint 只落在 16k 的整数倍上，前缀能复用的部分变少。"
     "顺带：修好的 decode 测量这次跑出了批 16（同时 16 个），每 token 24.9 毫秒。"),
    ("O5", "o5-e5b-kvfp8", "E5b + --kv-cache-dtype fp8_e4m3",
     "16 层 full attention 的 KV 减半，KV 池约翻倍；attention 只占 prefill 的 11%，主要看容量收益。", "不划算。KV 池确实翻倍（33.7 万 token），并发 16 的 TTFT P50 7.4 → 1.1 秒，命中率只多 1.4 个百分点；但 TPOT P50 55 → 79 毫秒、E2E P99 47 → 55 秒，总吞吐持平。和 kernel 测量一致：FA3 的 FP8 KV 路径 extend 只有约 410 TFLOPS（bf16 约 700），decode 也不更快。"),
    ("O6", "o6-e5b-lpm", "E5b + --schedule-policy lpm",
     "按最长前缀匹配排序，同一批里共享前缀的请求一起处理（来自 qwen38-fn-rubin 的调度思路，main 已有）。",
     "不划算。并发 16 总吞吐持平（16.4k），命中率 67% → 68%；TTFT P50 7.4 → 4.1 秒，但 P90 12.9 → 22.7 秒：前缀匹配短的请求被一直往后排，尾部变差。"
     "我们的负载里同一家族的请求本来就共享前缀，默认的先来先服务已经能命中，lpm 的排序收益很小。"),
    ("O7", "o7-e5a-mtp", "E5a + MTP 投机解码（NEXTN，3 步，4 个 draft token）",
     "模型自带 1 层 MTP：降低 TPOT、提高单用户速度；要测真实接受长度。基于 E5a，因为移植的 skip-insert patch 没考虑投机解码。",
     "接受长度约 3.1（每次验证平均出 3.1 个 token）。并发 1：TPOT 20.3 → 8.5 毫秒，总吞吐 3.8k → 7.9k，翻倍；decode 批 8 也只要 9.2 毫秒。"
     "但显存变少了：日志里中间状态缓存是 0 GB（main 默认已经用重放方式，只有约 0.1 GB 的环形缓冲），真正占显存的是 MTP 草稿层权重 5.5 GB；加上 E5a 每个请求占 3 个状态槽（skip-insert 补丁没适配投机解码），结果 KV 13.8 万 token、状态槽 36、同时运行上限 12，并发 16 总吞吐 15.7k（E5a 15.3k），TTFT P50 15.1 秒。"
     "和 O7b 比：ReplaySSM 没有多出状态槽（都是 36），KV 反而少 1.6 万，并发 ≥8 时 O7 更好。叠加时用 O7 的设置。"),
    ("O8", "o8-e5b-qknormrope", "E5b + --enable-fused-qk-norm-rope",
     "qwen38-fn-rubin 的 QK-norm + RoPE 融合，main 上是一个开关；只有 16 层 attention，预计收益小。",
     "没有可测的收益：并发 16 总吞吐 16.3k（O0 16.5k），其他各档都在噪声范围内。"),
    ("O9", "o9-e5b-gdngraph", "E5b + SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND=1",
     "把 GDN prefill 放进可打断的 prefill CUDA graph，减少 kernel 启动开销（main 的环境变量）。",
     "没有收益：各档都和 O0 持平（并发 16 总吞吐 16.1k）。8k 分块的 prefill 里 kernel 启动开销本来就很小，和 O4 的结论一致。"),
    # Follow-ups (queue_extra.sh) from the first sweep and the kernel microbenchmarks.
    ("O1b", "o1b-e5b-ssmbf16-fiprefill", "O1 + --linear-attn-prefill-backend flashinfer",
     "kernel 测量发现：状态是 bf16 时 SGLang 让 GDN prefill 走 Triton，比 FlashInfer 慢 2.5 倍（8k 块 45 对 18 毫秒）。强制用 FlashInfer，拿回 O1 在 prefill 上的损失。",
     "prefill 损失拿回来了：冷 prefill 回到 606–620 TFLOPS（O0 为 602–617，O1 为 579–594）。端到端仍和 O0 持平（并发 16 总吞吐 16.7k），原因同 O1：bf16 权重下先满的是 KV 池。留到 FP8 权重上叠加。"),
    ("O2b", "o2b-e5b-int8ckpt64", "E5b + --enable-int8-mamba-checkpoint --int8-mamba-ckpt-size 64",
     "O2 的修正：int8 池限制在 64 个槽（约 2.4 GB），让它放得下。",
     "能启动，端到端和 O0 持平（并发 16 总吞吐 16.8k 对 16.5k，在噪声范围内）。A 负载的缓存前缀只有 4 个 family，缓存状态数量本来就不是瓶颈；多轮负载上缓存的前缀多得多，到时再测。"),
    ("O2c", "o2c-e5b-int8ckpt-mem086", "E5b + --enable-int8-mamba-checkpoint，--mem-fraction-static 0.86",
     "O2 的另一种修正：int8 池保持默认大小，静态池让出 4% 显存。",
     "变差。静态池让出的 4% 让 KV 降到 14.3 万 token、状态槽降到 52：并发 16 总吞吐 13.6k（−17%），TTFT P50 14.9 秒。int8 池要放就用 O2b 的方式限制大小。"),
    # From the InferenceX low-latency recipe (PR #5233, override_2p_pp2_1d_tp8_c1b1); queue_recipe.sh.
    ("O4h", "o4h-e5b-chunk32k", "E5b + --chunked-prefill-size 32768 --max-prefill-tokens 32768 --cuda-graph-max-bs-prefill 32768",
     "InferenceX 低延迟配方的 prefill 分块 32768，prefill CUDA graph 也抓到 32768。和 O0（8k）、O4（16k，graph 自动抬到 16384）连成一条曲线。",
     "没跑起来：启动时显存不够（OOM）。把 prefill CUDA graph 抓到 32768 要多占几 GB，在 --mem-fraction-static 0.90 下放不下。O4（16k）只快约 1%，就不再降显存比例重试。"),
    ("O6b", "o6b-e5b-spf", "E5b + --schedule-policy shortest-prefill-first",
     "同一配方的调度策略：最短 prefill 优先，和 O0（先来先服务）、O6（最长前缀匹配）比 TTFT P50/P90。",
     "有利有弊。并发 16 总吞吐 16.5k → 17.4k（+5%），TTFT P50 7.4 → 2.5 秒；但 P90 12.9 → 22.0 秒，和 lpm 一样，长 prefill 的请求一直被往后排。"
     "如果 SLO 看 P50 而不是 P90，这是一个便宜的改进；叠加阶段要和 P90 一起权衡。"),
    ("O10", "o10-e5b-nodecodetrack", "E5b + --disable-mamba-decode-tracking --mamba-max-states-per-path 3",
     "开了 skip-decode-insert 以后，decode 时跟踪的状态永远不会进 radix 树，可能白占状态槽；同时每条前缀路径最多缓存 3 个状态（配方的设置）。看能不能放松准入上限（约 15）。",
     "没跑起来：--disable-mamba-decode-tracking 在 server_info 里有这个字段，但命令行不接受（unrecognized arguments）。改用 O10b。"),
    ("O10b", "o10b-e5b-trackint1m", "E5b + --mamba-track-interval 1048576 --mamba-max-states-per-path 3",
     "O10 的替代写法（配方原样）：跟踪间隔设成 1M token，decode 期间实际上不再保存状态；每条前缀路径最多缓存 3 个状态。",
     "变差。命中率 67% → 47%，并发 16 总吞吐 16.5k → 12.9k（−22%），TPOT P50 55 → 67 毫秒；准入上限也没放开（decode 批 16 仍只同时跑 12 个）。"
     "最可能的原因是每条前缀路径最多 3 个状态：level 3 在一条 32k 前缀上每 8k 存一个状态，限成 3 个就丢掉了能命中的存档点。配方是给 PD 分离的 prefill 节点用的，不适合我们的单卡前缀缓存。"),
    # Second single-change sweep, on the online-FP8 base (O3b) where the stack will be built; queue_fp8.sh.
    ("F1", "f1-fp8-ssmbf16-fi", "O3b + --mamba-ssm-dtype bfloat16 --linear-attn-prefill-backend flashinfer",
     "O1b 搬到 FP8 上：bf16 权重下先满的是 KV 池，掩盖了状态槽翻倍的作用；FP8 权重让 KV 池翻倍后再看。", "小幅提升：状态槽 132 → 261、同时运行上限 64 → 128；并发 16 总吞吐 28.2k → 29.0k（+3%），其余各档持平。decode 批 64 能全部同时跑（O3b 只跑 39 个），对更高并发和 MTP（MTP 会减少状态槽）有用，叠加时保留。"),
    ("F2", "f2-fp8-mixedchunk", "O3b + --enable-mixed-chunk",
     "decode 步和 prefill 分块合在一个 batch 里跑，不再排在 prefill 后面；针对 O3b 并发 16 时 TPOT 45 毫秒里被 prefill 插队的部分。", "持平：并发 16 总吞吐 28.3k、每 token P50 44.8 毫秒（O3b 45.4）。不采用。"),
    ("F3", "f3-fp8-compile", "O3b + --enable-torch-compile",
     "decode 的 CUDA graph 用 torch.compile 生成（批 ≤32），减少小算子开销。", "持平：并发 16 总吞吐 28.5k，decode 批 16 为 17.2 毫秒（O3b 17.5）。不采用。"),
    ("F4", "f4-fp8-gdndecode-fi", "O3b + --linear-attn-decode-backend flashinfer",
     "GDN decode 换成 FlashInfer 内核（默认 Triton）；48 层 GDN 每步都要读写状态。", "变差：decode 步更慢（批 16：25.6 对 17.5 毫秒），并发 16 总吞吐 24.6k（−13%）、每 token P50 53 毫秒。保持默认 Triton。"),
    ("F5", "f5-fp8-decattn-fi", "O3b + --decode-attention-backend flashinfer",
     "16 层 full attention 的 decode 换成 FlashInfer（默认 FA3），上下文到 40k。", "有效：decode 步更快，上下文越长、批越大越明显（批 64 / 2 万上下文 26.6 对 30.6 毫秒；批 16 / 4 万上下文 18.6 对 20.9 毫秒）。并发 16 总吞吐 28.2k → 31.1k（+10%），每 token P50 45.4 → 40.0 毫秒；并发 1 持平。叠加时采用。"),
    ("F6", "f6-fp8-spf", "O3b + --schedule-policy shortest-prefill-first",
     "O6b 搬到 FP8 上：在 bf16 上并发 16 吞吐 +5%、TTFT P50 降到 2.5 秒，但 P90 变差。", "吞吐 +1%（28.5k）；首 token P90 5.0 → 4.4 秒（并发 8：4.1 → 3.0 秒），P50 不变。FP8 后准入不再卡住，它只剩改善尾延迟的作用，代价小，叠加阶段再测。"),
    ("F7", "f7-fp8-mtp3", "E5a + --quantization fp8 + MTP（NEXTN，3 步，4 个 draft token）",
     "O7 搬到 FP8 上：bf16 上接受长度约 3.1、单用户快 2.4 倍，但显存不够导致高并发变差；FP8 腾出 20 GB 后再看。", "FP8 之后第二大的一步。平均每次验证接受 3.0–3.3 个 token。并发 1：每 token 12.4 → 5.7 毫秒，总吞吐 6.1k → 11.3k（1.9 倍）；并发 8：22.1k → 31.4k（+42%）；并发 16：28.2k → 34.3k（+21%），每 token P50 45 → 39 毫秒。代价：状态槽 105、同时运行上限 35；命中率 76% → 70%（E5a 没有 prefill-only 缓存补丁）。"),
    ("F7b", "f7b-fp8-mtp6", "E5a + --quantization fp8 + MTP（NEXTN，6 步，7 个 draft token）",
     "InferenceX 低延迟配方的投机步数：更长的草稿，接受长度能否再涨，验证代价是否划算。", "低并发略好、高并发略差：接受 3.8–4.4 个 token，并发 1 每 token 5.6 毫秒，并发 4 总吞吐 23.0k（3 步 22.2k），并发 16 为 33.5k（3 步 34.3k）。取舍看更重视单用户延迟还是总吞吐。"),
    # Stacking stage (queue_stack.sh): the FP8-sweep winners combined, plus the stage accuracy check.
    ("S0", "s0-e5b-acc", "E5b（bf16 权重）只做精度检查，不跑吞吐",
     "阶段精度的参照：长上下文逐 token NLL / top-1 和 GSM8K。", "参照值：GSM8K 1319 题 88.2%；长上下文逐 token 对比作为后面各组合的基准。"),
    ("S1", "s1-fp8-mtp3-fidec", "E5a + --quantization fp8 + MTP 3 步 + --decode-attention-backend flashinfer",
     "F7 + F5：MTP 的草稿和验证都要做 decode 注意力，FlashInfer 注意力 decode 应该叠得上去。", "和 F7 一样（并发 16 总吞吐 34.3k，并发 1 每 token 5.7 毫秒）：FlashInfer 注意力 decode 叠在 MTP 上没有再加分——MTP 的验证走 prefill 注意力后端，草稿步本身很小。命中率 69%（E5a 每个请求 3 个状态槽）。"),
    ("S2", "s2-fp8-mtp3-fidec-ssmbf16", "S1 + --mamba-ssm-dtype bfloat16 --linear-attn-prefill-backend flashinfer",
     "+ F1：MTP 把状态槽降到 105、同时运行上限 35，bf16 状态把它们翻倍。带精度检查。", "bf16 状态把状态槽 105 → 144（同时运行上限 48），KV 也涨到 39.5 万 token；并发 16 命中率 69% → 74%，总吞吐 34.3k → 37.6k（+10%），每 token P50 35 毫秒。精度：GSM8K 88.7%（参照 88.2%），长上下文 top-1 一致 96.3%，平均 NLL +0.0025，可以忽略。"),
    ("S3", "s3-s2-spf", "S2 + --schedule-policy shortest-prefill-first", "+ F6：看首 token 尾延迟能否再降。", "并发 16 总吞吐 38.1k（S2 37.6k），每 token P50 34.7 毫秒，首 token P90 5.3 → 4.6 秒；并发 4 略降（21.0k 对 21.8k）。"),
    ("S4", "s4-s2-mtp6", "S2，但 MTP 6 步 / 7 个 draft token", "F7b 在低并发更好：在完整叠加上再比一次 3 步和 6 步。", "目前最好：并发 16 总吞吐 38.8k（默认参数 6.1k 的 6.3 倍），接受 4.2 个 token，首 token P50 0.83 秒；并发 4 为 23.1k。并发 1 每 token 6.0 毫秒（3 步 6.3），差别在噪声范围内。"),
    ("S5", "s5-fp8-fidec-ssmbf16", "E5b + --quantization fp8 + FlashInfer 注意力 decode + bf16 状态（不开 MTP）",
     "不用投机解码时的最好组合（保留 prefill-only 缓存补丁，命中率更高）；带精度检查。", "没跑出来：精度检查的长上下文逐 token 对数概率要多分配 1.9 GB，显存不够，服务器崩溃（不开 MTP 时 --mem-fraction-static 0.90 只留了 1.8 GB）。是精度脚本的问题，不是服务的问题；为省预算暂不重跑。"),
    ("S6", "s6-s2-fp8ckpt", "S2，但用官方 FP8 检查点代替在线量化",
     "O3 比 O3b 多 1.5 万 token 的 KV、+2%：看叠加后是否仍然更好。带精度检查。", "和在线量化差别在噪声内：并发 16 总吞吐 38.4k（S2 37.6k），KV 41.9 万 token（多 2.4 万）。精度：GSM8K 87.9%，长上下文 top-1 一致 97.0%，平均 NLL +0.0041。"),
    ("O7b", "o7b-e5a-mtp-replayssm", "O7 + --enable-linear-replayssm-spec",
     "megakernel 调研的估算：MTP 时每个运行中的请求要多存约 604 MB 的中间状态，ReplaySSM 改成从环形缓冲重放，省下状态池给更多并发。",
     "估算不成立：O7 的日志里中间状态缓存本来就是 0 GB（main 默认已经是重放方式），所以 ReplaySSM 省不出东西。"
     "状态槽仍是 36、同时运行上限 12，KV 反而少 1.6 万 token（13.8 万 → 12.3 万）；这个开关还会强制状态用 fp32，和 bf16 状态冲突。"
     "并发 1 总吞吐 7.7k（O7 7.9k），并发 16 为 15.1k（O7 15.7k）。不采用。MTP 在 bf16 权重下高并发变差的真正原因是草稿层权重 5.5 GB 和每个请求 3 个状态槽，"
     "已由 FP8 权重（F7：状态槽 105、上限 35，并发 16 +21%）解决。"),
]

# Experiments waiting on the user's choice of realistic workload (Pareto / cache-hit definition).
DEFERRED = {"c-e5a-live", "c-e5a-l2", "b-e5b", "b-e5a-l2", "c-e5a-stub", "c-e5a-hicache"}

# Ideas from the side branches, judged for one H100 (SM90).
# status codes (the page shows them in Chinese): tested | porting | running | next | planned | investigating | not portable
OPTIMIZATIONS = [
    ("qwen38-fn-rubin", "只在 prefill 阶段做 mamba radix 缓存（--radix-cache-skip-decode-insert）：每个运行中的请求占用的状态槽从 5 个降到 2 个",
     "能（纯 Python）", "tested",
     "直接针对实测瓶颈（c≥8 时状态槽争用）。上游 PR 42660 还没合进 main；cherry-pick 有 8 个文件冲突，已按 main 的语义手工合并"
     "（修正了合并后装饰器错位；main 已删除 inflight_middle_chunks，改用 req.extend_is_final）。patch：patches/h100-skip-decode-insert.patch，对应 E5b。"),
    ("Qwen3.8 推荐配置（main 自带）", "减少每请求状态槽：SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1 + --mamba-radix-cache-strategy extra_buffer_lazy（5 → 3）",
     "能（main 已有）", "tested", "main 里 Qwen3.8-Flash-Next 单卡（RTX Pro 6000）推荐配置用了这两个开关；不用改代码。H100 上 c=16 总吞吐 +6%（E5a），增益全部来自 lazy（E5a1/E5a2）。"),
    ("main 自带", "限制每条路径保存的状态数（--mamba-max-states-per-path）", "能", "tested",
     "O10b：限成每条路径 3 个状态后命中率 67% → 47%、并发 16 吞吐 −22%，丢掉了能命中的存档点。不采用。"),
    ("qwen38-fn-rubin", "GDN 前缀 radix 快照（在 prompt 边界保存递归状态）",
     "思路可以；u-cache 内核不行（依赖 tcgen05）", "tested", "main 上已有同样的思路：--hybrid-cache-checkpoints-level 3（E1/E3）。"),
    ("qwen38-fn-rubin", "mamba 状态存到主机内存（混合模型的 HiCache）",
     "能", "planned", "已确认在优化范围内。负载 C 在 c≥8 时工作集 26–48 万 token，远超 16.9 万的 KV 池；"
     "c-e5a-hicache 已写好（--enable-hierarchical-cache --hicache-size 40，容器内存 128 GiB），等负载定下来再跑。注意它和 int8 checkpoint 互斥。"),
    ("qwen38-fn-rubin", "单条长序列的 GDN prefill 上下文并行切分",
     "思路可以；代码依赖 sm≥100 的状态池", "not portable",
     "profile 显示 H100 上 25k token 的冷 prefill 里 GDN 递归只占 GPU 时间的 3.2%（GEMM 79%，attention 11%），切分 GDN 收益很小。"),
    ("qwen38-fn-rubin", "GDN prefill 前段融合（conv、split-qkv、l2norm、alpha）",
     "大概率可以（Triton/CUDA）", "not portable",
     "不值得移植：profile 显示 GDN 前段（conv、l2norm、gating、qkv 切分）只占冷 prefill GPU 时间的 2.2%，全部融合掉也只省约 2%。"),
    ("qwen38-fn-rubin", "融合 QK-norm + RoPE + gate（按行分块）", "能（main 有 --enable-fused-qk-norm-rope）", "tested",
     "O8：各档都在噪声范围内，没有可测收益。"),
    ("qwen38-fn-rubin", "最短 prefill 优先 / batch 内前缀去重", "能", "tested",
     "O6（lpm）：吞吐持平，P90 变差。O6b（最短 prefill 优先）：并发 16 吞吐 +5%、首 token P50 7.4 → 2.5 秒，P90 变差。F6（FP8 上）：吞吐 +1%、首 token P90 −13%。"),
    ("qwen38-fn-rubin", "QSA、PLE、hyper-connections、NVFP4 MoE、VR200/GB300 GEMM 参数", "不能", "not portable",
     "属于 Flash-Next（MoE）架构，或者依赖只有 Blackwell 才有的指令。"),
    ("sgl-nvidia-mega", "Qwen3.5 decode megakernel（MTP 验证 + EAGLE draft）", "原理上能，现成代码几乎用不上", "planned",
     "sm_100/103 多半是声明出来的限制：GDN、注意力前后段、low-M 投影只用 sm_90 也有的指令。只有 Blackwell 能跑的是 NVFP4 MoE、tcgen05 注意力和 FP4 量化，正好我们用不到；"
     "而我们需要的 dense MLP（权重字节的 67%）它没有，GDN 和注意力内核按 397B 在 TP8 下的形状写死。我们 decode 每步已达读权重下限的 1.28 倍（带宽利用 78%，与 Hazy 在 H100 上的 megakernel 相当），"
     "Hopper megakernel 预计 bs=1 只快 7–12%，整体移植 60 人日以上；MTP（约 2 倍）和 FP8（1.3–1.5 倍）只需改参数，先做这两个（notes/megakernel_sm90.md）。"),
    ("sgl-nvidia-mega", "GDN prefill 的 split-conv（避免 torch.split 拷贝；QKV 宽 10240 超过 8192 的融合上限）",
     "能（Triton）", "not portable", "不值得移植：profile 证实它属于 GDN 前段，整个前段只占 2.2%。"),
    ("InferenceX / megakernel", "MTP 投机解码（NEXTN）", "能（main 已有）", "tested",
     "O7（bf16 权重）：接受长度约 3.1，单用户每 token 20.3 → 8.5 毫秒，但显存不够，高并发变差。F7（FP8 上 3 步）：单用户 5.7 毫秒，并发 16 吞吐 +21%；F7b（6 步）低并发更好、高并发略差。叠加阶段采用。"),
    ("本工作", "用上默认显存比例下闲置的 15.8 GB（--mem-fraction-static 0.90）", "能", "tested", "E2/E3：KV 8 万 → 16.9 万 token，状态槽 28 → 63。"),
    ("本工作", "更小的 SSM 状态：--mamba-ssm-dtype bfloat16 或 --enable-int8-mamba-checkpoint", "能（main 已有）", "tested",
     "O1 / O1b：bf16 状态槽位 63 → 125，但 bf16 权重下先满的是 KV 池，端到端持平；O2b 持平，O2c 变差。F1（FP8 上）：状态槽 132 → 261，并发 16 +3%，叠加时保留。"),
    ("本工作（profile）", "FP8 权重和 GEMM（官方 Qwen3.8-27B-FP8 检查点，128×128 分块）", "能（H100 原生支持 FP8）", "tested",
     "profile：25k 冷 prefill 中 GEMM 占 79% 的 GPU 时间，prefill 受算力限制。O3b（在线量化）：权重 51 → 30 GB，并发 16 吞吐 +71%，目前最大的一步。O3（官方分块检查点）：比在线量化再 +2%（权重少 1.7 GB，KV 多 1.5 万 token）。"),
    ("main 自带", "FP8 KV cache（--kv-cache-dtype fp8_e4m3）", "能", "tested",
     "O5：KV 池翻倍，但 FA3 的 FP8 KV 路径更慢，并发 16 的 TPOT 55 → 79 毫秒，吞吐持平。在 A 上不采用。"),
    ("InferenceX 配方", "prefill 分块 16384（--chunked-prefill-size / --max-prefill-tokens）", "能", "tested",
     "O4（16k）：prefill 只快约 1%，低并发命中率下降；O4h（32k）启动 OOM。不采用。"),
    ("main 自带", "GDN prefill 进 CUDA graph（SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND）", "能", "tested",
     "O9：各档持平，没有收益。"),
    ("main 自带", "mixed chunk：decode 和 prefill 分块合批（--enable-mixed-chunk）", "能", "tested",
     "F2：持平，不采用。"),
    ("main 自带", "decode 用 torch.compile（--enable-torch-compile）", "能", "tested",
     "F3：持平，不采用。"),
    ("main 自带", "换内核后端：GDN decode 用 FlashInfer、注意力 decode 用 FlashInfer", "能", "tested",
     "F4（GDN decode 用 FlashInfer）：并发 16 吞吐 −13%，不采用。F5（注意力 decode 用 FlashInfer）：并发 16 吞吐 +10%、每 token 45 → 40 毫秒，采用。prefill 侧的 GDN 后端已由 kernel 测量和 O1b 定下来（FlashInfer）。"),
    ("main 自带", "调整 Mamba-Ratio / KV-Ratio（--mamba-full-memory-ratio，默认 0.9）", "能", "analyzed",
     "按数据集算（见“显存怎么分”）：开了 MTP 后状态池大小由 --max-mamba-cache-size 直接指定，这个比例几乎不起作用；真正的旋钮是 "
     "--max-mamba-cache-size 和 --max-running-requests。目标值：max-running 32，max-mamba-cache-size 约 160（3×32 个运行槽 + 每个驻留会话约 1 个 checkpoint）。"),
    ("main 自带", "每条路径只留 1 个 checkpoint（--hybrid-cache-checkpoints-level 2，或 level 3 加 --mamba-max-states-per-path 1）", "能", "next",
     "现在用的 level 3 不限数量：每个 prefill 分块（8192）和每 256 个 decode token 都存一份 SSM state，按数据集算每个会话约 3.4 份。"
     "限成 1 份后，32 棵树时 checkpoint 从约 89 个降到约 26 个，省约 4.8 GiB 给 KV。"),
    ("main 自带", "extra_buffer_lazy（--mamba-radix-cache-strategy extra_buffer_lazy）", "能（只限 AGG，PD 的 decode 节点不支持）", "tested",
     "每个运行中的请求少占 2 个状态槽（5 → 3）；32 个运行请求省约 4.9 GiB。所有 S 系列配置都已开启。"),
    ("main 自带", "Unified Memory Pool（--enable-unified-memory，KV 和 Mamba 共用一个池、按需伸缩）", "能（需 --mamba-backend triton）", "next",
     "比例变成只是启动时的目标值，运行时动态调整。代价：会关掉 Replay SSM，MTP 改用完整快照，每个运行请求多约 0.26 GiB（32 个约 8 GiB），"
     "并且不能和 HiCache 一起用。值不值要靠驻留曲线实测。"),
]


# Short legend names for the charts (Chinese, like the rest of the tracker).
SHORT = {
    "E0": "基线：main 默认参数", "E1": "只开 level 3 checkpoint", "E2": "只把显存比例调到 0.90",
    "E3": "level 3 + 显存 0.90", "E4": "E3 + prefill 分块 4096", "E0r": "关掉前缀缓存（下限）",
    "E5a": "E3 + 状态槽 5→3（lazy + skip-lock）", "E5a1": "E3 + 只开 lazy", "E5a2": "E3 + 只开 skip-lock",
    "E5b": "E5a + prefill-only 缓存（移植 patch）",
    "E5a-L2": "E5a 但 checkpoint 用 level 2", "E5a-stub": "E5a，历史按 stub 重发（AgentX 语义）",
    "E5a-HiC": "E5a + HiCache（主机内存 40 GB）",
    "O0": "E5b 重跑（带 microbenchmark）", "O1": "E5b + bf16 SSM 状态", "O2": "E5b + int8 状态 checkpoint",
    "O3": "E5b + FP8 权重", "O3b": "E5b + 在线 FP8 量化", "O4": "E5b + prefill 分块 16384", "O5": "E5b + FP8 KV", "O6": "E5b + lpm 调度",
    "O7": "E5a + MTP 投机解码", "O1b": "O1 + FlashInfer GDN prefill", "O2b": "E5b + int8 checkpoint（64 槽）",
    "O2c": "E5b + int8 checkpoint（显存 0.86）", "O7b": "O7 + ReplaySSM", "O4h": "E5b + prefill 分块 32768", "O6b": "E5b + 最短 prefill 优先", "O10": "E5b + 关 decode 状态跟踪", "O10b": "E5b + 状态跟踪间隔 1M", "F1": "FP8 + bf16 状态 + FlashInfer prefill", "F2": "FP8 + mixed chunk", "F3": "FP8 + torch.compile", "F4": "FP8 + FlashInfer GDN decode", "F5": "FP8 + FlashInfer 注意力 decode", "F6": "FP8 + 最短 prefill 优先", "F7": "FP8 + MTP 3 步", "F7b": "FP8 + MTP 6 步", "S0": "精度参照（bf16）", "S1": "FP8 + MTP3 + FI 注意力 decode", "S2": "S1 + bf16 状态", "S3": "S2 + 最短 prefill 优先", "S4": "S2，MTP 6 步", "S5": "FP8 + FI decode + bf16 状态（无 MTP）", "S6": "S2，官方 FP8 检查点", "O8": "E5b + 融合 QK-norm/RoPE", "O9": "E5b + GDN prefill CUDA graph",
}

# Runs on workloads B/C/D: label -> (config id shared with workload A, so colors match across workloads).
WORKLOAD_RUNS = {
    "c-e5b-live": "E5b", "c-e5a-live": "E5a", "c-e5a-l2": "E5a-L2", "c-e5a-stub": "E5a-stub", "c-e5a-hicache": "E5a-HiC",
    "b-e5b": "E5b", "b-e5a-l2": "E5a-L2",
}
WORKLOAD_NAMES = {"A": "A：PDF 形状，4 篇共享文档", "B": "B：固定前缀边界", "C": "C：多轮 agentic 会话", "D": "D：跨用户共享前缀 + 多轮", "D2": "D2：一个系统提示 + 会话历史，按请求平均共享 80%", "R": "R：真实 Claude Code 轨迹回放，按 token 加权共享 80%"}
GPUS = 1  # every run uses one H100, so per-GPU throughput equals the total


def runs_rows() -> list[dict]:
    """One row per (config, concurrency). Token rates are per GPU; latencies at p50/p90/p99."""
    rows = []
    order = {e[1]: i for i, e in enumerate(EXPERIMENTS)}
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "raw", "*.json")), key=lambda p: order.get(os.path.basename(p)[:-5], 99)):
        if os.path.basename(p).startswith(("h200-", "prof-", "kernels-")):  # not an H100 throughput sweep
            continue
        r = json.load(open(p))
        exp = next((e for e in EXPERIMENTS if e[1] == r["label"]), None)
        run = WORKLOAD_RUNS.get(r["label"]) or (exp[0] if exp else r["label"])
        wl = r.get("variant", "A")  # runs before workloads B/C existed are all A
        for lvl in r.get("levels", []):
            s = lvl["summary"]
            row = {
                "run": run, "name": SHORT.get(run, r["label"]), "config": r["label"], "workload": wl,
                "workload_name": WORKLOAD_NAMES.get(wl, wl), "concurrency": lvl["concurrency"],
                "gpus": GPUS, "req_per_s": round(s["req_per_s"], 4),
                # input = every prompt token; new = the prompt tokens not served from the prefix cache
                # (what prefill actually computes, SGLang's #new-token); total = input + output
                "total_tok_per_s_gpu": round((s["input_tok_per_s"] + s["output_tok_per_s"]) / GPUS, 1),
                "input_tok_per_s_gpu": round(s["input_tok_per_s"] / GPUS, 1),
                "new_tok_per_s_gpu": round(s["uncached_input_tok_per_s"] / GPUS, 1),
                "output_tok_per_s_gpu": round(s["output_tok_per_s"] / GPUS, 1),
            }
            for q in ("p50", "p90", "p99"):
                row[f"ttft_{q}_s"] = round(s[f"ttft_{q}"], 3)
                row[f"tpot_{q}_ms"] = round(s[f"tpot_{q}"] * 1e3, 2)
                # interactivity = output tokens/s seen by one user = 1/TPOT; at p99 TPOT it is the slowest 1%
                row[f"interactivity_{q}"] = round(1.0 / s[f"tpot_{q}"], 2)
                row[f"e2e_{q}_s"] = round(s[f"e2e_{q}"], 2)
            row["cache_hit"] = round(s["cache_hit_rate"], 3)
            row["ideal_hit"] = round(s["ideal_cache_hit_rate"], 3)
            rows.append(row)
    return rows


def micro_rows() -> list[dict]:
    """Server-level microbenchmarks (bench --micro): one row per measured point, long format."""
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "raw", "*.json"))):
        r = json.load(open(p))
        m = r.get("micro")
        if not m or os.path.basename(p).startswith(("h200-", "prof-", "kernels-")):
            continue
        exp = next((e for e in EXPERIMENTS if e[1] == r["label"]), None)
        run = exp[0] if exp else r["label"]
        base = {"run": run, "name": SHORT.get(run, r["label"]), "config": r["label"], "max_running": m.get("max_running")}
        for x in m.get("prefill_cold", []):
            rows.append({**base, "kind": "prefill_cold", "x": x["input_len"], "ctx": x["input_len"], "wall_s": round(x["wall_s"], 4),
                         "tok_per_s": round(x["tok_per_s"], 1), "tflops": round(x["tflops"], 1), "mfu": round(x["mfu_bf16"], 4)})
        for x in m.get("prefill_cached", []):
            rows.append({**base, "kind": "prefill_cached", "x": x["prefix"], "ctx": x["prefix"] + x["suffix"], "wall_s": round(x["wall_s"], 4),
                         "tok_per_s": round(x["suffix"] / x["wall_s"], 1), "cached_tokens": max(c or 0 for c in x["cached_tokens"])})
        for x in m.get("decode", []):
            if "error" in x or x.get("tpot_steady_ms") is None:
                continue
            rows.append({**base, "kind": "decode", "x": x["batch"], "ctx": x["ctx"], "tpot_ms": round(x["tpot_steady_ms"], 3),
                         "decode_tok_per_s": round(x["decode_tok_per_s"], 1), "achieved_batch": x.get("achieved_batch", x["batch"])})
    cols = ["run", "name", "config", "max_running", "kind", "x", "ctx", "wall_s", "tok_per_s", "tflops", "mfu",
            "cached_tokens", "tpot_ms", "decode_tok_per_s", "achieved_batch"]
    return [{c: r.get(c, "") for c in cols} for r in rows]


def kernel_rows(label: str = "k1") -> tuple[list[dict], list[dict]]:
    """Kernel microbenchmarks (modal_kernels.py): the GEMM roll-up by token count, and the headline A/B pairs."""
    p = os.path.join(ROOT, "results", "raw", f"kernels-{label}.json")
    if not os.path.exists(p):
        return [], []
    s = json.load(open(p))["sections"]
    gemm = [{"m": r["M"], "bf16_ms": round(r["bf16_ms"], 3), "fp8_ms": round(r["fp8_ms"], 3),
             "fp8_gemm_only_ms": round(r["fp8_gemm_only_ms"], 3), "act_quant_ms": round(r["act_quant_ms"], 3),
             "speedup": round(r["speedup_fp8"], 3)} for r in s["gemm"]["info"]["rollup"]]

    def pick(sec, **kw):
        return next(r for r in s[sec]["records"] if all(r.get(k) == v for k, v in kw.items()))

    roll = {r["M"]: r for r in s["gemm"]["info"]["rollup"]}
    g8 = lambda impl, dt: pick("gdn", kind="prefill", T=8192, impl=impl, state_dtype=dt, ckpt_every=0)["model_ms_48_layers"]
    gd = lambda dt: pick("gdn", kind="decode", B=16, state_dtype=dt)["model_ms_48_layers"]
    ax = lambda kv: pick("attn", kind="extend", q_len=8192, prefix=32768, kv_dtype=kv)["model_ms_16_layers"]
    ad = lambda kv: pick("attn", kind="decode", ctx=20480, B=16, kv_dtype=kv, pages="contig")["model_ms_16_layers"]
    mc = lambda m: pick("mem", kind="mamba_slot_copy", state_dtype="float32", n_slots=1, method=m)["ms"]
    cmp_ = [
        ("线性层（整模型一次前向）", "decode，1 个 token", "bf16", roll[1]["bf16_ms"], "FP8（DeepGEMM，128×128 分块）", roll[1]["fp8_ms"],
         "O3 的上限：decode 每步读权重的时间降到约 62%；激活量化本身占 FP8 时间的 11%。"),
        ("线性层（整模型一次前向）", "prefill，8192 token 一块", "bf16", roll[8192]["bf16_ms"], "FP8（DeepGEMM）", roll[8192]["fp8_ms"],
         "bf16 已到峰值的 80%（790 TFLOPS），FP8 约 1250–1380 TFLOPS；prefill 主要时间在这里。"),
        ("GDN prefill（48 层）", "8192 token", "Triton（bf16 状态时 SGLang 的选择）", g8("triton", "bfloat16"), "FlashInfer，bf16 状态", g8("flashinfer", "bfloat16"),
         "O1 的隐藏代价：SGLang 只在 fp32 状态时选 FlashInfer。FlashInfer 用 bf16 状态在 H100 上能跑、速度不变，改选择逻辑即可。"),
        ("GDN decode（48 层）", "批 16", "fp32 状态", gd("float32"), "bf16 状态", gd("bfloat16"), "状态读写减半，但只占每步约 2 毫秒。"),
        ("全注意力 extend（16 层）", "8192 个新 token 接 32k 前缀", "bf16 KV", ax("bf16"), "FP8 KV（e4m3）", ax("fp8_e4m3"),
         "FA3 的 FP8 KV 路径只有约 410 TFLOPS（bf16 约 700）：FP8 KV 省显存，但长前缀的 prefill 变慢。"),
        ("全注意力 decode（16 层）", "上下文 20k，批 16", "bf16 KV", ad("bf16"), "FP8 KV（e4m3）", ad("fp8_e4m3"),
         "FP8 KV 只读一半字节，但带宽只有 1.3 TB/s（bf16 2.9 TB/s），所以并不更快。"),
        ("Mamba 状态槽拷贝（fp32，1 个槽 151 MB）", "缓存/取回 checkpoint", "SGLang 现在的索引拷贝", mc("sglang_index"), "按槽切片直接拷贝", mc("slice_copy"),
         "索引拷贝只有 824 GB/s；改成切片拷贝到 2.4 TB/s。每次存或取一个状态 checkpoint 都要拷一次。"),
    ]
    cmp_rows = [{"kernel": k, "case": c, "a": a, "a_ms": round(am, 3), "b": b, "b_ms": round(bm, 3), "speedup": round(am / bm, 2), "note": n}
                for k, c, a, am, b, bm, n in cmp_]
    return gemm, cmp_rows


def modal_json(args: list[str]):
    return json.loads(subprocess.run(["modal", *args, "--json"], capture_output=True, text=True, check=True).stdout)


def cost_rows() -> list[dict]:
    bill = modal_json(["billing", "report", "--for", "today", "--show-resources"])
    apps = {a["app_id"]: a for a in modal_json(["app", "list", "--limit", "0"])}  # default lists only the latest 20
    starts = {}
    for p in glob.glob(os.path.join(ROOT, "results", "raw", "*.json")):
        r = json.load(open(p))
        if r.get("started"):
            # keyed by file name: a set-aside run (h200-...) keeps its original label inside the JSON
            starts[os.path.basename(p)[:-5]] = dt.datetime.fromisoformat(r["started"]).replace(tzinfo=dt.timezone.utc)
    # Old stopped apps drop out of `modal app list`; keep the label the previous table gave them.
    prior = {}
    if os.path.exists(os.path.join(OUT, "cost.csv")):
        with open(os.path.join(OUT, "cost.csv"), encoding="utf-8") as fh:
            prior = {r["app_id"]: r["item"] for r in csv.DictReader(fh) if not r["item"].startswith("未识别")}
    per_app: dict[str, float] = {}
    for b in bill:
        if b["environment"] == ENV:
            per_app[b["object_id"]] = per_app.get(b["object_id"], 0.0) + float(b["cost"])
    rows, used = [], set()
    for app_id, cost in sorted(per_app.items(), key=lambda kv: apps.get(kv[0], {}).get("created_at", "")):
        a = apps.get(app_id, {})
        desc = a.get("description", "")
        what = {"wt-yangmin-gpu-smoke": "H100 访问测试", "wt-yangmin-download": "下载权重（CPU）", "wt-yangmin-workloads": "真实负载构建（CPU）"}.get(desc)
        if what is None and cost < 0.05:  # CPU-only workload builds cost cents; GPU runs ~$1
            what = "CPU 任务（构建负载或检查镜像）"
        if what is None and a.get("created_at"):
            created = dt.datetime.fromisoformat(a["created_at"])
            # the container's own start stamp comes 0-5 min after the app is created
            cands = sorted((dt_s, lab) for lab, t in starts.items()
                           if lab not in used and 0 <= (dt_s := (t - created).total_seconds()) < 400)
            if cands:
                what = cands[0][1]
                used.add(what)
            elif a.get("state") == "ephemeral":
                what = "进行中的 GPU 任务"  # its result file does not exist yet, so do not guess which one
            else:
                what = "CPU 任务（构建负载或检查镜像）"
        if what is None:  # billed but unknown to `modal app list`
            what = prior.get(app_id, f"未识别的 app {app_id}")
        if what.startswith("prof403-"):
            what = f"kernel profile {what[8:]}（被 403 拒绝，未采到数据）"
        elif what.startswith("prof-"):
            what = f"kernel profile {what[5:]}"
        exp = next((e[0] for e in EXPERIMENTS if e[1] == what), "")
        rows.append({"item": f"{exp} {what}".strip(), "app_id": app_id, "cost_usd": round(cost, 3),
                     "started": a.get("created_at", ""), "running": a.get("state") == "ephemeral"})
    rows.sort(key=lambda r: r["started"])
    return rows


# Mamba state vs KV memory, worked out from the dataset (wt/resident_demand.py, toy server, p90 over 20 min):
# trees -> (resident KV tokens, checkpoints with a per-path cap of 1, checkpoints at level 3 uncapped, running).
SIZING_DEMAND = {16: (132_000, 8, 29, 5), 32: (360_000, 26, 89, 22), 64: (972_000, 75, 230, 66)}
SLOT_GIB = 0.0764                      # one state slot with BF16 SSM state: SSM 0.0708 + conv 0.0056 (S4 boot log)
REPLAY_GIB = 0.757                     # Replay SSM tuple ring (fixed)
KV_GIB_PER_TOK = {"bf16": 68 * 1024 / 2**30, "fp8": 36 * 1024 / 2**30}   # target + MTP draft per token
POOL_GIB = {"0.90": 36.9, "0.94": 40.0}  # S4 at mem-fraction 0.90 (KV 23.6 + draft 1.5 + 144 slots 11.0 + ring 0.8); +3.2 at 0.94
SIZING_CONFIGS = [  # name, kv dtype, checkpoint mode
    ("bf16 KV · level 3 不限（S4 现状）", "bf16", "L3"),
    ("FP8 KV · level 3 不限", "fp8", "L3"),
    ("bf16 KV · 每路径 1 个 checkpoint", "bf16", "cap1"),
    ("FP8 KV · 每路径 1 个 checkpoint", "fp8", "cap1"),
]


def sizing_rows(max_running: int = 32, slots_per_running: int = 3) -> list[dict]:
    rows = []
    for name, kv, mode in SIZING_CONFIGS:
        for trees, (tok, c1, c3, run) in SIZING_DEMAND.items():
            r = min(max_running, run)
            ck = c1 if mode == "cap1" else c3
            run_gib, ck_gib = r * slots_per_running * SLOT_GIB, ck * SLOT_GIB
            kv_gib = tok * KV_GIB_PER_TOK[kv]
            need = run_gib + ck_gib + REPLAY_GIB + kv_gib
            rows.append({"config": name, "kv_dtype": kv, "ckpt_mode": mode, "trees": trees, "running": r,
                         "ckpt": ck, "slots": r * slots_per_running + ck, "kv_tokens": tok,
                         "state_running_gib": round(run_gib, 2), "state_ckpt_gib": round(ck_gib, 2),
                         "replay_ssm_gib": REPLAY_GIB, "kv_gib": round(kv_gib, 2), "need_gib": round(need, 2),
                         "pool_090_gib": POOL_GIB["0.90"], "pool_094_gib": POOL_GIB["0.94"],
                         "fits_094": "yes" if need <= POOL_GIB["0.94"] else "no",
                         "mamba_share": round((run_gib + ck_gib + REPLAY_GIB) / need, 3)})
    return rows


def write_csv(name: str, rows: list[dict]) -> None:
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    runs = runs_rows()
    write_csv("runs.csv", runs)
    micro = micro_rows()
    if micro:
        write_csv("micro.csv", micro)
    kgemm, kcmp = kernel_rows()
    if kgemm:
        write_csv("kernel_gemm.csv", kgemm)
        write_csv("kernel_cmp.csv", kcmp)
    import re

    queue = [q for f in ("queue_par.sh", "queue_extra.sh", "queue_recipe.sh", "queue_fp8.sh", "queue_stack.sh")
             for q in re.findall(r"^launch (\S+)", open(os.path.join(ROOT, "wt", f)).read(), re.M)]
    # runs in flight right now: their `modal run` CLI is alive on this machine (several H100s at once)
    live = subprocess.run(["pgrep", "-fl", "modal run modal_bench.py::bench"], capture_output=True, text=True).stdout
    in_flight = set(re.findall(r"--label (\S+)", live))

    def status(label: str) -> str:
        p = os.path.join(ROOT, "results", "raw", f"{label}.json")
        if os.path.exists(p):
            return "failed" if "error" in json.load(open(p)) else "done"
        if label in DEFERRED:
            return "deferred"
        if label in in_flight:
            return "running"
        if label in queue:
            return "queued"
        return "planned"

    write_csv("experiments.csv", [
        {"id": e[0], "config": e[1], "flags": e[2], "hypothesis": e[3],
         "status": status(e[1]), "finding": e[4]} for e in EXPERIMENTS])
    write_csv("mem_sizing.csv", sizing_rows())
    write_csv("optimizations.csv", [
        {"source": o[0], "idea": o[1], "runs_on_h100": o[2], "status": o[3], "notes": o[4]} for o in OPTIMIZATIONS])
    costs = cost_rows()
    write_csv("cost.csv", costs)
    print(f"runs={len(runs)} costs={len(costs)} total=${sum(c['cost_usd'] for c in costs):.2f}")
