# 显存划分的理论分析：`--max-mamba-cache-size` 与 `--max-running-requests`

日期 2026-12-04。数字来自最佳组合（FP8 权重 + MTP + BF16 SSM state + FlashInfer decode）的启动日志，以及端到端 trace replay 的离线模拟（`wt/resident_demand.py`，简化服务器：新算词元每秒 1 万，逐词元解码）。

## 单位成本（日志单位 GiB）

| 项 | 数值 |
|---|---|
| 权重后剩余 | 43.34（主模型 FP8 30.19，MTP draft 5.04） |
| 一个 state slot | 0.0764（SSM 0.0708 + conv 0.0028 + conv window 0.0028） |
| 每词元 KV | BF16 64 KiB + draft 4 KiB；FP8 32 KiB + draft 4 KiB |
| 一个 slot 折合 | BF16 KV 约 1,180 词元；FP8 KV 约 2,230 词元 |
| Replay SSM（GDN tuple ring） | 0.757，固定 |
| 现在的划分 | 144 slot（11.0）+ KV 38.7 万词元（25.1），图捕获后还空着 5.94 |

每个在跑请求占 S = 3 个 slot：基础 3，`SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1` 减 1，`extra_buffer_lazy` 的 tracking slot 只先分 1 个（非 lazy 是 2 个）。144 = 3 × 48，48 是开 MTP 时默认的最大在跑请求数，`--mamba-full-memory-ratio` 在这里不起作用。

## 需求（离线模拟，每 10 秒采样）

“驻留需求”= 所有还会继续的链，其最近一次提示在下一轮命中所需的 KV 词元（同一棵树内去重）和 checkpoint 数。

| 会话树 N | 驻留 KV 词元 p50 / p90 / 最大 | checkpoint，每条路径上限 1 | checkpoint，level 3 不设上限 | 在跑请求 p50 / p90 / 最大 |
|---|---|---|---|---|
| 4 | 2.2 万 / 5.5 万 / 7.6 万 | 1 / 4 | 4 / 12 | 0 / 2 / 4 |
| 16 | 3.7 万 / 13.2 万 / 18.3 万 | 2 / 8 | 8 / 29 | 1 / 5 / 14 |
| 32 | 22.3 万 / 36.0 万 / 42.5 万 | 12 / 26 | 43 / 89 | 5 / 22 / 38 |
| 64 | 54.4 万 / 97.2 万 / 106 万 | 34 / 75 | 125 / 230 | 27 / 66 / 83 |

level 3 每 8k 预填充块和每 256 个解码词元各存一个 checkpoint。level 2（默认）只在分叉点和请求结尾存，并且每条路径软上限 1 个；level 3 也可以用 `--mamba-max-states-per-path 1` 加上这个上限。

## 推论

1. 一条 2.5 万词元的会话驻留一次：FP8 KV 约 0.86 GiB，checkpoint 0.076 GiB（上限 1）或约 0.38 GiB（level 3 不设上限，约 5 个）。上限 1 时 checkpoint 只占 8%，不设上限时占三成以上。
2. 64 棵树时 level 3 不设上限需要约 230 个 checkpoint，加上在跑请求的 96 到 144 个，远超 144 个 slot：checkpoint 会不停被驱逐。每条路径上限 1 时只需约 75 个。
3. 上限 1 之后，瓶颈是 KV：64 棵树的 p90 需要约 97 万词元，BF16 只有 38.7 万，FP8 加上用掉空闲显存约 80 万。
4. 平衡点：每条驻留链平均约 1.3 万词元（去重后），80 万 FP8 词元能撑起约 60 条链，所以 checkpoint 预算约 64 个就够；再多的 slot 只是挤占 KV。

## 建议值

- `--max-running-requests 32`：静态负载只需 16；64 棵树时在跑中位数 27，再多也只是在预填充前排队。
- `--max-mamba-cache-size 160` = 3 × 32 + 64。
- `--hybrid-cache-checkpoints-level 2`（每条路径上限 1），或 level 3 加 `--mamba-max-states-per-path 1`。
- `--kv-cache-dtype fp8_e4m3`，`--mem-fraction-static` 约 0.94（图捕获后空着的 5.9 GiB 用掉约 3.5）。
- 保留 `extra_buffer_lazy`（已在用）。它只能用于非 PD 部署。

以上基于简化服务器模型，需要实测验证。
