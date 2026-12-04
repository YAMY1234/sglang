# o0-e5b-micro 里"最多 15 个并发"的成因（Qwen3.8-27B，1×H100，2026-12-04）

这是一次只读调查：读了服务器日志 `/private/tmp/claude-501/s/383407575199/scratchpad/logs/o0.log` 和 `ext/sglang` 的源码，没有启动任何 GPU 或 Modal 任务。下文中 `srt/` 指 `ext/sglang/python/sglang/srt/`，行号以本地工作树为准，"日志 N 行"指 o0.log 的第 N 行。

## 结论

1. **15 不是固定上限，也不是内存不够。** 第 16 个请求是被 skip-decode-insert 补丁新增的 `PrefillAdder._has_mamba_prefill_headroom` 拒绝的（定义在 `srt/managers/schedule_policy.py:2132-2148`，调用点在 `:2176-2177`），返回值是 `AddReqResult.NO_TOKEN`。调度器收到这个结果后，把 `running_batch.batch_is_full` 置为 True（`srt/managers/scheduler.py:5194-5197`）。此后每一轮都在 `:4896-4899` 直接返回，不再尝试准入。只有运行中的请求结束、batch 变小时，这个标志才会被清掉。micro 的请求都是 `ignore_eos` 且 `max_new_tokens=256`，最早一个结束也要 256 × 约 25 ms ≈ 6.4 s。所以看到的现象是"15 个在跑，1 个排队 6 秒"。
2. **那一次拒绝其实是单轮预算算出来的假象。** 准入循环开始前，调度器调用 `alloc_group_begin(len(self.waiting_queue))`（`scheduler.py:5060`），为整个等待队列预先从 `free_slots` 里取走槽。而 headroom 检查读的正是已经被扣过的 `len(free_slots)`。同时，本轮每个已准入的请求都按 4 个槽计价（`2 + mamba_ping_pong_track_buffer_size = 2 + 2`）。结果是一轮最多只能准入 `⌊(63 − H − W) / 4⌋` 个请求，其中 W 是队列长度，H 是已占用且不可驱逐的槽数。超过这个数就返回 NO_TOKEN，随即冻结。实际上下一轮完全放得下：15 个请求在 decode 时 `mamba num` 只有 15/63。
3. **`#pending-token: 20000` 并不表示没有前缀命中。** 这个字段等于等待队列中各请求的 `seqlen` 之和（`srt/managers/scheduler_components/load_inquirer.py:78`），从来不扣除命中长度。例如 b=24 时是 280000 = 14 × 20000。
4. **上限随 W 和请求到达的节奏变化。** 本日志中被截断的那一批分别准入了 10、9、9、11、11 个；15 只是 1+4+10 这个到达节奏碰巧凑出来的。§2 的公式能逐条复现日志里每一个批次。
5. **端到端 c=16 不受这个机制限制。** 那里每一轮 mamba 槽的余量都在 40 个以上，真正的瓶颈是 KV（full token usage 0.85–0.99）。
6. **修复方法。** 最小的代码改动是：headroom 检查失败、但本轮已经有请求被准入时，返回 `AddReqResult.OTHER`，这样不会设置 `batch_is_full`，下一轮可以继续准入。预期 b=16 和 b=24 都能全部并发，上限变成 `min(b, 29)`。不改代码的临时办法是加 `--prefill-max-requests 6`，对在途请求总数 ≤ 32 的场景是安全的。

## 0. 版本核对

- 镜像和补丁：`wt/modal_bench.py:26-33` 中 `IMAGES["main"] = "lmsysorg/sglang:nightly-dev-20261204-9c511c63"`，`PATCHES["skipins"] = "h100-skip-decode-insert.patch"`。注释说明这是 qwen38-fn-rubin 分支 e6e8993eac（上游 PR 42660）的移植，生成方式是 `git diff 9c511c6361 --relative=python`。`sglang_image()`（`:43-55`）在镜像的 sglang 目录里执行 `git apply -p1`，再 grep `radix_cache_skip_decode_insert` 确认补丁已打上。补丁文件位于 `patches/h100-skip-decode-insert.patch`（`PATCH_DIR = wt/../patches`）。
- 本地 checkout：`ext/sglang/.git/HEAD` 指向 `refs/heads/h100/skip-decode-insert`，即 `9c511c6361b6eb4911c365d02b62257442ad084d`，和镜像是同一个提交。补丁没有提交，而是以工作树改动的形式存在（`.git/MERGE_MSG` 是移植时解决冲突留下的）。本机的 git 是 Xcode stub，不能用，所以换了两种方法核对：
  - 补丁涉及 13 个文件，所有新增行都在工作树里，所有删除行都已不在；
  - 工作树中比 checkout 时间更新的 `.py` 文件，恰好就是这 13 个。
  结论是本地 = 9c511c63 + 补丁，与镜像一致，没有发现其他差异。
- 运行配置：日志中的 server_args 显示 `radix_cache_skip_decode_insert: True`、`mamba_radix_cache_strategy: extra_buffer_lazy`、`disable_overlap_schedule: False`、`enable_unified_memory: False`。最后一项意味着用的是静态 mamba 池，槽分配器是 `MambaSlotAllocator`。另外 `log_schedule_decisions: False`，环境变量只有 `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1`。

## 1. 代码路径

### 1.1 一轮准入的过程（`Scheduler._get_new_batch_prefill_raw`，`scheduler.py:4876` 起）

1. **预取槽。** `:5058-5060` 调用 `mamba_allocator.alloc_group_begin(len(self.waiting_queue))`。`MambaSlotAllocator.alloc_group_begin`（`srt/mem_cache/allocator/mamba.py:57-63`）一次性从 `free_slots` 切走 W 个槽，放进 `_alloc_iter`。循环结束后 `alloc_group_end`（`scheduler.py:5229`）才把没用掉的槽还回去。只有当 `free_slots` 不足 W 个时，才会一个都不预取。统一内存版本的同名方法（`srt/mem_cache/unified_memory_pool.py:110-115`）是空操作，所以这个问题只出现在静态池上。
2. **前缀匹配并取工作槽。** 对每个候选请求，`:5163` 调用 `req.init_next_round_input(...)` 做前缀匹配。如果命中的节点带有 mamba 状态，`MambaComponent.finalize_match_result_in_cache`（`srt/mem_cache/unified_cache/components/mamba.py:229-264`）会为该请求取一个工作槽，作为 COW 的目标。取槽路径是 `take_state_slots` → `MambaSlotAllocator.alloc(1)`，取的是第 1 步预取的那批槽，所以 `free_slots` 在循环中不再变化。
3. **headroom 检查。** `:5185` 调用 `adder.add_one_req`，进入 `schedule_policy.py:2174-2177`。这里先用 `_lock_node(req.last_node)` 钉住匹配到的前缀节点，所以它的 mamba 槽此时不计入 evictable。然后调用 `_has_mamba_prefill_headroom()`：
   ```python
   available = state_slots.schedulable_available_size()  # 静态池即 len(free_slots)，已被第 1 步扣掉 W
   available += tree_cache.mamba_evictable_size()
   per_req = 2 + pool.mamba_ping_pong_track_buffer_size  # 2 + 2 = 4
   return available >= (len(self.can_run_list) + 1) * per_req
   ```
   其中 `mamba_ping_pong_track_buffer_size = get_mamba_tracking_slots(extra_buffer=True, overlap=True) = 2`（`srt/mem_cache/allocation_sizing.py:14-22`，`srt/mem_cache/memory_pool.py:1618`）。lazy 只把首次分配的 tracking 槽降为 1 个，不改变这里的 2。

   这个函数只在打开 `--radix-cache-skip-decode-insert` 且模型是 hybrid SSM 时生效。它完全由补丁引入（补丁 hunk `@@ -2129,6 +2129,24 @@` 和 `@@ -2155,6 +2173,8 @@`），main@9c511c63 原本没有这个检查。检查失败时返回 `AddReqResult.NO_TOKEN`。
4. **设置冻结标志。** `scheduler.py:5194-5197`：当 `res == NO_TOKEN` 时执行 `running_batch.batch_is_full = adder.batch_is_full_after_rejection(req)`。后者（`schedule_policy.py:2128-2130`）只要 `can_run_list` 非空或还有运行中的请求就返回 True。接着 `:5203-5205` 撤销被拒请求的匹配，释放它刚拿到的工作槽，然后 `break`。
5. **冻结期间。** 之后每一轮，`_get_new_batch_prefill_raw` 都因为 `batch_is_full` 在 `:4896-4899` 直接返回 None。这个标志只在 batch 变小时复位，对应三处代码：`:4657-4658`（合并上一个 prefill 时有请求被过滤）、`:4680-4681`（每轮 `filter_batch` 时有请求结束）、`:5599-5600`（decode 撤回）。`:4888-4890` 虽然每轮都会复位，但只对 priority preemption 或 hybrid SWA 生效，本配置两者都不是。

以 b=16、ctx=20000 的第 3 批（日志 370 行）为例：前 10 个候选都通过了检查。第 11 个候选（也就是第 16 个请求）需要 `available ≥ 11 × 4 = 44`，但实际只有 42（算术见 §2），于是返回 NO_TOKEN 并冻结。日志 371–376 行显示 `#running-req: 15, #queue-req: 1`，一直持续到 21:34:37。那时第一批的那个请求率先结束，batch 从 15 缩到 14，标志被清掉，日志 377 行显示第 16 个请求以 `#running-req: 14` 进入。

### 1.2 `#pending-token: 20000` 的含义

`#pending-token` 来自 `PrefillStats.num_pending_tokens = load_inquirer._get_num_pending_tokens(...)`（`scheduler.py:5307`），其定义是 `sum(req.seqlen for req in self.get_waiting_queue())`（`load_inquirer.py:78`），在 `metrics_reporter.py:779` 打印。它是总长度，不是未命中长度，日志里的其他数字也都对得上：b=24 时 280000 = 14 × 20000，ctx=2048 时 8192 = 4 × 2048，ctx=40000 时 80000 = 2 × 40000。

第 16 个请求在被拒的那一轮其实做过匹配（`scheduler.py:5163`），拒绝后匹配被撤销。冻结期间根本没有准入轮次，所以也不会再做匹配。它进入时（日志 377 行）命中了 19712 个 token，即 ⌊19744/256⌋ × 256，对齐到 256 的 mamba 检查点网格。

另外，同一条 Prefill 日志里各字段的取值时刻不同：`#queue-req` 和 `mamba usage` 是在下一批 launch 之后、打印时读取的；`#new-seq`、`#running-req` 和 `#pending-token` 则是在组批时读取的。

### 1.3 已排除的候选

- **PrefillAdder 的 token 预算**（`rem_total_tokens`、`rem_input_tokens`、`rem_chunk_tokens`）：第 3 批的新 token 只有 10 × 288 = 2880，远小于 chunk 上限 8192 和 `max_prefill_tokens` 16384；KV 只用了 14%（约 14 万 token 可用）。这些都不是瓶颈。
- **`get_num_allocatable_reqs`**（`scheduler.py:4746-4772`）：req_to_token 有 29 行，当时只用了 5 行。
- **`max_running_requests` = 29**：来自 `srt/mem_cache/kv_cache_configurator.py:3439-3441` 和 `:3527-3536`，计算方式是 (63 − 4) // 2，每个请求 2 个槽，另外为 skip-decode-insert 预留 4 个。decode CUDA graph 的 bs 也一直捕获到 29。两者都大于 15，而且 CUDA graph 本身不参与准入判断。
- **`buffer_pipeline.defer_staged_admission`**：只有存在 HiCache 或 buffer pipeline 时才会调用，日志显示 `hicache_attached=False`。
- **batch 内前缀去重和降级**：只在 cache-aware 策略中执行（`schedule_policy.py:374-400`），fcfs 分支（`:367-370`、`:402-403`）既不排序也不降级。
- **`memory_budget.state_slots_fit`**：静态池用的是 `PrefillBudget`，它的这个方法恒返回 True（`srt/mem_cache/prefill_budget.py:190-191`）。
- **prefill delayer、min-free-slots delayer、`prefill_decode_interval`、`prefill_max_requests`**：都没有开启。

## 2. 上限公式与逐批核对

公式：

```
单轮准入数 k = min(W, ⌊(S − H − W) / 4⌋)，超出部分 → NO_TOKEN → 冻结到有请求结束为止
S = 63（mamba 槽总数）
W = 等待队列长度（alloc_group_begin 预取的槽数）
H = 不可驱逐的已占槽 = 1 × (正在 decode 的请求)
                      + 2 × (上一轮刚 launch、结果尚未处理的 prefill 请求)
                      + 1 (被 _lock_node 钉住的共享前缀节点)
```

H 中各项的来源如下：

- **decode 请求占 1 个槽。** prefill 结束后，`checkpoint_kv_cache` 会发布 prompt 末尾的状态并调用 `release_tracking_slots`（`srt/mem_cache/common.py:252-268`，补丁新增），之后每个请求只留一个工作槽。在 `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1` 下，树里发布的快照都可以被驱逐，因此计入 available，不计入 H。
- **在途的 prefill 请求占 2 个槽。** 一个是工作槽，另一个是 lazy 模式首次分配的 tracking 槽。在 overlap 调度下，一批的结果要等下一批 launch 之后才会处理（`scheduler.py:2406-2423`），所以紧接着的下一轮组批时，这些请求仍然各占 2 个槽。
- **用日志标定。** decode 行的 `mamba num` 等于 `capacity − (available + evictable)`（`srt/managers/scheduler_components/pool_stats_observer.py:330`）。15 个请求在 decode 时这个值是 15。各 prefill 行的 `mamba usage` 也和上述模型吻合，例如 ctx=2048 的第 1 批打印出 0.38 = 24/63 = 1 + 11×2 + 1。
- **其他简单模型都对不上。** 比如假设在途请求占 3 个槽，b=16 第 3 批会算出 9；假设不钉住前缀，ctx=40000 会算出 12。两者都与日志不符。

逐批核对（第一批总是先到达的那 1 个请求；"在途"指上一批的结果还没处理）：

| 场景 | 日志行 | 组批时的状态 | W | S−H−W | ⌊÷4⌋ | 实际准入 | 剩余 |
|---|---|---|---|---|---|---|---|
| ctx 20000, b=8 | 311 | 1 个在途 | 7 | 63−3−7 = 53 | 13 | 7 | 0 |
| ctx 20000, b=12 | 338 | 1 个在途 | 11 | 63−3−11 = 49 | 12 | 11 | 0 |
| ctx 20000, b=16 第 2 批 | 369 | 1 个在 decode | 4 | 63−2−4 = 57 | 14 | 4 | 0（第 16 个还没到） |
| ctx 20000, b=16 第 3 批 | 370 | 1 个在 decode + 4 个在途 | 11 | 63−10−11 = 42 | **10** | 10 | 1 → 冻结 |
| ctx 20000, b=24 第 2 批 | 416 | 1 个在 decode | 23 | 63−2−23 = 38 | **9** | 9 | 14 → 冻结 |
| ctx 20000, b=24 首个请求结束后 | 423 | 9 个在 decode | 14 | 63−10−14 = 39 | **9** | 9 | 5 |
| ctx 20000, b=24 下一轮 | 424 | 9 个在途 | 5 | 63−19−5 = 39 | 9 | 5 | 0 |
| ctx 2048, b=16 | 487 | 1 个在途 | 15 | 63−3−15 = 45 | **11** | 11 | 4 → 冻结 |
| ctx 40000, b=16 | 569 | 1 个在途 | 13 | 63−3−13 = 47 | **11** | 11 | 2 → 冻结 |

从表中可以读出几点：

- **与上下文长度无关。** ctx=2048 和 ctx=40000 在 W、H 相同时得到同样的 11，KV 不参与这个计算。
- **15 是到达节奏的产物。** 15 = 1 + 4 + 10。如果 16 个请求同时打到一台空闲的服务器上，⌊(63−1−16)/4⌋ = 11。对空闲服务器的一次性突发，只要 W ≥ 13 就一定会被截断，因为 ⌊(62−W)/4⌋ < W。
- **硬上限是 29。** 即 `max_running_requests`，前提是没有任何一轮触发 headroom 检查。
- **冻结时长由最早结束的请求决定。** ctx=20000、b=16 时，第一批的那个请求比其他请求早一步结束，所以第 16 个请求在 `#running-req: 14` 时进入。ctx=2048 和 ctx=40000 时，第 1 批和第 2 批是在相邻两轮组的，12 个请求在同一步结束，所以剩下的请求要等到 `#running-req: 0` 才进入（日志 494、576 行）。

## 3. 端到端 c=16

- **mamba headroom 在这里不起作用。** 日志 882–1060 行中，running 在 8–15 之间（963 行最高 15），queue 在 1–7 之间，mamba num 在 8–15 之间。也就是说 S − H 约为 47，即使 W ≤ 7 也还剩 40 个以上的槽，单轮最多可以放进 10 个请求以上。而 chunked prefill 每轮最多处理 8192 个新 token，e2e 请求未命中的部分有几千个 token，所以每轮实际只进 1–3 个。在 e2e 里，`_has_mamba_prefill_headroom` 不可能是最先拒绝请求的那个检查。
- **真正的瓶颈是 KV。** decode 行的 `full token usage`（= 不可驱逐的占用 / 容量）在 0.85–0.99 之间。以 963 行为例，161671/168604 意味着只剩约 7k 个 token 可用或可驱逐。还要再扣掉运行中请求的 decode 预留：`ignore_eos` 时按 ratio 1.0 计算（`schedule_policy.py:1263-1273`）。剩下的空间放不下一个新请求的未命中 prompt 加上它的 decode 预留，于是 KV 预算返回 NO_TOKEN，同样把 `batch_is_full` 置为 True，等待有请求结束。这里冻结是合理的，因为 KV 只有在请求结束时才会释放。在这个配置下，另外几个准入限制都不会造成冻结：req_to_token 有 29 行，最多只用了 16 行；chunk 预算超限返回的是 OTHER。
- **结论：** "NO_TOKEN 之后冻结"这个机制在 e2e 中同样存在，但触发它的是真实的 KV 不足，而不是 mamba headroom 的计数假象。§4 的修复不会改变 e2e 的并发数；要提高 e2e 并发，需要更多 KV，例如 o5 的 fp8 KV。

## 4. 修复

### 4.1 最小代码改动（推荐）

只改 `srt/managers/schedule_policy.py:2176-2177`。这段代码由补丁引入，所以改动也应该放进 `patches/h100-skip-decode-insert.patch`。按照这次只读调查的约定，我没有修改任何文件。

```diff
         with self._lock_node(req.last_node):
             if not self._has_mamba_prefill_headroom():
-                return AddReqResult.NO_TOKEN
+                # A per-pass budget: the next pass re-prices from the live pool.
+                # Only a pass that admitted nothing must wait for a request to leave.
+                return (
+                    AddReqResult.OTHER if self.can_run_list else AddReqResult.NO_TOKEN
+                )
```

返回 OTHER 时，循环照常 `break`，`scheduler.py:5203-5205` 也照样撤销该请求的匹配，但不会设置 `batch_is_full`，下一次迭代会重新准入。补丁原有的安全边际保持不变：每一轮仍然按每个请求 4 个槽来限制。改动只是不再把一个单轮预算失败当成"必须等请求结束"。

按 §2 的公式推演，改动后的预期如下：

- **ctx 20000，b=16：** 第 3 批准入 10 个之后，下一轮 W=1，H = 1 + 4 + 20 + 1 = 26，63 − 26 − 1 = 36 ≥ 4，第 16 个请求立刻进入，并发数为 16。
- **ctx 20000，b=24：** 依次准入 9 个和 7 个（W=14，H = 1+18+1，63−20−14 = 29），再准入 7 个（W=7，H = 1+9+14+1，63−25−7 = 31），并发数为 24。
- **一般情况：** 上限变为 `min(b, 29)`，29 来自 `max_running_requests` 和 29 行 req_to_token，前提是 KV 足够。代价只是多跑一两轮几百 token 的小 prefill。
- **e2e：** 不变，仍然受 KV 限制。

**剩余的边角情况：** 当 `can_run_list` 为空、headroom 又失败时，仍然会返回 NO_TOKEN 并冻结。由于预取的存在，当队列很长、长到预取后 free 槽恰好不够 4 个时（大约 W > 60 − H，且预取本身成功），即使实际还有空闲槽也会冻结。c ≤ 16 或 b ≤ 24 时不会碰到这种情况。如果需要彻底解决，见 4.2。

### 4.2 可选：修正计数

让 headroom 检查不受预取的影响。具体做法是：在 `MambaSlotAllocator` 里记录组内还没被消费的槽数（例如在 `alloc_group_begin` 里存成 list 加下标），然后在 `_has_mamba_prefill_headroom` 中把这个数加回 `available`；另外，已准入请求的工作槽已经离开了 free list，可以每个按 `per_req − 1` 计价。

需要注意，单独做 4.2 不够。在 b=24 的突发下，一轮最多约 ⌊X/4⌋ = 15 个，超出的部分仍然会触发冻结。单独去掉 `alloc_group_begin` 的预取也不够：k ≤ ⌊X/5⌋，b=16 第 3 批照样只能进 10 个。真正消除冻结的是 4.1；4.2 只用来修补上面提到的边角情况。

### 4.3 不改代码的临时办法：`--prefill-max-requests P`

`add_one_req` 一开始（`schedule_policy.py:2154-2155`）就检查 `len(can_run_list) >= P`，满足时返回 OTHER，不会设置 `batch_is_full`。只要每一轮的 P 个请求都能通过 headroom 检查，就永远不会冻结。

推导如下：设系统里在途请求总数（运行中加排队）为 B。稳定状态下 H + W = 1 + B + P，因为上一轮准入的 P 个请求各多占 1 个槽。所需条件是 4P ≤ 63 − (1 + B + P)，即 P ≤ ⌊(62 − B)/5⌋。代入数字：b=16 时 P ≤ 9；b=24 时 P ≤ 7；B ≤ 32 时 P ≤ 6。

所以 `--prefill-max-requests 6` 对 micro（b ≤ 24）和 e2e（c=16）都是安全的。e2e 每轮本来就只进 1–3 个，不受影响。补丁没有提供环境变量开关，这是唯一不改代码的办法。缺点是 b 越大需要的 P 越小，它只是绕过问题，并没有修复。

### 4.4 不推荐的方案

- **去掉 `--radix-cache-skip-decode-insert`。** headroom 检查会随之消失，但每个请求的槽数会回到 3（base 3 − 1（skip lock）+ 1（lazy）），`max_running_requests` 变为 63 // 3 = 21，同时也丢掉了补丁本身的收益（可参考 e5a 的对照结果）。
- **增大 mamba 槽数。** 包括 `--max-mamba-cache-size`、`--mamba-full-memory-ratio` 和 `--mamba-ssm-dtype bfloat16`（即 o1 那次运行）。这些只会抬高 ⌊(S − H − W)/4⌋，冻结机制依然存在，而且会挤占 e2e 本来就紧张的 KV。bf16 的 SSM 状态还会改变数值精度。不过 o1 可以用来检验这里的公式：bf16 下 S 约翻倍到约 125，b=16 的突发应该一轮全部进入（⌊(125−1−16)/4⌋ = 27），b=24 也一样。

### 4.5 如何验证

- **下次运行时加 `--log-schedule-decisions`**（`srt/arg_groups/fields/observability.py:57-60`）。被截断的那一轮会打印 `Schedule prefill: #picked=10, #left-in-queue=1 ...`。冻结期间由于在 `:4896` 提前返回，不会有任何这类日志，这本身也是一个佐证。
- **修复后检查 micro 结果。** b=16 和 b=24 的 `achieved_batch` 应该等于 b（o0 的 json 里 b=16/24 的 `steady_window_s` 是负数，原因正是请求分成了几波）。b=16 时也不应再出现长达 6 秒的 `#queue-req: 1` decode 段。

## 未验证与需要注意的地方

- 没有 git，无法读取上游 PR 42660 或 qwen38-fn-rubin e6e8993eac 的原版代码，因此不确定上游的 `_has_mamba_prefill_headroom` 是否也会和 `alloc_group_begin` 叠加。如果上游运行在统一内存上，预取是空操作，症状会轻一些，但"NO_TOKEN 之后冻结"这个问题依然存在。
- H 的模型（在途 prefill 请求占 2 个槽、钉住的前缀占 1 个）是从源码推出来，再用日志里的 mamba usage 标定的，并非直接观测。不过它对 9 个批次全部吻合，而其他简单模型都至少有一个批次对不上。
- 4.1 和 4.3 都还没有在 GPU 上验证过。
