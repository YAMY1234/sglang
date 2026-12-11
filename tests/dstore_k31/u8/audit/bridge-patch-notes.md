STATUS: BLOCKED Audit/CPU fixtures complete; Q7 drain/reservation protocol and full PENDING-result continuation remain unimplemented. (2026-12-11T08:50:44Z)

1. Fixed S baseline: `63be4242235d8d54a4d2a79ba3b33f38b7f3447a`; Atrium read-only baseline: `d05d951b354c27e5a674cbe0f0757eade3f33607`.
2. The outer early-send gate is adapter-expressible, including event/sent-set side effects; no S runtime patch is needed for that boundary.
3. Sender-only gating does not hold results: output append, checkpoint and inflight admission happen before the send hook.
4. Cursor reset restores addressing only; it neither drains queued transfers nor reopens terminal sender state.
5. OPEN Q7 remains explicit: preservation versus replacement of D reservations was not chosen. No working PP retry/full PENDING continuation is claimed.
6. Branch `r1210-dstore-u8`; commits `dc881b9653`, `d60f47ea45`, `42224db2d7`; task copy in `bridge_tests/`.
7. Thirteen CPU-only probes passed. Extracted native functions run with host stubs, not a serving process.
8. No S runtime files, Atrium files, GPUs, Slurm jobs, external messages or pushes.
9. No GPU timing, numerics, served/vLLM/SOL comparison, stage speedup or no-read TPOT claim.
10. Idea-board ask/search both returned connection refused (`bridge-board-*.err`); no measurement was produced to post.

## Source-backed send/retry inventory

`S:` paths below are relative to the fixed S checkout's `python/sglang/srt/`; `A:` paths are relative to the inspected Atrium checkout's `atrium/adapters/sglang/`. Runtime line numbers remain unchanged. Parent `hook-audit.md` owns landing/release/preallocation/hook-alias inventory.

| Surface | Exact evidence and disposition | Normal-path cost |
|---|---|---|
| Ordinary sender gate | `S:disaggregation/prefill.py:2022` enters native settle/checksum before `_send_kv_chunk`. `A:verdicthooks.py:281` has an outer AROUND gate. Adapter can gate the public method before all native effects, preserving args/result. | No S addition; installed adapter wrapper/local membership lookup costs host work, unmeasured. |
| PP early bypass | `S:disaggregation/prefill.py:1889` sets `_early_send_wait_event`, calls private `_send_kv_chunk`, adds early-sent membership and increments stats. Register AROUND on **the outer** `_pp_pd_send_last_chunk_early`. Gating only the private inner send leaves false sent/event state; fixtures show both outcomes. | No S addition; one wrapper/local decision on early sends, no synchronization. |
| Pending early sends | `S:disaggregation/prefill.py:1862` drains `(forward_iter,ready,first_tokens,reqs)`; `:1881` calls the outer method. Initialization is in unowned `S:managers/scheduler_pp_mixin.py:331`. Adapter can remove/ignore only old request/attempt entries at retry and preserve healthy peers; resource quiet still needs Q7. | Error-only scan over bounded PP queue if implemented; no unconditional retry scan. |
| Early settle | `S:disaggregation/prefill.py:1912` sets `disagg_settle_deferred`; `:2028` skips ordinary last send on that flag. `:1981` waits for terminal room status and no dequeued work, sleeping at `:2005`. It cannot implement the new scheduler retry API. | No added wait. Old native waits are evidence, not reused by this unit. |
| Positional send cursors | `S:disaggregation/prefill.py:2075` reads token cursor, `:2293` builds segments against native prefix, `:2355` advances it; `S:disaggregation/common/conn.py:2402` advances `curr_idx`/`index_slice`; `S:disaggregation/mooncake/conn.py:3319` passes `index_slice.start` to DCP. Adapter can reset scalar addressing only **after a separately proven drain**. | Error-only scalar writes; no normal-path change. |
| Exact end versus native prefix | `S:disaggregation/common/utils.py:255` requires `decode_prefix_len` divisible by physical page size times DCP size. Adapter must keep token-exact Atrium end separate; never put a partial resume end into the native prefix. | No native change. |
| DCP pack cache | `S:disaggregation/mooncake/conn.py:3224` starts a fresh per-chunk cache; `:1800` keys offset/prefix/token count; `:1894` awaits worker futures before reuse. No per-request pack-cache reset is needed. | Zero change; no added synchronization. |
| Queued source ownership | `S:disaggregation/mooncake/conn.py:3749/:3824` enqueues source descriptors; `:3158` counts only **after dequeue**, decrementing at `:3514`. `S:disaggregation/common/utils.py:118` FastQueue has put/get only. Fixture executes native enqueue + FastQueue and observes a queued source with zero outstanding count. This is a real missing quiet boundary. | No installed patch. Marker check would add a worker branch; enqueue accounting would add per-chunk bookkeeping. Neither is free. |
| Pending-send bookkeeping | `S:disaggregation/prefill.py:1570` only discards the rid from `disagg_prefill_pending_chunk_rids`; it does not drain/cancel transfer descriptors. Fixture preserves a queued descriptor after the call. | Existing scalar operation only; no new work. |
| Terminal/timeouts | `S:disaggregation/common/conn.py:2446` refuses Success/Failed send; `:2464` stamps final deadline once; `:2521` poll can conclude sender; `:2568` uses old final/inflight timestamps. Resetting `curr_idx` cannot reopen it. Complete reset in owned `MooncakeKVSender` or a fresh sender/room awaits Q7. | Error-only reset or fresh bootstrap; no unconditional timer reset/poll. |
| Native retract | `S:managers/schedule_batch.py:2069` leaves sender, early-deferred flag and send cursors untouched. `A:verdicthooks.py:300` resets two transfer cursors only. Fixtures confirm fields survive native retract. | No generic retract changes; target old attempt under Q7. |
| Abort is not read retry | `S:disaggregation/common/conn.py:2681` calls `conclude_failure`; `:959` notifies D. `A:verdicthooks.py:142` still has fail/abort behavior. This violates cache-read MISS semantics if used as fallback. | No abort calls or notifications added. |
| Failed transfer may still write | `S:disaggregation/mooncake/conn.py:3112` explicitly documents timeout leaving a NIC write running and poisons drain acknowledgement; worker exception poisons at `:3550`. Zero count or elapsed timeout cannot authorize reuse. | Error-path uncertainty only; no scheduler wait/watchdog fallback. |
| Optimistic native retry differs | `S:disaggregation/prefill.py:2363` releases KV, zeros prefix and sets `pending_bootstrap=True`. It cannot substitute for Q7 without selecting a reservation/PP protocol. | Fresh bootstrap/recompute error work, not invoked here. |

The pinned S tree has no `_dcp_send_token_cursor` symbol. Its DCP cursor is the common sender's `index_slice.start` passed by the worker at `S:disaggregation/mooncake/conn.py:3327`; `send_kvcache_dcp` forwards that and the unchanged native prefix to `build_dcp_token_transfer_plan` at `:1981`. The added fixture executes both real call sites and observes the plan-builder arguments. It does not execute vectorized descriptor calculation or a GPU transfer.

Illustrative address-only reset with P page64, DCP4, native prefix256 and one 64-token chunk (CPU code calculation, not a measurement):

| State | Scheduler token cursor | Common page cursor before send | DCP src_page_offset | Native prefix | Formula chunk_start |
|---|---:|---:|---:|---:|---:|
| Before reset | 512 | 4 | 4 | 256 | 512 |
| Positional reset after a hypothetical proven drain | 256 | 0 | 0 | 256 | 256 |

Source: `S:disaggregation/common/utils.py:275` computes `chunk_start = decode_prefix_len + src_page_offset * physical_page_size`; `:282` computes destination-local rows from the source offset. The fixture verifies the worker/entry argument columns, not that the hypothetical drain or reservation reuse is safe.

## PENDING result gap and minimal boundary design

Fixed target `S:disaggregation/prefill.py:1063` synchronizes native result copy at `:1087`, snapshots auxiliary offsets at `:1089`, finalizes routed/top-k outputs at `:1093/:1096`, materializes optional draft tensors at `:1107`, and advances packed logprob offsets from `:1124`. Output mutation begins at `:1176`, grammar follows, checkpoint is at `:1197`, inflight admission at `:1198`, optional state/logprob/mask writes at `:1199–1229`; public sender gating is only reached at `:1237`. Auxiliary consumption and metrics run at `:1295/:1308`.

Current `A:verdicthooks.py:99` BEFORE invokes `_wait_late` (`:133`), which sleeps. Replacing that wait with return None does not suppress the original function: HookRegistry BEFORE supports argument rewriting, not suppression. AROUND can defer the entire function, but delaying healthy peers violates request-local semantics. Fixture `test_sender_gate_alone_does_not_hold_pending_result` proves a pending token/checkpoint/inflight admission still commits despite sender suppression.

A selective AROUND adapter with paired batch/result views is technically possible, but it must reproduce exact row semantics. The host-view fixture proves **only** the no-optional-payload case: a healthy peer commits while pending stays untouched. It is not production continuation. Native `S:managers/schedule_batch.py:3898` `filter_batch` creates pinned/device indices at `:3927`, mutates runtime tensors/spec state and does not slice `GenerationBatchResult` or packed logprobs; it is not the needed result-only view.

Minimal S design: a hit-only prepared result plus per-request commit continuation preserving original row index, ragged logprob start, request/attempt identity, auxiliary starts, spec tensors and one-shot finalizers. Keep the existing native method selected on no-read batches. The adapter keeps PENDING rows in local cells, commits PASS rows once and sends MISS to Q7 without output or KV-release mutation. Preparation/commit must use local ready observations, with no added scheduler synchronize/wait. Native copy synchronization already present is not permission to add another one.

**Result continuation is unfinished implementation, not another unresolved lead decision.** General HOLD/PASS payload handling does not inherently depend on OPEN Q3, Q7 or Q8. A selected-model/no-auxiliary-output helper could be implemented independently. The final challenge audit below identifies native APIs that support that work and the concrete PP/MISS obligations. This unit did not implement a complete continuation; it must not attribute all of that unfinished work to Q7. No truncated result implementation, blanket method replacement or whole-batch pending queue was installed. Prospective hit-only continuations allocate/do host work; no zero-overhead or GPU evidence exists.

### Final challenge: independent implementation versus real Q7 dependency

| Piece | Concrete fixed-S API/evidence | Classification |
|---|---|---|
| Ragged input/output logprobs | `S:managers/scheduler_components/logprob_result_processor.py:220` accepts original row `i`, packed cursor `logprob_pt`, count and last-chunk bit; `:319` accepts row/index/cursor and next-token list. | Implementable row continuation. Save original row/cursor; no Q decision needed. |
| Sampling masks | `S:managers/scheduler_components/batch_result_processor.py:1259` materializes original-batch host rows once; `:1190` commits one original row. | Implementable independently, including sparse opt-in row alignment. |
| Routed/top-k capture | `S:state_capturer/base.py:117` copies captured locations into host cache; native result consumes its holder once at prefill `:1093/:1096`. | Preparation/finalization work; preserve once-only execution and do not expose invalid rows. Not Q3/Q7/Q8. |
| Auxiliary output | `S:managers/auxiliary_output.py:32–46` offers only `consume(batch, aligned commits)`; composite forwards the same call at `:53`. `batch_result_processor.py:218–256` derives aligned token commits. Fixed tree contains protocol/composite, no concrete consume implementation. | A selected no-aux model needs no new policy. Arbitrary callback support needs a capability restriction or split/replay contract, because generic callbacks are opaque. Owned batch_result_processor can supply a bridge; unowned protocol file alone is **not** a hard ownership blocker. Hypothetical callbacks are not the sole reason production work is unfinished. |
| PP queue order | `S:managers/scheduler_pp_mixin.py:1185` derives ordered local inflight rids; `:1205–1207` asserts they equal PP0's relayed list. Native prefill admits each final row at `:1198`. Independent local verdict readiness plus selective views can produce unequal lists. | Concrete missing integration, verified by executing the native release method in the 13th fixture. Keep native ordered final-request membership independently of deferred output commit; merely replaying locally ready subsets is insufficient. That separation can be designed independently of reservation choice for HOLD/PASS. |
| Chunk progress | `S:disaggregation/prefill.py:1244` decrements middle-chunk count and `:1250` tests later work already launched; `:1275` records chunk logprobs, `:1291` sends chunk KV. | Preparation must snapshot the native chunk phase and advance scheduler accounting exactly once while deferring invalid-derived payload/send effects. Calling the full native row later against mutated request counters is wrong. This is implementation work. |
| MISS/abandon/requeue | `S:disaggregation/prefill.py:1264–1267` can release/requeue a yielded chunk; inflight Success releases KV and clears sender at `:1408–1414`, Failed releases/aborts at `:1417–1422`; cursor/queued-write limits above remain. | **Actual Q7 dependency.** A MISS continuation cannot choose native release/requeue/clear versus preserving old D reservations, nor certify quiet, until the retry protocol is selected. Q3 concerns picked admission and Q8 concerns D state capture; neither explains unfinished output slicing. |

The added PP fixture first processes both requests at PP0 and only the healthy request at PP1 using the earlier limited view pattern. Native `_pp_pd_relay_prefill_release_polls` raises `inflight queue differs`. Keeping the pending slot in original order makes that assertion pass; this proves only ordering, not safe send/release or a complete bridge.

A full helper would separate original-order progress/membership from per-request irreversible output/send/release actions and preserve original row metadata. Reusing the current monolithic native body for that split requires factoring its request loop (which adds native call/dispatch work unless routed exclusively to read-bearing batches), or a separate hit implementation. Leaving the native method unchanged while copying its full routine is not a justified minimal patch. The unit therefore supplies explicit incomplete coverage rather than a production API with truncated optional/chunk/PP behavior. This is a remaining engineering deliverable, with Q7 applying specifically to MISS retirement/restart.

## Minimal retry patch design, not implemented

`# OPEN Q7: select preservation or replacement of D reservations before enabling begin_atrium_retry/try_finish_atrium_retry.`

1. U7 invalidates the old ReadKey locally and suppresses outer early/public sends and output commit. Stage0 uses existing PP request relay; downstream voids use service-to-stage0 routing. No client/D abort.
2. A request-scoped drain token must account for **queued and in-flight** descriptors. Smallest marker design changes owned `MooncakeKVManager.transfer_worker` immediately after `queue.get()`/None teardown check (`S:disaggregation/mooncake/conn.py:3140`) to recognize a control item before trace/event/tensor access. Enqueue it from a transfer/control worker; the scheduler may not acquire FastQueue's condition. The ordinary worker pays a marker/type branch: this design does not establish literal zero normal-path work.
3. Before posting a marker, close old-attempt enqueue. A marker also needs handling for staging re-enqueue (`S:disaggregation/mooncake/conn.py:3510`) and uncertain NIC writes (`:3112`). Required recipe disables native S staging; an API must reject unsupported active staging explicitly. A marker cannot certify a timed-out write that remains active.
4. `try_finish_atrium_retry` returns immediately, false until that attempt's forward, queued sends, DMA, pending early sends and deferred frees are quiet. No whole-request scan, queue lock, event synchronize, sleep or deadline reset. No stub that returns true under unresolved semantics was supplied.
5. If Q7 preserves reservations: reset full validated sender state only after drain, including terminal/timeouts/events/cursors and manager state deleted on completion. If Q7 replaces: fresh room/sender/landing handshake and separate old retirement. These are alternatives, not chosen defaults.
6. Remove only old-attempt bookkeeping and queue one stage0 miss restart. An old completion cannot settle the new attempt. Pending GPU/DMA resources remain owned until quiet; this protects own writes, never reader pins.

The worker-control branch and complete result continuation can live in owned prefill/mooncake files, with owned batch_result_processor supplying payload operations. There is no reason to silently edit `common/conn.py` or `scheduler_pp_mixin.py`. Q7 blocks selecting safe MISS retirement/restart; the remaining HOLD/PASS continuation is incomplete engineering coverage, not an invented external decision. No nonfunctional disabled APIs were committed.

## Validation, code and next integration

From the S worktree:

```sh
OMP_NUM_THREADS=4 /home/yangminl/.local/bin/python3.12 -I -B tests/dstore_k31/u8/test_bridge.py
```

Task-local equivalent:

```sh
SGLANG_BRIDGE_ROOT=/home/yangminl/Documents/Projects/sglang-k31-dstore-u8 OMP_NUM_THREADS=4 /home/yangminl/.local/bin/python3.12 -I -B bridge_tests/test_bridge.py
```

Evidence: `results/bridge-tests.log`, final output `Ran 13 tests` / `OK`. Runner duration is not serving latency. `git diff --check` passed for fixture files. No broader tests/lint or GPU checks.

Code: `/home/yangminl/Documents/Projects/sglang-k31-dstore-u8`, branch above, final SHA `42224db2d78af9f4f4c0f64d2e2382276e748e5d` on top of `d60f47ea455051a146d4c9e12b842da91c93a28e` and `dc881b9653339b0d3772c3c8cf30a06f3103d778`. Committed only `tests/dstore_k31/u8/{test_bridge.py,README.md}`; production diff empty, no push.

Added production sync/waits: **none**. Fixture invokes existing uncontended FastQueue put/get, not scheduler code. Prospective worker drain: necessary to protect outstanding writes because native counters omit queued sources; no serving advantage is measured and scheduler waiting is forbidden. Next integration resolves Q7/continuation semantics, wires actual Atrium hooks, and runs T6 with failing read + healthy peer plus T2 no-read native/A-A comparison.

Claims held: none. No GPU request/allocation/renew/release or Slurm submission.
