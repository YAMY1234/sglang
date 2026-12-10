# M1 adapter → Atrium interface

Written 2026-12-10 against the `r1210-m1-adapter` working tree (served base `63be424223`, F2 port plus M1 adapter changes) and read-only Atrium `3e0e47d93c`. `S:` below means `python/sglang/srt/`; `A:` means `atrium/adapters/sglang/` at that Atrium commit. `N:` means `atrium/mover/notify.py` at the same commit. Function names are authoritative if subsequent commits move line numbers.

The adapter supplies allocation-lifetime protection, same-batch result-time verdict handling, and removal of the unrelated COW gate. Atrium must supply native posting and immediate GPU-wait enqueueing before this combination can meet M1's “no host block before a load forward.” Atrium has not been edited in this task. The old backend still waits on the host in `LayerCounter._posted`; adapter and event tests use a native-counter stand-in and make no serving latency or throughput claim.

## 1. Calls and ownership

| Phase | SGLang caller / owner | Atrium receiver / implementation |
|---|---|---|
| Allocate and queue private destinations | `UnifiedCacheLinkerWrapper.load_back(req)`; FULL/Mamba `build_external_linker_transfer(LOAD, ...)` | `make_linker(...).AtriumLinker.load(rid, transfers)` → `LinkerCore.load(rid, slots, state_slot)` (`A:linker.py:534`, `:725`) |
| Seal the load batch and obtain its immutable index | `UnifiedRadixCache.ready_to_load_host_cache()` → `UnifiedCacheLinkerWrapper.start_layer_wise_loading()`; index goes in `ScheduleBatch.hicache_consumer_index` | `AtriumLinker.start_layer_wise_loading()` → `LinkerCore.start()` → `LayerCounter.update_producer()` (`A:linker.py:579`, `:735`, `:174`) |
| Select this forward's waits | `TpModelWorker.set_hicache_consumer(index)` (`S:managers/tp_worker.py:543`) | `LayerCounter.set_consumer(index)`, including `_wait_eager` (`A:linker.py:179-205`) |
| Enqueue the required data dependency | Pool getters such as `HybridReqToTokenPool.mamba2_layer_index(layer_id)`, `short_conv_layer_cache`, `get_ngram_context`, and DSA KV/index pool getters call `layer_transfer_counter.wait_until(...)` | `LayerCounter.wait_until` / `_wait` → `NotifyGroup.wait_layer(stream, layer)` (`A:linker.py:240-280`; `N:284`) |
| Finish the specific batch at result time | `Scheduler.process_batch_result` → `_finish_external_linker_batch(batch, at_result=True)` → `UnifiedRadixCache.finish_external_linker_loads(reqs, index)` → `UnifiedCacheLinkerWrapper.finish_loads(index)` | `AtriumLinker.finish_layer_wise_loading(index)` → `LinkerCore.finish(index)` → `LayerCounter.finish(index)` (`A:linker.py:742`, `:591`, `:293`) |
| Exceptional release before that result | `UnifiedCacheLinkerWrapper.release_request(rid)` locally drains a started batch and caches its bool for the later result-time rank reduction | Same indexed `finish_layer_wise_loading(index)`; queued-but-unstarted loads use `AtriumLinker.cancel_queued_load(rid)` → `LinkerCore.cancel(rid)` |

The batching boundary is `start_layer_wise_loading()`. Queued rids, destination IDs, the returned index, completion flags and final verdict must all name that same batch. A subsequent start or `set_consumer` must not change an older batch's identity. No-load batches return -1 and must not consume another batch's verdict.

## 2. The engine declares when the forward fence is optional

The new concrete interface is:

```python
cache_linker.engine_load_fence_free_safe: bool = False
```

This is defined on `UnifiedCacheLinker` (`S:mem_cache/unified_cache/unified_cache_linker.py:153-155`) and written only by the engine's `F2Switch`. It is a dynamic fact about this worker's allocator state and transition barrier. It is not a backend capability bit, a recipe preference, or a general promise about every allocator or configuration.

`F2Switch._bind` requires the supported paged KV and Mamba allocators and an initially enabled load fence. It sets both `FreeHold.stream` references to the schedule stream. Its transitions are:

1. **A / boot:** flag false, original forward fence on, hold unarmed.
2. **A → ARMING:** arm both KV-page and Mamba-slot holds first. The flag remains false while forwards launched before the hold drain.
3. **ARMING → B:** only after `passed >= barrier_fwd`, `_advance` sets the flag true and clears `core.fence`. Both holds remain armed.
4. **B → DISARMING:** `_fence_on` restores the forward fence and sets the flag false before disabling either hold. The hold remains active until the last forward admitted without the fence passes its barrier.
5. **DISARMING → A:** `_release` disables/drains the holds. Error/latch paths restore the same conservative ordering.

Sources: `S:managers/pp_f2_switch.py:F2Switch._bind`, `_advance`, `_fence_on`, `_release`, `_latch`; launch events are recorded by `SchedulerPPMixin._pp_launch_batch`, between `F2Switch.begin_launch` and `end_launch`.

Atrium must consume this fact from the attached `AtriumLinker` when deciding whether a load can omit the forward fence. An absent/false value requires the fence. `ATRIUM_SGL_LOAD_FENCE=0`, a recipe flag, or a cached startup assumption cannot substitute for the engine declaration. The existing `PrefillAgent.__init__` selection of `core.fence` (`A:prefill.py:581-585`) and per-request `page_ids(..., self.fence)` (`A:linker.py:572-573`) are the places that must honor the revised contract. The current F2 integration also updates `core.fence` directly for compatibility with the pinned backend; the new field is the explicit interface for the Atrium implementation.

If the Atrium side chooses a hello-based declaration, `SglRank.hello` (`A:rank.py:412`) is the existing producer. There is no new hello field implemented by this adapter. A future hello protocol must carry the engine's declaration and its transitions/revocation; an immutable boot hello cannot authorize in-boot B after activation or continued fence removal after B is revoked. Reading the dynamic linker field is the supplied interface and avoids inventing an unimplemented wire schema.

## 3. One destination-ID copy event per load batch remains mandatory

Dropping the **forward fence** does not drop the **ID-copy event**. Consolidate the KV page IDs and state-slot IDs of all requests in the load batch into a batched device-to-host copy, with a stable mapping back to `(rid, pool, range)` and one event covering the complete copy. Record that event on the same schedule stream used by allocations and `FreeHold` urgent-reuse waits. The native poster must wait for that event before dereferencing the host IDs or issuing a remote write into any destination in that batch. Retain the source/index tensors, pinned buffer and mapping until their consumers are finished.

This replaces the per-request `_DeviceIds` instances/events made by `page_ids`, and the repeated `ids.get()` / `sid.get()` loop in `LinkerCore.run_batch` (`A:linker.py:63-95`, `:664-671`). The scheduler must only enqueue/capture inputs at `load`/`start`; it must not synchronize that event itself. The waiting/posting worker must not reacquire the Python interpreter lock once per request.

The event is part of the allocator-safety proof. `FreeHold.take(short)` can return held page/slot IDs under allocation pressure before the prior forward has completed on the CPU. It first queues `schedule_stream.wait_event(previous_forward_done)` (`S:mem_cache/allocator/free_hold.py:74-98`). The required chain is:

```text
old forward's last read/write
  → old forward done event
  → FreeHold urgent-reuse wait on schedule stream (when needed)
  → destination IDs copied on schedule stream
  → one batch ID-copy event completes
  → native poster issues destination writes
  → that layer's successful completion flag
  → forward stream's layer wait
  → new forward's first read of that layer
```

Therefore the flag means “safe without an additional blanket forward fence, while honoring the schedule-stream ID-ready dependency.” It does not mean that arbitrary native writes may start immediately when a host allocator hands back an ID. Recording the batch event on an unrelated stream, reading IDs directly in native code before that event, or dropping the urgent-reuse wait invalidates the proof.

## 4. Native posting must progress independently of the interpreter

`LinkerCore.run_batch` currently prepares reads in Python and invokes `mover.load_batch`. The latter dispatches to `SglMover.load_batch`, which calls `prepare`, `_post_layer` / `_post`, and `group.seal_layer` (`A:mover.py:455`, `:1287`, `:1344`, `:1385`). Move the work needed for forward progress into a native posting path outside the interpreter lock. It must be able to wait for the ID-copy event, prepare/post the captured descriptors, poll progress, seal layers and perform failure cancellation without waiting for the launch thread to yield Python.

For every started batch, allocate stable native wait words and a sequence/index before the forward can call `set_consumer`. `LayerCounter._wait_eager` and `_wait` must immediately enqueue the correct GPU waits even if no read has been posted yet. They must not call `_posted`, `_armed`, `threading.Condition.wait_for`, `Event.wait`, or the CPU fallback `g.wait` on the normal native launch path. Success flags must be published only after all writes for that layer are visible to its consumer stream, including the required remote-write flush semantics.

The existing notify object already reserves `w0`/`seq` at construction and documents waits before `arm` (`N:NotifyGroup.__init__`, `NotifyHub._open`). However, `g.native` is initially false and only becomes true in `NotifyHub._seal` (`N:397-438`). Merely deleting `_posted` while retaining `if self.gpu and g.native` would select the CPU fallback for an unposted group. The new native path must establish its native-progress capability before launch, rather than use “already sealed” as evidence that it is safe to enqueue waits.

`LayerCounter.extra`, `notify_index`, `need`, eager layers and the full-graph “wait through last layer” case remain data dependencies. Unsupported CPU/polling fallback may retain conservative behavior, but it must be identified as outside M1's no-host-block path; it is not evidence that native M1 works.

## 5. Late indexed verdicts, lifetime and failure semantics

With `SGLANG_M1_LINKER_FINISH_AT_RESULT=1`, the wrapper snapshots queued rids into `pending_load_batches[index]` and records `pending_load_indices[rid]`. `ScheduleBatch.copy()` preserves `hicache_consumer_index`. `finish_loads(index)` runs at the start of that batch's `process_batch_result`, before output, cache publication or PD send. Later load batches and later chunks may already have launched by then.

Atrium must therefore retain the indexed group, destination/descriptor ownership and final outcome until `finish_layer_wise_loading(index)` consumes it. Do not use the current `consumer_index` to identify the finished batch, assume finish follows start immediately, or recycle a counter index before its finish. If flag storage is pooled, it must also remain safe for all queued old GPU waits and the retained indexed outcome; completion alone does not authorize destroying the only record a later finish needs. `LinkerCore.batches[index]` and `LayerCounter.batches[index]` are the corresponding pinned-backend owners.

Pending requests remain private. `UnifiedRadixCache.checkpoint` / `checkpoint_into_tree` withhold publication, while continuation allocation reuses the request's private KV row. `send_kv_chunk` and the PP early-send paths withhold transfers until the verdict. A rare abort/retract can call backend finish early from `release_request`; that call must quiesce writes without requiring the scheduler to launch another forward. Its bool is cached in `completed_load_results[index]`; the later result still performs the normal attention-group reduction, avoiding a release-time collective. The backend need not be finished twice for this case.

**Returning False must mean every write has stopped.** This is already the declared contract of `UnifiedCacheLinker.finish_layer_wise_loading` and `LayerCounter.finish`. At Atrium `3e0e47d93c`, `LayerCounter.finish` instead logs `not_quiet` after its cancellation timeout and still returns False (`A:linker.py:293-315`). That behavior is unsafe with page/slot reuse. Fix it by guaranteeing quiescence before returning any bool, or by fail-stopping/quarantining the affected resources and not returning them to normal allocation. Releasing a failure gate must also not permit a forward to race still-active writes into the same layer. An error flag alone is not proof of write completion.

On a false verdict, the current adapter preserves the served **HTTP 503 abort/discard** behavior: `UnifiedRadixCache.finish_external_linker_loads` sets `skip_radix_cache_insert` and `FINISH_ABORT("External KV cache load failed", SERVICE_UNAVAILABLE)`; the scheduler marks failed middle chunks aborted before their result handler and stops future chunks. Outputs and tainted KV are not published. **Automatic retry from PP0 as a cache miss is not implemented.** The review's retry policy still needs an agreed Atrium/line protocol for cross-stage invalidation, drain and replay; neither this note nor the result-time hook claims that policy is done.

## 6. Why the COW wait can be removed on this path

`MambaComponent.update_external_linker_load(PREPARE, ...)` adopts an allocated request-private Mamba destination. `_adopt_loaded_state` clears `req.kv.mamba_cow_src_index` and `mamba_needs_clear` (`S:mem_cache/unified_cache/components/mamba.py:818-850`). Loaded state is written directly into that private slot. It is not a source for the batch's deferred COW copies, and the loaded prefix stays out of the tree until its verdict succeeds.

Remaining COW copies therefore read other, already-resident state slots. `ModelRunner._forward_raw` calls `_maybe_execute_deferred_mamba_cow_and_clear` on the forward stream before the extend dispatch (`S:model_executor/model_runner.py:2020`, `:2068`, `:2128`). Prior writers and the COW copy are ordered by that stream; F2 preserves the allocator lifetime of sources and destinations. They do not depend on this batch's unrelated Atrium writes.

Under `SGLANG_M1_LINKER_COW_NO_WAIT=1`, `HybridReqToTokenPool.copy_mamba_state` skips its first/all-Mamba-layer load gate only when its counter is exactly the external linker's registered `_external_linker_cow_counter` (`S:mem_cache/memory_pool.py:1819-1859`; wrapper registration at `unified_cache_linker.py:298-304`). The ordinary `mamba2_layer_index`, short-conv/ngram and KV/index read gates remain. Thus a loaded slot is still read only after its own load completes; the local COW copy can be enqueued before unrelated loads finish.

## 7. Switches and integration acceptance

Both M1 switches are `EnvBool(False)` in `S:environ.py:1115-1116`. F2 remains opt-in through `SGLANG_PP_F2_CTL_FILE`; the code does not change the served recipe. The separate controls allow conservative baseline behavior while the Atrium half is integrated.

Before calling the combined path complete, exercise: overlapping indexed load batches with older results processed after newer launches; no-load and pending continuation batches; an abort before verdict; success and failed/quiescent reads; a deliberately delayed poster while launch enqueues GPU waits; F2 A→B→A; and urgent reuse whose batch ID event must stay behind the old forward. Confirm read data equality and that no normal launch-side host wait depends on posting. The current desk tests and one-GPU event harness model the native poster contract; they do not test the existing Python Atrium poster or establish a throughput gain. No nine-node claim follows from this adapter task alone.

## Known cache-retention limitation

While a load verdict is pending, checkpoint publication is withheld. Later chunks can reuse the two Mamba ping-pong checkpoint slots before that verdict arrives, so an intermediate fork snapshot may be lost. Request output safety is preserved, but identical cache retention and hit rates are not claimed. The integrated rig should measure this effect; retaining deferred snapshots would require a separate ownership mechanism.
