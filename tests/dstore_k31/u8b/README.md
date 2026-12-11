# U8b: Q7 sender restart and result continuation

Base: U8 `41dbf879f12a0c50c64f6eab6900ff2406a8ef9c`, on served SGLang
`63be4242235d8d54a4d2a79ba3b33f38b7f3447a`. Production edits are limited to
`disaggregation/{prefill.py,mooncake/conn.py}`, `managers/scheduler.py`, and
`managers/scheduler_components/batch_result_processor.py`. Atrium is unchanged.

## CPU validation

From the repository root, with the existing desktop interpreter:

```sh
OMP_NUM_THREADS=4 nice -n 10 /home/yangminl/.local/bin/python3.12 -I -B -m unittest discover -s tests/dstore_k31/u8b -p 'test_*.py' -v
```

These unittest fixtures execute AST-extracted production functions with host
collaborators, following the native disaggregation tests' mocked sender,
manager, request and queue approach. Extraction avoids importing CUDA/torch or
creating a desktop environment. They do not execute GPU kernels, a NIC transfer,
real PP processes, or Atrium's hooks. Assertions cover actual native queue and
result bodies, not an independent bridge implementation.

* `test_sender_retry.py`: native enqueue/cursors, never-posted proof, reservation
  retention, terminal/timestamp reset, stale verdicts, actual PPConsensusStore
  topologies and unchanged ordinary send behavior.
* `test_prefill_retry.py`: Q7 lifecycle, ordered cutoff, native forward ledger,
  nonblocking read-quiet observation, every early-send guard (including an
  already-bootstrapped chunk k+1 carrying k's failed-read pages), and staging
  control prefetch.
* `test_result_continuation.py`: original row coordinates, one-shot accounting,
  sparse native auxiliary commits, MISS/stale drop and CompositeHost output.
* `test_native_result_bridge.py`: actual native result and inflight methods,
  ragged logprobs, sampling masks, Eagle payload ownership, one-shot finalizers,
  PP placeholders/order, abort retirement, native optimistic successor slots,
  bootstrap/client-abort ownership and the unchanged no-read action trace.
* `test_optimistic_retry.py`: preserve the chunk owner while unresolved; resume
  native yielding after PASS/quiet; clear the successful old attempt so its
  successor can arm; retain an existing ordered final slot during recompute.

## Required U7 binding

The APIs below are implemented here; current Atrium hooks must explicitly bind
them. Installing this branch alone does not enable or validate a working Atrium
PP retry deployment.

1. At scheduler setup, `configure_atrium_bridge(read_quiet=callback)`. The callback
   takes the original ReadKey and returns a local, nonblocking acquire/DMA-quiet
   observation. It must include abandoned writes into P destinations and cannot
   mean just “verdict known.”
2. At picked admission, before cached-prefix/staging/early sends or any forward,
   `arm_atrium_read(req, read)` on **every participating stage**, including a
   stage with no local data read. The identity is `(read.ref, read.attempt)`;
   `attempt` must equal `req.cache_request_handle.attempt_id`. All required read
   keys are armed before a terminal verdict. No later reads can be added after
   PASS permits a write.
3. `resolve_atrium_read(req, read, "PENDING" | "PASS" | "MISS")`. PASS must mean
   all participating stages passed, not just the local stage. A MISS closes the
   whole attempt, never sends D an abort, and invokes begin-retry idempotently.
   Terminal decisions are immutable; stale attempts are ignored.
4. BEFORE-result hook: `defer_atrium_result(batch, result, blocked)` returns the
   **original** `(batch, result)` pair, tagged with its continuation. `blocked`
   maps rid to ReadKeys. Never slice/filter either original batch or payload.
   Native forward tracking also installs a continuation if a verdict is late.
5. On verdict progress, call `resume_atrium_results()`. It performs one local
   pass, never waits, and preserves native full-batch payload indices. Auxiliary
   `consume(batch, commits)` receives full alignment with only new token commits
   in each wave; `None` means no new tokens. Each token is supplied exactly once.
6. On failure, `begin_atrium_retry(req, read)` invalidates sends/bookkeeping.
   Stage zero stops old launches; relay that ordered scheduling cutoff before
   calling `seal_atrium_retry(req, read)` on each stage. Already launched results
   still pass through the native result entry so their completion is accounted.
7. `try_finish_atrium_retry(req, read)` is local and nonblocking. False means
   forwards, local read DMA or held result rows remain. True reports local
   readiness only: the sender remains MISS-blocked, with its old cursors and
   timestamps intact, so an old inflight slot cannot send while peers drain.
8. U7 must coordinate every stage's readiness through its existing PP control
   stream before removing old inflight slots or launching the successor. A
   stage-zero local True alone cannot authorize asynchronous queue removal:
   native PP release requires identical ordered rid lists. At the shared retry
   point, call `commit_atrium_retry(req, read)` on each stage, then immediately
   release old P ownership, remove its old queue slots, reset/advance the request
   and relay a stage-zero miss. Commit validates local readiness again and resets
   sender/cursor/timestamp state; it does not free, advance, or enqueue itself.
   Preserve sender identity, bootstrap room,
   metadata row, reservation and native `disagg_decode_prefix_len`; preserve
   `start_send_idx = disagg_decode_prefix_len`. Never call sender abort/clear for
   an Atrium MISS, and never substitute native optimistic requeue for Q7.

## Cost and synchronization

No-read requests retain native payload preparation/send/retirement and add only
constant flag checks at existing boundaries; there is no new retry allocation,
worker branch, lock primitive, event or collective on that path. A timely PASS
does not allocate a result continuation. Read arming/forward tracking and a late
PASS do perform host bookkeeping; late results retain original payloads and
allocate row state. Therefore literal zero overhead for every eventually
successful read is not claimed, and no latency/throughput measurement is given.

Q7 resets only a sender proven never to have posted: native cursors, send times,
byte/index counters and outstanding work must all agree. Zero dequeued work
alone is not used as a drain proof. Existing worker queues are untouched.

No scheduler wait, sleep, watchdog or new GPU-to-CPU synchronization is added.
Native result-copy synchronization and optional host materialization occur
exactly once before preparation; replay reuses them. Local quiet checks suffice
for ownership, are necessary before reuse, and return False instead of adding a
wait. Sender status uses existing local PP status storage; pending attempts do
not run transport timeout logic. Existing PP release collectives and optional
native transport fences are unchanged. U7 still owns all-stage verdict/control
integration and real multi-process failure-injection validation.
