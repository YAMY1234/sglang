STATUS: DONE CPU-only T2/T4 harness, opt-in diagnostic probe, strict provenance gaps and exact future commands delivered; no GPU run or performance claim. (2026-12-11T08:49:56Z)

1. Files owned/changed: `harness/read_mechanism.py`, `dstore_probe.py`, `render_variants.py`, `pyproject.toml`, `test_harness.py`, `README.md`, `cpu-tests.txt`, and three small synthetic fixture files.
2. Branch/commit: parent U8 owns the SGLang branch integration; this subtask made no SGLang/Atrium repository edits or commits.
3. Existing rank/service/native log readers preserve source locations and metric scopes; missing evidence stays null. Partial keeper apply stats cannot yield whole-round p99.
4. Optional diagnostic plugin measures complete `Keeper.round`, successful native `pop_transferred` list results with request IDs, and native transfer-queue private-token reservations divided by allocator width once.
5. Member identity comes from fixed-S `get_parallel()` with DCP group ranks, joined to keeper name by host/PID; no missing Scheduler-rank fallback.
6. Probe writes standard Chrome trace chunks from a bounded background writer, with final UTC deadline receipt, explicit overflow and contiguous chunk validation. Diagnostic timing never enters TPOT arms.
7. TPOT reader requires three A/B/A triplets, distinct aggregates, matching official absolute/export/manifest windows, and timestamped zero read/hit counters bracketing all eight P readers.
8. It reports medians/spreads, paired deltas and conservative A/A floor; its promotion verdict remains null until runtime provenance is adjudicated. No arbitrary manifest truth flag establishes no reads.
9. `T2_pass` and `T4_full_test_pass` remain null: complete expected-member/window coverage, per-request lifetime reconciliation, scheduler no-new-sync and runtime condition evidence remain integration checks.
10. Validation: `Ran 21 tests in 0.034s`, `OK` in `harness/cpu-tests.txt`; these are CPU fixture checks, not measured GPU/serving performance. Synthetic reader output is 4,287 bytes.
11. Attempted historical gbrig native read was correctly refused as an excerpt at `nvl72d058-t09_decode_w0.out:1696`; no incomplete log was treated as complete evidence.
12. Exact future install/render/capture-read/three-triplet launcher/TPOT reader commands and source:line table are in `harness/README.md`.
13. GPU activity, cluster calls, claims held/requested, nsys/ncu, boot, measured latency/TPOT, SOL/numerics claims: none.

The T2 reader uses existing Atrium `rankstats.py:8–48` at `d05d951b354c`: claims/gen_dones are cumulative rank counters, adopted is a completion counter, and held_pages is a current gauge. `rankflow.py:98–104` suppresses follower CLAIM sends and emits `dreq landed` only with the leader's CLAIM. That record cannot replace the native successful transfer receipt. Native `DecodeTransferQueue.pop_transferred` is a direct request list at S63 `disaggregation/decode.py:2892,3054`; the diagnostic AFTER hook preserves it. The probe captures native request IDs and keeper counters for future request/member/attempt lifetime joins; no blanket count equality is asserted.

For T4, S63 `disaggregation/decode.py:2070–2081` is the exact CPU metadata surface. It counts private full/SWA token slots of transfer-queue requests, excluding host-staged requests; divisor is `token_to_kv_pool_allocator.page_size=256`, once. It is not all D allocated memory, unallocated pending queue pages, or future decode headroom. The existing logger at S63 `managers/scheduler_components/metrics_reporter.py:1028–1035` prints rounded fraction and request counts; the reader keeps those unchanged and never multiplies a rounded percentage into fake exact pages. Diagnostic early/prefill_start variants retain the P PP8 and D TP8/attention-DP2/DCP4 recipe shape.

Whole-round keeper p99 is absent from existing logs: `keeper.py:64–73` exposes apply/free sums/maxima, while `keeper.py:168–197` includes drain/apply/free/free-report work. The diagnostic wrapper measures the complete original call, then emits its sample and cumulative keeper snapshot. Nearest-rank p99 is reported per process. Instrumentation/queue scanning can perturb the diagnostic run and is excluded from every native/no-read TPOT arm.

All added synchronization/waits (diagnostic only):

| Location | Only way? | Necessary? | Better than native? |
|---|---|---|---|
| `Recorder._write_loop`, periodic 0.25 s writer sleep | No; another pacing policy is possible. | Required by the chosen batched writer to avoid busy polling while bounding backlog. | No native serving improvement claimed; only the writer sleeps, scheduler never waits. |
| Same method, 1 ms active-emitter drain before final receipt | No; other close protocols are possible. | Required by this lock-free single-producer close protocol to avoid a final-chunk race. | No native improvement; writer-only polling avoids putting a lock/wait on the scheduler. |
| `Recorder.close`, process-exit `thread.join()` | No; unflushed diagnostic shutdown is possible. | Required if exiting before the configured deadline and preserving a final receipt. | No native improvement; exit-only, never a serving-request/scheduler/GPU wait. |

The UTC capture deadline finalizes without killing the server or relying on `atexit`; a clean deadline fixture passes. An event whose completion crosses capture end is excluded. Recorder overflow, missing final chunk, duplicate/gapped indices and missing rank identity are refused. Parent processes can emit an empty stream; the reader does not mistake the supplied stream set for complete expected worker coverage.

OPEN integration seams: inherited Q2–Q8 remain unchanged; this harness selects none. The dry recipe's unresolved `OPEN_*` values prevent `render_variants.py` from rendering runnable variants. Add integration-approved runtime source/node/GPU/clock/power/replay/cache receipts and source-specific adjudication before declaring parity. Keep `T2_pass=null` until keeper p99, native landing/CLAIM/adopt/member lifecycle consistency, no-read TPOT and separate scheduler synchronization evidence all exist. Keep T4 incomplete until both policy windows cover every expected member under matched replay/pressure. No-read must be an actual zero-read run while D gen/keeper stay enabled; this harness invents no switch to disable them.

Rank-log timezone is explicit per B arm (`rank_log_utc_offset` plus existing `rank_log_timezone_source` evidence); the reader never borrows the head-client export timezone for P worker sidecars. A fixture with mismatched worker timezone produces unknown no-read evidence.

Claims held: none. No external sessions or services were contacted by this subtask. Parent handled the unreachable idea-board audit.
