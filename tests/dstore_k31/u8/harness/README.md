# U8 T2/T4 mechanism harness

This directory contains CPU readers and an optional diagnostic SGLang plugin. No server was booted and no GPU timing was taken. The fixture files are synthetic. `T2_pass`, `T4_full_test_pass` and the TPOT promotion verdict deliberately remain `null`: these readers do not establish scheduler synchronization absence, complete member/window coverage, or runtime configuration provenance.

`read_mechanism.py logs` reads the existing formats below, preserving source locations and metric scope. It refuses slim-fetch excerpt logs. `dstore_probe.py` fills two missing observability surfaces during a **separate diagnostic run** using standard Chrome trace JSON. It does not edit Atrium or SGLang.

| Evidence | Source at audited fixed object | What the reader reports |
|---|---|---|
| Rank stats | Atrium `d05d951b354c`, `atrium/adapters/sglang/rankstats.py:8`, `:32`, `:42` | Cumulative CLAIM/gen_done/adopt, current held pages, partial apply/free sum/max; not whole-round p99. Suppressed whitelisted fields mean zero only inside an existing section. |
| Timestamped rank sidecar | Same Atrium `rank.py:413`; `settings.py:144` | `ATRIUM_LOG_DIR` adds ISO wall time to rank logs. Plain stdout stats are untimed and cannot be assigned a profiling-window delta. |
| CLAIM-linked landing lines | Same Atrium `rankflow.py:98`, `:103` | `dreq landed rid=… pages=… t=…`; leader-only CLAIM-send log, not independent successful native landing. `ATRIUM_SGL_D_REQ_LOG` is declared at `settings.py:79`. |
| Service JSONL | Same Atrium `service/service.py:633`; `service/main.py:305`, `:328` | Existing `t`, `counters`, `msgs`, `pools`. Service `landed` is a reader-plan event, not decode landing; don't equate them. |
| Native decode log | SGLang `63be4242235d`, `python/sglang/srt/managers/scheduler_components/metrics_reporter.py:1028` | Time series of rounded pre-allocated fraction and pending/transfer/running counts. Exact reserved pages stay null. |
| Exact native reservations | Same S `disaggregation/decode.py:2070` | Probe calls `pre_allocated_token_counts()` and divides full private tokens by actual allocator width **once**. For DCP4 this is 256 widened tokens/member page; not scheduler page_size64 and not another division by four. |
| Successful native landing | Same S `disaggregation/decode.py:2892`, `:3054` | AFTER direct `List[Req]`, with request IDs preserved. No `result[0]` assumption. |
| Whole keeper round | Same Atrium `keeper.py:168`; old partial stats at `:64`, `:293` | AROUND original complete `Keeper.round`, wall time only; record `received`, `adopted`, holds/pages from its stats separately from native landing events. |
| Native member identity | Same S `runtime_context.py:353`; `arg_groups/fields/parallel.py:355`, `:417` | `get_parallel()` supplies TP/PP/attention-DP/attention-TP/DCP ranks and DCP group global ranks. No Scheduler rank-attribute fallback. Host/PID joins to `keeper.rank.cfg.name`. |
| Hook return semantics | Same S `plugins/hook_registry.py:369`, `:380` | AFTER returns `None` to preserve native result; AROUND returns original result. |
| Official TPOT/window | gbrig `harness/read_metrics.py:55`, `:271`; actual `agentx_c480.json:95`, `profile_export_aiperf.json:339` under native-smoke-gb300 logs | `request_metrics.latency.tpot.{p50,p90,mean}` is seconds; output is ms. Bind export start/end to absolute profiling `PhaseRecordsStats.start_ns/requests_end_ns`, never infer timezone from cluster name. |

Native reservation scope is **private KV currently owned by transfer-queue requests**, not all allocated D memory, native future decode headroom, host-staged requests, or the unallocated pending-prealloc queue. The probe records the latter's request count and `waiting_for_input` count separately. A pressure comparison between `early` and `prefill_start` must show both series with the same workload; queued requests are not converted to fictitious pages. It samples native CPU metadata every 0.1 seconds, so short transient peaks can be missed.

Keeper p99 uses the nearest-rank empirical quantile across complete recorded calls in the selected window, separately per process/rank. It does not turn means/maxima into p99. The measured function excludes the observer's own collection overhead, but the observer can perturb scheduling; it is a mechanism diagnostic, not an uninstrumented latency claim. The 200 us threshold belongs to plan §5 T2, not to a measured result here.

Run the small local checks:

```bash
OMP_NUM_THREADS=4 /home/yangminl/.local/bin/python3.12 -I -B harness/test_harness.py
OMP_NUM_THREADS=4 /home/yangminl/.local/bin/python3.12 -I -B harness/read_mechanism.py logs \
  --rank-log harness/fixtures/synthetic.log \
  --trace harness/fixtures/synthetic.trace.json \
  --start 1970-01-01T00:00:00Z --end 1970-01-01T00:00:02Z \
  --log-utc-offset=+00:00 --out harness/fixtures/synthetic-readout.json
```

Future capture setup, **not executed here**:

1. Complete the recipe's OPEN seams, integrate the fixed-S bridge and Atrium units, and supply `dstore-ready.json` / `native-ready.json` as schema-2 JSON recipes. Native has the same S63+bridge source, shape and replay, without Atrium. The supplied dry recipe is intentionally refused by `render_variants.py` while it contains `OPEN_*` values. Do not replace gen with `ATRIUM_OFF` to manufacture a no-read arm.
2. Copy this small harness to LHR project storage. Inside the serving container on a claimed node, install this pure-Python plugin into an already mounted project directory (no desktop install/build/cache):

```bash
python -m pip install --no-deps --no-build-isolation --no-cache-dir \
  --target "$PROBE_SITE" "$U8_REMOTE/harness"
```

`PROBE_SITE`, `U8_REMOTE` and `CAPTURE_ROOT` must be container-visible paths under `/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op/r1210/ds-u8/`; mount them in the integrated recipe. `CAPTURE_START` and `CAPTURE_END` are explicit ISO UTC timestamps covering a future steady-state diagnostic window. The code refuses an already-ended window; finalization happens on the writer at the deadline, independently of server shutdown. A call whose completion/emit crosses capture end is excluded. No scheduler thread waits or performs a trace-file write. Stop only owned steps after capture; never rely on SIGTERM/atexit to complete a receipt.

```bash
OMP_NUM_THREADS=4 /home/yangminl/.local/bin/python3.12 -I -B harness/render_variants.py \
  --dstore-ready "$DSTORE_READY" --native-ready "$NATIVE_READY" \
  --plugin-dir "$PROBE_SITE" --output-root "$CAPTURE_ROOT" \
  --capture-start "$CAPTURE_START" --capture-end "$CAPTURE_END" \
  --out harness/future-arms
```

This writes native and D-store diagnostic recipes for both `prefill_start` and `early`, plus clean `native-timing.json` / `dstore-timing.json`. Both timing recipes use `prefill_start`; neither contains the probe. Diagnostic D workers use `SGLANG_PLUGINS=atrium,dstore_mechanism_probe` for D-store and only the probe for native. The keeper hook is enabled only in the D-store diagnostic. Native P/D shape stays P PP8, D TP8/attention-DP2/DCP4. Generated recipes are still dry artifacts until the owning integration executes them through its existing gpool/ARIA path.

For a future T4 capture, select one diagnostic recipe at a time with `T4_KIND=native` or `dstore` and `T4_POLICY=early` or `prefill_start`. Re-render with that arm's future capture window before submitting. After integration and a real claim, the exact existing submit entry is:

```bash
SLURM_COMMENT='lead=kimi31pro-atrium-maxtput;task=ds-u8-T4' \
GPOOL_CLAIM="$CLAIM" GPOOL_GPUS=0,1,2,3 OMP_NUM_THREADS=4 \
ARIA_OVERLAY_NODE_LOCAL=1 ARIA_ITER_WARM=1 ARIA_ITER_RECORD=0 \
ARIA_ITER_WARMUP_PER_LANE=1 ARIA_AB_DURATION=600 GBRIG_STRICT_BUDGET=1 \
bash "$ARIA_ROOT/infra/submit.sh" "$ARIA_RUN" \
  "harness/future-arms/${T4_KIND}-${T4_POLICY}-diagnostic.json" "$T4_ARM_NAME" \
  --overlay "$FIXED_S_OVERLAY" --claim "$CLAIM" --nodelist "$NODES" \
  --expect 'T4; exact native reserved-page series under matched replay; diagnostic only'
```

This returns on submission; wait for that owned arm to finish and collect its complete evidence before the next arm. It is not an instruction to run four arms concurrently or reuse an expired capture window. The integrated workload must retain the supplied Slurm lead/task comment. No T4 submit command was executed in u8.

For future T2 no-read timings, use the gbrig launcher **three times**, each producing A/B/A, on the same granted node/GPU order. This supplies six native and three D-store repeats; one A/B/A is not three repeats of B. `CLAIM`, `HOLDER`, `NODES`, `ARIA_ROOT`, `ARIA_RUN` and `FIXED_S_OVERLAY` must be real receipts, not dry names. The overlay is S63 plus U8, never the newer gbrig engine patch. The existing launcher checks warm-start conditions and claim budget, allocates/releases nothing, and runs the official replay. Its current estimated budget is 110 min/arm; three triplets need separate valid budget planning and are not a promise of completion within this unit's deadline.

```bash
for repeat in 1 2 3; do
  OMP_NUM_THREADS=4 /home/yangminl/.local/bin/python3.12 -I -B ../gbrig/harness/aba.py \
    --aria-root "$ARIA_ROOT" --run "$ARIA_RUN" \
    --native-recipe harness/future-arms/native-timing.json \
    --atrium-overlay harness/future-arms/dstore-timing.json \
    --source-overlay "$FIXED_S_OVERLAY" \
    --claim "$CLAIM" --holder "$HOLDER" --nodes "$NODES" --gpus 0,1,2,3 \
    --cluster lhr --concurrency 480 --duration 600 --warmup-per-lane 1 \
    --arm-budget-minutes 110 --name-prefix "ds-u8-t2-r${repeat}" \
    --out "harness/future-t2-r${repeat}"
done
```

These are future launch commands, not commands run in this no-GPU unit. Continue using the prescribed gpool and Slurm attribution rules; preserve the workload `SLURM_COMMENT=lead=kimi31pro-atrium-maxtput;task=ds-u8-T2` and exact claim/GPU exports in the launch owner. No raw SSH, claim release, holder cancel or process-name cleanup is introduced.

For T2/T4 postprocessing, `LOGS` is a directory of **complete** collected native and timestamped Atrium logs; `TRACES` contains every `trace.*.json` chunk for all expected workers, including each final chunk. `MEMBERS` maps each DCP group to four exact Atrium rank names from startup/hello receipts, e.g. `{"group-id":["member0-name","member1-name","member2-name","member3-name"]}`; do not infer membership by sorting TP names. Do not combine normal worker stdout and copied controller stdout.

For the int2 interim VOID rule, include original P rank sidecars with `dstore_role=ctx`. The reader prints and saves `void_count`, `failed_transfer_count`, `verdict_waits` and `verdict_wait_us`, keyed by rank and `dstore_fetch_stage`. It takes each rank's latest timestamped cumulative snapshot in the selected window and never sums duplicate prefill/rank sources or independent pipeline stages. Any observed positive failed-transfer count marks the arm `FAILED_TRANSFER`, even if counters later reset. Missing counters remain null/`UNKNOWN`; explicit zeros do not establish clean completion or T2 PASS. Decode (`dstore_role=gen`) counters are excluded from this P verdict summary.

```bash
read_args=()
for file in "$LOGS"/*_decode_w*.out "$LOGS"/rank-*.log; do
  if [ -f "$file" ]; then read_args+=(--rank-log "$file"); fi
done
for file in "$TRACES"/trace.*.json; do
  if [ -f "$file" ]; then read_args+=(--trace "$file"); fi
done
OMP_NUM_THREADS=4 /home/yangminl/.local/bin/python3.12 -I -B harness/read_mechanism.py logs \
  "${read_args[@]}" --service-stats "$SERVICE_STATS_JSONL" --members "$MEMBERS" \
  --start "$CAPTURE_START" --end "$CAPTURE_END" --log-utc-offset="$VERIFIED_LOG_OFFSET" \
  --out "$READOUT_JSON"
```

Execute that separately for T4 `early` and `prefill_start`, retaining exact run/config/window identities. It produces per-member reserved-page time series, pending/prealloc counts and whole-round latency samples. The reader requires contiguous unique chunk indices, a final stream receipt, and zero overflow. It does not assume the supplied set includes all expected workers or every scheduler step: `all_expected_members_and_window_covered` remains null. Native landing event request IDs and keeper cumulative snapshots are preserved for joining with CLAIM/adopt/terminal/retract receipts. Snapshot-held-page equality is descriptive; current held pages, total CLAIMs, successful receives and completed adoptions have different lifetimes and cannot be equated as scalar totals. No per-request all-member join is claimed.

TPOT manifest `runs` must contain nine or more chronological rows in native / dstore_no_read / native triplets. Each row requires:

```json
{
  "arm": "native",
  "aggregate": "/exact/arm/logs/agentx_c480.json",
  "profile_export": "/exact/arm/logs/agentic/aiperf_artifacts/profile_export_aiperf.json",
  "benchmark_log": "/exact/arm/logs/benchmark.out",
  "start": "ACTUAL_OFFSET_AWARE_PROFILE_START",
  "end": "ACTUAL_OFFSET_AWARE_PROFILE_END",
  "nodes": ["actual-p0", "actual-p1", "actual-d0", "actual-d1"],
  "gpu_ids": [0, 1, 2, 3],
  "shape": "P_PP8_D_TP8_ATTNDP2_DCP4",
  "replay_sha256": "actual-replay-contract-sha256",
  "source_sha": "actual-integrated-S-commit",
  "clock_policy": "actual-recorded-clock-policy",
  "power_limit_w": "actual-numeric-power-cap",
  "profiled": false,
  "clean_completion": true,
  "conditions_source": "/exact/existing/runtime-condition-evidence-file"
}
```

Top level is `{"statistic":"p50","runs":[...]}`; `mean` and `p90` are also supported. Every B row additionally requires `no_read_logs` (paths to timestamped rank sidecars), `expected_readers` (all eight exact P reader names), `rank_log_utc_offset` (explicit `+HH:MM` or `-HH:MM`), and `rank_log_timezone_source` (existing evidence file documenting that offset in the P worker containers). The head client's inferred timezone is never reused for rank logs. The reader requires zero cumulative mover loads/bytes/xfers and plan-hit counters in snapshots bracketing the official window on every reader. Absent rank/time/section evidence is unknown. A `no_read_verified: true` field is ignored; arbitrary manifest truth flags are not proof. Choose an actual no-read workload while retaining D gen/keeper, and use exactly the same replay for A; the recipe has no invented no-read switch.

```bash
OMP_NUM_THREADS=4 /home/yangminl/.local/bin/python3.12 -I -B harness/read_mechanism.py \
  compare-tpot "$T2_MANIFEST" --out "$T2_COMPARISON_JSON"
```

Duplicate aggregate paths/inodes/contents and mismatched export/absolute/manifest windows are rejected. TPOT output includes run values, medians, ranges, paired `B-(A1+A2)/2` deltas and an empirical A/A floor `max(max |A2-A1|, full native repeat range)`. Differences inside this spread are labelled `tied` **descriptively**, not a statistical equivalence proof. Native nodes/clock/power/replay/clean-completion manifests still need source-specific runtime adjudication; an existing file alone cannot prove them. Thus `verdict=null` and `runtime_conditions_verified=false` even when every numerical and no-read check succeeds. Use the existing gbrig result reader for cancellation-aware clean completion and runtime replay/cache receipts, then review those receipts before a T2 conclusion.

Remaining checks are explicit: no new scheduler GPU synchronization needs a separate Nsight diagnostic; this CPU plugin cannot establish it. Do not run Nsight while a timing arm is active. T2 also needs all-member request lifetime reconciliation, and T4 needs complete member/window coverage and matched pressure/replay conditions. The copied gbrig native worker logs are slim-fetch excerpts: an attempted read here was correctly refused at `nvl72d058-t09_decode_w0.out:1696`; no historical result was promoted.

The only added waits are in the opt-in diagnostic writer: its 0.25 s flush sleep is not the only policy, but is needed by this batching policy to avoid busy polling; its 1 ms active-emit drain avoids final-chunk races without scheduler locks; process-exit join waits for the final receipt. None improves native serving, none is a scheduler/request/GPU wait, and none exists when the plugin is omitted. Recorder capacity is 8,192 queued events; overflow invalidates the capture. These constants are implementation choices, not measured performance numbers.
