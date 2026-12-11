# gbrig same-claim A/B/A

`aba.py` calls the copied production `aria/infra/submit.sh --claim`, which renders
the production srtctl launch and runs the official InferenceX `srt_agentic.sh`
AgentX trace replay. It writes three **new** recipe files: native A1, the native
recipe with a future recipe overlay merged for B, and native A2. No Atrium arm or
Atrium implementation is included here.

Run from the gbrig task directory with an existing whole-node GB300 claim:

```bash
GPOOL_GPUS=0,1,2,3 /home/yangminl/.local/bin/python3.12 -I -B harness/aba.py \
  --aria-root aria --run gbrig-lhr \
  --native-recipe package/native-lhr.yaml \
  --atrium-overlay /path/to/new-future-atrium-recipe-overlay.yaml \
  --source-overlay package/engine-0ea17cb424.patch \
  --claim CLAIM_ID --holder HOLDER_JOB_ID \
  --nodes PREFILL_NODE_0,PREFILL_NODE_1,DECODE_NODE_0,DECODE_NODE_1 \
  --duration 600 --warmup-per-lane 1 --concurrency 480 \
  --arm-budget-minutes 110 --cluster lhr \
  --name-prefix gbrig-aba-UNIQUE --out /path/to/new-output-directory
```

`--dry-run` writes the plan and the three resolved recipes without contacting a
cluster. A recipe overlay is a YAML/JSON mapping: maps merge recursively, lists
replace, and `null` deletes a field. A complete native recipe can be supplied as
the overlay to exercise native/native/native. Model, resources, role layout,
PP partition, DFlash configuration, client settings, and client/role placement
must stay identical. Offload output metadata may differ. All arms explicitly
select the same ordered node list and use the same 600-second post-warmup replay
and one warmup request per lane. The recipe retains
`AIPERF_UNSAFE_OVERRIDE=true` because this diagnostic window is below 900 seconds.
The pinned official client sets random seed 42 and trajectory start ratios
0.25–0.75, uses the dated unfiltered `semianalysis_cc_traces_weka_062126` corpus
for K3, and preserves recorded lane phase offsets without burst starts. The
plan records those exact settings plus the concurrency, warmup and profile
duration. After each arm, the reader extracts the actual executed `aiperf
profile` command from `benchmark.out`, including source path and line numbers.
The launcher refuses missing/ambiguous receipts, a pin mismatch, or any replay
setting differing from A1. Trace selection/start settings and the relative
profiling window are identical; completed turns can differ with server speed.
Node-local JIT/autotune caches remain enabled by the copied workload. Every arm
must report warm compiled kernels and warm tactics for the role actually running
on each node in its production `host_setup_<node>.out` receipt. Aggregate tactics
warmth is insufficient: an active role's own environment-keyed directory must be
warm. The launcher compares code/model tuning build keys with A1, rejects missing,
ambiguous, fallback/private-cache or cold active-role receipts, and records the
exact node, role, key and source line. A future recipe overlay may change a role's
tactics key; that exact new key needs its own warm receipt. An unused role's cold
cache on a node does not affect the active role's check. Receipt `warm` means the
production cache has files, not proof that every possible kernel is compiled.

The gate runs on each completed arm's full remote logs before admitting its result
or starting the next arm. A mismatch leaves the A/B/A status blocked with the
concrete receipt; the launcher never silently primes or reboots a variant. Warm
each variant's exact configuration before the comparison when necessary. The
source overlay's bytes are checked before every submit and against the returned
production overlay identity; all arms keep the same ordered nodes. Offline
`--dry-run` explicitly reports `boot_conditions_verified=false` and runtime cache
validation pending. The latest native/native/native plan is
`dryrun-final-clock-budget/plan.json`; five focused cache fixtures and a replay of the
actual native receipts are recorded in `boot-cache-audit.json`.

The native smoke `native-smoke-gb300` began with warm compiled kernels and warm
prefill tactics, but its new `decode-d79b32fb` tactics key was cold on the decode
nodes. It is boot/serve evidence, not a validated all-warm A/B/A first arm.

`--arm-budget-minutes` is an explicit **estimate**, default 110 minutes per arm,
including 120 seconds of cleanup. The generated recipes therefore have the same
108-minute runtime cap; the 600-second replay remains unchanged. Three arms need
330 minutes plus a 60-second dispatch reserve before the claim's `renew_until`.
The estimate is the observed approximately 79.2 minutes until profile results,
plus the configured 12-minute artifact wait, the production watcher's 15-minute
reserve, and 2-minute cleanup: approximately 108.2 minutes, rounded up to 110.
The resulting watcher cutoff is 93 minutes after controller start, leaving the
full 12-minute wait after the observed profile result. This is not a completion
guarantee; slower boot/warmup or export requires a larger declared budget.
Before A1 and before every later arm, the launcher reads a fresh
`gpool --cluster CLUSTER show CLAIM --json`, verifies the exact grant, and refuses
to start if the remaining declared budget does not fit. A usual 119-minute short
holder and a four-hour holder cannot fit this default envelope. The existing
claim needs at least 331 minutes remaining. A/B/A enables the holder's strict-budget mode:
it refuses a shorter timeout instead of truncating an arm. No long claim is
allocated by this launcher. Choose the envelope from the measured boot and
warmup evidence when available; the initial native rig smoke can use its own
shorter claim outside this A/B/A controller.

The controller waits for each production `iteration.json` to report clean
completion before it starts the next arm. It verifies the returned claim,
holder, and node order. It runs the reader read-only against the full shared
cluster logs, saves each arm's small `.metrics.json`, then fetches slim evidence
with production `fetch.sh`. The pinned spool redirects only client/frontend
files and leaves worker logs complete on shared storage; local slim-fetch
worker excerpts are refused for cache/batch calculations.
There is no allocation or claim release. Interruption leaves the already-running
production iteration under its own recorded deadline; no guessed process or
holder is canceled. The task-local holder budget ends at least 420 seconds before
the holder's EndTime, reserving the pool's 300-second early claim expiry and 120
seconds for step cleanup.

The task-local holder adapter now propagates the explicit claim and all four
GPU IDs, sets `CUDA_VISIBLE_DEVICES=0,1,2,3`, and applies
`lead=kimi31pro-atrium-maxtput;task=gbrig` to each srun. Slurm imports
`GPOOL_GPUS` and `CUDA_VISIBLE_DEVICES` by name through `--export=ALL,...` because
literal commas in `--export=KEY=value` split the GPU list. Its generated wrapper
retains production per-step export assignments. Cleanup records each matching
exact `holder.step` in `gbrig-steps.jsonl` before signaling; it rejects bare
holder IDs and refuses automatic cleanup of prior iterations. Inherited
`ATRIUM_*` login-shell variables are cleared; the future B recipe must supply its
own variables explicitly.
Task-local spool setup does not invoke cross-job retention, and JIT setup does
not sweep other jobs' stale `.stage-*` directories. Own-stage cleanup and this
task's JIT-store publication remain enabled.

Read each arm independently, or all three at once:

```bash
/home/yangminl/.local/bin/python3.12 -I -B harness/read_metrics.py \
  --arm native-a1=/path/to/arm-a1/logs \
  --arm atrium-b=/path/to/arm-b/logs \
  --arm native-a2=/path/to/arm-a2/logs \
  --log-utc-offset auto --out /path/to/metrics.json
```

The reader uses the official `agentx_c*.json` fields for total input+output
tok/s/GPU, TTFT p90 in seconds, and request failures. GPU normalization includes
both serving roles. Failed warmup requests and failed measured requests are
separate, with explicit zero-failure proof fields for each phase. It uses only
the official `request_accounting.records_*` counters: measured errors are
`records_total - records_warmup_dropped - records_profiled`, and warmup errors
are `records_error_dropped - measured_errors`. The pinned
`artifacts.py:33–72` counts every row once in total, every non-profiling row as
warmup, and every error independently, so warmup errors appear in both dropped
counters. `request_count`/`num_requests_total` are not mixed into this arithmetic.
It does **not** subtract successful profiling requests from all requests
and mistake warmups for failures. Missing data stays `null`, so absent evidence
never establishes zero failures. Final credit cancellations are read separately
from each `Phase warmup/profiling (...) complete` line in `benchmark.out`, with
its exact source line. The pinned worker does not emit a result record for
externally cancelled credits, so benchmark-grace cancellations can be absent
from all exported error counters. The reader preserves exported errors and
cancelled credits as separate metrics. Its zero-failure verdict additionally
requires unambiguous final phase counters with zero errors/cancellations and no
phase interruption; missing or ambiguous final receipts yield `null`. Progress
heartbeats never establish final zero cancellations. Focused fixtures are in
`test_read_metrics.py`; `cancellation-audit.json` records the source chain.
The official `server_metrics.cache.overall_cache_hit_rate` and cached-token
source counts are reported separately when present. Their aggregate scope may
include multiple server roles; they are not substituted for the prefill-only
log fraction. The pinned SGLang result adapter uses cached/prompt counters, then
falls back to the average cache-hit gauge when counters are absent.

`profile_export_aiperf.json` supplies the profiling boundaries. With ambiguous or
missing exports, supply `--windows windows.json`, where each arm maps to
`{"start": "ISO8601", "end": "ISO8601", "source": "exact evidence path"}`.
Without a valid window, cached-token fraction and decode running batch stay
`null`. The prefill fraction is the window's sum of `#cached-token` divided by
sum of `#new-token + #cached-token`; only PP0 contributes when PP ranks are
labelled, with per-rank evidence retained. Decode batch reports each rank's
sample count, mean, median, p90 and range. All outputs say **rig smoke, not y**;
the A/B/A run is not silently treated as three repeats per arm.

Timezone first uses the official client's `agentic_power_timezone_offset.txt`.
The pinned `benchmarks/benchmark_lib.sh:3469–3472` writes it only when a power
measurement path is active. Without it, the reader accepts one unambiguous
profiling `PhaseRecordsStats` receipt only when its absolute `start_ns` and
`requests_end_ns` both match the export's naive start/end using the same
whole-minute UTC offset (1 ms rounding tolerance). This checks the duration too.
The native final receipts establish UTC−08 this way; no cluster-name or desktop
timezone assumption is used. Missing or inconsistent evidence leaves window
metrics null. A verified explicit `--log-utc-offset` remains available. The
actual native fixture in `fixtures/native-final-clock.json` checks success and
rejection of a mismatching end; the remote automatic read matches the explicit
verified-offset result in `clock-budget-audit.json`.

Offline native-as-both-arms verification is in
`dryrun-native-both-final/plan.json` (fake claim, holder and nodes explicitly
marked; its old 225-minute envelope is superseded by the final 330-minute plan). The earlier
`dryrun-native-both/plan.json` is retained as the first offline draft.
`validation.json` records syntax checks and synthetic checks of environment/tag
propagation, holder-cancel refusal, metric schema, window exclusion, PP
duplication handling and missing-data semantics. These checks executed no GPU
work. The production renderer's actual client evidence is
`../aria/runs/gbrig-lhr/work/check/native-check/point.env` (`CONC=480`,
`DURATION=600`, `AIPERF_WARMUP_REQUESTS_PER_LANE=1`) and its `recipe.yaml`
(`AIPERF_UNSAFE_OVERRIDE=true`, hooked production `srt_agentic.sh`).
The profiling-boundary interpretation is verified against this historical
InferenceX pin's `infx/results/agentic/power_adapter.py:build_power_window` and
`artifacts.py:load_records_with_accounting`, plus the historical ARIA
`assets/slice/slice.py` reader: each uses aggregate `start_time`/`end_time` for
the profiling window, and excludes rows whose benchmark phase is warmup.
Historical K3.1 raw `profile_export_aiperf.json` files are not present in the
local run snapshots, so this is a code-level check rather than an empirical
cross-check against a prior K3.1 replay's clock.

Production ARIA/srtctl `--check` also passed for all three initial native arm
recipes (exit 0 each): `production-checks/results.json` and the per-arm
stdout/stderr. `checked-final-recipe-sha256.json` proves the latest generated
recipes at that point were byte-identical to those production-checked inputs.
The actual first boot later refused Rubin's inherited decode wide-push launch
size on GB300. The preserved initial recipe is
`../package/native-lhr-initial-widepush.yaml`; all four current site recipes now
set only decode `SGLANG_OPT_K3_SP_TP4_WIDE_PUSH=0`, matching historical GB300
recipes. `dryrun-widepush0/plan.json` passes native/native/native, and the revised
native passed one representative production `--check` (exit 0), recorded in
`production-checks/widepush0-result.json`. This mode does
not take a claim and therefore renders `jit_cache=false`; actual native
`exp/native-smoke/job.json` records `jit_cache=true` under claim 410ff9e9.
`production-checks/live-controller-process.json` verifies the live controller's
exact srun comment, claim export and local `0,1,2,3` device visibility. The fresh
whole-group claim receipt enumerates global slots `0..15`; the launcher accepts
that complete four-node grant while keeping per-node device IDs local.
`dryrun-replay-pinned/plan.json` is the final offline plan including the explicit
replay contract. `production-checks/live-failure-accounting-source.txt` and
`live-replay-pin-excerpt.txt` record the audited pinned sources. Running the
reader read-only against the active full shared logs succeeded; its pre-result
receipt `live-reader-before-results.json` correctly leaves failure verdicts null.

Sources reused: historical
`kimi31pro-lhr-atrium-iter13/infra/submit.sh`, `infra/assets/holder/launch.py`,
`infra/inferencex/bench.py` (official result fields and failure accounting),
and SGLang commit `0ea17cb424` `scheduler_components/metrics_reporter.py`
(prefill log counters). No historical run or Atrium source was edited.
