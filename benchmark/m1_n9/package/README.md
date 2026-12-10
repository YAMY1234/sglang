# M1 nine-node package

This is an independent package. The original n9prep request, lander and
`r1210/9n-config.json` are untouched. Engine source is `r1210-m1-n9`;
`../m1-config.json` pins the revision used by the package.

The combined M1 switch requires a prefill worker restart. Atrium constructs its
native poster during `PrefillSide` / `LinkerCore` initialization and probes it
at startup. There is no supported control-file switch for it. Restarting only
the service leaves the worker's poster unchanged. The reported 23-second service
restart from the GLM rig is therefore not this A/B's restart cost.

The package uses the existing n9prep materializer, holder launcher, benchmark
client and metric reader through local task copies. Each arm is a full native
boot on the same nine-node grant and the same rank/GPU mapping. Only each boot's
recorded native iteration steps are stopped; claim/holder are never released or
cancelled. Node-local loader/JIT caches remain available to later boots.

## Arms and repeat budget

Seven boots: **A1, B1, A2, B2, A3, B3, A4**, each one 600-second profiling
window at concurrency 960 after ordinary AK warmup. This gives three interleaved
A/B/A comparisons (A1/B1/A2, A2/B2/A3, A3/B3/A4) on the same GPUs. Adjacent
triplets share an A endpoint; they are not statistically independent boot pairs.
The initial three-boot preparation dry was superseded to satisfy the binding
three-repeat rule. No short window is a scored 3600-second hour.

| Setting | A | B |
|---|---|---|
| ATRIUM_SGL_P_NATIVE_POST | 0 | 1 |
| SGLANG_M1_LINKER_FINISH_AT_RESULT | 0 | 1 |
| SGLANG_M1_LINKER_COW_NO_WAIT | 0 | 1 |
| SGLANG_PP_F2_STATE in both groups' JSON | A | B |
| H8 / indexer | OFF / empty selector | OFF / empty selector |
| Native notify, load-fence boot support | ON | ON |

Both arms mount the exact same gated Atrium port. The engine and package
instrumentation are identical in both arms. H8/indexer stay OFF so M1 is the
only experimental difference. F2 uses `/n9/ctl/{hostname}.json`, the existing
r1210 group file, and reads `SGLANG_PP_F2_STATE`. A->B arms both allocator holds,
drains pre-hold forwards, then sets the engine-owned permission and drops the
legacy fence. B->A restores the fence/permission first and drains before
releasing holds. Only `F2Switch` writes the permission. The poster and the two
adapter environment switches are fixed for each boot.

**Planning estimate, not a measurement:** 7 x 20 minutes boot+warmup + 70 minutes
profiling + 30 minutes total bounded accuracy collection + 7 x 2 minutes
cleanup/drain = 254 minutes; request **300 minutes**, including 46 minutes of
reserve. Native boot time on this package has not been measured. If boot time
exceeds the allowance, retain the claim and report incomplete arms; do not invent
missing repeats or release/requeue. No claim is requested by this task.

## Evidence and attribution

The engine emits `[k31-m1]` every 10 seconds while JSON F2 control is active:
UTC, hostname-resolved control path, PID, PP stage, arm, F2 state, safe fact,
armed/held counts, poster requested/ready, and cumulative Atrium counters.
`m1_window_read.py` joins these to the original `[k31-r1210]` ACK/END_ARM records
by group control path, PID and PP stage, rejects restarts/missing samples, and
clips metrics to the common stable interval across all 16 prefill ranks.

B requires native_batches>0 and ids_unfenced>0, with zero increments in
python_batches/native_refused/ids_fenced. A requires native_batches=0 and
ids_unfenced=0, safe=false, holds disarmed, and load_batches>0. Atrium's OFF
path does not increment python_batches or ids_fenced, so zeros in those fields
alone never prove traffic. Every counter is a within-process delta. Raw source
files and each sample interval are retained. H8/served and indexer dispatch
counters prove the fixed controls as well.

The unchanged n9 numerical metric arithmetic reads stage CSVs, prefill tokens,
client y/TTFT, decode queue/KV occupancy, and GPU clocks/power. Per-stage period
is GPU forward + host gap + data wait. y is successful request input+output
tokens by completion / effective seconds / 32 serving GPUs; TTFT uses request
start. Read stage-1 load-forward gaps separately only if the original diagnostic
contains an unambiguous load label; all-forward CSVs are not a load-only result.
Report the three B repeats and four A repeats, median/range, and three bracketed
deltas; an effect within the larger A/B repeat spread is tied.
`summarize.py` writes the seven-boot `READ.json` with
per-arm median/min/max/spread and the three bracketed differences. There is no vLLM or kernel
SOL comparison from this functional check.

Accuracy remains non-gating: A1 collects OFF1/OFF2 and B1 ON1/ON2 (900-second
budget each boot). The unchanged I2 numerical functions run on shared outputs;
M1/F2 evidence replaces H8-only evidence. Missing items, unknown cold-cache
state or incomplete route proof produce VOID. The statistical reader runs
asynchronously beside profiling; collection requests end before profiling.

## Launch and dry commands

Run the task-local lander with explicit config, request output and fresh state.
It freezes config bytes at grant and reuses n9prep's prepare/stage/launch logic.
A missing gated port or required real P/D result blocks live launch before any
srun. A structural native dry does not imply these prerequisites passed.
After each boot, an invalid window proof stops the sequence and retains the claim.

```
/home/yangminl/.local/bin/python3.12 -I -B lander/land.py \
  --config /home/yangminl/Documents/Projects/current/kimi31pro-atrium-maxtput/r1210/tasks/m1-n9/m1-config.json \
  --request-output /home/yangminl/Documents/Projects/current/kimi31pro-atrium-maxtput/r1210/tasks/m1-n9/state/request.out \
  --state /home/yangminl/Documents/Projects/current/kimi31pro-atrium-maxtput/r1210/tasks/m1-n9/state/live
```

For a fake grant, add `--dry-run --grant FILE` and use a fresh state directory.
Execute launch plan command 0 to stage it, then through `lander/broker.py` run
`bash REMOTE/native_dry_all.sh REMOTE`. No request/srun/sbatch occurs in that dry.
Never execute launch plan command 1 for a fake grant.
