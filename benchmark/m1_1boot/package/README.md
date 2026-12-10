# M1 one-boot nine-node package

This task owns a new package, lander, configuration and reader. Originals under
`n9prep`, `m1-n9` and `m1-pd2` are unchanged. `m1-config.json` pins the engine
commit `0ea17cb4247c6b89a144a0445d93219f0b8e3b7e` and the read-only Atrium commit
`e4baaa451c290b1506bcc110c30b9ce876b26ad6`, Git tree
`309818993208282467986112bfa0456d39813482`. Remote Atrium trees are staged under
`aria-op/r1210/m1-1boot/atrium-tree/<commit>` independently on LHR and Rhea.
The live launcher checks both `.commit` and `.tree` verification receipts.

One native AK engine boot uses the same nine-node placement and native
InferenceX/srtctl preparation as n9prep. The engine overlay is built from the
selected revision against AK `63be424223` and the frozen image source. Native
recipe structural comparison rejects unrelated drift. Atrium source remains a
`:ro` mount at `/aria-atrium/tree`; no code edits or monkeypatches are staged.
All four existing arena service commands add the supported `--keep-gpus` option
so their requested `cuda_copy` transport sees the assigned GPUs. The structural
check removes only this exact option and the existing telemetry addition before
comparing services with AK; arena code and every other arena argument stay fixed.

| Window | Seconds | Client concurrency | Group 1 M1 | Group 2 M1 |
|---|---:|---:|---|---|
| A1 | 600 | 960 | on | off |
| B | 600 | 960 | off | on |
| A2 | 600 | 960 | on | off |
| C1040 | 600 | 1040 | on | on |

The first three windows share one standard AK AgentX client with its normal
warmup. The c1040 client retains its normal warmup in the same engine boot.
H8 is `0` and the indexer selector is empty in every worker and every group
control. No accuracy pack is mounted and no accuracy collection is run: M1
changes load posting, completion ownership and wait ordering, with no model
arithmetic or output transform. The real P/D functional gate passed in one boot on LHR GB300 (step
`1125798.22`, OFF1→ON→OFF2, strict complete-log evidence
`evidence/functional/READ.json`); its SHA256 is frozen in the config. These 2400 seconds are diagnostic windows, not a scored
3600-second hour. A1/B/A2 is one same-GPU crossover; three temporal sub-blocks
reported by the inherited reader are not three independent A/B repetitions.
This task makes no latency, y, vLLM or kernel SOL measurement claim.

Each prefill node's `/n9/ctl/<hostname>.json` symlinks to its group's atomic
`/n9/ctl/group{1,2}.json`. Each document contains one M1 field:
`"SGLANG_K31_M1":"on"|"off"`, plus arm name and the fixed H8/indexer controls.
Both r1210 and F2 receive the same control path. The engine expands
`ATRIUM_SGL_P_NATIVE_POST_FILE=/n9/ctl/native-{hostname}-{pid}.txt` before Atrium
initialization and owns that private file. The callback never writes it.
This keeps native posting, F2, finish-at-result and COW-no-wait under one engine
admission boundary. There are no startup values for either engine M1 boolean.

Atrium's exact e4baaa45 `start()` consumes the current load with its old posting
policy, then reads the file for the next load. The engine therefore retains an
immutable pending control until a real load observes it, drains the old work,
commits the engine flags, and emits the new ACK. The reader accepts only stable
samples inside all 16 workers' ACK→END_ARM overlap. Marked pending transition
samples at either boundary are excluded; an unstable sample inside the stable
interval, an unmarked mismatch, a restart or a missing rank invalidates proof.
The final unchanged-settings drain arm closes END_ARM counters. Bounded ordinary
requests observe it on idle ranks; this is an untimed counter flush, never
keep-alive load.

`reader/m1_window_read.py` reuses n9prep's arithmetic for PP CSVs, stage-1 forward
bins, client y/TTFT, decode queue/KV, clocks/power and temporal blocks. It adds
per-worker actual M1/F2/finish/COW state, native file identity, cumulative-delta
native/default-Python evidence, flip counts, load/counter statistics, and errors.
ON requires every load in the stable interval to be native and unfenced, with
zero native refusal or Python fallback. OFF requires positive load traffic and
zero native/unfenced/fallback counters. Atrium's ordinary OFF route does not
increment `python_batches` or `ids_fenced`: those only describe attempts through
`_start_native`. The reader explicitly derives `default_python_batches =
load_batches - native_batches - python_batches` and records this source meaning.
`native_flips` increments in **both directions**, including ON→OFF; it must be
constant within a stable phase, while transition increments are reported
separately. Nonzero load failures, load-thread errors, fatal/not-quiet counters
or persistent `failure` invalidate the phase. Missing data never becomes zero
traffic evidence.

The claim/holder is never released or cancelled. The native holder controller
stops only its recorded iteration steps. Its one-boot ceiling is 9000 seconds,
subject to its inherited final-holder cleanup reserve. Planning request: **150
minutes**, down from the old package's 300-minute estimate. This includes the
40-minute diagnostic windows plus 110 minutes for one boot, two normal client
warmups, setup/drains and reserve; no boot-time estimate is a measurement here.
The review estimate for M1 remains y +2.0..+2.7% best case and is not measured by
this task.

## Local fake-grant and native dry commands

Run from this task directory. The fake grant is `state/fake-grant.json`, claim
`face1b03`, job `999995`, hosts `rhea0101` through `rhea0109`. The task config is
validated/frozen at grant time. Use a fresh state and fake claim on each native
retry because remote sparse checkouts are intentionally immutable.

```bash
TASK_ROOT=/home/yangminl/Documents/Projects/current/kimi31pro-atrium-maxtput/r1210/tasks/m1-1boot
REMOTE_ROOT=/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/m1-1boot/campaign/face1b03
OMP_NUM_THREADS=4 /home/yangminl/.local/bin/python3.12 -I -B "$TASK_ROOT/package/test_package.py"
/home/yangminl/.local/bin/python3.12 -I -B "$TASK_ROOT/lander/land.py" --config "$TASK_ROOT/m1-config.json" --grant "$TASK_ROOT/state/fake-grant.json" --state "$TASK_ROOT/state/dry-ready" --dry-run > "$TASK_ROOT/evidence/package/fake-grant-dry.out" 2> "$TASK_ROOT/evidence/package/fake-grant-dry.err"
/home/yangminl/.local/bin/python3.12 -I -B "$TASK_ROOT/state/dry-ready/package/run_windows.py" --config "$TASK_ROOT/state/dry-ready/package/config.json" --dry-run > "$TASK_ROOT/evidence/package/windows-dry.out" 2> "$TASK_ROOT/evidence/package/windows-dry.err"
/home/yangminl/.local/bin/python3.12 -I -B "$TASK_ROOT/lander/run_plan_command.py" "$TASK_ROOT/state/dry-ready/package/launch.json" 0 > "$TASK_ROOT/evidence/package/package-stage.out" 2> "$TASK_ROOT/evidence/package/package-stage.err"
/home/yangminl/.local/bin/python3.12 -I -B "$TASK_ROOT/lander/broker.py" /home/yangminl/Documents/Projects/gpu-pool/bin/gpool-ssh rhea "N9_NATIVE_DRY_ONLY=1 bash '$REMOTE_ROOT/remote_launch.sh' '$REMOTE_ROOT'" > "$TASK_ROOT/evidence/package/native-dry.out" 2> "$TASK_ROOT/evidence/package/native-dry.err"
```

Local expected markers: `DRY_RUN_PASS` and `N9_WINDOWS_DRY_PASS arms=4
timed_seconds=2400`. Remote expected marker: one `N9_NATIVE_DRY_PASS`; it only
renders the native srtctl plan and submits no srun/sbatch. Never execute launch
plan command 1 with the fake grant. Remote commands require the Rhea broker; if
it returns maintenance rc 75, retain the error and leave native dry unverified.
The broker separates stdout/stderr and paces Rhea calls by 31 seconds.

## Request line — documentation only, not submitted

```bash
/home/yangminl/Documents/Projects/gpu-pool/bin/gpool --cluster rhea alloc --lead kimi31pro-atrium-maxtput --task 'm1-1boot;expect=package/functional only, no y; one boot cuts nine-node estimate 300 to 150 min; M1 review y +2.0..+2.7% best case' --nodes 9 --minutes 150 --wait 1440 --detach --json
```

After an explicitly granted live request, the separate lander can collect its
output through `--request-output state/request.out --state state/live`. It never
issues a request itself. A missing real P/D PASS or missing verified Atrium tree
blocks live launch before the holder controller starts.
