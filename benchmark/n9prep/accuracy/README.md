# n9prep accuracy and window readers

These scripts run inside the normal AK benchmark container or on copies of its
artifacts. They never allocate/release resources or launch a serving stack.

## Accuracy callback, before timed windows

```bash
python3 -I -B /n9/accuracy/n9_accuracy.py \
  --pack /lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/k31-accuracy/pack/v/15e99c0f0b0b \
  --out /logs/n9-accuracy \
  --endpoint "http://${SRT_FRONTEND_HOST}:${SRT_FRONTEND_PORT}" \
  --control-files /n9/ctl/group1.json /n9/ctl/group2.json \
  --engine-log-root /logs --budget-seconds 1800
```

The package must mount that existing pack path (or pass its mounted equivalent).
The production callback validates prompts.json against the original metadata
SHA256 `0f8390b512b66ccf7d16aa2ed0e52e9f3bfa1e65b3b132692e1f416d1f671812`.
The 54,810,649-byte prompt file remains on the cluster and is never copied here.

Collections are OFF1 / OFF2 / ON1 / ON2, 214 items each: T1 50, L 64, T2 50,
T3 50. Both prefill groups take the same setting during each collection. The
client is the unchanged `acc_tok_client.py` SHA256 `9527459343d0c5657fec69db3a733987f369d71fe465de9610d318545473005f`;
temperature 0, 64 output tokens, logprobs, plan three, PAD 0, L concurrency 8,
and ACC_PASSES=T1,L,T2,T3. A transport wrapper injects a fresh cache_salt per
collection; all passes in that collection share it, preserving carried prefix
reuse while preventing OFF/ON KV reuse. Missing cold cached-token telemetry or
unexpected cached tokens in T1/L makes the accuracy read VOID.

The overall budget is divided among remaining collections (initially about
450 seconds each at budget 1800). Unused time carries forward. Every collection
is attempted, even after one times out. Deadline cleanup targets only the
recorded client process group. No serving process or Slurm step is stopped.

The original GB300 two-node PP8 OFF1 took **3823.8 s**, dominated by serial
64-token decode: T1 1122.6, L 355.5, T2 1157.8, T3 1158.8 s. Source:
`kroof1/idx/i2kit/state/w1/off1/results/client/DONE.json`, 2026-12-10. The
9-node Rubin P/D duration is unmeasured; budget exhaustion is VOID, not PASS.
This is a collection limit, not a prediction of runtime.

`n9_accuracy_read.py` imports unchanged `i2_read3.py` SHA256
`4ad0878d0ff7c59182dc86f8e7e5fbd25b995aabe06cc8477deaae413c573720` and uses its
record parser, moved test, and beside/I2-F1 computations. PRIMARY and SECOND
are the I2-ROW-v3 rules: floor is answer-token logprob OFF1 vs OFF2; moved means
distance to nearer OFF > 2*floor + .01. PRIMARY fails for an item moved in both
ON collections, a moved item changing correctness, or correctness dropping by
more than max(1, abs(OFF1 correct - OFF2 correct)). SECOND remains reported only.

The explicit H8 adaptation replaces the indexer-specific REF0/ENGAGED/CHECK
validity requirement with actual H8/served dispatch counters on all **16**
prefill ranks. It does not fabricate an indexer REF0 run. H8-only accuracy
sets the future indexer selector to the empty string. Any nonempty indexer
selector, restart, mixed route, absent completed-forward evidence, or absent
214-record pack makes that collection VOID. The separate integration smoke
establishes file-controlled OFF/static OFF equivalence.

The callback returns zero on accuracy errors, writes status.json, then starts
the numerical reader asynchronously (reader.pid, READ.json, READ.txt,
read.stdout/read.stderr). Accuracy verdicts never gate the timed windows.
All requests finish or their own client is stopped before returning. The
asynchronous part is CPU reading only, so it does not inject accuracy traffic
into timed measurements. `--dry-run` prints all four commands, checks local
sources and pack path, and makes no HTTP request or control write.

## Per-window reader

```bash
python3 -I -B /n9/accuracy/n9_window_read.py \
  --manifest /logs/n9-windows.json --out /logs/n9-window-read.json
```

Manifest shape (times are UTC epoch seconds):

```json
{
  "logs": "/logs",
  "ppdiag": "/logs/ppdiag",
  "log_utc_offset_seconds": 28800,
  "groups": {
    "group1": ["/n9/ctl/<prefill-node-1>.json", "/n9/ctl/<prefill-node-2>.json"],
    "group2": ["/n9/ctl/<prefill-node-3>.json", "/n9/ctl/<prefill-node-4>.json"]
  },
  "windows": [
    {"name": "A1", "arm": "A1", "start": 0, "end": 600, "concurrency": 960}
  ],
  "client_exports": ["/logs/agentic/aiperf_artifacts/profile_export.jsonl"]
}
```

Use actual expanded host paths and actual timestamps. If arm names differ by
group, each window can provide `group_arms: {group1: "...", group2: "..."}`.
Omitted client_exports is discovered recursively below logs. The log UTC
offset is mandatory; 28800 is the existing AK PST image convention, not a
guess made by this reader. Optional clock_power_conditions/conditions strings
carry measured hardware conditions from the package.

The reader emits these instrumented fields for every window:

* Engine-owned effective H8/indexer and actual call deltas per PP rank, source,
  counter sampling start/end. The common effective interval begins at the
  latest of all 16 ACKs and ends at the earliest of all 16 END_ARMs, clipped
  to the nominal window. All 16 unique ACK/END pairs are required. Earlier-arm
  END_ARM messages at the next arm's onset do not contaminate its attribution.
  CSV, decode and client measurements use that same effective interval.
  Selection alone is insufficient: dispatch counts
  must show the selected route. A future nonempty indexer selector needs its
  implementation's actual indexer_calls. Missing or mixed evidence invalidates
  attribution. Counter deltas span the first and last available samples in the
  window plus the immediately preceding baseline snapshot (about 10-second
  granularity); their exact span is reported separately from the read window.
* Every stage's period = GPU forward + host gap + data wait from AK
  `fwd-pp<stage>-<pid>.csv`, with mean, median, min/max, spread, p90 and n.
  These are the same GPU-event fields used by evidence 1209-2305 section 1.
  CSV `wall_s` is host recording time, not GPU completion time. It selects
  forward rows within the controller's window. The source file maps by PP/PID
  through engine records; ambiguous/restarted workers are never guessed.
* Stage-1 GPU forward against actual new/cached token counts, binned by 4096
  new and 65536 cached tokens, with observed token ranges and timing samples.
  New tok/s per group counts PP0 CSV new_tokens over window wall seconds.
* Each decode source's queue/running/prealloc/transfer/retracted requests and
  token/KV use from Decode batch lines. Summaries are log-sample statistics,
  not a claim of time-weighted occupancy.
* Actual SM clocks, power draw, power limit and utilization for all 16 prefill
  GPUs, sampled once a minute by the package's existing metrics service.
  N9_POWER records are reported by host/GPU with source and mean, median,
  min/max and spread. Missing GPU telemetry leaves the window incomplete.
* y = successful profiling input+output tokens for requests ending in the
  window / seconds / 32, and TTFT p90 for successful profiling requests
  starting in it. This is `integ3/bin/ybin.py`'s short-window formula and
  percentile convention, not an official scored hour. No aggregate from a
  different interval is substituted for missing request records.
* Three equal contiguous temporal blocks per effective window (200 seconds
  each when the interval is 600 seconds): stage-1 forward mean, new tok/s,
  TTFT p90 and y, plus median/min/max/spread of the three block values.
  These are temporal blocks, explicitly not three independent repetitions.

Preserve a transition margin at each switch before starting the read window,
and change to a distinct drain arm after the last timed window so workers
emit END_ARM. A/B/A and per-shape comparisons must use these actual route
fields, not configuration labels alone. The reader does not infer an H8
speedup or select a faster route; that decision belongs to the controller.

## Validation and provenance

`python3 -I -B selftest.py` passed; output is in selftest.out. All fixtures are
synthetic, written in a temporary directory and removed. It tests 214-record
PASS, moved-in-both PRIMARY FAIL, missing-pass VOID, all 16 stages' exact
126=120+5+1 decomposition, actual opposing routes, new-token rates, a known
y/TTFT result, clocks/power parsing, late-ACK boundary clipping, prior-arm
END_ARM handling, mixed-arm invalidation, and dry collector no-write behavior.
No accuracy or throughput measurement has been run by these scripts yet.

Sources: I2-ROW-v2/v3 and i2_read3.py; served AK commit 63be424223
pp_bubble_diag.py and metrics_reporter.py; rigb1/rig/s21r/s21r_gapsplit.py;
integ3/bin/ybin.py; runtime R1210-CONTROL.md at 76a5a751f26c.
Idea-board ask/search returned connection refused once; no GPU measurements
were generated in this subtask to post.
