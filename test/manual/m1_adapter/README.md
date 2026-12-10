# M1 adapter checks

These checks execute methods extracted unchanged from the selected SGLang source.
They do not import the installed SGLang, compile kernels, change served settings,
or exercise Atrium code. Native posting is represented by a counter that enqueues
GPU waits without blocking the host; Atrium must supply that contract separately.

## CPU

```sh
OMP_NUM_THREADS=4 python3 -I -B test/manual/m1_adapter/desk_m1.py
```

The separate historical F2 desk harness remains in the task evidence directory.
It retains the original Atrium/spec references and includes the original 21 tests
plus the engine-declared fence-free guarantee transition. It is not installed by
this manual-test directory.

`desk_m1.py` detects its enclosing checkout, falls back to the task worktree, and
accepts the same override. Its 16 tests cover COW independence and final bytes,
the retained layer data wait, stale external-counter identity, result-time finish,
two pending batch identities, failure marking, exceptional-release quiescence,
chunk abort marking, the result-hook location and `ScheduleBatch.copy` identity.
Pending checkpoint/session insertion and PD-send paths are checked before and
after success; failed-chunk cleanup must drain the forward before returning its
request row. A backend that raises before quiescing writes must fail-stop before
returning the row or private slots.
Negative controls remove the layer data wait, make COW read a loading slot, and
substitute the latest batch index. Each control must expose incorrect bytes or
incorrect verdict ownership. The legacy finish path must block in the CPU model,
whereas a deferred launch must return with no finish call or host wait.

## GPU (root launches under its gpool claim)

Upload `m1_event_check.py`, `m1_test_support.py` and `f2_event_check_v6.py` together.
The `--src` directory must contain the selected worktree's `python/sglang/srt`
files (the full checkout or an overlay containing every file used by the checks).

```sh
python3 -I -B m1_event_check.py --src /path/to/source --out /path/to/results
```

Default F2 conditions are unchanged from v6: calibrated 50 ms stand-in forward,
24 E2/E3 trials, at least 20 exposed E2 trials, 99 spread samples, 2,000 E4
operations, 1 warmup. E1-E4 must all pass before the adapter checks run.

`M1_COW` runs three A/B/A correctness orders (switch off/on/off) on one GPU with
four 1,024-int32 rows. COW source, COW destination and load destination are
disjoint. The switched path must enqueue COW before load completion with no COW
gate call; the forward read must follow load completion and match baseline bytes.
The two negative controls must expose unequal bytes. A launch observed only after
the load already completed is untested and makes the phase `NO READ`.

`M1_VERDICT` runs three pending-load cases (first verdict success/failure/success),
with two batches outstanding in each. Actual scheduler, wrapper and tree methods
must make no backend finish call at launch; result 1 must consume only index 0
and preserve index 1; failures must be marked before output processing. Every
forward read must follow its load event, every backend finish must find its event
already complete at result time, and the copied bytes must match their patterns.

See [ATRIUM_INTERFACE.md](ATRIUM_INTERFACE.md) for the backend contract.

Outputs are `f2-event-check.json` and `m1-event-check.json`; the latter records
the source-file SHA256 values. Exit status is nonzero on failure or `NO READ`.
The labels are event correctness only: neither event durations nor host-call
durations are a serving latency/throughput result. Capture the GPU/cluster and
clock/power state externally in the run evidence.
