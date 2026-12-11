# PP0 send-window experiment

This branch adds diagnostic attribution and two opt-in scheduling controls to
served base `63be424223`. No numerical kernel changes are included.

Set `SGLANG_PP_SENDWIN_CTL_FILE` to an atomically replaced JSON file:

```json
{"arm":"A1","SGLANG_PP_SENDWIN_LATE_ADMISSION":"0","SGLANG_PP_DECOUPLE_TENSOR_WINDOW":"2"}
```

For the late-admission arm, set the first switch to `"1"`. PP0 retires the same
previous proxy send before ingest/bootstrap/batch formation instead of just
before launch. For a separate retention experiment, restore `"0"` and set the
window to `"4"`. This changes only PP0's outstanding proxy-send window; the CE
landing ring remains at its boot size. Shrinking uses the native work waits in
the existing communication-stream context. Do not put these keys in the kernel
control file, whose parser has a different schema.

With `SGLANG_PP_BUBBLE_DIAG=1` and `SGLANG_PP_BUBBLE_DIAG_FWD_DIR` set, the existing
per-forward CSV includes formation/launch queue and tokens, request-cap hits,
commit wall time and gate-phase blocking time. Phase attribution intersects the
scheduler's actual host Event wait with the existing gate worker's ready, slot,
queue, enqueue and wakeup phases. Queue time is not assigned to a particular
ready/slot cause. No synchronization, lock or device operation is added.
Waits during empty scheduler passes carry to the next forward; resize waits are
transition work and excluded. Discard transition windows when comparing arms.

The gate's ordinary push/wait methods are unchanged when diagnostics are off.
The control is disabled by default; enabled control stats the file once per
scheduler pass, reading only on change. These controls are experimental until
same-boot GPU output and throughput checks pass. Source-level arithmetic
preservation is not a hardware exactness result.

`check_host.py` validates retirement order, control restoration/rejection,
per-forward metadata, empty-pass wait carry and duty arithmetic without CUDA.
`test/registered/unit/managers/test_pp_ce_push_wait_diag.py` covers the gate
intersection and unchanged wait behavior.

`run_oneboot.py` is a diagnostic controller for an existing continuous native
AgentX run. It observes the official profiling marker, requires a 600-second A
baseline with at least 5 ms/forward commit wait, then writes B and A2 controls.
Offsets from the observed profiling marker are A1 `[0,600)`, B `[640,1240)` and
A2 `[1255,1855)` seconds. The full baseline is read at 612 seconds after its CSV
flush; B is written at 630 seconds, with the candidate decision read at that
boundary, and A2 is written at 1245 seconds. The 10-second exclusions after the
writes are experimental exclusions, not measured settling guarantees. Observed
arm acknowledgements and per-stage CSV must establish that each measurement
window is settled; elapsed time alone does not establish this.

A small identical fixed probe set starts at offsets 120, 760 and 1375 seconds
in A1, B and A2 respectively. Three 200-second subdivisions
are variation estimates, not three independent B runs. Raw results and output
exactness must be evaluated separately; no performance result is asserted here.
