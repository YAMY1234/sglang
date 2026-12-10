# iter31r AK package

`prepare_launch.py --config FROZEN --grant GRANT --out EMPTY_DIR [--dry-run]`
materializes a package and emits `launch.json`. It opens no remote connection.
The root lander runs `commands[].argv` serially through its paced broker, keeping
stdout and stderr separate. Grant JSON must contain `id`, `job`, the original
`node` range, and nine `hosts_expanded` obtained with `scontrol show hostnames`.

The package copies the native recipe, point environment, acceptance planner,
multinode preparation and holder controller from AK iter29r. Those are the
artifacts produced by `drive_ab-4f966d5e.py` → `infra/submit.sh` for that run.
The remote script repeats the same sparse overlay build and native preparation,
then calls the same `holder-launch.py launch … -- srtctl apply …` path from
`submit.sh`'s cluster tail. It performs native `srtctl dry-run` before launch.
No Atrium source is changed. The pinned AK runtime and node setup, image,
source-control layer, services, memory, worker placement, arguments and existing
PP diagnostics are preserved. The holder controller's only edit prevents it from
stopping earlier iteration prefixes; the srun shim adds this task's claim and
comment to the original commands.
The native bundle is pinned to InferenceX `1570a54f18398e742342ae00eda3924774a42959`
plus srt-slurm bundle `0d4cba6c22d2` (the served run's `cluster-setup.txt`, dated
2026-12-03, matches the live AK bundle read). Actual installed client source
confirmed that `CONC` and `DURATION` feed `--concurrency` and
`--benchmark-duration`; the callback updates `CONC_LIST` too if inherited.

AK served commit is `63be4242235d8d54a4d2a79ba3b33f38b7f3447a` and AK overlay
SHA256 is `376fdd3314241cf0dbb884e6ba69fe46da87ebe107e268c4e1971c31f6bc055d`.
The package adds the selected r1210-n9 revision's delta in an isolated git index
and writes the full patch against image source
`afcd7d6b487a9cbe73e25941971b4cc107e6f9ae`. Each package's `manifest.json`
contains full source hashes, selected commit, combined git tree and overlay hash.
Only `python/sglang` enters that overlay; benchmark helpers committed beside it
do not affect the engine source patch.

The benchmark callback retains AK's decode warmup, AgentX dependency/cache setup
and `/aria-agentx` hook. The I2 wrapper runs before the client, at most 1800s,
and its verdict never gates timing. The first AgentX client retains normal AK
warmup and runs 1800s at c960: A1 600s (group 1 H8 ON, group 2 OFF), B 600s
(OFF/ON), A2 600s (ON/OFF). A second standard client, in the same engine boot,
retains normal warmup and runs 600s at c1040 with H8 ON in both groups.
These are diagnostic windows, not a scored hour. Short-window unsafe override is
explicitly enabled, so they cannot be mistaken for submitted points.

Atomic group control files live at `/n9/ctl/group{1,2}.json`. Each group's two
node-name paths are symlinks to that file. All prefill workers receive
`SGLANG_K31_R1210_CTL_FILE=/n9/ctl/{hostname}.json`; runtime substitutes hostname
once at worker initialization. The callback writes `arm` plus the configured
switch values. Only existing c960 stage arguments remain in the engine; c1040
changes client concurrency alone. An end-of-window drain arm, with unchanged
switch settings, closes runtime `END_ARM` counters.
After the final client, bounded untimed ordinary requests ensure that both PP8
groups observe the drain setting. This stops when all 16 stages acknowledge it,
or after 60 seconds. Missing final counters make the reducer report an invalid
window rather than inventing a total.

The callback writes `/logs/n9-windows.json`, separate stdout/stderr for each
client, its own accuracy logs, and invokes `accuracy/n9_window_read.py` after the
windows. The reducer uses each worker's own runtime switch counters and stage
CSV, not the requested settings. Its input records the image UTC offset read
from the benchmark container. Engine logs and the original AK PP CSV/stacks
remain under `/logs` and `/logs/ppdiag`. No profiler is started.
The existing metrics-prefill service adds one read-only nvidia-smi query every
60 seconds, labelled `N9_POWER`, for per-GPU clocks, draw, cap and utilization.

Failure in preparation, staging, the native planner or launch leaves the claim
held. A run failure stops only the exact recorded native iteration steps. There
is no release, holder cancellation, messaging command or retry loop here.

## Local validation performed

- The real package materializer passes on a fake nine-node range after expansion.
  The output recipe is structurally identical to AK after removing the explicit
  overlay/control/callback, node identity and claim comment changes.
- Callback dry path writes all four controls and windows: four arms, 2400s.
- A real subprocess fixture emits warmup/profile lines, runs three short arms,
  verifies the three boundaries and the final drain control, and exits cleanly.
- `bash -n` passes for both shell scripts. Python sources compile in memory.

Native dry validation is separate: stage a fake-grant package, then call
`N9_NATIVE_DRY_ONLY=1 bash REMOTE/remote_launch.sh REMOTE` through the paced
broker. It builds the normal sparse checkout and exercises native InferenceX
preparation and srtctl rendering but submits no srun or sbatch. Use a fresh fake
claim path, because frozen package directories and sparse checkouts are never
overwritten in place.
The root completed that native dry on Rhea with fake claim `face0099`:
`N9_NATIVE_DRY_PASS`, evidence `../state/native-dry.out`. It submitted no srun.
