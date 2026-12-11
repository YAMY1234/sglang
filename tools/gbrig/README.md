# gbrig GB300 P/D rig controller

This bundle preserves the native recipes, same-claim A/B/A launcher, metrics
reader, staging scripts and four narrow production ARIA adapter changes. It
contains no Atrium implementation and does not allocate or release claims.
See [harness/README.md](harness/README.md) for replay, budget and metrics semantics.

The current task's isolated ARIA root is
`/home/yangminl/Documents/Projects/current/kimi31pro-atrium-maxtput/r1210/tasks/gbrig/aria`.
The historical production source is
`/home/yangminl/Documents/Projects/aria-op-kimi31pro/runs/kimi31pro-lhr-atrium-iter13/infra`,
harness `53a19d44b7f0`. Full ARIA source and large runtime artifacts stay outside
this code bundle. `pins.json` records the source and patched hashes of every
changed ARIA file.

The runtime engine is `0ea17cb4247c6b89a144a0445d93219f0b8e3b7e`; image source is
`afcd7d6b487a9cbe73e25941971b4cc107e6f9ae`, image
`lmsysorg/sglang:dev-kimi-k31-pro-cu134@sha256:a42079a8d1299b94824eab821de5f261c016797434cf69dc1fb3b15bdfddfc0e`.
The exact 4.8 MB overlay is reproducible with
`git diff afcd7d6b487a9cbe73e25941971b4cc107e6f9ae 0ea17cb4247c6b89a144a0445d93219f0b8e3b7e -- python/sglang ':(exclude)*.md'`.
Its SHA256 is `5f0a3d84eadb874ecc7848bbbbd0850304a5ef53099a66430299824402e610c4`.
Only two Markdown provenance files are excluded, listed in `pins.json`; all
runtime Python/CUDA sources are retained. M1/H8/V2/control-file switches are off
in the native recipes. The workload retains the production DFlash2 v2 client,
golden acceptance table, and node-local JIT/autotune behavior.

To reconstruct an isolated local controller from those existing sources:

```bash
/home/yangminl/.local/bin/python3.12 -I -B tools/gbrig/prepare_local.py \
  --aria-root /path/to/new-gbrig-aria
```

The helper writes only that new directory, checks the pinned source hashes,
applies `patches/aria-gbrig.patch`, generates the exact engine overlay, and
copies the small workload/run seeds. It performs no remote action. Sources
referenced by the original ARIA pin must still be available. Existing current
ARIA can be used directly instead, without reconstruction. For a new remote
workspace, the LHR/AGA staging scripts are run through the respective
`gpool-exec` broker; they write only the recorded task workspace and use existing
weights, image, extension and production client assets. They are not run by
`prepare_local.py`.

`package/native-{lhr,aga}.yaml` are the exact four-node c480 native recipes.
`radixoff-prefillcomplete-{lhr,aga}.yaml` are the requested policy compatibility
probe. `package/make_native.py --base SERVED_AK_RECIPE --output-root NEW_DIR`
regenerates the LHR forms and records their diff from the served AK source.
The checked-in AGA forms preserve the verified AGA paths. Each site's weight,
draft and mount paths are in its workload and recipe files.
The initial native boot found that Rubin's inherited decode
`SGLANG_OPT_K3_SP_TP4_WIDE_PUSH=1` requests a 192-block launch beyond GB300's
pushplane capacity. The current native and policy recipes set it to `0`, as
historical GB300 `kimi31pro-lhr-atrium-iter13/recipes/GL300.yaml:203` and
`kimi31pro-lhr-atrium-iter/exp/e2e1-gc-offchk208/input.yaml:223` do. The original
failed recipe is preserved as `package/native-lhr-initial-widepush.yaml`.

`harness/aba.py` accepts a future recipe overlay, creates three new arm files,
and delegates startup and replay to production `submit.sh --claim`. The default
estimated envelope is 110 minutes per arm; it refuses a claim whose remaining
`renew_until` cannot fit all three identical windows. A 119-minute short holder
therefore cannot fit the default A/B/A, which needs 331 minutes left including
dispatch. This estimate combines the observed 79.2 minutes to profile results,
the configured 12-minute artifact wait, 15-minute production reserve and 2-minute
cleanup. Longer export or warmup times may still need more time.
The launcher takes an existing claim;
it never allocates, releases, or cancels a holder. Cleanup is limited to its
recorded numeric step IDs. Node order and per-node CUDA IDs stay fixed.
The plan pins the official seed 42, trajectory-start range 0.25–0.75, K3's
062126 public dataset, lane count, warmup and profile window. After each arm it
checks the actual replay CLI from `benchmark.out` against that contract and A1;
the metric output retains the CLI source path and line numbers. Warmup and
measured failures have separate counts and zero-failure proof fields, derived
only from official `request_accounting.records_*` counters.

The ARIA patch propagates claim/device/task fields to every srun, preserves
production per-step exports, reserves the claim's early deadline plus cleanup,
and refuses timeout truncation for A/B/A. It also disables cross-job spool
retention and stale JIT-stage sweeping. Own-stage cleanup and publication into
this task's JIT store remain enabled. Nothing under `atrium/` is changed.

After each arm, the reader runs read-only against full shared cluster logs and
returns a small metrics JSON before the production slim fetch. Local excerpted
logs never produce cache/batch metrics. Worker logs are regular shared files;
the production spool redirects only frontend/client output and does not
truncate worker logs on teardown. The official timezone receipt is written by
InferenceX only when power measurement is active. If absent, one profiling
phase's absolute ns receipt must match both naive export endpoints with the
same whole-minute UTC offset; otherwise window metrics stay null. The actual
native final receipt establishes UTC−08 and is retained as a targeted fixture.

Verification: all three initial native/native/native recipes passed production
ARIA/srtctl `--check`, with no allocation or GPU execution, in
`harness/production-checks/results.json`. The final recipe hashes matched those
checked inputs at that point. After the one-field GB300 wide-push compatibility
fix, native/native/native dry-run passed again and one representative revised
native passed production `--check` in
`harness/production-checks/widepush0-result.json`. Offline contract, deadline,
srun-export and metrics checks are
recorded in `harness/validation.json`; they are not performance measurements.
Full dry-run plans and live evidence remain in the current task's `harness/`
directory. Boot/smoke success and policy compatibility belong to the task's
`results/gbrig.md`, not to these dry-run checks.

The reader reports exported-record errors and final phase credit cancellations separately. A zero-error export without unambiguous final cancellation counters cannot prove zero failures. See `harness/cancellation-audit.json` and the seven targeted `harness/test_read_metrics.py` checks, including the final-native clock fixture. The final default-budget dry-run and read-only remote clock verification are recorded in `harness/clock-budget-audit.json`.

A/B/A now validates each actual production boot cache receipt: warm compiled kernels and the active role’s exact tactics key on every node, with identical code/model tuning build keys. Missing, cold or private-cache receipts block the comparison. Offline dry-runs explicitly leave this runtime validation pending. See `harness/boot-cache-audit.json`.
