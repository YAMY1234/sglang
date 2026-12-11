# Exact Rubin V2 versus GB300 port accuracy prerequisite

`verify_v2_cross_gpu.py` exports one unchanged native `vport2` execution for
each of the 24 frozen V1/V2 captures. Use the exact original source trees via
`PYTHONPATH`: Rubin `be44afa628`, GB300 `4e035abb31`. The runner validates the
nine indexer source files against `v2-cross-gpu-sources.json` and verifies all
capture hashes before any native call. Leave the V1 GB300 switch unset; set
`SGLANG_K31_IDX_V2_GB300=1` only for the GB300 arm.

```
PYTHONPATH=/exact-engine/python python checker/verify_v2_cross_gpu.py run \
  --arm rubin --capture-dir /captures --out /step1-rubin/data
SGLANG_K31_IDX_V2_GB300=1 PYTHONPATH=/exact-port/python \
  python checker/verify_v2_cross_gpu.py run \
  --arm gb300 --capture-dir /captures --out /step1-gb300/data
python checker/verify_v2_cross_gpu.py compare \
  --rubin /step1-rubin/data --gb300 /step1-gb300/data --out /step1/comparison.json
```

The checker directory also needs `bench_common.py`,
`v1acc-capture-manifest.json` and `v2-cross-gpu-sources.json`.
Each export directory must be new. Comparison requires both complete exports,
checks the native input byte hashes across GPUs, and compares every native set
exactly after sorting. A successful comparison writes `PASS.json` with
`event=done`, `verdict=PASS`, 24 captures and 4,608 rows. Formula disagreement is
reported on every capture but cannot stop an export or fail the native-set gate.

For L59 row 103 only, a Python wrapper retains the tensor returned by the
unchanged native `publish` function until `total()` has completed. This does
not modify kernel code, arguments, thresholds, launch order or synchronization.
That row has 8,835 keys, below candidate capacity 12,288, so its normal threshold
is negative infinity and every causal key is present. The checker verifies the
complete candidate key range, decodes the low BF16 score and high tile index,
and records native scores for keys 7521 and 6494. It independently checks that
sorting those native candidate scores yields the native selected set.

The diagnostic JSON contains the target FP8 Q/K operands, BF16 weights, K
scales, full-shape formula dot products, and preliminary torch FP64 arithmetic
diagnostics. A separate scalar audit can use the saved operands to avoid
double rounding in conversion to BF16. These do not change the native gate. The .npz archives preserve
native and formula top-2048 outputs and causal ends; JSONL also records per-row
native-set hashes, per-capture formula differences and boundary ties. This is
untimed correctness evidence, with no performance or SOL claim.

## Recorded execution and scalar reproduction

The unchanged-source comparison on 2026-12-11 passed all 24 captures / 4,608
native top-2048 sets, with identical encoded Q/K/weight/scale hashes. Each GPU's
formula model matched 4,607/4,608 sets. On L59 row 103, Rubin and GB300 both
scored key 7521 as 0.263671875, versus formula 0.287109375; all three scored key
6494 as 0.26953125. These are single-call, untimed correctness observations on
Rhea VR200 and LHR GB300, not performance measurements. Canonical result:
`r1210/tasks/v2acc-b/evidence/rubin/step1/compare.json` in the task evidence.

`v2acc_b/` contains the executed cluster launchers and source-staging script.
They record the claim/holder/host assignments of this run. A future run needs
its own allocation and corresponding launcher fields. The recorded commands
used the following layouts:

- Rhea: `$X/r1210/v2acc-b/{rubin-engine,checker,captures,step1-rubin/data}`;
  run `bash launch_rubin.sh python3 "$R/checker/verify_v2_cross_gpu.py" run
  --arm rubin --capture-dir "$R/captures" --out "$R/step1-rubin/data"`.
- LHR: `$HA/r1210/v2acc-b/{engine,checker,step1-gb300/data}`; the launcher reads
  the original frozen captures at `$HA/r1210/v1acc/fresh-captures`.
- Transfer the completed GB300 export directory to the corresponding Rhea
  `step1-gb300/data` directory, then run `compare_rubin.sh`. Individual capture
  archives are below the broker's 16 MiB output limit; the comparator validates
  every transferred archive digest before comparing sets.

The archived `transfer_captures.py` reads the colocated committed capture
manifest, uses pairs of captures per broker upload, spaces Rhea calls by at
least 31 seconds, and checks both uploaded hashes. Relative to the executed
task copy, it replaces the previous-task SHA file dependency with the same
committed JSON manifest and chains both hash checks with `&&`. The native
runner independently verified all 24 capture hashes before either GPU run.

Run the exact CPU diagnostic against either exported `L59-row103.json`:

```
python exact_bf16_diagnostic.py --selftest
python exact_bf16_diagnostic.py --input /step1-rubin/data/L59-row103.json \
  --out /evidence/exact-rubin.json
```

It uses rational arithmetic and direct ties-to-even rounding to reproduce
both exact BF16 FMA and the original FP32-then-BF16 formula. It also examines
nearby BF16 dot-product midpoints and records counterfactual score changes.
These are scalar diagnostics from saved operands; the native MMA accumulator
was not instrumented. A matching counterfactual identifies a plausible
rounding mechanism without proving the tensor core's internal accumulation
order. The native equality gate and registered accuracy protocol are unchanged.
