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
