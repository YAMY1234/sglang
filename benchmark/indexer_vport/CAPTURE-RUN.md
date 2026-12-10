# Full i1b capture replay

The manifest contains 984 indexer files: 41 each for L03, L07, ..., L91,
and L92, totalling 5,530,968,312 bytes. The larger capture-tree size also
includes MLA data, which this benchmark does not read. Source:
`r1210/tasks/idx-vport/evidence/capture-manifest.txt`.

Use these Python arguments inside the existing claimed Rhea container launcher.
Set `R=/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/idx-vport`.
Stage the updated benchmark directory first. Run V2 only after its GPU check
passes; otherwise use `--modes vport1`.

```sh
python3 "$R/tree/benchmark/indexer_vport/bench_vport.py" \
  --cluster rhea --shapes none --modes vport1,vport2 --parts numerics \
  --capture-dir "$R/cap" --capture-expected-files 984 \
  --capture-quantization triton --capture-raw-gate-rounding bf16 \
  --ref-row-chunk 192 --ref-key-chunk 16384 \
  --out "$R/capture-all-numerics.jsonl"
```

No timing warmups run in this pass. All saved query rows are checked against
the served op and FP32 reference; there is no row limit. The expected-file
check fails before replay if streaming transfer has not supplied all files.
The reader reconstructs complete causal key chains and rejects gaps, so a
capture directory containing only tail files cannot silently pass.

```sh
python3 "$R/tree/benchmark/indexer_vport/bench_vport.py" \
  --cluster rhea --shapes none --modes vport1,vport2 --parts time --graph \
  --capture-dir "$R/cap" --capture-layers L03 --capture-expected-files 41 \
  --capture-quantization triton --capture-raw-gate-rounding bf16 \
  --capture-time --capture-timing-policy unique-geometry \
  --reps 3 --warm-s 3 --time-s 1 \
  --out "$R/capture-L03-geometry-time.jsonl"
```

The timing pass selects the first L03 file for each *exact* sampled-query
geometry: number of keys, every sampled row's causal end, number of rows,
head dimensions, and page size. The other 23 layers supply independent real
numerics in the full pass; their timings are represented by L03, not separately
measured. Every geometry actually timed has at least three rounds of every
arm, bracketed by served reads. Later files log their selected representative.
V2 reports `weight_cast`, `key_gather`, `score_select`, and `total` separately.

Minimal required timing phases, with readiness and numerics behavior unchanged:

```sh
python3 "$R/tree/benchmark/indexer_vport/bench_vport.py" \
  --cluster rhea --shapes none --modes vport1,vport2 --parts time --graph \
  --capture-dir "$R/cap" --capture-layers L03 --capture-expected-files 41 \
  --capture-quantization triton --capture-raw-gate-rounding bf16 \
  --capture-time --capture-timing-policy unique-geometry \
  --timing-arms served,vport1_score_select,vport1_key_encode,vport1_total,vport2_total \
  --reps 3 --warm-s 3 --time-s 1 \
  --out "$R/capture-L03-required-time.jsonl"
```

This filter changes only timed arms. Served brackets are always included;
unknown or unavailable arm names fail explicitly. Each timing record is flushed
immediately, and each file's progress event states its geometry representative
and the cumulative number of distinct geometries timed.

The expected exact count is **15 geometries**, derived without reading tensors:
the probe log records prompt lengths 42,336, 34,264, 48,510, 72,587, 81,856,
110,169, 128,319, and 106,093. With documented 16,384-token chunks and the
original capture hook, the 41 files comprise seven shared full-chunk depths and
eight distinct tails. `capture_geometry_expected.json` records the derivation,
probe-log SHA256, and representative filenames. Runtime tensor geometry hashes
remain the final check. The filtered command spends approximately 72 seconds
per geometry, **18 minutes over 15 geometries**, before compilation and file I/O.

Timing cost before compilation is approximately 72 seconds per geometry for
V1 alone (six reads per round, three rounds, 3 s warm + 1 s timing), or
120 seconds with both V1 and V2 (ten reads per round). This is the intentional
measurement duty, not a predicted kernel runtime. Timing all 984 files would
therefore require approximately 19.7 hours / 32.8 hours; do not use the default
`--capture-timing-policy all` for the full capture set.

The full numerics pass has no reliable measured runtime yet. With up to 192
saved rows per file and contexts up to 131,072 from the capture design, its
FP32 reference processes at most 24.76 billion query/key pairs (an upper bound,
not the actual causal total), using sequential FP32 head accumulation and no
TF32. Row chunk 192 removes two-thirds of the small row-block launches versus
the default 64 for a full 192-row file. Each completed file writes a wall-time
progress record and an estimate from the last ten cases; this estimate excludes
loading/quantization and can be optimistic. Use the observed first cases to
decide the Slurm step limit, not the arithmetic count alone.

The saved `wsrc` is authoritative. Raw gates use the combined H/D scalar for
V1, while the served replay first performs the captured Kimi BF16 head-gate
normalization. Already normalized gates are used directly by the served replay.
Those captures lack original raw gates, so only V1's corresponding overlap
records carry `missing_raw_weight_proxy=true`; V2 consumes reconstructed served
FP8 Q/FP32 weights and does not need a raw-gate proxy. The original BF16 query
and key tensors are used for the FP32 reference in both cases.

Per-file integer intersection histograms are pooled into exact row-weighted
min/p1/mean overall, per layer, per prompt, per source-gate class, and per
geometry. The pooled p1 uses linear percentile interpolation; it is never an
average of file percentiles. `summarize.py` renders these aggregates by default;
`--all-capture-rows` additionally prints every file's metrics.
